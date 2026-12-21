//! Model-independent memory planning and device admission (`cr-415`, Owner decision 2026-12-18 D1).
//!
//! Strictly `#![forbid(unsafe_code)]` with ZERO hardcoded model names:
//! 1. **Stage 1 (`DryRunTape`)**: Records ordered [`TapeOp`]s with shapes, dtypes, alias groups,
//!    in-flight transfers until fences, persistent/graph/collective requirements, and explicit
//!    [`DynamicBound`]s for every host-read decision (MoE active experts, VAE tile plans,
//!    later-step regime/batch transitions, growing KV caches) so a values-free dry run never
//!    undercounts.
//! 2. **Stage 2 (`DevicePrepPlan`)**: Resolves 2 MiB VMM-page-rounded physical extents, aliased
//!    views, transfer peaks, vendor workspace sizes via [`WorkspaceResolver`] (bound to
//!    `prepare_sdpa(&desc)` / `plan.workspace()`), graph overhead, persistent state, and per-rank
//!    collective buffers. Offline quotes surface explicit [`PlanUnknown`]s; device admission
//!    refuses unknown or zero capacity, distinguishes busy vs impossible requests, and reserves
//!    all ranks atomically (never subtracting stored weights from streamed peaks).

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::kernels::SmArch;
use crate::v1::adapter::AttentionBackend;
use crate::v1::tensor::DType;

/// CUDA VMM physical allocation granularity (2 MiB).
pub const VMM_PAGE_GRANULARITY_BYTES: u64 = 2 * 1024 * 1024;

/// Round `bytes` up to a multiple of [`VMM_PAGE_GRANULARITY_BYTES`] (`0 -> 0`).
#[inline]
pub const fn round_up_vmm_page(bytes: u64) -> u64 {
    if bytes == 0 {
        return 0;
    }
    let rem = bytes % VMM_PAGE_GRANULARITY_BYTES;
    if rem == 0 {
        bytes
    } else {
        bytes.saturating_add(VMM_PAGE_GRANULARITY_BYTES - rem)
    }
}

fn shape_byte_len(shape: &[usize], dtype: DType) -> u64 {
    let mut elems: u64 = 1;
    for &d in shape {
        elems = elems.saturating_mul(d as u64);
    }
    elems.saturating_mul(dtype.byte_size() as u64)
}

/// Declared worst-case bound for any dynamic path chosen by a host read so a values-free
/// [`DryRunTape`] never undercounts (`cr-415` Review D1).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DynamicBound {
    /// MoE routing bound: values-free dry runs route few experts; plan for `max_active_experts`.
    MaxActiveExperts {
        routed_experts: usize,
        max_active_experts: usize,
        bytes_per_expert: u64,
    },
    /// Spatial/temporal VAE tile bound when tiling depends on live free VRAM.
    TilePlanBound {
        max_tiles: usize,
        tile_activation_bytes: u64,
        spatial_overlap_bytes: u64,
    },
    /// Later-step regime transition (e.g., batch 1 -> batch 2 at step 4, dense -> sparse).
    RegimeTransition {
        regime_name: String,
        transition_step: usize,
        worst_case_batch: usize,
        extra_bytes: u64,
    },
    /// Growing KV cache bound over decode/turn horizon.
    KvGrowthBound {
        initial_tokens: usize,
        max_tokens: usize,
        bytes_per_token: u64,
    },
}

impl DynamicBound {
    /// Worst-case additional activation/state bytes required by this declared bound.
    pub fn worst_case_bytes(&self) -> u64 {
        match self {
            Self::MaxActiveExperts {
                max_active_experts,
                bytes_per_expert,
                ..
            } => (*max_active_experts as u64).saturating_mul(*bytes_per_expert),
            Self::TilePlanBound {
                tile_activation_bytes,
                spatial_overlap_bytes,
                ..
            } => tile_activation_bytes.saturating_add(*spatial_overlap_bytes),
            Self::RegimeTransition { extra_bytes, .. } => *extra_bytes,
            Self::KvGrowthBound {
                max_tokens,
                bytes_per_token,
                ..
            } => (*max_tokens as u64).saturating_mul(*bytes_per_token),
        }
    }
}

/// Immediate arena-boundary scratch event decoupled from logical op markers (`cr-415` Audit A3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScratchArenaEvent {
    Alloc { arena: u64, alias_group: u64, aligned_bytes: u64, epoch: u64 },
    EnterScope { arena: u64, epoch: u64 },
    ReleaseEpoch { arena: u64, epoch: u64 },
    ReleaseAlias { alias_group: u64 },
    ResetArena { arena: u64 },
}

/// Explicit op-index region on a [`DryRunTape`] governed by a [`DynamicBound`] (`cr-415` Audit A4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicRegion { pub bound: DynamicBound, pub start_op: usize, pub end_op: usize }

/// In-flight H2D/D2H weight or activation transfer kept live until `release_fence_op`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferDescriptor {
    pub label: String,
    pub bytes: u64,
    pub start_op: usize,
    pub release_fence_op: usize,
}

/// One ordered operation recorded during Stage 1 dry run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TapeOp {
    pub op_name: String,
    pub input_shapes: Vec<Vec<usize>>,
    pub output_shapes: Vec<Vec<usize>>,
    pub dtype: DType,
    /// Non-`None` groups zero-copy views/aliases sharing one physical allocation extent.
    pub alias_group: Option<u64>,
    /// Explicit worst-case bound for any dynamic host-driven branch at this op.
    pub dynamic_bound: Option<DynamicBound>,
    /// Optional vendor-plan tag resolved in Stage 2 (e.g., SDPA descriptor for `plan.workspace()`).
    pub vendor_plan_tag: Option<String>,
    /// Last op index at which this op's output remains live (`None` = live until end of step).
    pub release_after_op: Option<usize>,
}

impl TapeOp {
    /// Construct a standard non-aliased, statically-bounded op.
    pub fn new(
        op_name: impl Into<String>,
        input_shapes: Vec<Vec<usize>>,
        output_shapes: Vec<Vec<usize>>,
        dtype: DType,
    ) -> Self {
        Self {
            op_name: op_name.into(),
            input_shapes,
            output_shapes,
            dtype,
            alias_group: None,
            dynamic_bound: None,
            vendor_plan_tag: None,
            release_after_op: None,
        }
    }

    pub fn with_alias_group(mut self, group: u64) -> Self {
        self.alias_group = Some(group);
        self
    }

    pub fn with_dynamic_bound(mut self, bound: DynamicBound) -> Self {
        self.dynamic_bound = Some(bound);
        self
    }

    pub fn with_vendor_plan(mut self, tag: impl Into<String>) -> Self {
        self.vendor_plan_tag = Some(tag.into());
        self
    }

    pub fn with_release_after(mut self, op_index: usize) -> Self {
        self.release_after_op = Some(op_index);
        self
    }

    /// Logical output byte sum across `output_shapes`.
    pub fn output_bytes(&self) -> u64 {
        self.output_shapes
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(shape_byte_len(s, self.dtype)))
    }
}

/// Deterministic FNV-1a fingerprint over one op's structural identity (independent of model name).
fn hash_op_structural(
    mut h: u64,
    op_name: &str,
    input_shapes: &[Vec<usize>],
    output_shapes: &[Vec<usize>],
    dtype: DType,
    alias_group: Option<u64>,
) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut mix_bytes = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(PRIME);
        }
    };
    mix_bytes(op_name.as_bytes());
    mix_bytes(&[0xff]);
    mix_bytes(&(input_shapes.len() as u64).to_le_bytes());
    for s in input_shapes {
        mix_bytes(&(s.len() as u64).to_le_bytes());
        for &d in s {
            mix_bytes(&(d as u64).to_le_bytes());
        }
    }
    mix_bytes(&(output_shapes.len() as u64).to_le_bytes());
    for s in output_shapes {
        mix_bytes(&(s.len() as u64).to_le_bytes());
        for &d in s {
            mix_bytes(&(d as u64).to_le_bytes());
        }
    }
    mix_bytes(&[dtype as u8]);
    match alias_group {
        Some(g) => {
            mix_bytes(&[1]);
            mix_bytes(&g.to_le_bytes());
        }
        None => mix_bytes(&[0]),
    }
    h
}

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// Stage 1 values-free dry-run tape recording ordered Rust operations, lifetimes, aliases,
/// transfers, persistent/graph/collective overheads, and declared [`DynamicBound`]s.
///
/// Notice: `DryRunTape` intentionally carries NO model-name branch or model-owned formula —
/// renaming a model label produces the exact same plan and fingerprint.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DryRunTape {
    /// Human-readable label for diagnostics only (NEVER hashed or branched on during planning).
    pub label: String,
    pub ops: Vec<TapeOp>,
    pub transfers: Vec<TransferDescriptor>,
    pub persistent_bytes: u64,
    /// In-step persistent mapping delta recorded AFTER `StepCtx::begin_step()` (`Some(bytes)` on
    /// `Engine::dry_run` tapes; `None` on manually synthesized test tapes that only set
    /// [`Self::persistent_bytes`]). Keeps Stage-2 admission reserving full [`Self::persistent_bytes`]
    /// while [`StepVerifier`] compares like-for-like in-step persistent deltas (`cr-415` N2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_persistent_delta_bytes: Option<u64>,
    pub graph_cost_bytes: u64,
    pub collective_bytes_per_rank: Vec<u64>,
    /// Immediate arena-boundary scratch allocation and release timeline decoupled from op markers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scratch_events: Vec<ScratchArenaEvent>,
    /// Explicit op-index regions governed by [`DynamicBound`]s for scoped [`StepVerifier`] checks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dynamic_regions: Vec<DynamicRegion>,
}

impl DryRunTape {
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            ops: Vec::new(),
            transfers: Vec::new(),
            persistent_bytes: 0,
            step_persistent_delta_bytes: None,
            graph_cost_bytes: 0,
            collective_bytes_per_rank: Vec::new(),
            scratch_events: Vec::new(),
            dynamic_regions: Vec::new(),
        }
    }

    /// Record one immediate arena-boundary scratch event onto the tape.
    pub fn record_scratch_event(&mut self, event: ScratchArenaEvent) { self.scratch_events.push(event); }

    /// Record an explicit scoped [`DynamicRegion`] covering `start_op..end_op` in [`Self::ops`].
    pub fn record_dynamic_region(&mut self, bound: DynamicBound, start_op: usize, end_op: usize) {
        self.dynamic_regions.push(DynamicRegion { bound, start_op, end_op: end_op.max(start_op) });
    }

    /// Execute `f` while recording an explicit [`DynamicRegion`] covering every op appended by `f`.
    pub fn with_dynamic_region<R>(&mut self, bound: DynamicBound, f: impl FnOnce(&mut Self) -> R) -> R {
        let start_op = self.ops.len();
        let res = f(self);
        self.record_dynamic_region(bound, start_op, self.ops.len());
        res
    }

    /// Replay [`Self::scratch_events`] to compute exact peak simultaneous live aligned scratch bytes.
    pub fn scratch_peak_bytes(&self) -> u64 {
        let (mut live, mut stacks) = (BTreeMap::<u64, (u64, u64, u64)>::new(), BTreeMap::<u64, Vec<u64>>::new());
        let (mut live_bytes, mut peak_bytes) = (0u64, 0u64);
        for ev in &self.scratch_events {
            match *ev {
                ScratchArenaEvent::Alloc { arena, alias_group, aligned_bytes, epoch } => {
                    if let Some(entry) = live.get_mut(&alias_group) {
                        if aligned_bytes > entry.1 {
                            live_bytes = live_bytes.saturating_add(aligned_bytes - entry.1);
                            entry.1 = aligned_bytes;
                        }
                    } else {
                        live.insert(alias_group, (arena, aligned_bytes, epoch));
                        live_bytes = live_bytes.saturating_add(aligned_bytes);
                    }
                    peak_bytes = peak_bytes.max(live_bytes);
                }
                ScratchArenaEvent::EnterScope { arena, epoch } => stacks.entry(arena).or_default().push(epoch),
                ScratchArenaEvent::ReleaseEpoch { arena, epoch } => {
                    let mut released = BTreeSet::from([epoch]);
                    if let Some(st) = stacks.get_mut(&arena)
                        && let Some(pos) = st.iter().rposition(|&e| e == epoch)
                    {
                        released.extend(st.drain(pos..));
                    }
                    live.retain(|_, &mut (a, b, ep)| if a == arena && released.contains(&ep) { live_bytes = live_bytes.saturating_sub(b); false } else { true });
                }
                ScratchArenaEvent::ReleaseAlias { alias_group } => {
                    if let Some((_, b, _)) = live.remove(&alias_group) { live_bytes = live_bytes.saturating_sub(b); }
                }
                ScratchArenaEvent::ResetArena { arena } => {
                    stacks.remove(&arena);
                    live.retain(|_, &mut (a, b, _)| if a == arena { live_bytes = live_bytes.saturating_sub(b); false } else { true });
                }
            }
        }
        peak_bytes
    }

    /// Record one op onto the tape and return its zero-based op index.
    pub fn record_op(&mut self, op: TapeOp) -> usize {
        let idx = self.ops.len();
        self.ops.push(op);
        idx
    }

    /// Record an in-flight transfer live from `start_op..=release_fence_op`.
    pub fn record_transfer(
        &mut self,
        label: impl Into<String>,
        bytes: u64,
        start_op: usize,
        release_fence_op: usize,
    ) {
        self.transfers.push(TransferDescriptor {
            label: label.into(),
            bytes,
            start_op,
            release_fence_op: release_fence_op.max(start_op),
        });
    }

    pub fn set_persistent_bytes(&mut self, bytes: u64) {
        self.persistent_bytes = bytes;
    }

    pub fn set_step_persistent_delta_bytes(&mut self, bytes: u64) {
        self.step_persistent_delta_bytes = Some(bytes);
    }

    pub fn set_graph_cost_bytes(&mut self, bytes: u64) {
        self.graph_cost_bytes = bytes;
    }

    pub fn set_collective_bytes_per_rank(&mut self, per_rank: Vec<u64>) {
        self.collective_bytes_per_rank = per_rank;
    }

    /// Deterministic structural fingerprint of the op sequence (strictly model-name-independent).
    pub fn op_sequence_fingerprint(&self) -> u64 {
        let mut h = FNV_OFFSET_BASIS;
        for op in &self.ops {
            h = hash_op_structural(
                h,
                &op.op_name,
                &op.input_shapes,
                &op.output_shapes,
                op.dtype,
                op.alias_group,
            );
        }
        h
    }
}

/// Query passed to a Stage 2 [`WorkspaceResolver`] (binding to `prepare_sdpa(&desc)` /
/// `plan.workspace()` or equivalent vendor plan descriptors).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceQuery {
    pub op_index: usize,
    pub op_name: String,
    pub vendor_plan_tag: String,
    pub input_shapes: Vec<Vec<usize>>,
    pub output_shapes: Vec<Vec<usize>>,
    pub dtype: DType,
}

/// Result of resolving a vendor workspace requirement in Stage 2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkspaceResolution {
    Resolved(u64),
    Unknown { reason: String },
}

/// Detailed Stage 2 vendor workspace resolution carrying the chosen/attempted kernel name
/// alongside exact workspace bytes (or refusal reason) for plan provenance & diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkspaceResolutionDetail {
    Resolved {
        workspace_bytes: u64,
        kernel: Option<String>,
        /// For kernels whose workspace is allocated inside `ScratchArena` (`ws_ctx`, e.g. the 6
        /// CUDA sidecar attention kernels), the Stage-1 dry-run scratch bytes already accounted
        /// in `tape.scratch_events` (`None` for external vendor workspaces such as cuDNN SDPA /
        /// Conv2d / Conv3d that flow into [`DevicePrepPlan::vendor_workspace_bytes`]).
        scratch_dry_run_bytes: Option<u64>,
    },
    Unknown {
        reason: String,
        kernel: Option<String>,
        workspace_bytes: Option<u64>,
    },
}

impl WorkspaceResolutionDetail {
    #[inline]
    pub fn into_resolution(self) -> WorkspaceResolution {
        match self {
            Self::Resolved { workspace_bytes, .. } => WorkspaceResolution::Resolved(workspace_bytes),
            Self::Unknown { reason, .. } => WorkspaceResolution::Unknown { reason },
        }
    }
}

/// Stage 2 vendor workspace resolver bound to real device plans (`prepare_sdpa(&desc)` /
/// `plan.workspace()`) or offline unknown reporting.
pub trait WorkspaceResolver {
    fn resolve_workspace(&self, query: &WorkspaceQuery) -> WorkspaceResolution;

    /// Detailed resolution returning both workspace bytes and the selected/attempted kernel name.
    fn resolve_workspace_detail(&self, query: &WorkspaceQuery) -> WorkspaceResolutionDetail {
        match self.resolve_workspace(query) {
            WorkspaceResolution::Resolved(workspace_bytes) => WorkspaceResolutionDetail::Resolved {
                workspace_bytes,
                kernel: None,
                scratch_dry_run_bytes: None,
            },
            WorkspaceResolution::Unknown { reason } => WorkspaceResolutionDetail::Unknown {
                reason,
                kernel: None,
                workspace_bytes: None,
            },
        }
    }
}

/// Offline resolver that reports every vendor workspace plan as explicitly unknown rather than
/// guessing zero.
#[derive(Debug, Clone, Copy, Default)]
pub struct OfflineUnknownResolver;

impl WorkspaceResolver for OfflineUnknownResolver {
    fn resolve_workspace(&self, query: &WorkspaceQuery) -> WorkspaceResolution {
        WorkspaceResolution::Unknown {
            reason: format!(
                "offline quote has no live device to prepare vendor plan `{}` for op `{}`",
                query.vendor_plan_tag, query.op_name
            ),
        }
    }
}

/// Lookup-table [`WorkspaceResolver`] mapping `vendor_plan_tag -> workspace_bytes` (for live
/// device preparation bindings and deterministic tests).
#[derive(Debug, Clone, Default)]
pub struct MapWorkspaceResolver {
    workspaces: BTreeMap<String, u64>,
}

impl MapWorkspaceResolver {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_plan(mut self, tag: impl Into<String>, workspace_bytes: u64) -> Self {
        self.workspaces.insert(tag.into(), workspace_bytes);
        self
    }
}

impl WorkspaceResolver for MapWorkspaceResolver {
    fn resolve_workspace(&self, query: &WorkspaceQuery) -> WorkspaceResolution {
        match self.workspaces.get(&query.vendor_plan_tag) {
            Some(&bytes) => WorkspaceResolution::Resolved(bytes),
            None => WorkspaceResolution::Unknown {
                reason: format!(
                    "vendor plan `{}` for op `{}` is not bound in WorkspaceResolver",
                    query.vendor_plan_tag, query.op_name
                ),
            },
        }
    }
}

/// Canonical CUDA SDPA kernel selected by [`select_cuda_sdpa_kernel`] and shared by BOTH
/// Stage-2 planning ([`DevicePrepPlan`]) and live eager execution (`Attention::forward_cuda*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SdpaKernelChoice {
    CudnnSdpa,
    CudnnSdpaCausal,
    CudnnSdpaGqa,
    CudnnSdpaExBias,
    FlashAttentionD128,
    FlashAttentionD128Causal,
    FlashAttentionFp16Acc,
    FlashAttentionBf16,
    FlashAttentionF16,
    FlashAttentionD512,
    TiledSingleHeadD512,
    Int8Mma,
    CkSageInt8Gqa,
    Int8Fp8Wgmma,
    Fp8Tcgen05,
    SolInt8,
    SolWgmma,
    SolFp8,
}

impl SdpaKernelChoice {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CudnnSdpa => "cudnn_sdpa",
            Self::CudnnSdpaCausal => "cudnn_sdpa_causal",
            Self::CudnnSdpaGqa => "cudnn_sdpa_gqa",
            Self::CudnnSdpaExBias => "cudnn_sdpa_ex_bias",
            Self::FlashAttentionD128 => "flash_attention_d128",
            Self::FlashAttentionD128Causal => "flash_attention_d128_causal",
            Self::FlashAttentionFp16Acc => "flash_attention_fp16acc",
            Self::FlashAttentionBf16 => "flash_attention_bf16",
            Self::FlashAttentionF16 => "flash_attention_f16",
            Self::FlashAttentionD512 => "flash_attention_d512",
            Self::TiledSingleHeadD512 => "tiled_single_head_d512",
            Self::Int8Mma => "int8_mma",
            Self::CkSageInt8Gqa => "ck_sage_int8_gqa",
            Self::Int8Fp8Wgmma => "int8_fp8_wgmma",
            Self::Fp8Tcgen05 => "fp8_tcgen05",
            Self::SolInt8 => "sol_int8",
            Self::SolWgmma => "sol_wgmma",
            Self::SolFp8 => "sol_fp8",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        Some(match raw {
            "cudnn_sdpa" => Self::CudnnSdpa, "cudnn_sdpa_causal" => Self::CudnnSdpaCausal, "cudnn_sdpa_gqa" => Self::CudnnSdpaGqa, "cudnn_sdpa_ex_bias" => Self::CudnnSdpaExBias, "flash_attention_d128" => Self::FlashAttentionD128, "flash_attention_d128_causal" => Self::FlashAttentionD128Causal,
            "flash_attention_fp16acc" => Self::FlashAttentionFp16Acc, "flash_attention_bf16" => Self::FlashAttentionBf16, "flash_attention_f16" => Self::FlashAttentionF16, "flash_attention_d512" => Self::FlashAttentionD512, "tiled_single_head_d512" => Self::TiledSingleHeadD512, "int8_mma" => Self::Int8Mma,
            "ck_sage_int8_gqa" => Self::CkSageInt8Gqa, "int8_fp8_wgmma" => Self::Int8Fp8Wgmma, "fp8_tcgen05" => Self::Fp8Tcgen05, "sol_int8" => Self::SolInt8, "sol_wgmma" => Self::SolWgmma, "sol_fp8" => Self::SolFp8, _ => return None,
        })
    }

    /// Whether executing this kernel requires querying/invoking cuDNN 9.
    #[inline]
    pub const fn uses_cudnn(self) -> bool {
        matches!(
            self,
            Self::CudnnSdpa | Self::CudnnSdpaCausal | Self::CudnnSdpaGqa | Self::CudnnSdpaExBias
        )
    }

    /// Whether this kernel queries the loaded CUDA sidecar's exact `ScratchArena` attention workspace.
    #[inline]
    pub const fn uses_sidecar_attn_workspace(self) -> bool {
        matches!(self, Self::Int8Mma | Self::Int8Fp8Wgmma | Self::Fp8Tcgen05 | Self::SolInt8 | Self::SolWgmma | Self::SolFp8)
    }

    /// Canonical [`crate::telemetry::DispatchSnapshot::attention_counts`] telemetry label.
    #[inline]
    pub const fn telemetry_key(self) -> &'static str {
        match self {
            Self::CudnnSdpa => "cudnn",
            Self::CudnnSdpaCausal => "cudnn-causal",
            Self::CudnnSdpaGqa | Self::CudnnSdpaExBias => "cudnn-gqa",
            Self::FlashAttentionD128 => "flash-attention",
            Self::FlashAttentionD128Causal => "flash-attention-d128-causal",
            Self::FlashAttentionFp16Acc => "fp16-accum",
            Self::FlashAttentionBf16 | Self::FlashAttentionF16 => "flash-attention-scalar",
            Self::FlashAttentionD512 => "conv-vae-sdpa",
            Self::TiledSingleHeadD512 => "tiled-single-head",
            Self::Int8Mma | Self::CkSageInt8Gqa => "int8-mma",
            Self::Int8Fp8Wgmma => "int8-fp8-wgmma",
            Self::Fp8Tcgen05 => "fp8-tcgen05",
            Self::SolInt8 => "block-sparse-int8-mma",
            Self::SolWgmma => "block-sparse-int8-fp8-wgmma",
            Self::SolFp8 => "block-sparse-fp8-tcgen05",
        }
    }
}

/// Complete shape/policy descriptor consumed by [`select_cuda_sdpa_kernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SdpaKernelDesc {
    pub b: i32,
    pub sq: i32,
    pub sk: i32,
    pub hq: i32,
    pub hkv: i32,
    pub d: i32,
    pub causal: bool,
    pub has_bias: bool,
    pub dtype: DType,
    pub backend: AttentionBackend,
    pub arch: SmArch,
    /// True when Q/K/V/O pointers are 16-byte aligned and strides are multiples of 8 elements.
    pub aligned_16b: bool,
    pub strides: [i64; 8],
    pub bias_dims: Option<[i32; 4]>,
    pub bias_dtype: Option<DType>,
}
#[inline] pub fn sdpa_packed_strides(sq: i32, sk: i32, hq: i32, hkv: i32, d: i32) -> [i64; 8] { let (dq, dkv) = (i64::from(hq) * i64::from(d), i64::from(hkv) * i64::from(d)); [i64::from(sq) * dq, dq, i64::from(sk) * dkv, dkv, i64::from(sk) * dkv, dkv, i64::from(sq) * dq, dq] }
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SdpaPlanKey { b: i32, sq: i32, sk: i32, hq: i32, hkv: i32, d: i32, causal: bool, has_bias: bool, dtype: DType, backend: AttentionBackend, aligned_16b: bool, strides: [i64; 8], bias_dims: Option<[i32; 4]>, bias_dtype: Option<DType> }
/// Stage-2 planned CUDA SDPA kernel bindings extracted from [`DevicePrepPlan`] (`B1`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlannedSdpaBindings { by_key: HashMap<SdpaPlanKey, SdpaKernelChoice>, planned_kernel_counts: BTreeMap<String, usize> }
impl PlannedSdpaBindings {
    pub fn from_plan(plan: &DevicePrepPlan) -> Self {
        let mut by_key = HashMap::new();
        for op in &plan.resolved_vendor_ops {
            if let Ok(ParsedVendorPlanTag::Sdpa { b, sq, sk, hq, hkv, d, causal, has_bias, dtype, backend, aligned_16b, strides, bias_dims, bias_dtype, .. }) = parse_vendor_plan_tag(&op.descriptor)
                && let Some(c) = SdpaKernelChoice::parse(&op.kernel) { by_key.insert(SdpaPlanKey { b, sq, sk, hq, hkv, d, causal, has_bias, dtype, backend, aligned_16b, strides, bias_dims, bias_dtype }, c); }
        }
        Self { by_key, planned_kernel_counts: plan.planned_kernel_counts.clone() }
    }
    #[inline] pub fn lookup(&self, d: &SdpaKernelDesc) -> Option<SdpaKernelChoice> { self.by_key.get(&SdpaPlanKey { b: d.b, sq: d.sq, sk: d.sk, hq: d.hq, hkv: d.hkv, d: d.d, causal: d.causal, has_bias: d.has_bias, dtype: d.dtype, backend: d.backend, aligned_16b: d.aligned_16b, strides: d.strides, bias_dims: d.bias_dims, bias_dtype: d.bias_dtype }).copied() }
    #[inline] pub fn is_empty(&self) -> bool { self.by_key.is_empty() && self.planned_kernel_counts.is_empty() }
    #[inline] pub fn planned_kernel_counts(&self) -> &BTreeMap<String, usize> { &self.planned_kernel_counts }
}

/// Loaded CUDA sidecar + cuDNN capability flags consumed by [`select_cuda_sdpa_kernel`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudaSdpaCaps {
    pub cudnn_sdpa: bool,
    pub cudnn_sdpa_causal: bool,
    pub flash_d128_causal: bool,
    pub flash_fp16acc: bool,
    pub row_softmax_bf16: bool,
    pub row_softmax_f16: bool,
    pub conv_vae_sdpa: bool,
    pub attn_fwd: bool,
    pub int8_attn: bool,
    pub sol_attn: bool,
    pub ck_sage_int8: bool,
}

impl CudaSdpaCaps {
    /// Full sidecar capability preset for `(arch, cudnn_available)`.
    pub const fn for_arch(arch: SmArch, cudnn_available: bool) -> Self {
        let has_int8 = arch.spec().has_int8_tc;
        Self {
            cudnn_sdpa: cudnn_available,
            cudnn_sdpa_causal: cudnn_available,
            flash_d128_causal: true,
            flash_fp16acc: true,
            row_softmax_bf16: true,
            row_softmax_f16: true,
            conv_vae_sdpa: true,
            attn_fwd: true,
            int8_attn: has_int8,
            sol_attn: has_int8,
            ck_sage_int8: has_int8,
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn from_ops(ops: &crate::cuda_ffi::StrassenKernelOps, has_conv_vae: bool) -> Self {
        Self {
            cudnn_sdpa: ops.cudnn_sdpa_available(),
            cudnn_sdpa_causal: ops.cudnn_sdpa_causal_available(),
            flash_d128_causal: ops.has_flash_sdpa_d128_causal(),
            flash_fp16acc: ops.has_flash_sdpa_bf16_fp16acc(),
            row_softmax_bf16: ops.has_row_softmax_bf16(),
            row_softmax_f16: ops.has_row_softmax_f16(),
            conv_vae_sdpa: has_conv_vae,
            attn_fwd: ops.has_attn_fwd(),
            int8_attn: ops.has_int8_attn(),
            sol_attn: ops.has_sol_attn(),
            ck_sage_int8: ops.has_ck_sage_int8_attn(),
        }
    }
}

/// Deterministic native CUDA fallback when a cuDNN kernel is selected and declines (`Ok(None)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectedCudaSdpaFallback {
    pub kernel: SdpaKernelChoice,
    pub workspace_bytes: u64,
}

/// Single-source-of-truth CUDA SDPA selection result shared by Stage-2 planning and eager run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectedCudaSdpaKernel {
    pub kernel: SdpaKernelChoice,
    /// Deterministic extra device workspace bytes for native kernels (`None` when
    /// `kernel.uses_cudnn()` because cuDNN must be queried for workspace bytes).
    pub workspace_bytes: Option<u64>,
    /// Deterministic native fallback `(kernel, workspace_bytes)` to rebind to if cuDNN declines
    /// with `CUDA_ERROR_NOT_SUPPORTED` (`None` = fail closed).
    pub fallback: Option<SelectedCudaSdpaFallback>,
}

/// Single shared table-shaped CUDA SDPA kernel-selection function used by BOTH Stage-2 planning
/// ([`CudaWorkspaceResolver`]) AND eager execution (`Attention::forward_cuda*`).
pub fn select_cuda_sdpa_kernel(
    desc: &SdpaKernelDesc,
    caps: &CudaSdpaCaps,
) -> std::result::Result<SelectedCudaSdpaKernel, String> {
    if desc.b <= 0 || desc.sq <= 0 || desc.sk <= 0 || desc.hq <= 0 || desc.hkv <= 0 || desc.d <= 0 || desc.hq % desc.hkv != 0 {
        return Err("invalid SDPA dims".into());
    }
    if desc.causal && desc.sq > desc.sk {
        return Err(format!(
            "CUDA bottom-right causal SDPA requires seq_q <= seq_k (got seq_q={}, seq_k={})",
            desc.sq, desc.sk
        ));
    }
    if !matches!(desc.dtype, DType::Bf16 | DType::Fp16) {
        return Err(format!("CUDA SDPA requires bf16 or fp16, got `{}`", desc.dtype));
    }
    let elem = desc.dtype.byte_size() as u64;
    let gqa_expand_ws = if desc.hq != desc.hkv {
        (desc.b as u64)
            .checked_mul(desc.sk as u64)
            .and_then(|v| v.checked_mul(desc.hq as u64))
            .and_then(|v| v.checked_mul(desc.d as u64))
            .and_then(|v| v.checked_mul(elem))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "CUDA GQA SDPA K/V expansion workspace overflow".to_owned())?
    } else {
        0
    };

    let native_fallback = if desc.has_bias || desc.d > 512 {
        None
    } else if desc.causal {
        if desc.dtype == DType::Bf16 && desc.d == 128 && desc.aligned_16b && caps.flash_d128_causal {
            Some(SelectedCudaSdpaFallback {
                kernel: SdpaKernelChoice::FlashAttentionD128Causal,
                workspace_bytes: gqa_expand_ws,
            })
        } else {
            None
        }
    } else if desc.d > 256 {
        let has_row_sm = if desc.dtype == DType::Bf16 { caps.row_softmax_bf16 } else { caps.row_softmax_f16 };
        if crate::v1::nn::attention::should_use_tiled_single_head_sdpa(
            desc.hq as usize, desc.hkv as usize, desc.d as usize, false, has_row_sm,
        ) {
            let ws = (desc.sq as u64)
                .min(2048)
                .checked_mul(desc.sk as u64)
                .and_then(|v| v.checked_mul(elem))
                .ok_or_else(|| "CUDA tiled single-head SDPA workspace overflow".to_owned())?;
            Some(SelectedCudaSdpaFallback { kernel: SdpaKernelChoice::TiledSingleHeadD512, workspace_bytes: ws })
        } else if caps.conv_vae_sdpa {
            Some(SelectedCudaSdpaFallback { kernel: SdpaKernelChoice::FlashAttentionD512, workspace_bytes: gqa_expand_ws })
        } else {
            None
        }
    } else if desc.dtype == DType::Fp16 {
        Some(SelectedCudaSdpaFallback { kernel: SdpaKernelChoice::FlashAttentionF16, workspace_bytes: gqa_expand_ws })
    } else if desc.d == 128 && desc.aligned_16b {
        Some(SelectedCudaSdpaFallback { kernel: SdpaKernelChoice::FlashAttentionD128, workspace_bytes: gqa_expand_ws })
    } else {
        Some(SelectedCudaSdpaFallback { kernel: SdpaKernelChoice::FlashAttentionBf16, workspace_bytes: gqa_expand_ws })
    };

    // Row 1: additive row_bias strictly requires cuDNN 9 Composite Flash SDPA (no native fallback).
    if desc.has_bias {
        if !caps.cudnn_sdpa {
            return Err("CUDA SDPA with row_bias requires cuDNN 9 Composite Flash SDPA (cuDNN not loaded)".into());
        }
        if !desc.aligned_16b {
            return Err("CUDA SDPA with row_bias requires 16-byte alignment and strides multiple of 8".into());
        }
        return Ok(SelectedCudaSdpaKernel {
            kernel: SdpaKernelChoice::CudnnSdpaExBias,
            workspace_bytes: None,
            fallback: None,
        });
    }

    // Row 2: large head_dim (257..=512) always runs native tiled / conv_vae SDPA (never queries cuDNN).
    if desc.d > 256 {
        if desc.causal {
            return Err(format!("CUDA causal SDPA requires head_dim <= 256, got {}", desc.d));
        }
        let fb = native_fallback.ok_or_else(|| {
            format!("CUDA SDPA head_dim={} (>256) requires d <= 512 and native tiled/conv_vae SDPA", desc.d)
        })?;
        return Ok(SelectedCudaSdpaKernel {
            kernel: fb.kernel,
            workspace_bytes: Some(fb.workspace_bytes),
            fallback: None,
        });
    }

    let (cudnn_ok, cudnn_causal_ok) = (caps.cudnn_sdpa && desc.aligned_16b, caps.cudnn_sdpa_causal && desc.aligned_16b);

    // Row 3: FP16 unbiased (d <= 256).
    if desc.dtype == DType::Fp16 {
        if desc.hq != desc.hkv && (!desc.causal || desc.sq <= desc.sk) && cudnn_ok
            && desc.backend != AttentionBackend::FlashAttention
        {
            return Ok(SelectedCudaSdpaKernel {
                kernel: SdpaKernelChoice::CudnnSdpaGqa,
                workspace_bytes: None,
                fallback: native_fallback,
            });
        }
        if desc.causal {
            if !cudnn_causal_ok {
                return Err(if !caps.cudnn_sdpa_causal {
                    "CUDA FP16 causal SDPA requires cuDNN 9 (cuDNN not loaded)".into()
                } else {
                    "CUDA FP16 causal SDPA requires 16-byte alignment and strides multiple of 8".into()
                });
            }
            return Ok(SelectedCudaSdpaKernel {
                kernel: SdpaKernelChoice::CudnnSdpaCausal,
                workspace_bytes: None,
                fallback: None,
            });
        }
        if cudnn_ok && desc.backend != AttentionBackend::FlashAttention {
            return Ok(SelectedCudaSdpaKernel {
                kernel: SdpaKernelChoice::CudnnSdpa,
                workspace_bytes: None,
                fallback: native_fallback,
            });
        }
        let fb = native_fallback.ok_or_else(|| "CUDA FP16 SDPA has no native kernel".to_owned())?;
        return Ok(SelectedCudaSdpaKernel {
            kernel: fb.kernel,
            workspace_bytes: Some(fb.workspace_bytes),
            fallback: None,
        });
    }

    // Row 4: BF16 unbiased (d <= 256).
    let (hq_u, hkv_u, d_u, sq_u, sk_u) = (desc.hq as usize, desc.hkv as usize, desc.d as usize, desc.sq as usize, desc.sk as usize);
    if crate::v1::nn::attention::should_try_native_cudnn_gqa(
        hq_u, hkv_u, d_u, sq_u, sk_u, desc.causal, desc.backend, cudnn_ok,
    ) {
        return Ok(SelectedCudaSdpaKernel {
            kernel: SdpaKernelChoice::CudnnSdpaGqa,
            workspace_bytes: None,
            fallback: native_fallback,
        });
    }

    if desc.causal {
        if crate::v1::nn::attention::use_cudnn_for_dense_sdpa(
            desc.backend, desc.arch, d_u, cudnn_causal_ok,
        ) {
            return Ok(SelectedCudaSdpaKernel {
                kernel: SdpaKernelChoice::CudnnSdpaCausal,
                workspace_bytes: None,
                fallback: native_fallback,
            });
        }
        if let Some(fb) = native_fallback {
            return Ok(SelectedCudaSdpaKernel {
                kernel: fb.kernel,
                workspace_bytes: Some(fb.workspace_bytes),
                fallback: None,
            });
        }
        if desc.backend != AttentionBackend::FlashAttention && cudnn_causal_ok {
            return Ok(SelectedCudaSdpaKernel {
                kernel: SdpaKernelChoice::CudnnSdpaCausal,
                workspace_bytes: None,
                fallback: None,
            });
        }
        let cause = if !desc.aligned_16b { "16-byte alignment / stride multiple of 8" } else if !caps.cudnn_sdpa_causal { "cuDNN not loaded" } else { "cuDNN causal or d=128 flash" };
        return Err(format!("CUDA causal BF16 SDPA (d={}) unsupported ({cause})", desc.d));
    }

    // Non-causal BF16 compact GQA INT8 (never queries cuDNN; scratch budgeted in dry_run_attn_workspace_bytes).
    if desc.hq > desc.hkv
        && desc.backend == AttentionBackend::Int8Mma
        && caps.ck_sage_int8
        && desc.arch.spec().has_int8_tc
        && matches!(desc.d, 64 | 128 | 256)
    {
        return Ok(SelectedCudaSdpaKernel {
            kernel: SdpaKernelChoice::CkSageInt8Gqa,
            workspace_bytes: Some(0),
            fallback: None,
        });
    }

    // Non-causal BF16 Category-B quantized / block-sparse kernels (never query cuDNN).
    let cat_b = match desc.backend {
        AttentionBackend::Int8Mma
            if desc.arch.spec().has_int8_tc
                && ((desc.d == 128 && (caps.attn_fwd || caps.int8_attn))
                    || (matches!(desc.d, 64 | 256) && caps.ck_sage_int8 && caps.attn_fwd)) =>
        {
            Some(SdpaKernelChoice::Int8Mma)
        }
        AttentionBackend::Int8Fp8Wgmma
            if desc.arch.spec().has_wgmma && desc.d == 128 && caps.attn_fwd =>
        {
            Some(SdpaKernelChoice::Int8Fp8Wgmma)
        }
        AttentionBackend::Fp8Tcgen05
            if desc.arch.spec().has_tcgen05 && desc.d == 128 && caps.attn_fwd =>
        {
            Some(SdpaKernelChoice::Fp8Tcgen05)
        }
        AttentionBackend::BlockSparseInt8Mma
            if desc.arch.spec().has_int8_tc
                && desc.b == 1
                && desc.sq == desc.sk
                && desc.d == 128
                && (caps.attn_fwd || caps.sol_attn) =>
        {
            Some(SdpaKernelChoice::SolInt8)
        }
        AttentionBackend::BlockSparseInt8Fp8Wgmma
            if desc.arch.spec().has_wgmma
                && desc.b == 1
                && desc.sq == desc.sk
                && desc.d == 128
                && caps.attn_fwd =>
        {
            Some(SdpaKernelChoice::SolWgmma)
        }
        AttentionBackend::BlockSparseFp8Tcgen05
            if desc.arch.spec().has_tcgen05
                && desc.b == 1
                && desc.sq == desc.sk
                && desc.d == 128
                && caps.attn_fwd =>
        {
            Some(SdpaKernelChoice::SolFp8)
        }
        _ => None,
    };
    if let Some(kernel) = cat_b {
        return Ok(SelectedCudaSdpaKernel {
            kernel,
            workspace_bytes: Some(gqa_expand_ws),
            fallback: None,
        });
    }

    // Consumer GeForce FP16-accum FlashAttention-2 (never queries cuDNN).
    if desc.aligned_16b
        && crate::v1::nn::attention::should_use_fp16_accum_sdpa(
            desc.arch, d_u, false, false, desc.backend, caps.flash_fp16acc,
        )
    {
        return Ok(SelectedCudaSdpaKernel {
            kernel: SdpaKernelChoice::FlashAttentionFp16Acc,
            workspace_bytes: Some(gqa_expand_ws),
            fallback: None,
        });
    }

    // Dense BF16 cuDNN vs native FlashAttention.
    if crate::v1::nn::attention::use_cudnn_for_dense_sdpa(
        desc.backend, desc.arch, d_u, cudnn_ok,
    ) {
        return Ok(SelectedCudaSdpaKernel {
            kernel: SdpaKernelChoice::CudnnSdpa,
            workspace_bytes: None,
            fallback: native_fallback,
        });
    }
    let fb = native_fallback.ok_or_else(|| {
        format!("no native CUDA BF16 SDPA kernel for head_dim={}", desc.d)
    })?;
    Ok(SelectedCudaSdpaKernel {
        kernel: fb.kernel,
        workspace_bytes: Some(fb.workspace_bytes),
        fallback: None,
    })
}

pub fn resolve_planned_or_select_cuda_sdpa_kernel(planned: Option<&PlannedSdpaBindings>, desc: &SdpaKernelDesc, caps: &CudaSdpaCaps) -> std::result::Result<SelectedCudaSdpaKernel, String> {
    let selected = select_cuda_sdpa_kernel(desc, caps)?;
    let Some(bound) = planned.and_then(|p| p.lookup(desc)).filter(|&k| k != selected.kernel) else { return Ok(selected); };
    let ws = if bound.uses_cudnn() { None } else { selected.fallback.filter(|fb| fb.kernel == bound).map_or(selected.workspace_bytes, |fb| Some(fb.workspace_bytes)) };
    Ok(SelectedCudaSdpaKernel { kernel: bound, workspace_bytes: ws, fallback: bound.uses_cudnn().then_some(selected.fallback).flatten() })
}
pub fn select_cat_b_decline_kernel(desc: &SdpaKernelDesc, caps: &CudaSdpaCaps) -> std::result::Result<SelectedCudaSdpaKernel, String> {
    select_cuda_sdpa_kernel(&SdpaKernelDesc { hkv: desc.hq, backend: AttentionBackend::FlashAttention, ..*desc }, caps)
}

/// Parsed descriptor for `sdpa:` / `conv2d:` / `conv3d:` `vendor_plan_tag` strings emitted by
/// `StepCtx` dry runs (`#5083`) and resolved by [`CudaWorkspaceResolver`] / [`MetalWorkspaceResolver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParsedVendorPlanTag {
    Sdpa {
        b: i32,
        sq: i32,
        sk: i32,
        hq: i32,
        hkv: i32,
        d: i32,
        causal: bool,
        has_bias: bool,
        dtype: DType,
        backend: AttentionBackend,
        arch: Option<SmArch>,
        bias_dims: Option<[i32; 4]>,
        bias_dtype: Option<DType>,
        /// `[q_bs, q_s, k_bs, k_s, v_bs, v_s, o_bs, o_s]`
        strides: [i64; 8],
        aligned_16b: bool,
    },
    Conv2d {
        n: i32, ci: i32, hi: i32, wi: i32, co: i32, kh: i32, kw: i32,
        sh: i32, sw: i32, ph: i32, pw: i32, dh: i32, dw: i32, groups: i32, is_nhwc: bool, dtype: DType,
    },
    Conv3d {
        n: i32, ci: i32, ti: i32, hi: i32, wi: i32, co: i32, kt: i32, kh: i32, kw: i32,
        st: i32, sh: i32, sw: i32, ptl: i32, ptr: i32, ph: i32, pw: i32,
        dlt: i32, dlh: i32, dlw: i32, dtype: DType, is_ndhwc: bool,
    },
}

fn parse_plan_sdpa_backend(raw: &str) -> std::result::Result<AttentionBackend, String> {
    match raw {
        "auto" => Ok(AttentionBackend::Auto),
        "cudnn" => Ok(AttentionBackend::Cudnn),
        "flash-attention" | "fa2" => Ok(AttentionBackend::FlashAttention),
        "fp16-accum" | "fp16acc" => Ok(AttentionBackend::Fp16Accum),
        "int8-mma" | "int8" => Ok(AttentionBackend::Int8Mma),
        "int8-fp8-wgmma" | "sage2-fp8" => Ok(AttentionBackend::Int8Fp8Wgmma),
        "fp8-tcgen05" => Ok(AttentionBackend::Fp8Tcgen05),
        "block-sparse-int8-mma" | "sol-int8" => Ok(AttentionBackend::BlockSparseInt8Mma),
        "block-sparse-int8-fp8-wgmma" | "sol-wgmma" => Ok(AttentionBackend::BlockSparseInt8Fp8Wgmma),
        "block-sparse-fp8-tcgen05" | "sol-fp8" => Ok(AttentionBackend::BlockSparseFp8Tcgen05),
        other => Err(format!("invalid sdpa backend `{other}`")),
    }
}

fn parse_plan_dtype(raw: &str, kind: &str) -> std::result::Result<DType, String> {
    match raw {
        "bf16" => Ok(DType::Bf16),
        "fp16" | "f16" => Ok(DType::Fp16),
        "f32" | "fp32" => Ok(DType::F32),
        other => Err(format!("unsupported {kind} dtype `{other}`")),
    }
}

#[allow(clippy::too_many_arguments)]
fn conv2d_output_hw_checked(
    hi: i32, wi: i32, kh: i32, kw: i32, sh: i32, sw: i32, ph: i32, pw: i32, dh: i32, dw: i32,
) -> std::result::Result<(u64, u64), String> {
    if hi <= 0 || wi <= 0 || kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || ph < 0 || pw < 0 || dh <= 0 || dw <= 0 {
        return Err("non-positive conv2d geometry or negative padding".into());
    }
    let (hi, wi, kh, kw, sh, sw, ph, pw, dh, dw) = (
        hi as u64, wi as u64, kh as u64, kw as u64, sh as u64, sw as u64, ph as u64, pw as u64, dh as u64, dw as u64,
    );
    let eff_kh = dh.checked_mul(kh - 1).and_then(|v| v.checked_add(1)).ok_or("conv2d eff_kh overflow")?;
    let eff_kw = dw.checked_mul(kw - 1).and_then(|v| v.checked_add(1)).ok_or("conv2d eff_kw overflow")?;
    let h_num = hi.checked_add(ph.checked_mul(2).ok_or("conv2d pad_h overflow")?).ok_or("conv2d h_num overflow")?;
    let w_num = wi.checked_add(pw.checked_mul(2).ok_or("conv2d pad_w overflow")?).ok_or("conv2d w_num overflow")?;
    if h_num < eff_kh || w_num < eff_kw {
        return Err(format!("conv2d kernel ({eff_kh}x{eff_kw}) exceeds padded input ({h_num}x{w_num})"));
    }
    Ok(((h_num - eff_kh) / sh + 1, (w_num - eff_kw) / sw + 1))
}

pub(crate) fn parse_vendor_plan_tag(tag: &str) -> std::result::Result<ParsedVendorPlanTag, String> {
    let (kind, body) = tag.split_once(':').ok_or_else(|| format!("missing `<kind>:` prefix in `{tag}`"))?;
    let mut kv: BTreeMap<&str, &str> = BTreeMap::new();
    for pair in body.split(',').filter(|s| !s.is_empty()) {
        let (k, v) = pair.split_once('=').ok_or_else(|| format!("malformed `{pair}` in `{tag}`"))?;
        if kv.insert(k, v).is_some() { return Err(format!("duplicate key `{k}` in `{tag}`")); }
    }
    let req = |k: &str| kv.get(k).copied().ok_or_else(|| format!("missing `{k}` in `{tag}`"));
    let r_i32 = |k: &str| req(k)?.parse::<i32>().map_err(|_| format!("invalid int `{k}` in `{tag}`"));
    let o_i32 = |k: &str, def: i32| kv.get(k).map_or(Ok(def), |v| v.parse::<i32>().map_err(|_| format!("invalid int `{k}`")));
    match kind {
        "sdpa" => {
            let (b, sq, sk, hq, hkv, d) = (r_i32("b")?, r_i32("sq")?, r_i32("sk")?, r_i32("hq")?, r_i32("hkv")?, r_i32("d")?);
            if b <= 0 || sq <= 0 || sk <= 0 || hq <= 0 || hkv <= 0 || d <= 0 || hq % hkv != 0 {
                return Err(format!("invalid sdpa dims in `{tag}`"));
            }
            let causal = match req("causal")? { "0" => false, "1" => true, o => return Err(format!("invalid causal `{o}`")) };
            let has_bias = match kv.get("bias").copied() {
                None | Some("0") => false,
                Some("1") => true,
                Some(o) => return Err(format!("invalid bias `{o}`")),
            };
            let backend = match kv.get("backend").copied() {
                None => AttentionBackend::Auto,
                Some(raw) => parse_plan_sdpa_backend(raw)?,
            };
            let arch = match kv.get("arch").copied() {
                None => None,
                Some(raw) => Some(SmArch::parse(raw).map_err(|e| e.to_string())?),
            };
            let dtype = parse_plan_dtype(req("dtype")?, "sdpa")?;
            let p_shape = kv.get("bias_shape").copied().map(|raw| {
                let p: Vec<i32> = raw.split('x').map(|s| s.parse::<i32>().map_err(|_| format!("invalid bias_shape `{raw}`"))).collect::<std::result::Result<_, _>>()?;
                if p.len() != 4 || p[0] <= 0 || p[1] <= 0 || p[2] <= 0 || p[3] != sk || (p[0] != 1 && p[0] != b) || (p[1] != 1 && p[1] != hq) || (p[2] != 1 && p[2] != sq) { return Err(format!("invalid bias_shape `{raw}` in `{tag}`")); }
                Ok([p[0], p[1], p[2], p[3]])
            }).transpose()?;
            let p_bdt = kv.get("bias_dtype").copied().map(|raw| {
                let dt = parse_plan_dtype(raw, "sdpa bias")?;
                if dt != DType::F32 && dt != dtype { return Err(format!("invalid bias_dtype `{raw}` in `{tag}`")); }
                Ok(dt)
            }).transpose()?;
            if kv.get("bias").copied() == Some("0") && (p_shape.is_some() || p_bdt.is_some()) { return Err(format!("conflicting bias=0 in `{tag}`")); }
            let has_bias = has_bias || p_shape.is_some() || p_bdt.is_some();
            let (bias_dims, bias_dtype) = (has_bias.then(|| p_shape.unwrap_or([1, 1, 1, sk])), has_bias.then(|| p_bdt.unwrap_or(dtype)));
            let o64 = |k: &str, def: i64| kv.get(k).map_or(Ok(def), |v| v.parse::<i64>().map_err(|_| format!("invalid int `{k}`")));
            let (dq, dkv) = (i64::from(hq) * i64::from(d), i64::from(hkv) * i64::from(d));
            let (qs, ks, vs, os) = (o64("qs", dq)?, o64("ks", dkv)?, o64("vs", dkv)?, o64("os", dq)?);
            let strides = [o64("qbs", i64::from(sq) * qs)?, qs, o64("kbs", i64::from(sk) * ks)?, ks, o64("vbs", i64::from(sk) * vs)?, vs, o64("obs", i64::from(sq) * os)?, os];
            if qs <= 0 || ks <= 0 || vs <= 0 || os <= 0 || strides[0] < 0 || strides[2] < 0 || strides[4] < 0 || strides[6] < 0 { return Err(format!("invalid sdpa strides in `{tag}`")); }
            let align16 = match kv.get("align16").copied() { None | Some("1") => true, Some("0") => false, Some(o) => return Err(format!("invalid align16 `{o}`")) };
            let aligned_16b = align16 && (strides.iter().fold(0i64, |a, &x| a | x) & 7) == 0;
            Ok(ParsedVendorPlanTag::Sdpa { b, sq, sk, hq, hkv, d, causal, has_bias, dtype, backend, arch, bias_dims, bias_dtype, strides, aligned_16b })
        }
        "conv2d" => {
            let is_nhwc = match req("layout")? { "nhwc" => true, "nchw" => false, o => return Err(format!("invalid layout `{o}`")) };
            let dtype = parse_plan_dtype(req("dtype")?, "conv2d")?;
            let (n, ci, hi, wi, co, kh, kw) = (r_i32("n")?, r_i32("ci")?, r_i32("hi")?, r_i32("wi")?, r_i32("co")?, r_i32("kh")?, r_i32("kw")?);
            let (sh, sw, ph, pw, dh, dw, groups) = (r_i32("sh")?, r_i32("sw")?, r_i32("ph")?, r_i32("pw")?, r_i32("dh")?, r_i32("dw")?, r_i32("g")?);
            if n <= 0 || ci <= 0 || co <= 0 || groups <= 0 || ci % groups != 0 || co % groups != 0 {
                return Err(format!("invalid conv2d channels/groups in `{tag}`"));
            }
            conv2d_output_hw_checked(hi, wi, kh, kw, sh, sw, ph, pw, dh, dw)?;
            Ok(ParsedVendorPlanTag::Conv2d { n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw, groups, is_nhwc, dtype })
        }
        "conv3d" => {
            let is_ndhwc = match req("layout")? { "ndhwc" => true, "ncdhw" => false, o => return Err(format!("invalid layout `{o}`")) };
            let dtype = parse_plan_dtype(req("dtype")?, "conv3d")?;
            let (n, ci, ti, hi, wi, co) = (r_i32("n")?, r_i32("ci")?, r_i32("ti")?, r_i32("hi")?, r_i32("wi")?, r_i32("co")?);
            let (kt, kh, kw, st, sh, sw) = (r_i32("kt")?, r_i32("kh")?, r_i32("kw")?, r_i32("st")?, r_i32("sh")?, r_i32("sw")?);
            let (ptl, ptr, ph, pw) = (r_i32("ptl")?, r_i32("ptr")?, r_i32("ph")?, r_i32("pw")?);
            let (dlt, dlh, dlw) = (o_i32("dlt", 1)?, o_i32("dlh", 1)?, o_i32("dlw", 1)?);
            if n <= 0 || ci <= 0 || ti <= 0 || hi <= 0 || wi <= 0 || co <= 0 || kt <= 0 || kh <= 0 || kw <= 0
                || st <= 0 || sh <= 0 || sw <= 0 || ptl < 0 || ptr < 0 || ph < 0 || pw < 0 || dlt <= 0 || dlh <= 0 || dlw <= 0
            {
                return Err(format!("invalid conv3d dims in `{tag}`"));
            }
            Ok(ParsedVendorPlanTag::Conv3d { n, ci, ti, hi, wi, co, kt, kh, kw, st, sh, sw, ptl, ptr, ph, pw, dlt, dlh, dlw, dtype, is_ndhwc })
        }
        other => Err(format!("unknown vendor plan kind `{other}`")),
    }
}

const CONV_IM2COL_SUBBUF_ALIGN: u64 = 256;

/// Exact strip-tiled FP32 `im2col` minimum scratch `(min_col, min_out)` matching
/// `cuda_ffi::conv2d_f32_im2col_min_scratch_bytes` for one output row strip.
pub(crate) fn conv2d_f32_im2col_fallback_scratch(
    n: u64, ci_g: u64, co_g: u64, kh: u64, kw: u64, w_out: u64,
) -> std::result::Result<(u64, u64), String> {
    let k_dim = ci_g.checked_mul(kh).and_then(|v| v.checked_mul(kw)).ok_or("conv2d_f32 k_dim overflow")?;
    let min_col = n.checked_mul(w_out).and_then(|v| v.checked_mul(k_dim)).and_then(|v| v.checked_mul(4)).ok_or("conv2d_f32 im2col overflow")?;
    let min_out = n.checked_mul(w_out).and_then(|v| v.checked_mul(co_g)).and_then(|v| v.checked_mul(4)).ok_or("conv2d_f32 out overflow")?;
    Ok((min_col, min_out))
}

/// Exact strip-tiled BF16/FP16 `im2col` minimum scratch `(min_col, min_out)` matching
/// `cuda_ffi::conv2d_im2col_min_scratch_bytes` (including 8-aligned sub-buffers).
pub(crate) fn conv2d_f16_im2col_fallback_scratch(
    n: u64, ci_g: u64, co_g: u64, kh: u64, kw: u64, w_out: u64,
) -> std::result::Result<(u64, u64), String> {
    let k_dim = ci_g.checked_mul(kh).and_then(|v| v.checked_mul(kw)).ok_or("conv2d k_dim overflow")?;
    let k_pad = k_dim.next_multiple_of(8);
    let n_pad = co_g.next_multiple_of(8);
    let raw_col_row = n.checked_mul(w_out).and_then(|v| v.checked_mul(k_dim)).and_then(|v| v.checked_mul(2)).ok_or("conv2d im2col row overflow")?;
    let pad_col_row = n.checked_mul(w_out).and_then(|v| v.checked_mul(k_pad)).and_then(|v| v.checked_mul(2)).ok_or("conv2d pad col overflow")?;
    let packed_out_row = n.checked_mul(w_out).and_then(|v| v.checked_mul(co_g)).and_then(|v| v.checked_mul(2)).ok_or("conv2d out row overflow")?;
    let pad_out_row = n.checked_mul(w_out).and_then(|v| v.checked_mul(n_pad)).and_then(|v| v.checked_mul(2)).ok_or("conv2d pad out overflow")?;
    let (needs_k_pad, needs_n_pad) = (k_pad != k_dim, n_pad != co_g);
    let min_col = if needs_k_pad || needs_n_pad {
        let w_pad = n_pad.checked_mul(k_pad).and_then(|v| v.checked_mul(2)).ok_or("conv2d w_pad overflow")?;
        let w_pad_aligned = w_pad.checked_add(CONV_IM2COL_SUBBUF_ALIGN - 1).map(|v| v & !(CONV_IM2COL_SUBBUF_ALIGN - 1)).ok_or("conv2d w_pad align overflow")?;
        if needs_k_pad {
            w_pad_aligned.checked_add(raw_col_row).and_then(|v| v.checked_add(pad_col_row)).and_then(|v| v.checked_add(CONV_IM2COL_SUBBUF_ALIGN)).ok_or("conv2d pad im2col overflow")?
        } else {
            w_pad_aligned.checked_add(raw_col_row).ok_or("conv2d im2col scratch overflow")?
        }
    } else {
        raw_col_row
    };
    let min_out = if needs_n_pad {
        pad_out_row.checked_add(packed_out_row).and_then(|v| v.checked_add(CONV_IM2COL_SUBBUF_ALIGN)).ok_or("conv2d pad out scratch overflow")?
    } else {
        packed_out_row
    };
    Ok((min_col, min_out))
}

/// Deterministic CUDA fallback workspace bytes for `Conv2d` (`depthwise_conv2d`, FP32 strip-tiled
/// `im2col + cuBLASLt`, or BF16/FP16 `im2col` fallback when cuDNN declines, `d1-tape-verifier.md` N3).
pub(crate) fn cuda_conv2d_fallback_workspace_bytes(tag: &ParsedVendorPlanTag) -> std::result::Result<u64, String> {
    let &ParsedVendorPlanTag::Conv2d { n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw, groups, is_nhwc, dtype } = tag else {
        return Err("expected Conv2d tag".into());
    };
    let (h_out, w_out) = conv2d_output_hw_checked(hi, wi, kh, kw, sh, sw, ph, pw, dh, dw)?;
    let (n, ci, hi, wi, co, kh, kw, groups) = (n as u64, ci as u64, hi as u64, wi as u64, co as u64, kh as u64, kw as u64, groups as u64);
    let elem = dtype.byte_size() as u64;
    let x_bytes = n.checked_mul(ci).and_then(|v| v.checked_mul(hi)).and_then(|v| v.checked_mul(wi)).and_then(|v| v.checked_mul(elem)).ok_or("conv2d x_bytes overflow")?;
    let y_bytes = n.checked_mul(co).and_then(|v| v.checked_mul(h_out)).and_then(|v| v.checked_mul(w_out)).and_then(|v| v.checked_mul(elem)).ok_or("conv2d y_bytes overflow")?;

    // Live CUDA depthwise conv runs `StrassenConvVaeOps::depthwise_conv2d` directly (0 im2col scratch).
    if groups > 1 && groups == ci && groups == co {
        return Ok(if is_nhwc { x_bytes.saturating_add(y_bytes) } else { 0 });
    }
    let (ci_g, co_g) = (ci / groups, co / groups);
    match dtype {
        DType::F32 => {
            let (min_col, min_out) = conv2d_f32_im2col_fallback_scratch(n, ci_g, co_g, kh, kw, w_out)?;
            let mut ws = min_col.checked_add(min_out).ok_or("conv2d_f32 scratch sum overflow")?;
            if is_nhwc {
                // `forward_cuda` F32 NHWC allocates `x_nchw` + `y_nchw` + `y_nhwc`.
                ws = ws.saturating_add(x_bytes).saturating_add(y_bytes.saturating_mul(2));
            }
            Ok(ws)
        }
        DType::Bf16 | DType::Fp16 => {
            let mut ws = if dh == 1 && dw == 1 {
                let (min_col, min_out) = conv2d_f16_im2col_fallback_scratch(n, ci_g, co_g, kh, kw, w_out)?;
                min_col.checked_add(min_out).ok_or("conv2d im2col scratch sum overflow")?
            } else {
                // Dilated BF16/FP16 fallback casts x/w/y to F32 + strip-tiled F32 im2col.
                let (min_col, min_out) = conv2d_f32_im2col_fallback_scratch(n, ci_g, co_g, kh, kw, w_out)?;
                let x_f32 = n.saturating_mul(ci).saturating_mul(hi).saturating_mul(wi).saturating_mul(4);
                let w_f32 = co.saturating_mul(ci_g).saturating_mul(kh).saturating_mul(kw).saturating_mul(4);
                let y_f32 = n.saturating_mul(co).saturating_mul(h_out).saturating_mul(w_out).saturating_mul(4);
                min_col.saturating_add(min_out).saturating_add(x_f32).saturating_add(w_f32).saturating_add(y_f32).saturating_add(y_bytes)
            };
            if is_nhwc {
                ws = ws.saturating_add(x_bytes).saturating_add(y_bytes);
            }
            Ok(ws)
        }
        other => Err(format!("unsupported CUDA Conv2d fallback dtype `{other}`")),
    }
}

/// Deterministic CUDA fallback workspace bytes for `Conv3d` when cuDNN declines (direct `conv3d_{f32,bf16,f16}`
/// or BF16 temporal unrolling onto strip-tiled `im2col`).
pub(crate) fn cuda_conv3d_fallback_workspace_bytes(tag: &ParsedVendorPlanTag) -> std::result::Result<u64, String> {
    let &ParsedVendorPlanTag::Conv3d { n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dlh, dlw, dtype, .. } = tag else {
        return Err("expected Conv3d tag".into());
    };
    let (_, w_out) = conv2d_output_hw_checked(hi, wi, kh, kw, sh, sw, ph, pw, dlh, dlw)?;
    match dtype {
        DType::Bf16 => {
            let (min_col, min_out) = conv2d_f16_im2col_fallback_scratch(n as u64, ci as u64, co as u64, kh as u64, kw as u64, w_out)?;
            Ok(min_col.saturating_add(min_out))
        }
        DType::F32 | DType::Fp16 => Ok(0),
        other => Err(format!("unsupported CUDA Conv3d fallback dtype `{other}`")),
    }
}

/// Deterministic Apple Metal workspace bytes for `Conv2d` matching `Conv2d::forward_metal`
/// (`im2col` matrix `[N * H_out * W_out, (C_in / g) * Kh * Kw]` plus layout transpose buffer).
pub(crate) fn metal_conv2d_workspace_bytes(tag: &ParsedVendorPlanTag) -> std::result::Result<u64, String> {
    let &ParsedVendorPlanTag::Conv2d { n, ci, hi, wi, co, kh, kw, sh, sw, ph, pw, dh, dw, groups, is_nhwc, dtype } = tag else {
        return Err("expected Conv2d tag".into());
    };
    let (h_out, w_out) = conv2d_output_hw_checked(hi, wi, kh, kw, sh, sw, ph, pw, dh, dw)?;
    let (n, ci, hi, wi, co, kh, kw, groups) = (n as u64, ci as u64, hi as u64, wi as u64, co as u64, kh as u64, kw as u64, groups as u64);
    let elem = dtype.byte_size() as u64;
    let m_rows = n.checked_mul(h_out).and_then(|v| v.checked_mul(w_out)).ok_or("metal conv2d m_rows overflow")?;
    let k_cols = (ci / groups).checked_mul(kh).and_then(|v| v.checked_mul(kw)).ok_or("metal conv2d k_cols overflow")?;
    let col_bytes = m_rows.checked_mul(k_cols).and_then(|v| v.checked_mul(elem)).ok_or("metal conv2d im2col overflow")?;
    let layout_bytes = if is_nhwc {
        n.checked_mul(ci).and_then(|v| v.checked_mul(hi)).and_then(|v| v.checked_mul(wi)).and_then(|v| v.checked_mul(elem)).ok_or("metal conv2d x_nchw overflow")?
    } else {
        m_rows.checked_mul(co).and_then(|v| v.checked_mul(elem)).ok_or("metal conv2d out_nhwc overflow")?
    };
    col_bytes.checked_add(layout_bytes).ok_or_else(|| "metal conv2d workspace overflow".into())
}

/// Shared CUDA workspace & kernel-selection decision tree used by [`CudaWorkspaceResolver`] and
/// deterministic unit tests:
/// - `conv2d:` with `dtype=f32` or `groups != 1`: resolves deterministically via Strassen's
///   `depthwise_conv2d` / strip-tiled `im2col` formula (never calls cuDNN).
/// - `conv2d:` with `bf16`/`fp16` and `groups == 1`: queries cuDNN first and falls back to
///   strip-tiled `im2col` workspace when cuDNN declines.
/// - `conv3d:`: queries cuDNN first and falls back to direct/temporal-unroll workspace on decline.
/// - `sdpa:`: runs the SINGLE shared [`select_cuda_sdpa_kernel`] table. cuDNN is queried ONLY when
///   `select_cuda_sdpa_kernel` chooses a cuDNN kernel; the 6 Category-B sidecar attention kernels
///   (`Int8Mma`, `SolInt8`, `Int8Fp8Wgmma`, `SolWgmma`, `Fp8Tcgen05`, `SolFp8`) query the loaded
///   sidecar's exact `ScratchArena` workspace (`attention_workspace_bytes` / legacy
///   `attn_sol_workspace_bytes`) plus any `gqa_expand_ws` without querying cuDNN; other native
///   kernels (`FlashAttentionFp16Acc`, `FlashAttentionD128*`, `TiledSingleHeadD512`,
///   `FlashAttentionD512`) resolve directly without querying cuDNN. On cuDNN decline (`Ok(None)`),
///   rebinds to `selected.fallback` or fails closed with the attempted kernel name and
///   `workspace=unknown`. Real cuDNN/sidecar errors (`Err`) NEVER fall back.
pub(crate) fn resolve_cuda_vendor_workspace_detail_with<F, G>(
    query: &WorkspaceQuery,
    default_arch: SmArch,
    caps: CudaSdpaCaps,
    allow_sdpa_resolution: bool,
    query_cudnn: F,
    query_sidecar_attn: G,
) -> WorkspaceResolutionDetail
where
    F: FnOnce(&ParsedVendorPlanTag) -> std::result::Result<Option<u64>, String>,
    G: FnOnce(SdpaKernelChoice, &SdpaKernelDesc) -> std::result::Result<Option<u64>, String>,
{
    let unk = |reason: String, kernel: Option<&str>| WorkspaceResolutionDetail::Unknown {
        reason,
        kernel: kernel.map(str::to_owned),
        workspace_bytes: None,
    };
    let parsed = match parse_vendor_plan_tag(&query.vendor_plan_tag) {
        Ok(p) => p,
        Err(err) => return unk(format!("invalid vendor plan `{}`: {err}", query.vendor_plan_tag), None),
    };
    match parsed {
        ParsedVendorPlanTag::Conv2d { ci, co, groups, dtype, .. } if groups != 1 || dtype == DType::F32 => {
            let k = if groups > 1 && groups == ci && groups == co { "depthwise_conv2d" } else { "conv2d_im2col_cublaslt" };
            match cuda_conv2d_fallback_workspace_bytes(&parsed) {
                Ok(workspace_bytes) => WorkspaceResolutionDetail::Resolved { workspace_bytes, kernel: Some(k.to_owned()), scratch_dry_run_bytes: None },
                Err(err) => unk(format!("CUDA Conv2d fallback workspace failed for `{}`: {err}", query.vendor_plan_tag), Some(k)),
            }
        }
        ParsedVendorPlanTag::Conv2d { .. } => match query_cudnn(&parsed) {
            Ok(Some(workspace_bytes)) => WorkspaceResolutionDetail::Resolved { workspace_bytes, kernel: Some("cudnn_conv2d".to_owned()), scratch_dry_run_bytes: None },
            Ok(None) | Err(_) => match cuda_conv2d_fallback_workspace_bytes(&parsed) {
                Ok(workspace_bytes) => WorkspaceResolutionDetail::Resolved { workspace_bytes, kernel: Some("conv2d_im2col_cublaslt".to_owned()), scratch_dry_run_bytes: None },
                Err(err) => unk(format!("CUDA Conv2d fallback workspace failed for `{}`: {err}", query.vendor_plan_tag), Some("conv2d_im2col_cublaslt")),
            },
        },
        ParsedVendorPlanTag::Conv3d { .. } => match query_cudnn(&parsed) {
            Ok(Some(workspace_bytes)) => WorkspaceResolutionDetail::Resolved { workspace_bytes, kernel: Some("cudnn_conv3d".to_owned()), scratch_dry_run_bytes: None },
            Ok(None) | Err(_) => match cuda_conv3d_fallback_workspace_bytes(&parsed) {
                Ok(workspace_bytes) => WorkspaceResolutionDetail::Resolved { workspace_bytes, kernel: Some("conv3d_native".to_owned()), scratch_dry_run_bytes: None },
                Err(err) => unk(format!("CUDA Conv3d fallback workspace failed for `{}`: {err}", query.vendor_plan_tag), Some("conv3d_native")),
            },
        },
        ParsedVendorPlanTag::Sdpa { b, sq, sk, hq, hkv, d, causal, has_bias, aligned_16b, strides, bias_dims, bias_dtype, dtype, backend, arch } => {
            if !allow_sdpa_resolution {
                return unk(
                    format!("no CUDA engine available to resolve `{}`", query.vendor_plan_tag),
                    None,
                );
            }
            let desc = SdpaKernelDesc {
                b, sq, sk, hq, hkv, d, causal, has_bias, dtype, backend,
                arch: arch.unwrap_or(default_arch),
                aligned_16b, strides, bias_dims, bias_dtype,
            };
            let selected = match select_cuda_sdpa_kernel(&desc, &caps) {
                Ok(s) => s,
                Err(err) => return unk(format!("CUDA SDPA unsupported for `{}`: {err}", query.vendor_plan_tag), None),
            };
            if selected.kernel.uses_sidecar_attn_workspace() {
                let attempted = selected.kernel.as_str();
                let gqa_expand_ws = selected.workspace_bytes.unwrap_or(0);
                let dry_run_ws = crate::v1::nn::attention::dry_run_attn_workspace_bytes(
                    desc.arch, desc.backend, desc.b as usize, desc.hq as usize, desc.hkv as usize,
                    desc.sq as usize, desc.sk as usize, desc.d as usize,
                    desc.dtype == DType::Bf16, desc.causal, desc.has_bias, false,
                ) as u64;
                return match query_sidecar_attn(selected.kernel, &desc) {
                    Ok(Some(sidecar_ws)) => WorkspaceResolutionDetail::Resolved {
                        workspace_bytes: sidecar_ws.saturating_add(gqa_expand_ws),
                        kernel: Some(attempted.to_owned()),
                        scratch_dry_run_bytes: Some(dry_run_ws),
                    },
                    Ok(None) => unk(format!("CUDA sidecar attention workspace unavailable for `{}` (`{attempted}`)", query.vendor_plan_tag), Some(attempted)),
                    Err(err) => unk(format!("CUDA sidecar attention workspace failed for `{}` (`{attempted}`): {err}", query.vendor_plan_tag), Some(attempted)),
                };
            }
            if !selected.kernel.uses_cudnn() {
                // Native SDPA scratch (GQA K/V expansion, tiled single-head scores) is allocated
                // from `StepCtx` `ScratchArena` (0 B in Stage-1 dry run), NOT vendor workspace.
                return WorkspaceResolutionDetail::Resolved {
                    workspace_bytes: selected.workspace_bytes.unwrap_or(0),
                    kernel: Some(selected.kernel.as_str().to_owned()),
                    scratch_dry_run_bytes: Some(0),
                };
            }
            let attempted = selected.kernel.as_str();
            match query_cudnn(&parsed) {
                Ok(Some(workspace_bytes)) => WorkspaceResolutionDetail::Resolved {
                    workspace_bytes,
                    kernel: Some(attempted.to_owned()),
                    scratch_dry_run_bytes: None,
                },
                Ok(None) => match selected.fallback {
                    Some(fb) => WorkspaceResolutionDetail::Resolved {
                        workspace_bytes: fb.workspace_bytes,
                        kernel: Some(fb.kernel.as_str().to_owned()),
                        scratch_dry_run_bytes: Some(0),
                    },
                    None => unk(
                        format!("cuDNN declined (unsupported) `{}` (no native CUDA fallback)", query.vendor_plan_tag),
                        Some(attempted),
                    ),
                },
                Err(err) => unk(
                    format!("transient/fatal cuDNN error for `{}`: {err}", query.vendor_plan_tag),
                    Some(attempted),
                ),
            }
        }
    }
}

/// Deterministic CUDA fallback [`WorkspaceResolver`] for tapes whose ops run strictly on
/// Strassen's non-cuDNN CUDA fallback kernels (e.g. FP32 / depthwise `Conv2d` in `upscale-dat2`
/// and `face-swap`), failing closed (`Unknown`) on `sdpa:` or any tag requiring a live CUDA Engine.
#[derive(Debug, Clone, Copy, Default)]
pub struct CudaFallbackWorkspaceResolver;

impl CudaFallbackWorkspaceResolver {
    /// Returns `true` when every `vendor_plan_tag` in `tape` is deterministically handled by
    /// Strassen's non-cuDNN CUDA fallback kernels (FP32 / grouped `conv2d:`) without needing
    /// a live cuDNN query.
    pub fn covers_tape_without_cudnn(tape: &DryRunTape) -> bool {
        let mut saw_tag = false;
        for op in &tape.ops {
            let Some(ref tag) = op.vendor_plan_tag else { continue };
            saw_tag = true;
            match parse_vendor_plan_tag(tag) {
                Ok(ParsedVendorPlanTag::Conv2d { groups, dtype, .. })
                    if groups != 1 || dtype == DType::F32 => {}
                _ => return false,
            }
        }
        saw_tag
    }
}

impl WorkspaceResolver for CudaFallbackWorkspaceResolver {
    fn resolve_workspace(&self, query: &WorkspaceQuery) -> WorkspaceResolution {
        self.resolve_workspace_detail(query).into_resolution()
    }

    fn resolve_workspace_detail(&self, query: &WorkspaceQuery) -> WorkspaceResolutionDetail {
        resolve_cuda_vendor_workspace_detail_with(query, SmArch::Sm89, CudaSdpaCaps::default(), false, |_| Ok(None), |_, _| Ok(None))
    }
}

/// Deterministic Apple Metal [`WorkspaceResolver`] (`d1-tape-verifier.md` N7): resolves Metal
/// tiled threadgroup `sdpa:` (`0 B`, `d <= 256`, unbiased, `bf16`/`fp16`/`f32`), Metal `im2col`
/// + layout `conv2d:`, and `conv3d:` without refusing valid Metal tapes via [`OfflineUnknownResolver`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MetalWorkspaceResolver;

impl WorkspaceResolver for MetalWorkspaceResolver {
    fn resolve_workspace(&self, query: &WorkspaceQuery) -> WorkspaceResolution {
        self.resolve_workspace_detail(query).into_resolution()
    }

    fn resolve_workspace_detail(&self, query: &WorkspaceQuery) -> WorkspaceResolutionDetail {
        let unk = |reason: String, kernel: Option<&str>| WorkspaceResolutionDetail::Unknown {
            reason,
            kernel: kernel.map(str::to_owned),
            workspace_bytes: None,
        };
        let parsed = match parse_vendor_plan_tag(&query.vendor_plan_tag) {
            Ok(p) => p,
            Err(err) => return unk(format!("invalid vendor plan `{}`: {err}", query.vendor_plan_tag), None),
        };
        match parsed {
            ParsedVendorPlanTag::Sdpa { d, has_bias, .. } => {
                if has_bias {
                    unk(format!("Metal SDPA does not support row_bias in `{}`", query.vendor_plan_tag), Some("metal_sdpa"))
                } else if d > 256 {
                    unk(format!("Metal SDPA supports head_dim <= 256, got {d} in `{}`", query.vendor_plan_tag), Some("metal_sdpa"))
                } else {
                    WorkspaceResolutionDetail::Resolved { workspace_bytes: 0, kernel: Some("metal_sdpa".to_owned()), scratch_dry_run_bytes: None }
                }
            }
            ParsedVendorPlanTag::Conv2d { .. } => match metal_conv2d_workspace_bytes(&parsed) {
                Ok(workspace_bytes) => WorkspaceResolutionDetail::Resolved { workspace_bytes, kernel: Some("metal_conv2d_im2col".to_owned()), scratch_dry_run_bytes: None },
                Err(err) => unk(format!("Metal Conv2d workspace calculation failed for `{}`: {err}", query.vendor_plan_tag), Some("metal_conv2d_im2col")),
            },
            ParsedVendorPlanTag::Conv3d { .. } => WorkspaceResolutionDetail::Resolved { workspace_bytes: 0, kernel: Some("metal_conv3d".to_owned()), scratch_dry_run_bytes: None },
        }
    }
}

/// Live Stage 2 [`WorkspaceResolver`] using [`select_cuda_sdpa_kernel`] and real `cudnn-frontend`
/// + loaded CUDA sidecar attention workspace queries from a live CUDA [`crate::v1::engine::Engine`]
/// with zero GPU allocation.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub struct CudaWorkspaceResolver { engine: std::sync::Arc<crate::v1::engine::Engine> }

#[cfg(feature = "cuda")]
impl CudaWorkspaceResolver {
    pub fn new(engine: &std::sync::Arc<crate::v1::engine::Engine>) -> Self { Self { engine: std::sync::Arc::clone(engine) } }
}

#[cfg(feature = "cuda")]
impl WorkspaceResolver for CudaWorkspaceResolver {
    fn resolve_workspace(&self, query: &WorkspaceQuery) -> WorkspaceResolution {
        self.resolve_workspace_detail(query).into_resolution()
    }

    fn resolve_workspace_detail(&self, query: &WorkspaceQuery) -> WorkspaceResolutionDetail {
        if !self.engine.is_cuda() {
            return WorkspaceResolutionDetail::Unknown {
                reason: format!("no CUDA engine: CudaWorkspaceResolver requires a live CUDA Engine for `{}` (op `{}`)", query.vendor_plan_tag, query.op_name),
                kernel: None,
                workspace_bytes: None,
            };
        }
        let caps = self.engine.cuda_sdpa_caps();
        resolve_cuda_vendor_workspace_detail_with(
            query,
            self.engine.arch(),
            caps,
            true,
            |parsed| self.engine.query_vendor_plan_workspace(parsed),
            |kernel, desc| self.engine.query_sidecar_attn_workspace(kernel, desc),
        )
    }
}

/// Explicit unresolved term surfaced in offline quotes and refused at live device admission.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanUnknown {
    pub op_index: Option<usize>,
    pub category: String,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub descriptor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_bytes: Option<u64>,
}

/// Per-op resolved vendor kernel and workspace provenance recorded during Stage 2 planning (`B1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedVendorOp {
    pub op_index: usize,
    pub op_name: String,
    pub descriptor: String,
    pub kernel: String,
    pub workspace_bytes: u64,
}

/// Offline quote produced from Stage 2 without requiring a live GPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfflineQuote {
    pub planned_peak_bytes_per_rank: Vec<u64>,
    pub min_known_peak_bytes: u64,
    pub unknowns: Vec<PlanUnknown>,
}

impl OfflineQuote {
    pub fn has_unknowns(&self) -> bool {
        !self.unknowns.is_empty()
    }
}

/// Physical and currently available memory capacity of one target rank at admission time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceRankCapacity {
    pub rank: usize,
    /// Total physical device VRAM capacity (`None` when unknown).
    pub total_bytes: Option<u64>,
    /// Currently usable free VRAM (`None` when unknown; `Some(0)` when exhausted/unusable).
    pub usable_bytes: Option<u64>,
}

/// Atomic reservation granted by [`DevicePrepPlan::check_admission`] across all ranks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissionReservation {
    pub reserved_bytes_per_rank: Vec<u64>,
    pub op_sequence_fingerprint: u64,
}

/// Typed device admission refusal (`cr-415`).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AdmissionError {
    #[error("rank {rank} device capacity is unknown; admission refuses unknown capacity")]
    UnknownDeviceCapacity { rank: usize },
    #[error("rank {rank} has zero usable capacity (total={total_bytes} B); admission refused")]
    ZeroUsableCapacity { rank: usize, total_bytes: u64 },
    #[error("device admission refused: plan still has {} unresolved unknown(s)", unknowns.len())]
    UnresolvedUnknowns { unknowns: Vec<PlanUnknown> },
    #[error("rank count mismatch: plan requires {plan_ranks} rank(s), got {device_ranks}")]
    RankCountMismatch {
        plan_ranks: usize,
        device_ranks: usize,
    },
    #[error(
        "rank {rank} temporarily busy: requires {required_bytes} B, usable now {usable_bytes} B (total {total_bytes} B)"
    )]
    DeviceBusy {
        rank: usize,
        required_bytes: u64,
        usable_bytes: u64,
        total_bytes: u64,
    },
    #[error(
        "rank {rank} request impossible on this device: requires {required_bytes} B > total device capacity {total_bytes} B"
    )]
    ImpossibleRequest {
        rank: usize,
        required_bytes: u64,
        total_bytes: u64,
    },
}

/// Stage 2 physical memory preparation plan derived purely from a [`DryRunTape`] and a
/// [`WorkspaceResolver`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevicePrepPlan {
    pub op_sequence_fingerprint: u64,
    pub op_count: usize,
    pub activation_peak_bytes: u64,
    pub dynamic_bound_peak_bytes: u64,
    pub transfer_peak_bytes: u64,
    pub vendor_workspace_bytes: u64,
    pub graph_cost_bytes: u64,
    pub persistent_state_bytes: u64,
    pub per_rank_total_bytes: Vec<u64>,
    pub unknowns: Vec<PlanUnknown>,
    /// Per-op resolved kernel & workspace provenance for every resolved vendor-plan op (`B1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resolved_vendor_ops: Vec<ResolvedVendorOp>,
    /// Aggregated counts of planned vendor/SDPA kernels keyed by canonical kernel name (`B1`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub planned_kernel_counts: BTreeMap<String, usize>,
}

impl DevicePrepPlan {
    /// Resolve Stage 1 [`DryRunTape`] into exact 2 MiB-page-rounded physical memory extents for
    /// `world_size` ranks (`>= 1`), tracking aliased views, transfers until fences, declared
    /// [`DynamicBound`]s, vendor workspaces, graph overhead, persistent state, and per-rank
    /// collectives.
    pub fn prepare(
        tape: &DryRunTape,
        resolver: &dyn WorkspaceResolver,
        world_size: usize,
    ) -> Self {
        let ranks = world_size.max(1);
        let op_count = tape.ops.len();
        let mut unknowns = Vec::new();
        let mut resolved_vendor_ops = Vec::new();
        let mut planned_kernel_counts: BTreeMap<String, usize> = BTreeMap::new();

        // 1. Track physical extents across op timeline (aliased views share ONE physical extent
        //    sized to the max extent within their `alias_group`, alive from first op to last
        //    release horizon).
        #[derive(Clone, Copy)]
        struct Extent {
            bytes: u64,
            start_op: usize,
            end_op: usize,
        }

        let has_arena_scratch = !tape.scratch_events.is_empty();
        let mut extents: Vec<Extent> = Vec::new();
        let mut alias_extents: BTreeMap<u64, usize> = BTreeMap::new();
        let mut vendor_workspace_peak: u64 = 0;
        let mut scratch_excess_peak: u64 = 0;
        let mut dynamic_bound_peak: u64 = tape
            .dynamic_regions
            .iter()
            .fold(0u64, |acc, r| acc.max(round_up_vmm_page(r.bound.worst_case_bytes())));

        for (idx, op) in tape.ops.iter().enumerate() {
            let out_bytes = if has_arena_scratch { 0 } else { round_up_vmm_page(op.output_bytes()) };
            let end_op = op
                .release_after_op
                .unwrap_or_else(|| op_count.saturating_sub(1))
                .max(idx);

            if out_bytes > 0 {
                if let Some(group) = op.alias_group {
                    if let Some(&ext_idx) = alias_extents.get(&group) {
                        let ext = &mut extents[ext_idx];
                        ext.bytes = ext.bytes.max(out_bytes);
                        ext.end_op = ext.end_op.max(end_op);
                    } else {
                        let ext_idx = extents.len();
                        extents.push(Extent {
                            bytes: out_bytes,
                            start_op: idx,
                            end_op,
                        });
                        alias_extents.insert(group, ext_idx);
                    }
                } else {
                    extents.push(Extent {
                        bytes: out_bytes,
                        start_op: idx,
                        end_op,
                    });
                }
            }

            if let Some(bound) = &op.dynamic_bound {
                let bound_bytes = round_up_vmm_page(bound.worst_case_bytes());
                dynamic_bound_peak = dynamic_bound_peak.max(bound_bytes);
            }

            if let Some(tag) = &op.vendor_plan_tag {
                let query = WorkspaceQuery {
                    op_index: idx,
                    op_name: op.op_name.clone(),
                    vendor_plan_tag: tag.clone(),
                    input_shapes: op.input_shapes.clone(),
                    output_shapes: op.output_shapes.clone(),
                    dtype: op.dtype,
                };
                match resolver.resolve_workspace_detail(&query) {
                    WorkspaceResolutionDetail::Resolved { workspace_bytes, kernel, scratch_dry_run_bytes } => {
                        match scratch_dry_run_bytes {
                            // Allocated inside `ScratchArena` (`ws_ctx`): fold only excess over
                            // Stage-1 `dry_run_ws` into `activation_peak_bytes` (never double-adding
                            // into `vendor_workspace_peak`).
                            Some(dry_run_ws) => {
                                let extra = if has_arena_scratch { workspace_bytes.saturating_sub(dry_run_ws) } else { workspace_bytes };
                                scratch_excess_peak = scratch_excess_peak.max(extra);
                            }
                            None => vendor_workspace_peak = vendor_workspace_peak.max(round_up_vmm_page(workspace_bytes)),
                        }
                        if let Some(k) = kernel {
                            *planned_kernel_counts.entry(k.clone()).or_insert(0) += 1;
                            resolved_vendor_ops.push(ResolvedVendorOp {
                                op_index: idx,
                                op_name: op.op_name.clone(),
                                descriptor: tag.clone(),
                                kernel: k,
                                workspace_bytes,
                            });
                        }
                    }
                    WorkspaceResolutionDetail::Unknown { reason, kernel, workspace_bytes } => {
                        unknowns.push(PlanUnknown {
                            op_index: Some(idx),
                            category: "vendor_workspace".to_owned(),
                            reason,
                            op_name: Some(op.op_name.clone()),
                            descriptor: Some(tag.clone()),
                            kernel,
                            workspace_bytes,
                        });
                    }
                }
            }
        }

        // Sweep op indices to find peak simultaneous live activations + transfers until fences.
        let mut activation_peak_bytes: u64 = if has_arena_scratch {
            round_up_vmm_page(tape.scratch_peak_bytes().saturating_add(scratch_excess_peak))
        } else {
            0
        };
        let mut transfer_peak_bytes: u64 = 0;
        let sweep_len = op_count.max(1);
        for t in 0..sweep_len {
            let live_act: u64 = extents
                .iter()
                .filter(|e| e.start_op <= t && t <= e.end_op)
                .fold(0u64, |acc, e| acc.saturating_add(e.bytes));
            activation_peak_bytes = activation_peak_bytes.max(live_act);

            let live_xfer: u64 = tape
                .transfers
                .iter()
                .filter(|tr| tr.start_op <= t && t <= tr.release_fence_op)
                .fold(0u64, |acc, tr| {
                    acc.saturating_add(round_up_vmm_page(tr.bytes))
                });
            transfer_peak_bytes = transfer_peak_bytes.max(live_xfer);
        }
        if !has_arena_scratch && scratch_excess_peak > 0 {
            activation_peak_bytes =
                activation_peak_bytes.saturating_add(round_up_vmm_page(scratch_excess_peak));
        }

        let graph_cost_bytes = round_up_vmm_page(tape.graph_cost_bytes);
        let persistent_state_bytes = round_up_vmm_page(tape.persistent_bytes);

        let shared_base = activation_peak_bytes
            .saturating_add(dynamic_bound_peak)
            .saturating_add(transfer_peak_bytes)
            .saturating_add(vendor_workspace_peak)
            .saturating_add(graph_cost_bytes)
            .saturating_add(persistent_state_bytes);

        let mut per_rank_total_bytes = Vec::with_capacity(ranks);
        for r in 0..ranks {
            let coll = tape
                .collective_bytes_per_rank
                .get(r)
                .copied()
                .unwrap_or(0);
            per_rank_total_bytes.push(shared_base.saturating_add(round_up_vmm_page(coll)));
        }

        Self {
            op_sequence_fingerprint: tape.op_sequence_fingerprint(),
            op_count,
            activation_peak_bytes,
            dynamic_bound_peak_bytes: dynamic_bound_peak,
            transfer_peak_bytes,
            vendor_workspace_bytes: vendor_workspace_peak,
            graph_cost_bytes,
            persistent_state_bytes,
            per_rank_total_bytes,
            unknowns,
            resolved_vendor_ops,
            planned_kernel_counts,
        }
    }

    /// Extract Stage-2 planned CUDA SDPA kernel bindings (`B1`).
    pub fn sdpa_bindings(&self) -> PlannedSdpaBindings { PlannedSdpaBindings::from_plan(self) }

    /// Sum of 2 MiB-aligned activation peak, declared dynamic-bound peak, and persistent state
    /// bytes (`cr-415`).
    pub fn working_activation_bytes(&self) -> u64 {
        self.activation_peak_bytes
            .saturating_add(self.dynamic_bound_peak_bytes)
            .saturating_add(self.persistent_state_bytes)
    }

    /// Maximum planned peak bytes across all ranks.
    pub fn max_rank_peak_bytes(&self) -> u64 {
        self.per_rank_total_bytes.iter().copied().max().unwrap_or(0)
    }

    /// True when this plan's structural key (`op_sequence_fingerprint`) has been quarantined by
    /// [`StepVerifier`] drift and must be re-derived rather than reused from a cache.
    #[inline]
    pub fn is_quarantined(&self) -> bool {
        is_plan_key_quarantined(self.op_sequence_fingerprint)
    }

    /// Produce an offline quote explicitly surfacing any unresolved unknowns.
    pub fn offline_quote(&self) -> OfflineQuote {
        OfflineQuote {
            planned_peak_bytes_per_rank: self.per_rank_total_bytes.clone(),
            min_known_peak_bytes: self.max_rank_peak_bytes(),
            unknowns: self.unknowns.clone(),
        }
    }

    /// Atomically validate and reserve all target ranks (refusing unknown capacity, zero usable
    /// capacity, unresolved unknowns, busy ranks, or impossible requests with zero partial
    /// reservation).
    pub fn check_admission(
        &self,
        ranks: &[DeviceRankCapacity],
    ) -> std::result::Result<AdmissionReservation, AdmissionError> {
        if ranks.len() != self.per_rank_total_bytes.len() {
            return Err(AdmissionError::RankCountMismatch {
                plan_ranks: self.per_rank_total_bytes.len(),
                device_ranks: ranks.len(),
            });
        }

        // Validate rank capacity availability BEFORE unresolved vendor unknowns so missing or
        // zero device capacity always fails loudly with UnknownDeviceCapacity / ZeroUsableCapacity
        // even when dry-run tapes carry real `sdpa:`/`conv2d:` vendor plan tags.
        for cap in ranks {
            let Some(total) = cap.total_bytes else {
                return Err(AdmissionError::UnknownDeviceCapacity { rank: cap.rank });
            };
            let Some(usable) = cap.usable_bytes else {
                return Err(AdmissionError::UnknownDeviceCapacity { rank: cap.rank });
            };
            if total == 0 {
                return Err(AdmissionError::UnknownDeviceCapacity { rank: cap.rank });
            }
            if usable == 0 {
                return Err(AdmissionError::ZeroUsableCapacity {
                    rank: cap.rank,
                    total_bytes: total,
                });
            }
        }

        if !self.unknowns.is_empty() {
            return Err(AdmissionError::UnresolvedUnknowns {
                unknowns: self.unknowns.clone(),
            });
        }

        // Validate every rank's budget fit before granting an atomic reservation.
        for (idx, cap) in ranks.iter().enumerate() {
            let required = self.per_rank_total_bytes[idx];
            let total = cap.total_bytes.expect("validated above");
            let usable = cap.usable_bytes.expect("validated above");
            if required > total {
                return Err(AdmissionError::ImpossibleRequest {
                    rank: cap.rank,
                    required_bytes: required,
                    total_bytes: total,
                });
            }
            if required > usable {
                return Err(AdmissionError::DeviceBusy {
                    rank: cap.rank,
                    required_bytes: required,
                    usable_bytes: usable,
                    total_bytes: total,
                });
            }
        }

        Ok(AdmissionReservation {
            reserved_bytes_per_rank: self.per_rank_total_bytes.clone(),
            op_sequence_fingerprint: self.op_sequence_fingerprint,
        })
    }
}

/// Explicit ordered op-fusion rule (`planned_ops -> fused_ops`) for [`StepVerifier`] (`cr-415` A4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusionRule { pub planned_ops: Vec<String>, pub fused_ops: Vec<String> }

impl FusionRule {
    pub fn new<P: Into<String>, F: Into<String>>(
        planned_ops: impl IntoIterator<Item = P>,
        fused_ops: impl IntoIterator<Item = F>,
    ) -> Self {
        Self {
            planned_ops: planned_ops.into_iter().map(Into::into).collect(),
            fused_ops: fused_ops.into_iter().map(Into::into).collect(),
        }
    }
}

/// Enforcement policy for live [`StepVerifier`] checks (`cr-415` N2 / B4).
///
/// Exceeding the reserved total ([`VerificationLimitKind::TotalBytes`]) ALWAYS fails and stops
/// the run in EVERY mode, including [`Self::ObserveOnly`].
///
/// In [`Self::ObserveOnly`] (the production default), sub-budget drift
/// ([`VerificationLimitKind::ScratchBytes`] / [`VerificationLimitKind::PersistentBytes`]) and
/// op-marker drift that stay within `planned_total_bytes` are telemetry-only: they log structured
/// warnings, increment mismatch counters, quarantine the plan key so future plans re-derive
/// instead of reusing the drifted entry, and record the drift on [`StepVerificationReport`]
/// without aborting the render. Qualification runs, unit tests, `cozy-eval`, and GPU journeys
/// use [`Self::Strict`] (`--verify-plan`), where all memory breaches and op-marker drift fail.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepVerificationMode {
    #[default]
    ObserveOnly,
    Strict,
}

impl StepVerificationMode {
    /// Canonical snake_case identifier recorded in run receipts (`"observe_only"` or `"strict"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self { Self::ObserveOnly => "observe_only", Self::Strict => "strict" }
    }
}

/// Snapshot of live [`StepVerifier`] counters accumulated in a per-request scope (`cr-415` B4).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepVerificationCounts {
    pub checked_steps: u64, pub mismatches: u64, pub quarantined_plan_keys: u64,
}

#[derive(Default)]
struct ScopedStepVerificationCounters {
    checked_steps: AtomicU64, mismatches: AtomicU64, quarantined_plan_keys: AtomicU64,
}

impl ScopedStepVerificationCounters {
    #[inline]
    fn snapshot(&self) -> StepVerificationCounts {
        StepVerificationCounts {
            checked_steps: self.checked_steps.load(Ordering::Relaxed),
            mismatches: self.mismatches.load(Ordering::Relaxed),
            quarantined_plan_keys: self.quarantined_plan_keys.load(Ordering::Relaxed),
        }
    }
}

static STEP_VERIFIER_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static STEP_VERIFIER_CHECKED_STEPS: AtomicU64 = AtomicU64::new(0);
static STEP_VERIFIER_QUARANTINED_KEYS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static ACTIVE_VERIFICATION_SCOPE: RefCell<Option<Arc<ScopedStepVerificationCounters>>> = const { RefCell::new(None) };
}

#[inline]
fn bump_step_verification_counter(
    field: fn(&ScopedStepVerificationCounters) -> &AtomicU64, global: &AtomicU64, delta: u64,
) -> u64 {
    let total = global.fetch_add(delta, Ordering::Relaxed) + delta;
    ACTIVE_VERIFICATION_SCOPE.with(|cell| {
        if let Some(ref scope) = *cell.borrow() { field(scope).fetch_add(delta, Ordering::Relaxed); }
    });
    total
}

/// Shareable handle to a per-request [`StepVerifier`] counter set (`cr-415` B4).
#[derive(Clone, Default)]
pub struct StepVerificationScopeHandle { counters: Arc<ScopedStepVerificationCounters> }

impl StepVerificationScopeHandle {
    pub fn new() -> Self { Self { counters: Arc::new(ScopedStepVerificationCounters::default()) } }
    pub fn enter(&self) -> StepVerificationScopeGuard {
        let active = Arc::clone(&self.counters);
        let prev = ACTIVE_VERIFICATION_SCOPE.with(|cell| cell.borrow_mut().replace(Arc::clone(&active)));
        StepVerificationScopeGuard { prev, active, _not_send: PhantomData }
    }
    #[inline] pub fn snapshot(&self) -> StepVerificationCounts { self.counters.snapshot() }
}

/// RAII guard attaching a per-request [`StepVerificationScopeHandle`] to the current thread.
#[must_use = "dropping StepVerificationScopeGuard immediately detaches the scoped step-verification counters"]
pub struct StepVerificationScopeGuard {
    prev: Option<Arc<ScopedStepVerificationCounters>>,
    active: Arc<ScopedStepVerificationCounters>,
    _not_send: PhantomData<*const ()>,
}

impl StepVerificationScopeGuard {
    pub fn handle(&self) -> StepVerificationScopeHandle { StepVerificationScopeHandle { counters: Arc::clone(&self.active) } }
    #[inline] pub fn snapshot(&self) -> StepVerificationCounts { self.active.snapshot() }
}

impl Drop for StepVerificationScopeGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_VERIFICATION_SCOPE.with(|cell| { *cell.borrow_mut() = prev; });
    }
}

/// Create a fresh per-request [`StepVerifier`] counter scope and attach it to the current thread.
pub fn enter_step_verification_scope() -> StepVerificationScopeGuard { StepVerificationScopeHandle::new().enter() }

/// Return a cloneable handle to the current thread's active step-verification scope, if any.
pub fn current_step_verification_scope() -> Option<StepVerificationScopeHandle> {
    ACTIVE_VERIFICATION_SCOPE.with(|cell| cell.borrow().as_ref().map(|c| StepVerificationScopeHandle { counters: Arc::clone(c) }))
}

const MAX_QUARANTINED_PLAN_KEYS: usize = 4096;
#[derive(Default)]
struct PlanKeyQuarantine { set: HashSet<u64>, order: VecDeque<u64> }
static QUARANTINED_PLAN_KEYS: LazyLock<Mutex<PlanKeyQuarantine>> = LazyLock::new(|| Mutex::new(PlanKeyQuarantine::default()));

/// Quarantine a drifted or failed [`DevicePrepPlan`] key (`op_sequence_fingerprint`) so future
/// plan lookups re-derive instead of reusing the drifted entry (`cr-415` B4).
pub fn quarantine_plan_key(plan_key: u64) -> bool {
    let newly = {
        let mut q = QUARANTINED_PLAN_KEYS.lock().unwrap_or_else(|e| e.into_inner());
        if q.set.insert(plan_key) {
            q.order.push_back(plan_key);
            while q.order.len() > MAX_QUARANTINED_PLAN_KEYS {
                if let Some(evicted) = q.order.pop_front() { q.set.remove(&evicted); }
            }
            true
        } else { false }
    };
    bump_step_verification_counter(|c| &c.quarantined_plan_keys, &STEP_VERIFIER_QUARANTINED_KEYS, 1);
    newly
}
/// Returns `true` if `plan_key` is quarantined after [`StepVerifier`] drift and must be re-derived.
pub fn is_plan_key_quarantined(plan_key: u64) -> bool { QUARANTINED_PLAN_KEYS.lock().unwrap_or_else(|e| e.into_inner()).set.contains(&plan_key) }
/// Remove `plan_key` from the quarantine set (returns `true` if present).
pub fn clear_quarantined_plan_key(plan_key: u64) -> bool {
    let mut q = QUARANTINED_PLAN_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let removed = q.set.remove(&plan_key);
    if removed { q.order.retain(|&k| k != plan_key); }
    removed
}
/// Number of distinct plan keys currently quarantined in this process.
pub fn quarantined_plan_key_count() -> usize { QUARANTINED_PLAN_KEYS.lock().unwrap_or_else(|e| e.into_inner()).set.len() }

/// Cumulative live [`StepVerifier`] mismatches observed in this process (`cr-415` N2).
#[inline]
pub fn step_verifier_mismatch_count() -> u64 {
    STEP_VERIFIER_MISMATCHES.load(Ordering::Relaxed)
}

/// Cumulative live [`StepVerifier`] step checks completed in this process (`cr-415` B4).
#[inline]
pub fn step_verifier_checked_steps_count() -> u64 {
    STEP_VERIFIER_CHECKED_STEPS.load(Ordering::Relaxed)
}

/// Increment and return the cumulative live [`StepVerifier`] mismatch counter, also crediting
/// the active per-request scope when attached (used for both in-step verification drift and
/// non-fatal verifier build failures in [`StepVerificationMode::ObserveOnly`]).
#[inline]
pub fn record_step_verifier_mismatch() -> u64 {
    bump_step_verification_counter(|c| &c.mismatches, &STEP_VERIFIER_MISMATCHES, 1)
}

/// Which memory limit (if any) was exceeded in a [`VerificationFailure`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationLimitKind { TotalBytes, ScratchBytes, PersistentBytes }

/// One real executed operation recorded live by [`crate::ctx::StepCtx`] into an attached [`StepVerifier`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedOp { pub op_name: String, pub output_bytes: u64, pub all_outputs_persistent: bool }

/// Structured failure returned on memory overshoot or structural op divergence (`cr-415`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[error(
    "step verification failed ({}): planned_bytes={planned_bytes}, observed_bytes={observed_bytes} (total={observed_total_bytes}/{planned_total_bytes}, scratch={observed_scratch_bytes}/{planned_scratch_bytes}, persistent={observed_persistent_bytes}/{planned_persistent_bytes}){}",
    limit_kind.map_or("op_structure", |k| match k {
        VerificationLimitKind::TotalBytes => "total_bytes_exceeded",
        VerificationLimitKind::ScratchBytes => "scratch_bytes_exceeded",
        VerificationLimitKind::PersistentBytes => "persistent_bytes_exceeded",
    }),
    op_mismatch.as_deref().map(|m| format!(", op_mismatch={m}")).unwrap_or_default()
)]
pub struct VerificationFailure {
    pub planned_bytes: u64, pub observed_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_kind: Option<VerificationLimitKind>,
    #[serde(default)] pub planned_total_bytes: u64,
    #[serde(default)] pub observed_total_bytes: u64,
    #[serde(default)] pub planned_scratch_bytes: u64,
    #[serde(default)] pub observed_scratch_bytes: u64,
    #[serde(default)] pub planned_persistent_bytes: u64,
    #[serde(default)] pub observed_persistent_bytes: u64,
    pub op_mismatch: Option<String>,
}

impl VerificationFailure {
    pub(crate) fn detached(msg: impl Into<String>) -> Self {
        Self {
            planned_bytes: 0, observed_bytes: 0, limit_kind: None,
            planned_total_bytes: 0, observed_total_bytes: 0,
            planned_scratch_bytes: 0, observed_scratch_bytes: 0,
            planned_persistent_bytes: 0, observed_persistent_bytes: 0,
            op_mismatch: Some(msg.into()),
        }
    }
}

impl From<VerificationFailure> for crate::Error {
    fn from(err: VerificationFailure) -> Self { crate::Error::Config(err.to_string()) }
}

/// Verified real-execution summary returned by [`StepVerifier::finish_with_observed`] and
/// [`crate::ctx::StepCtx::finish_step_verification`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepVerificationReport {
    pub planned_bytes: u64, pub observed_bytes: u64,
    pub observed_scratch_bytes: u64, pub observed_persistent_bytes: u64,
    pub observed_op_count: usize, pub expected_op_count: usize,
    pub observed_op_fingerprint: u64, pub expected_op_fingerprint: u64,
    #[serde(default)]
    pub mode: StepVerificationMode,
    #[serde(default)]
    pub schedule_step_index: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mismatch: Option<VerificationFailure>,
    #[serde(default)]
    pub plan_key: u64,
    #[serde(default)]
    pub plan_key_quarantined: bool,
}

/// Alias for [`StepVerificationReport`] (outcome of a live [`StepVerifier`] check).
pub type StepVerificationOutcome = StepVerificationReport;

impl StepVerificationReport {
    /// True when the verified step matched both memory bounds and op structure cleanly.
    #[inline]
    pub fn is_clean(&self) -> bool { self.mismatch.is_none() }

    /// True when [`StepVerificationMode::ObserveOnly`] recorded non-fatal sub-budget or op-marker
    /// drift within the reserved total memory budget.
    #[inline]
    pub fn has_mismatch(&self) -> bool { self.mismatch.is_some() }

    /// True when this step's plan key was quarantined due to observed drift.
    #[inline]
    pub fn is_quarantined(&self) -> bool { self.plan_key_quarantined }

    /// Non-fatal sub-budget drift (`ScratchBytes` or `PersistentBytes`) recorded within the
    /// reserved total budget in [`StepVerificationMode::ObserveOnly`].
    #[inline]
    pub fn sub_budget_drift(&self) -> Option<VerificationLimitKind> {
        match self.mismatch.as_ref().and_then(|m| m.limit_kind) {
            Some(k @ (VerificationLimitKind::ScratchBytes | VerificationLimitKind::PersistentBytes)) => Some(k),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExpectedOp { op_name: String, output_bytes: u64 }

#[derive(Debug, Clone, PartialEq, Eq)]
struct LogicalDynamicRegion { bound: DynamicBound, start: usize, end: usize }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerifySegment {
    Strict { start: usize, end: usize },
    Repeating { start: usize, end: usize },
    RegimeTransition { start: usize, end: usize },
}

fn hash_op_names<'a>(names: impl IntoIterator<Item = &'a str>) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let (mut h, mut count) = (FNV_OFFSET_BASIS, 0u64);
    for name in names {
        count += 1;
        for &b in name.as_bytes() { h = (h ^ u64::from(b)).wrapping_mul(PRIME); }
        h = (h ^ 0xff).wrapping_mul(PRIME);
    }
    for &b in &count.to_le_bytes() { h = (h ^ u64::from(b)).wrapping_mul(PRIME); }
    h
}

/// Live step verifier attached to [`crate::ctx::StepCtx`] (step 0, regime transitions,
/// `--verify-graph`, and tests; zero overhead when detached; anti-cheat D1: never fed the plan's
/// own ops or clamped peaks).
#[derive(Debug, Clone)]
pub struct StepVerifier {
    mode: StepVerificationMode,
    plan_key: u64,
    planned_total_bytes: u64,
    planned_scratch_ceiling_bytes: u64,
    planned_step_persistent_delta_bytes: u64,
    expected_ops: Vec<ExpectedOp>, expected_op_fingerprint: u64,
    dynamic_regions: Vec<LogicalDynamicRegion>,
    fusion_rules: Vec<FusionRule>,
    observed_ops: Vec<ObservedOp>, observed_scratch_peak_bytes: u64, baseline_scratch_hwm_bytes: u64,
    baseline_engine_persistent_bytes: u64, observed_step_persistent_alloc_bytes: u64,
    observed_engine_persistent_delta_peak_bytes: u64,
    step_index: u64,
    has_explicit_schedule_step: bool,
}

impl StepVerifier {
    /// Construct a verifier for rank 0 defaulting to production-safe
    /// [`StepVerificationMode::ObserveOnly`]. Use [`Self::strict`] or [`Self::for_rank_strict`]
    /// for qualification / tests.
    pub fn new(tape: &DryRunTape, plan: &DevicePrepPlan) -> Self { Self::for_rank(tape, plan, 0) }
    /// Construct a [`StepVerificationMode::Strict`] verifier for rank 0 (qualification / tests).
    pub fn strict(tape: &DryRunTape, plan: &DevicePrepPlan) -> Self {
        Self::for_rank_strict(tape, plan, 0)
    }
    /// Construct a [`StepVerificationMode::Strict`] verifier for `rank` (qualification / tests).
    pub fn for_rank_strict(tape: &DryRunTape, plan: &DevicePrepPlan, rank: usize) -> Self {
        Self::for_rank(tape, plan, rank).with_mode(StepVerificationMode::Strict)
    }
    /// Construct a production [`StepVerificationMode::ObserveOnly`] verifier for rank 0.
    pub fn observe_only(tape: &DryRunTape, plan: &DevicePrepPlan) -> Self {
        Self::new(tape, plan).with_mode(StepVerificationMode::ObserveOnly)
    }
    /// Construct a production [`StepVerificationMode::ObserveOnly`] verifier for `rank`.
    pub fn observe_only_for_rank(tape: &DryRunTape, plan: &DevicePrepPlan, rank: usize) -> Self {
        Self::for_rank(tape, plan, rank).with_mode(StepVerificationMode::ObserveOnly)
    }
    pub fn for_rank(tape: &DryRunTape, plan: &DevicePrepPlan, rank: usize) -> Self {
        let mut expected_ops = Vec::<ExpectedOp>::new();
        let mut raw_to_logical = Vec::with_capacity(tape.ops.len() + 1);
        let mut inline_bounds: Vec<(usize, DynamicBound, bool)> = Vec::new();
        for (raw_idx, op) in tape.ops.iter().enumerate() {
            raw_to_logical.push(expected_ops.len());
            let is_marker = op.op_name == "dynamic_bound" || op.op_name == "alloc";
            if let Some(b) = &op.dynamic_bound {
                inline_bounds.push((raw_idx, b.clone(), is_marker));
            }
            if is_marker { continue; }
            if let Some((p, suf)) = op.op_name.rsplit_once(".out")
                && !suf.is_empty() && suf.bytes().all(|b| b.is_ascii_digit())
                && let Some(last) = expected_ops.last_mut() && last.op_name == p
            {
                last.output_bytes = last.output_bytes.saturating_add(op.output_bytes());
                continue;
            }
            expected_ops.push(ExpectedOp { op_name: op.op_name.clone(), output_bytes: op.output_bytes() });
        }
        raw_to_logical.push(expected_ops.len());

        let (mut dynamic_regions, mut boundaries) = (Vec::new(), BTreeSet::new());
        for region in &tape.dynamic_regions {
            let start = raw_to_logical[region.start_op.min(tape.ops.len())];
            let end = raw_to_logical[region.end_op.min(tape.ops.len())].max(start);
            boundaries.insert(start);
            dynamic_regions.push(LogicalDynamicRegion { bound: region.bound.clone(), start, end });
        }
        for &(raw_idx, _, is_marker) in &inline_bounds {
            if is_marker { boundaries.insert(raw_to_logical[raw_idx]); }
        }
        for (raw_idx, bound, is_marker) in inline_bounds {
            let start = raw_to_logical[raw_idx];
            let end = if is_marker {
                boundaries.range((std::ops::Bound::Excluded(start), std::ops::Bound::Unbounded)).next().copied().unwrap_or(expected_ops.len())
            } else {
                raw_to_logical[(raw_idx + 1).min(tape.ops.len())].max(start)
            };
            dynamic_regions.push(LogicalDynamicRegion { bound, start, end });
        }

        let expected_op_fingerprint = hash_op_names(expected_ops.iter().map(|o| o.op_name.as_str()));
        let planned_scratch_ceiling_bytes = plan.activation_peak_bytes.saturating_add(plan.dynamic_bound_peak_bytes);
        let planned_step_persistent_delta_bytes = match tape.step_persistent_delta_bytes {
            Some(delta) => round_up_vmm_page(delta),
            None => plan.persistent_state_bytes,
        };
        let rank_total = plan.per_rank_total_bytes.get(rank).copied().unwrap_or_else(|| plan.max_rank_peak_bytes());
        // Replace pre-step persistent state with the tape's in-step persistent delta so live
        // in-step verification compares like-for-like without padding from pre-allocated buffers.
        let planned_total_bytes = rank_total
            .saturating_sub(plan.persistent_state_bytes)
            .saturating_add(planned_step_persistent_delta_bytes);
        Self {
            mode: StepVerificationMode::ObserveOnly,
            plan_key: plan.op_sequence_fingerprint,
            planned_total_bytes,
            planned_scratch_ceiling_bytes,
            planned_step_persistent_delta_bytes,
            expected_ops, expected_op_fingerprint,
            dynamic_regions, fusion_rules: Vec::new(), observed_ops: Vec::new(),
            observed_scratch_peak_bytes: 0, baseline_scratch_hwm_bytes: 0,
            baseline_engine_persistent_bytes: 0, observed_step_persistent_alloc_bytes: 0,
            observed_engine_persistent_delta_peak_bytes: 0,
            step_index: 0,
            has_explicit_schedule_step: false,
        }
    }

    /// Configure enforcement mode ([`StepVerificationMode::ObserveOnly`] vs [`StepVerificationMode::Strict`]).
    pub fn with_mode(mut self, mode: StepVerificationMode) -> Self { self.mode = mode; self }
    pub fn set_mode(&mut self, mode: StepVerificationMode) { self.mode = mode; }
    #[inline] pub fn mode(&self) -> StepVerificationMode { self.mode }

    /// Override the structural plan key quarantined on drift (defaults to `plan.op_sequence_fingerprint`).
    pub fn with_plan_key(mut self, plan_key: u64) -> Self { self.plan_key = plan_key; self }
    #[inline] pub fn plan_key(&self) -> u64 { self.plan_key }

    /// Pin this verifier to the request's actual 0-based schedule step index (`0..N`) so warm
    /// `StepCtx` reuse across requests never confuses lifetime `begin_step` counts with a
    /// [`DynamicBound::RegimeTransition`] threshold (`cr-415` N2).
    pub fn with_schedule_step(mut self, schedule_step: u64) -> Self {
        self.step_index = schedule_step;
        self.has_explicit_schedule_step = true;
        self
    }
    #[inline] pub fn schedule_step(&self) -> u64 { self.step_index }

    /// Register an explicit ordered fusion rule (`planned_ops -> fused_ops`); empty sides ignored.
    pub fn with_fusion_rule(mut self, rule: FusionRule) -> Self {
        if !rule.planned_ops.is_empty() && !rule.fused_ops.is_empty() { self.fusion_rules.push(rule); }
        self
    }

    /// Register multiple explicit ordered op-fusion rules.
    pub fn with_fusion_rules(mut self, rules: impl IntoIterator<Item = FusionRule>) -> Self {
        for rule in rules { self = self.with_fusion_rule(rule); }
        self
    }

    pub fn record_op(&mut self, op_name: impl Into<String>, output_bytes: u64) {
        self.observed_ops.push(ObservedOp { op_name: op_name.into(), output_bytes, all_outputs_persistent: false });
    }
    #[inline] pub fn observed_ops(&self) -> &[ObservedOp] { &self.observed_ops }
    #[inline] pub fn planned_bytes(&self) -> u64 { self.planned_total_bytes }
    #[inline] pub fn planned_scratch_bytes(&self) -> u64 { self.planned_scratch_ceiling_bytes }
    #[inline] pub fn planned_step_persistent_delta_bytes(&self) -> u64 { self.planned_step_persistent_delta_bytes }
    pub(crate) fn bind_baselines(
        &mut self,
        fallback_step: u64,
        explicit_schedule_step: Option<u64>,
        cursor: usize,
        hwm: usize,
        engine_p: u64,
    ) {
        if !self.has_explicit_schedule_step {
            if let Some(s) = explicit_schedule_step {
                self.step_index = s;
                self.has_explicit_schedule_step = true;
            } else {
                self.step_index = fallback_step;
            }
        }
        self.observed_scratch_peak_bytes = self.observed_scratch_peak_bytes.max(cursor as u64);
        self.baseline_scratch_hwm_bytes = hwm as u64;
        self.baseline_engine_persistent_bytes = engine_p;
    }
    pub(crate) fn on_begin_step(
        &mut self,
        ctx_step: u64,
        explicit_schedule_step: Option<u64>,
        hwm: usize,
        engine_p: u64,
    ) {
        if let Some(s) = explicit_schedule_step {
            self.step_index = s;
            self.has_explicit_schedule_step = true;
        } else if !self.has_explicit_schedule_step {
            self.step_index = ctx_step;
        }
        // If `attach_step_verifier` ran before `begin_step` (with zero ops recorded yet),
        // snap clean step-start baselines so pre-step setup allocations match `dry_run_begin_step`.
        if self.observed_ops.is_empty() {
            self.observed_scratch_peak_bytes = 0;
            self.baseline_scratch_hwm_bytes = hwm as u64;
            self.baseline_engine_persistent_bytes = engine_p;
            self.observed_step_persistent_alloc_bytes = 0;
            self.observed_engine_persistent_delta_peak_bytes = 0;
        }
    }
    #[cfg(test)]
    pub(crate) fn observe_step_index(&mut self, step: u64) {
        if !self.has_explicit_schedule_step {
            self.step_index = step;
        }
    }
    pub(crate) fn observe_scratch_cursor(&mut self, cursor: usize) { self.observed_scratch_peak_bytes = self.observed_scratch_peak_bytes.max(cursor as u64); }
    pub(crate) fn observe_persistent_alloc(&mut self, bytes: u64, engine_p: u64) {
        self.observed_step_persistent_alloc_bytes = self.observed_step_persistent_alloc_bytes.saturating_add(bytes);
        self.observe_engine_persistent(engine_p);
    }
    pub(crate) fn observe_engine_persistent(&mut self, engine_p: u64) {
        self.observed_engine_persistent_delta_peak_bytes = self
            .observed_engine_persistent_delta_peak_bytes
            .max(engine_p.saturating_sub(self.baseline_engine_persistent_bytes));
    }
    pub(crate) fn record_live_op(&mut self, op_name: &str, output_bytes: u64, all_pers: bool, cursor: usize, engine_p: u64) {
        self.observed_ops.push(ObservedOp { op_name: op_name.to_owned(), output_bytes, all_outputs_persistent: all_pers });
        self.observe_scratch_cursor(cursor);
        self.observe_engine_persistent(engine_p);
    }

    fn build_verify_segments(&self) -> (Vec<VerifySegment>, Vec<bool>, bool) {
        let len = self.expected_ops.len();
        let (mut kv_growth, mut active) = (vec![false; len], Vec::<(usize, usize, bool)>::new());
        for r in &self.dynamic_regions {
            let (start, end) = (r.start.min(len), r.end.min(len));
            if start >= end { continue; }
            match &r.bound {
                DynamicBound::KvGrowthBound { .. } => kv_growth[start..end].fill(true),
                DynamicBound::MaxActiveExperts { .. } | DynamicBound::TilePlanBound { .. } => active.push((start, end, false)),
                DynamicBound::RegimeTransition { transition_step, .. } if self.step_index >= *transition_step as u64 => active.push((start, end, true)),
                DynamicBound::RegimeTransition { .. } => {}
            }
        }
        active.sort_unstable_by_key(|&(s, e, is_reg)| (s, !is_reg, e));
        let mut merged: Vec<(usize, usize, bool)> = Vec::new();
        for (s, e, is_reg) in active {
            if let Some(last) = merged.last_mut() && s < last.1 { last.1 = last.1.max(e); last.2 |= is_reg; }
            else { merged.push((s, e, is_reg)); }
        }
        let (has_dynamic, mut segments, mut cur) = (!merged.is_empty(), Vec::new(), 0usize);
        for (s, e, is_reg) in merged {
            if cur < s { segments.push(VerifySegment::Strict { start: cur, end: s }); }
            segments.push(if is_reg { VerifySegment::RegimeTransition { start: s, end: e } } else { VerifySegment::Repeating { start: s, end: e } });
            cur = e;
        }
        if cur < len { segments.push(VerifySegment::Strict { start: cur, end: len }); }
        (segments, kv_growth, has_dynamic)
    }

    fn record_best_err(best: &mut Option<(usize, u8, String)>, obs_idx: usize, prio: u8, msg: String) {
        if best.as_ref().is_none_or(|(bi, bp, _)| (obs_idx, prio) > (*bi, *bp)) { *best = Some((obs_idx, prio, msg)); }
    }

    fn match_static_range(
        &self, exp_start: usize, exp_end: usize, obs_start: usize, strict_bytes: bool,
        kv_growth: &[bool], best_err: &mut Option<(usize, u8, String)>,
    ) -> BTreeSet<usize> {
        let ((exp, obs), mut ends) = ((&self.expected_ops, &self.observed_ops), BTreeSet::new());
        let (exp_total, obs_total) = (exp.len(), obs.len());
        let (mut stack, mut visited) = (vec![(exp_start, obs_start)], (!self.fusion_rules.is_empty()).then(HashSet::new));
        while let Some((e, o)) = stack.pop() {
            if e == exp_end { ends.insert(o); continue; }
            if let Some(vis) = visited.as_mut() && !vis.insert((e, o)) { continue; }
            let mut progressed = false;
            if let Some(ob) = obs.get(o) && ob.op_name == exp[e].op_name {
                if !strict_bytes || kv_growth[e] || ob.output_bytes == exp[e].output_bytes || (ob.all_outputs_persistent && exp[e].output_bytes == 0) {
                    progressed = true;
                    stack.push((e + 1, o + 1));
                } else {
                    Self::record_best_err(best_err, o, 2, format!("op `{}` output_bytes mismatch at index {o}: planned {} B, observed {} B", exp[e].op_name, exp[e].output_bytes, ob.output_bytes));
                }
            }
            for rule in &self.fusion_rules {
                let (plen, flen) = (rule.planned_ops.len(), rule.fused_ops.len());
                if e + plen > exp_end || o + flen > obs_total { continue; }
                let names_ok = exp[e..e + plen].iter().zip(&rule.planned_ops).all(|(ex, p)| ex.op_name == *p)
                    && obs[o..o + flen].iter().zip(&rule.fused_ops).all(|(ob, f)| ob.op_name == *f);
                if !names_ok { continue; }
                let allow_growth = !strict_bytes || kv_growth[e..e + plen].iter().any(|&g| g);
                let plan_sum = exp[e..e + plen].iter().fold(0u64, |a, x| a.saturating_add(x.output_bytes));
                let obs_sum = obs[o..o + flen].iter().fold(0u64, |a, x| a.saturating_add(x.output_bytes));
                let all_obs_pers = obs[o..o + flen].iter().all(|x| x.all_outputs_persistent);
                if allow_growth || obs_sum <= plan_sum || (all_obs_pers && plan_sum == 0) {
                    progressed = true;
                    stack.push((e + plen, o + flen));
                } else {
                    Self::record_best_err(best_err, o, 2, format!("fused op sequence [{}] output_bytes mismatch at index {o}: planned <= {plan_sum} B for [{}], observed {obs_sum} B", rule.fused_ops.join(", "), rule.planned_ops.join(", ")));
                }
            }
            if !progressed {
                match obs.get(o) {
                    None => Self::record_best_err(best_err, o, 1, format!("missing planned op `{}` ({} B) at index {o} (planned_count={exp_total}, observed_count={obs_total})", exp[e].op_name, exp[e].output_bytes)),
                    Some(ob) if ob.op_name != exp[e].op_name => Self::record_best_err(best_err, o, 1, format!("op mismatch at index {o}: planned `{}` ({} B), observed `{}` ({} B) (planned_count={exp_total}, observed_count={obs_total})", exp[e].op_name, exp[e].output_bytes, ob.op_name, ob.output_bytes)),
                    Some(_) => {}
                }
            }
        }
        ends
    }

    fn verify_op_structure(&self, observed_fp: u64) -> Option<String> {
        let (segments, kv_growth, has_dynamic) = self.build_verify_segments();
        let (exp_total, obs_total) = (self.expected_ops.len(), self.observed_ops.len());
        let (mut stack, mut visited, mut best_err) = (vec![(0usize, 0usize)], HashSet::new(), None);
        while let Some((seg_idx, obs_idx)) = stack.pop() {
            if !visited.insert((seg_idx, obs_idx)) { continue; }
            if seg_idx == segments.len() {
                if obs_idx == obs_total {
                    return (!has_dynamic && self.fusion_rules.is_empty() && observed_fp != self.expected_op_fingerprint)
                        .then(|| format!("op fingerprint mismatch: planned {:#018x}, observed {:#018x}", self.expected_op_fingerprint, observed_fp));
                }
                let extra = &self.observed_ops[obs_idx];
                Self::record_best_err(&mut best_err, obs_idx, 1, format!("unexpected extra op `{}` ({} B) at index {obs_idx} (planned_count={exp_total}, observed_count={obs_total})", extra.op_name, extra.output_bytes));
                continue;
            }
            match segments[seg_idx] {
                VerifySegment::Strict { start, end } => {
                    stack.extend(self.match_static_range(start, end, obs_idx, true, &kv_growth, &mut best_err).into_iter().map(|o| (seg_idx + 1, o)));
                }
                VerifySegment::Repeating { start, end } => {
                    let mut frontier: Vec<usize> = self.match_static_range(start, end, obs_idx, false, &kv_growth, &mut best_err).into_iter().collect();
                    let mut reachable = BTreeSet::new();
                    while let Some(pos) = frontier.pop() {
                        if !reachable.insert(pos) || pos >= obs_total { continue; }
                        let mut probe_err = None;
                        let nexts = self.match_static_range(start, end, pos, false, &kv_growth, &mut probe_err);
                        if let Some((ei, pr, msg)) = probe_err && ei > pos { Self::record_best_err(&mut best_err, ei, pr, msg); }
                        frontier.extend(nexts.into_iter().filter(|&n| n > pos));
                    }
                    stack.extend(reachable.into_iter().map(|o| (seg_idx + 1, o)));
                }
                VerifySegment::RegimeTransition { .. } => {
                    if seg_idx + 1 == segments.len() { stack.push((seg_idx + 1, obs_total)); }
                    else { stack.extend((obs_idx..=obs_total).map(|o| (seg_idx + 1, o))); }
                }
            }
        }
        Some(best_err.map(|(_, _, m)| m).unwrap_or_else(|| format!("op count mismatch: planned {exp_total}, observed {obs_total}")))
    }

    pub fn finish_with_observed(&mut self, scratch_hwm: u64, engine_p: u64) -> std::result::Result<StepVerificationReport, VerificationFailure> {
        if scratch_hwm > self.baseline_scratch_hwm_bytes { self.observed_scratch_peak_bytes = self.observed_scratch_peak_bytes.max(scratch_hwm); }
        self.observe_engine_persistent(engine_p);
        let observed_scratch = self.observed_scratch_peak_bytes;
        let observed_persistent = self
            .observed_step_persistent_alloc_bytes
            .max(self.observed_engine_persistent_delta_peak_bytes);
        let observed_total = observed_scratch.saturating_add(observed_persistent);
        let observed_fp = hash_op_names(self.observed_ops.iter().map(|o| o.op_name.as_str()));
        let op_mismatch = self.verify_op_structure(observed_fp);
        let mk_failure = |limit_kind, planned_bytes, observed_bytes, op_mismatch| VerificationFailure {
            planned_bytes, observed_bytes, limit_kind,
            planned_total_bytes: self.planned_total_bytes, observed_total_bytes: observed_total,
            planned_scratch_bytes: self.planned_scratch_ceiling_bytes, observed_scratch_bytes: observed_scratch,
            planned_persistent_bytes: self.planned_step_persistent_delta_bytes, observed_persistent_bytes: observed_persistent,
            op_mismatch,
        };
        let failure = if observed_total > self.planned_total_bytes {
            Some(mk_failure(Some(VerificationLimitKind::TotalBytes), self.planned_total_bytes, observed_total, op_mismatch))
        } else if observed_scratch > self.planned_scratch_ceiling_bytes {
            Some(mk_failure(Some(VerificationLimitKind::ScratchBytes), self.planned_scratch_ceiling_bytes, observed_scratch, op_mismatch))
        } else if observed_persistent > self.planned_step_persistent_delta_bytes {
            Some(mk_failure(Some(VerificationLimitKind::PersistentBytes), self.planned_step_persistent_delta_bytes, observed_persistent, op_mismatch))
        } else if op_mismatch.is_some() {
            Some(mk_failure(None, self.planned_total_bytes, observed_total, op_mismatch))
        } else {
            None
        };
        bump_step_verification_counter(|c| &c.checked_steps, &STEP_VERIFIER_CHECKED_STEPS, 1);
        if let Some(fail) = failure {
            let total_mismatches = record_step_verifier_mismatch();
            quarantine_plan_key(self.plan_key);
            tracing::warn!(
                target: "strassen::step_verifier",
                mode = ?self.mode,
                schedule_step = self.step_index,
                plan_key = format_args!("{:#018x}", self.plan_key),
                plan_key_quarantined = true,
                limit_kind = ?fail.limit_kind,
                planned_bytes = fail.planned_bytes,
                observed_bytes = fail.observed_bytes,
                planned_total_bytes = fail.planned_total_bytes,
                observed_total_bytes = fail.observed_total_bytes,
                planned_scratch_bytes = fail.planned_scratch_bytes,
                observed_scratch_bytes = fail.observed_scratch_bytes,
                planned_persistent_bytes = fail.planned_persistent_bytes,
                observed_persistent_bytes = fail.observed_persistent_bytes,
                observed_op_count = self.observed_ops.len(),
                expected_op_count = self.expected_ops.len(),
                op_mismatch = ?fail.op_mismatch,
                total_mismatches,
                "StepVerifier observed plan drift"
            );
            // Exceeding the reserved total (`TotalBytes`) ALWAYS stops the run in EVERY mode
            // (`cr-415` B4). Sub-budget drift (`ScratchBytes` / `PersistentBytes`) and op-marker
            // drift staying within `planned_total_bytes` are telemetry + plan-key quarantine in
            // production (`ObserveOnly`), and strictly fatal in `--verify-plan` (`Strict`).
            if fail.limit_kind == Some(VerificationLimitKind::TotalBytes) {
                return Err(fail);
            }
            return match self.mode {
                StepVerificationMode::Strict => Err(fail),
                StepVerificationMode::ObserveOnly => Ok(StepVerificationReport {
                    planned_bytes: self.planned_total_bytes, observed_bytes: observed_total,
                    observed_scratch_bytes: observed_scratch, observed_persistent_bytes: observed_persistent,
                    observed_op_count: self.observed_ops.len(), expected_op_count: self.expected_ops.len(),
                    observed_op_fingerprint: observed_fp, expected_op_fingerprint: self.expected_op_fingerprint,
                    mode: self.mode,
                    schedule_step_index: self.step_index,
                    mismatch: Some(fail),
                    plan_key: self.plan_key,
                    plan_key_quarantined: true,
                }),
            };
        }
        tracing::debug!(
            target: "strassen::step_verifier",
            mode = ?self.mode,
            schedule_step = self.step_index,
            plan_key = format_args!("{:#018x}", self.plan_key),
            planned_bytes = self.planned_total_bytes,
            observed_bytes = observed_total,
            observed_scratch_bytes = observed_scratch,
            observed_persistent_bytes = observed_persistent,
            observed_op_count = self.observed_ops.len(),
            "StepVerifier passed cleanly"
        );
        Ok(StepVerificationReport {
            planned_bytes: self.planned_total_bytes, observed_bytes: observed_total,
            observed_scratch_bytes: observed_scratch, observed_persistent_bytes: observed_persistent,
            observed_op_count: self.observed_ops.len(), expected_op_count: self.expected_ops.len(),
            observed_op_fingerprint: observed_fp, expected_op_fingerprint: self.expected_op_fingerprint,
            mode: self.mode,
            schedule_step_index: self.step_index,
            mismatch: None,
            plan_key: self.plan_key,
            plan_key_quarantined: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_max_active_experts_bound_dominates_naive_step0_routing() {
        // Naive Step-0 zero-input MoE routing touches only 8 experts (~576 MiB), whereas real
        // inputs route up to 64 experts (~4.5 GiB). Declaring `MaxActiveExperts` guarantees
        // Stage 2 plans for the 64-expert bound instead of undercounting at 8 experts!
        let bytes_per_expert = 72 * 1024 * 1024; // 72 MiB per expert
        let mut naive_tape = DryRunTape::new("moe-naive");
        naive_tape.record_op(TapeOp::new(
            "moe_ffn",
            vec![vec![1, 4096, 3072]],
            vec![vec![1, 4096, 3072]],
            DType::Bf16,
        ));
        naive_tape.record_transfer("experts_step0", 8 * bytes_per_expert, 0, 0);

        let mut bounded_tape = DryRunTape::new("moe-bounded");
        bounded_tape.record_op(
            TapeOp::new(
                "moe_ffn",
                vec![vec![1, 4096, 3072]],
                vec![vec![1, 4096, 3072]],
                DType::Bf16,
            )
            .with_dynamic_bound(DynamicBound::MaxActiveExperts {
                routed_experts: 8,
                max_active_experts: 64,
                bytes_per_expert,
            }),
        );

        let resolver = MapWorkspaceResolver::new();
        let naive_plan = DevicePrepPlan::prepare(&naive_tape, &resolver, 1);
        let bounded_plan = DevicePrepPlan::prepare(&bounded_tape, &resolver, 1);

        assert_eq!(bounded_plan.dynamic_bound_peak_bytes, 64 * bytes_per_expert);
        assert!(
            bounded_plan.max_rank_peak_bytes() > naive_plan.max_rank_peak_bytes() * 7,
            "bounded MoE plan ({}) must cover 64 experts vs naive 8-expert sample ({})",
            bounded_plan.max_rank_peak_bytes(),
            naive_plan.max_rank_peak_bytes()
        );
    }

    #[test]
    fn offline_quote_surfaces_unknowns_and_admission_rejects_zero_or_unknown_capacity() {
        let mut tape = DryRunTape::new("attn-block");
        tape.record_op(
            TapeOp::new("sdpa", vec![vec![1, 4096, 128]], vec![vec![1, 4096, 128]], DType::Bf16)
                .with_vendor_plan("cudnn_sdpa_bshd"),
        );
        tape.set_collective_bytes_per_rank(vec![64 * 1024 * 1024, 128 * 1024 * 1024]);

        // Offline quote explicitly surfaces unresolved vendor workspace unknowns, while unknown
        // or zero device capacity is STILL refused first before UnresolvedUnknowns.
        let offline_plan = DevicePrepPlan::prepare(&tape, &OfflineUnknownResolver, 2);
        let quote = offline_plan.offline_quote();
        assert!(quote.has_unknowns());
        assert_eq!(quote.unknowns.len(), 1);
        assert!(matches!(
            offline_plan.check_admission(&[
                DeviceRankCapacity {
                    rank: 0,
                    total_bytes: None,
                    usable_bytes: None,
                },
                DeviceRankCapacity {
                    rank: 1,
                    total_bytes: Some(24 << 30),
                    usable_bytes: Some(20 << 30),
                },
            ]),
            Err(AdmissionError::UnknownDeviceCapacity { rank: 0 })
        ));
        assert!(matches!(
            offline_plan.check_admission(&[
                DeviceRankCapacity {
                    rank: 0,
                    total_bytes: Some(24 << 30),
                    usable_bytes: Some(20 << 30),
                },
                DeviceRankCapacity {
                    rank: 1,
                    total_bytes: Some(24 << 30),
                    usable_bytes: Some(0),
                },
            ]),
            Err(AdmissionError::ZeroUsableCapacity { rank: 1, .. })
        ));
        assert!(matches!(
            offline_plan.check_admission(&[
                DeviceRankCapacity {
                    rank: 0,
                    total_bytes: Some(24 << 30),
                    usable_bytes: Some(20 << 30),
                },
                DeviceRankCapacity {
                    rank: 1,
                    total_bytes: Some(24 << 30),
                    usable_bytes: Some(20 << 30),
                },
            ]),
            Err(AdmissionError::UnresolvedUnknowns { .. })
        ));

        // Resolved plan refuses unknown capacity, refuses zero capacity on follower rank,
        // distinguishes busy vs impossible, and admits when both ranks fit.
        let resolver = MapWorkspaceResolver::new().with_plan("cudnn_sdpa_bshd", 32 * 1024 * 1024);
        let plan = DevicePrepPlan::prepare(&tape, &resolver, 2);
        assert!(!plan.offline_quote().has_unknowns());
        assert_ne!(plan.per_rank_total_bytes[0], plan.per_rank_total_bytes[1]);

        // Unknown capacity on rank 1 -> refused!
        assert!(matches!(
            plan.check_admission(&[
                DeviceRankCapacity {
                    rank: 0,
                    total_bytes: Some(24 << 30),
                    usable_bytes: Some(20 << 30),
                },
                DeviceRankCapacity {
                    rank: 1,
                    total_bytes: Some(24 << 30),
                    usable_bytes: None,
                },
            ]),
            Err(AdmissionError::UnknownDeviceCapacity { rank: 1 })
        ));

        // Zero usable capacity on follower rank 1 -> refused!
        assert!(matches!(
            plan.check_admission(&[
                DeviceRankCapacity {
                    rank: 0,
                    total_bytes: Some(24 << 30),
                    usable_bytes: Some(20 << 30),
                },
                DeviceRankCapacity {
                    rank: 1,
                    total_bytes: Some(24 << 30),
                    usable_bytes: Some(0),
                },
            ]),
            Err(AdmissionError::ZeroUsableCapacity { rank: 1, .. })
        ));

        // Busy device (fits in total, exceeds usable) vs Impossible request (exceeds total).
        let req1 = plan.per_rank_total_bytes[1];
        assert!(matches!(
            plan.check_admission(&[
                DeviceRankCapacity {
                    rank: 0,
                    total_bytes: Some(24 << 30),
                    usable_bytes: Some(20 << 30),
                },
                DeviceRankCapacity {
                    rank: 1,
                    total_bytes: Some(24 << 30),
                    usable_bytes: Some(req1 - 1),
                },
            ]),
            Err(AdmissionError::DeviceBusy { rank: 1, .. })
        ));
        assert!(matches!(
            plan.check_admission(&[
                DeviceRankCapacity {
                    rank: 0,
                    total_bytes: Some(24 << 30),
                    usable_bytes: Some(20 << 30),
                },
                DeviceRankCapacity {
                    rank: 1,
                    total_bytes: Some(req1 - 1),
                    usable_bytes: Some(req1 - 1),
                },
            ]),
            Err(AdmissionError::ImpossibleRequest { rank: 1, .. })
        ));

        // Valid multi-rank admission succeeds atomically.
        let res = plan
            .check_admission(&[
                DeviceRankCapacity {
                    rank: 0,
                    total_bytes: Some(24 << 30),
                    usable_bytes: Some(20 << 30),
                },
                DeviceRankCapacity {
                    rank: 1,
                    total_bytes: Some(24 << 30),
                    usable_bytes: Some(20 << 30),
                },
            ])
            .expect("valid capacities must be admitted");
        assert_eq!(res.reserved_bytes_per_rank, plan.per_rank_total_bytes);
    }

    #[test]
    fn model_rename_does_not_change_plan_or_fingerprint_and_aliases_deduplicate_extents() {
        let build = |label: &str| {
            let mut tape = DryRunTape::new(label);
            // Two views sharing alias_group = 7 must share ONE physical extent, not double count.
            tape.record_op(
                TapeOp::new("alloc_hidden", vec![], vec![vec![1, 2048, 2048]], DType::Bf16)
                    .with_alias_group(7)
                    .with_release_after(2),
            );
            tape.record_op(
                TapeOp::new("reshape_view", vec![vec![1, 2048, 2048]], vec![vec![1, 2048, 16, 128]], DType::Bf16)
                    .with_alias_group(7)
                    .with_release_after(2),
            );
            tape.record_op(
                TapeOp::new("proj_out", vec![vec![1, 2048, 16, 128]], vec![vec![1, 2048, 2048]], DType::Bf16)
                    .with_release_after(2),
            );
            tape
        };
        let resolver = MapWorkspaceResolver::new();
        let plan_a = DevicePrepPlan::prepare(&build("alpha-model-name"), &resolver, 1);
        let plan_b = DevicePrepPlan::prepare(&build("completely-different-name"), &resolver, 1);
        assert_eq!(plan_a, plan_b);
        // 1*2048*2048*2 = 8 MiB; aliased view shares that 8 MiB, plus 8 MiB proj_out = 16 MiB (not 24 MiB!).
        assert_eq!(plan_a.activation_peak_bytes, 16 * 1024 * 1024);
    }

    #[test]
    fn vendor_plan_tag_parser_covers_sdpa_conv2d_conv3d_and_fails_closed() {
        assert_eq!(parse_vendor_plan_tag("sdpa:b=1,sq=4096,sk=4096,hq=24,hkv=8,d=128,causal=1,dtype=bf16").unwrap(),
            ParsedVendorPlanTag::Sdpa { b: 1, sq: 4096, sk: 4096, hq: 24, hkv: 8, d: 128, causal: true, has_bias: false, dtype: DType::Bf16, backend: AttentionBackend::Auto, arch: None, bias_dims: None, bias_dtype: None, strides: [4096 * 3072, 3072, 4096 * 1024, 1024, 4096 * 1024, 1024, 4096 * 3072, 3072], aligned_16b: true });
        assert_eq!(parse_vendor_plan_tag("sdpa:b=1,sq=16,sk=16,hq=8,hkv=8,d=128,causal=0,dtype=f32").unwrap(),
            ParsedVendorPlanTag::Sdpa { b: 1, sq: 16, sk: 16, hq: 8, hkv: 8, d: 128, causal: false, has_bias: false, dtype: DType::F32, backend: AttentionBackend::Auto, arch: None, bias_dims: None, bias_dtype: None, strides: [16 * 1024, 1024, 16 * 1024, 1024, 16 * 1024, 1024, 16 * 1024, 1024], aligned_16b: true });
        assert_eq!(parse_vendor_plan_tag("conv2d:n=1,ci=16,hi=32,wi=32,co=32,kh=3,kw=3,sh=1,sw=1,ph=1,pw=1,dh=1,dw=1,g=1,layout=nhwc,dtype=fp16").unwrap(),
            ParsedVendorPlanTag::Conv2d { n: 1, ci: 16, hi: 32, wi: 32, co: 32, kh: 3, kw: 3, sh: 1, sw: 1, ph: 1, pw: 1, dh: 1, dw: 1, groups: 1, is_nhwc: true, dtype: DType::Fp16 });
        assert_eq!(parse_vendor_plan_tag("conv2d:n=1,ci=180,hi=64,wi=64,co=180,kh=3,kw=3,sh=1,sw=1,ph=1,pw=1,dh=1,dw=1,g=180,layout=nchw,dtype=f32").unwrap(),
            ParsedVendorPlanTag::Conv2d { n: 1, ci: 180, hi: 64, wi: 64, co: 180, kh: 3, kw: 3, sh: 1, sw: 1, ph: 1, pw: 1, dh: 1, dw: 1, groups: 180, is_nhwc: false, dtype: DType::F32 });
        assert_eq!(parse_vendor_plan_tag("conv3d:n=1,ci=8,ti=4,hi=16,wi=16,co=16,kt=3,kh=3,kw=3,st=1,sh=1,sw=1,ptl=2,ptr=0,ph=1,pw=1,layout=ndhwc,dtype=f32").unwrap(),
            ParsedVendorPlanTag::Conv3d { n: 1, ci: 8, ti: 4, hi: 16, wi: 16, co: 16, kt: 3, kh: 3, kw: 3, st: 1, sh: 1, sw: 1, ptl: 2, ptr: 0, ph: 1, pw: 1, dlt: 1, dlh: 1, dlw: 1, dtype: DType::F32, is_ndhwc: true });
        assert!(parse_vendor_plan_tag("sdpa:b=1,sq=16,sk=16,hq=7,hkv=3,d=128,causal=0,dtype=bf16").is_err());
        assert!(parse_vendor_plan_tag("sdpa:b=1,sq=16,sk=16,hq=8,hkv=8,d=128,causal=0,dtype=i8").is_err());
        assert!(parse_vendor_plan_tag("conv2d:n=1,ci=16,hi=32,wi=32,co=32,kh=3,kw=3,sh=1,sw=1,ph=1,pw=1,dh=1,dw=1,g=5,layout=nchw,dtype=f32").is_err());
        assert!(parse_vendor_plan_tag("unknown:foo=1").is_err());

        // CUDA SDPA still fails closed on dtype=f32 (CUDA SDPA requires BF16/FP16), while F32 +
        // depthwise Conv2d resolve deterministically without Unknowns (N3).
        let q = |op_name: &str, tag: &str, dtype: DType| WorkspaceQuery {
            op_index: 0, op_name: op_name.into(), vendor_plan_tag: tag.into(),
            input_shapes: vec![], output_shapes: vec![], dtype,
        };
        assert!(matches!(
            CudaFallbackWorkspaceResolver.resolve_workspace(&q("sdpa", "sdpa:b=1,sq=16,sk=16,hq=8,hkv=8,d=128,causal=0,dtype=f32", DType::F32)),
            WorkspaceResolution::Unknown { .. }
        ));
        assert!(matches!(
            CudaFallbackWorkspaceResolver.resolve_workspace(&q("sdpa", "sdpa:b=1,sq=16,sk=16,hq=8,hkv=8,d=128,causal=0,dtype=bf16", DType::Bf16)),
            WorkspaceResolution::Unknown { .. }
        ));
        let dw_tag = "conv2d:n=1,ci=180,hi=64,wi=64,co=180,kh=3,kw=3,sh=1,sw=1,ph=1,pw=1,dh=1,dw=1,g=180,layout=nchw,dtype=f32";
        assert_eq!(
            CudaFallbackWorkspaceResolver.resolve_workspace(&q("conv2d", dw_tag, DType::F32)),
            WorkspaceResolution::Resolved(0)
        );
        let f32_tag = "conv2d:n=1,ci=180,hi=64,wi=64,co=64,kh=3,kw=3,sh=1,sw=1,ph=1,pw=1,dh=1,dw=1,g=1,layout=nchw,dtype=f32";
        let expected_f32_ws = (64 * (180 * 9) * 4) + (64 * 64 * 4);
        assert_eq!(
            CudaFallbackWorkspaceResolver.resolve_workspace(&q("conv2d", f32_tag, DType::F32)),
            WorkspaceResolution::Resolved(expected_f32_ws)
        );
        // BF16 Conv2d falls back to exact strip-tiled im2col when cuDNN declines (Ok(None)).
        let bf16_tag = "conv2d:n=1,ci=3,hi=64,wi=64,co=128,kh=3,kw=3,sh=1,sw=1,ph=1,pw=1,dh=1,dw=1,g=1,layout=nchw,dtype=bf16";
        let resolved_bf16 = resolve_cuda_vendor_workspace_detail_with(
            &q("conv2d", bf16_tag, DType::Bf16), SmArch::Sm89, CudaSdpaCaps::for_arch(SmArch::Sm89, true), true, |_| Ok(None), |_, _| Ok(None),
        ).into_resolution();
        let (min_col, min_out) = conv2d_f16_im2col_fallback_scratch(1, 3, 128, 3, 3, 64).unwrap();
        assert_eq!(resolved_bf16, WorkspaceResolution::Resolved(min_col + min_out));

        // B1 unified CUDA SDPA selector: non-cuDNN ops NEVER call cuDNN; cuDNN ops rebind to native
        // fallbacks (including causal d=128 -> flash_attention_d128_causal) on Ok(None) and fail
        // closed with named kernel & workspace=unknown on bias=1, causal d!=128, d>512, or real Err.
        let caps_sm120 = CudaSdpaCaps::for_arch(SmArch::Sm120, true);
        let run_sdpa = |tag: &str, dtype: DType, caps: CudaSdpaCaps, cudnn_res: std::result::Result<Option<u64>, String>| {
            let mut called = 0usize;
            let res = resolve_cuda_vendor_workspace_detail_with(&q("sdpa", tag, dtype), SmArch::Sm120, caps, true, |_| {
                called += 1;
                cudnn_res.clone()
            }, |_, _| Ok(Some(42_000_000)));
            (res, called)
        };
        let int8_dry_ws = crate::v1::nn::attention::dry_run_attn_workspace_bytes(
            SmArch::Sm120, AttentionBackend::Int8Mma, 1, 24, 24, 4096, 4096, 128, true, false, false, false,
        ) as u64;
        assert_eq!(
            run_sdpa("sdpa:b=1,sq=4096,sk=4096,hq=24,hkv=24,d=128,causal=0,dtype=bf16,backend=int8-mma", DType::Bf16, caps_sm120, Ok(Some(999))),
            (WorkspaceResolutionDetail::Resolved { workspace_bytes: 42_000_000, kernel: Some("int8_mma".into()), scratch_dry_run_bytes: Some(int8_dry_ws) }, 0)
        );
        assert_eq!(
            run_sdpa("sdpa:b=1,sq=4096,sk=4096,hq=24,hkv=24,d=128,causal=0,dtype=bf16,backend=fp16-accum", DType::Bf16, caps_sm120, Ok(Some(999))),
            (WorkspaceResolutionDetail::Resolved { workspace_bytes: 0, kernel: Some("flash_attention_fp16acc".into()), scratch_dry_run_bytes: Some(0) }, 0)
        );
        assert_eq!(
            run_sdpa("sdpa:b=1,sq=1024,sk=1024,hq=1,hkv=1,d=512,causal=0,dtype=bf16,backend=auto", DType::Bf16, caps_sm120, Ok(Some(999))),
            (WorkspaceResolutionDetail::Resolved { workspace_bytes: 1024 * 1024 * 2, kernel: Some("tiled_single_head_d512".into()), scratch_dry_run_bytes: Some(0) }, 0)
        );
        assert_eq!(
            run_sdpa("sdpa:b=1,sq=4096,sk=4096,hq=24,hkv=24,d=128,causal=0,dtype=bf16,backend=cudnn", DType::Bf16, caps_sm120, Ok(Some(4096))),
            (WorkspaceResolutionDetail::Resolved { workspace_bytes: 4096, kernel: Some("cudnn_sdpa".into()), scratch_dry_run_bytes: None }, 1)
        );
        assert_eq!(
            run_sdpa("sdpa:b=1,sq=4096,sk=4096,hq=24,hkv=24,d=128,causal=0,dtype=bf16,backend=cudnn", DType::Bf16, caps_sm120, Ok(None)),
            (WorkspaceResolutionDetail::Resolved { workspace_bytes: 0, kernel: Some("flash_attention_d128".into()), scratch_dry_run_bytes: Some(0) }, 1)
        );
        assert_eq!(
            run_sdpa("sdpa:b=1,sq=512,sk=1024,hq=24,hkv=24,d=128,causal=1,dtype=bf16,backend=auto", DType::Bf16, caps_sm120, Ok(None)),
            (WorkspaceResolutionDetail::Resolved { workspace_bytes: 0, kernel: Some("flash_attention_d128_causal".into()), scratch_dry_run_bytes: Some(0) }, 1)
        );
        assert_eq!(
            run_sdpa("sdpa:b=1,sq=512,sk=1024,hq=16,hkv=4,d=128,causal=0,dtype=bf16,backend=auto", DType::Bf16, caps_sm120, Ok(None)),
            (WorkspaceResolutionDetail::Resolved { workspace_bytes: 2 * 1024 * 16 * 128 * 2, kernel: Some("flash_attention_d128".into()), scratch_dry_run_bytes: Some(0) }, 1)
        );
        for (tag, exp_k, res) in [
            ("sdpa:b=1,sq=64,sk=64,hq=8,hkv=8,d=128,causal=0,dtype=bf16,bias=1,backend=auto", Some("cudnn_sdpa_ex_bias"), Ok(None)),
            ("sdpa:b=1,sq=64,sk=64,hq=8,hkv=8,d=64,causal=1,dtype=bf16,backend=auto", Some("cudnn_sdpa_causal"), Ok(None)),
            ("sdpa:b=1,sq=64,sk=64,hq=8,hkv=8,d=128,causal=0,dtype=bf16,backend=cudnn", Some("cudnn_sdpa"), Err("cuda OOM".into())),
            ("sdpa:b=1,sq=64,sk=64,hq=8,hkv=8,d=640,causal=0,dtype=bf16,backend=auto", None, Ok(None)),
            ("sdpa:b=1,sq=65,sk=64,hq=8,hkv=8,d=128,causal=1,dtype=bf16,backend=auto", None, Ok(Some(0))),
            ("sdpa:b=1,sq=65,sk=64,hq=8,hkv=8,d=128,causal=1,dtype=bf16,backend=flash-attention", None, Ok(Some(0))),
        ] {
            let (out, called) = run_sdpa(tag, DType::Bf16, caps_sm120, res);
            assert!(matches!(out, WorkspaceResolutionDetail::Unknown { ref kernel, workspace_bytes: None, .. } if kernel.as_deref() == exp_k), "tag={tag} out={out:?}");
            if exp_k.is_none() {
                assert_eq!(called, 0, "refused selector tag={tag} must not query cuDNN");
            }
        }
        let (fp16_sq_gt_sk, fp16_called) = run_sdpa(
            "sdpa:b=1,sq=65,sk=64,hq=8,hkv=8,d=128,causal=1,dtype=fp16,backend=auto",
            DType::Fp16,
            caps_sm120,
            Ok(Some(0)),
        );
        assert!(matches!(fp16_sq_gt_sk, WorkspaceResolutionDetail::Unknown { kernel: None, workspace_bytes: None, .. }));
        assert_eq!(fp16_called, 0);

        // DevicePrepPlan records chosen kernels in `planned_kernel_counts` & `resolved_vendor_ops`.
        struct MockCudaResolver(CudaSdpaCaps);
        impl WorkspaceResolver for MockCudaResolver {
            fn resolve_workspace(&self, q: &WorkspaceQuery) -> WorkspaceResolution { self.resolve_workspace_detail(q).into_resolution() }
            fn resolve_workspace_detail(&self, q: &WorkspaceQuery) -> WorkspaceResolutionDetail {
                resolve_cuda_vendor_workspace_detail_with(q, SmArch::Sm120, self.0, true, |_| Ok(None), |_, _| Ok(None))
            }
        }
        let mut ktape = DryRunTape::new("qwen-plan-counts");
        ktape.record_op(TapeOp::new("sdpa", vec![], vec![vec![1, 512, 24, 128]], DType::Bf16).with_vendor_plan("sdpa:b=1,sq=512,sk=512,hq=24,hkv=24,d=128,causal=1,dtype=bf16,backend=auto"));
        ktape.record_op(TapeOp::new("sdpa", vec![], vec![vec![1, 4096, 24, 128]], DType::Bf16).with_vendor_plan("sdpa:b=1,sq=4096,sk=4096,hq=24,hkv=24,d=128,causal=0,dtype=bf16,backend=auto"));
        let kplan = DevicePrepPlan::prepare(&ktape, &MockCudaResolver(caps_sm120), 1);
        assert!(kplan.unknowns.is_empty());
        assert_eq!(kplan.planned_kernel_counts.get("flash_attention_d128_causal"), Some(&1));
        assert_eq!(kplan.planned_kernel_counts.get("flash_attention_d128"), Some(&1));
        assert_eq!(kplan.resolved_vendor_ops.len(), 2);
        #[cfg(feature = "cuda")]
        {
            // Verify bit-exact parity with cuda_ffi's strip-tiled im2col scratch helpers!
            let (ffi_f32_c, ffi_f32_o) = crate::cuda_ffi::conv2d_f32_im2col_min_scratch_bytes(1, 180, 64, 3, 3, 64).unwrap();
            assert_eq!((ffi_f32_c as u64) + (ffi_f32_o as u64), expected_f32_ws);
            let (ffi_bf16_c, ffi_bf16_o) = crate::cuda_ffi::conv2d_im2col_min_scratch_bytes(1, 3, 128, 3, 3, 64).unwrap();
            assert_eq!((ffi_bf16_c as u64, ffi_bf16_o as u64), (min_col, min_out));

            let resolver = CudaWorkspaceResolver::new(&crate::v1::engine::Engine::cpu(crate::kernels::SmArch::Sm89));
            let mut tape = DryRunTape::new("cpu-fail-closed");
            tape.record_op(TapeOp::new("sdpa", vec![], vec![vec![1, 64, 8, 128]], DType::Bf16).with_vendor_plan("sdpa:b=1,sq=64,sk=64,hq=8,hkv=8,d=128,causal=0,dtype=bf16"));
            let plan = DevicePrepPlan::prepare(&tape, &resolver, 1);
            assert_eq!(plan.unknowns.len(), 1);
            assert!(matches!(plan.check_admission(&[DeviceRankCapacity { rank: 0, total_bytes: Some(24 << 30), usable_bytes: Some(20 << 30) }]), Err(AdmissionError::UnresolvedUnknowns { .. })));
        }
    }

    #[test]
    fn metal_workspace_resolver_resolves_sdpa_conv2d_conv3d_without_unknowns() {
        let mut tape = DryRunTape::new("metal-dit-and-conv");
        tape.record_op(
            TapeOp::new("sdpa", vec![], vec![vec![1, 64, 8, 128]], DType::Bf16)
                .with_vendor_plan("sdpa:b=1,sq=64,sk=64,hq=8,hkv=8,d=128,causal=0,dtype=bf16"),
        );
        tape.record_op(
            TapeOp::new("sdpa_f32", vec![], vec![vec![1, 16, 4, 64]], DType::F32)
                .with_vendor_plan("sdpa:b=1,sq=16,sk=16,hq=4,hkv=4,d=64,causal=1,dtype=f32"),
        );
        tape.record_op(
            TapeOp::new("conv2d_f32", vec![], vec![vec![1, 64, 32, 32]], DType::F32)
                .with_vendor_plan("conv2d:n=1,ci=16,hi=32,wi=32,co=64,kh=3,kw=3,sh=1,sw=1,ph=1,pw=1,dh=1,dw=1,g=1,layout=nchw,dtype=f32"),
        );
        tape.record_op(
            TapeOp::new("conv2d_dw", vec![], vec![vec![1, 64, 32, 32]], DType::F32)
                .with_vendor_plan("conv2d:n=1,ci=64,hi=32,wi=32,co=64,kh=3,kw=3,sh=1,sw=1,ph=1,pw=1,dh=1,dw=1,g=64,layout=nchw,dtype=f32"),
        );
        tape.record_op(
            TapeOp::new("conv3d", vec![], vec![vec![1, 16, 4, 16, 16]], DType::Bf16)
                .with_vendor_plan("conv3d:n=1,ci=8,ti=4,hi=16,wi=16,co=16,kt=3,kh=3,kw=3,st=1,sh=1,sw=1,ptl=2,ptr=0,ph=1,pw=1,layout=ndhwc,dtype=bf16"),
        );

        let plan = DevicePrepPlan::prepare(&tape, &MetalWorkspaceResolver, 1);
        assert!(plan.unknowns.is_empty(), "MetalWorkspaceResolver must resolve all valid sdpa/conv2d/conv3d tags, got {:?}", plan.unknowns);
        assert!(plan.vendor_workspace_bytes > 0, "Metal Conv2d im2col scratch must be budgeted");
        assert!(plan.check_admission(&[DeviceRankCapacity { rank: 0, total_bytes: Some(16 << 30), usable_bytes: Some(12 << 30) }]).is_ok());

        // Oversized head_dim > 256 still fails closed on Metal.
        let mut bad = DryRunTape::new("metal-bad-sdpa");
        bad.record_op(
            TapeOp::new("sdpa", vec![], vec![vec![1, 16, 4, 512]], DType::Bf16)
                .with_vendor_plan("sdpa:b=1,sq=16,sk=16,hq=4,hkv=4,d=512,causal=0,dtype=bf16"),
        );
        let bad_plan = DevicePrepPlan::prepare(&bad, &MetalWorkspaceResolver, 1);
        assert_eq!(bad_plan.unknowns.len(), 1);
    }

    #[test]
    fn admission_checks_unequal_rank_budgets_zero_follower_and_busy_vs_impossible() {
        const MIB: u64 = 1024 * 1024;
        let cap = |rank, total_bytes, usable_bytes| DeviceRankCapacity { rank, total_bytes, usable_bytes };
        let ok_r0 = cap(0, Some(24 << 30), Some(20 << 30));
        // Even a 0-byte plan refuses follower usable == 0 and total == 0/None.
        let empty = DevicePrepPlan::prepare(&DryRunTape::new("empty"), &MapWorkspaceResolver::new(), 2);
        assert!(matches!(empty.check_admission(&[ok_r0, cap(1, Some(24 << 30), Some(0))]), Err(AdmissionError::ZeroUsableCapacity { rank: 1, .. })));
        assert!(matches!(empty.check_admission(&[ok_r0, cap(1, Some(0), Some(1024))]), Err(AdmissionError::UnknownDeviceCapacity { rank: 1 })));
        assert!(matches!(empty.check_admission(&[ok_r0, cap(1, None, Some(1024))]), Err(AdmissionError::UnknownDeviceCapacity { rank: 1 })));
        // Unequal per-rank budgets checked independently per rank: DeviceBusy vs ImpossibleRequest.
        let mut tape = DryRunTape::new("hetero");
        tape.record_op(TapeOp::new("linear", vec![], vec![vec![1, 1024, 1024]], DType::Bf16));
        tape.set_collective_bytes_per_rank(vec![100 * MIB, 400 * MIB]);
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 2);
        let (req0, req1) = (plan.per_rank_total_bytes[0], plan.per_rank_total_bytes[1]);
        assert!(req1 > req0);
        assert!(matches!(plan.check_admission(&[ok_r0, cap(1, Some(req1 + 64 * MIB), Some(req1 - MIB))]), Err(AdmissionError::DeviceBusy { rank: 1, .. })));
        assert!(matches!(plan.check_admission(&[ok_r0, cap(1, Some(req1 - MIB), Some(req1 - MIB))]), Err(AdmissionError::ImpossibleRequest { rank: 1, .. })));
        assert_eq!(plan.check_admission(&[cap(0, Some(req0 + MIB), Some(req0)), cap(1, Some(req1 + MIB), Some(req1))]).unwrap().reserved_bytes_per_rank, vec![req0, req1]);
    }

    #[test]
    fn step_verifier_dynamic_bounds_and_overshoot_enforcement() {
        const MIB: u64 = 1024 * 1024;
        let mut moe_tape = DryRunTape::new("moe");
        moe_tape.record_op(TapeOp::new("dynamic_bound", vec![], vec![], DType::U8).with_dynamic_bound(DynamicBound::MaxActiveExperts { routed_experts: 2, max_active_experts: 8, bytes_per_expert: 2 * MIB }));
        moe_tape.record_op(TapeOp::new("moe_grouped_gemm", vec![], vec![vec![1, 1024, 1024]], DType::Bf16));
        let moe_plan = DevicePrepPlan::prepare(&moe_tape, &MapWorkspaceResolver::new(), 1);
        let mut v = StepVerifier::strict(&moe_tape, &moe_plan);
        v.record_op("moe_grouped_gemm", 2 * MIB);
        v.record_op("moe_grouped_gemm", 2 * MIB);
        assert!(v.finish_with_observed(16 * MIB, 0).is_ok());
        let mut bad_op = StepVerifier::strict(&moe_tape, &moe_plan);
        bad_op.record_op("undeclared_conv", 2 * MIB);
        assert!(bad_op.finish_with_observed(2 * MIB, 0).unwrap_err().op_mismatch.is_some());
        let mut bad_mem = StepVerifier::strict(&moe_tape, &moe_plan);
        bad_mem.record_op("moe_grouped_gemm", 2 * MIB);
        let err = bad_mem.finish_with_observed(moe_plan.max_rank_peak_bytes() + MIB, 0).unwrap_err();
        assert!(err.observed_bytes > err.planned_bytes);

        let mut reg_tape = DryRunTape::new("regime");
        reg_tape.record_op(TapeOp::new("dynamic_bound", vec![], vec![], DType::U8).with_dynamic_bound(DynamicBound::RegimeTransition { regime_name: "sparse".into(), transition_step: 4, worst_case_batch: 2, extra_bytes: 4 * MIB }));
        reg_tape.record_op(TapeOp::new("linear", vec![], vec![vec![1, 1024, 1024]], DType::Bf16));
        let reg_plan = DevicePrepPlan::prepare(&reg_tape, &MapWorkspaceResolver::new(), 1);
        let (mut pre, mut post) = (StepVerifier::strict(&reg_tape, &reg_plan), StepVerifier::strict(&reg_tape, &reg_plan));
        pre.observe_step_index(1);
        pre.record_op("sdpa", 2 * MIB);
        assert!(pre.finish_with_observed(2 * MIB, 0).unwrap_err().op_mismatch.is_some());
        post.observe_step_index(4);
        post.record_op("sdpa", 4 * MIB);
        assert!(post.finish_with_observed(4 * MIB, 0).is_ok());
    }

    #[test]
    fn step_verifier_scoped_regions_reject_missing_mandatory_ops_and_swaps() {
        const MIB: u64 = 1024 * 1024;
        let op = |n| TapeOp::new(n, vec![], vec![vec![1, 1024, 1024]], DType::Bf16);
        let run = |tape: &DryRunTape, plan: &DevicePrepPlan, step: u64, ops: &[&str]| {
            let mut v = StepVerifier::strict(tape, plan);
            v.observe_step_index(step);
            for &name in ops { v.record_op(name, 2 * MIB); }
            v.finish_with_observed(4 * MIB, 0)
        };
        let mut tape = DryRunTape::new("scoped-tile");
        tape.record_op(op("mandatory_pre"));
        tape.with_dynamic_region(DynamicBound::TilePlanBound { max_tiles: 4, tile_activation_bytes: 2 * MIB, spatial_overlap_bytes: 0 }, |t| {
            t.record_op(op("tile_a"));
            t.record_op(op("tile_b"));
        });
        tape.record_op(op("mandatory_post"));
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);

        assert!(run(&tape, &plan, 0, &["mandatory_pre", "tile_a", "tile_b", "tile_a", "tile_b", "mandatory_post"]).is_ok());
        // (a) Missing mandatory op BEFORE or AFTER tiled region MUST FAIL!
        let err = run(&tape, &plan, 0, &["tile_a", "tile_b", "mandatory_post"]).unwrap_err();
        assert_eq!(err.limit_kind, None);
        assert!(err.op_mismatch.as_deref().is_some_and(|m| m.contains("index 0") && m.contains("mandatory_pre") && m.contains("tile_a")));
        let err = run(&tape, &plan, 0, &["mandatory_pre", "tile_a", "tile_b"]).unwrap_err();
        assert!(err.op_mismatch.as_deref().is_some_and(|m| m.contains("index 3") && m.contains("mandatory_post")));
        // (b) Swapping [tile_a, tile_b] -> [tile_a, tile_a] MUST FAIL (never unordered membership)!
        let err = run(&tape, &plan, 0, &["mandatory_pre", "tile_a", "tile_a", "mandatory_post"]).unwrap_err();
        assert!(err.op_mismatch.as_deref().is_some_and(|m| m.contains("index 2") && m.contains("tile_b") && m.contains("tile_a")));

        // Scoped RegimeTransition relaxes ONLY its region; mandatory ops outside MUST still match!
        let mut rt = DryRunTape::new("scoped-regime");
        rt.record_op(op("mandatory_pre"));
        rt.with_dynamic_region(DynamicBound::RegimeTransition { regime_name: "sol_sparse".into(), transition_step: 4, worst_case_batch: 1, extra_bytes: 2 * MIB }, |t| {
            t.record_op(op("dense_sdpa"));
        });
        rt.record_op(op("mandatory_post"));
        let rt_plan = DevicePrepPlan::prepare(&rt, &MapWorkspaceResolver::new(), 1);
        assert!(run(&rt, &rt_plan, 4, &["mandatory_pre", "sol_plan", "sol_sparse_sdpa", "mandatory_post"]).is_ok());
        assert!(run(&rt, &rt_plan, 4, &["mandatory_pre", "sol_sparse_sdpa"]).unwrap_err().op_mismatch.as_deref().is_some_and(|m| m.contains("mandatory_post")));
        assert!(run(&rt, &rt_plan, 1, &["mandatory_pre", "sol_sparse_sdpa", "mandatory_post"]).unwrap_err().op_mismatch.as_deref().is_some_and(|m| m.contains("index 1") && m.contains("dense_sdpa")));
    }

    #[test]
    fn step_verifier_ordered_fusion_rules_and_scratch_vs_total_limit_discrimination() {
        const MIB: u64 = 1024 * 1024;
        let op = |n| TapeOp::new(n, vec![], vec![vec![1, 1024, 1024]], DType::Bf16);
        let mut tape = DryRunTape::new("evt-fusion");
        for name in ["rms_norm", "linear_quant", "gate_residual_in_place", "silu"] { tape.record_op(op(name)); }
        tape.set_persistent_bytes(4 * MIB);
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);
        let evt_rule = FusionRule::new(["linear_quant", "gate_residual_in_place"], ["linear_quant_evt"]);
        let run = |ops: &[(&str, u64)], scratch: u64| {
            let mut v = StepVerifier::strict(&tape, &plan).with_fusion_rule(evt_rule.clone());
            for &(name, b) in ops { v.record_op(name, b); }
            v.finish_with_observed(scratch, 0)
        };

        // (d) Declared ordered fusion pair within planned bytes PASSES; unfused exact ALSO passes.
        assert!(run(&[("rms_norm", 2 * MIB), ("linear_quant_evt", 2 * MIB), ("silu", 2 * MIB)], 6 * MIB).is_ok());
        assert!(run(&[("rms_norm", 2 * MIB), ("linear_quant", 2 * MIB), ("gate_residual_in_place", 2 * MIB), ("silu", 2 * MIB)], 8 * MIB).is_ok());
        // (c) Unrelated extra op in unfused run MUST FAIL with exact index + planned vs observed!
        let err = run(&[("rms_norm", 2 * MIB), ("linear_quant", 2 * MIB), ("gate_residual_in_place", 2 * MIB), ("lora_rogue_extra", 2 * MIB), ("silu", 2 * MIB)], 8 * MIB).unwrap_err();
        assert_eq!(err.limit_kind, None);
        assert!(err.op_mismatch.as_deref().is_some_and(|m| m.contains("index 3") && m.contains("silu") && m.contains("lora_rogue_extra")));
        // Undeclared fusion op MUST FAIL!
        let err = run(&[("rms_norm", 2 * MIB), ("undeclared_evt", 2 * MIB), ("silu", 2 * MIB)], 6 * MIB).unwrap_err();
        assert!(err.op_mismatch.as_deref().is_some_and(|m| m.contains("index 1") && m.contains("linear_quant") && m.contains("undeclared_evt")));
        // Declared fusion exceeding fused output byte bound MUST FAIL!
        let err = run(&[("rms_norm", 2 * MIB), ("linear_quant_evt", 6 * MIB), ("silu", 2 * MIB)], 6 * MIB).unwrap_err();
        assert!(err.op_mismatch.as_deref().is_some_and(|m| m.contains("index 1") && m.contains("linear_quant_evt")));
        // Scratch ceiling vs total-bytes limit discrimination!
        let err = run(&[("rms_norm", 2 * MIB), ("linear_quant_evt", 2 * MIB), ("silu", 2 * MIB)], plan.activation_peak_bytes + MIB).unwrap_err();
        assert_eq!(err.limit_kind, Some(VerificationLimitKind::ScratchBytes));
        assert_eq!((err.planned_bytes, err.observed_bytes), (plan.activation_peak_bytes, plan.activation_peak_bytes + MIB));
        assert!(err.to_string().contains("scratch_bytes_exceeded"));
        let err = run(&[("rms_norm", 2 * MIB), ("linear_quant_evt", 2 * MIB), ("silu", 2 * MIB)], plan.max_rank_peak_bytes() + MIB).unwrap_err();
        assert_eq!(err.limit_kind, Some(VerificationLimitKind::TotalBytes));
        assert!(err.to_string().contains("total_bytes_exceeded"));
    }

    #[test]
    fn step_verifier_observe_only_vs_strict_and_step_persistent_delta_enforcement() {
        const MIB: u64 = 1024 * 1024;
        assert_eq!(StepVerificationMode::default(), StepVerificationMode::ObserveOnly);
        assert_eq!((StepVerificationMode::ObserveOnly.as_str(), StepVerificationMode::Strict.as_str()), ("observe_only", "strict"));
        let mut tape = DryRunTape::new("policy-and-delta");
        tape.record_op(TapeOp::new("rms_norm", vec![], vec![vec![1, 1024, 1024]], DType::Bf16));
        tape.set_persistent_bytes(16 * MIB); // Pre-step persistent state (packed_hidden, rope, etc.)
        tape.set_step_persistent_delta_bytes(0); // Zero in-step persistent allocations expected
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);
        assert_eq!(plan.persistent_state_bytes, 16 * MIB);

        // Default constructors (`for_rank` / `new`) default to production-safe ObserveOnly, while
        // `strict` / `for_rank_strict` explicitly opt into Strict enforcement.
        let base_v = StepVerifier::new(&tape, &plan);
        assert_eq!(base_v.mode(), StepVerificationMode::ObserveOnly);
        assert_eq!(StepVerifier::for_rank(&tape, &plan, 0).mode(), StepVerificationMode::ObserveOnly);
        assert_eq!(StepVerifier::for_rank_strict(&tape, &plan, 0).mode(), StepVerificationMode::Strict);
        assert_eq!(base_v.planned_step_persistent_delta_bytes(), 0);
        assert_eq!(base_v.planned_bytes(), plan.activation_peak_bytes);

        // (d) Clean step verification increments `step_verifier_checked_steps_count()` without quarantine.
        const KEYS: [u64; 5] = [0x5011_0001, 0x5011_0002, 0x5011_0003, 0x5011_0004, 0x5011_0005];
        for k in KEYS { clear_quarantined_plan_key(k); }
        let checked_before = step_verifier_checked_steps_count();
        let mut clean = StepVerifier::for_rank(&tape, &plan, 0).with_schedule_step(0).with_plan_key(KEYS[0]);
        clean.record_op("rms_norm", 2 * MIB);
        let clean_out: StepVerificationOutcome = clean.finish_with_observed(plan.activation_peak_bytes, 0).expect("clean step passes");
        assert!(clean_out.is_clean() && !clean_out.is_quarantined() && !is_plan_key_quarantined(KEYS[0]));
        assert!(step_verifier_checked_steps_count() > checked_before);

        // (b) In-step persistent delta inside total budget: Strict returns Err; ObserveOnly returns Ok + quarantine.
        let (before_count, checked_before) = (step_verifier_mismatch_count(), step_verifier_checked_steps_count());
        let mut strict_pers = StepVerifier::strict(&tape, &plan).with_schedule_step(0).with_plan_key(KEYS[1]);
        strict_pers.record_op("rms_norm", 2 * MIB);
        strict_pers.observe_persistent_alloc(MIB, MIB);
        let err = strict_pers.finish_with_observed(MIB, MIB).unwrap_err();
        assert_eq!(err.limit_kind, Some(VerificationLimitKind::PersistentBytes));
        assert_eq!((err.planned_persistent_bytes, err.observed_persistent_bytes), (0, MIB));
        assert!(err.to_string().contains("persistent_bytes_exceeded") && is_plan_key_quarantined(KEYS[1]));
        assert!(step_verifier_mismatch_count() > before_count && step_verifier_checked_steps_count() > checked_before);

        let (before_obs, checked_before) = (step_verifier_mismatch_count(), step_verifier_checked_steps_count());
        let mut obs_pers = StepVerifier::for_rank(&tape, &plan, 0).with_schedule_step(0).with_plan_key(KEYS[2]);
        obs_pers.record_op("rms_norm", 2 * MIB);
        obs_pers.observe_persistent_alloc(MIB, MIB);
        let pers_out = obs_pers.finish_with_observed(MIB, MIB).expect("ObserveOnly allows PersistentBytes inside total");
        assert_eq!((pers_out.sub_budget_drift(), pers_out.is_quarantined(), pers_out.plan_key), (Some(VerificationLimitKind::PersistentBytes), true, KEYS[2]));
        assert!(is_plan_key_quarantined(KEYS[2]) && step_verifier_mismatch_count() > before_obs && step_verifier_checked_steps_count() > checked_before);

        // (a) Exceeding reserved total memory MUST stop in BOTH ObserveOnly and Strict (`TotalBytes`, B4).
        let (before_total, checked_before) = (step_verifier_mismatch_count(), step_verifier_checked_steps_count());
        let mut obs_total = StepVerifier::for_rank(&tape, &plan, 0).with_schedule_step(0).with_plan_key(KEYS[3]);
        obs_total.record_op("wrong_op", 2 * MIB);
        let err = obs_total.finish_with_observed(plan.activation_peak_bytes + 4 * MIB, 0)
            .expect_err("ObserveOnly must stop when reserved total memory is exceeded");
        assert_eq!(err.limit_kind, Some(VerificationLimitKind::TotalBytes));
        assert!(err.to_string().contains("total_bytes_exceeded") && err.op_mismatch.as_deref().is_some_and(|m| m.contains("wrong_op")));
        assert!(is_plan_key_quarantined(KEYS[3]) && step_verifier_mismatch_count() > before_total && step_verifier_checked_steps_count() > checked_before);
        let mut strict_total = StepVerifier::strict(&tape, &plan).with_schedule_step(0).with_plan_key(KEYS[3]);
        strict_total.record_op("rms_norm", 2 * MIB);
        assert_eq!(strict_total.finish_with_observed(plan.activation_peak_bytes + 4 * MIB, 0).expect_err("Strict stops on TotalBytes").limit_kind, Some(VerificationLimitKind::TotalBytes));

        // (b) ScratchBytes overrun inside total budget: ObserveOnly -> Ok + quarantine; Strict -> Err!
        let mut scratch_tape = DryRunTape::new("policy-scratch-ceiling");
        scratch_tape.record_op(TapeOp::new("p1_1_scratch_subbudget_op", vec![], vec![vec![1, 1024, 1024]], DType::Bf16));
        scratch_tape.set_persistent_bytes(4 * MIB);
        let scratch_plan = DevicePrepPlan::prepare(&scratch_tape, &MapWorkspaceResolver::new(), 1);
        clear_quarantined_plan_key(scratch_plan.op_sequence_fingerprint);
        let checked_before = step_verifier_checked_steps_count();
        let mut obs_scratch = StepVerifier::for_rank(&scratch_tape, &scratch_plan, 0).with_schedule_step(0);
        obs_scratch.record_op("p1_1_scratch_subbudget_op", 2 * MIB);
        let scratch_out = obs_scratch.finish_with_observed(scratch_plan.activation_peak_bytes + MIB, 0)
            .expect("ObserveOnly allows ScratchBytes inside total");
        assert_eq!((scratch_out.sub_budget_drift(), scratch_out.is_quarantined(), scratch_plan.is_quarantined()), (Some(VerificationLimitKind::ScratchBytes), true, true));
        assert!(step_verifier_checked_steps_count() > checked_before);
        let mut strict_scratch = StepVerifier::strict(&scratch_tape, &scratch_plan).with_schedule_step(0);
        strict_scratch.record_op("p1_1_scratch_subbudget_op", 2 * MIB);
        let err = strict_scratch.finish_with_observed(scratch_plan.activation_peak_bytes + MIB, 0).expect_err("Strict fails ScratchBytes");
        assert_eq!(err.limit_kind, Some(VerificationLimitKind::ScratchBytes));
        assert!(err.to_string().contains("scratch_bytes_exceeded"));

        // (c) Op-marker drift WITHIN reserved budget is telemetry-only + quarantine in ObserveOnly and fails in Strict.
        let (before_obs, checked_before) = (step_verifier_mismatch_count(), step_verifier_checked_steps_count());
        let mut obs = StepVerifier::for_rank(&tape, &plan, 0).with_schedule_step(0).with_plan_key(KEYS[4]);
        obs.record_op("wrong_op", 2 * MIB);
        let report = obs.finish_with_observed(plan.activation_peak_bytes, 0)
            .expect("ObserveOnly must record op-marker drift within reserved memory");
        assert_eq!((report.mode, report.schedule_step_index, report.is_quarantined()), (StepVerificationMode::ObserveOnly, 0, true));
        assert!(report.has_mismatch() && !report.is_clean());
        let fail = report.mismatch.as_ref().expect("recorded failure");
        assert_eq!(fail.limit_kind, None);
        assert!(fail.op_mismatch.as_deref().is_some_and(|m| m.contains("wrong_op")));
        assert!(is_plan_key_quarantined(KEYS[4]) && step_verifier_mismatch_count() > before_obs && step_verifier_checked_steps_count() > checked_before);

        let checked_before = step_verifier_checked_steps_count();
        let mut strict = StepVerifier::strict(&tape, &plan).with_schedule_step(0).with_plan_key(KEYS[4]);
        strict.record_op("wrong_op", 2 * MIB);
        let strict_err = strict.finish_with_observed(plan.activation_peak_bytes, 0)
            .expect_err("Strict must hard-fail op-marker drift within budget");
        assert_eq!(strict_err.limit_kind, None);
        assert!(strict_err.op_mismatch.as_deref().is_some_and(|m| m.contains("wrong_op")));
        assert!(step_verifier_checked_steps_count() > checked_before);
        for k in KEYS { clear_quarantined_plan_key(k); }
        clear_quarantined_plan_key(scratch_plan.op_sequence_fingerprint);
    }

    #[test]
    fn step_verification_scope_isolates_concurrent_threads_and_falls_back_unattached() {
        const MIB: u64 = 1024 * 1024;
        const THREAD_B_KEY: u64 = 0x5011_0099;
        clear_quarantined_plan_key(THREAD_B_KEY);
        let mut tape = DryRunTape::new("scoped-concurrency");
        tape.record_op(TapeOp::new("p1_1_scoped_op", vec![], vec![vec![1, 1024, 1024]], DType::Bf16));
        tape.set_persistent_bytes(4 * MIB);
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);
        fn run_one(t: &DryRunTape, p: &DevicePrepPlan, step: u64, key: Option<u64>, hwm: u64) -> StepVerificationReport {
            let mut v = StepVerifier::for_rank(t, p, 0).with_schedule_step(step);
            if let Some(k) = key { v = v.with_plan_key(k); }
            v.record_op("p1_1_scoped_op", 2 << 20);
            v.finish_with_observed(hwm, 0).expect("scoped step")
        }

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let (t_a, p_a, b_a) = (tape.clone(), plan.clone(), Arc::clone(&barrier));
        let ha = std::thread::spawn(move || {
            let scope = enter_step_verification_scope();
            assert!(current_step_verification_scope().is_some());
            b_a.wait();
            for step in 0..3u64 { assert!(run_one(&t_a, &p_a, step, None, p_a.activation_peak_bytes).is_clean()); }
            b_a.wait();
            scope.snapshot()
        });
        let (t_b, p_b, b_b) = (tape.clone(), plan.clone(), Arc::clone(&barrier));
        let hb = std::thread::spawn(move || {
            let scope = enter_step_verification_scope();
            let helper = scope.handle();
            b_b.wait();
            assert!(run_one(&t_b, &p_b, 0, None, p_b.activation_peak_bytes).is_clean());
            assert!(run_one(&t_b, &p_b, 1, Some(THREAD_B_KEY), p_b.activation_peak_bytes + MIB).is_quarantined());
            std::thread::spawn(move || { let _g = helper.enter(); let _ = record_step_verifier_mismatch(); }).join().unwrap();
            b_b.wait();
            scope.snapshot()
        });
        assert_eq!(ha.join().unwrap(), StepVerificationCounts { checked_steps: 3, mismatches: 0, quarantined_plan_keys: 0 });
        assert_eq!(hb.join().unwrap(), StepVerificationCounts { checked_steps: 2, mismatches: 2, quarantined_plan_keys: 1 });
        assert!(is_plan_key_quarantined(THREAD_B_KEY));

        // Nested scope restores enclosing scope cleanly on Drop; unattached calls still update globals.
        {
            let outer = enter_step_verification_scope();
            {
                let inner = enter_step_verification_scope();
                assert!(run_one(&tape, &plan, 0, None, plan.activation_peak_bytes).is_clean());
                assert_eq!(inner.snapshot().checked_steps, 1);
            }
            assert_eq!(outer.snapshot().checked_steps, 0);
            assert!(run_one(&tape, &plan, 0, None, plan.activation_peak_bytes).is_clean());
            assert_eq!(outer.snapshot().checked_steps, 1);
        }
        assert!(current_step_verification_scope().is_none());
        let global_before = step_verifier_checked_steps_count();
        assert!(run_one(&tape, &plan, 0, None, plan.activation_peak_bytes).is_clean());
        assert!(step_verifier_checked_steps_count() > global_before);
        clear_quarantined_plan_key(THREAD_B_KEY);
    }

    #[test]
    fn sidecar_attn_workspace_excess_updates_scratch_without_double_counting() {
        const MIB: u64 = 1024 * 1024;
        const SOL_EXCESS: u64 = 31_274_496; // RTX 5090 step-4 sol_attn_plan excess over native_int8_ws
        let sol_tag = "sdpa:b=1,sq=4096,sk=4096,hq=24,hkv=24,d=128,causal=0,dtype=bf16,backend=sol-int8";
        let cudnn_tag = "sdpa:b=1,sq=4096,sk=4096,hq=24,hkv=24,d=128,causal=0,dtype=bf16,backend=cudnn";
        let dry_ws = crate::v1::nn::attention::dry_run_attn_workspace_bytes(
            SmArch::Sm120, AttentionBackend::BlockSparseInt8Mma, 1, 24, 24, 4096, 4096, 128, true, false, false, false,
        ) as u64;
        assert!(dry_ws > 0);
        struct SidecarMock { arch: SmArch, caps: CudaSdpaCaps, cudnn_ws: Option<u64>, sidecar_ws: Option<u64> }
        impl WorkspaceResolver for SidecarMock {
            fn resolve_workspace(&self, q: &WorkspaceQuery) -> WorkspaceResolution { self.resolve_workspace_detail(q).into_resolution() }
            fn resolve_workspace_detail(&self, q: &WorkspaceQuery) -> WorkspaceResolutionDetail {
                resolve_cuda_vendor_workspace_detail_with(q, self.arch, self.caps, true, |_| Ok(self.cudnn_ws), |_, _| Ok(self.sidecar_ws))
            }
        }
        let caps_sm120 = CudaSdpaCaps::for_arch(SmArch::Sm120, true);
        let build_sol_tape = || {
            let mut tape = DryRunTape::new("sol-sparse-step4");
            tape.record_scratch_event(ScratchArenaEvent::Alloc { arena: 1, alias_group: 1, aligned_bytes: 64 * MIB, epoch: 1 });
            tape.record_scratch_event(ScratchArenaEvent::EnterScope { arena: 1, epoch: 2 });
            tape.record_scratch_event(ScratchArenaEvent::Alloc { arena: 1, alias_group: 2, aligned_bytes: dry_ws, epoch: 2 });
            tape.record_op(TapeOp::new("sdpa", vec![vec![1, 4096, 24, 128]], vec![vec![1, 4096, 24, 128]], DType::Bf16).with_vendor_plan(sol_tag));
            tape.record_scratch_event(ScratchArenaEvent::ReleaseEpoch { arena: 1, epoch: 2 });
            tape.record_transfer("streamed_block", 64 * MIB, 0, 0);
            tape.set_step_persistent_delta_bytes(0);
            tape
        };
        let tape = build_sol_tape();
        let (dry_peak, op_out_bytes) = (tape.scratch_peak_bytes(), 4096u64 * 24 * 128 * 2);
        let base_act_peak = round_up_vmm_page(dry_peak);
        assert_eq!(dry_peak, 64 * MIB + dry_ws);

        // (a) Sidecar `dry_ws + 31_274_496`: activation_peak_bytes & StepVerifier scratch ceiling
        // grow by `round_up_vmm_page(31_274_496)` without double-counting `dry_ws`.
        let excess_plan = DevicePrepPlan::prepare(
            &tape, &SidecarMock { arch: SmArch::Sm120, caps: caps_sm120, cudnn_ws: None, sidecar_ws: Some(dry_ws + SOL_EXCESS) }, 1,
        );
        assert!(excess_plan.unknowns.is_empty());
        assert_eq!((excess_plan.activation_peak_bytes, excess_plan.vendor_workspace_bytes), (base_act_peak + round_up_vmm_page(SOL_EXCESS), 0));
        assert_eq!(excess_plan.per_rank_total_bytes, vec![excess_plan.activation_peak_bytes + 64 * MIB]);
        assert_eq!((excess_plan.resolved_vendor_ops[0].kernel.as_str(), excess_plan.resolved_vendor_ops[0].workspace_bytes), ("sol_int8", dry_ws + SOL_EXCESS));
        let mut ok_v = StepVerifier::strict(&tape, &excess_plan);
        assert_eq!(ok_v.planned_scratch_bytes(), base_act_peak + round_up_vmm_page(SOL_EXCESS));
        ok_v.record_op("sdpa", op_out_bytes);
        assert!(ok_v.finish_with_observed(dry_peak + SOL_EXCESS, 0).expect("dry_peak + SOL_EXCESS passes").is_clean());
        let mut fail_v = StepVerifier::strict(&tape, &excess_plan);
        fail_v.record_op("sdpa", op_out_bytes);
        assert_eq!(fail_v.finish_with_observed(dry_peak + SOL_EXCESS + 2 * MIB, 0).unwrap_err().limit_kind, Some(VerificationLimitKind::ScratchBytes));

        // (b) Sidecar `<= dry_ws`: activation_peak_bytes is unchanged (zero bloat).
        for sidecar_ws in [dry_ws, dry_ws.saturating_sub(4096)] {
            let eq_plan = DevicePrepPlan::prepare(
                &tape, &SidecarMock { arch: SmArch::Sm120, caps: caps_sm120, cudnn_ws: None, sidecar_ws: Some(sidecar_ws) }, 1,
            );
            assert!(eq_plan.unknowns.is_empty());
            assert_eq!((eq_plan.activation_peak_bytes, eq_plan.vendor_workspace_bytes), (base_act_peak, 0));
            assert_eq!(eq_plan.per_rank_total_bytes, vec![base_act_peak + 64 * MIB]);
            assert_eq!(eq_plan.resolved_vendor_ops[0].workspace_bytes, sidecar_ws);
        }

        // (c) cuDNN SDPA workspace (not in `ws_ctx`) still flows into `vendor_workspace_bytes`.
        let mut mixed_tape = build_sol_tape();
        mixed_tape.record_op(TapeOp::new("sdpa", vec![vec![1, 4096, 24, 128]], vec![vec![1, 4096, 24, 128]], DType::Bf16).with_vendor_plan(cudnn_tag));
        let mixed_plan = DevicePrepPlan::prepare(
            &mixed_tape, &SidecarMock { arch: SmArch::Sm120, caps: caps_sm120, cudnn_ws: Some(48 * MIB), sidecar_ws: Some(dry_ws + SOL_EXCESS) }, 1,
        );
        assert!(mixed_plan.unknowns.is_empty());
        assert_eq!((mixed_plan.activation_peak_bytes, mixed_plan.vendor_workspace_bytes), (base_act_peak + round_up_vmm_page(SOL_EXCESS), 48 * MIB));
        assert_eq!(mixed_plan.per_rank_total_bytes, vec![mixed_plan.activation_peak_bytes + 48 * MIB + 64 * MIB]);
        assert_eq!((mixed_plan.planned_kernel_counts.get("sol_int8"), mixed_plan.planned_kernel_counts.get("cudnn_sdpa")), (Some(&1), Some(&1)));

        // All 6 sidecar kernels query `query_sidecar_attn` (never cuDNN), add `gqa_expand_ws` when
        // GQA applies, and fail closed on sidecar errors.
        let q = |tag: &str| WorkspaceQuery { op_index: 0, op_name: "sdpa".into(), vendor_plan_tag: tag.into(), input_shapes: vec![], output_shapes: vec![], dtype: DType::Bf16 };
        for (arch, tag, exp_k) in [
            (SmArch::Sm120, "sdpa:b=1,sq=512,sk=512,hq=8,hkv=8,d=128,causal=0,dtype=bf16,backend=int8-mma", "int8_mma"),
            (SmArch::Sm120, "sdpa:b=1,sq=512,sk=512,hq=8,hkv=8,d=128,causal=0,dtype=bf16,backend=sol-int8", "sol_int8"),
            (SmArch::Sm90, "sdpa:b=1,sq=512,sk=512,hq=8,hkv=8,d=128,causal=0,dtype=bf16,backend=sage2-fp8", "int8_fp8_wgmma"),
            (SmArch::Sm90, "sdpa:b=1,sq=512,sk=512,hq=8,hkv=8,d=128,causal=0,dtype=bf16,backend=sol-wgmma", "sol_wgmma"),
            (SmArch::Sm100, "sdpa:b=1,sq=512,sk=512,hq=8,hkv=8,d=128,causal=0,dtype=bf16,backend=fp8-tcgen05", "fp8_tcgen05"),
            (SmArch::Sm100, "sdpa:b=1,sq=512,sk=512,hq=8,hkv=8,d=128,causal=0,dtype=bf16,backend=sol-fp8", "sol_fp8"),
        ] {
            let (mut cudnn_c, mut sidecar_c) = (0usize, 0usize);
            let res = resolve_cuda_vendor_workspace_detail_with(&q(tag), arch, CudaSdpaCaps::for_arch(arch, true), true, |_| { cudnn_c += 1; Ok(Some(999)) }, |_, _| { sidecar_c += 1; Ok(Some(12 * MIB)) });
            assert_eq!((cudnn_c, sidecar_c), (0, 1), "kernel={exp_k}");
            assert!(matches!(res, WorkspaceResolutionDetail::Resolved { workspace_bytes, kernel: Some(ref k), scratch_dry_run_bytes: Some(dws) } if workspace_bytes == 12 * MIB && k.as_str() == exp_k && dws > 0));
        }
        let gqa_expand = 2u64 * 512 * 16 * 128 * 2;
        assert!(matches!(
            resolve_cuda_vendor_workspace_detail_with(&q("sdpa:b=1,sq=512,sk=512,hq=16,hkv=4,d=128,causal=0,dtype=bf16,backend=sol-int8"), SmArch::Sm120, caps_sm120, true, |_| Ok(Some(999)), |_, _| Ok(Some(8 * MIB))),
            WorkspaceResolutionDetail::Resolved { workspace_bytes, kernel: Some(ref k), scratch_dry_run_bytes: Some(_) } if workspace_bytes == 8 * MIB + gqa_expand && k.as_str() == "sol_int8"
        ));
        assert!(matches!(
            resolve_cuda_vendor_workspace_detail_with(&q(sol_tag), SmArch::Sm120, caps_sm120, true, |_| Ok(Some(999)), |_, _| Err("sidecar err".into())),
            WorkspaceResolutionDetail::Unknown { ref kernel, workspace_bytes: None, .. } if kernel.as_deref() == Some("sol_int8")
        ));
    }

    #[test]
    fn b1_native_scratch_bucket_plan_binding_alignment_and_refusal_diagnostics() {
        const MIB: u64 = 1024 * 1024;
        let caps = CudaSdpaCaps::for_arch(SmArch::Sm120, true);
        struct FnRes<F>(F);
        impl<F: Fn(&ParsedVendorPlanTag) -> std::result::Result<Option<u64>, String>> WorkspaceResolver for FnRes<F> {
            fn resolve_workspace(&self, q: &WorkspaceQuery) -> WorkspaceResolution { self.resolve_workspace_detail(q).into_resolution() }
            fn resolve_workspace_detail(&self, q: &WorkspaceQuery) -> WorkspaceResolutionDetail { resolve_cuda_vendor_workspace_detail_with(q, SmArch::Sm120, CudaSdpaCaps::for_arch(SmArch::Sm120, true), true, |t| (self.0)(t), |_, _| Ok(None)) }
        }
        for (tag, exp_ws, exp_k) in [("sdpa:b=1,sq=512,sk=1024,hq=16,hkv=4,d=128,causal=0,dtype=bf16,backend=auto", 2u64 * 1024 * 16 * 128 * 2, "flash_attention_d128"), ("sdpa:b=1,sq=1024,sk=1024,hq=1,hkv=1,d=512,causal=0,dtype=bf16,backend=auto", 1024u64 * 1024 * 2, "tiled_single_head_d512")] {
            let mut tape = DryRunTape::new("native-scratch-bucket");
            tape.record_scratch_event(ScratchArenaEvent::Alloc { arena: 1, alias_group: 1, aligned_bytes: 16 * MIB, epoch: 1 });
            tape.record_op(TapeOp::new("sdpa", vec![], vec![vec![1, 512, 16, 128]], DType::Bf16).with_vendor_plan(tag));
            let plan = DevicePrepPlan::prepare(&tape, &FnRes(|_: &ParsedVendorPlanTag| Ok(None)), 1);
            let exp_peak = round_up_vmm_page(16 * MIB + exp_ws);
            assert!(plan.unknowns.is_empty() && plan.vendor_workspace_bytes == 0 && plan.planned_kernel_counts.get(exp_k) == Some(&1) && plan.activation_peak_bytes == exp_peak && StepVerifier::strict(&tape, &plan).planned_scratch_bytes() == exp_peak);
            let ParsedVendorPlanTag::Sdpa { b, sq, sk, hq, hkv, d, causal, has_bias, dtype, backend, aligned_16b, strides, bias_dims, bias_dtype, .. } = parse_vendor_plan_tag(tag).unwrap() else { unreachable!() };
            let desc = SdpaKernelDesc { b, sq, sk, hq, hkv, d, causal, has_bias, dtype, backend, arch: SmArch::Sm120, aligned_16b, strides, bias_dims, bias_dtype };
            assert_eq!(resolve_planned_or_select_cuda_sdpa_kernel(Some(&plan.sdpa_bindings()), &desc, &caps).unwrap().kernel.as_str(), exp_k);
        }
        let mut st_tape = DryRunTape::new("stride-distinct");
        st_tape.record_op(TapeOp::new("sdpa", vec![], vec![], DType::Bf16).with_vendor_plan("sdpa:b=1,sq=64,sk=64,hq=8,hkv=8,d=128,causal=0,dtype=bf16,backend=cudnn"));
        st_tape.record_op(TapeOp::new("sdpa", vec![], vec![], DType::Bf16).with_vendor_plan("sdpa:b=1,sq=64,sk=64,hq=8,hkv=8,d=128,causal=0,dtype=bf16,qs=3072,ks=1024,vs=1024,os=1024,qbs=196608,kbs=65536,vbs=65536,obs=65536,backend=cudnn"));
        let sb = DevicePrepPlan::prepare(&st_tape, &FnRes(|t: &ParsedVendorPlanTag| Ok(matches!(t, ParsedVendorPlanTag::Sdpa { strides, .. } if strides[1] == 1024).then_some(4096))), 1).sdpa_bindings();
        let d_pack = SdpaKernelDesc { b: 1, sq: 64, sk: 64, hq: 8, hkv: 8, d: 128, causal: false, has_bias: false, dtype: DType::Bf16, backend: AttentionBackend::Cudnn, arch: SmArch::Sm120, aligned_16b: true, strides: sdpa_packed_strides(64, 64, 8, 8, 128), bias_dims: None, bias_dtype: None };
        assert_eq!((sb.lookup(&d_pack), sb.lookup(&SdpaKernelDesc { strides: [196608, 3072, 65536, 1024, 65536, 1024, 65536, 1024], ..d_pack })), (Some(SdpaKernelChoice::CudnnSdpa), Some(SdpaKernelChoice::FlashAttentionD128)));
        let d0 = SdpaKernelDesc { b: 1, sq: 512, sk: 512, hq: 8, hkv: 8, d: 128, causal: false, has_bias: false, dtype: DType::Bf16, backend: AttentionBackend::Int8Mma, arch: SmArch::Sm120, aligned_16b: true, strides: sdpa_packed_strides(512, 512, 8, 8, 128), bias_dims: None, bias_dtype: None };
        assert!(select_cat_b_decline_kernel(&d0, &caps).unwrap().kernel == SdpaKernelChoice::FlashAttentionD128 && select_cuda_sdpa_kernel(&SdpaKernelDesc { sq: 64, sk: 32, causal: true, ..d0 }, &caps).is_err() && select_cuda_sdpa_kernel(&SdpaKernelDesc { causal: true, aligned_16b: false, ..d0 }, &caps).is_err() && select_cuda_sdpa_kernel(&SdpaKernelDesc { backend: AttentionBackend::Auto, aligned_16b: false, ..d0 }, &caps).unwrap().kernel == SdpaKernelChoice::FlashAttentionBf16);
        let q = WorkspaceQuery { op_index: 0, op_name: "sdpa".into(), vendor_plan_tag: "sdpa:b=1,sq=64,sk=64,hq=8,hkv=8,d=128,causal=0,dtype=bf16,bias=1,backend=auto".into(), input_shapes: vec![], output_shapes: vec![], dtype: DType::Bf16 };
        let rsn = |allow, c, r| match resolve_cuda_vendor_workspace_detail_with(&q, SmArch::Sm120, c, allow, |_| r, |_, _| Ok(None)) { WorkspaceResolutionDetail::Unknown { reason, .. } => reason, _ => panic!("expected Unknown") };
        assert!(rsn(false, caps, Ok(None)).contains("no CUDA engine") && rsn(true, CudaSdpaCaps::for_arch(SmArch::Sm120, false), Ok(None)).contains("cuDNN not loaded") && rsn(true, caps, Ok(None)).contains("cuDNN declined (unsupported)") && rsn(true, caps, Err("OOM".into())).contains("transient/fatal cuDNN error"));
    }
}
