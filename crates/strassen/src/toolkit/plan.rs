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

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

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
    pub graph_cost_bytes: u64,
    pub collective_bytes_per_rank: Vec<u64>,
}

impl DryRunTape {
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            ops: Vec::new(),
            transfers: Vec::new(),
            persistent_bytes: 0,
            graph_cost_bytes: 0,
            collective_bytes_per_rank: Vec::new(),
        }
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

/// Stage 2 vendor workspace resolver bound to real device plans (`prepare_sdpa(&desc)` /
/// `plan.workspace()`) or offline unknown reporting.
pub trait WorkspaceResolver {
    fn resolve_workspace(&self, query: &WorkspaceQuery) -> WorkspaceResolution;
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

/// Parsed descriptor for `sdpa:` / `conv2d:` / `conv3d:` `vendor_plan_tag` strings emitted by
/// `StepCtx` dry runs (`#5083`) and queried against `cudnn-frontend` by [`CudaWorkspaceResolver`].
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParsedVendorPlanTag {
    Sdpa { b: i32, sq: i32, sk: i32, hq: i32, hkv: i32, d: i32, causal: bool, is_f16: bool },
    Conv2d {
        n: i32, ci: i32, hi: i32, wi: i32, co: i32, kh: i32, kw: i32,
        sh: i32, sw: i32, ph: i32, pw: i32, dh: i32, dw: i32, groups: i32, is_nhwc: bool, is_f16: bool,
    },
    Conv3d {
        n: i32, ci: i32, ti: i32, hi: i32, wi: i32, co: i32, kt: i32, kh: i32, kw: i32,
        st: i32, sh: i32, sw: i32, ptl: i32, ptr: i32, ph: i32, pw: i32,
        dlt: i32, dlh: i32, dlw: i32, dtype_code: i32, is_ndhwc: bool,
    },
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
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
            let is_f16 = match req("dtype")? { "bf16" => false, "fp16" => true, o => return Err(format!("unsupported sdpa dtype `{o}`")) };
            Ok(ParsedVendorPlanTag::Sdpa { b, sq, sk, hq, hkv, d, causal, is_f16 })
        }
        "conv2d" => {
            let is_nhwc = match req("layout")? { "nhwc" => true, "nchw" => false, o => return Err(format!("invalid layout `{o}`")) };
            let is_f16 = match req("dtype")? { "bf16" => false, "fp16" => true, o => return Err(format!("unsupported conv2d dtype `{o}`")) };
            Ok(ParsedVendorPlanTag::Conv2d {
                n: r_i32("n")?, ci: r_i32("ci")?, hi: r_i32("hi")?, wi: r_i32("wi")?, co: r_i32("co")?,
                kh: r_i32("kh")?, kw: r_i32("kw")?, sh: r_i32("sh")?, sw: r_i32("sw")?,
                ph: r_i32("ph")?, pw: r_i32("pw")?, dh: r_i32("dh")?, dw: r_i32("dw")?, groups: r_i32("g")?,
                is_nhwc, is_f16,
            })
        }
        "conv3d" => {
            let is_ndhwc = match req("layout")? { "ndhwc" => true, "ncdhw" => false, o => return Err(format!("invalid layout `{o}`")) };
            let dtype_code = match req("dtype")? { "bf16" => 0, "f32" => 1, "fp16" => 2, o => return Err(format!("unsupported conv3d dtype `{o}`")) };
            Ok(ParsedVendorPlanTag::Conv3d {
                n: r_i32("n")?, ci: r_i32("ci")?, ti: r_i32("ti")?, hi: r_i32("hi")?, wi: r_i32("wi")?, co: r_i32("co")?,
                kt: r_i32("kt")?, kh: r_i32("kh")?, kw: r_i32("kw")?, st: r_i32("st")?, sh: r_i32("sh")?, sw: r_i32("sw")?,
                ptl: r_i32("ptl")?, ptr: r_i32("ptr")?, ph: r_i32("ph")?, pw: r_i32("pw")?,
                dlt: o_i32("dlt", 1)?, dlh: o_i32("dlh", 1)?, dlw: o_i32("dlw", 1)?, dtype_code, is_ndhwc,
            })
        }
        other => Err(format!("unknown vendor plan kind `{other}`")),
    }
}

/// Live Stage 2 [`WorkspaceResolver`] querying real `cudnn-frontend` workspace bytes from a CUDA
/// [`crate::v1::engine::Engine`] with zero GPU allocation (fail-closed: never fabricates `0`).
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
        let unk = |reason: String| WorkspaceResolution::Unknown { reason };
        if !self.engine.is_cuda() {
            return unk(format!("CudaWorkspaceResolver requires a live CUDA Engine for `{}` (op `{}`)", query.vendor_plan_tag, query.op_name));
        }
        let parsed = match parse_vendor_plan_tag(&query.vendor_plan_tag) {
            Ok(p) => p,
            Err(err) => return unk(format!("invalid vendor plan `{}`: {err}", query.vendor_plan_tag)),
        };
        match self.engine.query_vendor_plan_workspace(&parsed) {
            Ok(Some(bytes)) => WorkspaceResolution::Resolved(bytes),
            Ok(None) => unk(format!("cuDNN unavailable or declined `{}`", query.vendor_plan_tag)),
            Err(err) => unk(format!("cuDNN query failed for `{}`: {err}", query.vendor_plan_tag)),
        }
    }
}

/// Explicit unresolved term surfaced in offline quotes and refused at live device admission.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanUnknown {
    pub op_index: Option<usize>,
    pub category: String,
    pub reason: String,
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

        // 1. Track physical extents across op timeline (aliased views share ONE physical extent
        //    sized to the max extent within their `alias_group`, alive from first op to last
        //    release horizon).
        #[derive(Clone, Copy)]
        struct Extent {
            bytes: u64,
            start_op: usize,
            end_op: usize,
        }

        let mut extents: Vec<Extent> = Vec::new();
        let mut alias_extents: BTreeMap<u64, usize> = BTreeMap::new();
        let mut vendor_workspace_peak: u64 = 0;
        let mut dynamic_bound_peak: u64 = 0;

        for (idx, op) in tape.ops.iter().enumerate() {
            let out_bytes = round_up_vmm_page(op.output_bytes());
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
                match resolver.resolve_workspace(&query) {
                    WorkspaceResolution::Resolved(ws) => {
                        vendor_workspace_peak = vendor_workspace_peak.max(round_up_vmm_page(ws));
                    }
                    WorkspaceResolution::Unknown { reason } => {
                        unknowns.push(PlanUnknown {
                            op_index: Some(idx),
                            category: "vendor_workspace".to_owned(),
                            reason,
                        });
                    }
                }
            }
        }

        // Sweep op indices to find peak simultaneous live activations + transfers until fences.
        let mut activation_peak_bytes: u64 = 0;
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
        }
    }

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

/// One real executed operation recorded live by [`crate::ctx::StepCtx`] into an attached [`StepVerifier`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedOp { pub op_name: String, pub output_bytes: u64, pub all_outputs_persistent: bool }

/// Structured failure returned on memory overshoot or structural op divergence (`cr-415`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[error("step verification failed: planned_bytes={planned_bytes}, observed_bytes={observed_bytes}{}", op_mismatch.as_deref().map(|m| format!(", op_mismatch={m}")).unwrap_or_default())]
pub struct VerificationFailure { pub planned_bytes: u64, pub observed_bytes: u64, pub op_mismatch: Option<String> }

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
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExpectedOp { op_name: String, output_bytes: u64 }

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
    planned_total_bytes: u64, planned_scratch_ceiling_bytes: u64,
    expected_ops: Vec<ExpectedOp>, expected_op_fingerprint: u64, declared_dynamic_bounds: Vec<DynamicBound>,
    observed_ops: Vec<ObservedOp>, observed_scratch_peak_bytes: u64, baseline_scratch_hwm_bytes: u64,
    baseline_varena_persistent_bytes: u64, observed_step_persistent_alloc_bytes: u64,
    observed_varena_persistent_delta_peak_bytes: u64, step_index: u64,
}

impl StepVerifier {
    pub fn new(tape: &DryRunTape, plan: &DevicePrepPlan) -> Self { Self::for_rank(tape, plan, 0) }
    pub fn for_rank(tape: &DryRunTape, plan: &DevicePrepPlan, rank: usize) -> Self {
        let (mut expected_ops, mut declared_dynamic_bounds) = (Vec::<ExpectedOp>::new(), Vec::new());
        for op in &tape.ops {
            if let Some(b) = &op.dynamic_bound { declared_dynamic_bounds.push(b.clone()); }
            if op.op_name == "dynamic_bound" || op.op_name == "alloc" { continue; }
            if let Some((p, suf)) = op.op_name.rsplit_once(".out")
                && !suf.is_empty() && suf.bytes().all(|b| b.is_ascii_digit())
                && let Some(last) = expected_ops.last_mut() && last.op_name == p
            {
                last.output_bytes = last.output_bytes.saturating_add(op.output_bytes());
                continue;
            }
            expected_ops.push(ExpectedOp { op_name: op.op_name.clone(), output_bytes: op.output_bytes() });
        }
        let expected_op_fingerprint = hash_op_names(expected_ops.iter().map(|o| o.op_name.as_str()));
        let planned_total_bytes = plan.per_rank_total_bytes.get(rank).copied().unwrap_or_else(|| plan.max_rank_peak_bytes());
        let planned_scratch_ceiling_bytes = plan.activation_peak_bytes.saturating_add(plan.dynamic_bound_peak_bytes);
        Self {
            planned_total_bytes, planned_scratch_ceiling_bytes, expected_ops, expected_op_fingerprint,
            declared_dynamic_bounds, observed_ops: Vec::new(), observed_scratch_peak_bytes: 0,
            baseline_scratch_hwm_bytes: 0, baseline_varena_persistent_bytes: 0,
            observed_step_persistent_alloc_bytes: 0, observed_varena_persistent_delta_peak_bytes: 0, step_index: 0,
        }
    }
    pub fn record_op(&mut self, op_name: impl Into<String>, output_bytes: u64) {
        self.observed_ops.push(ObservedOp { op_name: op_name.into(), output_bytes, all_outputs_persistent: false });
    }
    #[inline] pub fn observed_ops(&self) -> &[ObservedOp] { &self.observed_ops }
    #[inline] pub fn planned_bytes(&self) -> u64 { self.planned_total_bytes }
    pub(crate) fn bind_baselines(&mut self, step: u64, cursor: usize, hwm: usize, varena_p: u64) {
        self.step_index = step;
        self.observed_scratch_peak_bytes = self.observed_scratch_peak_bytes.max(cursor as u64);
        self.baseline_scratch_hwm_bytes = hwm as u64;
        self.baseline_varena_persistent_bytes = varena_p;
    }
    pub(crate) fn observe_step_index(&mut self, step: u64) { self.step_index = step; }
    pub(crate) fn observe_scratch_cursor(&mut self, cursor: usize) { self.observed_scratch_peak_bytes = self.observed_scratch_peak_bytes.max(cursor as u64); }
    pub(crate) fn observe_persistent_alloc(&mut self, bytes: u64, varena_p: u64) {
        self.observed_step_persistent_alloc_bytes = self.observed_step_persistent_alloc_bytes.saturating_add(bytes);
        self.observe_varena_persistent(varena_p);
    }
    pub(crate) fn observe_varena_persistent(&mut self, varena_p: u64) {
        self.observed_varena_persistent_delta_peak_bytes = self.observed_varena_persistent_delta_peak_bytes.max(varena_p.saturating_sub(self.baseline_varena_persistent_bytes));
    }
    pub(crate) fn record_live_op(&mut self, op_name: &str, output_bytes: u64, all_pers: bool, cursor: usize, varena_p: u64) {
        self.observed_ops.push(ObservedOp { op_name: op_name.to_owned(), output_bytes, all_outputs_persistent: all_pers });
        self.observe_scratch_cursor(cursor);
        self.observe_varena_persistent(varena_p);
    }
    fn verify_op_structure(&self, observed_fp: u64) -> Option<String> {
        let repeating = self.declared_dynamic_bounds.iter().any(|b| matches!(b, DynamicBound::MaxActiveExperts { .. } | DynamicBound::TilePlanBound { .. }));
        let kv_growth = self.declared_dynamic_bounds.iter().any(|b| matches!(b, DynamicBound::KvGrowthBound { .. }));
        let regime = self.declared_dynamic_bounds.iter().any(|b| matches!(b, DynamicBound::RegimeTransition { transition_step, .. } if self.step_index >= *transition_step as u64));
        if regime { return None; }
        if repeating {
            if let Some((i, o)) = self.observed_ops.iter().enumerate().find(|(_, o)| !self.expected_ops.iter().any(|e| e.op_name == o.op_name)) {
                return Some(format!("undeclared op `{}` at index {i}", o.op_name));
            }
            return (self.observed_ops.is_empty() && !self.expected_ops.is_empty()).then(|| "expected >= 1 planned op(s), observed 0".into());
        }
        if self.observed_ops.len() != self.expected_ops.len() {
            return Some(format!("op count mismatch: planned {}, observed {}", self.expected_ops.len(), self.observed_ops.len()));
        }
        for (i, (e, o)) in self.expected_ops.iter().zip(&self.observed_ops).enumerate() {
            if e.op_name != o.op_name { return Some(format!("op mismatch at index {i}: planned `{}`, observed `{}`", e.op_name, o.op_name)); }
            if !kv_growth && o.output_bytes != e.output_bytes && !(o.all_outputs_persistent && e.output_bytes == 0) {
                return Some(format!("op `{}` output_bytes mismatch at index {i}: planned {} B, observed {} B", o.op_name, e.output_bytes, o.output_bytes));
            }
        }
        (observed_fp != self.expected_op_fingerprint).then(|| format!("op fingerprint mismatch: planned {:#018x}, observed {:#018x}", self.expected_op_fingerprint, observed_fp))
    }
    pub fn finish_with_observed(&mut self, scratch_hwm: u64, varena_p: u64) -> std::result::Result<StepVerificationReport, VerificationFailure> {
        if scratch_hwm > self.baseline_scratch_hwm_bytes { self.observed_scratch_peak_bytes = self.observed_scratch_peak_bytes.max(scratch_hwm); }
        self.observe_varena_persistent(varena_p);
        let observed_scratch = self.observed_scratch_peak_bytes;
        let observed_persistent = self.observed_step_persistent_alloc_bytes.max(self.observed_varena_persistent_delta_peak_bytes);
        let observed_total = observed_scratch.saturating_add(observed_persistent);
        let observed_fp = hash_op_names(self.observed_ops.iter().map(|o| o.op_name.as_str()));
        let op_mismatch = self.verify_op_structure(observed_fp);
        let err = |planned_bytes, observed_bytes, op_mismatch| Err(VerificationFailure { planned_bytes, observed_bytes, op_mismatch });
        if observed_total > self.planned_total_bytes { return err(self.planned_total_bytes, observed_total, op_mismatch); }
        if observed_scratch > self.planned_scratch_ceiling_bytes { return err(self.planned_scratch_ceiling_bytes, observed_scratch, op_mismatch); }
        if op_mismatch.is_some() { return err(self.planned_total_bytes, observed_total, op_mismatch); }
        Ok(StepVerificationReport {
            planned_bytes: self.planned_total_bytes, observed_bytes: observed_total,
            observed_scratch_bytes: observed_scratch, observed_persistent_bytes: observed_persistent,
            observed_op_count: self.observed_ops.len(), expected_op_count: self.expected_ops.len(),
            observed_op_fingerprint: observed_fp, expected_op_fingerprint: self.expected_op_fingerprint,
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
            ParsedVendorPlanTag::Sdpa { b: 1, sq: 4096, sk: 4096, hq: 24, hkv: 8, d: 128, causal: true, is_f16: false });
        assert_eq!(parse_vendor_plan_tag("conv2d:n=1,ci=16,hi=32,wi=32,co=32,kh=3,kw=3,sh=1,sw=1,ph=1,pw=1,dh=1,dw=1,g=1,layout=nhwc,dtype=fp16").unwrap(),
            ParsedVendorPlanTag::Conv2d { n: 1, ci: 16, hi: 32, wi: 32, co: 32, kh: 3, kw: 3, sh: 1, sw: 1, ph: 1, pw: 1, dh: 1, dw: 1, groups: 1, is_nhwc: true, is_f16: true });
        assert_eq!(parse_vendor_plan_tag("conv3d:n=1,ci=8,ti=4,hi=16,wi=16,co=16,kt=3,kh=3,kw=3,st=1,sh=1,sw=1,ptl=2,ptr=0,ph=1,pw=1,layout=ndhwc,dtype=f32").unwrap(),
            ParsedVendorPlanTag::Conv3d { n: 1, ci: 8, ti: 4, hi: 16, wi: 16, co: 16, kt: 3, kh: 3, kw: 3, st: 1, sh: 1, sw: 1, ptl: 2, ptr: 0, ph: 1, pw: 1, dlt: 1, dlh: 1, dlw: 1, dtype_code: 1, is_ndhwc: true });
        assert!(parse_vendor_plan_tag("sdpa:b=1,sq=16,sk=16,hq=7,hkv=3,d=128,causal=0,dtype=bf16").is_err());
        assert!(parse_vendor_plan_tag("sdpa:b=1,sq=16,sk=16,hq=8,hkv=8,d=128,causal=0,dtype=f32").is_err());
        assert!(parse_vendor_plan_tag("unknown:foo=1").is_err());
        #[cfg(feature = "cuda")]
        {
            let resolver = CudaWorkspaceResolver::new(&crate::v1::engine::Engine::cpu(crate::kernels::SmArch::Sm89));
            let mut tape = DryRunTape::new("cpu-fail-closed");
            tape.record_op(TapeOp::new("sdpa", vec![], vec![vec![1, 64, 8, 128]], DType::Bf16).with_vendor_plan("sdpa:b=1,sq=64,sk=64,hq=8,hkv=8,d=128,causal=0,dtype=bf16"));
            let plan = DevicePrepPlan::prepare(&tape, &resolver, 1);
            assert_eq!(plan.unknowns.len(), 1);
            assert!(matches!(plan.check_admission(&[DeviceRankCapacity { rank: 0, total_bytes: Some(24 << 30), usable_bytes: Some(20 << 30) }]), Err(AdmissionError::UnresolvedUnknowns { .. })));
        }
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
        let mut v = StepVerifier::new(&moe_tape, &moe_plan);
        v.record_op("moe_grouped_gemm", 2 * MIB);
        v.record_op("moe_grouped_gemm", 2 * MIB);
        assert!(v.finish_with_observed(16 * MIB, 0).is_ok());
        let mut bad_op = StepVerifier::new(&moe_tape, &moe_plan);
        bad_op.record_op("undeclared_conv", 2 * MIB);
        assert!(bad_op.finish_with_observed(2 * MIB, 0).unwrap_err().op_mismatch.is_some());
        let mut bad_mem = StepVerifier::new(&moe_tape, &moe_plan);
        bad_mem.record_op("moe_grouped_gemm", 2 * MIB);
        let err = bad_mem.finish_with_observed(moe_plan.max_rank_peak_bytes() + MIB, 0).unwrap_err();
        assert!(err.observed_bytes > err.planned_bytes);

        let mut reg_tape = DryRunTape::new("regime");
        reg_tape.record_op(TapeOp::new("dynamic_bound", vec![], vec![], DType::U8).with_dynamic_bound(DynamicBound::RegimeTransition { regime_name: "sparse".into(), transition_step: 4, worst_case_batch: 2, extra_bytes: 4 * MIB }));
        reg_tape.record_op(TapeOp::new("linear", vec![], vec![vec![1, 1024, 1024]], DType::Bf16));
        let reg_plan = DevicePrepPlan::prepare(&reg_tape, &MapWorkspaceResolver::new(), 1);
        let (mut pre, mut post) = (StepVerifier::new(&reg_tape, &reg_plan), StepVerifier::new(&reg_tape, &reg_plan));
        pre.observe_step_index(1);
        pre.record_op("sdpa", 2 * MIB);
        assert!(pre.finish_with_observed(2 * MIB, 0).unwrap_err().op_mismatch.is_some());
        post.observe_step_index(4);
        post.record_op("sdpa", 4 * MIB);
        assert!(post.finish_with_observed(4 * MIB, 0).is_ok());
    }
}
