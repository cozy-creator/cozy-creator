//! 3-stage model-independent memory planning, device admission, and runtime step verification
//! (`cr-415`, Owner decision 2026-12-18 D1).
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
//! 3. **Stage 3 (`StepVerifier`)**: Fingerprints each real step's executed op sequence and tracks
//!    measured peak bytes against the recorded tape, returning explicit [`PlanVerificationError`]
//!    on any divergence or overrun (never silently replanning).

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
        if !self.unknowns.is_empty() {
            return Err(AdmissionError::UnresolvedUnknowns {
                unknowns: self.unknowns.clone(),
            });
        }
        if ranks.len() != self.per_rank_total_bytes.len() {
            return Err(AdmissionError::RankCountMismatch {
                plan_ranks: self.per_rank_total_bytes.len(),
                device_ranks: ranks.len(),
            });
        }

        // First validate every rank before granting an atomic reservation.
        for (idx, cap) in ranks.iter().enumerate() {
            let required = self.per_rank_total_bytes[idx];
            let Some(total) = cap.total_bytes else {
                return Err(AdmissionError::UnknownDeviceCapacity { rank: cap.rank });
            };
            let Some(usable) = cap.usable_bytes else {
                return Err(AdmissionError::UnknownDeviceCapacity { rank: cap.rank });
            };
            if total == 0 {
                return Err(AdmissionError::UnknownDeviceCapacity { rank: cap.rank });
            }
            if usable == 0 && required > 0 {
                return Err(AdmissionError::ZeroUsableCapacity {
                    rank: cap.rank,
                    total_bytes: total,
                });
            }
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

/// One executed operation observed at runtime by Stage 3 [`StepVerifier`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutedOp {
    pub op_name: String,
    pub input_shapes: Vec<Vec<usize>>,
    pub output_shapes: Vec<Vec<usize>>,
    pub dtype: DType,
    pub alias_group: Option<u64>,
}

impl ExecutedOp {
    pub fn from_tape_op(op: &TapeOp) -> Self {
        Self {
            op_name: op.op_name.clone(),
            input_shapes: op.input_shapes.clone(),
            output_shapes: op.output_shapes.clone(),
            dtype: op.dtype,
            alias_group: op.alias_group,
        }
    }
}

/// Explicit Stage 3 runtime verification failure (`cr-415` — never silently replans!).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PlanVerificationError {
    #[error(
        "step {step} op sequence mismatch against DryRunTape: expected {expected_ops} ops (fp=0x{expected_fingerprint:016x}), executed {actual_ops} ops (fp=0x{actual_fingerprint:016x}){}",
        first_divergence.as_deref().map_or(String::new(), |d| format!(" ({d})"))
    )]
    OpSequenceMismatch {
        step: usize,
        expected_fingerprint: u64,
        actual_fingerprint: u64,
        expected_ops: usize,
        actual_ops: usize,
        first_divergence: Option<String>,
    },
    #[error(
        "step {step} measured peak bytes ({measured_peak_bytes} B) exceeded planned peak ({planned_peak_bytes} B)"
    )]
    PeakBytesExceeded {
        step: usize,
        planned_peak_bytes: u64,
        measured_peak_bytes: u64,
    },
}

/// Passed verification summary for one executed denoising step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepVerificationReport {
    pub step: usize,
    pub op_count: usize,
    pub fingerprint: u64,
    pub planned_peak_bytes: u64,
    pub measured_peak_bytes: u64,
}

/// Stage 3 runtime verifier checking each real step's executed op sequence and measured peak
/// bytes against the Stage 1 [`DryRunTape`] and Stage 2 [`DevicePrepPlan`].
#[derive(Debug, Clone)]
pub struct StepVerifier {
    planned_ops: Vec<ExecutedOp>,
    expected_fingerprint: u64,
    planned_peak_bytes: u64,
    active_step: usize,
    executed_ops: Vec<ExecutedOp>,
    measured_peak_bytes: u64,
}

impl StepVerifier {
    /// Construct a verifier bound to `plan` and `tape` for `rank`.
    pub fn new(plan: &DevicePrepPlan, tape: &DryRunTape, rank: usize) -> Self {
        let planned_peak_bytes = plan
            .per_rank_total_bytes
            .get(rank)
            .copied()
            .unwrap_or_else(|| plan.max_rank_peak_bytes());
        Self {
            planned_ops: tape.ops.iter().map(ExecutedOp::from_tape_op).collect(),
            expected_fingerprint: plan.op_sequence_fingerprint,
            planned_peak_bytes,
            active_step: 0,
            executed_ops: Vec::with_capacity(tape.ops.len()),
            measured_peak_bytes: 0,
        }
    }

    /// Begin recording a fresh execution step.
    pub fn begin_step(&mut self, step: usize) {
        self.active_step = step;
        self.executed_ops.clear();
        self.measured_peak_bytes = 0;
    }

    /// Record one executed op during the active step.
    pub fn record_op(&mut self, op: ExecutedOp) {
        self.executed_ops.push(op);
    }

    /// Observe live allocated bytes during the active step.
    pub fn observe_live_bytes(&mut self, live_bytes: u64) {
        self.measured_peak_bytes = self.measured_peak_bytes.max(live_bytes);
    }

    /// Verify the completed step against the tape & planned peak. Never silently replans!
    pub fn verify_step(&self) -> std::result::Result<StepVerificationReport, PlanVerificationError> {
        let mut actual_fp = FNV_OFFSET_BASIS;
        for op in &self.executed_ops {
            actual_fp = hash_op_structural(
                actual_fp,
                &op.op_name,
                &op.input_shapes,
                &op.output_shapes,
                op.dtype,
                op.alias_group,
            );
        }

        if actual_fp != self.expected_fingerprint || self.executed_ops.len() != self.planned_ops.len()
        {
            let first_divergence = self
                .planned_ops
                .iter()
                .zip(self.executed_ops.iter())
                .enumerate()
                .find(|(_, (p, a))| p != a)
                .map(|(i, (p, a))| {
                    format!(
                        "first divergence at op[{i}]: planned `{}` {:?} vs actual `{}` {:?}",
                        p.op_name, p.output_shapes, a.op_name, a.output_shapes
                    )
                })
                .or_else(|| {
                    Some(format!(
                        "op count diverged: planned {} vs actual {}",
                        self.planned_ops.len(),
                        self.executed_ops.len()
                    ))
                });
            return Err(PlanVerificationError::OpSequenceMismatch {
                step: self.active_step,
                expected_fingerprint: self.expected_fingerprint,
                actual_fingerprint: actual_fp,
                expected_ops: self.planned_ops.len(),
                actual_ops: self.executed_ops.len(),
                first_divergence,
            });
        }

        if self.measured_peak_bytes > self.planned_peak_bytes {
            return Err(PlanVerificationError::PeakBytesExceeded {
                step: self.active_step,
                planned_peak_bytes: self.planned_peak_bytes,
                measured_peak_bytes: self.measured_peak_bytes,
            });
        }

        Ok(StepVerificationReport {
            step: self.active_step,
            op_count: self.executed_ops.len(),
            fingerprint: actual_fp,
            planned_peak_bytes: self.planned_peak_bytes,
            measured_peak_bytes: self.measured_peak_bytes,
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
    fn step_verifier_catches_op_sequence_mismatch_and_peak_bytes_overrun() {
        let mut tape = DryRunTape::new("dit-step");
        tape.record_op(
            TapeOp::new("qkv_proj", vec![vec![1, 1024, 1536]], vec![vec![1, 1024, 4608]], DType::Bf16)
                .with_release_after(1),
        );
        tape.record_op(
            TapeOp::new("sdpa", vec![vec![1, 1024, 4608]], vec![vec![1, 1024, 1536]], DType::Bf16)
                .with_vendor_plan("sdpa_flash_bf16")
                .with_release_after(1),
        );

        let resolver = MapWorkspaceResolver::new().with_plan("sdpa_flash_bf16", 16 * 1024 * 1024);
        let plan = DevicePrepPlan::prepare(&tape, &resolver, 1);
        let mut verifier = StepVerifier::new(&plan, &tape, 0);

        // Green path: matching op sequence and live peak <= planned peak.
        verifier.begin_step(0);
        for op in &tape.ops {
            verifier.record_op(ExecutedOp::from_tape_op(op));
        }
        verifier.observe_live_bytes(plan.max_rank_peak_bytes());
        let ok = verifier.verify_step().expect("matching step must pass");
        assert_eq!(ok.step, 0);
        assert_eq!(ok.op_count, 2);

        // Red path 1: op sequence diverges at step 4 (e.g., dense -> sparse op change not in tape).
        verifier.begin_step(4);
        verifier.record_op(ExecutedOp::from_tape_op(&tape.ops[0]));
        verifier.record_op(ExecutedOp {
            op_name: "sdpa_sparse_unplanned".to_owned(),
            input_shapes: vec![vec![1, 1024, 4608]],
            output_shapes: vec![vec![1, 1024, 1536]],
            dtype: DType::Bf16,
            alias_group: None,
        });
        verifier.observe_live_bytes(plan.max_rank_peak_bytes());
        let err = verifier.verify_step().unwrap_err();
        assert!(matches!(
            err,
            PlanVerificationError::OpSequenceMismatch { step: 4, .. }
        ));

        // Red path 2: matching op sequence, but measured peak exceeds planned peak!
        verifier.begin_step(5);
        for op in &tape.ops {
            verifier.record_op(ExecutedOp::from_tape_op(op));
        }
        verifier.observe_live_bytes(plan.max_rank_peak_bytes() + 4096);
        let err = verifier.verify_step().unwrap_err();
        assert!(matches!(
            err,
            PlanVerificationError::PeakBytesExceeded { step: 5, .. }
        ));
    }

    #[test]
    fn offline_quote_surfaces_unknowns_and_admission_rejects_zero_or_unknown_capacity() {
        let mut tape = DryRunTape::new("attn-block");
        tape.record_op(
            TapeOp::new("sdpa", vec![vec![1, 4096, 128]], vec![vec![1, 4096, 128]], DType::Bf16)
                .with_vendor_plan("cudnn_sdpa_bshd"),
        );
        tape.set_collective_bytes_per_rank(vec![64 * 1024 * 1024, 128 * 1024 * 1024]);

        // Offline quote explicitly surfaces unresolved vendor workspace unknowns.
        let offline_plan = DevicePrepPlan::prepare(&tape, &OfflineUnknownResolver, 2);
        let quote = offline_plan.offline_quote();
        assert!(quote.has_unknowns());
        assert_eq!(quote.unknowns.len(), 1);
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
}
