//! Two-stream schedule verifier (`strassen::exec::check`, D3/D16/D17).
//!
//! Independently verifies the `Compute` and `Copy` streams with explicit cross-stream event
//! transfer AND complete descriptor, reservation backing, weight-key, kernel-legality, node
//! coverage, generation, and physical-tiling integrity before device preparation:
//! 1. Graph fingerprint, target identity, and exact `VmmReservation` backing bounds for every
//!    `ArenaSlice`, pinned weight, resident block, and `WeightH2D` staging/ring slot.
//! 2. Exact `(slot, key, bytes, encoding)` weight bindings on every `WeightH2D` and `ComputeNode`
//!    against `OpGraph` (catches swapping two same-size weight keys or mismatched encodings).
//! 3. Legal kernel selection for every `ComputeNode` against `KERNEL_TABLE`, `plan.target`,
//!    `node.precision`, and exact workspace sizing (catches unapproved kernel substitution).
//! 4. Complete `OpGraph` node coverage & exact input/output `ValId`/byte-length bindings (catches
//!    omitting a required op while keeping event counts identical).
//! 5. No overlapping live [`ArenaSlice`] byte ranges (catches RAW, WAR, WAW, and workspace aliasing)
//!    and every read consumes defined bytes.
//! 6. Strict contiguous slot generations (`1, 2, 3, ...`), matching `SignalCopyReady` ->
//!    `WaitCopyReady` before compute read, matching `SignalCopyFree` -> `WaitCopyFree` before
//!    overwrite (plus release before `TerminalJoin`), deadlock freedom, and terminal drain.
//! 7. Redundant `WaitCopyReady` / `WaitCopyFree` waits for the live generation are accepted
//!    (zero false positives).
//! 8. Physical row-tiling (`ActivationStriped`) verification: every tile read/compute/write fits
//!    inside the tiled `ActivationArena` reservation and covers `[0..total_rows)` without gaps or
//!    overlaps for every graph output.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Display;

use serde::{Deserialize, Serialize};

use crate::exec::graph::{
    BlockId, DType, ElementwiseOp, GateMode, GraphFingerprint, NodeId, OpGraph, OpKind, OpNode,
    SlotId, StateId, TensorDesc, ValId, WeightEncoding, WeightRef, staged_bytes,
};
use crate::exec::kernels::{ExecTarget, is_cuda_ggml_linear_kernel, select_kernel};
use crate::exec::planner::{
    ArenaSlice, CompiledPlan, EventId, ResidencyMode, RowTile, ScheduleOp, SlotRef, StreamKind,
    VMM_PAGE_GRANULARITY_BYTES, VmmHandleRole, copied_bytes, tiled_tensor_desc,
};
use crate::exec::schedule_opt::{
    F32DecodeSlot, ScheduleOptPlan, act_quant_layout, collect_zero_copy_reshape_aliases,
    estimate_full_resident_decode_scratch, is_scratch_in_ptr_consumer, overwrites_unread,
    ranges_overlap, reads_raw_while_writing, weight_dense_dtype,
};
use crate::exec::ulysses::plan_graph_ulysses;
use crate::exec::ggml_types::{GGML_MMVQ_MAX_BATCH_SIZE, GgmlType};

// Verify original logical shapes before row tiling can flatten two different
// prefixes into the same tile. Direct CPU dispatch calls this rule too.
pub(super) fn check_elementwise<'a>(
    node_id: NodeId,
    op: ElementwiseOp,
    mut inputs: impl ExactSizeIterator<Item = Option<&'a TensorDesc>>,
    mut outputs: impl ExactSizeIterator<Item = Option<&'a TensorDesc>>,
) -> Result<(), CheckError> {
    let expected = match op {
        ElementwiseOp::Add
        | ElementwiseOp::Sub
        | ElementwiseOp::Mul
        | ElementwiseOp::ScaleBy => 2,
        _ => 1,
    };
    let fail = |detail: &str| CheckError::InvalidNodeBinding {
        node_id,
        detail: format!("elementwise {op:?} {detail}"),
    };
    if inputs.len() != expected || outputs.len() != 1 {
        return Err(fail("has the wrong number of operands"));
    }
    let out = outputs.next().flatten().ok_or_else(|| fail("missing output"))?;
    if matches!(op, ElementwiseOp::ScaleBy) {
        let x = inputs.next().flatten().ok_or_else(|| fail("missing input"))?;
        let s = inputs.next().flatten().ok_or_else(|| fail("missing input"))?;
        if x.shape != out.shape || x.dtype != out.dtype {
            return Err(fail("requires equal input and output shapes and dtypes"));
        }
        if s.numel().ok() != Some(1) || s.dtype != out.dtype {
            return Err(fail("requires a 1-element scalar of matching dtype"));
        }
        return Ok(());
    }
    for input in inputs {
        let desc = input.ok_or_else(|| fail("missing input"))?;
        if desc.shape != out.shape || desc.dtype != out.dtype {
            return Err(fail("requires equal input and output shapes and dtypes"));
        }
    }
    Ok(())
}

/// Classification of an overlapping arena byte-range hazard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AliasHazard {
    /// Output overwrites an input or still-live tensor needed by this or a later op.
    War,
    /// Two outputs of the same op or a live value alias the same bytes.
    Waw,
    /// Two graph inputs overlap before execution even starts.
    InputAlias,
    /// Ephemeral workspace aliases a live input, live-across value, or output.
    WorkspaceOverlap,
}

/// Typed schedule-verification failure.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CheckError {
    #[error("plan graph fingerprint {actual} does not match graph fingerprint {expected}")]
    GraphFingerprintMismatch {
        expected: GraphFingerprint,
        actual: GraphFingerprint,
    },
    #[error("plan target {plan_target} does not match arena target {arena_target}")]
    TargetMismatch {
        plan_target: ExecTarget,
        arena_target: ExecTarget,
    },
    #[error("invalid or duplicate VMM reservation: {context}")]
    InvalidVmmReservation { context: String },
    #[error(
        "backing reservation out of bounds at {context}: required {required_bytes} B exceeds reservation {reservation_bytes} B"
    )]
    BackingOutOfBounds {
        context: String,
        required_bytes: u64,
        reservation_bytes: u64,
    },
    #[error("weight binding mismatch at {context}: {detail}")]
    WeightBindingMismatch { context: String, detail: String },
    #[error("unapproved kernel '{kernel_id}' at node {node_id}: {detail}")]
    UnapprovedKernel {
        node_id: NodeId,
        kernel_id: String,
        detail: String,
    },
    #[error("required graph node {node_id} was omitted from schedule")]
    MissingGraphNode { node_id: NodeId },
    #[error("graph node {node_id} executed more than once in the same schedule pass/tile")]
    DuplicateGraphNode { node_id: NodeId },
    #[error("invalid node operand binding at node {node_id}: {detail}")]
    InvalidNodeBinding { node_id: NodeId, detail: String },
    #[error("invalid physically-tiled schedule at {context}: {detail}")]
    InvalidTileSchedule { context: String, detail: String },
    #[error("schedule op #{index} placed on wrong stream: expected {expected:?}, got {actual:?}")]
    WrongStream {
        index: usize,
        expected: StreamKind,
        actual: StreamKind,
    },
    #[error("duplicate signal for event {0}")]
    DuplicateEventSignal(EventId),
    #[error("missing TerminalJoin at the end of the compute stream")]
    MissingTerminalJoin,
    #[error("operations found after TerminalJoin on compute stream")]
    OpsAfterTerminalJoin,
    #[error("invalid arena slice arithmetic at {context}: offset={offset}, len={len}")]
    SliceOverflow {
        context: String,
        offset: u64,
        len: u64,
    },
    #[error(
        "overlapping arena slices ({hazard:?}) at {context}: {a_label} [{a_start}..{a_end}) overlaps {b_label} [{b_start}..{b_end})"
    )]
    OverlappingArenaSlice {
        hazard: AliasHazard,
        context: String,
        a_label: String,
        a_start: u64,
        a_end: u64,
        b_label: String,
        b_start: u64,
        b_end: u64,
    },
    #[error("node {node_id} reads undefined value {val_id}")]
    ReadBeforeDef { node_id: NodeId, val_id: ValId },
    #[error(
        "node {node_id} reads value {val_id} at [{actual_start}..{actual_end}) but live definition is at [{expected_start}..{expected_end})"
    )]
    ClobberedInput {
        node_id: NodeId,
        val_id: ValId,
        expected_start: u64,
        expected_end: u64,
        actual_start: u64,
        actual_end: u64,
    },
    #[error("graph output value {0} was never defined by the schedule")]
    UndefinedGraphOutput(ValId),
    #[error(
        "non-monotonic slot generation on {slot}: previous={previous_generation:?}, next={next_generation}"
    )]
    NonMonotonicSlotGeneration {
        slot: SlotId,
        previous_generation: Option<u64>,
        next_generation: u64,
    },
    #[error(
        "slot {slot} overwritten with generation {next_generation} on copy stream without WaitCopyFree for previous generation {previous_generation}"
    )]
    MissingCopyFreeWait {
        slot: SlotId,
        previous_generation: u64,
        next_generation: u64,
    },
    #[error("WaitCopyFree({event}) for {slot} on copy stream has no matching SignalCopyFree on compute stream")]
    MissingCopyFreeSignal { event: EventId, slot: SlotRef },
    #[error("SignalCopyReady({event}) for {slot} does not match latest WeightH2D generation {live_generation:?}")]
    MismatchedCopyReadySignal {
        event: EventId,
        slot: SlotRef,
        live_generation: Option<u64>,
    },
    #[error("WeightH2D into {slot} on copy stream has no matching SignalCopyReady")]
    MissingCopyReadySignal { slot: SlotRef },
    #[error("WaitCopyReady({event}) for {slot} references unknown or mismatched copy-ready event")]
    UnknownCopyReadyEvent { event: EventId, slot: SlotRef },
    #[error("node {node_id} reads {slot} without a prior WaitCopyReady on compute stream")]
    MissingCopyReadyWait { node_id: NodeId, slot: SlotRef },
    #[error(
        "stale slot generation at {context} on {slot}: expected live generation {expected_generation}, found {found_generation}"
    )]
    StaleSlotGeneration {
        context: String,
        slot: SlotId,
        expected_generation: u64,
        found_generation: u64,
    },
    #[error("node {node_id} reads {slot} after SignalCopyFree already released it")]
    UseAfterCopyFree { node_id: NodeId, slot: SlotRef },
    #[error("SignalCopyFree({event}) for {slot} issued without prior WaitCopyReady for that generation")]
    FreeWithoutReady { event: EventId, slot: SlotRef },
    #[error("staging slot {slot} was waited ready on compute stream but never released via SignalCopyFree before TerminalJoin")]
    UnreleasedSlot { slot: SlotRef },
    #[error("cross-stream deadlock cycle: compute WaitCopyReady({ready_event}) waits on copy work gated by future compute SignalCopyFree({free_event})")]
    DeadlockCycle {
        ready_event: EventId,
        free_event: EventId,
    },
    #[error("a wait on {0} comes before the event is recorded, and so waits for nothing")]
    WaitBeforeRecord(EventId),
    #[error("copy stream has undrained SignalCopyReady event(s) at TerminalJoin: {undrained:?}")]
    UndrainedCopyStream { undrained: Vec<EventId> },
    #[error(
        "mutable state version mismatch at node {node_id} for {state}: expected {expected_version:?}, got {actual_version} ({detail})"
    )]
    StateVersionMismatch {
        node_id: NodeId,
        state: StateId,
        expected_version: Option<u64>,
        actual_version: u64,
        detail: String,
    },
    #[error("invalid planner schedule optimization at {context}: {detail}")]
    InvalidScheduleOpt { context: String, detail: String },
}

/// Proof receipt emitted when [`verify_schedule`] succeeds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckReceipt {
    pub compute_ops_checked: usize,
    pub copy_ops_checked: usize,
    pub events_verified: usize,
    pub slots_verified: usize,
    pub peak_verified_arena_bytes: u64,
}

fn slice_range(slice: &ArenaSlice, context: &str) -> Result<(u64, u64), CheckError> {
    let end = slice
        .offset
        .checked_add(slice.len)
        .ok_or_else(|| CheckError::SliceOverflow {
            context: context.to_owned(),
            offset: slice.offset,
            len: slice.len,
        })?;
    Ok((slice.offset, end))
}

fn check_slice_in_backing(
    slice: &ArenaSlice,
    arena_backing_bytes: u64,
    context: &str,
) -> Result<(u64, u64), CheckError> {
    let (start, end) = slice_range(slice, context)?;
    if slice.len > 0 && end > arena_backing_bytes {
        return Err(CheckError::BackingOutOfBounds {
            context: context.to_owned(),
            required_bytes: end,
            reservation_bytes: arena_backing_bytes,
        });
    }
    Ok((start, end))
}

/// As [`check_slice_in_backing`], for what a step reads: an `in_place` input lies outside, which
/// `verify_schedule` has checked for each value.
fn check_input_in_backing(
    slice: &ArenaSlice,
    arena_backing_bytes: u64,
    context: &str,
) -> Result<(u64, u64), CheckError> {
    match slice.is_outside() {
        true => slice_range(slice, context),
        false => check_slice_in_backing(slice, arena_backing_bytes, context),
    }
}

/// As [`check_slice_in_backing`], for what a step writes, or leaves out: only an `unwritten` value may lie outside, or a copy
/// that waits in RAM.
fn check_output_in_backing(
    graph: &OpGraph,
    val: ValId,
    slice: &ArenaSlice,
    arena_backing_bytes: u64,
    context: &str,
) -> Result<(u64, u64), CheckError> {
    match graph.unwritten.contains(&val) || graph.in_ram(val) {
        true => check_input_in_backing(slice, arena_backing_bytes, context),
        false => check_slice_in_backing(slice, arena_backing_bytes, context),
    }
}

/// What waits in RAM lies in the step's own page-locked RAM, within the bytes that the plan takes, and nothing else does.
fn check_place_in_ram(graph: &OpGraph, plan: &CompiledPlan, val: ValId, slice: &ArenaSlice) -> Result<(), CheckError> {
    if slice.in_ram().is_some() != graph.in_ram(val) {
        return Err(CheckError::InvalidVmmReservation { context: format!("{val} is planned in RAM, or elsewhere, and the graph says the other") });
    }
    if let Some(at) = slice.in_ram() {
        check_slice_in_backing(&ArenaSlice { offset: at, ..*slice }, plan.arena.ram_bytes, &format!("{val} in RAM"))?;
    }
    Ok(())
}

/// Only [`OpKind::FromRam`] reads what waits in RAM, and it reads one piece of it. That nobody reads a place there before it's
/// written, or writes one that is still to be read, is what the check of the arena finds: the places in RAM are compared like
/// all others, in the order of the computing stream, on which these copies run.
fn check_copies_to_and_from_ram(graph: &OpGraph, node: &OpNode) -> Result<(), CheckError> {
    let refuse = |detail: String| Err(CheckError::InvalidNodeBinding { node_id: node.id, detail });
    let reads = matches!(node.op, OpKind::FromRam { .. });
    if let Some(input) = node.inputs.iter().find(|&&input| graph.in_ram(input) != reads) {
        return refuse(format!("{} reads {input}, which {} in RAM", node.op.tag(), if reads { "isn't" } else { "waits" }));
    }
    let (&[input], &[output]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return if reads || matches!(node.op, OpKind::ToRam) { refuse("a copy to or from RAM has one value on each side".to_owned()) } else { Ok(()) };
    };
    let (Some(from), Some(to)) = (graph.value_desc(input), graph.value_desc(output)) else { return refuse("missing descriptor".to_owned()) };
    let as_expected = match node.op {
        OpKind::ToRam => from == to,
        OpKind::FromRam { axis, start, len } => {
            axis < from.shape.len()
                && from.shape[..axis].iter().all(|&len| len == 1)
                && start.checked_add(len).is_some_and(|end| end <= from.shape[axis])
                && to.dtype == from.dtype
                && to.shape.len() == from.shape.len()
                && to.shape.iter().zip(&from.shape).enumerate().all(|(at, (&to, &from))| to == if at == axis { len } else { from })
        }
        _ => true,
    };
    if as_expected { Ok(()) } else { refuse(format!("{} of {:?} gives {:?}", node.op.tag(), from.shape, to.shape)) }
}

/// The labels are written out only for an error: every output is compared with every live value.
fn check_no_overlap(
    hazard: AliasHazard,
    context: &str,
    a_label: impl Display,
    a: &ArenaSlice,
    b_label: impl Display,
    b: &ArenaSlice,
) -> Result<(), CheckError> {
    let (a_start, a_end) = slice_range(a, context)?;
    let (b_start, b_end) = slice_range(b, context)?;
    if a.len == 0 || b.len == 0 {
        return Ok(());
    }
    if a_start < b_end && b_start < a_end {
        return Err(CheckError::OverlappingArenaSlice {
            hazard,
            context: context.to_owned(),
            a_label: a_label.to_string(),
            a_start,
            a_end,
            b_label: b_label.to_string(),
            b_start,
            b_end,
        });
    }
    Ok(())
}

type WeightIdentity = (String, String, u64, WeightEncoding);

fn weight_identity(w: &WeightRef) -> WeightIdentity {
    let (slot, scoped_key) = w.scoped_cache_key();
    (slot, scoped_key, w.bytes, w.encoding)
}

fn expected_value_bytes_for_pass(
    desc: &TensorDesc,
    active_tile: Option<RowTile>,
    context: &str,
) -> Result<u64, CheckError> {
    match active_tile {
        Some(tile) => {
            let tiled = tiled_tensor_desc(desc, tile.row_count).map_err(|e| {
                CheckError::InvalidTileSchedule {
                    context: context.to_owned(),
                    detail: e.to_string(),
                }
            })?;
            tiled.byte_len().map_err(|e| CheckError::InvalidTileSchedule {
                context: context.to_owned(),
                detail: e.to_string(),
            })
        }
        None => desc.byte_len().map_err(|e| CheckError::InvalidTileSchedule {
            context: context.to_owned(),
            detail: e.to_string(),
        }),
    }
}

fn expected_tile_host_offset(
    desc: &TensorDesc,
    tile: RowTile,
    context: &str,
) -> Result<u64, CheckError> {
    let trailing = *desc.shape.last().ok_or_else(|| {
        CheckError::InvalidTileSchedule {
            context: context.to_owned(),
            detail: "cannot tile rank-0 tensor".to_owned(),
        }
    })?;
    let row_bytes = (trailing as u64)
        .checked_mul(desc.dtype.byte_size() as u64)
        .ok_or_else(|| CheckError::InvalidTileSchedule {
            context: context.to_owned(),
            detail: "row bytes overflow".to_owned(),
        })?;
    (tile.row_start as u64)
        .checked_mul(row_bytes)
        .ok_or_else(|| CheckError::InvalidTileSchedule {
            context: context.to_owned(),
            detail: "host byte offset overflow".to_owned(),
        })
}

struct CopySlotState {
    live_generation: Option<u64>,
    signaled_ready: bool,
    waited_free_generation: Option<u64>,
}

struct CopyReadyInfo {
    slot: SlotRef,
    copy_pos: usize,
    /// All WaitCopyFree events appearing at or before `copy_pos` on the FIFO Copy stream.
    preceding_free_waits: Vec<EventId>,
}

/// Verify all descriptor, reservation backing, weight-key, kernel-legality, node-coverage,
/// physical-tiling, two-stream memory, liveness, generation, event-ordering, deadlock-freedom,
/// and terminal-drain invariants on `plan` against `graph`.
pub fn verify_schedule(graph: &OpGraph, plan: &CompiledPlan) -> Result<CheckReceipt, CheckError> {
    // 0. Verify graph identity, target identity, kernel-choices table length, and VMM backings.
    if plan.graph_fingerprint != graph.fingerprint {
        return Err(CheckError::GraphFingerprintMismatch {
            expected: graph.fingerprint,
            actual: plan.graph_fingerprint,
        });
    }
    if plan.arena.target != plan.target {
        return Err(CheckError::TargetMismatch {
            plan_target: plan.target,
            arena_target: plan.arena.target,
        });
    }
    if plan.arena.kernel_choices.len() != graph.nodes.len() {
        return Err(CheckError::InvalidNodeBinding {
            node_id: NodeId(0),
            detail: format!(
                "plan.arena.kernel_choices len {} != graph.nodes len {}",
                plan.arena.kernel_choices.len(),
                graph.nodes.len()
            ),
        });
    }

    let mut seen_handles: BTreeSet<u32> = BTreeSet::new();
    let mut arena_backing_bytes: u64 = 0;
    let mut has_arena_res = false;
    let mut pinned_non_block_backing: u64 = 0;
    let mut has_pinned_non_block_res = false;
    let mut pinned_block_backing: BTreeMap<BlockId, u64> = BTreeMap::new();
    let mut block_values_backing: BTreeMap<BlockId, u64> = BTreeMap::new();
    let mut ring_slot_backing: BTreeMap<SlotId, u64> = BTreeMap::new();
    let mut ulysses_comm_backing: u64 = 0;
    let mut has_ulysses_comm_res = false;
    let mut quant_act_scratch_backing: u64 = 0;
    let mut has_quant_act_scratch_res = false;
    let mut decode_scratch_backing: Option<u64> = None;

    for res in &plan.vmm_reservations {
        if !seen_handles.insert(res.handle_id) {
            return Err(CheckError::InvalidVmmReservation {
                context: format!("duplicate handle_id {}", res.handle_id),
            });
        }
        if res.aligned_bytes == 0 || res.aligned_bytes % VMM_PAGE_GRANULARITY_BYTES != 0 {
            return Err(CheckError::InvalidVmmReservation {
                context: format!(
                    "reservation {:?} aligned_bytes={} must be a positive multiple of {}",
                    res.role, res.aligned_bytes, VMM_PAGE_GRANULARITY_BYTES
                ),
            });
        }
        match res.role {
            VmmHandleRole::ActivationArena => {
                if has_arena_res {
                    return Err(CheckError::InvalidVmmReservation {
                        context: "duplicate ActivationArena reservation".to_owned(),
                    });
                }
                has_arena_res = true;
                arena_backing_bytes = res.aligned_bytes;
            }
            VmmHandleRole::PinnedNonBlockWeights => {
                if has_pinned_non_block_res {
                    return Err(CheckError::InvalidVmmReservation {
                        context: "duplicate PinnedNonBlockWeights reservation".to_owned(),
                    });
                }
                has_pinned_non_block_res = true;
                pinned_non_block_backing = res.aligned_bytes;
            }
            VmmHandleRole::PinnedBlock(block_id) => {
                if pinned_block_backing
                    .insert(block_id, res.aligned_bytes)
                    .is_some()
                {
                    return Err(CheckError::InvalidVmmReservation {
                        context: format!("duplicate PinnedBlock({block_id}) reservation"),
                    });
                }
            }
            VmmHandleRole::BlockValues(block_id) => {
                if block_values_backing.insert(block_id, res.aligned_bytes).is_some() {
                    return Err(CheckError::InvalidVmmReservation {
                        context: format!("duplicate BlockValues({block_id}) reservation"),
                    });
                }
            }
            VmmHandleRole::RingSlot(slot_id) => {
                if ring_slot_backing
                    .insert(slot_id, res.aligned_bytes)
                    .is_some()
                {
                    return Err(CheckError::InvalidVmmReservation {
                        context: format!("duplicate RingSlot({slot_id}) reservation"),
                    });
                }
            }
            VmmHandleRole::UlyssesCommScratch => {
                if has_ulysses_comm_res {
                    return Err(CheckError::InvalidVmmReservation {
                        context: "duplicate UlyssesCommScratch reservation".to_owned(),
                    });
                }
                has_ulysses_comm_res = true;
                ulysses_comm_backing = res.aligned_bytes;
            }
            VmmHandleRole::QuantActScratch => {
                if has_quant_act_scratch_res {
                    return Err(CheckError::InvalidVmmReservation {
                        context: "duplicate QuantActScratch reservation".to_owned(),
                    });
                }
                has_quant_act_scratch_res = true;
                quant_act_scratch_backing = res.aligned_bytes;
            }
            VmmHandleRole::DecodeScratch => {
                if decode_scratch_backing.replace(res.aligned_bytes).is_some() {
                    return Err(CheckError::InvalidVmmReservation {
                        context: "duplicate DecodeScratch reservation".to_owned(),
                    });
                }
            }
        }
    }

    let decode_scratch = estimate_full_resident_decode_scratch(graph, &plan.schedule).total_bytes();
    if let Some(backing) = decode_scratch_backing
        && decode_scratch > backing
    {
        return Err(CheckError::BackingOutOfBounds {
            context: "DecodeScratch".to_owned(),
            required_bytes: decode_scratch,
            reservation_bytes: backing,
        });
    }

    if plan.quant_act_scratch_bytes > quant_act_scratch_backing {
        return Err(CheckError::BackingOutOfBounds {
            context: "plan.quant_act_scratch_bytes".to_owned(),
            required_bytes: plan.quant_act_scratch_bytes,
            reservation_bytes: quant_act_scratch_backing,
        });
    }

    // Verify per-rank Ulysses SP NCCL comm scratch fits inside its UlyssesCommScratch reservation.
    let expected_ulysses = plan_graph_ulysses(graph).map_err(|e| CheckError::InvalidVmmReservation {
        context: format!("invalid Ulysses graph plan: {e}"),
    })?;
    let required_ulysses_comm = expected_ulysses
        .comm_scratch_vmm_bytes
        .max(plan.ulysses_plan.as_ref().map_or(0, |p| p.comm_scratch_vmm_bytes));
    if required_ulysses_comm > ulysses_comm_backing {
        return Err(CheckError::BackingOutOfBounds {
            context: "ulysses_comm_scratch".to_owned(),
            required_bytes: required_ulysses_comm,
            reservation_bytes: ulysses_comm_backing,
        });
    }

    // Verify declared arena total and all planned arena slices fit strictly inside ActivationArena.
    if plan.arena.total_arena_bytes > arena_backing_bytes {
        return Err(CheckError::BackingOutOfBounds {
            context: "plan.arena.total_arena_bytes".to_owned(),
            required_bytes: plan.arena.total_arena_bytes,
            reservation_bytes: arena_backing_bytes,
        });
    }
    for (&val_id, slice) in &plan.arena.value_slices {
        if slice.is_outside() != (graph.has_no_room(val_id, plan.target) && (graph.unwritten.contains(&val_id) || graph.inputs.contains(&val_id) || graph.in_ram(val_id))) {
            return Err(CheckError::InvalidVmmReservation {
                context: format!("{val_id} is planned in the arena or in place, and the graph says the other"),
            });
        }
        check_place_in_ram(graph, plan, val_id, slice)?;
        if graph.in_ram(val_id) && graph.outputs.contains(&val_id) {
            return Err(CheckError::InvalidVmmReservation { context: format!("{val_id} waits in RAM, and the graph gives it out") });
        }
        let _ = check_input_in_backing(
            slice,
            arena_backing_bytes,
            &format!("plan.arena.value_slices[{val_id}]"),
        )?;
    }
    for (&node_id, slice) in &plan.arena.workspace_slices {
        let _ = check_slice_in_backing(
            slice,
            arena_backing_bytes,
            &format!("plan.arena.workspace_slices[{node_id}]"),
        )?;
    }

    // Verify pinned non-block weights and resident blocks fit strictly in their reservations.
    if graph.pinned_weight_bytes > pinned_non_block_backing {
        return Err(CheckError::BackingOutOfBounds {
            context: "graph.pinned_weight_bytes".to_owned(),
            required_bytes: graph.pinned_weight_bytes,
            reservation_bytes: pinned_non_block_backing,
        });
    }
    let blocks = graph.blocks.len();
    if !plan.streamed_blocks.is_sorted_by(|a, b| a < b) || plan.streamed_blocks.last().is_some_and(|&at| at >= blocks) {
        return Err(CheckError::InvalidVmmReservation {
            context: format!("streamed blocks {:?} of {blocks} are not in order", plan.streamed_blocks),
        });
    }
    for block in plan.resident_blocks(graph) {
        if block.weight_bytes > 0 {
            let backed = pinned_block_backing.get(&block.id).copied().unwrap_or(0);
            if block.weight_bytes > backed {
                return Err(CheckError::BackingOutOfBounds {
                    context: format!("pinned block {}", block.id),
                    required_bytes: block.weight_bytes,
                    reservation_bytes: backed,
                });
            }
        }
    }

    for (at, block) in graph.blocks.iter().enumerate().filter(|&(at, _)| !plan.streams(at)) {
        let required_bytes = graph.travelling(at).map(|(_, bytes)| bytes).sum();
        let reservation_bytes = block_values_backing.get(&block.id).copied().unwrap_or(0);
        if required_bytes > reservation_bytes {
            let context = format!("what travels with block {}", block.id);
            return Err(CheckError::BackingOutOfBounds { context, required_bytes, reservation_bytes });
        }
    }

    // Build exact pinned weight identity set `(slot, key, bytes, encoding)`.
    let mut pinned_weight_set: BTreeSet<WeightIdentity> = BTreeSet::new();
    for w in &graph.pinned_weights {
        pinned_weight_set.insert(weight_identity(w));
    }
    for block in plan.resident_blocks(graph) {
        for w in &block.weights {
            pinned_weight_set.insert(weight_identity(w));
        }
    }

    let blocks_by_id: BTreeMap<BlockId, usize> =
        graph.blocks.iter().enumerate().map(|(at, block)| (block.id, at)).collect();

    // 1. Partition into independent Copy and Compute stream timelines while checking stream tags.
    let mut copy_ops: Vec<(usize, &ScheduleOp)> = Vec::new();
    let mut compute_ops: Vec<(usize, &ScheduleOp)> = Vec::new();

    for (idx, op) in plan.schedule.iter().enumerate() {
        match op {
            ScheduleOp::WeightH2D { stream, .. }
            | ScheduleOp::SignalCopyReady { stream, .. }
            | ScheduleOp::WaitCopyFree { stream, .. } => {
                if *stream != StreamKind::Copy {
                    return Err(CheckError::WrongStream {
                        index: idx,
                        expected: StreamKind::Copy,
                        actual: *stream,
                    });
                }
                copy_ops.push((idx, op));
            }
            ScheduleOp::WaitCopyReady { stream, .. }
            | ScheduleOp::TileInputRead { stream, .. }
            | ScheduleOp::ComputeNode { stream, .. }
            | ScheduleOp::TileOutputWrite { stream, .. }
            | ScheduleOp::SignalCopyFree { stream, .. }
            | ScheduleOp::TerminalJoin { stream, .. } => {
                if *stream != StreamKind::Compute {
                    return Err(CheckError::WrongStream {
                        index: idx,
                        expected: StreamKind::Compute,
                        actual: *stream,
                    });
                }
                compute_ops.push((idx, op));
            }
        }
    }

    // TerminalJoin must exist and be the final op on the Compute stream.
    if compute_ops.is_empty() {
        return Err(CheckError::MissingTerminalJoin);
    }
    for (c_pos, (_, op)) in compute_ops.iter().enumerate() {
        let is_last = c_pos + 1 == compute_ops.len();
        if matches!(op, ScheduleOp::TerminalJoin { .. }) && !is_last {
            return Err(CheckError::OpsAfterTerminalJoin);
        }
        if is_last && !matches!(op, ScheduleOp::TerminalJoin { .. }) {
            return Err(CheckError::MissingTerminalJoin);
        }
    }

    // 2. Verify Copy stream timeline independently, including exact weight bindings, ring-slot
    //    reservation backing, and strict contiguous slot generation monotonicity.
    let mut seen_events: BTreeSet<EventId> = BTreeSet::new();
    let mut copy_slots: BTreeMap<SlotId, CopySlotState> = BTreeMap::new();
    let mut copy_ready_events: BTreeMap<EventId, CopyReadyInfo> = BTreeMap::new();
    let mut copy_ready_order: Vec<(usize, EventId)> = Vec::new();
    let mut copy_free_waits: Vec<(EventId, SlotRef)> = Vec::new();
    let mut running_free_waits: Vec<EventId> = Vec::new();
    let mut slot_gen_weights: BTreeMap<SlotRef, BTreeSet<WeightIdentity>> = BTreeMap::new();
    let mut slot_of_input: BTreeMap<ValId, SlotRef> = BTreeMap::new();
    let mut h2d_node_exec_counts: BTreeMap<NodeId, usize> = BTreeMap::new();

    for (copy_pos, (_, op)) in copy_ops.iter().enumerate() {
        match op {
            ScheduleOp::WeightH2D {
                node_id,
                block,
                weights,
                inputs,
                slot,
                bytes,
                ..
            } => {
                let state = copy_slots.entry(slot.slot).or_insert(CopySlotState {
                    live_generation: None,
                    signaled_ready: true,
                    waited_free_generation: None,
                });
                let expected_gen = state.live_generation.map_or(1, |prev| prev.saturating_add(1));
                if let Some(prev_gen) = state.live_generation {
                    if slot.generation != expected_gen {
                        return Err(CheckError::NonMonotonicSlotGeneration {
                            slot: slot.slot,
                            previous_generation: Some(prev_gen),
                            next_generation: slot.generation,
                        });
                    }
                    if !state.signaled_ready {
                        return Err(CheckError::MissingCopyReadySignal {
                            slot: SlotRef {
                                slot: slot.slot,
                                generation: prev_gen,
                            },
                        });
                    }
                    if state.waited_free_generation != Some(prev_gen) {
                        return Err(CheckError::MissingCopyFreeWait {
                            slot: slot.slot,
                            previous_generation: prev_gen,
                            next_generation: slot.generation,
                        });
                    }
                } else if slot.generation != 1 {
                    return Err(CheckError::NonMonotonicSlotGeneration {
                        slot: slot.slot,
                        previous_generation: None,
                        next_generation: slot.generation,
                    });
                }

                // Verify ring/staging slot VMM reservation covers this H2D transfer including the
                // 256-byte per-weight staging alignment applied by `weight_h2d` (`#5365` MF1).
                let staged_required = staged_bytes(weights, inputs).unwrap_or(u64::MAX).max(*bytes);
                if staged_required > 0 {
                    let backed = ring_slot_backing.get(&slot.slot).copied().unwrap_or(0);
                    if staged_required > backed {
                        return Err(CheckError::BackingOutOfBounds {
                            context: format!("WeightH2D into {slot}"),
                            required_bytes: staged_required,
                            reservation_bytes: backed,
                        });
                    }
                }

                // Verify exact `(slot, key, bytes, encoding)` against `OpGraph`.
                match (node_id, block) {
                    (Some(nid), _) => {
                        let node = graph.node(*nid).ok_or_else(|| {
                            CheckError::WeightBindingMismatch {
                                context: format!("WeightH2D({slot})"),
                                detail: format!("unknown graph node {nid}"),
                            }
                        })?;
                        let OpKind::WeightH2D {
                            weight: expected_w,
                            slot: expected_slot,
                            block: expected_block,
                        } = &node.op
                        else {
                            return Err(CheckError::WeightBindingMismatch {
                                context: format!("WeightH2D({slot})"),
                                detail: format!("node {nid} is not OpKind::WeightH2D"),
                            });
                        };
                        if slot.slot != *expected_slot || block != expected_block {
                            return Err(CheckError::WeightBindingMismatch {
                                context: format!("WeightH2D({slot}, node {nid})"),
                                detail: format!(
                                    "expected slot={} block={expected_block:?}, got slot={} block={block:?}",
                                    expected_slot, slot.slot
                                ),
                            });
                        }
                        if weights.len() != 1
                            || &weights[0] != expected_w
                            || *bytes != expected_w.bytes
                            || !inputs.is_empty()
                        {
                            return Err(CheckError::WeightBindingMismatch {
                                context: format!("WeightH2D({slot}, node {nid})"),
                                detail: format!(
                                    "expected weight {:?} ({} B), got {:?} ({} B)",
                                    expected_w, expected_w.bytes, weights, bytes
                                ),
                            });
                        }
                        *h2d_node_exec_counts.entry(*nid).or_insert(0) += 1;
                    }
                    (None, Some(bid)) => {
                        let &at = blocks_by_id.get(bid).ok_or_else(|| {
                            CheckError::WeightBindingMismatch {
                                context: format!("WeightH2D({slot})"),
                                detail: format!("unknown block {bid}"),
                            }
                        })?;
                        if *weights != graph.blocks[at].weights
                            || *inputs != graph.block_takes(at)
                            || *bytes != copied_bytes(graph, at)
                        {
                            return Err(CheckError::WeightBindingMismatch {
                                context: format!("WeightH2D({slot}, block {bid})"),
                                detail: format!(
                                    "streamed weights/inputs/bytes do not match block {bid} descriptor"
                                ),
                            });
                        }
                    }
                    (None, None) => {
                        return Err(CheckError::WeightBindingMismatch {
                            context: format!("WeightH2D({slot})"),
                            detail: "WeightH2D must reference either a graph node or a block"
                                .to_owned(),
                        });
                    }
                }

                let staged_ids: BTreeSet<WeightIdentity> =
                    weights.iter().map(weight_identity).collect();
                slot_gen_weights.insert(*slot, staged_ids);
                slot_of_input.extend(inputs.iter().map(|&(val, _)| (val, *slot)));

                state.live_generation = Some(slot.generation);
                state.signaled_ready = false;
                state.waited_free_generation = None;
            }
            ScheduleOp::SignalCopyReady { event, slot, .. } => {
                if !seen_events.insert(*event) {
                    return Err(CheckError::DuplicateEventSignal(*event));
                }
                let live_gen = copy_slots.get(&slot.slot).and_then(|s| s.live_generation);
                if live_gen != Some(slot.generation) {
                    return Err(CheckError::MismatchedCopyReadySignal {
                        event: *event,
                        slot: *slot,
                        live_generation: live_gen,
                    });
                }
                if let Some(state) = copy_slots.get_mut(&slot.slot) {
                    state.signaled_ready = true;
                }
                copy_ready_events.insert(
                    *event,
                    CopyReadyInfo {
                        slot: *slot,
                        copy_pos,
                        preceding_free_waits: running_free_waits.clone(),
                    },
                );
                copy_ready_order.push((copy_pos, *event));
            }
            ScheduleOp::WaitCopyFree { event, slot, .. } => {
                let live_gen = copy_slots.get(&slot.slot).and_then(|s| s.live_generation);
                if live_gen != Some(slot.generation) {
                    return Err(CheckError::StaleSlotGeneration {
                        context: format!("WaitCopyFree({event})"),
                        slot: slot.slot,
                        expected_generation: live_gen.unwrap_or(0),
                        found_generation: slot.generation,
                    });
                }
                copy_free_waits.push((*event, *slot));
                running_free_waits.push(*event);
                if let Some(state) = copy_slots.get_mut(&slot.slot) {
                    // Redundant WaitCopyFree on the live generation is idempotent & accepted.
                    state.waited_free_generation = Some(slot.generation);
                }
            }
            _ => {}
        }
    }

    // Ensure every final WeightH2D on Copy stream has a SignalCopyReady.
    for (&slot_id, state) in &copy_slots {
        if let Some(live_gen) = state.live_generation
            && !state.signaled_ready
        {
            return Err(CheckError::MissingCopyReadySignal {
                slot: SlotRef {
                    slot: slot_id,
                    generation: live_gen,
                },
            });
        }
    }

    let is_tiled = matches!(plan.residency_mode, ResidencyMode::ActivationStriped { .. });

    // 3. Precompute last compute-stream reader per pass/tile for each ValId.
    //    For untiled plans, graph outputs live until end; for tiled plans, liveness resets at each
    //    tile boundary after TileOutputWrite consumes the tile outputs.
    let mut tile_last_use_per_op: Vec<BTreeMap<ValId, usize>> = Vec::new();
    let mut compute_pos_to_tile_bucket: Vec<usize> = vec![0; compute_ops.len()];
    if is_tiled {
        let mut cur_bucket = 0usize;
        let mut saw_output_in_bucket = false;
        tile_last_use_per_op.push(BTreeMap::new());
        for (c_pos, (_, op)) in compute_ops.iter().enumerate() {
            if matches!(op, ScheduleOp::TileInputRead { .. }) && saw_output_in_bucket {
                cur_bucket += 1;
                saw_output_in_bucket = false;
                tile_last_use_per_op.push(BTreeMap::new());
            }
            compute_pos_to_tile_bucket[c_pos] = cur_bucket;
            let map = &mut tile_last_use_per_op[cur_bucket];
            match op {
                ScheduleOp::TileInputRead { val_id, .. } => {
                    map.entry(*val_id).or_insert(c_pos);
                }
                ScheduleOp::ComputeNode {
                    input_slices,
                    output_slices,
                    ..
                } => {
                    for &(val_id, _) in input_slices {
                        let entry = map.entry(val_id).or_insert(c_pos);
                        if c_pos > *entry {
                            *entry = c_pos;
                        }
                    }
                    for &(val_id, _) in output_slices {
                        map.entry(val_id).or_insert(c_pos);
                    }
                }
                ScheduleOp::TileOutputWrite { val_id, .. } => {
                    saw_output_in_bucket = true;
                    let entry = map.entry(*val_id).or_insert(c_pos);
                    if c_pos > *entry {
                        *entry = c_pos;
                    }
                }
                _ => {}
            }
        }
    } else {
        let mut last_use_compute_pos: BTreeMap<ValId, usize> = BTreeMap::new();
        for (c_pos, (_, op)) in compute_ops.iter().enumerate() {
            if let ScheduleOp::ComputeNode {
                input_slices,
                output_slices,
                ..
            } = op
            {
                for &(val_id, _) in input_slices {
                    let entry = last_use_compute_pos.entry(val_id).or_insert(c_pos);
                    if c_pos > *entry {
                        *entry = c_pos;
                    }
                }
                for &(val_id, _) in output_slices {
                    last_use_compute_pos.entry(val_id).or_insert(c_pos);
                }
            }
        }
        let final_compute_pos = compute_ops.len();
        for &out_val in graph.outputs.iter().filter(|out| !graph.leaving.contains(out)) {
            last_use_compute_pos.insert(out_val, final_compute_pos);
        }
        tile_last_use_per_op.push(last_use_compute_pos);
    }

    // Expected non-H2D graph nodes that MUST execute once per pass/tile.
    let required_compute_nodes: BTreeSet<NodeId> = graph
        .nodes
        .iter()
        .filter(|n| !matches!(n.op, OpKind::WeightH2D { .. }))
        .map(|n| n.id)
        .collect();
    let required_h2d_nodes: BTreeSet<NodeId> = graph
        .nodes
        .iter()
        .filter(|n| matches!(n.op, OpKind::WeightH2D { .. }))
        .map(|n| n.id)
        .collect();

    // 4. Verify Compute stream timeline: live arena slices, reservation backing, defined-before-read,
    //    legal kernel selection, exact weight bindings, slot readiness/generations, copy-free
    //    releases, node coverage, tile coverage, and terminal drain.
    let mut defined_values: BTreeSet<ValId> = BTreeSet::new();
    let mut live_slices: BTreeMap<ValId, ArenaSlice> = BTreeMap::new();
    let mut peak_verified_arena_bytes: u64 = 0;

    // Seed graph inputs for untiled schedules and verify backing + non-overlap + exact length.
    if !is_tiled {
        for &inp_val in &graph.inputs {
            let desc = graph.value_desc(inp_val).ok_or_else(|| {
                CheckError::InvalidNodeBinding {
                    node_id: NodeId(0),
                    detail: format!("graph input {inp_val} missing descriptor"),
                }
            })?;
            let expected_len = expected_value_bytes_for_pass(desc, None, "graph input")?;
            let slice = *plan.arena.value_slices.get(&inp_val).ok_or_else(|| {
                CheckError::InvalidNodeBinding {
                    node_id: NodeId(0),
                    detail: format!("graph input {inp_val} missing planned arena slice"),
                }
            })?;
            if slice.len != expected_len {
                return Err(CheckError::InvalidNodeBinding {
                    node_id: NodeId(0),
                    detail: format!(
                        "graph input {inp_val} slice len {} != descriptor byte len {expected_len}",
                        slice.len
                    ),
                });
            }
            let (_, end) = check_input_in_backing(
                &slice,
                arena_backing_bytes,
                &format!("graph input {inp_val}"),
            )?;
            if !slice.is_outside() && end > peak_verified_arena_bytes {
                peak_verified_arena_bytes = end;
            }
            for (&other_val, other_slice) in &live_slices {
                check_no_overlap(
                    AliasHazard::InputAlias,
                    "graph inputs",
                    inp_val,
                    &slice,
                    other_val,
                    other_slice,
                )?;
            }
            defined_values.insert(inp_val);
            live_slices.insert(inp_val, slice);
        }
    }

    let mut ready_gen: BTreeMap<SlotId, u64> = BTreeMap::new();
    let mut freed_gen: BTreeMap<SlotId, u64> = BTreeMap::new();
    let mut compute_free_events: BTreeMap<EventId, (SlotRef, usize)> = BTreeMap::new();
    let mut compute_waits_on_copy: Vec<(usize, EventId)> = Vec::new();
    let mut drained_copy_events: BTreeSet<EventId> = BTreeSet::new();

    let mut executed_nodes_in_pass: BTreeSet<NodeId> = BTreeSet::new();
    let initial_state_versions: BTreeMap<StateId, u64> =
        graph.states.iter().map(|s| (s.id, 0u64)).collect();
    let mut state_versions: BTreeMap<StateId, u64> = initial_state_versions.clone();
    let mut active_tile: Option<RowTile> = None;
    let mut tile_inputs_seen: BTreeSet<ValId> = BTreeSet::new();
    let mut tile_outputs_seen: BTreeSet<ValId> = BTreeSet::new();
    let mut completed_tiles: usize = 0;
    let mut expected_total_tiles: Option<usize> = None;
    let mut output_tile_ranges: BTreeMap<ValId, Vec<(usize, usize)>> = BTreeMap::new();

    let graph_input_set: BTreeSet<ValId> = graph.inputs.iter().copied().collect();
    let graph_output_set: BTreeSet<ValId> = graph.outputs.iter().copied().collect();

    for (c_pos, (_, op)) in compute_ops.iter().enumerate() {
        let bucket = compute_pos_to_tile_bucket[c_pos];
        let last_use_compute_pos = &tile_last_use_per_op[bucket];

        match op {
            ScheduleOp::TileInputRead {
                val_id,
                tile,
                host_byte_offset,
                slice,
                ..
            } => {
                if !is_tiled {
                    return Err(CheckError::InvalidTileSchedule {
                        context: format!("TileInputRead({val_id})"),
                        detail: "TileInputRead is only valid in ActivationStriped mode".to_owned(),
                    });
                }
                if !graph_input_set.contains(val_id) {
                    return Err(CheckError::InvalidTileSchedule {
                        context: format!("TileInputRead({val_id})"),
                        detail: format!("{val_id} is not a declared graph input"),
                    });
                }
                if tile.row_count == 0
                    || tile.total_tiles == 0
                    || tile.row_start.saturating_add(tile.row_count) > tile.total_rows
                {
                    return Err(CheckError::InvalidTileSchedule {
                        context: format!("TileInputRead({val_id})"),
                        detail: format!("invalid tile bounds {tile:?}"),
                    });
                }
                match expected_total_tiles {
                    None => expected_total_tiles = Some(tile.total_tiles),
                    Some(exp) if exp != tile.total_tiles => {
                        return Err(CheckError::InvalidTileSchedule {
                            context: format!("TileInputRead({val_id})"),
                            detail: format!(
                                "inconsistent total_tiles {} vs {}",
                                tile.total_tiles, exp
                            ),
                        });
                    }
                    Some(_) => {}
                }
                match active_tile {
                    None => {
                        if tile.tile_index != completed_tiles {
                            return Err(CheckError::InvalidTileSchedule {
                                context: format!("TileInputRead({val_id})"),
                                detail: format!(
                                    "expected tile_index {completed_tiles}, got {}",
                                    tile.tile_index
                                ),
                            });
                        }
                        active_tile = Some(*tile);
                        defined_values.clear();
                        live_slices.clear();
                        executed_nodes_in_pass.clear();
                        state_versions = initial_state_versions.clone();
                        tile_inputs_seen.clear();
                        tile_outputs_seen.clear();
                    }
                    Some(cur) if cur != *tile => {
                        return Err(CheckError::InvalidTileSchedule {
                            context: format!("TileInputRead({val_id})"),
                            detail: format!(
                                "started tile {tile:?} before finishing previous tile {cur:?}"
                            ),
                        });
                    }
                    Some(_) => {}
                }
                if !tile_inputs_seen.insert(*val_id) {
                    return Err(CheckError::InvalidTileSchedule {
                        context: format!("TileInputRead({val_id})"),
                        detail: format!("duplicate TileInputRead for {val_id} in tile {}", tile.tile_index),
                    });
                }
                let desc = graph.value_desc(*val_id).ok_or_else(|| {
                    CheckError::InvalidTileSchedule {
                        context: format!("TileInputRead({val_id})"),
                        detail: "missing value desc".to_owned(),
                    }
                })?;
                let expected_len = expected_value_bytes_for_pass(
                    desc,
                    Some(*tile),
                    &format!("TileInputRead({val_id})"),
                )?;
                let expected_off =
                    expected_tile_host_offset(desc, *tile, &format!("TileInputRead({val_id})"))?;
                if slice.len != expected_len || *host_byte_offset != expected_off {
                    return Err(CheckError::InvalidTileSchedule {
                        context: format!("TileInputRead({val_id})"),
                        detail: format!(
                            "expected len={expected_len} host_offset={expected_off}, got len={} host_offset={host_byte_offset}",
                            slice.len
                        ),
                    });
                }
                let (_, end) = check_slice_in_backing(
                    slice,
                    arena_backing_bytes,
                    &format!("TileInputRead({val_id}, tile {})", tile.tile_index),
                )?;
                if end > peak_verified_arena_bytes {
                    peak_verified_arena_bytes = end;
                }
                for (&other_val, other_slice) in &live_slices {
                    check_no_overlap(
                        AliasHazard::InputAlias,
                        &format!("tile {} inputs", tile.tile_index),
                        val_id,
                        slice,
                        other_val,
                        other_slice,
                    )?;
                }
                defined_values.insert(*val_id);
                live_slices.insert(*val_id, *slice);
            }
            ScheduleOp::TileOutputWrite {
                val_id,
                tile,
                host_byte_offset,
                slice,
                ..
            } => {
                if !is_tiled {
                    return Err(CheckError::InvalidTileSchedule {
                        context: format!("TileOutputWrite({val_id})"),
                        detail: "TileOutputWrite is only valid in ActivationStriped mode"
                            .to_owned(),
                    });
                }
                if !graph_output_set.contains(val_id) {
                    return Err(CheckError::InvalidTileSchedule {
                        context: format!("TileOutputWrite({val_id})"),
                        detail: format!("{val_id} is not a declared graph output"),
                    });
                }
                let Some(cur_tile) = active_tile else {
                    return Err(CheckError::InvalidTileSchedule {
                        context: format!("TileOutputWrite({val_id})"),
                        detail: "TileOutputWrite without active tile".to_owned(),
                    });
                };
                if cur_tile != *tile {
                    return Err(CheckError::InvalidTileSchedule {
                        context: format!("TileOutputWrite({val_id})"),
                        detail: format!("mismatched tile {tile:?} vs active {cur_tile:?}"),
                    });
                }
                if !defined_values.contains(val_id) {
                    return Err(CheckError::UndefinedGraphOutput(*val_id));
                }
                let live = live_slices
                    .get(val_id)
                    .ok_or(CheckError::UndefinedGraphOutput(*val_id))?;
                let ctx = format!("TileOutputWrite({val_id}, tile {})", tile.tile_index);
                let (exp_s, exp_e) = check_slice_in_backing(live, arena_backing_bytes, &ctx)?;
                let (act_s, act_e) = check_slice_in_backing(slice, arena_backing_bytes, &ctx)?;
                if exp_s != act_s || exp_e != act_e {
                    return Err(CheckError::InvalidTileSchedule {
                        context: ctx,
                        detail: format!(
                            "output slice [{act_s}..{act_e}) does not match live [{exp_s}..{exp_e})"
                        ),
                    });
                }
                let desc = graph.value_desc(*val_id).ok_or_else(|| {
                    CheckError::InvalidTileSchedule {
                        context: ctx.clone(),
                        detail: "missing value desc".to_owned(),
                    }
                })?;
                let expected_len = expected_value_bytes_for_pass(desc, Some(*tile), &ctx)?;
                let expected_off = expected_tile_host_offset(desc, *tile, &ctx)?;
                if slice.len != expected_len || *host_byte_offset != expected_off {
                    return Err(CheckError::InvalidTileSchedule {
                        context: ctx,
                        detail: format!(
                            "expected len={expected_len} host_offset={expected_off}, got len={} host_offset={host_byte_offset}",
                            slice.len
                        ),
                    });
                }
                if !tile_outputs_seen.insert(*val_id) {
                    return Err(CheckError::InvalidTileSchedule {
                        context: format!("TileOutputWrite({val_id})"),
                        detail: format!("duplicate TileOutputWrite in tile {}", tile.tile_index),
                    });
                }
                output_tile_ranges
                    .entry(*val_id)
                    .or_default()
                    .push((tile.row_start, tile.row_start + tile.row_count));

                // When all outputs for this tile have been written, verify complete node coverage
                // for this tile and close the tile cleanly.
                if tile_outputs_seen.len() == graph_output_set.len() {
                    for &req_node in &required_compute_nodes {
                        if !executed_nodes_in_pass.contains(&req_node) {
                            return Err(CheckError::MissingGraphNode { node_id: req_node });
                        }
                    }
                    completed_tiles += 1;
                    active_tile = None;
                    defined_values.clear();
                    live_slices.clear();
                    executed_nodes_in_pass.clear();
                    state_versions = initial_state_versions.clone();
                    tile_inputs_seen.clear();
                    tile_outputs_seen.clear();
                }
            }
            ScheduleOp::WaitCopyReady { event, slot, .. } => {
                let Some(info) = copy_ready_events.get(event) else {
                    return Err(CheckError::UnknownCopyReadyEvent {
                        event: *event,
                        slot: *slot,
                    });
                };
                if info.slot != *slot {
                    return Err(CheckError::UnknownCopyReadyEvent {
                        event: *event,
                        slot: *slot,
                    });
                }
                if let Some(&cur_gen) = ready_gen.get(&slot.slot)
                    && slot.generation < cur_gen
                {
                    return Err(CheckError::StaleSlotGeneration {
                        context: format!("WaitCopyReady({event})"),
                        slot: slot.slot,
                        expected_generation: cur_gen,
                        found_generation: slot.generation,
                    });
                }
                ready_gen.insert(slot.slot, slot.generation);
                compute_waits_on_copy.push((c_pos, *event));
                // FIFO Copy stream: waiting on copy_pos transitively drains all events <= copy_pos.
                for &(ev_pos, ev_id) in &copy_ready_order {
                    if ev_pos <= info.copy_pos {
                        drained_copy_events.insert(ev_id);
                    }
                }
            }
            ScheduleOp::ComputeNode {
                node_id,
                kernel_id,
                input_slices,
                output_slices,
                workspace_slice,
                weight_slot,
                ..
            } => {
                let ctx = format!("node {node_id}");

                let node = graph.node(*node_id).ok_or_else(|| {
                    CheckError::InvalidNodeBinding {
                        node_id: *node_id,
                        detail: "node does not exist in OpGraph".to_owned(),
                    }
                })?;
                if let OpKind::Elementwise(op) = node.op {
                    check_elementwise(
                        node.id,
                        op,
                        node.inputs.iter().map(|&id| graph.value_desc(id)),
                        node.outputs.iter().map(|&id| graph.value_desc(id)),
                    )?;
                }
                if matches!(node.op, OpKind::WeightH2D { .. }) {
                    return Err(CheckError::InvalidNodeBinding {
                        node_id: *node_id,
                        detail: "OpKind::WeightH2D cannot execute as ComputeNode".to_owned(),
                    });
                }
                check_copies_to_and_from_ram(graph, node)?;
                for (val, slice) in input_slices.iter().chain(output_slices) {
                    check_place_in_ram(graph, plan, *val, slice)?;
                }
                if is_tiled && active_tile.is_none() {
                    return Err(CheckError::InvalidTileSchedule {
                        context: ctx.clone(),
                        detail: "ComputeNode executed outside an active tile".to_owned(),
                    });
                }
                if !executed_nodes_in_pass.insert(*node_id) {
                    return Err(CheckError::DuplicateGraphNode { node_id: *node_id });
                }

                // 0a. Verify input/output operand lists match OpGraph descriptors & byte lengths.
                if input_slices.len() != node.inputs.len() {
                    return Err(CheckError::InvalidNodeBinding {
                        node_id: *node_id,
                        detail: format!(
                            "input count {} != OpGraph input count {}",
                            input_slices.len(),
                            node.inputs.len()
                        ),
                    });
                }
                if output_slices.len() != node.outputs.len() {
                    return Err(CheckError::InvalidNodeBinding {
                        node_id: *node_id,
                        detail: format!(
                            "output count {} != OpGraph output count {}",
                            output_slices.len(),
                            node.outputs.len()
                        ),
                    });
                }

                let mut owned_in_descs: Vec<TensorDesc> = Vec::with_capacity(node.inputs.len());
                for (idx, (&(actual_val, slice), &expected_val)) in
                    input_slices.iter().zip(node.inputs.iter()).enumerate()
                {
                    if actual_val != expected_val {
                        return Err(CheckError::InvalidNodeBinding {
                            node_id: *node_id,
                            detail: format!(
                                "input[{idx}] expected {expected_val}, got {actual_val}"
                            ),
                        });
                    }
                    let desc = graph.value_desc(expected_val).ok_or_else(|| {
                        CheckError::InvalidNodeBinding {
                            node_id: *node_id,
                            detail: format!("missing descriptor for input {expected_val}"),
                        }
                    })?;
                    let expected_len = expected_value_bytes_for_pass(desc, active_tile, &ctx)?;
                    if slice.len != expected_len {
                        return Err(CheckError::InvalidNodeBinding {
                            node_id: *node_id,
                            detail: format!(
                                "input {expected_val} slice len {} != expected {expected_len}",
                                slice.len
                            ),
                        });
                    }
                    let _ = check_input_in_backing(
                        &slice,
                        arena_backing_bytes,
                        &format!("{ctx} input {expected_val}"),
                    )?;
                    let eff_desc = match active_tile {
                        Some(tile) => tiled_tensor_desc(desc, tile.row_count).map_err(|e| {
                            CheckError::InvalidTileSchedule {
                                context: ctx.clone(),
                                detail: e.to_string(),
                            }
                        })?,
                        None => desc.clone(),
                    };
                    owned_in_descs.push(eff_desc);
                }

                let mut owned_out_descs: Vec<TensorDesc> = Vec::with_capacity(node.outputs.len());
                for (idx, (&(actual_val, slice), &expected_val)) in
                    output_slices.iter().zip(node.outputs.iter()).enumerate()
                {
                    if actual_val != expected_val {
                        return Err(CheckError::InvalidNodeBinding {
                            node_id: *node_id,
                            detail: format!(
                                "output[{idx}] expected {expected_val}, got {actual_val}"
                            ),
                        });
                    }
                    let desc = graph.value_desc(expected_val).ok_or_else(|| {
                        CheckError::InvalidNodeBinding {
                            node_id: *node_id,
                            detail: format!("missing descriptor for output {expected_val}"),
                        }
                    })?;
                    let expected_len = expected_value_bytes_for_pass(desc, active_tile, &ctx)?;
                    if slice.len != expected_len {
                        return Err(CheckError::InvalidNodeBinding {
                            node_id: *node_id,
                            detail: format!(
                                "output {expected_val} slice len {} != expected {expected_len}",
                                slice.len
                            ),
                        });
                    }
                    let _ = check_output_in_backing(
                        graph,
                        expected_val,
                        &slice,
                        arena_backing_bytes,
                        &format!("{ctx} output {expected_val}"),
                    )?;
                    let eff_desc = match active_tile {
                        Some(tile) => tiled_tensor_desc(desc, tile.row_count).map_err(|e| {
                            CheckError::InvalidTileSchedule {
                                context: ctx.clone(),
                                detail: e.to_string(),
                            }
                        })?,
                        None => desc.clone(),
                    };
                    owned_out_descs.push(eff_desc);
                }

                // 0b. Verify legal kernel selection against `KERNEL_TABLE` + `plan.arena.kernel_choices`.
                let choice = plan
                    .arena
                    .kernel_choices
                    .get(node_id.index())
                    .ok_or_else(|| CheckError::UnapprovedKernel {
                        node_id: *node_id,
                        kernel_id: kernel_id.clone(),
                        detail: "missing entry in plan.arena.kernel_choices".to_owned(),
                    })?;
                if choice.node_id != *node_id
                    || choice.kernel_id != *kernel_id
                    || choice.target != plan.target
                    || choice.op_tag != node.op.tag()
                {
                    return Err(CheckError::UnapprovedKernel {
                        node_id: *node_id,
                        kernel_id: kernel_id.clone(),
                        detail: format!(
                            "schedule kernel '{kernel_id}' disagrees with plan kernel choice '{}' (target={}, op={})",
                            choice.kernel_id, choice.target, choice.op_tag
                        ),
                    });
                }
                let in_refs: Vec<&TensorDesc> = owned_in_descs.iter().collect();
                let out_refs: Vec<&TensorDesc> = owned_out_descs.iter().collect();
                let legal = select_kernel(node, &in_refs, &out_refs, plan.target, &node.precision)
                    .map_err(|e| CheckError::UnapprovedKernel {
                        node_id: *node_id,
                        kernel_id: kernel_id.clone(),
                        detail: e.to_string(),
                    })?;
                if legal.kernel_id != *kernel_id {
                    return Err(CheckError::UnapprovedKernel {
                        node_id: *node_id,
                        kernel_id: kernel_id.clone(),
                        detail: format!(
                            "expected legally selected kernel '{}', got '{kernel_id}'",
                            legal.kernel_id
                        ),
                    });
                }
                // Zero-workspace kernels are known statically; prepared ones carry the queried bytes.
                let required_workspace = legal
                    .workspace_bytes
                    .or(choice.workspace_bytes)
                    .ok_or_else(|| CheckError::UnapprovedKernel {
                        node_id: *node_id,
                        kernel_id: kernel_id.clone(),
                        detail: "workspace was never resolved by preparation".to_owned(),
                    })?;
                if required_workspace > 0 {
                    let Some(ws) = workspace_slice else {
                        return Err(CheckError::BackingOutOfBounds {
                            context: format!("{ctx} workspace"),
                            required_bytes: required_workspace,
                            reservation_bytes: 0,
                        });
                    };
                    if ws.len < required_workspace {
                        return Err(CheckError::BackingOutOfBounds {
                            context: format!("{ctx} workspace"),
                            required_bytes: required_workspace,
                            reservation_bytes: ws.len,
                        });
                    }
                }

                // 0c. Verify mutable state read/write versions against prior state_out updates
                //     (`#5259` MF5, strictly honoring `#5338` state scoping).
                for su in &node.state_in {
                    let Some(&expected_ver) = state_versions.get(&su.state) else {
                        return Err(CheckError::StateVersionMismatch {
                            node_id: *node_id,
                            state: su.state,
                            expected_version: None,
                            actual_version: su.version,
                            detail: "state_in references undeclared StateId".to_owned(),
                        });
                    };
                    if su.version != expected_ver {
                        return Err(CheckError::StateVersionMismatch {
                            node_id: *node_id,
                            state: su.state,
                            expected_version: Some(expected_ver),
                            actual_version: su.version,
                            detail: "state_in version does not match last state_out version"
                                .to_owned(),
                        });
                    }
                }
                for su in &node.state_out {
                    let Some(&cur_ver) = state_versions.get(&su.state) else {
                        return Err(CheckError::StateVersionMismatch {
                            node_id: *node_id,
                            state: su.state,
                            expected_version: None,
                            actual_version: su.version,
                            detail: "state_out references undeclared StateId".to_owned(),
                        });
                    };
                    let expected_next = cur_ver.saturating_add(1);
                    if su.version != expected_next {
                        return Err(CheckError::StateVersionMismatch {
                            node_id: *node_id,
                            state: su.state,
                            expected_version: Some(expected_next),
                            actual_version: su.version,
                            detail: "state_out version must be previous version + 1".to_owned(),
                        });
                    }
                    state_versions.insert(su.state, su.version);
                }

                // A. Verify every input is defined and matches its live arena slice.
                for &(val_id, slice) in input_slices {
                    if !defined_values.contains(&val_id) {
                        return Err(CheckError::ReadBeforeDef {
                            node_id: *node_id,
                            val_id,
                        });
                    }
                    let Some(live) = live_slices.get(&val_id) else {
                        return Err(CheckError::ReadBeforeDef {
                            node_id: *node_id,
                            val_id,
                        });
                    };
                    let (exp_s, exp_e) = slice_range(live, &ctx)?;
                    let (act_s, act_e) = slice_range(&slice, &ctx)?;
                    if exp_s != act_s || exp_e != act_e {
                        return Err(CheckError::ClobberedInput {
                            node_id: *node_id,
                            val_id,
                            expected_start: exp_s,
                            expected_end: exp_e,
                            actual_start: act_s,
                            actual_end: act_e,
                        });
                    }
                }

                // B. Verify staging slot readiness, live generation, non-freed state, AND
                //    exact `(slot, key, bytes, encoding)` weight bindings against OpGraph.
                let away = |val: &&ValId| graph.in_place.contains(*val) && plan.away(graph, **val);
                let read = node.inputs.iter().filter(away).map(|val| {
                    slot_of_input.get(val).ok_or_else(|| CheckError::WeightBindingMismatch {
                        context: ctx.clone(),
                        detail: format!("input {val} is in RAM and no slot has it"),
                    })
                });
                for slot_ref in read.chain(weight_slot.iter().map(Ok)) {
                    let slot_ref = slot_ref?;
                    let Some(&live_ready) = ready_gen.get(&slot_ref.slot) else {
                        return Err(CheckError::MissingCopyReadyWait {
                            node_id: *node_id,
                            slot: *slot_ref,
                        });
                    };
                    if live_ready != slot_ref.generation {
                        return Err(CheckError::StaleSlotGeneration {
                            context: ctx.clone(),
                            slot: slot_ref.slot,
                            expected_generation: live_ready,
                            found_generation: slot_ref.generation,
                        });
                    }
                    if let Some(&freed) = freed_gen.get(&slot_ref.slot)
                        && freed >= slot_ref.generation
                    {
                        return Err(CheckError::UseAfterCopyFree {
                            node_id: *node_id,
                            slot: *slot_ref,
                        });
                    }
                }

                let node_weights = node.op.weight_refs();
                if let Some(slot_ref) = weight_slot {
                    let staged = slot_gen_weights.get(slot_ref).ok_or_else(|| {
                        CheckError::WeightBindingMismatch {
                            context: ctx.clone(),
                            detail: format!("weight slot {slot_ref} has no staged weights"),
                        }
                    })?;
                    let mut matched_any_staged = false;
                    for w in &node_weights {
                        let wid = weight_identity(w);
                        if staged.contains(&wid) {
                            matched_any_staged = true;
                        } else if !pinned_weight_set.contains(&wid) {
                            return Err(CheckError::WeightBindingMismatch {
                                context: ctx.clone(),
                                detail: format!(
                                    "weight ({}, {}, {} B, {}) not staged in {} and not pinned",
                                    w.slot, w.key, w.bytes, w.encoding, slot_ref
                                ),
                            });
                        }
                    }
                    if !node_weights.is_empty() && !matched_any_staged {
                        return Err(CheckError::WeightBindingMismatch {
                            context: ctx.clone(),
                            detail: format!(
                                "bound weight_slot {slot_ref} holds none of node {node_id}'s weights"
                            ),
                        });
                    }
                } else {
                    for w in &node_weights {
                        let wid = weight_identity(w);
                        if !pinned_weight_set.contains(&wid) {
                            return Err(CheckError::WeightBindingMismatch {
                                context: ctx.clone(),
                                detail: format!(
                                    "node {node_id} references non-pinned weight ({}, {}, {} B, {}) with weight_slot=None",
                                    w.slot, w.key, w.bytes, w.encoding
                                ),
                            });
                        }
                    }
                }

                // C. Verify outputs fit in backing and do not overlap any live value (WAR) or each other (WAW).
                for (i, &(out_val, out_slice)) in output_slices.iter().enumerate() {
                    let (_, end) = check_output_in_backing(graph, out_val, &out_slice, arena_backing_bytes, &ctx)?;
                    if !out_slice.is_outside() && end > peak_verified_arena_bytes {
                        peak_verified_arena_bytes = end;
                    }
                    let is_readonly_reshape_alias = matches!(node.op, OpKind::Reshape { .. })
                        && input_slices.first().is_some_and(|(_, in_s)| {
                            in_s.offset == out_slice.offset && in_s.len == out_slice.len
                        });
                    let is_inplace_qknorm_alias = matches!(node.op, OpKind::QkNormRope { .. })
                        && i < 2
                        && input_slices.get(i).is_some_and(|(_, in_s)| {
                            in_s.offset == out_slice.offset && in_s.len == out_slice.len
                        });
                    // Over an operand that is read here for the last time, and by nothing else in this step.
                    let over = node.op.may_write_over().iter().filter(|_| i == 0).filter_map(|&at| input_slices.get(at).map(|(val, s)| (at, val, s))).find(
                        |&(at, val, s)| {
                            (s.offset, s.len) == (out_slice.offset, out_slice.len)
                                && !graph.inputs.contains(val)
                                && input_slices.iter().enumerate().all(|(other, (_, o))| {
                                    other == at || o.offset + o.len <= s.offset || s.offset + s.len <= o.offset
                                })
                        },
                    );
                    for (&live_val, live_slice) in &live_slices {
                        let exact_same_slice =
                            live_slice.offset == out_slice.offset && live_slice.len == out_slice.len;
                        if is_readonly_reshape_alias && exact_same_slice {
                            continue;
                        }
                        if (is_inplace_qknorm_alias || over.is_some())
                            && exact_same_slice
                            && last_use_compute_pos.get(&live_val).copied().unwrap_or(0) <= c_pos
                        {
                            continue;
                        }
                        check_no_overlap(
                            AliasHazard::War,
                            &ctx,
                            format_args!("output {out_val}"),
                            &out_slice,
                            format_args!("live {live_val}"),
                            live_slice,
                        )?;
                    }
                    for &(other_out, other_slice) in output_slices.iter().skip(i + 1) {
                        check_no_overlap(
                            AliasHazard::Waw,
                            &ctx,
                            format_args!("output {out_val}"),
                            &out_slice,
                            format_args!("output {other_out}"),
                            &other_slice,
                        )?;
                    }
                }

                // D. Verify ephemeral workspace fits in backing and does not overlap live values or outputs.
                if let Some(ws) = workspace_slice {
                    let (_, end) = check_slice_in_backing(ws, arena_backing_bytes, &format!("{ctx} workspace"))?;
                    if end > peak_verified_arena_bytes {
                        peak_verified_arena_bytes = end;
                    }
                    for (&live_val, live_slice) in &live_slices {
                        check_no_overlap(
                            AliasHazard::WorkspaceOverlap,
                            &ctx,
                            "workspace",
                            ws,
                            format_args!("live {live_val}"),
                            live_slice,
                        )?;
                    }
                    for &(out_val, out_slice) in output_slices {
                        check_no_overlap(
                            AliasHazard::WorkspaceOverlap,
                            &ctx,
                            "workspace",
                            ws,
                            format_args!("output {out_val}"),
                            &out_slice,
                        )?;
                    }
                }

                // E. Commit newly defined outputs and retire dead values after this node finishes.
                for &(out_val, out_slice) in output_slices {
                    defined_values.insert(out_val);
                    live_slices.insert(out_val, out_slice);
                }
                let dead_vals: Vec<ValId> = live_slices
                    .keys()
                    .copied()
                    .filter(|v| last_use_compute_pos.get(v).copied().unwrap_or(0) <= c_pos)
                    .collect();
                for dead in dead_vals {
                    live_slices.remove(&dead);
                }
            }
            ScheduleOp::SignalCopyFree { event, slot, .. } => {
                if !seen_events.insert(*event) {
                    return Err(CheckError::DuplicateEventSignal(*event));
                }
                if ready_gen.get(&slot.slot).copied() != Some(slot.generation) {
                    return Err(CheckError::FreeWithoutReady {
                        event: *event,
                        slot: *slot,
                    });
                }
                freed_gen.insert(slot.slot, slot.generation);
                compute_free_events.insert(*event, (*slot, c_pos));
            }
            ScheduleOp::TerminalJoin { drain_events, .. } => {
                for &ev in drain_events {
                    let Some(info) = copy_ready_events.get(&ev) else {
                        return Err(CheckError::UnknownCopyReadyEvent {
                            event: ev,
                            slot: SlotRef {
                                slot: SlotId(0),
                                generation: 0,
                            },
                        });
                    };
                    compute_waits_on_copy.push((c_pos, ev));
                    for &(ev_pos, ev_id) in &copy_ready_order {
                        if ev_pos <= info.copy_pos {
                            drained_copy_events.insert(ev_id);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // 5. Cross-stream verification: every Copy WaitCopyFree must match a Compute SignalCopyFree.
    for &(ev, slot) in &copy_free_waits {
        let Some(&(sig_slot, _)) = compute_free_events.get(&ev) else {
            return Err(CheckError::MissingCopyFreeSignal { event: ev, slot });
        };
        if sig_slot != slot {
            return Err(CheckError::MissingCopyFreeSignal { event: ev, slot });
        }
    }

    // 6. Verify every staging slot generation waited ready on Compute was released before exit
    //    (prevents host/next-step overwrite races on reusable slots).
    for (&slot_id, &r_gen) in &ready_gen {
        if freed_gen.get(&slot_id).copied() != Some(r_gen) {
            return Err(CheckError::UnreleasedSlot {
                slot: SlotRef {
                    slot: slot_id,
                    generation: r_gen,
                },
            });
        }
    }

    // 7. Verify cross-stream deadlock freedom: no Compute WaitCopyReady may depend on a
    //    Compute SignalCopyFree that appears at or after that WaitCopyReady.
    for &(wait_c_pos, ready_ev) in &compute_waits_on_copy {
        if let Some(info) = copy_ready_events.get(&ready_ev) {
            for &free_ev in &info.preceding_free_waits {
                if let Some(&(_, free_c_pos)) = compute_free_events.get(&free_ev)
                    && free_c_pos >= wait_c_pos
                {
                    return Err(CheckError::DeadlockCycle {
                        ready_event: ready_ev,
                        free_event: free_ev,
                    });
                }
            }
        }
    }

    // A wait issued before its event is recorded waits for nothing.
    let mut recorded: BTreeSet<EventId> = BTreeSet::new();
    for op in &plan.schedule {
        match op {
            ScheduleOp::SignalCopyReady { event, .. } | ScheduleOp::SignalCopyFree { event, .. } => {
                recorded.insert(*event);
            }
            ScheduleOp::WaitCopyReady { event, .. } | ScheduleOp::WaitCopyFree { event, .. }
                if !recorded.contains(event) =>
            {
                return Err(CheckError::WaitBeforeRecord(*event));
            }
            _ => {}
        }
    }

    // 8. Verify TerminalJoin drained 100% of Copy-stream work.
    let undrained: Vec<EventId> = copy_ready_events
        .keys()
        .copied()
        .filter(|ev| !drained_copy_events.contains(ev))
        .collect();
    if !undrained.is_empty() {
        return Err(CheckError::UndrainedCopyStream { undrained });
    }

    // 9. Verify complete OpGraph node coverage and graph output definition / tile coverage.
    if is_tiled {
        if active_tile.is_some() {
            return Err(CheckError::InvalidTileSchedule {
                context: "TerminalJoin".to_owned(),
                detail: "unclosed active tile at TerminalJoin".to_owned(),
            });
        }
        let exp_tiles = expected_total_tiles.unwrap_or(0);
        if exp_tiles == 0 || completed_tiles != exp_tiles {
            return Err(CheckError::InvalidTileSchedule {
                context: "TerminalJoin".to_owned(),
                detail: format!(
                    "completed {completed_tiles} tile(s), expected {exp_tiles} tile(s)"
                ),
            });
        }
        for &h2d_nid in &required_h2d_nodes {
            let count = h2d_node_exec_counts.get(&h2d_nid).copied().unwrap_or(0);
            if count < exp_tiles {
                return Err(CheckError::MissingGraphNode { node_id: h2d_nid });
            }
            if count > exp_tiles {
                return Err(CheckError::DuplicateGraphNode { node_id: h2d_nid });
            }
        }
        for &out_val in &graph.outputs {
            let desc = graph.value_desc(out_val).ok_or(CheckError::UndefinedGraphOutput(out_val))?;
            let total_rows = usize::try_from(desc.leading_rows().map_err(|e| {
                CheckError::InvalidTileSchedule {
                    context: format!("output {out_val}"),
                    detail: e.to_string(),
                }
            })?)
            .map_err(|_| CheckError::InvalidTileSchedule {
                context: format!("output {out_val}"),
                detail: "leading_rows exceeds usize".to_owned(),
            })?;
            let mut ranges = output_tile_ranges
                .get(&out_val)
                .cloned()
                .ok_or(CheckError::UndefinedGraphOutput(out_val))?;
            ranges.sort_unstable();
            let mut cursor = 0usize;
            for (start, end) in ranges {
                if start != cursor || end <= start {
                    return Err(CheckError::InvalidTileSchedule {
                        context: format!("output {out_val}"),
                        detail: format!(
                            "tile output range [{start}..{end}) breaks contiguous coverage at row {cursor}"
                        ),
                    });
                }
                cursor = end;
            }
            if cursor != total_rows {
                return Err(CheckError::InvalidTileSchedule {
                    context: format!("output {out_val}"),
                    detail: format!(
                        "tiled output covered {cursor} row(s), expected {total_rows} row(s)"
                    ),
                });
            }
        }
    } else {
        for &req_node in &required_compute_nodes {
            if !executed_nodes_in_pass.contains(&req_node) {
                return Err(CheckError::MissingGraphNode { node_id: req_node });
            }
        }
        for &h2d_nid in &required_h2d_nodes {
            let count = h2d_node_exec_counts.get(&h2d_nid).copied().unwrap_or(0);
            if count == 0 {
                return Err(CheckError::MissingGraphNode { node_id: h2d_nid });
            }
            if count > 1 {
                return Err(CheckError::DuplicateGraphNode { node_id: h2d_nid });
            }
        }
        for &out_val in &graph.outputs {
            if !defined_values.contains(&out_val) {
                return Err(CheckError::UndefinedGraphOutput(out_val));
            }
        }
    }

    // 10. Verify planner-owned CUDA `segment_opts` invariants (`GEMINI-NEXT-9` §3.3–§3.4).
    verify_segment_opts(
        graph,
        plan,
        arena_backing_bytes,
        quant_act_scratch_backing,
        &graph_input_set,
        &graph_output_set,
    )?;

    Ok(CheckReceipt {
        compute_ops_checked: compute_ops.len(),
        copy_ops_checked: copy_ops.len(),
        events_verified: seen_events.len(),
        slots_verified: copy_slots.len(),
        peak_verified_arena_bytes,
    })
}

fn verify_segment_opts(
    graph: &OpGraph,
    plan: &CompiledPlan,
    arena_backing_bytes: u64,
    quant_act_scratch_backing: u64,
    graph_inputs: &BTreeSet<ValId>,
    graph_outputs: &BTreeSet<ValId>,
) -> Result<(), CheckError> {
    let mut seen_ranges: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut consumers: BTreeMap<ValId, Vec<usize>> = BTreeMap::new();
    for (idx, op) in plan.schedule.iter().enumerate() {
        if let ScheduleOp::ComputeNode { node_id, .. } = op
            && let Some(node) = graph.node(*node_id)
        {
            for &v in &node.inputs {
                consumers.entry(v).or_default().push(idx);
            }
        }
    }

    // Which merged norm `QuantActScratch` holds, and for which stretch.
    let mut in_8_bits: Option<(usize, ValId)> = None;
    for (idx, op) in plan.schedule.iter().enumerate() {
        let ScheduleOp::ComputeNode { node_id, kernel_id, input_slices, output_slices, .. } = op else { continue };
        let seg = plan.segment_opts.iter().find(|seg| (seg.start_op..seg.end_op).contains(&idx));
        let (opt, start) = (seg.map(|seg| &seg.plan), seg.map_or(usize::MAX, |seg| seg.start_op));
        let skipped = opt.is_some_and(|opt| opt.skip_ops.contains(&idx));
        let merged = opt.and_then(|opt| opt.fused_mod_quant.get(&idx));
        if let Some(&norm) = merged {
            in_8_bits = Some((start, norm));
        }
        let quantizes = matches!(kernel_id.as_str(), "gemm_int8_mma" | "gemm_fp8_tma" | "cublaslt_matmul_fp8" | "cublaslt_matmul_nvfp4") || opt.is_some_and(|opt| opt.swiglu_linear_out.contains_key(&idx));
        let of_norm = graph.node(*node_id).is_some_and(|node| matches!(node.op, OpKind::Linear { .. })) && kernel_id == "gemm_int8_mma";
        let has_it = |val: &ValId| opt.is_some_and(|opt| opt.segmented_broadcast.contains_key(val)) || (of_norm && in_8_bits == Some((start, *val)));
        let written = output_slices.iter().find(|(_, slice)| slice.is_outside() && slice.in_ram().is_none() && !skipped && merged.is_none());
        let read = input_slices.iter().find(|(val, slice)| slice.is_outside() && slice.in_ram().is_none() && !graph.in_place.contains(val) && !skipped && !has_it(val));
        if quantizes && !skipped && in_8_bits.is_some_and(|(_, norm)| input_slices.iter().all(|&(val, _)| val != norm)) {
            in_8_bits = None;
        }
        if let Some((val, _)) = written.or(read) {
            return Err(CheckError::InvalidScheduleOpt {
                context: format!("unwritten[{val}]"),
                detail: format!("op {idx} needs it whole, and the plan has no room for it"),
            });
        }
    }

    for seg in &plan.segment_opts {
        let seg_ctx = format!("segment_opts[{}..{})", seg.start_op, seg.end_op);
        if seg.start_op >= seg.end_op || seg.end_op > plan.schedule.len() {
            return Err(CheckError::InvalidScheduleOpt {
                context: seg_ctx,
                detail: format!("invalid range for schedule len {}", plan.schedule.len()),
            });
        }
        if !seen_ranges.insert((seg.start_op, seg.end_op)) {
            return Err(CheckError::InvalidScheduleOpt {
                context: seg_ctx,
                detail: "duplicate segment range".to_owned(),
            });
        }
        let opt = &seg.plan;
        let in_seg = |i: usize| i >= seg.start_op && i < seg.end_op;
        let node_at = |i: usize| -> Result<&crate::exec::graph::OpNode, CheckError> {
            if !in_seg(i) {
                return Err(CheckError::InvalidScheduleOpt {
                    context: seg_ctx.clone(),
                    detail: format!("op index {i} outside segment range"),
                });
            }
            let ScheduleOp::ComputeNode { node_id, .. } = &plan.schedule[i] else {
                return Err(CheckError::InvalidScheduleOpt {
                    context: seg_ctx.clone(),
                    detail: format!("op index {i} is not a ComputeNode"),
                });
            };
            graph.node(*node_id).ok_or_else(|| CheckError::InvalidScheduleOpt {
                context: seg_ctx.clone(),
                detail: format!("missing graph node {node_id}"),
            })
        };

        // A merged step reads values the graph is already done with, so their place may be the step's own
        // result. `scratch` is what it needs outside the arena not to use its workspace.
        let keeps_unread = |op_i: usize, input: ArenaSlice, scratch: Option<(u64, u64)>, pass: &str| {
            let ScheduleOp::ComputeNode {
                output_slices,
                workspace_slice,
                ..
            } = &plan.schedule[op_i]
            else {
                return Ok(());
            };
            let unpacks = node_at(op_i)?.op.unpacks().is_some();
            let in_scratch = !unpacks && scratch.is_some_and(|(_, need)| plan.quant_act_scratch_bytes >= need);
            let results = output_slices
                .iter()
                .map(|(v, s)| opt.alias_slice.get(v).copied().unwrap_or(*s));
            if results
                .chain(workspace_slice.filter(|_| !in_scratch))
                .any(|out| overwrites_unread(out, input, false))
            {
                return Err(CheckError::InvalidScheduleOpt {
                    context: format!("{seg_ctx}.{pass}[{op_i}]"),
                    detail: "its result or workspace lies over what it still reads".to_owned(),
                });
            }
            Ok(())
        };

        for (i, op) in plan.schedule[seg.start_op..seg.end_op].iter().enumerate() {
            let at = seg.start_op + i;
            if let ScheduleOp::ComputeNode { output_slices, .. } = op
                && output_slices.iter().any(|(v, _)| graph.leaving.contains(v))
                && (opt.skip_ops.contains(&at) || opt.decode_fusions.skip_ops.contains(&at))
            {
                return Err(CheckError::InvalidScheduleOpt {
                    context: format!("{seg_ctx}.skip_ops[{at}]"),
                    detail: "an output that leaves the arena is made by a merged step".to_owned(),
                });
            }
        }

        // Check every alias slice is backed and never aliases a graph output or graph input.
        for (&val, slice) in &opt.alias_slice {
            if graph_outputs.contains(&val) || graph_inputs.contains(&val) {
                return Err(CheckError::InvalidScheduleOpt {
                    context: format!("{seg_ctx}.alias_slice[{val}]"),
                    detail: "must not alias a graph input or graph output".to_owned(),
                });
            }
            let _ = check_slice_in_backing(
                slice,
                arena_backing_bytes,
                &format!("{seg_ctx}.alias_slice[{val}]"),
            )?;
        }

        // Check Pass B (`fused_mod_quant`) fits in `quant_act_scratch_backing`.
        for (&op_i, _target_val) in &opt.fused_mod_quant {
            let node = node_at(op_i)?;
            if !matches!(node.op, OpKind::Modulate { .. }) {
                return Err(CheckError::InvalidScheduleOpt {
                    context: format!("{seg_ctx}.fused_mod_quant[{op_i}]"),
                    detail: "op is not Modulate".to_owned(),
                });
            }
            let Some(x_d) = node.inputs.first().and_then(|&v| graph.value_desc(v)) else {
                return Err(CheckError::InvalidScheduleOpt {
                    context: format!("{seg_ctx}.fused_mod_quant[{op_i}]"),
                    detail: "missing x descriptor".to_owned(),
                });
            };
            let dim = *x_d.shape.last().unwrap_or(&0);
            let rows = x_d.numel().unwrap_or(0) / dim.max(1);
            let need = act_quant_layout(WeightEncoding::Int8, rows, dim).map_or(u64::MAX, |(_, n)| n);
            if need > quant_act_scratch_backing {
                return Err(CheckError::BackingOutOfBounds {
                    context: format!("{seg_ctx}.fused_mod_quant[{op_i}]"),
                    required_bytes: need,
                    reservation_bytes: quant_act_scratch_backing,
                });
            }
        }

        // Check Pass B2 (`fused_act_prologues`) never collides with Pass A/B/C or skip_ops.
        for (&op_i, spec) in &opt.fused_act_prologues {
            let node = node_at(op_i)?;
            if !matches!(node.op, OpKind::Modulate { .. } | OpKind::SiluMul) {
                return Err(CheckError::InvalidScheduleOpt {
                    context: format!("{seg_ctx}.fused_act_prologues[{op_i}]"),
                    detail: "op is not Modulate or SiluMul".to_owned(),
                });
            }
            if opt.fused_mod_quant.contains_key(&op_i) || opt.skip_ops.contains(&op_i) {
                return Err(CheckError::InvalidScheduleOpt {
                    context: format!("{seg_ctx}.fused_act_prologues[{op_i}]"),
                    detail: "conflicts with fused_mod_quant or skip_ops".to_owned(),
                });
            }
            let _ = check_slice_in_backing(
                &spec.out_slice,
                arena_backing_bytes,
                &format!("{seg_ctx}.fused_act_prologues[{op_i}].out"),
            )?;
            for &(_, s) in &spec.input_vals {
                let _ = check_input_in_backing(
                    &s,
                    arena_backing_bytes,
                    &format!("{seg_ctx}.fused_act_prologues[{op_i}].in"),
                )?;
            }
            for &c_op in &spec.consumer_ops {
                let _ = node_at(c_op)?;
                for &(_, input) in &spec.input_vals {
                    keeps_unread(c_op, input, act_quant_layout(WeightEncoding::Int8, spec.m, spec.k), "fused_act_prologues")?;
                }
                if opt.split_linear_in.contains_key(&c_op)
                    || opt.swiglu_linear_out.contains_key(&c_op)
                    || opt.fused_mod_quant.contains_key(&c_op)
                    || opt.fused_gn_silu.contains_key(&c_op)
                    || opt.skip_ops.contains(&c_op)
                {
                    return Err(CheckError::InvalidScheduleOpt {
                        context: format!("{seg_ctx}.fused_act_prologues[{op_i}]"),
                        detail: format!("consumer op {c_op} collides with another fused/skipped pass"),
                    });
                }
            }
        }

        // Check Pass A/C slices fit in arena backing.
        for (&op_i, slice) in &opt.fused_gn_silu {
            let _ = node_at(op_i)?;
            if let ScheduleOp::ComputeNode { input_slices, .. } = &plan.schedule[op_i]
                && let Some((v, raw)) = input_slices.first()
                && overwrites_unread(*slice, *opt.alias_slice.get(v).unwrap_or(raw), true)
            {
                return Err(CheckError::InvalidScheduleOpt {
                    context: format!("{seg_ctx}.fused_gn_silu[{op_i}]"),
                    detail: "its result lies over the input it still reads".to_owned(),
                });
            }
            let _ = check_slice_in_backing(
                slice,
                arena_backing_bytes,
                &format!("{seg_ctx}.fused_gn_silu[{op_i}]"),
            )?;
        }
        for &op_i in opt.split_linear_in.keys() {
            let _ = node_at(op_i)?;
        }
        for (&op_i, (h_slice, rows, ff)) in &opt.swiglu_linear_out {
            let _ = node_at(op_i)?;
            keeps_unread(op_i, *h_slice, act_quant_layout(WeightEncoding::Int8, *rows, *ff), "swiglu_linear_out")?;
            let _ = check_slice_in_backing(
                h_slice,
                arena_backing_bytes,
                &format!("{seg_ctx}.swiglu_linear_out[{op_i}]"),
            )?;
        }

        // Check Pass E segmented broadcasts: slices backed and exact row-count match on every consumer.
        for (&val, segs) in &opt.segmented_broadcast {
            let total_rows: usize = segs.iter().map(|s| s.rows).sum();
            for s in segs {
                let _ = check_input_in_backing(
                    &s.src_slice,
                    arena_backing_bytes,
                    &format!("{seg_ctx}.segmented_broadcast[{val}]"),
                )?;
            }
            if let Some(cs) = consumers.get(&val) {
                for &c_op in cs {
                    let cn = node_at(c_op)?;
                    if opt.fused_mod_quant.contains_key(&c_op)
                        || matches!(
                            cn.op,
                            OpKind::Modulate { .. }
                                | OpKind::GateResidual {
                                    mode: GateMode::Linear
                                }
                        )
                    {
                        let x_d = cn.inputs.first().and_then(|&xv| graph.value_desc(xv));
                        let dim = x_d.and_then(|d| d.shape.last().copied()).unwrap_or(0);
                        let x_rows = x_d.and_then(|d| d.numel().ok()).unwrap_or(0) / dim.max(1);
                        if x_rows != total_rows {
                            return Err(CheckError::InvalidScheduleOpt {
                                context: format!("{seg_ctx}.segmented_broadcast[{val}]"),
                                detail: format!(
                                    "consumer op {c_op} has x_rows={x_rows} != seg total_rows={total_rows}"
                                ),
                            });
                        }
                    }
                }
            }
        }

        // Check every skipped op is a legally skippable op kind and every skipped Expand feeds
        // ONLY segmented-broadcast Concat consumers.
        for &skip_i in &opt.skip_ops {
            let node = node_at(skip_i)?;
            match &node.op {
                OpKind::Slice { .. }
                | OpKind::SiluMul
                | OpKind::Reshape { .. }
                | OpKind::Elementwise(crate::exec::graph::ElementwiseOp::Silu)
                | OpKind::Concat {
                    axis: 0,
                    update_in0_tail: false,
                    has_snap_out: false,
                }
                | OpKind::Permute { .. } => {}
                OpKind::Expand { .. } => {
                    let out_v = node.outputs[0];
                    let valid_expand_skip = opt.alias_slice.contains_key(&out_v)
                        || consumers.get(&out_v).is_some_and(|cs| {
                        !cs.is_empty()
                            && cs.iter().all(|&c_op| {
                                node_at(c_op).ok().is_some_and(|cn| {
                                    matches!(
                                        cn.op,
                                        OpKind::Concat {
                                            axis: 0,
                                            update_in0_tail: false,
                                            has_snap_out: false,
                                        }
                                    )
                                        && cn
                                            .outputs
                                            .first()
                                            .is_some_and(|ov| opt.segmented_broadcast.contains_key(ov))
                                })
                            })
                    });
                    if !valid_expand_skip {
                        return Err(CheckError::InvalidScheduleOpt {
                            context: format!("{seg_ctx}.skip_ops[{skip_i}]"),
                            detail: "skipped Expand has non-segmented-Concat consumer".to_owned(),
                        });
                    }
                }
                other => {
                    return Err(CheckError::InvalidScheduleOpt {
                        context: format!("{seg_ctx}.skip_ops[{skip_i}]"),
                        detail: format!("op {:?} is not legally skippable", other.tag()),
                    });
                }
            }
        }

        // Check in-place QkNormRope never overwrites a graph input or graph output.
        for idx in seg.start_op..seg.end_op {
            if let ScheduleOp::ComputeNode { node_id, .. } = &plan.schedule[idx]
                && let Some(node) = graph.node(*node_id)
                && matches!(node.op, OpKind::QkNormRope { .. })
            {
                for slot in 0..2 {
                    if let (Some(&in_v), Some(&out_v)) =
                        (node.inputs.get(slot), node.outputs.get(slot))
                        && opt.alias_slice.contains_key(&out_v)
                        && (graph_inputs.contains(&in_v) || graph_outputs.contains(&in_v))
                    {
                        return Err(CheckError::InvalidScheduleOpt {
                            context: format!("{seg_ctx}.qk_norm_rope[{idx}]"),
                            detail: format!(
                                "in-place QkNormRope would overwrite graph input/output {in_v}"
                            ),
                        });
                    }
                }
            }
        }

        // Verify planner-owned CUDA decode fusions (`GEMINI-NEXT-11` §2 #2).
        verify_decode_fusions(
            graph,
            plan,
            seg.start_op,
            seg.end_op,
            &seg_ctx,
            opt,
            arena_backing_bytes,
            graph_inputs,
            graph_outputs,
            &consumers,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn verify_decode_fusions(
    graph: &OpGraph,
    plan: &CompiledPlan,
    start_op: usize,
    end_op: usize,
    seg_ctx: &str,
    opt: &ScheduleOptPlan,
    arena_backing_bytes: u64,
    graph_inputs: &BTreeSet<ValId>,
    graph_outputs: &BTreeSet<ValId>,
    consumers: &BTreeMap<ValId, Vec<usize>>,
) -> Result<(), CheckError> {
    let df = &opt.decode_fusions;
    if df.is_empty() {
        return Ok(());
    }

    let in_seg = |i: usize| i >= start_op && i < end_op;
    let err = |sub: &str, detail: String| CheckError::InvalidScheduleOpt {
        context: format!("{seg_ctx}.decode_fusions.{sub}"),
        detail,
    };

    #[allow(clippy::type_complexity)]
    let compute_at = |i: usize,
                      sub: &str|
     -> Result<
        (
            &OpNode,
            &str,
            &[(ValId, ArenaSlice)],
            &[(ValId, ArenaSlice)],
            Option<&ArenaSlice>,
            Option<SlotRef>,
        ),
        CheckError,
    > {
        if !in_seg(i) {
            return Err(err(sub, format!("op index {i} outside segment range")));
        }
        let ScheduleOp::ComputeNode {
            node_id,
            kernel_id,
            input_slices,
            output_slices,
            workspace_slice,
            weight_slot,
            ..
        } = &plan.schedule[i]
        else {
            return Err(err(sub, format!("op index {i} is not a ComputeNode")));
        };
        let node = graph
            .node(*node_id)
            .ok_or_else(|| err(sub, format!("missing graph node {node_id}")))?;
        Ok((
            node,
            kernel_id.as_str(),
            input_slices.as_slice(),
            output_slices.as_slice(),
            workspace_slice.as_ref(),
            *weight_slot,
        ))
    };

    let mut producer: BTreeMap<ValId, usize> = BTreeMap::new();
    let mut last_use: BTreeMap<ValId, usize> = BTreeMap::new();
    for (idx, op) in plan.schedule.iter().enumerate() {
        if let ScheduleOp::ComputeNode { node_id, .. } = op
            && let Some(node) = graph.node(*node_id)
        {
            for &v in &node.inputs {
                last_use
                    .entry(v)
                    .and_modify(|e| *e = (*e).max(idx))
                    .or_insert(idx);
            }
            for &v in &node.outputs {
                producer.insert(v, idx);
                if graph_outputs.contains(&v) {
                    last_use.insert(v, plan.schedule.len());
                }
            }
        }
    }

    let slice_overlaps_base_writes = |slice: ArenaSlice, op_idx: usize| -> bool {
        if opt.skip_ops.contains(&op_idx)
            || opt.fused_mod_quant.contains_key(&op_idx)
            || opt.fused_act_prologues.contains_key(&op_idx)
        {
            return false;
        }
        let Ok((_, _, _, outs, ws, _)) = compute_at(op_idx, "clobber") else {
            return false;
        };
        if let Some(&gn_out) = opt.fused_gn_silu.get(&op_idx) {
            return ranges_overlap(slice.offset, slice.len, gn_out.offset, gn_out.len);
        }
        if outs
            .iter()
            .any(|(_, os)| ranges_overlap(slice.offset, slice.len, os.offset, os.len))
        {
            return true;
        }
        ws.is_some_and(|w| ranges_overlap(slice.offset, slice.len, w.offset, w.len))
    };

    // 1. Validate every `df.skip_ops` entry is inside segment, is a ComputeNode, and is strictly
    //    disjoint from base `opt.skip_ops` and base fused anchors.
    for &sk in &df.skip_ops {
        let _ = compute_at(sk, &format!("skip_ops[{sk}]"))?;
        if opt.skip_ops.contains(&sk) {
            return Err(err(
                &format!("skip_ops[{sk}]"),
                "decode fusion skip_ops must be disjoint from base ScheduleOptPlan.skip_ops"
                    .to_owned(),
            ));
        }
        if opt.fused_mod_quant.contains_key(&sk)
            || opt.fused_act_prologues.contains_key(&sk)
            || opt.fused_gn_silu.contains_key(&sk)
            || opt.split_linear_in.contains_key(&sk)
            || opt.swiglu_linear_out.contains_key(&sk)
        {
            return Err(err(
                &format!("skip_ops[{sk}]"),
                "decode fusion skip collides with a base Pass A/B/B2/C anchor op".to_owned(),
            ));
        }
    }

    let reshape_aliases =
        collect_zero_copy_reshape_aliases(graph, &plan.schedule, start_op, end_op, opt);

    // Pre-collect decode-skipped ops belonging to passes that explicitly consume
    // `scratch_val_ptrs` / `f32_val_ptrs`, so Pass F1 consumer verification can distinguish them
    // from arbitrary skipped ops (and ALWAYS reject Pass-D removed `Slice`s in `opt.skip_ops`).
    let mut scratch_safe_decode_skips: BTreeSet<usize> = BTreeSet::new();
    for p in df.fused_ssm_conv.values() {
        scratch_safe_decode_skips.extend(p.skipped_ops.iter().copied());
    }
    for p in df.fused_gdn_decay_beta.values() {
        scratch_safe_decode_skips.extend(p.skipped_ops.iter().copied());
    }
    for p in df.f32_full_attn.values() {
        if let Some(g) = &p.gated {
            scratch_safe_decode_skips.insert(g.op_sig);
        }
    }
    for p in df.f32_gdn_layers.values() {
        scratch_safe_decode_skips.extend(p.skipped_ops.iter().copied());
    }
    for p in df.fused_sigmoid_gate.values() {
        scratch_safe_decode_skips.insert(p.op_sig);
    }
    for p in df.parallel_qk_attn.values() {
        scratch_safe_decode_skips.extend([p.op_qn, p.op_kn, p.op_qr, p.op_kr]);
    }

    let mut owned_skips: BTreeSet<usize> = BTreeSet::new();
    let mut claimed_anchors: BTreeSet<usize> = BTreeSet::new();
    let mut claim_anchor = |op_i: usize, sub: &str| -> Result<(), CheckError> {
        if opt.skip_ops.contains(&op_i) || df.skip_ops.contains(&op_i) {
            return Err(err(
                sub,
                format!("anchor op {op_i} is also present in skip_ops"),
            ));
        }
        if opt.fused_mod_quant.contains_key(&op_i)
            || opt.fused_act_prologues.contains_key(&op_i)
            || opt.fused_gn_silu.contains_key(&op_i)
            || opt.split_linear_in.contains_key(&op_i)
            || opt.swiglu_linear_out.contains_key(&op_i)
        {
            return Err(err(
                sub,
                format!("anchor op {op_i} collides with a base Pass A/B/B2/C fusion"),
            ));
        }
        if !claimed_anchors.insert(op_i) {
            return Err(err(
                sub,
                format!("anchor op {op_i} claimed by multiple decode fusions"),
            ));
        }
        Ok(())
    };
    let mut claim_skip = |sk: usize, sub: &str| -> Result<(), CheckError> {
        if !df.skip_ops.contains(&sk) {
            return Err(err(
                sub,
                format!("fusion skipped op {sk} is missing from decode_fusions.skip_ops"),
            ));
        }
        if !owned_skips.insert(sk) {
            return Err(err(
                sub,
                format!("skipped op {sk} is claimed by multiple decode fusions"),
            ));
        }
        Ok(())
    };

    let mut fused_scratch_spans: Vec<(usize, usize, String)> = Vec::new();
    let mut f32_lin_spans: Vec<(usize, usize, String)> = Vec::new();
    let mut all_f32_slots: BTreeMap<ValId, F32DecodeSlot> = BTreeMap::new();

    // 2. Pass F0 (`fused_linear_argmax`).
    for (&op_lin, la) in &df.fused_linear_argmax {
        let sub = format!("fused_linear_argmax[{op_lin}]");
        claim_anchor(op_lin, &sub)?;
        let (n_lin, k_lin, ins_lin, outs_lin, _, _) = compute_at(op_lin, &sub)?;
        let OpKind::Linear {
            in_features,
            out_features,
            bias: None,
            ..
        } = &n_lin.op
        else {
            return Err(err(&sub, "anchor is not Linear(bias: None)".to_owned()));
        };
        if !is_cuda_ggml_linear_kernel(k_lin) {
            return Err(err(&sub, format!("anchor kernel {k_lin} is not GGML")));
        }
        let in_d = graph
            .value_desc(ins_lin[0].0)
            .ok_or_else(|| err(&sub, "missing Linear input desc".to_owned()))?;
        if !matches!(in_d.dtype, DType::Bf16 | DType::F32)
            || in_d.numel().unwrap_or(0) / (*in_features).max(1) != 1
        {
            return Err(err(
                &sub,
                "Linear input must be M == 1 BF16 or F32".to_owned(),
            ));
        }
        if la.vocab != *out_features {
            return Err(err(
                &sub,
                format!("vocab {} != out_features {}", la.vocab, out_features),
            ));
        }
        let logits_val = outs_lin[0].0;
        if graph_outputs.contains(&logits_val) {
            return Err(err(&sub, "logits output is a graph output".to_owned()));
        }
        if la.argmax_op != op_lin + 1 {
            return Err(err(
                &sub,
                format!("argmax_op {} != op_lin + 1 ({})", la.argmax_op, op_lin + 1),
            ));
        }
        if consumers.get(&logits_val).map(Vec::as_slice) != Some(&[la.argmax_op]) {
            return Err(err(
                &sub,
                "logits must have sole consumer argmax_op".to_owned(),
            ));
        }
        let (n_am, _, _, _, _, _) = compute_at(la.argmax_op, &sub)?;
        if !matches!(n_am.op, OpKind::Argmax) {
            return Err(err(&sub, "argmax_op is not OpKind::Argmax".to_owned()));
        }
        claim_skip(la.argmax_op, &sub)?;
        let _ = check_slice_in_backing(
            &la.argmax_out_slice,
            arena_backing_bytes,
            &format!("{seg_ctx}.decode_fusions.{sub}.out"),
        )?;
        let _ = check_slice_in_backing(
            &la.argmax_ws_slice,
            arena_backing_bytes,
            &format!("{seg_ctx}.decode_fusions.{sub}.ws"),
        )?;
        let max_blocks = la.vocab.div_ceil(2048).clamp(1, 1024);
        let need_ws = ((la.vocab * 4) as u64)
            .next_multiple_of(256)
            .saturating_add(
                ((max_blocks * 4) as u64)
                    .next_multiple_of(256)
                    .saturating_mul(2),
            );
        if la.argmax_ws_slice.len < need_ws {
            return Err(err(
                &sub,
                format!(
                    "argmax_ws_slice len {} < required {need_ws}",
                    la.argmax_ws_slice.len
                ),
            ));
        }
        let q8_need = (GgmlType::q8_1_row_bytes(*in_features) as u64).next_multiple_of(256);
        if la.required_quant_scratch_bytes < q8_need {
            return Err(err(
                &sub,
                format!(
                    "required_quant_scratch_bytes {} < {q8_need}",
                    la.required_quant_scratch_bytes
                ),
            ));
        }
    }

    // 3. Pass F3 / F3b (`fused_ggml_swiglu`).
    let mut ggml_swiglu_consumers_of: BTreeMap<ValId, Vec<usize>> = BTreeMap::new();
    for (&op_silu, sw) in &df.fused_ggml_swiglu {
        let sub = format!("fused_ggml_swiglu[{op_silu}]");
        claim_anchor(op_silu, &sub)?;
        let (n_silu, _, _, outs_silu, _, _) = compute_at(op_silu, &sub)?;
        if !matches!(n_silu.op, OpKind::SiluMul) || n_silu.inputs.len() != 2 {
            return Err(err(&sub, "anchor is not 2-input SiluMul".to_owned()));
        }
        let (gate_val, up_val) = (n_silu.inputs[0], n_silu.inputs[1]);
        if graph_outputs.contains(&gate_val)
            || graph_outputs.contains(&up_val)
            || consumers.get(&gate_val).map(Vec::as_slice) != Some(&[op_silu])
            || consumers.get(&up_val).map(Vec::as_slice) != Some(&[op_silu])
        {
            return Err(err(
                &sub,
                "gate/up values must be non-output single-consumer inputs to SiluMul".to_owned(),
            ));
        }
        if sw.op_gate == sw.op_up
            || producer.get(&gate_val) != Some(&sw.op_gate)
            || producer.get(&up_val) != Some(&sw.op_up)
        {
            return Err(err(
                &sub,
                "op_gate / op_up do not match producers of SiluMul inputs".to_owned(),
            ));
        }
        claim_skip(sw.op_gate, &sub)?;
        claim_skip(sw.op_up, &sub)?;
        let min_op = sw.op_gate.min(sw.op_up);
        if min_op >= op_silu
            || !(min_op..op_silu)
                .all(|m| m == sw.op_gate || m == sw.op_up || opt.skip_ops.contains(&m))
        {
            return Err(err(
                &sub,
                "unexpected active op between op_gate/op_up and op_silu".to_owned(),
            ));
        }
        let (n_g, k_g, ins_g, _, _, _) = compute_at(sw.op_gate, &sub)?;
        let (n_u, k_u, ins_u, _, _, _) = compute_at(sw.op_up, &sub)?;
        let (
            OpKind::Linear {
                in_features: kg,
                out_features: ng,
                weight: wg,
                bias: None,
            },
            OpKind::Linear {
                in_features: ku,
                out_features: nu,
                weight: wu,
                bias: None,
            },
        ) = (&n_g.op, &n_u.op)
        else {
            return Err(err(
                &sub,
                "op_gate and op_up must be Linear(bias: None)".to_owned(),
            ));
        };
        if !is_cuda_ggml_linear_kernel(k_g) || k_g != k_u
            || *kg != sw.k
            || *ku != sw.k
            || *ng != sw.n
            || *nu != sw.n
            || wg != &sw.gate_weight
            || wu != &sw.up_weight
            || ins_g[0].0 != sw.x_val
            || ins_u[0].0 != sw.x_val
        {
            return Err(err(
                &sub,
                "op_gate/op_up geometry, weights, kernel, or input mismatch".to_owned(),
            ));
        }
        let Some(wt) = GgmlType::of(wg.encoding) else {
            return Err(err(&sub, "unsupported GGML weight encoding".to_owned()));
        };
        let x_d = graph
            .value_desc(sw.x_val)
            .ok_or_else(|| err(&sub, "missing x_val desc".to_owned()))?;
        if !matches!(x_d.dtype, DType::Bf16 | DType::F32)
            || x_d.dtype != sw.x_dtype
            || x_d.numel().unwrap_or(0) / sw.k.max(1) != sw.m
        {
            return Err(err(&sub, "x_val dtype or row count mismatch".to_owned()));
        }
        let _ = check_input_in_backing(
            &sw.x_slice,
            arena_backing_bytes,
            &format!("{seg_ctx}.decode_fusions.{sub}.x"),
        )?;
        let silu_out_val = outs_silu[0].0;
        let silu_out_sl = opt
            .alias_slice
            .get(&silu_out_val)
            .copied()
            .unwrap_or(outs_silu[0].1);
        let f32_need = ((sw.m * sw.n * 4) as u64).next_multiple_of(256);
        if let Some(ws) = sw.gate_ws_slice {
            let _ = check_slice_in_backing(
                &ws,
                arena_backing_bytes,
                &format!("{seg_ctx}.decode_fusions.{sub}.ws"),
            )?;
            if ranges_overlap(ws.offset, ws.len, silu_out_sl.offset, silu_out_sl.len) {
                return Err(err(
                    &sub,
                    "gate_ws_slice overlaps silu_out_sl (in-place F32->BF16 cast race)".to_owned(),
                ));
            }
            if ranges_overlap(ws.offset, ws.len, sw.x_slice.offset, sw.x_slice.len) {
                return Err(err(
                    &sub,
                    "gate_ws_slice overlaps x_slice".to_owned(),
                ));
            }
            if ws.len < f32_need {
                return Err(err(
                    &sub,
                    format!("gate_ws_slice len {} < f32_need {f32_need}", ws.len),
                ));
            }
        }
        if sw.m == 1 {
            if sw.requires_mmq_fusion {
                return Err(err(&sub, "m == 1 must not set requires_mmq_fusion".to_owned()));
            }
        } else if sw.m > GGML_MMVQ_MAX_BATCH_SIZE {
            if !sw.requires_mmq_fusion
                || !wt.is_mmq_fusion_supported()
                || sw.gate_ws_slice.is_none()
            {
                return Err(err(
                    &sub,
                    "m > GGML_MMVQ_MAX_BATCH_SIZE requires MMQ fusion support and gate_ws_slice"
                        .to_owned(),
                ));
            }
        } else {
            return Err(err(
                &sub,
                format!("unsupported SwiGLU batch m={} (must be 1 or >8)", sw.m),
            ));
        }
        if sw.direct_f32_to_next_down {
            if sw.m != 1
                || graph_outputs.contains(&silu_out_val)
                || sw.down_op != Some(op_silu + 1)
                || sw.required_fused_scratch_bytes < f32_need
            {
                return Err(err(
                    &sub,
                    "invalid direct_f32_to_next_down precondition".to_owned(),
                ));
            }
            let op_dn = op_silu + 1;
            if consumers.get(&silu_out_val).map(Vec::as_slice) != Some(&[op_dn]) {
                return Err(err(
                    &sub,
                    "direct_f32_to_next_down silu output must feed only op_silu + 1".to_owned(),
                ));
            }
            let (n_dn, k_dn, _, _, _, _) = compute_at(op_dn, &sub)?;
            if !is_cuda_ggml_linear_kernel(k_dn) || !matches!(&n_dn.op, OpKind::Linear { in_features, .. } if *in_features == sw.n)
            {
                return Err(err(
                    &sub,
                    "direct_f32_to_next_down consumer is not matching GGML Linear".to_owned(),
                ));
            }
            fused_scratch_spans.push((op_silu, op_dn, sub.clone()));
        } else if !sw.silu_out_is_f32 && sw.gate_ws_slice.is_none() {
            return Err(err(
                &sub,
                "non-direct non-F32 SwiGLU requires disjoint gate_ws_slice".to_owned(),
            ));
        }
        ggml_swiglu_consumers_of
            .entry(sw.x_val)
            .or_default()
            .push(op_silu);
    }

    // 4. Pass F1 (`fused_sibling_linear`) — explicitly enforces `#5470` Klein BF16 slice safety!
    for (&first_op, sib) in &df.fused_sibling_linear {
        let sub = format!("fused_sibling_linear[{first_op}]");
        claim_anchor(first_op, &sub)?;
        if plan.residency_mode != ResidencyMode::FullResident {
            return Err(err(
                &sub,
                "fused_sibling_linear requires ResidencyMode::FullResident".to_owned(),
            ));
        }
        if !(2..=4).contains(&sib.members.len()) {
            return Err(err(
                &sub,
                format!("invalid sibling group size {}", sib.members.len()),
            ));
        }
        if sib.members[0].op_idx != first_op {
            return Err(err(
                &sub,
                format!(
                    "members[0].op_idx {} != anchor {first_op}",
                    sib.members[0].op_idx
                ),
            ));
        }
        if !matches!(sib.dtype, DType::Bf16 | DType::Fp16)
            || sib.is_ggml != sib.weight_enc.is_ggml()
        {
            return Err(err(&sub, "invalid sibling dtype or is_ggml flag".to_owned()));
        }
        let eb = sib.dtype.byte_size();
        let mut prev_op: Option<usize> = None;
        let mut running_out = 0usize;
        let mut seen_wkeys: BTreeSet<(String, String)> = BTreeSet::new();
        let mut member_ops_set: BTreeSet<usize> = BTreeSet::new();
        for (mi, m) in sib.members.iter().enumerate() {
            if prev_op.is_some_and(|p| m.op_idx <= p) {
                return Err(err(&sub, "member op_idx list is not strictly increasing".to_owned()));
            }
            prev_op = Some(m.op_idx);
            member_ops_set.insert(m.op_idx);
            if mi > 0 {
                claim_skip(m.op_idx, &sub)?;
            }
            let (node, k_id, ins, outs, _, w_slot) = compute_at(m.op_idx, &sub)?;
            let OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias: None,
            } = &node.op
            else {
                return Err(err(
                    &sub,
                    format!("member {} op {} is not Linear(bias: None)", mi, m.op_idx),
                ));
            };
            if !(matches!(k_id, "cublaslt_matmul_bf16" | "cublaslt_matmul_f16") || is_cuda_ggml_linear_kernel(k_id)) || w_slot.is_some()
                || weight.bytes == 0
                || !weight.bytes.is_multiple_of(256)
                || *in_features != sib.in_features
                || *out_features != m.out_features
                || weight != &m.weight
                || weight.encoding != sib.weight_enc
                || ins[0].0 != sib.in_val
                || outs[0].0 != m.out_val
            {
                return Err(err(
                    &sub,
                    format!(
                        "member {} op {} violates sibling Linear geometry/slab preconditions",
                        mi, m.op_idx
                    ),
                ));
            }
            if !seen_wkeys.insert(weight.scoped_cache_key()) {
                return Err(err(
                    &sub,
                    format!("duplicate weight key {:?} in sibling group", weight.key),
                ));
            }
            let (Some(in_d), Some(out_d)) =
                (graph.value_desc(ins[0].0), graph.value_desc(outs[0].0))
            else {
                return Err(err(&sub, "missing sibling Linear value descriptor".to_owned()));
            };
            if in_d.dtype != sib.dtype
                || out_d.dtype != sib.dtype
                || in_d.numel().unwrap_or(0) / sib.in_features.max(1) != 1
            {
                return Err(err(
                    &sub,
                    "sibling Linear input/output must be M == 1 matching dtype".to_owned(),
                ));
            }
            let expected_off = (running_out * eb) as u64;
            if m.byte_off != expected_off {
                return Err(err(
                    &sub,
                    format!(
                        "member {} byte_off {} != expected {expected_off}",
                        mi, m.byte_off
                    ),
                ));
            }
            running_out = running_out.saturating_add(*out_features);

            // CRITICAL `#5470` INVARIANT: verify exact Pass-D Reshape/Expand/Permute aliases and
            // reject ANY skipped consumer outside `reshape_aliases.ops` (e.g. Pass-D removed Slice)!
            let expected_aliases = reshape_aliases
                .children
                .get(&m.out_val)
                .cloned()
                .unwrap_or_default();
            if m.aliases != expected_aliases {
                return Err(err(
                    &sub,
                    format!(
                        "member {} aliases {:?} do not match Pass-D identity aliases {:?}",
                        mi, m.aliases, expected_aliases
                    ),
                ));
            }
            for &v_chk in std::iter::once(&m.out_val).chain(m.aliases.iter()) {
                if graph_outputs.contains(&v_chk) {
                    return Err(err(
                        &sub,
                        format!("sibling output/alias {v_chk} is a graph output"),
                    ));
                }
                if let Some(&lu) = last_use.get(&v_chk)
                    && lu > sib.max_last_use
                {
                    return Err(err(
                        &sub,
                        format!(
                            "sibling output/alias {v_chk} last_use {lu} exceeds max_last_use {}",
                            sib.max_last_use
                        ),
                    ));
                }
                if let Some(cs) = consumers.get(&v_chk) {
                    for &c_op in cs {
                        if reshape_aliases.ops.contains(&c_op) {
                            continue;
                        }
                        if opt.skip_ops.contains(&c_op) {
                            return Err(err(
                                &sub,
                                format!(
                                    "sibling output {v_chk} feeds base-skipped op {c_op} outside zero-copy Reshape/Expand/Permute aliases (e.g. Pass-D removed Slice)"
                                ),
                            ));
                        }
                        if df.skip_ops.contains(&c_op) {
                            if !scratch_safe_decode_skips.contains(&c_op) {
                                return Err(err(
                                    &sub,
                                    format!(
                                        "sibling output {v_chk} feeds decode-skipped op {c_op} without scratch redirect"
                                    ),
                                ));
                            }
                            continue;
                        }
                        if !in_seg(c_op)
                            || opt.fused_mod_quant.contains_key(&c_op)
                            || opt.fused_act_prologues.contains_key(&c_op)
                            || opt.fused_gn_silu.contains_key(&c_op)
                            || opt.split_linear_in.contains_key(&c_op)
                            || opt.swiglu_linear_out.contains_key(&c_op)
                        {
                            return Err(err(
                                &sub,
                                format!(
                                    "sibling output {v_chk} feeds incompatible consumer op {c_op}"
                                ),
                            ));
                        }
                        let (cn, _, _, _, _, _) = compute_at(c_op, &sub)?;
                        if !is_scratch_in_ptr_consumer(&cn.op) {
                            return Err(err(
                                &sub,
                                format!(
                                    "sibling output {v_chk} consumer op {c_op} ({:?}) does not support scratch_val_ptrs",
                                    cn.op.tag()
                                ),
                            ));
                        }
                    }
                }
            }
        }
        if running_out != sib.total_out {
            return Err(err(
                &sub,
                format!("total_out {} != sum of members {running_out}", sib.total_out),
            ));
        }
        let last_op = sib.members.last().unwrap().op_idx;
        if sib.max_last_use < last_op || sib.max_last_use >= end_op {
            return Err(err(
                &sub,
                format!(
                    "max_last_use {} out of range [{last_op}, {end_op})",
                    sib.max_last_use
                ),
            ));
        }
        let (_, _, ins0, _, _, _) = compute_at(first_op, &sub)?;
        let in_slice = opt.alias_slice.get(&sib.in_val).copied().unwrap_or(ins0[0].1);
        for mid in (first_op + 1)..last_op {
            if !member_ops_set.contains(&mid) && slice_overlaps_base_writes(in_slice, mid) {
                return Err(err(
                    &sub,
                    format!("intervening op {mid} clobbers sibling input slice"),
                ));
            }
        }
        let expected_act_aligned = ((sib.total_out * eb) as u64).next_multiple_of(256);
        let f32_tmp = if sib.is_ggml {
            ((sib.total_out * 4) as u64).next_multiple_of(256)
        } else {
            0
        };
        let min_req = expected_act_aligned.saturating_add(f32_tmp);
        if sib.act_out_aligned_bytes != expected_act_aligned
            || sib.required_fused_scratch_bytes < min_req
        {
            return Err(err(
                &sub,
                format!(
                    "invalid sibling scratch sizing (aligned={}, req={}, expected>={min_req})",
                    sib.act_out_aligned_bytes, sib.required_fused_scratch_bytes
                ),
            ));
        }
        fused_scratch_spans.push((first_op, sib.max_last_use, sub));
    }

    // 5. Verify ALL `fused_out_scratch` live spans (Pass F1 + Pass F3b) are pairwise disjoint!
    fused_scratch_spans.sort_by_key(|&(s, e, _)| (s, e));
    for pair in fused_scratch_spans.windows(2) {
        let (s0, e0, ref ctx0) = pair[0];
        let (s1, e1, ref ctx1) = pair[1];
        if e0 >= s1 {
            return Err(err(
                "fused_out_scratch",
                format!(
                    "overlapping fused_out_scratch spans: {ctx0} [{s0}..={e0}] overlaps {ctx1} [{s1}..={e1}]"
                ),
            ));
        }
    }

    // 6. Pass F2 (`fused_rmsnorm_q8_1`).
    let mut all_skips_union = opt.skip_ops.clone();
    all_skips_union.extend(df.skip_ops.iter().copied());
    for (&op_norm, rn) in &df.fused_rmsnorm_q8_1 {
        let sub = format!("fused_rmsnorm_q8_1[{op_norm}]");
        claim_anchor(op_norm, &sub)?;
        let (n_norm, _, ins_n, outs_n, _, _) = compute_at(op_norm, &sub)?;
        let OpKind::RmsNorm { weight, streams: 1, .. } = &n_norm.op else {
            return Err(err(&sub, "anchor is not RmsNorm".to_owned()));
        };
        if let Some(w) = weight
            && weight_dense_dtype(w).and_then(GgmlType::from_dtype).is_none()
        {
            return Err(err(&sub, "unsupported RmsNorm weight dtype".to_owned()));
        }
        let in_d = graph
            .value_desc(ins_n[0].0)
            .ok_or_else(|| err(&sub, "missing RmsNorm input desc".to_owned()))?;
        let dim = *in_d.shape.last().unwrap_or(&0);
        let rows = in_d.numel().unwrap_or(0) / dim.max(1);
        if !matches!(in_d.dtype, DType::Bf16 | DType::F32)
            || dim == 0
            || dim != rn.dim
            || rows == 0
            || rows != rn.rows
            || rows > GGML_MMVQ_MAX_BATCH_SIZE
        {
            return Err(err(&sub, "RmsNorm shape/dtype/batch mismatch".to_owned()));
        }
        if outs_n[0].0 != rn.norm_out_val || graph_outputs.contains(&rn.norm_out_val) {
            return Err(err(
                &sub,
                "norm_out_val mismatch or is a graph output".to_owned(),
            ));
        }
        let q8_need = ((rows * GgmlType::q8_1_row_bytes(dim)) as u64).next_multiple_of(256);
        if rn.required_quant_scratch_bytes < q8_need {
            return Err(err(
                &sub,
                format!(
                    "required_quant_scratch_bytes {} < {q8_need}",
                    rn.required_quant_scratch_bytes
                ),
            ));
        }
        let mut own_ops: BTreeSet<usize> = BTreeSet::new();
        let mut span_end = op_norm;
        if let Some(raw_cons) = consumers.get(&rn.norm_out_val) {
            for &c_op in raw_cons {
                if all_skips_union.contains(&c_op) {
                    let is_swiglu_member = ggml_swiglu_consumers_of
                        .get(&rn.norm_out_val)
                        .is_some_and(|sws| {
                            sws.iter().any(|sw_op| {
                                df.fused_ggml_swiglu
                                    .get(sw_op)
                                    .is_some_and(|sw| sw.op_gate == c_op || sw.op_up == c_op)
                            })
                        });
                    let is_sib_ggml_member = df.fused_sibling_linear.values().any(|s| {
                        s.is_ggml
                            && s.in_features == dim
                            && s.in_val == rn.norm_out_val
                            && s.members[1..].iter().any(|m| m.op_idx == c_op)
                    });
                    if is_swiglu_member || is_sib_ggml_member {
                        continue;
                    }
                    return Err(err(
                        &sub,
                        format!(
                            "fused_rmsnorm_q8_1 output feeds skipped op {c_op} outside GGML SwiGLU/sibling-Linear consumers"
                        ),
                    ));
                }
                if !in_seg(c_op) {
                    return Err(err(
                        &sub,
                        format!("consumer {c_op} outside segment"),
                    ));
                }
                if let Some(sib) = df
                    .fused_sibling_linear
                    .get(&c_op)
                    .filter(|s| s.is_ggml && s.in_features == dim)
                {
                    for m in &sib.members {
                        own_ops.insert(m.op_idx);
                        span_end = span_end.max(m.op_idx);
                    }
                    continue;
                }
                let (cn, ck, _, _, _, _) = compute_at(c_op, &sub)?;
                if is_cuda_ggml_linear_kernel(ck) && cn.inputs.first() == Some(&rn.norm_out_val)
                    && matches!(&cn.op, OpKind::Linear { in_features, .. } if *in_features == dim)
                {
                    own_ops.insert(c_op);
                    span_end = span_end.max(c_op);
                } else {
                    return Err(err(
                        &sub,
                        format!("non-GGML or mismatched consumer {c_op}"),
                    ));
                }
            }
        }
        if let Some(sw_ops) = ggml_swiglu_consumers_of.get(&rn.norm_out_val) {
            for &sw_op in sw_ops {
                own_ops.insert(sw_op);
                span_end = span_end.max(sw_op);
            }
        }
        if own_ops.is_empty() {
            return Err(err(&sub, "fused_rmsnorm_q8_1 has no GGML consumers".to_owned()));
        }
        for mid in (op_norm + 1)..=span_end {
            if all_skips_union.contains(&mid) || own_ops.contains(&mid) {
                continue;
            }
            if opt.fused_mod_quant.contains_key(&mid)
                || opt.fused_act_prologues.contains_key(&mid)
                || opt.swiglu_linear_out.contains_key(&mid)
                || df.fused_rmsnorm_q8_1.contains_key(&mid)
                || df.fused_ggml_swiglu.contains_key(&mid)
                || df.fused_sibling_linear.get(&mid).is_some_and(|s| s.is_ggml)
                || compute_at(mid, &sub).is_ok_and(|(_, ck, _, _, _, _)| {
                    matches!(ck, "gemm_int8_mma" | "gemm_fp8_tma") || is_cuda_ggml_linear_kernel(ck)
                })
            {
                return Err(err(
                    &sub,
                    format!("intervening op {mid} clobbers quant_act_scratch before last consumer {span_end}"),
                ));
            }
        }
    }

    // 7. Pass F_SSM_CONV (`fused_ssm_conv`).
    for (&op_silu, cp) in &df.fused_ssm_conv {
        let sub = format!("fused_ssm_conv[{op_silu}]");
        claim_anchor(op_silu, &sub)?;
        let (n_silu, _, _, outs_silu, _, _) = compute_at(op_silu, &sub)?;
        if !matches!(n_silu.op, OpKind::Elementwise(ElementwiseOp::Silu)) {
            return Err(err(&sub, "anchor is not Silu".to_owned()));
        }
        if reads_raw_while_writing(cp.seq_len, cp.dtype)
            && cp.depends_on_sibling_op.is_none()
            && !cp.requires_direct_inputs.contains(&cp.raw_val)
            && [Some(outs_silu[0].1), cp.hist_out_slice]
                .into_iter()
                .flatten()
                .any(|out| overwrites_unread(out, cp.raw_slice, false))
        {
            return Err(err(
                &sub,
                "it writes over the rows it still reads".to_owned(),
            ));
        }
        if cp.op_slice_next.is_some_and(|op_sl| op_sl > op_silu) {
            return Err(err(
                &sub,
                "the next history has no place yet when it is written".to_owned(),
            ));
        }
        if !(cp.op_cat < cp.op_conv && cp.op_conv < op_silu) {
            return Err(err(
                &sub,
                format!(
                    "invalid ordering op_cat={} op_conv={} op_silu={op_silu}",
                    cp.op_cat, cp.op_conv
                ),
            ));
        }
        let (n_cat, _, _, _, _, _) = compute_at(cp.op_cat, &sub)?;
        if !matches!(n_cat.op, OpKind::Concat { .. }) {
            return Err(err(&sub, "op_cat is not Concat".to_owned()));
        }
        let (n_pi, _, _, _, _, _) = compute_at(cp.op_perm_in, &sub)?;
        if !matches!(&n_pi.op, OpKind::Permute { dims } if dims.as_slice() == [0, 2, 1]) {
            return Err(err(&sub, "op_perm_in is not Permute([0, 2, 1])".to_owned()));
        }
        let (n_conv, _, _, _, _, _) = compute_at(cp.op_conv, &sub)?;
        if !matches!(
            &n_conv.op,
            OpKind::Conv2d {
                in_channels,
                out_channels,
                kernel: [1, 4],
                stride: [1, 1],
                padding: [0, 0],
                groups,
                bias: None,
                ..
            } if *in_channels == cp.channels
                && *out_channels == cp.channels
                && *groups == cp.channels
                && cp.channels >= 128
                && cp.channels.is_multiple_of(128)
        ) {
            return Err(err(
                &sub,
                "op_conv does not match depthwise K=[1,4] Conv2d preconditions".to_owned(),
            ));
        }
        if let Some(op_sl) = cp.op_slice_next {
            let (n_sl, _, _, _, _, _) = compute_at(op_sl, &sub)?;
            if !matches!(&n_sl.op, OpKind::Slice { start, len: 3, .. } if *start == cp.seq_len) {
                return Err(err(&sub, "op_slice_next is not matching tail Slice".to_owned()));
            }
        }
        let _ = check_input_in_backing(
            &cp.hist_in_slice,
            arena_backing_bytes,
            &format!("{seg_ctx}.decode_fusions.{sub}.hist_in"),
        )?;
        let _ = check_slice_in_backing(
            &cp.raw_slice,
            arena_backing_bytes,
            &format!("{seg_ctx}.decode_fusions.{sub}.raw"),
        )?;
        if let Some(ho) = cp.hist_out_slice {
            let _ = check_slice_in_backing(
                &ho,
                arena_backing_bytes,
                &format!("{seg_ctx}.decode_fusions.{sub}.hist_out"),
            )?;
        }
        if let Some((_, sn)) = cp.snap_out {
            // The concat's third input, which it writes copies of the history to.
            let _ = check_input_in_backing(
                &sn,
                arena_backing_bytes,
                &format!("{seg_ctx}.decode_fusions.{sub}.snap_out"),
            )?;
        }
        for &dv in &cp.requires_direct_inputs {
            if !graph_inputs.contains(&dv) {
                return Err(err(
                    &sub,
                    format!("requires_direct_inputs value {dv} is not a graph input"),
                ));
            }
        }
        if let Some(sop) = cp.depends_on_sibling_op
            && !df.fused_sibling_linear.contains_key(&sop)
        {
            return Err(err(
                &sub,
                format!("depends_on_sibling_op {sop} missing from fused_sibling_linear"),
            ));
        }
        let sk_set: BTreeSet<usize> = cp.skipped_ops.iter().copied().collect();
        for &req_sk in [cp.op_cat, cp.op_perm_in, cp.op_conv]
            .iter()
            .chain(cp.op_slice_next.iter())
        {
            if !sk_set.contains(&req_sk) && !opt.skip_ops.contains(&req_sk) {
                return Err(err(
                    &sub,
                    format!("required conv op {req_sk} not in skipped_ops"),
                ));
            }
        }
        for &sk in &cp.skipped_ops {
            let (ns, _, _, _, _, _) = compute_at(sk, &sub)?;
            if !matches!(
                ns.op,
                OpKind::Concat { .. }
                    | OpKind::Permute { .. }
                    | OpKind::Conv2d { .. }
                    | OpKind::Reshape { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Slice { .. }
            ) {
                return Err(err(
                    &sub,
                    format!("conv skipped op {sk} has illegal kind {:?}", ns.op.tag()),
                ));
            }
            claim_skip(sk, &sub)?;
        }
    }

    // 8. Pass F_GDN_DECAY (`fused_gdn_decay_beta`).
    for (&op_dec, dp) in &df.fused_gdn_decay_beta {
        let sub = format!("fused_gdn_decay_beta[{op_dec}]");
        claim_anchor(op_dec, &sub)?;
        let (n_dec, _, _, _, _, _) = compute_at(op_dec, &sub)?;
        let valid_anchor = if dp.a_log_from_neg_ssm_a {
            matches!(n_dec.op, OpKind::Elementwise(ElementwiseOp::Mul))
        } else {
            matches!(n_dec.op, OpKind::GdnDecayGate { .. })
        };
        if !valid_anchor {
            return Err(err(
                &sub,
                "anchor op kind does not match a_log_from_neg_ssm_a".to_owned(),
            ));
        }
        // Shorter types are read into scratch before anything is written.
        if dp.act_dtype == DType::F32 {
            let read = [(Some(dp.alpha_val), Some(dp.alpha_slice)), (dp.beta_in_val, dp.beta_in_slice)];
            for input in read.into_iter().filter_map(|(v, s)| {
                s.filter(|_| v.is_some_and(|v| !dp.requires_direct_inputs.contains(&v)))
            }) {
                if [Some(dp.gate_out_slice), dp.beta_out_slice]
                    .into_iter()
                    .flatten()
                    .any(|out| overwrites_unread(out, input, false))
                {
                    return Err(err(&sub, "a result lies over an input".to_owned()));
                }
            }
        }
        let _ = check_input_in_backing(
            &dp.alpha_slice,
            arena_backing_bytes,
            &format!("{seg_ctx}.decode_fusions.{sub}.alpha"),
        )?;
        let _ = check_slice_in_backing(
            &dp.gate_out_slice,
            arena_backing_bytes,
            &format!("{seg_ctx}.decode_fusions.{sub}.gate_out"),
        )?;
        if let Some(bs) = dp.beta_in_slice {
            let _ = check_input_in_backing(
                &bs,
                arena_backing_bytes,
                &format!("{seg_ctx}.decode_fusions.{sub}.beta_in"),
            )?;
        }
        if let Some(bs) = dp.beta_out_slice {
            let _ = check_slice_in_backing(
                &bs,
                arena_backing_bytes,
                &format!("{seg_ctx}.decode_fusions.{sub}.beta_out"),
            )?;
        }
        for &dv in &dp.requires_direct_inputs {
            if !graph_inputs.contains(&dv) {
                return Err(err(
                    &sub,
                    format!("requires_direct_inputs value {dv} is not a graph input"),
                ));
            }
        }
        for &sop in &dp.depends_on_sibling_ops {
            if !df.fused_sibling_linear.contains_key(&sop) {
                return Err(err(
                    &sub,
                    format!("depends_on_sibling_ops {sop} missing from fused_sibling_linear"),
                ));
            }
        }
        let min_attn = ((dp.rows * dp.num_v_heads * 4) as u64)
            .next_multiple_of(256)
            .saturating_mul(4);
        if dp.required_f32_attn_bytes < min_attn {
            return Err(err(
                &sub,
                format!(
                    "required_f32_attn_bytes {} < {min_attn}",
                    dp.required_f32_attn_bytes
                ),
            ));
        }
        for &sk in &dp.skipped_ops {
            let (ns, _, _, _, _, _) = compute_at(sk, &sub)?;
            if !matches!(
                ns.op,
                OpKind::Elementwise(
                    ElementwiseOp::Sigmoid | ElementwiseOp::Add | ElementwiseOp::Softplus
                ) | OpKind::WeightConst { .. }
                    | OpKind::Expand { .. }
                    | OpKind::Cast { target: DType::F32 }
            ) {
                return Err(err(
                    &sub,
                    format!("decay skipped op {sk} has illegal kind {:?}", ns.op.tag()),
                ));
            }
            claim_skip(sk, &sub)?;
        }
    }

    // 9. Pass F6a (`f32_full_attn`).
    for (&op_qkv, fa) in &df.f32_full_attn {
        let sub = format!("f32_full_attn[{op_qkv}]");
        if fa.op_qkv != op_qkv {
            return Err(err(&sub, "key != op_qkv".to_owned()));
        }
        let Some(sib) = df.fused_sibling_linear.get(&op_qkv) else {
            return Err(err(
                &sub,
                "op_qkv missing from fused_sibling_linear".to_owned(),
            ));
        };
        if !sib.is_ggml || sib.members.len() != 3 || !sib.keep_f32 {
            return Err(err(
                &sub,
                "op_qkv sibling linear must be 3-way GGML with keep_f32".to_owned(),
            ));
        }
        let (n_qn, _, _, _, _, _) = compute_at(fa.op_qn, &sub)?;
        let (n_kn, _, _, _, _, _) = compute_at(fa.op_kn, &sub)?;
        let (n_qr, _, _, _, _, _) = compute_at(fa.op_qr, &sub)?;
        let (n_kr, _, _, _, _, _) = compute_at(fa.op_kr, &sub)?;
        let (n_attn, _, _, _, _, _) = compute_at(fa.op_attn, &sub)?;
        let (n_o, k_o, _, _, _, _) = compute_at(fa.op_o, &sub)?;
        if !matches!(n_qn.op, OpKind::RmsNorm { streams: 1, .. })
            || !matches!(n_kn.op, OpKind::RmsNorm { streams: 1, .. })
            || !matches!(n_qr.op, OpKind::RopePos { .. })
            || !matches!(n_kr.op, OpKind::RopePos { .. })
            || !matches!(
                n_attn.op,
                OpKind::KvAttention {
                    sliding_window: None,
                    has_prefix: true,
                    has_new_kv: true,
                    has_kv_len: true,
                    scatter_into_prefix: true,
                    ..
                }
            )
            || !is_cuda_ggml_linear_kernel(k_o)
            || !matches!(n_o.op, OpKind::Linear { bias: None, .. })
        {
            return Err(err(&sub, "F32 full-attn chain op kind mismatch".to_owned()));
        }
        if !(op_qkv < fa.op_qn
            && fa.op_qn < fa.op_qr
            && fa.op_qr < fa.op_attn
            && op_qkv < fa.op_kn
            && fa.op_kn < fa.op_kr
            && fa.op_kr < fa.op_attn
            && fa.op_attn < fa.op_o)
        {
            return Err(err(&sub, "F32 full-attn op ordering violated".to_owned()));
        }
        if let Some(g) = &fa.gated {
            let (n_sq, _, _, _, _, _) = compute_at(g.op_sq, &sub)?;
            let (n_sg, _, _, _, _, _) = compute_at(g.op_sg, &sub)?;
            let (n_sig, _, _, _, _, _) = compute_at(g.op_sig, &sub)?;
            let (n_mul, _, _, _, _, _) = compute_at(g.op_mul, &sub)?;
            if !matches!(n_sq.op, OpKind::Slice { axis: 3, start: 0, len: 1 })
                || !matches!(n_sg.op, OpKind::Slice { axis: 3, start: 1, len: 1 })
                || !matches!(n_sig.op, OpKind::Elementwise(ElementwiseOp::Sigmoid))
                || !matches!(n_mul.op, OpKind::Elementwise(ElementwiseOp::Mul))
                || !(op_qkv < g.op_sq
                    && g.op_sq < fa.op_qn
                    && op_qkv < g.op_sg
                    && g.op_sg < fa.op_attn
                    && g.op_sig < g.op_mul
                    && fa.op_attn < g.op_mul
                    && g.op_mul < fa.op_o)
            {
                return Err(err(&sub, "gated F32 full-attn chain mismatch".to_owned()));
            }
            claim_anchor(g.op_mul, &sub)?;
            claim_skip(g.op_sig, &sub)?;
            let _ = check_input_in_backing(
                &g.gate_plan.y_slice,
                arena_backing_bytes,
                &format!("{seg_ctx}.decode_fusions.{sub}.gate_y"),
            )?;
            let _ = check_input_in_backing(
                &g.gate_plan.gate_slice,
                arena_backing_bytes,
                &format!("{seg_ctx}.decode_fusions.{sub}.gate_in"),
            )?;
        }
        for &(v, sl) in &fa.f32_val_slots {
            match sl {
                F32DecodeSlot::Res => {
                    return Err(err(
                        &sub,
                        format!("F32 full-attn must not write Res slot for {v}"),
                    ));
                }
                F32DecodeSlot::Lin(off) if off >= fa.required_f32_lin_bytes => {
                    return Err(err(
                        &sub,
                        format!("Lin slot offset {off} exceeds required_f32_lin_bytes"),
                    ));
                }
                F32DecodeSlot::Attn(off) if off >= fa.required_f32_attn_bytes => {
                    return Err(err(
                        &sub,
                        format!("Attn slot offset {off} exceeds required_f32_attn_bytes"),
                    ));
                }
                _ => {}
            }
            all_f32_slots.insert(v, sl);
        }
        f32_lin_spans.push((fa.lin_span.0, fa.lin_span.1, sub));
    }

    // 10. Pass F_GDN_F32 (`f32_gdn_layers`).
    for (&op_gdn, gdn) in &df.f32_gdn_layers {
        let sub = format!("f32_gdn_layers[{op_gdn}]");
        if gdn.op_gdn != op_gdn {
            return Err(err(&sub, "key != op_gdn".to_owned()));
        }
        let rows = gdn.rows;
        if !(1..=GGML_MMVQ_MAX_BATCH_SIZE).contains(&rows) || gdn.projections.is_empty() {
            return Err(err(
                &sub,
                "F_GDN_F32 takes 1 to 8 tokens and their projections".to_owned(),
            ));
        }
        let slot_of = |v: ValId| {
            gdn.f32_val_slots
                .iter()
                .find(|&&(w, _)| w == v)
                .map(|&(_, slot)| slot)
        };
        for &op in &gdn.projections {
            if let Some(sib) = df.fused_sibling_linear.get(&op) {
                if !sib.keep_f32 || !matches!(sib.members.len(), 2 | 4) {
                    return Err(err(
                        &sub,
                        "a sibling slab kept in F32 must have 2 or 4 members and keep_f32"
                            .to_owned(),
                    ));
                }
                for m in &sib.members {
                    if slot_of(m.out_val).is_none() {
                        return Err(err(
                            &sub,
                            format!(
                                "sibling output {} is kept in F32 but has no slot",
                                m.out_val
                            ),
                        ));
                    }
                }
                continue;
            }
            if df.skip_ops.contains(&op) {
                return Err(err(&sub, format!("projection {op} runs in another launch")));
            }
            let (n_lin, _, _, outs_lin, _, _) = compute_at(op, &sub)?;
            if !matches!(&n_lin.op, OpKind::Linear { weight, bias: None, .. } if weight.encoding.is_ggml())
                || !matches!(slot_of(outs_lin[0].0), Some(F32DecodeSlot::Lin(_)))
            {
                return Err(err(
                    &sub,
                    format!(
                        "projection {op} must be a sibling slab or a GGML Linear with a Lin slot"
                    ),
                ));
            }
        }
        let Some(cp) = df.fused_ssm_conv.get(&gdn.op_conv_silu) else {
            return Err(err(
                &sub,
                "op_conv_silu missing from fused_ssm_conv".to_owned(),
            ));
        };
        if cp.seq_len != rows {
            return Err(err(
                &sub,
                format!("the convolution takes {} tokens, not {rows}", cp.seq_len),
            ));
        }
        let Some(dp) = df.fused_gdn_decay_beta.get(&gdn.op_decay) else {
            return Err(err(
                &sub,
                "op_decay missing from fused_gdn_decay_beta".to_owned(),
            ));
        };
        if dp.rows != rows {
            return Err(err(
                &sub,
                format!("the decay takes {} tokens, not {rows}", dp.rows),
            ));
        }
        if slot_of(dp.alpha_val).is_none() && gdn.op_decay >= gdn.op_conv_silu {
            return Err(err(
                &sub,
                "the decay casts alpha where the convolution has already written".to_owned(),
            ));
        }
        let (n_gdn, _, ins_gdn, _, _, _) = compute_at(op_gdn, &sub)?;
        let (n_ymul, _, _, _, _, _) = compute_at(gdn.op_ymul, &sub)?;
        let (n_so, _, _, _, _, _) = compute_at(gdn.op_ssm_out, &sub)?;
        if !matches!(
            n_gdn.op,
            OpKind::DeltaNet {
                has_state_in: true,
                ..
            }
        ) || !matches!(n_ymul.op, OpKind::Elementwise(ElementwiseOp::Mul))
            || !matches!(n_so.op, OpKind::Linear { bias: None, .. })
        {
            return Err(err(&sub, "GDN F32 anchor op kind mismatch".to_owned()));
        }
        if !(gdn.projections.iter().all(|&op| op < gdn.op_conv_silu)
            && gdn.op_conv_silu < gdn.op_l2_anchor
            && gdn.op_l2_anchor < op_gdn
            && op_gdn < gdn.op_ymul
            && gdn.op_ymul < gdn.op_ssm_out)
        {
            return Err(err(&sub, "GDN F32 op ordering violated".to_owned()));
        }
        claim_anchor(gdn.op_l2_anchor, &sub)?;
        claim_anchor(gdn.op_ymul, &sub)?;
        let hist_need = gdn
            .hist_tmp_attn_off
            .saturating_add((3 * cp.channels * 4) as u64);
        if hist_need > gdn.required_f32_attn_bytes {
            return Err(err(
                &sub,
                format!(
                    "hist_tmp_attn_off + hist ({hist_need}) exceeds required_f32_attn_bytes ({})",
                    gdn.required_f32_attn_bytes
                ),
            ));
        }
        if rows > 1 {
            let row = (cp.channels * 4) as u64;
            let all = row * rows as u64;
            let apart = matches!(
                slot_of(gdn.qk_l2.unit_val),
                Some(F32DecodeSlot::Attn(at)) if at >= all && at + all <= gdn.required_f32_attn_bytes
            );
            let strided = ins_gdn[..3]
                .iter()
                .all(|&(v, _)| gdn.f32_strides.contains(&(v, cp.channels)));
            if !apart || !strided {
                return Err(err(
                    &sub,
                    "several tokens' q, k and v lie a convolution row apart, normalized ones on their own".to_owned(),
                ));
            }
        }
        let launches = [
            gdn.op_conv_silu,
            gdn.op_decay,
            gdn.op_l2_anchor,
            op_gdn,
            gdn.op_ymul,
            gdn.op_ssm_out,
        ];
        for &(v, _) in &gdn.f32_val_slots {
            for &reader in consumers.get(&v).into_iter().flatten() {
                if launches.contains(&reader)
                    || opt.skip_ops.contains(&reader)
                    || df.skip_ops.contains(&reader)
                {
                    continue;
                }
                let (n_reader, _, _, outs_reader, _, _) = compute_at(reader, &sub)?;
                if !matches!(n_reader.op, OpKind::Slice { .. } | OpKind::Expand { .. })
                    || slot_of(outs_reader[0].0).is_none()
                {
                    return Err(err(
                        &sub,
                        format!("op {reader} reads {v} from the arena, but it is only in F32"),
                    ));
                }
            }
        }
        for &sk in &gdn.skipped_ops {
            let (ns, _, _, _, _, _) = compute_at(sk, &sub)?;
            if !matches!(
                ns.op,
                OpKind::Slice { .. }
                    | OpKind::RmsNorm { streams: 1, .. }
                    | OpKind::Elementwise(
                        ElementwiseOp::Scale(_)
                            | ElementwiseOp::Silu
                            | ElementwiseOp::Sigmoid
                            | ElementwiseOp::Mul
                    )
                    | OpKind::WeightConst { .. }
                    | OpKind::Expand { .. }
                    | OpKind::Reshape { .. }
                    | OpKind::Cast { target: DType::F32 }
            ) {
                return Err(err(
                    &sub,
                    format!("GDN skipped op {sk} has illegal kind {:?}", ns.op.tag()),
                ));
            }
            claim_skip(sk, &sub)?;
        }
        for &(v, sl) in &gdn.f32_val_slots {
            match sl {
                F32DecodeSlot::Res => {
                    return Err(err(
                        &sub,
                        format!("GDN F32 must not write Res slot for {v}"),
                    ));
                }
                F32DecodeSlot::Lin(off) | F32DecodeSlot::Attn(off) => {
                    let room = match sl {
                        F32DecodeSlot::Attn(_) => gdn.required_f32_attn_bytes,
                        _ => gdn.required_f32_lin_bytes,
                    };
                    let elems = graph
                        .value_desc(v)
                        .and_then(|d| d.numel().ok())
                        .unwrap_or(0);
                    let stride = gdn.f32_strides.iter().find(|&&(w, _)| w == v);
                    let elems = stride.map_or(elems, |&(_, s)| (rows - 1) * s + elems / rows);
                    if off + (elems * 4) as u64 > room {
                        return Err(err(
                            &sub,
                            format!("{v} at {sl:?} reaches past the {room} bytes required"),
                        ));
                    }
                }
            }
            all_f32_slots.insert(v, sl);
        }
        f32_lin_spans.push((gdn.lin_span.0, gdn.lin_span.1, sub));
    }

    // 11. Pass F_SIGMOID_GATE (`fused_sigmoid_gate`).
    for (&op_mul, sg) in &df.fused_sigmoid_gate {
        let sub = format!("fused_sigmoid_gate[{op_mul}]");
        claim_anchor(op_mul, &sub)?;
        let (n_mul, _, _, outs_mul, _, _) = compute_at(op_mul, &sub)?;
        if !matches!(n_mul.op, OpKind::Elementwise(ElementwiseOp::Mul)) {
            return Err(err(&sub, "anchor is not Mul".to_owned()));
        }
        if sg.op_sig >= op_mul {
            return Err(err(&sub, "op_sig must precede op_mul".to_owned()));
        }
        let (n_sig, _, _, _, _, _) = compute_at(sg.op_sig, &sub)?;
        if !matches!(n_sig.op, OpKind::Elementwise(ElementwiseOp::Sigmoid)) {
            return Err(err(&sub, "op_sig is not Sigmoid".to_owned()));
        }
        claim_skip(sg.op_sig, &sub)?;
        let _ = check_input_in_backing(
            &sg.y_slice,
            arena_backing_bytes,
            &format!("{seg_ctx}.decode_fusions.{sub}.y"),
        )?;
        let _ = check_input_in_backing(
            &sg.gate_slice,
            arena_backing_bytes,
            &format!("{seg_ctx}.decode_fusions.{sub}.gate"),
        )?;
        let out_sl = opt
            .alias_slice
            .get(&outs_mul[0].0)
            .copied()
            .unwrap_or(outs_mul[0].1);
        let partial_overlap = (out_sl.offset != sg.gate_slice.offset
            && ranges_overlap(
                out_sl.offset,
                out_sl.len,
                sg.gate_slice.offset,
                sg.gate_slice.len,
            ))
            || (out_sl.offset != sg.y_slice.offset
                && ranges_overlap(out_sl.offset, out_sl.len, sg.y_slice.offset, sg.y_slice.len));
        if partial_overlap {
            return Err(err(
                &sub,
                "output slice partially overlaps y_slice or gate_slice".to_owned(),
            ));
        }
        for mid in (sg.op_sig + 1)..op_mul {
            if opt.skip_ops.contains(&mid) {
                continue;
            }
            if df.fused_sibling_linear.contains_key(&mid)
                || df.fused_ggml_swiglu.contains_key(&mid)
                || slice_overlaps_base_writes(sg.gate_slice, mid)
            {
                return Err(err(
                    &sub,
                    format!("intervening op {mid} clobbers sigmoid gate_slice"),
                ));
            }
        }
    }

    // 12. Pairwise disjointness of `f32_decode_scratch.lin` spans from F6a and F_GDN_F32.
    f32_lin_spans.sort_by_key(|&(s, e, _)| (s, e));
    for pair in f32_lin_spans.windows(2) {
        let (s0, e0, ref ctx0) = pair[0];
        let (s1, e1, ref ctx1) = pair[1];
        if e0 > s1 {
            return Err(err(
                "f32_lin_scratch",
                format!(
                    "overlapping f32_decode_scratch.lin spans: {ctx0} [{s0}..{e0}) overlaps {ctx1} [{s1}..{e1})"
                ),
            ));
        }
    }

    // 13. Pass F6b (`f32_residual_chain`).
    if let Some(chain) = &df.f32_residual_chain {
        let sub = "f32_residual_chain";
        let (n_emb, _, _, _, _, _) = compute_at(chain.op_emb, sub)?;
        if !matches!(n_emb.op, OpKind::Embedding { .. }) {
            return Err(err(sub, "op_emb is not Embedding".to_owned()));
        }
        let (n_fn, _, _, outs_fn, _, _) = compute_at(chain.op_first_norm, sub)?;
        if !matches!(n_fn.op, OpKind::RmsNorm { streams: 1, .. })
            || outs_fn[0].0 != chain.first_norm_out_val
            || chain.steps.is_empty()
        {
            return Err(err(
                sub,
                "invalid op_first_norm or empty residual chain".to_owned(),
            ));
        }
        let q8_need = (GgmlType::q8_1_row_bytes(chain.hidden_dim) as u64).next_multiple_of(256);
        if chain.required_quant_scratch_bytes < q8_need
            || chain.required_f32_bytes < (chain.hidden_dim * 4) as u64
        {
            return Err(err(sub, "insufficient F6b scratch sizing".to_owned()));
        }
        let last_idx = chain.steps.len() - 1;
        for (si, st) in chain.steps.iter().enumerate() {
            let step_sub = format!("f32_residual_chain.step[{si}]");
            claim_anchor(st.op_add, &step_sub)?;
            claim_skip(st.op_norm, &step_sub)?;
            if !(st.op_sub < st.op_add && st.op_add < st.op_norm) {
                return Err(err(&step_sub, "step ordering violated".to_owned()));
            }
            let (n_sub, k_sub, _, _, _, _) = compute_at(st.op_sub, &step_sub)?;
            let (n_add, _, _, _, _, _) = compute_at(st.op_add, &step_sub)?;
            let (n_norm, _, _, _, _, _) = compute_at(st.op_norm, &step_sub)?;
            if !is_cuda_ggml_linear_kernel(k_sub) || !matches!(
                &n_sub.op,
                OpKind::Linear { out_features, bias: None, .. } if *out_features == chain.hidden_dim
            ) || !matches!(n_add.op, OpKind::Elementwise(ElementwiseOp::Add))
                || !matches!(n_norm.op, OpKind::RmsNorm { streams: 1, .. })
            {
                return Err(err(&step_sub, "step op kinds/dims mismatch".to_owned()));
            }
            if st.plan.write_norm_to_attn != (si == last_idx) {
                return Err(err(
                    &step_sub,
                    "write_norm_to_attn must be true iff final residual step".to_owned(),
                ));
            }
            if df.fused_rmsnorm_q8_1.contains_key(&st.op_norm) {
                return Err(err(
                    &step_sub,
                    "step op_norm must not remain in fused_rmsnorm_q8_1".to_owned(),
                ));
            }
            // Verify step's sublayer `Lin` interval does not overlap any F6a / F_GDN_F32 `Lin` span!
            for &(s, e, ref owner) in &f32_lin_spans {
                if !(st.op_add <= s || st.op_sub >= e) {
                    return Err(err(
                        &step_sub,
                        format!(
                            "residual sublayer [{}, {}) collides with {owner} Lin span [{s}, {e})",
                            st.op_sub, st.op_add
                        ),
                    ));
                }
            }
            for &(v, sl) in &st.f32_val_slots {
                all_f32_slots.insert(v, sl);
            }
        }
    }

    // 14. Pass F5 (`fused_add_rmsnorm_bf16`).
    for (&op_add, ar) in &df.fused_add_rmsnorm_bf16 {
        let sub = format!("fused_add_rmsnorm_bf16[{op_add}]");
        claim_anchor(op_add, &sub)?;
        let (n_add, _, ins_add, outs_add, _, _) = compute_at(op_add, &sub)?;
        if !matches!(n_add.op, OpKind::Elementwise(ElementwiseOp::Add)) || ins_add.len() < 2 {
            return Err(err(&sub, "anchor is not 2-input Add".to_owned()));
        }
        let add_d = graph
            .value_desc(outs_add[0].0)
            .ok_or_else(|| err(&sub, "missing Add output desc".to_owned()))?;
        if add_d.dtype != DType::Bf16 {
            return Err(err(&sub, "Add output must be BF16".to_owned()));
        }
        if ar.op_norm <= op_add {
            return Err(err(&sub, "op_norm must follow op_add".to_owned()));
        }
        for mid in (op_add + 1)..ar.op_norm {
            if opt.skip_ops.contains(&mid) {
                continue;
            }
            let (nm, _, _, _, _, _) = compute_at(mid, &sub)?;
            if !matches!(nm.op, OpKind::BlockEnter(_) | OpKind::BlockExit(_)) {
                return Err(err(
                    &sub,
                    format!("illegal op {mid} ({:?}) between Add and RmsNorm", nm.op.tag()),
                ));
            }
        }
        let (n_norm, _, _, _, _, _) = compute_at(ar.op_norm, &sub)?;
        if !matches!(n_norm.op, OpKind::RmsNorm { streams: 1, .. }) {
            return Err(err(&sub, "op_norm is not RmsNorm with one weight for all rows".to_owned()));
        }
        claim_skip(ar.op_norm, &sub)?;
        let _ = check_slice_in_backing(
            &ar.norm_out_slice,
            arena_backing_bytes,
            &format!("{seg_ctx}.decode_fusions.{sub}.norm_out"),
        )?;
        let res_sl = opt
            .alias_slice
            .get(&ins_add[0].0)
            .copied()
            .unwrap_or(ins_add[0].1);
        let x_sl = opt
            .alias_slice
            .get(&ins_add[1].0)
            .copied()
            .unwrap_or(ins_add[1].1);
        let u_sl = outs_add[0].1;
        let dim = *add_d.shape.last().unwrap_or(&1);
        let rows = add_d.numel().unwrap_or(0) / dim.max(1);
        let norm_races_inputs = rows > 1
            && ((ranges_overlap(
                ar.norm_out_slice.offset,
                ar.norm_out_slice.len,
                res_sl.offset,
                res_sl.len,
            ) && ar.norm_out_slice.offset != res_sl.offset)
                || (ranges_overlap(
                    ar.norm_out_slice.offset,
                    ar.norm_out_slice.len,
                    x_sl.offset,
                    x_sl.len,
                ) && ar.norm_out_slice.offset != x_sl.offset));
        if ranges_overlap(ar.norm_out_slice.offset, ar.norm_out_slice.len, u_sl.offset, u_sl.len)
            || ranges_overlap(u_sl.offset, u_sl.len, res_sl.offset, res_sl.len)
            || ranges_overlap(u_sl.offset, u_sl.len, x_sl.offset, x_sl.len)
            || norm_races_inputs
        {
            return Err(err(
                &sub,
                "Add+RmsNorm output/residual slice overlap hazard".to_owned(),
            ));
        }
    }

    // 15. Pass F7 (`parallel_qk_attn`).
    for (&op_attn, pqk) in &df.parallel_qk_attn {
        let sub = format!("parallel_qk_attn[{op_attn}]");
        claim_anchor(op_attn, &sub)?;
        if plan.residency_mode != ResidencyMode::FullResident {
            return Err(err(
                &sub,
                "parallel_qk_attn requires ResidencyMode::FullResident".to_owned(),
            ));
        }
        let has_copy_op = (start_op..end_op).any(|i| {
            matches!(
                plan.schedule.get(i),
                Some(
                    ScheduleOp::WeightH2D { .. }
                        | ScheduleOp::SignalCopyReady { .. }
                        | ScheduleOp::WaitCopyReady { .. }
                        | ScheduleOp::SignalCopyFree { .. }
                        | ScheduleOp::WaitCopyFree { .. }
                )
            )
        });
        if has_copy_op {
            return Err(err(
                &sub,
                "parallel_qk_attn forbidden when segment contains copy-stream ops".to_owned(),
            ));
        }
        let (n_attn, _, ins_attn, _, _, _) = compute_at(op_attn, &sub)?;
        if !matches!(
            n_attn.op,
            OpKind::KvAttention {
                sliding_window: None,
                has_prefix: true,
                has_new_kv: true,
                has_kv_len: true,
                scatter_into_prefix: true,
                select_block_size: 0,
                ..
            }
        ) {
            return Err(err(
                &sub,
                "anchor is not scatter-into-prefix KvAttention".to_owned(),
            ));
        }
        let (n_qn, _, ins_qn, outs_qn, _, _) = compute_at(pqk.op_qn, &sub)?;
        let (n_kn, _, ins_kn, outs_kn, _, _) = compute_at(pqk.op_kn, &sub)?;
        let (n_qr, _, _, outs_qr, _, _) = compute_at(pqk.op_qr, &sub)?;
        let (n_kr, _, _, outs_kr, _, _) = compute_at(pqk.op_kr, &sub)?;
        if !matches!(n_qn.op, OpKind::RmsNorm { streams: 1, .. })
            || !matches!(n_kn.op, OpKind::RmsNorm { streams: 1, .. })
            || !matches!(n_qr.op, OpKind::RopePos { .. })
            || !matches!(n_kr.op, OpKind::RopePos { .. })
            || !(pqk.op_qn < pqk.op_qr && pqk.op_qr < op_attn)
            || !(pqk.op_kn < pqk.op_kr && pqk.op_kr < op_attn)
        {
            return Err(err(
                &sub,
                "parallel QK op kinds or ordering violated".to_owned(),
            ));
        }
        claim_skip(pqk.op_qn, &sub)?;
        claim_skip(pqk.op_kn, &sub)?;
        claim_skip(pqk.op_qr, &sub)?;
        claim_skip(pqk.op_kr, &sub)?;
        for &dv in &pqk.requires_direct_inputs_for_disjoint {
            if !graph_inputs.contains(&dv) {
                return Err(err(
                    &sub,
                    format!("requires_direct_inputs_for_disjoint {dv} is not a graph input"),
                ));
            }
        }
        if let Some(f6a_op) = pqk.requires_f32_full_attn_op
            && !df.f32_full_attn.contains_key(&f6a_op)
        {
            return Err(err(
                &sub,
                format!("requires_f32_full_attn_op {f6a_op} missing from f32_full_attn"),
            ));
        }
        if let Some(sib_op) = pqk.requires_non_f32_sibling_op
            && !df
                .fused_sibling_linear
                .get(&sib_op)
                .is_some_and(|s| !s.keep_f32)
        {
            return Err(err(
                &sub,
                format!("requires_non_f32_sibling_op {sib_op} invalid"),
            ));
        }
        if pqk.inplace_qk_in_scratch {
            let Some(sib_op) = pqk.inplace_sibling_op else {
                return Err(err(
                    &sub,
                    "inplace_qk_in_scratch requires inplace_sibling_op".to_owned(),
                ));
            };
            if !df
                .fused_sibling_linear
                .get(&sib_op)
                .is_some_and(|s| !s.keep_f32)
            {
                return Err(err(
                    &sub,
                    format!("inplace_sibling_op {sib_op} is not a non-F32 sibling linear"),
                ));
            }
        }
        // Verify Q-branch vs K+V-branch memory disjointness.
        let (qn_out, kn_out) = (outs_qn[0].0, outs_kn[0].0);
        let (qr_out, kr_out, v_val) = (outs_qr[0].0, outs_kr[0].0, ins_attn[2].0);
        if pqk.requires_f32_full_attn_op.is_some()
            && all_f32_slots.contains_key(&qn_out)
            && all_f32_slots.contains_key(&kn_out)
        {
            if all_f32_slots.get(&qn_out) == all_f32_slots.get(&kn_out)
                || all_f32_slots.get(&qn_out) == all_f32_slots.get(&v_val)
            {
                return Err(err(
                    &sub,
                    "parallel QK F32 slots collide between Q and K/V branches".to_owned(),
                ));
            }
        } else {
            let arena_sl = |v: ValId, s: ArenaSlice| -> ArenaSlice {
                opt.alias_slice.get(&v).copied().unwrap_or(s)
            };
            let q_writes = [arena_sl(qn_out, outs_qn[0].1), arena_sl(qr_out, outs_qr[0].1)];
            let k_writes = [arena_sl(kn_out, outs_kn[0].1), arena_sl(kr_out, outs_kr[0].1)];
            for &qw in &q_writes {
                for &kw in &k_writes {
                    if ranges_overlap(qw.offset, qw.len, kw.offset, kw.len) {
                        return Err(err(
                            &sub,
                            "parallel QK write slices overlap between compute_stream and copy_stream".to_owned(),
                        ));
                    }
                }
            }
            let is_excluded_read = |v: ValId| -> bool {
                pqk.requires_direct_inputs_for_disjoint.contains(&v)
                    || pqk.requires_non_f32_sibling_op.is_some_and(|sop| {
                        df.fused_sibling_linear.get(&sop).is_some_and(|s| {
                            s.members
                                .iter()
                                .any(|m| m.out_val == v || m.aliases.contains(&v))
                        })
                    })
            };
            let q_reads = [(ins_qn[0].0, arena_sl(ins_qn[0].0, ins_qn[0].1))];
            let k_reads = [
                (ins_kn[0].0, arena_sl(ins_kn[0].0, ins_kn[0].1)),
                (v_val, arena_sl(v_val, ins_attn[2].1)),
            ];
            for &qw in &q_writes {
                for &(rv, rsl) in &k_reads {
                    if !is_excluded_read(rv)
                        && ranges_overlap(qw.offset, qw.len, rsl.offset, rsl.len)
                    {
                        return Err(err(
                            &sub,
                            format!("Q branch write overlaps K/V read slice {rv}"),
                        ));
                    }
                }
            }
            for &kw in &k_writes {
                for &(rv, rsl) in &q_reads {
                    if !is_excluded_read(rv)
                        && ranges_overlap(kw.offset, kw.len, rsl.offset, rsl.len)
                    {
                        return Err(err(
                            &sub,
                            format!("K branch write overlaps Q read slice {rv}"),
                        ));
                    }
                }
            }
        }
    }

    // 16. Exact skip accounting: ZERO orphan or unowned ops in `decode_fusions.skip_ops`!
    if owned_skips != df.skip_ops {
        let orphans: Vec<usize> = df.skip_ops.difference(&owned_skips).copied().collect();
        return Err(err(
            "skip_ops",
            format!("unowned orphan op(s) in decode_fusions.skip_ops: {orphans:?}"),
        ));
    }

    Ok(())
}

#[cfg(test)]
mod mf3_mf5_mf6c_tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::exec::executor::{CpuRefBackend, ExecError, execute_plan};
    use crate::exec::graph::{
        AttentionMask, AttentionParams, DType, GraphBuilder, PrecisionReq, StateKind, StateUse,
    };
    use crate::exec::kernels::{PlanError, select_kernels_for_graph};
    use crate::exec::planner::{
        HardwareBudget, PlanSearchPolicy, allocate_arena, compile_plan_ladder,
        plan_residency_ladder_with_policy,
    };

    fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    /// `#5259` MF3 exact counterexample:
    /// `weight_h2d(A -> SlotId(0))`, `weight_h2d(B -> SlotId(1))`, `linear(A)`, `linear(B)` with
    /// both A and B in component `"transformer"`.
    #[test]
    fn mf3_explicit_staging_binds_by_slot_and_key_no_double_pin_no_silent_fallback() {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![1, 4], DType::F32));
        let w_a = WeightRef::new("transformer", "a.weight", 4 * 4 * 4, WeightEncoding::F32);
        let w_b = WeightRef::new("transformer", "b.weight", 4 * 4 * 4, WeightEncoding::F32);

        gb.weight_h2d("h2d_a", w_a.clone(), SlotId(0));
        gb.weight_h2d("h2d_b", w_b.clone(), SlotId(1));
        let h = gb.linear("lin_a", x, 4, 4, w_a, None, PrecisionReq::strict_f32());
        let y = gb.linear("lin_b", h, 4, 4, w_b, None, PrecisionReq::strict_f32());
        gb.mark_output(y);
        let graph = gb.finish().expect("valid MF3 graph");

        // Explicitly staged weights MUST NOT be double-counted as pinned non-block weights.
        assert!(
            graph.pinned_weights.is_empty(),
            "staged weights must not be duplicated in pinned_weights: {:?}",
            graph.pinned_weights
        );
        assert_eq!(graph.pinned_weight_bytes, 0);

        let budget = HardwareBudget {
            usable_vram_bytes: 64 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let ladder = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).expect("plan MF3");
        let plan = ladder.primary().expect("primary tier");

        // Both explicit staging slots MUST have VMM reservations, and no PinnedNonBlockWeights.
        assert!(
            plan.vmm_reservations
                .iter()
                .any(|r| r.role == VmmHandleRole::RingSlot(SlotId(0)))
        );
        assert!(
            plan.vmm_reservations
                .iter()
                .any(|r| r.role == VmmHandleRole::RingSlot(SlotId(1)))
        );
        assert!(
            !plan
                .vmm_reservations
                .iter()
                .any(|r| r.role == VmmHandleRole::PinnedNonBlockWeights)
        );

        // Verify `lin_a` binds to SlotId(0) and `lin_b` binds to SlotId(1) (never aliased to SlotId(0)).
        let lin_a_id = graph.nodes.iter().find(|n| n.name == "lin_a").unwrap().id;
        let lin_b_id = graph.nodes.iter().find(|n| n.name == "lin_b").unwrap().id;
        let bound_slot = |nid: NodeId| {
            plan.schedule
                .iter()
                .find_map(|op| match op {
                    ScheduleOp::ComputeNode {
                        node_id,
                        weight_slot,
                        ..
                    } if *node_id == nid => *weight_slot,
                    _ => None,
                })
                .expect("compute node has weight_slot")
        };
        assert_eq!(bound_slot(lin_a_id), SlotRef { slot: SlotId(0), generation: 1 });
        assert_eq!(bound_slot(lin_b_id), SlotRef { slot: SlotId(1), generation: 1 });

        verify_schedule(&graph, plan).expect("valid schedule passes checker");

        // Execute and verify exact math: A = 2*I, B = 3*I -> y = 6*x.
        let mut a_mat = [0.0f32; 16];
        let mut b_mat = [0.0f32; 16];
        for i in 0..4 {
            a_mat[i * 4 + i] = 2.0;
            b_mat[i * 4 + i] = 3.0;
        }
        let mut be = CpuRefBackend::new();
        be.insert_weight_f32("transformer", "a.weight", &a_mat);
        be.insert_weight_f32("transformer", "b.weight", &b_mat);
        let inputs = BTreeMap::from([(x, f32_to_bytes(&[1.0, -2.0, 3.0, 4.0]))]);
        let out = execute_plan(&graph, plan, &mut be, &inputs).expect("MF3 executes cleanly");
        assert_eq!(bytes_to_f32(&out.outputs[&y]), vec![6.0, -12.0, 18.0, 24.0]);

        // Negative control 1: mis-binding `lin_b` to SlotId(0) (which holds A, not B) MUST be
        // rejected by verify_schedule even if SlotId(0) is kept alive until after `lin_b`.
        let mut bad_plan = plan.clone();
        let free_slot0 = bad_plan
            .schedule
            .iter()
            .position(|op| {
                matches!(
                    op,
                    ScheduleOp::SignalCopyFree { slot, .. } if slot.slot == SlotId(0)
                )
            })
            .expect("slot 0 free");
        let free_op = bad_plan.schedule.remove(free_slot0);
        let term_pos = bad_plan
            .schedule
            .iter()
            .position(|op| matches!(op, ScheduleOp::TerminalJoin { .. }))
            .expect("terminal join");
        bad_plan.schedule.insert(term_pos, free_op);
        for op in &mut bad_plan.schedule {
            if let ScheduleOp::ComputeNode {
                node_id,
                weight_slot,
                ..
            } = op
                && *node_id == lin_b_id
            {
                *weight_slot = Some(SlotRef {
                    slot: SlotId(0),
                    generation: 1,
                });
            }
        }
        let err = verify_schedule(&graph, &bad_plan)
            .expect_err("binding lin_b to SlotId(0) holding A must be refused");
        assert!(
            matches!(err, CheckError::WeightBindingMismatch { .. }),
            "expected WeightBindingMismatch, got {err:?}"
        );

        // Negative control 2: missing staged weight MUST fail in prepare() before Ready.
        let mut be_missing = CpuRefBackend::new();
        be_missing.insert_weight_f32("transformer", "a.weight", &a_mat);
        let err_missing = execute_plan(&graph, plan, &mut be_missing, &inputs)
            .expect_err("missing staged weight must fail before Ready");
        assert_eq!(
            err_missing,
            ExecError::MissingWeight {
                slot: "transformer".to_owned(),
                key: "b.weight".to_owned(),
            }
        );
    }

    /// `#5259` MF5 checker invariant: `state_in` version must match the latest `state_out`
    /// version, and `state_out` must strictly advance by +1 over a declared `StateId`.
    #[test]
    fn mf5_checker_verifies_state_versions_and_rejects_stale_future_or_undeclared_states() {
        let mut gb = GraphBuilder::new();
        let desc = TensorDesc::contiguous(vec![1, 4, 2, 8], DType::F32);
        let q = gb.input("q", desc.clone());
        let k = gb.input("k", desc.clone());
        let v = gb.input("v", desc.clone());
        let kv = gb.declare_state("kv_cache", StateKind::KvCache, desc);
        let params = AttentionParams {
            heads: 2,
            kv_heads: 2,
            head_dim: 8,
            mask: AttentionMask::Dense,
            scale: None,
        };
        let h1 = gb.attention(
            "attn_write",
            q,
            k,
            v,
            params.clone(),
            PrecisionReq::strict_f32(),
            &[kv],
            &[kv],
        );
        let h2 = gb.attention(
            "attn_read",
            h1,
            k,
            v,
            params,
            PrecisionReq::strict_f32(),
            &[kv],
            &[],
        );
        gb.mark_output(h2);
        let graph = gb.finish().expect("valid stateful graph");

        let budget = HardwareBudget {
            usable_vram_bytes: 64 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let ladder = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).expect("plan");
        let plan = ladder.primary().expect("primary tier");

        // Control: valid 0 -> 1 -> read 1 passes.
        verify_schedule(&graph, plan).expect("valid state versions pass checker");

        // Negative control 1: stale read (`version: 0` after `state_out` wrote `version: 1`).
        let mut stale_graph = graph.clone();
        stale_graph.nodes[1].state_in[0].version = 0;
        stale_graph.fingerprint = stale_graph.compute_fingerprint();
        let mut stale_plan = plan.clone();
        stale_plan.graph_fingerprint = stale_graph.fingerprint;
        let err_stale = verify_schedule(&stale_graph, &stale_plan)
            .expect_err("stale state_in version must be rejected");
        assert!(matches!(
            err_stale,
            CheckError::StateVersionMismatch {
                state,
                expected_version: Some(1),
                actual_version: 0,
                ..
            } if state == kv
        ));

        // Negative control 2: non-monotonic `state_out` skipping `0 -> 2`.
        let mut skip_graph = graph.clone();
        skip_graph.nodes[0].state_out[0].version = 2;
        skip_graph.nodes[1].state_in[0].version = 2;
        skip_graph.fingerprint = skip_graph.compute_fingerprint();
        let mut skip_plan = plan.clone();
        skip_plan.graph_fingerprint = skip_graph.fingerprint;
        let err_skip = verify_schedule(&skip_graph, &skip_plan)
            .expect_err("non-monotonic state_out jump must be rejected");
        assert!(matches!(
            err_skip,
            CheckError::StateVersionMismatch {
                state,
                expected_version: Some(1),
                actual_version: 2,
                ..
            } if state == kv
        ));

        // Negative control 3: undeclared `StateId(99)` in `state_in`.
        let mut undecl_graph = graph.clone();
        undecl_graph.nodes[1].state_in.push(StateUse {
            state: StateId(99),
            version: 0,
        });
        undecl_graph.fingerprint = undecl_graph.compute_fingerprint();
        let mut undecl_plan = plan.clone();
        undecl_plan.graph_fingerprint = undecl_graph.fingerprint;
        let err_undecl = verify_schedule(&undecl_graph, &undecl_plan)
            .expect_err("undeclared state_in must be rejected");
        assert!(matches!(
            err_undecl,
            CheckError::StateVersionMismatch {
                state: StateId(99),
                expected_version: None,
                actual_version: 0,
                ..
            }
        ));
    }

    /// `#5259` MF6c: separate `PlanError::SearchExhausted` (when `min_floor <= cap` but search
    /// policy yields no candidate) from `PlanError::InfeasibleFloor` (when `min_floor > cap`).
    #[test]
    fn mf6c_distinguishes_search_exhausted_from_infeasible_floor() {
        const MIB: u64 = 1024 * 1024;
        let mut gb = GraphBuilder::new();
        let mut cur = gb.input("x", TensorDesc::contiguous(vec![1, 64], DType::F32));
        for b in 0..4 {
            let bid = gb.block_enter(format!("blk_{b}"));
            let w = WeightRef::new(format!("b{b}"), "lin.w", 4 * MIB, WeightEncoding::F32);
            cur = gb.linear(
                format!("lin_{b}"),
                cur,
                64,
                64,
                w,
                None,
                PrecisionReq::strict_f32(),
            );
            gb.block_exit(bid);
        }
        gb.mark_output(cur);
        let graph = gb.finish().expect("4-block graph");
        let choices = select_kernels_for_graph(&graph, ExecTarget::CpuRef).unwrap();
        let arena = allocate_arena(&graph, &choices).unwrap();

        // Min floor = 2 MiB arena + 4 MiB largest block = 6 MiB.
        // 1. Cap 4 MiB < 6 MiB floor -> strictly `InfeasibleFloor`.
        let too_small = HardwareBudget {
            usable_vram_bytes: 4 * MIB,
            vram_cap_bytes: Some(4 * MIB),
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let err_floor = plan_residency_ladder_with_policy(
            &graph,
            &arena,
            &too_small,
            PlanSearchPolicy::default(),
        )
        .expect_err("cap below floor must return InfeasibleFloor");
        assert!(
            matches!(err_floor, PlanError::InfeasibleFloor { min_floor_bytes, cap_bytes, .. } if min_floor_bytes == 6 * MIB && cap_bytes == 4 * MIB),
            "expected InfeasibleFloor, got {err_floor:?}"
        );

        // 2. Cap 6 MiB >= 6 MiB floor (SingleSlot fits!), but policy exhausts search budget after
        //    evaluating FullResident + DoubleBuffered before reaching SingleSlot -> `SearchExhausted`.
        let tight_feasible = HardwareBudget {
            usable_vram_bytes: 6 * MIB,
            vram_cap_bytes: Some(6 * MIB),
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let bounded = PlanSearchPolicy {
            max_candidates: 2,
            ..PlanSearchPolicy::default()
        };
        let err_exhausted =
            plan_residency_ladder_with_policy(&graph, &arena, &tight_feasible, bounded)
                .expect_err("bounded search before SingleSlot must return SearchExhausted");
        assert!(
            matches!(
                err_exhausted,
                PlanError::SearchExhausted {
                    min_floor_bytes,
                    cap_bytes,
                    candidates_evaluated,
                    ..
                } if min_floor_bytes == 6 * MIB && cap_bytes == 6 * MIB && candidates_evaluated == 2
            ),
            "expected SearchExhausted, got {err_exhausted:?}"
        );

        // 3. Control: default unbounded search at exact 6 MiB cap succeeds with SingleSlot!
        let ladder = plan_residency_ladder_with_policy(
            &graph,
            &arena,
            &tight_feasible,
            PlanSearchPolicy::default(),
        )
        .expect("unbounded search finds SingleSlot at 6 MiB floor");
        assert_eq!(ladder.primary().unwrap().residency_mode, ResidencyMode::SingleSlot);
    }
}
