//! Two-stream schedule verifier (`strassen::exec::check`, D3/D16/D17).
//!
//! Independently verifies the `Compute` and `Copy` streams with explicit cross-stream event
//! transfer AND complete descriptor, reservation backing, weight-key, kernel-legality, node
//! coverage, generation, and physical-tiling integrity before device preparation:
//! 1. Graph fingerprint, target identity, and exact `VmmReservation` backing bounds for every
//!    `ArenaSlice`, pinned weight, pinned prefix block, and `WeightH2D` staging/ring slot.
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

use serde::{Deserialize, Serialize};

use crate::exec::graph::{
    BlockId, GateMode, GraphFingerprint, NodeId, OpGraph, OpKind, SlotId, StateId, TensorDesc,
    ValId, WeightEncoding, WeightRef, staged_weights_bytes,
};
use crate::exec::kernels::{ExecTarget, select_kernel};
use crate::exec::planner::{
    ArenaSlice, CompiledPlan, EventId, ResidencyMode, RowTile, ScheduleOp, SlotRef, StreamKind,
    VMM_PAGE_GRANULARITY_BYTES, VmmHandleRole, tiled_tensor_desc,
};
use crate::exec::schedule_opt::act_quant_layout;
use crate::exec::ulysses::plan_graph_ulysses;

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

fn check_no_overlap(
    hazard: AliasHazard,
    context: &str,
    a_label: &str,
    a: &ArenaSlice,
    b_label: &str,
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
            a_label: a_label.to_owned(),
            a_start,
            a_end,
            b_label: b_label.to_owned(),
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
    let mut ring_slot_backing: BTreeMap<SlotId, u64> = BTreeMap::new();
    let mut ulysses_comm_backing: u64 = 0;
    let mut has_ulysses_comm_res = false;
    let mut quant_act_scratch_backing: u64 = 0;
    let mut has_quant_act_scratch_res = false;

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
        }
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
        let _ = check_slice_in_backing(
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

    // Verify pinned non-block weights and pinned prefix blocks fit strictly in their reservations.
    if graph.pinned_weight_bytes > pinned_non_block_backing {
        return Err(CheckError::BackingOutOfBounds {
            context: "graph.pinned_weight_bytes".to_owned(),
            required_bytes: graph.pinned_weight_bytes,
            reservation_bytes: pinned_non_block_backing,
        });
    }
    if plan.pinned_prefix_blocks > graph.blocks.len() {
        return Err(CheckError::InvalidVmmReservation {
            context: format!(
                "pinned_prefix_blocks {} exceeds graph.blocks len {}",
                plan.pinned_prefix_blocks,
                graph.blocks.len()
            ),
        });
    }
    for block in graph.blocks.iter().take(plan.pinned_prefix_blocks) {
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

    // Build exact pinned weight identity set `(slot, key, bytes, encoding)`.
    let mut pinned_weight_set: BTreeSet<WeightIdentity> = BTreeSet::new();
    for w in &graph.pinned_weights {
        pinned_weight_set.insert(weight_identity(w));
    }
    for block in graph.blocks.iter().take(plan.pinned_prefix_blocks) {
        for w in &block.weights {
            pinned_weight_set.insert(weight_identity(w));
        }
    }

    let blocks_by_id: BTreeMap<BlockId, &crate::exec::graph::BlockSummary> =
        graph.blocks.iter().map(|b| (b.id, b)).collect();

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
    let mut h2d_node_exec_counts: BTreeMap<NodeId, usize> = BTreeMap::new();

    for (copy_pos, (_, op)) in copy_ops.iter().enumerate() {
        match op {
            ScheduleOp::WeightH2D {
                node_id,
                block,
                weights,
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
                let staged_required = staged_weights_bytes(weights).unwrap_or(u64::MAX).max(*bytes);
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
                        if weights.len() != 1 || &weights[0] != expected_w || *bytes != expected_w.bytes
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
                        let blk = blocks_by_id.get(bid).ok_or_else(|| {
                            CheckError::WeightBindingMismatch {
                                context: format!("WeightH2D({slot})"),
                                detail: format!("unknown block {bid}"),
                            }
                        })?;
                        if weights != &blk.weights || *bytes != blk.weight_bytes {
                            return Err(CheckError::WeightBindingMismatch {
                                context: format!("WeightH2D({slot}, block {bid})"),
                                detail: format!(
                                    "streamed weights/bytes do not match block {bid} descriptor"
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
        for &out_val in &graph.outputs {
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
            let (_, end) = check_slice_in_backing(
                &slice,
                arena_backing_bytes,
                &format!("graph input {inp_val}"),
            )?;
            if end > peak_verified_arena_bytes {
                peak_verified_arena_bytes = end;
            }
            for (&other_val, other_slice) in &live_slices {
                check_no_overlap(
                    AliasHazard::InputAlias,
                    "graph inputs",
                    &inp_val.to_string(),
                    &slice,
                    &other_val.to_string(),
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
                        &val_id.to_string(),
                        slice,
                        &other_val.to_string(),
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
                if matches!(node.op, OpKind::WeightH2D { .. }) {
                    return Err(CheckError::InvalidNodeBinding {
                        node_id: *node_id,
                        detail: "OpKind::WeightH2D cannot execute as ComputeNode".to_owned(),
                    });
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
                    let _ = check_slice_in_backing(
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
                    let _ = check_slice_in_backing(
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

                // B. Verify weight staging slot readiness, live generation, non-freed state, AND
                //    exact `(slot, key, bytes, encoding)` weight bindings against OpGraph.
                if let Some(slot_ref) = weight_slot {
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
                    let (_, end) = check_slice_in_backing(&out_slice, arena_backing_bytes, &ctx)?;
                    if end > peak_verified_arena_bytes {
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
                    for (&live_val, live_slice) in &live_slices {
                        let exact_same_slice =
                            live_slice.offset == out_slice.offset && live_slice.len == out_slice.len;
                        if is_readonly_reshape_alias && exact_same_slice {
                            continue;
                        }
                        if is_inplace_qknorm_alias
                            && exact_same_slice
                            && last_use_compute_pos.get(&live_val).copied().unwrap_or(0) <= c_pos
                        {
                            continue;
                        }
                        check_no_overlap(
                            AliasHazard::War,
                            &ctx,
                            &format!("output {out_val}"),
                            &out_slice,
                            &format!("live {live_val}"),
                            live_slice,
                        )?;
                    }
                    for &(other_out, other_slice) in output_slices.iter().skip(i + 1) {
                        check_no_overlap(
                            AliasHazard::Waw,
                            &ctx,
                            &format!("output {out_val}"),
                            &out_slice,
                            &format!("output {other_out}"),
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
                            &format!("live {live_val}"),
                            live_slice,
                        )?;
                    }
                    for &(out_val, out_slice) in output_slices {
                        check_no_overlap(
                            AliasHazard::WorkspaceOverlap,
                            &ctx,
                            "workspace",
                            ws,
                            &format!("output {out_val}"),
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
            let need = act_quant_layout(rows, dim).map_or(u64::MAX, |(_, n)| n);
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
                let _ = check_slice_in_backing(
                    &s,
                    arena_backing_bytes,
                    &format!("{seg_ctx}.fused_act_prologues[{op_i}].in"),
                )?;
            }
            for &c_op in &spec.consumer_ops {
                let _ = node_at(c_op)?;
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
            let _ = check_slice_in_backing(
                slice,
                arena_backing_bytes,
                &format!("{seg_ctx}.fused_gn_silu[{op_i}]"),
            )?;
        }
        for &op_i in opt.split_linear_in.keys() {
            let _ = node_at(op_i)?;
        }
        for (&op_i, (h_slice, _, _)) in &opt.swiglu_linear_out {
            let _ = node_at(op_i)?;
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
                let _ = check_slice_in_backing(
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
