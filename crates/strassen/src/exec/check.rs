//! Two-stream schedule verifier (`strassen::exec::check`, D3/D16/D17).
//!
//! Independently verifies the `Compute` and `Copy` streams with explicit cross-stream event
//! transfer (never relying on incidental host-issue interleaving):
//! 1. No overlapping live [`ArenaSlice`] byte ranges (catches RAW, WAR, WAW, and workspace aliasing).
//! 2. Every read consumes defined bytes (no read-before-def or clobbered inputs).
//! 3. Every `WeightH2D` into a staging/ring slot has a matching `SignalCopyReady` ->
//!    `WaitCopyReady` before any `ComputeNode` reads that slot AND a matching `SignalCopyFree` ->
//!    `WaitCopyFree` before the slot is overwritten (plus release before `TerminalJoin`).
//! 4. Every slot reference matches the slot's live generation (catches stale slot generation reuse).
//! 5. No cross-stream event wait cycle (deadlock freedom).
//! 6. `TerminalJoin` drains all outstanding `Copy`-stream work before returning.
//! 7. Redundant `WaitCopyReady` / `WaitCopyFree` waits are accepted (zero false positives).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::exec::graph::{NodeId, OpGraph, SlotId, ValId};
use crate::exec::planner::{ArenaSlice, CompiledPlan, EventId, ScheduleOp, SlotRef, StreamKind};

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

/// Verify all two-stream memory, liveness, generation, event-ordering, deadlock-freedom, and
/// terminal-drain invariants on `plan` against `graph`.
pub fn verify_schedule(graph: &OpGraph, plan: &CompiledPlan) -> Result<CheckReceipt, CheckError> {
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
            | ScheduleOp::ComputeNode { stream, .. }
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

    // 2. Verify Copy stream timeline independently.
    let mut seen_events: BTreeSet<EventId> = BTreeSet::new();
    let mut copy_slots: BTreeMap<SlotId, CopySlotState> = BTreeMap::new();
    let mut copy_ready_events: BTreeMap<EventId, CopyReadyInfo> = BTreeMap::new();
    let mut copy_ready_order: Vec<(usize, EventId)> = Vec::new();
    let mut copy_free_waits: Vec<(EventId, SlotRef)> = Vec::new();
    let mut running_free_waits: Vec<EventId> = Vec::new();

    for (copy_pos, (_, op)) in copy_ops.iter().enumerate() {
        match op {
            ScheduleOp::WeightH2D { slot, .. } => {
                let state = copy_slots.entry(slot.slot).or_insert(CopySlotState {
                    live_generation: None,
                    signaled_ready: true,
                    waited_free_generation: None,
                });
                if let Some(prev_gen) = state.live_generation {
                    if slot.generation <= prev_gen {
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
                } else if slot.generation == 0 {
                    return Err(CheckError::NonMonotonicSlotGeneration {
                        slot: slot.slot,
                        previous_generation: None,
                        next_generation: 0,
                    });
                }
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
                copy_free_waits.push((*event, *slot));
                running_free_waits.push(*event);
                if let Some(state) = copy_slots.get_mut(&slot.slot) {
                    if state.live_generation == Some(slot.generation) {
                        // Redundant WaitCopyFree on the same generation is idempotent & accepted.
                        state.waited_free_generation = Some(slot.generation);
                    }
                }
            }
            _ => {}
        }
    }

    // Ensure every final WeightH2D on Copy stream has a SignalCopyReady.
    for (&slot_id, state) in &copy_slots {
        if let Some(live_gen) = state.live_generation {
            if !state.signaled_ready {
                return Err(CheckError::MissingCopyReadySignal {
                    slot: SlotRef {
                        slot: slot_id,
                        generation: live_gen,
                    },
                });
            }
        }
    }

    // 3. Precompute last compute-stream reader for each ValId (graph outputs live until end).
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

    // 4. Verify Compute stream timeline: live arena slices, defined-before-read, slot readiness,
    //    slot generations, copy-free releases, and terminal drain.
    let mut defined_values: BTreeSet<ValId> = BTreeSet::new();
    let mut live_slices: BTreeMap<ValId, ArenaSlice> = BTreeMap::new();
    let mut peak_verified_arena_bytes: u64 = 0;

    // Seed graph inputs and check they don't alias one another.
    for &inp_val in &graph.inputs {
        if let Some(&slice) = plan.arena.value_slices.get(&inp_val) {
            let (_, end) = slice_range(&slice, &format!("graph input {inp_val}"))?;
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

    for (c_pos, (_, op)) in compute_ops.iter().enumerate() {
        match op {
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
                if let Some(&cur_gen) = ready_gen.get(&slot.slot) {
                    if slot.generation < cur_gen {
                        return Err(CheckError::StaleSlotGeneration {
                            context: format!("WaitCopyReady({event})"),
                            slot: slot.slot,
                            expected_generation: cur_gen,
                            found_generation: slot.generation,
                        });
                    }
                    // Equal generation is a redundant wait — explicitly accepted!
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
                input_slices,
                output_slices,
                workspace_slice,
                weight_slot,
                ..
            } => {
                let ctx = format!("node {node_id}");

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

                // B. Verify weight staging slot readiness, live generation, and non-freed state.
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
                    if let Some(&freed) = freed_gen.get(&slot_ref.slot) {
                        if freed >= slot_ref.generation {
                            return Err(CheckError::UseAfterCopyFree {
                                node_id: *node_id,
                                slot: *slot_ref,
                            });
                        }
                    }
                }

                // C. Verify outputs do not overlap any currently live value (WAR) or each other (WAW).
                for (i, &(out_val, out_slice)) in output_slices.iter().enumerate() {
                    let (_, end) = slice_range(&out_slice, &ctx)?;
                    if end > peak_verified_arena_bytes {
                        peak_verified_arena_bytes = end;
                    }
                    for (&live_val, live_slice) in &live_slices {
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

                // D. Verify ephemeral workspace does not overlap any live value or output.
                if let Some(ws) = workspace_slice {
                    let (_, end) = slice_range(ws, &ctx)?;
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
                    .filter(|v| {
                        last_use_compute_pos
                            .get(v)
                            .copied()
                            .unwrap_or(0)
                            <= c_pos
                    })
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
                if let Some(&(_, free_c_pos)) = compute_free_events.get(&free_ev) {
                    if free_c_pos >= wait_c_pos {
                        return Err(CheckError::DeadlockCycle {
                            ready_event: ready_ev,
                            free_event: free_ev,
                        });
                    }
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

    // 9. Verify every declared graph output was defined.
    for &out_val in &graph.outputs {
        if !defined_values.contains(&out_val) {
            return Err(CheckError::UndefinedGraphOutput(out_val));
        }
    }

    Ok(CheckReceipt {
        compute_ops_checked: compute_ops.len(),
        copy_ops_checked: copy_ops.len(),
        events_verified: seen_events.len(),
        slots_verified: copy_slots.len(),
        peak_verified_arena_bytes,
    })
}
