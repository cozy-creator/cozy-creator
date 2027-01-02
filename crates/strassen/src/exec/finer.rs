//! How finely a step is computed: whole where that fits, and else in the fewest pieces with which it does.

use super::graph::OpGraph;
#[cfg(any(test, feature = "test-hooks"))]
use super::graph::OpNode;
use super::heads::{has_groups, in_groups};
#[cfg(any(test, feature = "test-hooks"))]
use super::kernels::ExecTarget;
use super::kernels::PlanError;
use super::parts::{has_parts, has_rows, in_parts, rows_in_parts};
use super::waiting::plans_with_values_in_ram;
use super::planner::PlanLadder;
#[cfg(any(test, feature = "test-hooks"))]
use super::planner::{HardwareBudget, PlanSearchPolicy, compile_plan_ladder_prepared_with_policy};

/// The pieces in which a graph can be computed to the same result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pieces {
    /// Its attention, by groups of heads (cr-619).
    Heads,
    /// What lies between its norms, by parts of the picture's rows (cr-681), or between attention and the like, by parts of the
    /// sequence (cr-621).
    Rows,
    /// Its attention by groups of heads, whose results wait in RAM (cr-732). `any_room`: to see what lies in the way, however much
    /// it needs.
    InRam { any_room: bool },
}

/// Whether `graph` has pieces at all. Those by a picture's rows are the caller's to allow.
pub(crate) fn has_pieces(graph: &OpGraph, by_rows: bool) -> bool {
    has_groups(graph) || (by_rows && has_parts(graph)) || has_rows(graph)
}

/// The room for which plans are the right ones. With less a step goes finer, and with more coarser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RightFor {
    pub(crate) from: u64,
    pub(crate) below: u64,
    /// `from` is counted with what can leave the card, as these plans only fit once that's gone.
    pub(crate) with_leaving: bool,
    /// They don't fit, and nobody asked whether values that wait in RAM or a sequence in parts would help.
    unasked: bool,
}

impl RightFor {
    pub(crate) const ANY: Self = Self { from: 0, below: u64::MAX, with_leaving: false, unasked: false };

    /// The room as it was counted for these plans, of `room` beside all that lies on the card and the bytes that can leave.
    pub(crate) fn counted(&self, room: u64, leaving: Option<u64>) -> u64 {
        room.saturating_add(leaving.filter(|_| self.with_leaving).unwrap_or(0))
    }

    pub(crate) fn holds(&self, room: u64, leaving: Option<u64>) -> bool {
        self.counted(room, leaving) >= self.from && room < self.below && !(self.unasked && leaving.is_some())
    }
}

/// The plans of `graph` that fit in `room`, whole or in the fewest pieces with which they do, and else the smallest there are;
/// and the room for which they are the right ones. They're given up for others only once there's a block's weights more room
/// than those need, so that two steps don't make each other change plans. `compile` gives the plans of the whole, or of a graph
/// cut into pieces.
///
/// Without `leaving` none of its values may wait in RAM. With it, so many bytes of what lies beside the step can leave the card:
/// its inputs above all, which it copies in at its start from RAM just as well. They do as soon as the smallest plan has no room
/// (`LiveExecBackend::prepare`), so the step's values only wait there if that isn't enough. The room is then given with those bytes.
pub(crate) fn plans_that_fit(
    graph: &OpGraph,
    room: u64,
    leaving: Option<u64>,
    by_rows: bool,
    compile: impl Fn(&OpGraph, Option<Pieces>) -> Result<PlanLadder, PlanError>,
) -> Result<(PlanLadder, RightFor), PlanError> {
    let mut right_for = RightFor::ANY;
    let block = graph.blocks.iter().map(|block| block.weight_bytes).max().unwrap_or(0);
    let least = |plans: &Result<PlanLadder, PlanError>| match plans {
        Ok(ladder) => ladder.least_bytes().ok(),
        Err(PlanError::InfeasibleFloor { min_floor_bytes, .. }) => Some(*min_floor_bytes),
        Err(_) => None,
    };
    let mut plans = compile(graph, None);
    let (by_heads, by_rows) = (has_groups(graph), by_rows && has_parts(graph));
    // Only where there was no way before: without groups of heads, and once all that can leave the card has left.
    let has_rows = !by_heads && !by_rows && has_rows(graph);
    let in_sequence = has_rows && leaving.is_some();
    let with_leaving = room.saturating_add(leaving.unwrap_or(0));
    let groups = [2, 4, 8].into_iter().filter(|_| by_heads).map(|groups| (Pieces::Heads, groups));
    let parts = [4, 8, 16].into_iter().filter(|_| by_rows).map(|parts| (Pieces::Rows, parts));
    let of_sequence = [2, 4, 8].into_iter().filter(|_| in_sequence).map(|parts| (Pieces::Rows, parts));
    for (pieces, count) in groups.chain(parts).chain(of_sequence) {
        let Some(needs) = least(&plans) else { break };
        if needs <= if in_sequence { with_leaving } else { room } {
            break;
        }
        let (cut, by) = match pieces {
            Pieces::Heads => (in_groups(graph, count), "groups of heads"),
            Pieces::Rows if in_sequence => (rows_in_parts(graph, count), "parts of its rows"),
            Pieces::Rows => (in_parts(graph, count), "parts of the picture's rows"),
            Pieces::InRam { .. } => continue,
        };
        let Some(cut) = cut else { continue };
        tracing::info!(count, needs_mib = needs >> 20, room_mib = room >> 20, "a step doesn't fit, and goes by {by}");
        let cut = compile(&cut, Some(pieces));
        // Less than the whole needs, and no refusal in place of plans that run.
        if least(&cut).is_some_and(|cut| cut < needs) && (cut.is_ok() || plans.is_err()) {
            (plans, right_for.below) = (cut, needs + block);
        } else if in_sequence {
            // What is widest now has no rows to cut, and finer plans take long to make.
            break;
        }
    }
    if let Some(needs) = least(&plans).filter(|_| by_heads || by_rows || has_rows) {
        if needs <= room {
            right_for.from = needs;
        } else if (by_heads || has_rows) && leaving.is_none() {
            right_for.unasked = true;
        } else if (by_heads || in_sequence) && needs <= with_leaving {
            right_for = RightFor { from: needs, with_leaving: true, ..right_for };
        } else if by_heads
            && let Some(waits) = plans_with_values_in_ram(graph, with_leaving, |cut, any_room| compile(cut, Some(Pieces::InRam { any_room })).ok())
        {
            right_for = RightFor { from: waits.least_bytes()?, below: needs + block, with_leaving: true, unasked: false };
            plans = Ok(waits);
        }
    }
    plans.map(|plans| (plans, right_for))
}

/// How much more room was counted than there was, after plans that need `needed` at least lacked `missing` bytes, or nobody knows
/// how many (0). None if it was known before that they need more than there is: there's nothing finer then.
pub(crate) fn overcounted(room: u64, needed: u64, missing: u64) -> Option<u64> {
    let there_was = needed.saturating_sub(missing.max(1));
    room.checked_sub(there_was).filter(|&over| over > 0)
}

/// A card that says it has `said` bytes for a step and has `there`, and what the plans need with which the step gets through on it,
/// as a session finds them: after each try that ends for want of memory it goes by what there was. `None` if none does. `space`
/// is what a node's kernel needs of its own.
#[cfg(any(test, feature = "test-hooks"))]
pub fn gets_through(graph: &OpGraph, said: u64, there: u64, by_rows: bool, space: impl Fn(&OpGraph, &OpNode) -> u64) -> Option<u64> {
    let (mut counted, mut last) = (said, u64::MAX);
    loop {
        let compile = |graph: &OpGraph, pieces: Option<Pieces>| {
            let budget = HardwareBudget { usable_vram_bytes: 1 << 40, vram_cap_bytes: None, steps: 8 };
            let policy = PlanSearchPolicy { tight: pieces.is_some(), over_operands: pieces.is_some_and(|pieces| pieces != Pieces::Heads), ..PlanSearchPolicy::default() };
            compile_plan_ladder_prepared_with_policy(graph, ExecTarget::Sm89, &budget, policy, |node, _| Ok(space(graph, node)))
        };
        let needs = plans_that_fit(graph, counted, Some(0), by_rows, compile).ok()?.0.least_bytes().ok()?;
        if needs <= there {
            return Some(needs);
        }
        if needs >= last {
            return None;
        }
        last = needs;
        counted -= overcounted(counted, needs, needs - there)?;
    }
}
