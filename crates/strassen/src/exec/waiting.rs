//! Values of a running step that wait in page-locked RAM until rows of them are read again (cr-732).
//!
//! What a long step holds at its largest moment is mostly not in use then: a value lies whole on the card while one part of its
//! rows after the other is read. In RAM it costs a copy out and one in for each time a row is read, and the card only has the
//! rows in use. The copies run on the stream that computes, in the order of the schedule, so nothing overtakes them.

use std::collections::{BTreeMap, BTreeSet};

use super::graph::{GraphFingerprint, NodeId, OpGraph, OpKind, OpNode, PrecisionReq, ValId, ValueInfo};

/// Whether `value` can wait: a node makes it, and whatever reads it takes some of its rows, which lie there in one piece.
pub fn can_wait(graph: &OpGraph, value: ValId) -> bool {
    let shape = |value: ValId| graph.value_desc(value).map(|desc| desc.shape.as_slice()).unwrap_or_default();
    let makes = |node: &OpNode| node.outputs.contains(&value) && !matches!(node.op, OpKind::ToRam | OpKind::FromRam { .. });
    let rows = |node: &OpNode| matches!(node.op, OpKind::Slice { axis, .. } if shape(value)[..axis].iter().all(|&len| len == 1));
    let mut readers = graph.nodes.iter().filter(|node| node.inputs.contains(&value)).peekable();
    let held = graph.outputs.contains(&value) || graph.has_no_room(value, super::kernels::ExecTarget::Sm120);
    !held && readers.peek().is_some() && readers.all(rows) && graph.nodes.iter().any(makes)
}

/// `graph` with `waiting` in RAM from where each is made until its rows are read, or `None` if one of them can't wait. Its
/// inputs, outputs and states keep their numbers.
pub fn in_ram(graph: &OpGraph, waiting: &BTreeSet<ValId>) -> Option<OpGraph> {
    if waiting.is_empty() || !graph.states.is_empty() || !graph.growing.is_empty() || graph.ulysses_rank.world_size > 1 || !waiting.iter().all(|&value| can_wait(graph, value)) {
        return None;
    }
    let mut cut = OpGraph { nodes: Vec::with_capacity(graph.nodes.len() + waiting.len()), fingerprint: GraphFingerprint([0; 4]), ..graph.clone() };
    let (mut now_at, mut copies) = (Vec::with_capacity(graph.nodes.len()), BTreeMap::new());
    for node in &graph.nodes {
        now_at.push(cut.nodes.len());
        let copy = |op: OpKind, inputs: Vec<ValId>, outputs: Vec<ValId>| OpNode { op, inputs, outputs, precision: PrecisionReq::exact_dense(), ..node.clone() };
        cut.nodes.push(match (&node.op, node.inputs.first().and_then(|input| copies.get(input))) {
            (&OpKind::Slice { axis, start, len }, Some(&from)) => copy(OpKind::FromRam { axis, start, len }, vec![from], node.outputs.clone()),
            _ => node.clone(),
        });
        for &made in node.outputs.iter().filter(|made| waiting.contains(made)) {
            let id = ValId(cut.values.len() as u32);
            cut.values.push(ValueInfo { id, name: format!("{}.waits", graph.values[made.index()].name), desc: graph.value_desc(made)?.clone(), producer: None });
            cut.nodes.push(copy(OpKind::ToRam, vec![made], vec![id]));
            copies.insert(made, id);
        }
    }
    for (at, node) in cut.nodes.iter_mut().enumerate() {
        node.id = NodeId(at as u32);
        for output in &node.outputs {
            cut.values[output.index()].producer = Some(node.id);
        }
    }
    for block in &mut cut.blocks {
        block.enter_node = NodeId(now_at[block.enter_node.index()] as u32);
        block.exit_node = NodeId(now_at[block.exit_node.index()] as u32);
        block.is_stripeable = false;
    }
    cut.is_stripeable = false;
    cut.fingerprint = cut.compute_fingerprint();
    Some(cut)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::author::net::{AuthorResult, Net, Value};
    use crate::author::weights::CheckpointWeightStore;
    use crate::exec::check::{AliasHazard, CheckError, verify_schedule};
    use crate::exec::graph::{DType, TensorDesc};
    use crate::exec::heads::tests::{numbers, result};
    use crate::exec::kernels::ExecTarget;
    use crate::exec::planner::{CompiledPlan, HardwareBudget, ScheduleOp, compile_plan_ladder};

    const ROWS: usize = 96;
    const WIDTH: usize = 8;

    /// Three layers, each made whole and read in three parts of its rows, the first also once more at the end.
    fn network<'p>(net: &Net<'p>, xs: &[Value<'p>]) -> AuthorResult<Value<'p>> {
        let (mut x, mut first) = (xs[0], None);
        for layer in 0..3 {
            let whole = net.linear(&format!("wide_{layer}"), x, 4 * WIDTH)?;
            first.get_or_insert(whole);
            let part = |n: usize| net.linear(&format!("back_{layer}"), net.slice(whole, 0, n * ROWS / 3, ROWS / 3)?, WIDTH);
            x = net.concat(&[part(0)?, part(1)?, part(2)?], 0)?;
        }
        let again = net.slice(first.unwrap(), 0, 5, 7)?;
        net.concat(&[x, net.slice(again, 1, 0, WIDTH)?], 0)
    }

    fn recorded() -> (OpGraph, Arc<CheckpointWeightStore>, Vec<ValId>) {
        let store = Arc::new(CheckpointWeightStore::new());
        for layer in 0..3u32 {
            for (name, shape) in [("wide", [4 * WIDTH, WIDTH]), ("back", [WIDTH, 4 * WIDTH])] {
                store.insert_f32("net", format!("{name}_{layer}.weight"), shape.to_vec(), &numbers(shape[0] * shape[1], layer)).unwrap();
            }
        }
        let graph = Net::record_with_slot("net", &[("x", TensorDesc::contiguous(vec![ROWS, WIDTH], DType::F32))], store.as_ref(), network).unwrap();
        let waiting: Vec<ValId> = graph.values.iter().map(|value| value.id).filter(|&value| can_wait(&graph, value)).collect();
        (graph, store, waiting)
    }

    fn plan(graph: &OpGraph) -> CompiledPlan {
        let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
        compile_plan_ladder(graph, ExecTarget::CpuRef, &budget).unwrap().primary().unwrap().clone()
    }

    #[test]
    fn values_that_wait_in_ram_give_the_same_bits() {
        let (graph, store, waiting) = recorded();
        assert_eq!(waiting.len(), 3, "each layer's wide value");
        let whole = result(&graph, &store);
        for chosen in 1..1_u32 << waiting.len() {
            let some = waiting.iter().enumerate().filter(|(at, _)| chosen & 1 << at != 0).map(|(_, &value)| value).collect();
            let cut = in_ram(&graph, &some).unwrap();
            assert!(result(&cut, &store) == whole, "{some:?}");
            let plan = plan(&cut);
            verify_schedule(&cut, &plan).unwrap();
            assert!(plan.arena.ram_bytes > 0);
        }
        assert!(in_ram(&graph, &BTreeSet::from([graph.inputs[0]])).is_none(), "an input has an owner");
        // The first layer's waits to the end. The two others are never needed together, so they have one place.
        let bytes = (ROWS * 4 * WIDTH * 4) as u64;
        assert_eq!(plan(&in_ram(&graph, &waiting.iter().copied().collect()).unwrap()).arena.ram_bytes, 2 * bytes);
    }

    /// Nobody reads a place in RAM before it's written, nobody writes one that is still to be read, and what waits there is
    /// kept nowhere else.
    #[test]
    fn a_plan_is_refused_that_uses_ram_in_the_wrong_order() {
        let (graph, _, waiting) = recorded();
        let cut = in_ram(&graph, &waiting.iter().copied().collect()).unwrap();
        let good = plan(&cut);
        verify_schedule(&cut, &good).unwrap();
        let kept: Vec<ValId> = cut.values.iter().map(|value| value.id).filter(|&value| cut.in_ram(value)).collect();
        let in_steps = |plan: &mut CompiledPlan, value: ValId, change: &dyn Fn(u64) -> u64| {
            for op in &mut plan.schedule {
                if let ScheduleOp::ComputeNode { input_slices, output_slices, .. } = op {
                    for (_, slice) in input_slices.iter_mut().chain(output_slices).filter(|(at, _)| *at == value) {
                        slice.offset = change(slice.offset);
                    }
                }
            }
        };
        let place = |plan: &mut CompiledPlan, value: ValId, change: &dyn Fn(u64) -> u64| {
            plan.arena.value_slices.get_mut(&value).unwrap().offset = change(plan.arena.value_slices[&value].offset);
            in_steps(plan, value, change);
        };

        let node_of = |op: &ScheduleOp| if let ScheduleOp::ComputeNode { node_id, .. } = op { Some(*node_id) } else { None };
        let mut early = good.clone();
        let store = early.schedule.iter().position(|op| node_of(op) == cut.values[kept[0].index()].producer).unwrap();
        early.schedule.swap(store, store + 1);
        assert!(matches!(verify_schedule(&cut, &early), Err(CheckError::ReadBeforeDef { .. })), "read before it's there");

        let mut shared = good.clone();
        let first = good.arena.value_slices[&kept[0]].offset;
        place(&mut shared, kept[1], &|_| first);
        assert!(matches!(verify_schedule(&cut, &shared), Err(CheckError::OverlappingArenaSlice { hazard: AliasHazard::War, .. })), "written over what is still to be read");

        // Where the plan says it, and also where only the steps do.
        type Change<'a> = &'a dyn Fn(&mut CompiledPlan, ValId, &dyn Fn(u64) -> u64);
        for change in [&place as Change, &in_steps] {
            let mut beyond = good.clone();
            change(&mut beyond, kept[0], &|at| at + good.arena.ram_bytes);
            assert!(matches!(verify_schedule(&cut, &beyond), Err(CheckError::BackingOutOfBounds { .. })), "past the RAM that the plan takes");

            let mut on_the_card = good.clone();
            change(&mut on_the_card, kept[0], &|_| 0);
            assert!(matches!(verify_schedule(&cut, &on_the_card), Err(CheckError::InvalidVmmReservation { .. })), "kept on the card");
        }

        let mut read_by_others = cut.clone();
        let reader = read_by_others.nodes.iter().position(|node| matches!(node.op, OpKind::FromRam { .. })).unwrap();
        read_by_others.nodes[reader].op = OpKind::Slice { axis: 0, start: 0, len: ROWS / 3 };
        read_by_others.fingerprint = read_by_others.compute_fingerprint();
        assert!(matches!(verify_schedule(&read_by_others, &plan(&read_by_others)), Err(CheckError::InvalidNodeBinding { .. })), "read by something else than the copy");
    }
}
