//! Values of a running step that wait in page-locked RAM until rows of them are read again (cr-732).
//!
//! What a long step holds at its largest moment is mostly not in use then: a value lies whole on the card while one part of its
//! rows after the other is read. In RAM it costs a copy out and one in for each time a row is read, and the card only has the
//! rows in use. The copies run on the stream that computes, in the order of the schedule, so nothing overtakes them.

use std::collections::{BTreeMap, BTreeSet};

use super::graph::{GraphFingerprint, NodeId, OpGraph, OpKind, OpNode, PrecisionReq, ValId, ValueInfo};
use super::heads::{in_groups, sums_by_rows};
use super::planner::{ArenaLayout, PlanLadder};

/// The values of `graph` that can wait, and the bytes copied for each: a node makes it, and whatever reads it takes some of its
/// rows, which lie there in one piece.
pub fn can_wait(graph: &OpGraph) -> BTreeMap<ValId, u64> {
    let bytes = |value: ValId| graph.value_desc(value).and_then(|desc| desc.byte_len().ok()).unwrap_or(0);
    let mut copied: BTreeMap<ValId, Option<u64>> = BTreeMap::new();
    for node in &graph.nodes {
        for &input in &node.inputs {
            let shape = graph.value_desc(input).map(|desc| desc.shape.as_slice()).unwrap_or_default();
            let rows = matches!(node.op, OpKind::Slice { axis, .. } if shape[..axis].iter().all(|&len| len == 1));
            let so_far = copied.entry(input).or_insert_with(|| Some(bytes(input)));
            *so_far = so_far.filter(|_| rows).map(|so_far| so_far + bytes(node.outputs[0]));
        }
    }
    let held: BTreeSet<ValId> = graph.inputs.iter().chain(&graph.outputs).copied().collect();
    let made = |value: ValId| graph.values[value.index()].producer.map(|maker| &graph.nodes[maker.index()].op);
    let waits = |value: ValId| !held.contains(&value) && !graph.unwritten.contains(&value) && made(value).is_some_and(|op| !matches!(op, OpKind::ToRam | OpKind::FromRam { .. }));
    copied.into_iter().filter_map(|(value, copied)| Some((value, copied?))).filter(|&(value, _)| waits(value)).collect()
}

/// What `value` is among those of its step: the operation that makes it, by its name without numbers. So it counts together with
/// the values at the same place in all blocks that are like its own.
fn kind(graph: &OpGraph, value: ValId) -> Option<String> {
    let maker = graph.nodes.get(graph.values.get(value.index())?.producer?.index())?;
    Some(maker.name.chars().filter(|sign| !sign.is_ascii_digit()).chain([':']).chain(maker.op.tag().as_str().chars()).collect())
}

/// Those of `kinds` in `graph` that can wait.
pub fn of_kinds(graph: &OpGraph, kinds: &BTreeSet<String>) -> BTreeSet<ValId> {
    can_wait(graph).into_keys().filter(|&value| kind(graph, value).is_some_and(|kind| kinds.contains(&kind))).collect()
}

/// The kind of value that had better wait next: at the moment when a plan with this arena holds the most, it lies there unused,
/// and it costs the fewest copied bytes for each that it frees.
pub fn next_kind(graph: &OpGraph, arena: &ArenaLayout) -> Option<String> {
    // Views of a value have its place, and its time within them.
    let mut places: BTreeMap<u64, Vec<(usize, usize, u64)>> = BTreeMap::new();
    let in_arena = arena.value_slices.values().filter(|slice| !slice.is_outside()).chain(arena.workspace_slices.values());
    for slice in in_arena {
        places.entry(slice.offset).or_default().push((slice.first_def, slice.last_use, slice.len));
    }
    let mut change = vec![0_i128; graph.nodes.len() + 2];
    for times in places.values_mut() {
        times.sort_unstable();
        let mut until = None;
        for &(from, to, len) in times.iter() {
            if until.is_none_or(|until| from > until) {
                change[from] += i128::from(len);
                change[(to + 1).min(graph.nodes.len() + 1)] -= i128::from(len);
                until = Some(to);
            }
        }
    }
    let mut held = 0;
    let holds = change.iter().take(graph.nodes.len()).map(|change| { held += change; held }).enumerate();
    let (at, _) = holds.max_by_key(|&(at, held)| (held, std::cmp::Reverse(at)))?;
    let used: BTreeSet<u64> = graph.nodes[at].inputs.iter().chain(&graph.nodes[at].outputs).map(|value| arena.value_slices[value].offset).collect();
    let unused = can_wait(graph).into_iter().filter_map(|(value, copied)| {
        let slice = arena.value_slices.get(&value)?;
        (slice.len > 0 && slice.first_def < at && at < slice.last_use && !used.contains(&slice.offset)).then_some((copied * 1024 / slice.len, std::cmp::Reverse(slice.len), value))
    });
    kind(graph, unused.min()?.2)
}

/// Plans of `graph` within `room` where no number of groups of heads is enough by itself: sums go by rows, and values that lie
/// unused at the largest moment wait in RAM, one kind after the other, until the step fits. Each group reads some of them once
/// more, so the fewest groups are taken that fit with them. `compile` gives the plans of a graph, or those there would be if the
/// card had any room.
pub fn plans_with_values_in_ram(graph: &OpGraph, room: u64, compile: impl Fn(&OpGraph, bool) -> Option<PlanLadder>) -> Option<PlanLadder> {
    let mut kinds = BTreeSet::new();
    let cut = |groups: usize, kinds: &BTreeSet<String>| {
        let cut = in_groups(graph, groups)?;
        let cut = sums_by_rows(&cut).unwrap_or(cut);
        in_ram(&cut, &of_kinds(&cut, kinds)).or(kinds.is_empty().then_some(cut))
    };
    loop {
        let finest = cut(8, &kinds)?;
        let plans = compile(&finest, true)?;
        let needs = plans.least_bytes().ok()?;
        if needs <= room {
            break;
        }
        if !kinds.insert(next_kind(&finest, &plans.primary().ok()?.arena)?) {
            return None;
        }
    }
    let fitting = [2, 4, 8].into_iter().filter_map(|groups| Some((groups, compile(&cut(groups, &kinds)?, false)?)));
    let (groups, plans) = fitting.into_iter().find(|(_, plans)| plans.least_bytes().is_ok_and(|needs| needs <= room))?;
    let (needs, waits) = (plans.least_bytes().unwrap_or(0), plans.primary().map_or(0, |plan| plan.arena.ram_bytes));
    // So that a slow step explains itself.
    tracing::info!(groups, needs_mib = needs >> 20, room_mib = room >> 20, ram_mib = waits >> 20, copied_mib_a_step = copied_bytes(&plans.graph) >> 20, ?kinds, "a step only fits with values that wait in RAM");
    Some(plans)
}

/// The bytes that a step of `graph` copies to RAM and back for the values that wait there.
pub fn copied_bytes(graph: &OpGraph) -> u64 {
    let copies = graph.nodes.iter().filter(|node| matches!(node.op, OpKind::ToRam | OpKind::FromRam { .. }));
    copies.flat_map(|node| &node.outputs).filter_map(|&value| graph.value_desc(value)?.byte_len().ok()).sum()
}

/// `graph` with `waiting` in RAM from where each is made until its rows are read, or `None` if one of them can't wait. Rows come
/// back right before what reads them. The graph's inputs, outputs and states keep their numbers.
pub fn in_ram(graph: &OpGraph, waiting: &BTreeSet<ValId>) -> Option<OpGraph> {
    let can = can_wait(graph);
    if waiting.is_empty() || !graph.states.is_empty() || !graph.growing.is_empty() || graph.ulysses_rank.world_size > 1 || !waiting.iter().all(|value| can.contains_key(value)) {
        return None;
    }
    let mut cut = OpGraph { nodes: Vec::with_capacity(graph.nodes.len() + waiting.len()), fingerprint: GraphFingerprint([0; 4]), ..graph.clone() };
    let (mut now_at, mut copies) = (Vec::with_capacity(graph.nodes.len()), BTreeMap::new());
    let mut to_load: BTreeMap<ValId, OpNode> = BTreeMap::new();
    for node in &graph.nodes {
        let copy = |op: OpKind, inputs: Vec<ValId>, outputs: Vec<ValId>| OpNode { op, inputs, outputs, precision: PrecisionReq::exact_dense(), ..node.clone() };
        if let (&OpKind::Slice { axis, start, len }, Some(&from)) = (&node.op, node.inputs.first().and_then(|input| copies.get(input))) {
            now_at.push(cut.nodes.len());
            to_load.insert(node.outputs[0], copy(OpKind::FromRam { axis, start, len }, vec![from], node.outputs.clone()));
            continue;
        }
        for input in &node.inputs {
            if let Some(load) = to_load.remove(input) {
                cut.nodes.push(OpNode { block: node.block, ..load });
            }
        }
        now_at.push(cut.nodes.len());
        cut.nodes.push(node.clone());
        for &made in node.outputs.iter().filter(|made| waiting.contains(made)) {
            let id = ValId(cut.values.len() as u32);
            cut.values.push(ValueInfo { id, name: format!("{}.waits", graph.values[made.index()].name), desc: graph.value_desc(made)?.clone(), producer: None });
            cut.nodes.push(copy(OpKind::ToRam, vec![made], vec![id]));
            copies.insert(made, id);
        }
    }
    // Rows that only leave the graph.
    cut.nodes.extend(std::mem::take(&mut to_load).into_values());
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
        let waiting: Vec<ValId> = can_wait(&graph).into_keys().collect();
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

    /// The first layer's value lies on the card to the end and is read once more there, so it waits first. It costs its bytes twice,
    /// and the seven rows. After it, no value lies unused at the largest moment.
    #[test]
    fn what_lies_unused_at_the_largest_moment_waits_first() {
        let (graph, _, waiting) = recorded();
        let (all, rows) = ((ROWS * 4 * WIDTH * 4) as u64, 7 * 4 * WIDTH as u64 * 4);
        assert_eq!(can_wait(&graph).into_values().collect::<Vec<_>>(), [2 * all + rows, 2 * all, 2 * all]);
        // Nothing else can: what is read whole, by columns, or as rows of several pictures, which don't lie in one piece.
        for (value, readers) in graph.values.iter().map(|value| (value.id, graph.nodes.iter().filter(|node| node.inputs.contains(&value.id)).collect::<Vec<_>>())) {
            let by_rows = !readers.is_empty() && readers.iter().all(|node| matches!(node.op, OpKind::Slice { axis: 0, .. }));
            assert_eq!(waiting.contains(&value), by_rows && !graph.inputs.contains(&value), "{}", graph.values[value.index()].name);
        }
        let kinds = BTreeSet::from([next_kind(&graph, &plan(&graph).arena).unwrap()]);
        // All three have the same name but for its number.
        assert_eq!(of_kinds(&graph, &kinds), waiting.iter().copied().collect());
        let cut = in_ram(&graph, &of_kinds(&graph, &kinds)).unwrap();
        assert!(plan(&cut).arena.total_arena_bytes < plan(&graph).arena.total_arena_bytes);
        assert_eq!(next_kind(&cut, &plan(&cut).arena), None);
        assert_eq!(copied_bytes(&cut), can_wait(&graph).into_values().sum::<u64>());
        assert_eq!(copied_bytes(&graph), 0);
    }

    /// Rows of two pictures of a batch lie apart, so they can't be copied in one piece.
    #[test]
    fn rows_that_dont_lie_in_one_piece_dont_wait() {
        let input = [("x", TensorDesc::contiguous(vec![2, ROWS, WIDTH], DType::F32))];
        let graph = Net::record(&input, &crate::author::MemoryWeightResolver::new(), |net, xs| {
            let both = net.add(xs[0], xs[0])?;
            net.add(net.slice(both, 1, 0, ROWS / 2)?, net.slice(both, 1, ROWS / 2, ROWS / 2)?)
        });
        assert!(can_wait(&graph.unwrap()).is_empty());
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
