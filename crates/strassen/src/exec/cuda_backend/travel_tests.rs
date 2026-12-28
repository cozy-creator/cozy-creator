//! What only one block reads or leaves goes where its weights go ([`OpGraph::travels`]).
use super::*;
use crate::SmArch;
use crate::author::{AuthorSession, OperationId, RequestSpec};
use crate::exec::check::{CheckError, verify_schedule};
use crate::exec::graph::{GraphBuilder, PrecisionReq};
use crate::exec::{HardwareBudget, OomStepDownRunner, PlanLadder, compile_plan_ladder};

const BLOCKS: usize = 5;
const DIM: usize = 64;
const ROW: u64 = 4 * DIM as u64;
const WEIGHT: u64 = ROW * DIM as u64;

/// Blocks of `model`'s that each read a tensor of their own and leave one, without and with `travels`.
fn graphs(model: &str) -> [OpGraph; 2] {
    let desc = TensorDesc::contiguous([1, DIM], DType::F32);
    let mut gb = GraphBuilder::new();
    let mut h = gb.input("x", desc.clone());
    let kept: Vec<_> = (0..BLOCKS).map(|i| gb.input(format!("kept{i}"), desc.clone())).collect();
    let add = |gb: &mut GraphBuilder, name: String, a, b| {
        let (op, out) = (OpKind::Elementwise(ElementwiseOp::Add), vec![(name.clone(), desc.clone())]);
        gb.push_op(name, op, vec![a, b], out, PrecisionReq::exact_dense(), &[], &[])[0]
    };
    let mut made = BTreeSet::new();
    for (i, &kept) in kept.iter().enumerate() {
        let block = gb.block_enter(format!("block{i}"));
        let weight = WeightRef::new(model, format!("{i}"), WEIGHT, WeightEncoding::F32);
        let projected = gb.linear(format!("linear{i}"), h, DIM, DIM, weight, None, PrecisionReq::strict_f32());
        h = add(&mut gb, format!("h{i}"), projected, kept);
        made.insert(add(&mut gb, format!("made{i}"), h, h));
        gb.block_exit(block);
    }
    made.iter().for_each(|&made| gb.mark_output(made));
    gb.mark_output(h);
    let plain = gb.finish().unwrap();
    let travels = plain.clone().with_in_place(kept.into_iter().collect()).with_leaving(made).with_room_beside();
    assert_eq!((travels.travels.len(), travels.beside), (2 * BLOCKS, 0));
    [plain, travels]
}

fn budget(card_mib: u64) -> HardwareBudget {
    HardwareBudget {
        usable_vram_bytes: card_mib << 20,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    }
}

fn ladder(graph: &OpGraph) -> PlanLadder {
    compile_plan_ladder(graph, ExecTarget::CpuRef, &budget(64)).unwrap()
}

/// From all blocks on the card to one slot for all.
fn plans(graph: &OpGraph) -> Vec<CompiledPlan> {
    ladder(graph).plans().unwrap().into_iter().cloned().collect()
}

fn backend() -> (LiveExecBackend, Vec<DeviceTensorId>) {
    let mut be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
    let inputs = fill(&mut be);
    (be, inputs)
}

/// The weights of "model" and the graphs' inputs.
fn fill(be: &mut LiveExecBackend) -> Vec<DeviceTensorId> {
    for i in 0..BLOCKS {
        let weight: Vec<f32> = (0..DIM * DIM).map(|at| ((at * 7 + i) % 11) as f32 / 64.0).collect();
        be.insert_weight_f32("model", format!("{i}"), &weight);
    }
    let row = |i: usize| (0..DIM).flat_map(|at| ((i * at) as f32 / 8.0).to_le_bytes()).collect::<Vec<u8>>();
    let desc = TensorDesc::contiguous([1, DIM], DType::F32);
    (0..=BLOCKS).map(|i| be.import_tensor(desc.clone(), &row(i + 1)).unwrap()).collect()
}

type Bindings<'a> = (BTreeMap<ValId, ExecInput<'a>>, BTreeMap<ValId, ExecOutputBinding>);

fn bindings<'a>(graph: &OpGraph, inputs: &[DeviceTensorId]) -> Bindings<'a> {
    let bound = graph.inputs.iter().zip(inputs).map(|(&val, tensor)| match graph.in_place.contains(&val) {
        true => (val, ExecInput::DeviceDirect(tensor.clone())),
        false => (val, ExecInput::Device(tensor.clone())),
    });
    (bound.collect(), graph.outputs.iter().map(|&out| (out, ExecOutputBinding::Device)).collect())
}

fn run(
    be: &mut LiveExecBackend,
    graph: &OpGraph,
    plan: &CompiledPlan,
    inputs: &[DeviceTensorId],
) -> Result<Vec<DeviceTensorId>, ExecError> {
    let (bound, device) = bindings(graph, inputs);
    let ran = be.execute_bound_plan(graph, plan, &bound, &device, true, false)?;
    assert_eq!(ran.allocations_during_run, 0);
    Ok(graph.outputs.iter().map(|out| ran.device_outputs[out].clone()).collect())
}

#[test]
fn a_blocks_inputs_and_outputs_go_where_its_weights_go() {
    let [plain, graph] = graphs("model");
    let (mut be, inputs) = backend();
    let read = |be: &mut LiveExecBackend, tensors: &[DeviceTensorId]| {
        tensors.iter().map(|tensor| be.readback_device_tensor(tensor).unwrap()).collect::<Vec<_>>()
    };
    let made = run(&mut be, &plain, &plans(&plain)[0], &inputs).unwrap();
    let (want, before) = (read(&mut be, &made), read(&mut be, &inputs));

    let plans = plans(&graph);
    // The arena and, for each block, a page of weights, of what it reads and of what it leaves; or the arena and a slot.
    let peaks = [&plans[0], plans.last().unwrap()].map(|plan| plan.peak_total_vram_bytes >> 20);
    assert_eq!(peaks, [2 + BLOCKS as u64 * 6, 2 + 2]);
    // Down and up again, so that tensors leave the card and come back.
    for plan in plans.iter().chain(plans.iter().rev()) {
        let made = run(&mut be, &graph, plan, &inputs).unwrap();
        assert_eq!(read(&mut be, &made), want, "{:?}", plan.residency_mode);
        let in_ram = |tensor: &DeviceTensorId| be.tensor_store.is_in_host_ram_tier(tensor).unwrap();
        for at in 0..BLOCKS {
            assert_eq!([in_ram(&inputs[1 + at]), in_ram(&made[at])], [plan.streams(at); 2], "{:?}", plan.residency_mode);
        }
        assert!(!in_ram(&inputs[0]) && !in_ram(&made[BLOCKS]));
        let copied = plan.streamed_blocks.len() as u64 * (WEIGHT + ROW);
        assert_eq!((be.stats().streamed_bytes_h2d_last_run, plan.bytes_moved_per_step), (copied, copied));
    }
    assert_eq!(read(&mut be, &inputs), before);
}

/// Fails if a run gets RAM, which takes long, before it knows that the card has room.
#[test]
fn ram_for_outputs_comes_after_their_room_on_the_card() {
    let [_, graph] = graphs("model");
    let (mut be, inputs) = backend();
    let plan = plans(&graph).pop().unwrap();
    let outputs = bindings(&graph, &inputs).1;
    be.config.oom_limit_bytes = Some(plan.peak_total_vram_bytes);
    let refused = be.prepare_device_outputs(&graph, &plan, &outputs).unwrap_err();
    assert!(!refused.lacks_ram() && be.outputs_in_ram.is_empty(), "{refused:?}");
    be.config.oom_limit_bytes = None;
    be.prepare_device_outputs(&graph, &plan, &outputs).unwrap();
    assert_eq!(be.outputs_in_ram.len(), BLOCKS);
}

#[test]
fn without_ram_for_what_leaves_the_card_a_run_ends_and_loses_nothing() {
    let [_, graph] = graphs("model");
    let (mut be, inputs) = backend();
    let plan = plans(&graph).pop().unwrap();
    let want = {
        let made = run(&mut be, &graph, &plan, &inputs).unwrap();
        be.readback_device_tensor(&made[BLOCKS]).unwrap()
    };
    // Room for the inputs and two of the outputs.
    let (mut be, inputs) = backend();
    be.set_host_ram_tier_budget(varena::PinnedHostBudget::with_limit((BLOCKS + 2) * ROW as usize));
    let refused = run(&mut be, &graph, &plan, &inputs).unwrap_err();
    assert!(refused.lacks_ram(), "{refused:?}");
    assert_eq!(be.stats().host_ram_tier_bytes, 0, "nothing moves for a run that can't be");
    // Chats take nothing from what may be page-locked, but beside them there's room only if the machine has it.
    let ram = varena::PinnedHostBudget::with_limit(2 * BLOCKS * ROW as usize);
    be.set_host_ram_tier_budget(Arc::clone(&ram));
    let chats = ram.try_reserve_unlocked((BLOCKS + 1) * ROW as usize, || 0).unwrap();
    let refused = run(&mut be, &graph, &plan, &inputs).unwrap_err();
    assert!(matches!(&refused, ExecError::OutOfMemory { location, .. } if location == crate::exec::tensor_store::TRAVELLING), "{refused:?}");
    assert_eq!(be.stats().host_ram_tier_bytes, 0, "nor beside chats");
    be.tensor_store.free_ram = Some((2 * BLOCKS * ROW as usize) as i64);
    let made = run(&mut be, &graph, &plan, &inputs).unwrap();
    assert_eq!(be.readback_device_tensor(&made[BLOCKS]).unwrap(), want);
    drop(chats);
}

/// On a card of `card_mib` with a limit of `limit` bytes, and RAM for so many rows.
fn session(card_mib: u64, limit: u64, rows: usize) -> (AuthorSession, Vec<DeviceTensorId>) {
    let spec = RequestSpec::new(1, OperationId::new("test", "travel"), budget(card_mib));
    let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), spec);
    let inputs = fill(session.backend_mut());
    session.backend_mut().config_mut().oom_limit_bytes = Some(limit);
    session.backend_mut().set_host_ram_tier_budget(varena::PinnedHostBudget::with_limit(rows * ROW as usize));
    (session, inputs)
}

/// What a run makes, and how many rows are in RAM after it.
fn step(session: &mut AuthorSession, graph: &OpGraph, inputs: &[DeviceTensorId]) -> crate::author::AuthorResult<(Vec<Vec<u8>>, u64)> {
    let (bound, device) = bindings(graph, inputs);
    let ran = session.execute_graph_with_bindings(graph, &bound, &device)?.0;
    let mut read = |out: &ValId| session.backend_mut().readback_device_tensor(&ran.device_outputs[out]).unwrap();
    let made = graph.outputs.iter().map(&mut read).collect();
    Ok((made, session.stats().host_ram_tier_bytes / ROW))
}

/// Fails if something goes to RAM that has room on the card, or if a run says that the card is full where RAM is.
#[test]
fn all_of_it_stays_on_the_card_where_a_plan_has_room_beside_it() {
    let [_, graph] = graphs("model");
    let (mut large, inputs) = session(64, 26 << 20, 0);
    let (want, away) = step(&mut large, &graph, &inputs).unwrap();
    assert_eq!(away, 0);
    assert_eq!(step(&mut large, &graph, &inputs).unwrap(), (want.clone(), 0));

    let (mut small, inputs) = session(16, 11 << 20, 2 * BLOCKS);
    let (made, away) = step(&mut small, &graph, &inputs).unwrap();
    assert!(made == want && away > 0 && away % 2 == 0, "{away}");

    let (mut full, inputs) = session(16, 11 << 20, 1);
    let refused = step(&mut full, &graph, &inputs).unwrap_err();
    assert!(refused.lacks_room_on_card() && refused.lacks_ram(), "{refused:?}");
    assert_eq!(full.stats().host_ram_tier_bytes, 0);
}

/// Something idle that has no room in RAM leaves four rows on the card beside the smallest plan. Fails if a run ends once
/// all of its rows turn out not to fit, or if the lack of RAM for what idles ends the blocks' own way.
#[test]
fn blocks_take_their_own_along_where_all_of_it_fits_only_by_the_count() {
    let [_, graph] = graphs("model");
    let want = { let (mut large, inputs) = session(64, 26 << 20, 0); step(&mut large, &graph, &inputs).unwrap().0 };
    let idle = 24 << 20;
    let (mut card, inputs) = session(64, idle + (4 << 20) + 4 * ROW, 4 * BLOCKS);
    let idles = card.import_tensor(TensorDesc::contiguous([idle as usize / 4], DType::F32), &vec![0; idle as usize]).unwrap();
    for _ in 0..2 {
        let (made, away) = step(&mut card, &graph, &inputs).unwrap();
        assert!(made == want && away > 0, "{away}");
    }
    assert!(!card.tensor_store().is_in_host_ram_tier(&idles).unwrap());
    assert!(card.backend_mut().refused_beside.is_some(), "the next picture would try it again");
}

/// What no block has for itself. Fails if a run ends because the smallest plan has no room beside it, though it has with a copy
/// for as long as that is read.
#[test]
fn what_has_no_room_beside_the_smallest_plan_is_copied_in() {
    let [plain, graph] = graphs("model");
    let (mut large, inputs) = session(64, 26 << 20, 0);
    let want = step(&mut large, &graph, &inputs).unwrap().0;
    let held = plain.with_in_place(graph.in_place).with_all_beside();
    assert_eq!((held.travels.len(), held.beside), (0, (BLOCKS as u64) << 21));
    let (mut small, inputs) = session(8, 8 << 20, BLOCKS);
    assert_eq!(step(&mut small, &held, &inputs).unwrap().0, want);
}

/// The count is on the safe side. Fails if one byte too few by it sends a step's inputs to RAM.
#[test]
fn all_of_it_is_tried_on_the_card_where_the_count_lacks_little() {
    let [plain, graph] = graphs("model");
    let graph = plain.with_in_place(graph.in_place).with_room_beside();
    let limit = 5 << 20;
    let (mut card, inputs) = session(64, limit, BLOCKS);
    let want = step(&mut card, &graph, &inputs).unwrap().0;
    let (mut card, inputs) = session(64, limit, BLOCKS);
    let whole = ladder(&graph.clone().with_all_beside());
    let ids = inputs.iter().map(DeviceTensorId::id).collect();
    let kept = card.backend_mut().kept_bytes(&ids, &BTreeSet::new());
    let kept = kept + crate::exec::executor::surviving_bytes(&graph, &bindings(&graph, &inputs).1);
    card.backend_mut().uncounted = limit + 1 - whole.taken(whole.last()) - kept;
    assert_eq!(step(&mut card, &graph, &inputs).unwrap(), (want, 0));
}

/// Fails if a step brings its inputs back from RAM though its blocks can take them along, or sends them there though they
/// have room where they are.
#[test]
fn a_steps_inputs_stay_where_they_are() {
    let [plain, graph] = graphs("model");
    let graph = plain.with_in_place(graph.in_place).with_room_beside();
    // Room for all of them beside the smallest plan.
    let (mut session, inputs) = session(64, 5 << 20, BLOCKS);
    let (want, away) = step(&mut session, &graph, &inputs).unwrap();
    assert_eq!(away, 0);
    session.settle_request_keep_warm(false);
    session.backend_mut().tensor_store.evict_to_host_ram_cpu(&inputs[1]).unwrap();
    assert_eq!(step(&mut session, &graph, &inputs).unwrap(), (want, BLOCKS as u64));
}

/// Fails if what the plan counts already is counted beside it too: then no weight seems to help.
#[test]
fn idle_weights_leave_before_blocks_whose_inputs_are_on_the_card() {
    let ([idle, _], [_, graph]) = (graphs("idle"), graphs("model"));
    let mut be = LiveExecBackend::new(Engine::cpu_with_vram_budget(SmArch::Sm120, 64 << 20));
    be.set_retain_pinned_within_budget(true);
    let inputs = fill(&mut be);
    (0..BLOCKS).for_each(|i| be.insert_weight_f32("idle", format!("{i}"), &vec![1.0; DIM * DIM]));
    for made in run(&mut be, &idle, &plans(&idle)[0], &inputs).unwrap() {
        be.release_tensor(&made).unwrap();
    }
    // Room for the largest plan, the input that goes with no block, and the output of the last one.
    let ladder = ladder(&graph);
    be.config.oom_limit_bytes = Some(ladder.peak(0) + 2 * ROW);
    be.inject_oom_once_at_node = Some(graph.blocks[2].enter_node);
    let (bound, device) = bindings(&graph, &inputs);
    let (_, receipt) = OomStepDownRunner::new().run_bound(&graph, &ladder, &mut be, &bound, &device).unwrap();
    assert_eq!(receipt.winning_tier_index, 0);
    assert!(be.resident_pinned_weight_count() < 2 * BLOCKS);
}

#[test]
fn a_schedule_is_refused_that_reads_an_input_before_or_after_its_slot_has_it() {
    let [_, graph] = graphs("model");
    let plan = plans(&graph).pop().unwrap();
    verify_schedule(&graph, &plan).unwrap();
    let refused = |change: &dyn Fn(&mut Vec<ScheduleOp>)| {
        let mut plan = plan.clone();
        change(&mut plan.schedule);
        verify_schedule(&graph, &plan).unwrap_err()
    };
    let at = |ops: &[ScheduleOp], is: &dyn Fn(&ScheduleOp) -> bool| ops.iter().position(is).unwrap();

    let left_out = refused(&|ops| {
        for op in ops {
            if let ScheduleOp::WeightH2D { inputs, .. } = op {
                inputs.clear();
            }
        }
    });
    assert!(matches!(left_out, CheckError::WeightBindingMismatch { .. }), "{left_out:?}");

    // The slot is free once its weights are read, but not yet its input.
    let freed = refused(&|ops| {
        let reads = |op: &ScheduleOp| matches!(op, ScheduleOp::ComputeNode { input_slices, .. } if input_slices.iter().any(|(val, _)| graph.in_place.contains(val)));
        let (reads, frees) = (at(ops, &reads), at(ops, &|op| matches!(op, ScheduleOp::SignalCopyFree { .. })));
        let free = ops.remove(frees);
        ops.insert(reads, free);
    });
    assert!(matches!(freed, CheckError::UseAfterCopyFree { .. }), "{freed:?}");

    // Each stream's own order is right.
    let early = refused(&|ops| {
        let signal = at(ops, &|op| matches!(op, ScheduleOp::SignalCopyReady { .. }));
        let wait = at(ops, &|op| matches!(op, ScheduleOp::WaitCopyReady { .. }));
        let wait = ops.remove(wait);
        ops.insert(signal, wait);
    });
    assert!(matches!(early, CheckError::WaitBeforeRecord(_)), "{early:?}");
}
