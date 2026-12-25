//! What only one block reads or leaves goes where its weights go ([`OpGraph::travels`]).
use super::*;
use crate::SmArch;
use crate::exec::check::{CheckError, verify_schedule};
use crate::exec::graph::{GraphBuilder, PrecisionReq};
use crate::exec::{HardwareBudget, compile_plan_ladder};

const BLOCKS: usize = 5;
const DIM: usize = 64;
const ROW: u64 = 4 * DIM as u64;
const WEIGHT: u64 = ROW * DIM as u64;

/// Blocks that each read a tensor of their own and leave one, without and with `travels`.
fn graphs() -> [OpGraph; 2] {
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
        let weight = WeightRef::new("model", format!("{i}"), WEIGHT, WeightEncoding::F32);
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

/// From all blocks on the card to one slot for all.
fn plans(graph: &OpGraph) -> Vec<CompiledPlan> {
    let budget = HardwareBudget {
        usable_vram_bytes: 64 << 20,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let ladder = compile_plan_ladder(graph, ExecTarget::CpuRef, &budget).unwrap();
    ladder.plans().unwrap().into_iter().cloned().collect()
}

fn backend() -> (LiveExecBackend, Vec<DeviceTensorId>) {
    let mut be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
    for i in 0..BLOCKS {
        let weight: Vec<f32> = (0..DIM * DIM).map(|at| ((at * 7 + i) % 11) as f32 / 64.0).collect();
        be.insert_weight_f32("model", format!("{i}"), &weight);
    }
    let row = |i: usize| (0..DIM).flat_map(|at| ((i * at) as f32 / 8.0).to_le_bytes()).collect::<Vec<u8>>();
    let desc = TensorDesc::contiguous([1, DIM], DType::F32);
    let inputs = (0..=BLOCKS).map(|i| be.import_tensor(desc.clone(), &row(i + 1)).unwrap()).collect();
    (be, inputs)
}

fn run(
    be: &mut LiveExecBackend,
    graph: &OpGraph,
    plan: &CompiledPlan,
    inputs: &[DeviceTensorId],
) -> Result<Vec<DeviceTensorId>, ExecError> {
    let bound = graph.inputs.iter().zip(inputs).map(|(&val, tensor)| match graph.in_place.contains(&val) {
        true => (val, ExecInput::DeviceDirect(tensor.clone())),
        false => (val, ExecInput::Device(tensor.clone())),
    });
    let device = graph.outputs.iter().map(|&out| (out, ExecOutputBinding::Device)).collect();
    let ran = be.execute_bound_plan(graph, plan, &bound.collect(), &device, true, false)?;
    assert_eq!(ran.allocations_during_run, 0);
    Ok(graph.outputs.iter().map(|out| ran.device_outputs[out].clone()).collect())
}

#[test]
fn a_blocks_inputs_and_outputs_go_where_its_weights_go() {
    let [plain, graph] = graphs();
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

#[test]
fn without_ram_for_what_leaves_the_card_a_run_ends_and_loses_nothing() {
    let [_, graph] = graphs();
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
    assert!(matches!(refused, ExecError::OutOfMemory { .. }), "{refused:?}");
    be.set_host_ram_tier_budget(varena::PinnedHostBudget::with_limit(2 * BLOCKS * ROW as usize));
    let made = run(&mut be, &graph, &plan, &inputs).unwrap();
    assert_eq!(be.readback_device_tensor(&made[BLOCKS]).unwrap(), want);
}

#[test]
fn a_schedule_is_refused_that_reads_an_input_before_or_after_its_slot_has_it() {
    let [_, graph] = graphs();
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
