//! Live CUDA controls. Use the matching sidecar, with no other jobs on the selected device.
use super::*;
use crate::author::{MemoryWeightResolver, Net, compile_plan_for, encode_f32_slice};
use crate::engine::EngineConfig;
use crate::exec::{HardwareBudget, OomStepDownRunner, TensorDesc};

fn graph_and_backend(engine: Arc<Engine>) -> (OpGraph, LiveExecBackend, crate::exec::PlanLadder) {
    let graph = Net::record(
        &[("x", TensorDesc::contiguous([8, 64], DType::F32))],
        &MemoryWeightResolver::new(),
        |net, x| net.add(x[0], x[0]),
    )
    .unwrap();
    let mut be = LiveExecBackend::new(engine);
    be.config_mut().enable_cuda_graphs = true;
    let plans = compile_plan_for(
        &graph,
        &be,
        &HardwareBudget {
            usable_vram_bytes: 256 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 4,
            block_compute_ms_hint: 0.1,
        },
    )
    .unwrap();
    (graph, be, plans)
}

#[test]
#[ignore = "requires a live CUDA worker"]
fn direct_prepare_refuses_unbound_kernel() {
    let engine = Engine::cuda(EngineConfig::default()).unwrap();
    let (graph, mut be, mut plans) = graph_and_backend(engine);
    let plan = &mut plans.plans[0];
    for op in &mut plan.schedule {
        if let ScheduleOp::ComputeNode { kernel_id, .. } = op {
            *kernel_id = "unbound".to_owned();
        }
    }
    assert!(matches!(
        be.prepare(&graph, plan),
        Err(ExecError::KernelRefused { .. })
    ));
    assert_eq!(be.stats().total_device_allocations, 0);
}

#[test]
#[ignore = "requires a live CUDA worker"]
fn capture_pressure_runs_eagerly_without_draining() {
    let engine = Engine::cuda(EngineConfig::new().with_max_graph_slots(1)).unwrap();
    let (graph, mut be, plans) = graph_and_backend(engine.clone());
    let run = |backend: &mut LiveExecBackend, value: f32| {
        let x = encode_f32_slice(&[value; 512], DType::F32).unwrap();
        let inputs = BTreeMap::from([(graph.inputs[0], x)]);
        let (out, receipt) = OomStepDownRunner::run(&graph, &plans, backend, &inputs).unwrap();
        assert_eq!(receipt.winning_tier_index, 0);
        assert_eq!(receipt.step_downs, 0);
        assert_eq!(backend.stats().drain_count, 0);
        let y = &out.outputs[&graph.outputs[0]];
        assert_eq!(
            y,
            &encode_f32_slice(&[2.0 * value; 512], DType::F32).unwrap()
        );
        y.clone()
    };
    be.config_mut().enable_cuda_graphs = false;
    let eager = run(&mut be, 3.0);
    be.config_mut().enable_cuda_graphs = true;
    be.force_capture_oom = true;
    assert_eq!(run(&mut be, 3.0), eager);
    assert_eq!(be.stats().cuda_graph_fallbacks, 1);
    be.force_capture_oom = false;
    assert_eq!(run(&mut be, 3.0), eager);
    run(&mut be, 7.0);
    assert_eq!(be.stats().cuda_graph_captures, 1);
    assert_eq!(be.stats().cuda_graph_replays, 1);

    // Another backend competes for the single occupied, protected slot.
    let (_, mut other, _) = graph_and_backend(engine.clone());
    other.protected_slots.push(0);
    assert_eq!(run(&mut other, 3.0), eager);
    assert_eq!(other.stats().cuda_graph_fallbacks, 1);
    assert_eq!(other.stats().cuda_graph_captures, 0);
    run(&mut be, 11.0);
    assert_eq!(be.stats().cuda_graph_replays, 2);
    eprintln!("capture={:?} exhausted={:?}", be.stats(), other.stats());
}
