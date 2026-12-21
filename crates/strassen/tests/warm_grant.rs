//! Run on a dedicated CUDA device. The test changes its process-local varena ceiling.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use strassen::author::{
    ComputeHost, LocalComputeHost, MemoryWeightResolver, Net, OperationId, RequestSpec,
    compile_plan_for,
};
use strassen::exec::{LiveExecBackend, ResidencyMode, TensorDesc};
use strassen::{DType, Engine, EngineConfig};

#[test]
#[ignore = "requires a dedicated CUDA GPU and matching sidecar"]
fn warm_grant_shrink_with_a_larger_arena() {
    const MIB: usize = 1 << 20;
    const WIDTH: usize = 2048;
    const BLOCKS: usize = 8;
    let engine = Engine::cuda(EngineConfig::new().with_device(0)).unwrap();
    let mgr = varena::GpuMemoryManager::open(0).unwrap();
    let startup = mgr.tracked_resident_bytes();
    let mut backend = LiveExecBackend::new(engine);
    let mut resolver = MemoryWeightResolver::new();
    for i in 0..BLOCKS {
        let key = format!("blocks.{i}.proj.weight");
        resolver.insert_bf16("model", &key, [WIDTH, WIDTH]).unwrap();
        backend.insert_weight_bytes("model", key, vec![0; 2 * WIDTH * WIDTH]);
    }
    let graph = |rows| {
        Net::record(
            &[("x", TensorDesc::contiguous([rows, WIDTH], DType::Bf16))],
            &resolver,
            |net, x| {
                let mut h = x[0];
                for i in 0..BLOCKS {
                    h = net.block(i, "blocks", |b| b.linear("proj", h, WIDTH))?;
                }
                Ok(h)
            },
        )
        .unwrap()
    };
    let (small, large) = (graph(1), graph(8192));
    let spec = |id, cap| {
        RequestSpec::for_limits(id, OperationId::new("fixture", "linear"), cap, Some(cap), 1)
    };
    let generous = spec(1, 1 << 30);
    let mut host = LocalComputeHost::new(generous.clone(), backend);
    let a = host
        .run_graph(
            &small,
            &BTreeMap::from([(small.inputs[0], vec![0; 2 * WIDTH])]),
        )
        .unwrap();
    assert_eq!(a.step_down.winning_mode, ResidencyMode::FullResident);
    assert_eq!(host.backend().resident_pinned_weight_count(), BLOCKS);
    let full = compile_plan_for(&large, host.backend(), &generous.hw_budget).unwrap();
    let full_peak = full.primary().unwrap().peak_total_vram_bytes;
    let tight = spec(2, full_peak - (24 * MIB) as u64);
    let grant = tight.hw_budget.effective_cap_bytes() as usize;
    let overhead = mgr.total_accounted_bytes() - mgr.tracked_resident_bytes();
    let prior = mgr.vram_cap_bytes();
    let reserve = mgr.stats().physical_reserve_bytes;
    mgr.set_vram_cap(Some(grant + overhead + reserve));
    let available = mgr.usable_capacity_bytes();
    eprintln!(
        "physical_grant={grant} usable={available} reserve={reserve} external={overhead} startup={startup} granularity={} before={:?}",
        mgr.granularity(),
        mgr.persistent_stats()
    );
    assert_eq!(available, grant);
    let mut outcomes = Vec::new();
    for (rows, graph) in [(4096, graph(4096)), (8192, large)] {
        let ladder = compile_plan_for(&graph, host.backend(), &tight.hw_budget).unwrap();
        let first = ladder.primary().unwrap();
        let old_bound =
            startup + first.arena.total_arena_bytes as usize + BLOCKS * 2 * WIDTH * WIDTH;
        eprintln!(
            "rows={rows} effective_cap={} old_bound={old_bound} first_peak={} first={:?} reservations={:?}",
            ladder.effective_cap_bytes,
            first.peak_total_vram_bytes,
            first.residency_mode,
            first.vmm_reservations
        );
        host.begin_request(tight.clone());
        let b = host
            .run_graph(
                &graph,
                &BTreeMap::from([(graph.inputs[0], vec![0; 2 * WIDTH * rows])]),
            )
            .unwrap();
        eprintln!(
            "rows={rows} receipt={:?} after={:?}",
            b.step_down,
            mgr.persistent_stats()
        );
        assert_eq!(b.exec.outputs[&graph.outputs[0]].len(), 2 * WIDTH * rows);
        assert!(b.exec.outputs[&graph.outputs[0]].iter().all(|b| *b == 0));
        outcomes.push((
            rows,
            b.step_down,
            first.residency_mode,
            first.peak_total_vram_bytes,
            old_bound,
        ));
    }
    mgr.set_vram_cap(prior);
    for (rows, receipt, mode, peak, old_bound) in outcomes {
        assert!(old_bound > available);
        assert_eq!(receipt.step_downs, 0);
        assert_eq!(receipt.winning_mode, mode);
        assert!(peak as usize + startup <= available);
        if rows == 4096 {
            assert!(matches!(mode, ResidencyMode::PartialResidentPin { .. }));
        }
    }
}
