use super::*;
use crate::author::MemoryWeightResolver;
use crate::exec::{CpuRefBackend, ExecTarget};

fn spec(id: u64, cap: u64) -> RequestSpec {
    RequestSpec::new(
        id,
        OperationId::new("example", "transform"),
        HardwareBudget {
            usable_vram_bytes: 16 << 20,
            vram_cap_bytes: Some(cap),
            pcie_h2d_gbps: 24.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        },
    )
}

fn run(host: &mut LocalComputeHost<CpuRefBackend>, width: usize) -> AuthorResult<ComputeOutcome> {
    let x = TensorDesc::contiguous(vec![1, width], DType::F32);
    Request::new(host).compute(
        &[("x", x)],
        &[vec![0; width * 4]],
        &MemoryWeightResolver::new(),
        |net, inputs| net.scale(inputs[0], 2.0),
    )
}

#[test]
fn warm_host_rechecks_grant_and_cancellation_before_reusing_the_same_graph() {
    let mut host = LocalComputeHost::new(spec(1, 16 << 20), CpuRefBackend::new());
    assert_eq!(host.backend().target(), ExecTarget::CpuRef);
    assert!(!run(&mut host, 8).unwrap().cache_hit);
    assert!(run(&mut host, 8).unwrap().cache_hit);
    let count = host.backend().prepare_count();
    let cancel = Arc::new(AtomicBool::new(false));
    host.begin_request(spec(2, 1).with_cancel(Arc::clone(&cancel)));
    assert!(matches!(run(&mut host, 8), Err(AuthorError::Plan(_))));
    assert_eq!(count, host.backend().prepare_count());
    cancel.store(true, Ordering::Release);
    assert!(matches!(run(&mut host, 8), Err(AuthorError::Cancelled)));
    host.begin_request(spec(3, 16 << 20));
    assert!(run(&mut host, 8).unwrap().cache_hit);
}

#[test]
fn variable_shapes_bound_metadata_and_keep_a_hot_shape() {
    let mut host = LocalComputeHost::new(spec(1, 16 << 20), CpuRefBackend::new());
    for width in 2..=32 {
        run(&mut host, 1).unwrap();
        run(&mut host, width).unwrap();
    }
    assert_eq!(host.cached_plan_count(), HOT_PLANS);
    assert!(run(&mut host, 1).unwrap().cache_hit);
    assert!(!run(&mut host, 2).unwrap().cache_hit);
}

#[test]
fn permanent_backend_costs_clamp_total_capacity_without_charging_net_grants_again() {
    // A 106 MiB ceiling with 32 MiB reserved for engine-owned scratch.
    let net = 74 << 20;
    for (request, expected) in [(106, 74), (74, 74), (40, 40), (0, 0)] {
        let mut budget = spec(1, request << 20).hw_budget;
        budget.usable_vram_bytes = 106 << 20;
        let adjusted = plan_budget(budget, Some(net));
        assert_eq!(adjusted.effective_cap_bytes(), expected << 20);
        assert_eq!(plan_budget(budget, None), budget);
    }
}
