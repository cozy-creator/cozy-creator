use super::*;
use crate::author::MemoryWeightResolver;

fn spec() -> RequestSpec {
    RequestSpec::new(
        17,
        OperationId::new("example", "test"),
        HardwareBudget {
            usable_vram_bytes: 16 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 24.,
            steps: 1,
            block_compute_ms_hint: 1.,
        },
    )
}

#[test]
fn request_borrows_the_original_input_until_execution_finishes() {
    struct Probe(RequestSpec, usize);
    impl ComputeHost for Probe {
        fn request_spec(&self) -> &RequestSpec {
            &self.0
        }
        fn next_child_id(&mut self) -> u64 {
            unreachable!()
        }
        fn run_graph(
            &mut self,
            graph: &OpGraph,
            inputs: &impl PlanInputs,
        ) -> AuthorResult<ComputeOutcome> {
            let first = inputs.input_bytes(graph.inputs[0]).unwrap();
            assert_eq!(first.as_ptr() as usize, self.1);
            Err(AuthorError::Cancelled)
        }
    }

    let bytes = [1.0f32.to_le_bytes().to_vec()];
    let mut host = Probe(spec(), bytes[0].as_ptr() as usize);
    let mut request = Request::new(&mut host);
    let result = request.compute(
        &[("x", TensorDesc::contiguous(vec![1], DType::F32))],
        &bytes,
        &MemoryWeightResolver::new(),
        |net, inputs| net.scale(inputs[0], 2.0),
    );
    assert!(matches!(result, Err(AuthorError::Cancelled)));
}

#[test]
fn one_recording_replays_fresh_inputs_and_retains_result_aliases() {
    let cancel = Arc::new(AtomicBool::new(false));
    let mut host = LocalComputeHost::new(
        spec().with_cancel(Arc::clone(&cancel)),
        crate::exec::CpuRefBackend::new(),
    );
    let mut req = Request::new(&mut host);
    let mut calls = 0usize;
    let mut pass = req
        .record(
            &[("x", TensorDesc::contiguous(vec![1, 2], DType::F32))],
            &MemoryWeightResolver::new(),
            |net, inputs| {
                calls += 1;
                let twice = net.scale(inputs[0], 2.)?;
                let neg = net.scale(inputs[0], -1.)?;
                Ok(vec![neg, twice, neg])
            },
        )
        .unwrap();
    for (x, expected_hit) in [(3.0_f32, false), (-7.0_f32, true)] {
        let data = encode_f32_slice(&[x, -x], DType::F32).unwrap();
        let out = pass.run(&[data.as_slice()]).unwrap();
        assert_eq!(out.outcome.cache_hit, expected_hit);
        assert_eq!(out.len(), 3);
        assert_eq!(out.outcome.exec.outputs.len(), 2);
        assert_eq!(
            decode_f32_slice(out.get(0).unwrap(), DType::F32).unwrap(),
            [-x, x]
        );
        assert_eq!(
            decode_f32_slice(out.get(1).unwrap(), DType::F32).unwrap(),
            [2. * x, -2. * x]
        );
        assert!(std::ptr::eq(out.get(0).unwrap(), out.get(2).unwrap()));
        assert!(out.get(3).is_none());
    }
    assert_eq!(calls, 1);
    assert!(matches!(
        pass.run(&[[0u8; 8], [0u8; 8]]),
        Err(AuthorError::InvalidOp { .. })
    ));
    cancel.store(true, Ordering::Release);
    assert!(matches!(pass.run(&[[0u8; 8]]), Err(AuthorError::Cancelled)));
    assert_eq!(host.backend().prepare_count(), 2);
}
