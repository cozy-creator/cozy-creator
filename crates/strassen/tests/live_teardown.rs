//! The second engine must still work after the first backend releases its last engine reference.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]

use strassen::author::pipeline::Request;
use strassen::author::{
    LocalComputeHost, MemoryWeightResolver, OperationId, RequestSpec, decode_f32_slice,
    encode_f32_slice,
};
use strassen::engine::{Engine, EngineConfig};
use strassen::exec::graph::DType;
use strassen::exec::{HardwareBudget, LiveExecBackend, TensorDesc};

#[test]
#[ignore = "requires a live CUDA worker and matching kernel bundle"]
fn dropping_the_last_backend_leaves_the_next_engine_usable() {
    for id in 1..=2 {
        let engine = Engine::cuda(EngineConfig::default())
            .unwrap_or_else(|e| panic!("opening engine {id}: {e}"));
        // Transfer the only Arc. Keeping a spare here would hide an early stream teardown.
        let backend = LiveExecBackend::new(engine);
        let budget = HardwareBudget {
            usable_vram_bytes: 256 << 20,
            vram_cap_bytes: Some(256 << 20),
            pcie_h2d_gbps: 12.0,
            steps: 1,
            block_compute_ms_hint: 0.1,
        };
        let spec = RequestSpec::new(id, OperationId::new("test", "add"), budget);
        let mut host = LocalComputeHost::new(spec, backend);
        let x = [1.0, -2.0, 0.0, 3.5];
        let out = Request::new(&mut host)
            .compute(
                &[("x", TensorDesc::contiguous(vec![1, 4], DType::F32))],
                &[encode_f32_slice(&x, DType::F32).unwrap()],
                &MemoryWeightResolver::new(),
                |net, ins| net.add(ins[0], ins[0]),
            )
            .expect("execute CUDA addition");
        let output = out.exec.outputs.values().next().unwrap();
        assert_eq!(
            decode_f32_slice(output, DType::F32).unwrap(),
            [2.0, -4.0, 0.0, 7.0],
        );
    }
}
