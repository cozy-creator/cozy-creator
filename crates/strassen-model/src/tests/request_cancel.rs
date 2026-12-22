//! The same object-safe dispatch as the worker, down to a real live backend.
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::*;
use strassen::author::{MemoryWeightResolver, Net, compile_plan_for};
use strassen::exec::{
    ExecError, HardwareBudget, LiveExecBackend, OomStepDownRunner, TensorDesc, WeightByteSource,
};

struct CancelOnRead {
    cancel: Arc<AtomicBool>,
    reads: AtomicUsize,
}

impl WeightByteSource for CancelOnRead {
    fn load_weight_bytes(&self, _: &str, _: &str) -> std::result::Result<Vec<u8>, ExecError> {
        if self.reads.fetch_add(1, Ordering::Relaxed) == 0 {
            // Simulate the IPC reader receiving Cancel while the first payload is in flight.
            thread::scope(|s| {
                s.spawn(|| self.cancel.store(true, Ordering::Release));
            });
        }
        Ok(1f32.to_le_bytes().to_vec())
    }
}

struct WeightedPlugin(Arc<CancelOnRead>);

impl ModelPlugin for WeightedPlugin {
    type Inputs = DummyInputs;

    fn spec(&self) -> &'static ModelSpec {
        &DUMMY_SPEC
    }

    fn run(&self, ctx: &mut RunCtx<'_>, _: Self::Inputs) -> Result<ModelOutput> {
        let mut backend = LiveExecBackend::new(Arc::clone(ctx.engine()));
        backend.bind_weight_source(self.0.clone());
        let mut weights = MemoryWeightResolver::new();
        weights.insert_f32("model", "proj.weight", [1, 1]).unwrap();
        weights.insert_f32("model", "proj.bias", [1]).unwrap();
        let graph = Net::record(
            &[("x", TensorDesc::contiguous([1, 1], DType::F32))],
            &weights,
            |net, inputs| net.linear_bias("proj", inputs[0], 1),
        )
        .unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 128 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 10.0,
            steps: 1,
            block_compute_ms_hint: 0.1,
        };
        let plan = compile_plan_for(&graph, &backend, &budget).unwrap();
        let inputs = BTreeMap::from([(graph.inputs[0], 3f32.to_le_bytes().to_vec())]);
        let result = OomStepDownRunner::run(&graph, &plan, &mut backend, &inputs);
        if ctx.is_cancelled() {
            assert_eq!(
                self.0.reads.load(Ordering::Relaxed),
                1,
                "read past cancellation"
            );
            assert!(matches!(result, Err(ExecError::Cancelled)));
            assert_eq!(backend.stats().drain_count, 1);
            return Err(ModelError::Cancelled);
        }
        let out = result.unwrap().0;
        assert_eq!(out.outputs[&graph.outputs[0]], 4f32.to_le_bytes());
        Ok(ModelOutput::Image(ImageArtifact {
            id: "control".into(),
            format: ImageFormat::Png,
            width: 1,
            height: 1,
            seed: None,
            prompt: None,
            byte_len: 0,
            sha256: None,
        }))
    }
}

#[test]
fn erased_worker_cancellation_stops_pinned_reads_and_next_request_runs() {
    exercise_cancellation(LocalRunHarness::new());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an isolated CUDA worker and matching kernel bundle"]
fn erased_worker_cancellation_during_live_cuda_preparation() {
    let engine = strassen::Engine::cuda(strassen::EngineConfig::new()).unwrap();
    exercise_cancellation(LocalRunHarness::new().with_engine(engine));
}

fn exercise_cancellation(mut harness: LocalRunHarness) {
    let source = Arc::new(CancelOnRead {
        cancel: Arc::clone(&harness.cancel),
        reads: AtomicUsize::new(0),
    });
    let plugin: &dyn ErasedModelPlugin = &WeightedPlugin(Arc::clone(&source));
    let input = json!({"prompt":"test", "seed":42, "steps":1});
    let result = plugin.run_wire(&mut harness.ctx().unwrap(), "generate", input.clone());
    assert!(matches!(result, Err(ModelError::Cancelled)));
    harness.cancel = Arc::new(AtomicBool::new(false));
    plugin
        .run_wire(&mut harness.ctx().unwrap(), "generate", input)
        .unwrap();
    assert_eq!(source.reads.load(Ordering::Relaxed), 3);
}
