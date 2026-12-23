//! Cancellation during pinned weight reads via pure `#[entrypoint]` + `HostAuthorSession`
//! dispatch (`Owner decision 2026-12-22`: zero `ModelPlugin` / `ModelSession`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use strassen::author::{CheckpointWeightStore, MemoryWeightResolver, Net, OperationRegistry, compile_plan_for};
use strassen::exec::{
    ExecError, HardwareBudget, LiveExecBackend, OomStepDownRunner, TensorDesc, WeightByteSource,
};
use strassen::prelude::{DType, ModelInputs, Request, entrypoint};

use super::*;

struct CancelOnRead {
    cancel: Arc<AtomicBool>,
    reads: AtomicUsize,
}

impl WeightByteSource for CancelOnRead {
    fn load_weight_bytes(&self, _: &str, _: &str) -> std::result::Result<Vec<u8>, ExecError> {
        if self.reads.fetch_add(1, Ordering::Relaxed) == 0 {
            thread::scope(|s| {
                s.spawn(|| self.cancel.store(true, Ordering::Release));
            });
        }
        Ok(1f32.to_le_bytes().to_vec())
    }
}

#[test]
fn entrypoint_cancellation_stops_pinned_reads_and_next_request_runs() {
    exercise_cancellation(LocalRunHarness::new());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an isolated CUDA worker and matching kernel bundle"]
fn entrypoint_cancellation_during_live_cuda_preparation() {
    let engine = strassen::Engine::cuda(strassen::EngineConfig::new()).unwrap();
    exercise_cancellation(LocalRunHarness::new().with_engine(engine));
}

fn exercise_cancellation(mut harness: LocalRunHarness) {
    let source = Arc::new(CancelOnRead {
        cancel: Arc::clone(&harness.cancel),
        reads: AtomicUsize::new(0),
    });
    let mut run_once = |harness: &mut LocalRunHarness| -> Result<()> {
        let ctx = harness.ctx()?;
        let mut backend = LiveExecBackend::new(Arc::clone(ctx.engine()));
        backend.bind_weight_source(Arc::clone(&source) as Arc<dyn WeightByteSource>);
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
        let inputs = std::collections::BTreeMap::from([(graph.inputs[0], 3f32.to_le_bytes().to_vec())]);
        let result = strassen::exec::with_request_cancellation(Arc::clone(ctx.cancellation()), || {
            OomStepDownRunner::run(&graph, &plan, &mut backend, &inputs)
        });
        if ctx.is_cancelled() {
            assert_eq!(
                source.reads.load(Ordering::Relaxed),
                1,
                "read past cancellation"
            );
            assert!(matches!(result, Err(ExecError::Cancelled)));
            assert_eq!(backend.stats().drain_count, 1);
            return Err(ModelError::Cancelled);
        }
        let out = result.unwrap().0;
        assert_eq!(out.outputs[&graph.outputs[0]], 4f32.to_le_bytes());
        Ok(())
    };

    assert!(matches!(run_once(&mut harness), Err(ModelError::Cancelled)));
    harness.cancel = Arc::new(AtomicBool::new(false));
    run_once(&mut harness).unwrap();
    assert_eq!(source.reads.load(Ordering::Relaxed), 3);

    // Also verify HostAuthorSession::run_entrypoint respects ctx cancellation cleanly.
    #[derive(ModelInputs)]
    struct CancelProbe {
        steps: u32,
    }
    #[entrypoint(package = "_/cancel-probe")]
    async fn probe(req: &mut Request<'_>, input: CancelProbe) -> strassen::prelude::Result<u32> {
        req.check_cancelled()?;
        Ok(input.steps)
    }

    let mut reg = OperationRegistry::new();
    reg.register(&PROBE_REGISTRATION).unwrap();
    let store = Arc::new(CheckpointWeightStore::new());
    let mut host = HostAuthorSession::open_cpu(Arc::clone(&harness.engine), store).unwrap();
    harness.cancel.store(true, Ordering::Release);
    let mut ctx = harness.ctx().unwrap();
    let hints = EntrypointPrepareHints::new("probe", json!({ "steps": 2 }));
    let res = host.run_entrypoint(
        &mut ctx,
        &reg,
        "_/cancel-probe",
        "probe",
        Some(PROBE.schema_hash()),
        &hints,
        Default::default(),
    );
    assert!(matches!(res, Err(ModelError::Cancelled)));
    drop(ctx);

    harness.cancel.store(false, Ordering::Release);
    let mut ctx2 = harness.ctx().unwrap();
    let (out, _peak) = host
        .run_entrypoint(
            &mut ctx2,
            &reg,
            "_/cancel-probe",
            "probe",
            Some(PROBE.schema_hash()),
            &hints,
            Default::default(),
        )
        .unwrap();
    assert_eq!(out, json!(2));
}
