//! [`HostNet`]: one network's weights bound to one [`Engine`], for callers outside a job
//! (metrics, detectors, embedders) that want host tensors in and host tensors out.
//!
//! Plans are cached by graph, so repeat calls at one shape only run.

#![forbid(unsafe_code)]

use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use crate::author::host_tensor::{HostTensor, decode_graph_outputs, validate_graph_inputs_map};
use crate::author::net::{AuthorResult, Net, Value, WeightResolver};
use crate::author::pipeline::{
    ComputeHost, ComputeOutcome, LocalComputeHost, OperationId, RequestSpec, compile_plan_for,
};
use crate::author::weights::CheckpointWeightStore;
use crate::engine::Engine;
use crate::exec::{
    CudaExecBackend, ExecBackend, HardwareBudget, LiveBackendStats, OomStepDownRunner, TensorDesc,
    WeightByteSource,
};

/// Assumed VRAM when the engine reports none (CPU).
const FALLBACK_USABLE_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Weights, plans and backend state of one network on one engine.
#[derive(Clone)]
pub struct HostNet {
    engine: Arc<Engine>,
    resolver: Arc<dyn WeightResolver + Send + Sync>,
    source: Arc<dyn WeightByteSource>,
    operation: OperationId,
    host: Arc<Mutex<LocalComputeHost<CudaExecBackend>>>,
}

impl fmt::Debug for HostNet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostNet").field("operation", &self.operation).finish_non_exhaustive()
    }
}

impl HostNet {
    /// Weights held in `store`.
    pub fn new(engine: Arc<Engine>, store: Arc<CheckpointWeightStore>, operation: OperationId) -> Self {
        Self::with_source(engine, Arc::clone(&store) as _, store, operation)
    }

    /// Weights described by `resolver` whose bytes come from `source`.
    pub fn with_source(
        engine: Arc<Engine>,
        resolver: Arc<dyn WeightResolver + Send + Sync>,
        source: Arc<dyn WeightByteSource>,
        operation: OperationId,
    ) -> Self {
        let mut backend = CudaExecBackend::new(Arc::clone(&engine));
        backend.bind_weight_source(Arc::clone(&source));
        let spec = RequestSpec::new(1, operation, budget_for(&engine, None));
        let host = Arc::new(Mutex::new(LocalComputeHost::new(spec, backend)));
        Self { engine, resolver, source, operation, host }
    }

    /// The same weights on `engine`, sharing state when it is already the bound engine.
    pub fn on_engine(&self, engine: Arc<Engine>) -> Self {
        if Arc::ptr_eq(&self.engine, &engine) {
            return self.clone();
        }
        Self::with_source(engine, Arc::clone(&self.resolver), Arc::clone(&self.source), self.operation)
    }

    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    pub fn resolver(&self) -> &dyn WeightResolver {
        self.resolver.as_ref()
    }

    pub fn backend_stats(&self) -> LiveBackendStats {
        self.host.lock().unwrap_or_else(PoisonError::into_inner).backend().stats().clone()
    }

    /// Release activation and staging buffers; weights stay loaded.
    pub fn drain_ephemeral(&self) {
        let mut host = self.host.lock().unwrap_or_else(PoisonError::into_inner);
        host.backend_mut().drain_and_release_ephemeral();
    }

    /// Record `forward` without running it, so a missing or misshapen weight fails at load.
    pub fn check<F>(&self, inputs: &[(&str, TensorDesc)], forward: F) -> AuthorResult<()>
    where
        F: for<'p> FnOnce(&Net<'p>, &[Value<'p>]) -> AuthorResult<Vec<Value<'p>>>,
    {
        Net::record_multi(inputs, self.resolver.as_ref(), forward).map(drop)
    }

    /// Record `forward` over `inputs`, run it, and return its outputs in declared order.
    /// `vram_cap` plans this call under a lower ceiling than the engine's free memory.
    pub fn run<F>(
        &self,
        inputs: &[(&str, &HostTensor)],
        vram_cap: Option<u64>,
        forward: F,
    ) -> AuthorResult<(Vec<HostTensor>, ComputeOutcome)>
    where
        F: for<'p> FnOnce(&Net<'p>, &[Value<'p>]) -> AuthorResult<Vec<Value<'p>>>,
    {
        let descs: Vec<_> = inputs.iter().map(|(name, t)| (*name, t.desc().clone())).collect();
        let graph = Net::record_multi(&descs, self.resolver.as_ref(), forward)?;
        let bytes = validate_graph_inputs_map(&graph, inputs)?;
        let mut host = self.host.lock().unwrap_or_else(PoisonError::into_inner);
        let outcome = if vram_cap.is_some() {
            // The host's plan cache is keyed by graph alone, so a capped plan stays out of it.
            let ladder = compile_plan_for(&graph, host.backend(), &budget_for(&self.engine, vram_cap))?;
            let (exec, step_down) = OomStepDownRunner::run(&graph, &ladder, host.backend_mut(), &bytes)?;
            ComputeOutcome { exec, step_down, graph_fingerprint: graph.fingerprint, cache_hit: false }
        } else {
            host.run_graph(&graph, &bytes)?
        };
        Ok((decode_graph_outputs(&graph, &outcome.exec)?, outcome))
    }
}

fn budget_for(engine: &Engine, vram_cap_bytes: Option<u64>) -> HardwareBudget {
    let usable_vram_bytes = match engine.mem_info() {
        Some((used, total)) if total > used => total - used,
        Some((_, total)) if total > 0 => total,
        _ => FALLBACK_USABLE_BYTES,
    };
    HardwareBudget {
        usable_vram_bytes,
        vram_cap_bytes,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 5.0,
    }
}
