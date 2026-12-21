//! Host-owned execution session (`AuthorSession`), opaque compiled executable
//! (`CompiledForward`), and read-only execution receipt (`ExecReceipt`) (`cr-432`, `cr-434` §9).
//!
//! Ordinary model code NEVER constructs an `AuthorSession` or touches `CudaExecBackend` or
//! `HardwareBudget` — workers own `AuthorSession` behind [`crate::author::Request`] and
//! [`ComputeHost`], keyed strictly by structural [`GraphFingerprint`] + active grant + target.
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use serde::{Deserialize, Serialize};

use crate::author::net::{AuthorError, AuthorResult};
use crate::author::pipeline::{ComputeHost, ComputeOutcome, RequestSpec, compile_plan_for};
use crate::author::weights::{AdapterOverlay, CheckpointWeightStore};
use crate::exec::cuda_backend::{CudaExecBackend, LiveBackendConfig, LiveBackendStats};
use crate::exec::executor::{ExecBackend, ExecOutput, OomStepDownRunner, StepDownReceipt};
use crate::exec::graph::{GraphFingerprint, OpGraph, TensorDesc, ValId};
use crate::exec::kernels::ExecTarget;
use crate::exec::planner::{HardwareBudget, PlanLadder, ResidencyMode};
use crate::v1::engine::Engine;

/// Read-only execution target summary recorded on a [`CompiledForward`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TargetInfo {
    pub exec_target: ExecTarget,
    pub is_cuda: bool,
    pub cuda_graphs_enabled: bool,
}

impl TargetInfo {
    pub(crate) fn from_backend(b: &CudaExecBackend) -> Self {
        Self {
            exec_target: b.target(),
            is_cuda: b.engine().is_cuda(),
            cuda_graphs_enabled: b.config().enable_cuda_graphs && b.engine().is_cuda(),
        }
    }
}

/// Immutable host-internal compiled executable (never exposes raw [`PlanLadder`] or mutable backend).
#[derive(Debug, Clone)]
pub struct CompiledForward {
    pub(crate) graph: OpGraph,
    pub(crate) ladder: PlanLadder,
    target: TargetInfo,
}

impl CompiledForward {
    #[inline] pub fn fingerprint(&self) -> GraphFingerprint { self.graph.fingerprint }
    #[inline] pub fn target(&self) -> TargetInfo { self.target }
    #[inline] pub fn primary_mode(&self) -> Option<ResidencyMode> { self.ladder.primary().map(|p| p.residency_mode) }
    pub fn input_names(&self) -> Vec<&str> {
        self.graph.inputs.iter().filter_map(|id| self.graph.values.get(id.index()).map(|v| v.name.as_str())).collect()
    }
    pub fn output_descs(&self) -> Vec<&TensorDesc> {
        self.graph.outputs.iter().filter_map(|id| self.graph.value_desc(*id)).collect()
    }
}

/// Read-only telemetry receipt emitted after execution (`cr-434` §2 / §10).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecReceipt {
    pub graph_fingerprint: GraphFingerprint,
    pub winning_mode: ResidencyMode,
    pub step_downs: usize,
    pub allocations_during_run: u64,
    pub pinned_bytes_uploaded_last_run: u64,
    pub streamed_bytes_h2d_last_run: u64,
    pub cache_hit: bool,
    pub step_down: StepDownReceipt,
}

#[inline]
fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 { 0 } else if v.is_nan() { 0x7ff8_0000_0000_0000 } else { v.to_bits() }
}

/// Structural executable cache key (`cr-434` §6): keyed strictly by recorded [`GraphFingerprint`],
/// active grant [`HardwareBudget`], and execution target — never by caller salt or input shape alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ExecutableKey {
    fingerprint: GraphFingerprint,
    usable_vram_bytes: u64,
    vram_cap_bytes: Option<u64>,
    pcie_h2d_gbps_bits: u64,
    steps: usize,
    block_compute_ms_hint_bits: u64,
    target: TargetInfo,
}

impl ExecutableKey {
    fn new(fingerprint: GraphFingerprint, b: &HardwareBudget, target: TargetInfo) -> Self {
        Self {
            fingerprint,
            usable_vram_bytes: b.usable_vram_bytes,
            vram_cap_bytes: b.vram_cap_bytes,
            pcie_h2d_gbps_bits: canonical_f64_bits(b.pcie_h2d_gbps),
            steps: b.steps,
            block_compute_ms_hint_bits: canonical_f64_bits(b.block_compute_ms_hint),
            target,
        }
    }
}

/// Worker/host-owned execution session backing [`ComputeHost`] and [`crate::author::Request`].
///
/// Reconciles plan caching, `#5332` weight rebind invalidation, and `OomStepDownRunner` recovery
/// into a single host authority without exposing `Engine`, `CudaExecBackend`, or `HardwareBudget`
/// to ordinary model code.
pub struct AuthorSession {
    backend: CudaExecBackend,
    spec: RequestSpec,
    weights: Option<Arc<CheckpointWeightStore>>,
    bound_store_revision: u64,
    bound_adapter_digest: u64,
    plan_cache: HashMap<ExecutableKey, Arc<CompiledForward>>,
    plan_cache_hits: u64,
    plan_cache_misses: u64,
    next_child_seq: u64,
}

impl AuthorSession {
    pub fn new(engine: Arc<Engine>, spec: RequestSpec) -> Self {
        Self::with_config(engine, LiveBackendConfig::default(), spec)
    }

    pub fn with_config(engine: Arc<Engine>, config: LiveBackendConfig, spec: RequestSpec) -> Self {
        Self {
            backend: CudaExecBackend::with_config(engine, config),
            spec,
            weights: None,
            bound_store_revision: 0,
            bound_adapter_digest: 0,
            plan_cache: HashMap::new(),
            plan_cache_hits: 0,
            plan_cache_misses: 0,
            next_child_seq: 1,
        }
    }

    /// Rebind request grant and cancellation scope before admitting a new request (`cr-434` §9).
    pub fn set_request_spec(&mut self, spec: RequestSpec) {
        self.spec = spec;
        self.next_child_seq = 1;
    }

    #[inline] pub fn target(&self) -> TargetInfo { TargetInfo::from_backend(&self.backend) }
    #[inline] pub fn stats(&self) -> &LiveBackendStats { self.backend.stats() }
    #[inline] pub fn weights(&self) -> Option<&Arc<CheckpointWeightStore>> { self.weights.as_ref() }
    #[inline] pub fn cached_plan_count(&self) -> usize { self.plan_cache.len() }
    #[inline] pub fn plan_cache_hits(&self) -> u64 { self.plan_cache_hits }
    #[inline] pub fn plan_cache_misses(&self) -> u64 { self.plan_cache_misses }
    pub fn clear_plan_cache(&mut self) { self.plan_cache.clear(); }

    /// Bind or rebind a [`CheckpointWeightStore`], honoring `#5332` weight invalidation on
    /// [`CudaExecBackend::bind_weight_source`] so updated weights/adapters reload cleanly.
    pub fn rebind_weights(&mut self, store: Arc<CheckpointWeightStore>) {
        let same = self.weights.as_ref().is_some_and(|p| Arc::ptr_eq(p, &store));
        let (rev, digest) = (store.revision(), store.adapter_digest());
        if !same || rev != self.bound_store_revision { self.plan_cache.clear(); }
        let cloned = Arc::clone(&store);
        self.backend.bind_weight_source(cloned);
        self.bound_store_revision = rev;
        self.bound_adapter_digest = digest;
        self.weights = Some(store);
    }

    pub fn set_adapters(&mut self, overlay: impl Into<AdapterOverlay>) -> AuthorResult<u64> {
        let store = self.require_store("set_adapters")?;
        let digest = store.set_adapters(overlay)?;
        self.rebind_weights(store);
        Ok(digest)
    }

    pub fn push_adapter(&mut self, name: impl Into<String>, overlay: impl Into<AdapterOverlay>) -> AuthorResult<u64> {
        let store = self.require_store("push_adapter")?;
        let digest = store.push_adapter(name, overlay)?;
        self.rebind_weights(store);
        Ok(digest)
    }

    pub fn remove_adapter(&mut self, name: &str) -> AuthorResult<(bool, u64)> {
        let store = self.require_store("remove_adapter")?;
        let res = store.remove_adapter(name);
        self.rebind_weights(store);
        Ok(res)
    }

    /// Drain in-flight work and release ephemeral arena and staging buffers.
    pub fn drain_ephemeral(&mut self) { self.backend.drain_and_release_ephemeral(); }

    fn require_store(&self, op: &str) -> AuthorResult<Arc<CheckpointWeightStore>> {
        self.weights.as_ref().map(Arc::clone).ok_or_else(|| AuthorError::InvalidOp {
            op: format!("AuthorSession::{op}"),
            detail: "no CheckpointWeightStore bound".into(),
        })
    }

    fn sync_store_if_mutated(&mut self) {
        if let Some(store) = self.weights.as_ref()
            && (store.adapter_digest() != self.bound_adapter_digest || store.revision() != self.bound_store_revision)
        {
            let store = Arc::clone(store);
            self.rebind_weights(store);
        }
    }

    /// Compile (or reuse cached) executable by recorded [`GraphFingerprint`] + active grant + target,
    /// then execute through [`OomStepDownRunner`].
    pub fn execute_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> AuthorResult<(ExecOutput, ExecReceipt)> {
        if self.spec.cancel.load(Ordering::Acquire) { return Err(AuthorError::Cancelled); }
        self.sync_store_if_mutated();
        let target = self.target();
        let key = ExecutableKey::new(graph.fingerprint, &self.spec.hw_budget, target);
        let (compiled, cache_hit) = if let Some(hit) = self.plan_cache.get(&key) {
            self.plan_cache_hits = self.plan_cache_hits.saturating_add(1);
            (Arc::clone(hit), true)
        } else {
            let ladder = compile_plan_for(graph, &self.backend, &self.spec.hw_budget)?;
            let c = Arc::new(CompiledForward { graph: graph.clone(), ladder, target });
            self.plan_cache.insert(key, Arc::clone(&c));
            self.plan_cache_misses = self.plan_cache_misses.saturating_add(1);
            (c, false)
        };
        let (exec_out, step_down) = OomStepDownRunner::run(&compiled.graph, &compiled.ladder, &mut self.backend, inputs)?;
        let st = self.backend.stats();
        let receipt = ExecReceipt {
            graph_fingerprint: compiled.graph.fingerprint,
            winning_mode: step_down.winning_mode,
            step_downs: step_down.step_downs,
            allocations_during_run: exec_out.allocations_during_run,
            pinned_bytes_uploaded_last_run: st.pinned_bytes_uploaded_last_run,
            streamed_bytes_h2d_last_run: st.streamed_bytes_h2d_last_run,
            cache_hit,
            step_down,
        };
        Ok((exec_out, receipt))
    }
}

impl ComputeHost for AuthorSession {
    fn request_spec(&self) -> &RequestSpec { &self.spec }

    fn next_child_id(&mut self) -> u64 {
        let id = self.spec.request_id.saturating_mul(1000).saturating_add(self.next_child_seq);
        self.next_child_seq = self.next_child_seq.saturating_add(1);
        id
    }

    fn run_graph(&mut self, graph: &OpGraph, inputs: &BTreeMap<ValId, Vec<u8>>) -> AuthorResult<ComputeOutcome> {
        let (exec, receipt) = self.execute_graph(graph, inputs)?;
        Ok(ComputeOutcome {
            exec,
            step_down: receipt.step_down,
            graph_fingerprint: receipt.graph_fingerprint,
            cache_hit: receipt.cache_hit,
        })
    }
}
