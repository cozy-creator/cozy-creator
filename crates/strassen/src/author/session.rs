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
use crate::exec::executor::{
    ExecBackend, ExecError, ExecOutput, OomStepDownRunner, StepDownAttempt, StepDownOutcome,
    StepDownReceipt,
};
use crate::exec::graph::{GraphFingerprint, OpGraph, TensorDesc, ValId};
use crate::exec::kernels::ExecTarget;
use crate::exec::planner::{HardwareBudget, PlanLadder, ResidencyMode};
use crate::exec::tensor_store::{
    BoundExecOutput, DeviceTensorId, DeviceTensorStore, ExecInput, ExecOutputBinding,
    SliceUndoRegion, StateSlot, StateSlotId,
};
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
    #[inline]
    pub fn fingerprint(&self) -> GraphFingerprint {
        self.graph.fingerprint
    }
    #[inline]
    pub fn target(&self) -> TargetInfo {
        self.target
    }
    #[inline]
    pub fn primary_mode(&self) -> Option<ResidencyMode> {
        self.ladder.primary().map(|p| p.residency_mode)
    }
    pub fn input_names(&self) -> Vec<&str> {
        self.graph
            .inputs
            .iter()
            .filter_map(|id| self.graph.values.get(id.index()).map(|v| v.name.as_str()))
            .collect()
    }
    pub fn output_descs(&self) -> Vec<&TensorDesc> {
        self.graph
            .outputs
            .iter()
            .filter_map(|id| self.graph.value_desc(*id))
            .collect()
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
    if v == 0.0 {
        0
    } else if v.is_nan() {
        0x7ff8_0000_0000_0000
    } else {
        v.to_bits()
    }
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
        Self::with_backend(CudaExecBackend::with_config(engine, config), spec)
    }

    /// Construct an [`AuthorSession`] wrapping a pre-configured [`CudaExecBackend`]
    /// (for example one constructed with `LiveExecBackend::with_config_cuda`, attached
    /// `ProcessGroup`, `PinnedDmaConfig`, and `CostProfileStore`).
    pub fn with_backend(backend: CudaExecBackend, spec: RequestSpec) -> Self {
        Self {
            backend,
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

    #[inline]
    pub fn target(&self) -> TargetInfo {
        TargetInfo::from_backend(&self.backend)
    }
    #[inline]
    pub fn stats(&self) -> &LiveBackendStats {
        self.backend.stats()
    }
    #[inline]
    pub fn backend(&self) -> &CudaExecBackend {
        &self.backend
    }
    #[inline]
    pub fn backend_mut(&mut self) -> &mut CudaExecBackend {
        &mut self.backend
    }
    #[inline]
    pub fn tensor_store(&self) -> &DeviceTensorStore {
        self.backend.tensor_store()
    }
    #[inline]
    pub fn weights(&self) -> Option<&Arc<CheckpointWeightStore>> {
        self.weights.as_ref()
    }
    #[inline]
    pub fn cached_plan_count(&self) -> usize {
        self.plan_cache.len()
    }
    #[inline]
    pub fn plan_cache_hits(&self) -> u64 {
        self.plan_cache_hits
    }
    #[inline]
    pub fn plan_cache_misses(&self) -> u64 {
        self.plan_cache_misses
    }
    pub fn clear_plan_cache(&mut self) {
        self.plan_cache.clear();
    }

    pub fn import_tensor(
        &mut self,
        desc: TensorDesc,
        bytes: &[u8],
    ) -> AuthorResult<DeviceTensorId> {
        Ok(self.backend.import_tensor(desc, bytes)?)
    }

    pub fn readback_tensor(&mut self, handle: &DeviceTensorId) -> AuthorResult<Vec<u8>> {
        Ok(self.backend.readback_tensor(handle)?)
    }

    pub fn retain_tensor(&mut self, handle: &DeviceTensorId) -> AuthorResult<usize> {
        Ok(self.backend.retain_tensor(handle)?)
    }

    pub fn release_tensor(&mut self, handle: &DeviceTensorId) -> AuthorResult<usize> {
        Ok(self.backend.release_tensor(handle)?)
    }

    pub fn spill_tensor(&mut self, handle: &DeviceTensorId) -> AuthorResult<u64> {
        Ok(self.backend.spill_tensor(handle)?)
    }

    pub fn invalidate_tensor_generation(&mut self) -> u64 {
        self.backend.invalidate_tensor_generation()
    }

    pub fn create_state(&mut self, initial: DeviceTensorId) -> AuthorResult<StateSlotId> {
        Ok(self.backend.create_state(initial)?)
    }

    pub fn state_slot(&self, slot_id: StateSlotId) -> AuthorResult<StateSlot> {
        Ok(self.backend.state_slot(slot_id)?)
    }

    pub fn commit_state(
        &mut self,
        slot_id: StateSlotId,
        next: DeviceTensorId,
    ) -> AuthorResult<StateSlot> {
        Ok(self.backend.commit_state(slot_id, next)?)
    }

    pub fn commit_state_group(
        &mut self,
        updates: &[(StateSlotId, u64, DeviceTensorId)],
        optional_output: Option<DeviceTensorId>,
    ) -> AuthorResult<Vec<StateSlot>> {
        Ok(self.backend.commit_state_group(updates, optional_output)?)
    }

    pub fn in_place_write_slice(
        &mut self,
        slot_id: StateSlotId,
        expected_version: u64,
        update: &DeviceTensorId,
        axis_starts: &[usize],
        max_unaliased_refs: usize,
    ) -> AuthorResult<Option<SliceUndoRegion>> {
        Ok(self.backend.in_place_write_slice(
            slot_id,
            expected_version,
            update,
            axis_starts,
            max_unaliased_refs,
        )?)
    }

    pub fn restore_undo_region(&mut self, undo: SliceUndoRegion) -> AuthorResult<()> {
        Ok(self.backend.restore_undo_region(undo)?)
    }

    pub fn abort_state(
        &mut self,
        slot_id: StateSlotId,
        tentative_outputs: &[DeviceTensorId],
    ) -> AuthorResult<StateSlot> {
        Ok(self.backend.abort_state(slot_id, tentative_outputs)?)
    }

    pub fn drop_state(&mut self, slot_id: StateSlotId) -> AuthorResult<()> {
        Ok(self.backend.drop_state(slot_id)?)
    }

    /// Bind or rebind a [`CheckpointWeightStore`], honoring `#5332` weight invalidation on
    /// [`CudaExecBackend::bind_weight_source`] so updated weights/adapters reload cleanly.
    pub fn rebind_weights(&mut self, store: Arc<CheckpointWeightStore>) {
        let same = self
            .weights
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(p, &store));
        let (rev, digest) = (store.revision(), store.adapter_digest());
        if !same || rev != self.bound_store_revision {
            self.plan_cache.clear();
        }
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

    pub fn push_adapter(
        &mut self,
        name: impl Into<String>,
        overlay: impl Into<AdapterOverlay>,
    ) -> AuthorResult<u64> {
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

    /// Drain in-flight work and release ephemeral arena and staging buffers (also evicts pinned weights).
    pub fn drain_ephemeral(&mut self) {
        self.backend.drain_and_release_ephemeral();
    }

    /// Drain in-flight work and release ephemeral arena/staging/prefetch buffers while keeping
    /// shared immutable pinned weights warm (`cr-434` §6 rule 6).
    pub fn drain_ephemeral_keep_pinned(&mut self) {
        self.backend.drain_ephemeral_keep_pinned();
    }

    fn require_store(&self, op: &str) -> AuthorResult<Arc<CheckpointWeightStore>> {
        self.weights
            .as_ref()
            .map(Arc::clone)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: format!("AuthorSession::{op}"),
                detail: "no CheckpointWeightStore bound".into(),
            })
    }

    fn sync_store_if_mutated(&mut self) {
        if let Some(store) = self.weights.as_ref()
            && (store.adapter_digest() != self.bound_adapter_digest
                || store.revision() != self.bound_store_revision)
        {
            let store = Arc::clone(store);
            self.rebind_weights(store);
        }
    }

    fn resolve_compiled(&mut self, graph: &OpGraph) -> AuthorResult<(Arc<CompiledForward>, bool)> {
        if self.spec.cancel.load(Ordering::Acquire) {
            return Err(AuthorError::Cancelled);
        }
        self.sync_store_if_mutated();
        let target = self.target();
        let key = ExecutableKey::new(graph.fingerprint, &self.spec.hw_budget, target);
        if let Some(hit) = self.plan_cache.get(&key) {
            self.plan_cache_hits = self.plan_cache_hits.saturating_add(1);
            Ok((Arc::clone(hit), true))
        } else {
            let ladder = compile_plan_for(graph, &self.backend, &self.spec.hw_budget)?;
            let c = Arc::new(CompiledForward {
                graph: graph.clone(),
                ladder,
                target,
            });
            self.plan_cache.insert(key, Arc::clone(&c));
            self.plan_cache_misses = self.plan_cache_misses.saturating_add(1);
            Ok((c, false))
        }
    }

    /// Compile (or reuse cached) executable by recorded [`GraphFingerprint`] + active grant + target,
    /// then execute through [`OomStepDownRunner`].
    pub fn execute_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> AuthorResult<(ExecOutput, ExecReceipt)> {
        let (compiled, cache_hit) = self.resolve_compiled(graph)?;
        let (exec_out, step_down) =
            OomStepDownRunner::run(&compiled.graph, &compiled.ladder, &mut self.backend, inputs)?;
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

    /// Compile (or reuse cached) executable by recorded [`GraphFingerprint`] + active grant + target,
    /// then execute with mixed host/device [`ExecInput`]s and [`ExecOutputBinding`]s through
    /// [`CudaExecBackend::execute_plan_with_bindings`] (preserving CUDA Graph capture/replay,
    /// per-block streaming CUDA graphlets, zero host round-trips, and OOM step-down recovery).
    pub fn execute_graph_with_bindings(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
    ) -> AuthorResult<(BoundExecOutput, ExecReceipt)> {
        let (compiled, cache_hit) = self.resolve_compiled(graph)?;
        let mut attempts = Vec::with_capacity(compiled.ladder.plans.len());
        let mut last_oom = String::from("empty plan ladder");

        for (tier_index, plan) in compiled.ladder.plans.iter().enumerate() {
            match self.backend.execute_plan_with_bindings(
                &compiled.graph,
                plan,
                inputs,
                output_bindings,
            ) {
                Ok(bound_out) => {
                    attempts.push(StepDownAttempt {
                        tier_index,
                        residency_mode: plan.residency_mode,
                        peak_total_vram_bytes: plan.peak_total_vram_bytes,
                        outcome: StepDownOutcome::Succeeded,
                    });
                    let step_down = StepDownReceipt {
                        winning_tier_index: tier_index,
                        winning_mode: plan.residency_mode,
                        step_downs: tier_index,
                        attempts,
                    };
                    let st = self.backend.stats();
                    let receipt = ExecReceipt {
                        graph_fingerprint: compiled.graph.fingerprint,
                        winning_mode: step_down.winning_mode,
                        step_downs: step_down.step_downs,
                        allocations_during_run: bound_out.allocations_during_run,
                        pinned_bytes_uploaded_last_run: st.pinned_bytes_uploaded_last_run,
                        streamed_bytes_h2d_last_run: st.streamed_bytes_h2d_last_run,
                        cache_hit,
                        step_down,
                    };
                    return Ok((bound_out, receipt));
                }
                Err(ExecError::OutOfMemory {
                    location,
                    requested_bytes,
                    available_bytes,
                }) => {
                    let reason = format!(
                        "OOM at {location} (requested {requested_bytes} B > available {available_bytes} B)"
                    );
                    last_oom = reason.clone();
                    attempts.push(StepDownAttempt {
                        tier_index,
                        residency_mode: plan.residency_mode,
                        peak_total_vram_bytes: plan.peak_total_vram_bytes,
                        outcome: StepDownOutcome::OutOfMemory { reason },
                    });
                    self.backend.drain_and_release_ephemeral();
                }
                Err(non_oom) => {
                    self.backend.drain_ephemeral_keep_pinned();
                    return Err(non_oom.into());
                }
            }
        }

        Err(ExecError::LadderExhausted {
            attempted: attempts.len(),
            last_error: last_oom,
        }
        .into())
    }
}

impl ComputeHost for AuthorSession {
    fn request_spec(&self) -> &RequestSpec {
        &self.spec
    }

    fn next_child_id(&mut self) -> u64 {
        let id = self
            .spec
            .request_id
            .saturating_mul(1000)
            .saturating_add(self.next_child_seq);
        self.next_child_seq = self.next_child_seq.saturating_add(1);
        id
    }

    fn run_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> AuthorResult<ComputeOutcome> {
        let (exec, receipt) = self.execute_graph(graph, inputs)?;
        Ok(ComputeOutcome {
            exec,
            step_down: receipt.step_down,
            graph_fingerprint: receipt.graph_fingerprint,
            cache_hit: receipt.cache_hit,
        })
    }
}
