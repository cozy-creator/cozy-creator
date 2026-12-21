//! Real Strassen execution backend (`LiveExecBackend` / `CudaExecBackend`) implementing
//! [`crate::exec::ExecBackend`] for both CPU fallback (`Engine::cpu`) and live CUDA GPU
//! execution (`--features cuda`, `Engine::cuda`).
//!
//! Architecture invariants:
//! - Strictly `#![forbid(unsafe_code)]` — every CUDA allocation, transfer, synchronization event,
//!   kernel launch, and optional CUDA Graph capture routes through Strassen's safe `Engine` and
//!   `cuda_ffi` wrappers (zero raw `cuMemAlloc` calls, zero `unsafe` blocks).
//! - Pre-allocates the planned [`crate::exec::ArenaLayout`] and staging/ring slot buffers once at
//!   `prepare()` (`Preparing -> Ready`), tracking exact device allocations so
//!   `allocations_since_ready() == 0` from `Ready` through `TerminalJoin`.
//! - Keeps `LoopPrefix` / pinned prefix weights resident across denoising steps and warm requests
//!   with **0 B** warm movement (`stats().pinned_bytes_uploaded_last_run == 0`).
//! - Maps `varena` / CUDA out-of-memory failures cleanly to [`ExecError::OutOfMemory`] so
//!   [`crate::exec::OomStepDownRunner`] drains ephemeral state, steps down one residency tier,
//!   and retries deterministically.
//! - Supports optional CUDA Graph capture of verified compute-only (`FullResident`) schedules with
//!   automatic verified eager fallback on the exact same [`CompiledPlan`] if capture declines.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
use crate::exec::check::verify_schedule;
use crate::exec::executor::{ExecBackend, ExecError, ExecOutput, execute_plan};
#[cfg(any(feature = "cuda", test))]
use crate::exec::graph::GraphFingerprint;
use crate::exec::graph::{
    AttentionMask, DType, ElementwiseOp, Layout, NodeId, OpGraph, OpKind, OpNode, SlotId,
    TensorDesc, ValId, WeightEncoding, WeightRef,
};
use crate::exec::kernels::ExecTarget;
use crate::exec::planner::{
    ArenaSlice, CompiledPlan, EventId, ResidencyMode, ScheduleOp, SlotRef,
};
use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use crate::v1::adapter::{f16_bits_to_f32, f32_to_f16_bits};
use crate::v1::engine::Engine;
use crate::Error;

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{CuDevicePtr, DeviceBuf, DeviceMemView, SyncEvent};
#[cfg(feature = "cuda")]
use crate::v1::engine::CudaEngineInner;
#[cfg(any(feature = "cuda", test))]
use crate::v1::engine::{GraphSlotKey, GraphSlotLease};
#[cfg(feature = "cuda")]
use crate::v1::graph::CaptureSegmentError;

/// Canonical alias emphasizing CUDA GPU execution support on [`LiveExecBackend`].
pub type CudaExecBackend = LiveExecBackend;

/// Optional host-byte provider bound to [`LiveExecBackend`] (e.g., TensorFS checkpoint reader or
/// shared in-memory weight store) so weights need not be duplicated per backend instance.
pub trait WeightByteSource: Send + Sync {
    /// Load raw encoded weight bytes for `(slot, key)`.
    fn load_weight_bytes(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError>;
}

/// Runtime configuration for [`LiveExecBackend`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveBackendConfig {
    /// Enable CUDA Graph capture/replay for verified compute-only (`FullResident`) plans when
    /// running on a live CUDA [`Engine`]. Declining captures seamlessly fall back to verified
    /// eager execution on the exact same [`CompiledPlan`].
    pub enable_cuda_graphs: bool,
    /// Optional simulated VRAM ceiling (bytes) checked during `prepare()` to test hybrid OOM
    /// step-down deterministically on CPU or under synthetic pressure.
    pub oom_limit_bytes: Option<u64>,
}

/// Execution, residency, transfer, and graph-capture telemetry for [`LiveExecBackend`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveBackendStats {
    /// Number of `prepare()` calls completed.
    pub prepare_count: u64,
    /// Number of `prepare()` calls where 100% of required pinned weights were already resident
    /// (`0 B` moved for pinned prefix blocks).
    pub warm_prepare_hits: u64,
    /// Cumulative bytes uploaded into pinned resident storage across the backend's lifetime.
    pub pinned_bytes_uploaded_total: u64,
    /// Bytes uploaded into pinned resident storage during the most recent `prepare()` call
    /// (`0` on warm steps and warm requests!).
    pub pinned_bytes_uploaded_last_run: u64,
    /// Cumulative bytes transferred via `weight_h2d` into streaming ring slots.
    pub streamed_bytes_h2d_total: u64,
    /// Bytes transferred via `weight_h2d` into streaming ring slots during the most recent run.
    pub streamed_bytes_h2d_last_run: u64,
    /// Monotonic count of device/arena buffer allocations performed by this backend.
    pub total_device_allocations: u64,
    /// Number of `drain_and_release_ephemeral()` cycles executed (e.g., on OOM step-down).
    pub drain_count: u64,
    /// Number of verified compute-only schedules captured into a CUDA Graph.
    pub cuda_graph_captures: u64,
    /// Number of warm CUDA Graph replays executed.
    pub cuda_graph_replays: u64,
    /// Number of recoverable CUDA Graph capture declines that fell back cleanly to eager launch.
    pub cuda_graph_fallbacks: u64,
}

struct CpuStagedSlot {
    generation: u64,
    capacity_bytes: usize,
    storage: Vec<u8>,
    offsets: BTreeMap<(String, String), (usize, usize)>,
}

#[cfg(feature = "cuda")]
struct CudaStagedSlot {
    generation: u64,
    capacity_bytes: usize,
    buf: DeviceBuf,
    offsets: BTreeMap<(String, String), (usize, usize)>,
}

#[cfg(any(feature = "cuda", test))]
struct CapturedComputeGraph {
    fingerprint: GraphFingerprint,
    arena_va: u64,
    lease: GraphSlotLease,
}

/// Engine graph-slot key private to one backend (`backend_ns`), so two backends with the same
/// plan never share or collide on a slot.
#[cfg(any(feature = "cuda", test))]
fn graph_slot_key(backend_ns: usize, fp: GraphFingerprint) -> GraphSlotKey {
    (
        0xEE01,
        backend_ns,
        0,
        0,
        fp.0.iter().fold(0, |acc, &w| acc ^ w),
    )
}

/// Slot to replay, or `None` to re-capture: only the exact captured plan, on the same arena,
/// through a lease the engine's slot table still holds for this backend (an evicted slot may
/// already hold another owner's graph).
#[cfg(any(feature = "cuda", test))]
fn replayable_slot(
    captured: Option<&CapturedComputeGraph>,
    fingerprint: GraphFingerprint,
    arena_va: u64,
    lease_live: impl Fn(GraphSlotLease) -> bool,
) -> Option<usize> {
    let c = captured?;
    (c.fingerprint == fingerprint && c.arena_va == arena_va && lease_live(c.lease))
        .then_some(c.lease.slot_idx)
}

#[cfg(feature = "cuda")]
static NEXT_GRAPH_NS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

#[cfg(test)]
mod graph_lease_tests {
    use std::sync::Arc;

    use super::{CapturedComputeGraph, graph_slot_key, replayable_slot};
    use crate::exec::graph::GraphFingerprint;
    use crate::v1::engine::GraphSlotTable;

    #[test]
    fn replay_refuses_a_slot_evicted_and_reassigned_to_another_owner() {
        let fp = GraphFingerprint([1, 2, 3, 4]);
        let (ours, theirs) = (Arc::new(()), Arc::new(()));
        let mut table = GraphSlotTable::new(1);
        let (lease, _) = table
            .resolve_with_evictions(graph_slot_key(1, fp), &Arc::downgrade(&ours), &[], &[])
            .unwrap();
        let captured = CapturedComputeGraph {
            fingerprint: fp,
            arena_va: 0x1000,
            lease,
        };
        let live = |t: &GraphSlotTable, va| {
            replayable_slot(Some(&captured), fp, va, |l| t.is_lease_live(l))
        };
        assert_eq!(live(&table, 0x1000), Some(lease.slot_idx));
        assert_eq!(live(&table, 0x2000), None);

        // Another backend's capture LRU-evicts our only slot and takes its index.
        let (other, evicted) = table
            .resolve_with_evictions(graph_slot_key(2, fp), &Arc::downgrade(&theirs), &[], &[])
            .unwrap();
        assert_eq!(
            (other.slot_idx, evicted),
            (lease.slot_idx, vec![lease.slot_idx])
        );
        assert_eq!(
            live(&table, 0x1000),
            None,
            "must re-capture, not launch the other owner's graph"
        );
    }

    #[test]
    fn two_live_backends_with_one_plan_get_distinct_slots() {
        let fp = GraphFingerprint([5, 6, 7, 8]);
        let (a, b) = (Arc::new(()), Arc::new(()));
        let mut table = GraphSlotTable::new(4);
        let (la, _) = table
            .resolve_with_evictions(graph_slot_key(1, fp), &Arc::downgrade(&a), &[], &[])
            .unwrap();
        let (lb, _) = table
            .resolve_with_evictions(graph_slot_key(2, fp), &Arc::downgrade(&b), &[], &[])
            .expect("a second live backend with the same plan must not collide");
        assert_ne!(la.slot_idx, lb.slot_idx);
    }
}

#[cfg(feature = "cuda")]
struct CudaExecState {
    arena: Option<DeviceBuf>,
    readback_buf: Option<DeviceBuf>,
    pinned: BTreeMap<(String, String), DeviceBuf>,
    staged: BTreeMap<SlotId, CudaStagedSlot>,
    events: BTreeMap<EventId, SyncEvent>,
    graph_owner: Arc<()>,
    graph_ns: usize,
    captured_plan: Option<CapturedComputeGraph>,
}

#[cfg(feature = "cuda")]
impl CudaExecState {
    fn new() -> Self {
        Self {
            arena: None,
            readback_buf: None,
            pinned: BTreeMap::new(),
            staged: BTreeMap::new(),
            events: BTreeMap::new(),
            graph_owner: Arc::new(()),
            graph_ns: NEXT_GRAPH_NS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            captured_plan: None,
        }
    }
}

#[cfg(feature = "cuda")]
struct ArenaSliceMemView {
    ptr: CuDevicePtr,
    bytes: usize,
}

#[cfg(feature = "cuda")]
impl DeviceMemView for ArenaSliceMemView {
    #[inline]
    fn ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    #[inline]
    fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Real Strassen execution backend bridging [`CompiledPlan`] to Strassen's [`Engine`] on CPU
/// and (under `--features cuda`) live CUDA GPUs.
pub struct LiveExecBackend {
    engine: Arc<Engine>,
    config: LiveBackendConfig,
    stats: LiveBackendStats,
    host_weights: BTreeMap<(String, String), Vec<u8>>,
    weight_source: Option<Arc<dyn WeightByteSource>>,
    cpu_arena: Vec<u8>,
    cpu_pinned: BTreeMap<(String, String), Vec<u8>>,
    cpu_staged: BTreeMap<SlotId, CpuStagedSlot>,
    cpu_ready_events: BTreeSet<EventId>,
    cpu_free_events: BTreeSet<EventId>,
    #[cfg(feature = "cuda")]
    cuda_state: Option<CudaExecState>,
    allocations_at_ready: u64,
    /// Optional one-shot mid-run OOM injection for deterministic step-down verification.
    pub inject_oom_once_at_node: Option<NodeId>,
    /// Optional one-shot unplanned-allocation injection (negative control).
    pub inject_unplanned_alloc_at_node: Option<NodeId>,
}

impl LiveExecBackend {
    /// Create a live backend bound to `engine` (either `Engine::cpu(...)` or `Engine::cuda(...)`).
    pub fn new(engine: Arc<Engine>) -> Self {
        Self::with_config(engine, LiveBackendConfig::default())
    }

    /// Create a live backend bound to `engine` with explicit [`LiveBackendConfig`].
    pub fn with_config(engine: Arc<Engine>, config: LiveBackendConfig) -> Self {
        #[cfg(feature = "cuda")]
        let cuda_state = engine.is_cuda().then(CudaExecState::new);
        Self {
            engine,
            config,
            stats: LiveBackendStats::default(),
            host_weights: BTreeMap::new(),
            weight_source: None,
            cpu_arena: Vec::new(),
            cpu_pinned: BTreeMap::new(),
            cpu_staged: BTreeMap::new(),
            cpu_ready_events: BTreeSet::new(),
            cpu_free_events: BTreeSet::new(),
            #[cfg(feature = "cuda")]
            cuda_state,
            allocations_at_ready: 0,
            inject_oom_once_at_node: None,
            inject_unplanned_alloc_at_node: None,
        }
    }

    /// Access the underlying Strassen [`Engine`].
    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// Read backend runtime configuration.
    #[inline]
    pub fn config(&self) -> &LiveBackendConfig {
        &self.config
    }

    /// Mutably update backend runtime configuration (e.g., toggle CUDA graphs or simulated cap).
    #[inline]
    pub fn config_mut(&mut self) -> &mut LiveBackendConfig {
        &mut self.config
    }

    /// Read residency, transfer, allocation, and CUDA graph telemetry.
    #[inline]
    pub fn stats(&self) -> &LiveBackendStats {
        &self.stats
    }

    /// Attach an external [`WeightByteSource`] (e.g., TensorFS checkpoint store).
    pub fn bind_weight_source(&mut self, source: Arc<dyn WeightByteSource>) {
        self.weight_source = Some(source);
    }

    /// Register raw encoded host weight bytes for `(slot, key)`.
    pub fn insert_weight_bytes(
        &mut self,
        slot: impl Into<String>,
        key: impl Into<String>,
        bytes: Vec<u8>,
    ) {
        self.host_weights.insert((slot.into(), key.into()), bytes);
    }

    /// Register `f32` host weights encoded as little-endian `F32` bytes.
    pub fn insert_weight_f32(
        &mut self,
        slot: impl Into<String>,
        key: impl Into<String>,
        values: &[f32],
    ) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.insert_weight_bytes(slot, key, bytes);
    }

    /// Register `f32` host weights quantized to IEEE-754 little-endian `BF16` bytes.
    pub fn insert_weight_bf16(
        &mut self,
        slot: impl Into<String>,
        key: impl Into<String>,
        values: &[f32],
    ) {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for &v in values {
            bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        self.insert_weight_bytes(slot, key, bytes);
    }

    /// Register `f32` host weights quantized to IEEE-754 little-endian `FP16` bytes.
    pub fn insert_weight_f16(
        &mut self,
        slot: impl Into<String>,
        key: impl Into<String>,
        values: &[f32],
    ) {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for &v in values {
            bytes.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        self.insert_weight_bytes(slot, key, bytes);
    }

    /// Number of weight tensors currently resident in the persistent pinned cache.
    pub fn resident_pinned_weight_count(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let Some(state) = &self.cuda_state {
            return state.pinned.len();
        }
        self.cpu_pinned.len()
    }

    /// Execute `plan` using optional CUDA Graph capture/replay when enabled and eligible
    /// (`FullResident`, compute-only schedule, all kernels `capture_safe`), falling back cleanly
    /// to verified eager execution via [`execute_plan`] on CPU or whenever capture declines.
    pub fn execute_plan_with_graph_capture(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> Result<ExecOutput, ExecError> {
        let eligible = self.config.enable_cuda_graphs
            && self.engine.is_cuda()
            && plan.residency_mode == ResidencyMode::FullResident
            && plan.arena.kernel_choices.iter().all(|c| c.capture_safe)
            && !plan
                .schedule
                .iter()
                .any(|op| matches!(op, ScheduleOp::WeightH2D { .. }));

        if !eligible {
            return execute_plan(graph, plan, self, inputs);
        }

        #[cfg(feature = "cuda")]
        {
            self.execute_cuda_graphed(graph, plan, inputs)
        }
        #[cfg(not(feature = "cuda"))]
        {
            execute_plan(graph, plan, self, inputs)
        }
    }

    fn load_host_weight(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError> {
        let lookup = (slot.to_owned(), key.to_owned());
        if let Some(bytes) = self.host_weights.get(&lookup) {
            return Ok(bytes.clone());
        }
        if let Some(src) = &self.weight_source {
            return src.load_weight_bytes(slot, key);
        }
        Err(ExecError::MissingWeight {
            slot: slot.to_owned(),
            key: key.to_owned(),
        })
    }

    fn host_weight_len_hint(&self, w: &WeightRef) -> usize {
        let lookup = (w.slot.clone(), w.key.clone());
        if let Some(bytes) = self.host_weights.get(&lookup) {
            bytes.len()
        } else {
            usize::try_from(w.bytes).unwrap_or(0)
        }
    }

    #[cfg(feature = "cuda")]
    fn execute_cuda_graphed(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> Result<ExecOutput, ExecError> {
        let check_receipt = verify_schedule(graph, plan)?;

        for &inp_val in &graph.inputs {
            let Some(bytes) = inputs.get(&inp_val) else {
                return Err(ExecError::MissingInput(inp_val));
            };
            let slice = plan
                .arena
                .value_slices
                .get(&inp_val)
                .ok_or_else(|| ExecError::Backend {
                    context: format!("input {inp_val}"),
                    detail: "missing planned arena slice".to_owned(),
                })?;
            let expected = usize::try_from(slice.len).map_err(|_| ExecError::Backend {
                context: format!("input {inp_val}"),
                detail: "slice length exceeds usize".to_owned(),
            })?;
            if bytes.len() != expected {
                return Err(ExecError::ByteLengthMismatch {
                    context: format!("input {inp_val}"),
                    expected,
                    actual: bytes.len(),
                });
            }
        }

        self.prepare(graph, plan)?;

        for &inp_val in &graph.inputs {
            let bytes = &inputs[&inp_val];
            let slice = &plan.arena.value_slices[&inp_val];
            self.write_input(slice, bytes)?;
        }

        let allocs_before = self.allocations_since_ready();
        let arena_va = self
            .cuda_state
            .as_ref()
            .and_then(|s| s.arena.as_ref())
            .map_or(0, DeviceBuf::ptr);

        let replay_slot = replayable_slot(
            self.cuda_state
                .as_ref()
                .and_then(|s| s.captured_plan.as_ref()),
            plan.graph_fingerprint,
            arena_va,
            |lease| self.engine.is_graph_slot_live(lease),
        );
        if replay_slot.is_none()
            && let Some(stale) = self
                .cuda_state
                .as_mut()
                .and_then(|s| s.captured_plan.take())
        {
            self.engine.destroy_graph_slots(&[stale.lease]);
        }

        if let Some(slot_idx) = replay_slot {
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("cuda_graph_replay", 0, e))?;
            cuda.launch_graph(slot_idx)
                .map_err(|e| map_strassen_err("cuda_graph_replay", 0, e))?;
            cuda.sync_compute_stream()
                .map_err(|e| map_strassen_err("cuda_graph_replay_sync", 0, e))?;
            self.stats.cuda_graph_replays = self.stats.cuda_graph_replays.saturating_add(1);
        } else {
            // Attempt to capture the verified compute-only schedule; fall back cleanly to eager
            // execution on the exact same CompiledPlan if capture declines.
            let (owner_weak, graph_ns) = self
                .cuda_state
                .as_ref()
                .map(|s| (Arc::downgrade(&s.graph_owner), s.graph_ns))
                .ok_or_else(|| ExecError::Backend {
                    context: "cuda_graph_capture".to_owned(),
                    detail: "missing CUDA execution state".to_owned(),
                })?;
            let slot_res = {
                let cuda = self
                    .engine
                    .cuda_inner()
                    .map_err(|e| map_strassen_err("cuda_graph_slot", 0, e))?;
                cuda.graph_slot_for(
                    graph_slot_key(graph_ns, plan.graph_fingerprint),
                    &owner_weak,
                    &[],
                    &[],
                )
            };
            // No slot (table full of pinned slots) declines capture like any recoverable decline.
            let begin_res = match slot_res {
                Ok(slot_lease) => {
                    let cuda = self
                        .engine
                        .cuda_inner()
                        .map_err(|e| map_strassen_err("cuda_graph_begin", 0, e))?;
                    cuda.begin_capture_segment(slot_lease.slot_idx)
                        .map(|guard| (slot_lease, guard))
                }
                Err(err) => Err(CaptureSegmentError::RecoverableCapture(err)),
            };

            match begin_res {
                Ok((slot_lease, cap_guard)) => {
                    let body_res = self.run_schedule_compute_only(graph, plan);
                    match body_res {
                        Ok(()) => {
                            let end_res = {
                                let cuda = self
                                    .engine
                                    .cuda_inner()
                                    .map_err(|e| map_strassen_err("cuda_graph_end", 0, e))?;
                                cuda.end_and_launch_capture_segment(slot_lease.slot_idx, cap_guard)
                            };
                            match end_res {
                                Ok(()) => {
                                    let cuda = self.engine.cuda_inner().map_err(|e| {
                                        map_strassen_err("cuda_graph_sync", 0, e)
                                    })?;
                                    cuda.sync_compute_stream().map_err(|e| {
                                        map_strassen_err("cuda_graph_sync", 0, e)
                                    })?;
                                    if let Some(state) = self.cuda_state.as_mut() {
                                        state.captured_plan = Some(CapturedComputeGraph {
                                            fingerprint: plan.graph_fingerprint,
                                            arena_va,
                                            lease: slot_lease,
                                        });
                                    }
                                    self.stats.cuda_graph_captures =
                                        self.stats.cuda_graph_captures.saturating_add(1);
                                }
                                Err(CaptureSegmentError::RecoverableCapture(_)) => {
                                    self.stats.cuda_graph_fallbacks =
                                        self.stats.cuda_graph_fallbacks.saturating_add(1);
                                    self.run_schedule_compute_only(graph, plan)?;
                                    let cuda = self.engine.cuda_inner().map_err(|e| {
                                        map_strassen_err("cuda_eager_fallback_sync", 0, e)
                                    })?;
                                    cuda.sync_compute_stream().map_err(|e| {
                                        map_strassen_err("cuda_eager_fallback_sync", 0, e)
                                    })?;
                                }
                                Err(CaptureSegmentError::Fatal(err)) => {
                                    return Err(map_strassen_err("cuda_graph_end", 0, err));
                                }
                            }
                        }
                        Err(err) => {
                            if let Ok(cuda) = self.engine.cuda_inner() {
                                cuda.abort_capture_segment(cap_guard);
                            }
                            return Err(err);
                        }
                    }
                }
                Err(CaptureSegmentError::RecoverableCapture(_)) => {
                    self.stats.cuda_graph_fallbacks =
                        self.stats.cuda_graph_fallbacks.saturating_add(1);
                    self.run_schedule_compute_only(graph, plan)?;
                    let cuda = self
                        .engine
                        .cuda_inner()
                        .map_err(|e| map_strassen_err("cuda_eager_fallback_sync", 0, e))?;
                    cuda.sync_compute_stream()
                        .map_err(|e| map_strassen_err("cuda_eager_fallback_sync", 0, e))?;
                }
                Err(CaptureSegmentError::Fatal(err)) => {
                    return Err(map_strassen_err("cuda_graph_begin", 0, err));
                }
            }
        }

        let allocs_after = self.allocations_since_ready();
        let unplanned = allocs_after.saturating_sub(allocs_before);
        if unplanned > 0 {
            return Err(ExecError::UnplannedAllocation { count: unplanned });
        }

        let mut outputs = BTreeMap::new();
        for &out_val in &graph.outputs {
            let slice = plan
                .arena
                .value_slices
                .get(&out_val)
                .ok_or_else(|| ExecError::Backend {
                    context: format!("output {out_val}"),
                    detail: "missing planned arena slice".to_owned(),
                })?;
            outputs.insert(out_val, self.read_output(slice)?);
        }

        Ok(ExecOutput {
            outputs,
            residency_mode: plan.residency_mode,
            allocations_during_run: unplanned,
            check_receipt,
        })
    }

    #[cfg(feature = "cuda")]
    fn run_schedule_compute_only(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
    ) -> Result<(), ExecError> {
        for op in &plan.schedule {
            if let ScheduleOp::ComputeNode {
                node_id,
                kernel_id,
                input_slices,
                output_slices,
                workspace_slice,
                weight_slot,
                ..
            } = op
            {
                let node = graph.node(*node_id).ok_or_else(|| ExecError::Backend {
                    context: format!("node {node_id}"),
                    detail: "node missing from graph".to_owned(),
                })?;
                let mut input_descs = Vec::with_capacity(node.inputs.len());
                for &val_id in &node.inputs {
                    input_descs.push(graph.value_desc(val_id).ok_or_else(|| ExecError::Backend {
                        context: format!("node {node_id} input {val_id}"),
                        detail: "value desc missing".to_owned(),
                    })?);
                }
                let mut output_descs = Vec::with_capacity(node.outputs.len());
                for &val_id in &node.outputs {
                    output_descs.push(graph.value_desc(val_id).ok_or_else(|| ExecError::Backend {
                        context: format!("node {node_id} output {val_id}"),
                        detail: "value desc missing".to_owned(),
                    })?);
                }
                self.execute_node(
                    node,
                    kernel_id,
                    &input_descs,
                    input_slices,
                    &output_descs,
                    output_slices,
                    workspace_slice.as_ref(),
                    *weight_slot,
                )?;
            }
        }
        Ok(())
    }
}

fn map_strassen_err(location: &str, requested_bytes: u64, err: Error) -> ExecError {
    match err {
        Error::OutOfMemory(msg) => ExecError::OutOfMemory {
            location: format!("{location}: {msg}"),
            requested_bytes,
            available_bytes: 0,
        },
        Error::ForeignMemoryPressure {
            requested_bytes: req,
            available_driver_bytes,
            ..
        } => ExecError::OutOfMemory {
            location: location.to_owned(),
            requested_bytes: req as u64,
            available_bytes: available_driver_bytes as u64,
        },
        other => ExecError::Backend {
            context: location.to_owned(),
            detail: other.to_string(),
        },
    }
}

fn read_elem_f32(buf: &[u8], base: usize, idx: usize, dtype: DType) -> Result<f32, ExecError> {
    match dtype {
        DType::F32 => {
            let off = base + idx * 4;
            let b = buf.get(off..off + 4).ok_or_else(|| ExecError::Backend {
                context: "read_elem_f32(F32)".to_owned(),
                detail: format!("offset {off}..{} out of bounds (len={})", off + 4, buf.len()),
            })?;
            Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        DType::Bf16 => {
            let off = base + idx * 2;
            let b = buf.get(off..off + 2).ok_or_else(|| ExecError::Backend {
                context: "read_elem_f32(Bf16)".to_owned(),
                detail: format!("offset {off}..{} out of bounds (len={})", off + 2, buf.len()),
            })?;
            Ok(bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
        }
        DType::Fp16 => {
            let off = base + idx * 2;
            let b = buf.get(off..off + 2).ok_or_else(|| ExecError::Backend {
                context: "read_elem_f32(Fp16)".to_owned(),
                detail: format!("offset {off}..{} out of bounds (len={})", off + 2, buf.len()),
            })?;
            Ok(f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
        }
        other => Err(ExecError::Backend {
            context: "read_elem_f32".to_owned(),
            detail: format!("unsupported dtype {other}"),
        }),
    }
}

fn write_elem_f32(
    buf: &mut [u8],
    base: usize,
    idx: usize,
    dtype: DType,
    val: f32,
) -> Result<(), ExecError> {
    match dtype {
        DType::F32 => {
            let off = base + idx * 4;
            let dst = buf.get_mut(off..off + 4).ok_or_else(|| ExecError::Backend {
                context: "write_elem_f32(F32)".to_owned(),
                detail: format!("offset {off}..{} out of bounds", off + 4),
            })?;
            dst.copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        DType::Bf16 => {
            let off = base + idx * 2;
            let dst = buf.get_mut(off..off + 2).ok_or_else(|| ExecError::Backend {
                context: "write_elem_f32(Bf16)".to_owned(),
                detail: format!("offset {off}..{} out of bounds", off + 2),
            })?;
            dst.copy_from_slice(&f32_to_bf16_bits(val).to_le_bytes());
            Ok(())
        }
        DType::Fp16 => {
            let off = base + idx * 2;
            let dst = buf.get_mut(off..off + 2).ok_or_else(|| ExecError::Backend {
                context: "write_elem_f32(Fp16)".to_owned(),
                detail: format!("offset {off}..{} out of bounds", off + 2),
            })?;
            dst.copy_from_slice(&f32_to_f16_bits(val).to_le_bytes());
            Ok(())
        }
        other => Err(ExecError::Backend {
            context: "write_elem_f32".to_owned(),
            detail: format!("unsupported dtype {other}"),
        }),
    }
}

fn weight_dtype(w: &WeightRef) -> Result<DType, ExecError> {
    match w.encoding {
        WeightEncoding::F32 => Ok(DType::F32),
        WeightEncoding::Bf16 => Ok(DType::Bf16),
        WeightEncoding::F16 => Ok(DType::Fp16),
        other => Err(ExecError::Backend {
            context: format!("weight '{}'", w.key),
            detail: format!("unsupported CPU fallback weight encoding {other}"),
        }),
    }
}

fn resolve_cpu_weight_slice<'a>(
    pinned: &'a BTreeMap<(String, String), Vec<u8>>,
    staged: &'a BTreeMap<SlotId, CpuStagedSlot>,
    weight: &WeightRef,
    weight_slot: Option<SlotRef>,
) -> Result<&'a [u8], ExecError> {
    let key = (weight.slot.clone(), weight.key.clone());
    if let Some(slot_ref) = weight_slot {
        if let Some(slot) = staged.get(&slot_ref.slot) {
            if slot.generation != slot_ref.generation {
                return Err(ExecError::Backend {
                    context: format!("staged weight '{}'", weight.key),
                    detail: format!(
                        "slot {} generation mismatch: live={}, requested={}",
                        slot_ref.slot, slot.generation, slot_ref.generation
                    ),
                });
            }
            if let Some(&(off, len)) = slot.offsets.get(&key) {
                return Ok(&slot.storage[off..off + len]);
            }
        }
    }
    pinned
        .get(&key)
        .map(Vec::as_slice)
        .ok_or_else(|| ExecError::MissingWeight {
            slot: weight.slot.clone(),
            key: weight.key.clone(),
        })
}

#[cfg(feature = "cuda")]
fn resolve_cuda_weight_ptr(
    state: &CudaExecState,
    weight: &WeightRef,
    weight_slot: Option<SlotRef>,
) -> Result<CuDevicePtr, ExecError> {
    let key = (weight.slot.clone(), weight.key.clone());
    if let Some(slot_ref) = weight_slot {
        if let Some(slot) = state.staged.get(&slot_ref.slot) {
            if slot.generation != slot_ref.generation {
                return Err(ExecError::Backend {
                    context: format!("cuda staged weight '{}'", weight.key),
                    detail: format!(
                        "slot {} generation mismatch: live={}, requested={}",
                        slot_ref.slot, slot.generation, slot_ref.generation
                    ),
                });
            }
            if let Some(&(off, _len)) = slot.offsets.get(&key) {
                return slot
                    .buf
                    .ptr_at(off)
                    .map_err(|e| map_strassen_err("staged_weight_ptr", 0, e));
            }
        }
    }
    state
        .pinned
        .get(&key)
        .map(DeviceBuf::ptr)
        .ok_or_else(|| ExecError::MissingWeight {
            slot: weight.slot.clone(),
            key: weight.key.clone(),
        })
}

impl ExecBackend for LiveExecBackend {
    fn target(&self) -> ExecTarget {
        if self.engine.is_cuda() {
            ExecTarget::from(self.engine.arch())
        } else {
            ExecTarget::CpuRef
        }
    }

    fn prepare(&mut self, graph: &OpGraph, plan: &CompiledPlan) -> Result<(), ExecError> {
        if let Some(limit) = self.config.oom_limit_bytes {
            if plan.peak_total_vram_bytes > limit {
                return Err(ExecError::OutOfMemory {
                    location: format!("prepare({:?})", plan.residency_mode),
                    requested_bytes: plan.peak_total_vram_bytes,
                    available_bytes: limit,
                });
            }
        }

        self.stats.prepare_count = self.stats.prepare_count.saturating_add(1);
        self.stats.pinned_bytes_uploaded_last_run = 0;
        self.stats.streamed_bytes_h2d_last_run = 0;

        // Collect all required pinned weights (non-block pinned + pinned prefix blocks 0..K).
        let mut required_pinned: BTreeMap<(String, String), WeightRef> = BTreeMap::new();
        for w in &graph.pinned_weights {
            required_pinned
                .entry((w.slot.clone(), w.key.clone()))
                .or_insert_with(|| w.clone());
        }
        for block in graph.blocks.iter().take(plan.pinned_prefix_blocks) {
            for w in &block.weights {
                required_pinned
                    .entry((w.slot.clone(), w.key.clone()))
                    .or_insert_with(|| w.clone());
            }
        }

        // Compute required max capacity per streaming/staging slot from the verified schedule.
        let mut slot_max_bytes: BTreeMap<SlotId, usize> = BTreeMap::new();
        for op in &plan.schedule {
            if let ScheduleOp::WeightH2D { slot, weights, .. } = op {
                let mut payload_len: usize = 0;
                for w in weights {
                    payload_len = payload_len.saturating_add(self.host_weight_len_hint(w));
                }
                let entry = slot_max_bytes.entry(slot.slot).or_insert(0);
                if payload_len > *entry {
                    *entry = payload_len;
                }
            }
        }

        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            return self.prepare_cuda(graph, plan, &required_pinned, &slot_max_bytes);
        }

        // CPU execution path: reuse pre-allocated arena and persistent pinned prefix weights.
        let arena_len =
            usize::try_from(plan.arena.total_arena_bytes).map_err(|_| ExecError::Backend {
                context: "prepare_cpu arena".to_owned(),
                detail: "arena size exceeds usize".to_owned(),
            })?;
        if self.cpu_arena.len() < arena_len {
            self.cpu_arena = vec![0u8; arena_len];
            self.stats.total_device_allocations =
                self.stats.total_device_allocations.saturating_add(1);
        }

        // Evict stale pinned entries (e.g., when stepping down to fewer pinned blocks).
        self.cpu_pinned.retain(|k, _| required_pinned.contains_key(k));

        let mut uploaded_bytes: u64 = 0;
        for (key, _w) in &required_pinned {
            if self.cpu_pinned.contains_key(key) {
                continue;
            }
            if let Ok(bytes) = self.load_host_weight(&key.0, &key.1) {
                uploaded_bytes = uploaded_bytes.saturating_add(bytes.len() as u64);
                self.cpu_pinned.insert(key.clone(), bytes);
                self.stats.total_device_allocations =
                    self.stats.total_device_allocations.saturating_add(1);
            }
        }
        self.stats.pinned_bytes_uploaded_last_run = uploaded_bytes;
        self.stats.pinned_bytes_uploaded_total = self
            .stats
            .pinned_bytes_uploaded_total
            .saturating_add(uploaded_bytes);
        if !required_pinned.is_empty() && uploaded_bytes == 0 {
            self.stats.warm_prepare_hits = self.stats.warm_prepare_hits.saturating_add(1);
        }

        // Pre-allocate or reuse staging/ring slot buffers so Ready->Running allocates 0 bytes.
        self.cpu_staged.retain(|sid, _| slot_max_bytes.contains_key(sid));
        for (slot_id, cap) in slot_max_bytes {
            let needs_alloc = self
                .cpu_staged
                .get(&slot_id)
                .is_none_or(|s| s.capacity_bytes < cap);
            if needs_alloc {
                self.cpu_staged.insert(
                    slot_id,
                    CpuStagedSlot {
                        generation: 0,
                        capacity_bytes: cap,
                        storage: vec![0u8; cap],
                        offsets: BTreeMap::new(),
                    },
                );
                self.stats.total_device_allocations =
                    self.stats.total_device_allocations.saturating_add(1);
            } else if let Some(slot) = self.cpu_staged.get_mut(&slot_id) {
                slot.generation = 0;
                slot.offsets.clear();
            }
        }

        self.cpu_ready_events.clear();
        self.cpu_free_events.clear();
        self.allocations_at_ready = self.stats.total_device_allocations;
        Ok(())
    }

    fn allocations_since_ready(&self) -> u64 {
        self.stats
            .total_device_allocations
            .saturating_sub(self.allocations_at_ready)
    }

    fn write_input(&mut self, slice: &ArenaSlice, bytes: &[u8]) -> Result<(), ExecError> {
        let off = usize::try_from(slice.offset).map_err(|_| ExecError::Backend {
            context: "write_input".to_owned(),
            detail: "slice offset exceeds usize".to_owned(),
        })?;
        let len = usize::try_from(slice.len).map_err(|_| ExecError::Backend {
            context: "write_input".to_owned(),
            detail: "slice len exceeds usize".to_owned(),
        })?;
        if bytes.len() != len {
            return Err(ExecError::ByteLengthMismatch {
                context: "write_input".to_owned(),
                expected: len,
                actual: bytes.len(),
            });
        }

        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("write_input", len as u64, e))?;
            let state = self.cuda_state.as_ref().ok_or_else(|| ExecError::Backend {
                context: "write_input".to_owned(),
                detail: "CUDA state not initialized".to_owned(),
            })?;
            let arena = state.arena.as_ref().ok_or_else(|| ExecError::Backend {
                context: "write_input".to_owned(),
                detail: "CUDA arena not allocated".to_owned(),
            })?;
            return arena
                .upload_at_sync(off, bytes, cuda.compute_stream())
                .map_err(|e| map_strassen_err("write_input", len as u64, e));
        }

        let dst = self
            .cpu_arena
            .get_mut(off..off + len)
            .ok_or_else(|| ExecError::Backend {
                context: "write_input".to_owned(),
                detail: "slice out of arena bounds".to_owned(),
            })?;
        dst.copy_from_slice(bytes);
        Ok(())
    }

    fn read_output(&self, slice: &ArenaSlice) -> Result<Vec<u8>, ExecError> {
        let off = usize::try_from(slice.offset).map_err(|_| ExecError::Backend {
            context: "read_output".to_owned(),
            detail: "slice offset exceeds usize".to_owned(),
        })?;
        let len = usize::try_from(slice.len).map_err(|_| ExecError::Backend {
            context: "read_output".to_owned(),
            detail: "slice len exceeds usize".to_owned(),
        })?;

        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            if len == 0 {
                return Ok(Vec::new());
            }
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("read_output", len as u64, e))?;
            let state = self.cuda_state.as_ref().ok_or_else(|| ExecError::Backend {
                context: "read_output".to_owned(),
                detail: "CUDA state not initialized".to_owned(),
            })?;
            let arena = state.arena.as_ref().ok_or_else(|| ExecError::Backend {
                context: "read_output".to_owned(),
                detail: "CUDA arena not allocated".to_owned(),
            })?;
            let readback = state.readback_buf.as_ref().ok_or_else(|| ExecError::Backend {
                context: "read_output".to_owned(),
                detail: "CUDA readback buffer not allocated".to_owned(),
            })?;
            let src_ptr = arena
                .ptr_at(off)
                .map_err(|e| map_strassen_err("read_output", len as u64, e))?;
            cuda.dtod_async(readback.ptr(), src_ptr, len)
                .map_err(|e| map_strassen_err("read_output_dtod", len as u64, e))?;
            let mut out = vec![0u8; len];
            readback
                .download_sync(&mut out, cuda.compute_stream())
                .map_err(|e| map_strassen_err("read_output_dtoh", len as u64, e))?;
            return Ok(out);
        }

        let src = self
            .cpu_arena
            .get(off..off + len)
            .ok_or_else(|| ExecError::Backend {
                context: "read_output".to_owned(),
                detail: "slice out of arena bounds".to_owned(),
            })?;
        Ok(src.to_vec())
    }

    fn weight_h2d(
        &mut self,
        slot: SlotRef,
        weights: &[WeightRef],
        _bytes: u64,
    ) -> Result<(), ExecError> {
        // Resolve host bytes upfront before borrowing slot state mutably.
        let mut payloads = Vec::with_capacity(weights.len());
        let mut total_bytes: u64 = 0;
        for w in weights {
            let data = self.load_host_weight(&w.slot, &w.key)?;
            total_bytes = total_bytes.saturating_add(data.len() as u64);
            payloads.push(((w.slot.clone(), w.key.clone()), data));
        }

        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("weight_h2d", total_bytes, e))?;
            let state = self.cuda_state.as_mut().ok_or_else(|| ExecError::Backend {
                context: format!("weight_h2d({slot})"),
                detail: "CUDA state not initialized".to_owned(),
            })?;
            let staged = state
                .staged
                .get_mut(&slot.slot)
                .ok_or_else(|| ExecError::Backend {
                    context: format!("weight_h2d({slot})"),
                    detail: "CUDA staging slot was not pre-allocated in prepare()".to_owned(),
                })?;
            staged.offsets.clear();
            let mut cursor = 0usize;
            for (key, data) in payloads {
                let end = cursor + data.len();
                if end > staged.capacity_bytes {
                    return Err(ExecError::UnplannedAllocation { count: 1 });
                }
                staged
                    .buf
                    .upload_at_sync(cursor, &data, cuda.copy_stream())
                    .map_err(|e| map_strassen_err("weight_h2d", data.len() as u64, e))?;
                staged.offsets.insert(key, (cursor, data.len()));
                cursor = end;
            }
            staged.generation = slot.generation;
            self.stats.streamed_bytes_h2d_last_run = self
                .stats
                .streamed_bytes_h2d_last_run
                .saturating_add(total_bytes);
            self.stats.streamed_bytes_h2d_total = self
                .stats
                .streamed_bytes_h2d_total
                .saturating_add(total_bytes);
            return Ok(());
        }

        let staged = self
            .cpu_staged
            .get_mut(&slot.slot)
            .ok_or_else(|| ExecError::Backend {
                context: format!("weight_h2d({slot})"),
                detail: "staging slot was not pre-allocated in prepare()".to_owned(),
            })?;
        staged.offsets.clear();
        let mut cursor = 0usize;
        for (key, data) in payloads {
            let end = cursor + data.len();
            if end > staged.capacity_bytes {
                self.stats.total_device_allocations =
                    self.stats.total_device_allocations.saturating_add(1);
                staged.storage.resize(end, 0);
                staged.capacity_bytes = end;
            }
            staged.storage[cursor..end].copy_from_slice(&data);
            staged.offsets.insert(key, (cursor, data.len()));
            cursor = end;
        }
        staged.generation = slot.generation;
        self.stats.streamed_bytes_h2d_last_run = self
            .stats
            .streamed_bytes_h2d_last_run
            .saturating_add(total_bytes);
        self.stats.streamed_bytes_h2d_total = self
            .stats
            .streamed_bytes_h2d_total
            .saturating_add(total_bytes);
        Ok(())
    }

    fn signal_copy_ready(&mut self, event: EventId, _slot: SlotRef) -> Result<(), ExecError> {
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("signal_copy_ready", 0, e))?;
            let state = self.cuda_state.as_ref().ok_or_else(|| ExecError::Backend {
                context: format!("signal_copy_ready({event})"),
                detail: "CUDA state not initialized".to_owned(),
            })?;
            let ev = state.events.get(&event).ok_or_else(|| ExecError::Backend {
                context: format!("signal_copy_ready({event})"),
                detail: "SyncEvent not pre-allocated in prepare()".to_owned(),
            })?;
            return ev
                .record(cuda.copy_stream())
                .map_err(|e| map_strassen_err("signal_copy_ready", 0, e));
        }
        self.cpu_ready_events.insert(event);
        Ok(())
    }

    fn wait_copy_ready(&mut self, event: EventId, _slot: SlotRef) -> Result<(), ExecError> {
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("wait_copy_ready", 0, e))?;
            let state = self.cuda_state.as_ref().ok_or_else(|| ExecError::Backend {
                context: format!("wait_copy_ready({event})"),
                detail: "CUDA state not initialized".to_owned(),
            })?;
            let ev = state.events.get(&event).ok_or_else(|| ExecError::Backend {
                context: format!("wait_copy_ready({event})"),
                detail: "SyncEvent not pre-allocated in prepare()".to_owned(),
            })?;
            return ev
                .wait_on(cuda.compute_stream())
                .map_err(|e| map_strassen_err("wait_copy_ready", 0, e));
        }
        if !self.cpu_ready_events.contains(&event) {
            return Err(ExecError::Backend {
                context: format!("wait_copy_ready({event})"),
                detail: "event was never signaled on copy stream".to_owned(),
            });
        }
        Ok(())
    }

    fn execute_node(
        &mut self,
        node: &OpNode,
        kernel_id: &str,
        input_descs: &[&TensorDesc],
        input_slices: &[(ValId, ArenaSlice)],
        output_descs: &[&TensorDesc],
        output_slices: &[(ValId, ArenaSlice)],
        workspace_slice: Option<&ArenaSlice>,
        weight_slot: Option<SlotRef>,
    ) -> Result<(), ExecError> {
        if self.inject_oom_once_at_node == Some(node.id) {
            return Err(ExecError::OutOfMemory {
                location: format!("execute_node({})", node.id),
                requested_bytes: self.cpu_arena.len() as u64,
                available_bytes: 0,
            });
        }
        if self.inject_unplanned_alloc_at_node == Some(node.id) {
            self.stats.total_device_allocations =
                self.stats.total_device_allocations.saturating_add(1);
        }

        if matches!(
            node.op,
            OpKind::BlockEnter(_) | OpKind::BlockExit(_) | OpKind::WeightH2D { .. }
        ) {
            return Ok(());
        }

        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            return self.execute_node_cuda(
                node,
                kernel_id,
                input_descs,
                input_slices,
                output_descs,
                output_slices,
                workspace_slice,
                weight_slot,
            );
        }

        let _ = (kernel_id, workspace_slice);
        self.execute_node_cpu(
            node,
            input_descs,
            input_slices,
            output_descs,
            output_slices,
            weight_slot,
        )
    }

    fn signal_copy_free(&mut self, event: EventId, _slot: SlotRef) -> Result<(), ExecError> {
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("signal_copy_free", 0, e))?;
            let state = self.cuda_state.as_ref().ok_or_else(|| ExecError::Backend {
                context: format!("signal_copy_free({event})"),
                detail: "CUDA state not initialized".to_owned(),
            })?;
            let ev = state.events.get(&event).ok_or_else(|| ExecError::Backend {
                context: format!("signal_copy_free({event})"),
                detail: "SyncEvent not pre-allocated in prepare()".to_owned(),
            })?;
            return ev
                .record(cuda.compute_stream())
                .map_err(|e| map_strassen_err("signal_copy_free", 0, e));
        }
        self.cpu_free_events.insert(event);
        Ok(())
    }

    fn wait_copy_free(&mut self, event: EventId, _slot: SlotRef) -> Result<(), ExecError> {
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("wait_copy_free", 0, e))?;
            let state = self.cuda_state.as_ref().ok_or_else(|| ExecError::Backend {
                context: format!("wait_copy_free({event})"),
                detail: "CUDA state not initialized".to_owned(),
            })?;
            let ev = state.events.get(&event).ok_or_else(|| ExecError::Backend {
                context: format!("wait_copy_free({event})"),
                detail: "SyncEvent not pre-allocated in prepare()".to_owned(),
            })?;
            return ev
                .wait_on(cuda.copy_stream())
                .map_err(|e| map_strassen_err("wait_copy_free", 0, e));
        }
        if !self.cpu_free_events.contains(&event) {
            return Err(ExecError::Backend {
                context: format!("wait_copy_free({event})"),
                detail: "event was never signaled on compute stream".to_owned(),
            });
        }
        Ok(())
    }

    fn terminal_join(&mut self, drain_events: &[EventId]) -> Result<(), ExecError> {
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("terminal_join", 0, e))?;
            let state = self.cuda_state.as_ref().ok_or_else(|| ExecError::Backend {
                context: "terminal_join".to_owned(),
                detail: "CUDA state not initialized".to_owned(),
            })?;
            for &ev_id in drain_events {
                if let Some(ev) = state.events.get(&ev_id) {
                    ev.wait_on(cuda.compute_stream())
                        .map_err(|e| map_strassen_err("terminal_join_wait", 0, e))?;
                }
            }
            cuda.sync_compute_stream()
                .map_err(|e| map_strassen_err("terminal_join_sync", 0, e))?;
            return Ok(());
        }
        for &ev in drain_events {
            if !self.cpu_ready_events.contains(&ev) {
                return Err(ExecError::Backend {
                    context: format!("terminal_join({ev})"),
                    detail: "undrained copy-ready event".to_owned(),
                });
            }
        }
        Ok(())
    }

    fn drain_and_release_ephemeral(&mut self) {
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let _ = self.engine.sync_compute();
            let _ = self.engine.sync_copy();
            if let Some(state) = self.cuda_state.as_mut() {
                if let Some(captured) = state.captured_plan.take() {
                    self.engine.destroy_graph_slots(&[captured.lease]);
                }
                state.events.clear();
                state.staged.clear();
                state.readback_buf = None;
                state.arena = None;
                state.pinned.clear();
            }
        }
        self.cpu_arena.clear();
        self.cpu_staged.clear();
        self.cpu_pinned.clear();
        self.cpu_ready_events.clear();
        self.cpu_free_events.clear();
        self.inject_oom_once_at_node = None;
        self.stats.drain_count = self.stats.drain_count.saturating_add(1);
    }
}

// ============================================================================
// CUDA Prepare + Per-Op Kernel Dispatch (`--features cuda`, zero `unsafe`)
// ============================================================================

#[cfg(feature = "cuda")]
impl LiveExecBackend {
    fn prepare_cuda(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        required_pinned: &BTreeMap<(String, String), WeightRef>,
        slot_max_bytes: &BTreeMap<SlotId, usize>,
    ) -> Result<(), ExecError> {
        let cuda = self
            .engine
            .cuda_inner()
            .map_err(|e| map_strassen_err("prepare_cuda", plan.peak_total_vram_bytes, e))?;
        let driver = cuda.driver_arc();
        let device = cuda.device();
        let context = cuda.context_handle();
        let compute_stream = cuda.compute_stream();
        let copy_stream = cuda.copy_stream();

        let state = self
            .cuda_state
            .get_or_insert_with(CudaExecState::new);

        // 1. Pre-allocate or reuse static activation/workspace arena once.
        let arena_bytes = usize::try_from(plan.arena.total_arena_bytes)
            .map_err(|_| ExecError::Backend {
                context: "prepare_cuda arena".to_owned(),
                detail: "arena size exceeds usize".to_owned(),
            })?
            .max(256);
        let need_new_arena = state
            .arena
            .as_ref()
            .is_none_or(|b| b.bytes() < arena_bytes);
        if need_new_arena {
            state.captured_plan = None;
            let buf = DeviceBuf::alloc_on_stream(
                Arc::clone(&driver),
                device,
                arena_bytes,
                compute_stream,
            )
            .map_err(|e| map_strassen_err("prepare_cuda_arena", arena_bytes as u64, e))?;
            state.arena = Some(buf);
            self.stats.total_device_allocations =
                self.stats.total_device_allocations.saturating_add(1);
        }

        // 2. Pre-allocate or reuse readback buffer sized to the largest graph output slice.
        let max_out_bytes = graph
            .outputs
            .iter()
            .filter_map(|v| plan.arena.value_slices.get(v))
            .map(|s| usize::try_from(s.len).unwrap_or(0))
            .max()
            .unwrap_or(0)
            .max(256);
        let need_readback = state
            .readback_buf
            .as_ref()
            .is_none_or(|b| b.bytes() < max_out_bytes);
        if need_readback {
            let buf = DeviceBuf::alloc_on_stream(
                Arc::clone(&driver),
                device,
                max_out_bytes,
                compute_stream,
            )
            .map_err(|e| map_strassen_err("prepare_cuda_readback", max_out_bytes as u64, e))?;
            state.readback_buf = Some(buf);
            self.stats.total_device_allocations =
                self.stats.total_device_allocations.saturating_add(1);
        }

        // 3. Retain warm pinned prefix weights (0 B movement!) and upload only missing ones.
        let had_stale = state.pinned.keys().any(|k| !required_pinned.contains_key(k));
        if had_stale {
            cuda.sync_compute_stream()
                .map_err(|e| map_strassen_err("prepare_cuda_evict_sync", 0, e))?;
            state.pinned.retain(|k, _| required_pinned.contains_key(k));
            state.captured_plan = None;
        }

        let missing_keys: Vec<(String, String)> = required_pinned
            .keys()
            .filter(|k| !state.pinned.contains_key(*k))
            .cloned()
            .collect();
        let mut missing_payloads: Vec<((String, String), Vec<u8>)> = Vec::new();
        for key in missing_keys {
            if let Ok(bytes) = self.load_host_weight(&key.0, &key.1) {
                missing_payloads.push((key, bytes));
            }
        }

        let state = self
            .cuda_state
            .as_mut()
            .expect("cuda_state initialized above");
        let mut uploaded_bytes: u64 = 0;
        for (key, data) in missing_payloads {
            let alloc_len = data.len().max(256);
            let buf =
                DeviceBuf::alloc_on_stream(Arc::clone(&driver), device, alloc_len, copy_stream)
                    .map_err(|e| map_strassen_err("prepare_cuda_pinned", alloc_len as u64, e))?;
            buf.record_stream(compute_stream)
                .map_err(|e| map_strassen_err("prepare_cuda_pinned_stream", 0, e))?;
            if !data.is_empty() {
                buf.upload_sync(&data, copy_stream)
                    .map_err(|e| map_strassen_err("prepare_cuda_pinned_upload", data.len() as u64, e))?;
            }
            uploaded_bytes = uploaded_bytes.saturating_add(data.len() as u64);
            state.pinned.insert(key, buf);
            self.stats.total_device_allocations =
                self.stats.total_device_allocations.saturating_add(1);
        }
        self.stats.pinned_bytes_uploaded_last_run = uploaded_bytes;
        self.stats.pinned_bytes_uploaded_total = self
            .stats
            .pinned_bytes_uploaded_total
            .saturating_add(uploaded_bytes);
        if !required_pinned.is_empty() && uploaded_bytes == 0 {
            self.stats.warm_prepare_hits = self.stats.warm_prepare_hits.saturating_add(1);
        }

        // 4. Pre-allocate or reuse ring/staging slot DeviceBufs on copy_stream.
        state.staged.retain(|sid, _| slot_max_bytes.contains_key(sid));
        for (&slot_id, &cap) in slot_max_bytes {
            let alloc_len = cap.max(256);
            let need_alloc = state
                .staged
                .get(&slot_id)
                .is_none_or(|s| s.capacity_bytes < alloc_len);
            if need_alloc {
                let buf =
                    DeviceBuf::alloc_on_stream(Arc::clone(&driver), device, alloc_len, copy_stream)
                        .map_err(|e| map_strassen_err("prepare_cuda_slot", alloc_len as u64, e))?;
                buf.record_stream(compute_stream)
                    .map_err(|e| map_strassen_err("prepare_cuda_slot_stream", 0, e))?;
                state.staged.insert(
                    slot_id,
                    CudaStagedSlot {
                        generation: 0,
                        capacity_bytes: alloc_len,
                        buf,
                        offsets: BTreeMap::new(),
                    },
                );
                self.stats.total_device_allocations =
                    self.stats.total_device_allocations.saturating_add(1);
            } else if let Some(slot) = state.staged.get_mut(&slot_id) {
                slot.generation = 0;
                slot.offsets.clear();
            }
        }

        // 5. Pre-allocate SyncEvents for every event referenced in the schedule.
        for op in &plan.schedule {
            let ev_id = match op {
                ScheduleOp::SignalCopyReady { event, .. }
                | ScheduleOp::WaitCopyReady { event, .. }
                | ScheduleOp::SignalCopyFree { event, .. }
                | ScheduleOp::WaitCopyFree { event, .. } => Some(*event),
                _ => None,
            };
            if let Some(ev_id) = ev_id {
                if !state.events.contains_key(&ev_id) {
                    let ev = SyncEvent::new(Arc::clone(&driver), context)
                        .map_err(|e| map_strassen_err("prepare_cuda_event", 0, e))?;
                    state.events.insert(ev_id, ev);
                }
            }
        }

        self.allocations_at_ready = self.stats.total_device_allocations;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_node_cuda(
        &mut self,
        node: &OpNode,
        kernel_id: &str,
        input_descs: &[&TensorDesc],
        input_slices: &[(ValId, ArenaSlice)],
        output_descs: &[&TensorDesc],
        output_slices: &[(ValId, ArenaSlice)],
        workspace_slice: Option<&ArenaSlice>,
        weight_slot: Option<SlotRef>,
    ) -> Result<(), ExecError> {
        let cuda = self
            .engine
            .cuda_inner()
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let state = self.cuda_state.as_ref().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "CUDA state not initialized".to_owned(),
        })?;
        let arena = state.arena.as_ref().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "CUDA arena not allocated".to_owned(),
        })?;
        let stream = cuda.compute_stream();

        let ptr_of = |slice: &ArenaSlice| -> Result<CuDevicePtr, ExecError> {
            arena
                .ptr_at(slice.offset as usize)
                .map_err(|e| map_strassen_err(&node.name, 0, e))
        };

        match &node.op {
            OpKind::RmsNorm { eps, weight } => {
                let in_desc = input_descs[0];
                let dim = *in_desc.shape.last().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "rms_norm input rank 0".to_owned(),
                })?;
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = (numel / dim) as i64;
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let w_ptr = match weight {
                    Some(w) => Some(resolve_cuda_weight_ptr(state, w, weight_slot)?),
                    None => None,
                };
                match in_desc.dtype {
                    DType::Bf16 => cuda.ops().rms_norm_bf16(
                        x_ptr,
                        w_ptr,
                        out_ptr,
                        rows,
                        dim as i32,
                        eps.to_f32(),
                        stream,
                    ),
                    DType::Fp16 => cuda.ops().rms_norm_f16(
                        x_ptr,
                        w_ptr,
                        out_ptr,
                        rows,
                        dim as i32,
                        eps.to_f32(),
                        stream,
                    ),
                    DType::F32 => cuda.ops().rmsnorm_fp32(
                        x_ptr,
                        w_ptr,
                        out_ptr,
                        rows,
                        dim as i32,
                        eps.to_f32(),
                        stream,
                    ),
                    dt => Err(Error::Unsupported(format!(
                        "CUDA RmsNorm unsupported dtype {dt}"
                    ))),
                }
                .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::LayerNorm {
                eps,
                weight,
                bias,
                ..
            } => {
                let in_desc = input_descs[0];
                let dim = *in_desc.shape.last().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "layer_norm input rank 0".to_owned(),
                })?;
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / dim;
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let w_ptr = match weight {
                    Some(w) => Some(resolve_cuda_weight_ptr(state, w, weight_slot)?),
                    None => None,
                };
                let b_ptr = match bias {
                    Some(b) => Some(resolve_cuda_weight_ptr(state, b, weight_slot)?),
                    None => None,
                };
                let res = match (in_desc.dtype, cuda.conv_vae_ops()) {
                    (DType::Bf16, Some(cv)) => {
                        cv.layer_norm_affine_bf16(x_ptr, w_ptr, b_ptr, out_ptr, rows, dim, eps.to_f32(), stream)
                    }
                    (DType::Bf16, None) => cuda.ops().fused_adaln_layernorm_bf16(
                        out_ptr,
                        x_ptr,
                        w_ptr,
                        b_ptr,
                        None,
                        None,
                        rows as i64,
                        dim as i32,
                        rows.max(1) as i64,
                        eps.to_f32(),
                        stream,
                    ),
                    (DType::Fp16, Some(cv)) => {
                        cv.layer_norm_affine_f16(x_ptr, w_ptr, b_ptr, out_ptr, rows, dim, eps.to_f32(), stream)
                    }
                    (DType::Fp16, None) => cuda.ops().fused_adaln_layernorm_f16(
                        out_ptr,
                        x_ptr,
                        w_ptr,
                        b_ptr,
                        None,
                        None,
                        rows as i64,
                        dim as i32,
                        rows.max(1) as i64,
                        eps.to_f32(),
                        stream,
                    ),
                    (DType::F32, Some(cv)) => {
                        cv.layer_norm_affine_f32(x_ptr, w_ptr, b_ptr, out_ptr, rows, dim, eps.to_f32(), stream)
                    }
                    (dt, _) => Err(Error::Unsupported(format!(
                        "CUDA LayerNorm unsupported dtype {dt}"
                    ))),
                };
                res.map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::GroupNorm {
                groups,
                eps,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                if in_desc.shape.len() < 2 {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!("GroupNorm requires rank >= 2, got {:?}", in_desc.shape),
                    });
                }
                let batch = in_desc.shape[0];
                let channels = in_desc.shape[1];
                let hw: usize = in_desc.shape[2..].iter().product::<usize>().max(1);
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let w_ptr = match weight {
                    Some(w) => Some(resolve_cuda_weight_ptr(state, w, weight_slot)?),
                    None => None,
                };
                let b_ptr = match bias {
                    Some(b) => Some(resolve_cuda_weight_ptr(state, b, weight_slot)?),
                    None => None,
                };
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA GroupNorm requires conv_vae sidecar ops".to_owned(),
                })?;
                let res = match in_desc.dtype {
                    DType::Bf16 => cv.group_norm_bf16(
                        x_ptr,
                        w_ptr,
                        b_ptr,
                        out_ptr,
                        batch,
                        channels,
                        hw,
                        *groups,
                        eps.to_f32(),
                        false,
                        stream,
                    ),
                    DType::Fp16 => cv.group_norm_f16(
                        x_ptr,
                        w_ptr,
                        b_ptr,
                        out_ptr,
                        batch,
                        channels,
                        hw,
                        *groups,
                        eps.to_f32(),
                        false,
                        stream,
                    ),
                    dt => Err(Error::Unsupported(format!(
                        "CUDA GroupNorm unsupported dtype {dt}"
                    ))),
                };
                res.map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / *in_features;
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let w_ptr = resolve_cuda_weight_ptr(state, weight, weight_slot)?;
                let b_ptr = match bias {
                    Some(b) => Some(resolve_cuda_weight_ptr(state, b, weight_slot)?),
                    None => None,
                };
                dispatch_cuda_linear(
                    cuda,
                    in_desc.dtype,
                    x_ptr,
                    w_ptr,
                    b_ptr,
                    out_ptr,
                    rows,
                    *out_features,
                    *in_features,
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::ModulateLinear {
                in_features,
                out_features,
                eps,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / *in_features;
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let shift_ptr = ptr_of(&input_slices[1].1)?;
                let scale_ptr = ptr_of(&input_slices[2].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let ws_slice = workspace_slice.ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA ModulateLinear requires workspace slice for modulated input".to_owned(),
                })?;
                let x_bytes = input_slices[0].1.len;
                if ws_slice.len < x_bytes {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "CUDA ModulateLinear workspace {} B < input {} B",
                            ws_slice.len, x_bytes
                        ),
                    });
                }
                let mod_ptr = ptr_of(ws_slice)?;
                let shift_rows = input_descs[1]
                    .numel()
                    .map_err(|e| ExecError::Backend {
                        context: node.name.clone(),
                        detail: e.to_string(),
                    })?
                    / (*in_features).max(1);
                let rows_per_mod = if shift_rows <= 1 {
                    rows.max(1) as i64
                } else {
                    (rows / shift_rows).max(1) as i64
                };
                match in_desc.dtype {
                    DType::Bf16 => cuda.ops().fused_adaln_layernorm_bf16(
                        mod_ptr,
                        x_ptr,
                        None,
                        None,
                        Some(shift_ptr),
                        Some(scale_ptr),
                        rows as i64,
                        *in_features as i32,
                        rows_per_mod,
                        eps.to_f32(),
                        stream,
                    ),
                    DType::Fp16 => cuda.ops().fused_adaln_layernorm_f16(
                        mod_ptr,
                        x_ptr,
                        None,
                        None,
                        Some(shift_ptr),
                        Some(scale_ptr),
                        rows as i64,
                        *in_features as i32,
                        rows_per_mod,
                        eps.to_f32(),
                        stream,
                    ),
                    dt => Err(Error::Unsupported(format!(
                        "CUDA ModulateLinear unsupported dtype {dt}"
                    ))),
                }
                .map_err(|e| map_strassen_err(&node.name, 0, e))?;

                let w_ptr = resolve_cuda_weight_ptr(state, weight, weight_slot)?;
                let b_ptr = match bias {
                    Some(b) => Some(resolve_cuda_weight_ptr(state, b, weight_slot)?),
                    None => None,
                };
                dispatch_cuda_linear(
                    cuda,
                    in_desc.dtype,
                    mod_ptr,
                    w_ptr,
                    b_ptr,
                    out_ptr,
                    rows,
                    *out_features,
                    *in_features,
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::Attention(params) => {
                let q_desc = input_descs[0];
                let k_desc = input_descs[1];
                if q_desc.shape.len() != 4 || k_desc.shape.len() != 4 {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "CUDA Attention expects 4D BSHD [B, S, H, D], got q={:?}, k={:?}",
                            q_desc.shape, k_desc.shape
                        ),
                    });
                }
                let batch = q_desc.shape[0] as i32;
                let seq_q = q_desc.shape[1] as i32;
                let seq_k = k_desc.shape[1] as i32;
                let heads = params.heads as i32;
                let head_dim = params.head_dim as i32;
                let q_stride = (params.heads * params.head_dim) as i64;
                let kv_stride = (params.kv_heads * params.head_dim) as i64;
                let scale = params
                    .scale
                    .map_or_else(|| 1.0_f32 / (params.head_dim as f32).sqrt(), |s| s.to_f32());

                let q_ptr = ptr_of(&input_slices[0].1)?;
                let k_ptr = ptr_of(&input_slices[1].1)?;
                let v_ptr = ptr_of(&input_slices[2].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;

                let res = match kernel_id {
                    "strassen_flash_attn_d128_causal" => cuda.ops().flash_sdpa_d128_causal(
                        q_ptr, k_ptr, v_ptr, out_ptr, batch, heads, seq_q, seq_k, head_dim,
                        q_stride, kv_stride, kv_stride, q_stride, scale, stream,
                    ),
                    "strassen_flash_attn_d128" => cuda.ops().flash_sdpa_bf16(
                        q_ptr, k_ptr, v_ptr, out_ptr, batch, heads, seq_q, seq_k, head_dim,
                        q_stride, kv_stride, kv_stride, q_stride, scale, stream,
                    ),
                    "strassen_flash_attn_dense_fp16acc" => cuda.ops().flash_sdpa_bf16_fp16acc(
                        q_ptr, k_ptr, v_ptr, out_ptr, batch, heads, seq_q, seq_k, head_dim,
                        q_stride, kv_stride, kv_stride, q_stride, scale, stream,
                    ),
                    "strassen_attn_int8_mma" => {
                        let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "strassen_attn_int8_mma requires workspace slice".to_owned(),
                        })?;
                        let ws_ptr = ptr_of(ws)?;
                        cuda.ops().attn_int8_dense_bf16(
                            q_ptr, k_ptr, v_ptr, out_ptr, None, ws_ptr, ws.len as usize, batch,
                            heads, seq_q, seq_k, head_dim, q_stride, kv_stride, kv_stride,
                            q_stride, scale, None, None, stream,
                        )
                    }
                    "strassen_attn_block_sparse_int8_mma" => {
                        let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "strassen_attn_block_sparse_int8_mma requires workspace slice"
                                .to_owned(),
                        })?;
                        let ws_ptr = ptr_of(ws)?;
                        cuda.ops().attn_sol_bf16(
                            q_ptr, k_ptr, v_ptr, out_ptr, None, ws_ptr, ws.len as usize, batch,
                            heads, seq_q, seq_k, head_dim, q_stride, kv_stride, kv_stride,
                            q_stride, scale, 0.0, 0, 0, None, None, stream,
                        )
                    }
                    "cudnn_sdpa_fa3_hopper_causal" | "cudnn_sdpa_causal_prepared" => {
                        match q_desc.dtype {
                            DType::Fp16 => cuda.ops().cudnn_sdpa_causal_f16_with_workspace(
                                q_ptr,
                                k_ptr,
                                v_ptr,
                                out_ptr,
                                batch,
                                heads,
                                seq_q,
                                seq_k,
                                head_dim,
                                q_stride,
                                kv_stride,
                                kv_stride,
                                q_stride,
                                scale,
                                Some(cuda.cublas_workspace()),
                                stream,
                            ),
                            _ => cuda.ops().cudnn_sdpa_causal_bf16_with_workspace(
                                q_ptr,
                                k_ptr,
                                v_ptr,
                                out_ptr,
                                batch,
                                heads,
                                seq_q,
                                seq_k,
                                head_dim,
                                q_stride,
                                kv_stride,
                                kv_stride,
                                q_stride,
                                scale,
                                Some(cuda.cublas_workspace()),
                                stream,
                            ),
                        }
                    }
                    _ => match q_desc.dtype {
                        DType::Fp16 => cuda.ops().cudnn_sdpa_f16_with_workspace(
                            q_ptr,
                            k_ptr,
                            v_ptr,
                            out_ptr,
                            batch,
                            heads,
                            seq_q,
                            seq_k,
                            head_dim,
                            q_stride,
                            kv_stride,
                            kv_stride,
                            q_stride,
                            scale,
                            Some(cuda.cublas_workspace()),
                            stream,
                        ),
                        _ => cuda.ops().cudnn_sdpa_bf16_with_workspace(
                            q_ptr,
                            k_ptr,
                            v_ptr,
                            out_ptr,
                            batch,
                            heads,
                            seq_q,
                            seq_k,
                            head_dim,
                            q_stride,
                            kv_stride,
                            kv_stride,
                            q_stride,
                            scale,
                            Some(cuda.cublas_workspace()),
                            stream,
                        ),
                    },
                };
                res.map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::RoPE {
                head_dim,
                interleaved,
                ..
            } => {
                if input_slices.len() < 3 {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: "CUDA RoPE requires [x, cos, sin] inputs".to_owned(),
                    });
                }
                let x_desc = input_descs[0];
                let batch = x_desc.shape[0] as i32;
                let seq = x_desc.shape[1] as i32;
                let heads = x_desc.shape[2] as i32;
                let seq_stride = (heads as i64) * (*head_dim as i64);
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let cos_ptr = ptr_of(&input_slices[1].1)?;
                let sin_ptr = ptr_of(&input_slices[2].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                cuda.dtod_async(out_ptr, x_ptr, input_slices[0].1.len as usize)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                cuda.ops()
                    .rope_4d_bf16(
                        out_ptr,
                        None,
                        cos_ptr,
                        sin_ptr,
                        batch,
                        seq,
                        heads,
                        *head_dim as i32,
                        seq_stride,
                        0,
                        *interleaved,
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::QkNormRope {
                heads,
                kv_heads,
                head_dim,
                eps,
                interleaved,
                q_weight,
                k_weight,
            } => {
                let q_desc = input_descs[0];
                let batch = q_desc.shape[0] as i32;
                let seq = q_desc.shape[1] as i32;
                let q_ptr = ptr_of(&input_slices[0].1)?;
                let k_ptr = ptr_of(&input_slices[1].1)?;
                let cos_ptr = ptr_of(&input_slices[2].1)?;
                let sin_ptr = ptr_of(&input_slices[3].1)?;
                let q_out = ptr_of(&output_slices[0].1)?;
                let k_out = ptr_of(&output_slices[1].1)?;
                let qw_ptr = resolve_cuda_weight_ptr(state, q_weight, weight_slot)?;
                let kw_ptr = resolve_cuda_weight_ptr(state, k_weight, weight_slot)?;

                cuda.dtod_async(q_out, q_ptr, input_slices[0].1.len as usize)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                cuda.dtod_async(k_out, k_ptr, input_slices[1].1.len as usize)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;

                let q_stride = (*heads * *head_dim) as i64;
                let k_stride = (*kv_heads * *head_dim) as i64;
                if heads == kv_heads {
                    cuda.ops()
                        .fused_qk_rmsnorm_rope_bf16(
                            q_out,
                            Some(k_out),
                            Some(qw_ptr),
                            Some(kw_ptr),
                            cos_ptr,
                            sin_ptr,
                            batch,
                            seq,
                            *heads as i32,
                            *head_dim as i32,
                            *head_dim as i32,
                            q_stride,
                            k_stride,
                            *interleaved,
                            eps.to_f32(),
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else {
                    cuda.ops()
                        .fused_qk_rmsnorm_rope_bf16(
                            q_out,
                            None,
                            Some(qw_ptr),
                            None,
                            cos_ptr,
                            sin_ptr,
                            batch,
                            seq,
                            *heads as i32,
                            *head_dim as i32,
                            *head_dim as i32,
                            q_stride,
                            0,
                            *interleaved,
                            eps.to_f32(),
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    cuda.ops()
                        .fused_qk_rmsnorm_rope_bf16(
                            k_out,
                            None,
                            Some(kw_ptr),
                            None,
                            cos_ptr,
                            sin_ptr,
                            batch,
                            seq,
                            *kv_heads as i32,
                            *head_dim as i32,
                            *head_dim as i32,
                            k_stride,
                            0,
                            *interleaved,
                            eps.to_f32(),
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                }
            }
            OpKind::SiluMul => {
                let gate_desc = input_descs[0];
                let dim = *gate_desc.shape.last().unwrap_or(&1);
                let numel = gate_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = (numel / dim.max(1)) as i64;
                let gate_ptr = ptr_of(&input_slices[0].1)?;
                let up_ptr = ptr_of(&input_slices[1].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                match gate_desc.dtype {
                    DType::Bf16 => cuda
                        .ops()
                        .silu_mul_bf16(
                            gate_ptr,
                            Some(up_ptr),
                            out_ptr,
                            rows,
                            dim as i32,
                            dim as i64,
                            dim as i64,
                            true,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e)),
                    DType::F32 => {
                        cuda.ops()
                            .silu_f32(gate_ptr, out_ptr, numel as i64, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "CUDA F32 SiluMul requires conv_vae sidecar ops".to_owned(),
                        })?;
                        cv.mul_elementwise(DType::F32, out_ptr, up_ptr, out_ptr, numel, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))
                    }
                    DType::Fp16 => {
                        cuda.ops()
                            .silu_f16(gate_ptr, out_ptr, numel as i64, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "CUDA FP16 SiluMul requires conv_vae sidecar ops".to_owned(),
                        })?;
                        cv.mul_elementwise(DType::Fp16, out_ptr, up_ptr, out_ptr, numel, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))
                    }
                    dt => Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!("CUDA SiluMul unsupported dtype {dt}"),
                    }),
                }
            }
            OpKind::Conv2d {
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                groups,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let batch = in_desc.shape[0];
                let h_in = in_desc.shape[2];
                let w_in = in_desc.shape[3];
                let h_out = out_desc.shape[2];
                let w_out = out_desc.shape[3];
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let w_ptr = resolve_cuda_weight_ptr(state, weight, weight_slot)?;
                let b_ptr = match bias {
                    Some(b) => Some(resolve_cuda_weight_ptr(state, b, weight_slot)?),
                    None => None,
                };
                if *groups == *in_channels && *groups == *out_channels && *groups > 1 {
                    let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: "CUDA depthwise Conv2d requires conv_vae sidecar ops".to_owned(),
                    })?;
                    return cv
                        .depthwise_conv2d(
                            in_desc.dtype,
                            x_ptr,
                            w_ptr,
                            b_ptr,
                            out_ptr,
                            batch,
                            *in_channels,
                            h_in,
                            w_in,
                            kernel[0],
                            kernel[1],
                            padding[0],
                            padding[1],
                            stride[0],
                            stride[1],
                            1,
                            1,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e));
                }
                match in_desc.dtype {
                    DType::Bf16 => {
                        cuda.ops()
                            .cudnn_conv2d_bf16(
                                x_ptr,
                                w_ptr,
                                out_ptr,
                                batch as i32,
                                *in_channels as i32,
                                h_in as i32,
                                w_in as i32,
                                *out_channels as i32,
                                kernel[0] as i32,
                                kernel[1] as i32,
                                stride[0] as i32,
                                stride[1] as i32,
                                padding[0] as i32,
                                padding[1] as i32,
                                1,
                                1,
                                cuda.cublas_workspace(),
                                stream,
                            )
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        if let Some(bp) = b_ptr {
                            let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                                context: node.name.clone(),
                                detail: "CUDA Conv2d bias requires conv_vae sidecar ops".to_owned(),
                            })?;
                            cv.add_nchw_bias_bf16(
                                out_ptr,
                                bp,
                                batch,
                                *out_channels,
                                h_out * w_out,
                                stream,
                            )
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        }
                        Ok(())
                    }
                    DType::Fp16 => {
                        cuda.ops()
                            .cudnn_conv2d_f16(
                                x_ptr,
                                w_ptr,
                                out_ptr,
                                batch as i32,
                                *in_channels as i32,
                                h_in as i32,
                                w_in as i32,
                                *out_channels as i32,
                                kernel[0] as i32,
                                kernel[1] as i32,
                                stride[0] as i32,
                                stride[1] as i32,
                                padding[0] as i32,
                                padding[1] as i32,
                                1,
                                1,
                                cuda.cublas_workspace(),
                                stream,
                            )
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        if let Some(bp) = b_ptr {
                            let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                                context: node.name.clone(),
                                detail: "CUDA Conv2d bias requires conv_vae sidecar ops".to_owned(),
                            })?;
                            cv.add_nchw_bias_f16(
                                out_ptr,
                                bp,
                                batch,
                                *out_channels,
                                h_out * w_out,
                                stream,
                            )
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        }
                        Ok(())
                    }
                    DType::F32 => {
                        let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "CUDA F32 Conv2d requires conv_vae sidecar ops".to_owned(),
                        })?;
                        let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "CUDA F32 Conv2d requires workspace slice".to_owned(),
                        })?;
                        let half = (ws.len as usize) / 2;
                        let col_view = ArenaSliceMemView {
                            ptr: ptr_of(ws)?,
                            bytes: half,
                        };
                        let out_view = ArenaSliceMemView {
                            ptr: ptr_of(ws)? + half as u64,
                            bytes: (ws.len as usize) - half,
                        };
                        cv.conv2d_f32(
                            cuda.cublas(),
                            x_ptr,
                            w_ptr,
                            b_ptr,
                            out_ptr,
                            batch,
                            *in_channels,
                            h_in,
                            w_in,
                            *out_channels,
                            kernel[0],
                            kernel[1],
                            padding[0],
                            padding[1],
                            stride[0],
                            stride[1],
                            1,
                            1,
                            &col_view,
                            &out_view,
                            cuda.cublas_workspace(),
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                    }
                    dt => Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!("CUDA Conv2d unsupported dtype {dt}"),
                    }),
                }
            }
            OpKind::Conv3d {
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                weight,
                bias,
                ..
            } => {
                let in_desc = input_descs[0];
                let batch = in_desc.shape[0] as i32;
                let t_in = in_desc.shape[2] as i32;
                let h_in = in_desc.shape[3] as i32;
                let w_in = in_desc.shape[4] as i32;
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let w_ptr = resolve_cuda_weight_ptr(state, weight, weight_slot)?;
                let b_ptr = match bias {
                    Some(b) => Some(resolve_cuda_weight_ptr(state, b, weight_slot)?),
                    None => None,
                };
                let res = match in_desc.dtype {
                    DType::Bf16 => cuda.ops().conv3d_bf16(
                        x_ptr,
                        w_ptr,
                        b_ptr,
                        out_ptr,
                        batch,
                        *in_channels as i32,
                        t_in,
                        h_in,
                        w_in,
                        *out_channels as i32,
                        kernel[0] as i32,
                        kernel[1] as i32,
                        kernel[2] as i32,
                        stride[0] as i32,
                        stride[1] as i32,
                        stride[2] as i32,
                        padding[0] as i32,
                        padding[0] as i32,
                        padding[1] as i32,
                        padding[2] as i32,
                        stream,
                    ),
                    DType::Fp16 => cuda.ops().conv3d_f16(
                        x_ptr,
                        w_ptr,
                        b_ptr,
                        out_ptr,
                        batch,
                        *in_channels as i32,
                        t_in,
                        h_in,
                        w_in,
                        *out_channels as i32,
                        kernel[0] as i32,
                        kernel[1] as i32,
                        kernel[2] as i32,
                        stride[0] as i32,
                        stride[1] as i32,
                        stride[2] as i32,
                        padding[0] as i32,
                        padding[0] as i32,
                        padding[1] as i32,
                        padding[2] as i32,
                        stream,
                    ),
                    DType::F32 => cuda.ops().conv3d_f32(
                        x_ptr,
                        w_ptr,
                        b_ptr,
                        out_ptr,
                        batch,
                        *in_channels as i32,
                        t_in,
                        h_in,
                        w_in,
                        *out_channels as i32,
                        kernel[0] as i32,
                        kernel[1] as i32,
                        kernel[2] as i32,
                        stride[0] as i32,
                        stride[1] as i32,
                        stride[2] as i32,
                        padding[0] as i32,
                        padding[0] as i32,
                        padding[1] as i32,
                        padding[2] as i32,
                        stream,
                    ),
                    dt => Err(Error::Unsupported(format!(
                        "CUDA Conv3d unsupported dtype {dt}"
                    ))),
                };
                res.map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::Elementwise(ew) => {
                let out_desc = output_descs[0];
                let numel = out_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let a_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let res = match ew {
                    ElementwiseOp::Add => {
                        let b_ptr = ptr_of(&input_slices[1].1)?;
                        match out_desc.dtype {
                            DType::Bf16 => {
                                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                                    context: node.name.clone(),
                                    detail: "CUDA BF16 Add requires conv_vae ops".to_owned(),
                                })?;
                                cv.add_residual_bf16(out_ptr, a_ptr, b_ptr, numel, stream)
                            }
                            DType::Fp16 => {
                                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                                    context: node.name.clone(),
                                    detail: "CUDA FP16 Add requires conv_vae ops".to_owned(),
                                })?;
                                cv.add_residual_f16(out_ptr, a_ptr, b_ptr, numel, stream)
                            }
                            DType::F32 => {
                                cuda.dtod_async(out_ptr, a_ptr, input_slices[0].1.len as usize)
                                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                cuda.ops().add_f32_inplace(out_ptr, b_ptr, numel as i64, stream)
                            }
                            dt => Err(Error::Unsupported(format!(
                                "CUDA Add unsupported dtype {dt}"
                            ))),
                        }
                    }
                    ElementwiseOp::Sub => {
                        let b_ptr = ptr_of(&input_slices[1].1)?;
                        match out_desc.dtype {
                            DType::Bf16 => {
                                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                                    context: node.name.clone(),
                                    detail: "CUDA BF16 Sub requires conv_vae ops".to_owned(),
                                })?;
                                cv.scale_bf16(b_ptr, out_ptr, -1.0, numel, stream)
                                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                cv.add_residual_bf16(out_ptr, a_ptr, out_ptr, numel, stream)
                            }
                            DType::Fp16 => {
                                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                                    context: node.name.clone(),
                                    detail: "CUDA FP16 Sub requires conv_vae ops".to_owned(),
                                })?;
                                cv.scale_f16(b_ptr, out_ptr, -1.0, numel, stream)
                                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                cv.add_residual_f16(out_ptr, a_ptr, out_ptr, numel, stream)
                            }
                            DType::F32 => {
                                cuda.dtod_async(out_ptr, b_ptr, input_slices[1].1.len as usize)
                                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                cuda.ops()
                                    .scale_f32_inplace(out_ptr, -1.0, numel as i64, stream)
                                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                cuda.ops().add_f32_inplace(out_ptr, a_ptr, numel as i64, stream)
                            }
                            dt => Err(Error::Unsupported(format!(
                                "CUDA Sub unsupported dtype {dt}"
                            ))),
                        }
                    }
                    ElementwiseOp::Mul => {
                        let b_ptr = ptr_of(&input_slices[1].1)?;
                        let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "CUDA Mul requires conv_vae ops".to_owned(),
                        })?;
                        cv.mul_elementwise(out_desc.dtype, a_ptr, b_ptr, out_ptr, numel, stream)
                    }
                    ElementwiseOp::Silu => match out_desc.dtype {
                        DType::Bf16 => cuda.ops().silu_bf16(a_ptr, out_ptr, numel as i64, stream),
                        DType::Fp16 => cuda.ops().silu_f16(a_ptr, out_ptr, numel as i64, stream),
                        DType::F32 => cuda.ops().silu_f32(a_ptr, out_ptr, numel as i64, stream),
                        dt => Err(Error::Unsupported(format!(
                            "CUDA Silu unsupported dtype {dt}"
                        ))),
                    },
                    ElementwiseOp::Gelu => match out_desc.dtype {
                        DType::Bf16 => {
                            cuda.ops().gelu_tanh_bf16(a_ptr, out_ptr, numel as i64, stream)
                        }
                        DType::Fp16 | DType::F32 => {
                            let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                                context: node.name.clone(),
                                detail: "CUDA Gelu requires conv_vae ops".to_owned(),
                            })?;
                            cv.unary(out_desc.dtype, a_ptr, out_ptr, 6, 0.0, numel, stream)
                        }
                        dt => Err(Error::Unsupported(format!(
                            "CUDA Gelu unsupported dtype {dt}"
                        ))),
                    },
                    ElementwiseOp::Scale(s) => match out_desc.dtype {
                        DType::Bf16 => {
                            let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                                context: node.name.clone(),
                                detail: "CUDA BF16 Scale requires conv_vae ops".to_owned(),
                            })?;
                            cv.scale_bf16(a_ptr, out_ptr, s.to_f32(), numel, stream)
                        }
                        DType::Fp16 => {
                            let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                                context: node.name.clone(),
                                detail: "CUDA FP16 Scale requires conv_vae ops".to_owned(),
                            })?;
                            cv.scale_f16(a_ptr, out_ptr, s.to_f32(), numel, stream)
                        }
                        DType::F32 => {
                            cuda.dtod_async(out_ptr, a_ptr, input_slices[0].1.len as usize)
                                .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                            cuda.ops()
                                .scale_f32_inplace(out_ptr, s.to_f32(), numel as i64, stream)
                        }
                        dt => Err(Error::Unsupported(format!(
                            "CUDA Scale unsupported dtype {dt}"
                        ))),
                    },
                };
                res.map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::Cast { target } => {
                let in_desc = input_descs[0];
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let src_code = dtype_to_cast_code(in_desc.dtype)?;
                let dst_code = dtype_to_cast_code(*target)?;
                let src_ptr = ptr_of(&input_slices[0].1)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                cuda.ops()
                    .cast_dtype(src_ptr, dst_ptr, numel as i64, src_code, dst_code, stream)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::Reshape { .. } => {
                let src_ptr = ptr_of(&input_slices[0].1)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                cuda.dtod_async(dst_ptr, src_ptr, input_slices[0].1.len as usize)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::Slice { axis, start, len } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let elem_bytes = in_desc.dtype.byte_size();
                let outer: usize = in_desc.shape[..*axis].iter().product();
                let inner: usize = in_desc.shape[*axis + 1..].iter().product();
                let in_axis = in_desc.shape[*axis];
                let src_ptr = ptr_of(&input_slices[0].1)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                let row_width_bytes = (*len) * inner * elem_bytes;
                let src_pitch = in_axis * inner * elem_bytes;
                let src_x_bytes = (*start) * inner * elem_bytes;
                if outer == 1 {
                    cuda.dtod_async(dst_ptr, src_ptr + src_x_bytes as u64, row_width_bytes)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else {
                    let _ = out_desc;
                    cuda.memcpy_2d_dtod_async(
                        dst_ptr,
                        row_width_bytes,
                        0,
                        src_ptr,
                        src_pitch,
                        src_x_bytes,
                        row_width_bytes,
                        outer,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
                }
            }
            OpKind::Concat { axis } => {
                let out_desc = output_descs[0];
                let elem_bytes = out_desc.dtype.byte_size();
                let outer: usize = out_desc.shape[..*axis].iter().product();
                let inner: usize = out_desc.shape[*axis + 1..].iter().product();
                let dst_pitch = out_desc.shape[*axis] * inner * elem_bytes;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                let mut dst_axis_offset = 0usize;
                for (inp_desc, (_, inp_slice)) in input_descs.iter().zip(input_slices.iter()) {
                    let src_ptr = ptr_of(inp_slice)?;
                    let chunk_axis = inp_desc.shape[*axis];
                    let width_bytes = chunk_axis * inner * elem_bytes;
                    let dst_x_bytes = dst_axis_offset * inner * elem_bytes;
                    if outer == 1 {
                        cuda.dtod_async(dst_ptr + dst_x_bytes as u64, src_ptr, width_bytes)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    } else {
                        cuda.memcpy_2d_dtod_async(
                            dst_ptr,
                            dst_pitch,
                            dst_x_bytes,
                            src_ptr,
                            width_bytes,
                            0,
                            width_bytes,
                            outer,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    }
                    dst_axis_offset += chunk_axis;
                }
                Ok(())
            }
            OpKind::AllToAll { world_size, .. } => {
                if *world_size <= 1 {
                    let src_ptr = ptr_of(&input_slices[0].1)?;
                    let dst_ptr = ptr_of(&output_slices[0].1)?;
                    cuda.dtod_async(dst_ptr, src_ptr, input_slices[0].1.len as usize)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else {
                    Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "CUDA AllToAll with world_size={world_size} requires multi-GPU ProcessGroup binding"
                        ),
                    })
                }
            }
            OpKind::BlockEnter(_) | OpKind::BlockExit(_) | OpKind::WeightH2D { .. } => Ok(()),
        }
    }
}

#[cfg(feature = "cuda")]
fn dtype_to_cast_code(dtype: DType) -> Result<i32, ExecError> {
    match dtype {
        DType::F32 => Ok(0),
        DType::Bf16 => Ok(1),
        DType::Fp16 => Ok(2),
        other => Err(ExecError::Backend {
            context: "cast_dtype".to_owned(),
            detail: format!("unsupported CUDA cast dtype {other}"),
        }),
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn dispatch_cuda_linear(
    cuda: &CudaEngineInner,
    dtype: DType,
    x_ptr: CuDevicePtr,
    w_ptr: CuDevicePtr,
    b_ptr: Option<CuDevicePtr>,
    out_ptr: CuDevicePtr,
    rows: usize,
    out_features: usize,
    in_features: usize,
    stream: crate::cuda_ffi::StreamHandle,
) -> Result<(), Error> {
    let ws = cuda.cublas_workspace();
    match dtype {
        DType::Bf16 => {
            let fused = match b_ptr {
                Some(bp) => cuda.cublas().try_linear_bf16_with_bias(
                    x_ptr,
                    w_ptr,
                    bp,
                    out_ptr,
                    rows,
                    out_features,
                    in_features,
                    ws,
                    stream,
                )?,
                None => false,
            };
            if !fused {
                cuda.cublas().linear_bf16(
                    x_ptr,
                    w_ptr,
                    out_ptr,
                    rows,
                    out_features,
                    in_features,
                    ws,
                    stream,
                )?;
                if let Some(bp) = b_ptr {
                    cuda.ops()
                        .add_bias_bf16(out_ptr, bp, rows as i64, out_features as i32, stream)?;
                }
            }
            Ok(())
        }
        DType::Fp16 => {
            let fused = match b_ptr {
                Some(bp) => cuda.cublas().try_linear_fp16_with_bias(
                    x_ptr,
                    w_ptr,
                    bp,
                    out_ptr,
                    rows,
                    out_features,
                    in_features,
                    ws,
                    stream,
                )?,
                None => false,
            };
            if !fused {
                cuda.cublas().linear_fp16(
                    x_ptr,
                    w_ptr,
                    out_ptr,
                    rows,
                    out_features,
                    in_features,
                    ws,
                    stream,
                )?;
                if let Some(bp) = b_ptr {
                    cuda.ops()
                        .add_bias_f16(out_ptr, bp, rows as i64, out_features as i32, stream)?;
                }
            }
            Ok(())
        }
        DType::F32 => {
            cuda.cublas().linear_f32(
                x_ptr,
                w_ptr,
                out_ptr,
                rows,
                out_features,
                in_features,
                ws,
                stream,
            )?;
            if let Some(bp) = b_ptr {
                cuda.ops()
                    .add_bias_f32(out_ptr, bp, rows as i64, out_features as i32, stream)?;
            }
            Ok(())
        }
        dt => Err(Error::Unsupported(format!(
            "CUDA Linear unsupported activation dtype {dt}"
        ))),
    }
}

// ============================================================================
// Complete Exact FP32-Accumulated CPU Execution Backend
// ============================================================================

impl LiveExecBackend {
    fn execute_node_cpu(
        &mut self,
        node: &OpNode,
        input_descs: &[&TensorDesc],
        input_slices: &[(ValId, ArenaSlice)],
        output_descs: &[&TensorDesc],
        output_slices: &[(ValId, ArenaSlice)],
        weight_slot: Option<SlotRef>,
    ) -> Result<(), ExecError> {
        match &node.op {
            OpKind::BlockEnter(_) | OpKind::BlockExit(_) | OpKind::WeightH2D { .. } => Ok(()),
            OpKind::RmsNorm { eps, weight } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let dim = *in_desc.shape.last().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "rms_norm input rank 0".to_owned(),
                })?;
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / dim;
                let w_pair = match weight {
                    Some(w) => Some((
                        resolve_cpu_weight_slice(&self.cpu_pinned, &self.cpu_staged, w, weight_slot)?
                            .to_vec(),
                        weight_dtype(w)?,
                    )),
                    None => None,
                };
                let eps_f32 = eps.to_f32();
                for r in 0..rows {
                    let row_base = r * dim;
                    let mut sum_sq = 0.0_f32;
                    for c in 0..dim {
                        let v = read_elem_f32(&self.cpu_arena, in_off, row_base + c, in_desc.dtype)?;
                        sum_sq += v * v;
                    }
                    let inv_rms = 1.0_f32 / (sum_sq / (dim as f32) + eps_f32).sqrt();
                    for c in 0..dim {
                        let v = read_elem_f32(&self.cpu_arena, in_off, row_base + c, in_desc.dtype)?;
                        let scale = match &w_pair {
                            Some((wb, wdt)) => read_elem_f32(wb, 0, c, *wdt)?,
                            None => 1.0_f32,
                        };
                        write_elem_f32(
                            &mut self.cpu_arena,
                            out_off,
                            row_base + c,
                            out_desc.dtype,
                            v * inv_rms * scale,
                        )?;
                    }
                }
                Ok(())
            }
            OpKind::LayerNorm {
                eps,
                weight,
                bias,
                ..
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let dim = *in_desc.shape.last().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "layer_norm input rank 0".to_owned(),
                })?;
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / dim;
                let w_pair = match weight {
                    Some(w) => Some((
                        resolve_cpu_weight_slice(&self.cpu_pinned, &self.cpu_staged, w, weight_slot)?
                            .to_vec(),
                        weight_dtype(w)?,
                    )),
                    None => None,
                };
                let b_pair = match bias {
                    Some(b) => Some((
                        resolve_cpu_weight_slice(&self.cpu_pinned, &self.cpu_staged, b, weight_slot)?
                            .to_vec(),
                        weight_dtype(b)?,
                    )),
                    None => None,
                };
                let eps_f32 = eps.to_f32();
                for r in 0..rows {
                    let row_base = r * dim;
                    let mut mean = 0.0_f32;
                    for c in 0..dim {
                        mean += read_elem_f32(&self.cpu_arena, in_off, row_base + c, in_desc.dtype)?;
                    }
                    mean /= dim as f32;
                    let mut var = 0.0_f32;
                    for c in 0..dim {
                        let d = read_elem_f32(&self.cpu_arena, in_off, row_base + c, in_desc.dtype)?
                            - mean;
                        var += d * d;
                    }
                    let inv_std = 1.0_f32 / (var / (dim as f32) + eps_f32).sqrt();
                    for c in 0..dim {
                        let d = read_elem_f32(&self.cpu_arena, in_off, row_base + c, in_desc.dtype)?
                            - mean;
                        let mut v = d * inv_std;
                        if let Some((wb, wdt)) = &w_pair {
                            v *= read_elem_f32(wb, 0, c, *wdt)?;
                        }
                        if let Some((bb, bdt)) = &b_pair {
                            v += read_elem_f32(bb, 0, c, *bdt)?;
                        }
                        write_elem_f32(&mut self.cpu_arena, out_off, row_base + c, out_desc.dtype, v)?;
                    }
                }
                Ok(())
            }
            OpKind::GroupNorm {
                groups,
                eps,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                if in_desc.shape.len() < 2 {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!("GroupNorm requires rank >= 2, got {:?}", in_desc.shape),
                    });
                }
                let batch = in_desc.shape[0];
                let channels = in_desc.shape[1];
                let spatial: usize = in_desc.shape[2..].iter().product::<usize>().max(1);
                if *groups == 0 || !channels.is_multiple_of(*groups) {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "GroupNorm channels={channels} not divisible by groups={groups}"
                        ),
                    });
                }
                let ch_per_group = channels / *groups;
                let group_elems = ch_per_group * spatial;
                let w_pair = match weight {
                    Some(w) => Some((
                        resolve_cpu_weight_slice(&self.cpu_pinned, &self.cpu_staged, w, weight_slot)?
                            .to_vec(),
                        weight_dtype(w)?,
                    )),
                    None => None,
                };
                let b_pair = match bias {
                    Some(b) => Some((
                        resolve_cpu_weight_slice(&self.cpu_pinned, &self.cpu_staged, b, weight_slot)?
                            .to_vec(),
                        weight_dtype(b)?,
                    )),
                    None => None,
                };
                let eps_f32 = eps.to_f32();
                for n in 0..batch {
                    for g in 0..*groups {
                        let c_start = g * ch_per_group;
                        let mut mean = 0.0_f32;
                        for c in c_start..(c_start + ch_per_group) {
                            let base = (n * channels + c) * spatial;
                            for s in 0..spatial {
                                mean += read_elem_f32(&self.cpu_arena, in_off, base + s, in_desc.dtype)?;
                            }
                        }
                        mean /= group_elems as f32;
                        let mut var = 0.0_f32;
                        for c in c_start..(c_start + ch_per_group) {
                            let base = (n * channels + c) * spatial;
                            for s in 0..spatial {
                                let d = read_elem_f32(&self.cpu_arena, in_off, base + s, in_desc.dtype)?
                                    - mean;
                                var += d * d;
                            }
                        }
                        let inv_std = 1.0_f32 / (var / (group_elems as f32) + eps_f32).sqrt();
                        for c in c_start..(c_start + ch_per_group) {
                            let wv = match &w_pair {
                                Some((wb, wdt)) => read_elem_f32(wb, 0, c, *wdt)?,
                                None => 1.0_f32,
                            };
                            let bv = match &b_pair {
                                Some((bb, bdt)) => read_elem_f32(bb, 0, c, *bdt)?,
                                None => 0.0_f32,
                            };
                            let base = (n * channels + c) * spatial;
                            for s in 0..spatial {
                                let d = read_elem_f32(&self.cpu_arena, in_off, base + s, in_desc.dtype)?
                                    - mean;
                                let v = d * inv_std * wv + bv;
                                write_elem_f32(
                                    &mut self.cpu_arena,
                                    out_off,
                                    base + s,
                                    out_desc.dtype,
                                    v,
                                )?;
                            }
                        }
                    }
                }
                Ok(())
            }
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / *in_features;
                let w_bytes =
                    resolve_cpu_weight_slice(&self.cpu_pinned, &self.cpu_staged, weight, weight_slot)?
                        .to_vec();
                let w_dt = weight_dtype(weight)?;
                let b_pair = match bias {
                    Some(b) => Some((
                        resolve_cpu_weight_slice(&self.cpu_pinned, &self.cpu_staged, b, weight_slot)?
                            .to_vec(),
                        weight_dtype(b)?,
                    )),
                    None => None,
                };
                for m in 0..rows {
                    let x_row = m * *in_features;
                    let y_row = m * *out_features;
                    for n in 0..*out_features {
                        let mut acc = match &b_pair {
                            Some((bb, bdt)) => read_elem_f32(bb, 0, n, *bdt)?,
                            None => 0.0_f32,
                        };
                        let w_row = n * *in_features;
                        for k in 0..*in_features {
                            let xv = read_elem_f32(&self.cpu_arena, in_off, x_row + k, in_desc.dtype)?;
                            let wv = read_elem_f32(&w_bytes, 0, w_row + k, w_dt)?;
                            acc += xv * wv;
                        }
                        write_elem_f32(&mut self.cpu_arena, out_off, y_row + n, out_desc.dtype, acc)?;
                    }
                }
                Ok(())
            }
            OpKind::ModulateLinear {
                in_features,
                out_features,
                eps,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let shift_desc = input_descs[1];
                let scale_desc = input_descs[2];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let shift_off = input_slices[1].1.offset as usize;
                let scale_off = input_slices[2].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / *in_features;
                let shift_rows = shift_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })? / (*in_features).max(1);
                let rows_per_mod = if shift_rows <= 1 {
                    rows.max(1)
                } else {
                    (rows / shift_rows).max(1)
                };
                let w_bytes =
                    resolve_cpu_weight_slice(&self.cpu_pinned, &self.cpu_staged, weight, weight_slot)?
                        .to_vec();
                let w_dt = weight_dtype(weight)?;
                let b_pair = match bias {
                    Some(b) => Some((
                        resolve_cpu_weight_slice(&self.cpu_pinned, &self.cpu_staged, b, weight_slot)?
                            .to_vec(),
                        weight_dtype(b)?,
                    )),
                    None => None,
                };
                let eps_f32 = eps.to_f32();
                let mut mod_row = vec![0.0_f32; *in_features];
                for m in 0..rows {
                    let x_row = m * *in_features;
                    let mod_r = (m / rows_per_mod).min(shift_rows.saturating_sub(1));
                    let mut mean = 0.0_f32;
                    for k in 0..*in_features {
                        mean += read_elem_f32(&self.cpu_arena, in_off, x_row + k, in_desc.dtype)?;
                    }
                    mean /= *in_features as f32;
                    let mut var = 0.0_f32;
                    for k in 0..*in_features {
                        let d = read_elem_f32(&self.cpu_arena, in_off, x_row + k, in_desc.dtype)?
                            - mean;
                        var += d * d;
                    }
                    let inv_std = 1.0_f32 / (var / (*in_features as f32) + eps_f32).sqrt();
                    for (k, slot) in mod_row.iter_mut().enumerate() {
                        let d = read_elem_f32(&self.cpu_arena, in_off, x_row + k, in_desc.dtype)?
                            - mean;
                        let sh = read_elem_f32(
                            &self.cpu_arena,
                            shift_off,
                            mod_r * *in_features + k,
                            shift_desc.dtype,
                        )?;
                        let sc = read_elem_f32(
                            &self.cpu_arena,
                            scale_off,
                            mod_r * *in_features + k,
                            scale_desc.dtype,
                        )?;
                        *slot = (d * inv_std) * (1.0_f32 + sc) + sh;
                    }
                    let y_row = m * *out_features;
                    for n in 0..*out_features {
                        let mut acc = match &b_pair {
                            Some((bb, bdt)) => read_elem_f32(bb, 0, n, *bdt)?,
                            None => 0.0_f32,
                        };
                        let w_row = n * *in_features;
                        for (k, &mv) in mod_row.iter().enumerate() {
                            let wv = read_elem_f32(&w_bytes, 0, w_row + k, w_dt)?;
                            acc += mv * wv;
                        }
                        write_elem_f32(&mut self.cpu_arena, out_off, y_row + n, out_desc.dtype, acc)?;
                    }
                }
                Ok(())
            }
            OpKind::Attention(params) => {
                let q_desc = input_descs[0];
                let k_desc = input_descs[1];
                let v_desc = input_descs[2];
                let out_desc = output_descs[0];
                if q_desc.shape.len() != 4 || k_desc.shape.len() != 4 || v_desc.shape.len() != 4 {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "Attention expects 4D BSHD [B, S, H, D], got q={:?}, k={:?}, v={:?}",
                            q_desc.shape, k_desc.shape, v_desc.shape
                        ),
                    });
                }
                let batch = q_desc.shape[0];
                let seq_q = q_desc.shape[1];
                let heads = params.heads;
                let kv_heads = params.kv_heads;
                let head_dim = params.head_dim;
                let seq_k = k_desc.shape[1];
                if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!("Attention heads={heads} not divisible by kv_heads={kv_heads}"),
                    });
                }
                let heads_per_kv = heads / kv_heads;
                let scale = params
                    .scale
                    .map_or_else(|| 1.0_f32 / (head_dim as f32).sqrt(), |s| s.to_f32());
                let q_off = input_slices[0].1.offset as usize;
                let k_off = input_slices[1].1.offset as usize;
                let v_off = input_slices[2].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;

                let mut scores = vec![0.0_f32; seq_k];
                let mut out_vec = vec![0.0_f32; head_dim];
                let causal_offset = seq_k as isize - seq_q as isize;

                for b in 0..batch {
                    for h in 0..heads {
                        let kvh = h / heads_per_kv;
                        for qi in 0..seq_q {
                            let q_base = ((b * seq_q + qi) * heads + h) * head_dim;
                            let mut max_score = f32::NEG_INFINITY;
                            for (ki, score_slot) in scores.iter_mut().enumerate() {
                                let masked = match params.mask {
                                    AttentionMask::Causal => (ki as isize) > (qi as isize) + causal_offset,
                                    AttentionMask::Dense
                                    | AttentionMask::BlockSparse { .. }
                                    | AttentionMask::RowBias => false,
                                };
                                if masked {
                                    *score_slot = f32::NEG_INFINITY;
                                    continue;
                                }
                                let k_base = ((b * seq_k + ki) * kv_heads + kvh) * head_dim;
                                let mut dot = 0.0_f32;
                                for d in 0..head_dim {
                                    let qv = read_elem_f32(
                                        &self.cpu_arena,
                                        q_off,
                                        q_base + d,
                                        q_desc.dtype,
                                    )?;
                                    let kv = read_elem_f32(
                                        &self.cpu_arena,
                                        k_off,
                                        k_base + d,
                                        k_desc.dtype,
                                    )?;
                                    dot += qv * kv;
                                }
                                let s = dot * scale;
                                *score_slot = s;
                                if s > max_score {
                                    max_score = s;
                                }
                            }
                            let mut sum_exp = 0.0_f32;
                            for score_slot in &mut scores {
                                if score_slot.is_finite() {
                                    *score_slot = (*score_slot - max_score).exp();
                                    sum_exp += *score_slot;
                                } else {
                                    *score_slot = 0.0;
                                }
                            }
                            let inv_sum = if sum_exp > 0.0 { 1.0_f32 / sum_exp } else { 0.0 };
                            out_vec.fill(0.0);
                            for (ki, &prob_raw) in scores.iter().enumerate() {
                                let prob = prob_raw * inv_sum;
                                if prob == 0.0 {
                                    continue;
                                }
                                let v_base = ((b * seq_k + ki) * kv_heads + kvh) * head_dim;
                                for (d, acc) in out_vec.iter_mut().enumerate() {
                                    let vv = read_elem_f32(
                                        &self.cpu_arena,
                                        v_off,
                                        v_base + d,
                                        v_desc.dtype,
                                    )?;
                                    *acc += prob * vv;
                                }
                            }
                            for (d, &val) in out_vec.iter().enumerate() {
                                write_elem_f32(
                                    &mut self.cpu_arena,
                                    out_off,
                                    q_base + d,
                                    out_desc.dtype,
                                    val,
                                )?;
                            }
                        }
                    }
                }
                Ok(())
            }
            OpKind::RoPE {
                head_dim,
                interleaved,
                theta,
            } => {
                let x_desc = input_descs[0];
                let out_desc = output_descs[0];
                let batch = x_desc.shape[0];
                let seq = x_desc.shape[1];
                let heads = x_desc.shape[2];
                let half = *head_dim / 2;
                let x_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let has_tables = input_slices.len() >= 3;
                let (cos_off, cos_dt, sin_off, sin_dt) = if has_tables {
                    (
                        input_slices[1].1.offset as usize,
                        input_descs[1].dtype,
                        input_slices[2].1.offset as usize,
                        input_descs[2].dtype,
                    )
                } else {
                    (0, DType::F32, 0, DType::F32)
                };
                let theta_f64 = f64::from(theta.to_f32().max(1.0));
                for b in 0..batch {
                    for s in 0..seq {
                        for h in 0..heads {
                            let base = ((b * seq + s) * heads + h) * *head_dim;
                            for i in 0..half {
                                let (cos_v, sin_v) = if has_tables {
                                    (
                                        read_elem_f32(&self.cpu_arena, cos_off, s * half + i, cos_dt)?,
                                        read_elem_f32(&self.cpu_arena, sin_off, s * half + i, sin_dt)?,
                                    )
                                } else {
                                    let freq = 1.0
                                        / theta_f64.powf((2 * i) as f64 / (*head_dim as f64));
                                    let angle = (s as f64) * freq;
                                    (angle.cos() as f32, angle.sin() as f32)
                                };
                                let (idx0, idx1) = if *interleaved {
                                    (base + 2 * i, base + 2 * i + 1)
                                } else {
                                    (base + i, base + half + i)
                                };
                                let x0 = read_elem_f32(&self.cpu_arena, x_off, idx0, x_desc.dtype)?;
                                let x1 = read_elem_f32(&self.cpu_arena, x_off, idx1, x_desc.dtype)?;
                                write_elem_f32(
                                    &mut self.cpu_arena,
                                    out_off,
                                    idx0,
                                    out_desc.dtype,
                                    x0 * cos_v - x1 * sin_v,
                                )?;
                                write_elem_f32(
                                    &mut self.cpu_arena,
                                    out_off,
                                    idx1,
                                    out_desc.dtype,
                                    x0 * sin_v + x1 * cos_v,
                                )?;
                            }
                        }
                    }
                }
                Ok(())
            }
            OpKind::QkNormRope {
                heads,
                kv_heads,
                head_dim,
                eps,
                interleaved,
                q_weight,
                k_weight,
            } => {
                let q_desc = input_descs[0];
                let k_desc = input_descs[1];
                let cos_desc = input_descs[2];
                let sin_desc = input_descs[3];
                let q_out_desc = output_descs[0];
                let k_out_desc = output_descs[1];
                let batch = q_desc.shape[0];
                let seq = q_desc.shape[1];
                let q_off = input_slices[0].1.offset as usize;
                let k_off = input_slices[1].1.offset as usize;
                let cos_off = input_slices[2].1.offset as usize;
                let sin_off = input_slices[3].1.offset as usize;
                let q_out_off = output_slices[0].1.offset as usize;
                let k_out_off = output_slices[1].1.offset as usize;

                let qw_bytes = resolve_cpu_weight_slice(
                    &self.cpu_pinned,
                    &self.cpu_staged,
                    q_weight,
                    weight_slot,
                )?
                .to_vec();
                let qw_dt = weight_dtype(q_weight)?;
                let kw_bytes = resolve_cpu_weight_slice(
                    &self.cpu_pinned,
                    &self.cpu_staged,
                    k_weight,
                    weight_slot,
                )?
                .to_vec();
                let kw_dt = weight_dtype(k_weight)?;

                apply_cpu_head_norm_rope(
                    &mut self.cpu_arena,
                    q_off,
                    q_desc.dtype,
                    q_out_off,
                    q_out_desc.dtype,
                    &qw_bytes,
                    qw_dt,
                    cos_off,
                    cos_desc.dtype,
                    sin_off,
                    sin_desc.dtype,
                    batch,
                    seq,
                    *heads,
                    *head_dim,
                    eps.to_f32(),
                    *interleaved,
                )?;
                apply_cpu_head_norm_rope(
                    &mut self.cpu_arena,
                    k_off,
                    k_desc.dtype,
                    k_out_off,
                    k_out_desc.dtype,
                    &kw_bytes,
                    kw_dt,
                    cos_off,
                    cos_desc.dtype,
                    sin_off,
                    sin_desc.dtype,
                    batch,
                    seq,
                    *kv_heads,
                    *head_dim,
                    eps.to_f32(),
                    *interleaved,
                )
            }
            OpKind::SiluMul => {
                let out_desc = output_descs[0];
                let out_off = output_slices[0].1.offset as usize;
                let numel = out_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let gate_desc = input_descs[0];
                let gate_off = input_slices[0].1.offset as usize;
                let up_desc = input_descs[1];
                let up_off = input_slices[1].1.offset as usize;
                for i in 0..numel {
                    let g = read_elem_f32(&self.cpu_arena, gate_off, i, gate_desc.dtype)?;
                    let u = read_elem_f32(&self.cpu_arena, up_off, i, up_desc.dtype)?;
                    let silu_g = g / (1.0_f32 + (-g).exp());
                    write_elem_f32(&mut self.cpu_arena, out_off, i, out_desc.dtype, silu_g * u)?;
                }
                Ok(())
            }
            OpKind::Conv2d {
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                groups,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let is_nhwc = in_desc.layout == Layout::Nhwc;
                let (batch, h_in, w_in, h_out, w_out) = if is_nhwc {
                    (
                        in_desc.shape[0],
                        in_desc.shape[1],
                        in_desc.shape[2],
                        out_desc.shape[1],
                        out_desc.shape[2],
                    )
                } else {
                    (
                        in_desc.shape[0],
                        in_desc.shape[2],
                        in_desc.shape[3],
                        out_desc.shape[2],
                        out_desc.shape[3],
                    )
                };
                let w_bytes =
                    resolve_cpu_weight_slice(&self.cpu_pinned, &self.cpu_staged, weight, weight_slot)?
                        .to_vec();
                let w_dt = weight_dtype(weight)?;
                let b_pair = match bias {
                    Some(b) => Some((
                        resolve_cpu_weight_slice(&self.cpu_pinned, &self.cpu_staged, b, weight_slot)?
                            .to_vec(),
                        weight_dtype(b)?,
                    )),
                    None => None,
                };
                let g = (*groups).max(1);
                let in_per_g = *in_channels / g;
                let out_per_g = *out_channels / g;
                let [kh, kw] = *kernel;
                let [sh, sw] = *stride;
                let [ph, pw] = *padding;

                for n in 0..batch {
                    for oc in 0..*out_channels {
                        let grp = oc / out_per_g;
                        let ic_start = grp * in_per_g;
                        let bias_v = match &b_pair {
                            Some((bb, bdt)) => read_elem_f32(bb, 0, oc, *bdt)?,
                            None => 0.0_f32,
                        };
                        for oh in 0..h_out {
                            for ow in 0..w_out {
                                let mut acc = bias_v;
                                for ic_rel in 0..in_per_g {
                                    let ic = ic_start + ic_rel;
                                    for ky in 0..kh {
                                        let iy = (oh * sh + ky) as isize - ph as isize;
                                        if iy < 0 || iy >= h_in as isize {
                                            continue;
                                        }
                                        let iy = iy as usize;
                                        for kx in 0..kw {
                                            let ix = (ow * sw + kx) as isize - pw as isize;
                                            if ix < 0 || ix >= w_in as isize {
                                                continue;
                                            }
                                            let ix = ix as usize;
                                            let in_idx = if is_nhwc {
                                                ((n * h_in + iy) * w_in + ix) * *in_channels + ic
                                            } else {
                                                ((n * *in_channels + ic) * h_in + iy) * w_in + ix
                                            };
                                            let w_idx = ((oc * in_per_g + ic_rel) * kh + ky) * kw + kx;
                                            let xv = read_elem_f32(
                                                &self.cpu_arena,
                                                in_off,
                                                in_idx,
                                                in_desc.dtype,
                                            )?;
                                            let wv = read_elem_f32(&w_bytes, 0, w_idx, w_dt)?;
                                            acc += xv * wv;
                                        }
                                    }
                                }
                                let out_idx = if is_nhwc {
                                    ((n * h_out + oh) * w_out + ow) * *out_channels + oc
                                } else {
                                    ((n * *out_channels + oc) * h_out + oh) * w_out + ow
                                };
                                write_elem_f32(
                                    &mut self.cpu_arena,
                                    out_off,
                                    out_idx,
                                    out_desc.dtype,
                                    acc,
                                )?;
                            }
                        }
                    }
                }
                Ok(())
            }
            OpKind::Conv3d {
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                groups,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let (batch, t_in, h_in, w_in) = (
                    in_desc.shape[0],
                    in_desc.shape[2],
                    in_desc.shape[3],
                    in_desc.shape[4],
                );
                let (t_out, h_out, w_out) =
                    (out_desc.shape[2], out_desc.shape[3], out_desc.shape[4]);
                let w_bytes =
                    resolve_cpu_weight_slice(&self.cpu_pinned, &self.cpu_staged, weight, weight_slot)?
                        .to_vec();
                let w_dt = weight_dtype(weight)?;
                let b_pair = match bias {
                    Some(b) => Some((
                        resolve_cpu_weight_slice(&self.cpu_pinned, &self.cpu_staged, b, weight_slot)?
                            .to_vec(),
                        weight_dtype(b)?,
                    )),
                    None => None,
                };
                let g = (*groups).max(1);
                let in_per_g = *in_channels / g;
                let out_per_g = *out_channels / g;
                let [kt, kh, kw] = *kernel;
                let [st, sh, sw] = *stride;
                let [pt, ph, pw] = *padding;

                for n in 0..batch {
                    for oc in 0..*out_channels {
                        let grp = oc / out_per_g;
                        let ic_start = grp * in_per_g;
                        let bias_v = match &b_pair {
                            Some((bb, bdt)) => read_elem_f32(bb, 0, oc, *bdt)?,
                            None => 0.0_f32,
                        };
                        for ot in 0..t_out {
                            for oh in 0..h_out {
                                for ow in 0..w_out {
                                    let mut acc = bias_v;
                                    for ic_rel in 0..in_per_g {
                                        let ic = ic_start + ic_rel;
                                        for kz in 0..kt {
                                            let it = (ot * st + kz) as isize - pt as isize;
                                            if it < 0 || it >= t_in as isize {
                                                continue;
                                            }
                                            let it = it as usize;
                                            for ky in 0..kh {
                                                let iy = (oh * sh + ky) as isize - ph as isize;
                                                if iy < 0 || iy >= h_in as isize {
                                                    continue;
                                                }
                                                let iy = iy as usize;
                                                for kx in 0..kw {
                                                    let ix = (ow * sw + kx) as isize - pw as isize;
                                                    if ix < 0 || ix >= w_in as isize {
                                                        continue;
                                                    }
                                                    let ix = ix as usize;
                                                    let in_idx = ((((n * *in_channels + ic) * t_in
                                                        + it)
                                                        * h_in
                                                        + iy)
                                                        * w_in)
                                                        + ix;
                                                    let w_idx = ((((oc * in_per_g + ic_rel) * kt
                                                        + kz)
                                                        * kh
                                                        + ky)
                                                        * kw)
                                                        + kx;
                                                    let xv = read_elem_f32(
                                                        &self.cpu_arena,
                                                        in_off,
                                                        in_idx,
                                                        in_desc.dtype,
                                                    )?;
                                                    let wv =
                                                        read_elem_f32(&w_bytes, 0, w_idx, w_dt)?;
                                                    acc += xv * wv;
                                                }
                                            }
                                        }
                                    }
                                    let out_idx = ((((n * *out_channels + oc) * t_out + ot) * h_out
                                        + oh)
                                        * w_out)
                                        + ow;
                                    write_elem_f32(
                                        &mut self.cpu_arena,
                                        out_off,
                                        out_idx,
                                        out_desc.dtype,
                                        acc,
                                    )?;
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            OpKind::Elementwise(ew) => {
                let in0_desc = input_descs[0];
                let in0_off = input_slices[0].1.offset as usize;
                let out_desc = output_descs[0];
                let out_off = output_slices[0].1.offset as usize;
                let numel = out_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                for i in 0..numel {
                    let a = read_elem_f32(&self.cpu_arena, in0_off, i, in0_desc.dtype)?;
                    let v = match ew {
                        ElementwiseOp::Add => {
                            let b_numel = input_descs[1].numel().unwrap_or(numel).max(1);
                            let b = read_elem_f32(
                                &self.cpu_arena,
                                input_slices[1].1.offset as usize,
                                i % b_numel,
                                input_descs[1].dtype,
                            )?;
                            a + b
                        }
                        ElementwiseOp::Sub => {
                            let b_numel = input_descs[1].numel().unwrap_or(numel).max(1);
                            let b = read_elem_f32(
                                &self.cpu_arena,
                                input_slices[1].1.offset as usize,
                                i % b_numel,
                                input_descs[1].dtype,
                            )?;
                            a - b
                        }
                        ElementwiseOp::Mul => {
                            let b_numel = input_descs[1].numel().unwrap_or(numel).max(1);
                            let b = read_elem_f32(
                                &self.cpu_arena,
                                input_slices[1].1.offset as usize,
                                i % b_numel,
                                input_descs[1].dtype,
                            )?;
                            a * b
                        }
                        ElementwiseOp::Silu => a / (1.0_f32 + (-a).exp()),
                        ElementwiseOp::Gelu => {
                            let c = (2.0_f32 / std::f32::consts::PI).sqrt();
                            0.5_f32 * a * (1.0_f32 + (c * (a + 0.044_715_f32 * a * a * a)).tanh())
                        }
                        ElementwiseOp::Scale(s) => a * s.to_f32(),
                    };
                    write_elem_f32(&mut self.cpu_arena, out_off, i, out_desc.dtype, v)?;
                }
                Ok(())
            }
            OpKind::Cast { .. } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let numel = out_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                for i in 0..numel {
                    let v = read_elem_f32(&self.cpu_arena, in_off, i, in_desc.dtype)?;
                    write_elem_f32(&mut self.cpu_arena, out_off, i, out_desc.dtype, v)?;
                }
                Ok(())
            }
            OpKind::Reshape { .. } => {
                let in_slice = input_slices[0].1;
                let out_slice = output_slices[0].1;
                let len = in_slice.len as usize;
                if out_slice.len as usize != len {
                    return Err(ExecError::ByteLengthMismatch {
                        context: node.name.clone(),
                        expected: len,
                        actual: out_slice.len as usize,
                    });
                }
                let src_start = in_slice.offset as usize;
                let dst_start = out_slice.offset as usize;
                self.cpu_arena
                    .copy_within(src_start..src_start + len, dst_start);
                Ok(())
            }
            OpKind::Slice { axis, start, len } => {
                let in_desc = input_descs[0];
                let elem_bytes = in_desc.dtype.byte_size();
                let outer: usize = in_desc.shape[..*axis].iter().product();
                let inner: usize = in_desc.shape[*axis + 1..].iter().product();
                let in_axis = in_desc.shape[*axis];
                let src_base = input_slices[0].1.offset as usize;
                let dst_base = output_slices[0].1.offset as usize;
                let copy_bytes = (*len) * inner * elem_bytes;
                for o in 0..outer {
                    let src_off = src_base + ((o * in_axis + *start) * inner) * elem_bytes;
                    let dst_off = dst_base + (o * (*len) * inner) * elem_bytes;
                    self.cpu_arena
                        .copy_within(src_off..src_off + copy_bytes, dst_off);
                }
                Ok(())
            }
            OpKind::Concat { axis } => {
                let out_desc = output_descs[0];
                let elem_bytes = out_desc.dtype.byte_size();
                let outer: usize = out_desc.shape[..*axis].iter().product();
                let inner: usize = out_desc.shape[*axis + 1..].iter().product();
                let out_axis = out_desc.shape[*axis];
                let dst_base = output_slices[0].1.offset as usize;
                let mut axis_cursor = 0usize;
                for (inp_desc, (_, inp_slice)) in input_descs.iter().zip(input_slices.iter()) {
                    let src_base = inp_slice.offset as usize;
                    let chunk_axis = inp_desc.shape[*axis];
                    let chunk_bytes = chunk_axis * inner * elem_bytes;
                    for o in 0..outer {
                        let src_off = src_base + o * chunk_bytes;
                        let dst_off =
                            dst_base + ((o * out_axis + axis_cursor) * inner) * elem_bytes;
                        self.cpu_arena
                            .copy_within(src_off..src_off + chunk_bytes, dst_off);
                    }
                    axis_cursor += chunk_axis;
                }
                Ok(())
            }
            OpKind::AllToAll { world_size, .. } => {
                if *world_size <= 1 {
                    let src_start = input_slices[0].1.offset as usize;
                    let dst_start = output_slices[0].1.offset as usize;
                    let len = input_slices[0].1.len as usize;
                    self.cpu_arena
                        .copy_within(src_start..src_start + len, dst_start);
                    Ok(())
                } else {
                    Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "CPU AllToAll with world_size={world_size} requires multi-rank ProcessGroup"
                        ),
                    })
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_cpu_head_norm_rope(
    arena: &mut [u8],
    in_off: usize,
    in_dt: DType,
    out_off: usize,
    out_dt: DType,
    w_bytes: &[u8],
    w_dt: DType,
    cos_off: usize,
    cos_dt: DType,
    sin_off: usize,
    sin_dt: DType,
    batch: usize,
    seq: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
    interleaved: bool,
) -> Result<(), ExecError> {
    let half = head_dim / 2;
    let mut normed = vec![0.0_f32; head_dim];
    for b in 0..batch {
        for s in 0..seq {
            for h in 0..heads {
                let base = ((b * seq + s) * heads + h) * head_dim;
                let mut sum_sq = 0.0_f32;
                for d in 0..head_dim {
                    let v = read_elem_f32(arena, in_off, base + d, in_dt)?;
                    sum_sq += v * v;
                }
                let inv_rms = 1.0_f32 / (sum_sq / (head_dim as f32) + eps).sqrt();
                for (d, slot) in normed.iter_mut().enumerate() {
                    let v = read_elem_f32(arena, in_off, base + d, in_dt)?;
                    let w = read_elem_f32(w_bytes, 0, d, w_dt)?;
                    *slot = v * inv_rms * w;
                }
                for i in 0..half {
                    let cos_v = read_elem_f32(arena, cos_off, s * half + i, cos_dt)?;
                    let sin_v = read_elem_f32(arena, sin_off, s * half + i, sin_dt)?;
                    let (i0, i1) = if interleaved {
                        (2 * i, 2 * i + 1)
                    } else {
                        (i, half + i)
                    };
                    let y0 = normed[i0] * cos_v - normed[i1] * sin_v;
                    let y1 = normed[i0] * sin_v + normed[i1] * cos_v;
                    write_elem_f32(arena, out_off, base + i0, out_dt, y0)?;
                    write_elem_f32(arena, out_off, base + i1, out_dt, y1)?;
                }
            }
        }
    }
    Ok(())
}
