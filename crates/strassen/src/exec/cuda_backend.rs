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

#[cfg(any(feature = "cuda", test))]
mod pinned;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::Error;
#[cfg(feature = "cuda")]
use crate::exec::check::verify_schedule;
use crate::exec::cost_profile::{CostProfileStore, GpuSkuKey, H2dTransferKind, RunCostTracker};
#[cfg(feature = "cuda")]
use crate::exec::cuda_bind::bind_cuda_plan_with_ulysses;
use crate::exec::dma_stage::PinnedDmaConfig;
#[cfg(feature = "cuda")]
use crate::exec::dma_stage::{DmaUploadOutcome, PinnedDmaRing};
#[cfg(test)]
use crate::exec::executor::execute_plan;
use crate::exec::executor::{ExecBackend, ExecError, ExecOutput, execute_plan_inner, gelu_erf};
#[cfg(feature = "cuda")]
use crate::exec::executor::{export_bound_outputs, release_exported_device_outputs};
use crate::exec::graph::{
    AttentionMask, AttnBiasKind, AttnSegKind, DType, ElementwiseOp, FfnAct, GGML_WEIGHT_TAIL_BYTES,
    GateMode, GraphFingerprint, Layout, MoeExpertWeights, NodeId, NormKind, OpGraph, OpKind,
    OpNode, QUANT_PART_ALIGN, RouterScore, SlotId, TensorDesc, ValId, WeightEncoding, WeightRef,
    staged_weights_bytes,
};
#[cfg(feature = "cuda")]
use crate::exec::graphlets::{
    CapturedGraphlet, GraphletCache, GraphletKey, ScheduleSegment, digest_pinned_vas,
    digest_plan_layout, digest_ring_slot_vas, digest_staged_offsets, graphlet_slot_key,
    partition_schedule_into_segments,
};
use crate::exec::kernels::{ExecTarget, KernelChoice, PlanError};
use crate::exec::planner::{
    ArenaSlice, CompiledPlan, EventId, HardwareBudget, ResidencyMode, ScheduleOp, SlotRef,
    VmmHandleRole, plan_persistent_tensor_host_ram_tier,
};
use crate::exec::tensor_store::{
    BoundExecOutput, DeviceTensorId, DeviceTensorStore, ExecInput, ExecOutputBinding, StateSlot,
    StateSlotId,
};
use crate::exec::ulysses::UlyssesRankConfig;
#[cfg(feature = "cuda")]
use crate::exec::ulysses::UlyssesShardPlan;
use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use crate::v1::adapter::{f16_bits_to_f32, f32_to_f16_bits};
use crate::v1::engine::{Engine, ProcessGroup};

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{
    CozyInt8Prologue, CuDevicePtr, DeviceBuf, DeviceMemView, GgmlFattnVecLaunch, GgmlMmqLaunch,
    GgmlMmvqLaunch, GgmlRopeLaunch, PinnedHostBuf, SyncEvent,
};
#[cfg(feature = "cuda")]
use crate::exec::delta_net::DeltaNetCudaPlan;
use crate::exec::delta_net::{
    DeltaNetBatchInputs, DeltaNetSpec, RowMask, delta_net_forward_f32, stable_softplus_f32,
};
#[cfg(feature = "cuda")]
use crate::v1::engine::CudaEngineInner;
#[cfg(any(feature = "cuda", test))]
use crate::v1::engine::GraphSlotKey;
#[cfg(feature = "cuda")]
use crate::v1::graph::CaptureSegmentError;
#[cfg(feature = "cuda")]
use crate::v1::nn::ggml::{
    GGML_BLOCK_Q8_1_BYTES, GGML_MMVQ_MAX_BATCH_SIZE, GGML_QK8_1, GgmlGluOp, GgmlRopeMode, GgmlType,
};

mod residency;
#[cfg(any(feature = "cuda", test))]
use residency::{CapturedComputeGraph, CapturedGraphCache, DEFAULT_MAX_CAPTURED_PLANS};
use residency::{PinnedWeightCache, WeightKey};

/// Canonical alias emphasizing CUDA GPU execution support on [`LiveExecBackend`].
pub type CudaExecBackend = LiveExecBackend;

/// Optional host-byte provider bound to [`LiveExecBackend`] (e.g., TensorFS checkpoint reader or
/// shared in-memory weight store) so weights need not be duplicated per backend instance.
pub trait WeightByteSource: Send + Sync {
    /// Load raw encoded weight bytes for `(slot, key)`.
    fn load_weight_bytes(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError>;

    /// Optional zero-copy read-only backing slice (e.g., page-aligned TensorFS mmap chunk).
    fn load_weight_readonly_arc(
        &self,
        _slot: &str,
        _key: &str,
    ) -> Result<Option<Arc<dyn AsRef<[u8]> + Send + Sync>>, ExecError> {
        Ok(None)
    }

    /// Prepare/bake any active adapter overlays for `keys` strictly BEFORE `Ready` so post-Ready
    /// `weight_h2d` never allocates GPU scratch or runs silent host merges (`cr-444` Standards #4).
    fn prepare_adapters_for_keys(&self, _keys: &[(String, String)]) -> Result<(), ExecError> {
        Ok(())
    }

    /// Load weight bytes for a full [`WeightRef`] (honoring per-use `ops.slot_with` adapter
    /// subsets, `A11`). Defaults to [`Self::load_weight_bytes`].
    fn load_weight_bytes_for_ref(&self, weight: &WeightRef) -> Result<Vec<u8>, ExecError> {
        self.load_weight_bytes(&weight.slot, &weight.key)
    }

    /// Optional zero-copy read-only backing slice for a [`WeightRef`] (`A11`).
    fn load_weight_readonly_arc_for_ref(
        &self,
        weight: &WeightRef,
    ) -> Result<Option<Arc<dyn AsRef<[u8]> + Send + Sync>>, ExecError> {
        self.load_weight_readonly_arc(&weight.slot, &weight.key)
    }

    /// Prepare/bake active adapters for all planned [`WeightRef`]s (including any per-use
    /// `ops.slot_with` adapter subsets) strictly BEFORE `Ready` (`A11`).
    fn prepare_adapters_for_refs(&self, weights: &[WeightRef]) -> Result<(), ExecError> {
        let keys: Vec<(String, String)> = weights
            .iter()
            .map(|w| (w.slot.clone(), w.key.clone()))
            .collect();
        self.prepare_adapters_for_keys(&keys)
    }

    /// Whether this byte source serves canonical packed device layouts
    /// ([`WeightEncoding::quant_layout`]) for encoded weights (`Int8`, `Fp8`, `NvFp4`).
    /// Defaults to `false` so unverified legacy sources are refused before `Ready` (`review-5400-ulysses-kernels` S4).
    fn serves_packed_encoding(&self, _encoding: WeightEncoding) -> bool {
        false
    }
}

#[cfg(feature = "cuda")]
enum LoadedWeightBytes {
    ReadonlyArc(Arc<dyn AsRef<[u8]> + Send + Sync>),
    Owned(Vec<u8>),
}
#[cfg(feature = "cuda")]
impl LoadedWeightBytes {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::ReadonlyArc(a) => (**a).as_ref(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

#[cfg(feature = "cuda")]
impl AsRef<[u8]> for LoadedWeightBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

#[cfg(feature = "cuda")]
fn load_weight_for_dma_ref(
    host_weights: &BTreeMap<(String, String), Vec<u8>>,
    weight_source: Option<&dyn WeightByteSource>,
    weight: &WeightRef,
) -> Result<LoadedWeightBytes, ExecError> {
    super::cancel::check()?;
    let loaded = if weight.adapter_subset.is_none()
        && let Some(bytes) = host_weights.get(&(weight.slot.clone(), weight.key.clone()))
    {
        LoadedWeightBytes::Owned(bytes.clone())
    } else if let Some(src) = weight_source {
        if let Some(arc) = src.load_weight_readonly_arc_for_ref(weight)? {
            LoadedWeightBytes::ReadonlyArc(arc)
        } else {
            LoadedWeightBytes::Owned(src.load_weight_bytes_for_ref(weight)?)
        }
    } else if let Some(bytes) = host_weights.get(&(weight.slot.clone(), weight.key.clone())) {
        LoadedWeightBytes::Owned(bytes.clone())
    } else {
        return Err(ExecError::MissingWeight {
            slot: weight.slot.clone(),
            key: weight.key.clone(),
        });
    };
    super::cancel::check()?;
    Ok(loaded)
}

#[cfg(test)]
mod rebind_tests;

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
    /// Cumulative number of pinned weights evicted because the next plan does not name them.
    pub pinned_weights_evicted_total: u64,
    /// Cumulative bytes of pinned weights evicted because the next plan does not name them.
    pub pinned_bytes_evicted_total: u64,
    /// Total bytes of the current plan's resident pinned weights.
    pub resident_pinned_bytes: u64,
    /// Current number of live captured CUDA Graphs retained in the multi-plan capture cache.
    pub captured_graph_count: u64,
    /// Bytes transferred device-to-device (or intra-store resident copy on CPU) during the last run.
    pub device_to_device_bytes_last_run: u64,
    /// Bytes transferred host-to-device for graph inputs (and spill restores) during the last run.
    pub host_to_device_input_bytes_last_run: u64,
    /// Bytes transferred device-to-host for graph outputs during the last run.
    pub device_to_host_output_bytes_last_run: u64,
    /// Total bytes currently held resident in the backend's [`DeviceTensorStore`].
    pub resident_tensor_bytes: u64,
    /// Number of per-block streaming CUDA graphlets captured (`cr-427`).
    pub cuda_graphlet_captures: u64,
    /// Number of warm streaming CUDA graphlet replays executed (`cr-427`).
    pub cuda_graphlet_replays: u64,
    /// Number of recoverable streaming CUDA graphlet capture declines that fell back cleanly to
    /// eager launch on the exact same [`CompiledPlan`].
    pub cuda_graphlet_fallbacks: u64,
    /// Cumulative bytes uploaded through pinned DMA (2-slot staging ring + zero-copy register).
    pub pinned_dma_bytes_total: u64,
    /// Cumulative bytes uploaded via zero-copy `cuMemHostRegister_v2(READ_ONLY | PORTABLE)`.
    pub pinned_dma_zero_copy_bytes_total: u64,
    /// Cumulative bytes that fell back to pageable `DeviceBuf::upload_sync` / `upload_at_sync`.
    pub pinned_dma_fallback_bytes_total: u64,
    /// Peak page-locked host staging bytes allocated in [`PinnedDmaRing`] (`<= 128 MiB`).
    pub pinned_stage_peak_bytes: u64,
    /// Persistent request tensor bytes currently parked in the planner-owned host-RAM tier (`Q1 Option-B`).
    #[serde(default)]
    pub host_ram_tier_bytes: u64,
    /// Cumulative number of persistent tensor evictions to the planner-owned host-RAM tier (`Q1 Option-B`).
    #[serde(default)]
    pub host_ram_evictions_total: u64,
    /// Cumulative bytes moved from VRAM into the planner-owned host-RAM tier (`Q1 Option-B`).
    #[serde(default)]
    pub host_ram_evicted_bytes_total: u64,
    /// Cumulative number of persistent tensor restores from the planner-owned host-RAM tier (`Q1 Option-B`).
    #[serde(default)]
    pub host_ram_restores_total: u64,
    /// Cumulative bytes restored from the planner-owned host-RAM tier back to VRAM (`Q1 Option-B`).
    #[serde(default)]
    pub host_ram_restored_bytes_total: u64,
}

#[cfg(feature = "cuda")]
impl LiveBackendStats {
    fn record_dma_outcome(&mut self, out: DmaUploadOutcome) {
        self.pinned_dma_bytes_total = self
            .pinned_dma_bytes_total
            .saturating_add(out.zero_copy_bytes.saturating_add(out.pinned_ring_bytes));
        self.pinned_dma_zero_copy_bytes_total = self
            .pinned_dma_zero_copy_bytes_total
            .saturating_add(out.zero_copy_bytes);
        self.pinned_dma_fallback_bytes_total = self
            .pinned_dma_fallback_bytes_total
            .saturating_add(out.fallback_bytes);
        self.pinned_stage_peak_bytes = self.pinned_stage_peak_bytes.max(out.stage_peak_bytes);
    }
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

#[cfg(feature = "cuda")]
static NEXT_GRAPH_NS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

#[cfg(test)]
mod graph_lease_tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use super::{
        CapturedComputeGraph, CapturedGraphCache, DEFAULT_MAX_CAPTURED_PLANS, graph_slot_key,
    };
    use crate::exec::graph::GraphFingerprint;
    use crate::v1::engine::GraphSlotTable;

    #[test]
    fn zero_max_graph_slots_declines_cleanly_without_out_of_range_slot() {
        let fp = GraphFingerprint([9, 8, 7, 6]);
        let owner = Arc::new(());
        let mut table = GraphSlotTable::new(0);
        let err = table
            .resolve_with_evictions(graph_slot_key(1, fp), &Arc::downgrade(&owner), &[], &[])
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("exceeded Engine max_graph_slots (0)"),
            "expected recoverable max_graph_slots(0) decline, got: {msg}"
        );
    }

    #[test]
    fn replay_refuses_a_slot_evicted_and_reassigned_to_another_owner() {
        let fp = GraphFingerprint([1, 2, 3, 4]);
        let (ours, theirs) = (Arc::new(()), Arc::new(()));
        let mut table = GraphSlotTable::new(1);
        let (lease, _) = table
            .resolve_with_evictions(graph_slot_key(1, fp), &Arc::downgrade(&ours), &[], &[])
            .unwrap();
        let layout_a = [0xAAu8; 32];
        let mut cache = CapturedGraphCache::new(DEFAULT_MAX_CAPTURED_PLANS);
        cache.insert(CapturedComputeGraph {
            fingerprint: fp,
            plan_layout_digest: layout_a,
            arena_va: 0x1000,
            pinned_vas: BTreeMap::new(),
            lease,
            last_touch: 0,
        });
        let empty = BTreeMap::new();
        assert_eq!(
            cache.replayable_slot(fp, layout_a, 0x1000, &empty, |l| table.is_lease_live(l)),
            Some(lease.slot_idx)
        );
        assert_eq!(
            cache.replayable_slot(fp, [0xBBu8; 32], 0x1000, &empty, |l| table.is_lease_live(l)),
            None
        );
        assert_eq!(
            cache.replayable_slot(fp, layout_a, 0x2000, &empty, |l| table.is_lease_live(l)),
            None
        );

        // Another backend's capture LRU-evicts our only slot and takes its index.
        let (other, evicted) = table
            .resolve_with_evictions(graph_slot_key(2, fp), &Arc::downgrade(&theirs), &[], &[])
            .unwrap();
        assert_eq!(
            (other.slot_idx, evicted),
            (lease.slot_idx, vec![lease.slot_idx])
        );
        assert_eq!(
            cache.replayable_slot(fp, layout_a, 0x1000, &empty, |l| table.is_lease_live(l)),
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
#[derive(Debug, Clone, Copy)]
struct CachedQuantAct {
    is_int8: bool,
    x_val: ValId,
    x_ptr: CuDevicePtr,
    x_len: u64,
    m: usize,
    k: usize,
    ws_ptr: CuDevicePtr,
    ws_need: u64,
}

#[cfg(feature = "cuda")]
#[inline]
fn ranges_overlap(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> bool {
    a_len > 0
        && b_len > 0
        && a_start < b_start.saturating_add(b_len)
        && b_start < a_start.saturating_add(a_len)
}

#[cfg(feature = "cuda")]
#[derive(Clone)]
struct PinnedWeightBuf {
    buf: Arc<DeviceBuf>,
    offset: u64,
}

#[cfg(feature = "cuda")]
impl PinnedWeightBuf {
    #[inline]
    fn owned(buf: DeviceBuf) -> Self {
        Self {
            buf: Arc::new(buf),
            offset: 0,
        }
    }

    #[inline]
    fn slice(buf: Arc<DeviceBuf>, offset: u64) -> Self {
        Self { buf, offset }
    }

    #[inline]
    fn ptr(&self) -> CuDevicePtr {
        self.buf.ptr().saturating_add(self.offset)
    }
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
struct CachedGgmlQ81 {
    x_val: ValId,
    x_ptr: CuDevicePtr,
    m: usize,
    k: usize,
    q8_ptr: CuDevicePtr,
}

#[cfg(feature = "cuda")]
struct WarmGraphFastEntry {
    graph_fingerprint: crate::exec::graph::GraphFingerprint,
    prepared_exec_generation: u64,
    pinned_epoch: u64,
    arena_va: CuDevicePtr,
    direct_va_hash: u64,
    slot_idx: usize,
    check_receipt: crate::exec::check::CheckReceipt,
    host_input_slices: Vec<(ValId, ArenaSlice)>,
    last_host_inputs: Vec<Vec<u8>>,
    direct_input_vals: Vec<(ValId, u64)>,
    single_host_output: Option<ArenaSlice>,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
struct CachedActQuant {
    is_fp8: bool,
    x_ptr: CuDevicePtr,
    x_end: CuDevicePtr,
    m: usize,
    k: usize,
    q_ptr: CuDevicePtr,
    scales_ptr: CuDevicePtr,
    ws_end: CuDevicePtr,
}

/// Deferred `Modulate` (LayerNorm/RmsNorm AdaLN) or `SiluMul` fused directly into the immediately
/// following `quantize_int8_hadamard` / `quantize_fp8_rowwise` kernel via `CozyInt8Prologue`.
/// Eliminates intermediate BF16 VRAM writes/reads (e.g. 100 MB/layer MLP SwiGLU + 50 MB/layer
/// AdaLN on Qwen-Image 2.1) while keeping `CudaExecState: Send + Sync` with zero `unsafe`.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
struct PendingActPrologue {
    skipped_out_ptr: CuDevicePtr,
    orig_x_ptr: CuDevicePtr,
    m: usize,
    k: usize,
    scale_ptr: CuDevicePtr,
    shift_ptr: CuDevicePtr,
    up_ptr: CuDevicePtr,
    scale_stride: i64,
    shift_stride: i64,
    rows_per_entry: i32,
    norm: i32,
    eps: f32,
    activation: i32,
    remaining_uses: usize,
}

#[cfg(feature = "cuda")]
impl PendingActPrologue {
    #[inline]
    fn to_c_prologue(self) -> crate::kernels::abi::CozyInt8Prologue {
        crate::kernels::abi::CozyInt8Prologue {
            scale: self.scale_ptr as *const std::ffi::c_void,
            shift: self.shift_ptr as *const std::ffi::c_void,
            scale_stride: self.scale_stride,
            shift_stride: self.shift_stride,
            rows_per_entry: self.rows_per_entry,
            norm: self.norm,
            eps: self.eps,
            activation: self.activation,
            up: self.up_ptr as *const std::ffi::c_void,
        }
    }
}

#[cfg(feature = "cuda")]
#[inline]
fn cuda_ranges_overlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> bool {
    a_start < b_end && b_start < a_end
}

#[cfg(feature = "cuda")]
struct CudaExecState {
    // Declared first so pinned staging ring drains & frees before CUDA events/buffers (#5369).
    dma_ring: Option<PinnedDmaRing>,
    arena: Option<DeviceBuf>,
    prepared_outputs: BTreeMap<ValId, (DeviceBuf, u64)>,
    alloc_witness: Option<StreamAllocWitness>,
    pinned: PinnedWeightCache<PinnedWeightBuf>,
    pinned_epoch: u64,
    staged: BTreeMap<SlotId, CudaStagedSlot>,
    events: BTreeMap<EventId, SyncEvent>,
    graph_owner: Arc<()>,
    graph_ns: usize,
    prepared_exec_generation: u64,
    captured_plans: CapturedGraphCache,
    warm_graph_fast_path: Option<WarmGraphFastEntry>,
    graphlets: GraphletCache,
    last_residency_mode: Option<ResidencyMode>,
    cached_i64_scalars: std::sync::Mutex<BTreeMap<ValId, i64>>,
    /// Deduplicates identical `int8_rotate_quantize` / `fp8_quantize` across sibling linears
    /// reading the same unchanged activation slice (e.g. Q/K/V and MLP gate/up).
    last_act_quant: std::sync::Mutex<Option<CachedActQuant>>,
    /// Active fused prologue deferred from a skipped `Modulate` or `SiluMul` node into the
    /// immediately following quantized `Linear` consumer(s).
    pending_act_prologue: std::sync::Mutex<Option<PendingActPrologue>>,
    /// Persistent 64 KiB pinned host staging buffer for zero-sync async H2D of tiny scalar/id
    /// graph inputs before CUDA Graph replay (`cr-445`).
    scalar_staging: Option<PinnedHostBuf>,
    scalar_staging_cursor: usize,
    /// Persistent 64 KiB pinned host staging buffer for zero-stall pinned D2H readback of small
    /// decode outputs (e.g. 4-byte `Argmax` token ID) (`cr-445`).
    readback_staging: Option<PinnedHostBuf>,
    /// Persistent 64 KiB pinned host staging buffer for zero-sync async H2D of small `<= 4 KiB`
    /// imported tensors (e.g. per-step timestep embeddings), reset only after `sync_compute()`.
    import_staging: Option<PinnedHostBuf>,
    import_staging_cursor: usize,
    /// Per-run direct CUDA VAs for `ExecInput::DeviceDirect` inputs (unaliased persistent KV).
    direct_device_input_ptrs: BTreeMap<ValId, CuDevicePtr>,
    /// Dedicated non-arena scratch buffer for quantized INT8/FP8/GGML-Q8_1 activations,
    /// allocated in `prepare()` under `FullResident` so `CachedQuantAct`, `CachedGgmlQ81`, and
    /// fused prologues never suffer arena output overlap misses.
    quant_act_scratch: Option<DeviceBuf>,
    /// Intra-schedule reusable quantized INT8/FP8 activation cache (e.g., shared `normed` across
    /// `to_q`/`to_k`/`to_v`/`ff.linear_in`), invalidated on any overlapping write.
    cached_quant_act: Option<CachedQuantAct>,
    /// Dedicated non-arena scratch for deduplicated `ggml_set_kv_max` (`mask_f16` + `kv_max`)
    /// across all `KvAttention` layers on single-token decode (`cr-445`).
    kv_meta_scratch: Option<DeviceBuf>,
    cached_kv_max: std::sync::Mutex<Option<(CuDevicePtr, usize, CuDevicePtr, CuDevicePtr)>>,
    /// Dedicated non-arena scratch for fused `[Q|K|V]` / `[Gate|Up]` / F32 SwiGLU outputs on
    /// `M == 1` decode (`cr-445`).
    fused_out_scratch: Option<DeviceBuf>,
    /// Per-schedule device pointer overrides for values residing in `fused_out_scratch`.
    scratch_val_ptrs: BTreeMap<ValId, CuDevicePtr>,
    /// Intra-schedule reusable GGML `block_q8_1` activation cache (populated by fused
    /// `RmsNorm -> q8_1` or sibling `mmvq` linears).
    cached_ggml_q8_1: std::sync::Mutex<Option<CachedGgmlQ81>>,
    /// Intra-schedule direct F32 output of fused SwiGLU `mmvq` fed straight into `ffn_down`
    /// without an intermediate `F32 -> BF16` cast.
    cached_ggml_f32_act: std::sync::Mutex<Option<(ValId, CuDevicePtr, usize)>>,
}

#[cfg(feature = "cuda")]
impl CudaExecState {
    fn new() -> Self {
        Self {
            dma_ring: None,
            arena: None,
            prepared_outputs: BTreeMap::new(),
            alloc_witness: None,
            pinned: PinnedWeightCache::new(),
            pinned_epoch: 1,
            staged: BTreeMap::new(),
            events: BTreeMap::new(),
            graph_owner: Arc::new(()),
            graph_ns: NEXT_GRAPH_NS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            prepared_exec_generation: 1,
            captured_plans: CapturedGraphCache::new(DEFAULT_MAX_CAPTURED_PLANS),
            warm_graph_fast_path: None,
            graphlets: GraphletCache::default(),
            last_residency_mode: None,
            cached_i64_scalars: std::sync::Mutex::new(BTreeMap::new()),
            last_act_quant: std::sync::Mutex::new(None),
            pending_act_prologue: std::sync::Mutex::new(None),
            scalar_staging: None,
            scalar_staging_cursor: 0,
            readback_staging: None,
            import_staging: None,
            import_staging_cursor: 0,
            direct_device_input_ptrs: BTreeMap::new(),
            quant_act_scratch: None,
            cached_quant_act: None,
            kv_meta_scratch: None,
            cached_kv_max: std::sync::Mutex::new(None),
            fused_out_scratch: None,
            scratch_val_ptrs: BTreeMap::new(),
            cached_ggml_q8_1: std::sync::Mutex::new(None),
            cached_ggml_f32_act: std::sync::Mutex::new(None),
        }
    }
}

#[cfg(feature = "cuda")]
fn retire_graphs(engine: &Engine, state: &mut CudaExecState, include_whole_plan: bool) {
    let mut leases = state.graphlets.invalidate_all();
    if include_whole_plan {
        leases.extend(state.captured_plans.retire_all());
        state.warm_graph_fast_path = None;
        state.pinned_epoch = state.pinned_epoch.wrapping_add(1);
    }
    if !leases.is_empty() {
        engine.destroy_graph_slots(&leases);
    }
}

/// varena's persistent-allocation counts on the backend's compute and copy streams, so an
/// allocation made inside a library call after Ready (e.g. cuDNN transient workspace) is seen.
#[cfg(feature = "cuda")]
struct StreamAllocWitness {
    mgr: Arc<varena::GpuMemoryManager>,
    streams: [u64; 2],
    at_ready: u64,
}

#[cfg(feature = "cuda")]
impl StreamAllocWitness {
    fn count(&self) -> u64 {
        self.streams
            .iter()
            .map(|&s| self.mgr.persistent_allocations_on(s))
            .sum()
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

const DEFAULT_DECLINED_CAPTURE_CAP: usize = 512;

/// Bounded FIFO set remembering `(plan_layout_digest, segment_idx)` captures that already
/// declined recoverably (`L1`), preventing repeated re-record + decline loops on every step.
/// `segment_idx == None` identifies whole-plan capture; `Some(seg_idx)` identifies a graphlet.
#[derive(Debug, Default)]
struct DeclinedCaptureCache {
    entries: BTreeSet<([u8; 32], Option<usize>)>,
    order: VecDeque<([u8; 32], Option<usize>)>,
}

impl DeclinedCaptureCache {
    #[inline]
    fn contains(&self, layout_digest: [u8; 32], segment_idx: Option<usize>) -> bool {
        self.entries.contains(&(layout_digest, segment_idx))
    }

    fn insert(&mut self, layout_digest: [u8; 32], segment_idx: Option<usize>) {
        let key = (layout_digest, segment_idx);
        if !self.entries.insert(key) {
            return;
        }
        self.order.push_back(key);
        while self.entries.len() > DEFAULT_DECLINED_CAPTURE_CAP {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Optional opt-in host callback invoked by [`OpKind::Tap`] nodes when tracing/parity capture is
/// explicitly enabled. When unset (`None`), `OpKind::Tap` performs zero host readback.
pub type TapSink = Arc<dyn Fn(&str, &TensorDesc, &[u8]) + Send + Sync>;

/// Real Strassen execution backend bridging [`CompiledPlan`] to Strassen's [`Engine`] on CPU
/// and (under `--features cuda`) live CUDA GPUs.
pub struct LiveExecBackend {
    dist: Option<Arc<ProcessGroup>>,
    prepared_ulysses_rank: UlyssesRankConfig,
    config: LiveBackendConfig,
    require_cuda: bool,
    dma_config: PinnedDmaConfig,
    stats: LiveBackendStats,
    host_weights: BTreeMap<(String, String), Vec<u8>>,
    weight_source: Option<Arc<dyn WeightByteSource>>,
    tap_sink: Option<TapSink>,
    cpu_arena: Vec<u8>,
    cpu_prepared_outputs: BTreeMap<ValId, Vec<u8>>,
    cpu_pinned: PinnedWeightCache<Vec<u8>>,
    cpu_staged: BTreeMap<SlotId, CpuStagedSlot>,
    cpu_ready_events: BTreeSet<EventId>,
    cpu_free_events: BTreeSet<EventId>,
    #[cfg(feature = "cuda")]
    cuda_state: Option<CudaExecState>,
    declined_captures: DeclinedCaptureCache,
    tensor_store: DeviceTensorStore,
    allocations_at_ready: u64,
    cost_tracker: RunCostTracker,
    /// Optional one-shot mid-run OOM injection for deterministic step-down verification.
    pub inject_oom_once_at_node: Option<NodeId>,
    /// Optional one-shot unplanned-allocation injection (negative control).
    pub inject_unplanned_alloc_at_node: Option<NodeId>,
    /// Retain non-required pinned weights & high-water arena across multi-stage plans on the same
    /// session (e.g. `forward_prefix` -> `forward_step` -> `vae_decode`) whenever VRAM budget fits.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    retain_pinned_within_budget: bool,
    // Fields drop in declaration order. Every live `DeviceBuf` in `cuda_state` and `tensor_store`
    // records its final event on an engine stream, so release them before dropping `engine` (`#5369`).
    engine: Arc<Engine>,
}

impl Drop for LiveExecBackend {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some(mut state) = self.cuda_state.take() {
            // #5369: drain in-flight copy events & drop pinned host staging before `Engine` drops streams.
            if let Some(mut ring) = state.dma_ring.take() {
                let _ = ring.drain();
                drop(ring);
            }
            retire_graphs(&self.engine, &mut state, true);
            let _ = self.engine.sync_copy();
            let _ = self.engine.sync_compute();
            drop(state);
        }
    }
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
        let device_ordinal = engine
            .is_cuda()
            .then(|| usize::try_from(engine.device_ordinal()).ok())
            .flatten();
        Self {
            dist: None,
            prepared_ulysses_rank: UlyssesRankConfig::single(),
            config,
            require_cuda: false,
            dma_config: PinnedDmaConfig::default(),
            stats: LiveBackendStats::default(),
            host_weights: BTreeMap::new(),
            weight_source: None,
            tap_sink: None,
            cpu_arena: Vec::new(),
            cpu_prepared_outputs: BTreeMap::new(),
            cpu_pinned: PinnedWeightCache::new(),
            cpu_staged: BTreeMap::new(),
            cpu_ready_events: BTreeSet::new(),
            cpu_free_events: BTreeSet::new(),
            #[cfg(feature = "cuda")]
            cuda_state,
            declined_captures: DeclinedCaptureCache::default(),
            tensor_store: DeviceTensorStore::with_device_ordinal(device_ordinal),
            allocations_at_ready: 0,
            cost_tracker: RunCostTracker::default(),
            inject_oom_once_at_node: None,
            inject_unplanned_alloc_at_node: None,
            retain_pinned_within_budget: false,
            engine,
        }
    }

    /// Construct a CUDA-required backend that loudly refuses non-CUDA engines or builds without
    /// `--features cuda` instead of falling back to scalar CPU reference loops (`MF10`).
    pub fn new_cuda(engine: Arc<Engine>) -> Result<Self, ExecError> {
        Self::with_config_cuda(engine, LiveBackendConfig::default())
    }

    /// Construct a CUDA-required backend with explicit [`LiveBackendConfig`], loudly refusing
    /// non-CUDA engines or builds without `--features cuda` (`MF10`).
    pub fn with_config_cuda(
        engine: Arc<Engine>,
        config: LiveBackendConfig,
    ) -> Result<Self, ExecError> {
        Self::with_config(engine, config).with_require_cuda(true)
    }

    /// Require live CUDA execution on this backend, returning [`ExecError::CudaRequired`]
    /// immediately if `require_cuda` is true and the bound engine is not live CUDA (`MF10`).
    pub fn with_require_cuda(mut self, require_cuda: bool) -> Result<Self, ExecError> {
        self.set_require_cuda(require_cuda)?;
        Ok(self)
    }

    /// Toggle cross-plan pinned-weight & high-water arena retention when VRAM headroom allows.
    /// Keeps multi-stage sessions (e.g. DiT prefix + denoise + VAE) from thrashing pinned weights
    /// and retiring captured CUDA Graphs on every stage transition while still evicting under
    /// tight VRAM caps (`--gpu-memory-limit 6GiB`).
    pub fn set_retain_pinned_within_budget(&mut self, retain: bool) {
        self.retain_pinned_within_budget = retain;
    }

    /// Settle a completed healthy request while keeping pinned weights, the high-water activation
    /// arena, and captured CUDA Graphs warm across back-to-back requests whenever VRAM headroom
    /// comfortably allows (`pinned + arena + 2 GiB <= usable_budget_bytes`). Falls back to
    /// [`ExecBackend::drain_ephemeral_keep_pinned`] on CPU, under tight VRAM caps
    /// (`--gpu-memory-limit 6GiB`), or when streaming ring slots were active.
    pub fn settle_request_keep_warm(&mut self) {
        #[cfg(feature = "cuda")]
        if self.retain_pinned_within_budget && self.engine.is_cuda() {
            const CROSS_PLAN_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;
            let usable_budget_bytes: u64 = self
                .config
                .oom_limit_bytes
                .filter(|&b| b > 0)
                .or_else(|| Some(self.engine.vram_budget_bytes()).filter(|&b| b > 0))
                .or_else(|| self.engine.mem_info().map(|(_, total)| total))
                .unwrap_or(0);
            let can_keep = self.cuda_state.as_ref().is_some_and(|state| {
                let arena_bytes = state.arena.as_ref().map_or(0, DeviceBuf::bytes) as u64;
                state.staged.is_empty()
                    && usable_budget_bytes > 0
                    && state
                        .pinned
                        .total_bytes()
                        .saturating_add(arena_bytes)
                        .saturating_add(CROSS_PLAN_HEADROOM_BYTES)
                        <= usable_budget_bytes
            });
            if can_keep {
                let _ = self.engine.sync_compute();
                let _ = self.engine.sync_copy();
                if let Some(state) = self.cuda_state.as_mut() {
                    state.prepared_outputs.clear();
                    state.direct_device_input_ptrs.clear();
                    state.scalar_staging_cursor = 0;
                    state.import_staging_cursor = 0;
                    state.cached_quant_act = None;
                    state.alloc_witness = None;
                }
                self.cost_tracker.clear_in_flight();
                self.inject_oom_once_at_node = None;
                self.stats.resident_pinned_bytes = self.resident_pinned_bytes();
                self.sync_tensor_store_stats();
                return;
            }
        }
        self.drain_ephemeral_internal(false);
    }

    /// Toggle strict CUDA execution enforcement (`MF10`).
    pub fn set_require_cuda(&mut self, require_cuda: bool) -> Result<(), ExecError> {
        self.require_cuda = require_cuda;
        self.check_cuda_required("set_require_cuda")
    }

    /// Install or clear the opt-in [`TapSink`] receiving activation bytes from [`OpKind::Tap`]
    /// nodes. Leaving this `None` guarantees zero host readback for `Tap` nodes.
    pub fn set_tap_sink(&mut self, sink: Option<TapSink>) {
        self.tap_sink = sink;
    }

    /// Returns `true` when a [`TapSink`] is currently installed on this backend.
    #[inline]
    pub fn has_tap_sink(&self) -> bool {
        self.tap_sink.is_some()
    }

    /// True if this backend refuses non-CUDA engines rather than falling back to CPU loops.
    #[inline]
    pub fn require_cuda(&self) -> bool {
        self.require_cuda
    }

    fn check_cuda_required(&self, context: &str) -> Result<(), ExecError> {
        if !self.require_cuda {
            return Ok(());
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(ExecError::CudaRequired {
                context: context.to_owned(),
                actual_target: self.target(),
                detail: "strassen built without the `cuda` feature; refusing silent CPU fallback"
                    .to_owned(),
            })
        }
        #[cfg(feature = "cuda")]
        {
            if !self.engine.is_cuda() {
                return Err(ExecError::CudaRequired {
                    context: context.to_owned(),
                    actual_target: self.target(),
                    detail: "non-CUDA engine supplied while CUDA execution is required; refusing silent CPU fallback"
                        .to_owned(),
                });
            }
            Ok(())
        }
    }

    #[inline]
    pub fn tensor_store(&self) -> &DeviceTensorStore {
        &self.tensor_store
    }

    #[inline]
    pub fn tensor_generation(&self) -> u64 {
        self.tensor_store.generation()
    }

    fn sync_tensor_store_stats(&mut self) {
        self.stats.resident_tensor_bytes = self.tensor_store.resident_tensor_bytes();
        self.stats.host_ram_tier_bytes = self.tensor_store.host_ram_tier_bytes();
    }

    /// Configure the host-RAM budget ceiling governing the planner-owned persistent tensor
    /// host-RAM tier (`Q1 Option-B`, never exposed as a public author `spill_tensor` API).
    pub fn set_host_ram_tier_budget(&mut self, budget: Arc<varena::PinnedHostBudget>) {
        self.tensor_store.set_host_ram_budget(budget);
    }

    /// Number of `(plan_layout_digest, segment_idx)` captures currently remembered as declined
    /// so they are not re-recorded on subsequent steps (`L1`).
    #[inline]
    pub fn declined_capture_count(&self) -> usize {
        self.declined_captures.len()
    }

    #[inline]
    pub(crate) fn is_capture_declined(
        &self,
        plan_layout_digest: [u8; 32],
        segment_idx: Option<usize>,
    ) -> bool {
        self.declined_captures
            .contains(plan_layout_digest, segment_idx)
    }

    #[inline]
    pub(crate) fn mark_capture_declined(
        &mut self,
        plan_layout_digest: [u8; 32],
        segment_idx: Option<usize>,
    ) {
        self.declined_captures
            .insert(plan_layout_digest, segment_idx);
    }

    /// Run a capture attempt guarded by `declined_captures` memory (`L1`):
    /// - If `(plan_layout_digest, segment_idx)` previously declined capture, skips `try_capture`
    ///   entirely and runs `run_eager` directly (zero re-recording!).
    /// - If `try_capture` returns `Ok(false)` (recoverable capture decline), remembers the key
    ///   and runs `run_eager` once.
    #[cfg(test)]
    fn attempt_capture_or_remember_declined(
        &mut self,
        plan_layout_digest: [u8; 32],
        segment_idx: Option<usize>,
        try_capture: impl FnOnce() -> Result<bool, ExecError>,
        run_eager: impl FnOnce() -> Result<(), ExecError>,
    ) -> Result<bool, ExecError> {
        if self.is_capture_declined(plan_layout_digest, segment_idx) {
            run_eager()?;
            return Ok(false);
        }
        if try_capture()? {
            Ok(true)
        } else {
            self.mark_capture_declined(plan_layout_digest, segment_idx);
            run_eager()?;
            Ok(false)
        }
    }

    /// Planner-owned Q1 Option-B host-RAM tier admission BEFORE `Ready`: when persistent request
    /// tensors plus `plan_vram + surviving_bytes` exceed the active GPU cap (while
    /// `plan_vram + surviving_bytes` itself fits), moves coldest LRU persistent tensors into the
    /// `PinnedHostBudget`-charged host-RAM tier (zero disk I/O, zero post-Ready allocations).
    fn enforce_persistent_host_ram_tier(
        &mut self,
        plan_vram: u64,
        surviving_bytes: u64,
        protected_ids: &BTreeSet<u64>,
    ) -> Result<(), ExecError> {
        let Some(limit) = self.config.oom_limit_bytes.or_else(|| {
            self.engine
                .is_cuda()
                .then(|| self.engine.vram_budget_bytes())
                .filter(|&b| b > 0)
        }) else {
            return Ok(());
        };
        if plan_vram.saturating_add(surviving_bytes) > limit {
            return Ok(());
        }
        let tier_plan = plan_persistent_tensor_host_ram_tier(
            plan_vram,
            surviving_bytes,
            self.tensor_store.resident_tensor_bytes(),
            limit,
        );
        if tier_plan.bytes_to_move_to_host_ram == 0 {
            return Ok(());
        }
        let candidates = self
            .tensor_store
            .evict_lru_to_host_ram_candidates(tier_plan.bytes_to_move_to_host_ram, protected_ids);
        for handle in candidates {
            #[cfg(feature = "cuda")]
            let moved = if self.engine.is_cuda() {
                let cuda = self
                    .engine
                    .cuda_inner()
                    .map_err(|e| map_strassen_err("host_ram_tier_evict", handle.byte_len(), e))?;
                cuda.bind_thread_context()
                    .map_err(|e| map_strassen_err("host_ram_tier_evict_ctx", 0, e))?;
                self.tensor_store.evict_to_host_ram_cuda(cuda, &handle)?
            } else {
                self.tensor_store.evict_to_host_ram_cpu(&handle)?
            };
            #[cfg(not(feature = "cuda"))]
            let moved = self.tensor_store.evict_to_host_ram_cpu(&handle)?;
            if moved > 0 {
                self.stats.host_ram_evictions_total =
                    self.stats.host_ram_evictions_total.saturating_add(1);
                self.stats.host_ram_evicted_bytes_total = self
                    .stats
                    .host_ram_evicted_bytes_total
                    .saturating_add(moved);
            }
        }
        self.sync_tensor_store_stats();
        Ok(())
    }

    pub fn import_tensor(
        &mut self,
        desc: TensorDesc,
        bytes: &[u8],
    ) -> Result<DeviceTensorId, ExecError> {
        self.import_device_tensor(desc, bytes)
    }

    pub fn readback_tensor(&mut self, handle: &DeviceTensorId) -> Result<Vec<u8>, ExecError> {
        self.readback_device_tensor(handle)
    }

    pub fn retain_tensor(&mut self, handle: &DeviceTensorId) -> Result<usize, ExecError> {
        self.tensor_store.retain_tensor(handle)
    }

    pub fn release_tensor(&mut self, handle: &DeviceTensorId) -> Result<usize, ExecError> {
        let remaining = self.tensor_store.release_tensor(handle)?;
        self.sync_tensor_store_stats();
        Ok(remaining)
    }

    pub fn invalidate_tensor_generation(&mut self) -> u64 {
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let _ = self.engine.sync_compute();
            let _ = self.engine.sync_copy();
            if let Some(state) = self.cuda_state.as_mut() {
                state.import_staging_cursor = 0;
            }
        }
        let next_gen = self.tensor_store.invalidate_generation();
        self.sync_tensor_store_stats();
        next_gen
    }

    pub fn create_state(&mut self, initial: DeviceTensorId) -> Result<StateSlotId, ExecError> {
        self.tensor_store.create_state(initial)
    }

    pub fn state_slot(&self, slot_id: StateSlotId) -> Result<StateSlot, ExecError> {
        self.tensor_store.state_slot(slot_id)
    }

    pub fn commit_state(
        &mut self,
        slot_id: StateSlotId,
        expected_version: u64,
        next: DeviceTensorId,
    ) -> Result<StateSlot, ExecError> {
        let slot = self
            .tensor_store
            .commit_state(slot_id, expected_version, next)?;
        self.sync_tensor_store_stats();
        Ok(slot)
    }

    pub fn commit_state_group(
        &mut self,
        updates: &[(StateSlotId, u64, DeviceTensorId)],
        optional_output: Option<DeviceTensorId>,
    ) -> Result<(Vec<StateSlot>, Option<DeviceTensorId>), ExecError> {
        let res = self
            .tensor_store
            .commit_state_group(updates, optional_output)?;
        self.sync_tensor_store_stats();
        Ok(res)
    }

    pub fn in_place_write_slice(
        &mut self,
        slot_id: StateSlotId,
        expected_version: u64,
        update: &DeviceTensorId,
        axis_starts: &[usize],
        max_unaliased_refs: usize,
    ) -> Result<Option<crate::exec::tensor_store::SliceUndoRegion>, ExecError> {
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let exec_engine = Arc::clone(&self.engine);
            let cuda = exec_engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("in_place_write_slice", update.byte_len(), e))?;
            cuda.bind_thread_context()
                .map_err(|e| map_strassen_err("in_place_write_slice_ctx", 0, e))?;
            let _exec_guard = cuda.lock_exec_stream();
            return self.tensor_store.in_place_write_slice_cuda(
                cuda,
                slot_id,
                expected_version,
                update,
                axis_starts,
                max_unaliased_refs,
            );
        }
        self.tensor_store.in_place_write_slice_cpu(
            slot_id,
            expected_version,
            update,
            axis_starts,
            max_unaliased_refs,
        )
    }

    pub fn restore_undo_region(
        &mut self,
        undo: crate::exec::tensor_store::SliceUndoRegion,
    ) -> Result<(), ExecError> {
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let exec_engine = Arc::clone(&self.engine);
            let cuda = exec_engine.cuda_inner().map_err(|e| {
                map_strassen_err("restore_undo_region", undo.undo_bytes() as u64, e)
            })?;
            cuda.bind_thread_context()
                .map_err(|e| map_strassen_err("restore_undo_region_ctx", 0, e))?;
            let _exec_guard = cuda.lock_exec_stream();
            return self.tensor_store.restore_undo_region_cuda(cuda, undo);
        }
        self.tensor_store.restore_undo_region_cpu(undo)
    }

    pub fn abort_state(
        &mut self,
        slot_id: StateSlotId,
        tentative_outputs: &[DeviceTensorId],
    ) -> Result<StateSlot, ExecError> {
        let slot = self.tensor_store.abort_state(slot_id, tentative_outputs)?;
        self.sync_tensor_store_stats();
        Ok(slot)
    }

    pub fn drop_state(&mut self, slot_id: StateSlotId) -> Result<(), ExecError> {
        self.tensor_store.drop_state(slot_id)?;
        self.sync_tensor_store_stats();
        Ok(())
    }

    #[inline]
    pub fn pinned_dma_config(&self) -> PinnedDmaConfig {
        self.dma_config
    }

    /// Update pinned DMA staging ring config, draining & releasing prior slots cleanly.
    pub fn set_pinned_dma_config(&mut self, config: PinnedDmaConfig) {
        self.dma_config = config;
        #[cfg(feature = "cuda")]
        if let Some(state) = self.cuda_state.as_mut()
            && let Some(mut ring) = state.dma_ring.take()
        {
            let _ = ring.drain();
        }
    }
    /// Access the underlying Strassen [`Engine`].
    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// Bind a multi-GPU Ulysses [`ProcessGroup`] to this backend.
    pub fn with_process_group(mut self, dist: Arc<ProcessGroup>) -> Self {
        self.dist = Some(dist);
        self
    }

    /// Update or clear the bound multi-GPU Ulysses [`ProcessGroup`].
    pub fn set_process_group(&mut self, dist: Option<Arc<ProcessGroup>>) {
        self.dist = dist;
    }

    #[inline]
    pub fn process_group(&self) -> Option<&Arc<ProcessGroup>> {
        self.dist.as_ref()
    }

    #[inline]
    pub fn ulysses_rank_config(&self) -> UlyssesRankConfig {
        self.dist.as_deref().map_or_else(
            UlyssesRankConfig::single,
            UlyssesRankConfig::from_process_group,
        )
    }

    /// The single immutable Ulysses rank topology validated and latched during `prepare()`.
    #[inline]
    pub fn prepared_ulysses_rank(&self) -> UlyssesRankConfig {
        self.prepared_ulysses_rank
    }

    /// Resolve and validate the single immutable Ulysses rank topology for `graph` before `Ready`,
    /// refusing topology mismatches in BOTH directions (distributed graph without matching PG,
    /// OR single-rank SP/partition graph on a distributed PG) and poisoned communicators.
    pub(crate) fn resolve_ulysses_topology(
        &self,
        graph: &OpGraph,
    ) -> Result<UlyssesRankConfig, ExecError> {
        let backend_rank = self.ulysses_rank_config();
        let has_sp_ops =
            graph.has_sequence_parallel_attention() || graph.has_sequence_partition_ops();
        if graph.ulysses_rank.is_distributed() {
            if backend_rank != graph.ulysses_rank {
                return Err(ExecError::Backend {
                    context: "prepare(ulysses)".to_owned(),
                    detail: format!(
                        "distributed graph requires Ulysses rank {}/{} but backend ProcessGroup is {}/{}",
                        graph.ulysses_rank.rank,
                        graph.ulysses_rank.world_size,
                        backend_rank.rank,
                        backend_rank.world_size
                    ),
                });
            }
            if let Some(pg) = &self.dist
                && pg.is_poisoned()
            {
                return Err(ExecError::Backend {
                    context: "prepare(ulysses)".to_owned(),
                    detail: "attached ProcessGroup communicator is poisoned/aborted; recreate ProcessGroup before launching a new distributed run".to_owned(),
                });
            }
            return Ok(backend_rank);
        }
        if backend_rank.is_distributed() && has_sp_ops {
            return Err(ExecError::Backend {
                context: "prepare(ulysses)".to_owned(),
                detail: format!(
                    "single-rank graph with sequence-parallel ops cannot run on distributed ProcessGroup rank {}/{}; record graph with UlyssesRankConfig {{ rank: {}, world_size: {} }}",
                    backend_rank.rank,
                    backend_rank.world_size,
                    backend_rank.rank,
                    backend_rank.world_size
                ),
            });
        }
        Ok(UlyssesRankConfig::single())
    }

    /// Poison, revoke, abort this rank's NCCL communicator, and drop gang workspaces after
    /// distributed cancellation or a fatal collective error so subsequent requests start clean.
    fn abort_distributed_on_error(&self) {
        if let Some(pg) = &self.dist
            && pg.is_distributed()
        {
            let _ = pg.revoke_on_cancel(std::time::Duration::from_millis(500));
            pg.abort_own_rank();
            pg.clear_workspaces();
        }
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

    /// Latest EMA-smoothed sustained H2D bandwidth in GB/s (`[1.0, 128.0]`).
    pub fn measured_h2d_gbps(&self) -> Option<f64> {
        self.cost_tracker.measured_h2d_gbps()
    }

    /// Measured compute wall-clock duration in milliseconds for the most recently completed run.
    pub fn last_run_compute_ms(&self) -> Option<f64> {
        self.cost_tracker.last_run_compute_ms
    }

    /// Bind a persistent [`CostProfileStore`] + [`GpuSkuKey`] for automatic measured feedback.
    pub fn apply_cost_profile(&mut self, sku: GpuSkuKey, store: Arc<Mutex<CostProfileStore>>) {
        self.cost_tracker.bound = Some((sku, store));
    }

    /// Calibrate `base` with this backend's attached [`CostProfileStore`] and live measurements.
    pub fn calibrate_budget(
        &self,
        fp: Option<GraphFingerprint>,
        base: HardwareBudget,
    ) -> HardwareBudget {
        self.cost_tracker.calibrate(fp, base)
    }

    /// Atomically flush the attached [`CostProfileStore`] to disk (`Ok(())` when unbound/in-memory).
    pub fn flush_cost_profile(&self) -> std::io::Result<()> {
        self.cost_tracker.flush()
    }

    /// Publish a new source version. Rebind even the same provider after changing
    /// its contents. Explicitly registered weights continue to take precedence.
    pub fn bind_weight_source(&mut self, source: Arc<dyn WeightByteSource>) {
        self.invalidate_weight_bindings(None);
        self.weight_source = Some(source);
    }

    /// Register raw encoded host weight bytes for `(slot, key)`.
    pub fn insert_weight_bytes(
        &mut self,
        slot: impl Into<String>,
        key: impl Into<String>,
        bytes: Vec<u8>,
    ) {
        let binding = (slot.into(), key.into());
        if self.host_weights.get(&binding) == Some(&bytes) {
            return;
        }
        self.invalidate_weight_bindings(Some(&binding));
        self.host_weights.insert(binding, bytes);
    }

    /// Plans keep their keys and shapes across value changes. Retire a single
    /// override or all keys backed by the outgoing provider.
    fn invalidate_weight_bindings(&mut self, replaced: Option<&(String, String)>) {
        let host_weights = &self.host_weights;
        let matches_base = |key: &WeightKey, binding: &(String, String)| -> bool {
            key.0 == binding.0
                && (key.1 == binding.1
                    || key
                        .1
                        .strip_prefix(&binding.1)
                        .is_some_and(|rest| rest.starts_with("::adapters[")))
        };
        let affected = |key: &WeightKey| match replaced {
            Some(binding) => matches_base(key, binding),
            None => !host_weights.contains_key(key),
        };
        let _ = self.cpu_pinned.retain(|key| !affected(key));
        for slot in self.cpu_staged.values_mut() {
            slot.offsets.retain(|key, _| !affected(key));
        }
        self.stats.resident_pinned_bytes = self.cpu_pinned.total_bytes();
        #[cfg(feature = "cuda")]
        if let Some(state) = &mut self.cuda_state {
            state.prepared_exec_generation = state.prepared_exec_generation.wrapping_add(1).max(1);
            state.pinned_epoch = state.pinned_epoch.wrapping_add(1);
            state.warm_graph_fast_path = None;
            if state.pinned.keys_any(|k| affected(k)) {
                // Captured graphs may reference these addresses. Drain both streams, retire
                // affected graphs, and release only affected pinned weights so unrelated warm
                // plans stay resident.
                let _ = self.engine.sync_compute();
                let _ = self.engine.sync_copy();
                let removed: BTreeSet<WeightKey> = state
                    .pinned
                    .retain(|key| !affected(key))
                    .into_iter()
                    .collect();
                let retired = state.captured_plans.retire_referencing_keys(&removed);
                if !retired.is_empty() {
                    self.engine.destroy_graph_slots(&retired);
                }
                retire_graphs(&self.engine, state, false);
                for slot in state.staged.values_mut() {
                    slot.offsets.retain(|key, _| !affected(key));
                }
                self.stats.resident_pinned_bytes = state.pinned.total_bytes();
                self.stats.captured_graph_count = state.captured_plans.len() as u64;
            } else {
                // Staged values may be referenced by captured streaming graphlets.
                // Retire graphlet leases cleanly while retaining the ring allocation.
                retire_graphs(&self.engine, state, false);
                for slot in state.staged.values_mut() {
                    slot.offsets.retain(|key, _| !affected(key));
                }
                self.stats.resident_pinned_bytes = state.pinned.total_bytes();
            }
        }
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

    /// Number of the current plan's pinned weight tensors resident on the device.
    pub fn resident_pinned_weight_count(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let Some(state) = &self.cuda_state {
            return state.pinned.len();
        }
        self.cpu_pinned.len()
    }

    /// Total bytes of the current plan's resident pinned weights.
    pub fn resident_pinned_bytes(&self) -> u64 {
        #[cfg(feature = "cuda")]
        if let Some(state) = &self.cuda_state {
            return state.pinned.total_bytes();
        }
        self.cpu_pinned.total_bytes()
    }

    /// Current byte capacity of the activation arena (the last prepared plan's reservation).
    pub fn allocated_arena_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let Some(state) = &self.cuda_state {
            return state.arena.as_ref().map_or(0, DeviceBuf::bytes);
        }
        self.cpu_arena.len()
    }

    /// Number of live captured CUDA Graphs currently cached across plans.
    pub fn cached_captured_graph_count(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let Some(state) = &self.cuda_state {
            return state.captured_plans.len();
        }
        0
    }

    /// Execute `plan` using optional CUDA Graph capture/replay when enabled and eligible:
    /// - `FullResident` compute-only schedules with all `capture_safe` kernels use the
    ///   single-graph whole-plan capture fast path.
    /// - Streaming schedules (`PartialResidentPin`, `FullDoubleBuffered`, `SingleSlot`, or any
    ///   untiled schedule containing `WeightH2D` ops) partition into per-block CUDA graphlets
    ///   (`cr-427`) replayed against fixed-VA `varena` ring slots while async H2D transfers
    ///   overlap on `copy_stream`.
    /// - CPU, `ActivationStriped` tiled plans, or plans with CUDA graphs disabled run via
    ///   verified eager execution ([`execute_plan_inner`]). Recoverable capture declines fall back
    ///   to verified eager execution on the exact same [`CompiledPlan`].
    pub fn execute_plan_with_graph_capture(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> Result<ExecOutput, ExecError> {
        let bound_inputs: BTreeMap<ValId, ExecInput<'_>> = inputs
            .iter()
            .map(|(&val, bytes)| (val, ExecInput::Host(bytes.as_slice())))
            .collect();
        let bound_outputs = BTreeMap::new();
        let out = self.execute_bound_plan_dispatch(
            graph,
            plan,
            &bound_inputs,
            &bound_outputs,
            false,
            true,
        )?;
        Ok(ExecOutput {
            outputs: out.host_outputs,
            residency_mode: out.residency_mode,
            allocations_during_run: out.allocations_during_run,
            check_receipt: out.check_receipt,
        })
    }

    /// Execute `plan` with mixed host/device [`ExecInput`]s and [`ExecOutputBinding`]s, using
    /// CUDA Graph capture/replay (or per-block streaming CUDA graphlets) when enabled and
    /// eligible, with zero host round-trips for device-resident inputs and outputs (`cr-434` §6).
    pub fn execute_plan_with_bindings(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
    ) -> Result<BoundExecOutput, ExecError> {
        self.execute_bound_plan_dispatch(graph, plan, inputs, output_bindings, true, true)
    }

    fn execute_bound_plan_dispatch(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
        build_ordered: bool,
        allow_graph_capture: bool,
    ) -> Result<BoundExecOutput, ExecError> {
        self.check_cuda_required("execute_plan_with_bindings")?;
        #[cfg(feature = "cuda")]
        let _exec_engine = Arc::clone(&self.engine);
        #[cfg(feature = "cuda")]
        let _exec_guard = if _exec_engine.is_cuda() {
            let cuda = _exec_engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("execute_plan_with_bindings", 0, e))?;
            cuda.bind_thread_context()
                .map_err(|e| map_strassen_err("execute_plan_with_bindings_ctx", 0, e))?;
            Some(cuda.lock_exec_stream())
        } else {
            None
        };
        let resolved_rank = self.resolve_ulysses_topology(graph)?;
        let has_distributed_ulysses = resolved_rank.is_distributed()
            && (graph.has_sequence_parallel_attention() || graph.has_sequence_partition_ops());
        if !allow_graph_capture
            || !self.config.enable_cuda_graphs
            || !self.engine.is_cuda()
            || has_distributed_ulysses
            || matches!(plan.residency_mode, ResidencyMode::ActivationStriped { .. })
            || plan.schedule.iter().any(|op| {
                matches!(
                    op,
                    ScheduleOp::TileInputRead { .. } | ScheduleOp::TileOutputWrite { .. }
                )
            })
        {
            return execute_plan_inner(graph, plan, self, inputs, output_bindings, build_ordered);
        }

        #[cfg(feature = "cuda")]
        {
            let has_weight_h2d = plan
                .schedule
                .iter()
                .any(|op| matches!(op, ScheduleOp::WeightH2D { .. }));

            if plan.residency_mode == ResidencyMode::FullResident
                && !has_weight_h2d
                && plan.arena.kernel_choices.iter().all(|c| c.capture_safe)
            {
                return self.execute_cuda_graphed_with_bindings(
                    graph,
                    plan,
                    inputs,
                    output_bindings,
                    build_ordered,
                );
            }

            if has_weight_h2d
                || matches!(
                    plan.residency_mode,
                    ResidencyMode::PartialResidentPin { .. }
                        | ResidencyMode::FullDoubleBuffered { .. }
                        | ResidencyMode::SingleSlot
                )
            {
                return self.execute_cuda_streaming_graphlets_with_bindings(
                    graph,
                    plan,
                    inputs,
                    output_bindings,
                    build_ordered,
                );
            }
        }

        execute_plan_inner(graph, plan, self, inputs, output_bindings, build_ordered)
    }

    fn load_host_weight_ref(&self, weight: &WeightRef) -> Result<Vec<u8>, ExecError> {
        load_host_weight_from_ref(&self.host_weights, self.weight_source.as_ref(), weight)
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
    fn validate_bound_inputs(
        &self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
    ) -> Result<(), ExecError> {
        for &inp_val in &graph.inputs {
            let Some(input) = inputs.get(&inp_val) else {
                return Err(ExecError::MissingInput(inp_val));
            };
            let desc = graph
                .value_desc(inp_val)
                .ok_or_else(|| ExecError::Backend {
                    context: format!("input {inp_val}"),
                    detail: "missing value descriptor".to_owned(),
                })?;
            let slice =
                plan.arena
                    .value_slices
                    .get(&inp_val)
                    .ok_or_else(|| ExecError::Backend {
                        context: format!("input {inp_val}"),
                        detail: "missing planned arena slice".to_owned(),
                    })?;
            match input {
                ExecInput::Host(bytes) => {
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
                ExecInput::Device(handle) | ExecInput::DeviceDirect(handle) => {
                    self.validate_device_input(desc, slice.len, handle)?;
                }
            }
        }
        Ok(())
    }

    /// Zero-allocation warm CUDA Graph single-token decode fast path: replays the exact last
    /// captured single-output plan directly without rebuilding `BTreeMap` bindings, re-validating
    /// schedule invariants, or hashing 300 pinned weight VAs (`cr-445`).
    pub(crate) fn try_replay_warm_decode_graph(
        &mut self,
        fingerprint: GraphFingerprint,
        host_inputs: &[&[u8]],
        direct_handles: &[&DeviceTensorId],
    ) -> Result<Option<Vec<u8>>, ExecError> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (fingerprint, host_inputs, direct_handles);
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        {
            if !self.config.enable_cuda_graphs
                || !self.engine.is_cuda()
                || self.cost_tracker.is_enabled()
            {
                return Ok(None);
            }
            super::cancel::check()?;

            let (slot_idx, out_slice, expected_direct_hash) = {
                let Some(s) = self.cuda_state.as_ref() else {
                    return Ok(None);
                };
                let Some(entry) = s.warm_graph_fast_path.as_ref() else {
                    return Ok(None);
                };
                let arena_va = s.arena.as_ref().map_or(0, DeviceBuf::ptr);
                let Some(out_slice) = entry.single_host_output else {
                    return Ok(None);
                };
                if entry.graph_fingerprint != fingerprint
                    || entry.prepared_exec_generation != s.prepared_exec_generation
                    || entry.pinned_epoch != s.pinned_epoch
                    || entry.arena_va != arena_va
                    || entry.host_input_slices.len() != host_inputs.len()
                    || entry.direct_input_vals.len() != direct_handles.len()
                    || !s.captured_plans.is_fingerprint_live(fingerprint, |lease| {
                        self.engine.is_graph_slot_live(lease)
                    })
                {
                    return Ok(None);
                }
                for (bytes, (_, slice)) in host_inputs.iter().zip(entry.host_input_slices.iter()) {
                    if bytes.len() as u64 != slice.len {
                        return Ok(None);
                    }
                }
                let mut d_hash: u64 = 0xcbf29ce484222325;
                for (handle, &(val_id, expected_len)) in
                    direct_handles.iter().zip(entry.direct_input_vals.iter())
                {
                    let Ok(ptr) = self
                        .tensor_store
                        .cuda_device_ptr_len_only(handle, expected_len as usize)
                    else {
                        return Ok(None);
                    };
                    d_hash ^= val_id.0 as u64;
                    d_hash = d_hash.wrapping_mul(0x100000001b3);
                    d_hash ^= ptr;
                    d_hash = d_hash.wrapping_mul(0x100000001b3);
                }
                if d_hash != entry.direct_va_hash {
                    return Ok(None);
                }
                (entry.slot_idx, out_slice, d_hash)
            };
            let _ = expected_direct_hash;

            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("warm_decode_fast_replay", 0, e))?;
            let stream = cuda.compute_stream();
            let state = self.cuda_state.as_mut().ok_or_else(|| ExecError::Backend {
                context: "warm_decode_fast_replay".to_owned(),
                detail: "missing CUDA execution state".to_owned(),
            })?;
            const STAGING_CAP: usize = 64 * 1024;
            if state.scalar_staging.is_none()
                && let Ok(pinned) = PinnedHostBuf::alloc_zeroed(cuda.driver_arc(), STAGING_CAP)
            {
                state.scalar_staging = Some(pinned);
            }
            if state.readback_staging.is_none()
                && let Ok(pinned) = PinnedHostBuf::alloc_zeroed(cuda.driver_arc(), STAGING_CAP)
            {
                state.readback_staging = Some(pinned);
            }
            state.scalar_staging_cursor = 0;

            let mut uploaded_h2d = 0u64;
            let entry = state
                .warm_graph_fast_path
                .as_mut()
                .ok_or_else(|| ExecError::Backend {
                    context: "warm_decode_fast_replay".to_owned(),
                    detail: "warm graph fast path missing".to_owned(),
                })?;
            let arena = state.arena.as_ref().ok_or_else(|| ExecError::Backend {
                context: "warm_decode_fast_replay".to_owned(),
                detail: "CUDA arena not allocated".to_owned(),
            })?;
            for (idx, (&bytes, &(_, slice))) in host_inputs
                .iter()
                .zip(entry.host_input_slices.iter())
                .enumerate()
            {
                if entry
                    .last_host_inputs
                    .get(idx)
                    .is_some_and(|prev| prev.as_slice() == bytes)
                {
                    continue;
                }
                let off = slice.offset as usize;
                let len = bytes.len();
                if len > 0 {
                    let cursor = state.scalar_staging_cursor;
                    if let Some(pinned) = state.scalar_staging.as_mut()
                        && len <= 4096
                        && cursor.saturating_add(len) <= pinned.len()
                    {
                        pinned.as_mut_slice()[cursor..cursor + len].copy_from_slice(bytes);
                        arena
                            .upload_at_from_pinned_async(off, pinned, cursor, len, stream)
                            .map_err(|e| {
                                map_strassen_err("warm_decode_fast_h2d_pinned", len as u64, e)
                            })?;
                        state.scalar_staging_cursor =
                            cursor.saturating_add(len).next_multiple_of(16);
                    } else {
                        arena
                            .upload_at_sync(off, bytes, stream)
                            .map_err(|e| map_strassen_err("warm_decode_fast_h2d", len as u64, e))?;
                    }
                    uploaded_h2d = uploaded_h2d.saturating_add(len as u64);
                }
                if let Some(slot) = entry.last_host_inputs.get_mut(idx) {
                    slot.clear();
                    slot.extend_from_slice(bytes);
                }
            }

            cuda.launch_graph(slot_idx)
                .map_err(|e| map_strassen_err("warm_decode_fast_launch", 0, e))?;

            let out_off = out_slice.offset as usize;
            let out_len = out_slice.len as usize;
            let out_bytes = if out_len == 0 {
                Vec::new()
            } else if let Some(pinned) = state.readback_staging.as_mut()
                && out_len <= pinned.len()
            {
                arena
                    .download_at_to_pinned_sync(out_off, pinned, out_len, stream)
                    .map_err(|e| {
                        map_strassen_err("warm_decode_fast_d2h_pinned", out_len as u64, e)
                    })?;
                pinned.as_slice()[..out_len].to_vec()
            } else {
                let mut out = vec![0u8; out_len];
                arena
                    .download_at_sync(out_off, &mut out, stream)
                    .map_err(|e| map_strassen_err("warm_decode_fast_d2h", out_len as u64, e))?;
                out
            };

            self.stats.device_to_device_bytes_last_run = 0;
            self.stats.host_to_device_input_bytes_last_run = uploaded_h2d;
            self.stats.device_to_host_output_bytes_last_run = out_len as u64;
            self.stats.cuda_graph_replays = self.stats.cuda_graph_replays.saturating_add(1);
            Ok(Some(out_bytes))
        }
    }

    #[cfg(feature = "cuda")]
    fn build_warm_graph_fast_entry(
        graph: &OpGraph,
        plan: &CompiledPlan,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
        state: &CudaExecState,
        exec_gen: u64,
        arena_va: CuDevicePtr,
        slot_idx: usize,
        check_receipt: crate::exec::check::CheckReceipt,
    ) -> WarmGraphFastEntry {
        let mut d_hash: u64 = 0xcbf29ce484222325;
        let mut host_input_slices = Vec::new();
        let mut last_host_inputs = Vec::new();
        let mut direct_input_vals = Vec::new();
        let mut has_device_copy_input = false;
        for &v in &graph.inputs {
            let Some(&slice) = plan.arena.value_slices.get(&v) else {
                continue;
            };
            match inputs.get(&v) {
                Some(ExecInput::Host(bytes)) => {
                    host_input_slices.push((v, slice));
                    last_host_inputs.push(bytes.to_vec());
                }
                Some(ExecInput::DeviceDirect(_)) => {
                    if let Some(&p) = state.direct_device_input_ptrs.get(&v) {
                        d_hash ^= v.0 as u64;
                        d_hash = d_hash.wrapping_mul(0x100000001b3);
                        d_hash ^= p;
                        d_hash = d_hash.wrapping_mul(0x100000001b3);
                    }
                    direct_input_vals.push((v, slice.len));
                }
                Some(ExecInput::Device(_)) | None => {
                    has_device_copy_input = true;
                }
            }
        }
        let single_host_output = if !has_device_copy_input && graph.outputs.len() == 1 {
            let out_val = graph.outputs[0];
            let is_host = matches!(
                output_bindings.get(&out_val),
                None | Some(ExecOutputBinding::Host)
            );
            is_host
                .then(|| plan.arena.value_slices.get(&out_val).copied())
                .flatten()
        } else {
            None
        };
        WarmGraphFastEntry {
            graph_fingerprint: plan.graph_fingerprint,
            prepared_exec_generation: exec_gen,
            pinned_epoch: state.pinned_epoch,
            arena_va,
            direct_va_hash: d_hash,
            slot_idx,
            check_receipt,
            host_input_slices,
            last_host_inputs,
            direct_input_vals,
            single_host_output,
        }
    }

    #[cfg(feature = "cuda")]
    fn execute_cuda_graphed_with_bindings(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
        build_ordered: bool,
    ) -> Result<BoundExecOutput, ExecError> {
        // Zero-overhead warm CUDA Graph replay fast path: when the exact graph fingerprint,
        // prepared generation, pinned-weight epoch, arena VA, and direct-VA buffer pointers match
        // the last verified captured graph, skip redundant `verify_schedule` + `prepare` + SHA-256
        // layout hashing + 300-entry pinned VA map reconstruction (supporting both LLM host I/O
        // and device-bound diffusion loops with stream-ordered DtoD I/O!).
        let mut fast_direct_va_hash: u64 = 0xcbf29ce484222325;
        let mut fast_inputs_ok = !self.cost_tracker.is_enabled();
        if fast_inputs_ok {
            for &inp_val in &graph.inputs {
                match inputs.get(&inp_val) {
                    Some(ExecInput::Host(_) | ExecInput::Device(_)) => {}
                    Some(ExecInput::DeviceDirect(handle)) => {
                        if let Some(desc) = graph.value_desc(inp_val)
                            && let Some(slice) = plan.arena.value_slices.get(&inp_val)
                            && let Ok(ptr) =
                                self.tensor_store
                                    .cuda_device_ptr(handle, desc, slice.len as usize)
                        {
                            fast_direct_va_hash ^= inp_val.0 as u64;
                            fast_direct_va_hash = fast_direct_va_hash.wrapping_mul(0x100000001b3);
                            fast_direct_va_hash ^= ptr;
                            fast_direct_va_hash = fast_direct_va_hash.wrapping_mul(0x100000001b3);
                        } else {
                            fast_inputs_ok = false;
                            break;
                        }
                    }
                    _ => {
                        fast_inputs_ok = false;
                        break;
                    }
                }
            }
        }
        if fast_inputs_ok {
            let fast_hit = self.cuda_state.as_ref().and_then(|s| {
                let entry = s.warm_graph_fast_path.as_ref()?;
                let arena_va = s.arena.as_ref().map_or(0, DeviceBuf::ptr);
                if entry.graph_fingerprint == plan.graph_fingerprint
                    && entry.prepared_exec_generation == s.prepared_exec_generation
                    && entry.pinned_epoch == s.pinned_epoch
                    && entry.arena_va == arena_va
                    && entry.direct_va_hash == fast_direct_va_hash
                    && s.captured_plans
                        .is_fingerprint_live(plan.graph_fingerprint, |lease| {
                            self.engine.is_graph_slot_live(lease)
                        })
                {
                    Some((entry.slot_idx, entry.check_receipt.clone()))
                } else {
                    None
                }
            });
            if let Some((slot_idx, check_receipt)) = fast_hit {
                super::cancel::check()?;
                self.validate_bound_inputs(graph, plan, inputs)?;
                self.begin_run_telemetry();
                self.prepare_device_outputs(graph, plan, output_bindings)?;
                let allocs_before = self.allocations_since_ready();
                for &inp_val in &graph.inputs {
                    let slice = &plan.arena.value_slices[&inp_val];
                    match &inputs[&inp_val] {
                        ExecInput::Host(bytes) => {
                            if bytes.len() == 8
                                && graph
                                    .value_desc(inp_val)
                                    .is_some_and(|d| d.dtype == DType::I64 && d.shape.is_empty())
                                && let Some(state) = self.cuda_state.as_ref()
                                && let Ok(mut guard) = state.cached_i64_scalars.lock()
                            {
                                let mut raw = [0u8; 8];
                                raw.copy_from_slice(bytes);
                                guard.insert(inp_val, i64::from_le_bytes(raw));
                            }
                            self.write_input(slice, bytes)?;
                        }
                        ExecInput::Device(handle) => {
                            let desc = graph.value_desc(inp_val).ok_or_else(|| {
                                ExecError::Backend {
                                    context: format!("input {inp_val}"),
                                    detail: "missing value descriptor".to_owned(),
                                }
                            })?;
                            self.copy_device_input(slice, desc, handle)?;
                        }
                        ExecInput::DeviceDirect(_) => {}
                    }
                }
                if let Some(entry) = self
                    .cuda_state
                    .as_mut()
                    .and_then(|s| s.warm_graph_fast_path.as_mut())
                {
                    for (idx, &(v, _)) in entry.host_input_slices.iter().enumerate() {
                        if let Some(ExecInput::Host(bytes)) = inputs.get(&v)
                            && let Some(slot) = entry.last_host_inputs.get_mut(idx)
                        {
                            slot.clear();
                            slot.extend_from_slice(bytes);
                        }
                    }
                }
                {
                    let cuda = self
                        .engine
                        .cuda_inner()
                        .map_err(|e| map_strassen_err("cuda_graph_fast_replay", 0, e))?;
                    cuda.launch_graph(slot_idx)
                        .map_err(|e| map_strassen_err("cuda_graph_fast_replay", 0, e))?;
                }
                self.stats.cuda_graph_replays = self.stats.cuda_graph_replays.saturating_add(1);
                let (host_outputs, device_outputs, ordered_outputs) =
                    export_bound_outputs(graph, plan, self, output_bindings, None, build_ordered)?;
                let allocs_after = self.allocations_since_ready();
                let unplanned = allocs_after.saturating_sub(allocs_before);
                if unplanned > 0 {
                    release_exported_device_outputs(self, &device_outputs, &ordered_outputs);
                    return Err(ExecError::UnplannedAllocation { count: unplanned });
                }
                return Ok(BoundExecOutput {
                    ordered_outputs,
                    host_outputs,
                    device_outputs,
                    residency_mode: plan.residency_mode,
                    allocations_during_run: unplanned,
                    check_receipt,
                });
            }
        }

        let check_receipt = verify_schedule(graph, plan)?;
        self.validate_bound_inputs(graph, plan, inputs)?;
        self.begin_run_telemetry();
        self.prepare(graph, plan)?;
        self.prepare_device_outputs(graph, plan, output_bindings)?;

        // Sample Ready baseline BEFORE any input copy so the witness covers inputs -> export (`review-5400-exec` S4).
        let allocs_before = self.allocations_since_ready();
        for &inp_val in &graph.inputs {
            let slice = &plan.arena.value_slices[&inp_val];
            match &inputs[&inp_val] {
                ExecInput::Host(bytes) => {
                    if bytes.len() == 8
                        && graph
                            .value_desc(inp_val)
                            .is_some_and(|d| d.dtype == DType::I64 && d.shape.is_empty())
                        && let Some(state) = self.cuda_state.as_ref()
                        && let Ok(mut guard) = state.cached_i64_scalars.lock()
                    {
                        let mut raw = [0u8; 8];
                        raw.copy_from_slice(bytes);
                        guard.insert(inp_val, i64::from_le_bytes(raw));
                    }
                    self.write_input(slice, bytes)?;
                }
                ExecInput::Device(handle) => {
                    let desc = graph
                        .value_desc(inp_val)
                        .ok_or_else(|| ExecError::Backend {
                            context: format!("input {inp_val}"),
                            detail: "missing value descriptor".to_owned(),
                        })?;
                    self.copy_device_input(slice, desc, handle)?;
                }
                ExecInput::DeviceDirect(handle) => {
                    let desc = graph
                        .value_desc(inp_val)
                        .ok_or_else(|| ExecError::Backend {
                            context: format!("input {inp_val}"),
                            detail: "missing value descriptor".to_owned(),
                        })?;
                    self.bind_direct_device_input(inp_val, slice, desc, handle)?;
                }
            }
        }

        let (arena_va, exec_gen) = self
            .cuda_state
            .as_ref()
            .map(|s| {
                (
                    s.arena.as_ref().map_or(0, DeviceBuf::ptr),
                    s.prepared_exec_generation,
                )
            })
            .unwrap_or((0, 0));
        let plan_layout_digest = digest_plan_layout(plan, exec_gen);
        let required_pinned_vas = self
            .cuda_state
            .as_ref()
            .map(|s| collect_required_pinned_vas(graph, plan, s))
            .unwrap_or_default();

        let replay_slot = self.cuda_state.as_mut().and_then(|s| {
            let engine = &self.engine;
            s.captured_plans.replayable_slot(
                plan.graph_fingerprint,
                plan_layout_digest,
                arena_va,
                &required_pinned_vas,
                |lease| engine.is_graph_slot_live(lease),
            )
        });
        if replay_slot.is_none()
            && let Some(stale_lease) = self
                .cuda_state
                .as_mut()
                .and_then(|s| s.captured_plans.take_entry(plan.graph_fingerprint))
        {
            self.engine.destroy_graph_slots(&[stale_lease]);
            if let Some(state) = self.cuda_state.as_ref() {
                self.stats.captured_graph_count = state.captured_plans.len() as u64;
            }
        }

        let compute_t0 = self.cost_tracker.is_enabled().then(Instant::now);
        if let Some(slot_idx) = replay_slot {
            super::cancel::check()?;
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("cuda_graph_replay", 0, e))?;
            cuda.launch_graph(slot_idx)
                .map_err(|e| map_strassen_err("cuda_graph_replay", 0, e))?;
            if compute_t0.is_some() {
                cuda.sync_compute_stream()
                    .map_err(|e| map_strassen_err("cuda_graph_replay_sync", 0, e))?;
            }
            if let Some(state) = self.cuda_state.as_mut() {
                state.warm_graph_fast_path = Some(Self::build_warm_graph_fast_entry(
                    graph,
                    plan,
                    inputs,
                    output_bindings,
                    state,
                    exec_gen,
                    arena_va,
                    slot_idx,
                    check_receipt.clone(),
                ));
            }
            self.stats.cuda_graph_replays = self.stats.cuda_graph_replays.saturating_add(1);
        } else if self.is_capture_declined(plan_layout_digest, None) {
            // L1: This `(plan_layout_digest, whole-plan)` previously declined capture; execute
            // directly in eager mode without re-recording and declining on every subsequent step!
            super::cancel::check()?;
            self.run_schedule_compute_only(graph, plan)?;
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("cuda_eager_declined_sync", 0, e))?;
            cuda.sync_compute_stream()
                .map_err(|e| map_strassen_err("cuda_eager_declined_sync", 0, e))?;
        } else {
            super::cancel::check()?;
            // Attempt to capture the verified compute-only schedule; fall back to eager ONLY on
            // clean RecoverableCapture declines, never on Fatal faults or cancellation (`cr-444` P0-5).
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
            let begin_res = match slot_res {
                Ok(slot_lease) => {
                    let cuda = self
                        .engine
                        .cuda_inner()
                        .map_err(|e| map_strassen_err("cuda_graph_begin", 0, e))?;
                    match cuda.begin_capture_segment(slot_lease.slot_idx) {
                        Ok(guard) => Ok((slot_lease, guard)),
                        Err(err) => {
                            self.engine.destroy_graph_slots(&[slot_lease]);
                            Err(err)
                        }
                    }
                }
                Err(err) => Err(err),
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
                                    let cuda = self
                                        .engine
                                        .cuda_inner()
                                        .map_err(|e| map_strassen_err("cuda_graph_sync", 0, e))?;
                                    cuda.sync_compute_stream()
                                        .map_err(|e| map_strassen_err("cuda_graph_sync", 0, e))?;
                                    if let Some(state) = self.cuda_state.as_mut() {
                                        let captured_slot_idx = slot_lease.slot_idx;
                                        let evicted =
                                            state.captured_plans.insert(CapturedComputeGraph {
                                                fingerprint: plan.graph_fingerprint,
                                                plan_layout_digest,
                                                arena_va,
                                                pinned_vas: required_pinned_vas,
                                                lease: slot_lease,
                                                last_touch: 0,
                                            });
                                        if !evicted.is_empty() {
                                            self.engine.destroy_graph_slots(&evicted);
                                        }
                                        state.warm_graph_fast_path =
                                            Some(Self::build_warm_graph_fast_entry(
                                                graph,
                                                plan,
                                                inputs,
                                                output_bindings,
                                                state,
                                                exec_gen,
                                                arena_va,
                                                captured_slot_idx,
                                                check_receipt.clone(),
                                            ));
                                        self.stats.captured_graph_count =
                                            state.captured_plans.len() as u64;
                                    }
                                    self.stats.cuda_graph_captures =
                                        self.stats.cuda_graph_captures.saturating_add(1);
                                }
                                Err(CaptureSegmentError::RecoverableCapture(err)) => {
                                    self.engine.destroy_graph_slots(&[slot_lease]);
                                    if err.is_device_fault() || matches!(err, Error::Cancelled) {
                                        return Err(map_strassen_err("cuda_graph_end", 0, err));
                                    }
                                    super::cancel::check()?;
                                    self.mark_capture_declined(plan_layout_digest, None);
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
                                    self.engine.destroy_graph_slots(&[slot_lease]);
                                    return Err(map_strassen_err("cuda_graph_end", 0, err));
                                }
                            }
                        }
                        Err(err) => {
                            if let Ok(cuda) = self.engine.cuda_inner() {
                                cuda.abort_capture_segment(cap_guard);
                            }
                            self.engine.destroy_graph_slots(&[slot_lease]);
                            return Err(err);
                        }
                    }
                }
                Err(CaptureSegmentError::RecoverableCapture(err)) => {
                    if err.is_device_fault() || matches!(err, Error::Cancelled) {
                        return Err(map_strassen_err("cuda_graph_begin", 0, err));
                    }
                    super::cancel::check()?;
                    self.mark_capture_declined(plan_layout_digest, None);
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

        if let Some(t0) = compute_t0 {
            self.cost_tracker.finish_run(Some(t0.elapsed()));
        }

        let (host_outputs, device_outputs, ordered_outputs) =
            export_bound_outputs(graph, plan, self, output_bindings, None, build_ordered)?;

        // Check StreamAllocWitness AFTER output export so zero post-Ready allocations escape!
        let allocs_after = self.allocations_since_ready();
        let unplanned = allocs_after.saturating_sub(allocs_before);
        if unplanned > 0 {
            release_exported_device_outputs(self, &device_outputs, &ordered_outputs);
            return Err(ExecError::UnplannedAllocation { count: unplanned });
        }

        Ok(BoundExecOutput {
            ordered_outputs,
            host_outputs,
            device_outputs,
            residency_mode: plan.residency_mode,
            allocations_during_run: unplanned,
            check_receipt,
        })
    }

    #[cfg(feature = "cuda")]
    fn execute_cuda_streaming_graphlets_with_bindings(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
        build_ordered: bool,
    ) -> Result<BoundExecOutput, ExecError> {
        let check_receipt = verify_schedule(graph, plan)?;
        self.validate_bound_inputs(graph, plan, inputs)?;
        self.begin_run_telemetry();
        self.prepare(graph, plan)?;
        self.prepare_device_outputs(graph, plan, output_bindings)?;

        // Sample Ready baseline BEFORE any input copy so the witness covers inputs -> export (`review-5400-exec` S4).
        let allocs_before = self.allocations_since_ready();
        for &inp_val in &graph.inputs {
            let slice = &plan.arena.value_slices[&inp_val];
            match &inputs[&inp_val] {
                ExecInput::Host(bytes) => {
                    if bytes.len() == 8
                        && graph
                            .value_desc(inp_val)
                            .is_some_and(|d| d.dtype == DType::I64 && d.shape.is_empty())
                        && let Some(state) = self.cuda_state.as_ref()
                        && let Ok(mut guard) = state.cached_i64_scalars.lock()
                    {
                        let mut raw = [0u8; 8];
                        raw.copy_from_slice(bytes);
                        guard.insert(inp_val, i64::from_le_bytes(raw));
                    }
                    self.write_input(slice, bytes)?;
                }
                ExecInput::Device(handle) => {
                    let desc = graph
                        .value_desc(inp_val)
                        .ok_or_else(|| ExecError::Backend {
                            context: format!("input {inp_val}"),
                            detail: "missing value descriptor".to_owned(),
                        })?;
                    self.copy_device_input(slice, desc, handle)?;
                }
                ExecInput::DeviceDirect(handle) => {
                    let desc = graph
                        .value_desc(inp_val)
                        .ok_or_else(|| ExecError::Backend {
                            context: format!("input {inp_val}"),
                            detail: "missing value descriptor".to_owned(),
                        })?;
                    self.bind_direct_device_input(inp_val, slice, desc, handle)?;
                }
            }
        }
        let (arena_va, exec_gen) = self
            .cuda_state
            .as_ref()
            .map(|s| {
                (
                    s.arena.as_ref().map_or(0, DeviceBuf::ptr),
                    s.prepared_exec_generation,
                )
            })
            .unwrap_or((0, 0));
        let plan_layout_digest = digest_plan_layout(plan, exec_gen);

        let mut saw_terminal_join = false;
        for segment in partition_schedule_into_segments(graph, plan) {
            match segment {
                ScheduleSegment::SyncOrCopy(op_idx) => match &plan.schedule[op_idx] {
                    ScheduleOp::WeightH2D {
                        slot,
                        weights,
                        bytes,
                        ..
                    } => self.weight_h2d(*slot, weights, *bytes)?,
                    ScheduleOp::SignalCopyReady { event, slot, .. } => {
                        self.signal_copy_ready(*event, *slot)?
                    }
                    ScheduleOp::WaitCopyReady { event, slot, .. } => {
                        self.wait_copy_ready(*event, *slot)?
                    }
                    ScheduleOp::SignalCopyFree { event, slot, .. } => {
                        self.signal_copy_free(*event, *slot)?
                    }
                    ScheduleOp::WaitCopyFree { event, slot, .. } => {
                        self.wait_copy_free(*event, *slot)?
                    }
                    ScheduleOp::TerminalJoin { drain_events, .. } => {
                        self.terminal_join(drain_events)?;
                        saw_terminal_join = true;
                    }
                    ScheduleOp::ComputeNode { .. } => {
                        self.run_schedule_compute_range(graph, plan, op_idx, op_idx + 1)?
                    }
                    ScheduleOp::TileInputRead { .. } | ScheduleOp::TileOutputWrite { .. } => {
                        return Err(ExecError::Backend {
                            context: "cuda_streaming_graphlets".to_owned(),
                            detail: "tiled op not supported in untiled graphlet path".to_owned(),
                        });
                    }
                },
                ScheduleSegment::ComputeRun {
                    seg_idx,
                    start_op,
                    end_op,
                    capture_safe,
                    used_ring_slots,
                    used_pinned_keys,
                } => {
                    self.cost_tracker.mark_compute_start();
                    if !capture_safe || (end_op - start_op) < 2 {
                        self.run_schedule_compute_range(graph, plan, start_op, end_op)?;
                    } else {
                        self.run_or_capture_graphlet(
                            graph,
                            plan,
                            plan_layout_digest,
                            seg_idx,
                            start_op,
                            end_op,
                            arena_va,
                            &used_ring_slots,
                            &used_pinned_keys,
                        )?;
                    }
                }
            }
        }

        if !saw_terminal_join {
            self.engine
                .cuda_inner()
                .and_then(|c| c.sync_compute_stream())
                .map_err(|e| map_strassen_err("cuda_graphlet_final_sync", 0, e))?;
            self.cost_tracker.finish_run(None);
        }
        let (host_outputs, device_outputs, ordered_outputs) =
            export_bound_outputs(graph, plan, self, output_bindings, None, build_ordered)?;

        // Check StreamAllocWitness AFTER output export so zero post-Ready allocations escape!
        let unplanned = self.allocations_since_ready().saturating_sub(allocs_before);
        if unplanned > 0 {
            release_exported_device_outputs(self, &device_outputs, &ordered_outputs);
            return Err(ExecError::UnplannedAllocation { count: unplanned });
        }
        Ok(BoundExecOutput {
            ordered_outputs,
            host_outputs,
            device_outputs,
            residency_mode: plan.residency_mode,
            allocations_during_run: unplanned,
            check_receipt,
        })
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn run_or_capture_graphlet(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        plan_layout_digest: [u8; 32],
        seg_idx: usize,
        start_op: usize,
        end_op: usize,
        arena_va: u64,
        used_ring_slots: &[SlotId],
        used_pinned_keys: &[(String, String)],
    ) -> Result<(), ExecError> {
        super::cancel::check()?;
        let key = {
            let s = self.cuda_state.as_ref().ok_or_else(|| ExecError::Backend {
                context: format!("cuda_graphlet[{seg_idx}]"),
                detail: "missing CUDA execution state".to_owned(),
            })?;
            GraphletKey {
                fingerprint: plan.graph_fingerprint,
                plan_layout_digest,
                seg_idx,
                arena_va,
                ring_slot_vas_digest: digest_ring_slot_vas(used_ring_slots, |id| {
                    s.staged.get(&id).map_or(0, |st| st.buf.ptr())
                }),
                staged_offsets_digest: digest_staged_offsets(used_ring_slots, |id| {
                    s.staged.get(&id).map(|st| st.offsets.iter())
                }),
                pinned_vas_digest: digest_pinned_vas(used_pinned_keys, |k| {
                    s.pinned.get(k).map_or(0, PinnedWeightBuf::ptr)
                }),
            }
        };

        let replay_slot = {
            let eng = &self.engine;
            self.cuda_state.as_mut().and_then(|s| {
                s.graphlets
                    .resolve_live(&key, |l| eng.is_graph_slot_live(l))
            })
        };
        if let Some(slot_idx) = replay_slot {
            self.engine
                .cuda_inner()
                .and_then(|c| c.launch_graph(slot_idx))
                .map_err(|e| map_strassen_err("cuda_graphlet_replay", 0, e))?;
            self.stats.cuda_graphlet_replays = self.stats.cuda_graphlet_replays.saturating_add(1);
            return Ok(());
        }

        // L1: Remember declined graphlet captures per `(plan_layout_digest, seg_idx)` so a segment
        // that declined once is executed eagerly on subsequent steps without re-recording!
        if self.is_capture_declined(plan_layout_digest, Some(seg_idx)) {
            return self.run_schedule_compute_range(graph, plan, start_op, end_op);
        }

        if let Some(stale) = self
            .cuda_state
            .as_mut()
            .and_then(|s| s.graphlets.take_stale(plan.graph_fingerprint, seg_idx))
        {
            self.engine.destroy_graph_slots(&[stale]);
        }
        let (owner_weak, graph_ns, preferred) = self
            .cuda_state
            .as_ref()
            .map(|s| {
                (
                    Arc::downgrade(&s.graph_owner),
                    s.graph_ns,
                    s.graphlets.live_slot_indices(),
                )
            })
            .ok_or_else(|| ExecError::Backend {
                context: format!("cuda_graphlet_capture[{seg_idx}]"),
                detail: "missing CUDA execution state".to_owned(),
            })?;
        let slot_key = graphlet_slot_key(graph_ns, plan.graph_fingerprint, seg_idx);
        let slot_res = self
            .engine
            .cuda_inner()
            .map_err(|e| map_strassen_err("cuda_graphlet_slot", 0, e))?
            .graph_slot_for(slot_key, &owner_weak, &[], &preferred);
        let begin_res = match slot_res {
            Ok(lease) => match self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("cuda_graphlet_begin", 0, e))?
                .begin_capture_segment(lease.slot_idx)
            {
                Ok(guard) => Ok((lease, guard)),
                Err(err) => {
                    self.engine.destroy_graph_slots(&[lease]);
                    Err(err)
                }
            },
            Err(err) => Err(err),
        };

        let (slot_lease, cap_guard) = match begin_res {
            Ok(pair) => pair,
            Err(CaptureSegmentError::RecoverableCapture(err)) => {
                if err.is_device_fault() || matches!(err, Error::Cancelled) {
                    return Err(map_strassen_err("cuda_graphlet_begin", 0, err));
                }
                super::cancel::check()?;
                self.mark_capture_declined(plan_layout_digest, Some(seg_idx));
                self.stats.cuda_graphlet_fallbacks =
                    self.stats.cuda_graphlet_fallbacks.saturating_add(1);
                return self.run_schedule_compute_range(graph, plan, start_op, end_op);
            }
            Err(CaptureSegmentError::Fatal(err)) => {
                return Err(map_strassen_err("cuda_graphlet_begin", 0, err));
            }
        };

        if let Err(err) = self.run_schedule_compute_range(graph, plan, start_op, end_op) {
            if let Ok(cuda) = self.engine.cuda_inner() {
                cuda.abort_capture_segment(cap_guard);
            }
            self.engine.destroy_graph_slots(&[slot_lease]);
            return Err(err);
        }
        let end_res = self
            .engine
            .cuda_inner()
            .map_err(|e| map_strassen_err("cuda_graphlet_end", 0, e))?
            .end_and_launch_capture_segment(slot_lease.slot_idx, cap_guard);
        match end_res {
            Ok(()) => {
                let evicted = self
                    .cuda_state
                    .as_mut()
                    .map(|s| {
                        s.graphlets.insert(CapturedGraphlet {
                            key,
                            lease: slot_lease,
                        })
                    })
                    .unwrap_or_default();
                if !evicted.is_empty() {
                    self.engine.destroy_graph_slots(&evicted);
                }
                self.stats.cuda_graphlet_captures =
                    self.stats.cuda_graphlet_captures.saturating_add(1);
                Ok(())
            }
            Err(CaptureSegmentError::RecoverableCapture(err)) => {
                self.engine.destroy_graph_slots(&[slot_lease]);
                if err.is_device_fault() || matches!(err, Error::Cancelled) {
                    return Err(map_strassen_err("cuda_graphlet_end", 0, err));
                }
                super::cancel::check()?;
                self.mark_capture_declined(plan_layout_digest, Some(seg_idx));
                self.stats.cuda_graphlet_fallbacks =
                    self.stats.cuda_graphlet_fallbacks.saturating_add(1);
                self.run_schedule_compute_range(graph, plan, start_op, end_op)
            }
            Err(CaptureSegmentError::Fatal(err)) => {
                self.engine.destroy_graph_slots(&[slot_lease]);
                Err(map_strassen_err("cuda_graphlet_end", 0, err))
            }
        }
    }

    #[cfg(feature = "cuda")]
    fn run_schedule_compute_only(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
    ) -> Result<(), ExecError> {
        self.run_schedule_compute_range(graph, plan, 0, plan.schedule.len())
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn try_fuse_act_prologue(
        &self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        sched_idx: usize,
        end_op: usize,
        use_counts: &BTreeMap<ValId, usize>,
        graph_outputs: &BTreeSet<ValId>,
        node: &OpNode,
        input_descs: &[&TensorDesc],
        input_slices: &[(ValId, ArenaSlice)],
        output_slices: &[(ValId, ArenaSlice)],
    ) -> Option<PendingActPrologue> {
        use crate::kernels::abi::CozyInt8Prologue;
        if self.inject_oom_once_at_node.is_some()
            || self.inject_unplanned_alloc_at_node.is_some()
            || node.outputs.len() != 1
            || output_slices.len() != 1
        {
            return None;
        }
        let out_val = node.outputs[0];
        if graph_outputs.contains(&out_val) {
            return None;
        }
        let total_uses = *use_counts.get(&out_val)?;
        if total_uses == 0 {
            return None;
        }
        let state = self.cuda_state.as_ref()?;
        let arena_base = state.arena.as_ref()?.ptr();
        let slice_va = |s: &ArenaSlice| arena_base.checked_add(s.offset);
        let skipped_out_ptr = slice_va(&output_slices[0].1)?;

        // Extract candidate prologue inputs & geometry from `Modulate` or `SiluMul`.
        let (
            orig_x_ptr,
            orig_x_end,
            m,
            k,
            scale_ptr,
            scale_end,
            shift_ptr,
            shift_end,
            up_ptr,
            up_end,
            scale_stride,
            shift_stride,
            rows_per_entry,
            norm,
            eps,
            activation,
        ) = match &node.op {
            OpKind::Modulate {
                eps,
                norm_kind,
                zero_centered,
                weight,
                bias,
            } => {
                if *zero_centered || weight.is_some() || bias.is_some() {
                    return None;
                }
                let in_desc = *input_descs.first()?;
                if in_desc.dtype != DType::Bf16 {
                    return None;
                }
                let k = *in_desc.shape.last()?;
                if k == 0 || !k.is_multiple_of(8) {
                    return None;
                }
                let numel = in_desc.numel().ok()?;
                if numel == 0 || !numel.is_multiple_of(k) {
                    return None;
                }
                let m = numel / k;
                let has_shift = input_descs.len() == 3;
                if !has_shift && input_descs.len() != 2 {
                    return None;
                }
                let scale_idx = if has_shift { 2 } else { 1 };
                let scale_desc = input_descs[scale_idx];
                if scale_desc.dtype != DType::Bf16 {
                    return None;
                }
                let scale_numel = scale_desc.numel().ok()?;
                if scale_numel == 0 || !scale_numel.is_multiple_of(k) {
                    return None;
                }
                let scale_rows = scale_numel / k;
                if !m.is_multiple_of(scale_rows) {
                    return None;
                }
                let rows_per_entry = i32::try_from(m / scale_rows).ok()?;
                if rows_per_entry <= 0 {
                    return None;
                }
                let (shift_ptr, shift_end, shift_stride) = if has_shift {
                    let sh_desc = input_descs[1];
                    if sh_desc.dtype != DType::Bf16 || sh_desc.numel().ok()? != scale_numel {
                        return None;
                    }
                    let sp = slice_va(&input_slices[1].1)?;
                    let se = sp.checked_add(input_slices[1].1.len)?;
                    let ss = if scale_rows > 1 { k as i64 } else { 0 };
                    (sp, se, ss)
                } else {
                    (0, 0, 0)
                };
                let xp = slice_va(&input_slices[0].1)?;
                let xe = xp.checked_add(input_slices[0].1.len)?;
                let scp = slice_va(&input_slices[scale_idx].1)?;
                let sce = scp.checked_add(input_slices[scale_idx].1.len)?;
                let scale_stride = if scale_rows > 1 { k as i64 } else { 0 };
                let norm = match norm_kind {
                    NormKind::LayerNorm => CozyInt8Prologue::NORM_LAYER,
                    NormKind::RmsNorm => CozyInt8Prologue::NORM_RMS,
                };
                (
                    xp,
                    xe,
                    m,
                    k,
                    scp,
                    sce,
                    shift_ptr,
                    shift_end,
                    0,
                    0,
                    scale_stride,
                    shift_stride,
                    rows_per_entry,
                    norm,
                    eps.to_f32(),
                    CozyInt8Prologue::ACT_NONE,
                )
            }
            OpKind::SiluMul => {
                if input_descs.len() != 2
                    || input_descs[0].dtype != DType::Bf16
                    || input_descs[1].dtype != DType::Bf16
                    || input_descs[0].shape != input_descs[1].shape
                {
                    return None;
                }
                let k = *input_descs[0].shape.last()?;
                if k == 0 || !k.is_multiple_of(8) {
                    return None;
                }
                let numel = input_descs[0].numel().ok()?;
                if numel == 0 || !numel.is_multiple_of(k) {
                    return None;
                }
                let m = numel / k;
                let gp = slice_va(&input_slices[0].1)?;
                let ge = gp.checked_add(input_slices[0].1.len)?;
                let up = slice_va(&input_slices[1].1)?;
                let ue = up.checked_add(input_slices[1].1.len)?;
                (
                    gp,
                    ge,
                    m,
                    k,
                    0,
                    0,
                    0,
                    0,
                    up,
                    ue,
                    0,
                    0,
                    1,
                    CozyInt8Prologue::NORM_NONE,
                    0.0,
                    CozyInt8Prologue::ACT_SWIGLU,
                )
            }
            _ => return None,
        };

        let (_, need_ws) = act_quant_layout(m, k)?;
        // Verify that ALL consumers of `out_val` are an immediately following contiguous run of
        // quantized `gemm_int8_mma` / `gemm_fp8_tma` `Linear` nodes sharing `(m, k)` and whose
        // outputs never clobber any prologue input buffer.
        let mut matched = 0usize;
        let mut common_kernel: Option<&str> = None;
        for next_op in &plan.schedule[sched_idx + 1..end_op] {
            let ScheduleOp::ComputeNode {
                node_id: next_id,
                kernel_id: next_kid,
                input_slices: next_in,
                output_slices: next_out,
                workspace_slice: next_ws,
                ..
            } = next_op
            else {
                break;
            };
            let next_node = graph.node(*next_id)?;
            if next_node.inputs.first().copied() != Some(out_val) {
                break;
            }
            if next_node.inputs[1..].contains(&out_val) {
                return None;
            }
            let OpKind::Linear { in_features, .. } = &next_node.op else {
                return None;
            };
            if !matches!(next_kid.as_str(), "gemm_int8_mma" | "gemm_fp8_tma") || *in_features != k {
                return None;
            }
            if let Some(ck) = common_kernel {
                if ck != next_kid.as_str() {
                    return None;
                }
            } else {
                common_kernel = Some(next_kid.as_str());
            }
            let next_in_desc = graph.value_desc(out_val)?;
            if next_in_desc.dtype != DType::Bf16 || next_in_desc.numel().ok()? != m * k {
                return None;
            }
            let ws_s = next_ws.as_ref()?;
            if ws_s.len < need_ws {
                return None;
            }
            let ws_start = slice_va(ws_s)?;
            let ws_end = ws_start.checked_add(ws_s.len)?;
            if cuda_ranges_overlap(ws_start, ws_end, orig_x_ptr, orig_x_end)
                || (scale_ptr != 0 && cuda_ranges_overlap(ws_start, ws_end, scale_ptr, scale_end))
                || (shift_ptr != 0 && cuda_ranges_overlap(ws_start, ws_end, shift_ptr, shift_end))
                || (up_ptr != 0 && cuda_ranges_overlap(ws_start, ws_end, up_ptr, up_end))
            {
                return None;
            }
            if next_in.first()?.0 != out_val {
                return None;
            }
            let out_s = &next_out.first()?.1;
            let op_start = slice_va(out_s)?;
            let op_end = op_start.checked_add(out_s.len)?;
            if cuda_ranges_overlap(op_start, op_end, orig_x_ptr, orig_x_end)
                || (scale_ptr != 0 && cuda_ranges_overlap(op_start, op_end, scale_ptr, scale_end))
                || (shift_ptr != 0 && cuda_ranges_overlap(op_start, op_end, shift_ptr, shift_end))
                || (up_ptr != 0 && cuda_ranges_overlap(op_start, op_end, up_ptr, up_end))
            {
                return None;
            }
            matched += 1;
            if matched == total_uses {
                break;
            }
        }
        if matched != total_uses {
            return None;
        }
        Some(PendingActPrologue {
            skipped_out_ptr,
            orig_x_ptr,
            m,
            k,
            scale_ptr,
            shift_ptr,
            up_ptr,
            scale_stride,
            shift_stride,
            rows_per_entry,
            norm,
            eps,
            activation,
            remaining_uses: matched,
        })
    }

    #[cfg(feature = "cuda")]
    fn run_schedule_compute_range(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        start_op: usize,
        end_op: usize,
    ) -> Result<(), ExecError> {
        if let Some(state) = self.cuda_state.as_mut() {
            state.cached_quant_act = None;
            state.scratch_val_ptrs.clear();
            if let Ok(mut guard) = state.last_act_quant.lock() {
                *guard = None;
            }
            if let Ok(mut guard) = state.pending_act_prologue.lock() {
                *guard = None;
            }
            if let Ok(mut guard) = state.cached_kv_max.lock() {
                *guard = None;
            }
            if let Ok(mut guard) = state.cached_ggml_q8_1.lock() {
                *guard = None;
            }
            if let Ok(mut guard) = state.cached_ggml_f32_act.lock() {
                *guard = None;
            }
        }
        let (quant_scratch_bytes, fused_out_scratch_bytes, direct_inputs) = self
            .cuda_state
            .as_ref()
            .map(|s| {
                (
                    s.quant_act_scratch.as_ref().map_or(0u64, |b| b.bytes() as u64),
                    s.fused_out_scratch.as_ref().map_or(0u64, |b| b.bytes() as u64),
                    s.direct_device_input_ptrs.keys().copied().collect::<BTreeSet<_>>(),
                )
            })
            .unwrap_or_default();
        let (has_prologue_quant, has_ggml, has_fused_add_rmsnorm_bf16) = self
            .engine
            .cuda_inner()
            .ok()
            .map(|c| {
                (
                    c.ops().has_int8_convrot(),
                    c.ops().has_ggml(),
                    c.ops().has_fused_residual_rmsnorm_adaln_bf16(),
                )
            })
            .unwrap_or((false, false, false));
        let pinned_ptr = |key: &WeightKey| -> Option<CuDevicePtr> {
            self.cuda_state
                .as_ref()
                .and_then(|s| s.pinned.get(key).map(PinnedWeightBuf::ptr))
        };
        let opt = analyze_cuda_schedule_range(
            graph,
            plan,
            start_op,
            end_op,
            quant_scratch_bytes,
            fused_out_scratch_bytes,
            has_prologue_quant,
            has_ggml,
            has_fused_add_rmsnorm_bf16,
            &direct_inputs,
            &pinned_ptr,
        );
        let mut use_counts: BTreeMap<ValId, usize> = BTreeMap::new();
        for node in &graph.nodes {
            for &v in &node.inputs {
                *use_counts.entry(v).or_insert(0) += 1;
            }
        }
        let graph_outputs: BTreeSet<ValId> = graph.outputs.iter().copied().collect();
        let mut fused_prologues = 0usize;
        let run_res: Result<(), ExecError> = (|| {
            for (rel_idx, op) in plan.schedule[start_op..end_op].iter().enumerate() {
                let op_idx = start_op + rel_idx;
                if opt.skip_ops.contains(&op_idx) {
                    continue;
                }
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
                        input_descs.push(graph.value_desc(val_id).ok_or_else(|| {
                            ExecError::Backend {
                                context: format!("node {node_id} input {val_id}"),
                                detail: "value desc missing".to_owned(),
                            }
                        })?);
                    }
                    let mut output_descs = Vec::with_capacity(node.outputs.len());
                    for &val_id in &node.outputs {
                        output_descs.push(graph.value_desc(val_id).ok_or_else(|| {
                            ExecError::Backend {
                                context: format!("node {node_id} output {val_id}"),
                                detail: "value desc missing".to_owned(),
                            }
                        })?);
                    }
                    let resolved_inputs: Vec<(ValId, ArenaSlice)> = input_slices
                        .iter()
                        .map(|&(v, s)| (v, opt.alias_slice.get(&v).copied().unwrap_or(s)))
                        .collect();
                    let resolved_outputs: Vec<(ValId, ArenaSlice)> = output_slices
                        .iter()
                        .map(|&(v, s)| (v, opt.alias_slice.get(&v).copied().unwrap_or(s)))
                        .collect();

                    // Fused path 1: Modulate(LayerNorm|RmsNorm) -> INT8 Hadamard quantize into scratch.
                    if let Some(&target_val) = opt.fused_mod_quant.get(&op_idx) {
                        if let Some(state) = self.cuda_state.as_ref() {
                            if let Ok(mut guard) = state.last_act_quant.lock() { *guard = None; }
                            if let Ok(mut guard) = state.pending_act_prologue.lock() { *guard = None; }
                        }
                        let shift_segs = opt.segmented_broadcast.get(&node.inputs[1]).map(Vec::as_slice);
                        let scale_segs = opt.segmented_broadcast.get(&node.inputs[2]).map(Vec::as_slice);
                        self.exec_fused_modulate_int8_quant(
                            node,
                            target_val,
                            &input_descs,
                            &resolved_inputs,
                            shift_segs,
                            scale_segs,
                        )?;
                        fused_prologues += 1;
                        continue;
                    }

                    // Fused path 2: GroupNorm + Silu (`apply_silu = true`) directly into Silu's output.
                    if let Some(&silu_out_slice) = opt.fused_gn_silu.get(&op_idx) {
                        if let Some(state) = self.cuda_state.as_mut() {
                            state.cached_quant_act = None;
                            if let Ok(mut guard) = state.last_act_quant.lock() { *guard = None; }
                            if let Ok(mut guard) = state.pending_act_prologue.lock() { *guard = None; }
                        }
                        self.exec_fused_group_norm_silu(
                            node,
                            &input_descs,
                            &resolved_inputs,
                            silu_out_slice,
                            *weight_slot,
                        )?;
                        continue;
                    }

                    // Fused path 3: `linear_in` split into contiguous `[gate | up]` halves for SwiGLU prologue.
                    if let Some(&ff) = opt.split_linear_in.get(&op_idx) {
                        self.exec_split_int8_linear_in(
                            node,
                            ff,
                            &input_descs,
                            &resolved_inputs,
                            &resolved_outputs,
                            workspace_slice.as_ref(),
                            *weight_slot,
                        )?;
                        continue;
                    }

                    // Fused path 4: SwiGLU prologue (`ACT_SWIGLU`, `up != null`) + `gemm_int8_mma`.
                    if let Some(&(h_slice, rows, ff)) = opt.swiglu_linear_out.get(&op_idx) {
                        self.exec_swiglu_int8_linear_out(
                            node,
                            h_slice,
                            rows,
                            ff,
                            &resolved_outputs,
                            workspace_slice.as_ref(),
                            *weight_slot,
                        )?;
                        if let Some(state) = self.cuda_state.as_mut() {
                            state.cached_quant_act = None;
                            if let Ok(mut guard) = state.last_act_quant.lock() { *guard = None; }
                            if let Ok(mut guard) = state.pending_act_prologue.lock() { *guard = None; }
                        }
                        fused_prologues += 1;
                        continue;
                    }

                    // Fused path 4b: Segmented `GateResidual(Linear)` reading `[1, D]` per-segment
                    // gates directly from L1 cache without materializing `[S, D]` Expand+Concat.
                    if matches!(node.op, OpKind::GateResidual { mode: GateMode::Linear })
                        && input_descs.len() >= 3
                        && input_descs[0].dtype == DType::Bf16
                        && input_descs[2].dtype == DType::Bf16
                        && let Some(gate_segs) = opt.segmented_broadcast.get(&node.inputs[2])
                    {
                        if let Some(state) = self.cuda_state.as_mut() {
                            state.cached_quant_act = None;
                            if let Ok(mut guard) = state.last_act_quant.lock() { *guard = None; }
                            if let Ok(mut guard) = state.pending_act_prologue.lock() { *guard = None; }
                        }
                        self.exec_segmented_gate_residual(
                            node,
                            &input_descs,
                            &resolved_inputs,
                            &resolved_outputs,
                            gate_segs,
                        )?;
                        continue;
                    }

                    // Fused path F0: `lm_head Linear -> Argmax` direct F32 logits (skips BF16 round+cast).
                    if let Some(la_plan) = opt.fused_linear_argmax.get(&op_idx) {
                        self.exec_fused_linear_argmax(
                            node,
                            kernel_id,
                            &input_descs,
                            &resolved_inputs,
                            workspace_slice.as_ref(),
                            *weight_slot,
                            la_plan,
                        )?;
                        if let Some(state) = self.cuda_state.as_ref() {
                            if let Ok(mut guard) = state.cached_ggml_q8_1.lock() { *guard = None; }
                            if let Ok(mut guard) = state.cached_ggml_f32_act.lock() { *guard = None; }
                        }
                        continue;
                    }

                    // Fused path F5: BF16 `Add(residual, x) + RmsNorm` via `residual_rms_norm_adaln_bf16`.
                    if let Some(ar_plan) = opt.fused_add_rmsnorm_bf16.get(&op_idx) {
                        if let Some(state) = self.cuda_state.as_mut() {
                            state.cached_quant_act = None;
                            if let Ok(mut guard) = state.last_act_quant.lock() { *guard = None; }
                            if let Ok(mut guard) = state.pending_act_prologue.lock() { *guard = None; }
                            if let Ok(mut guard) = state.cached_ggml_q8_1.lock() { *guard = None; }
                            if let Ok(mut guard) = state.cached_ggml_f32_act.lock() { *guard = None; }
                        }
                        self.exec_fused_add_rmsnorm_bf16(
                            node,
                            &input_descs,
                            &resolved_inputs,
                            &resolved_outputs,
                            ar_plan,
                        )?;
                        continue;
                    }

                    // Fused path F2: GGUF `RmsNorm -> block_q8_1` via `ggml_grouped_rms_norm_q8_1`.
                    if let Some(&norm_out_val) = opt.fused_rmsnorm_q8_1.get(&op_idx) {
                        if let Some(state) = self.cuda_state.as_mut() {
                            state.cached_quant_act = None;
                            if let Ok(mut guard) = state.last_act_quant.lock() { *guard = None; }
                            if let Ok(mut guard) = state.pending_act_prologue.lock() { *guard = None; }
                            if let Ok(mut guard) = state.cached_ggml_f32_act.lock() { *guard = None; }
                        }
                        self.exec_fused_rmsnorm_q8_1(
                            node,
                            norm_out_val,
                            &input_descs,
                            &resolved_inputs,
                            *weight_slot,
                        )?;
                        continue;
                    }

                    // Fused path F3/F3b: GGUF `ffn_gate(mmvq) + ffn_up(mmvq) + SiluMul` (+ optional
                    // direct F32 pass-through into immediately following `ffn_down` `mmvq`).
                    if let Some(sw_plan) = opt.fused_ggml_swiglu.get(&op_idx) {
                        self.exec_fused_ggml_swiglu(
                            node,
                            &output_descs,
                            &resolved_outputs,
                            sw_plan,
                        )?;
                        if let Some(state) = self.cuda_state.as_ref() {
                            if let Ok(mut guard) = state.cached_ggml_q8_1.lock() { *guard = None; }
                        }
                        continue;
                    }

                    // Fused path F1: `M == 1` contiguous sibling `Linear` slab (`[W_q; W_k; W_v]` or
                    // `[W_gate; W_up]`) launched as ONE GEMV/MMVQ writing into `fused_out_scratch`.
                    if let Some(sib_plan) = opt.fused_sibling_linear.get(&op_idx) {
                        self.exec_fused_sibling_linear(
                            node,
                            &resolved_inputs,
                            workspace_slice.as_ref(),
                            sib_plan,
                        )?;
                        continue;
                    }

                    // Fused path 5 (Pilot 2): general Modulate/SiluMul prologue fusion (handles
                    // shift: None Modulate, FP8 rowwise, and standalone SiluMul -> quantized Linear).
                    if matches!(node.op, OpKind::Modulate { .. } | OpKind::SiluMul)
                        && let Some(pending) = self.try_fuse_act_prologue(
                            graph,
                            plan,
                            op_idx,
                            end_op,
                            &use_counts,
                            &graph_outputs,
                            node,
                            &input_descs,
                            &resolved_inputs,
                            &resolved_outputs,
                        )
                    {
                        fused_prologues += 1;
                        if let Some(state) = self.cuda_state.as_mut() {
                            state.cached_quant_act = None;
                            if let Ok(mut guard) = state.last_act_quant.lock() {
                                *guard = None;
                            }
                            if let Ok(mut guard) = state.pending_act_prologue.lock() {
                                *guard = Some(pending);
                            }
                        }
                        continue;
                    }
                    if !matches!(node.op, OpKind::Linear { .. })
                        && let Some(state) = self.cuda_state.as_ref()
                    {
                        if let Ok(mut guard) = state.last_act_quant.lock() {
                            *guard = None;
                        }
                        if let Ok(mut guard) = state.pending_act_prologue.lock() {
                            *guard = None;
                        }
                        if !matches!(node.op, OpKind::Reshape { .. } | OpKind::Slice { .. }) {
                            if let Ok(mut guard) = state.cached_ggml_q8_1.lock() {
                                *guard = None;
                            }
                            if let Ok(mut guard) = state.cached_ggml_f32_act.lock() {
                                *guard = None;
                            }
                        }
                    }
                    self.execute_node(
                        node,
                        kernel_id,
                        &input_descs,
                        &resolved_inputs,
                        &output_descs,
                        &resolved_outputs,
                        workspace_slice.as_ref(),
                        *weight_slot,
                    )?;
                    // Maintain intra-schedule quantized activation reuse cache safely across ops.
                    if let Some(state) = self.cuda_state.as_mut()
                        && let Some(arena) = state.arena.as_ref()
                    {
                        let slice_range = |s: &ArenaSlice| -> Option<(u64, u64)> {
                            arena.ptr_at(s.offset as usize).ok().map(|p| (p, s.len))
                        };
                        let is_quant_cacheable = matches!(
                            (&node.op, kernel_id.as_str()),
                            (
                                OpKind::Linear { .. },
                                "gemm_int8_mma" | "gemm_fp8_tma"
                            )
                        );
                        if is_quant_cacheable
                            && let OpKind::Linear { in_features, .. } = &node.op
                            && let Some((x_ptr, x_len)) = slice_range(&resolved_inputs[0].1)
                            && let Some((out_ptr, out_len)) = slice_range(&resolved_outputs[0].1)
                            && let Ok(numel) = input_descs[0].numel()
                            && let Some((_, need)) =
                                act_quant_layout(numel / (*in_features).max(1), *in_features)
                        {
                            let x_val = resolved_inputs[0].0;
                            let rows = numel / (*in_features).max(1);
                            let is_int8 = kernel_id == "gemm_int8_mma";
                            let hit = state.cached_quant_act.is_some_and(|c| {
                                c.is_int8 == is_int8
                                    && (c.x_val == x_val || (c.x_ptr != 0 && c.x_ptr == x_ptr))
                                    && c.m == rows
                                    && c.k == *in_features
                                    && !ranges_overlap(out_ptr, out_len, c.ws_ptr, c.ws_need)
                            });
                            if !hit {
                                let chosen_ws = state
                                    .quant_act_scratch
                                    .as_ref()
                                    .filter(|b| b.bytes() as u64 >= need)
                                    .map(|b| (b.ptr(), b.bytes() as u64))
                                    .or_else(|| {
                                        workspace_slice
                                            .as_ref()
                                            .and_then(|s| slice_range(s))
                                            .filter(|&(_, l)| l >= need)
                                    });
                                state.cached_quant_act = chosen_ws.map(|(ws_ptr, _)| CachedQuantAct {
                                    is_int8,
                                    x_val,
                                    x_ptr,
                                    x_len,
                                    m: rows,
                                    k: *in_features,
                                    ws_ptr,
                                    ws_need: need,
                                });
                            }
                            if let Some(c) = state.cached_quant_act {
                                let clobbered = resolved_outputs.iter().any(|(_, os)| {
                                    slice_range(os).is_none_or(|(op, ol)| {
                                        (c.x_ptr != 0 && ranges_overlap(op, ol, c.x_ptr, c.x_len))
                                            || ranges_overlap(op, ol, c.ws_ptr, c.ws_need)
                                    })
                                });
                                if clobbered {
                                    state.cached_quant_act = None;
                                }
                            }
                        } else if let Some(c) = state.cached_quant_act {
                            let clobbered_out = resolved_outputs.iter().any(|(_, os)| {
                                slice_range(os).is_none_or(|(op, ol)| {
                                    (c.x_ptr != 0 && ranges_overlap(op, ol, c.x_ptr, c.x_len))
                                        || ranges_overlap(op, ol, c.ws_ptr, c.ws_need)
                                })
                            });
                            let clobbered_ws = workspace_slice.as_ref().is_some_and(|ws_s| {
                                slice_range(ws_s).is_none_or(|(wp, wl)| {
                                    (c.x_ptr != 0 && ranges_overlap(wp, wl, c.x_ptr, c.x_len))
                                        || ranges_overlap(wp, wl, c.ws_ptr, c.ws_need)
                                })
                            });
                            if clobbered_out || clobbered_ws {
                                state.cached_quant_act = None;
                            }
                        }
                    }
                }
            }
            Ok(())
        })();
        if fused_prologues > 0 {
            tracing::debug!(
                fused_prologues,
                ops = end_op.saturating_sub(start_op),
                "LiveExecBackend fused CozyInt8Prologue ops into quantized GEMMs"
            );
        }
        if let Some(state) = self.cuda_state.as_mut() {
            state.cached_quant_act = None;
            state.scratch_val_ptrs.clear();
            if let Ok(mut guard) = state.last_act_quant.lock() {
                *guard = None;
            }
            if let Ok(mut guard) = state.pending_act_prologue.lock() {
                *guard = None;
            }
            if let Ok(mut guard) = state.cached_kv_max.lock() {
                *guard = None;
            }
            if let Ok(mut guard) = state.cached_ggml_q8_1.lock() {
                *guard = None;
            }
            if let Ok(mut guard) = state.cached_ggml_f32_act.lock() {
                *guard = None;
            }
        }
        run_res
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn exec_fused_linear_argmax(
        &mut self,
        node: &OpNode,
        kernel_id: &str,
        input_descs: &[&TensorDesc],
        input_slices: &[(ValId, ArenaSlice)],
        workspace_slice: Option<&ArenaSlice>,
        weight_slot: Option<SlotRef>,
        la_plan: &FusedLinearArgmaxPlan,
    ) -> Result<(), ExecError> {
        let OpKind::Linear {
            in_features,
            out_features,
            weight,
            ..
        } = &node.op
        else {
            unreachable!();
        };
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
        let in_desc = input_descs[0];
        let x_val = input_slices[0].0;
        let x_ptr = if let Some(&p) = state.scratch_val_ptrs.get(&x_val) {
            p
        } else if let Some(&p) = state.direct_device_input_ptrs.get(&x_val) {
            p
        } else {
            arena
                .ptr_at(input_slices[0].1.offset as usize)
                .map_err(|e| map_strassen_err(&node.name, 0, e))?
        };
        let w_ptr = resolve_cuda_weight_ptr(state, weight, weight_slot)?;
        let argmax_ws_base = arena
            .ptr_at(la_plan.argmax_ws_slice.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let argmax_out_ptr = arena
            .ptr_at(la_plan.argmax_out_slice.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let vocab = la_plan.vocab;
        let logits_f32 = argmax_ws_base;
        let cast_bytes = ((vocab * 4) as u64).next_multiple_of(256);
        let max_blocks = vocab.div_ceil(2048).clamp(1, 1024);
        let scratch_part = (max_blocks * 4).next_multiple_of(256) as u64;
        let scratch_vals = argmax_ws_base + cast_bytes;
        let scratch_idxs = scratch_vals + scratch_part;

        if matches!(
            kernel_id,
            "cuda_backend::ggml_q8_0_linear" | "cuda_backend::ggml_q4k_linear"
        ) {
            let ws = workspace_slice
                .map(|s| {
                    arena
                        .ptr_at(s.offset as usize)
                        .map(|p| (p, s.len))
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                })
                .transpose()?;
            let mut prequant_q8_1 = None;
            if let Ok(guard) = state.cached_ggml_q8_1.lock()
                && let Some(c) = *guard
                && (c.x_val == x_val || (c.x_ptr != 0 && c.x_ptr == x_ptr))
                && c.m == 1
                && c.k == *in_features
            {
                prequant_q8_1 = Some(c.q8_ptr);
            }
            dispatch_cuda_ggml_linear(
                cuda,
                weight,
                in_desc.dtype,
                [x_ptr, w_ptr, logits_f32],
                None,
                [1, *out_features, *in_features],
                ws,
                prequant_q8_1,
                None,
                None,
                Some(logits_f32),
                stream,
            )
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        } else {
            let cublas_ws = cuda.cublas_workspace();
            match in_desc.dtype {
                DType::Bf16 => cuda
                    .cublas()
                    .linear_bf16_to_f32(
                        x_ptr,
                        w_ptr,
                        logits_f32,
                        1,
                        *out_features,
                        *in_features,
                        cublas_ws,
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?,
                DType::Fp16 => cuda
                    .cublas()
                    .linear_fp16_to_f32(
                        x_ptr,
                        w_ptr,
                        logits_f32,
                        1,
                        *out_features,
                        *in_features,
                        cublas_ws,
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?,
                dt => {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!("fused linear_argmax unsupported dtype {dt}"),
                    });
                }
            }
        }
        cuda.ops()
            .argmax_f32(
                logits_f32,
                vocab as i32,
                argmax_out_ptr,
                Some(scratch_vals),
                Some(scratch_idxs),
                max_blocks as i32,
                stream,
            )
            .map_err(|e| map_strassen_err(&node.name, 0, e))
    }

    #[cfg(feature = "cuda")]
    fn exec_fused_add_rmsnorm_bf16(
        &mut self,
        node: &OpNode,
        input_descs: &[&TensorDesc],
        input_slices: &[(ValId, ArenaSlice)],
        output_slices: &[(ValId, ArenaSlice)],
        ar_plan: &FusedAddRmsNormPlan,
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
        let resolve = |idx: usize| -> Result<CuDevicePtr, ExecError> {
            let (v, s) = &input_slices[idx];
            if let Some(&p) = state.scratch_val_ptrs.get(v) {
                return Ok(p);
            }
            if let Some(&p) = state.direct_device_input_ptrs.get(v) {
                return Ok(p);
            }
            arena
                .ptr_at(s.offset as usize)
                .map_err(|e| map_strassen_err(&node.name, 0, e))
        };
        let res_ptr = resolve(0)?;
        let x_ptr = resolve(1)?;
        let upd_ptr = arena
            .ptr_at(output_slices[0].1.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let norm_out_ptr = arena
            .ptr_at(ar_plan.norm_out_slice.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let w_ptr = match &ar_plan.weight {
            Some(w) => Some(resolve_cuda_weight_ptr(state, w, ar_plan.norm_weight_slot)?),
            None => None,
        };
        let in_desc = input_descs[0];
        let dim = *in_desc.shape.last().unwrap_or(&1);
        let numel = in_desc.numel().map_err(|e| ExecError::Backend {
            context: node.name.clone(),
            detail: e.to_string(),
        })?;
        let rows = (numel / dim.max(1)) as i64;
        cuda.ops()
            .fused_residual_rmsnorm_adaln_bf16(
                Some(upd_ptr),
                norm_out_ptr,
                res_ptr,
                x_ptr,
                None,
                w_ptr,
                None,
                None,
                rows,
                dim as i32,
                1,
                1,
                0,
                false,
                ar_plan.eps,
                stream,
            )
            .map_err(|e| map_strassen_err(&node.name, 0, e))
    }

    #[cfg(feature = "cuda")]
    fn exec_fused_rmsnorm_q8_1(
        &mut self,
        node: &OpNode,
        norm_out_val: ValId,
        input_descs: &[&TensorDesc],
        input_slices: &[(ValId, ArenaSlice)],
        weight_slot: Option<SlotRef>,
    ) -> Result<(), ExecError> {
        let OpKind::RmsNorm { eps, weight } = &node.op else {
            unreachable!();
        };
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
        let q8_buf = state
            .quant_act_scratch
            .as_ref()
            .ok_or_else(|| ExecError::Backend {
                context: node.name.clone(),
                detail: "fused RmsNorm->Q8_1 missing quant_act_scratch".to_owned(),
            })?;
        let stream = cuda.compute_stream();
        let in_desc = input_descs[0];
        let dim = *in_desc.shape.last().unwrap_or(&1);
        let numel = in_desc.numel().map_err(|e| ExecError::Backend {
            context: node.name.clone(),
            detail: e.to_string(),
        })?;
        let rows = numel / dim.max(1);
        let x_val = input_slices[0].0;
        let x_ptr = if let Some(&p) = state.scratch_val_ptrs.get(&x_val) {
            p
        } else if let Some(&p) = state.direct_device_input_ptrs.get(&x_val) {
            p
        } else {
            arena
                .ptr_at(input_slices[0].1.offset as usize)
                .map_err(|e| map_strassen_err(&node.name, 0, e))?
        };
        let x_ty = GgmlType::from_dtype(in_desc.dtype).ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: format!("fused RmsNorm->Q8_1 unsupported dtype {}", in_desc.dtype),
        })?;
        let (w_ptr, w_ty) = match weight {
            Some(w) => {
                let dt = weight_dtype(w)?;
                let gt = GgmlType::from_dtype(dt).ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: format!("fused RmsNorm->Q8_1 unsupported weight dtype {dt}"),
                })?;
                (Some(resolve_cuda_weight_ptr(state, w, weight_slot)?), gt)
            }
            None => (None, GgmlType::F32),
        };
        let nblocks_padded = (GgmlType::padded_k(dim) / GGML_QK8_1) as i32;
        let q8_ptr = q8_buf.ptr();
        cuda.ops()
            .ggml_grouped_rms_norm_q8_1(
                x_ptr,
                x_ty.as_raw(),
                w_ptr,
                w_ty.as_raw(),
                eps.to_f32(),
                false,
                rows as i32,
                1,
                dim as i32,
                nblocks_padded,
                Some(q8_ptr),
                None,
                x_ty.as_raw(),
                stream,
            )
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        if let Ok(mut guard) = state.cached_ggml_q8_1.lock() {
            *guard = Some(CachedGgmlQ81 {
                x_val: norm_out_val,
                x_ptr: 0,
                m: rows,
                k: dim,
                q8_ptr,
            });
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn exec_fused_ggml_swiglu(
        &mut self,
        node: &OpNode,
        output_descs: &[&TensorDesc],
        output_slices: &[(ValId, ArenaSlice)],
        sw_plan: &FusedGgmlSwigluPlan,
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
        let wt = ggml_weight_type(sw_plan.up_weight.encoding)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let up_w_ptr = resolve_cuda_weight_ptr(state, &sw_plan.up_weight, sw_plan.up_weight_slot)?;
        let gate_w_ptr =
            resolve_cuda_weight_ptr(state, &sw_plan.gate_weight, sw_plan.gate_weight_slot)?;
        let x_ptr = if let Some(&p) = state.scratch_val_ptrs.get(&sw_plan.x_val) {
            p
        } else if let Some(&p) = state.direct_device_input_ptrs.get(&sw_plan.x_val) {
            p
        } else {
            arena
                .ptr_at(sw_plan.x_slice.offset as usize)
                .map_err(|e| map_strassen_err(&node.name, 0, e))?
        };
        let m = sw_plan.m;
        let n = sw_plan.n;
        let k = sw_plan.k;
        let padded_k = GgmlType::padded_k(k);
        let prequant = state.cached_ggml_q8_1.lock().ok().and_then(|g| {
            g.filter(|c| {
                (c.x_val == sw_plan.x_val || (c.x_ptr != 0 && c.x_ptr == x_ptr))
                    && c.m == m
                    && c.k == k
            })
            .map(|c| c.q8_ptr)
        });
        let q8_need = (m * GgmlType::q8_1_row_bytes(k)).next_multiple_of(256);
        let vy_ptr = if let Some(p) = prequant {
            p
        } else {
            let dst_q8 = if let Some(qbuf) = state.quant_act_scratch.as_ref()
                && qbuf.bytes() >= q8_need
            {
                qbuf.ptr()
            } else {
                let ws_s = sw_plan.gate_ws_slice.ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "fused GGML SwiGLU missing Q8_1 scratch".to_owned(),
                })?;
                arena
                    .ptr_at(ws_s.offset as usize)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?
            };
            let x_ty =
                GgmlType::from_dtype(sw_plan.x_dtype).ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: format!("fused GGML SwiGLU unsupported x dtype {}", sw_plan.x_dtype),
                })?;
            cuda.ops()
                .ggml_quantize_q8_1(
                    x_ptr,
                    x_ty.as_raw(),
                    dst_q8,
                    k as i64,
                    k as i64,
                    (k * m) as i64,
                    (k * m) as i64,
                    padded_k as i64,
                    m as i64,
                    1,
                    1,
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))?;
            dst_q8
        };

        let out_desc = output_descs[0];
        let out_val = output_slices[0].0;
        let out_ptr = arena
            .ptr_at(output_slices[0].1.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let dst_f32_ptr = if sw_plan.direct_f32_to_next_down {
            state
                .fused_out_scratch
                .as_ref()
                .ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "fused GGML SwiGLU direct F32 missing fused_out_scratch".to_owned(),
                })?
                .ptr()
        } else if out_desc.dtype == DType::F32 {
            out_ptr
        } else {
            let ws_s = sw_plan.gate_ws_slice.ok_or_else(|| ExecError::Backend {
                context: node.name.clone(),
                detail: "fused GGML SwiGLU missing F32 output workspace".to_owned(),
            })?;
            let layout = ggml_linear_ws_layout(
                cuda,
                sw_plan.up_weight.encoding,
                None,
                sw_plan.x_dtype,
                m,
                n,
                k,
            )
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
            arena
                .ptr_at(ws_s.offset as usize)
                .map_err(|e| map_strassen_err(&node.name, 0, e))?
                + layout.dst_f32_off
        };

        let launch = GgmlMmvqLaunch {
            vx: up_w_ptr,
            vy_q8_1: vy_ptr,
            ids: None,
            dst: dst_f32_ptr,
            gate: Some(gate_w_ptr),
            x_bias: None,
            gate_bias: None,
            weight_type: wt.as_raw(),
            glu_op: GgmlGluOp::Swiglu as i32,
            glu_limit: 0.0,
            ncols_x: k as i32,
            nrows_x: n as i32,
            ncols_dst: m as i32,
            stride_row_x: (k / wt.block_size()) as i32,
            stride_col_y: (padded_k / GGML_QK8_1) as i32,
            stride_col_dst: n as i32,
            nchannels_x: 1,
            nchannels_y: 1,
            nchannels_dst: 1,
            stride_channel_x: 0,
            stride_channel_y: 0,
            stride_channel_dst: 0,
            nsamples_x: 1,
            nsamples_dst: 1,
            stride_sample_x: 0,
            stride_sample_y: 0,
            stride_sample_dst: 0,
            ids_stride: 0,
        };
        cuda.ops()
            .ggml_mmvq(&launch, stream)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;

        if sw_plan.direct_f32_to_next_down {
            if let Ok(mut guard) = state.cached_ggml_f32_act.lock() {
                *guard = Some((out_val, dst_f32_ptr, m * n));
            }
            return Ok(());
        }
        let out_elems = (m * n) as i64;
        match out_desc.dtype {
            DType::F32 => Ok(()),
            DType::Bf16 => cuda
                .ops()
                .cast_dtype(dst_f32_ptr, out_ptr, out_elems, 0, 1, stream)
                .map_err(|e| map_strassen_err(&node.name, 0, e)),
            DType::Fp16 => cuda
                .ops()
                .cast_dtype(dst_f32_ptr, out_ptr, out_elems, 0, 2, stream)
                .map_err(|e| map_strassen_err(&node.name, 0, e)),
            dt => Err(ExecError::Backend {
                context: node.name.clone(),
                detail: format!("fused GGML SwiGLU unsupported out dtype {dt}"),
            }),
        }
    }

    #[cfg(feature = "cuda")]
    fn exec_fused_sibling_linear(
        &mut self,
        node: &OpNode,
        input_slices: &[(ValId, ArenaSlice)],
        workspace_slice: Option<&ArenaSlice>,
        sib_plan: &FusedSiblingLinearPlan,
    ) -> Result<(), ExecError> {
        let cuda = self
            .engine
            .cuda_inner()
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let state = self.cuda_state.as_mut().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "CUDA state not initialized".to_owned(),
        })?;
        let arena = state.arena.as_ref().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "CUDA arena not allocated".to_owned(),
        })?;
        let scratch_ptr = state
            .fused_out_scratch
            .as_ref()
            .ok_or_else(|| ExecError::Backend {
                context: node.name.clone(),
                detail: "fused sibling linear missing fused_out_scratch".to_owned(),
            })?
            .ptr();
        let stream = cuda.compute_stream();
        let x_val = input_slices[0].0;
        let x_ptr = if let Some(&p) = state.scratch_val_ptrs.get(&x_val) {
            p
        } else if let Some(&p) = state.direct_device_input_ptrs.get(&x_val) {
            p
        } else {
            arena
                .ptr_at(input_slices[0].1.offset as usize)
                .map_err(|e| map_strassen_err(&node.name, 0, e))?
        };
        if sib_plan.is_ggml {
            let wt = ggml_weight_type(sib_plan.weight_enc)
                .map_err(|e| map_strassen_err(&node.name, 0, e))?;
            let k = sib_plan.in_features;
            let n = sib_plan.total_out;
            let padded_k = GgmlType::padded_k(k);
            let prequant = state.cached_ggml_q8_1.lock().ok().and_then(|g| {
                g.filter(|c| {
                    (c.x_val == x_val || (c.x_ptr != 0 && c.x_ptr == x_ptr))
                        && c.m == 1
                        && c.k == k
                })
                .map(|c| c.q8_ptr)
            });
            let q8_need = GgmlType::q8_1_row_bytes(k).next_multiple_of(256);
            let vy_ptr = if let Some(p) = prequant {
                p
            } else {
                let dst_q8 = if let Some(qbuf) = state.quant_act_scratch.as_ref()
                    && qbuf.bytes() >= q8_need
                {
                    qbuf.ptr()
                } else {
                    let ws_s = workspace_slice.ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: "fused GGML sibling linear missing Q8_1 scratch".to_owned(),
                    })?;
                    arena
                        .ptr_at(ws_s.offset as usize)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?
                };
                let x_ty =
                    GgmlType::from_dtype(sib_plan.dtype).ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "fused GGML sibling linear unsupported dtype {}",
                            sib_plan.dtype
                        ),
                    })?;
                cuda.ops()
                    .ggml_quantize_q8_1(
                        x_ptr,
                        x_ty.as_raw(),
                        dst_q8,
                        k as i64,
                        k as i64,
                        k as i64,
                        k as i64,
                        padded_k as i64,
                        1,
                        1,
                        1,
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                dst_q8
            };
            let dst_f32_ptr = scratch_ptr + sib_plan.act_out_aligned_bytes;
            let launch = GgmlMmvqLaunch {
                vx: sib_plan.base_w_ptr,
                vy_q8_1: vy_ptr,
                ids: None,
                dst: dst_f32_ptr,
                gate: None,
                x_bias: None,
                gate_bias: None,
                weight_type: wt.as_raw(),
                glu_op: 2,
                glu_limit: 0.0,
                ncols_x: k as i32,
                nrows_x: n as i32,
                ncols_dst: 1,
                stride_row_x: (k / wt.block_size()) as i32,
                stride_col_y: (padded_k / GGML_QK8_1) as i32,
                stride_col_dst: n as i32,
                nchannels_x: 1,
                nchannels_y: 1,
                nchannels_dst: 1,
                stride_channel_x: 0,
                stride_channel_y: 0,
                stride_channel_dst: 0,
                nsamples_x: 1,
                nsamples_dst: 1,
                stride_sample_x: 0,
                stride_sample_y: 0,
                stride_sample_dst: 0,
                ids_stride: 0,
            };
            cuda.ops()
                .ggml_mmvq(&launch, stream)
                .map_err(|e| map_strassen_err(&node.name, 0, e))?;
            let dst_code = dtype_to_cast_code(sib_plan.dtype)?;
            cuda.ops()
                .cast_dtype(dst_f32_ptr, scratch_ptr, n as i64, 0, dst_code, stream)
                .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        } else {
            dispatch_cuda_linear(
                cuda,
                sib_plan.dtype,
                x_ptr,
                sib_plan.base_w_ptr,
                None,
                scratch_ptr,
                1,
                sib_plan.total_out,
                sib_plan.in_features,
                stream,
            )
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        }

        for (out_val, aliases, byte_off) in &sib_plan.outputs {
            let ptr = scratch_ptr.saturating_add(*byte_off);
            state.scratch_val_ptrs.insert(*out_val, ptr);
            for &av in aliases {
                state.scratch_val_ptrs.insert(av, ptr);
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn exec_fused_modulate_int8_quant(
        &mut self,
        node: &OpNode,
        target_val: ValId,
        input_descs: &[&TensorDesc],
        input_slices: &[(ValId, ArenaSlice)],
        shift_segs: Option<&[(ArenaSlice, usize)]>,
        scale_segs: Option<&[(ArenaSlice, usize)]>,
    ) -> Result<(), ExecError> {
        let OpKind::Modulate { eps, norm_kind, .. } = &node.op else {
            unreachable!();
        };
        let cuda = self
            .engine
            .cuda_inner()
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let stream = cuda.compute_stream();
        let state = self.cuda_state.as_mut().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing CUDA state".to_owned(),
        })?;
        let arena = state.arena.as_ref().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing CUDA arena".to_owned(),
        })?;
        let scratch = state.quant_act_scratch.as_ref().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing quant_act_scratch".to_owned(),
        })?;
        let in_desc = input_descs[0];
        let dim = *in_desc.shape.last().unwrap_or(&1);
        let rows = in_desc.numel().map_err(|e| ExecError::Backend {
            context: node.name.clone(),
            detail: e.to_string(),
        })? / dim.max(1);
        let scale_rows = input_descs[2].numel().map_err(|e| ExecError::Backend {
            context: node.name.clone(),
            detail: e.to_string(),
        })? / dim.max(1);
        let rows_per_entry = if scale_rows <= 1 {
            rows.max(1) as i32
        } else {
            (rows / scale_rows).max(1) as i32
        };
        let stride = if scale_rows > 1 { dim as i64 } else { 0 };
        let x_ptr = arena
            .ptr_at(input_slices[0].1.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let shift_ptr = arena
            .ptr_at(input_slices[1].1.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let scale_ptr = arena
            .ptr_at(input_slices[2].1.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let (scales_at, need) = act_quant_layout(rows, dim).ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "fused_modulate_int8_quant size overflow".to_owned(),
        })?;
        let q_ptr = scratch.ptr();
        let s_ptr = q_ptr + scales_at;
        let norm_code = match norm_kind {
            NormKind::LayerNorm => CozyInt8Prologue::NORM_LAYER,
            NormKind::RmsNorm => CozyInt8Prologue::NORM_RMS,
        };
        if let (Some(shs), Some(scs)) = (shift_segs, scale_segs)
            && shs.len() == scs.len()
            && shs.iter().zip(scs.iter()).all(|(a, b)| a.1 == b.1)
            && shs.iter().map(|s| s.1).sum::<usize>() == rows
        {
            let mut row_off = 0usize;
            for (&(sh_sl, seg_rows), &(sc_sl, _)) in shs.iter().zip(scs.iter()) {
                if seg_rows == 0 {
                    continue;
                }
                let sh_p = arena
                    .ptr_at(sh_sl.offset as usize)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                let sc_p = arena
                    .ptr_at(sc_sl.offset as usize)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                let prologue = CozyInt8Prologue {
                    scale: sc_p as *const std::ffi::c_void,
                    shift: sh_p as *const std::ffi::c_void,
                    scale_stride: 0,
                    shift_stride: 0,
                    rows_per_entry: seg_rows as i32,
                    norm: norm_code,
                    eps: eps.to_f32(),
                    activation: CozyInt8Prologue::ACT_NONE,
                    up: std::ptr::null(),
                };
                cuda.ops()
                    .rotate_quantize_prologue(
                        x_ptr + (row_off * dim * 2) as u64,
                        false,
                        q_ptr + (row_off * dim) as u64,
                        s_ptr + (row_off * 4) as u64,
                        seg_rows as i32,
                        dim as i32,
                        &prologue,
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                row_off += seg_rows;
            }
        } else {
            let prologue = CozyInt8Prologue {
                scale: scale_ptr as *const std::ffi::c_void,
                shift: shift_ptr as *const std::ffi::c_void,
                scale_stride: stride,
                shift_stride: stride,
                rows_per_entry,
                norm: norm_code,
                eps: eps.to_f32(),
                activation: CozyInt8Prologue::ACT_NONE,
                up: std::ptr::null(),
            };
            cuda.ops()
                .rotate_quantize_prologue(
                    x_ptr,
                    false,
                    q_ptr,
                    s_ptr,
                    rows as i32,
                    dim as i32,
                    &prologue,
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        }
        state.cached_quant_act = Some(CachedQuantAct {
            is_int8: true,
            x_val: target_val,
            x_ptr: 0,
            x_len: 0,
            m: rows,
            k: dim,
            ws_ptr: q_ptr,
            ws_need: need,
        });
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn exec_segmented_gate_residual(
        &mut self,
        node: &OpNode,
        input_descs: &[&TensorDesc],
        input_slices: &[(ValId, ArenaSlice)],
        output_slices: &[(ValId, ArenaSlice)],
        gate_segs: &[(ArenaSlice, usize)],
    ) -> Result<(), ExecError> {
        let cuda = self
            .engine
            .cuda_inner()
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let stream = cuda.compute_stream();
        let state = self.cuda_state.as_ref().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing CUDA state".to_owned(),
        })?;
        let arena = state.arena.as_ref().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing CUDA arena".to_owned(),
        })?;
        let x_desc = input_descs[0];
        let dim = *x_desc.shape.last().unwrap_or(&1);
        let x_ptr = arena
            .ptr_at(input_slices[0].1.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let y_ptr = arena
            .ptr_at(input_slices[1].1.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let out_ptr = arena
            .ptr_at(output_slices[0].1.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let mut row_off = 0usize;
        for &(g_sl, seg_rows) in gate_segs {
            if seg_rows == 0 {
                continue;
            }
            let byte_off = (row_off * dim * 2) as u64;
            let g_ptr = arena
                .ptr_at(g_sl.offset as usize)
                .map_err(|e| map_strassen_err(&node.name, 0, e))?;
            cuda.ops()
                .fused_gate_residual_bf16(
                    out_ptr + byte_off,
                    x_ptr + byte_off,
                    y_ptr + byte_off,
                    Some(g_ptr),
                    seg_rows as i64,
                    dim as i32,
                    seg_rows as i64,
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))?;
            row_off += seg_rows;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn exec_fused_group_norm_silu(
        &mut self,
        node: &OpNode,
        input_descs: &[&TensorDesc],
        input_slices: &[(ValId, ArenaSlice)],
        out_slice: ArenaSlice,
        weight_slot: Option<SlotRef>,
    ) -> Result<(), ExecError> {
        let OpKind::GroupNorm { groups, eps, weight, bias } = &node.op else {
            unreachable!();
        };
        let cuda = self
            .engine
            .cuda_inner()
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let stream = cuda.compute_stream();
        let state = self.cuda_state.as_ref().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing CUDA state".to_owned(),
        })?;
        let arena = state.arena.as_ref().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing CUDA arena".to_owned(),
        })?;
        let in_desc = input_descs[0];
        let batch = in_desc.shape[0];
        let channels = in_desc.shape[1];
        let hw: usize = in_desc.shape[2..].iter().product::<usize>().max(1);
        let x_ptr = arena
            .ptr_at(input_slices[0].1.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let out_ptr = arena
            .ptr_at(out_slice.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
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
        match in_desc.dtype {
            DType::Bf16 => cv.group_norm_bf16(
                x_ptr, w_ptr, b_ptr, out_ptr, batch, channels, hw, *groups, eps.to_f32(), true, stream,
            ),
            DType::Fp16 => cv.group_norm_f16(
                x_ptr, w_ptr, b_ptr, out_ptr, batch, channels, hw, *groups, eps.to_f32(), true, stream,
            ),
            dt => Err(Error::Unsupported(format!("CUDA GroupNorm+Silu on {dt}"))),
        }
        .map_err(|e| map_strassen_err(&node.name, 0, e))
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn exec_split_int8_linear_in(
        &mut self,
        node: &OpNode,
        ff: usize,
        input_descs: &[&TensorDesc],
        input_slices: &[(ValId, ArenaSlice)],
        output_slices: &[(ValId, ArenaSlice)],
        workspace_slice: Option<&ArenaSlice>,
        weight_slot: Option<SlotRef>,
    ) -> Result<(), ExecError> {
        let OpKind::Linear { in_features, out_features, weight, .. } = &node.op else {
            unreachable!();
        };
        let cuda = self
            .engine
            .cuda_inner()
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let stream = cuda.compute_stream();
        let state = self.cuda_state.as_ref().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing CUDA state".to_owned(),
        })?;
        let arena = state.arena.as_ref().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing CUDA arena".to_owned(),
        })?;
        let rows = input_descs[0].numel().map_err(|e| ExecError::Backend {
            context: node.name.clone(),
            detail: e.to_string(),
        })? / (*in_features).max(1);
        let x_val = input_slices[0].0;
        let x_ptr = arena
            .ptr_at(input_slices[0].1.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let out_ptr = arena
            .ptr_at(output_slices[0].1.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let out_len = output_slices[0].1.len;
        let w_base = resolve_cuda_weight_ptr(state, weight, weight_slot)?;
        let layout = weight
            .encoding
            .quant_layout(&[*out_features, *in_features])
            .ok_or_else(|| ExecError::Backend {
                context: node.name.clone(),
                detail: "missing int8 quant_layout".to_owned(),
            })?;
        let w_ptr = w_base + layout.offset("weight").ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing weight part".to_owned(),
        })?;
        let ws_ptr = w_base + layout.offset("scale").ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing scale part".to_owned(),
        })?;
        let (scales_at, need) = act_quant_layout(rows, *in_features).ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "split_linear_in act_quant_layout overflow".to_owned(),
        })?;
        let cached = state.cached_quant_act.filter(|c| {
            c.is_int8
                && (c.x_val == x_val || (c.x_ptr != 0 && c.x_ptr == x_ptr))
                && c.m == rows
                && c.k == *in_features
                && !ranges_overlap(out_ptr, out_len, c.ws_ptr, c.ws_need)
        });
        let (q_ptr, s_ptr, skip_quant) = match cached {
            Some(c) => (c.ws_ptr, c.ws_ptr + scales_at, true),
            None => {
                let base = state
                    .quant_act_scratch
                    .as_ref()
                    .filter(|b| b.bytes() as u64 >= need)
                    .map(DeviceBuf::ptr)
                    .or_else(|| {
                        workspace_slice
                            .and_then(|s| (s.len >= need).then(|| arena.ptr_at(s.offset as usize).ok()).flatten())
                    })
                    .ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: "split_linear_in missing quant workspace".to_owned(),
                    })?;
                (base, base + scales_at, false)
            }
        };
        let ops = cuda.ops();
        let sms = self.engine.sm_count();
        let gemm_ws = cuda.cublas_workspace();
        if !skip_quant {
            ops.int8_rotate_quantize(x_ptr, q_ptr, s_ptr, rows as i32, *in_features as i32, None, stream)
                .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        }
        let half_out_bytes = (rows * ff * 2) as u64;
        // Half 0 (gate): rows 0..ff of W -> [rows, ff] contiguous at out_ptr.
        ops.int8_mma_sync_gemm_with_bias(
            q_ptr, w_ptr, s_ptr, ws_ptr, None, out_ptr, ff as i64, false,
            rows as i32, ff as i32, *in_features as i32, sms, -1, gemm_ws, stream,
        ).map_err(|e| map_strassen_err(&node.name, 0, e))?;
        // Half 1 (up): rows ff..2*ff of W -> [rows, ff] contiguous at out_ptr + half_out_bytes.
        ops.int8_mma_sync_gemm_with_bias(
            q_ptr,
            w_ptr + (ff * *in_features) as u64,
            s_ptr,
            ws_ptr + (ff * 4) as u64,
            None,
            out_ptr + half_out_bytes,
            ff as i64,
            false,
            rows as i32,
            ff as i32,
            *in_features as i32,
            sms,
            -1,
            gemm_ws,
            stream,
        ).map_err(|e| map_strassen_err(&node.name, 0, e))
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn exec_swiglu_int8_linear_out(
        &mut self,
        node: &OpNode,
        h_slice: ArenaSlice,
        rows: usize,
        ff: usize,
        output_slices: &[(ValId, ArenaSlice)],
        workspace_slice: Option<&ArenaSlice>,
        weight_slot: Option<SlotRef>,
    ) -> Result<(), ExecError> {
        let OpKind::Linear { out_features, weight, bias, .. } = &node.op else {
            unreachable!();
        };
        let cuda = self
            .engine
            .cuda_inner()
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let stream = cuda.compute_stream();
        let state = self.cuda_state.as_ref().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing CUDA state".to_owned(),
        })?;
        let arena = state.arena.as_ref().ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing CUDA arena".to_owned(),
        })?;
        let h_ptr = arena
            .ptr_at(h_slice.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let up_ptr = h_ptr + (rows * ff * 2) as u64;
        let out_ptr = arena
            .ptr_at(output_slices[0].1.offset as usize)
            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
        let w_base = resolve_cuda_weight_ptr(state, weight, weight_slot)?;
        let b_ptr = match bias {
            Some(b) => Some(resolve_cuda_weight_ptr(state, b, weight_slot)?),
            None => None,
        };
        let layout = weight
            .encoding
            .quant_layout(&[*out_features, ff])
            .ok_or_else(|| ExecError::Backend {
                context: node.name.clone(),
                detail: "missing int8 quant_layout".to_owned(),
            })?;
        let w_ptr = w_base + layout.offset("weight").ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing weight part".to_owned(),
        })?;
        let ws_ptr = w_base + layout.offset("scale").ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "missing scale part".to_owned(),
        })?;
        let (scales_at, need) = act_quant_layout(rows, ff).ok_or_else(|| ExecError::Backend {
            context: node.name.clone(),
            detail: "swiglu_linear_out act_quant_layout overflow".to_owned(),
        })?;
        let q_base = state
            .quant_act_scratch
            .as_ref()
            .filter(|b| b.bytes() as u64 >= need)
            .map(DeviceBuf::ptr)
            .or_else(|| {
                workspace_slice
                    .and_then(|s| (s.len >= need).then(|| arena.ptr_at(s.offset as usize).ok()).flatten())
            })
            .ok_or_else(|| ExecError::Backend {
                context: node.name.clone(),
                detail: "swiglu_linear_out missing quant workspace".to_owned(),
            })?;
        let prologue = CozyInt8Prologue {
            activation: CozyInt8Prologue::ACT_SWIGLU,
            up: up_ptr as *const std::ffi::c_void,
            ..CozyInt8Prologue::default()
        };
        let ops = cuda.ops();
        ops.rotate_quantize_prologue(
            h_ptr, false, q_base, q_base + scales_at, rows as i32, ff as i32, &prologue, stream,
        ).map_err(|e| map_strassen_err(&node.name, 0, e))?;
        ops.int8_mma_sync_gemm_with_bias(
            q_base, w_ptr, q_base + scales_at, ws_ptr, b_ptr, out_ptr, *out_features as i64, false,
            rows as i32, *out_features as i32, ff as i32, self.engine.sm_count(), -1,
            cuda.cublas_workspace(), stream,
        ).map_err(|e| map_strassen_err(&node.name, 0, e))
    }
}

#[cfg(feature = "cuda")]
struct FusedLinearArgmaxPlan {
    argmax_out_slice: ArenaSlice,
    argmax_ws_slice: ArenaSlice,
    vocab: usize,
}

#[cfg(feature = "cuda")]
struct FusedAddRmsNormPlan {
    norm_out_slice: ArenaSlice,
    weight: Option<WeightRef>,
    norm_weight_slot: Option<SlotRef>,
    eps: f32,
}

#[cfg(feature = "cuda")]
struct FusedGgmlSwigluPlan {
    x_val: ValId,
    x_slice: ArenaSlice,
    x_dtype: DType,
    gate_weight: WeightRef,
    up_weight: WeightRef,
    gate_weight_slot: Option<SlotRef>,
    up_weight_slot: Option<SlotRef>,
    gate_ws_slice: Option<ArenaSlice>,
    m: usize,
    n: usize,
    k: usize,
    direct_f32_to_next_down: bool,
}

#[cfg(feature = "cuda")]
struct FusedSiblingLinearPlan {
    base_w_ptr: CuDevicePtr,
    in_features: usize,
    total_out: usize,
    dtype: DType,
    weight_enc: WeightEncoding,
    is_ggml: bool,
    act_out_aligned_bytes: u64,
    outputs: Vec<(ValId, Vec<ValId>, u64)>,
}

#[cfg(feature = "cuda")]
#[derive(Default)]
struct ScheduleOptPlan {
    skip_ops: BTreeSet<usize>,
    alias_slice: BTreeMap<ValId, ArenaSlice>,
    fused_mod_quant: BTreeMap<usize, ValId>,
    fused_gn_silu: BTreeMap<usize, ArenaSlice>,
    split_linear_in: BTreeMap<usize, usize>,
    swiglu_linear_out: BTreeMap<usize, (ArenaSlice, usize, usize)>,
    segmented_broadcast: BTreeMap<ValId, Vec<(ArenaSlice, usize)>>,
    fused_linear_argmax: BTreeMap<usize, FusedLinearArgmaxPlan>,
    fused_add_rmsnorm_bf16: BTreeMap<usize, FusedAddRmsNormPlan>,
    fused_ggml_swiglu: BTreeMap<usize, FusedGgmlSwigluPlan>,
    fused_sibling_linear: BTreeMap<usize, FusedSiblingLinearPlan>,
    fused_rmsnorm_q8_1: BTreeMap<usize, ValId>,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn analyze_cuda_schedule_range(
    graph: &OpGraph,
    plan: &CompiledPlan,
    start_op: usize,
    end_op: usize,
    quant_scratch_bytes: u64,
    fused_out_scratch_bytes: u64,
    has_prologue_quant: bool,
    has_ggml: bool,
    has_fused_add_rmsnorm_bf16: bool,
    direct_inputs: &BTreeSet<ValId>,
    pinned_ptr: &dyn Fn(&WeightKey) -> Option<CuDevicePtr>,
) -> ScheduleOptPlan {
    let mut opt = ScheduleOptPlan::default();
    let graph_outputs: BTreeSet<ValId> = graph.outputs.iter().copied().collect();

    let mut producer: BTreeMap<ValId, usize> = BTreeMap::new();
    let mut consumers: BTreeMap<ValId, Vec<usize>> = BTreeMap::new();
    let mut last_use: BTreeMap<ValId, usize> = BTreeMap::new();

    // Scan the FULL schedule so cross-segment consumers (streaming graphlets under tight VRAM
    // caps) are always accounted for and values live across segment boundaries are never skipped.
    for (idx, op) in plan.schedule.iter().enumerate() {
        if let ScheduleOp::ComputeNode { node_id, .. } = op
            && let Some(node) = graph.node(*node_id)
        {
            for &v in &node.inputs {
                consumers.entry(v).or_default().push(idx);
                last_use.entry(v).and_modify(|e| *e = (*e).max(idx)).or_insert(idx);
            }
            for &v in &node.outputs {
                producer.insert(v, idx);
                if graph_outputs.contains(&v) {
                    last_use.insert(v, plan.schedule.len());
                }
            }
        }
    }
    let in_range = |op_i: usize| op_i >= start_op && op_i < end_op;

    let get_compute = |idx: usize| -> Option<(&OpNode, &str, &[(ValId, ArenaSlice)], &[(ValId, ArenaSlice)], Option<&ArenaSlice>)> {
        let ScheduleOp::ComputeNode {
            node_id,
            kernel_id,
            input_slices,
            output_slices,
            workspace_slice,
            ..
        } = plan.schedule.get(idx)?
        else {
            return None;
        };
        let node = graph.node(*node_id)?;
        Some((node, kernel_id.as_str(), input_slices.as_slice(), output_slices.as_slice(), workspace_slice.as_ref()))
    };

    let slice_overlaps_op_writes = |slice: ArenaSlice, op_idx: usize, skip: &BTreeSet<usize>, gn_silu: &BTreeMap<usize, ArenaSlice>, mod_quant: &BTreeMap<usize, ValId>| -> bool {
        if skip.contains(&op_idx) || mod_quant.contains_key(&op_idx) {
            return false;
        }
        let Some((_, _, _, outs, ws)) = get_compute(op_idx) else {
            return false;
        };
        if let Some(&gn_out) = gn_silu.get(&op_idx) {
            return ranges_overlap(slice.offset, slice.len, gn_out.offset, gn_out.len);
        }
        if outs.iter().any(|(_, os)| ranges_overlap(slice.offset, slice.len, os.offset, os.len)) {
            return true;
        }
        ws.is_some_and(|w| ranges_overlap(slice.offset, slice.len, w.offset, w.len))
    };

    // Pass A: Fused `linear_in(Int8) -> Slice(0..ff) + Slice(ff..2*ff) -> SiluMul -> linear_out(Int8)`.
    if has_prologue_quant {
        for idx in start_op..end_op {
            let Some((node_out, k_out, _, outs_out, ws_out)) = get_compute(idx) else { continue };
            if k_out != "gemm_int8_mma" { continue; }
            let OpKind::Linear { in_features: ff, .. } = &node_out.op else { continue };
            let ff = *ff;
            if ff == 0 || !ff.is_multiple_of(256) || ff > 32_768 { continue; }
            let act_val = node_out.inputs[0];
            if graph_outputs.contains(&act_val) || consumers.get(&act_val).map_or(0, Vec::len) != 1 { continue; }
            let Some(&op_silu) = producer.get(&act_val) else { continue };
            if !in_range(op_silu) { continue; }
            let Some((node_silu, _, _, _, _)) = get_compute(op_silu) else { continue };
            if !matches!(node_silu.op, OpKind::SiluMul) || node_silu.inputs.len() != 2 { continue; }
            let (gate_val, up_val) = (node_silu.inputs[0], node_silu.inputs[1]);
            if graph_outputs.contains(&gate_val) || graph_outputs.contains(&up_val)
                || consumers.get(&gate_val).map_or(0, Vec::len) != 1
                || consumers.get(&up_val).map_or(0, Vec::len) != 1
            { continue; }
            let (Some(&op_s0), Some(&op_s1)) = (producer.get(&gate_val), producer.get(&up_val)) else { continue };
            if !in_range(op_s0) || !in_range(op_s1) { continue; }
            let (Some((n0, _, _, _, _)), Some((n1, _, _, _, _))) = (get_compute(op_s0), get_compute(op_s1)) else { continue };
            let (OpKind::Slice { axis: 1, start: 0, len: l0 }, OpKind::Slice { axis: 1, start: s1, len: l1 }) = (&n0.op, &n1.op) else { continue };
            if *l0 != ff || *s1 != ff || *l1 != ff || n0.inputs[0] != n1.inputs[0] { continue; }
            let h_val = n0.inputs[0];
            if graph_outputs.contains(&h_val) || consumers.get(&h_val).map_or(0, Vec::len) != 2 { continue; }
            let Some(h_desc) = graph.value_desc(h_val) else { continue };
            if h_desc.dtype != DType::Bf16 || h_desc.shape.len() != 2 || h_desc.shape[1] != 2 * ff { continue; }
            let rows = h_desc.shape[0];
            let Some((_, need)) = act_quant_layout(rows, ff) else { continue };
            let Some(&op_lin_in) = producer.get(&h_val) else { continue };
            if !in_range(op_lin_in) { continue; }
            let Some((node_in, k_in, _, outs_in, _)) = get_compute(op_lin_in) else { continue };
            if k_in != "gemm_int8_mma" { continue; }
            let OpKind::Linear { out_features: out_in, weight: w_in, bias: None, .. } = &node_in.op else { continue };
            if *out_in != 2 * ff || w_in.encoding != WeightEncoding::Int8 { continue; }
            let h_slice = outs_in[0].1;
            // Ensure `op_lin_out`'s output (and arena workspace if quant_act_scratch is unavailable,
            // e.g. under tight streaming VRAM caps) never overlaps `h_slice` while reading `[gate|up]`.
            let use_scratch = quant_scratch_bytes >= need;
            let has_safe_ws = use_scratch
                || ws_out.is_some_and(|w| {
                    w.len >= need && !ranges_overlap(h_slice.offset, h_slice.len, w.offset, w.len)
                });
            let out_overlaps_h = outs_out
                .iter()
                .any(|(_, os)| ranges_overlap(h_slice.offset, h_slice.len, os.offset, os.len));
            if !has_safe_ws || out_overlaps_h { continue; }
            let mut safe = true;
            for mid in (op_lin_in + 1)..idx {
                if mid == op_s0 || mid == op_s1 || mid == op_silu { continue; }
                if slice_overlaps_op_writes(h_slice, mid, &opt.skip_ops, &opt.fused_gn_silu, &opt.fused_mod_quant) {
                    safe = false;
                    break;
                }
            }
            if !safe { continue; }
            opt.split_linear_in.insert(op_lin_in, ff);
            opt.skip_ops.insert(op_s0);
            opt.skip_ops.insert(op_s1);
            opt.skip_ops.insert(op_silu);
            opt.swiglu_linear_out.insert(idx, (h_slice, rows, ff));
        }
    }

    // Pass B: Fused `Modulate(LayerNorm|RmsNorm, no weight/bias) -> [Reshape] -> gemm_int8_mma+`.
    if has_prologue_quant && quant_scratch_bytes > 0 {
        for idx in start_op..end_op {
            if opt.skip_ops.contains(&idx) { continue; }
            let Some((node_mod, _, _, _, _)) = get_compute(idx) else { continue };
            let OpKind::Modulate { norm_kind: NormKind::LayerNorm | NormKind::RmsNorm, zero_centered: false, weight: None, bias: None, .. } = &node_mod.op else { continue };
            if node_mod.inputs.len() != 3 { continue; }
            let (Some(x_d), Some(sh_d), Some(sc_d)) = (
                graph.value_desc(node_mod.inputs[0]),
                graph.value_desc(node_mod.inputs[1]),
                graph.value_desc(node_mod.inputs[2]),
            ) else { continue };
            if x_d.dtype != DType::Bf16 || sh_d.dtype != DType::Bf16 || sc_d.dtype != DType::Bf16 { continue; }
            let Some(&dim) = x_d.shape.last() else { continue };
            if dim == 0 || !dim.is_multiple_of(256) || dim > 32_768 { continue; }
            let (Ok(x_n), Ok(sh_n), Ok(sc_n)) = (x_d.numel(), sh_d.numel(), sc_d.numel()) else { continue };
            let (rows, sh_rows, sc_rows) = (x_n / dim, sh_n / dim, sc_n / dim);
            if sh_rows != sc_rows || sc_rows == 0 || !rows.is_multiple_of(sc_rows) { continue; }
            let Some((_, need)) = act_quant_layout(rows, dim) else { continue };
            if quant_scratch_bytes < need { continue; }
            let mod_out = node_mod.outputs[0];
            if graph_outputs.contains(&mod_out) { continue; }
            let (effective_val, skip_r) = match consumers.get(&mod_out).map(Vec::as_slice) {
                Some(&[op_r]) if in_range(op_r) => {
                    if let Some((nr, _, _, _, _)) = get_compute(op_r)
                        && matches!(nr.op, OpKind::Reshape { .. })
                        && !graph_outputs.contains(&nr.outputs[0])
                    {
                        (nr.outputs[0], Some(op_r))
                    } else {
                        (mod_out, None)
                    }
                }
                _ => (mod_out, None),
            };
            let Some(eff_cons) = consumers.get(&effective_val) else { continue };
            if eff_cons.is_empty() || !eff_cons.iter().all(|&c| in_range(c)) { continue; }
            let all_int8_lin = eff_cons.iter().all(|&c| {
                get_compute(c).is_some_and(|(cn, ck, _, _, _)| {
                    ck == "gemm_int8_mma"
                        && cn.inputs.first() == Some(&effective_val)
                        && matches!(cn.op, OpKind::Linear { in_features, .. } if in_features == dim)
                        && graph.value_desc(effective_val).and_then(|d| d.numel().ok()).is_some_and(|n| n / dim == rows)
                })
            });
            if !all_int8_lin { continue; }
            let max_c = *eff_cons.iter().max().unwrap_or(&idx);
            let mut scratch_clean = true;
            for mid in (idx + 1)..=max_c {
                if Some(mid) == skip_r || eff_cons.contains(&mid) || opt.skip_ops.contains(&mid) {
                    continue;
                }
                if opt.fused_mod_quant.contains_key(&mid) || opt.swiglu_linear_out.contains_key(&mid) {
                    scratch_clean = false;
                    break;
                }
                if let Some((_, ck, _, _, _)) = get_compute(mid)
                    && matches!(ck, "gemm_int8_mma" | "gemm_fp8_tma")
                {
                    scratch_clean = false;
                    break;
                }
            }
            if !scratch_clean { continue; }
            opt.fused_mod_quant.insert(idx, effective_val);
            if let Some(r) = skip_r {
                opt.skip_ops.insert(r);
            }
        }
    }

    // Pass C: Fused `GroupNorm -> Silu` (`apply_silu = true`).
    for idx in start_op..end_op {
        if opt.skip_ops.contains(&idx) { continue; }
        let Some((node_gn, _, _, _, _)) = get_compute(idx) else { continue };
        if !matches!(node_gn.op, OpKind::GroupNorm { .. }) { continue; }
        let Some(in_d) = graph.value_desc(node_gn.inputs[0]) else { continue };
        if !matches!(in_d.dtype, DType::Bf16 | DType::Fp16) { continue; }
        let gn_out = node_gn.outputs[0];
        if graph_outputs.contains(&gn_out) { continue; }
        let Some(&[op_silu]) = consumers.get(&gn_out).map(Vec::as_slice) else { continue };
        if !in_range(op_silu) || opt.skip_ops.contains(&op_silu) { continue; }
        let Some((node_silu, _, _, outs_silu, _)) = get_compute(op_silu) else { continue };
        if !matches!(node_silu.op, OpKind::Elementwise(ElementwiseOp::Silu))
            || node_silu.inputs.first() != Some(&gn_out)
        { continue; }
        let silu_out_slice = outs_silu[0].1;
        let mut safe = true;
        for mid in (idx + 1)..op_silu {
            if slice_overlaps_op_writes(silu_out_slice, mid, &opt.skip_ops, &opt.fused_gn_silu, &opt.fused_mod_quant) {
                safe = false;
                break;
            }
            if let Some((_, _, ins_m, _, _)) = get_compute(mid)
                && !opt.skip_ops.contains(&mid)
                && ins_m.iter().any(|(_, s)| ranges_overlap(silu_out_slice.offset, silu_out_slice.len, s.offset, s.len))
            {
                safe = false;
                break;
            }
        }
        if !safe { continue; }
        opt.fused_gn_silu.insert(idx, silu_out_slice);
        opt.skip_ops.insert(op_silu);
    }

    // Pass D: Zero-copy `Reshape` / contiguous `outer == 1` `Slice` + In-place `QkNormRope`.
    // Track every ValId aliased to a byte range so in-place QkNormRope checks live readers soundly.
    let mut active_slice_of: BTreeMap<ValId, ArenaSlice> = BTreeMap::new();
    let mut reshape_alias_origin: BTreeMap<ValId, ValId> = BTreeMap::new();
    let mut reshape_alias_children: BTreeMap<ValId, Vec<ValId>> = BTreeMap::new();
    for op in &plan.schedule {
        if let ScheduleOp::ComputeNode { input_slices, output_slices, .. } = op {
            for &(v, s) in input_slices { active_slice_of.entry(v).or_insert(s); }
            for &(v, s) in output_slices { active_slice_of.entry(v).or_insert(s); }
        }
    }
    for idx in start_op..end_op {
        if opt.skip_ops.contains(&idx)
            || opt.fused_mod_quant.contains_key(&idx)
            || opt.fused_gn_silu.contains_key(&idx)
            || opt.split_linear_in.contains_key(&idx)
            || opt.swiglu_linear_out.contains_key(&idx)
        {
            continue;
        }
        let Some((node, _, ins, outs, _)) = get_compute(idx) else { continue };
        match &node.op {
            OpKind::Reshape { .. } => {
                let (in_val, out_val) = (ins[0].0, outs[0].0);
                if graph_outputs.contains(&out_val) || direct_inputs.contains(&in_val) { continue; }
                let src = opt.alias_slice.get(&in_val).copied().unwrap_or(ins[0].1);
                let lu = last_use.get(&out_val).copied().unwrap_or(idx);
                if lu >= end_op { continue; }
                let clobbered = ((idx + 1)..=lu).any(|mid| {
                    slice_overlaps_op_writes(src, mid, &opt.skip_ops, &opt.fused_gn_silu, &opt.fused_mod_quant)
                });
                if !clobbered {
                    opt.alias_slice.insert(out_val, src);
                    active_slice_of.insert(out_val, src);
                    let origin = reshape_alias_origin.get(&in_val).copied().unwrap_or(in_val);
                    reshape_alias_origin.insert(out_val, origin);
                    reshape_alias_children.entry(origin).or_default().push(out_val);
                    opt.skip_ops.insert(idx);
                }
            }
            OpKind::Slice { axis, start, len } => {
                let (in_val, out_val) = (ins[0].0, outs[0].0);
                if graph_outputs.contains(&out_val) || direct_inputs.contains(&in_val) { continue; }
                let Some(in_d) = graph.value_desc(in_val) else { continue };
                let outer: usize = in_d.shape[..*axis].iter().product();
                if outer != 1 { continue; }
                let inner: usize = in_d.shape[*axis + 1..].iter().product();
                let eb = in_d.dtype.byte_size();
                let x_off = (*start * inner * eb) as u64;
                let width = (*len * inner * eb) as u64;
                if !x_off.is_multiple_of(256) { continue; }
                let base = opt.alias_slice.get(&in_val).copied().unwrap_or(ins[0].1);
                let src = ArenaSlice {
                    offset: base.offset + x_off,
                    len: width,
                    align: base.align,
                    first_def: outs[0].1.first_def,
                    last_use: outs[0].1.last_use,
                };
                let lu = last_use.get(&out_val).copied().unwrap_or(idx);
                if lu >= end_op { continue; }
                let clobbered = ((idx + 1)..=lu).any(|mid| {
                    slice_overlaps_op_writes(src, mid, &opt.skip_ops, &opt.fused_gn_silu, &opt.fused_mod_quant)
                });
                if !clobbered {
                    opt.alias_slice.insert(out_val, src);
                    active_slice_of.insert(out_val, src);
                    opt.skip_ops.insert(idx);
                }
            }
            OpKind::QkNormRope { .. } => {
                for slot in 0..2 {
                    let (in_val, out_val) = (ins[slot].0, outs[slot].0);
                    if graph_outputs.contains(&out_val) || direct_inputs.contains(&in_val) { continue; }
                    let src = opt.alias_slice.get(&in_val).copied().unwrap_or(ins[slot].1);
                    let lu = last_use.get(&out_val).copied().unwrap_or(idx);
                    if lu >= end_op { continue; }
                    // Safe to mutate `src` in-place iff no later non-skipped op reads any other
                    // value overlapping `src` and no op in (idx+1..=lu) writes over `src`.
                    let other_reader = ((idx + 1)..plan.schedule.len()).any(|mid| {
                        if opt.skip_ops.contains(&mid) { return false; }
                        let Some((_, _, m_ins, _, _)) = get_compute(mid) else { return false };
                        m_ins.iter().any(|&(mv, ms)| {
                            if mv == out_val || producer.get(&mv).is_some_and(|&p| p > idx) {
                                return false;
                            }
                            let eff = active_slice_of.get(&mv).copied().unwrap_or(ms);
                            ranges_overlap(src.offset, src.len, eff.offset, eff.len)
                        })
                    });
                    if other_reader { continue; }
                    let clobbered = ((idx + 1)..=lu).any(|mid| {
                        slice_overlaps_op_writes(src, mid, &opt.skip_ops, &opt.fused_gn_silu, &opt.fused_mod_quant)
                    });
                    if !clobbered {
                        opt.alias_slice.insert(out_val, src);
                        active_slice_of.insert(out_val, src);
                    }
                }
            }
            _ => {}
        }
    }

    // Pass E: Segmented row-broadcast elimination for `Concat(axis=0)` of `Expand([1, D] -> [N, D])`
    // (including nested `Concat` for B=2 CFG). Skips materializing `[S, D]` modulation buffers and
    // streams `[1, D]` segment parameters directly from L1 cache in fused Modulate & GateResidual.
    struct SegCand {
        op_idx: usize,
        dim: usize,
        segs: Vec<(usize, ArenaSlice, usize)>, // (src_producer_op, src_slice_1xD, seg_rows)
        is_concat: bool,
    }
    let mut seg_cands: BTreeMap<ValId, SegCand> = BTreeMap::new();
    for idx in start_op..end_op {
        if opt.skip_ops.contains(&idx) {
            continue;
        }
        let Some((node, _, ins, outs, _)) = get_compute(idx) else { continue };
        match &node.op {
            OpKind::Expand { target_shape: shape }
                if shape.len() == 2 && ins.len() == 1 && outs.len() == 1 =>
            {
                let (in_val, out_val) = (ins[0].0, outs[0].0);
                if graph_outputs.contains(&out_val) || direct_inputs.contains(&in_val) {
                    continue;
                }
                let Some(in_d) = graph.value_desc(in_val) else { continue };
                if in_d.dtype != DType::Bf16
                    || in_d.shape.len() != 2
                    || in_d.shape[0] != 1
                    || in_d.shape[1] != shape[1]
                    || shape[0] == 0
                {
                    continue;
                }
                let src_sl = opt.alias_slice.get(&in_val).copied().unwrap_or(ins[0].1);
                let src_prod = producer.get(&in_val).copied().unwrap_or(0);
                seg_cands.insert(
                    out_val,
                    SegCand {
                        op_idx: idx,
                        dim: shape[1],
                        segs: vec![(src_prod, src_sl, shape[0])],
                        is_concat: false,
                    },
                );
            }
            OpKind::Concat { axis: 0 } if !ins.is_empty() && outs.len() == 1 => {
                let out_val = outs[0].0;
                if graph_outputs.contains(&out_val) {
                    continue;
                }
                let Some(out_d) = graph.value_desc(out_val) else { continue };
                if out_d.dtype != DType::Bf16 || out_d.shape.len() != 2 {
                    continue;
                }
                let dim = out_d.shape[1];
                let mut flat = Vec::new();
                let mut all_ok = true;
                for &(in_val, _) in ins {
                    let Some(c) = seg_cands.get(&in_val) else {
                        all_ok = false;
                        break;
                    };
                    if c.dim != dim {
                        all_ok = false;
                        break;
                    }
                    flat.extend_from_slice(&c.segs);
                }
                let total_rows: usize = flat.iter().map(|s| s.2).sum();
                if all_ok && total_rows == out_d.shape[0] {
                    seg_cands.insert(
                        out_val,
                        SegCand {
                            op_idx: idx,
                            dim,
                            segs: flat,
                            is_concat: true,
                        },
                    );
                }
            }
            _ => {}
        }
    }
    if !seg_cands.is_empty() {
        let mut valid_seg: BTreeSet<ValId> = seg_cands
            .iter()
            .filter_map(|(&v, c)| c.is_concat.then_some(v))
            .collect();
        // Also check base slice non-clobbering up to each candidate's last use.
        valid_seg.retain(|&v| {
            let c = &seg_cands[&v];
            let lu = last_use.get(&v).copied().unwrap_or(c.op_idx);
            if lu >= end_op {
                return false;
            }
            let all_cons_in_range = consumers
                .get(&v)
                .is_some_and(|cs| !cs.is_empty() && cs.iter().all(|&op| in_range(op)));
            if !all_cons_in_range {
                return false;
            }
            c.segs.iter().all(|&(src_prod, src_sl, _)| {
                !((src_prod + 1)..=lu).any(|mid| {
                    slice_overlaps_op_writes(
                        src_sl,
                        mid,
                        &opt.skip_ops,
                        &opt.fused_gn_silu,
                        &opt.fused_mod_quant,
                    )
                })
            })
        });
        // Fixpoint: keep only candidates whose EVERY consumer supports segmented broadcast.
        loop {
            let prev_len = valid_seg.len();
            let snapshot = valid_seg.clone();
            valid_seg.retain(|&v| {
                let my_segs = &seg_cands[&v].segs;
                let Some(cs) = consumers.get(&v) else { return false };
                cs.iter().all(|&op_c| {
                    if opt.skip_ops.contains(&op_c) {
                        return true;
                    }
                    let Some((cn, _, _, c_outs, _)) = get_compute(op_c) else { return false };
                    if opt.fused_mod_quant.contains_key(&op_c) && cn.inputs.len() == 3 {
                        if cn.inputs[1] != v && cn.inputs[2] != v {
                            return false;
                        }
                        let other = if cn.inputs[1] == v { cn.inputs[2] } else { cn.inputs[1] };
                        snapshot.contains(&other)
                            && seg_cands[&other].segs.len() == my_segs.len()
                            && seg_cands[&other]
                                .segs
                                .iter()
                                .zip(my_segs.iter())
                                .all(|(a, b)| a.2 == b.2)
                    } else if matches!(cn.op, OpKind::GateResidual { mode: GateMode::Linear })
                        && cn.inputs.len() >= 3
                        && cn.inputs[2] == v
                        && graph.value_desc(cn.inputs[0]).is_some_and(|d| d.dtype == DType::Bf16)
                    {
                        true
                    } else if matches!(cn.op, OpKind::Concat { axis: 0 })
                        && c_outs.first().is_some_and(|(ov, _)| snapshot.contains(ov))
                    {
                        true
                    } else {
                        false
                    }
                })
            });
            if valid_seg.len() == prev_len {
                break;
            }
        }
        // Commit validated segmented broadcasts & skip their Concat + dead Expand producers.
        for &v in &valid_seg {
            let c = &seg_cands[&v];
            opt.segmented_broadcast.insert(
                v,
                c.segs.iter().map(|&(_, sl, rows)| (sl, rows)).collect(),
            );
            opt.skip_ops.insert(c.op_idx);
        }
        for (&v, c) in &seg_cands {
            if !c.is_concat
                && !graph_outputs.contains(&v)
                && consumers
                    .get(&v)
                    .is_some_and(|cs| !cs.is_empty() && cs.iter().all(|op| opt.skip_ops.contains(op)))
            {
                opt.skip_ops.insert(c.op_idx);
            }
        }
    }

    // Track intervals `[start_op, end_op]` where `fused_out_scratch` is live so Pass F3b and
    // Pass F1 never collide inside `fused_out_scratch`.
    let mut fused_scratch_spans: Vec<(usize, usize)> = Vec::new();
    let scratch_span_free = |spans: &[(usize, usize)], s: usize, e: usize| -> bool {
        spans.iter().all(|&(a, b)| e < a || b < s)
    };
    let is_in_ptr_consumer = |op: &OpKind| -> bool {
        matches!(
            op,
            OpKind::RmsNorm { .. }
                | OpKind::Linear { .. }
                | OpKind::SiluMul
                | OpKind::Elementwise(_)
                | OpKind::GatherRows { .. }
                | OpKind::Cast { .. }
                | OpKind::Reshape { .. }
                | OpKind::RopePos { .. }
                | OpKind::KvAttention { .. }
                | OpKind::Argmax
        )
    };
    let get_weight_slot = |idx: usize| -> Option<SlotRef> {
        if let Some(ScheduleOp::ComputeNode { weight_slot, .. }) = plan.schedule.get(idx) {
            *weight_slot
        } else {
            None
        }
    };

    // Pass F0: `lm_head Linear(M == 1, bias: None) -> Argmax` direct F32 logits (skips BF16 cast).
    for idx in start_op..end_op {
        if opt.skip_ops.contains(&idx) {
            continue;
        }
        let Some((node_lin, k_lin, ins_lin, outs_lin, _)) = get_compute(idx) else {
            continue;
        };
        let OpKind::Linear {
            in_features,
            out_features,
            bias: None,
            ..
        } = &node_lin.op
        else {
            continue;
        };
        let supported_k = matches!(
            k_lin,
            "cublaslt_matmul_bf16"
                | "cublaslt_matmul_f16"
                | "cuda_backend::ggml_q8_0_linear"
                | "cuda_backend::ggml_q4k_linear"
        );
        if !supported_k {
            continue;
        }
        let Some(in_d) = graph.value_desc(ins_lin[0].0) else {
            continue;
        };
        if !matches!(in_d.dtype, DType::Bf16 | DType::Fp16) {
            continue;
        }
        let Ok(numel) = in_d.numel() else { continue };
        if numel / (*in_features).max(1) != 1 {
            continue;
        }
        let logits_val = outs_lin[0].0;
        if graph_outputs.contains(&logits_val) {
            continue;
        }
        let Some(&[op_am]) = consumers.get(&logits_val).map(Vec::as_slice) else {
            continue;
        };
        if op_am != idx + 1 || !in_range(op_am) || opt.skip_ops.contains(&op_am) {
            continue;
        }
        let Some((node_am, _, _, outs_am, Some(ws_am))) = get_compute(op_am) else {
            continue;
        };
        if !matches!(node_am.op, OpKind::Argmax) {
            continue;
        }
        let vocab = *out_features;
        let max_blocks = vocab.div_ceil(2048).clamp(1, 1024);
        let need_ws = ((vocab * 4) as u64)
            .next_multiple_of(256)
            .saturating_add(((max_blocks * 4) as u64).next_multiple_of(256).saturating_mul(2));
        if ws_am.len < need_ws {
            continue;
        }
        opt.fused_linear_argmax.insert(
            idx,
            FusedLinearArgmaxPlan {
                argmax_out_slice: outs_am[0].1,
                argmax_ws_slice: *ws_am,
                vocab,
            },
        );
        opt.skip_ops.insert(op_am);
    }

    // Pass F3 + F3b: GGUF `M <= 8` `ffn_gate(mmvq) + ffn_up(mmvq) + SiluMul` -> ONE fused SwiGLU
    // `strassen_ggml_mmvq(vx = up, gate = Some(gate), glu_op = Swiglu)` (+ optional direct F32
    // pass-through into immediately following `ffn_down` `mmvq`, skipping `F32 -> BF16` cast!).
    let mut ggml_swiglu_consumers_of: BTreeMap<ValId, Vec<usize>> = BTreeMap::new();
    if has_ggml {
        for idx in start_op..end_op {
            if opt.skip_ops.contains(&idx) {
                continue;
            }
            let Some((node_silu, _, _, outs_silu, _)) = get_compute(idx) else {
                continue;
            };
            if !matches!(node_silu.op, OpKind::SiluMul) || node_silu.inputs.len() != 2 {
                continue;
            }
            let (gate_val, up_val) = (node_silu.inputs[0], node_silu.inputs[1]);
            if graph_outputs.contains(&gate_val)
                || graph_outputs.contains(&up_val)
                || consumers.get(&gate_val).map_or(0, Vec::len) != 1
                || consumers.get(&up_val).map_or(0, Vec::len) != 1
            {
                continue;
            }
            let (Some(&op_gate), Some(&op_up)) = (producer.get(&gate_val), producer.get(&up_val))
            else {
                continue;
            };
            if !in_range(op_gate)
                || !in_range(op_up)
                || opt.skip_ops.contains(&op_gate)
                || opt.skip_ops.contains(&op_up)
                || opt.fused_linear_argmax.contains_key(&op_gate)
                || opt.fused_linear_argmax.contains_key(&op_up)
            {
                continue;
            }
            let min_op = op_gate.min(op_up);
            let only_pair_between = (min_op..idx)
                .all(|m| m == op_gate || m == op_up || opt.skip_ops.contains(&m));
            if !only_pair_between {
                continue;
            }
            let (
                Some((n_gate, k_gate, ins_gate, _, ws_gate)),
                Some((n_up, k_up, ins_up, _, _)),
            ) = (get_compute(op_gate), get_compute(op_up))
            else {
                continue;
            };
            if !matches!(
                k_gate,
                "cuda_backend::ggml_q8_0_linear" | "cuda_backend::ggml_q4k_linear"
            ) || k_gate != k_up
            {
                continue;
            }
            let (
                OpKind::Linear {
                    in_features: k_g,
                    out_features: n_g,
                    weight: w_g,
                    bias: None,
                },
                OpKind::Linear {
                    in_features: k_u,
                    out_features: n_u,
                    weight: w_u,
                    bias: None,
                },
            ) = (&n_gate.op, &n_up.op)
            else {
                continue;
            };
            if *k_g != *k_u
                || *n_g != *n_u
                || w_g.encoding != w_u.encoding
                || ins_gate[0].0 != ins_up[0].0
            {
                continue;
            }
            let x_val = ins_gate[0].0;
            let Some(x_d) = graph.value_desc(x_val) else {
                continue;
            };
            if !matches!(x_d.dtype, DType::Bf16 | DType::F32) {
                continue;
            }
            let Ok(x_numel) = x_d.numel() else { continue };
            let m = x_numel / (*k_g).max(1);
            if m == 0 || m > GGML_MMVQ_MAX_BATCH_SIZE {
                continue;
            }
            let silu_out_val = outs_silu[0].0;
            let f32_need = ((m * (*n_g) * 4) as u64).next_multiple_of(256);
            let direct_f32_to_next_down = !graph_outputs.contains(&silu_out_val)
                && fused_out_scratch_bytes >= f32_need
                && matches!(consumers.get(&silu_out_val).map(Vec::as_slice), Some(&[op_dn])
                    if op_dn == idx + 1
                    && in_range(op_dn)
                    && !opt.skip_ops.contains(&op_dn)
                    && scratch_span_free(&fused_scratch_spans, idx, op_dn)
                    && get_compute(op_dn).is_some_and(|(n_dn, k_dn, _, _, _)| {
                        matches!(
                            k_dn,
                            "cuda_backend::ggml_q8_0_linear" | "cuda_backend::ggml_q4k_linear"
                        ) && matches!(&n_dn.op, OpKind::Linear { in_features, .. } if *in_features == *n_g)
                    }));
            if direct_f32_to_next_down {
                fused_scratch_spans.push((idx, idx + 1));
            }
            opt.skip_ops.insert(op_gate);
            opt.skip_ops.insert(op_up);
            ggml_swiglu_consumers_of.entry(x_val).or_default().push(idx);
            opt.fused_ggml_swiglu.insert(
                idx,
                FusedGgmlSwigluPlan {
                    x_val,
                    x_slice: opt.alias_slice.get(&x_val).copied().unwrap_or(ins_gate[0].1),
                    x_dtype: x_d.dtype,
                    gate_weight: w_g.clone(),
                    up_weight: w_u.clone(),
                    gate_weight_slot: get_weight_slot(op_gate),
                    up_weight_slot: get_weight_slot(op_up),
                    gate_ws_slice: ws_gate.copied(),
                    m,
                    n: *n_g,
                    k: *k_g,
                    direct_f32_to_next_down,
                },
            );
        }
    }

    // Pass F1: `M == 1` contiguous sibling `Linear` slab fusion (`[W_q; W_k; W_v]` for
    // BF16/FP16/GGML and `[W_gate; W_up]` for BF16/FP16) writing into `fused_out_scratch`.
    if fused_out_scratch_bytes > 0 {
        let mut by_input: BTreeMap<(ValId, usize, WeightEncoding), Vec<usize>> = BTreeMap::new();
        let mut order: Vec<(ValId, usize, WeightEncoding)> = Vec::new();
        for idx in start_op..end_op {
            if opt.skip_ops.contains(&idx) || opt.fused_linear_argmax.contains_key(&idx) {
                continue;
            }
            let Some((node, k_id, ins, outs, _)) = get_compute(idx) else {
                continue;
            };
            let OpKind::Linear {
                in_features,
                weight,
                bias: None,
                ..
            } = &node.op
            else {
                continue;
            };
            if !matches!(
                k_id,
                "cublaslt_matmul_bf16"
                    | "cublaslt_matmul_f16"
                    | "cuda_backend::ggml_q8_0_linear"
                    | "cuda_backend::ggml_q4k_linear"
            ) {
                continue;
            }
            if !matches!(
                weight.encoding,
                WeightEncoding::Bf16
                    | WeightEncoding::F16
                    | WeightEncoding::GgmlQ8_0
                    | WeightEncoding::GgmlQ4K
            ) {
                continue;
            }
            let (Some(in_d), Some(out_d)) =
                (graph.value_desc(ins[0].0), graph.value_desc(outs[0].0))
            else {
                continue;
            };
            if in_d.dtype != out_d.dtype || !matches!(in_d.dtype, DType::Bf16 | DType::Fp16) {
                continue;
            }
            let Ok(numel) = in_d.numel() else { continue };
            if numel / (*in_features).max(1) != 1 {
                continue;
            }
            let gkey = (ins[0].0, *in_features, weight.encoding);
            let entry = by_input.entry(gkey).or_insert_with(|| {
                order.push(gkey);
                Vec::new()
            });
            entry.push(idx);
        }
        for gkey in order {
            let (in_val, in_features, enc) = gkey;
            let ops_grp = &by_input[&gkey];
            let valid_len = if enc.is_ggml() {
                ops_grp.len() == 3
            } else {
                matches!(ops_grp.len(), 2 | 3)
            };
            if !valid_len {
                continue;
            }
            let first_op = ops_grp[0];
            let last_op = *ops_grp.last().unwrap();
            let Some(in_d) = graph.value_desc(in_val) else {
                continue;
            };
            let act_dt = in_d.dtype;
            let eb = act_dt.byte_size();

            // Verify actual resident device pointers are strictly back-to-back contiguous.
            let mut base_w_ptr = 0u64;
            let mut expected_next_ptr = 0u64;
            let mut total_out = 0usize;
            let mut outputs_meta = Vec::with_capacity(ops_grp.len());
            let mut max_lu = last_op;
            let mut all_ok = true;
            for (gi, &op_i) in ops_grp.iter().enumerate() {
                let Some((node, _, _, outs, _)) = get_compute(op_i) else {
                    all_ok = false;
                    break;
                };
                let OpKind::Linear {
                    out_features,
                    weight,
                    ..
                } = &node.op
                else {
                    all_ok = false;
                    break;
                };
                let Some(w_ptr) = pinned_ptr(&weight.scoped_cache_key()) else {
                    all_ok = false;
                    break;
                };
                if gi == 0 {
                    base_w_ptr = w_ptr;
                } else if w_ptr != expected_next_ptr {
                    all_ok = false;
                    break;
                }
                expected_next_ptr = w_ptr.saturating_add(weight.bytes);

                let out_val = outs[0].0;
                if graph_outputs.contains(&out_val) {
                    all_ok = false;
                    break;
                }
                let aliases = reshape_alias_children
                    .get(&out_val)
                    .cloned()
                    .unwrap_or_default();
                let mut vals_to_check = Vec::with_capacity(1 + aliases.len());
                vals_to_check.push(out_val);
                vals_to_check.extend_from_slice(&aliases);
                for &v_chk in &vals_to_check {
                    if graph_outputs.contains(&v_chk) {
                        all_ok = false;
                        break;
                    }
                    if let Some(&lu) = last_use.get(&v_chk) {
                        max_lu = max_lu.max(lu);
                    }
                    if let Some(cs) = consumers.get(&v_chk) {
                        for &c_op in cs {
                            if opt.skip_ops.contains(&c_op) {
                                continue;
                            }
                            if !in_range(c_op)
                                || opt.fused_mod_quant.contains_key(&c_op)
                                || opt.fused_gn_silu.contains_key(&c_op)
                                || opt.split_linear_in.contains_key(&c_op)
                                || opt.swiglu_linear_out.contains_key(&c_op)
                            {
                                all_ok = false;
                                break;
                            }
                            if !get_compute(c_op).is_some_and(|(cn, _, _, _, _)| is_in_ptr_consumer(&cn.op)) {
                                all_ok = false;
                                break;
                            }
                        }
                    }
                    if !all_ok {
                        break;
                    }
                }
                if !all_ok {
                    break;
                }
                let byte_off = (total_out * eb) as u64;
                total_out = total_out.saturating_add(*out_features);
                outputs_meta.push((out_val, aliases, byte_off));
            }
            if !all_ok || max_lu >= end_op {
                continue;
            }
            // No op between `first_op` and `last_op` may clobber `in_val` or read a fused output
            // before `first_op` (automatic since `first_op` runs earliest).
            let in_slice = {
                let Some((_, _, ins0, _, _)) = get_compute(first_op) else {
                    continue;
                };
                opt.alias_slice.get(&in_val).copied().unwrap_or(ins0[0].1)
            };
            let in_clobbered = ((first_op + 1)..last_op).any(|mid| {
                !ops_grp.contains(&mid)
                    && slice_overlaps_op_writes(
                        in_slice,
                        mid,
                        &opt.skip_ops,
                        &opt.fused_gn_silu,
                        &opt.fused_mod_quant,
                    )
            });
            if in_clobbered {
                continue;
            }
            let act_out_aligned = ((total_out * eb) as u64).next_multiple_of(256);
            let f32_tmp = if enc.is_ggml() {
                ((total_out * 4) as u64).next_multiple_of(256)
            } else {
                0
            };
            if fused_out_scratch_bytes < act_out_aligned.saturating_add(f32_tmp) {
                continue;
            }
            if !scratch_span_free(&fused_scratch_spans, first_op, max_lu) {
                continue;
            }
            fused_scratch_spans.push((first_op, max_lu));
            for &skip_i in &ops_grp[1..] {
                opt.skip_ops.insert(skip_i);
            }
            opt.fused_sibling_linear.insert(
                first_op,
                FusedSiblingLinearPlan {
                    base_w_ptr,
                    in_features,
                    total_out,
                    dtype: act_dt,
                    weight_enc: enc,
                    is_ggml: enc.is_ggml(),
                    act_out_aligned_bytes: act_out_aligned,
                    outputs: outputs_meta,
                },
            );
        }
    }

    // Pass F2: GGUF `M <= 8` fused `RmsNorm -> block_q8_1` via `ggml_grouped_rms_norm_q8_1`
    // (eliminates intermediate BF16 write/read AND all downstream `ggml_quantize_q8_1` launches!).
    if has_ggml && quant_scratch_bytes > 0 {
        for idx in start_op..end_op {
            if opt.skip_ops.contains(&idx) {
                continue;
            }
            let Some((node_norm, _, ins_norm, outs_norm, _)) = get_compute(idx) else {
                continue;
            };
            let OpKind::RmsNorm { weight, .. } = &node_norm.op else {
                continue;
            };
            let Some(in_d) = graph.value_desc(ins_norm[0].0) else {
                continue;
            };
            if !matches!(in_d.dtype, DType::Bf16 | DType::F32) {
                continue;
            }
            if let Some(w) = weight
                && weight_dtype(w).ok().and_then(GgmlType::from_dtype).is_none()
            {
                continue;
            }
            let Some(&dim) = in_d.shape.last() else {
                continue;
            };
            let Ok(numel) = in_d.numel() else { continue };
            let rows = numel / dim.max(1);
            if dim == 0 || rows == 0 || rows > GGML_MMVQ_MAX_BATCH_SIZE {
                continue;
            }
            let q8_need = ((rows * GgmlType::q8_1_row_bytes(dim)) as u64).next_multiple_of(256);
            if quant_scratch_bytes < q8_need {
                continue;
            }
            let norm_out = outs_norm[0].0;
            if graph_outputs.contains(&norm_out) {
                continue;
            }
            let Some(raw_cons) = consumers.get(&norm_out) else {
                continue;
            };
            if raw_cons.is_empty() {
                continue;
            }
            let mut active_cons: Vec<usize> = Vec::new();
            let mut all_ggml_mmvq = true;
            for &c_op in raw_cons {
                if opt.skip_ops.contains(&c_op) {
                    continue;
                }
                if !in_range(c_op) {
                    all_ggml_mmvq = false;
                    break;
                }
                let is_sib_ggml = opt
                    .fused_sibling_linear
                    .get(&c_op)
                    .is_some_and(|s| s.is_ggml && s.in_features == dim);
                let is_plain_ggml = get_compute(c_op).is_some_and(|(cn, ck, _, _, _)| {
                    matches!(
                        ck,
                        "cuda_backend::ggml_q8_0_linear" | "cuda_backend::ggml_q4k_linear"
                    ) && cn.inputs.first() == Some(&norm_out)
                        && matches!(&cn.op, OpKind::Linear { in_features, .. } if *in_features == dim)
                });
                if is_sib_ggml || is_plain_ggml {
                    active_cons.push(c_op);
                } else {
                    all_ggml_mmvq = false;
                    break;
                }
            }
            if let Some(sw_ops) = ggml_swiglu_consumers_of.get(&norm_out) {
                for &sw_op in sw_ops {
                    if !in_range(sw_op) {
                        all_ggml_mmvq = false;
                        break;
                    }
                    active_cons.push(sw_op);
                }
            }
            if !all_ggml_mmvq || active_cons.is_empty() {
                continue;
            }
            let max_c = *active_cons.iter().max().unwrap_or(&idx);
            let scratch_clean = ((idx + 1)..=max_c).all(|mid| {
                if opt.skip_ops.contains(&mid) || active_cons.contains(&mid) {
                    return true;
                }
                if opt.fused_mod_quant.contains_key(&mid)
                    || opt.swiglu_linear_out.contains_key(&mid)
                    || opt.fused_rmsnorm_q8_1.contains_key(&mid)
                    || opt.fused_ggml_swiglu.contains_key(&mid)
                    || opt
                        .fused_sibling_linear
                        .get(&mid)
                        .is_some_and(|s| s.is_ggml)
                {
                    return false;
                }
                !get_compute(mid).is_some_and(|(_, ck, _, _, _)| {
                    matches!(
                        ck,
                        "gemm_int8_mma"
                            | "gemm_fp8_tma"
                            | "cuda_backend::ggml_q8_0_linear"
                            | "cuda_backend::ggml_q4k_linear"
                    )
                })
            });
            if !scratch_clean {
                continue;
            }
            opt.fused_rmsnorm_q8_1.insert(idx, norm_out);
        }
    }

    // Pass F5: BF16 `Add(residual, x) + RmsNorm` fusion via `residual_rms_norm_adaln_bf16`
    // (bit-exact BF16 parity; eliminates 56/72 launches per token on Qwen3-0.6B/4B!).
    if has_fused_add_rmsnorm_bf16 {
        for idx in start_op..end_op {
            if opt.skip_ops.contains(&idx) {
                continue;
            }
            let Some((node_add, _, ins_add, outs_add, _)) = get_compute(idx) else {
                continue;
            };
            if !matches!(node_add.op, OpKind::Elementwise(ElementwiseOp::Add))
                || ins_add.len() < 2
            {
                continue;
            }
            let Some(add_d) = graph.value_desc(outs_add[0].0) else {
                continue;
            };
            if add_d.dtype != DType::Bf16 {
                continue;
            }
            let op_norm = idx + 1;
            if !in_range(op_norm)
                || opt.skip_ops.contains(&op_norm)
                || opt.fused_rmsnorm_q8_1.contains_key(&op_norm)
            {
                continue;
            }
            let Some((node_norm, _, ins_norm, outs_norm, _)) = get_compute(op_norm) else {
                continue;
            };
            let OpKind::RmsNorm { eps, weight } = &node_norm.op else {
                continue;
            };
            if ins_norm[0].0 != outs_add[0].0 {
                continue;
            }
            if let Some(w) = weight
                && w.encoding != WeightEncoding::Bf16
            {
                continue;
            }
            let res_sl = opt.alias_slice.get(&ins_add[0].0).copied().unwrap_or(ins_add[0].1);
            let x_sl = opt.alias_slice.get(&ins_add[1].0).copied().unwrap_or(ins_add[1].1);
            let u_sl = outs_add[0].1;
            let norm_out_sl = outs_norm[0].1;
            if ranges_overlap(norm_out_sl.offset, norm_out_sl.len, res_sl.offset, res_sl.len)
                || ranges_overlap(norm_out_sl.offset, norm_out_sl.len, x_sl.offset, x_sl.len)
                || ranges_overlap(norm_out_sl.offset, norm_out_sl.len, u_sl.offset, u_sl.len)
            {
                continue;
            }
            opt.fused_add_rmsnorm_bf16.insert(
                idx,
                FusedAddRmsNormPlan {
                    norm_out_slice: norm_out_sl,
                    weight: weight.clone(),
                    norm_weight_slot: get_weight_slot(op_norm),
                    eps: eps.to_f32(),
                },
            );
            opt.skip_ops.insert(op_norm);
        }
    }

    opt
}

/// Bytes of the plan's `ActivationArena` reservation, refusing an arena that outgrows it.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn arena_reservation(plan: &CompiledPlan) -> Result<usize, ExecError> {
    let reserved = plan
        .vmm_reservations
        .iter()
        .find(|r| r.role == VmmHandleRole::ActivationArena)
        .map_or(0, |r| r.aligned_bytes);
    if plan.arena.total_arena_bytes > reserved {
        return Err(ExecError::Backend {
            context: "arena reservation".to_owned(),
            detail: format!(
                "arena needs {} B; its ActivationArena reservation is {reserved} B",
                plan.arena.total_arena_bytes
            ),
        });
    }
    usize::try_from(reserved).map_err(|_| ExecError::Backend {
        context: "arena reservation".to_owned(),
        detail: "reservation exceeds usize".to_owned(),
    })
}

/// Each `RingSlot` reservation's bytes, refusing a transfer into a slot the plan never reserved
/// or one larger than its reservation.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn ring_slot_reservations(plan: &CompiledPlan) -> Result<BTreeMap<SlotId, usize>, ExecError> {
    let mut slots = BTreeMap::new();
    for r in &plan.vmm_reservations {
        if let VmmHandleRole::RingSlot(slot) = r.role {
            slots.insert(slot, usize::try_from(r.aligned_bytes).unwrap_or(usize::MAX));
        }
    }
    for op in &plan.schedule {
        if let ScheduleOp::WeightH2D {
            slot,
            weights,
            bytes,
            ..
        } = op
        {
            let needed = staged_weights_bytes(weights)
                .unwrap_or(u64::MAX)
                .max(*bytes);
            if slots.get(&slot.slot).is_none_or(|&cap| needed > cap as u64) {
                return Err(ExecError::Backend {
                    context: format!("weight transfer into {slot}"),
                    detail: format!("{needed} B (staged) does not fit a RingSlot reservation"),
                });
            }
        }
    }
    Ok(slots)
}

#[cfg(test)]
mod reservation_tests {
    use super::*;
    use crate::author::{MemoryWeightResolver, Net};
    use crate::exec::planner::{HardwareBudget, compile_plan_ladder};

    /// #5290 MF4: device backing is the plan's reservations, never sized from host bytes.
    #[test]
    fn backing_comes_from_plan_reservations_and_refuses_unreserved_slots() {
        let mut r = MemoryWeightResolver::new();
        for i in 0..4 {
            r.insert_f32("model", format!("blocks.{i}.proj.weight"), vec![1024, 1024])
                .unwrap();
        }
        let x = TensorDesc::contiguous(vec![1, 1024], DType::F32);
        let g = Net::record(&[("x", x)], &r, |net, x| {
            let mut h = x[0];
            for i in 0..4 {
                h = net.block(i, "blocks", |b| b.linear("proj", h, 1024))?;
            }
            Ok(h)
        })
        .unwrap();
        // 16 MiB of block weights under a 14 MiB cap: every feasible tier streams.
        let budget = HardwareBudget {
            usable_vram_bytes: 14 << 20,
            vram_cap_bytes: Some(14 << 20),
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let ladder = compile_plan_ladder(&g, ExecTarget::CpuRef, &budget).unwrap();
        let mut plan = ladder
            .plans
            .into_iter()
            .find(|p| {
                p.schedule
                    .iter()
                    .any(|op| matches!(op, ScheduleOp::WeightH2D { .. }))
            })
            .expect("a streamed tier");
        assert!(arena_reservation(&plan).unwrap() as u64 >= plan.arena.total_arena_bytes);
        assert!(!ring_slot_reservations(&plan).unwrap().is_empty());

        plan.vmm_reservations
            .retain(|r| !matches!(r.role, VmmHandleRole::RingSlot(_)));
        assert!(ring_slot_reservations(&plan).is_err());
        plan.vmm_reservations
            .retain(|r| r.role != VmmHandleRole::ActivationArena);
        assert!(arena_reservation(&plan).is_err());
    }

    /// #5365 Must-Fix #1: a streamed 2 MiB block containing non-256B-aligned weights (128 B norm +
    /// 2,097,024 B linear = exact 2,097,152 B payload) requires 2,097,280 B staged after 256 B
    /// per-weight alignment. Planner must reserve 4 MiB for the RingSlot (while keeping
    /// `bytes_moved_per_step` as raw payload bytes), and `prepare()` + `weight_h2d()` must execute
    /// cleanly with zero `UnplannedAllocation`.
    #[test]
    fn streamed_2mib_block_with_non_256b_weights_reserves_aligned_ring_slot() {
        const TWO_MIB: u64 = 2 * 1024 * 1024;
        let mut r = MemoryWeightResolver::new();
        for i in 0..3 {
            // 64 BF16 elements = 128 B (not 256B-aligned).
            r.insert_bf16("model", format!("blocks.{i}.norm.weight"), vec![64])
                .unwrap();
            // [16383, 64] BF16 = 2,097,024 B -> block payload = exact 2,097,152 B (2 MiB),
            // staged = 256 + 2,097,024 = 2,097,280 B (> 2 MiB).
            r.insert_bf16("model", format!("blocks.{i}.proj.weight"), vec![16383, 64])
                .unwrap();
        }
        let x = TensorDesc::contiguous(vec![1, 64], DType::Bf16);
        let g = Net::record(&[("x", x)], &r, |net, xs| {
            let mut h = xs[0];
            for i in 0..3 {
                h = net.block(i, "blocks", |b| {
                    let n = b.rms_norm_weighted("norm", h, 1e-6)?;
                    let y = b.linear("proj", n, 16383)?;
                    b.slice(y, 1, 0, 64)
                })?;
            }
            Ok(h)
        })
        .unwrap();
        assert_eq!(g.blocks.len(), 3);
        for blk in &g.blocks {
            assert_eq!(blk.weight_bytes, TWO_MIB);
            assert_eq!(blk.staged_weight_bytes(), Some(TWO_MIB + 128));
        }

        // Cap below 3 × 4 MiB so streaming tiers are emitted.
        let budget = HardwareBudget {
            usable_vram_bytes: 12 << 20,
            vram_cap_bytes: Some(12 << 20),
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let ladder = compile_plan_ladder(&g, ExecTarget::CpuRef, &budget).unwrap();
        let streamed = ladder
            .plans
            .iter()
            .find(|p| {
                p.schedule
                    .iter()
                    .any(|op| matches!(op, ScheduleOp::WeightH2D { .. }))
            })
            .expect("a streamed tier");
        // Payload accounting remains exact unpadded bytes.
        assert_eq!(streamed.bytes_moved_per_step % TWO_MIB, 0);
        // Every RingSlot reservation must be >= 4 MiB (rounded up from 2,097,280 B).
        let slots = ring_slot_reservations(streamed).expect("aligned ring slot reservation fits");
        assert!(!slots.is_empty());
        assert!(slots.values().all(|&cap| cap as u64 >= 4 * 1024 * 1024));

        // Execute end-to-end on LiveExecBackend: prepare() + weight_h2d() succeed with 0 unplanned allocs!
        let mut backend = LiveExecBackend::new(Engine::cpu(crate::kernels::SmArch::Sm120));
        for i in 0..3 {
            backend.insert_weight_bytes("model", format!("blocks.{i}.norm.weight"), vec![0u8; 128]);
            backend.insert_weight_bytes(
                "model",
                format!("blocks.{i}.proj.weight"),
                vec![0u8; 16383 * 64 * 2],
            );
        }
        let inputs = BTreeMap::from([(g.inputs[0], vec![0u8; 64 * 2])]);
        let out = execute_plan(&g, streamed, &mut backend, &inputs)
            .expect("streamed 2 MiB block with 128B weight must not overflow RingSlot");
        assert_eq!(out.allocations_during_run, 0);
    }
}

fn map_strassen_err(location: &str, requested_bytes: u64, err: Error) -> ExecError {
    match err {
        Error::Cancelled => ExecError::Cancelled,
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
                detail: format!(
                    "offset {off}..{} out of bounds (len={})",
                    off + 4,
                    buf.len()
                ),
            })?;
            Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        DType::Bf16 => {
            let off = base + idx * 2;
            let b = buf.get(off..off + 2).ok_or_else(|| ExecError::Backend {
                context: "read_elem_f32(Bf16)".to_owned(),
                detail: format!(
                    "offset {off}..{} out of bounds (len={})",
                    off + 2,
                    buf.len()
                ),
            })?;
            Ok(bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
        }
        DType::Fp16 => {
            let off = base + idx * 2;
            let b = buf.get(off..off + 2).ok_or_else(|| ExecError::Backend {
                context: "read_elem_f32(Fp16)".to_owned(),
                detail: format!(
                    "offset {off}..{} out of bounds (len={})",
                    off + 2,
                    buf.len()
                ),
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
            let dst = buf
                .get_mut(off..off + 4)
                .ok_or_else(|| ExecError::Backend {
                    context: "write_elem_f32(F32)".to_owned(),
                    detail: format!("offset {off}..{} out of bounds", off + 4),
                })?;
            dst.copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        DType::Bf16 => {
            let off = base + idx * 2;
            let dst = buf
                .get_mut(off..off + 2)
                .ok_or_else(|| ExecError::Backend {
                    context: "write_elem_f32(Bf16)".to_owned(),
                    detail: format!("offset {off}..{} out of bounds", off + 2),
                })?;
            dst.copy_from_slice(&f32_to_bf16_bits(val).to_le_bytes());
            Ok(())
        }
        DType::Fp16 => {
            let off = base + idx * 2;
            let dst = buf
                .get_mut(off..off + 2)
                .ok_or_else(|| ExecError::Backend {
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

fn load_host_weight_from_ref(
    host_weights: &BTreeMap<(String, String), Vec<u8>>,
    weight_source: Option<&Arc<dyn WeightByteSource>>,
    weight: &WeightRef,
) -> Result<Vec<u8>, ExecError> {
    super::cancel::check()?;
    let lookup = (weight.slot.clone(), weight.key.clone());
    let data = if weight.adapter_subset.is_none()
        && let Some(bytes) = host_weights.get(&lookup)
    {
        bytes.clone()
    } else if let Some(src) = weight_source {
        src.load_weight_bytes_for_ref(weight)?
    } else if let Some(bytes) = host_weights.get(&lookup) {
        bytes.clone()
    } else {
        return Err(ExecError::MissingWeight {
            slot: lookup.0,
            key: lookup.1,
        });
    };
    // The provider may have been reading and decoding a large matrix when Cancel arrived.
    super::cancel::check()?;
    Ok(data)
}

#[cfg(feature = "cuda")]
fn collect_required_pinned_vas(
    graph: &OpGraph,
    plan: &CompiledPlan,
    state: &CudaExecState,
) -> BTreeMap<WeightKey, u64> {
    let mut vas = BTreeMap::new();
    for w in &graph.pinned_weights {
        let key = w.scoped_cache_key();
        if let Some(buf) = state.pinned.get(&key) {
            vas.insert(key, buf.ptr());
        }
    }
    for block in graph.blocks.iter().take(plan.pinned_prefix_blocks) {
        for w in &block.weights {
            let key = w.scoped_cache_key();
            if let Some(buf) = state.pinned.get(&key) {
                vas.insert(key, buf.ptr());
            }
        }
    }
    for (&val_id, &ptr) in &state.direct_device_input_ptrs {
        vas.insert(
            ("__direct_input__".to_owned(), val_id.index().to_string()),
            ptr,
        );
    }
    vas
}

fn resolve_cpu_weight_slice<'a>(
    pinned: &'a PinnedWeightCache<Vec<u8>>,
    staged: &'a BTreeMap<SlotId, CpuStagedSlot>,
    weight: &WeightRef,
    weight_slot: Option<SlotRef>,
) -> Result<&'a [u8], ExecError> {
    let key = weight.scoped_cache_key();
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
    let key = weight.scoped_cache_key();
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
        .map(PinnedWeightBuf::ptr)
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

    fn workspace_bytes(
        &self,
        graph: &OpGraph,
        node: &OpNode,
        choice: &KernelChoice,
    ) -> Result<u64, PlanError> {
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            return self.cuda_workspace_bytes(graph, node, choice);
        }
        let _ = (graph, node);
        Err(PlanError::WorkspaceUnresolved {
            node_id: choice.node_id,
            kernel_id: choice.kernel_id.clone(),
            query: choice.workspace_query.clone().unwrap_or_default(),
        })
    }

    fn validate_weight_sources(&self, graph: &OpGraph) -> Result<(), PlanError> {
        let Some(src) = self.weight_source.as_deref() else {
            return Ok(());
        };
        let check = |w: &WeightRef| -> Result<(), PlanError> {
            if matches!(
                w.encoding,
                WeightEncoding::Int8
                    | WeightEncoding::Fp8
                    | WeightEncoding::NvFp4
                    | WeightEncoding::GgmlQ8_0
                    | WeightEncoding::GgmlQ4K
            ) && !self
                .host_weights
                .contains_key(&(w.slot.clone(), w.key.clone()))
                && !src.serves_packed_encoding(w.encoding)
            {
                return Err(PlanError::InvalidGraph(format!(
                    "bound WeightByteSource does not declare packed-layout support for {} weight '{}:{}' (refusing unverified encoded load)",
                    w.encoding, w.slot, w.key
                )));
            }
            Ok(())
        };
        for w in &graph.pinned_weights {
            check(w)?;
        }
        for blk in &graph.blocks {
            for w in &blk.weights {
                check(w)?;
            }
        }
        for node in &graph.nodes {
            for w in node.op.weight_refs() {
                check(w)?;
            }
        }
        Ok(())
    }

    fn prepare(&mut self, graph: &OpGraph, plan: &CompiledPlan) -> Result<(), ExecError> {
        if let Err(err) = super::cancel::check() {
            if self.prepared_ulysses_rank.is_distributed() {
                self.abort_distributed_on_error();
            }
            return Err(err);
        }
        self.check_cuda_required("prepare")?;
        if plan.target != ExecTarget::CpuRef && !self.engine.is_cuda() {
            return Err(ExecError::CudaRequired {
                context: "prepare".to_owned(),
                actual_target: self.target(),
                detail: format!(
                    "plan targets {}, but engine is non-CUDA; refusing silent CPU fallback",
                    plan.target
                ),
            });
        }
        if let Some(limit) = self.config.oom_limit_bytes {
            if plan.peak_total_vram_bytes > limit {
                return Err(ExecError::OutOfMemory {
                    location: format!("prepare({:?})", plan.residency_mode),
                    requested_bytes: plan.peak_total_vram_bytes,
                    available_bytes: limit,
                });
            }
        }
        let resolved_rank = self.resolve_ulysses_topology(graph)?;
        if resolved_rank.is_distributed() && graph.has_sequence_parallel_attention() {
            let req = plan
                .ulysses_plan
                .as_ref()
                .map_or(0, |up| up.comm_scratch_vmm_bytes);
            let res = plan
                .vmm_reservations
                .iter()
                .find(|r| r.role == VmmHandleRole::UlyssesCommScratch)
                .map_or(0, |r| r.aligned_bytes);
            if req > res {
                return Err(ExecError::Backend {
                    context: "ulysses comm scratch reservation".to_owned(),
                    detail: format!("Ulysses SP needs {req} B; reservation is {res} B"),
                });
            }
        }
        self.prepared_ulysses_rank = resolved_rank;

        self.stats.prepare_count = self.stats.prepare_count.saturating_add(1);
        self.stats.pinned_bytes_uploaded_last_run = 0;
        self.stats.streamed_bytes_h2d_last_run = 0;
        self.cost_tracker
            .begin_plan(plan.graph_fingerprint, graph.blocks.len());

        // Collect all required pinned weights (non-block pinned + pinned prefix blocks 0..K),
        // keyed by `scoped_cache_key()` so `ops.slot_with` adapter subsets remain distinct (`A11`).
        let mut required_pinned: BTreeMap<WeightKey, WeightRef> = BTreeMap::new();
        for w in &graph.pinned_weights {
            required_pinned
                .entry(w.scoped_cache_key())
                .or_insert_with(|| w.clone());
        }
        for block in graph.blocks.iter().take(plan.pinned_prefix_blocks) {
            for w in &block.weights {
                required_pinned
                    .entry(w.scoped_cache_key())
                    .or_insert_with(|| w.clone());
            }
        }

        // Compute required max capacity per streaming/staging slot from the verified schedule,
        // matching `weight_h2d`'s 256-byte per-weight staging alignment (`#5365` Must-Fix #1).
        let mut slot_max_bytes: BTreeMap<SlotId, usize> = BTreeMap::new();
        for op in &plan.schedule {
            if let ScheduleOp::WeightH2D { slot, weights, .. } = op {
                let mut staged_len: usize = 0;
                for w in weights {
                    staged_len = staged_len
                        .checked_next_multiple_of(QUANT_PART_ALIGN as usize)
                        .ok_or_else(|| ExecError::Backend {
                            context: format!("prepare({slot})"),
                            detail: "aligned staging slot length overflows usize".to_owned(),
                        })?;
                    let extra_tail = if w.encoding.is_ggml() {
                        GGML_WEIGHT_TAIL_BYTES as usize
                    } else {
                        0
                    };
                    staged_len = staged_len
                        .checked_add(self.host_weight_len_hint(w))
                        .and_then(|v| v.checked_add(extra_tail))
                        .ok_or_else(|| ExecError::Backend {
                            context: format!("prepare({slot})"),
                            detail: "staging slot length overflows usize".to_owned(),
                        })?;
                }
                let entry = slot_max_bytes.entry(slot.slot).or_insert(0);
                if staged_len > *entry {
                    *entry = staged_len;
                }
            }
        }

        // Validate packed-layout support for encoded weights (`Int8`, `Fp8`, `NvFp4`, `GgmlQ8_0`,
        // `GgmlQ4K`) and prepare all active adapter overlays (including per-ref `slot_with`
        // subsets) strictly BEFORE `Ready` (`cr-444` Standards #4, S2, R-U S4; `A11`).
        let mut plan_weight_refs: Vec<WeightRef> = Vec::new();
        let mut seen_plan_keys: BTreeSet<WeightKey> = BTreeSet::new();
        let mut check_and_record = |w: &WeightRef| -> Result<(), ExecError> {
            let raw_key = (w.slot.clone(), w.key.clone());
            let scoped_key = w.scoped_cache_key();
            if matches!(
                w.encoding,
                WeightEncoding::Int8
                    | WeightEncoding::Fp8
                    | WeightEncoding::NvFp4
                    | WeightEncoding::GgmlQ8_0
                    | WeightEncoding::GgmlQ4K
            ) && (w.adapter_subset.is_some() || !self.host_weights.contains_key(&raw_key))
                && let Some(src) = self.weight_source.as_deref()
                && !src.serves_packed_encoding(w.encoding)
            {
                return Err(ExecError::Unsupported {
                    context: format!("prepare({}:{})", w.slot, w.key),
                    detail: format!(
                        "bound WeightByteSource does not declare packed-layout support for {}",
                        w.encoding
                    ),
                });
            }
            if seen_plan_keys.insert(scoped_key) {
                plan_weight_refs.push(w.clone());
            }
            Ok(())
        };
        for w in required_pinned.values() {
            check_and_record(w)?;
        }
        for op in &plan.schedule {
            if let ScheduleOp::WeightH2D { weights, .. } = op {
                for w in weights {
                    check_and_record(w)?;
                }
            }
        }
        if let Some(src) = self.weight_source.as_deref() {
            src.prepare_adapters_for_refs(&plan_weight_refs)?;
        }

        // Q1 Option-B: move coldest persistent request tensors to the planner-owned,
        // `PinnedHostBudget`-charged host-RAM tier before Ready if resident persistent tensors +
        // plan VRAM exceed the GPU cap (zero disk I/O, zero post-Ready allocations).
        self.enforce_persistent_host_ram_tier(plan.peak_total_vram_bytes, 0, &BTreeSet::new())?;

        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            return self.prepare_cuda(graph, plan, &required_pinned, &slot_max_bytes);
        }

        // CPU execution path mirrors CUDA: hold exactly this plan's arena and pinned weights.
        let arena_len =
            usize::try_from(plan.arena.total_arena_bytes).map_err(|_| ExecError::Backend {
                context: "prepare_cpu arena".to_owned(),
                detail: "arena size exceeds usize".to_owned(),
            })?;
        if self.cpu_arena.len() != arena_len {
            self.cpu_arena = vec![0u8; arena_len];
            self.stats.total_device_allocations =
                self.stats.total_device_allocations.saturating_add(1);
        }
        let required_keys: BTreeSet<WeightKey> = required_pinned.keys().cloned().collect();
        let (evicted, freed_bytes) = self.cpu_pinned.evict_all_non_required(&required_keys);
        self.stats.pinned_weights_evicted_total = self
            .stats
            .pinned_weights_evicted_total
            .saturating_add(evicted.len() as u64);
        self.stats.pinned_bytes_evicted_total = self
            .stats
            .pinned_bytes_evicted_total
            .saturating_add(freed_bytes);

        let mut uploaded_bytes: u64 = 0;
        for (key, w) in &required_pinned {
            if self.cpu_pinned.contains_key(key) {
                continue;
            }
            let bytes = self.load_host_weight_ref(w)?;
            let len = bytes.len() as u64;
            uploaded_bytes = uploaded_bytes.saturating_add(len);
            self.cpu_pinned.insert(key.clone(), bytes, len);
            self.stats.total_device_allocations =
                self.stats.total_device_allocations.saturating_add(1);
        }
        self.stats.pinned_bytes_uploaded_last_run = uploaded_bytes;
        self.stats.pinned_bytes_uploaded_total = self
            .stats
            .pinned_bytes_uploaded_total
            .saturating_add(uploaded_bytes);
        self.stats.resident_pinned_bytes = self.cpu_pinned.total_bytes();
        if !required_pinned.is_empty() && uploaded_bytes == 0 {
            self.stats.warm_prepare_hits = self.stats.warm_prepare_hits.saturating_add(1);
        }

        // Pre-allocate or reuse staging/ring slot buffers so Ready->Running allocates 0 bytes.
        self.cpu_staged
            .retain(|sid, _| slot_max_bytes.contains_key(sid));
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
        self.cpu_prepared_outputs.clear();
        self.allocations_at_ready = self.stats.total_device_allocations;
        Ok(())
    }

    fn prepare_device_outputs(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
    ) -> Result<(), ExecError> {
        let device_out_ids: Vec<ValId> = graph
            .unique_outputs()
            .into_iter()
            .filter(|id| output_bindings.get(id).copied() == Some(ExecOutputBinding::Device))
            .collect();
        if device_out_ids.is_empty() {
            #[cfg(feature = "cuda")]
            if let Some(state) = self.cuda_state.as_mut() {
                state.prepared_outputs.clear();
            }
            self.cpu_prepared_outputs.clear();
            return Ok(());
        }

        let surviving_bytes =
            CompiledPlan::surviving_output_bytes(graph, device_out_ids.iter().copied());
        // Q1 Option-B: evict coldest persistent request tensors to the bounded host-RAM tier before
        // checking VRAM cap headroom so oversized persistent request state does not OOM.
        self.enforce_persistent_host_ram_tier(
            plan.peak_total_vram_bytes,
            surviving_bytes,
            &BTreeSet::new(),
        )?;
        if let Some(limit) = self.config.oom_limit_bytes {
            let total = plan
                .peak_total_vram_bytes
                .saturating_add(self.tensor_store.resident_tensor_bytes())
                .saturating_add(surviving_bytes);
            if total > limit {
                return Err(ExecError::OutOfMemory {
                    location: format!("prepare_device_outputs({:?})", plan.residency_mode),
                    requested_bytes: total,
                    available_bytes: limit,
                });
            }
        }

        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("prepare_device_outputs", surviving_bytes, e))?;
            let (driver, device, stream) =
                (cuda.driver_arc(), cuda.device(), cuda.compute_stream());
            let state = self.cuda_state.as_mut().ok_or_else(|| ExecError::Backend {
                context: "prepare_device_outputs".to_owned(),
                detail: "CUDA state not initialized".to_owned(),
            })?;
            state.prepared_outputs.clear();
            for out_val in device_out_ids {
                let slice =
                    plan.arena
                        .value_slices
                        .get(&out_val)
                        .ok_or_else(|| ExecError::Backend {
                            context: format!("prepare_device_outputs({out_val})"),
                            detail: "missing planned arena slice".to_owned(),
                        })?;
                let (_, len) = slice_bounds(slice, "prepare_device_outputs")?;
                let alloc_len = if len == 0 { 0 } else { len.max(256) };
                let buf =
                    DeviceBuf::alloc_on_stream(Arc::clone(&driver), device, alloc_len, stream)
                        .map_err(|e| {
                            map_strassen_err("prepare_device_outputs_alloc", alloc_len as u64, e)
                        })?;
                state.prepared_outputs.insert(out_val, (buf, len as u64));
                self.stats.total_device_allocations =
                    self.stats.total_device_allocations.saturating_add(1);
            }
            if let Some(witness) = state.alloc_witness.as_mut() {
                witness.at_ready = witness.count();
            }
            self.allocations_at_ready = self.stats.total_device_allocations;
            return Ok(());
        }

        self.cpu_prepared_outputs.clear();
        for out_val in device_out_ids {
            let slice =
                plan.arena
                    .value_slices
                    .get(&out_val)
                    .ok_or_else(|| ExecError::Backend {
                        context: format!("prepare_device_outputs({out_val})"),
                        detail: "missing planned arena slice".to_owned(),
                    })?;
            let (_, len) = slice_bounds(slice, "prepare_device_outputs")?;
            self.cpu_prepared_outputs.insert(out_val, vec![0u8; len]);
            self.stats.total_device_allocations =
                self.stats.total_device_allocations.saturating_add(1);
        }
        self.allocations_at_ready = self.stats.total_device_allocations;
        Ok(())
    }

    fn allocations_since_ready(&self) -> u64 {
        let own = self
            .stats
            .total_device_allocations
            .saturating_sub(self.allocations_at_ready);
        #[cfg(feature = "cuda")]
        if let Some(w) = self
            .cuda_state
            .as_ref()
            .and_then(|s| s.alloc_witness.as_ref())
        {
            return own.saturating_add(w.count().saturating_sub(w.at_ready));
        }
        own
    }

    fn write_input(&mut self, slice: &ArenaSlice, bytes: &[u8]) -> Result<(), ExecError> {
        if let Err(err) = super::cancel::check() {
            if self.prepared_ulysses_rank.is_distributed() {
                self.abort_distributed_on_error();
            }
            return Err(err);
        }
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
            let state = self.cuda_state.as_mut().ok_or_else(|| ExecError::Backend {
                context: "write_input".to_owned(),
                detail: "CUDA state not initialized".to_owned(),
            })?;
            const SCALAR_STAGING_CAP: usize = 64 * 1024;
            if len > 0 && len <= 4096 {
                if state.scalar_staging.is_none()
                    && let Ok(pinned) =
                        PinnedHostBuf::alloc_zeroed(cuda.driver_arc(), SCALAR_STAGING_CAP)
                {
                    state.scalar_staging = Some(pinned);
                }
                let cursor = state.scalar_staging_cursor;
                if let (Some(arena), Some(pinned)) =
                    (state.arena.as_ref(), state.scalar_staging.as_mut())
                    && cursor.saturating_add(len) <= pinned.len()
                {
                    pinned.as_mut_slice()[cursor..cursor + len].copy_from_slice(bytes);
                    arena
                        .upload_at_from_pinned_async(
                            off,
                            pinned,
                            cursor,
                            len,
                            cuda.compute_stream(),
                        )
                        .map_err(|e| map_strassen_err("write_input_pinned_async", len as u64, e))?;
                    state.scalar_staging_cursor = cursor.saturating_add(len).next_multiple_of(16);
                    self.stats.host_to_device_input_bytes_last_run = self
                        .stats
                        .host_to_device_input_bytes_last_run
                        .saturating_add(len as u64);
                    return Ok(());
                }
            }
            let arena = state.arena.as_ref().ok_or_else(|| ExecError::Backend {
                context: "write_input".to_owned(),
                detail: "CUDA arena not allocated".to_owned(),
            })?;
            arena
                .upload_at_sync(off, bytes, cuda.compute_stream())
                .map_err(|e| map_strassen_err("write_input", len as u64, e))?;
            self.stats.host_to_device_input_bytes_last_run = self
                .stats
                .host_to_device_input_bytes_last_run
                .saturating_add(len as u64);
            return Ok(());
        }

        let dst = self
            .cpu_arena
            .get_mut(off..off + len)
            .ok_or_else(|| ExecError::Backend {
                context: "write_input".to_owned(),
                detail: "slice out of arena bounds".to_owned(),
            })?;
        dst.copy_from_slice(bytes);
        self.stats.host_to_device_input_bytes_last_run = self
            .stats
            .host_to_device_input_bytes_last_run
            .saturating_add(len as u64);
        Ok(())
    }

    fn read_output(&self, slice: &ArenaSlice) -> Result<Vec<u8>, ExecError> {
        if let Err(err) = super::cancel::check() {
            if self.prepared_ulysses_rank.is_distributed() {
                self.abort_distributed_on_error();
            }
            return Err(err);
        }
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
            let mut out = vec![0u8; len];
            arena
                .download_at_sync(off, &mut out, cuda.compute_stream())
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
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("weight_h2d", 0, e))?;
            let state = self.cuda_state.as_mut().ok_or_else(|| ExecError::Backend {
                context: format!("weight_h2d({slot})"),
                detail: "CUDA state not initialized".to_owned(),
            })?;
            let dma_ring = state.dma_ring.get_or_insert_with(|| {
                PinnedDmaRing::new(
                    cuda.driver_arc(),
                    cuda.context_handle(),
                    cuda.copy_stream(),
                    self.dma_config,
                )
            });
            let staged = state
                .staged
                .get_mut(&slot.slot)
                .ok_or_else(|| ExecError::Backend {
                    context: format!("weight_h2d({slot})"),
                    detail: "CUDA staging slot was not pre-allocated in prepare()".to_owned(),
                })?;
            staged.offsets.clear();
            let (mut cursor, mut total_bytes) = (0usize, 0u64);
            let mut h2d_kind = H2dTransferKind::Unknown;
            let h2d_t0 = Instant::now();
            for w in weights {
                let payload =
                    load_weight_for_dma_ref(&self.host_weights, self.weight_source.as_deref(), w)?;
                let len = payload.as_slice().len();
                if len as u64 != w.bytes {
                    return Err(ExecError::ByteLengthMismatch {
                        context: format!("streamed weight '{}'", w.key),
                        expected: usize::try_from(w.bytes).unwrap_or(usize::MAX),
                        actual: len,
                    });
                }
                // Kernels load weights (quantized parts included) with 16-byte vector reads;
                // GGML weights reserve an extra 512-byte zeroed tail for `MATRIX_ROW_PADDING`.
                let extra_tail = if w.encoding.is_ggml() {
                    GGML_WEIGHT_TAIL_BYTES as usize
                } else {
                    0
                };
                cursor = cursor.next_multiple_of(QUANT_PART_ALIGN as usize);
                let end = cursor + len + extra_tail;
                if end > staged.capacity_bytes {
                    return Err(ExecError::UnplannedAllocation { count: 1 });
                }
                if len > 0 {
                    let out =
                        dma_ring.upload_bytes(&staged.buf, cursor, payload.as_slice(), None)?;
                    if out.pinned_ring_bytes > 0 || out.zero_copy_bytes > 0 {
                        h2d_kind = H2dTransferKind::Pinned;
                    } else if out.fallback_bytes > 0 && h2d_kind == H2dTransferKind::Unknown {
                        h2d_kind = H2dTransferKind::Pageable;
                    }
                    self.stats.record_dma_outcome(out);
                }
                if extra_tail > 0 {
                    let tail_ptr = staged
                        .buf
                        .ptr_at(cursor + len)
                        .map_err(|e| map_strassen_err("weight_h2d_ggml_tail", 0, e))?;
                    cuda.driver_arc()
                        .memset_d8_on_stream(tail_ptr, 0, extra_tail, cuda.copy_stream())
                        .map_err(|e| {
                            map_strassen_err("weight_h2d_ggml_tail_zero", extra_tail as u64, e)
                        })?;
                }
                staged.offsets.insert(w.scoped_cache_key(), (cursor, len));
                cursor = end;
                total_bytes = total_bytes.saturating_add(len as u64);
            }
            let h2d_elapsed = h2d_t0.elapsed();
            staged.generation = slot.generation;
            self.stats.streamed_bytes_h2d_last_run = self
                .stats
                .streamed_bytes_h2d_last_run
                .saturating_add(total_bytes);
            self.stats.streamed_bytes_h2d_total = self
                .stats
                .streamed_bytes_h2d_total
                .saturating_add(total_bytes);
            self.cost_tracker
                .record_h2d(total_bytes, h2d_elapsed, h2d_kind);
            return Ok(());
        }

        let mut payloads = Vec::with_capacity(weights.len());
        let mut total_bytes: u64 = 0;
        for w in weights {
            let data = self.load_host_weight_ref(w)?;
            if data.len() as u64 != w.bytes {
                return Err(ExecError::ByteLengthMismatch {
                    context: format!("streamed weight '{}'", w.key),
                    expected: usize::try_from(w.bytes).unwrap_or(usize::MAX),
                    actual: data.len(),
                });
            }
            total_bytes = total_bytes.saturating_add(data.len() as u64);
            payloads.push((w.scoped_cache_key(), data));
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
        let h2d_t0 = Instant::now();
        for (key, data) in payloads {
            cursor = cursor.next_multiple_of(QUANT_PART_ALIGN as usize);
            let end = cursor + data.len();
            if end > staged.capacity_bytes {
                return Err(ExecError::UnplannedAllocation { count: 1 });
            }
            staged.storage[cursor..end].copy_from_slice(&data);
            staged.offsets.insert(key, (cursor, data.len()));
            cursor = end;
        }
        let h2d_elapsed = h2d_t0.elapsed();
        staged.generation = slot.generation;
        self.stats.streamed_bytes_h2d_last_run = self
            .stats
            .streamed_bytes_h2d_last_run
            .saturating_add(total_bytes);
        self.stats.streamed_bytes_h2d_total = self
            .stats
            .streamed_bytes_h2d_total
            .saturating_add(total_bytes);
        self.cost_tracker
            .record_h2d(total_bytes, h2d_elapsed, H2dTransferKind::Unknown);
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
        if let Err(err) = super::cancel::check() {
            if self.prepared_ulysses_rank.is_distributed() {
                self.abort_distributed_on_error();
            }
            return Err(err);
        }
        self.check_cuda_required(&node.name)?;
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
        self.cost_tracker.mark_compute_start();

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
            self.cost_tracker.finish_run(None);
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
        self.cost_tracker.finish_run(None);
        Ok(())
    }

    fn drain_and_release_ephemeral(&mut self) {
        self.drain_ephemeral_internal(true);
    }

    fn drain_ephemeral_keep_pinned(&mut self) {
        self.drain_ephemeral_internal(false);
    }

    fn calibrate_budget(
        &self,
        fp: Option<GraphFingerprint>,
        base: HardwareBudget,
    ) -> HardwareBudget {
        LiveExecBackend::calibrate_budget(self, fp, base)
    }

    fn begin_run_telemetry(&mut self) {
        self.stats.device_to_device_bytes_last_run = 0;
        self.stats.host_to_device_input_bytes_last_run = 0;
        self.stats.device_to_host_output_bytes_last_run = 0;
        #[cfg(feature = "cuda")]
        if let Some(state) = self.cuda_state.as_mut() {
            state.scalar_staging_cursor = 0;
            state.direct_device_input_ptrs.clear();
            state.scratch_val_ptrs.clear();
            if let Some(entry) = state.warm_graph_fast_path.as_mut() {
                for slot in &mut entry.last_host_inputs {
                    slot.clear();
                }
            }
            if let Ok(mut guard) = state.cached_i64_scalars.lock() {
                guard.clear();
            }
            if let Ok(mut guard) = state.last_act_quant.lock() {
                *guard = None;
            }
            if let Ok(mut guard) = state.cached_kv_max.lock() {
                *guard = None;
            }
            if let Ok(mut guard) = state.cached_ggml_q8_1.lock() {
                *guard = None;
            }
            if let Ok(mut guard) = state.cached_ggml_f32_act.lock() {
                *guard = None;
            }
        }
        self.sync_tensor_store_stats();
    }

    fn record_host_output_readback(&mut self, bytes: u64) {
        self.stats.device_to_host_output_bytes_last_run = self
            .stats
            .device_to_host_output_bytes_last_run
            .saturating_add(bytes);
    }

    fn validate_device_input(
        &self,
        expected_desc: &TensorDesc,
        expected_bytes: u64,
        handle: &DeviceTensorId,
    ) -> Result<(), ExecError> {
        self.tensor_store.validate_handle(
            handle,
            Some(expected_desc),
            Some(expected_bytes),
            "device_input",
        )
    }

    fn copy_device_input(
        &mut self,
        slice: &ArenaSlice,
        expected_desc: &TensorDesc,
        handle: &DeviceTensorId,
    ) -> Result<(), ExecError> {
        let (off, len) = slice_bounds(slice, "copy_device_input")?;
        if let Some(host_bytes) = self
            .tensor_store
            .read_host_ram_tier(handle, expected_desc)?
        {
            if host_bytes.len() != len {
                return Err(ExecError::ByteLengthMismatch {
                    context: "copy_device_input(host_ram_tier)".to_owned(),
                    expected: len,
                    actual: host_bytes.len(),
                });
            }
            self.tensor_store.touch_handle(handle);
            #[cfg(feature = "cuda")]
            if self.engine.is_cuda() {
                if len > 0 {
                    let cuda = self.engine.cuda_inner().map_err(|e| {
                        map_strassen_err("copy_device_input_host_ram", len as u64, e)
                    })?;
                    let arena = self
                        .cuda_state
                        .as_ref()
                        .and_then(|s| s.arena.as_ref())
                        .ok_or_else(|| ExecError::Backend {
                            context: "copy_device_input(host_ram_tier)".to_owned(),
                            detail: "CUDA arena not allocated".to_owned(),
                        })?;
                    arena
                        .upload_at_sync(off, &host_bytes, cuda.compute_stream())
                        .map_err(|e| {
                            map_strassen_err("copy_device_input_host_ram", len as u64, e)
                        })?;
                }
                self.stats.host_to_device_input_bytes_last_run = self
                    .stats
                    .host_to_device_input_bytes_last_run
                    .saturating_add(len as u64);
                self.sync_tensor_store_stats();
                return Ok(());
            }
            let dst = self
                .cpu_arena
                .get_mut(off..off + len)
                .ok_or_else(|| ExecError::Backend {
                    context: "copy_device_input(host_ram_tier)".to_owned(),
                    detail: "slice out of arena bounds".to_owned(),
                })?;
            dst.copy_from_slice(&host_bytes);
            self.stats.host_to_device_input_bytes_last_run = self
                .stats
                .host_to_device_input_bytes_last_run
                .saturating_add(len as u64);
            self.sync_tensor_store_stats();
            return Ok(());
        }
        self.tensor_store.touch_handle(handle);
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("copy_device_input", len as u64, e))?;
            let dst_ptr = if len == 0 {
                0
            } else {
                cuda_arena_ptr(self.cuda_state.as_ref(), off, "copy_device_input")?
            };
            let dtod =
                self.tensor_store
                    .copy_to_cuda_arena(cuda, handle, expected_desc, dst_ptr, len)?;
            self.stats.device_to_device_bytes_last_run = self
                .stats
                .device_to_device_bytes_last_run
                .saturating_add(dtod);
            self.sync_tensor_store_stats();
            return Ok(());
        }
        let bytes = self.tensor_store.read_cpu_resident(handle, expected_desc)?;
        if bytes.len() != len {
            return Err(ExecError::ByteLengthMismatch {
                context: "copy_device_input".to_owned(),
                expected: len,
                actual: bytes.len(),
            });
        }
        let dst = self
            .cpu_arena
            .get_mut(off..off + len)
            .ok_or_else(|| ExecError::Backend {
                context: "copy_device_input".to_owned(),
                detail: "slice out of arena bounds".to_owned(),
            })?;
        dst.copy_from_slice(&bytes);
        self.stats.device_to_device_bytes_last_run = self
            .stats
            .device_to_device_bytes_last_run
            .saturating_add(len as u64);
        self.sync_tensor_store_stats();
        Ok(())
    }

    fn bind_direct_device_input(
        &mut self,
        val_id: ValId,
        slice: &ArenaSlice,
        expected_desc: &TensorDesc,
        handle: &DeviceTensorId,
    ) -> Result<(), ExecError> {
        #[cfg(not(feature = "cuda"))]
        let _ = val_id;
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda()
            && self
                .tensor_store
                .read_host_ram_tier(handle, expected_desc)?
                .is_none()
        {
            let (_off, len) = slice_bounds(slice, "bind_direct_device_input")?;
            self.tensor_store.touch_handle(handle);
            let ptr = self
                .tensor_store
                .cuda_device_ptr(handle, expected_desc, len)?;
            let state = self.cuda_state.as_mut().ok_or_else(|| ExecError::Backend {
                context: "bind_direct_device_input".to_owned(),
                detail: "CUDA state not initialized".to_owned(),
            })?;
            state.direct_device_input_ptrs.insert(val_id, ptr);
            self.sync_tensor_store_stats();
            return Ok(());
        }
        self.copy_device_input(slice, expected_desc, handle)
    }

    fn retain_device_output(
        &mut self,
        val_id: ValId,
        slice: &ArenaSlice,
        desc: &TensorDesc,
    ) -> Result<DeviceTensorId, ExecError> {
        let (off, len) = slice_bounds(slice, "retain_device_output")?;
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let cuda = self
                .engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("retain_device_output", len as u64, e))?;
            let (buf, expected_len) = self
                .cuda_state
                .as_mut()
                .and_then(|s| s.prepared_outputs.remove(&val_id))
                .ok_or(ExecError::UnplannedAllocation { count: 1 })?;
            if expected_len != len as u64 {
                return Err(ExecError::ByteLengthMismatch {
                    context: format!("retain_device_output({val_id})"),
                    expected: usize::try_from(expected_len).unwrap_or(usize::MAX),
                    actual: len,
                });
            }
            if len > 0 {
                let src_ptr =
                    cuda_arena_ptr(self.cuda_state.as_ref(), off, "retain_device_output")?;
                // Asynchronous DtoD stays ordered on compute_stream (no per-output host sync!).
                cuda.dtod_async(buf.ptr(), src_ptr, len)
                    .map_err(|e| map_strassen_err("retain_device_output_dtod", len as u64, e))?;
            }
            let handle = self
                .tensor_store
                .insert_cuda_device(desc.clone(), buf, len as u64)?;
            self.stats.device_to_device_bytes_last_run = self
                .stats
                .device_to_device_bytes_last_run
                .saturating_add(len as u64);
            self.sync_tensor_store_stats();
            return Ok(handle);
        }
        let mut buf = self
            .cpu_prepared_outputs
            .remove(&val_id)
            .ok_or(ExecError::UnplannedAllocation { count: 1 })?;
        if buf.len() != len {
            return Err(ExecError::ByteLengthMismatch {
                context: format!("retain_device_output({val_id})"),
                expected: buf.len(),
                actual: len,
            });
        }
        let src = self
            .cpu_arena
            .get(off..off + len)
            .ok_or_else(|| ExecError::Backend {
                context: "retain_device_output".to_owned(),
                detail: "slice out of arena bounds".to_owned(),
            })?;
        buf.copy_from_slice(src);
        let handle = self.tensor_store.insert_cpu_resident(desc.clone(), buf)?;
        self.stats.device_to_device_bytes_last_run = self
            .stats
            .device_to_device_bytes_last_run
            .saturating_add(len as u64);
        self.sync_tensor_store_stats();
        Ok(handle)
    }

    fn retain_device_tensor(&mut self, handle: &DeviceTensorId) -> Result<usize, ExecError> {
        self.tensor_store.retain_tensor(handle)
    }

    fn release_device_tensor(&mut self, handle: &DeviceTensorId) -> Result<usize, ExecError> {
        let remaining = self.tensor_store.release_tensor(handle)?;
        self.sync_tensor_store_stats();
        Ok(remaining)
    }

    fn readback_device_tensor(&mut self, handle: &DeviceTensorId) -> Result<Vec<u8>, ExecError> {
        let (out, was_resident) = {
            #[cfg(feature = "cuda")]
            if self.engine.is_cuda() {
                let exec_engine = Arc::clone(&self.engine);
                let cuda = exec_engine
                    .cuda_inner()
                    .map_err(|e| map_strassen_err("readback_tensor", handle.byte_len(), e))?;
                cuda.bind_thread_context()
                    .map_err(|e| map_strassen_err("readback_tensor_ctx", 0, e))?;
                let _exec_guard = cuda.lock_exec_stream();
                self.tensor_store.readback_cuda(cuda, handle)?
            } else {
                self.tensor_store.readback_cpu(handle)?
            }
            #[cfg(not(feature = "cuda"))]
            {
                self.tensor_store.readback_cpu(handle)?
            }
        };
        if was_resident {
            self.stats.device_to_host_output_bytes_last_run = self
                .stats
                .device_to_host_output_bytes_last_run
                .saturating_add(out.len() as u64);
        }
        Ok(out)
    }

    fn import_device_tensor(
        &mut self,
        desc: TensorDesc,
        bytes: &[u8],
    ) -> Result<DeviceTensorId, ExecError> {
        let declared = desc
            .byte_len()
            .map_err(|e| ExecError::InvalidTensorBinding {
                context: "import_tensor".to_owned(),
                detail: e.to_string(),
            })?;
        if bytes.len() as u64 != declared {
            return Err(ExecError::ByteLengthMismatch {
                context: "import_tensor".to_owned(),
                expected: usize::try_from(declared).unwrap_or(usize::MAX),
                actual: bytes.len(),
            });
        }
        // Q1 Option-B: if an active GPU cap is set and this persistent request tensor exceeds it
        // (or resident persistent tensors + this tensor would exceed it), store/evict cleanly
        // into the planner-owned, PinnedHostBudget-charged host-RAM tier (zero disk I/O).
        let cap = self.config.oom_limit_bytes.or_else(|| {
            self.engine
                .is_cuda()
                .then(|| self.engine.vram_budget_bytes())
                .filter(|&b| b > 0)
        });
        if let Some(limit) = cap {
            if declared > limit {
                let handle = self
                    .tensor_store
                    .insert_host_ram_tier(desc, bytes.to_vec())?;
                self.stats.host_ram_evictions_total =
                    self.stats.host_ram_evictions_total.saturating_add(1);
                self.stats.host_ram_evicted_bytes_total = self
                    .stats
                    .host_ram_evicted_bytes_total
                    .saturating_add(declared);
                self.sync_tensor_store_stats();
                return Ok(handle);
            }
            if self
                .tensor_store
                .resident_tensor_bytes()
                .saturating_add(declared)
                > limit
            {
                self.enforce_persistent_host_ram_tier(0, declared, &BTreeSet::new())?;
            }
        }
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let exec_engine = Arc::clone(&self.engine);
            let cuda = exec_engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("import_tensor", declared, e))?;
            cuda.bind_thread_context()
                .map_err(|e| map_strassen_err("import_tensor_ctx", 0, e))?;
            let _exec_guard = cuda.lock_exec_stream();
            let alloc_len = if bytes.is_empty() {
                0
            } else {
                bytes.len().max(256)
            };
            match DeviceBuf::alloc_on_stream(
                cuda.driver_arc(),
                cuda.device(),
                alloc_len,
                cuda.compute_stream(),
            ) {
                Ok(buf) => {
                    if !bytes.is_empty() {
                        const IMPORT_STAGING_CAP: usize = 64 * 1024;
                        let mut uploaded_async = false;
                        if bytes.len() <= 4096 {
                            let state = self.cuda_state.get_or_insert_with(CudaExecState::new);
                            if state.import_staging.is_none()
                                && let Ok(pinned) = PinnedHostBuf::alloc_zeroed(
                                    cuda.driver_arc(),
                                    IMPORT_STAGING_CAP,
                                )
                            {
                                state.import_staging = Some(pinned);
                            }
                            if state
                                .import_staging
                                .as_ref()
                                .is_some_and(|p| state.import_staging_cursor + bytes.len() > p.len())
                                && cuda.sync_compute_stream().is_ok()
                            {
                                state.import_staging_cursor = 0;
                            }
                            let cursor = state.import_staging_cursor;
                            if let Some(pinned) = state.import_staging.as_mut()
                                && cursor.saturating_add(bytes.len()) <= pinned.len()
                            {
                                pinned.as_mut_slice()[cursor..cursor + bytes.len()]
                                    .copy_from_slice(bytes);
                                buf.upload_at_from_pinned_async(
                                    0,
                                    pinned,
                                    cursor,
                                    bytes.len(),
                                    cuda.compute_stream(),
                                )
                                .map_err(|e| {
                                    map_strassen_err("import_tensor_h2d_async", declared, e)
                                })?;
                                state.import_staging_cursor =
                                    cursor.saturating_add(bytes.len()).next_multiple_of(16);
                                uploaded_async = true;
                            }
                        }
                        if !uploaded_async {
                            buf.upload_sync(bytes, cuda.compute_stream())
                                .map_err(|e| map_strassen_err("import_tensor_h2d", declared, e))?;
                        }
                    }
                    let handle = self.tensor_store.insert_cuda_device(desc, buf, declared)?;
                    self.stats.total_device_allocations =
                        self.stats.total_device_allocations.saturating_add(1);
                    self.stats.host_to_device_input_bytes_last_run = self
                        .stats
                        .host_to_device_input_bytes_last_run
                        .saturating_add(declared);
                    self.sync_tensor_store_stats();
                    return Ok(handle);
                }
                Err(Error::OutOfMemory(_)) | Err(Error::ForeignMemoryPressure { .. }) => {
                    let handle = self
                        .tensor_store
                        .insert_host_ram_tier(desc, bytes.to_vec())?;
                    self.stats.host_ram_evictions_total =
                        self.stats.host_ram_evictions_total.saturating_add(1);
                    self.stats.host_ram_evicted_bytes_total = self
                        .stats
                        .host_ram_evicted_bytes_total
                        .saturating_add(declared);
                    self.sync_tensor_store_stats();
                    return Ok(handle);
                }
                Err(e) => return Err(map_strassen_err("import_tensor_alloc", alloc_len as u64, e)),
            }
        }
        let handle = self
            .tensor_store
            .insert_cpu_resident(desc, bytes.to_vec())?;
        self.stats.host_to_device_input_bytes_last_run = self
            .stats
            .host_to_device_input_bytes_last_run
            .saturating_add(declared);
        self.sync_tensor_store_stats();
        Ok(handle)
    }

    fn execute_bound_plan(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
        build_ordered: bool,
        allow_graph_capture: bool,
    ) -> Result<BoundExecOutput, ExecError> {
        self.execute_bound_plan_dispatch(
            graph,
            plan,
            inputs,
            output_bindings,
            build_ordered,
            allow_graph_capture,
        )
    }
}

impl LiveExecBackend {
    /// Allocate a zero-initialized resident device tensor directly on GPU (`cuMemsetD8Async`)
    /// without allocating host zeros or counting H2D PCIe traffic (`cr-445`).
    pub fn alloc_zeroed_tensor(&mut self, desc: TensorDesc) -> Result<DeviceTensorId, ExecError> {
        self.check_cuda_required("alloc_zeroed_tensor")?;
        let declared = desc
            .byte_len()
            .map_err(|e| ExecError::InvalidTensorBinding {
                context: "alloc_zeroed_tensor".to_owned(),
                detail: e.to_string(),
            })?;
        let byte_len = usize::try_from(declared).map_err(|_| ExecError::InvalidTensorBinding {
            context: "alloc_zeroed_tensor".to_owned(),
            detail: "byte length overflows usize".to_owned(),
        })?;
        if let Some(limit) = self.config.oom_limit_bytes {
            if declared > limit {
                let handle = self
                    .tensor_store
                    .insert_host_ram_tier(desc, vec![0u8; byte_len])?;
                self.stats.host_ram_evictions_total =
                    self.stats.host_ram_evictions_total.saturating_add(1);
                self.stats.host_ram_evicted_bytes_total = self
                    .stats
                    .host_ram_evicted_bytes_total
                    .saturating_add(declared);
                self.sync_tensor_store_stats();
                return Ok(handle);
            }
            if self
                .tensor_store
                .resident_tensor_bytes()
                .saturating_add(declared)
                > limit
            {
                self.enforce_persistent_host_ram_tier(0, declared, &BTreeSet::new())?;
            }
        }
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let exec_engine = Arc::clone(&self.engine);
            let cuda = exec_engine
                .cuda_inner()
                .map_err(|e| map_strassen_err("alloc_zeroed_tensor", declared, e))?;
            cuda.bind_thread_context()
                .map_err(|e| map_strassen_err("alloc_zeroed_tensor_ctx", 0, e))?;
            let _exec_guard = cuda.lock_exec_stream();
            let alloc_len = if byte_len == 0 { 0 } else { byte_len.max(256) };
            match DeviceBuf::alloc_on_stream(
                cuda.driver_arc(),
                cuda.device(),
                alloc_len,
                cuda.compute_stream(),
            ) {
                Ok(buf) => {
                    if byte_len > 0 {
                        cuda.driver_arc()
                            .memset_d8_on_stream(buf.ptr(), 0, byte_len, cuda.compute_stream())
                            .map_err(|e| {
                                map_strassen_err("alloc_zeroed_tensor_memset", declared, e)
                            })?;
                    }
                    let handle = self.tensor_store.insert_cuda_device(desc, buf, declared)?;
                    self.stats.total_device_allocations =
                        self.stats.total_device_allocations.saturating_add(1);
                    self.sync_tensor_store_stats();
                    return Ok(handle);
                }
                Err(Error::OutOfMemory(_)) | Err(Error::ForeignMemoryPressure { .. }) => {
                    let handle = self
                        .tensor_store
                        .insert_host_ram_tier(desc, vec![0u8; byte_len])?;
                    self.stats.host_ram_evictions_total =
                        self.stats.host_ram_evictions_total.saturating_add(1);
                    self.stats.host_ram_evicted_bytes_total = self
                        .stats
                        .host_ram_evicted_bytes_total
                        .saturating_add(declared);
                    self.sync_tensor_store_stats();
                    return Ok(handle);
                }
                Err(e) => {
                    return Err(map_strassen_err(
                        "alloc_zeroed_tensor_alloc",
                        alloc_len as u64,
                        e,
                    ));
                }
            }
        }
        let handle = self
            .tensor_store
            .insert_cpu_resident(desc, vec![0u8; byte_len])?;
        self.sync_tensor_store_stats();
        Ok(handle)
    }

    fn drain_ephemeral_internal(&mut self, clear_pinned: bool) {
        self.declined_captures.clear();
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            if let Ok(cuda) = self.engine.cuda_inner() {
                let _ = cuda.bind_thread_context();
            }
            if let Some(state) = self.cuda_state.as_mut()
                && let Some(mut ring) = state.dma_ring.take()
            {
                let _ = ring.drain();
            }
            let _ = self.engine.sync_compute();
            let _ = self.engine.sync_copy();
            if let Some(state) = self.cuda_state.as_mut() {
                state.import_staging_cursor = 0;
            }
            if let Some(state) = self.cuda_state.as_mut() {
                retire_graphs(&self.engine, state, true);
                state.prepared_exec_generation =
                    state.prepared_exec_generation.wrapping_add(1).max(1);
                state.last_residency_mode = None;
                state.events.clear();
                state.staged.clear();
                state.prepared_outputs.clear();
                state.alloc_witness = None;
                state.arena = None;
                state.quant_act_scratch = None;
                state.kv_meta_scratch = None;
                state.fused_out_scratch = None;
                state.scratch_val_ptrs.clear();
                if let Ok(mut guard) = state.cached_kv_max.lock() {
                    *guard = None;
                }
                if let Ok(mut guard) = state.cached_ggml_q8_1.lock() {
                    *guard = None;
                }
                if let Ok(mut guard) = state.cached_ggml_f32_act.lock() {
                    *guard = None;
                }
                if clear_pinned {
                    state.pinned.clear();
                    state.pinned_epoch = state.pinned_epoch.wrapping_add(1);
                    state.warm_graph_fast_path = None;
                }
            }
        }
        // PG Ulysses workspaces belong to the distributed gang, not a single backend's
        // ephemeral arena; release them here ONLY if the communicator is already poisoned.
        if let Some(pg) = &self.dist
            && pg.is_poisoned()
        {
            pg.clear_workspaces();
        }
        self.cpu_arena.clear();
        self.cpu_prepared_outputs.clear();
        self.cpu_staged.clear();
        if clear_pinned {
            self.cpu_pinned.clear();
        }
        self.cpu_ready_events.clear();
        self.cpu_free_events.clear();
        self.cost_tracker.clear_in_flight();
        self.inject_oom_once_at_node = None;
        self.stats.resident_pinned_bytes = self.resident_pinned_bytes();
        self.stats.captured_graph_count = 0;
        self.stats.drain_count = self.stats.drain_count.saturating_add(1);
    }
}

fn slice_bounds(slice: &ArenaSlice, ctx: &str) -> Result<(usize, usize), ExecError> {
    let off = usize::try_from(slice.offset).map_err(|_| ExecError::Backend {
        context: ctx.to_owned(),
        detail: "slice offset exceeds usize".to_owned(),
    })?;
    let len = usize::try_from(slice.len).map_err(|_| ExecError::Backend {
        context: ctx.to_owned(),
        detail: "slice len exceeds usize".to_owned(),
    })?;
    Ok((off, len))
}

#[cfg(feature = "cuda")]
fn cuda_arena_ptr(
    state: Option<&CudaExecState>,
    off: usize,
    ctx: &str,
) -> Result<CuDevicePtr, ExecError> {
    let arena = state
        .and_then(|s| s.arena.as_ref())
        .ok_or_else(|| ExecError::Backend {
            context: ctx.to_owned(),
            detail: "CUDA arena not allocated".to_owned(),
        })?;
    arena.ptr_at(off).map_err(|e| map_strassen_err(ctx, 0, e))
}

// ============================================================================
// CUDA Prepare + Per-Op Kernel Dispatch (`--features cuda`, zero `unsafe`)
// ============================================================================

/// One planned slice serves a BF16 conv2d either way it runs: cuDNN's NHWC scratch then its
/// workspace (`cudnn = Some((scratch, workspace))` when cuDNN takes the shape), or two aligned
/// halves of at least `im2col_half` for the im2col + cuBLASLt fallback.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn bf16_conv2d_workspace_bytes(cudnn: Option<(usize, usize)>, im2col_half: usize) -> usize {
    let cudnn = cudnn.map_or(0, |(scratch, ws)| scratch.next_multiple_of(256) + ws);
    cudnn.max(2 * im2col_half.next_multiple_of(256))
}

/// `(offset, bytes)` of cuDNN's scratch and workspace inside a planned slice of `len` bytes.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn bf16_conv2d_cudnn_spans(
    (scratch, ws): (usize, usize),
    len: usize,
) -> Option<((usize, usize), (usize, usize))> {
    let at = scratch.next_multiple_of(256);
    (at + ws <= len).then_some(((0, at), (at, len - at)))
}

/// `(offset, bytes)` of the im2col and output halves of a planned slice of `len` bytes.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn conv2d_im2col_halves(len: usize) -> ((usize, usize), (usize, usize)) {
    let half = (len / 2) & !255;
    ((0, half), (half, len - half))
}

#[cfg(test)]
mod workspace_query_tests {
    use super::*;
    use crate::author::{MemoryWeightResolver, Net, compile_plan_for};
    use crate::exec::planner::{HardwareBudget, compile_plan_ladder_prepared};
    use crate::kernels::SmArch;

    /// #5314: planning asks the backend to prepare vendor workspaces instead of guessing them.
    #[test]
    fn planning_asks_the_backend_for_prepared_workspaces() {
        let mut r = MemoryWeightResolver::new();
        r.insert_bf16("model", "proj.weight", vec![16, 16]).unwrap();
        let x = TensorDesc::contiguous(vec![4, 16], DType::Bf16);
        let g = Net::record(&[("x", x)], &r, |net, x| net.linear("proj", x[0], 16)).unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 64 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        compile_plan_for(&g, &backend, &budget).expect("CpuRef kernels need no prepared workspace");

        // An sm_120 cuBLASLt linear does; a backend that cannot measure it refuses.
        let mut asked = Vec::new();
        let err = compile_plan_ladder_prepared(&g, ExecTarget::Sm120, &budget, |node, choice| {
            asked.push(choice.workspace_query.clone());
            backend.workspace_bytes(&g, node, choice)
        })
        .expect_err("no device to measure on");
        assert!(matches!(err, PlanError::WorkspaceUnresolved { .. }));
        assert_eq!(
            asked,
            vec![Some("cublasLtMatmulAlgoGetHeuristic".to_owned())]
        );
    }

    /// The prepare-time size of a BF16 conv2d workspace holds whichever way the arm runs: cuDNN's
    /// aligned scratch and workspace, or both im2col halves, without allocating at run time.
    #[test]
    fn bf16_conv2d_workspace_fits_cudnn_and_the_im2col_fallback() {
        for cudnn in [
            None,
            Some((0, 4096)),
            Some((3000, 1 << 20)),
            Some((1 << 22, 100)),
        ] {
            for half in [1, 255, 256, 70_000, 3 << 20] {
                let len = bf16_conv2d_workspace_bytes(cudnn, half);
                let ((col_at, col), (out_at, out)) = conv2d_im2col_halves(len);
                assert!(col_at == 0 && out_at == col && col >= half && out >= half);
                assert_eq!(out_at % 256, 0);
                if let Some(need) = cudnn {
                    let ((_, s), (ws_at, ws)) = bf16_conv2d_cudnn_spans(need, len).unwrap();
                    assert!(s >= need.0 && ws >= need.1 && ws_at == s && ws_at + ws == len);
                    assert_eq!(ws_at % 256, 0);
                }
            }
        }
        assert_eq!(bf16_conv2d_cudnn_spans((300, 1000), 1279), None);
    }
}

#[cfg(feature = "cuda")]
impl LiveExecBackend {
    /// Answer `choice.workspace_query` by building the vendor plan for `node`'s shapes now, so
    /// the plan records the exact workspace and nothing is compiled while running (D18).
    fn cuda_workspace_bytes(
        &self,
        graph: &OpGraph,
        node: &OpNode,
        choice: &KernelChoice,
    ) -> Result<u64, PlanError> {
        let query = choice.workspace_query.as_deref().unwrap_or_default();
        let refuse = |detail: String| {
            PlanError::InvalidGraph(format!(
                "workspace query `{query}` for node '{}' ({}): {detail}",
                node.name, choice.kernel_id
            ))
        };
        let cuda = self
            .engine
            .cuda_inner()
            .map_err(|e| refuse(e.to_string()))?;
        let input = |i: usize, rank: usize| {
            node.inputs
                .get(i)
                .and_then(|&v| graph.value_desc(v))
                .filter(|d| d.shape.len() >= rank)
                .ok_or_else(|| refuse(format!("input {i} is not rank {rank}")))
        };
        let as_i32 = |v: usize| i32::try_from(v).map_err(|_| refuse(format!("{v} exceeds i32")));
        let bytes = match (query, &node.op) {
            (
                "cublasLtMatmulAlgoGetHeuristic",
                OpKind::Linear {
                    in_features,
                    out_features,
                    ..
                },
            ) => {
                let x = input(0, 1)?;
                let rows = x.numel().map_err(|e| refuse(e.to_string()))? / (*in_features).max(1);
                cuda.cublas().linear_plan_workspace_bytes(
                    x.dtype,
                    rows,
                    *out_features,
                    *in_features,
                    cuda.cublas_workspace().bytes(),
                )
            }
            // The arm writes the modulated input into the planned slice, then runs the cuBLASLt
            // GEMM (plan built here) with the engine workspace.
            (
                "cublasLtMatmulAlgoGetHeuristic",
                OpKind::ModulateLinear {
                    in_features,
                    out_features,
                    zero_centered,
                    ..
                },
            ) => {
                let x = input(0, 1)?;
                let scale_idx = if node.inputs.len() == 2 { 1 } else { 2 };
                let scale = input(scale_idx, 1)?;
                let shift_dt = (node.inputs.len() == 3)
                    .then(|| input(1, 1).ok().map(|d| d.dtype))
                    .flatten();
                let rows = x.numel().map_err(|e| refuse(e.to_string()))? / (*in_features).max(1);
                let x_bytes = x
                    .byte_len()
                    .map_err(|e| refuse(e.to_string()))?
                    .checked_next_multiple_of(256)
                    .ok_or_else(|| refuse("modulate_linear x_bytes overflow".to_owned()))?;
                let mod_ws = modulate_f32_workspace_bytes(x, scale, shift_dt, *zero_centered)
                    .map_err(refuse)?;
                cuda.cublas()
                    .linear_plan_workspace_bytes(
                        x.dtype,
                        rows,
                        *out_features,
                        *in_features,
                        cuda.cublas_workspace().bytes(),
                    )
                    .and_then(|_| {
                        x_bytes.checked_add(mod_ws).ok_or_else(|| {
                            Error::Config("modulate_linear workspace overflow".into())
                        })
                    })
            }
            ("modulate_workspace_bytes", OpKind::Modulate { zero_centered, .. }) => {
                let x = input(0, 1)?;
                let scale_idx = if node.inputs.len() == 2 { 1 } else { 2 };
                let scale = input(scale_idx, 1)?;
                let shift_dt = (node.inputs.len() == 3)
                    .then(|| input(1, 1).ok().map(|d| d.dtype))
                    .flatten();
                modulate_f32_workspace_bytes(x, scale, shift_dt, *zero_centered)
                    .map_err(Error::Config)
            }
            (
                "modulate_linear_int8_workspace_bytes",
                OpKind::ModulateLinear { in_features, .. },
            ) => {
                let x = input(0, 1)?;
                let rows = x.numel().map_err(|e| refuse(e.to_string()))? / (*in_features).max(1);
                let q_bytes = (rows as u64)
                    .checked_mul(*in_features as u64)
                    .and_then(|v| v.checked_next_multiple_of(256))
                    .ok_or_else(|| refuse("int8 modulate_linear q_act size overflow".to_owned()))?;
                let scales_bytes = (rows as u64)
                    .checked_mul(4)
                    .and_then(|v| v.checked_next_multiple_of(256))
                    .ok_or_else(|| refuse("int8 modulate_linear scale size overflow".to_owned()))?;
                let total = q_bytes
                    .checked_add(scales_bytes)
                    .ok_or_else(|| refuse("int8 modulate_linear workspace overflow".to_owned()))?;
                Ok(total)
            }
            // The quantized activation `quantize_int8_hadamard` / `quantize_fp8_rowwise` writes.
            (
                "quantize_int8_hadamard" | "quantize_fp8_rowwise",
                OpKind::Linear { in_features, .. },
            ) => {
                let rows = input(0, 1)?.numel().map_err(|e| refuse(e.to_string()))?
                    / (*in_features).max(1);
                act_quant_layout(rows, *in_features)
                    .map(|(_, total)| total)
                    .ok_or_else(|| Error::Config("quantized activation size overflows".into()))
            }
            (
                "ggml_linear_workspace_bytes",
                OpKind::Linear {
                    in_features,
                    out_features,
                    weight,
                    bias,
                },
            ) => {
                let x = input(0, 1)?;
                let rows = x.numel().map_err(|e| refuse(e.to_string()))? / (*in_features).max(1);
                ggml_linear_ws_layout(
                    cuda,
                    weight.encoding,
                    bias.as_ref().map(|b| b.encoding),
                    x.dtype,
                    rows,
                    *out_features,
                    *in_features,
                )
                .map(|layout| layout.total_bytes)
            }
            (
                "ggml_embedding_workspace_bytes",
                OpKind::Embedding { embed_dim, .. },
            ) => {
                let ids = input(0, 1)?;
                let out = node
                    .outputs
                    .first()
                    .and_then(|&v| graph.value_desc(v))
                    .ok_or_else(|| refuse("ggml embedding missing output desc".to_owned()))?;
                if out.dtype == DType::F32 {
                    Ok(0)
                } else {
                    let n_ids = ids.numel().map_err(|e| refuse(e.to_string()))?;
                    (n_ids as u64)
                        .checked_mul(*embed_dim as u64)
                        .and_then(|v| v.checked_mul(4))
                        .and_then(|v| v.checked_next_multiple_of(256))
                        .ok_or_else(|| Error::Config("ggml embedding workspace overflow".into()))
                }
            }
            ("gate_residual_workspace_bytes", OpKind::GateResidual { mode }) => {
                let x = input(0, 1)?;
                let g = input(2, 1)?;
                let dim = *x
                    .shape
                    .last()
                    .ok_or_else(|| refuse("gate_residual input is rank 0".to_owned()))?;
                let x_numel = x.numel().map_err(|e| refuse(e.to_string()))?;
                let g_numel = g.numel().map_err(|e| refuse(e.to_string()))?;
                let is_scalar = g_numel == 1 && dim > 1;
                let g_rows = if is_scalar { 1 } else { g_numel / dim.max(1) };
                if matches!(x.dtype, DType::Bf16 | DType::Fp16)
                    && g.dtype == x.dtype
                    && !is_scalar
                    && *mode != GateMode::Sigmoid
                {
                    Ok(0)
                } else if matches!(x.dtype, DType::Bf16 | DType::Fp16)
                    && !is_scalar
                    && g_rows <= 64
                    && *mode != GateMode::Tanh
                {
                    (g_numel as u64)
                        .checked_mul(4)
                        .and_then(|v| v.checked_next_multiple_of(256))
                        .ok_or_else(|| Error::Config("gate_residual workspace overflow".into()))
                } else {
                    let x_f32 = (x_numel as u64)
                        .checked_mul(4)
                        .and_then(|v| v.checked_next_multiple_of(256))
                        .ok_or_else(|| refuse("gate_residual workspace overflow".to_owned()))?;
                    let g_f32 = (g_numel as u64)
                        .checked_mul(4)
                        .and_then(|v| v.checked_next_multiple_of(256))
                        .ok_or_else(|| refuse("gate_residual workspace overflow".to_owned()))?;
                    x_f32
                        .checked_mul(2)
                        .and_then(|v| v.checked_add(g_f32))
                        .ok_or_else(|| Error::Config("gate_residual workspace overflow".into()))
                }
            }
            ("single_head_sdpa_tiled_workspace_bytes", OpKind::Attention(p)) => {
                let (q, k) = (input(0, 4)?, input(1, 4)?);
                let (_, _, esq, esk) = effective_attn_dims(graph, node, p, q, k)?;
                let bq = esq.min(2048);
                let hd = p.head_dim;
                let eb = q.dtype.byte_size();
                let align = |n: usize, mul: usize| -> Result<u64, PlanError> {
                    (n as u64)
                        .checked_mul(mul as u64)
                        .and_then(|v| v.checked_next_multiple_of(256))
                        .ok_or_else(|| {
                            refuse("single_head_sdpa_tiled workspace overflow".to_owned())
                        })
                };
                let q_f32 = align(bq.saturating_mul(hd), 4)?;
                let k_f32 = align(esk.saturating_mul(hd), 4)?;
                let scores_f32 = align(bq.saturating_mul(esk), 4)?;
                let probs_low = align(bq.saturating_mul(esk), eb)?;
                q_f32
                    .checked_add(k_f32)
                    .and_then(|v| v.checked_add(scores_f32))
                    .and_then(|v| v.checked_add(probs_low))
                    .ok_or_else(|| {
                        Error::Config("single_head_sdpa_tiled workspace overflow".into())
                    })
            }
            ("quick_gelu_workspace_bytes", OpKind::QuickGelu) => {
                let x = input(0, 1)?;
                let numel = x.numel().map_err(|e| refuse(e.to_string()))?;
                match x.dtype {
                    DType::Bf16 => Ok(((numel * 2) as u64).next_multiple_of(256)),
                    DType::F32 => Ok(((numel * 4) as u64).next_multiple_of(256)),
                    DType::Fp16 => {
                        let buf = ((numel * 4) as u64).next_multiple_of(256);
                        buf.checked_mul(2)
                            .ok_or_else(|| Error::Config("quick_gelu workspace overflow".into()))
                    }
                    dt => Err(Error::Unsupported(format!("CUDA QuickGelu on {dt}"))),
                }
            }
            ("scale_by_workspace_bytes", OpKind::ScaleBy) => {
                let x = input(0, 1)?;
                let s = input(1, 0)?;
                let numel = x.numel().map_err(|e| refuse(e.to_string()))?;
                if x.dtype == s.dtype {
                    Ok(((numel * x.dtype.byte_size()) as u64).next_multiple_of(256))
                } else {
                    let buf = ((numel * 4) as u64).next_multiple_of(256);
                    buf.checked_mul(2)
                        .ok_or_else(|| Error::Config("scale_by workspace overflow".into()))
                }
            }
            (
                "moe_workspace_bytes",
                OpKind::Moe {
                    experts,
                    in_features,
                    hidden,
                    ..
                },
            ) => {
                let x = input(0, 1)?;
                let numel = x.numel().map_err(|e| refuse(e.to_string()))?;
                let tokens = numel / (*in_features).max(1);
                moe_cuda_workspace_bytes(tokens, *experts, *in_features, *hidden, x.dtype)
                    .map_err(Error::Config)
            }
            ("masked_sdpa_workspace_bytes", OpKind::MaskedAttention { params: p, .. }) => {
                let (q, k) = (input(0, 4)?, input(1, 4)?);
                let (_, _, esq, esk) = effective_attn_dims(graph, node, p, q, k)?;
                masked_sdpa_workspace_bytes_for(esq, esk, p.head_dim, q.dtype)
                    .map_err(Error::Config)
            }
            ("cudnn_sdpa_workspace_bytes", OpKind::Attention(p)) => {
                let (q, k) = (input(0, 4)?, input(1, 4)?);
                let is_f16 = q.dtype == DType::Fp16;
                let (eh, ekh, esq, esk) = effective_attn_dims(graph, node, p, q, k)?;
                let (phys_sq, phys_sk) = effective_attn_phys_dims(graph, node, p, q, k)?;
                if eh != ekh {
                    let b = as_i32(q.shape[0])?;
                    let sq = as_i32(esq)?;
                    let sk = as_i32(esk)?;
                    let h_q = as_i32(eh)?;
                    let h_kv = as_i32(ekh)?;
                    let hd = as_i32(p.head_dim)?;
                    let q_seq = i64::from(as_i32(eh * p.head_dim)?);
                    let kv_seq = i64::from(as_i32(ekh * p.head_dim)?);
                    // Use physical sequence lengths for batch strides so padded/bucketed batch>=2
                    // tensors never read row 1+ from the wrong offset (`review-5400-delta` A3).
                    let q_batch = i64::from(as_i32(phys_sq)?) * q_seq;
                    let kv_batch = i64::from(as_i32(phys_sk)?) * kv_seq;
                    let strides = [
                        q_batch, q_seq, kv_batch, kv_seq, kv_batch, kv_seq, q_batch, q_seq,
                    ];
                    cuda.ops()
                        .sdpa_workspace_bytes(
                            b,
                            h_q,
                            h_kv,
                            sq,
                            sk,
                            hd,
                            strides,
                            p.mask == AttentionMask::Causal,
                            None,
                            is_f16,
                        )
                        .and_then(|opt| {
                            opt.ok_or_else(|| Error::Unsupported("cuDNN GQA SDPA declined".into()))
                        })
                } else {
                    let q_stride = i64::from(as_i32(eh * p.head_dim)?);
                    let kv_stride = i64::from(as_i32(ekh * p.head_dim)?);
                    let b_eff = if q.shape[0] > 1 && (esq != phys_sq || esk != phys_sk) {
                        1
                    } else {
                        as_i32(q.shape[0])?
                    };
                    cuda.ops().cudnn_sdpa_plan_workspace_bytes(
                        is_f16,
                        b_eff,
                        as_i32(eh)?,
                        as_i32(esq)?,
                        as_i32(esk)?,
                        as_i32(p.head_dim)?,
                        q_stride,
                        kv_stride,
                        kv_stride,
                        q_stride,
                        p.mask == AttentionMask::Causal,
                    )
                }
            }
            (
                "kv_attention_workspace_bytes",
                OpKind::KvAttention {
                    heads,
                    kv_heads,
                    head_dim,
                    mask,
                    has_prefix,
                    has_new_kv,
                    has_kv_len,
                    scatter_into_prefix,
                    ..
                },
            ) => {
                let q = input(0, 4)?;
                let batch = q.shape[0];
                let seq_q = q.shape[1];
                let eb = q.dtype.byte_size();
                let (prefix_cap, new_seq) = match (*has_prefix, *has_new_kv) {
                    (true, true) => (input(3, 4)?.shape[1], input(1, 4)?.shape[1]),
                    (true, false) => (input(1, 4)?.shape[1], 0),
                    (false, true) => (0, input(1, 4)?.shape[1]),
                    (false, false) => {
                        return Err(refuse("kv_attention has no kv inputs".to_owned()));
                    }
                };
                let direct_decode = *scatter_into_prefix
                    && *has_prefix
                    && *has_new_kv
                    && *has_kv_len
                    && batch == 1
                    && seq_q == 1
                    && prefix_cap.is_multiple_of(128)
                    && matches!(*head_dim, 64 | 128 | 256)
                    && matches!(q.dtype, DType::Bf16 | DType::Fp16);
                let max_sk = if direct_decode {
                    prefix_cap.max(1)
                } else {
                    prefix_cap.saturating_add(new_seq).max(1)
                };
                let max_sk_128 = max_sk.next_multiple_of(128);
                let cat_half = if *has_prefix && *has_new_kv && !direct_decode {
                    (batch * max_sk_128 * (*kv_heads) * (*head_dim) * eb).next_multiple_of(256)
                        as u64
                } else {
                    0
                };
                let cat_bytes = cat_half.saturating_mul(2);
                let is_f16 = q.dtype == DType::Fp16;
                let fattn_decode_ws = if batch == 1
                    && seq_q == 1
                    && matches!(*head_dim, 64 | 128 | 256)
                    && matches!(q.dtype, DType::Bf16 | DType::Fp16)
                    && let Some(kv_gt) = GgmlType::from_dtype(q.dtype)
                {
                    let kv_f32_b = if direct_decode {
                        ((*kv_heads) * (*head_dim) * 4).next_multiple_of(256) as u64 * 2
                    } else {
                        0
                    };
                    let q_f32_b = ((*heads) * (*head_dim) * 4).next_multiple_of(256) as u64;
                    let mask_f16_b = (max_sk_128 * 2).next_multiple_of(256) as u64;
                    let meta_b = 512u64;
                    let row_b = ((*kv_heads) * (*head_dim) * eb) as i64;
                    let probe = GgmlFattnVecLaunch {
                        q: 0,
                        k: 0,
                        v: 0,
                        mask: Some(256),
                        sinks: None,
                        kv_max: Some(256),
                        dst: 0,
                        workspace: None,
                        workspace_bytes: 0,
                        q_nb1: (*head_dim * 4) as i64,
                        q_nb2: (*head_dim * 4) as i64,
                        q_nb3: (*heads * *head_dim * 4) as i64,
                        k_nb1: row_b,
                        k_nb2: (*head_dim * eb) as i64,
                        k_nb3: (max_sk_128 as i64) * row_b,
                        v_nb1: row_b,
                        v_nb2: (*head_dim * eb) as i64,
                        v_nb3: (max_sk_128 as i64) * row_b,
                        mask_nb1: (max_sk_128 * 2) as i64,
                        mask_nb2: 0,
                        mask_nb3: (max_sk_128 * 2) as i64,
                        scale: 1.0_f32 / (*head_dim as f32).sqrt(),
                        max_bias: 0.0,
                        logit_softcap: 0.0,
                        head_dim: *head_dim as i32,
                        type_k: kv_gt.as_raw(),
                        type_v: kv_gt.as_raw(),
                        n_q: 1,
                        n_head_q: *heads as i32,
                        n_head_kv: *kv_heads as i32,
                        n_seqs: 1,
                        kv_capacity: max_sk_128 as i32,
                        mask_ne1: 1,
                        mask_ne2: 1,
                        mask_ne3: 1,
                        parallel_blocks: 1,
                    };
                    let split_ws = cuda
                        .ops()
                        .ggml_fattn_vec_workspace_bytes(&probe)
                        .map(|w| w.workspace_bytes as u64)
                        .unwrap_or(0)
                        .next_multiple_of(256);
                    kv_f32_b
                        .saturating_add(q_f32_b.saturating_mul(2))
                        .saturating_add(mask_f16_b)
                        .saturating_add(meta_b)
                        .saturating_add(split_ws)
                } else {
                    0
                };
                if direct_decode {
                    return Ok(fattn_decode_ws.max(256));
                }
                let sdpa_ws = if heads != kv_heads {
                    let b_i = as_i32(batch)?;
                    let sq_i = as_i32(seq_q)?;
                    let sk_i = as_i32(max_sk)?;
                    let h_q = as_i32(*heads)?;
                    let h_kv = as_i32(*kv_heads)?;
                    let hd = as_i32(*head_dim)?;
                    let q_seq = i64::from(as_i32(heads * head_dim)?);
                    let kv_seq = i64::from(as_i32(kv_heads * head_dim)?);
                    let q_batch = i64::from(sq_i) * q_seq;
                    let kv_batch = i64::from(sk_i) * kv_seq;
                    let strides = [
                        q_batch, q_seq, kv_batch, kv_seq, kv_batch, kv_seq, q_batch, q_seq,
                    ];
                    cuda.ops()
                        .sdpa_workspace_bytes(
                            b_i,
                            h_q,
                            h_kv,
                            sq_i,
                            sk_i,
                            hd,
                            strides,
                            *mask == AttentionMask::Causal,
                            None,
                            is_f16,
                        )
                        .ok()
                        .flatten()
                        .unwrap_or(0)
                } else {
                    let q_stride = i64::from(as_i32(heads * head_dim)?);
                    let kv_stride = i64::from(as_i32(kv_heads * head_dim)?);
                    cuda.ops()
                        .cudnn_sdpa_plan_workspace_bytes(
                            is_f16,
                            as_i32(batch)?,
                            as_i32(*heads)?,
                            as_i32(seq_q)?,
                            as_i32(max_sk)?,
                            as_i32(*head_dim)?,
                            q_stride,
                            kv_stride,
                            kv_stride,
                            q_stride,
                            *mask == AttentionMask::Causal,
                        )
                        .unwrap_or(0)
                };
                Ok(cat_bytes
                    .saturating_add(sdpa_ws.next_multiple_of(256).max(fattn_decode_ws))
                    .max(256))
            }
            (
                "delta_net_workspace_bytes",
                OpKind::DeltaNet {
                    num_k_heads,
                    num_v_heads,
                    head_dim,
                    has_state_in,
                },
            ) => {
                let q = input(0, 4)?;
                let seq = q.shape[1];
                let qk_b = (seq * (*num_k_heads) * (*head_dim) * 4).next_multiple_of(256) as u64;
                let v_b = (seq * (*num_v_heads) * (*head_dim) * 4).next_multiple_of(256) as u64;
                let gb_b = (seq * (*num_v_heads) * 4).next_multiple_of(256) as u64;
                let zero_state_b = if *has_state_in {
                    0
                } else {
                    ((*num_v_heads) * (*head_dim) * (*head_dim) * 4).next_multiple_of(256) as u64
                };
                let cast_b = if q.dtype == DType::F32 {
                    0
                } else {
                    qk_b.saturating_mul(2)
                        .saturating_add(v_b.saturating_mul(2))
                        .saturating_add(gb_b.saturating_mul(2))
                };
                Ok(cast_b.saturating_add(zero_state_b))
            }
            ("gdn_decay_gate_workspace_bytes", OpKind::GdnDecayGate { .. }) => {
                let alpha = graph
                    .value_desc(node.inputs[0])
                    .ok_or_else(|| refuse("missing gdn_decay_gate alpha input".to_owned()))?;
                if alpha.dtype == DType::F32 {
                    Ok(0)
                } else {
                    let n = alpha
                        .numel()
                        .map_err(|e| refuse(format!("gdn_decay_gate numel: {e}")))?;
                    let buf = (n * 4).next_multiple_of(256) as u64;
                    Ok(buf.saturating_mul(2))
                }
            }
            ("argmax_workspace_bytes", OpKind::Argmax) => {
                let x = input(0, 1)?;
                let vocab = x.numel().map_err(|e| refuse(e.to_string()))?;
                let max_blocks = vocab.div_ceil(2048).clamp(1, 1024);
                let scratch_part = (max_blocks * 4).next_multiple_of(256) as u64;
                let cast_f32 = if x.dtype == DType::F32 {
                    0u64
                } else {
                    ((vocab * 4) as u64).next_multiple_of(256)
                };
                Ok(cast_f32
                    .saturating_add(scratch_part.saturating_mul(2))
                    .max(256))
            }
            ("attention_workspace_bytes", OpKind::Attention(p)) => {
                let (q, k) = (input(0, 4)?, input(1, 4)?);
                let (eh, _, esq, esk) = effective_attn_dims(graph, node, p, q, k)?;
                let (phys_sq, phys_sk) = effective_attn_phys_dims(graph, node, p, q, k)?;
                let b_eff = if q.shape[0] > 1 && (esq != phys_sq || esk != phys_sk) {
                    1
                } else {
                    as_i32(q.shape[0])?
                };
                cuda.ops()
                    .attn_workspace_bytes(
                        b_eff,
                        as_i32(eh)?,
                        as_i32(esq)?,
                        as_i32(esk)?,
                        as_i32(p.head_dim)?,
                        crate::kernels::abi::StrassenAttnDesc::MODE_INT8_DENSE,
                    )
                    .map(|b| b as u64)
            }
            (
                "cudnn_conv2d_workspace_bytes" | "cudnn_conv2d_f16_workspace_bytes",
                OpKind::Conv2d {
                    in_channels,
                    out_channels,
                    kernel,
                    groups,
                    ..
                },
            ) if choice.kernel_id == "cuda_backend::conv2d_f32" => {
                if *groups == *in_channels && *groups == *out_channels && *groups > 1 {
                    return Ok(0);
                }
                // conv_vae `conv2d_f32` splits the slice into equal im2col and output halves.
                let w_out = node
                    .outputs
                    .first()
                    .and_then(|&v| graph.value_desc(v))
                    .and_then(|d| d.shape.get(3).copied())
                    .ok_or_else(|| refuse("output is not NCHW".to_owned()))?;
                let batch = input(0, 4)?.shape[0];
                crate::cuda_ffi::conv2d_f32_im2col_min_scratch_bytes(
                    batch,
                    *in_channels,
                    *out_channels,
                    kernel[0],
                    kernel[1],
                    w_out,
                )
                .map(|(col, out)| 2 * (col.max(out) as u64))
            }
            (
                "cudnn_conv2d_workspace_bytes",
                OpKind::Conv2d {
                    in_channels,
                    out_channels,
                    kernel,
                    stride,
                    padding,
                    groups,
                    ..
                },
            ) if choice.kernel_id == "cudnn_conv2d_bf16" => {
                if *groups == *in_channels && *groups == *out_channels && *groups > 1 {
                    return Ok(0);
                }
                let x = input(0, 4)?;
                let w_out = node
                    .outputs
                    .first()
                    .and_then(|&v| graph.value_desc(v))
                    .and_then(|d| d.shape.get(3).copied())
                    .ok_or_else(|| refuse("output is not NCHW".to_owned()))?;
                let cv = cuda
                    .conv_vae_ops()
                    .ok_or_else(|| refuse("conv_vae sidecar ops are not loaded".to_owned()))?;
                let (b, c_in, c_out) = (x.shape[0], *in_channels, *out_channels);
                let cudnn = cv.conv2d_bf16_cudnn_bytes(
                    b, c_in, x.shape[2], x.shape[3], c_out, *kernel, *stride, *padding,
                );
                crate::cuda_ffi::conv2d_im2col_min_scratch_bytes(
                    b, c_in, c_out, kernel[0], kernel[1], w_out,
                )
                .map(|(col, out)| bf16_conv2d_workspace_bytes(cudnn, col.max(out)) as u64)
            }
            (
                "cudnn_conv2d_workspace_bytes" | "cudnn_conv2d_f16_workspace_bytes",
                OpKind::Conv2d {
                    in_channels,
                    out_channels,
                    kernel,
                    stride,
                    padding,
                    groups,
                    ..
                },
            ) => {
                if *groups == *in_channels && *groups == *out_channels && *groups > 1 {
                    return Ok(0);
                }
                let x = input(0, 4)?;
                cuda.ops()
                    .conv2d_workspace_bytes(
                        as_i32(x.shape[0])?,
                        as_i32(*in_channels)?,
                        as_i32(x.shape[2])?,
                        as_i32(x.shape[3])?,
                        as_i32(*out_channels)?,
                        as_i32(kernel[0])?,
                        as_i32(kernel[1])?,
                        as_i32(stride[0])?,
                        as_i32(stride[1])?,
                        as_i32(padding[0])?,
                        as_i32(padding[1])?,
                        1,
                        1,
                        false,
                        query == "cudnn_conv2d_f16_workspace_bytes",
                    )
                    .and_then(|b| {
                        b.ok_or_else(|| Error::Unsupported("cuDNN conv2d declined".into()))
                    })
            }
            // The arm splits the slice into 256-aligned im2col and output halves; each holds at
            // least one output row strip.
            (
                "deform_conv2d_im2col_bytes",
                OpKind::DeformConv2d {
                    in_channels,
                    out_channels,
                    kernel,
                    ..
                },
            ) => {
                let x = input(0, 4)?;
                let w_out = node
                    .outputs
                    .first()
                    .and_then(|&v| graph.value_desc(v))
                    .and_then(|d| d.shape.get(3).copied())
                    .ok_or_else(|| refuse("output is not NCHW".to_owned()))?;
                let (b, c_in, c_out) = (x.shape[0], *in_channels, *out_channels);
                let strip = match x.dtype {
                    DType::Bf16 => crate::cuda_ffi::conv2d_im2col_min_scratch_bytes(
                        b, c_in, c_out, kernel[0], kernel[1], w_out,
                    ),
                    DType::F32 => crate::cuda_ffi::conv2d_f32_im2col_min_scratch_bytes(
                        b, c_in, c_out, kernel[0], kernel[1], w_out,
                    ),
                    dt => Err(Error::Unsupported(format!("deform_conv2d on {dt}"))),
                };
                strip.and_then(|(col, out)| {
                    col.max(out)
                        .checked_next_multiple_of(256)
                        .and_then(|half| half.checked_mul(2))
                        .map(|bytes| bytes as u64)
                        .ok_or_else(|| Error::Kernel("deform_conv2d workspace overflows".into()))
                })
            }
            _ => return Err(refuse("the CUDA backend has no such query".to_owned())),
        };
        bytes.map_err(|e| refuse(e.to_string()))
    }

    fn prepare_cuda(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        required_pinned: &BTreeMap<WeightKey, WeightRef>,
        slot_max_bytes: &BTreeMap<SlotId, usize>,
    ) -> Result<(), ExecError> {
        bind_cuda_plan_with_ulysses(graph, plan, self.prepared_ulysses_rank)?;
        let required_arena_bytes = arena_reservation(plan)?;
        let slot_bytes = ring_slot_reservations(plan)?;
        for (slot, &need) in slot_max_bytes {
            if slot_bytes.get(slot).is_none_or(|&cap| need > cap) {
                return Err(ExecError::UnplannedAllocation { count: 1 });
            }
        }

        let cuda = self
            .engine
            .cuda_inner()
            .map_err(|e| map_strassen_err("prepare_cuda", plan.peak_total_vram_bytes, e))?;
        // Quantized GEMMs are optional sidecar builds: a missing one is refused before Ready.
        for op in &plan.schedule {
            let ScheduleOp::ComputeNode {
                node_id, kernel_id, ..
            } = op
            else {
                continue;
            };
            let built = match kernel_id.as_str() {
                "gemm_int8_mma" => cuda.ops().has_int8_convrot(),
                "gemm_fp8_tma" => cuda.ops().has_fp8_gemm(),
                "gemm_nvfp4" => cuda.ops().has_nvfp4(),
                "cuda_backend::ggml_q8_0_linear"
                | "cuda_backend::ggml_q4k_linear"
                | "cuda_backend::ggml_q8_0_embedding"
                | "cuda_backend::ggml_q4k_embedding" => cuda.ops().has_ggml(),
                "cuda_backend::argmax" => cuda.ops().has_argmax_f32(),
                _ => {
                    let mixed_rms_norm = graph.node(*node_id).is_some_and(|n| {
                        if let OpKind::RmsNorm {
                            weight: Some(w), ..
                        } = &n.op
                            && let Some(in_desc) =
                                n.inputs.first().and_then(|&v| graph.value_desc(v))
                        {
                            weight_dtype(w).ok() != Some(in_desc.dtype)
                        } else {
                            false
                        }
                    });
                    !mixed_rms_norm || cuda.ops().has_ggml()
                }
            };
            if !built {
                return Err(ExecError::KernelRefused {
                    node: format!("{node_id}"),
                    kernel_id: kernel_id.clone(),
                    detail: "the loaded kernel sidecar does not export it".to_owned(),
                });
            }
        }
        if plan
            .arena
            .kernel_choices
            .iter()
            .any(|c| c.kernel_id == "cuda_backend::modulate_linear_int8")
            && (!cuda.ops().has_fused_rmsnorm_adaln_int8() || !cuda.ops().has_int8_convrot())
        {
            return Err(ExecError::Backend {
                context: "prepare_cuda".to_owned(),
                detail: "cuda_backend::modulate_linear_int8 requires sidecar rms_norm_adaln_quantize_int8 + int8_mma_sync_gemm".to_owned(),
            });
        }
        let driver = cuda.driver_arc();
        let device = cuda.device();
        let context = cuda.context_handle();
        let compute_stream = cuda.compute_stream();
        let copy_stream = cuda.copy_stream();

        let state = self.cuda_state.get_or_insert_with(CudaExecState::new);
        state.prepared_outputs.clear();
        let mut exec_layout_changed = false;
        if state.last_residency_mode != Some(plan.residency_mode) {
            retire_graphs(&self.engine, state, false);
            state.last_residency_mode = Some(plan.residency_mode);
            exec_layout_changed = true;
        }
        let required_keys: BTreeSet<WeightKey> = required_pinned.keys().cloned().collect();
        let missing_bytes: u64 = required_pinned
            .iter()
            .filter(|(k, _)| !state.pinned.contains_key(k))
            .map(|(_, w)| w.bytes)
            .sum();
        let usable_budget_bytes: u64 = self
            .config
            .oom_limit_bytes
            .filter(|&b| b > 0)
            .or_else(|| Some(self.engine.vram_budget_bytes()).filter(|&b| b > 0))
            .or_else(|| self.engine.mem_info().map(|(_, total)| total))
            .unwrap_or(0);
        const CROSS_PLAN_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;
        let cur_arena_bytes = state.arena.as_ref().map_or(0, DeviceBuf::bytes);
        let retained_arena_bytes = cur_arena_bytes.max(required_arena_bytes) as u64;
        // Decouple pinned-weight retention from oversized prior-plan arena retention (`cr-445`):
        // on a 16 GiB card, a large prefill arena should shrink cleanly for decode without
        // forcing pinned weights to be evicted and reloaded between plans/turns!
        let can_retain_pinned = self.retain_pinned_within_budget
            && usable_budget_bytes > 0
            && state
                .pinned
                .total_bytes()
                .saturating_add(missing_bytes)
                .saturating_add(required_arena_bytes as u64)
                .saturating_add(CROSS_PLAN_HEADROOM_BYTES)
                <= usable_budget_bytes;
        let can_retain_cross_plan = can_retain_pinned
            && state
                .pinned
                .total_bytes()
                .saturating_add(missing_bytes)
                .saturating_add(retained_arena_bytes)
                .saturating_add(CROSS_PLAN_HEADROOM_BYTES)
                <= usable_budget_bytes;

        // 1. Hold exactly this plan's reservations (#5331), unless cross-plan retention is enabled
        //    and all pinned weights + missing weights + required arena fit within VRAM budget.
        if !can_retain_pinned && state.pinned.keys_any(|k| !required_keys.contains(k)) {
            cuda.sync_compute_stream()
                .map_err(|e| map_strassen_err("prepare_cuda_evict_sync", 0, e))?;
            let (evicted, freed_bytes) = state.pinned.evict_all_non_required(&required_keys);
            state.pinned_epoch = state.pinned_epoch.wrapping_add(1);
            state.warm_graph_fast_path = None;
            let evicted: BTreeSet<WeightKey> = evicted.into_iter().collect();
            let retired = state.captured_plans.retire_referencing_keys(&evicted);
            if !retired.is_empty() {
                self.engine.destroy_graph_slots(&retired);
            }
            retire_graphs(&self.engine, state, false);
            exec_layout_changed = true;
            self.stats.pinned_weights_evicted_total = self
                .stats
                .pinned_weights_evicted_total
                .saturating_add(evicted.len() as u64);
            self.stats.pinned_bytes_evicted_total = self
                .stats
                .pinned_bytes_evicted_total
                .saturating_add(freed_bytes);
            self.stats.resident_pinned_bytes = state.pinned.total_bytes();
            self.stats.captured_graph_count = state.captured_plans.len() as u64;
        }

        // 2. Back the plan's ActivationArena reservation; keep an existing larger arena when
        //    cross-plan retention fits so captured CUDA Graphs survive stage transitions (#5311).
        let keep_existing_arena = can_retain_cross_plan && cur_arena_bytes >= required_arena_bytes;
        if !keep_existing_arena && cur_arena_bytes != required_arena_bytes {
            cuda.sync_compute_stream()
                .map_err(|e| map_strassen_err("prepare_cuda_arena_sync", 0, e))?;
            retire_graphs(&self.engine, state, true);
            exec_layout_changed = true;
            self.stats.captured_graph_count = 0;
            state.arena = None;
            if required_arena_bytes > 0 {
                let buf = DeviceBuf::alloc_on_stream(
                    Arc::clone(&driver),
                    device,
                    required_arena_bytes,
                    compute_stream,
                )
                .map_err(|e| {
                    map_strassen_err("prepare_cuda_arena", required_arena_bytes as u64, e)
                })?;
                state.arena = Some(buf);
                self.stats.total_device_allocations =
                    self.stats.total_device_allocations.saturating_add(1);
            }
        }

        // 2b. Pre-allocate persistent pinned host staging for scalar H2D & small D2H readback so
        //     steady CUDA Graph decode performs zero `cuMemHostAlloc` calls on the hot path.
        const HOT_STAGING_CAP: usize = 64 * 1024;
        if state.scalar_staging.is_none()
            && let Ok(pinned) = PinnedHostBuf::alloc_zeroed(Arc::clone(&driver), HOT_STAGING_CAP)
        {
            state.scalar_staging = Some(pinned);
        }
        if state.readback_staging.is_none()
            && let Ok(pinned) = PinnedHostBuf::alloc_zeroed(Arc::clone(&driver), HOT_STAGING_CAP)
        {
            state.readback_staging = Some(pinned);
        }

        // 2c. Dedicated non-arena scratch buffers under FullResident:
        //     - `quant_act_scratch`: INT8/FP8 and GGML `block_q8_1` activation quant reuse
        //     - `fused_out_scratch`: fused `[Q|K|V]` / `[Gate|Up]` / F32 SwiGLU `M == 1` outputs
        //     - `kv_meta_scratch`: deduplicated `ggml_set_kv_max` (`mask_f16` + `kv_max`)
        let (required_quant_scratch, required_fused_out, required_kv_meta): (usize, usize, usize) =
            if plan.residency_mode == ResidencyMode::FullResident {
                let mut max_quant: u64 = 0;
                let mut max_fused: u64 = 0;
                let mut max_kv_meta: u64 = 0;
                let mut sibling_out_bytes: BTreeMap<(ValId, WeightEncoding), (u64, u64, usize)> =
                    BTreeMap::new();
                for op in &plan.schedule {
                    let ScheduleOp::ComputeNode {
                        node_id,
                        kernel_id,
                        ..
                    } = op
                    else {
                        continue;
                    };
                    let Some(node) = graph.node(*node_id) else {
                        continue;
                    };
                    match &node.op {
                        OpKind::Linear {
                            in_features,
                            out_features,
                            weight,
                            bias,
                        } => {
                            if let Some(in_desc) =
                                node.inputs.first().and_then(|&v| graph.value_desc(v))
                                && let Ok(numel) = in_desc.numel()
                            {
                                let rows = numel / (*in_features).max(1);
                                if matches!(kernel_id.as_str(), "gemm_int8_mma" | "gemm_fp8_tma")
                                    && let Some((_, need)) = act_quant_layout(rows, *in_features)
                                {
                                    max_quant = max_quant.max(need);
                                } else if matches!(
                                    kernel_id.as_str(),
                                    "cuda_backend::ggml_q8_0_linear"
                                        | "cuda_backend::ggml_q4k_linear"
                                ) && rows <= GGML_MMVQ_MAX_BATCH_SIZE
                                {
                                    let q8_need = ((rows as u64)
                                        .saturating_mul(GgmlType::q8_1_row_bytes(*in_features) as u64))
                                    .next_multiple_of(256);
                                    max_quant = max_quant.max(q8_need);
                                    // Reserve F32 scratch for Pass F3b fused SwiGLU -> ffn_down.
                                    let f32_need = ((rows as u64)
                                        .saturating_mul(*out_features as u64)
                                        .saturating_mul(4))
                                    .next_multiple_of(256);
                                    max_fused = max_fused.max(f32_need);
                                }
                                if rows == 1
                                    && bias.is_none()
                                    && matches!(in_desc.dtype, DType::Bf16 | DType::Fp16)
                                    && matches!(
                                        weight.encoding,
                                        WeightEncoding::Bf16
                                            | WeightEncoding::F16
                                            | WeightEncoding::GgmlQ8_0
                                            | WeightEncoding::GgmlQ4K
                                    )
                                {
                                    let entry = sibling_out_bytes
                                        .entry((node.inputs[0], weight.encoding))
                                        .or_insert((0, 0, 0));
                                    entry.0 = entry
                                        .0
                                        .saturating_add((*out_features * in_desc.dtype.byte_size()) as u64);
                                    entry.1 = entry.1.saturating_add((*out_features * 4) as u64);
                                    entry.2 += 1;
                                }
                            }
                        }
                        OpKind::KvAttention {
                            head_dim,
                            has_prefix: true,
                            has_new_kv: true,
                            has_kv_len: true,
                            scatter_into_prefix: true,
                            ..
                        } => {
                            if let Some(q_desc) =
                                node.inputs.first().and_then(|&v| graph.value_desc(v))
                                && let Some(kp_desc) =
                                    node.inputs.get(3).and_then(|&v| graph.value_desc(v))
                                && q_desc.shape.len() == 4
                                && q_desc.shape[0] == 1
                                && q_desc.shape[1] == 1
                                && matches!(*head_dim, 64 | 128 | 256)
                                && matches!(q_desc.dtype, DType::Bf16 | DType::Fp16)
                                && kp_desc.shape.len() == 4
                                && kp_desc.shape[1].is_multiple_of(128)
                            {
                                let p_cap = kp_desc.shape[1];
                                let mask_b = ((p_cap * 2) as u64).next_multiple_of(256);
                                max_kv_meta = max_kv_meta.max(mask_b.saturating_add(512));
                            }
                        }
                        _ => {}
                    }
                }
                for ((_, enc), (act_b, f32_b, count)) in sibling_out_bytes {
                    if count >= 2 {
                        let need = if enc.is_ggml() {
                            act_b.next_multiple_of(256).saturating_add(f32_b.next_multiple_of(256))
                        } else {
                            act_b.next_multiple_of(256)
                        };
                        max_fused = max_fused.max(need);
                    }
                }
                (
                    usize::try_from(max_quant).unwrap_or(0),
                    usize::try_from(max_fused).unwrap_or(0),
                    usize::try_from(max_kv_meta).unwrap_or(0),
                )
            } else {
                (0, 0, 0)
            };
        let cur_quant_scratch = state.quant_act_scratch.as_ref().map_or(0, DeviceBuf::bytes);
        let need_quant_realloc = if plan.residency_mode != ResidencyMode::FullResident {
            cur_quant_scratch > 0
        } else {
            cur_quant_scratch < required_quant_scratch
        };
        if need_quant_realloc {
            cuda.sync_compute_stream()
                .map_err(|e| map_strassen_err("prepare_cuda_quant_scratch_sync", 0, e))?;
            retire_graphs(&self.engine, state, true);
            exec_layout_changed = true;
            self.stats.captured_graph_count = 0;
            state.quant_act_scratch = None;
            if required_quant_scratch > 0 {
                if let Ok(buf) = DeviceBuf::alloc_on_stream(
                    Arc::clone(&driver),
                    device,
                    required_quant_scratch,
                    compute_stream,
                ) {
                    state.quant_act_scratch = Some(buf);
                    self.stats.total_device_allocations =
                        self.stats.total_device_allocations.saturating_add(1);
                }
            }
        }
        let cur_fused_out = state.fused_out_scratch.as_ref().map_or(0, DeviceBuf::bytes);
        let need_fused_realloc = if plan.residency_mode != ResidencyMode::FullResident {
            cur_fused_out > 0
        } else {
            cur_fused_out < required_fused_out
        };
        if need_fused_realloc {
            cuda.sync_compute_stream()
                .map_err(|e| map_strassen_err("prepare_cuda_fused_scratch_sync", 0, e))?;
            retire_graphs(&self.engine, state, true);
            exec_layout_changed = true;
            self.stats.captured_graph_count = 0;
            state.fused_out_scratch = None;
            if required_fused_out > 0 {
                if let Ok(buf) = DeviceBuf::alloc_on_stream(
                    Arc::clone(&driver),
                    device,
                    required_fused_out,
                    compute_stream,
                ) {
                    state.fused_out_scratch = Some(buf);
                    self.stats.total_device_allocations =
                        self.stats.total_device_allocations.saturating_add(1);
                }
            }
        }
        let cur_kv_meta = state.kv_meta_scratch.as_ref().map_or(0, DeviceBuf::bytes);
        let need_kv_meta_realloc = if plan.residency_mode != ResidencyMode::FullResident {
            cur_kv_meta > 0
        } else {
            cur_kv_meta < required_kv_meta
        };
        if need_kv_meta_realloc {
            cuda.sync_compute_stream()
                .map_err(|e| map_strassen_err("prepare_cuda_kv_meta_scratch_sync", 0, e))?;
            retire_graphs(&self.engine, state, true);
            exec_layout_changed = true;
            self.stats.captured_graph_count = 0;
            state.kv_meta_scratch = None;
            if required_kv_meta > 0 {
                if let Ok(buf) = DeviceBuf::alloc_on_stream(
                    Arc::clone(&driver),
                    device,
                    required_kv_meta,
                    compute_stream,
                ) {
                    state.kv_meta_scratch = Some(buf);
                    self.stats.total_device_allocations =
                        self.stats.total_device_allocations.saturating_add(1);
                }
            }
        }

        // 3. Stage missing pinned weights one at a time through PinnedDmaRing (<= 128 MiB host
        //    RAM, #5375, #5379 cancellation, atomic publish). Under FullResident, pack sibling
        //    Linear weight groups (`[W_q; W_k; W_v]`, `[W_gate; W_up]`) contiguously inside ONE
        //    zero-extra-VRAM `DeviceBuf` slab so `M == 1` decode fuses them into a single GEMV.
        let mut slab_groups: Vec<(Vec<(WeightKey, u64)>, bool)> = Vec::new();
        let mut slab_claimed: BTreeSet<WeightKey> = BTreeSet::new();
        if plan.residency_mode == ResidencyMode::FullResident {
            let mut by_input: BTreeMap<(ValId, usize, WeightEncoding), Vec<(WeightKey, u64)>> =
                BTreeMap::new();
            let mut order: Vec<(ValId, usize, WeightEncoding)> = Vec::new();
            for op in &plan.schedule {
                let ScheduleOp::ComputeNode { node_id, .. } = op else {
                    continue;
                };
                let Some(node) = graph.node(*node_id) else {
                    continue;
                };
                if let OpKind::Linear {
                    in_features,
                    weight,
                    bias: None,
                    ..
                } = &node.op
                    && matches!(
                        weight.encoding,
                        WeightEncoding::Bf16
                            | WeightEncoding::F16
                            | WeightEncoding::GgmlQ8_0
                            | WeightEncoding::GgmlQ4K
                    )
                    && let Some(&in_val) = node.inputs.first()
                {
                    let key = weight.scoped_cache_key();
                    let gkey = (in_val, *in_features, weight.encoding);
                    let entry = by_input.entry(gkey).or_insert_with(|| {
                        order.push(gkey);
                        Vec::new()
                    });
                    entry.push((key, weight.bytes));
                }
            }
            for gkey in order {
                let (_, _, enc) = gkey;
                let members = &by_input[&gkey];
                let valid_len = if enc.is_ggml() {
                    members.len() == 3
                } else {
                    matches!(members.len(), 2 | 3)
                };
                if !valid_len {
                    continue;
                }
                let mut seen_local = BTreeSet::new();
                let all_ok = members.iter().all(|(k, b)| {
                    *b > 0
                        && b.is_multiple_of(256)
                        && required_pinned.contains_key(k)
                        && !state.pinned.contains_key(k)
                        && !slab_claimed.contains(k)
                        && seen_local.insert(k.clone())
                });
                if all_ok {
                    for (k, _) in members {
                        slab_claimed.insert(k.clone());
                    }
                    slab_groups.push((members.clone(), enc.is_ggml()));
                }
            }
        }
        let missing_keys: Vec<(WeightKey, u64)> = required_pinned
            .iter()
            .filter(|(k, _)| !state.pinned.contains_key(k) && !slab_claimed.contains(*k))
            .map(|(k, w)| (k.clone(), w.bytes))
            .collect();
        let mut uploaded_bytes: u64 = 0;
        let mut uploaded_elapsed = std::time::Duration::ZERO;
        let mut uploaded_kind = H2dTransferKind::Unknown;
        let host_weights = &self.host_weights;
        let weight_source = self.weight_source.as_deref();
        let stats = &mut self.stats;
        let mut dma_ring = state.dma_ring.take().unwrap_or_else(|| {
            PinnedDmaRing::new(Arc::clone(&driver), context, copy_stream, self.dma_config)
        });
        let slab_pending: Result<Vec<(WeightKey, (PinnedWeightBuf, u64))>, ExecError> = (|| {
            let mut out_entries = Vec::new();
            for (members, is_ggml) in &slab_groups {
                super::cancel::check()?;
                let total_data_u64: u64 = members.iter().map(|(_, b)| *b).sum();
                let extra_tail = if *is_ggml {
                    GGML_WEIGHT_TAIL_BYTES as usize
                } else {
                    0
                };
                let total_data = usize::try_from(total_data_u64).map_err(|_| ExecError::Backend {
                    context: "prepare_cuda_pinned_slab".to_owned(),
                    detail: format!("slab size {total_data_u64} exceeds usize"),
                })?;
                let alloc_len = total_data.saturating_add(extra_tail).max(256);
                let slab =
                    DeviceBuf::alloc_on_stream(Arc::clone(&driver), device, alloc_len, copy_stream)
                        .map_err(|e| {
                            map_strassen_err("prepare_cuda_pinned_slab", alloc_len as u64, e)
                        })?;
                stats.total_device_allocations = stats.total_device_allocations.saturating_add(1);
                slab.record_stream(compute_stream)
                    .map_err(|e| map_strassen_err("prepare_cuda_pinned_slab_stream", 0, e))?;
                let mut off = 0usize;
                let mut offsets = Vec::with_capacity(members.len());
                for (key, expected_bytes) in members {
                    super::cancel::check()?;
                    let w = &required_pinned[key];
                    let data = load_weight_for_dma_ref(host_weights, weight_source, w)?;
                    if data.len() as u64 != *expected_bytes {
                        return Err(ExecError::ByteLengthMismatch {
                            context: format!("prepare_cuda_pinned_slab({}:{})", key.0, key.1),
                            expected: *expected_bytes as usize,
                            actual: data.len(),
                        });
                    }
                    let t0 = Instant::now();
                    let out = dma_ring.upload_bytes(&slab, off, &data, None)?;
                    uploaded_elapsed = uploaded_elapsed.saturating_add(t0.elapsed());
                    if out.pinned_ring_bytes > 0 || out.zero_copy_bytes > 0 {
                        uploaded_kind = H2dTransferKind::Pinned;
                    } else if out.fallback_bytes > 0 && uploaded_kind == H2dTransferKind::Unknown {
                        uploaded_kind = H2dTransferKind::Pageable;
                    }
                    stats.record_dma_outcome(out);
                    uploaded_bytes = uploaded_bytes.saturating_add(data.len() as u64);
                    offsets.push((key.clone(), off as u64, *expected_bytes));
                    off = off.saturating_add(data.len());
                }
                if extra_tail > 0 {
                    let tail_ptr = slab
                        .ptr_at(total_data)
                        .map_err(|e| map_strassen_err("prepare_cuda_pinned_slab_tail", 0, e))?;
                    driver
                        .memset_d8_on_stream(tail_ptr, 0, extra_tail, copy_stream)
                        .map_err(|e| {
                            map_strassen_err(
                                "prepare_cuda_pinned_slab_tail_zero",
                                extra_tail as u64,
                                e,
                            )
                        })?;
                }
                let slab_arc = Arc::new(slab);
                let last_idx = offsets.len().saturating_sub(1);
                for (idx, (key, slice_off, bytes)) in offsets.into_iter().enumerate() {
                    let share = if idx == last_idx {
                        bytes.saturating_add(extra_tail as u64)
                    } else {
                        bytes
                    };
                    out_entries.push((
                        key,
                        (PinnedWeightBuf::slice(Arc::clone(&slab_arc), slice_off), share),
                    ));
                }
            }
            Ok(out_entries)
        })();
        let pending = if slab_pending.is_ok() {
            pinned::stage_missing(
                &missing_keys,
                |key| {
                    let w = &required_pinned[key];
                    load_weight_for_dma_ref(host_weights, weight_source, w)
                },
                |key, data| {
                    super::cancel::check()?;
                    let extra_tail = if required_pinned[key].encoding.is_ggml() {
                        GGML_WEIGHT_TAIL_BYTES as usize
                    } else {
                        0
                    };
                    let alloc_len = data.len().saturating_add(extra_tail).max(256);
                    let buf = DeviceBuf::alloc_on_stream(
                        Arc::clone(&driver),
                        device,
                        alloc_len,
                        copy_stream,
                    )
                    .map_err(|e| map_strassen_err("prepare_cuda_pinned", alloc_len as u64, e))?;
                    stats.total_device_allocations =
                        stats.total_device_allocations.saturating_add(1);
                    buf.record_stream(compute_stream)
                        .map_err(|e| map_strassen_err("prepare_cuda_pinned_stream", 0, e))?;
                    if !data.is_empty() {
                        let t0 = Instant::now();
                        let out = dma_ring.upload_bytes(&buf, 0, data, None)?;
                        uploaded_elapsed = uploaded_elapsed.saturating_add(t0.elapsed());
                        if out.pinned_ring_bytes > 0 || out.zero_copy_bytes > 0 {
                            uploaded_kind = H2dTransferKind::Pinned;
                        } else if out.fallback_bytes > 0 && uploaded_kind == H2dTransferKind::Unknown
                        {
                            uploaded_kind = H2dTransferKind::Pageable;
                        }
                        stats.record_dma_outcome(out);
                    }
                    if extra_tail > 0 {
                        let tail_ptr = buf
                            .ptr_at(data.len())
                            .map_err(|e| map_strassen_err("prepare_cuda_pinned_tail", 0, e))?;
                        driver
                            .memset_d8_on_stream(tail_ptr, 0, extra_tail, copy_stream)
                            .map_err(|e| {
                                map_strassen_err(
                                    "prepare_cuda_pinned_tail_zero",
                                    extra_tail as u64,
                                    e,
                                )
                            })?;
                    }
                    uploaded_bytes = uploaded_bytes.saturating_add(data.len() as u64);
                    Ok((PinnedWeightBuf::owned(buf), alloc_len as u64))
                },
            )
        } else {
            Ok(Vec::new())
        };
        // Always fence compute_stream behind any prior in-flight copy uploads (even if a later
        // weight or chunk failed mid-upload, `cr-444` P0-3).
        let fence_res = dma_ring.fence_compute(compute_stream);
        state.dma_ring = Some(dma_ring);
        // Count completed transfers even on a failed attempt.
        self.stats.pinned_bytes_uploaded_last_run = uploaded_bytes;
        self.stats.pinned_bytes_uploaded_total = self
            .stats
            .pinned_bytes_uploaded_total
            .saturating_add(uploaded_bytes);
        self.cost_tracker
            .record_h2d(uploaded_bytes, uploaded_elapsed, uploaded_kind);
        fence_res?;
        let slab_pending = slab_pending?;
        let pending = pending?;
        if !slab_pending.is_empty() || !pending.is_empty() {
            exec_layout_changed = true;
        }
        for (key, (buf, alloc_bytes)) in slab_pending.into_iter().chain(pending.into_iter()) {
            state.pinned.insert(key, buf, alloc_bytes);
            state.pinned_epoch = state.pinned_epoch.wrapping_add(1);
            state.warm_graph_fast_path = None;
        }
        self.stats.resident_pinned_bytes = state.pinned.total_bytes();
        self.stats.captured_graph_count = state.captured_plans.len() as u64;
        if !required_pinned.is_empty() && uploaded_bytes == 0 {
            self.stats.warm_prepare_hits = self.stats.warm_prepare_hits.saturating_add(1);
        }

        // 4. Back each RingSlot reservation at its reserved size.
        let ring_changed = state.staged.len() != slot_bytes.len()
            || state
                .staged
                .iter()
                .any(|(sid, s)| slot_bytes.get(sid) != Some(&s.capacity_bytes));
        if ring_changed {
            retire_graphs(&self.engine, state, false);
            exec_layout_changed = true;
        }
        if exec_layout_changed {
            state.prepared_exec_generation = state.prepared_exec_generation.wrapping_add(1).max(1);
        }
        state
            .staged
            .retain(|sid, s| slot_bytes.get(sid) == Some(&s.capacity_bytes));
        for (&slot_id, &alloc_len) in &slot_bytes {
            if !state.staged.contains_key(&slot_id) {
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

        // 6. Pre-warm ProcessGroup Ulysses NCCL workspaces before Ready so Running allocates 0 bytes.
        if self.prepared_ulysses_rank.is_distributed()
            && let (Some(pg), Some(up)) = (self.dist.as_ref(), plan.ulysses_plan.as_ref())
        {
            for c in &up.collectives {
                let sp = &c.shard_plan;
                pg.prepare_ulysses_workspace(
                    &self.engine,
                    sp.padded_seq_len,
                    sp.padded_kv_seq_len,
                    sp.heads,
                    sp.head_dim,
                )
                .map_err(|e| {
                    map_strassen_err("prepare_cuda_ulysses_workspace", c.comm_scratch_bytes, e)
                })?;
            }
        }

        self.stats.resident_pinned_bytes = state.pinned.total_bytes();
        self.stats.captured_graph_count = state.captured_plans.len() as u64;
        let mgr = varena::GpuMemoryManager::open(device).map_err(|e| ExecError::Backend {
            context: "prepare_cuda allocation witness".to_owned(),
            detail: e.to_string(),
        })?;
        let mut witness = StreamAllocWitness {
            mgr,
            streams: [compute_stream.raw() as u64, copy_stream.raw() as u64],
            at_ready: 0,
        };
        witness.at_ready = witness.count();
        state.alloc_witness = Some(witness);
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
        let in_ptr = |idx: usize| -> Result<CuDevicePtr, ExecError> {
            let (val_id, slice) = &input_slices[idx];
            if let Some(&scratch) = state.scratch_val_ptrs.get(val_id) {
                return Ok(scratch);
            }
            if let Some(&direct) = state.direct_device_input_ptrs.get(val_id) {
                return Ok(direct);
            }
            ptr_of(slice)
        };

        // Maintain activation quantization dedup cache: only `Linear`, `Reshape`, `Slice`
        // (with non-overlapping output/workspace ranges) can preserve a cached `(q, scales)` slice.
        let is_quant_act_linear = matches!(&node.op, OpKind::Linear { .. })
            && matches!(kernel_id, "gemm_int8_mma" | "gemm_fp8_tma");
        if !is_quant_act_linear {
            let preserve_kind = matches!(
                &node.op,
                OpKind::Linear { .. } | OpKind::Reshape { .. } | OpKind::Slice { .. }
            );
            if let Ok(mut guard) = state.last_act_quant.lock()
                && let Some(cached) = *guard
            {
                let mut invalidate = !preserve_kind;
                if !invalidate {
                    for (_, out_s) in output_slices {
                        if out_s.len > 0 {
                            let op = ptr_of(out_s)?;
                            let oe = op.saturating_add(out_s.len);
                            if cuda_ranges_overlap(op, oe, cached.x_ptr, cached.x_end)
                                || cuda_ranges_overlap(op, oe, cached.q_ptr, cached.ws_end)
                            {
                                invalidate = true;
                                break;
                            }
                        }
                    }
                }
                if !invalidate
                    && let Some(ws_s) = workspace_slice
                    && ws_s.len > 0
                {
                    let wp = ptr_of(ws_s)?;
                    let we = wp.saturating_add(ws_s.len);
                    if cuda_ranges_overlap(wp, we, cached.q_ptr, cached.ws_end) {
                        invalidate = true;
                    }
                }
                if invalidate {
                    *guard = None;
                }
            }
        }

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
                let x_ptr = in_ptr(0)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let w_ptr = match weight {
                    Some(w) => Some(resolve_cuda_weight_ptr(state, w, weight_slot)?),
                    None => None,
                };
                if let Some(w) = weight
                    && weight_dtype(w).ok() != Some(in_desc.dtype)
                {
                    if rows == 0 {
                        return Ok(());
                    }
                    let w_dt = weight_dtype(w)?;
                    let x_ty = GgmlType::from_dtype(in_desc.dtype).ok_or_else(|| {
                        ExecError::Backend {
                            context: node.name.clone(),
                            detail: format!(
                                "CUDA mixed-dtype RmsNorm unsupported act dtype {}",
                                in_desc.dtype
                            ),
                        }
                    })?;
                    let w_ty = GgmlType::from_dtype(w_dt).ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!("CUDA mixed-dtype RmsNorm unsupported weight dtype {w_dt}"),
                    })?;
                    let rows_i32 = i32::try_from(rows).map_err(|_| ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!("CUDA mixed-dtype RmsNorm rows={rows} exceeds i32"),
                    })?;
                    return cuda
                        .ops()
                        .ggml_grouped_rms_norm_q8_1(
                            x_ptr,
                            x_ty.as_raw(),
                            w_ptr,
                            w_ty.as_raw(),
                            eps.to_f32(),
                            false,
                            rows_i32,
                            1,
                            dim as i32,
                            0,
                            None,
                            Some(out_ptr),
                            x_ty.as_raw(),
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e));
                }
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
                eps, weight, bias, ..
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
                    (DType::Bf16, Some(cv)) => cv.layer_norm_affine_bf16(
                        x_ptr,
                        w_ptr,
                        b_ptr,
                        out_ptr,
                        rows,
                        dim,
                        eps.to_f32(),
                        stream,
                    ),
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
                    (DType::Fp16, Some(cv)) => cv.layer_norm_affine_f16(
                        x_ptr,
                        w_ptr,
                        b_ptr,
                        out_ptr,
                        rows,
                        dim,
                        eps.to_f32(),
                        stream,
                    ),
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
                    (DType::F32, Some(cv)) => cv.layer_norm_affine_f32(
                        x_ptr,
                        w_ptr,
                        b_ptr,
                        out_ptr,
                        rows,
                        dim,
                        eps.to_f32(),
                        stream,
                    ),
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
                let x_ptr = in_ptr(0)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let w_ptr = resolve_cuda_weight_ptr(state, weight, weight_slot)?;
                let b_ptr = match bias {
                    Some(b) => Some(resolve_cuda_weight_ptr(state, b, weight_slot)?),
                    None => None,
                };
                if matches!(
                    kernel_id,
                    "cuda_backend::ggml_q8_0_linear" | "cuda_backend::ggml_q4k_linear"
                ) {
                    let x_val = input_slices[0].0;
                    let ws = workspace_slice
                        .map(|s| ptr_of(s).map(|p| (p, s.len)))
                        .transpose()?;
                    let bias_info = match (bias, b_ptr) {
                        (Some(b), Some(bp)) => Some((bp, b.encoding)),
                        _ => None,
                    };
                    let mut prequant_q8_1 = None;
                    let mut x_f32_override = None;
                    let mut q8_scratch = None;
                    if rows <= GGML_MMVQ_MAX_BATCH_SIZE {
                        if let Ok(guard) = state.cached_ggml_q8_1.lock()
                            && let Some(c) = *guard
                            && (c.x_val == x_val || (c.x_ptr != 0 && c.x_ptr == x_ptr))
                            && c.m == rows
                            && c.k == *in_features
                        {
                            prequant_q8_1 = Some(c.q8_ptr);
                        }
                        if prequant_q8_1.is_none()
                            && let Ok(mut guard) = state.cached_ggml_f32_act.lock()
                            && let Some((f_val, f_ptr, f_elems)) = *guard
                            && f_val == x_val
                            && f_elems == rows * (*in_features)
                        {
                            x_f32_override = Some(f_ptr);
                            *guard = None;
                        }
                        if prequant_q8_1.is_none() {
                            let q8_need = (rows * GgmlType::q8_1_row_bytes(*in_features))
                                .next_multiple_of(256);
                            if let Some(scratch) = state.quant_act_scratch.as_ref()
                                && scratch.bytes() >= q8_need
                            {
                                q8_scratch = Some(scratch.ptr());
                            }
                        }
                    }
                    let res = dispatch_cuda_ggml_linear(
                        cuda,
                        weight,
                        in_desc.dtype,
                        [x_ptr, w_ptr, out_ptr],
                        bias_info,
                        [rows, *out_features, *in_features],
                        ws,
                        prequant_q8_1,
                        q8_scratch,
                        x_f32_override,
                        None,
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e));
                    if res.is_ok()
                        && let Some(q8_ptr) = q8_scratch
                        && let Ok(mut guard) = state.cached_ggml_q8_1.lock()
                    {
                        *guard = Some(CachedGgmlQ81 {
                            x_val,
                            x_ptr,
                            m: rows,
                            k: *in_features,
                            q8_ptr,
                        });
                    } else if res.is_err()
                        && let Ok(mut guard) = state.cached_ggml_q8_1.lock()
                    {
                        *guard = None;
                    }
                    return res;
                }
                if matches!(kernel_id, "gemm_int8_mma" | "gemm_fp8_tma" | "gemm_nvfp4") {
                    let x_val = input_slices[0].0;
                    let out_len = output_slices[0].1.len;
                    let cached_hit = if matches!(kernel_id, "gemm_int8_mma" | "gemm_fp8_tma") {
                        let is_int8 = kernel_id == "gemm_int8_mma";
                        state.cached_quant_act.filter(|c| {
                            c.is_int8 == is_int8
                                && (c.x_val == x_val || (c.x_ptr != 0 && c.x_ptr == x_ptr))
                                && c.m == rows
                                && c.k == *in_features
                                && !ranges_overlap(out_ptr, out_len, c.ws_ptr, c.ws_need)
                        })
                    } else {
                        None
                    };
                    let scratch_ws = if matches!(kernel_id, "gemm_int8_mma" | "gemm_fp8_tma") {
                        act_quant_layout(rows, *in_features).and_then(|(_, need)| {
                            state
                                .quant_act_scratch
                                .as_ref()
                                .filter(|b| b.bytes() as u64 >= need)
                                .map(|b| (b.ptr(), b.bytes() as u64))
                        })
                    } else {
                        None
                    };
                    let (ws, skip_quantize) = match cached_hit {
                        Some(c) => (Some((c.ws_ptr, c.ws_need)), true),
                        None => (
                            match scratch_ws {
                                Some(s) => Some(s),
                                None => match workspace_slice {
                                    Some(s) => Some((ptr_of(s)?, s.len)),
                                    None => None,
                                },
                            },
                            false,
                        ),
                    };
                    let is_fp8 = kernel_id == "gemm_fp8_tma";
                    let x_end = x_ptr.saturating_add(input_slices[0].1.len);
                    let out_end = out_ptr.saturating_add(output_slices[0].1.len);
                    let mut prequantized: Option<(CuDevicePtr, CuDevicePtr)> = if skip_quantize {
                        cached_hit.and_then(|c| {
                            act_quant_layout(rows, *in_features)
                                .map(|(scales_at, _)| (c.ws_ptr, c.ws_ptr + scales_at))
                        })
                    } else {
                        None
                    };
                    if prequantized.is_none()
                        && kernel_id != "gemm_nvfp4"
                        && let Ok(mut guard) = state.last_act_quant.lock()
                        && let Some(cached) = *guard
                    {
                        if cached.is_fp8 == is_fp8
                            && cached.x_ptr == x_ptr
                            && cached.m == rows
                            && cached.k == *in_features
                            && !cuda_ranges_overlap(out_ptr, out_end, cached.x_ptr, cached.x_end)
                            && !cuda_ranges_overlap(out_ptr, out_end, cached.q_ptr, cached.ws_end)
                        {
                            prequantized = Some((cached.q_ptr, cached.scales_ptr));
                        } else if cuda_ranges_overlap(out_ptr, out_end, cached.x_ptr, cached.x_end)
                            || cuda_ranges_overlap(out_ptr, out_end, cached.q_ptr, cached.ws_end)
                        {
                            *guard = None;
                        }
                    }
                    let mut active_prologue: Option<PendingActPrologue> = None;
                    if prequantized.is_none()
                        && kernel_id != "gemm_nvfp4"
                        && let Ok(mut guard) = state.pending_act_prologue.lock()
                        && let Some(mut pend) = *guard
                    {
                        if pend.skipped_out_ptr == x_ptr && pend.m == rows && pend.k == *in_features
                        {
                            active_prologue = Some(pend);
                            pend.remaining_uses = pend.remaining_uses.saturating_sub(1);
                            *guard = (pend.remaining_uses > 0).then_some(pend);
                        } else {
                            *guard = None;
                        }
                    }
                    let c_prologue = active_prologue.map(|p| (p.orig_x_ptr, p.to_c_prologue()));
                    let res = dispatch_cuda_quant_linear(
                        cuda,
                        kernel_id,
                        weight,
                        in_desc.dtype,
                        [x_ptr, w_ptr, out_ptr],
                        b_ptr,
                        [rows, *out_features, *in_features],
                        ws,
                        prequantized,
                        c_prologue.as_ref().map(|(ptr, p)| (*ptr, p)),
                        self.engine.sm_count(),
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e));
                    if res.is_ok()
                        && prequantized.is_none()
                        && kernel_id != "gemm_nvfp4"
                        && let Some((ws_ptr, ws_len)) = ws
                        && let Some((scales_at, need)) = act_quant_layout(rows, *in_features)
                        && ws_len >= need
                        && let Ok(mut guard) = state.last_act_quant.lock()
                    {
                        let ws_end = ws_ptr.saturating_add(need);
                        if !cuda_ranges_overlap(out_ptr, out_end, x_ptr, x_end)
                            && !cuda_ranges_overlap(out_ptr, out_end, ws_ptr, ws_end)
                        {
                            *guard = Some(CachedActQuant {
                                is_fp8,
                                x_ptr,
                                x_end,
                                m: rows,
                                k: *in_features,
                                q_ptr: ws_ptr,
                                scales_ptr: ws_ptr + scales_at,
                                ws_end,
                            });
                        } else {
                            *guard = None;
                        }
                    } else if res.is_err()
                        && let Ok(mut guard) = state.last_act_quant.lock()
                    {
                        *guard = None;
                    }
                    return res;
                }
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
            OpKind::Modulate {
                eps,
                norm_kind,
                zero_centered,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let dim = *in_desc.shape.last().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA Modulate input rank 0".to_owned(),
                })?;
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / dim.max(1);
                let has_shift = input_descs.len() == 3;
                let scale_idx = if has_shift { 2 } else { 1 };
                let scale_desc = input_descs[scale_idx];
                let scale_rows = scale_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })? / dim.max(1);
                let rows_per_mod = if scale_rows <= 1 {
                    rows.max(1) as i64
                } else {
                    (rows / scale_rows).max(1) as i64
                };
                let nw_info = match weight {
                    Some(w) => Some((
                        resolve_cuda_weight_ptr(state, w, weight_slot)?,
                        weight_dtype(w)?,
                    )),
                    None => None,
                };
                let nb_info = match bias {
                    Some(b) => Some((
                        resolve_cuda_weight_ptr(state, b, weight_slot)?,
                        weight_dtype(b)?,
                    )),
                    None => None,
                };
                let fast_half = matches!(in_desc.dtype, DType::Bf16 | DType::Fp16)
                    && !*zero_centered
                    && (!has_shift || input_descs[1].dtype == in_desc.dtype)
                    && scale_desc.dtype == in_desc.dtype;
                if fast_half {
                    let shift_ptr = has_shift.then(|| ptr_of(&input_slices[1].1)).transpose()?;
                    launch_cuda_adaln_modulate(
                        cuda,
                        in_desc.dtype,
                        *norm_kind,
                        ptr_of(&output_slices[0].1)?,
                        ptr_of(&input_slices[0].1)?,
                        nw_info.map(|(p, _)| p),
                        nb_info.map(|(p, _)| p),
                        shift_ptr,
                        ptr_of(&input_slices[scale_idx].1)?,
                        rows as i64,
                        dim as i32,
                        rows_per_mod,
                        eps.to_f32(),
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else {
                    let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: "CUDA F32-param Modulate requires workspace slice".to_owned(),
                    })?;
                    let shift_arg = has_shift
                        .then(|| -> Result<_, ExecError> {
                            Ok((ptr_of(&input_slices[1].1)?, input_descs[1].dtype))
                        })
                        .transpose()?;
                    launch_cuda_modulate_f32_path(
                        cuda,
                        &node.name,
                        in_desc.dtype,
                        *norm_kind,
                        *zero_centered,
                        ptr_of(&output_slices[0].1)?,
                        ptr_of(&input_slices[0].1)?,
                        nw_info,
                        nb_info,
                        shift_arg,
                        (ptr_of(&input_slices[scale_idx].1)?, scale_desc.dtype),
                        rows,
                        dim,
                        scale_rows,
                        rows_per_mod,
                        eps.to_f32(),
                        ptr_of(ws)?,
                        ws.len,
                        stream,
                    )
                }
            }
            OpKind::ModulateLinear {
                in_features,
                out_features,
                eps,
                norm_kind,
                zero_centered,
                norm_weight,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / *in_features;
                let has_shift = input_descs.len() == 3;
                let scale_idx = if has_shift { 2 } else { 1 };
                let scale_desc = input_descs[scale_idx];
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let scale_ptr = ptr_of(&input_slices[scale_idx].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let ws_slice = workspace_slice.ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA ModulateLinear requires workspace slice".to_owned(),
                })?;
                let scale_rows = scale_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })? / (*in_features).max(1);
                let rows_per_mod = if scale_rows <= 1 {
                    rows.max(1) as i64
                } else {
                    (rows / scale_rows).max(1) as i64
                };
                let nw_info = match norm_weight {
                    Some(w) => Some((
                        resolve_cuda_weight_ptr(state, w, weight_slot)?,
                        weight_dtype(w)?,
                    )),
                    None => None,
                };
                let w_ptr = resolve_cuda_weight_ptr(state, weight, weight_slot)?;
                let b_ptr = match bias {
                    Some(b) => Some(resolve_cuda_weight_ptr(state, b, weight_slot)?),
                    None => None,
                };
                if kernel_id == "cuda_backend::modulate_linear_int8" {
                    let shift_ptr = has_shift.then(|| ptr_of(&input_slices[1].1)).transpose()?;
                    let q_bytes = (rows * *in_features).next_multiple_of(256);
                    let scales_bytes = (rows * 4).next_multiple_of(256);
                    let need_bytes = (q_bytes + scales_bytes) as u64;
                    if ws_slice.len < need_bytes {
                        return Err(ExecError::Backend {
                            context: node.name.clone(),
                            detail: format!(
                                "CUDA ModulateLinear INT8 workspace {} B < needed {} B",
                                ws_slice.len, need_bytes
                            ),
                        });
                    }
                    let q_act_ptr = ptr_of(ws_slice)?;
                    let act_scales_ptr = q_act_ptr + q_bytes as u64;
                    cuda.ops()
                        .fused_rmsnorm_adaln_int8(
                            q_act_ptr,
                            act_scales_ptr,
                            None,
                            x_ptr,
                            nw_info.map(|(p, _)| p),
                            shift_ptr,
                            Some(scale_ptr),
                            rows as i64,
                            *in_features as i32,
                            rows_per_mod,
                            false,
                            eps.to_f32(),
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    let w_scale_off =
                        ((*out_features as u64) * (*in_features as u64)).next_multiple_of(256);
                    let w_scale_ptr = w_ptr + w_scale_off;
                    return cuda
                        .ops()
                        .int8_mma_sync_gemm_with_bias(
                            q_act_ptr,
                            w_ptr,
                            act_scales_ptr,
                            w_scale_ptr,
                            b_ptr,
                            out_ptr,
                            *out_features as i64,
                            false,
                            rows as i32,
                            *out_features as i32,
                            *in_features as i32,
                            self.engine.sm_count(),
                            -1,
                            cuda.cublas_workspace(),
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e));
                }
                let x_bytes = input_slices[0].1.len.next_multiple_of(256);
                if ws_slice.len < input_slices[0].1.len {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "CUDA ModulateLinear workspace {} B < input {} B",
                            ws_slice.len, input_slices[0].1.len
                        ),
                    });
                }
                let mod_ptr = ptr_of(ws_slice)?;
                let fast_half = matches!(in_desc.dtype, DType::Bf16 | DType::Fp16)
                    && !*zero_centered
                    && (!has_shift || input_descs[1].dtype == in_desc.dtype)
                    && scale_desc.dtype == in_desc.dtype;
                if fast_half {
                    let shift_ptr = has_shift.then(|| ptr_of(&input_slices[1].1)).transpose()?;
                    launch_cuda_adaln_modulate(
                        cuda,
                        in_desc.dtype,
                        *norm_kind,
                        mod_ptr,
                        x_ptr,
                        nw_info.map(|(p, _)| p),
                        None,
                        shift_ptr,
                        scale_ptr,
                        rows as i64,
                        *in_features as i32,
                        rows_per_mod,
                        eps.to_f32(),
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                } else {
                    let shift_arg = has_shift
                        .then(|| -> Result<_, ExecError> {
                            Ok((ptr_of(&input_slices[1].1)?, input_descs[1].dtype))
                        })
                        .transpose()?;
                    launch_cuda_modulate_f32_path(
                        cuda,
                        &node.name,
                        in_desc.dtype,
                        *norm_kind,
                        *zero_centered,
                        mod_ptr,
                        x_ptr,
                        nw_info,
                        None,
                        shift_arg,
                        (scale_ptr, scale_desc.dtype),
                        rows,
                        *in_features,
                        scale_rows,
                        rows_per_mod,
                        eps.to_f32(),
                        mod_ptr + x_bytes,
                        ws_slice.len.saturating_sub(x_bytes),
                        stream,
                    )?;
                }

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
            OpKind::GateResidual { mode } => {
                let x_desc = input_descs[0];
                let g_desc = input_descs[2];
                let dim = *x_desc.shape.last().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA GateResidual input rank 0".to_owned(),
                })?;
                let x_numel = x_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let g_numel = g_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = x_numel / dim.max(1);
                let is_scalar = g_numel == 1 && dim > 1;
                let gate_rows = if is_scalar { 1 } else { g_numel / dim.max(1) };
                let rows_per_gate = if gate_rows <= 1 {
                    rows.max(1) as i64
                } else {
                    (rows / gate_rows).max(1) as i64
                };
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let y_ptr = ptr_of(&input_slices[1].1)?;
                let gate_ptr = ptr_of(&input_slices[2].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let fast_half = matches!(x_desc.dtype, DType::Bf16 | DType::Fp16)
                    && g_desc.dtype == x_desc.dtype
                    && !is_scalar
                    && *mode != GateMode::Sigmoid;
                if fast_half {
                    match mode {
                        GateMode::Linear => match x_desc.dtype {
                            DType::Bf16 => cuda.ops().fused_gate_residual_bf16(
                                out_ptr,
                                x_ptr,
                                y_ptr,
                                Some(gate_ptr),
                                rows as i64,
                                dim as i32,
                                rows_per_gate,
                                stream,
                            ),
                            DType::Fp16 => cuda.ops().fused_gate_residual_f16(
                                out_ptr,
                                x_ptr,
                                y_ptr,
                                Some(gate_ptr),
                                rows as i64,
                                dim as i32,
                                rows_per_gate,
                                stream,
                            ),
                            dt => Err(Error::Unsupported(format!(
                                "CUDA GateResidual(Linear) unsupported dtype {dt}"
                            ))),
                        },
                        GateMode::Tanh => match x_desc.dtype {
                            DType::Bf16 => cuda.ops().fused_tanh_gate_residual_bf16(
                                out_ptr,
                                x_ptr,
                                y_ptr,
                                Some(gate_ptr),
                                rows as i64,
                                dim as i32,
                                rows_per_gate,
                                stream,
                            ),
                            DType::Fp16 => cuda.ops().fused_tanh_gate_residual_f16(
                                out_ptr,
                                x_ptr,
                                y_ptr,
                                Some(gate_ptr),
                                rows as i64,
                                dim as i32,
                                rows_per_gate,
                                stream,
                            ),
                            dt => Err(Error::Unsupported(format!(
                                "CUDA GateResidual(Tanh) unsupported dtype {dt}"
                            ))),
                        },
                        GateMode::Sigmoid => unreachable!(),
                    }
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else {
                    let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: "CUDA F32-param GateResidual requires workspace slice".to_owned(),
                    })?;
                    launch_cuda_gate_residual_f32_path(
                        cuda,
                        &node.name,
                        *mode,
                        x_desc.dtype,
                        g_desc.dtype,
                        x_ptr,
                        y_ptr,
                        gate_ptr,
                        out_ptr,
                        input_slices[0].1.len as usize,
                        x_numel,
                        g_numel,
                        rows,
                        dim,
                        is_scalar,
                        gate_rows,
                        rows_per_gate,
                        ptr_of(ws)?,
                        ws.len,
                        stream,
                    )
                }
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
                let scale = params
                    .scale
                    .map_or_else(|| 1.0_f32 / (params.head_dim as f32).sqrt(), |s| s.to_f32());

                let q_ptr = ptr_of(&input_slices[0].1)?;
                let k_ptr = ptr_of(&input_slices[1].1)?;
                let v_ptr = ptr_of(&input_slices[2].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let ws_arg = match workspace_slice {
                    Some(ws) => Some((ptr_of(ws)?, ws.len as usize)),
                    None => None,
                };
                let run_sdpa = |q_p: u64,
                                k_p: u64,
                                v_p: u64,
                                o_p: u64,
                                b: i32,
                                h: i32,
                                h_kv: i32,
                                phys_sq: i32,
                                phys_sk: i32,
                                sq: i32,
                                sk: i32| {
                    let (qs, kvs) = (
                        (h as i64) * (head_dim as i64),
                        (h_kv as i64) * (head_dim as i64),
                    );
                    let eb = q_desc.dtype.byte_size();
                    if sq == 0 || sk == 0 {
                        if sq > 0 {
                            let row_bytes = (h as usize) * (head_dim as usize) * eb;
                            for bi in 0..(b as usize) {
                                let base = o_p + (bi * (phys_sq as usize) * row_bytes) as u64;
                                cuda.driver_arc().memset_d8_on_stream(
                                    base,
                                    0,
                                    (sq as usize) * row_bytes,
                                    stream,
                                )?;
                            }
                        }
                        return Ok(());
                    }
                    // When batch >= 2 has padded physical sequence lengths (`phys_sq != sq` or
                    // `phys_sk != sk`), kernels without explicit batch-stride parameters must be
                    // launched per batch item at the true physical offsets (`review-5400-delta` A3).
                    let padded_multi_batch = b > 1 && (sq != phys_sq || sk != phys_sk);
                    let q_b_bytes = (phys_sq as usize) * (qs as usize) * eb;
                    let kv_b_bytes = (phys_sk as usize) * (kvs as usize) * eb;
                    fn run_batches_impl<F>(
                        padded_multi_batch: bool,
                        b: i32,
                        q_p: u64,
                        k_p: u64,
                        v_p: u64,
                        o_p: u64,
                        q_b_bytes: usize,
                        kv_b_bytes: usize,
                        mut launch: F,
                    ) -> crate::Result<()>
                    where
                        F: FnMut(u64, u64, u64, u64, i32) -> crate::Result<()>,
                    {
                        if padded_multi_batch {
                            for bi in 0..(b as usize) {
                                launch(
                                    q_p + (bi * q_b_bytes) as u64,
                                    k_p + (bi * kv_b_bytes) as u64,
                                    v_p + (bi * kv_b_bytes) as u64,
                                    o_p + (bi * q_b_bytes) as u64,
                                    1,
                                )?;
                            }
                            Ok(())
                        } else {
                            launch(q_p, k_p, v_p, o_p, b)
                        }
                    }
                    match kernel_id {
                        "flash_attention_d128_causal" => run_batches_impl(
                            padded_multi_batch,
                            b,
                            q_p,
                            k_p,
                            v_p,
                            o_p,
                            q_b_bytes,
                            kv_b_bytes,
                            |qp, kp, vp, op, bi| {
                                cuda.ops().flash_sdpa_d128_causal(
                                    qp, kp, vp, op, bi, h, sq, sk, head_dim, qs, kvs, kvs, qs,
                                    scale, stream,
                                )
                            },
                        ),
                        "flash_attention_bf16" => {
                            let use_fp16acc = matches!(
                                self.engine.arch(),
                                crate::kernels::SmArch::Sm86
                                    | crate::kernels::SmArch::Sm89
                                    | crate::kernels::SmArch::Sm120
                                    | crate::kernels::SmArch::Sm121
                            ) && cuda.ops().has_flash_sdpa_bf16_fp16acc();
                            run_batches_impl(
                                padded_multi_batch,
                                b,
                                q_p,
                                k_p,
                                v_p,
                                o_p,
                                q_b_bytes,
                                kv_b_bytes,
                                |qp, kp, vp, op, bi| {
                                    if use_fp16acc {
                                        cuda.ops().flash_sdpa_bf16_fp16acc(
                                            qp, kp, vp, op, bi, h, sq, sk, head_dim, qs, kvs, kvs,
                                            qs, scale, stream,
                                        )
                                    } else {
                                        cuda.ops().flash_sdpa_bf16(
                                            qp, kp, vp, op, bi, h, sq, sk, head_dim, qs, kvs, kvs,
                                            qs, scale, stream,
                                        )
                                    }
                                },
                            )
                        }
                        "attention_int8_mma" => {
                            let (wp, wl) = ws_arg.ok_or_else(|| {
                                Error::Config("attention_int8_mma requires workspace slice".into())
                            })?;
                            run_batches_impl(
                                padded_multi_batch,
                                b,
                                q_p,
                                k_p,
                                v_p,
                                o_p,
                                q_b_bytes,
                                kv_b_bytes,
                                |qp, kp, vp, op, bi| {
                                    cuda.ops().attn_int8_dense_bf16(
                                        qp, kp, vp, op, None, wp, wl, bi, h, sq, sk, head_dim, qs,
                                        kvs, kvs, qs, scale, None, None, stream,
                                    )
                                },
                            )
                        }
                        "cuda_backend::single_head_sdpa_tiled_bf16"
                        | "cuda_backend::single_head_sdpa_tiled_f16" => {
                            let (ws_base, ws_len) = ws_arg.ok_or_else(|| {
                                Error::Config(
                                    "single_head_sdpa_tiled requires prepared F32 workspace slice"
                                        .into(),
                                )
                            })?;
                            let cv = cuda.conv_vae_ops().ok_or_else(|| {
                                Error::Unsupported(
                                    "single_head_sdpa_tiled requires conv_vae sidecar ops".into(),
                                )
                            })?;
                            let b_sz = b as usize;
                            let sq_u = sq as usize;
                            let sk_u = sk as usize;
                            let q_stride_s = phys_sq as usize;
                            let k_stride_s = phys_sk as usize;
                            let hd = head_dim as usize;
                            let src_code = match q_desc.dtype {
                                DType::Bf16 => 1,
                                DType::Fp16 => 2,
                                dt => {
                                    return Err(Error::Unsupported(format!(
                                        "single_head_sdpa_tiled on {dt}"
                                    )));
                                }
                            };
                            let bq = sq_u.min(2048);
                            let q_f32_bytes = (bq * hd * 4).next_multiple_of(256);
                            let k_f32_bytes = (sk_u * hd * 4).next_multiple_of(256);
                            let scores_f32_bytes = (bq * sk_u * 4).next_multiple_of(256);
                            let probs_low_bytes = (bq * sk_u * eb).next_multiple_of(256);
                            let need =
                                q_f32_bytes + k_f32_bytes + scores_f32_bytes + probs_low_bytes;
                            if ws_len < need {
                                return Err(Error::Config(format!(
                                    "single_head_sdpa_tiled workspace {ws_len} B < needed {need} B"
                                )));
                            }
                            let scores_f32 = ws_base + (q_f32_bytes + k_f32_bytes) as u64;
                            let probs_low = scores_f32 + scores_f32_bytes as u64;
                            for bi in 0..b_sz {
                                let qb_ptr = q_p + (bi * q_stride_s * hd * eb) as u64;
                                let kb_ptr = k_p + (bi * k_stride_s * hd * eb) as u64;
                                let vb_ptr = v_p + (bi * k_stride_s * hd * eb) as u64;
                                let ob_ptr = o_p + (bi * q_stride_s * hd * eb) as u64;
                                for q0 in (0..sq_u).step_by(bq) {
                                    let tile_q = (sq_u - q0).min(bq);
                                    let qt_ptr = qb_ptr + (q0 * hd * eb) as u64;
                                    let ot_ptr = ob_ptr + (q0 * hd * eb) as u64;
                                    match q_desc.dtype {
                                        DType::Bf16 => cuda.cublas().linear_bf16_to_f32(
                                            qt_ptr,
                                            kb_ptr,
                                            scores_f32,
                                            tile_q,
                                            sk_u,
                                            hd,
                                            cuda.cublas_workspace(),
                                            stream,
                                        )?,
                                        DType::Fp16 => cuda.cublas().linear_fp16_to_f32(
                                            qt_ptr,
                                            kb_ptr,
                                            scores_f32,
                                            tile_q,
                                            sk_u,
                                            hd,
                                            cuda.cublas_workspace(),
                                            stream,
                                        )?,
                                        _ => unreachable!(),
                                    }
                                    cuda.ops().scale_f32_inplace(
                                        scores_f32,
                                        scale,
                                        (tile_q * sk_u) as i64,
                                        stream,
                                    )?;
                                    cv.scale_softmax_rows_f32(
                                        scores_f32, None, 1, 1, tile_q, sk_u, stream,
                                    )?;
                                    cuda.ops().cast_dtype(
                                        scores_f32,
                                        probs_low,
                                        (tile_q * sk_u) as i64,
                                        0,
                                        src_code,
                                        stream,
                                    )?;
                                    match q_desc.dtype {
                                        DType::Bf16 => cuda.cublas().matmul_nn_bf16(
                                            probs_low,
                                            vb_ptr,
                                            ot_ptr,
                                            tile_q,
                                            hd,
                                            sk_u,
                                            cuda.cublas_workspace(),
                                            stream,
                                        )?,
                                        DType::Fp16 => cuda.cublas().matmul_nn_fp16(
                                            probs_low,
                                            vb_ptr,
                                            ot_ptr,
                                            tile_q,
                                            hd,
                                            sk_u,
                                            cuda.cublas_workspace(),
                                            stream,
                                        )?,
                                        _ => unreachable!(),
                                    }
                                }
                            }
                            Ok(())
                        }
                        "cudnn_sdpa_causal_bf16"
                        | "cudnn_sdpa_causal_f16"
                        | "cudnn_sdpa_bf16"
                        | "cudnn_sdpa_f16" => {
                            let causal = kernel_id.contains("causal");
                            if h != h_kv {
                                // Physical memory batch stride uses padded tensor dims `phys_sq` /
                                // `phys_sk`, while logical `sq` / `sk` bound valid attention range.
                                let q_batch_stride = i64::from(phys_sq) * qs;
                                let kv_batch_stride = i64::from(phys_sk) * kvs;
                                let ws_view = match ws_arg {
                                    Some((wp, wl)) if wl > 0 => {
                                        ArenaSliceMemView { ptr: wp, bytes: wl }
                                    }
                                    _ => ArenaSliceMemView {
                                        ptr: cuda.cublas_workspace().ptr(),
                                        bytes: cuda.cublas_workspace().bytes(),
                                    },
                                };
                                let launched = match q_desc.dtype {
                                    DType::Bf16 => cuda.ops().try_cudnn_gqa_sdpa_bf16(
                                        cuda.device(),
                                        q_p,
                                        k_p,
                                        v_p,
                                        o_p,
                                        b,
                                        h,
                                        h_kv,
                                        sq,
                                        sk,
                                        head_dim,
                                        q_batch_stride,
                                        qs,
                                        kv_batch_stride,
                                        kvs,
                                        kv_batch_stride,
                                        kvs,
                                        q_batch_stride,
                                        qs,
                                        scale,
                                        causal,
                                        true,
                                        &ws_view,
                                        stream,
                                    ),
                                    DType::Fp16 => cuda.ops().try_cudnn_gqa_sdpa_f16(
                                        cuda.device(),
                                        q_p,
                                        k_p,
                                        v_p,
                                        o_p,
                                        b,
                                        h,
                                        h_kv,
                                        sq,
                                        sk,
                                        head_dim,
                                        q_batch_stride,
                                        qs,
                                        kv_batch_stride,
                                        kvs,
                                        kv_batch_stride,
                                        kvs,
                                        q_batch_stride,
                                        qs,
                                        scale,
                                        causal,
                                        true,
                                        &ws_view,
                                        stream,
                                    ),
                                    dt => {
                                        Err(Error::Unsupported(format!("cuDNN GQA SDPA on {dt}")))
                                    }
                                };
                                match launched {
                                    Ok(true) => Ok(()),
                                    Ok(false) => Err(Error::Unsupported(format!(
                                        "cuDNN GQA SDPA declined shape (B={b}, H_q={h}, H_kv={h_kv}, S_q={sq}, S_k={sk}, D={head_dim})"
                                    ))),
                                    Err(e) => Err(e),
                                }
                            } else if causal {
                                let ws = Some(cuda.cublas_workspace());
                                match q_desc.dtype {
                                    DType::Fp16 => run_batches_impl(
                                        padded_multi_batch,
                                        b,
                                        q_p,
                                        k_p,
                                        v_p,
                                        o_p,
                                        q_b_bytes,
                                        kv_b_bytes,
                                        |qp, kp, vp, op, bi| {
                                            cuda.ops().cudnn_sdpa_causal_f16_with_workspace(
                                                qp, kp, vp, op, bi, h, sq, sk, head_dim, qs, kvs,
                                                kvs, qs, scale, ws, stream,
                                            )
                                        },
                                    ),
                                    DType::Bf16 => run_batches_impl(
                                        padded_multi_batch,
                                        b,
                                        q_p,
                                        k_p,
                                        v_p,
                                        o_p,
                                        q_b_bytes,
                                        kv_b_bytes,
                                        |qp, kp, vp, op, bi| {
                                            cuda.ops().cudnn_sdpa_causal_bf16_with_workspace(
                                                qp, kp, vp, op, bi, h, sq, sk, head_dim, qs, kvs,
                                                kvs, qs, scale, ws, stream,
                                            )
                                        },
                                    ),
                                    dt => Err(Error::Unsupported(format!(
                                        "cuDNN causal SDPA on {dt}"
                                    ))),
                                }
                            } else {
                                let ws = Some(cuda.cublas_workspace());
                                match q_desc.dtype {
                                    DType::Fp16 => run_batches_impl(
                                        padded_multi_batch,
                                        b,
                                        q_p,
                                        k_p,
                                        v_p,
                                        o_p,
                                        q_b_bytes,
                                        kv_b_bytes,
                                        |qp, kp, vp, op, bi| {
                                            cuda.ops().cudnn_sdpa_f16_with_workspace(
                                                qp, kp, vp, op, bi, h, sq, sk, head_dim, qs, kvs,
                                                kvs, qs, scale, ws, stream,
                                            )
                                        },
                                    ),
                                    DType::Bf16 => run_batches_impl(
                                        padded_multi_batch,
                                        b,
                                        q_p,
                                        k_p,
                                        v_p,
                                        o_p,
                                        q_b_bytes,
                                        kv_b_bytes,
                                        |qp, kp, vp, op, bi| {
                                            cuda.ops().cudnn_sdpa_bf16_with_workspace(
                                                qp, kp, vp, op, bi, h, sq, sk, head_dim, qs, kvs,
                                                kvs, qs, scale, ws, stream,
                                            )
                                        },
                                    ),
                                    dt => Err(Error::Unsupported(format!("cuDNN SDPA on {dt}"))),
                                }
                            }
                        }
                        other => Err(Error::Unsupported(format!(
                            "CUDA attention kernel '{other}'"
                        ))),
                    }
                };
                let res = if node.sequence_parallel && self.prepared_ulysses_rank.is_distributed() {
                    let pg = self.dist.as_deref().ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: "prepared distributed Ulysses rank missing attached ProcessGroup"
                            .to_owned(),
                    })?;
                    let meta = node.ulysses_meta.as_ref();
                    let dist_res = UlyssesShardPlan::from_local_attention_with_global(
                        self.prepared_ulysses_rank,
                        q_desc.shape[1],
                        k_desc.shape[1],
                        meta.map(|m| m.global_seq_q),
                        meta.map(|m| m.global_seq_kv),
                        params.heads,
                        params.kv_heads,
                        params.head_dim,
                    )
                    .map_err(|e| Error::Config(e.to_string()))
                    .and_then(|shard| {
                        let eb = q_desc.dtype.byte_size();
                        pg.ulysses_cross_sdpa_with_local(
                            &self.engine,
                            q_ptr,
                            k_ptr,
                            v_ptr,
                            out_ptr,
                            shard.padded_seq_len,
                            shard.padded_kv_seq_len,
                            params.heads,
                            params.head_dim,
                            |q_h, k_h, v_h, o_h, h_l| {
                                // Pass the TRUE unpadded global lengths `(shard.seq_len, shard.kv_seq_len)`
                                // alongside physical padded strides so padded tail positions NEVER enter
                                // softmax (`cr-444` P0-4 / `review-5400-delta` A3).
                                run_sdpa(
                                    q_h,
                                    k_h,
                                    v_h,
                                    o_h,
                                    1,
                                    h_l as i32,
                                    h_l as i32,
                                    shard.padded_seq_len as i32,
                                    shard.padded_kv_seq_len as i32,
                                    shard.seq_len as i32,
                                    shard.kv_seq_len as i32,
                                )?;
                                if shard.seq_len < shard.padded_seq_len {
                                    let row_bytes = h_l * params.head_dim * eb;
                                    let pad_off = (shard.seq_len * row_bytes) as u64;
                                    let pad_bytes =
                                        (shard.padded_seq_len - shard.seq_len) * row_bytes;
                                    cuda.driver_arc().memset_d8_on_stream(
                                        o_h + pad_off,
                                        0,
                                        pad_bytes,
                                        stream,
                                    )?;
                                }
                                Ok(())
                            },
                        )
                    });
                    if dist_res.is_err() {
                        self.abort_distributed_on_error();
                    }
                    dist_res
                } else {
                    let meta = node.ulysses_meta.as_ref();
                    let valid_sq = meta.map_or(seq_q, |m| (m.global_seq_q as i32).min(seq_q));
                    let mut valid_sk = meta.map_or(seq_k, |m| (m.global_seq_kv as i32).min(seq_k));
                    if input_slices.len() >= 4 {
                        let mut raw = [0u8; 8];
                        arena
                            .download_at_sync(input_slices[3].1.offset as usize, &mut raw, stream)
                            .map_err(|e| map_strassen_err(&node.name, 8, e))?;
                        let klen = i64::from_le_bytes(raw);
                        if klen < 0 {
                            return Err(ExecError::Backend {
                                context: node.name.clone(),
                                detail: format!("attention negative key_len {klen}"),
                            });
                        }
                        valid_sk = (klen as i32).min(valid_sk);
                    }
                    let eb = q_desc.dtype.byte_size();
                    run_sdpa(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        out_ptr,
                        batch,
                        heads,
                        params.kv_heads as i32,
                        seq_q,
                        seq_k,
                        valid_sq,
                        valid_sk,
                    )
                    .and_then(|()| {
                        if valid_sq < seq_q {
                            let row_bytes = (heads as usize) * params.head_dim * eb;
                            for bi in 0..(batch as usize) {
                                let base = out_ptr + (bi * (seq_q as usize) * row_bytes) as u64;
                                let pad_off = (valid_sq as usize * row_bytes) as u64;
                                let pad_bytes = ((seq_q - valid_sq) as usize) * row_bytes;
                                cuda.driver_arc().memset_d8_on_stream(
                                    base + pad_off,
                                    0,
                                    pad_bytes,
                                    stream,
                                )?;
                            }
                        }
                        Ok(())
                    })
                };
                res.map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::MaskedAttention { params, extra } => {
                let q_desc = input_descs[0];
                let k_desc = input_descs[1];
                if q_desc.shape.len() != 4 || k_desc.shape.len() != 4 {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "CUDA MaskedAttention expects 4D BSHD [B, S, H, D], got q={:?}, k={:?}",
                            q_desc.shape, k_desc.shape
                        ),
                    });
                }
                let batch = q_desc.shape[0];
                let phys_sq_full = q_desc.shape[1];
                let phys_sk_full = k_desc.shape[1];
                let heads = params.heads;
                let kv_heads = params.kv_heads;
                let hd = params.head_dim;
                let eb = q_desc.dtype.byte_size();
                let scale = params
                    .scale
                    .map_or_else(|| 1.0_f32 / (hd as f32).sqrt(), |s| s.to_f32());
                let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA MaskedAttention requires prepared workspace slice".to_owned(),
                })?;
                let ws_base = ptr_of(ws)?;
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA MaskedAttention requires conv_vae sidecar ops".to_owned(),
                })?;
                let q_ptr = ptr_of(&input_slices[0].1)?;
                let k_ptr = ptr_of(&input_slices[1].1)?;
                let v_ptr = ptr_of(&input_slices[2].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;

                let key_lens = if let Some(kl_idx) = extra.key_len_input {
                    let kl_slice = &input_slices[kl_idx].1;
                    let mut kl_bytes = vec![0u8; kl_slice.len as usize];
                    if !kl_bytes.is_empty() {
                        arena
                            .download_at_sync(kl_slice.offset as usize, &mut kl_bytes, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    }
                    Some(read_key_lens_from_bytes(
                        &kl_bytes,
                        input_descs[kl_idx],
                        batch,
                        &node.name,
                    )?)
                } else {
                    None
                };
                let bias_host = if let Some((b_idx, b_kind)) = extra.bias_input {
                    let b_slice = &input_slices[b_idx].1;
                    let mut b_bytes = vec![0u8; b_slice.len as usize];
                    if !b_bytes.is_empty() {
                        arena
                            .download_at_sync(b_slice.offset as usize, &mut b_bytes, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    }
                    Some((b_bytes, input_descs[b_idx], b_kind))
                } else {
                    None
                };

                let run_masked = |q_p: u64,
                                  k_p: u64,
                                  v_p: u64,
                                  o_p: u64,
                                  b_count: usize,
                                  h_offset: usize,
                                  h_count: usize,
                                  h_kv_count: usize,
                                  phys_sq: usize,
                                  phys_sk: usize,
                                  valid_sq: usize,
                                  valid_sk: usize|
                 -> crate::Result<()> {
                    if valid_sq == 0 || valid_sk == 0 {
                        let total_bytes = b_count * phys_sq * h_count * hd * eb;
                        if total_bytes > 0 {
                            cuda.driver_arc()
                                .memset_d8_on_stream(o_p, 0, total_bytes, stream)?;
                        }
                        return Ok(());
                    }
                    let bq = valid_sq.min(512).max(1);
                    let q_raw_b = (bq * hd * eb).next_multiple_of(256);
                    let k_raw_b = (valid_sk * hd * eb).next_multiple_of(256);
                    let v_raw_b = k_raw_b;
                    let q_f32_b = (bq * hd * 4).next_multiple_of(256);
                    let k_f32_b = (valid_sk * hd * 4).next_multiple_of(256);
                    let v_f32_b = k_f32_b;
                    let scores_b = (bq * valid_sk * 4).next_multiple_of(256);
                    let mask_b = scores_b;
                    let out_f32_b = q_f32_b;
                    let out_raw_b = q_raw_b;
                    let need = (q_raw_b
                        + k_raw_b
                        + v_raw_b
                        + q_f32_b
                        + k_f32_b
                        + v_f32_b
                        + scores_b
                        + mask_b
                        + out_f32_b
                        + out_raw_b) as u64;
                    if ws.len < need {
                        return Err(Error::Config(format!(
                            "CUDA MaskedAttention workspace {} B < needed {} B",
                            ws.len, need
                        )));
                    }
                    let q_raw = ws_base;
                    let k_raw = q_raw + q_raw_b as u64;
                    let v_raw = k_raw + k_raw_b as u64;
                    let q_f32 = v_raw + v_raw_b as u64;
                    let k_f32 = q_f32 + q_f32_b as u64;
                    let v_f32 = k_f32 + k_f32_b as u64;
                    let scores_f32 = v_f32 + v_f32_b as u64;
                    let mask_off_rel =
                        q_raw_b + k_raw_b + v_raw_b + q_f32_b + k_f32_b + v_f32_b + scores_b;
                    let mask_f32 = ws_base + mask_off_rel as u64;
                    let out_f32 = mask_f32 + mask_b as u64;
                    let out_raw = out_f32 + out_f32_b as u64;

                    let cast_code = match q_desc.dtype {
                        DType::F32 => None,
                        DType::Bf16 => Some(1i32),
                        DType::Fp16 => Some(2i32),
                        dt => {
                            return Err(Error::Unsupported(format!(
                                "CUDA MaskedAttention unsupported dtype {dt}"
                            )));
                        }
                    };
                    let q_seg_map = build_segment_token_map(&extra.q_segments, valid_sq);
                    let k_seg_map = build_segment_token_map(&extra.k_segments, valid_sk);
                    let heads_per_kv = h_count / h_kv_count.max(1);
                    let q_pitch = h_count * hd * eb;
                    let kv_pitch = h_kv_count * hd * eb;
                    let head_width = hd * eb;

                    let mut mask_vals = vec![0.0_f32; bq * valid_sk];
                    let mut mask_bytes = Vec::with_capacity(bq * valid_sk * 4);
                    let mut zero_rows = Vec::with_capacity(bq);

                    for bi in 0..b_count {
                        let qb_base = q_p + (bi * phys_sq * q_pitch) as u64;
                        let kb_base = k_p + (bi * phys_sk * kv_pitch) as u64;
                        let vb_base = v_p + (bi * phys_sk * kv_pitch) as u64;
                        let ob_base = o_p + (bi * phys_sq * q_pitch) as u64;
                        let k_limit = key_lens
                            .as_ref()
                            .map_or(valid_sk, |kl| kl[bi].min(valid_sk));
                        for hi in 0..h_count {
                            let global_h = h_offset + hi;
                            let kvh = hi / heads_per_kv.max(1);
                            let kv_dst_k = if cast_code.is_some() { k_raw } else { k_f32 };
                            let kv_dst_v = if cast_code.is_some() { v_raw } else { v_f32 };
                            cuda.memcpy_2d_dtod_async(
                                kv_dst_k,
                                head_width,
                                0,
                                kb_base,
                                kv_pitch,
                                kvh * head_width,
                                head_width,
                                valid_sk,
                            )?;
                            cuda.memcpy_2d_dtod_async(
                                kv_dst_v,
                                head_width,
                                0,
                                vb_base,
                                kv_pitch,
                                kvh * head_width,
                                head_width,
                                valid_sk,
                            )?;
                            if let Some(code) = cast_code {
                                cuda.ops().cast_dtype(
                                    k_raw,
                                    k_f32,
                                    (valid_sk * hd) as i64,
                                    code,
                                    0,
                                    stream,
                                )?;
                                cuda.ops().cast_dtype(
                                    v_raw,
                                    v_f32,
                                    (valid_sk * hd) as i64,
                                    code,
                                    0,
                                    stream,
                                )?;
                            }
                            for q0 in (0..valid_sq).step_by(bq) {
                                let tile_q = (valid_sq - q0).min(bq);
                                let qt_src = qb_base + (q0 * q_pitch) as u64;
                                let ot_dst = ob_base + (q0 * q_pitch) as u64;
                                let q_dst = if cast_code.is_some() { q_raw } else { q_f32 };
                                cuda.memcpy_2d_dtod_async(
                                    q_dst,
                                    head_width,
                                    0,
                                    qt_src,
                                    q_pitch,
                                    hi * head_width,
                                    head_width,
                                    tile_q,
                                )?;
                                if let Some(code) = cast_code {
                                    cuda.ops().cast_dtype(
                                        q_raw,
                                        q_f32,
                                        (tile_q * hd) as i64,
                                        code,
                                        0,
                                        stream,
                                    )?;
                                }
                                cuda.cublas().linear_f32(
                                    q_f32,
                                    k_f32,
                                    scores_f32,
                                    tile_q,
                                    valid_sk,
                                    hd,
                                    cuda.cublas_workspace(),
                                    stream,
                                )?;
                                cuda.ops().scale_f32_inplace(
                                    scores_f32,
                                    scale,
                                    (tile_q * valid_sk) as i64,
                                    stream,
                                )?;
                                mask_vals.resize(tile_q * valid_sk, 0.0_f32);
                                zero_rows.clear();
                                for r in 0..tile_q {
                                    let qi = q0 + r;
                                    let q_seg = q_seg_map[qi];
                                    let mut any_allowed = false;
                                    for ki in 0..valid_sk {
                                        let k_seg = k_seg_map[ki];
                                        let allowed = attn_position_allowed(
                                            params.mask,
                                            qi,
                                            ki,
                                            valid_sq,
                                            valid_sk,
                                            k_limit,
                                            q_seg,
                                            k_seg,
                                            !extra.q_segments.is_empty()
                                                || !extra.k_segments.is_empty(),
                                        );
                                        if allowed {
                                            any_allowed = true;
                                            let b_val = if let Some((b_bytes, b_desc, b_kind)) =
                                                bias_host.as_ref()
                                            {
                                                eval_attn_bias_at(
                                                    b_bytes, b_desc, *b_kind, bi, global_h, qi, ki,
                                                    q_seg.0, k_seg.0,
                                                )
                                                .map_err(|e| Error::Config(e.to_string()))?
                                            } else {
                                                0.0_f32
                                            };
                                            mask_vals[r * valid_sk + ki] = b_val;
                                        } else {
                                            mask_vals[r * valid_sk + ki] = f32::NEG_INFINITY;
                                        }
                                    }
                                    if !any_allowed {
                                        // Avoid `-inf - (-inf) = NaN` in softmax kernel; zero the
                                        // output row explicitly after `P @ V`.
                                        mask_vals[r * valid_sk..(r + 1) * valid_sk].fill(0.0_f32);
                                        zero_rows.push(r);
                                    }
                                }
                                mask_bytes.clear();
                                for &v in &mask_vals {
                                    mask_bytes.extend_from_slice(&v.to_le_bytes());
                                }
                                arena.upload_at_sync(
                                    ws.offset as usize + mask_off_rel,
                                    &mask_bytes,
                                    stream,
                                )?;
                                cuda.ops().add_f32_inplace(
                                    scores_f32,
                                    mask_f32,
                                    (tile_q * valid_sk) as i64,
                                    stream,
                                )?;
                                cv.scale_softmax_rows_f32(
                                    scores_f32, None, 1, 1, tile_q, valid_sk, stream,
                                )?;
                                cuda.cublas().matmul_nn_f32(
                                    scores_f32,
                                    v_f32,
                                    out_f32,
                                    tile_q,
                                    hd,
                                    valid_sk,
                                    cuda.cublas_workspace(),
                                    stream,
                                )?;
                                for &r in &zero_rows {
                                    cuda.driver_arc().memset_d8_on_stream(
                                        out_f32 + (r * hd * 4) as u64,
                                        0,
                                        hd * 4,
                                        stream,
                                    )?;
                                }
                                let o_src = if let Some(code) = cast_code {
                                    cuda.ops().cast_dtype(
                                        out_f32,
                                        out_raw,
                                        (tile_q * hd) as i64,
                                        0,
                                        code,
                                        stream,
                                    )?;
                                    out_raw
                                } else {
                                    out_f32
                                };
                                cuda.memcpy_2d_dtod_async(
                                    ot_dst,
                                    q_pitch,
                                    hi * head_width,
                                    o_src,
                                    head_width,
                                    0,
                                    head_width,
                                    tile_q,
                                )?;
                            }
                        }
                        if valid_sq < phys_sq {
                            let pad_off = (valid_sq * q_pitch) as u64;
                            let pad_bytes = (phys_sq - valid_sq) * q_pitch;
                            cuda.driver_arc().memset_d8_on_stream(
                                ob_base + pad_off,
                                0,
                                pad_bytes,
                                stream,
                            )?;
                        }
                    }
                    Ok(())
                };

                let res = if node.sequence_parallel && self.prepared_ulysses_rank.is_distributed() {
                    let pg = self.dist.as_deref().ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: "prepared distributed Ulysses rank missing attached ProcessGroup"
                            .to_owned(),
                    })?;
                    let meta = node.ulysses_meta.as_ref();
                    let dist_res = UlyssesShardPlan::from_local_attention_with_global(
                        self.prepared_ulysses_rank,
                        phys_sq_full,
                        phys_sk_full,
                        meta.map(|m| m.global_seq_q),
                        meta.map(|m| m.global_seq_kv),
                        heads,
                        kv_heads,
                        hd,
                    )
                    .map_err(|e| Error::Config(e.to_string()))
                    .and_then(|shard| {
                        pg.ulysses_cross_sdpa_with_local(
                            &self.engine,
                            q_ptr,
                            k_ptr,
                            v_ptr,
                            out_ptr,
                            shard.padded_seq_len,
                            shard.padded_kv_seq_len,
                            heads,
                            hd,
                            |q_h, k_h, v_h, o_h, h_l| {
                                run_masked(
                                    q_h,
                                    k_h,
                                    v_h,
                                    o_h,
                                    1,
                                    self.prepared_ulysses_rank.rank * h_l,
                                    h_l,
                                    h_l,
                                    shard.padded_seq_len,
                                    shard.padded_kv_seq_len,
                                    shard.seq_len,
                                    shard.kv_seq_len,
                                )
                            },
                        )
                    });
                    if dist_res.is_err() {
                        self.abort_distributed_on_error();
                    }
                    dist_res
                } else {
                    let meta = node.ulysses_meta.as_ref();
                    let valid_sq = meta.map_or(phys_sq_full, |m| m.global_seq_q.min(phys_sq_full));
                    let valid_sk = meta.map_or(phys_sk_full, |m| m.global_seq_kv.min(phys_sk_full));
                    run_masked(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        out_ptr,
                        batch,
                        0,
                        heads,
                        kv_heads,
                        phys_sq_full,
                        phys_sk_full,
                        valid_sq,
                        valid_sk,
                    )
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

                if q_out != q_ptr {
                    cuda.dtod_async(q_out, q_ptr, input_slices[0].1.len as usize)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }
                if k_out != k_ptr {
                    cuda.dtod_async(k_out, k_ptr, input_slices[1].1.len as usize)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }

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
                let gate_ptr = in_ptr(0)?;
                let up_ptr = in_ptr(1)?;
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
                    // cuDNN in the planned slice; im2col + cuBLASLt in its halves when cuDNN
                    // declines. Nothing is allocated after Ready.
                    DType::Bf16 => {
                        let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "CUDA BF16 Conv2d requires conv_vae sidecar ops".to_owned(),
                        })?;
                        let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "CUDA BF16 Conv2d requires workspace slice".to_owned(),
                        })?;
                        let (base, len) = (ptr_of(ws)?, ws.len as usize);
                        let view = |(at, bytes): (usize, usize)| ArenaSliceMemView {
                            ptr: base + at as u64,
                            bytes,
                        };
                        let (c_in, c_out) = (*in_channels, *out_channels);
                        let spans = cv
                            .conv2d_bf16_cudnn_bytes(
                                batch, c_in, h_in, w_in, c_out, *kernel, *stride, *padding,
                            )
                            .and_then(|need| bf16_conv2d_cudnn_spans(need, len));
                        let ran = match spans {
                            Some((scratch, workspace)) => cv
                                .conv2d_bf16_cudnn_planned(
                                    x_ptr,
                                    w_ptr,
                                    out_ptr,
                                    batch,
                                    c_in,
                                    h_in,
                                    w_in,
                                    c_out,
                                    *kernel,
                                    *stride,
                                    *padding,
                                    &view(scratch),
                                    &view(workspace),
                                    stream,
                                )
                                .map_err(|e| map_strassen_err(&node.name, 0, e))?,
                            None => false,
                        };
                        if !ran {
                            let (col, conv_out) = conv2d_im2col_halves(len);
                            return cv
                                .conv2d_bf16_im2col(
                                    cuda.cublas(),
                                    x_ptr,
                                    w_ptr,
                                    b_ptr,
                                    out_ptr,
                                    batch,
                                    c_in,
                                    h_in,
                                    w_in,
                                    c_out,
                                    kernel[0],
                                    kernel[1],
                                    padding[0],
                                    padding[1],
                                    stride[0],
                                    stride[1],
                                    &view(col),
                                    &view(conv_out),
                                    cuda.cublas_workspace(),
                                    stream,
                                )
                                .map_err(|e| map_strassen_err(&node.name, 0, e));
                        }
                        if let Some(bp) = b_ptr {
                            cv.add_nchw_bias_bf16(out_ptr, bp, batch, c_out, h_out * w_out, stream)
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
                let a_ptr = in_ptr(0)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let res = match ew {
                    ElementwiseOp::Add => {
                        let b_ptr = in_ptr(1)?;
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
                                cuda.ops()
                                    .add_f32_inplace(out_ptr, b_ptr, numel as i64, stream)
                            }
                            dt => Err(Error::Unsupported(format!(
                                "CUDA Add unsupported dtype {dt}"
                            ))),
                        }
                    }
                    ElementwiseOp::Sub => {
                        let b_ptr = in_ptr(1)?;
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
                                cuda.ops()
                                    .add_f32_inplace(out_ptr, a_ptr, numel as i64, stream)
                            }
                            dt => Err(Error::Unsupported(format!(
                                "CUDA Sub unsupported dtype {dt}"
                            ))),
                        }
                    }
                    ElementwiseOp::Mul => {
                        let b_ptr = in_ptr(1)?;
                        let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "CUDA Mul requires conv_vae ops".to_owned(),
                        })?;
                        cv.mul_elementwise(out_desc.dtype, a_ptr, b_ptr, out_ptr, numel, stream)
                    }
                    ElementwiseOp::ScaleBy => {
                        let s_ptr = in_ptr(1)?;
                        let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "CUDA ScaleBy requires conv_vae ops".to_owned(),
                        })?;
                        cv.mul_spatial_gate_nchw(
                            out_desc.dtype,
                            a_ptr,
                            s_ptr,
                            out_ptr,
                            1,
                            numel,
                            1,
                            stream,
                        )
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
                            cuda.ops()
                                .gelu_tanh_bf16(a_ptr, out_ptr, numel as i64, stream)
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
                    ElementwiseOp::Relu
                    | ElementwiseOp::GeluErf
                    | ElementwiseOp::Sigmoid
                    | ElementwiseOp::TwoSigmoid
                    | ElementwiseOp::LeakyRelu(_)
                    | ElementwiseOp::Softplus => {
                        let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "CUDA unary activation requires conv_vae ops".to_owned(),
                        })?;
                        let (code, param) = match ew {
                            ElementwiseOp::Relu => (0, 0.0_f32),
                            ElementwiseOp::GeluErf => (1, 0.0_f32),
                            ElementwiseOp::Sigmoid => (2, 0.0_f32),
                            ElementwiseOp::TwoSigmoid => (3, 0.0_f32),
                            ElementwiseOp::LeakyRelu(s) => (4, s.to_f32()),
                            ElementwiseOp::Softplus => (5, 0.0_f32),
                            _ => unreachable!(),
                        };
                        cv.unary(out_desc.dtype, a_ptr, out_ptr, code, param, numel, stream)
                    }
                    ElementwiseOp::Clamp { min, max } => {
                        if out_ptr != a_ptr {
                            cuda.dtod_async(out_ptr, a_ptr, input_slices[0].1.len as usize)
                                .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        }
                        let (lo, hi) = (min.to_f32(), max.to_f32());
                        match out_desc.dtype {
                            DType::Bf16 => {
                                cuda.ops()
                                    .clamp_bf16_inplace(out_ptr, lo, hi, numel as i64, stream)
                            }
                            DType::Fp16 => {
                                cuda.ops()
                                    .clamp_f16_inplace(out_ptr, lo, hi, numel as i64, stream)
                            }
                            DType::F32 => {
                                cuda.ops()
                                    .clamp_f32_inplace(out_ptr, lo, hi, numel as i64, stream)
                            }
                            dt => Err(Error::Unsupported(format!(
                                "CUDA Clamp unsupported dtype {dt}"
                            ))),
                        }
                    }
                };
                res.map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::QuickGelu => {
                let in_desc = input_descs[0];
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let a_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA QuickGelu requires workspace slice".to_owned(),
                })?;
                let ws_ptr = ptr_of(ws)?;
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA QuickGelu requires conv_vae sidecar ops".to_owned(),
                })?;
                match in_desc.dtype {
                    DType::Bf16 => {
                        cv.scale_bf16(a_ptr, ws_ptr, 1.702, numel, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        cuda.ops()
                            .sigmoid_mul_bf16(a_ptr, ws_ptr, out_ptr, numel as i64, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))
                    }
                    DType::F32 => {
                        cuda.dtod_async(ws_ptr, a_ptr, numel * 4)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        cuda.ops()
                            .scale_f32_inplace(ws_ptr, 1.702, numel as i64, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        cv.unary(DType::F32, ws_ptr, ws_ptr, 2, 0.0, numel, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        cv.mul_elementwise(DType::F32, a_ptr, ws_ptr, out_ptr, numel, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))
                    }
                    DType::Fp16 => {
                        let buf_bytes = (numel * 4).next_multiple_of(256);
                        let buf_a = ws_ptr;
                        let buf_b = ws_ptr + buf_bytes as u64;
                        cuda.ops()
                            .cast_dtype(a_ptr, buf_a, numel as i64, 2, 0, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        cuda.dtod_async(buf_b, buf_a, numel * 4)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        cuda.ops()
                            .scale_f32_inplace(buf_b, 1.702, numel as i64, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        cv.unary(DType::F32, buf_b, buf_b, 2, 0.0, numel, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        cv.mul_elementwise(DType::F32, buf_a, buf_b, buf_a, numel, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        cuda.ops()
                            .cast_dtype(buf_a, out_ptr, numel as i64, 0, 2, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))
                    }
                    dt => Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!("CUDA QuickGelu unsupported dtype {dt}"),
                    }),
                }
            }
            OpKind::Expand { target_shape } => {
                let in_desc = input_descs[0];
                let out_rank = target_shape.len();
                let in_rank = in_desc.shape.len();
                let pad = out_rank.saturating_sub(in_rank);
                let mut in_strides = vec![1i64; in_rank];
                for d in (0..in_rank.saturating_sub(1)).rev() {
                    in_strides[d] = in_strides[d + 1] * (in_desc.shape[d + 1] as i64);
                }
                let shape_i64: Vec<i64> = target_shape.iter().map(|&d| d as i64).collect();
                let mut strides_i64 = vec![0i64; out_rank];
                for (od, dst) in strides_i64.iter_mut().enumerate() {
                    if od >= pad {
                        let id = od - pad;
                        *dst = if in_desc.shape[id] == 1 {
                            0
                        } else {
                            in_strides[id]
                        };
                    }
                }
                let src_ptr = ptr_of(&input_slices[0].1)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                cuda.ops()
                    .copy_strided(
                        src_ptr,
                        dst_ptr,
                        &shape_i64,
                        &strides_i64,
                        in_desc.dtype.byte_size() as i32,
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::ScaleBy => {
                let x_desc = input_descs[0];
                let s_desc = input_descs[1];
                let numel = x_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let s_ptr = ptr_of(&input_slices[1].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA ScaleBy requires workspace slice".to_owned(),
                })?;
                let ws_ptr = ptr_of(ws)?;
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA ScaleBy requires conv_vae sidecar ops".to_owned(),
                })?;
                if x_desc.dtype == s_desc.dtype {
                    cuda.ops()
                        .copy_strided(
                            s_ptr,
                            ws_ptr,
                            &[numel as i64],
                            &[0],
                            x_desc.dtype.byte_size() as i32,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    cv.mul_elementwise(x_desc.dtype, x_ptr, ws_ptr, out_ptr, numel, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else {
                    let buf_bytes = (numel * 4).next_multiple_of(256);
                    let buf_a = ws_ptr;
                    let buf_b = ws_ptr + buf_bytes as u64;
                    let x_code = dtype_to_cast_code(x_desc.dtype)?;
                    cuda.ops()
                        .cast_dtype(x_ptr, buf_a, numel as i64, x_code, 0, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    cuda.ops()
                        .copy_strided(s_ptr, buf_b, &[numel as i64], &[0], 4, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    cv.mul_elementwise(DType::F32, buf_a, buf_b, buf_a, numel, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    cuda.ops()
                        .cast_dtype(buf_a, out_ptr, numel as i64, 0, x_code, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                }
            }
            OpKind::ShardSequence { axis, global_len } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let src_ptr = ptr_of(&input_slices[0].1)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                let ws_rank = self.prepared_ulysses_rank;
                let eb = in_desc.dtype.byte_size();
                let outer: usize = in_desc.shape[..*axis].iter().product();
                let inner: usize = in_desc.shape[*axis + 1..].iter().product();
                let in_axis = in_desc.shape[*axis];
                let out_axis = out_desc.shape[*axis];
                let start = if ws_rank.is_distributed() {
                    ws_rank.rank * out_axis
                } else {
                    0
                };
                let valid = (*global_len)
                    .min(in_axis)
                    .saturating_sub(start)
                    .min(out_axis);
                if valid < out_axis {
                    cuda.driver_arc()
                        .memset_d8_on_stream(dst_ptr, 0, output_slices[0].1.len as usize, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }
                if valid == 0 {
                    return Ok(());
                }
                if outer == 1 && start == 0 && valid == in_axis && valid == out_axis {
                    return cuda
                        .dtod_async(dst_ptr, src_ptr, input_slices[0].1.len as usize)
                        .map_err(|e| map_strassen_err(&node.name, 0, e));
                }
                let width_bytes = valid * inner * eb;
                let src_pitch = in_axis * inner * eb;
                let dst_pitch = out_axis * inner * eb;
                let src_x = start * inner * eb;
                if outer == 1 {
                    cuda.dtod_async(dst_ptr, src_ptr + src_x as u64, width_bytes)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else {
                    cuda.memcpy_2d_dtod_async(
                        dst_ptr,
                        dst_pitch,
                        0,
                        src_ptr,
                        src_pitch,
                        src_x,
                        width_bytes,
                        outer,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
                }
            }
            OpKind::GatherSequence { axis, global_len } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let src_ptr = ptr_of(&input_slices[0].1)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                let ws_rank = self.prepared_ulysses_rank;
                let eb = in_desc.dtype.byte_size();
                let outer: usize = out_desc.shape[..*axis].iter().product();
                let inner: usize = out_desc.shape[*axis + 1..].iter().product();
                let in_axis = in_desc.shape[*axis];
                let out_axis = out_desc.shape[*axis];
                if ws_rank.is_distributed() {
                    let pg = self.dist.as_deref().ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: "prepared distributed Ulysses rank missing attached ProcessGroup"
                            .to_owned(),
                    })?;
                    let inner_bytes = inner * eb;
                    let rank_byte_counts: Vec<usize> = (0..ws_rank.world_size)
                        .map(|r| {
                            let valid_r = (*global_len).saturating_sub(r * in_axis).min(in_axis);
                            valid_r * inner_bytes
                        })
                        .collect();
                    let my_bytes = rank_byte_counts[ws_rank.rank];
                    for o in 0..outer {
                        let send_p = src_ptr + (o * in_axis * inner_bytes) as u64;
                        let recv_p = dst_ptr + (o * out_axis * inner_bytes) as u64;
                        let res = pg.all_gather_bytes_ragged(
                            &self.engine,
                            (my_bytes > 0).then_some(send_p),
                            my_bytes,
                            &rank_byte_counts,
                            recv_p,
                        );
                        if let Err(e) = res {
                            self.abort_distributed_on_error();
                            return Err(map_strassen_err(&node.name, 0, e));
                        }
                    }
                    Ok(())
                } else if outer == 1 && in_axis == out_axis {
                    cuda.dtod_async(dst_ptr, src_ptr, output_slices[0].1.len as usize)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else {
                    let copy_len = (*global_len).min(in_axis).min(out_axis);
                    let width_bytes = copy_len * inner * eb;
                    let src_pitch = in_axis * inner * eb;
                    let dst_pitch = out_axis * inner * eb;
                    if outer == 1 {
                        cuda.dtod_async(dst_ptr, src_ptr, width_bytes)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))
                    } else {
                        cuda.memcpy_2d_dtod_async(
                            dst_ptr,
                            dst_pitch,
                            0,
                            src_ptr,
                            src_pitch,
                            0,
                            width_bytes,
                            outer,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                    }
                }
            }
            OpKind::Moe {
                experts,
                top_k,
                in_features,
                hidden,
                act,
                router,
                router_weight,
                router_bias,
                expert_weights,
                shared_weights,
                ..
            } => {
                let router_score = &router.score;
                let renormalize = &router.renorm;
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let tokens = numel / (*in_features).max(1);
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA Moe requires workspace slice".to_owned(),
                })?;
                let ws_base = ptr_of(ws)?;
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA Moe requires conv_vae sidecar ops".to_owned(),
                })?;
                let eb = in_desc.dtype.byte_size();
                let x_code = dtype_to_cast_code(in_desc.dtype)?;
                let x_f32_bytes = (tokens * *in_features * 4).next_multiple_of(256);
                let rw_f32_bytes = (*experts * *in_features * 4).next_multiple_of(256);
                let logits_bytes = (tokens * *experts * 4).next_multiple_of(256);
                let acc_bytes = x_f32_bytes;
                let exp_f32_bytes = x_f32_bytes;
                let gather_x_bytes = (tokens * *in_features * eb).next_multiple_of(256);
                let exp_out_bytes = gather_x_bytes;
                let mid_bytes = (tokens * *hidden * eb).next_multiple_of(256);
                let total_need = (x_f32_bytes
                    + rw_f32_bytes
                    + logits_bytes
                    + acc_bytes
                    + exp_f32_bytes
                    + gather_x_bytes
                    + exp_out_bytes
                    + mid_bytes * 2) as u64;
                if ws.len < total_need {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "CUDA Moe workspace {} B < needed {} B",
                            ws.len, total_need
                        ),
                    });
                }
                let x_f32 = ws_base;
                let rw_f32 = x_f32 + x_f32_bytes as u64;
                let logits_off_rel = x_f32_bytes + rw_f32_bytes;
                let logits_f32 = ws_base + logits_off_rel as u64;
                let acc_f32 = logits_f32 + logits_bytes as u64;
                let exp_f32 = acc_f32 + acc_bytes as u64;
                let gather_x = exp_f32 + exp_f32_bytes as u64;
                let exp_out = gather_x + gather_x_bytes as u64;
                let mid_a = exp_out + exp_out_bytes as u64;
                let mid_b = mid_a + mid_bytes as u64;

                if in_desc.dtype == DType::F32 {
                    cuda.dtod_async(x_f32, x_ptr, tokens * *in_features * 4)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                } else {
                    cuda.ops()
                        .cast_dtype(
                            x_ptr,
                            x_f32,
                            (tokens * *in_features) as i64,
                            x_code,
                            0,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }
                let rw_ptr = resolve_cuda_weight_ptr(state, router_weight, weight_slot)?;
                let rw_dt = weight_dtype(router_weight)?;
                if rw_dt == DType::F32 {
                    cuda.dtod_async(rw_f32, rw_ptr, *experts * *in_features * 4)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                } else {
                    cuda.ops()
                        .cast_dtype(
                            rw_ptr,
                            rw_f32,
                            (*experts * *in_features) as i64,
                            dtype_to_cast_code(rw_dt)?,
                            0,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }
                cuda.cublas()
                    .linear_f32(
                        x_f32,
                        rw_f32,
                        logits_f32,
                        tokens,
                        *experts,
                        *in_features,
                        cuda.cublas_workspace(),
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                if let Some(rb) = router_bias {
                    let rb_ptr = resolve_cuda_weight_ptr(state, rb, weight_slot)?;
                    let rb_dt = weight_dtype(rb)?;
                    let rb_f32 = if rb_dt == DType::F32 {
                        rb_ptr
                    } else {
                        cuda.ops()
                            .cast_dtype(
                                rb_ptr,
                                acc_f32,
                                *experts as i64,
                                dtype_to_cast_code(rb_dt)?,
                                0,
                                stream,
                            )
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        acc_f32
                    };
                    cv.add_bias_f32(logits_f32, rb_f32, tokens, *experts, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }

                let mut logits_bytes_host = vec![0u8; tokens * *experts * 4];
                arena
                    .download_at_sync(
                        ws.offset as usize + logits_off_rel,
                        &mut logits_bytes_host,
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); *experts];
                let mut scores = vec![0.0_f32; *experts];
                for t in 0..tokens {
                    let row = &logits_bytes_host[t * *experts * 4..(t + 1) * *experts * 4];
                    let row_logits: Vec<f32> = row
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    match router_score {
                        RouterScore::Softmax => {
                            let max_l =
                                row_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let mut sum = 0.0_f32;
                            for (e, &l) in row_logits.iter().enumerate() {
                                let v = (l - max_l).exp();
                                scores[e] = v;
                                sum += v;
                            }
                            let inv = if sum > 0.0 { 1.0_f32 / sum } else { 0.0 };
                            for s in &mut scores {
                                *s *= inv;
                            }
                        }
                        RouterScore::Sigmoid => {
                            for (e, &l) in row_logits.iter().enumerate() {
                                scores[e] = 1.0_f32 / (1.0_f32 + (-l).exp());
                            }
                        }
                    }
                    let mut order: Vec<usize> = (0..*experts).collect();
                    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
                    let mut chosen: Vec<(usize, f32)> = order
                        .into_iter()
                        .take(*top_k)
                        .map(|e| (e, scores[e]))
                        .collect();
                    if *renormalize {
                        let sum: f32 = chosen.iter().map(|&(_, w)| w).sum();
                        if sum > 0.0 {
                            for (_, w) in &mut chosen {
                                *w /= sum;
                            }
                        }
                    }
                    for (e, w) in chosen {
                        by_expert[e].push((t, w));
                    }
                }

                cuda.driver_arc()
                    .memset_d8_on_stream(acc_f32, 0, tokens * *in_features * 4, stream)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                let row_eb = (*in_features * eb) as u64;
                let row_f32_b = (*in_features * 4) as u64;
                for (e, assigned) in by_expert.iter().enumerate() {
                    if assigned.is_empty() {
                        continue;
                    }
                    let m = assigned.len();
                    for (slot_i, &(tok_i, _)) in assigned.iter().enumerate() {
                        cuda.dtod_async(
                            gather_x + (slot_i as u64) * row_eb,
                            x_ptr + (tok_i as u64) * row_eb,
                            *in_features * eb,
                        )
                        .map_err(|err| map_strassen_err(&node.name, 0, err))?;
                    }
                    launch_cuda_moe_expert_ffn(
                        cuda,
                        cv,
                        state,
                        &node.name,
                        in_desc.dtype,
                        *act,
                        &expert_weights[e],
                        weight_slot,
                        gather_x,
                        exp_out,
                        mid_a,
                        mid_b,
                        m,
                        *in_features,
                        *hidden,
                        stream,
                    )?;
                    if in_desc.dtype == DType::F32 {
                        cuda.dtod_async(exp_f32, exp_out, m * *in_features * 4)
                            .map_err(|err| map_strassen_err(&node.name, 0, err))?;
                    } else {
                        cuda.ops()
                            .cast_dtype(
                                exp_out,
                                exp_f32,
                                (m * *in_features) as i64,
                                x_code,
                                0,
                                stream,
                            )
                            .map_err(|err| map_strassen_err(&node.name, 0, err))?;
                    }
                    for (slot_i, &(tok_i, w)) in assigned.iter().enumerate() {
                        let e_row = exp_f32 + (slot_i as u64) * row_f32_b;
                        let dst_row = acc_f32 + (tok_i as u64) * row_f32_b;
                        cuda.ops()
                            .scale_f32_inplace(e_row, w, *in_features as i64, stream)
                            .map_err(|err| map_strassen_err(&node.name, 0, err))?;
                        cuda.ops()
                            .add_f32_inplace(dst_row, e_row, *in_features as i64, stream)
                            .map_err(|err| map_strassen_err(&node.name, 0, err))?;
                    }
                }
                for sw in shared_weights {
                    launch_cuda_moe_expert_ffn(
                        cuda,
                        cv,
                        state,
                        &node.name,
                        in_desc.dtype,
                        *act,
                        sw,
                        weight_slot,
                        x_ptr,
                        exp_out,
                        mid_a,
                        mid_b,
                        tokens,
                        *in_features,
                        *hidden,
                        stream,
                    )?;
                    if in_desc.dtype == DType::F32 {
                        cuda.ops()
                            .add_f32_inplace(
                                acc_f32,
                                exp_out,
                                (tokens * *in_features) as i64,
                                stream,
                            )
                            .map_err(|err| map_strassen_err(&node.name, 0, err))?;
                    } else {
                        cuda.ops()
                            .cast_dtype(
                                exp_out,
                                exp_f32,
                                (tokens * *in_features) as i64,
                                x_code,
                                0,
                                stream,
                            )
                            .map_err(|err| map_strassen_err(&node.name, 0, err))?;
                        cuda.ops()
                            .add_f32_inplace(
                                acc_f32,
                                exp_f32,
                                (tokens * *in_features) as i64,
                                stream,
                            )
                            .map_err(|err| map_strassen_err(&node.name, 0, err))?;
                    }
                }
                if out_desc.dtype == DType::F32 {
                    cuda.dtod_async(out_ptr, acc_f32, tokens * *in_features * 4)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else {
                    cuda.ops()
                        .cast_dtype(
                            acc_f32,
                            out_ptr,
                            (tokens * *in_features) as i64,
                            0,
                            dtype_to_cast_code(out_desc.dtype)?,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                }
            }
            OpKind::TimestepEmbedding {
                dim,
                scale,
                cos_first,
                shift,
                max_period,
                round_input,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_slice = &input_slices[0].1;
                let out_slice = &output_slices[0].1;
                let mut t_bytes = vec![0u8; in_slice.len as usize];
                if !t_bytes.is_empty() {
                    arena
                        .download_at_sync(in_slice.offset as usize, &mut t_bytes, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }
                let out_bytes = compute_timestep_embedding_bytes(
                    &t_bytes,
                    in_desc,
                    out_desc,
                    *dim,
                    scale.to_f32(),
                    *cos_first,
                    shift.to_f32(),
                    max_period.to_f32(),
                    *round_input,
                    &node.name,
                )?;
                if !out_bytes.is_empty() {
                    arena
                        .upload_at_sync(out_slice.offset as usize, &out_bytes, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }
                Ok(())
            }
            OpKind::Tap { name } => {
                let in_slice = &input_slices[0].1;
                let out_slice = &output_slices[0].1;
                let src_ptr = ptr_of(in_slice)?;
                let dst_ptr = ptr_of(out_slice)?;
                let len = in_slice.len as usize;
                if len > 0 {
                    cuda.dtod_async(dst_ptr, src_ptr, len)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }
                if let Some(sink) = self.tap_sink.as_ref() {
                    let mut host_bytes = vec![0u8; len];
                    if len > 0 {
                        arena
                            .download_at_sync(in_slice.offset as usize, &mut host_bytes, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    }
                    sink(name, input_descs[0], &host_bytes);
                }
                Ok(())
            }
            OpKind::Cast { target } => {
                let in_desc = input_descs[0];
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let src_code = dtype_to_cast_code(in_desc.dtype)?;
                let dst_code = dtype_to_cast_code(*target)?;
                let src_ptr = in_ptr(0)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                cuda.ops()
                    .cast_dtype(src_ptr, dst_ptr, numel as i64, src_code, dst_code, stream)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::Reshape { .. } => {
                let src_ptr = in_ptr(0)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                if dst_ptr == src_ptr {
                    return Ok(());
                }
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
            OpKind::SliceAt { axis, len } => {
                let in_desc = input_descs[0];
                let mut raw = [0u8; 8];
                arena
                    .download_at_sync(input_slices[1].1.offset as usize, &mut raw, stream)
                    .map_err(|e| map_strassen_err(&node.name, 8, e))?;
                let start_i64 = i64::from_le_bytes(raw);
                let in_axis = in_desc.shape[*axis];
                let start = usize::try_from(start_i64).map_err(|_| ExecError::Backend {
                    context: node.name.clone(),
                    detail: format!("slice_at negative start {start_i64}"),
                })?;
                let end = start.checked_add(*len).ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: format!("slice_at start {start} + len {len} overflow"),
                })?;
                if end > in_axis {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "slice_at [{start}..{end}) out of bounds for axis {axis} len {in_axis}"
                        ),
                    });
                }
                let elem_bytes = in_desc.dtype.byte_size();
                let outer: usize = in_desc.shape[..*axis].iter().product();
                let inner: usize = in_desc.shape[*axis + 1..].iter().product();
                let src_ptr = ptr_of(&input_slices[0].1)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                let row_width_bytes = (*len) * inner * elem_bytes;
                let src_pitch = in_axis * inner * elem_bytes;
                let src_x_bytes = start * inner * elem_bytes;
                if outer == 1 {
                    cuda.dtod_async(dst_ptr, src_ptr + src_x_bytes as u64, row_width_bytes)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else {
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
            OpKind::WriteSlice { axes, const_starts } => {
                let base_desc = input_descs[0];
                let upd_desc = input_descs[1];
                let base_ptr = ptr_of(&input_slices[0].1)?;
                let upd_ptr = ptr_of(&input_slices[1].1)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                cuda.dtod_async(dst_ptr, base_ptr, input_slices[0].1.len as usize)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                let mut axis_starts = vec![0usize; base_desc.shape.len()];
                let mut bound_cursor = 2usize;
                for (&ax, &st) in axes.iter().zip(const_starts.iter()) {
                    let s = match st {
                        Some(v) => v,
                        None => {
                            let mut raw = [0u8; 8];
                            arena
                                .download_at_sync(
                                    input_slices[bound_cursor].1.offset as usize,
                                    &mut raw,
                                    stream,
                                )
                                .map_err(|e| map_strassen_err(&node.name, 8, e))?;
                            bound_cursor += 1;
                            let v = i64::from_le_bytes(raw);
                            usize::try_from(v).map_err(|_| ExecError::Backend {
                                context: node.name.clone(),
                                detail: format!("write_slice negative start {v} on axis {ax}"),
                            })?
                        }
                    };
                    axis_starts[ax] = s;
                }
                let runs = crate::exec::tensor_store::compute_write_slice_runs(
                    &base_desc.shape,
                    &upd_desc.shape,
                    &axis_starts,
                    base_desc.dtype.byte_size(),
                    &node.name,
                )?;
                for (dst_off, src_off, len) in runs {
                    cuda.dtod_async(dst_ptr + dst_off as u64, upd_ptr + src_off as u64, len)
                        .map_err(|e| map_strassen_err(&node.name, len as u64, e))?;
                }
                Ok(())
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
            OpKind::WeightConst { weight } => {
                let w_ptr = resolve_cuda_weight_ptr(state, weight, weight_slot)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                let out_desc = output_descs[0];
                let w_dt = weight_dtype(weight).ok();
                if w_dt == Some(out_desc.dtype) || w_dt.is_none() {
                    cuda.dtod_async(dst_ptr, w_ptr, output_slices[0].1.len as usize)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else {
                    let src_dt = w_dt.expect("checked Some");
                    let cast_code = |dt: DType| -> Result<i32, ExecError> {
                        match dt {
                            DType::F32 => Ok(0),
                            DType::Bf16 => Ok(1),
                            DType::Fp16 => Ok(2),
                            other => Err(ExecError::Backend {
                                context: node.name.clone(),
                                detail: format!("WeightConst unsupported cast dtype {other}"),
                            }),
                        }
                    };
                    let numel = out_desc.numel().map_err(|e| ExecError::Backend {
                        context: node.name.clone(),
                        detail: e.to_string(),
                    })?;
                    cuda.ops()
                        .cast_dtype(
                            w_ptr,
                            dst_ptr,
                            numel as i64,
                            cast_code(src_dt)?,
                            cast_code(out_desc.dtype)?,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                }
            }
            OpKind::Permute { dims } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let rank = in_desc.shape.len();
                let mut in_strides = vec![1usize; rank];
                for d in (0..rank.saturating_sub(1)).rev() {
                    in_strides[d] = in_strides[d + 1] * in_desc.shape[d + 1];
                }
                let shape_i64: Vec<i64> = out_desc.shape.iter().map(|&d| d as i64).collect();
                let strides_i64: Vec<i64> = dims.iter().map(|&ax| in_strides[ax] as i64).collect();
                let src_ptr = ptr_of(&input_slices[0].1)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                cuda.ops()
                    .copy_strided(
                        src_ptr,
                        dst_ptr,
                        &shape_i64,
                        &strides_i64,
                        in_desc.dtype.byte_size() as i32,
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::PixelShuffle { factor } => {
                let in_desc = input_descs[0];
                let r = *factor;
                let [b, c_in, h, w] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let src_ptr = ptr_of(&input_slices[0].1)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                if r <= 1 {
                    return cuda
                        .dtod_async(dst_ptr, src_ptr, input_slices[0].1.len as usize)
                        .map_err(|e| map_strassen_err(&node.name, 0, e));
                }
                let r2 = r * r;
                let c_out = c_in / r2;
                let shape_i64 = [
                    b as i64,
                    c_out as i64,
                    h as i64,
                    r as i64,
                    w as i64,
                    r as i64,
                ];
                let strides_i64 = [
                    (c_out * r2 * h * w) as i64,
                    (r2 * h * w) as i64,
                    w as i64,
                    (r * h * w) as i64,
                    1i64,
                    (h * w) as i64,
                ];
                cuda.ops()
                    .copy_strided(
                        src_ptr,
                        dst_ptr,
                        &shape_i64,
                        &strides_i64,
                        in_desc.dtype.byte_size() as i32,
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::Pad { pads } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let src_ptr = ptr_of(&input_slices[0].1)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                let in_bytes = input_slices[0].1.len as usize;
                let out_bytes = output_slices[0].1.len as usize;
                let last_padded = pads.iter().rposition(|&(b, a)| b != 0 || a != 0);
                let Some(lp) = last_padded else {
                    return cuda
                        .dtod_async(dst_ptr, src_ptr, in_bytes)
                        .map_err(|e| map_strassen_err(&node.name, 0, e));
                };
                cuda.driver_arc()
                    .memset_d8_on_stream(dst_ptr, 0, out_bytes, stream)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                if in_bytes == 0 {
                    return Ok(());
                }
                let eb = in_desc.dtype.byte_size();
                let rank = in_desc.shape.len();
                let tail_elems: usize = in_desc.shape[lp + 1..].iter().product();
                if lp == 0 {
                    let dst_off = (pads[0].0 * tail_elems * eb) as u64;
                    return cuda
                        .dtod_async(dst_ptr + dst_off, src_ptr, in_bytes)
                        .map_err(|e| map_strassen_err(&node.name, 0, e));
                }
                let mut in_strides = vec![1usize; rank];
                let mut out_strides = vec![1usize; rank];
                for d in (0..rank.saturating_sub(1)).rev() {
                    in_strides[d] = in_strides[d + 1] * in_desc.shape[d + 1];
                    out_strides[d] = out_strides[d + 1] * out_desc.shape[d + 1];
                }
                let width_bytes = in_desc.shape[lp] * tail_elems * eb;
                let src_pitch = width_bytes;
                let dst_pitch = out_desc.shape[lp] * tail_elems * eb;
                let dst_x_bytes = pads[lp].0 * tail_elems * eb;
                let height = in_desc.shape[lp - 1];
                let outer_rank = lp - 1;
                let outer_count: usize = in_desc.shape[..outer_rank].iter().product();
                for linear in 0..outer_count {
                    let mut rem = linear;
                    let mut src_elem = 0usize;
                    let mut dst_elem = pads[lp - 1].0 * out_strides[lp - 1];
                    for d in (0..outer_rank).rev() {
                        let coord = rem % in_desc.shape[d];
                        rem /= in_desc.shape[d];
                        src_elem += coord * in_strides[d];
                        dst_elem += (coord + pads[d].0) * out_strides[d];
                    }
                    cuda.memcpy_2d_dtod_async(
                        dst_ptr + (dst_elem * eb) as u64,
                        dst_pitch,
                        dst_x_bytes,
                        src_ptr + (src_elem * eb) as u64,
                        src_pitch,
                        0,
                        width_bytes,
                        height,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }
                Ok(())
            }
            OpKind::UpsampleNearest2x => {
                let in_desc = input_descs[0];
                let [b, c, h, w] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let src_ptr = ptr_of(&input_slices[0].1)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                if matches!(in_desc.dtype, DType::Bf16 | DType::Fp16)
                    && let Some(cv) = cuda.conv_vae_ops()
                {
                    return cv
                        .upsample_nearest_2x_bf16(src_ptr, dst_ptr, b, c, h, w, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e));
                }
                cuda.ops()
                    .copy_strided(
                        src_ptr,
                        dst_ptr,
                        &[(b * c) as i64, h as i64, 2, w as i64, 2],
                        &[(h * w) as i64, w as i64, 0, 1, 0],
                        in_desc.dtype.byte_size() as i32,
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::Pad2d {
                pad_bottom,
                pad_right,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let [b, c, h_in, w_in] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let h_out = out_desc.shape[2];
                let w_out = out_desc.shape[3];
                let src_ptr = ptr_of(&input_slices[0].1)?;
                let dst_ptr = ptr_of(&output_slices[0].1)?;
                if *pad_bottom == 0 && *pad_right == 0 {
                    return cuda
                        .dtod_async(dst_ptr, src_ptr, input_slices[0].1.len as usize)
                        .map_err(|e| map_strassen_err(&node.name, 0, e));
                }
                let eb = in_desc.dtype.byte_size();
                let out_bytes = output_slices[0].1.len as usize;
                cuda.driver_arc()
                    .memset_d8_on_stream(dst_ptr, 0, out_bytes, stream)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                let src_plane_bytes = (h_in * w_in * eb) as u64;
                let dst_plane_bytes = (h_out * w_out * eb) as u64;
                let src_pitch = w_in * eb;
                let dst_pitch = w_out * eb;
                for plane in 0..(b * c) {
                    let sp = src_ptr + (plane as u64) * src_plane_bytes;
                    let dp = dst_ptr + (plane as u64) * dst_plane_bytes;
                    cuda.memcpy_2d_dtod_async(dp, dst_pitch, 0, sp, src_pitch, 0, src_pitch, h_in)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }
                Ok(())
            }
            OpKind::BatchNorm2d {
                eps,
                abs_var,
                weight,
                bias,
                running_mean,
                running_var,
            } => {
                let in_desc = input_descs[0];
                let [batch, channels, h, w] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA BatchNorm2d requires conv_vae sidecar ops".to_owned(),
                })?;
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let w_ptr = resolve_cuda_weight_ptr(state, weight, weight_slot)?;
                let b_ptr = resolve_cuda_weight_ptr(state, bias, weight_slot)?;
                let m_ptr = resolve_cuda_weight_ptr(state, running_mean, weight_slot)?;
                let v_ptr = resolve_cuda_weight_ptr(state, running_var, weight_slot)?;
                cv.batch_norm_eval_nchw(
                    in_desc.dtype,
                    x_ptr,
                    w_ptr,
                    b_ptr,
                    m_ptr,
                    v_ptr,
                    out_ptr,
                    batch,
                    channels,
                    h * w,
                    eps.to_f32(),
                    *abs_var,
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::AdaptiveAvgPool2d => {
                let in_desc = input_descs[0];
                let [batch, channels, h, w] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA AdaptiveAvgPool2d requires conv_vae sidecar ops".to_owned(),
                })?;
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                cv.adaptive_avg_pool2d_1x1(
                    in_desc.dtype,
                    x_ptr,
                    out_ptr,
                    batch,
                    channels,
                    h * w,
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::Interpolate2dBilinear {
                out_h,
                out_w,
                align_corners,
            } => {
                let in_desc = input_descs[0];
                let [batch, channels, in_h, in_w] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                if in_h == *out_h && in_w == *out_w {
                    return cuda
                        .dtod_async(out_ptr, x_ptr, input_slices[0].1.len as usize)
                        .map_err(|e| map_strassen_err(&node.name, 0, e));
                }
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA Interpolate2dBilinear requires conv_vae sidecar ops".to_owned(),
                })?;
                cv.bilinear_interpolate_nchw(
                    in_desc.dtype,
                    x_ptr,
                    out_ptr,
                    batch,
                    channels,
                    in_h,
                    in_w,
                    *out_h,
                    *out_w,
                    *align_corners,
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::WindowPartitionShift {
                h,
                w,
                hp,
                wp,
                h_sp,
                w_sp,
                shift_h,
                shift_w,
            } => {
                let in_desc = input_descs[0];
                let batch = in_desc.shape[0];
                let c = in_desc.shape[2];
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA WindowPartitionShift requires conv_vae sidecar ops".to_owned(),
                })?;
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                cv.window_partition_shift(
                    in_desc.dtype,
                    x_ptr,
                    out_ptr,
                    batch,
                    *h,
                    *w,
                    *hp,
                    *wp,
                    c,
                    *h_sp,
                    *w_sp,
                    *shift_h,
                    *shift_w,
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::WindowAttention {
                num_heads,
                h_sp,
                w_sp,
                hp,
                wp,
                shift_h,
                shift_w,
                scale,
            } => {
                let qkv_desc = input_descs[0];
                let b_win = qkv_desc.shape[0];
                let c = qkv_desc.shape[2] / 3;
                let head_dim = c / *num_heads;
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA WindowAttention requires conv_vae sidecar ops".to_owned(),
                })?;
                let qkv_ptr = ptr_of(&input_slices[0].1)?;
                let rpb_ptr = if input_slices.len() >= 2 {
                    Some(ptr_of(&input_slices[1].1)?)
                } else {
                    None
                };
                let out_ptr = ptr_of(&output_slices[0].1)?;
                cv.window_attn(
                    qkv_desc.dtype,
                    qkv_ptr,
                    rpb_ptr,
                    out_ptr,
                    b_win,
                    *num_heads,
                    head_dim,
                    *h_sp,
                    *w_sp,
                    *hp,
                    *wp,
                    *shift_h,
                    *shift_w,
                    scale.to_f32(),
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::WindowUnpartitionUnshift {
                batch,
                h,
                w,
                hp,
                wp,
                h_sp,
                w_sp,
                shift_h,
                shift_w,
            } => {
                let in_desc = input_descs[0];
                let c = in_desc.shape[2];
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA WindowUnpartitionUnshift requires conv_vae sidecar ops"
                        .to_owned(),
                })?;
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                cv.window_unpartition_unshift(
                    in_desc.dtype,
                    x_ptr,
                    out_ptr,
                    *batch,
                    *h,
                    *w,
                    *hp,
                    *wp,
                    c,
                    *h_sp,
                    *w_sp,
                    *shift_h,
                    *shift_w,
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::DeformConv2d {
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                dilation,
                groups,
                has_mask,
                weight,
                bias,
            } => {
                if *groups != 1 {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!("CUDA DeformConv2d requires groups == 1, got {groups}"),
                    });
                }
                let in_desc = input_descs[0];
                let off_desc = input_descs[1];
                let out_desc = output_descs[0];
                let [batch, _, h_in, w_in] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let h_out = out_desc.shape[2];
                let w_out = out_desc.shape[3];
                let offset_groups = off_desc.shape[1] / (2 * kernel[0] * kernel[1]);
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA DeformConv2d requires conv_vae sidecar ops".to_owned(),
                })?;
                let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA DeformConv2d requires workspace slice".to_owned(),
                })?;
                let half = ((ws.len as usize) / 2) & !255;
                let ws_base = ptr_of(ws)?;
                let col_view = ArenaSliceMemView {
                    ptr: ws_base,
                    bytes: half,
                };
                let out_view = ArenaSliceMemView {
                    ptr: ws_base + half as u64,
                    bytes: (ws.len as usize) - half,
                };
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let off_ptr = ptr_of(&input_slices[1].1)?;
                let mask_ptr = if *has_mask {
                    Some(ptr_of(&input_slices[2].1)?)
                } else {
                    None
                };
                let w_ptr = resolve_cuda_weight_ptr(state, weight, weight_slot)?;
                let b_ptr = match bias {
                    Some(b) => Some(resolve_cuda_weight_ptr(state, b, weight_slot)?),
                    None => None,
                };
                let out_ptr = ptr_of(&output_slices[0].1)?;
                cv.deform_conv2d(
                    cuda.cublas(),
                    in_desc.dtype,
                    x_ptr,
                    off_ptr,
                    w_ptr,
                    b_ptr,
                    mask_ptr,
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
                    dilation[0],
                    dilation[1],
                    offset_groups,
                    h_out,
                    w_out,
                    &col_view,
                    &out_view,
                    cuda.cublas_workspace(),
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::MulSpatialGate => {
                let in_desc = input_descs[0];
                let [batch, channels, h, w] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA MulSpatialGate requires conv_vae sidecar ops".to_owned(),
                })?;
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let gate_ptr = ptr_of(&input_slices[1].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                cv.mul_spatial_gate_nchw(
                    in_desc.dtype,
                    x_ptr,
                    gate_ptr,
                    out_ptr,
                    batch,
                    channels,
                    h * w,
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::L2NormalizeRows { eps } => {
                let in_desc = input_descs[0];
                let cols = *in_desc.shape.last().unwrap_or(&1);
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / cols.max(1);
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA L2NormalizeRows requires conv_vae sidecar ops".to_owned(),
                })?;
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                cv.l2_normalize_rows_f32(x_ptr, out_ptr, rows, cols, eps.to_f32(), stream)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::BmmNT => {
                let a_desc = input_descs[0];
                let b_desc = input_descs[1];
                let rank = a_desc.shape.len();
                let batches: usize = a_desc.shape[..rank - 2].iter().product();
                let m = a_desc.shape[rank - 2];
                let k = a_desc.shape[rank - 1];
                let n = b_desc.shape[rank - 2];
                let a_base = ptr_of(&input_slices[0].1)?;
                let b_base = ptr_of(&input_slices[1].1)?;
                let out_base = ptr_of(&output_slices[0].1)?;
                let a_stride_bytes = (m * k * 4) as u64;
                let b_stride_bytes = (n * k * 4) as u64;
                let out_stride_bytes = (m * n * 4) as u64;
                for bi in 0..batches {
                    let bi64 = bi as u64;
                    cuda.cublas()
                        .linear_f32(
                            a_base + bi64 * a_stride_bytes,
                            b_base + bi64 * b_stride_bytes,
                            out_base + bi64 * out_stride_bytes,
                            m,
                            n,
                            k,
                            cuda.cublas_workspace(),
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }
                Ok(())
            }
            OpKind::ScaleSoftmaxRows { scales } => {
                let in_desc = input_descs[0];
                let [batch, num_heads, rows_per_head, cols] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA ScaleSoftmaxRows requires conv_vae sidecar ops".to_owned(),
                })?;
                let x_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let s_ptr = match scales {
                    Some(s) => Some(resolve_cuda_weight_ptr(state, s, weight_slot)?),
                    None => None,
                };
                cuda.dtod_async(out_ptr, x_ptr, input_slices[0].1.len as usize)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                cv.scale_softmax_rows_f32(
                    out_ptr,
                    s_ptr,
                    batch,
                    num_heads,
                    rows_per_head,
                    cols,
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::AimGateFuse { swapped } => {
                let att_desc = input_descs[0];
                let [batch, hw, channels] =
                    [att_desc.shape[0], att_desc.shape[1], att_desc.shape[2]];
                let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA AimGateFuse requires conv_vae sidecar ops".to_owned(),
                })?;
                let att_ptr = ptr_of(&input_slices[0].1)?;
                let conv_ptr = ptr_of(&input_slices[1].1)?;
                let cmap_ptr = ptr_of(&input_slices[2].1)?;
                let smap_ptr = ptr_of(&input_slices[3].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                cv.aim_gate_fuse_f32(
                    att_ptr, conv_ptr, cmap_ptr, smap_ptr, out_ptr, batch, channels, hw, *swapped,
                    stream,
                )
                .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::Embedding {
                vocab_size,
                embed_dim,
                weight,
            } => {
                let ids_desc = input_descs[0];
                let out_desc = output_descs[0];
                let n_ids = ids_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let w_ptr = resolve_cuda_weight_ptr(state, weight, weight_slot)?;
                let ids_ptr = ptr_of(&input_slices[0].1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                if n_ids == 0 {
                    return Ok(());
                }
                let src_ty = match weight.encoding {
                    WeightEncoding::F32 => GgmlType::F32,
                    WeightEncoding::F16 => GgmlType::F16,
                    WeightEncoding::Bf16 => GgmlType::Bf16,
                    WeightEncoding::GgmlQ8_0 => GgmlType::Q8_0,
                    WeightEncoding::GgmlQ4K => GgmlType::Q4K,
                    other => {
                        return Err(ExecError::Backend {
                            context: node.name.clone(),
                            detail: format!("CUDA Embedding unsupported weight encoding {other}"),
                        });
                    }
                };
                let dst_ty =
                    GgmlType::from_dtype(out_desc.dtype).ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "CUDA Embedding unsupported output dtype {}",
                            out_desc.dtype
                        ),
                    })?;
                let nb01 = src_ty
                    .row_bytes(*embed_dim)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                let table_bytes = (*vocab_size) * nb01;
                if weight.encoding.is_ggml() {
                    let f32_row_bytes = (*embed_dim) * 4;
                    if out_desc.dtype == DType::F32 {
                        return cuda
                            .ops()
                            .ggml_get_rows(
                                w_ptr,
                                src_ty.as_raw(),
                                ids_ptr,
                                out_ptr,
                                GgmlType::F32.as_raw(),
                                *embed_dim as i64,
                                nb01,
                                table_bytes,
                                table_bytes,
                                n_ids as i64,
                                1,
                                1,
                                4,
                                n_ids * 4,
                                n_ids * 4,
                                f32_row_bytes,
                                n_ids * f32_row_bytes,
                                n_ids * f32_row_bytes,
                                stream,
                            )
                            .map_err(|e| map_strassen_err(&node.name, 0, e));
                    }
                    let ws_slice = workspace_slice.ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: "CUDA GGML Embedding requires F32 gather workspace".to_owned(),
                    })?;
                    let tmp_f32 = ptr_of(ws_slice)?;
                    let dst_code = dtype_to_cast_code(out_desc.dtype)?;
                    cuda.ops()
                        .ggml_get_rows(
                            w_ptr,
                            src_ty.as_raw(),
                            ids_ptr,
                            tmp_f32,
                            GgmlType::F32.as_raw(),
                            *embed_dim as i64,
                            nb01,
                            table_bytes,
                            table_bytes,
                            n_ids as i64,
                            1,
                            1,
                            4,
                            n_ids * 4,
                            n_ids * 4,
                            f32_row_bytes,
                            n_ids * f32_row_bytes,
                            n_ids * f32_row_bytes,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    return cuda
                        .ops()
                        .cast_dtype(
                            tmp_f32,
                            out_ptr,
                            (n_ids * (*embed_dim)) as i64,
                            0,
                            dst_code,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e));
                }
                let dst_row_bytes = (*embed_dim) * out_desc.dtype.byte_size();
                if weight.encoding == WeightEncoding::Bf16 && out_desc.dtype == DType::Bf16 {
                    cuda.ops()
                        .gather_rows_bf16(
                            w_ptr,
                            ids_ptr,
                            out_ptr,
                            n_ids as i64,
                            *embed_dim as i32,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else {
                    cuda.ops()
                        .ggml_get_rows(
                            w_ptr,
                            src_ty.as_raw(),
                            ids_ptr,
                            out_ptr,
                            dst_ty.as_raw(),
                            *embed_dim as i64,
                            nb01,
                            table_bytes,
                            table_bytes,
                            n_ids as i64,
                            1,
                            1,
                            4,
                            n_ids * 4,
                            n_ids * 4,
                            dst_row_bytes,
                            n_ids * dst_row_bytes,
                            n_ids * dst_row_bytes,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                }
            }
            OpKind::GatherRows { axis } => {
                let x_desc = input_descs[0];
                let idx_desc = input_descs[1];
                let m = idx_desc.shape[0];
                let in_axis = x_desc.shape[*axis];
                let outer: usize = x_desc.shape[..*axis].iter().product();
                let inner: usize = x_desc.shape[*axis + 1..].iter().product();
                let eb = x_desc.dtype.byte_size();
                let x_ptr = in_ptr(0)?;
                let idx_ptr = in_ptr(1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                if outer == 1 && idx_desc.dtype == DType::I32 && x_desc.dtype == DType::Bf16 {
                    cuda.ops()
                        .gather_rows_bf16(x_ptr, idx_ptr, out_ptr, m as i64, inner as i32, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else if outer == 1
                    && idx_desc.dtype == DType::I32
                    && let Some(gt) = GgmlType::from_dtype(x_desc.dtype)
                {
                    let row_bytes = inner * eb;
                    let table_bytes = in_axis * row_bytes;
                    cuda.ops()
                        .ggml_get_rows(
                            x_ptr,
                            gt.as_raw(),
                            idx_ptr,
                            out_ptr,
                            gt.as_raw(),
                            inner as i64,
                            row_bytes,
                            table_bytes,
                            table_bytes,
                            m as i64,
                            1,
                            1,
                            4,
                            m * 4,
                            m * 4,
                            row_bytes,
                            m * row_bytes,
                            m * row_bytes,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else {
                    let idx_bytes_len = idx_desc.byte_len().map_err(|e| ExecError::Backend {
                        context: node.name.clone(),
                        detail: e.to_string(),
                    })? as usize;
                    let mut raw_idx = vec![0u8; idx_bytes_len];
                    arena
                        .download_at_sync(input_slices[1].1.offset as usize, &mut raw_idx, stream)
                        .map_err(|e| map_strassen_err(&node.name, idx_bytes_len as u64, e))?;
                    let row_bytes = inner * eb;
                    for o in 0..outer {
                        for mi in 0..m {
                            let idx_val: i64 = match idx_desc.dtype {
                                DType::I32 => i64::from(i32::from_le_bytes(
                                    raw_idx[mi * 4..mi * 4 + 4].try_into().unwrap(),
                                )),
                                DType::I64 => i64::from_le_bytes(
                                    raw_idx[mi * 8..mi * 8 + 8].try_into().unwrap(),
                                ),
                                dt => {
                                    return Err(ExecError::Backend {
                                        context: node.name.clone(),
                                        detail: format!("gather_rows unsupported index dtype {dt}"),
                                    });
                                }
                            };
                            let dst_off = ((o * m + mi) * row_bytes) as u64;
                            if idx_val < 0 {
                                cuda.driver_arc()
                                    .memset_d8_on_stream(out_ptr + dst_off, 0, row_bytes, stream)
                                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                            } else {
                                let row = idx_val as usize;
                                if row >= in_axis {
                                    return Err(ExecError::Backend {
                                        context: node.name.clone(),
                                        detail: format!(
                                            "gather_rows index {row} out of bounds for len {in_axis}"
                                        ),
                                    });
                                }
                                let src_off = ((o * in_axis + row) * row_bytes) as u64;
                                cuda.dtod_async(out_ptr + dst_off, x_ptr + src_off, row_bytes)
                                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                            }
                        }
                    }
                    Ok(())
                }
            }
            OpKind::RopePos {
                head_dim,
                rot_dim,
                interleaved,
                theta,
                sections,
                vision,
            } => {
                let x_desc = input_descs[0];
                let pos_desc = input_descs[1];
                let batch = x_desc.shape[0] as i32;
                let seq = x_desc.shape[1] as i32;
                let heads = x_desc.shape[2] as i32;
                let gt = GgmlType::from_dtype(x_desc.dtype).ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: format!("CUDA RopePos unsupported dtype {}", x_desc.dtype),
                })?;
                let x_ptr = in_ptr(0)?;
                let pos_ptr = in_ptr(1)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let mode = if *vision {
                    GgmlRopeMode::Vision as i32
                } else if pos_desc.shape.len() == 2 && pos_desc.shape[0] == 4 {
                    if *interleaved {
                        GgmlRopeMode::IMRope as i32
                    } else {
                        GgmlRopeMode::MRope as i32
                    }
                } else if *interleaved {
                    GgmlRopeMode::Normal as i32
                } else {
                    GgmlRopeMode::Neox as i32
                };
                let s1 = *head_dim as i32;
                let s2 = heads * s1;
                let s3 = seq * s2;
                let launch = GgmlRopeLaunch {
                    src: x_ptr,
                    pos: pos_ptr,
                    freq_factors: None,
                    row_indices: None,
                    dst: out_ptr,
                    src_type: gt.as_raw(),
                    dst_type: gt.as_raw(),
                    mode,
                    ne00: *head_dim as i32,
                    ne01: heads,
                    ne02: seq,
                    ne03: batch,
                    s01: s1,
                    s02: s2,
                    s03: s3,
                    s1,
                    s2,
                    s3,
                    n_dims: *rot_dim as i32,
                    n_ctx_orig: 4096,
                    freq_base: theta.to_f32(),
                    freq_scale: 1.0,
                    ext_factor: 0.0,
                    attn_factor: 1.0,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    truncate: true,
                    sections: *sections,
                    set_rows_stride: 0,
                    inplace: x_ptr == out_ptr,
                };
                cuda.ops()
                    .ggml_rope(&launch, stream)
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
            OpKind::KvAttention {
                heads,
                kv_heads,
                head_dim,
                mask,
                scale,
                sliding_window,
                has_prefix,
                has_new_kv,
                has_kv_len,
                scatter_into_prefix,
            } => {
                if sliding_window.is_some() {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: "CUDA KvAttention sliding_window is not yet supported".to_owned(),
                    });
                }
                let q_desc = input_descs[0];
                let batch = q_desc.shape[0];
                let seq_q = q_desc.shape[1];
                let eb = q_desc.dtype.byte_size();
                let q_ptr = in_ptr(0)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let eff_scale =
                    scale.map_or_else(|| 1.0_f32 / (*head_dim as f32).sqrt(), |s| s.to_f32());

                // Capture-safe single-token decode fast path: ZERO host scalar readbacks, ZERO
                // full-KV copies, ZERO baked `prefix_len`! Scatters `(k_new, v_new)` directly into
                // `(k_pre, v_pre)` at device-side `d_pos` (low 32 bits of `prefix_len`), updates
                // `kv_max` + `mask_f16` on device from `d_kv_len`, and runs `ggml_fattn_vec`.
                if batch == 1
                    && seq_q == 1
                    && *has_prefix
                    && *has_new_kv
                    && *has_kv_len
                    && *scatter_into_prefix
                    && matches!(*head_dim, 64 | 128 | 256)
                    && matches!(q_desc.dtype, DType::Bf16 | DType::Fp16)
                    && input_descs[3].shape[1].is_multiple_of(128)
                    && let Some(kv_gt) = GgmlType::from_dtype(q_desc.dtype)
                {
                    let p_cap = input_descs[3].shape[1];
                    let k_new_ptr = in_ptr(1)?;
                    let v_new_ptr = in_ptr(2)?;
                    let k_pre_ptr = in_ptr(3)?;
                    let v_pre_ptr = in_ptr(4)?;
                    let d_pos_ptr = in_ptr(5)?;
                    let d_kv_len_ptr = in_ptr(7)?;
                    let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: "CUDA capture-safe KvAttention requires prepared workspace"
                            .to_owned(),
                    })?;
                    let ws_base = ptr_of(ws)?;
                    let ws_len = ws.len as usize;
                    let q_code = dtype_to_cast_code(q_desc.dtype)?;
                    let kv_numel = (*kv_heads) * (*head_dim);
                    let q_numel = (*heads) * (*head_dim);
                    let kv_f32_b = (kv_numel * 4).next_multiple_of(256);
                    let q_f32_b = (q_numel * 4).next_multiple_of(256);
                    let mask_f16_b = (p_cap * 2).next_multiple_of(256);
                    let meta_b = 512usize;
                    let fixed_b = kv_f32_b * 2 + q_f32_b * 2 + mask_f16_b + meta_b;
                    if ws_len < fixed_b {
                        return Err(ExecError::Backend {
                            context: node.name.clone(),
                            detail: format!(
                                "CUDA capture-safe KvAttention workspace {ws_len} < required {fixed_b}"
                            ),
                        });
                    }
                    let k_f32_ptr = ws_base;
                    let v_f32_ptr = k_f32_ptr + kv_f32_b as u64;
                    let q_f32_ptr = v_f32_ptr + kv_f32_b as u64;
                    let dst_f32_ptr = q_f32_ptr + q_f32_b as u64;
                    let arena_mask_f16_ptr = dst_f32_ptr + q_f32_b as u64;
                    let arena_kv_max_ptr = arena_mask_f16_ptr + mask_f16_b as u64;
                    let fattn_ws_ptr = arena_kv_max_ptr + meta_b as u64;
                    let fattn_ws_rem = ws_len - fixed_b;

                    // 1. Cast `(k_new, v_new)` to F32 and scatter into BSHD `(k_pre, v_pre)` at
                    //    device-side `d_pos` (using `n_head_kv = 1, head_dim = kv_heads * head_dim`
                    //    so flat BSHD row `pos` is written bit-exact with zero transpose!).
                    cuda.ops()
                        .cast_dtype(k_new_ptr, k_f32_ptr, kv_numel as i64, q_code, 0, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    cuda.ops()
                        .cast_dtype(v_new_ptr, v_f32_ptr, kv_numel as i64, q_code, 0, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    cuda.ops()
                        .ggml_kv_scatter(
                            k_f32_ptr,
                            v_f32_ptr,
                            d_pos_ptr,
                            k_pre_ptr,
                            v_pre_ptr,
                            kv_gt.as_raw(),
                            1,
                            1,
                            1,
                            kv_numel as i32,
                            p_cap as i32,
                            false,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;

                    // 2. Compute `kv_max` & `mask_f16` purely on device from `d_kv_len`, deduplicated
                    //    across all layers via dedicated `kv_meta_scratch` when resident (`cr-445`).
                    let (mask_f16_ptr, kv_max_ptr, skip_set_kv_max) = if let Some(meta_buf) =
                        state.kv_meta_scratch.as_ref()
                        && meta_buf.bytes() >= mask_f16_b + meta_b
                    {
                        let m_ptr = meta_buf.ptr();
                        let km_ptr = m_ptr + mask_f16_b as u64;
                        let hit = state.cached_kv_max.lock().ok().is_some_and(|g| {
                            *g == Some((d_kv_len_ptr, p_cap, km_ptr, m_ptr))
                        });
                        (m_ptr, km_ptr, hit)
                    } else {
                        (arena_mask_f16_ptr, arena_kv_max_ptr, false)
                    };
                    if !skip_set_kv_max {
                        cuda.ops()
                            .ggml_set_kv_max(
                                d_kv_len_ptr,
                                kv_max_ptr,
                                Some(mask_f16_ptr),
                                1,
                                1,
                                1,
                                p_cap as i32,
                                stream,
                            )
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                        if state.kv_meta_scratch.as_ref().is_some_and(|b| {
                            b.ptr() == mask_f16_ptr && b.bytes() >= mask_f16_b + meta_b
                        }) && let Ok(mut g) = state.cached_kv_max.lock()
                        {
                            *g = Some((d_kv_len_ptr, p_cap, kv_max_ptr, mask_f16_ptr));
                        }
                    }

                    // 3. Cast `q` -> F32, launch `ggml_fattn_vec` directly over `(k_pre, v_pre)`,
                    //    and cast `dst_f32` -> `out_ptr`.
                    let row_bytes = (kv_numel * eb) as i64;
                    let mut launch = GgmlFattnVecLaunch {
                        q: q_f32_ptr,
                        k: k_pre_ptr,
                        v: v_pre_ptr,
                        mask: Some(mask_f16_ptr),
                        sinks: None,
                        kv_max: Some(kv_max_ptr),
                        dst: dst_f32_ptr,
                        workspace: None,
                        workspace_bytes: 0,
                        q_nb1: (*head_dim * 4) as i64,
                        q_nb2: (*head_dim * 4) as i64,
                        q_nb3: (q_numel * 4) as i64,
                        k_nb1: row_bytes,
                        k_nb2: (*head_dim * eb) as i64,
                        k_nb3: (p_cap as i64) * row_bytes,
                        v_nb1: row_bytes,
                        v_nb2: (*head_dim * eb) as i64,
                        v_nb3: (p_cap as i64) * row_bytes,
                        mask_nb1: (p_cap * 2) as i64,
                        mask_nb2: 0,
                        mask_nb3: (p_cap * 2) as i64,
                        scale: eff_scale,
                        max_bias: 0.0,
                        logit_softcap: 0.0,
                        head_dim: *head_dim as i32,
                        type_k: kv_gt.as_raw(),
                        type_v: kv_gt.as_raw(),
                        n_q: 1,
                        n_head_q: *heads as i32,
                        n_head_kv: *kv_heads as i32,
                        n_seqs: 1,
                        kv_capacity: p_cap as i32,
                        mask_ne1: 1,
                        mask_ne2: 1,
                        mask_ne3: 1,
                        parallel_blocks: 1,
                    };
                    let ws_info = cuda
                        .ops()
                        .ggml_fattn_vec_workspace_bytes(&launch)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    if ws_info.workspace_bytes > fattn_ws_rem {
                        return Err(ExecError::Backend {
                            context: node.name.clone(),
                            detail: format!(
                                "CUDA capture-safe KvAttention fattn split workspace {} > remaining {}",
                                ws_info.workspace_bytes, fattn_ws_rem
                            ),
                        });
                    }
                    cuda.ops()
                        .cast_dtype(q_ptr, q_f32_ptr, q_numel as i64, q_code, 0, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    launch.parallel_blocks = ws_info.parallel_blocks;
                    if ws_info.workspace_bytes > 0 {
                        launch.workspace = Some(fattn_ws_ptr);
                        launch.workspace_bytes = fattn_ws_rem;
                    }
                    cuda.ops()
                        .ggml_fattn_vec(&launch, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    cuda.ops()
                        .cast_dtype(dst_f32_ptr, out_ptr, q_numel as i64, 0, q_code, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    return Ok(());
                }
                let read_i64_scalar = |idx: usize| -> Result<usize, ExecError> {
                    let val_id = input_slices[idx].0;
                    if let Ok(guard) = state.cached_i64_scalars.lock()
                        && let Some(&cached) = guard.get(&val_id)
                    {
                        return usize::try_from(cached).map_err(|_| ExecError::Backend {
                            context: node.name.clone(),
                            detail: format!("kv_attention negative scalar length {cached}"),
                        });
                    }
                    let mut raw = [0u8; 8];
                    arena
                        .download_at_sync(input_slices[idx].1.offset as usize, &mut raw, stream)
                        .map_err(|e| map_strassen_err(&node.name, 8, e))?;
                    let v = i64::from_le_bytes(raw);
                    if let Ok(mut guard) = state.cached_i64_scalars.lock() {
                        guard.insert(val_id, v);
                    }
                    usize::try_from(v).map_err(|_| ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!("kv_attention negative scalar length {v}"),
                    })
                };
                let (
                    prefix_len,
                    valid_sq,
                    k_ptr_final,
                    v_ptr_final,
                    sk_final,
                    kv_phys_cap,
                    sdpa_ws_view,
                ) = match (*has_prefix, *has_new_kv) {
                    (false, true) => {
                        let valid_sq = read_i64_scalar(3)?.min(seq_q);
                        let k_ptr = ptr_of(&input_slices[1].1)?;
                        let v_ptr = ptr_of(&input_slices[2].1)?;
                        let ws_v = match workspace_slice {
                            Some(ws) if ws.len > 0 => ArenaSliceMemView {
                                ptr: ptr_of(ws)?,
                                bytes: ws.len as usize,
                            },
                            _ => ArenaSliceMemView {
                                ptr: cuda.cublas_workspace().ptr(),
                                bytes: cuda.cublas_workspace().bytes(),
                            },
                        };
                        (0usize, valid_sq, k_ptr, v_ptr, valid_sq, valid_sq, ws_v)
                    }
                    (true, false) => {
                        let p_cap = input_descs[1].shape[1];
                        let prefix_len = read_i64_scalar(3)?.min(p_cap);
                        let valid_sq = read_i64_scalar(4)?.min(seq_q);
                        let k_ptr = ptr_of(&input_slices[1].1)?;
                        let v_ptr = ptr_of(&input_slices[2].1)?;
                        let ws_v = match workspace_slice {
                            Some(ws) if ws.len > 0 => ArenaSliceMemView {
                                ptr: ptr_of(ws)?,
                                bytes: ws.len as usize,
                            },
                            _ => ArenaSliceMemView {
                                ptr: cuda.cublas_workspace().ptr(),
                                bytes: cuda.cublas_workspace().bytes(),
                            },
                        };
                        (prefix_len, valid_sq, k_ptr, v_ptr, prefix_len, p_cap, ws_v)
                    }
                    (true, true) => {
                        let p_cap = input_descs[3].shape[1];
                        let prefix_len = read_i64_scalar(5)?.min(p_cap);
                        let valid_sq = read_i64_scalar(6)?.min(seq_q);
                        let k_new = ptr_of(&input_slices[1].1)?;
                        let v_new = ptr_of(&input_slices[2].1)?;
                        let k_pre = ptr_of(&input_slices[3].1)?;
                        let v_pre = ptr_of(&input_slices[4].1)?;
                        let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "CUDA KvAttention requires prepared workspace".to_owned(),
                        })?;
                        let ws_base = ptr_of(ws)?;
                        if prefix_len == 0 {
                            let ws_v = ArenaSliceMemView {
                                ptr: ws_base,
                                bytes: ws.len as usize,
                            };
                            (0usize, valid_sq, k_new, v_new, valid_sq, valid_sq, ws_v)
                        } else {
                            let total_sk = prefix_len + valid_sq;
                            let pad_128 = batch == 1
                                && valid_sq == 1
                                && matches!(*head_dim, 64 | 128 | 256)
                                && matches!(q_desc.dtype, DType::Bf16 | DType::Fp16);
                            let cat_sk = if pad_128 {
                                total_sk.next_multiple_of(128)
                            } else {
                                total_sk
                            };
                            let row_bytes = (*kv_heads) * (*head_dim) * eb;
                            let cat_half = (batch * cat_sk * row_bytes).next_multiple_of(256);
                            let k_cat = ws_base;
                            let v_cat = ws_base + cat_half as u64;
                            let sdpa_off = (cat_half * 2) as u64;
                            let pre_bytes = prefix_len * row_bytes;
                            let new_bytes = valid_sq * row_bytes;
                            let tail_bytes = (cat_sk - total_sk) * row_bytes;
                            for bi in 0..batch {
                                let dst_b = (bi * cat_sk * row_bytes) as u64;
                                let pre_b = (bi * p_cap * row_bytes) as u64;
                                let new_b = (bi * seq_q * row_bytes) as u64;
                                cuda.dtod_async(k_cat + dst_b, k_pre + pre_b, pre_bytes)
                                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                cuda.dtod_async(
                                    k_cat + dst_b + pre_bytes as u64,
                                    k_new + new_b,
                                    new_bytes,
                                )
                                .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                cuda.dtod_async(v_cat + dst_b, v_pre + pre_b, pre_bytes)
                                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                cuda.dtod_async(
                                    v_cat + dst_b + pre_bytes as u64,
                                    v_new + new_b,
                                    new_bytes,
                                )
                                .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                if tail_bytes > 0 {
                                    let tail_off = (total_sk * row_bytes) as u64;
                                    cuda.driver_arc()
                                        .memset_d8_on_stream(
                                            k_cat + dst_b + tail_off,
                                            0,
                                            tail_bytes,
                                            stream,
                                        )
                                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                    cuda.driver_arc()
                                        .memset_d8_on_stream(
                                            v_cat + dst_b + tail_off,
                                            0,
                                            tail_bytes,
                                            stream,
                                        )
                                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                }
                            }
                            let rem = (ws.len as usize).saturating_sub(sdpa_off as usize);
                            let ws_v = if rem > 0 {
                                ArenaSliceMemView {
                                    ptr: ws_base + sdpa_off,
                                    bytes: rem,
                                }
                            } else {
                                ArenaSliceMemView {
                                    ptr: cuda.cublas_workspace().ptr(),
                                    bytes: cuda.cublas_workspace().bytes(),
                                }
                            };
                            (prefix_len, valid_sq, k_cat, v_cat, total_sk, cat_sk, ws_v)
                        }
                    }
                    (false, false) => {
                        return Err(ExecError::Backend {
                            context: node.name.clone(),
                            detail: "kv_attention has neither prefix nor new KV".to_owned(),
                        });
                    }
                };
                let _ = prefix_len;
                let causal = *mask == AttentionMask::Causal && valid_sq > 1;
                if valid_sq > 0 && sk_final > 0 {
                    // Fast single-token decode via vendored GGML `fattn-vec` (ZERO cuDNN plan
                    // recompilations across dynamic `seq_k = 1, 2, ...`, native BSHD strides!).
                    let mut ran_fattn = false;
                    if batch == 1
                        && valid_sq == 1
                        && kv_phys_cap.is_multiple_of(128)
                        && kv_phys_cap >= sk_final
                        && matches!(*head_dim, 64 | 128 | 256)
                        && matches!(q_desc.dtype, DType::Bf16 | DType::Fp16)
                        && let Some(kv_gt) = GgmlType::from_dtype(q_desc.dtype)
                    {
                        let q_code = dtype_to_cast_code(q_desc.dtype)?;
                        let q_numel = (*heads) * (*head_dim);
                        let q_f32_b = (q_numel * 4).next_multiple_of(256);
                        let mask_f16_b = (kv_phys_cap * 2).next_multiple_of(256);
                        let meta_b = 512usize;
                        let fixed_b = q_f32_b * 2 + mask_f16_b + meta_b;
                        if sdpa_ws_view.bytes >= fixed_b {
                            let rem_base = sdpa_ws_view.ptr;
                            let q_f32_ptr = rem_base;
                            let dst_f32_ptr = q_f32_ptr + q_f32_b as u64;
                            let mask_f16_ptr = dst_f32_ptr + q_f32_b as u64;
                            let d_seq_len_ptr = mask_f16_ptr + mask_f16_b as u64;
                            let kv_max_ptr = d_seq_len_ptr + 256;
                            let fattn_ws_ptr = kv_max_ptr + 256;
                            let fattn_ws_rem = sdpa_ws_view.bytes - fixed_b;
                            let row_bytes = ((*kv_heads) * (*head_dim) * eb) as i64;
                            let mut launch = GgmlFattnVecLaunch {
                                q: q_f32_ptr,
                                k: k_ptr_final,
                                v: v_ptr_final,
                                mask: Some(mask_f16_ptr),
                                sinks: None,
                                kv_max: Some(kv_max_ptr),
                                dst: dst_f32_ptr,
                                workspace: None,
                                workspace_bytes: 0,
                                q_nb1: (*head_dim * 4) as i64,
                                q_nb2: (*head_dim * 4) as i64,
                                q_nb3: (q_numel * 4) as i64,
                                k_nb1: row_bytes,
                                k_nb2: (*head_dim * eb) as i64,
                                k_nb3: (kv_phys_cap as i64) * row_bytes,
                                v_nb1: row_bytes,
                                v_nb2: (*head_dim * eb) as i64,
                                v_nb3: (kv_phys_cap as i64) * row_bytes,
                                mask_nb1: (kv_phys_cap * 2) as i64,
                                mask_nb2: 0,
                                mask_nb3: (kv_phys_cap * 2) as i64,
                                scale: eff_scale,
                                max_bias: 0.0,
                                logit_softcap: 0.0,
                                head_dim: *head_dim as i32,
                                type_k: kv_gt.as_raw(),
                                type_v: kv_gt.as_raw(),
                                n_q: 1,
                                n_head_q: *heads as i32,
                                n_head_kv: *kv_heads as i32,
                                n_seqs: 1,
                                kv_capacity: kv_phys_cap as i32,
                                mask_ne1: 1,
                                mask_ne2: 1,
                                mask_ne3: 1,
                                parallel_blocks: 1,
                            };
                            if let Ok(ws_info) = cuda.ops().ggml_fattn_vec_workspace_bytes(&launch)
                                && ws_info.workspace_bytes <= fattn_ws_rem
                            {
                                let seq_bytes = (sk_final as i32).to_le_bytes();
                                for (bi, &b) in seq_bytes.iter().enumerate() {
                                    cuda.driver_arc()
                                        .memset_d8_on_stream(
                                            d_seq_len_ptr + bi as u64,
                                            b,
                                            1,
                                            stream,
                                        )
                                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                }
                                cuda.ops()
                                    .ggml_set_kv_max(
                                        d_seq_len_ptr,
                                        kv_max_ptr,
                                        Some(mask_f16_ptr),
                                        1,
                                        1,
                                        1,
                                        kv_phys_cap as i32,
                                        stream,
                                    )
                                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                cuda.ops()
                                    .cast_dtype(q_ptr, q_f32_ptr, q_numel as i64, q_code, 0, stream)
                                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                launch.parallel_blocks = ws_info.parallel_blocks;
                                if ws_info.workspace_bytes > 0 {
                                    launch.workspace = Some(fattn_ws_ptr);
                                    launch.workspace_bytes = fattn_ws_rem;
                                }
                                cuda.ops()
                                    .ggml_fattn_vec(&launch, stream)
                                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                cuda.ops()
                                    .cast_dtype(
                                        dst_f32_ptr,
                                        out_ptr,
                                        q_numel as i64,
                                        0,
                                        q_code,
                                        stream,
                                    )
                                    .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                                ran_fattn = true;
                            }
                        }
                    }
                    if !ran_fattn {
                        let qs = (*heads * *head_dim) as i64;
                        let kvs = (*kv_heads * *head_dim) as i64;
                        let q_batch_stride = (seq_q as i64) * qs;
                        let kv_batch_stride = (sk_final as i64) * kvs;
                        let res = match q_desc.dtype {
                            DType::Bf16 => cuda.ops().try_cudnn_gqa_sdpa_bf16(
                                cuda.device(),
                                q_ptr,
                                k_ptr_final,
                                v_ptr_final,
                                out_ptr,
                                batch as i32,
                                *heads as i32,
                                *kv_heads as i32,
                                valid_sq as i32,
                                sk_final as i32,
                                *head_dim as i32,
                                q_batch_stride,
                                qs,
                                kv_batch_stride,
                                kvs,
                                kv_batch_stride,
                                kvs,
                                q_batch_stride,
                                qs,
                                eff_scale,
                                causal,
                                false,
                                &sdpa_ws_view,
                                stream,
                            ),
                            DType::Fp16 => cuda.ops().try_cudnn_gqa_sdpa_f16(
                                cuda.device(),
                                q_ptr,
                                k_ptr_final,
                                v_ptr_final,
                                out_ptr,
                                batch as i32,
                                *heads as i32,
                                *kv_heads as i32,
                                valid_sq as i32,
                                sk_final as i32,
                                *head_dim as i32,
                                q_batch_stride,
                                qs,
                                kv_batch_stride,
                                kvs,
                                kv_batch_stride,
                                kvs,
                                q_batch_stride,
                                qs,
                                eff_scale,
                                causal,
                                false,
                                &sdpa_ws_view,
                                stream,
                            ),
                            dt => Err(Error::Unsupported(format!("CUDA KvAttention on {dt}"))),
                        };
                        match res {
                            Ok(true) => {}
                            Ok(false) => {
                                return Err(ExecError::Backend {
                                    context: node.name.clone(),
                                    detail: format!(
                                        "cuDNN KvAttention declined shape (B={batch}, H={heads}, H_kv={kv_heads}, Sq={valid_sq}, Sk={sk_final}, D={head_dim})"
                                    ),
                                });
                            }
                            Err(e) => return Err(map_strassen_err(&node.name, 0, e)),
                        }
                    }
                }
                if valid_sq < seq_q {
                    let row_bytes = (*heads) * (*head_dim) * eb;
                    for bi in 0..batch {
                        let base = out_ptr + (bi * seq_q * row_bytes) as u64;
                        let pad_off = (valid_sq * row_bytes) as u64;
                        let pad_bytes = (seq_q - valid_sq) * row_bytes;
                        cuda.driver_arc()
                            .memset_d8_on_stream(base + pad_off, 0, pad_bytes, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    }
                }
                Ok(())
            }
            OpKind::DeltaNet {
                num_k_heads,
                num_v_heads,
                head_dim,
                has_state_in,
            } => {
                let q_desc = input_descs[0];
                let seq = q_desc.shape[1];
                let valid_idx = if *has_state_in { 6 } else { 5 };
                let valid_rows = {
                    let val_id = input_slices[valid_idx].0;
                    let cached = state
                        .cached_i64_scalars
                        .lock()
                        .ok()
                        .and_then(|g| g.get(&val_id).copied());
                    let v = if let Some(c) = cached {
                        c
                    } else {
                        let mut raw = [0u8; 8];
                        arena
                            .download_at_sync(
                                input_slices[valid_idx].1.offset as usize,
                                &mut raw,
                                stream,
                            )
                            .map_err(|e| map_strassen_err(&node.name, 8, e))?;
                        let parsed = i64::from_le_bytes(raw);
                        if let Ok(mut g) = state.cached_i64_scalars.lock() {
                            g.insert(val_id, parsed);
                        }
                        parsed
                    };
                    usize::try_from(v)
                        .map_err(|_| ExecError::Backend {
                            context: node.name.clone(),
                            detail: format!("delta_net negative valid_rows {v}"),
                        })?
                        .min(seq)
                };
                let y_out_ptr = ptr_of(&output_slices[0].1)?;
                let state_out_ptr = ptr_of(&output_slices[1].1)?;
                let state_bytes = (*num_v_heads) * (*head_dim) * (*head_dim) * 4;
                if valid_rows == 0 {
                    if *has_state_in {
                        let st_in_ptr = in_ptr(5)?;
                        cuda.dtod_async(state_out_ptr, st_in_ptr, state_bytes)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    } else {
                        cuda.driver_arc()
                            .memset_d8_on_stream(state_out_ptr, 0, state_bytes, stream)
                            .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    }
                    cuda.driver_arc()
                        .memset_d8_on_stream(y_out_ptr, 0, output_slices[0].1.len as usize, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    return Ok(());
                }
                let qk_numel = seq * (*num_k_heads) * (*head_dim);
                let v_numel = seq * (*num_v_heads) * (*head_dim);
                let gb_numel = seq * (*num_v_heads);
                let mut ws_cursor = match workspace_slice {
                    Some(ws) if ws.len > 0 => ptr_of(ws)?,
                    _ => 0,
                };
                let (q_f32, k_f32, v_f32, g_f32, b_f32, dst_f32) = if q_desc.dtype == DType::F32 {
                    (
                        in_ptr(0)?,
                        in_ptr(1)?,
                        in_ptr(2)?,
                        in_ptr(3)?,
                        in_ptr(4)?,
                        y_out_ptr,
                    )
                } else {
                    let src_code = dtype_to_cast_code(q_desc.dtype)?;
                    let qk_b = (qk_numel * 4).next_multiple_of(256) as u64;
                    let v_b = (v_numel * 4).next_multiple_of(256) as u64;
                    let gb_b = (gb_numel * 4).next_multiple_of(256) as u64;
                    let qp = ws_cursor;
                    ws_cursor += qk_b;
                    let kp = ws_cursor;
                    ws_cursor += qk_b;
                    let vp = ws_cursor;
                    ws_cursor += v_b;
                    let gp = ws_cursor;
                    ws_cursor += gb_b;
                    let bp = ws_cursor;
                    ws_cursor += gb_b;
                    let dp = ws_cursor;
                    ws_cursor += v_b;
                    cuda.ops()
                        .cast_dtype(in_ptr(0)?, qp, qk_numel as i64, src_code, 0, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    cuda.ops()
                        .cast_dtype(in_ptr(1)?, kp, qk_numel as i64, src_code, 0, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    cuda.ops()
                        .cast_dtype(in_ptr(2)?, vp, v_numel as i64, src_code, 0, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    cuda.ops()
                        .cast_dtype(in_ptr(3)?, gp, gb_numel as i64, src_code, 0, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    cuda.ops()
                        .cast_dtype(in_ptr(4)?, bp, gb_numel as i64, src_code, 0, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    (qp, kp, vp, gp, bp, dp)
                };
                let state_in_ptr = if *has_state_in {
                    in_ptr(5)?
                } else {
                    let zp = ws_cursor;
                    cuda.driver_arc()
                        .memset_d8_on_stream(zp, 0, state_bytes, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    zp
                };
                let spec =
                    DeltaNetSpec::new(*num_k_heads, *num_v_heads, *head_dim, 1).map_err(|e| {
                        ExecError::Backend {
                            context: node.name.clone(),
                            detail: e.to_string(),
                        }
                    })?;
                let plan = DeltaNetCudaPlan::single_sequence(
                    &spec,
                    seq,
                    RowMask::ValidPrefix(valid_rows),
                    true,
                )
                .map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                if let Some(p) = plan {
                    let launch = p.to_ggml_launch(
                        q_f32,
                        k_f32,
                        v_f32,
                        g_f32,
                        b_f32,
                        state_in_ptr,
                        dst_f32,
                        state_out_ptr,
                    );
                    cuda.ops()
                        .ggml_gdn(&launch, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }
                if q_desc.dtype != DType::F32 {
                    let dst_code = dtype_to_cast_code(q_desc.dtype)?;
                    cuda.ops()
                        .cast_dtype(dst_f32, y_out_ptr, v_numel as i64, 0, dst_code, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }
                if valid_rows < seq {
                    let row_bytes = (*num_v_heads) * (*head_dim) * q_desc.dtype.byte_size();
                    let pad_off = (valid_rows * row_bytes) as u64;
                    let pad_bytes = (seq - valid_rows) * row_bytes;
                    cuda.driver_arc()
                        .memset_d8_on_stream(y_out_ptr + pad_off, 0, pad_bytes, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                }
                Ok(())
            }
            OpKind::GdnDecayGate {
                num_v_heads,
                a_log,
                dt_bias,
            } => {
                let in_desc = input_descs[0];
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = (numel / (*num_v_heads)) as i64;
                let a_ptr = in_ptr(0)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let a_log_ptr = resolve_cuda_weight_ptr(state, a_log, weight_slot)?;
                let dt_bias_ptr = resolve_cuda_weight_ptr(state, dt_bias, weight_slot)?;
                // Note `activation.cu:load_typed_scalar_f32`: 0=F32, 1=FP16, 2=BF16!
                let enc_code = |enc: WeightEncoding| -> Result<i32, ExecError> {
                    match enc {
                        WeightEncoding::F32 => Ok(0),
                        WeightEncoding::F16 => Ok(1),
                        WeightEncoding::Bf16 => Ok(2),
                        other => Err(ExecError::Backend {
                            context: node.name.clone(),
                            detail: format!("gdn_decay_gate unsupported weight encoding {other}"),
                        }),
                    }
                };
                let a_log_code = enc_code(a_log.encoding)?;
                let dt_bias_code = enc_code(dt_bias.encoding)?;
                if in_desc.dtype == DType::F32 {
                    cuda.ops()
                        .gdn_decay_gate(
                            a_ptr,
                            a_log_ptr,
                            dt_bias_ptr,
                            None,
                            out_ptr,
                            None,
                            rows,
                            *num_v_heads as i32,
                            a_log_code,
                            dt_bias_code,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                } else {
                    let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: "CUDA gdn_decay_gate requires workspace for non-F32 alpha"
                            .to_owned(),
                    })?;
                    let ws_base = ptr_of(ws)?;
                    let buf_b = (numel * 4).next_multiple_of(256) as u64;
                    let a_f32 = ws_base;
                    let g_f32 = ws_base + buf_b;
                    let code = dtype_to_cast_code(in_desc.dtype)?;
                    cuda.ops()
                        .cast_dtype(a_ptr, a_f32, numel as i64, code, 0, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    cuda.ops()
                        .gdn_decay_gate(
                            a_f32,
                            a_log_ptr,
                            dt_bias_ptr,
                            None,
                            g_f32,
                            None,
                            rows,
                            *num_v_heads as i32,
                            a_log_code,
                            dt_bias_code,
                            stream,
                        )
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    cuda.ops()
                        .cast_dtype(g_f32, out_ptr, numel as i64, 0, code, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))
                }
            }
            OpKind::Argmax => {
                let x_desc = input_descs[0];
                let vocab = x_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let vocab_i32 = i32::try_from(vocab).map_err(|_| ExecError::Backend {
                    context: node.name.clone(),
                    detail: format!("argmax vocab {vocab} exceeds i32"),
                })?;
                let x_ptr = in_ptr(0)?;
                let out_ptr = ptr_of(&output_slices[0].1)?;
                let ws = workspace_slice.ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "CUDA Argmax requires prepared workspace slice".to_owned(),
                })?;
                let ws_base = ptr_of(ws)?;
                let max_blocks = vocab.div_ceil(2048).clamp(1, 1024);
                let scratch_part = (max_blocks * 4).next_multiple_of(256) as u64;
                let (logits_f32, scratch_vals, scratch_idxs) = if x_desc.dtype == DType::F32 {
                    (x_ptr, ws_base, ws_base + scratch_part)
                } else {
                    let src_code = dtype_to_cast_code(x_desc.dtype)?;
                    let cast_bytes = ((vocab * 4) as u64).next_multiple_of(256);
                    cuda.ops()
                        .cast_dtype(x_ptr, ws_base, vocab as i64, src_code, 0, stream)
                        .map_err(|e| map_strassen_err(&node.name, 0, e))?;
                    (
                        ws_base,
                        ws_base + cast_bytes,
                        ws_base + cast_bytes + scratch_part,
                    )
                };
                cuda.ops()
                    .argmax_f32(
                        logits_f32,
                        vocab_i32,
                        out_ptr,
                        Some(scratch_vals),
                        Some(scratch_idxs),
                        max_blocks as i32,
                        stream,
                    )
                    .map_err(|e| map_strassen_err(&node.name, 0, e))
            }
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
fn effective_attn_dims(
    graph: &OpGraph,
    node: &OpNode,
    p: &crate::exec::graph::AttentionParams,
    q: &TensorDesc,
    k: &TensorDesc,
) -> Result<(usize, usize, usize, usize), PlanError> {
    let meta = node.ulysses_meta.as_ref();
    if node.sequence_parallel && graph.ulysses_rank.is_distributed() {
        let sp = UlyssesShardPlan::from_local_attention_with_global(
            graph.ulysses_rank,
            q.shape[1],
            k.shape[1],
            meta.map(|m| m.global_seq_q),
            meta.map(|m| m.global_seq_kv),
            p.heads,
            p.kv_heads,
            p.head_dim,
        )?;
        Ok((
            sp.local_head_count,
            sp.local_kv_head_count,
            sp.seq_len,
            sp.kv_seq_len,
        ))
    } else {
        let sq = meta.map_or(q.shape[1], |m| m.global_seq_q.min(q.shape[1]));
        let sk = meta.map_or(k.shape[1], |m| m.global_seq_kv.min(k.shape[1]));
        Ok((p.heads, p.kv_heads, sq, sk))
    }
}

#[cfg(feature = "cuda")]
fn effective_attn_phys_dims(
    graph: &OpGraph,
    node: &OpNode,
    p: &crate::exec::graph::AttentionParams,
    q: &TensorDesc,
    k: &TensorDesc,
) -> Result<(usize, usize), PlanError> {
    let meta = node.ulysses_meta.as_ref();
    if node.sequence_parallel && graph.ulysses_rank.is_distributed() {
        let sp = UlyssesShardPlan::from_local_attention_with_global(
            graph.ulysses_rank,
            q.shape[1],
            k.shape[1],
            meta.map(|m| m.global_seq_q),
            meta.map(|m| m.global_seq_kv),
            p.heads,
            p.kv_heads,
            p.head_dim,
        )?;
        Ok((sp.padded_seq_len, sp.padded_kv_seq_len))
    } else {
        Ok((q.shape[1], k.shape[1]))
    }
}

#[cfg(feature = "cuda")]
fn masked_sdpa_workspace_bytes_for(
    valid_sq: usize,
    valid_sk: usize,
    hd: usize,
    dtype: DType,
) -> Result<u64, String> {
    let eb = dtype.byte_size();
    let bq = valid_sq.min(512).max(1);
    let sk = valid_sk.max(1);
    let align = |n: usize, mul: usize| -> Result<u64, String> {
        (n as u64)
            .checked_mul(mul as u64)
            .and_then(|v| v.checked_next_multiple_of(256))
            .ok_or_else(|| "masked_sdpa workspace overflow".to_owned())
    };
    let q_raw = align(bq.saturating_mul(hd), eb)?;
    let k_raw = align(sk.saturating_mul(hd), eb)?;
    let v_raw = k_raw;
    let q_f32 = align(bq.saturating_mul(hd), 4)?;
    let k_f32 = align(sk.saturating_mul(hd), 4)?;
    let v_f32 = k_f32;
    let scores = align(bq.saturating_mul(sk), 4)?;
    let mask = scores;
    let out_f32 = q_f32;
    let out_raw = q_raw;
    [
        q_raw, k_raw, v_raw, q_f32, k_f32, v_f32, scores, mask, out_f32, out_raw,
    ]
    .into_iter()
    .try_fold(0u64, |acc, v| {
        acc.checked_add(v)
            .ok_or_else(|| "masked_sdpa workspace overflow".to_owned())
    })
}

/// Map each logical token index `0..valid_len` to `(segment_index, segment_kind, offset_in_segment)`.
fn build_segment_token_map(
    segments: &[(AttnSegKind, usize)],
    valid_len: usize,
) -> Vec<(usize, AttnSegKind, usize)> {
    let mut out = Vec::with_capacity(valid_len);
    if segments.is_empty() {
        for i in 0..valid_len {
            out.push((0, AttnSegKind::Dense, i));
        }
        return out;
    }
    for (seg_idx, &(kind, len)) in segments.iter().enumerate() {
        for off in 0..len {
            if out.len() == valid_len {
                return out;
            }
            out.push((seg_idx, kind, off));
        }
    }
    let tail_seg = segments.len();
    let mut tail_off = 0usize;
    while out.len() < valid_len {
        out.push((tail_seg, AttnSegKind::Dense, tail_off));
        tail_off += 1;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn attn_position_allowed(
    mask: AttentionMask,
    qi: usize,
    ki: usize,
    valid_sq: usize,
    valid_sk: usize,
    k_limit: usize,
    q_seg: (usize, AttnSegKind, usize),
    k_seg: (usize, AttnSegKind, usize),
    has_segments: bool,
) -> bool {
    if qi >= valid_sq || ki >= valid_sk || ki >= k_limit {
        return false;
    }
    let eff_sk = k_limit.min(valid_sk);
    let causal_offset = eff_sk as isize - valid_sq as isize;
    let mask_ok = match mask {
        AttentionMask::Dense | AttentionMask::RowBias => true,
        AttentionMask::Causal => (ki as isize) <= (qi as isize) + causal_offset,
        AttentionMask::BlockSparse { block_size } => {
            let bs = block_size.max(1) as isize;
            let q_pos = (qi as isize) + causal_offset;
            if q_pos < 0 {
                false
            } else {
                let q_blk = q_pos.div_euclid(bs);
                let max_k = (q_blk + 1) * bs - 1;
                (ki as isize) <= max_k
            }
        }
    };
    if !mask_ok {
        return false;
    }
    if !has_segments {
        return true;
    }
    let (qs, qk, q_off) = q_seg;
    let (ks, kk, k_off) = k_seg;
    if qk == AttnSegKind::Isolated || kk == AttnSegKind::Isolated {
        return qs == ks;
    }
    match qk {
        AttnSegKind::Causal => ks < qs || (ks == qs && k_off <= q_off),
        AttnSegKind::Block => ks <= qs,
        AttnSegKind::Dense => match kk {
            AttnSegKind::Dense => true,
            AttnSegKind::Causal | AttnSegKind::Block => ks <= qs,
            AttnSegKind::Isolated => qs == ks,
        },
        AttnSegKind::Isolated => qs == ks,
    }
}

fn read_key_lens_from_bytes(
    bytes: &[u8],
    desc: &TensorDesc,
    batch: usize,
    ctx: &str,
) -> Result<Vec<usize>, ExecError> {
    let n = desc.numel().map_err(|e| ExecError::Backend {
        context: ctx.to_owned(),
        detail: e.to_string(),
    })?;
    if n != 1 && n != batch {
        return Err(ExecError::Backend {
            context: ctx.to_owned(),
            detail: format!("key_len numel {n} does not match batch {batch} or scalar 1"),
        });
    }
    let mut raw = Vec::with_capacity(n);
    match desc.dtype {
        DType::I64 => {
            for i in 0..n {
                let off = i * 8;
                let s = bytes.get(off..off + 8).ok_or_else(|| ExecError::Backend {
                    context: ctx.to_owned(),
                    detail: "key_len I64 buffer truncated".to_owned(),
                })?;
                let v = i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
                raw.push(usize::try_from(v.max(0)).unwrap_or(0));
            }
        }
        DType::I32 => {
            for i in 0..n {
                let off = i * 4;
                let s = bytes.get(off..off + 4).ok_or_else(|| ExecError::Backend {
                    context: ctx.to_owned(),
                    detail: "key_len I32 buffer truncated".to_owned(),
                })?;
                let v = i32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                raw.push(usize::try_from(v.max(0)).unwrap_or(0));
            }
        }
        dt => {
            return Err(ExecError::Backend {
                context: ctx.to_owned(),
                detail: format!("key_len requires I64 or I32 dtype, got {dt}"),
            });
        }
    }
    if n == 1 {
        Ok(vec![raw[0]; batch])
    } else {
        Ok(raw)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_attn_bias_at(
    bytes: &[u8],
    desc: &TensorDesc,
    kind: AttnBiasKind,
    b: usize,
    h: usize,
    qi: usize,
    ki: usize,
    qs: usize,
    ks: usize,
) -> Result<f32, ExecError> {
    let idx = match kind {
        AttnBiasKind::Key => match desc.shape.as_slice() {
            [sk_b] => {
                if *sk_b == 1 {
                    0
                } else {
                    ki
                }
            }
            [b_b, sk_b] => {
                let bi = if *b_b == 1 { 0 } else { b };
                let kj = if *sk_b == 1 { 0 } else { ki };
                bi * *sk_b + kj
            }
            [b_b, h_b, sk_b] => {
                let bi = if *b_b == 1 { 0 } else { b };
                let hi = if *h_b == 1 { 0 } else { h };
                let kj = if *sk_b == 1 { 0 } else { ki };
                (bi * *h_b + hi) * *sk_b + kj
            }
            [b_b, h_b, sq_b, sk_b] => {
                let bi = if *b_b == 1 { 0 } else { b };
                let hi = if *h_b == 1 { 0 } else { h };
                let qj = if *sq_b == 1 { 0 } else { qi };
                let kj = if *sk_b == 1 { 0 } else { ki };
                ((bi * *h_b + hi) * *sq_b + qj) * *sk_b + kj
            }
            other => {
                return Err(ExecError::Backend {
                    context: "eval_attn_bias(Key)".to_owned(),
                    detail: format!("unsupported Key bias shape {other:?}"),
                });
            }
        },
        AttnBiasKind::Segment => match desc.shape.as_slice() {
            [nq, nk] => {
                let qj = if *nq == 1 { 0 } else { qs };
                let kj = if *nk == 1 { 0 } else { ks };
                qj * *nk + kj
            }
            [h_b, nq, nk] => {
                let hi = if *h_b == 1 { 0 } else { h };
                let qj = if *nq == 1 { 0 } else { qs };
                let kj = if *nk == 1 { 0 } else { ks };
                (hi * *nq + qj) * *nk + kj
            }
            [b_b, h_b, nq, nk] => {
                let bi = if *b_b == 1 { 0 } else { b };
                let hi = if *h_b == 1 { 0 } else { h };
                let qj = if *nq == 1 { 0 } else { qs };
                let kj = if *nk == 1 { 0 } else { ks };
                ((bi * *h_b + hi) * *nq + qj) * *nk + kj
            }
            other => {
                return Err(ExecError::Backend {
                    context: "eval_attn_bias(Segment)".to_owned(),
                    detail: format!("unsupported Segment bias shape {other:?}"),
                });
            }
        },
    };
    read_elem_f32(bytes, 0, idx, desc.dtype)
}

#[allow(clippy::too_many_arguments)]
fn compute_timestep_embedding_bytes(
    in_bytes: &[u8],
    in_desc: &TensorDesc,
    out_desc: &TensorDesc,
    dim: usize,
    scale: f32,
    cos_first: bool,
    shift: f32,
    max_period: f32,
    round_input: bool,
    ctx: &str,
) -> Result<Vec<u8>, ExecError> {
    let batch = in_desc.numel().map_err(|e| ExecError::Backend {
        context: ctx.to_owned(),
        detail: e.to_string(),
    })?;
    let out_len = usize::try_from(out_desc.byte_len().map_err(|e| ExecError::Backend {
        context: ctx.to_owned(),
        detail: e.to_string(),
    })?)
    .map_err(|_| ExecError::Backend {
        context: ctx.to_owned(),
        detail: "timestep_embedding output length exceeds usize".to_owned(),
    })?;
    let mut out = vec![0u8; out_len];
    let half = dim / 2;
    let denom = (half as f64 - f64::from(shift)).max(1.0);
    let log_period = f64::from(max_period.max(1.0)).ln();
    for b in 0..batch {
        let raw = read_elem_f32(in_bytes, 0, b, in_desc.dtype)?;
        let t_eff = if round_input {
            let q = bf16_bits_to_f32(f32_to_bf16_bits(raw));
            bf16_bits_to_f32(f32_to_bf16_bits(q * scale))
        } else {
            raw * scale
        };
        let base = b * dim;
        for i in 0..half {
            let freq = (-log_period * (i as f64) / denom).exp();
            let angle = f64::from(t_eff) * freq;
            let s = angle.sin() as f32;
            let c = angle.cos() as f32;
            let (first, second) = if cos_first { (c, s) } else { (s, c) };
            write_elem_f32(&mut out, 0, base + i, out_desc.dtype, first)?;
            write_elem_f32(&mut out, 0, base + half + i, out_desc.dtype, second)?;
        }
        if dim % 2 == 1 {
            write_elem_f32(&mut out, 0, base + dim - 1, out_desc.dtype, 0.0)?;
        }
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn modulate_f32_workspace_bytes(
    x: &TensorDesc,
    scale: &TensorDesc,
    shift_dt: Option<DType>,
    zero_centered: bool,
) -> Result<u64, String> {
    let fast_half = matches!(x.dtype, DType::Bf16 | DType::Fp16)
        && !zero_centered
        && shift_dt.is_none_or(|dt| dt == x.dtype)
        && scale.dtype == x.dtype;
    if fast_half {
        return Ok(0);
    }
    let dim = *x
        .shape
        .last()
        .ok_or_else(|| "modulate input rank 0".to_owned())?;
    let x_numel = x.numel().map_err(|e| e.to_string())?;
    let scale_numel = scale.numel().map_err(|e| e.to_string())?;
    let buf_bytes = (x_numel as u64)
        .checked_mul(4)
        .and_then(|v| v.checked_next_multiple_of(256))
        .ok_or_else(|| "modulate F32 workspace overflow".to_owned())?;
    let aux_bytes = (scale_numel.max(dim) as u64)
        .checked_mul(4)
        .and_then(|v| v.checked_next_multiple_of(256))
        .ok_or_else(|| "modulate F32 aux overflow".to_owned())?;
    buf_bytes
        .checked_mul(2)
        .and_then(|v| v.checked_add(aux_bytes))
        .ok_or_else(|| "modulate F32 total workspace overflow".to_owned())
}

#[cfg(feature = "cuda")]
fn moe_cuda_workspace_bytes(
    tokens: usize,
    experts: usize,
    in_features: usize,
    hidden: usize,
    dtype: DType,
) -> Result<u64, String> {
    let eb = dtype.byte_size();
    let align = |n: usize, mul: usize| -> Result<u64, String> {
        (n as u64)
            .checked_mul(mul as u64)
            .and_then(|v| v.checked_next_multiple_of(256))
            .ok_or_else(|| "moe workspace overflow".to_owned())
    };
    let x_f32 = align(tokens.saturating_mul(in_features), 4)?;
    let rw_f32 = align(experts.saturating_mul(in_features), 4)?;
    let logits = align(tokens.saturating_mul(experts), 4)?;
    let x_eb = align(tokens.saturating_mul(in_features), eb)?;
    let mid_eb = align(tokens.saturating_mul(hidden), eb)?;
    x_f32
        .checked_mul(3)
        .and_then(|v| v.checked_add(rw_f32))
        .and_then(|v| v.checked_add(logits))
        .and_then(|v| v.checked_add(x_eb.checked_mul(2)?))
        .and_then(|v| v.checked_add(mid_eb.checked_mul(2)?))
        .ok_or_else(|| "moe total workspace overflow".to_owned())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn launch_cuda_modulate_f32_path(
    cuda: &CudaEngineInner,
    node_name: &str,
    x_dtype: DType,
    norm_kind: NormKind,
    zero_centered: bool,
    out_ptr: CuDevicePtr,
    x_ptr: CuDevicePtr,
    nw_info: Option<(CuDevicePtr, DType)>,
    nb_info: Option<(CuDevicePtr, DType)>,
    shift_info: Option<(CuDevicePtr, DType)>,
    scale_info: (CuDevicePtr, DType),
    rows: usize,
    dim: usize,
    mod_rows: usize,
    rows_per_mod: i64,
    eps: f32,
    ws_base: CuDevicePtr,
    ws_len: u64,
    stream: crate::cuda_ffi::StreamHandle,
) -> Result<(), ExecError> {
    let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
        context: node_name.to_owned(),
        detail: "CUDA F32-param Modulate requires conv_vae sidecar ops".to_owned(),
    })?;
    let x_numel = rows * dim;
    let mod_numel = mod_rows * dim;
    let buf_bytes = (x_numel * 4).next_multiple_of(256);
    let aux_bytes = (mod_numel.max(dim) * 4).next_multiple_of(256);
    let need = (buf_bytes * 2 + aux_bytes) as u64;
    if ws_len < need {
        return Err(ExecError::Backend {
            context: node_name.to_owned(),
            detail: format!("CUDA F32-param Modulate workspace {ws_len} B < needed {need} B"),
        });
    }
    let buf_a = ws_base;
    let buf_b = buf_a + buf_bytes as u64;
    let buf_c = buf_b + buf_bytes as u64;
    let x_code = dtype_to_cast_code(x_dtype)?;
    if x_dtype == DType::F32 {
        cuda.dtod_async(buf_a, x_ptr, x_numel * 4)
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
    } else {
        cuda.ops()
            .cast_dtype(x_ptr, buf_a, x_numel as i64, x_code, 0, stream)
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
    }

    let load_dim_f32 =
        |ptr: CuDevicePtr, dt: DType, dst: CuDevicePtr| -> Result<CuDevicePtr, ExecError> {
            if dt == DType::F32 {
                Ok(ptr)
            } else {
                cuda.ops()
                    .cast_dtype(ptr, dst, dim as i64, dtype_to_cast_code(dt)?, 0, stream)
                    .map_err(|e| map_strassen_err(node_name, 0, e))?;
                Ok(dst)
            }
        };

    match norm_kind {
        NormKind::RmsNorm => {
            let w_f32 = match nw_info {
                Some((p, dt)) => Some(load_dim_f32(p, dt, buf_c)?),
                None => None,
            };
            if zero_centered && w_f32.is_some() {
                cuda.ops()
                    .zero_center_rms_norm_f32(
                        buf_a,
                        w_f32,
                        buf_b,
                        rows as i64,
                        dim as i32,
                        eps,
                        stream,
                    )
                    .map_err(|e| map_strassen_err(node_name, 0, e))?;
            } else {
                cuda.ops()
                    .rmsnorm_fp32(buf_a, w_f32, buf_b, rows as i64, dim as i32, eps, stream)
                    .map_err(|e| map_strassen_err(node_name, 0, e))?;
            }
        }
        NormKind::LayerNorm => {
            if zero_centered && let Some((wp, wdt)) = nw_info {
                cv.layer_norm_affine_f32(buf_a, None, None, buf_b, rows, dim, eps, stream)
                    .map_err(|e| map_strassen_err(node_name, 0, e))?;
                let w_f32 = load_dim_f32(wp, wdt, buf_c)?;
                cuda.ops()
                    .copy_strided(w_f32, buf_a, &[rows as i64, dim as i64], &[0, 1], 4, stream)
                    .map_err(|e| map_strassen_err(node_name, 0, e))?;
                cv.mul_elementwise(DType::F32, buf_a, buf_b, buf_a, x_numel, stream)
                    .map_err(|e| map_strassen_err(node_name, 0, e))?;
                cuda.ops()
                    .add_f32_inplace(buf_b, buf_a, x_numel as i64, stream)
                    .map_err(|e| map_strassen_err(node_name, 0, e))?;
                if let Some((bp, bdt)) = nb_info {
                    let b_f32 = load_dim_f32(bp, bdt, buf_c)?;
                    cv.add_bias_f32(buf_b, b_f32, rows, dim, stream)
                        .map_err(|e| map_strassen_err(node_name, 0, e))?;
                }
            } else {
                let w_f32 = match nw_info {
                    Some((p, dt)) => Some(load_dim_f32(p, dt, buf_c)?),
                    None => None,
                };
                cv.layer_norm_affine_f32(buf_a, w_f32, None, buf_b, rows, dim, eps, stream)
                    .map_err(|e| map_strassen_err(node_name, 0, e))?;
                if let Some((bp, bdt)) = nb_info {
                    let b_f32 = load_dim_f32(bp, bdt, buf_c)?;
                    cv.add_bias_f32(buf_b, b_f32, rows, dim, stream)
                        .map_err(|e| map_strassen_err(node_name, 0, e))?;
                }
            }
        }
    }

    let load_mod_param = |ptr: CuDevicePtr, dt: DType| -> Result<CuDevicePtr, ExecError> {
        let src_f32 = if dt == DType::F32 {
            ptr
        } else {
            cuda.ops()
                .cast_dtype(
                    ptr,
                    buf_c,
                    mod_numel as i64,
                    dtype_to_cast_code(dt)?,
                    0,
                    stream,
                )
                .map_err(|e| map_strassen_err(node_name, 0, e))?;
            buf_c
        };
        if mod_rows == rows {
            Ok(src_f32)
        } else {
            cuda.ops()
                .copy_strided(
                    src_f32,
                    buf_a,
                    &[mod_rows as i64, rows_per_mod, dim as i64],
                    &[dim as i64, 0, 1],
                    4,
                    stream,
                )
                .map_err(|e| map_strassen_err(node_name, 0, e))?;
            Ok(buf_a)
        }
    };

    // (1 + scale) * normed = normed + scale * normed in full IEEE FP32.
    let scale_f32 = load_mod_param(scale_info.0, scale_info.1)?;
    cv.mul_elementwise(DType::F32, buf_b, scale_f32, buf_a, x_numel, stream)
        .map_err(|e| map_strassen_err(node_name, 0, e))?;
    cuda.ops()
        .add_f32_inplace(buf_b, buf_a, x_numel as i64, stream)
        .map_err(|e| map_strassen_err(node_name, 0, e))?;

    if let Some((sp, sdt)) = shift_info {
        let shift_f32 = load_mod_param(sp, sdt)?;
        cuda.ops()
            .add_f32_inplace(buf_b, shift_f32, x_numel as i64, stream)
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
    }

    if x_dtype == DType::F32 {
        cuda.dtod_async(out_ptr, buf_b, x_numel * 4)
            .map_err(|e| map_strassen_err(node_name, 0, e))
    } else {
        cuda.ops()
            .cast_dtype(buf_b, out_ptr, x_numel as i64, 0, x_code, stream)
            .map_err(|e| map_strassen_err(node_name, 0, e))
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn launch_cuda_gate_residual_f32_path(
    cuda: &CudaEngineInner,
    node_name: &str,
    mode: GateMode,
    x_dtype: DType,
    g_dtype: DType,
    x_ptr: CuDevicePtr,
    y_ptr: CuDevicePtr,
    gate_ptr: CuDevicePtr,
    out_ptr: CuDevicePtr,
    x_bytes: usize,
    x_numel: usize,
    g_numel: usize,
    rows: usize,
    dim: usize,
    is_scalar: bool,
    gate_rows: usize,
    rows_per_gate: i64,
    ws_base: CuDevicePtr,
    ws_len: u64,
    stream: crate::cuda_ffi::StreamHandle,
) -> Result<(), ExecError> {
    let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Backend {
        context: node_name.to_owned(),
        detail: "CUDA F32-param GateResidual requires conv_vae sidecar ops".to_owned(),
    })?;
    let x_code = dtype_to_cast_code(x_dtype)?;
    let g_code = dtype_to_cast_code(g_dtype)?;

    // Fast layerscale path for small per-batch F32/BF16/FP16 gates on BF16/FP16 activations.
    if matches!(x_dtype, DType::Bf16 | DType::Fp16)
        && !is_scalar
        && gate_rows <= 64
        && mode != GateMode::Tanh
    {
        let need = (g_numel * 4).next_multiple_of(256) as u64;
        if ws_len < need {
            return Err(ExecError::Backend {
                context: node_name.to_owned(),
                detail: format!("CUDA GateResidual workspace {ws_len} B < needed {need} B"),
            });
        }
        if g_dtype == DType::F32 {
            cuda.dtod_async(ws_base, gate_ptr, g_numel * 4)
                .map_err(|e| map_strassen_err(node_name, 0, e))?;
        } else {
            cuda.ops()
                .cast_dtype(gate_ptr, ws_base, g_numel as i64, g_code, 0, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?;
        }
        if mode == GateMode::Sigmoid {
            cv.unary(DType::F32, ws_base, ws_base, 2, 0.0, g_numel, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?;
        }
        if out_ptr != x_ptr {
            cuda.dtod_async(out_ptr, x_ptr, x_bytes)
                .map_err(|e| map_strassen_err(node_name, 0, e))?;
        }
        let eb = x_dtype.byte_size();
        let chunk_bytes = ((rows_per_gate as usize) * dim * eb) as u64;
        let gate_row_bytes = (dim * 4) as u64;
        for gr in 0..gate_rows {
            let o_off = out_ptr + (gr as u64) * chunk_bytes;
            let y_off = y_ptr + (gr as u64) * chunk_bytes;
            let g_off = ws_base + (gr as u64) * gate_row_bytes;
            match x_dtype {
                DType::Bf16 => cuda.ops().layerscale_residual_bf16_f32(
                    o_off,
                    y_off,
                    g_off,
                    rows_per_gate,
                    dim as i32,
                    false,
                    stream,
                ),
                DType::Fp16 => cuda.ops().layerscale_residual_f16_f32(
                    o_off,
                    y_off,
                    g_off,
                    rows_per_gate,
                    dim as i32,
                    stream,
                ),
                _ => unreachable!(),
            }
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
        }
        return Ok(());
    }

    let x_f32_bytes = (x_numel * 4).next_multiple_of(256);
    let g_f32_bytes = (g_numel * 4).next_multiple_of(256);
    let need = (x_f32_bytes * 2 + g_f32_bytes) as u64;
    if ws_len < need {
        return Err(ExecError::Backend {
            context: node_name.to_owned(),
            detail: format!("CUDA GateResidual F32 workspace {ws_len} B < needed {need} B"),
        });
    }
    let buf_a = ws_base;
    let buf_b = buf_a + x_f32_bytes as u64;
    let buf_g = buf_b + x_f32_bytes as u64;

    if g_dtype == DType::F32 {
        cuda.dtod_async(buf_g, gate_ptr, g_numel * 4)
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
    } else {
        cuda.ops()
            .cast_dtype(gate_ptr, buf_g, g_numel as i64, g_code, 0, stream)
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
    }
    match mode {
        GateMode::Linear => {}
        GateMode::Sigmoid => {
            cv.unary(DType::F32, buf_g, buf_g, 2, 0.0, g_numel, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?;
        }
        GateMode::Tanh => {
            // tanh(g) = 2 * sigmoid(2 * g) - 1; apply `2 * sigmoid(2 * g)` here and subtract `y` below.
            cuda.ops()
                .scale_f32_inplace(buf_g, 2.0, g_numel as i64, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?;
            cv.unary(DType::F32, buf_g, buf_g, 3, 0.0, g_numel, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?;
        }
    }
    if is_scalar {
        cuda.ops()
            .copy_strided(buf_g, buf_a, &[x_numel as i64], &[0], 4, stream)
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
    } else if gate_rows == rows {
        cuda.dtod_async(buf_a, buf_g, x_numel * 4)
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
    } else {
        cuda.ops()
            .copy_strided(
                buf_g,
                buf_a,
                &[gate_rows as i64, rows_per_gate, dim as i64],
                &[dim as i64, 0, 1],
                4,
                stream,
            )
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
    }
    if x_dtype == DType::F32 {
        cuda.dtod_async(buf_b, y_ptr, x_numel * 4)
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
    } else {
        cuda.ops()
            .cast_dtype(y_ptr, buf_b, x_numel as i64, x_code, 0, stream)
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
    }
    cv.mul_elementwise(DType::F32, buf_a, buf_b, buf_a, x_numel, stream)
        .map_err(|e| map_strassen_err(node_name, 0, e))?;
    if mode == GateMode::Tanh {
        cuda.ops()
            .scale_f32_inplace(buf_b, -1.0, x_numel as i64, stream)
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
        cuda.ops()
            .add_f32_inplace(buf_a, buf_b, x_numel as i64, stream)
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
    }
    if x_dtype == DType::F32 {
        cuda.dtod_async(buf_b, x_ptr, x_numel * 4)
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
    } else {
        cuda.ops()
            .cast_dtype(x_ptr, buf_b, x_numel as i64, x_code, 0, stream)
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
    }
    cuda.ops()
        .add_f32_inplace(buf_b, buf_a, x_numel as i64, stream)
        .map_err(|e| map_strassen_err(node_name, 0, e))?;
    if x_dtype == DType::F32 {
        cuda.dtod_async(out_ptr, buf_b, x_numel * 4)
            .map_err(|e| map_strassen_err(node_name, 0, e))
    } else {
        cuda.ops()
            .cast_dtype(buf_b, out_ptr, x_numel as i64, 0, x_code, stream)
            .map_err(|e| map_strassen_err(node_name, 0, e))
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn launch_cuda_moe_expert_ffn(
    cuda: &CudaEngineInner,
    cv: &crate::cuda_ffi::StrassenConvVaeOps,
    state: &CudaExecState,
    node_name: &str,
    dtype: DType,
    act: FfnAct,
    ew: &MoeExpertWeights,
    weight_slot: Option<SlotRef>,
    x_ptr: CuDevicePtr,
    out_ptr: CuDevicePtr,
    mid_a: CuDevicePtr,
    mid_b: CuDevicePtr,
    rows: usize,
    in_features: usize,
    hidden: usize,
    stream: crate::cuda_ffi::StreamHandle,
) -> Result<(), ExecError> {
    let up_w = resolve_cuda_weight_ptr(state, &ew.up_proj, weight_slot)?;
    let dn_w = resolve_cuda_weight_ptr(state, &ew.down_proj, weight_slot)?;
    let mid_numel = rows * hidden;
    dispatch_cuda_linear(
        cuda,
        dtype,
        x_ptr,
        up_w,
        None,
        mid_a,
        rows,
        hidden,
        in_features,
        stream,
    )
    .map_err(|e| map_strassen_err(node_name, 0, e))?;
    match act {
        FfnAct::SwiGlu => {
            let gw = ew.gate_proj.as_ref().ok_or_else(|| ExecError::Backend {
                context: node_name.to_owned(),
                detail: "CUDA Moe SwiGlu expert missing gate_proj".to_owned(),
            })?;
            let gate_w = resolve_cuda_weight_ptr(state, gw, weight_slot)?;
            dispatch_cuda_linear(
                cuda,
                dtype,
                x_ptr,
                gate_w,
                None,
                mid_b,
                rows,
                hidden,
                in_features,
                stream,
            )
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
            match dtype {
                DType::Bf16 => cuda
                    .ops()
                    .silu_mul_bf16(
                        mid_b,
                        Some(mid_a),
                        mid_a,
                        rows as i64,
                        hidden as i32,
                        hidden as i64,
                        hidden as i64,
                        true,
                        stream,
                    )
                    .map_err(|e| map_strassen_err(node_name, 0, e))?,
                DType::Fp16 => {
                    cuda.ops()
                        .silu_f16(mid_b, mid_b, mid_numel as i64, stream)
                        .map_err(|e| map_strassen_err(node_name, 0, e))?;
                    cv.mul_elementwise(DType::Fp16, mid_b, mid_a, mid_a, mid_numel, stream)
                        .map_err(|e| map_strassen_err(node_name, 0, e))?;
                }
                DType::F32 => {
                    cuda.ops()
                        .silu_f32(mid_b, mid_b, mid_numel as i64, stream)
                        .map_err(|e| map_strassen_err(node_name, 0, e))?;
                    cv.mul_elementwise(DType::F32, mid_b, mid_a, mid_a, mid_numel, stream)
                        .map_err(|e| map_strassen_err(node_name, 0, e))?;
                }
                dt => {
                    return Err(ExecError::Backend {
                        context: node_name.to_owned(),
                        detail: format!("CUDA Moe SwiGlu unsupported dtype {dt}"),
                    });
                }
            }
        }
        FfnAct::GeGlu => {
            let gw = ew.gate_proj.as_ref().ok_or_else(|| ExecError::Backend {
                context: node_name.to_owned(),
                detail: "CUDA Moe GeGlu expert missing gate_proj".to_owned(),
            })?;
            let gate_w = resolve_cuda_weight_ptr(state, gw, weight_slot)?;
            dispatch_cuda_linear(
                cuda,
                dtype,
                x_ptr,
                gate_w,
                None,
                mid_b,
                rows,
                hidden,
                in_features,
                stream,
            )
            .map_err(|e| map_strassen_err(node_name, 0, e))?;
            cv.unary(dtype, mid_b, mid_b, 1, 0.0, mid_numel, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?;
            cv.mul_elementwise(dtype, mid_b, mid_a, mid_a, mid_numel, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?;
        }
        FfnAct::Silu => match dtype {
            DType::Bf16 => cuda
                .ops()
                .silu_bf16(mid_a, mid_a, mid_numel as i64, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?,
            DType::Fp16 => cuda
                .ops()
                .silu_f16(mid_a, mid_a, mid_numel as i64, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?,
            DType::F32 => cuda
                .ops()
                .silu_f32(mid_a, mid_a, mid_numel as i64, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?,
            dt => {
                return Err(ExecError::Backend {
                    context: node_name.to_owned(),
                    detail: format!("CUDA Moe Silu unsupported dtype {dt}"),
                });
            }
        },
        FfnAct::Gelu => match dtype {
            DType::Bf16 => cuda
                .ops()
                .gelu_tanh_bf16(mid_a, mid_a, mid_numel as i64, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?,
            DType::Fp16 | DType::F32 => cv
                .unary(dtype, mid_a, mid_a, 6, 0.0, mid_numel, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?,
            dt => {
                return Err(ExecError::Backend {
                    context: node_name.to_owned(),
                    detail: format!("CUDA Moe Gelu unsupported dtype {dt}"),
                });
            }
        },
        FfnAct::GeluErf => {
            cv.unary(dtype, mid_a, mid_a, 1, 0.0, mid_numel, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?;
        }
        FfnAct::Relu2 => {
            cv.unary(dtype, mid_a, mid_a, 0, 0.0, mid_numel, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?;
            cv.mul_elementwise(dtype, mid_a, mid_a, mid_a, mid_numel, stream)
                .map_err(|e| map_strassen_err(node_name, 0, e))?;
        }
    }
    dispatch_cuda_linear(
        cuda,
        dtype,
        mid_a,
        dn_w,
        None,
        out_ptr,
        rows,
        in_features,
        hidden,
        stream,
    )
    .map_err(|e| map_strassen_err(node_name, 0, e))
}

/// An int8 or fp8 linear's workspace: the quantized activation `[m, k]` (one byte each), then its
/// F32 row scales. Returns `(scale offset, total bytes)`.
#[cfg(feature = "cuda")]
fn act_quant_layout(m: usize, k: usize) -> Option<(u64, u64)> {
    let q = (m as u64)
        .checked_mul(k as u64)?
        .checked_next_multiple_of(QUANT_PART_ALIGN)?;
    Some((q, q.checked_add((m as u64).checked_mul(4)?)?))
}

#[cfg(feature = "cuda")]
struct GgmlLinearWsLayout {
    x_f32_off: u64,
    q8_1_off: u64,
    fixup_off: u64,
    fixup_bytes: usize,
    dst_f32_off: u64,
    bias_f32_off: u64,
    total_bytes: u64,
    j_best: i32,
    use_mmvq: bool,
}

#[cfg(feature = "cuda")]
fn ggml_weight_type(encoding: WeightEncoding) -> Result<GgmlType, Error> {
    match encoding {
        WeightEncoding::GgmlQ8_0 => Ok(GgmlType::Q8_0),
        WeightEncoding::GgmlQ4K => Ok(GgmlType::Q4K),
        other => Err(Error::Unsupported(format!(
            "expected GGML Q8_0 or Q4_K weight encoding, got {other}"
        ))),
    }
}

#[cfg(feature = "cuda")]
fn ggml_linear_ws_layout(
    cuda: &CudaEngineInner,
    weight_enc: WeightEncoding,
    bias_enc: Option<WeightEncoding>,
    act_dt: DType,
    m: usize,
    n: usize,
    k: usize,
) -> Result<GgmlLinearWsLayout, Error> {
    let wt = ggml_weight_type(weight_enc)?;
    let align = |v: u64| {
        v.checked_next_multiple_of(QUANT_PART_ALIGN)
            .ok_or_else(|| Error::Config("ggml linear workspace alignment overflow".into()))
    };
    let mut cursor = 0u64;

    let x_f32_off = cursor;
    if act_dt == DType::Fp16 {
        let bytes = (m as u64)
            .checked_mul(k as u64)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| Error::Config("ggml linear x_f32 size overflow".into()))?;
        cursor = cursor
            .checked_add(align(bytes)?)
            .ok_or_else(|| Error::Config("ggml linear workspace overflow".into()))?;
    }

    let q8_1_off = cursor;
    let use_mmvq = m <= GGML_MMVQ_MAX_BATCH_SIZE;
    let (fixup_off, fixup_bytes, j_best) = if use_mmvq {
        let q8_bytes = (m as u64)
            .checked_mul(GgmlType::q8_1_row_bytes(k) as u64)
            .ok_or_else(|| Error::Config("ggml mmvq q8_1 size overflow".into()))?;
        cursor = cursor
            .checked_add(align(q8_bytes)?)
            .ok_or_else(|| Error::Config("ggml linear workspace overflow".into()))?;
        (cursor, 0usize, 0i32)
    } else {
        let ki = i32::try_from(k).map_err(|_| Error::Config(format!("k={k} exceeds i32")))?;
        let ni = i32::try_from(n).map_err(|_| Error::Config(format!("n={n} exceeds i32")))?;
        let mi = i32::try_from(m).map_err(|_| Error::Config(format!("m={m} exceeds i32")))?;
        let ws = cuda
            .ops()
            .ggml_mmq_workspace_bytes(wt.as_raw(), ki, ni, mi, 0, 1, 1, false)?;
        let q8_bytes = GgmlType::mmq_q8_1_bytes(k, m, ws.src1_pad_bytes) as u64;
        cursor = cursor
            .checked_add(align(q8_bytes)?)
            .ok_or_else(|| Error::Config("ggml linear workspace overflow".into()))?;
        let f_off = cursor;
        if ws.fixup_bytes > 0 {
            cursor = cursor
                .checked_add(align(ws.fixup_bytes as u64)?)
                .ok_or_else(|| Error::Config("ggml linear workspace overflow".into()))?;
        }
        (f_off, ws.fixup_bytes, ws.j_best)
    };

    let dst_f32_off = cursor;
    if act_dt != DType::F32 {
        let dst_bytes = (m as u64)
            .checked_mul(n as u64)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| Error::Config("ggml linear dst_f32 size overflow".into()))?;
        cursor = cursor
            .checked_add(align(dst_bytes)?)
            .ok_or_else(|| Error::Config("ggml linear workspace overflow".into()))?;
    }

    let bias_f32_off = cursor;
    let needs_bias_f32_cast = match (bias_enc, act_dt) {
        (None, _) | (Some(WeightEncoding::F32), _) => false,
        (Some(WeightEncoding::Bf16), DType::Bf16) | (Some(WeightEncoding::F16), DType::Fp16) => {
            false
        }
        (Some(_), _) => true,
    };
    if needs_bias_f32_cast {
        let b_bytes = (n as u64)
            .checked_mul(4)
            .ok_or_else(|| Error::Config("ggml linear bias_f32 size overflow".into()))?;
        cursor = cursor
            .checked_add(align(b_bytes)?)
            .ok_or_else(|| Error::Config("ggml linear workspace overflow".into()))?;
    }

    Ok(GgmlLinearWsLayout {
        x_f32_off,
        q8_1_off,
        fixup_off,
        fixup_bytes,
        dst_f32_off,
        bias_f32_off,
        total_bytes: cursor,
        j_best,
        use_mmvq,
    })
}

#[cfg(feature = "cuda")]
fn add_bias_f32_any(
    cuda: &CudaEngineInner,
    y: CuDevicePtr,
    bias: CuDevicePtr,
    rows: usize,
    cols: usize,
    stream: crate::cuda_ffi::StreamHandle,
) -> Result<(), Error> {
    if cuda.ops().has_add_bias_f32() {
        return cuda
            .ops()
            .add_bias_f32(y, bias, rows as i64, cols as i32, stream);
    }
    if let Some(cv) = cuda.conv_vae_ops() {
        return cv.add_bias_f32(y, bias, rows, cols, stream);
    }
    cuda.ops()
        .add_bias_f32(y, bias, rows as i64, cols as i32, stream)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn dispatch_cuda_ggml_linear(
    cuda: &CudaEngineInner,
    weight: &WeightRef,
    act_dt: DType,
    [x_ptr, w_ptr, out_ptr]: [CuDevicePtr; 3],
    bias: Option<(CuDevicePtr, WeightEncoding)>,
    [m, n, k]: [usize; 3],
    ws: Option<(CuDevicePtr, u64)>,
    prequant_q8_1: Option<CuDevicePtr>,
    q8_scratch: Option<CuDevicePtr>,
    x_f32_override: Option<CuDevicePtr>,
    out_f32_override: Option<CuDevicePtr>,
    stream: crate::cuda_ffi::StreamHandle,
) -> Result<(), Error> {
    let wt = ggml_weight_type(weight.encoding)?;
    let layout = ggml_linear_ws_layout(
        cuda,
        weight.encoding,
        bias.map(|(_, e)| e),
        act_dt,
        m,
        n,
        k,
    )?;
    let skip_ws_check = layout.use_mmvq
        && prequant_q8_1.is_some()
        && out_f32_override.is_some()
        && bias.is_none();
    let (ws_ptr, ws_len) = match ws {
        Some(pair) => pair,
        None if skip_ws_check => (0, 0),
        None => {
            return Err(Error::Config(format!(
                "ggml linear '{}' needs {} B workspace, got None",
                weight.key, layout.total_bytes
            )));
        }
    };
    if !skip_ws_check && ws_len < layout.total_bytes {
        return Err(Error::Config(format!(
            "ggml linear '{}' workspace {} B < required {} B",
            weight.key, ws_len, layout.total_bytes
        )));
    }

    let (x_src, x_ggml_ty) = if let Some(xf32) = x_f32_override {
        (xf32, GgmlType::F32)
    } else if layout.use_mmvq && prequant_q8_1.is_some() {
        (x_ptr, GgmlType::F32)
    } else {
        match act_dt {
            DType::F32 => (x_ptr, GgmlType::F32),
            DType::Bf16 => (x_ptr, GgmlType::Bf16),
            DType::Fp16 => {
                let x_f32 = ws_ptr + layout.x_f32_off;
                cuda.ops()
                    .cast_dtype(x_ptr, x_f32, (m * k) as i64, 2, 0, stream)?;
                (x_f32, GgmlType::F32)
            }
            other => {
                return Err(Error::Unsupported(format!(
                    "ggml linear '{}' unsupported activation dtype {other}",
                    weight.key
                )));
            }
        }
    };

    let vy_ptr = if layout.use_mmvq {
        prequant_q8_1
            .or(q8_scratch)
            .unwrap_or(ws_ptr + layout.q8_1_off)
    } else {
        ws_ptr + layout.q8_1_off
    };
    let dst_f32_ptr = if let Some(dst_f32) = out_f32_override {
        dst_f32
    } else if act_dt == DType::F32 {
        out_ptr
    } else {
        ws_ptr + layout.dst_f32_off
    };

    let padded_k = GgmlType::padded_k(k);
    let ne00 = i64::try_from(k).map_err(|_| Error::Config(format!("k={k} overflows i64")))?;
    let ne0_padded =
        i64::try_from(padded_k).map_err(|_| Error::Config("padded_k overflows i64".into()))?;
    let ne1 = i64::try_from(m).map_err(|_| Error::Config(format!("m={m} overflows i64")))?;
    let stride_row_x = i32::try_from(k / wt.block_size())
        .map_err(|_| Error::Config("stride_row_x overflows i32".into()))?;
    let ki = i32::try_from(k).map_err(|_| Error::Config(format!("k={k} overflows i32")))?;
    let ni = i32::try_from(n).map_err(|_| Error::Config(format!("n={n} overflows i32")))?;
    let mi = i32::try_from(m).map_err(|_| Error::Config(format!("m={m} overflows i32")))?;

    if layout.use_mmvq {
        if prequant_q8_1.is_none() {
            cuda.ops().ggml_quantize_q8_1(
                x_src,
                x_ggml_ty.as_raw(),
                vy_ptr,
                ne00,
                ne00,
                ne00 * ne1,
                ne00 * ne1,
                ne0_padded,
                ne1,
                1,
                1,
                stream,
            )?;
        }
        let stride_col_y = i32::try_from(padded_k / GGML_QK8_1)
            .map_err(|_| Error::Config("stride_col_y overflows i32".into()))?;
        let launch = GgmlMmvqLaunch {
            vx: w_ptr,
            vy_q8_1: vy_ptr,
            ids: None,
            dst: dst_f32_ptr,
            gate: None,
            x_bias: None,
            gate_bias: None,
            weight_type: wt.as_raw(),
            glu_op: 2,
            glu_limit: 0.0,
            ncols_x: ki,
            nrows_x: ni,
            ncols_dst: mi,
            stride_row_x,
            stride_col_y,
            stride_col_dst: ni,
            nchannels_x: 1,
            nchannels_y: 1,
            nchannels_dst: 1,
            stride_channel_x: 0,
            stride_channel_y: 0,
            stride_channel_dst: 0,
            nsamples_x: 1,
            nsamples_dst: 1,
            stride_sample_x: 0,
            stride_sample_y: 0,
            stride_sample_dst: 0,
            ids_stride: 0,
        };
        cuda.ops().ggml_mmvq(&launch, stream)?;
    } else {
        cuda.ops().ggml_quantize_mmq_q8_1(
            x_src,
            x_ggml_ty.as_raw(),
            None,
            vy_ptr,
            wt.as_raw(),
            ne00,
            ne00,
            ne00 * ne1,
            ne00 * ne1,
            ne0_padded,
            ne1,
            1,
            1,
            false,
            0,
            stream,
        )?;
        let fixup_ptr = (layout.fixup_bytes > 0).then_some(ws_ptr + layout.fixup_off);
        let s12_u64 = ((m as u64) * (padded_k as u64) * (GGML_BLOCK_Q8_1_BYTES as u64))
            / ((GGML_QK8_1 as u64) * 4);
        let s12 = i32::try_from(s12_u64).unwrap_or(0);
        let stride_dst = mi.checked_mul(ni).unwrap_or(0);
        let launch = GgmlMmqLaunch {
            vx: w_ptr,
            vy_mmq_q8_1: vy_ptr,
            ids_dst: None,
            tile_spec: None,
            dst: dst_f32_ptr,
            tmp_fixup: fixup_ptr,
            tmp_fixup_bytes: layout.fixup_bytes,
            gate: None,
            weight_type: wt.as_raw(),
            glu_op: 2,
            glu_limit: 0.0,
            ncols_x: ki,
            nrows_x: ni,
            ncols_dst: mi,
            stride_row_x,
            ncols_y: mi,
            nrows_dst: ni,
            nchannels_x: 1,
            nchannels_y: 1,
            stride_channel_x: 0,
            stride_channel_y: s12,
            stride_channel_dst: stride_dst,
            nsamples_x: 1,
            nsamples_y: 1,
            stride_sample_x: 0,
            stride_sample_y: s12,
            stride_sample_dst: stride_dst,
            ntj: 0,
            j_best: layout.j_best,
        };
        cuda.ops().ggml_mmq(&launch, stream)?;
    }

    if out_f32_override.is_some() && bias.is_none() {
        return Ok(());
    }

    let out_elems = (m as i64)
        .checked_mul(n as i64)
        .ok_or_else(|| Error::Config("ggml linear output numel overflow".into()))?;
    let cast_to_act = || -> Result<(), Error> {
        match act_dt {
            DType::F32 => Ok(()),
            DType::Bf16 => cuda.ops().cast_dtype(dst_f32_ptr, out_ptr, out_elems, 0, 1, stream),
            DType::Fp16 => cuda.ops().cast_dtype(dst_f32_ptr, out_ptr, out_elems, 0, 2, stream),
            other => Err(Error::Unsupported(format!("ggml linear cast to {other}"))),
        }
    };

    match (bias, act_dt) {
        (None, _) => cast_to_act(),
        (Some((b_ptr, WeightEncoding::F32)), _) => {
            add_bias_f32_any(cuda, dst_f32_ptr, b_ptr, m, n, stream)?;
            cast_to_act()
        }
        (Some((b_ptr, WeightEncoding::Bf16)), DType::Bf16) => {
            cast_to_act()?;
            cuda.ops().add_bias_bf16(out_ptr, b_ptr, m as i64, ni, stream)
        }
        (Some((b_ptr, WeightEncoding::F16)), DType::Fp16) => {
            cast_to_act()?;
            cuda.ops().add_bias_f16(out_ptr, b_ptr, m as i64, ni, stream)
        }
        (Some((b_ptr, b_enc)), _) => {
            let src_code = match b_enc {
                WeightEncoding::Bf16 => 1,
                WeightEncoding::F16 => 2,
                other => {
                    return Err(Error::Unsupported(format!(
                        "ggml linear unsupported bias encoding {other}"
                    )));
                }
            };
            let b_f32 = ws_ptr + layout.bias_f32_off;
            cuda.ops().cast_dtype(b_ptr, b_f32, n as i64, src_code, 0, stream)?;
            add_bias_f32_any(cuda, dst_f32_ptr, b_f32, m, n, stream)?;
            cast_to_act()
        }
    }
}

/// Exact row byte size for a GGML block-quantized encoding (`GgmlQ8_0` or `GgmlQ4K`).
fn ggml_cpu_row_bytes(enc: WeightEncoding, cols: usize) -> Result<usize, ExecError> {
    let (block, bytes_per_block) = match enc {
        WeightEncoding::GgmlQ8_0 => (32usize, 34usize),
        WeightEncoding::GgmlQ4K => (256usize, 144usize),
        other => {
            return Err(ExecError::Backend {
                context: "ggml_cpu_row_bytes".to_owned(),
                detail: format!("not a GGML encoding: {other}"),
            });
        }
    };
    if cols == 0 || !cols.is_multiple_of(block) {
        return Err(ExecError::Backend {
            context: "ggml_cpu_row_bytes".to_owned(),
            detail: format!("{enc} row width {cols} must be a positive multiple of {block}"),
        });
    }
    (cols / block)
        .checked_mul(bytes_per_block)
        .ok_or_else(|| ExecError::Backend {
            context: "ggml_cpu_row_bytes".to_owned(),
            detail: format!("{enc} row_bytes overflow for cols={cols}"),
        })
}

/// Exact `llama.cpp` `dequantize_row_q8_0` / `dequantize_row_q4_K` CPU reference mirror.
fn dequantize_ggml_row_f32(
    enc: WeightEncoding,
    src: &[u8],
    cols: usize,
    out: &mut [f32],
) -> Result<(), ExecError> {
    let expected = ggml_cpu_row_bytes(enc, cols)?;
    if src.len() != expected || out.len() != cols {
        return Err(ExecError::Backend {
            context: "dequantize_ggml_row_f32".to_owned(),
            detail: format!(
                "{enc} row length mismatch: src={} B (expected {expected} B), out={} elems (expected {cols})",
                src.len(),
                out.len()
            ),
        });
    }
    match enc {
        WeightEncoding::GgmlQ8_0 => {
            for (b, blk) in src.chunks_exact(34).enumerate() {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dst = &mut out[b * 32..b * 32 + 32];
                for (j, &q) in blk[2..34].iter().enumerate() {
                    dst[j] = (q as i8) as f32 * d;
                }
            }
            Ok(())
        }
        WeightEncoding::GgmlQ4K => {
            for (b, blk) in src.chunks_exact(144).enumerate() {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let base = b * 256;
                for a in 0..8 {
                    let (sc, m) = if a < 4 {
                        ((scales[a] & 63) as f32, (scales[a + 4] & 63) as f32)
                    } else {
                        (
                            ((scales[a + 4] & 15) | ((scales[a - 4] >> 6) << 4)) as f32,
                            ((scales[a + 4] >> 4) | ((scales[a] >> 6) << 4)) as f32,
                        )
                    };
                    let dl = d * sc;
                    let ml = dmin * m;
                    let q = &qs[32 * (a / 2)..32 * (a / 2) + 32];
                    let dst = &mut out[base + a * 32..base + a * 32 + 32];
                    if a % 2 == 0 {
                        for l in 0..32 {
                            dst[l] = dl * ((q[l] & 15) as f32) - ml;
                        }
                    } else {
                        for l in 0..32 {
                            dst[l] = dl * ((q[l] >> 4) as f32) - ml;
                        }
                    }
                }
            }
            Ok(())
        }
        other => Err(ExecError::Backend {
            context: "dequantize_ggml_row_f32".to_owned(),
            detail: format!("unsupported GGML encoding {other}"),
        }),
    }
}

/// `gemm_int8_mma`, `gemm_fp8_tma` or `gemm_nvfp4` over a weight packed per
/// [`WeightEncoding::quant_layout`]. Int8 and fp8 first quantize `x` per row into `ws`, as the
/// v1 `linear_int8_best` / `linear_fp8` did; the GEMM's own scratch is the engine's workspace.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn dispatch_cuda_quant_linear(
    cuda: &CudaEngineInner,
    kernel_id: &str,
    weight: &WeightRef,
    dtype: DType,
    [x, w_base, out]: [CuDevicePtr; 3],
    bias: Option<CuDevicePtr>,
    [m, n, k]: [usize; 3],
    ws: Option<(CuDevicePtr, u64)>,
    prequantized: Option<(CuDevicePtr, CuDevicePtr)>,
    fused_prologue: Option<(CuDevicePtr, &crate::kernels::abi::CozyInt8Prologue)>,
    sms: i32,
    stream: crate::cuda_ffi::StreamHandle,
) -> Result<(), Error> {
    let fail = |detail: String| Error::Config(format!("{kernel_id} '{}': {detail}", weight.key));
    let layout = weight
        .encoding
        .quant_layout(&[n, k])
        .ok_or_else(|| fail(format!("{} has no [{n}, {k}] layout", weight.encoding)))?;
    let part = |role: &str| {
        layout
            .offset(role)
            .map(|off| w_base + off)
            .ok_or_else(|| fail(format!("{} has no '{role}' part", weight.encoding)))
    };
    if dtype != DType::Bf16 {
        return Err(fail(format!("reads bf16 activations, got {dtype}")));
    }
    // BF16 in and out: the kernels' `x_half` / `out_half` flags select FP16.
    let half = false;
    let dim = |v: usize| i32::try_from(v).map_err(|_| fail(format!("{v} exceeds i32")));
    let (mi, ni, ki) = (dim(m)?, dim(n)?, dim(k)?);
    let ops = cuda.ops();
    if kernel_id == "gemm_nvfp4" {
        let (w, scale, scale_2) = (part("weight")?, part("scale")?, part("scale_2")?);
        return ops.nvfp4_gemm(
            x, half, w, scale, scale_2, bias, out, half, mi, ni, ki, stream,
        );
    }
    let (q, scales) = if let Some(cached) = prequantized {
        cached
    } else {
        let (scales_at, need) =
            act_quant_layout(m, k).ok_or_else(|| fail("activation size overflows".into()))?;
        match ws {
            Some((ptr, len)) if len >= need => (ptr, ptr + scales_at),
            _ => return Err(fail(format!("needs a {need} B workspace, got {ws:?}"))),
        }
    };
    let (w, w_scale) = (part("weight")?, part("scale")?);
    let gemm_ws = cuda.cublas_workspace();
    // Auto tile selection, as `DEFAULT_AUTO_GEMM_CONFIG`.
    let config = -1;
    match kernel_id {
        "gemm_int8_mma" => {
            if prequantized.is_none() {
                let (qx, pro) = match fused_prologue {
                    Some((orig_x, p)) => (orig_x, Some(p)),
                    None => (x, None),
                };
                ops.int8_rotate_quantize(qx, q, scales, mi, ki, pro, stream)?;
            }
            ops.int8_mma_sync_gemm_with_bias(
                q,
                w,
                scales,
                w_scale,
                bias,
                out,
                i64::from(ni),
                half,
                mi,
                ni,
                ki,
                sms,
                config,
                gemm_ws,
                stream,
            )
        }
        "gemm_fp8_tma" => {
            if prequantized.is_none() {
                let (qx, pro) = match fused_prologue {
                    Some((orig_x, p)) => (orig_x, Some(p)),
                    None => (x, None),
                };
                ops.fp8_quantize(qx, half, q, scales, mi, ki, pro, stream)?;
            }
            ops.fp8_gemm(
                q,
                w,
                scales,
                w_scale,
                bias,
                out,
                i64::from(ni),
                half,
                mi,
                ni,
                ki,
                sms,
                config,
                gemm_ws,
                stream,
            )
        }
        other => Err(Error::Unsupported(format!(
            "{other} is not a quantized linear kernel"
        ))),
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
                    cuda.ops().add_bias_bf16(
                        out_ptr,
                        bp,
                        rows as i64,
                        out_features as i32,
                        stream,
                    )?;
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
                    cuda.ops().add_bias_f16(
                        out_ptr,
                        bp,
                        rows as i64,
                        out_features as i32,
                        stream,
                    )?;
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
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            w,
                            weight_slot,
                        )?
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
                        let v =
                            read_elem_f32(&self.cpu_arena, in_off, row_base + c, in_desc.dtype)?;
                        sum_sq += v * v;
                    }
                    let inv_rms = 1.0_f32 / (sum_sq / (dim as f32) + eps_f32).sqrt();
                    for c in 0..dim {
                        let v =
                            read_elem_f32(&self.cpu_arena, in_off, row_base + c, in_desc.dtype)?;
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
                eps, weight, bias, ..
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
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            w,
                            weight_slot,
                        )?
                        .to_vec(),
                        weight_dtype(w)?,
                    )),
                    None => None,
                };
                let b_pair = match bias {
                    Some(b) => Some((
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            b,
                            weight_slot,
                        )?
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
                        mean +=
                            read_elem_f32(&self.cpu_arena, in_off, row_base + c, in_desc.dtype)?;
                    }
                    mean /= dim as f32;
                    let mut var = 0.0_f32;
                    for c in 0..dim {
                        let d =
                            read_elem_f32(&self.cpu_arena, in_off, row_base + c, in_desc.dtype)?
                                - mean;
                        var += d * d;
                    }
                    let inv_std = 1.0_f32 / (var / (dim as f32) + eps_f32).sqrt();
                    for c in 0..dim {
                        let d =
                            read_elem_f32(&self.cpu_arena, in_off, row_base + c, in_desc.dtype)?
                                - mean;
                        let mut v = d * inv_std;
                        if let Some((wb, wdt)) = &w_pair {
                            v *= read_elem_f32(wb, 0, c, *wdt)?;
                        }
                        if let Some((bb, bdt)) = &b_pair {
                            v += read_elem_f32(bb, 0, c, *bdt)?;
                        }
                        write_elem_f32(
                            &mut self.cpu_arena,
                            out_off,
                            row_base + c,
                            out_desc.dtype,
                            v,
                        )?;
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
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            w,
                            weight_slot,
                        )?
                        .to_vec(),
                        weight_dtype(w)?,
                    )),
                    None => None,
                };
                let b_pair = match bias {
                    Some(b) => Some((
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            b,
                            weight_slot,
                        )?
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
                                mean += read_elem_f32(
                                    &self.cpu_arena,
                                    in_off,
                                    base + s,
                                    in_desc.dtype,
                                )?;
                            }
                        }
                        mean /= group_elems as f32;
                        let mut var = 0.0_f32;
                        for c in c_start..(c_start + ch_per_group) {
                            let base = (n * channels + c) * spatial;
                            for s in 0..spatial {
                                let d = read_elem_f32(
                                    &self.cpu_arena,
                                    in_off,
                                    base + s,
                                    in_desc.dtype,
                                )? - mean;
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
                                let d = read_elem_f32(
                                    &self.cpu_arena,
                                    in_off,
                                    base + s,
                                    in_desc.dtype,
                                )? - mean;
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
                let w_bytes = resolve_cpu_weight_slice(
                    &self.cpu_pinned,
                    &self.cpu_staged,
                    weight,
                    weight_slot,
                )?
                .to_vec();
                let b_pair = match bias {
                    Some(b) => Some((
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            b,
                            weight_slot,
                        )?
                        .to_vec(),
                        weight_dtype(b)?,
                    )),
                    None => None,
                };
                if weight.encoding.is_ggml() {
                    let row_bytes = ggml_cpu_row_bytes(weight.encoding, *in_features)?;
                    let expected_bytes = row_bytes.checked_mul(*out_features).ok_or_else(|| {
                        ExecError::Backend {
                            context: node.name.clone(),
                            detail: "CPU GGML Linear weight byte length overflow".to_owned(),
                        }
                    })?;
                    if w_bytes.len() < expected_bytes {
                        return Err(ExecError::ByteLengthMismatch {
                            context: format!("CPU GGML Linear '{}'", weight.key),
                            expected: expected_bytes,
                            actual: w_bytes.len(),
                        });
                    }
                    let mut w_row = vec![0.0_f32; *in_features];
                    for n in 0..*out_features {
                        dequantize_ggml_row_f32(
                            weight.encoding,
                            &w_bytes[n * row_bytes..(n + 1) * row_bytes],
                            *in_features,
                            &mut w_row,
                        )?;
                        let b_val = match &b_pair {
                            Some((bb, bdt)) => read_elem_f32(bb, 0, n, *bdt)?,
                            None => 0.0_f32,
                        };
                        for m in 0..rows {
                            let x_row = m * *in_features;
                            let mut acc = b_val;
                            for k in 0..*in_features {
                                let xv = read_elem_f32(
                                    &self.cpu_arena,
                                    in_off,
                                    x_row + k,
                                    in_desc.dtype,
                                )?;
                                acc += xv * w_row[k];
                            }
                            write_elem_f32(
                                &mut self.cpu_arena,
                                out_off,
                                m * *out_features + n,
                                out_desc.dtype,
                                acc,
                            )?;
                        }
                    }
                    return Ok(());
                }
                let w_dt = weight_dtype(weight)?;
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
                            let xv =
                                read_elem_f32(&self.cpu_arena, in_off, x_row + k, in_desc.dtype)?;
                            let wv = read_elem_f32(&w_bytes, 0, w_row + k, w_dt)?;
                            acc += xv * wv;
                        }
                        write_elem_f32(
                            &mut self.cpu_arena,
                            out_off,
                            y_row + n,
                            out_desc.dtype,
                            acc,
                        )?;
                    }
                }
                Ok(())
            }
            OpKind::Modulate {
                eps,
                norm_kind,
                zero_centered,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let has_shift = input_descs.len() == 3;
                let scale_idx = if has_shift { 2 } else { 1 };
                let scale_desc = input_descs[scale_idx];
                let out_desc = output_descs[0];
                let dim = *in_desc.shape.last().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "Modulate input rank 0".to_owned(),
                })?;
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / dim.max(1);
                let scale_rows = scale_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })? / dim.max(1);
                let rows_per_mod = if scale_rows <= 1 {
                    rows.max(1)
                } else {
                    (rows / scale_rows).max(1)
                };
                let nw_pair = match weight {
                    Some(w) => Some((
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            w,
                            weight_slot,
                        )?
                        .to_vec(),
                        weight_dtype(w)?,
                    )),
                    None => None,
                };
                let nb_pair = match bias {
                    Some(b) => Some((
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            b,
                            weight_slot,
                        )?
                        .to_vec(),
                        weight_dtype(b)?,
                    )),
                    None => None,
                };
                let in_off = input_slices[0].1.offset as usize;
                let shift_arg =
                    has_shift.then(|| (input_slices[1].1.offset as usize, input_descs[1].dtype));
                let scale_off = input_slices[scale_idx].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let mut mod_row = vec![0.0_f32; dim];
                for m in 0..rows {
                    let mod_r = (m / rows_per_mod).min(scale_rows.saturating_sub(1));
                    cpu_adaln_modulate_row(
                        &self.cpu_arena,
                        in_off,
                        in_desc.dtype,
                        shift_arg,
                        scale_off,
                        scale_desc.dtype,
                        m * dim,
                        mod_r * dim,
                        dim,
                        *norm_kind,
                        *zero_centered,
                        eps.to_f32(),
                        nw_pair.as_ref().map(|(b, dt)| (b.as_slice(), *dt)),
                        nb_pair.as_ref().map(|(b, dt)| (b.as_slice(), *dt)),
                        &mut mod_row,
                    )?;
                    for (k, &v) in mod_row.iter().enumerate() {
                        write_elem_f32(
                            &mut self.cpu_arena,
                            out_off,
                            m * dim + k,
                            out_desc.dtype,
                            v,
                        )?;
                    }
                }
                Ok(())
            }
            OpKind::ModulateLinear {
                in_features,
                out_features,
                eps,
                norm_kind,
                zero_centered,
                norm_weight,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let has_shift = input_descs.len() == 3;
                let scale_idx = if has_shift { 2 } else { 1 };
                let scale_desc = input_descs[scale_idx];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let shift_arg =
                    has_shift.then(|| (input_slices[1].1.offset as usize, input_descs[1].dtype));
                let scale_off = input_slices[scale_idx].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / *in_features;
                let scale_rows = scale_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })? / (*in_features).max(1);
                let rows_per_mod = if scale_rows <= 1 {
                    rows.max(1)
                } else {
                    (rows / scale_rows).max(1)
                };
                let nw_pair = match norm_weight {
                    Some(w) => Some((
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            w,
                            weight_slot,
                        )?
                        .to_vec(),
                        weight_dtype(w)?,
                    )),
                    None => None,
                };
                let w_bytes = resolve_cpu_weight_slice(
                    &self.cpu_pinned,
                    &self.cpu_staged,
                    weight,
                    weight_slot,
                )?
                .to_vec();
                let w_dt = weight_dtype(weight)?;
                let b_pair = match bias {
                    Some(b) => Some((
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            b,
                            weight_slot,
                        )?
                        .to_vec(),
                        weight_dtype(b)?,
                    )),
                    None => None,
                };
                let mut mod_row = vec![0.0_f32; *in_features];
                for m in 0..rows {
                    let mod_r = (m / rows_per_mod).min(scale_rows.saturating_sub(1));
                    cpu_adaln_modulate_row(
                        &self.cpu_arena,
                        in_off,
                        in_desc.dtype,
                        shift_arg,
                        scale_off,
                        scale_desc.dtype,
                        m * *in_features,
                        mod_r * *in_features,
                        *in_features,
                        *norm_kind,
                        *zero_centered,
                        eps.to_f32(),
                        nw_pair.as_ref().map(|(b, dt)| (b.as_slice(), *dt)),
                        None,
                        &mut mod_row,
                    )?;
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
                        write_elem_f32(
                            &mut self.cpu_arena,
                            out_off,
                            y_row + n,
                            out_desc.dtype,
                            acc,
                        )?;
                    }
                }
                Ok(())
            }
            OpKind::GateResidual { mode } => {
                let x_desc = input_descs[0];
                let y_desc = input_descs[1];
                let g_desc = input_descs[2];
                let out_desc = output_descs[0];
                let dim = *x_desc.shape.last().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "GateResidual input rank 0".to_owned(),
                })?;
                let x_numel = x_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let g_numel = g_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = x_numel / dim.max(1);
                let is_scalar = g_numel == 1 && dim > 1;
                let gate_rows = if is_scalar { 1 } else { g_numel / dim.max(1) };
                let rows_per_gate = if gate_rows <= 1 {
                    rows.max(1)
                } else {
                    (rows / gate_rows).max(1)
                };
                let x_off = input_slices[0].1.offset as usize;
                let y_off = input_slices[1].1.offset as usize;
                let g_off = input_slices[2].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                for r in 0..rows {
                    let gr = (r / rows_per_gate).min(gate_rows.saturating_sub(1));
                    let row_base = r * dim;
                    let gate_base = gr * dim;
                    for c in 0..dim {
                        let xv = read_elem_f32(&self.cpu_arena, x_off, row_base + c, x_desc.dtype)?;
                        let yv = read_elem_f32(&self.cpu_arena, y_off, row_base + c, y_desc.dtype)?;
                        let g_idx = if is_scalar { 0 } else { gate_base + c };
                        let gv = read_elem_f32(&self.cpu_arena, g_off, g_idx, g_desc.dtype)?;
                        let eff_g = match mode {
                            GateMode::Linear => gv,
                            GateMode::Tanh => gv.tanh(),
                            GateMode::Sigmoid => exec_sigmoid_f64(f64::from(gv)) as f32,
                        };
                        write_elem_f32(
                            &mut self.cpu_arena,
                            out_off,
                            row_base + c,
                            out_desc.dtype,
                            xv + eff_g * yv,
                        )?;
                    }
                }
                Ok(())
            }
            OpKind::Attention(params) => {
                if node.sequence_parallel && self.prepared_ulysses_rank.is_distributed() {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "Ulysses sequence-parallel attention with world_size={} requires a CUDA NCCL Engine",
                            self.prepared_ulysses_rank.world_size
                        ),
                    });
                }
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
                let valid_sq = node
                    .ulysses_meta
                    .as_ref()
                    .map_or(seq_q, |m| m.global_seq_q.min(seq_q));
                let mut valid_sk = node
                    .ulysses_meta
                    .as_ref()
                    .map_or(seq_k, |m| m.global_seq_kv.min(seq_k));
                if input_slices.len() >= 4 {
                    let klen_off = input_slices[3].1.offset as usize;
                    let raw: [u8; 8] = self
                        .cpu_arena
                        .get(klen_off..klen_off + 8)
                        .and_then(|s| s.try_into().ok())
                        .ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "attention key_len out of arena bounds".to_owned(),
                        })?;
                    let klen = i64::from_le_bytes(raw);
                    if klen < 0 {
                        return Err(ExecError::Backend {
                            context: node.name.clone(),
                            detail: format!("attention negative key_len {klen}"),
                        });
                    }
                    valid_sk = (klen as usize).min(valid_sk);
                }
                if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "Attention heads={heads} not divisible by kv_heads={kv_heads}"
                        ),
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
                let causal_offset = valid_sk as isize - valid_sq as isize;

                for b in 0..batch {
                    for h in 0..heads {
                        let kvh = h / heads_per_kv;
                        for qi in 0..seq_q {
                            let q_base = ((b * seq_q + qi) * heads + h) * head_dim;
                            if qi >= valid_sq {
                                for d in 0..head_dim {
                                    write_elem_f32(
                                        &mut self.cpu_arena,
                                        out_off,
                                        q_base + d,
                                        out_desc.dtype,
                                        0.0,
                                    )?;
                                }
                                continue;
                            }
                            let mut max_score = f32::NEG_INFINITY;
                            for (ki, score_slot) in scores.iter_mut().enumerate() {
                                let masked = ki >= valid_sk
                                    || match params.mask {
                                        AttentionMask::Causal => {
                                            (ki as isize) > (qi as isize) + causal_offset
                                        }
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
                            let inv_sum = if sum_exp > 0.0 {
                                1.0_f32 / sum_exp
                            } else {
                                0.0
                            };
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
            OpKind::MaskedAttention { params, extra } => {
                if node.sequence_parallel && self.prepared_ulysses_rank.is_distributed() {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "Ulysses sequence-parallel masked attention with world_size={} requires a CUDA NCCL Engine",
                            self.prepared_ulysses_rank.world_size
                        ),
                    });
                }
                let q_desc = input_descs[0];
                let k_desc = input_descs[1];
                let v_desc = input_descs[2];
                let out_desc = output_descs[0];
                if q_desc.shape.len() != 4 || k_desc.shape.len() != 4 || v_desc.shape.len() != 4 {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "MaskedAttention expects 4D BSHD [B, S, H, D], got q={:?}, k={:?}, v={:?}",
                            q_desc.shape, k_desc.shape, v_desc.shape
                        ),
                    });
                }
                let batch = q_desc.shape[0];
                let seq_q = q_desc.shape[1];
                let seq_k = k_desc.shape[1];
                let heads = params.heads;
                let kv_heads = params.kv_heads;
                let head_dim = params.head_dim;
                let valid_sq = node
                    .ulysses_meta
                    .as_ref()
                    .map_or(seq_q, |m| m.global_seq_q.min(seq_q));
                let valid_sk = node
                    .ulysses_meta
                    .as_ref()
                    .map_or(seq_k, |m| m.global_seq_kv.min(seq_k));
                if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "MaskedAttention heads={heads} not divisible by kv_heads={kv_heads}"
                        ),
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

                let key_lens = if let Some(kl_idx) = extra.key_len_input {
                    let s = &input_slices[kl_idx].1;
                    let off = s.offset as usize;
                    let len = s.len as usize;
                    let slice =
                        self.cpu_arena
                            .get(off..off + len)
                            .ok_or_else(|| ExecError::Backend {
                                context: node.name.clone(),
                                detail: "key_len slice out of arena bounds".to_owned(),
                            })?;
                    Some(read_key_lens_from_bytes(
                        slice,
                        input_descs[kl_idx],
                        batch,
                        &node.name,
                    )?)
                } else {
                    None
                };
                let bias_buf = if let Some((b_idx, b_kind)) = extra.bias_input {
                    let s = &input_slices[b_idx].1;
                    let off = s.offset as usize;
                    let len = s.len as usize;
                    let bytes = self
                        .cpu_arena
                        .get(off..off + len)
                        .ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "bias slice out of arena bounds".to_owned(),
                        })?
                        .to_vec();
                    Some((bytes, input_descs[b_idx], b_kind))
                } else {
                    None
                };
                let q_seg_map = build_segment_token_map(&extra.q_segments, valid_sq);
                let k_seg_map = build_segment_token_map(&extra.k_segments, valid_sk);
                let has_segments = !extra.q_segments.is_empty() || !extra.k_segments.is_empty();

                let mut scores = vec![0.0_f32; seq_k];
                let mut out_vec = vec![0.0_f32; head_dim];

                for b in 0..batch {
                    let k_limit = key_lens.as_ref().map_or(valid_sk, |kl| kl[b].min(valid_sk));
                    for h in 0..heads {
                        let kvh = h / heads_per_kv;
                        for qi in 0..seq_q {
                            let q_base = ((b * seq_q + qi) * heads + h) * head_dim;
                            if qi >= valid_sq {
                                for d in 0..head_dim {
                                    write_elem_f32(
                                        &mut self.cpu_arena,
                                        out_off,
                                        q_base + d,
                                        out_desc.dtype,
                                        0.0,
                                    )?;
                                }
                                continue;
                            }
                            let q_seg = q_seg_map[qi];
                            let mut max_score = f32::NEG_INFINITY;
                            for (ki, score_slot) in scores.iter_mut().enumerate() {
                                if ki >= valid_sk {
                                    *score_slot = f32::NEG_INFINITY;
                                    continue;
                                }
                                let k_seg = k_seg_map[ki];
                                if !attn_position_allowed(
                                    params.mask,
                                    qi,
                                    ki,
                                    valid_sq,
                                    valid_sk,
                                    k_limit,
                                    q_seg,
                                    k_seg,
                                    has_segments,
                                ) {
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
                                let bias_val = if let Some((b_bytes, b_desc, b_kind)) =
                                    bias_buf.as_ref()
                                {
                                    eval_attn_bias_at(
                                        b_bytes, b_desc, *b_kind, b, h, qi, ki, q_seg.0, k_seg.0,
                                    )?
                                } else {
                                    0.0_f32
                                };
                                let s = dot * scale + bias_val;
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
                            let inv_sum = if sum_exp > 0.0 {
                                1.0_f32 / sum_exp
                            } else {
                                0.0
                            };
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
                                        read_elem_f32(
                                            &self.cpu_arena,
                                            cos_off,
                                            s * half + i,
                                            cos_dt,
                                        )?,
                                        read_elem_f32(
                                            &self.cpu_arena,
                                            sin_off,
                                            s * half + i,
                                            sin_dt,
                                        )?,
                                    )
                                } else {
                                    let freq =
                                        1.0 / theta_f64.powf((2 * i) as f64 / (*head_dim as f64));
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
                let w_bytes = resolve_cpu_weight_slice(
                    &self.cpu_pinned,
                    &self.cpu_staged,
                    weight,
                    weight_slot,
                )?
                .to_vec();
                let w_dt = weight_dtype(weight)?;
                let b_pair = match bias {
                    Some(b) => Some((
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            b,
                            weight_slot,
                        )?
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
                                            let w_idx =
                                                ((oc * in_per_g + ic_rel) * kh + ky) * kw + kx;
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
                let w_bytes = resolve_cpu_weight_slice(
                    &self.cpu_pinned,
                    &self.cpu_staged,
                    weight,
                    weight_slot,
                )?
                .to_vec();
                let w_dt = weight_dtype(weight)?;
                let b_pair = match bias {
                    Some(b) => Some((
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            b,
                            weight_slot,
                        )?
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
                                                    let in_idx =
                                                        ((((n * *in_channels + ic) * t_in + it)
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
                                    let out_idx =
                                        ((((n * *out_channels + oc) * t_out + ot) * h_out + oh)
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
                        ElementwiseOp::Relu => a.max(0.0_f32),
                        ElementwiseOp::LeakyRelu(s) => {
                            if a >= 0.0_f32 {
                                a
                            } else {
                                a * s.to_f32()
                            }
                        }
                        ElementwiseOp::Sigmoid => exec_sigmoid_f64(f64::from(a)) as f32,
                        ElementwiseOp::TwoSigmoid => (2.0 * exec_sigmoid_f64(f64::from(a))) as f32,
                        ElementwiseOp::GeluErf => gelu_erf(a),
                        ElementwiseOp::Clamp { min, max } => {
                            let lo = min.to_f32();
                            let hi = max.to_f32();
                            if a < lo {
                                lo
                            } else if a > hi {
                                hi
                            } else {
                                a
                            }
                        }
                        ElementwiseOp::ScaleBy => {
                            let s = read_elem_f32(
                                &self.cpu_arena,
                                input_slices[1].1.offset as usize,
                                0,
                                input_descs[1].dtype,
                            )?;
                            a * s
                        }
                        ElementwiseOp::Softplus => stable_softplus_f32(a),
                    };
                    write_elem_f32(&mut self.cpu_arena, out_off, i, out_desc.dtype, v)?;
                }
                Ok(())
            }
            OpKind::QuickGelu => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let numel = out_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                for i in 0..numel {
                    let a = read_elem_f32(&self.cpu_arena, in_off, i, in_desc.dtype)?;
                    let gate = if in_desc.dtype == DType::Bf16 {
                        bf16_bits_to_f32(f32_to_bf16_bits(a * 1.702_f32))
                    } else {
                        a * 1.702_f32
                    };
                    let sig = 1.0_f32 / (1.0_f32 + (-gate).exp());
                    write_elem_f32(&mut self.cpu_arena, out_off, i, out_desc.dtype, a * sig)?;
                }
                Ok(())
            }
            OpKind::ScaleBy => {
                let x_desc = input_descs[0];
                let s_desc = input_descs[1];
                let out_desc = output_descs[0];
                let x_off = input_slices[0].1.offset as usize;
                let s_off = input_slices[1].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let s = read_elem_f32(&self.cpu_arena, s_off, 0, s_desc.dtype)?;
                let numel = out_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                for i in 0..numel {
                    let a = read_elem_f32(&self.cpu_arena, x_off, i, x_desc.dtype)?;
                    write_elem_f32(&mut self.cpu_arena, out_off, i, out_desc.dtype, a * s)?;
                }
                Ok(())
            }
            OpKind::Expand { target_shape } => {
                let in_desc = input_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let eb = in_desc.dtype.byte_size();
                let out_rank = target_shape.len();
                let in_rank = in_desc.shape.len();
                let pad = out_rank.saturating_sub(in_rank);
                let mut in_strides = vec![1usize; in_rank];
                for d in (0..in_rank.saturating_sub(1)).rev() {
                    in_strides[d] = in_strides[d + 1] * in_desc.shape[d + 1];
                }
                let out_numel: usize = target_shape.iter().product();
                for lin in 0..out_numel {
                    let mut rem = lin;
                    let mut src_idx = 0usize;
                    for d in (0..out_rank).rev() {
                        let dim = target_shape[d];
                        let coord = rem % dim;
                        rem /= dim;
                        if d >= pad {
                            let id = d - pad;
                            let sc = if in_desc.shape[id] == 1 { 0 } else { coord };
                            src_idx += sc * in_strides[id];
                        }
                    }
                    let s_byte = in_off + src_idx * eb;
                    let d_byte = out_off + lin * eb;
                    self.cpu_arena.copy_within(s_byte..s_byte + eb, d_byte);
                }
                Ok(())
            }
            OpKind::ShardSequence { axis, global_len } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let eb = in_desc.dtype.byte_size();
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let out_bytes = output_slices[0].1.len as usize;
                self.cpu_arena[out_off..out_off + out_bytes].fill(0);
                let outer: usize = in_desc.shape[..*axis].iter().product();
                let inner: usize = in_desc.shape[*axis + 1..].iter().product();
                let in_axis = in_desc.shape[*axis];
                let out_axis = out_desc.shape[*axis];
                let start = if self.prepared_ulysses_rank.is_distributed() {
                    self.prepared_ulysses_rank.rank * out_axis
                } else {
                    0
                };
                let copy_len = (*global_len)
                    .min(in_axis)
                    .saturating_sub(start)
                    .min(out_axis);
                let row_bytes = copy_len * inner * eb;
                for o in 0..outer {
                    let s = in_off + (o * in_axis + start) * inner * eb;
                    let d = out_off + o * out_axis * inner * eb;
                    self.cpu_arena.copy_within(s..s + row_bytes, d);
                }
                Ok(())
            }
            OpKind::GatherSequence { axis, global_len } => {
                if self.prepared_ulysses_rank.is_distributed() {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "GatherSequence with world_size={} requires a CUDA NCCL Engine",
                            self.prepared_ulysses_rank.world_size
                        ),
                    });
                }
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let eb = in_desc.dtype.byte_size();
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let outer: usize = in_desc.shape[..*axis].iter().product();
                let inner: usize = in_desc.shape[*axis + 1..].iter().product();
                let in_axis = in_desc.shape[*axis];
                let out_axis = out_desc.shape[*axis];
                let copy_len = (*global_len).min(in_axis).min(out_axis);
                let row_bytes = copy_len * inner * eb;
                for o in 0..outer {
                    let s = in_off + o * in_axis * inner * eb;
                    let d = out_off + o * out_axis * inner * eb;
                    self.cpu_arena.copy_within(s..s + row_bytes, d);
                }
                Ok(())
            }
            OpKind::Moe {
                experts,
                top_k,
                in_features,
                hidden,
                act,
                router,
                router_weight,
                router_bias,
                expert_weights,
                shared_weights,
                ..
            } => {
                let router_score = &router.score;
                let renormalize = &router.renorm;
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let tokens = numel / (*in_features).max(1);
                let rw_bytes = resolve_cpu_weight_slice(
                    &self.cpu_pinned,
                    &self.cpu_staged,
                    router_weight,
                    weight_slot,
                )?
                .to_vec();
                let rw_dt = weight_dtype(router_weight)?;
                let rb_pair = match router_bias {
                    Some(b) => Some((
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            b,
                            weight_slot,
                        )?
                        .to_vec(),
                        weight_dtype(b)?,
                    )),
                    None => None,
                };
                let run_ffn = |ew: &MoeExpertWeights,
                               x_tok: &[f32]|
                 -> Result<Vec<f32>, ExecError> {
                    let up_b = resolve_cpu_weight_slice(
                        &self.cpu_pinned,
                        &self.cpu_staged,
                        &ew.up_proj,
                        weight_slot,
                    )?;
                    let up_dt = weight_dtype(&ew.up_proj)?;
                    let dn_b = resolve_cpu_weight_slice(
                        &self.cpu_pinned,
                        &self.cpu_staged,
                        &ew.down_proj,
                        weight_slot,
                    )?;
                    let dn_dt = weight_dtype(&ew.down_proj)?;
                    let gate_pair = match &ew.gate_proj {
                        Some(gw) => Some((
                            resolve_cpu_weight_slice(
                                &self.cpu_pinned,
                                &self.cpu_staged,
                                gw,
                                weight_slot,
                            )?,
                            weight_dtype(gw)?,
                        )),
                        None => None,
                    };
                    let mut mid = vec![0.0_f32; *hidden];
                    for h in 0..*hidden {
                        let w_row = h * *in_features;
                        let mut up_v = 0.0_f32;
                        for (k, &xv) in x_tok.iter().enumerate() {
                            up_v += xv * read_elem_f32(up_b, 0, w_row + k, up_dt)?;
                        }
                        mid[h] = match act {
                            FfnAct::SwiGlu => {
                                let (gb, gdt) = gate_pair.ok_or_else(|| ExecError::Backend {
                                    context: node.name.clone(),
                                    detail: "SwiGlu expert missing gate_proj".to_owned(),
                                })?;
                                let mut gv = 0.0_f32;
                                for (k, &xv) in x_tok.iter().enumerate() {
                                    gv += xv * read_elem_f32(gb, 0, w_row + k, gdt)?;
                                }
                                (gv / (1.0_f32 + (-gv).exp())) * up_v
                            }
                            FfnAct::GeGlu => {
                                let (gb, gdt) = gate_pair.ok_or_else(|| ExecError::Backend {
                                    context: node.name.clone(),
                                    detail: "GeGlu expert missing gate_proj".to_owned(),
                                })?;
                                let mut gv = 0.0_f32;
                                for (k, &xv) in x_tok.iter().enumerate() {
                                    gv += xv * read_elem_f32(gb, 0, w_row + k, gdt)?;
                                }
                                gelu_erf(gv) * up_v
                            }
                            FfnAct::Silu => up_v / (1.0_f32 + (-up_v).exp()),
                            FfnAct::Gelu => {
                                let k = (2.0_f32 / std::f32::consts::PI).sqrt();
                                0.5_f32
                                    * up_v
                                    * (1.0_f32
                                        + (k * (up_v + 0.044715_f32 * up_v * up_v * up_v)).tanh())
                            }
                            FfnAct::GeluErf => gelu_erf(up_v),
                            FfnAct::Relu2 => {
                                let r = up_v.max(0.0_f32);
                                r * r
                            }
                        };
                    }
                    let mut out_tok = vec![0.0_f32; *in_features];
                    for (o, dst) in out_tok.iter_mut().enumerate() {
                        let w_row = o * *hidden;
                        let mut acc = 0.0_f32;
                        for (h, &mv) in mid.iter().enumerate() {
                            acc += mv * read_elem_f32(dn_b, 0, w_row + h, dn_dt)?;
                        }
                        *dst = acc;
                    }
                    Ok(out_tok)
                };

                let mut x_tok = vec![0.0_f32; *in_features];
                let mut logits = vec![0.0_f32; *experts];
                let mut scores = vec![0.0_f32; *experts];
                let mut out_all = vec![0.0_f32; tokens * *in_features];
                for t in 0..tokens {
                    let base = t * *in_features;
                    for (k, dst) in x_tok.iter_mut().enumerate() {
                        *dst = read_elem_f32(&self.cpu_arena, in_off, base + k, in_desc.dtype)?;
                    }
                    for e in 0..*experts {
                        let mut acc = match &rb_pair {
                            Some((bb, bdt)) => read_elem_f32(bb, 0, e, *bdt)?,
                            None => 0.0_f32,
                        };
                        let w_row = e * *in_features;
                        for (k, &xv) in x_tok.iter().enumerate() {
                            acc += xv * read_elem_f32(&rw_bytes, 0, w_row + k, rw_dt)?;
                        }
                        logits[e] = acc;
                    }
                    match router_score {
                        RouterScore::Softmax => {
                            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let mut sum = 0.0_f32;
                            for (e, &l) in logits.iter().enumerate() {
                                let v = (l - max_l).exp();
                                scores[e] = v;
                                sum += v;
                            }
                            let inv = if sum > 0.0 { 1.0_f32 / sum } else { 0.0 };
                            for s in &mut scores {
                                *s *= inv;
                            }
                        }
                        RouterScore::Sigmoid => {
                            for (e, &l) in logits.iter().enumerate() {
                                scores[e] = exec_sigmoid_f64(f64::from(l)) as f32;
                            }
                        }
                    }
                    let mut order: Vec<usize> = (0..*experts).collect();
                    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
                    let mut chosen: Vec<(usize, f32)> = order
                        .into_iter()
                        .take(*top_k)
                        .map(|e| (e, scores[e]))
                        .collect();
                    if *renormalize {
                        let sum: f32 = chosen.iter().map(|&(_, w)| w).sum();
                        if sum > 0.0 {
                            for (_, w) in &mut chosen {
                                *w /= sum;
                            }
                        }
                    }
                    let acc_slice = &mut out_all[base..base + *in_features];
                    for &(e, w) in &chosen {
                        let e_out = run_ffn(&expert_weights[e], &x_tok)?;
                        for (dst, &v) in acc_slice.iter_mut().zip(e_out.iter()) {
                            *dst += w * v;
                        }
                    }
                    for sw in shared_weights {
                        let s_out = run_ffn(sw, &x_tok)?;
                        for (dst, &v) in acc_slice.iter_mut().zip(s_out.iter()) {
                            *dst += v;
                        }
                    }
                }
                for (i, &val) in out_all.iter().enumerate() {
                    write_elem_f32(&mut self.cpu_arena, out_off, i, out_desc.dtype, val)?;
                }
                Ok(())
            }
            OpKind::TimestepEmbedding {
                dim,
                scale,
                cos_first,
                shift,
                max_period,
                round_input,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_slice = &input_slices[0].1;
                let out_slice = &output_slices[0].1;
                let in_off = in_slice.offset as usize;
                let in_len = in_slice.len as usize;
                let out_off = out_slice.offset as usize;
                let in_bytes = self.cpu_arena.get(in_off..in_off + in_len).ok_or_else(|| {
                    ExecError::Backend {
                        context: node.name.clone(),
                        detail: "TimestepEmbedding input out of arena bounds".to_owned(),
                    }
                })?;
                let out_bytes = compute_timestep_embedding_bytes(
                    in_bytes,
                    in_desc,
                    out_desc,
                    *dim,
                    scale.to_f32(),
                    *cos_first,
                    shift.to_f32(),
                    max_period.to_f32(),
                    *round_input,
                    &node.name,
                )?;
                let dst = self
                    .cpu_arena
                    .get_mut(out_off..out_off + out_bytes.len())
                    .ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: "TimestepEmbedding output out of arena bounds".to_owned(),
                    })?;
                dst.copy_from_slice(&out_bytes);
                Ok(())
            }
            OpKind::Tap { name } => {
                let in_slice = &input_slices[0].1;
                let out_slice = &output_slices[0].1;
                let len = in_slice.len as usize;
                let src_start = in_slice.offset as usize;
                let dst_start = out_slice.offset as usize;
                self.cpu_arena
                    .copy_within(src_start..src_start + len, dst_start);
                if let Some(sink) = self.tap_sink.as_ref() {
                    let slice =
                        self.cpu_arena
                            .get(src_start..src_start + len)
                            .ok_or_else(|| ExecError::Backend {
                                context: node.name.clone(),
                                detail: "Tap source out of arena bounds".to_owned(),
                            })?;
                    sink(name, input_descs[0], slice);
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
            OpKind::SliceAt { axis, len } => {
                let in_desc = input_descs[0];
                let idx_off = input_slices[1].1.offset as usize;
                let raw: [u8; 8] = self
                    .cpu_arena
                    .get(idx_off..idx_off + 8)
                    .and_then(|s| s.try_into().ok())
                    .ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: "slice_at bound index out of arena bounds".to_owned(),
                    })?;
                let start_i64 = i64::from_le_bytes(raw);
                let in_axis = in_desc.shape[*axis];
                let start = usize::try_from(start_i64).map_err(|_| ExecError::Backend {
                    context: node.name.clone(),
                    detail: format!("slice_at negative start {start_i64}"),
                })?;
                let end = start.checked_add(*len).ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: format!("slice_at start {start} + len {len} overflow"),
                })?;
                if end > in_axis {
                    return Err(ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!(
                            "slice_at [{start}..{end}) out of bounds for axis {axis} len {in_axis}"
                        ),
                    });
                }
                let elem_bytes = in_desc.dtype.byte_size();
                let outer: usize = in_desc.shape[..*axis].iter().product();
                let inner: usize = in_desc.shape[*axis + 1..].iter().product();
                let src_base = input_slices[0].1.offset as usize;
                let dst_base = output_slices[0].1.offset as usize;
                let copy_bytes = (*len) * inner * elem_bytes;
                for o in 0..outer {
                    let src_off = src_base + ((o * in_axis + start) * inner) * elem_bytes;
                    let dst_off = dst_base + (o * (*len) * inner) * elem_bytes;
                    self.cpu_arena
                        .copy_within(src_off..src_off + copy_bytes, dst_off);
                }
                Ok(())
            }
            OpKind::WriteSlice { axes, const_starts } => {
                let base_desc = input_descs[0];
                let upd_desc = input_descs[1];
                let base_off = input_slices[0].1.offset as usize;
                let base_len = input_slices[0].1.len as usize;
                let upd_off = input_slices[1].1.offset as usize;
                let dst_off_root = output_slices[0].1.offset as usize;
                self.cpu_arena
                    .copy_within(base_off..base_off + base_len, dst_off_root);
                let mut axis_starts = vec![0usize; base_desc.shape.len()];
                let mut bound_cursor = 2usize;
                for (&ax, &st) in axes.iter().zip(const_starts.iter()) {
                    let s = match st {
                        Some(v) => v,
                        None => {
                            let idx_off = input_slices[bound_cursor].1.offset as usize;
                            bound_cursor += 1;
                            let raw: [u8; 8] = self
                                .cpu_arena
                                .get(idx_off..idx_off + 8)
                                .and_then(|s| s.try_into().ok())
                                .ok_or_else(|| ExecError::Backend {
                                    context: node.name.clone(),
                                    detail: "write_slice bound index out of arena bounds"
                                        .to_owned(),
                                })?;
                            let v = i64::from_le_bytes(raw);
                            usize::try_from(v).map_err(|_| ExecError::Backend {
                                context: node.name.clone(),
                                detail: format!("write_slice negative start {v} on axis {ax}"),
                            })?
                        }
                    };
                    axis_starts[ax] = s;
                }
                let runs = crate::exec::tensor_store::compute_write_slice_runs(
                    &base_desc.shape,
                    &upd_desc.shape,
                    &axis_starts,
                    base_desc.dtype.byte_size(),
                    &node.name,
                )?;
                for (dst_off, src_off, len) in runs {
                    self.cpu_arena.copy_within(
                        upd_off + src_off..upd_off + src_off + len,
                        dst_off_root + dst_off,
                    );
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
            OpKind::WeightConst { weight } => {
                let out_desc = output_descs[0];
                let out_off = output_slices[0].1.offset as usize;
                let w_bytes = resolve_cpu_weight_slice(
                    &self.cpu_pinned,
                    &self.cpu_staged,
                    weight,
                    weight_slot,
                )?
                .to_vec();
                let w_dt = weight_dtype(weight)?;
                if w_dt == out_desc.dtype && w_bytes.len() == output_slices[0].1.len as usize {
                    self.cpu_arena[out_off..out_off + w_bytes.len()].copy_from_slice(&w_bytes);
                } else {
                    let numel = out_desc.numel().map_err(|e| ExecError::Backend {
                        context: node.name.clone(),
                        detail: e.to_string(),
                    })?;
                    for i in 0..numel {
                        let v = read_elem_f32(&w_bytes, 0, i, w_dt)?;
                        write_elem_f32(&mut self.cpu_arena, out_off, i, out_desc.dtype, v)?;
                    }
                }
                Ok(())
            }
            OpKind::Permute { dims } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let elem_bytes = in_desc.dtype.byte_size();
                let rank = in_desc.shape.len();
                let numel = out_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let mut in_strides = vec![1usize; rank];
                for d in (0..rank.saturating_sub(1)).rev() {
                    in_strides[d] = in_strides[d + 1] * in_desc.shape[d + 1];
                }
                let perm_strides: Vec<usize> = dims.iter().map(|&ax| in_strides[ax]).collect();
                let src_base = input_slices[0].1.offset as usize;
                let dst_base = output_slices[0].1.offset as usize;
                for out_idx in 0..numel {
                    let mut rem = out_idx;
                    let mut src_idx = 0usize;
                    for d in (0..rank).rev() {
                        let dim = out_desc.shape[d];
                        let coord = rem % dim;
                        rem /= dim;
                        src_idx += coord * perm_strides[d];
                    }
                    let s_off = src_base + src_idx * elem_bytes;
                    let d_off = dst_base + out_idx * elem_bytes;
                    self.cpu_arena.copy_within(s_off..s_off + elem_bytes, d_off);
                }
                Ok(())
            }
            OpKind::PixelShuffle { factor } => {
                let in_desc = input_descs[0];
                let elem_bytes = in_desc.dtype.byte_size();
                let [b, c_in, h, w] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let src_base = input_slices[0].1.offset as usize;
                let dst_base = output_slices[0].1.offset as usize;
                let r = *factor;
                if r <= 1 {
                    let len = input_slices[0].1.len as usize;
                    self.cpu_arena
                        .copy_within(src_base..src_base + len, dst_base);
                    return Ok(());
                }
                let r2 = r * r;
                let c_out = c_in / r2;
                let oh = h * r;
                let ow = w * r;
                for bi in 0..b {
                    for co in 0..c_out {
                        for iy in 0..h {
                            for ry in 0..r {
                                let oy = iy * r + ry;
                                for ix in 0..w {
                                    for rx in 0..r {
                                        let ci = co * r2 + ry * r + rx;
                                        let ox = ix * r + rx;
                                        let s_idx = ((bi * c_in + ci) * h + iy) * w + ix;
                                        let d_idx = ((bi * c_out + co) * oh + oy) * ow + ox;
                                        let s_off = src_base + s_idx * elem_bytes;
                                        let d_off = dst_base + d_idx * elem_bytes;
                                        self.cpu_arena
                                            .copy_within(s_off..s_off + elem_bytes, d_off);
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            OpKind::Pad { pads } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let eb = in_desc.dtype.byte_size();
                let src_base = input_slices[0].1.offset as usize;
                let dst_base = output_slices[0].1.offset as usize;
                let dst_len = output_slices[0].1.len as usize;
                self.cpu_arena[dst_base..dst_base + dst_len].fill(0);
                let in_numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                if in_numel == 0 {
                    return Ok(());
                }
                let rank = in_desc.shape.len();
                let mut in_strides = vec![1usize; rank];
                let mut out_strides = vec![1usize; rank];
                for d in (0..rank.saturating_sub(1)).rev() {
                    in_strides[d] = in_strides[d + 1] * in_desc.shape[d + 1];
                    out_strides[d] = out_strides[d + 1] * out_desc.shape[d + 1];
                }
                let inner_elems = in_desc.shape[rank - 1];
                let row_bytes = inner_elems * eb;
                let outer_count = in_numel / inner_elems.max(1);
                for linear in 0..outer_count {
                    let mut rem = linear;
                    let mut src_elem = 0usize;
                    let mut dst_elem = pads[rank - 1].0;
                    for d in (0..rank - 1).rev() {
                        let coord = rem % in_desc.shape[d];
                        rem /= in_desc.shape[d];
                        src_elem += coord * in_strides[d];
                        dst_elem += (coord + pads[d].0) * out_strides[d];
                    }
                    let s_off = src_base + src_elem * eb;
                    let d_off = dst_base + dst_elem * eb;
                    self.cpu_arena.copy_within(s_off..s_off + row_bytes, d_off);
                }
                Ok(())
            }
            OpKind::UpsampleNearest2x => {
                let in_desc = input_descs[0];
                let eb = in_desc.dtype.byte_size();
                let [b, c, h, w] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let h2 = h * 2;
                let w2 = w * 2;
                let src_base = input_slices[0].1.offset as usize;
                let dst_base = output_slices[0].1.offset as usize;
                for bc in 0..(b * c) {
                    let s_plane = src_base + bc * h * w * eb;
                    let d_plane = dst_base + bc * h2 * w2 * eb;
                    for ih in 0..h {
                        for iw in 0..w {
                            let s_off = s_plane + (ih * w + iw) * eb;
                            for ry in 0..2 {
                                for rx in 0..2 {
                                    let d_off = d_plane + ((ih * 2 + ry) * w2 + (iw * 2 + rx)) * eb;
                                    self.cpu_arena.copy_within(s_off..s_off + eb, d_off);
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            OpKind::Pad2d { .. } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let eb = in_desc.dtype.byte_size();
                let [b, c, h_in, w_in] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let h_out = out_desc.shape[2];
                let w_out = out_desc.shape[3];
                let src_base = input_slices[0].1.offset as usize;
                let dst_base = output_slices[0].1.offset as usize;
                let dst_len = output_slices[0].1.len as usize;
                self.cpu_arena[dst_base..dst_base + dst_len].fill(0);
                let row_bytes = w_in * eb;
                for plane in 0..(b * c) {
                    let s_plane = src_base + plane * h_in * w_in * eb;
                    let d_plane = dst_base + plane * h_out * w_out * eb;
                    for y in 0..h_in {
                        let s_off = s_plane + y * row_bytes;
                        let d_off = d_plane + y * w_out * eb;
                        self.cpu_arena.copy_within(s_off..s_off + row_bytes, d_off);
                    }
                }
                Ok(())
            }
            OpKind::BatchNorm2d {
                eps,
                abs_var,
                weight,
                bias,
                running_mean,
                running_var,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let [batch, channels, h, w] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let hw = h * w;
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let w_b = resolve_cpu_weight_slice(
                    &self.cpu_pinned,
                    &self.cpu_staged,
                    weight,
                    weight_slot,
                )?
                .to_vec();
                let b_b = resolve_cpu_weight_slice(
                    &self.cpu_pinned,
                    &self.cpu_staged,
                    bias,
                    weight_slot,
                )?
                .to_vec();
                let m_b = resolve_cpu_weight_slice(
                    &self.cpu_pinned,
                    &self.cpu_staged,
                    running_mean,
                    weight_slot,
                )?
                .to_vec();
                let v_b = resolve_cpu_weight_slice(
                    &self.cpu_pinned,
                    &self.cpu_staged,
                    running_var,
                    weight_slot,
                )?
                .to_vec();
                let w_dt = weight_dtype(weight)?;
                let b_dt = weight_dtype(bias)?;
                let m_dt = weight_dtype(running_mean)?;
                let v_dt = weight_dtype(running_var)?;
                let eps64 = f64::from(eps.to_f32());
                let mut scale = vec![0.0_f64; channels];
                let mut shift = vec![0.0_f64; channels];
                for ci in 0..channels {
                    let gamma = f64::from(read_elem_f32(&w_b, 0, ci, w_dt)?);
                    let beta = f64::from(read_elem_f32(&b_b, 0, ci, b_dt)?);
                    let mean = f64::from(read_elem_f32(&m_b, 0, ci, m_dt)?);
                    let rv = read_elem_f32(&v_b, 0, ci, v_dt)?;
                    if !*abs_var && (!rv.is_finite() || rv < 0.0) {
                        return Err(ExecError::Backend {
                            context: node.name.clone(),
                            detail: format!(
                                "BatchNorm2d channel {ci} has invalid running_var {rv}"
                            ),
                        });
                    }
                    let safe_var = f64::from(if *abs_var { rv.abs() } else { rv });
                    let s = gamma / (safe_var + eps64).sqrt();
                    scale[ci] = s;
                    shift[ci] = beta - mean * s;
                }
                for bi in 0..batch {
                    for ci in 0..channels {
                        let s = scale[ci];
                        let sh = shift[ci];
                        let base = (bi * channels + ci) * hw;
                        for i in 0..hw {
                            let xv =
                                read_elem_f32(&self.cpu_arena, in_off, base + i, in_desc.dtype)?;
                            let y = (f64::from(xv) * s + sh) as f32;
                            write_elem_f32(
                                &mut self.cpu_arena,
                                out_off,
                                base + i,
                                out_desc.dtype,
                                y,
                            )?;
                        }
                    }
                }
                Ok(())
            }
            OpKind::AdaptiveAvgPool2d => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let [batch, channels, h, w] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let hw = h * w;
                let inv_hw = 1.0 / (hw as f64);
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                for bi in 0..batch {
                    for ci in 0..channels {
                        let base = (bi * channels + ci) * hw;
                        let mut sum = 0.0_f64;
                        for i in 0..hw {
                            sum += f64::from(read_elem_f32(
                                &self.cpu_arena,
                                in_off,
                                base + i,
                                in_desc.dtype,
                            )?);
                        }
                        write_elem_f32(
                            &mut self.cpu_arena,
                            out_off,
                            bi * channels + ci,
                            out_desc.dtype,
                            (sum * inv_hw) as f32,
                        )?;
                    }
                }
                Ok(())
            }
            OpKind::Interpolate2dBilinear {
                out_h,
                out_w,
                align_corners,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let [batch, channels, in_h, in_w] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                if in_h == *out_h && in_w == *out_w && in_desc.dtype == out_desc.dtype {
                    let len = input_slices[0].1.len as usize;
                    self.cpu_arena.copy_within(in_off..in_off + len, out_off);
                    return Ok(());
                }
                let planes = batch * channels;
                let in_hw = in_h * in_w;
                let out_hw = (*out_h) * (*out_w);
                let mut y_coords = Vec::with_capacity(*out_h);
                for oy in 0..*out_h {
                    let sy = if *align_corners {
                        if *out_h == 1 {
                            0.0
                        } else {
                            (oy as f64) * ((in_h - 1) as f64) / ((*out_h - 1) as f64)
                        }
                    } else {
                        (((oy as f64) + 0.5) * (in_h as f64) / (*out_h as f64) - 0.5)
                            .clamp(0.0, (in_h - 1) as f64)
                    };
                    let y0 = (sy.floor() as usize).min(in_h - 1);
                    let y1 = (y0 + 1).min(in_h - 1);
                    y_coords.push((y0, y1, sy - (y0 as f64)));
                }
                let mut x_coords = Vec::with_capacity(*out_w);
                for ox in 0..*out_w {
                    let sx = if *align_corners {
                        if *out_w == 1 {
                            0.0
                        } else {
                            (ox as f64) * ((in_w - 1) as f64) / ((*out_w - 1) as f64)
                        }
                    } else {
                        (((ox as f64) + 0.5) * (in_w as f64) / (*out_w as f64) - 0.5)
                            .clamp(0.0, (in_w - 1) as f64)
                    };
                    let x0 = (sx.floor() as usize).min(in_w - 1);
                    let x1 = (x0 + 1).min(in_w - 1);
                    x_coords.push((x0, x1, sx - (x0 as f64)));
                }
                for p in 0..planes {
                    let s_base = p * in_hw;
                    let o_base = p * out_hw;
                    for (oy, &(y0, y1, wy)) in y_coords.iter().enumerate() {
                        let r0 = s_base + y0 * in_w;
                        let r1 = s_base + y1 * in_w;
                        let dst_row = o_base + oy * (*out_w);
                        for (ox, &(x0, x1, wx)) in x_coords.iter().enumerate() {
                            let v00 = f64::from(read_elem_f32(
                                &self.cpu_arena,
                                in_off,
                                r0 + x0,
                                in_desc.dtype,
                            )?);
                            let v01 = f64::from(read_elem_f32(
                                &self.cpu_arena,
                                in_off,
                                r0 + x1,
                                in_desc.dtype,
                            )?);
                            let v10 = f64::from(read_elem_f32(
                                &self.cpu_arena,
                                in_off,
                                r1 + x0,
                                in_desc.dtype,
                            )?);
                            let v11 = f64::from(read_elem_f32(
                                &self.cpu_arena,
                                in_off,
                                r1 + x1,
                                in_desc.dtype,
                            )?);
                            let top = v00 * (1.0 - wx) + v01 * wx;
                            let bot = v10 * (1.0 - wx) + v11 * wx;
                            write_elem_f32(
                                &mut self.cpu_arena,
                                out_off,
                                dst_row + ox,
                                out_desc.dtype,
                                (top * (1.0 - wy) + bot * wy) as f32,
                            )?;
                        }
                    }
                }
                Ok(())
            }
            OpKind::WindowPartitionShift {
                h,
                w,
                hp,
                wp,
                h_sp,
                w_sp,
                shift_h,
                shift_w,
            } => {
                let in_desc = input_descs[0];
                let eb = in_desc.dtype.byte_size();
                let batch = in_desc.shape[0];
                let c = in_desc.shape[2];
                let n_wy = *hp / *h_sp;
                let n_wx = *wp / *w_sp;
                let n_w = n_wy * n_wx;
                let win_n = (*h_sp) * (*w_sp);
                let src_base = input_slices[0].1.offset as usize;
                let dst_base = output_slices[0].1.offset as usize;
                let dst_len = output_slices[0].1.len as usize;
                self.cpu_arena[dst_base..dst_base + dst_len].fill(0);
                let row_bytes = c * eb;
                for bi in 0..batch {
                    for wy in 0..n_wy {
                        for wx in 0..n_wx {
                            let w_idx = wy * n_wx + wx;
                            let win_base = (bi * n_w + w_idx) * win_n * c;
                            for ly in 0..*h_sp {
                                let sy = (wy * (*h_sp) + ly + *shift_h) % *hp;
                                if sy >= *h {
                                    continue;
                                }
                                for lx in 0..*w_sp {
                                    let sx = (wx * (*w_sp) + lx + *shift_w) % *wp;
                                    if sx >= *w {
                                        continue;
                                    }
                                    let s_off =
                                        src_base + ((bi * (*h) + sy) * (*w) + sx) * row_bytes;
                                    let d_off =
                                        dst_base + (win_base + (ly * (*w_sp) + lx) * c) * eb;
                                    self.cpu_arena.copy_within(s_off..s_off + row_bytes, d_off);
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            OpKind::WindowAttention {
                num_heads,
                h_sp,
                w_sp,
                hp,
                wp,
                shift_h,
                shift_w,
                scale,
            } => {
                let qkv_desc = input_descs[0];
                let out_desc = output_descs[0];
                let [b_win, win_n, c3] = [qkv_desc.shape[0], qkv_desc.shape[1], qkv_desc.shape[2]];
                let c = c3 / 3;
                let head_dim = c / *num_heads;
                let qkv_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let rpb_info = if input_slices.len() >= 2 {
                    Some((input_slices[1].1.offset as usize, input_descs[1].dtype))
                } else {
                    None
                };
                let has_shift = *shift_h > 0 || *shift_w > 0;
                let n_wy = *hp / *h_sp;
                let n_wx = *wp / *w_sp;
                let n_w = n_wy * n_wx;
                let rpb_stride = 2 * (*w_sp) - 1;
                let eff_scale = if scale.to_f32() > 0.0 {
                    f64::from(scale.to_f32())
                } else {
                    1.0 / (head_dim as f64).sqrt()
                };
                let mut scores = vec![0.0_f64; win_n];
                for bw in 0..b_win {
                    let w_idx = bw % n_w;
                    let wy = w_idx / n_wx;
                    let wx = w_idx % n_wx;
                    for head in 0..*num_heads {
                        let h_off = head * head_dim;
                        for i in 0..win_n {
                            let ih = i / *w_sp;
                            let iw = i % *w_sp;
                            let label_i = if has_shift {
                                exec_shift_region_1d(wy * (*h_sp) + ih, *hp, *h_sp, *shift_h) * 3
                                    + exec_shift_region_1d(wx * (*w_sp) + iw, *wp, *w_sp, *shift_w)
                            } else {
                                0
                            };
                            let q_base = ((bw * win_n + i) * 3) * c + h_off;
                            let mut max_s = f64::NEG_INFINITY;
                            for (j, score_slot) in scores.iter_mut().enumerate().take(win_n) {
                                let k_base = ((bw * win_n + j) * 3 + 1) * c + h_off;
                                let mut dot = 0.0_f64;
                                for d in 0..head_dim {
                                    let qv = read_elem_f32(
                                        &self.cpu_arena,
                                        qkv_off,
                                        q_base + d,
                                        qkv_desc.dtype,
                                    )?;
                                    let kv = read_elem_f32(
                                        &self.cpu_arena,
                                        qkv_off,
                                        k_base + d,
                                        qkv_desc.dtype,
                                    )?;
                                    dot += f64::from(qv) * f64::from(kv);
                                }
                                let mut s = dot * eff_scale;
                                if let Some((rpb_off, rpb_dt)) = rpb_info {
                                    let jh = j / *w_sp;
                                    let jw = j % *w_sp;
                                    let rh = ih + *h_sp - 1 - jh;
                                    let rw = iw + *w_sp - 1 - jw;
                                    let rv = read_elem_f32(
                                        &self.cpu_arena,
                                        rpb_off,
                                        (rh * rpb_stride + rw) * (*num_heads) + head,
                                        rpb_dt,
                                    )?;
                                    s += f64::from(rv);
                                }
                                if has_shift {
                                    let jh = j / *w_sp;
                                    let jw = j % *w_sp;
                                    let label_j = exec_shift_region_1d(
                                        wy * (*h_sp) + jh,
                                        *hp,
                                        *h_sp,
                                        *shift_h,
                                    ) * 3
                                        + exec_shift_region_1d(
                                            wx * (*w_sp) + jw,
                                            *wp,
                                            *w_sp,
                                            *shift_w,
                                        );
                                    if label_i != label_j {
                                        s += -100.0;
                                    }
                                }
                                *score_slot = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                            let mut sum_exp = 0.0_f64;
                            for s in &mut scores {
                                *s = (*s - max_s).exp();
                                sum_exp += *s;
                            }
                            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                            let out_base = (bw * win_n + i) * c + h_off;
                            for d in 0..head_dim {
                                let mut acc = 0.0_f64;
                                for (j, &prob) in scores.iter().enumerate() {
                                    let v_base = ((bw * win_n + j) * 3 + 2) * c + h_off;
                                    let vv = read_elem_f32(
                                        &self.cpu_arena,
                                        qkv_off,
                                        v_base + d,
                                        qkv_desc.dtype,
                                    )?;
                                    acc += (prob * inv_sum) * f64::from(vv);
                                }
                                write_elem_f32(
                                    &mut self.cpu_arena,
                                    out_off,
                                    out_base + d,
                                    out_desc.dtype,
                                    acc as f32,
                                )?;
                            }
                        }
                    }
                }
                Ok(())
            }
            OpKind::WindowUnpartitionUnshift {
                batch,
                h,
                w,
                hp,
                wp,
                h_sp,
                w_sp,
                shift_h,
                shift_w,
            } => {
                let in_desc = input_descs[0];
                let eb = in_desc.dtype.byte_size();
                let c = in_desc.shape[2];
                let n_wy = *hp / *h_sp;
                let n_wx = *wp / *w_sp;
                let n_w = n_wy * n_wx;
                let win_n = (*h_sp) * (*w_sp);
                let src_base = input_slices[0].1.offset as usize;
                let dst_base = output_slices[0].1.offset as usize;
                let sh_mod = *shift_h % *hp;
                let sw_mod = *shift_w % *wp;
                let row_bytes = c * eb;
                for bi in 0..*batch {
                    for oy in 0..*h {
                        let gy = (oy + *hp - sh_mod) % *hp;
                        let wy = gy / *h_sp;
                        let ly = gy % *h_sp;
                        for ox in 0..*w {
                            let gx = (ox + *wp - sw_mod) % *wp;
                            let wx = gx / *w_sp;
                            let lx = gx % *w_sp;
                            let w_idx = wy * n_wx + wx;
                            let tok = ly * (*w_sp) + lx;
                            let s_off = src_base + ((bi * n_w + w_idx) * win_n + tok) * row_bytes;
                            let d_off = dst_base + ((bi * (*h) + oy) * (*w) + ox) * row_bytes;
                            self.cpu_arena.copy_within(s_off..s_off + row_bytes, d_off);
                        }
                    }
                }
                Ok(())
            }
            OpKind::DeformConv2d {
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                dilation,
                groups,
                has_mask,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let off_desc = input_descs[1];
                let out_desc = output_descs[0];
                let [b, c_in, h_in, w_in] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let off_c = off_desc.shape[1];
                let [_, c_out, h_out, w_out] = [
                    out_desc.shape[0],
                    out_desc.shape[1],
                    out_desc.shape[2],
                    out_desc.shape[3],
                ];
                let _ = (*in_channels, *out_channels);
                let [kh, kw] = *kernel;
                let k_area = kh * kw;
                let offset_groups = off_c / (2 * k_area);
                let g = (*groups).max(1);
                let c_in_per_group = c_in / g;
                let c_out_per_group = c_out / g;
                let c_in_per_off_group = c_in / offset_groups;
                let in_off = input_slices[0].1.offset as usize;
                let off_off = input_slices[1].1.offset as usize;
                let mask_info = if *has_mask {
                    Some((input_slices[2].1.offset as usize, input_descs[2].dtype))
                } else {
                    None
                };
                let out_off = output_slices[0].1.offset as usize;
                let w_bytes = resolve_cpu_weight_slice(
                    &self.cpu_pinned,
                    &self.cpu_staged,
                    weight,
                    weight_slot,
                )?
                .to_vec();
                let w_dt = weight_dtype(weight)?;
                let b_pair = match bias {
                    Some(bs) => Some((
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            bs,
                            weight_slot,
                        )?
                        .to_vec(),
                        weight_dtype(bs)?,
                    )),
                    None => None,
                };
                let in_hw = h_in * w_in;
                let out_hw = h_out * w_out;
                let mut col = vec![0.0_f64; c_in * k_area * out_hw];
                let mut in_plane = vec![0.0_f32; in_hw];
                let stride_h = stride[0] as isize;
                let stride_w = stride[1] as isize;
                let pad_h = padding[0] as isize;
                let pad_w = padding[1] as isize;
                let dil_h = dilation[0] as isize;
                let dil_w = dilation[1] as isize;

                for bi in 0..b {
                    let off_batch_base = bi * off_c * out_hw;
                    let mask_batch_base = bi * (offset_groups * k_area) * out_hw;
                    for ci in 0..c_in {
                        let off_g = ci / c_in_per_off_group;
                        let plane_base = (bi * c_in + ci) * in_hw;
                        for i in 0..in_hw {
                            in_plane[i] = read_elem_f32(
                                &self.cpu_arena,
                                in_off,
                                plane_base + i,
                                in_desc.dtype,
                            )?;
                        }
                        let col_ci_base = ci * k_area * out_hw;
                        for ky in 0..kh {
                            let ky_dil = (ky as isize) * dil_h;
                            for kx in 0..kw {
                                let kx_dil = (kx as isize) * dil_w;
                                let k_idx = ky * kw + kx;
                                let off_tap_y =
                                    off_batch_base + (2 * (off_g * k_area + k_idx)) * out_hw;
                                let off_tap_x = off_tap_y + out_hw;
                                let mask_tap = mask_batch_base + (off_g * k_area + k_idx) * out_hw;
                                let col_k_base = col_ci_base + k_idx * out_hw;
                                for oy in 0..h_out {
                                    let base_h = (oy as isize) * stride_h - pad_h + ky_dil;
                                    let row_off = oy * w_out;
                                    for ox in 0..w_out {
                                        let pos = row_off + ox;
                                        let base_w = (ox as isize) * stride_w - pad_w + kx_dil;
                                        let dy = read_elem_f32(
                                            &self.cpu_arena,
                                            off_off,
                                            off_tap_y + pos,
                                            off_desc.dtype,
                                        )?;
                                        let dx = read_elem_f32(
                                            &self.cpu_arena,
                                            off_off,
                                            off_tap_x + pos,
                                            off_desc.dtype,
                                        )?;
                                        let mut val = exec_bilinear_sample_zero_oob(
                                            &in_plane,
                                            h_in,
                                            w_in,
                                            (base_h as f64) + f64::from(dy),
                                            (base_w as f64) + f64::from(dx),
                                        );
                                        if let Some((m_off, m_dt)) = mask_info {
                                            let mv = read_elem_f32(
                                                &self.cpu_arena,
                                                m_off,
                                                mask_tap + pos,
                                                m_dt,
                                            )?;
                                            val *= f64::from(mv);
                                        }
                                        col[col_k_base + pos] = val;
                                    }
                                }
                            }
                        }
                    }
                    for grp in 0..g {
                        let ci_start = grp * c_in_per_group;
                        let oc_start = grp * c_out_per_group;
                        let k_dim = c_in_per_group * k_area;
                        for oc_local in 0..c_out_per_group {
                            let oc = oc_start + oc_local;
                            let b_val = match &b_pair {
                                Some((bb, bdt)) => f64::from(read_elem_f32(bb, 0, oc, *bdt)?),
                                None => 0.0_f64,
                            };
                            let mut acc = vec![b_val; out_hw];
                            for ci_local in 0..c_in_per_group {
                                let ci = ci_start + ci_local;
                                for k_idx in 0..k_area {
                                    let wv = f64::from(read_elem_f32(
                                        &w_bytes,
                                        0,
                                        oc * k_dim + ci_local * k_area + k_idx,
                                        w_dt,
                                    )?);
                                    if wv == 0.0 {
                                        continue;
                                    }
                                    let col_row = &col[(ci * k_area + k_idx) * out_hw
                                        ..(ci * k_area + k_idx + 1) * out_hw];
                                    for pos in 0..out_hw {
                                        acc[pos] += wv * col_row[pos];
                                    }
                                }
                            }
                            let dst_base = (bi * c_out + oc) * out_hw;
                            for (pos, &v) in acc.iter().enumerate() {
                                write_elem_f32(
                                    &mut self.cpu_arena,
                                    out_off,
                                    dst_base + pos,
                                    out_desc.dtype,
                                    v as f32,
                                )?;
                            }
                        }
                    }
                }
                Ok(())
            }
            OpKind::MulSpatialGate => {
                let in_desc = input_descs[0];
                let gate_desc = input_descs[1];
                let out_desc = output_descs[0];
                let [batch, channels, h, w] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let hw = h * w;
                let in_off = input_slices[0].1.offset as usize;
                let gate_off = input_slices[1].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                for bi in 0..batch {
                    for ci in 0..channels {
                        let base = (bi * channels + ci) * hw;
                        let g_base = bi * hw;
                        for i in 0..hw {
                            let xv =
                                read_elem_f32(&self.cpu_arena, in_off, base + i, in_desc.dtype)?;
                            let gv = read_elem_f32(
                                &self.cpu_arena,
                                gate_off,
                                g_base + i,
                                gate_desc.dtype,
                            )?;
                            write_elem_f32(
                                &mut self.cpu_arena,
                                out_off,
                                base + i,
                                out_desc.dtype,
                                xv * gv,
                            )?;
                        }
                    }
                }
                Ok(())
            }
            OpKind::L2NormalizeRows { eps } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let cols = *in_desc.shape.last().unwrap_or(&1);
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / cols.max(1);
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let eps64 = f64::from(eps.to_f32());
                for r in 0..rows {
                    let base = r * cols;
                    let mut sum_sq = 0.0_f64;
                    for c in 0..cols {
                        let v = f64::from(read_elem_f32(
                            &self.cpu_arena,
                            in_off,
                            base + c,
                            in_desc.dtype,
                        )?);
                        sum_sq += v * v;
                    }
                    let inv = 1.0 / sum_sq.sqrt().max(eps64);
                    for c in 0..cols {
                        let v = f64::from(read_elem_f32(
                            &self.cpu_arena,
                            in_off,
                            base + c,
                            in_desc.dtype,
                        )?);
                        write_elem_f32(
                            &mut self.cpu_arena,
                            out_off,
                            base + c,
                            out_desc.dtype,
                            (v * inv) as f32,
                        )?;
                    }
                }
                Ok(())
            }
            OpKind::BmmNT => {
                let a_desc = input_descs[0];
                let b_desc = input_descs[1];
                let out_desc = output_descs[0];
                let rank = a_desc.shape.len();
                let batches: usize = a_desc.shape[..rank - 2].iter().product();
                let m = a_desc.shape[rank - 2];
                let k = a_desc.shape[rank - 1];
                let n = b_desc.shape[rank - 2];
                let a_off = input_slices[0].1.offset as usize;
                let b_off = input_slices[1].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                for bi in 0..batches {
                    let ab = bi * m * k;
                    let bb = bi * n * k;
                    let ob = bi * m * n;
                    for r in 0..m {
                        for col in 0..n {
                            let mut acc = 0.0_f64;
                            for i in 0..k {
                                let av = read_elem_f32(
                                    &self.cpu_arena,
                                    a_off,
                                    ab + r * k + i,
                                    a_desc.dtype,
                                )?;
                                let bv = read_elem_f32(
                                    &self.cpu_arena,
                                    b_off,
                                    bb + col * k + i,
                                    b_desc.dtype,
                                )?;
                                acc += f64::from(av) * f64::from(bv);
                            }
                            write_elem_f32(
                                &mut self.cpu_arena,
                                out_off,
                                ob + r * n + col,
                                out_desc.dtype,
                                acc as f32,
                            )?;
                        }
                    }
                }
                Ok(())
            }
            OpKind::ScaleSoftmaxRows { scales } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let [batch, num_heads, rows_per_head, cols] = [
                    in_desc.shape[0],
                    in_desc.shape[1],
                    in_desc.shape[2],
                    in_desc.shape[3],
                ];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let s_pair = match scales {
                    Some(s) => Some((
                        resolve_cpu_weight_slice(
                            &self.cpu_pinned,
                            &self.cpu_staged,
                            s,
                            weight_slot,
                        )?
                        .to_vec(),
                        weight_dtype(s)?,
                    )),
                    None => None,
                };
                let total_rows = batch * num_heads * rows_per_head;
                let mut buf = vec![0.0_f64; cols];
                for r in 0..total_rows {
                    let head = (r / rows_per_head) % num_heads;
                    let sc = match &s_pair {
                        Some((sb, sdt)) => f64::from(read_elem_f32(sb, 0, head, *sdt)?),
                        None => 1.0_f64,
                    };
                    let base = r * cols;
                    let mut max_v = f64::NEG_INFINITY;
                    for (c, slot) in buf.iter_mut().enumerate() {
                        let v = f64::from(read_elem_f32(
                            &self.cpu_arena,
                            in_off,
                            base + c,
                            in_desc.dtype,
                        )?) * sc;
                        *slot = v;
                        if v > max_v {
                            max_v = v;
                        }
                    }
                    let mut sum_e = 0.0_f64;
                    for v in &mut buf {
                        *v = (*v - max_v).exp();
                        sum_e += *v;
                    }
                    let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                    for (c, &v) in buf.iter().enumerate() {
                        write_elem_f32(
                            &mut self.cpu_arena,
                            out_off,
                            base + c,
                            out_desc.dtype,
                            (v * inv) as f32,
                        )?;
                    }
                }
                Ok(())
            }
            OpKind::AimGateFuse { swapped } => {
                let att_desc = input_descs[0];
                let conv_desc = input_descs[1];
                let cmap_desc = input_descs[2];
                let smap_desc = input_descs[3];
                let out_desc = output_descs[0];
                let [batch, hw, channels] =
                    [att_desc.shape[0], att_desc.shape[1], att_desc.shape[2]];
                let att_off = input_slices[0].1.offset as usize;
                let conv_off = input_slices[1].1.offset as usize;
                let cmap_off = input_slices[2].1.offset as usize;
                let smap_off = input_slices[3].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                for bi in 0..batch {
                    for pos in 0..hw {
                        let sm = read_elem_f32(
                            &self.cpu_arena,
                            smap_off,
                            bi * hw + pos,
                            smap_desc.dtype,
                        )?;
                        let s_gate = exec_sigmoid_f64(f64::from(sm)) as f32;
                        let row_off = (bi * hw + pos) * channels;
                        for ci in 0..channels {
                            let cm = read_elem_f32(
                                &self.cpu_arena,
                                cmap_off,
                                bi * channels + ci,
                                cmap_desc.dtype,
                            )?;
                            let c_gate = exec_sigmoid_f64(f64::from(cm)) as f32;
                            let a_val = read_elem_f32(
                                &self.cpu_arena,
                                att_off,
                                row_off + ci,
                                att_desc.dtype,
                            )?;
                            let c_val = read_elem_f32(
                                &self.cpu_arena,
                                conv_off,
                                (bi * channels + ci) * hw + pos,
                                conv_desc.dtype,
                            )?;
                            let out_v = if !*swapped {
                                a_val * c_gate + c_val * s_gate
                            } else {
                                a_val * s_gate + c_val * c_gate
                            };
                            write_elem_f32(
                                &mut self.cpu_arena,
                                out_off,
                                row_off + ci,
                                out_desc.dtype,
                                out_v,
                            )?;
                        }
                    }
                }
                Ok(())
            }
            OpKind::Embedding {
                vocab_size,
                embed_dim,
                weight,
            } => {
                let ids_desc = input_descs[0];
                let out_desc = output_descs[0];
                let n_ids = ids_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let ids_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let w_bytes = resolve_cpu_weight_slice(
                    &self.cpu_pinned,
                    &self.cpu_staged,
                    weight,
                    weight_slot,
                )?
                .to_vec();
                let row_bytes = (*embed_dim) * out_desc.dtype.byte_size();
                if weight.encoding.is_ggml() {
                    let src_row_bytes = ggml_cpu_row_bytes(weight.encoding, *embed_dim)?;
                    let expected_bytes = src_row_bytes.checked_mul(*vocab_size).ok_or_else(|| {
                        ExecError::Backend {
                            context: node.name.clone(),
                            detail: "CPU GGML Embedding table byte length overflow".to_owned(),
                        }
                    })?;
                    if w_bytes.len() < expected_bytes {
                        return Err(ExecError::ByteLengthMismatch {
                            context: format!("CPU GGML Embedding '{}'", weight.key),
                            expected: expected_bytes,
                            actual: w_bytes.len(),
                        });
                    }
                    let mut row_f32 = vec![0.0_f32; *embed_dim];
                    for i in 0..n_ids {
                        let id_i64: i64 = match ids_desc.dtype {
                            DType::I32 => {
                                let off = ids_off + i * 4;
                                i64::from(i32::from_le_bytes(
                                    self.cpu_arena[off..off + 4].try_into().unwrap(),
                                ))
                            }
                            DType::I64 => {
                                let off = ids_off + i * 8;
                                i64::from_le_bytes(
                                    self.cpu_arena[off..off + 8].try_into().unwrap(),
                                )
                            }
                            dt => {
                                return Err(ExecError::Backend {
                                    context: node.name.clone(),
                                    detail: format!("CPU Embedding unsupported id dtype {dt}"),
                                });
                            }
                        };
                        let dst_base = out_off + i * row_bytes;
                        if id_i64 < 0 {
                            self.cpu_arena[dst_base..dst_base + row_bytes].fill(0);
                            continue;
                        }
                        let row = id_i64 as usize;
                        if row >= *vocab_size {
                            return Err(ExecError::Backend {
                                context: node.name.clone(),
                                detail: format!(
                                    "CPU Embedding token id {row} out of vocab bounds {vocab_size}"
                                ),
                            });
                        }
                        dequantize_ggml_row_f32(
                            weight.encoding,
                            &w_bytes[row * src_row_bytes..(row + 1) * src_row_bytes],
                            *embed_dim,
                            &mut row_f32,
                        )?;
                        for (d, &v) in row_f32.iter().enumerate() {
                            write_elem_f32(
                                &mut self.cpu_arena,
                                out_off,
                                i * (*embed_dim) + d,
                                out_desc.dtype,
                                v,
                            )?;
                        }
                    }
                    return Ok(());
                }
                let w_dt = weight_dtype(weight)?;
                let same_dt = w_dt == out_desc.dtype;
                for i in 0..n_ids {
                    let id_i64: i64 = match ids_desc.dtype {
                        DType::I32 => {
                            let off = ids_off + i * 4;
                            i64::from(i32::from_le_bytes(
                                self.cpu_arena[off..off + 4].try_into().unwrap(),
                            ))
                        }
                        DType::I64 => {
                            let off = ids_off + i * 8;
                            i64::from_le_bytes(self.cpu_arena[off..off + 8].try_into().unwrap())
                        }
                        dt => {
                            return Err(ExecError::Backend {
                                context: node.name.clone(),
                                detail: format!("CPU Embedding unsupported id dtype {dt}"),
                            });
                        }
                    };
                    let dst_base = out_off + i * row_bytes;
                    if id_i64 < 0 {
                        self.cpu_arena[dst_base..dst_base + row_bytes].fill(0);
                        continue;
                    }
                    let row = id_i64 as usize;
                    if row >= *vocab_size {
                        return Err(ExecError::Backend {
                            context: node.name.clone(),
                            detail: format!(
                                "CPU Embedding token id {row} out of vocab bounds {vocab_size}"
                            ),
                        });
                    }
                    if same_dt {
                        let src_base = row * row_bytes;
                        self.cpu_arena[dst_base..dst_base + row_bytes]
                            .copy_from_slice(&w_bytes[src_base..src_base + row_bytes]);
                    } else {
                        for d in 0..*embed_dim {
                            let v = read_elem_f32(&w_bytes, 0, row * (*embed_dim) + d, w_dt)?;
                            write_elem_f32(
                                &mut self.cpu_arena,
                                out_off,
                                i * (*embed_dim) + d,
                                out_desc.dtype,
                                v,
                            )?;
                        }
                    }
                }
                Ok(())
            }
            OpKind::GatherRows { axis } => {
                let x_desc = input_descs[0];
                let idx_desc = input_descs[1];
                let m = idx_desc.shape[0];
                let in_axis = x_desc.shape[*axis];
                let outer: usize = x_desc.shape[..*axis].iter().product();
                let inner: usize = x_desc.shape[*axis + 1..].iter().product();
                let eb = x_desc.dtype.byte_size();
                let row_bytes = inner * eb;
                let x_base = input_slices[0].1.offset as usize;
                let idx_base = input_slices[1].1.offset as usize;
                let out_base = output_slices[0].1.offset as usize;
                for o in 0..outer {
                    for mi in 0..m {
                        let id_i64: i64 = match idx_desc.dtype {
                            DType::I32 => {
                                let off = idx_base + mi * 4;
                                i64::from(i32::from_le_bytes(
                                    self.cpu_arena[off..off + 4].try_into().unwrap(),
                                ))
                            }
                            DType::I64 => {
                                let off = idx_base + mi * 8;
                                i64::from_le_bytes(self.cpu_arena[off..off + 8].try_into().unwrap())
                            }
                            dt => {
                                return Err(ExecError::Backend {
                                    context: node.name.clone(),
                                    detail: format!("CPU GatherRows unsupported idx dtype {dt}"),
                                });
                            }
                        };
                        let dst_off = out_base + (o * m + mi) * row_bytes;
                        if id_i64 < 0 {
                            self.cpu_arena[dst_off..dst_off + row_bytes].fill(0);
                            continue;
                        }
                        let row = id_i64 as usize;
                        if row >= in_axis {
                            return Err(ExecError::Backend {
                                context: node.name.clone(),
                                detail: format!(
                                    "CPU GatherRows index {row} out of bounds for axis {axis} len {in_axis}"
                                ),
                            });
                        }
                        let src_off = x_base + (o * in_axis + row) * row_bytes;
                        self.cpu_arena
                            .copy_within(src_off..src_off + row_bytes, dst_off);
                    }
                }
                Ok(())
            }
            OpKind::RopePos {
                head_dim,
                rot_dim,
                interleaved,
                theta,
                sections,
                vision,
            } => {
                let x_desc = input_descs[0];
                let pos_desc = input_descs[1];
                let out_desc = output_descs[0];
                let [batch, seq, heads, _] = [
                    x_desc.shape[0],
                    x_desc.shape[1],
                    x_desc.shape[2],
                    x_desc.shape[3],
                ];
                let x_off = input_slices[0].1.offset as usize;
                let pos_off = input_slices[1].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let is_mrope = pos_desc.shape.len() == 2 && pos_desc.shape[0] == 4;
                let sec0 = sections[0].max(0) as usize;
                let sec1 = sec0 + sections[1].max(0) as usize;
                let sec2 = sec1 + sections[2].max(0) as usize;
                let theta_f64 = f64::from(theta.to_f32().max(1.0));
                let pos_count = if is_mrope { 4 * seq } else { seq };
                let mut pos_vals = Vec::with_capacity(pos_count);
                for elem in 0..pos_count {
                    let off = pos_off + elem * 4;
                    pos_vals.push(i32::from_le_bytes(
                        self.cpu_arena[off..off + 4].try_into().unwrap(),
                    ));
                }
                if *vision {
                    // Exact `GGML_ROPE_TYPE_VISION` / HF Qwen3-VL 2D vision RoPE:
                    // `rot_dim == head_dim / 2`, NeoX split-half over full `head_dim`,
                    // axis 0 (`y`) for `0..sec0` and axis 1 (`x`) for `sec0..sec1` with
                    // `theta_i = 1 / theta^(2 * local_i / rot_dim)`.
                    let half = *head_dim / 2;
                    for b in 0..batch {
                        for s in 0..seq {
                            for h in 0..heads {
                                let base = ((b * seq + s) * heads + h) * (*head_dim);
                                for i in 0..half {
                                    let (p_axis, local_i) = if i < sec0 {
                                        (0usize, i)
                                    } else if i < sec1 {
                                        (1usize, i - sec0)
                                    } else if i < sec2 {
                                        (2usize, i - sec1)
                                    } else {
                                        (3usize, i.saturating_sub(sec2))
                                    };
                                    let pos_val = if is_mrope {
                                        pos_vals[p_axis * seq + s]
                                    } else {
                                        pos_vals[s]
                                    };
                                    let freq = 1.0
                                        / theta_f64.powf((2 * local_i) as f64 / (*rot_dim as f64));
                                    let angle = f64::from(pos_val) * freq;
                                    let (cos_v, sin_v) = (angle.cos() as f32, angle.sin() as f32);
                                    let (idx0, idx1) = (base + i, base + half + i);
                                    let x0 =
                                        read_elem_f32(&self.cpu_arena, x_off, idx0, x_desc.dtype)?;
                                    let x1 =
                                        read_elem_f32(&self.cpu_arena, x_off, idx1, x_desc.dtype)?;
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
                    return Ok(());
                }
                let half = *rot_dim / 2;
                let s1_lim = 3 * (sections[1].max(0) as usize);
                let s2_lim = 3 * (sections[2].max(0) as usize);
                for b in 0..batch {
                    for s in 0..seq {
                        for h in 0..heads {
                            let base = ((b * seq + s) * heads + h) * (*head_dim);
                            for i in 0..half {
                                let p_axis = if !is_mrope {
                                    0
                                } else if *interleaved {
                                    // Exact `GGML_ROPE_TYPE_IMROPE` interleaved T/H/W assignment!
                                    if i % 3 == 1 && i < s1_lim {
                                        1
                                    } else if i % 3 == 2 && i < s2_lim {
                                        2
                                    } else {
                                        0
                                    }
                                } else if i < sec0 {
                                    0
                                } else if i < sec1 {
                                    1
                                } else if i < sec2 {
                                    2
                                } else {
                                    3
                                };
                                let pos_val = if is_mrope {
                                    pos_vals[p_axis * seq + s]
                                } else {
                                    pos_vals[s]
                                };
                                let freq = 1.0 / theta_f64.powf((2 * i) as f64 / (*rot_dim as f64));
                                let angle = f64::from(pos_val) * freq;
                                let (cos_v, sin_v) = (angle.cos() as f32, angle.sin() as f32);
                                // Both MRope and IMRope use NeoX split-half `(i, half + i)`;
                                // only 1D `interleaved == true` (`Normal`) uses `(2*i, 2*i + 1)`.
                                let (idx0, idx1) = if *interleaved && !is_mrope {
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
                            for d in *rot_dim..*head_dim {
                                let v =
                                    read_elem_f32(&self.cpu_arena, x_off, base + d, x_desc.dtype)?;
                                write_elem_f32(
                                    &mut self.cpu_arena,
                                    out_off,
                                    base + d,
                                    out_desc.dtype,
                                    v,
                                )?;
                            }
                        }
                    }
                }
                Ok(())
            }
            OpKind::KvAttention {
                heads,
                kv_heads,
                head_dim,
                mask,
                scale,
                sliding_window,
                has_prefix,
                has_new_kv,
                ..
            } => {
                let q_desc = input_descs[0];
                let out_desc = output_descs[0];
                let batch = q_desc.shape[0];
                let seq_q = q_desc.shape[1];
                let read_i64 = |idx: usize| -> Result<usize, ExecError> {
                    let off = input_slices[idx].1.offset as usize;
                    let raw: [u8; 8] = self
                        .cpu_arena
                        .get(off..off + 8)
                        .and_then(|s| s.try_into().ok())
                        .ok_or_else(|| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "kv_attention scalar length out of arena bounds".to_owned(),
                        })?;
                    let v = i64::from_le_bytes(raw);
                    usize::try_from(v).map_err(|_| ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!("kv_attention negative scalar length {v}"),
                    })
                };
                let (k_new_info, v_new_info, k_pre_info, v_pre_info, prefix_len, valid_sq) =
                    match (*has_prefix, *has_new_kv) {
                        (false, true) => {
                            let valid_sq = read_i64(3)?.min(seq_q);
                            (
                                Some((
                                    input_slices[1].1.offset as usize,
                                    input_descs[1].shape[1],
                                    input_descs[1].dtype,
                                )),
                                Some((
                                    input_slices[2].1.offset as usize,
                                    input_descs[2].shape[1],
                                    input_descs[2].dtype,
                                )),
                                None,
                                None,
                                0usize,
                                valid_sq,
                            )
                        }
                        (true, false) => {
                            let p_cap = input_descs[1].shape[1];
                            let prefix_len = read_i64(3)?.min(p_cap);
                            let valid_sq = read_i64(4)?.min(seq_q);
                            (
                                None,
                                None,
                                Some((
                                    input_slices[1].1.offset as usize,
                                    p_cap,
                                    input_descs[1].dtype,
                                )),
                                Some((
                                    input_slices[2].1.offset as usize,
                                    p_cap,
                                    input_descs[2].dtype,
                                )),
                                prefix_len,
                                valid_sq,
                            )
                        }
                        (true, true) => {
                            let p_cap = input_descs[3].shape[1];
                            let prefix_len = read_i64(5)?.min(p_cap);
                            let valid_sq = read_i64(6)?.min(seq_q);
                            (
                                Some((
                                    input_slices[1].1.offset as usize,
                                    input_descs[1].shape[1],
                                    input_descs[1].dtype,
                                )),
                                Some((
                                    input_slices[2].1.offset as usize,
                                    input_descs[2].shape[1],
                                    input_descs[2].dtype,
                                )),
                                Some((
                                    input_slices[3].1.offset as usize,
                                    p_cap,
                                    input_descs[3].dtype,
                                )),
                                Some((
                                    input_slices[4].1.offset as usize,
                                    p_cap,
                                    input_descs[4].dtype,
                                )),
                                prefix_len,
                                valid_sq,
                            )
                        }
                        (false, false) => {
                            return Err(ExecError::Backend {
                                context: node.name.clone(),
                                detail: "kv_attention requires prefix or new KV".to_owned(),
                            });
                        }
                    };
                let total_sk = prefix_len + if *has_new_kv { valid_sq } else { 0 };
                let heads_per_kv = *heads / (*kv_heads);
                let eff_scale =
                    scale.map_or_else(|| 1.0_f32 / (*head_dim as f32).sqrt(), |s| s.to_f32());
                let q_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let mut scores = vec![0.0_f32; total_sk];
                let mut out_vec = vec![0.0_f32; *head_dim];
                let causal_offset = total_sk as isize - valid_sq as isize;
                for b in 0..batch {
                    for h in 0..*heads {
                        let kvh = h / heads_per_kv;
                        for qi in 0..seq_q {
                            let q_base = ((b * seq_q + qi) * (*heads) + h) * (*head_dim);
                            if qi >= valid_sq || total_sk == 0 {
                                for d in 0..*head_dim {
                                    write_elem_f32(
                                        &mut self.cpu_arena,
                                        out_off,
                                        q_base + d,
                                        out_desc.dtype,
                                        0.0,
                                    )?;
                                }
                                continue;
                            }
                            let max_allowed_ki = match *mask {
                                AttentionMask::Causal => (qi as isize) + causal_offset,
                                AttentionMask::Dense
                                | AttentionMask::BlockSparse { .. }
                                | AttentionMask::RowBias => (total_sk as isize) - 1,
                            };
                            let min_allowed_ki = match *sliding_window {
                                Some(w) => max_allowed_ki + 1 - (w as isize),
                                None => 0,
                            };
                            let mut max_score = f32::NEG_INFINITY;
                            for (ki, score_slot) in scores.iter_mut().enumerate() {
                                let ki_i = ki as isize;
                                if ki_i > max_allowed_ki || ki_i < min_allowed_ki {
                                    *score_slot = f32::NEG_INFINITY;
                                    continue;
                                }
                                let (k_off, k_stride, k_dt, local_ki) = if ki < prefix_len {
                                    let (o, s, dt) = k_pre_info.unwrap();
                                    (o, s, dt, ki)
                                } else {
                                    let (o, s, dt) = k_new_info.unwrap();
                                    (o, s, dt, ki - prefix_len)
                                };
                                let k_base =
                                    ((b * k_stride + local_ki) * (*kv_heads) + kvh) * (*head_dim);
                                let mut dot = 0.0_f32;
                                for d in 0..*head_dim {
                                    let qv = read_elem_f32(
                                        &self.cpu_arena,
                                        q_off,
                                        q_base + d,
                                        q_desc.dtype,
                                    )?;
                                    let kv =
                                        read_elem_f32(&self.cpu_arena, k_off, k_base + d, k_dt)?;
                                    dot += qv * kv;
                                }
                                let s = dot * eff_scale;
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
                            let inv_sum = if sum_exp > 0.0 {
                                1.0_f32 / sum_exp
                            } else {
                                0.0
                            };
                            out_vec.fill(0.0);
                            for (ki, &prob_raw) in scores.iter().enumerate() {
                                let prob = prob_raw * inv_sum;
                                if prob == 0.0 {
                                    continue;
                                }
                                let (v_off, v_stride, v_dt, local_ki) = if ki < prefix_len {
                                    let (o, s, dt) = v_pre_info.unwrap();
                                    (o, s, dt, ki)
                                } else {
                                    let (o, s, dt) = v_new_info.unwrap();
                                    (o, s, dt, ki - prefix_len)
                                };
                                let v_base =
                                    ((b * v_stride + local_ki) * (*kv_heads) + kvh) * (*head_dim);
                                for (d, acc) in out_vec.iter_mut().enumerate() {
                                    let vv =
                                        read_elem_f32(&self.cpu_arena, v_off, v_base + d, v_dt)?;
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
            OpKind::DeltaNet {
                num_k_heads,
                num_v_heads,
                head_dim,
                has_state_in,
            } => {
                let q_desc = input_descs[0];
                let out_desc = output_descs[0];
                let seq = q_desc.shape[1];
                let valid_idx = if *has_state_in { 6 } else { 5 };
                let valid_off = input_slices[valid_idx].1.offset as usize;
                let raw_valid = i64::from_le_bytes(
                    self.cpu_arena[valid_off..valid_off + 8]
                        .try_into()
                        .map_err(|_| ExecError::Backend {
                            context: node.name.clone(),
                            detail: "delta_net valid_rows out of bounds".to_owned(),
                        })?,
                );
                let valid_rows = usize::try_from(raw_valid)
                    .map_err(|_| ExecError::Backend {
                        context: node.name.clone(),
                        detail: format!("delta_net negative valid_rows {raw_valid}"),
                    })?
                    .min(seq);
                let qk_numel = seq * (*num_k_heads) * (*head_dim);
                let v_numel = seq * (*num_v_heads) * (*head_dim);
                let gb_numel = seq * (*num_v_heads);
                let state_numel = (*num_v_heads) * (*head_dim) * (*head_dim);
                let read_vec = |idx: usize, n: usize| -> Result<Vec<f32>, ExecError> {
                    let off = input_slices[idx].1.offset as usize;
                    let dt = input_descs[idx].dtype;
                    let mut out = Vec::with_capacity(n);
                    for i in 0..n {
                        out.push(read_elem_f32(&self.cpu_arena, off, i, dt)?);
                    }
                    Ok(out)
                };
                let q_vec = read_vec(0, qk_numel)?;
                let k_vec = read_vec(1, qk_numel)?;
                let v_vec = read_vec(2, v_numel)?;
                let g_vec = read_vec(3, gb_numel)?;
                let b_vec = read_vec(4, gb_numel)?;
                let mut state_vec = if *has_state_in {
                    read_vec(5, state_numel)?
                } else {
                    vec![0.0_f32; state_numel]
                };
                let spec =
                    DeltaNetSpec::new(*num_k_heads, *num_v_heads, *head_dim, 1).map_err(|e| {
                        ExecError::Backend {
                            context: node.name.clone(),
                            detail: e.to_string(),
                        }
                    })?;
                let batch_in = DeltaNetBatchInputs {
                    q: &q_vec,
                    k: &k_vec,
                    v: &v_vec,
                    g: &g_vec,
                    beta: &b_vec,
                    bucket_rows: seq,
                    mask: RowMask::ValidPrefix(valid_rows),
                };
                let y_vec =
                    delta_net_forward_f32(&mut state_vec, &spec, &batch_in).map_err(|e| {
                        ExecError::Backend {
                            context: node.name.clone(),
                            detail: e.to_string(),
                        }
                    })?;
                let y_off = output_slices[0].1.offset as usize;
                for (i, &val) in y_vec.iter().enumerate() {
                    write_elem_f32(&mut self.cpu_arena, y_off, i, out_desc.dtype, val)?;
                }
                let st_off = output_slices[1].1.offset as usize;
                for (i, &val) in state_vec.iter().enumerate() {
                    write_elem_f32(&mut self.cpu_arena, st_off, i, DType::F32, val)?;
                }
                Ok(())
            }
            OpKind::GdnDecayGate {
                num_v_heads,
                a_log,
                dt_bias,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let decode_vec = |w: &WeightRef| -> Result<Vec<f32>, ExecError> {
                    let bytes = resolve_cpu_weight_slice(
                        &self.cpu_pinned,
                        &self.cpu_staged,
                        w,
                        weight_slot,
                    )?;
                    let dt = match w.encoding {
                        WeightEncoding::F32 => DType::F32,
                        WeightEncoding::Bf16 => DType::Bf16,
                        WeightEncoding::F16 => DType::Fp16,
                        other => {
                            return Err(ExecError::Backend {
                                context: node.name.clone(),
                                detail: format!("gdn_decay_gate unsupported weight {other}"),
                            });
                        }
                    };
                    let mut out = Vec::with_capacity(*num_v_heads);
                    for i in 0..*num_v_heads {
                        out.push(read_elem_f32(bytes, 0, i, dt)?);
                    }
                    Ok(out)
                };
                let a_log_v = decode_vec(a_log)?;
                let dt_bias_v = decode_vec(dt_bias)?;
                for i in 0..numel {
                    let h = i % (*num_v_heads);
                    let alpha = read_elem_f32(&self.cpu_arena, in_off, i, in_desc.dtype)?;
                    let decay = -a_log_v[h].clamp(-20.0, 20.0).exp();
                    let g = decay * stable_softplus_f32(alpha + dt_bias_v[h]);
                    write_elem_f32(&mut self.cpu_arena, out_off, i, out_desc.dtype, g)?;
                }
                Ok(())
            }
            OpKind::Argmax => {
                let in_desc = input_descs[0];
                let vocab = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let mut best_idx: i32 = i32::MAX;
                let mut best_val = f32::NEG_INFINITY;
                for i in 0..vocab {
                    let v = read_elem_f32(&self.cpu_arena, in_off, i, in_desc.dtype)?;
                    if !v.is_nan() && (best_idx == i32::MAX || v > best_val) {
                        best_val = v;
                        best_idx = i as i32;
                    }
                }
                let dst = self
                    .cpu_arena
                    .get_mut(out_off..out_off + 4)
                    .ok_or_else(|| ExecError::Backend {
                        context: node.name.clone(),
                        detail: "argmax output out of arena bounds".to_owned(),
                    })?;
                dst.copy_from_slice(&best_idx.to_le_bytes());
                Ok(())
            }
        }
    }
}

#[inline]
fn exec_sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

#[inline]
fn exec_shift_region_1d(pos: usize, len: usize, sp: usize, sh: usize) -> usize {
    if pos < len - sp {
        0
    } else if pos < len - sh {
        1
    } else {
        2
    }
}

#[inline]
fn exec_bilinear_sample_zero_oob(
    plane: &[f32],
    height: usize,
    width: usize,
    h: f64,
    w: f64,
) -> f64 {
    if !h.is_finite() || !w.is_finite() {
        return 0.0;
    }
    let hf = height as f64;
    let wf = width as f64;
    if h <= -1.0 || h >= hf || w <= -1.0 || w >= wf {
        return 0.0;
    }
    let h_low = h.floor() as isize;
    let w_low = w.floor() as isize;
    let h_high = h_low + 1;
    let w_high = w_low + 1;
    let lh = h - (h_low as f64);
    let lw = w - (w_low as f64);
    let hh = 1.0 - lh;
    let hw = 1.0 - lw;
    let hi = height as isize;
    let wi = width as isize;
    let sample = |r: isize, c: isize| -> f64 {
        if r >= 0 && c >= 0 && r < hi && c < wi {
            f64::from(plane[(r as usize) * width + (c as usize)])
        } else {
            0.0
        }
    };
    (hh * hw) * sample(h_low, w_low)
        + (hh * lw) * sample(h_low, w_high)
        + (lh * hw) * sample(h_high, w_low)
        + (lh * lw) * sample(h_high, w_high)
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

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn launch_cuda_adaln_modulate(
    cuda: &CudaEngineInner,
    dtype: DType,
    norm_kind: NormKind,
    out_ptr: CuDevicePtr,
    x_ptr: CuDevicePtr,
    weight_ptr: Option<CuDevicePtr>,
    bias_ptr: Option<CuDevicePtr>,
    shift_ptr: Option<CuDevicePtr>,
    scale_ptr: CuDevicePtr,
    rows: i64,
    cols: i32,
    rows_per_mod: i64,
    eps: f32,
    stream: crate::cuda_ffi::StreamHandle,
) -> Result<(), Error> {
    match (dtype, norm_kind) {
        (DType::Bf16, NormKind::LayerNorm) => cuda.ops().fused_adaln_layernorm_bf16(
            out_ptr,
            x_ptr,
            weight_ptr,
            bias_ptr,
            shift_ptr,
            Some(scale_ptr),
            rows,
            cols,
            rows_per_mod,
            eps,
            stream,
        ),
        (DType::Fp16, NormKind::LayerNorm) => cuda.ops().fused_adaln_layernorm_f16(
            out_ptr,
            x_ptr,
            weight_ptr,
            bias_ptr,
            shift_ptr,
            Some(scale_ptr),
            rows,
            cols,
            rows_per_mod,
            eps,
            stream,
        ),
        (DType::Bf16, NormKind::RmsNorm) => cuda.ops().fused_adaln_rmsnorm_bf16(
            out_ptr,
            x_ptr,
            weight_ptr,
            shift_ptr,
            Some(scale_ptr),
            rows,
            cols,
            rows_per_mod,
            eps,
            stream,
        ),
        (DType::Fp16, NormKind::RmsNorm) => cuda.ops().fused_adaln_rmsnorm_f16(
            out_ptr,
            x_ptr,
            weight_ptr,
            shift_ptr,
            Some(scale_ptr),
            rows,
            cols,
            rows_per_mod,
            eps,
            stream,
        ),
        (dt, nk) => Err(Error::Unsupported(format!(
            "CUDA AdaLN modulate unsupported dtype {dt} with {nk:?}"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_adaln_modulate_row(
    arena: &[u8],
    in_off: usize,
    in_dt: DType,
    shift: Option<(usize, DType)>,
    scale_off: usize,
    scale_dt: DType,
    x_row: usize,
    mod_row: usize,
    dim: usize,
    norm_kind: NormKind,
    zero_centered: bool,
    eps: f32,
    norm_weight: Option<(&[u8], DType)>,
    norm_bias: Option<(&[u8], DType)>,
    out_row: &mut [f32],
) -> Result<(), ExecError> {
    let (mean, inv_norm) = match norm_kind {
        NormKind::LayerNorm => {
            let mut mean = 0.0_f32;
            for k in 0..dim {
                mean += read_elem_f32(arena, in_off, x_row + k, in_dt)?;
            }
            mean /= dim as f32;
            let mut var = 0.0_f32;
            for k in 0..dim {
                let d = read_elem_f32(arena, in_off, x_row + k, in_dt)? - mean;
                var += d * d;
            }
            (mean, 1.0_f32 / (var / (dim as f32) + eps).sqrt())
        }
        NormKind::RmsNorm => {
            let mut sum_sq = 0.0_f32;
            for k in 0..dim {
                let v = read_elem_f32(arena, in_off, x_row + k, in_dt)?;
                sum_sq += v * v;
            }
            (0.0_f32, 1.0_f32 / (sum_sq / (dim as f32) + eps).sqrt())
        }
    };
    for (k, slot) in out_row.iter_mut().enumerate().take(dim) {
        let d = read_elem_f32(arena, in_off, x_row + k, in_dt)? - mean;
        let mut normed = d * inv_norm;
        if let Some((wb, wdt)) = norm_weight {
            let wv = read_elem_f32(wb, 0, k, wdt)?;
            normed *= if zero_centered { 1.0_f32 + wv } else { wv };
        }
        if let Some((bb, bdt)) = norm_bias {
            normed += read_elem_f32(bb, 0, k, bdt)?;
        }
        let sh = match shift {
            Some((shift_off, shift_dt)) => read_elem_f32(arena, shift_off, mod_row + k, shift_dt)?,
            None => 0.0_f32,
        };
        let sc = read_elem_f32(arena, scale_off, mod_row + k, scale_dt)?;
        *slot = normed * (1.0_f32 + sc) + sh;
    }
    Ok(())
}

#[cfg(test)]
mod compound_ops_tests {
    use super::*;
    use crate::SmArch;
    use crate::author::{MemoryWeightResolver, Net};
    use crate::exec::planner::{HardwareBudget, compile_plan_ladder};

    fn pack_bf16(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        out
    }

    fn unpack_bf16(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(2)
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()
    }

    fn run_cpu_bf16(
        graph: &OpGraph,
        inputs: &[Vec<f32>],
        weights: &[(&str, &str, Vec<f32>)],
    ) -> Vec<f32> {
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let ladder =
            compile_plan_ladder(graph, ExecTarget::CpuRef, &budget).expect("compile_plan_ladder");
        let plan = ladder.primary().expect("tier 0");
        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm90));
        for (slot, key, vals) in weights {
            backend.insert_weight_bf16(*slot, *key, vals);
        }
        let mut in_map = BTreeMap::new();
        for (&val_id, vals) in graph.inputs.iter().zip(inputs.iter()) {
            in_map.insert(val_id, pack_bf16(vals));
        }
        let out = execute_plan(graph, plan, &mut backend, &in_map).expect("execute_plan");
        unpack_bf16(&out.outputs[&graph.outputs[0]])
    }

    #[test]
    fn compound_f32_modulate_preserves_sub_bf16_ulp_scale_and_gate_modes_match_f32() {
        // 1. Modulate F32 `1.0 + scale` precision: in BF16, `1.0` has ULP = 1/128 = 0.0078125,
        //    so naive BF16 `(1 + scale)` collapses `scale = 0.003` to `1.0` (0% modulation).
        //    Evaluating `(1.0f + scale) * norm(x) + shift` in F32 preserves the exact offset.
        let r = MemoryWeightResolver::new();
        let x_desc = TensorDesc::contiguous(vec![1, 1, 4], DType::Bf16);
        let mod_desc = TensorDesc::contiguous(vec![1, 1, 4], DType::Bf16);
        let g_mod = Net::record(
            &[
                ("x", x_desc.clone()),
                ("shift", mod_desc.clone()),
                ("scale", mod_desc.clone()),
            ],
            &r,
            |net, ins| net.modulate(ins[0], ins[1], ins[2], 1e-6, NormKind::RmsNorm),
        )
        .unwrap();
        let scale_bf16 = bf16_bits_to_f32(f32_to_bf16_bits(0.003));
        assert_eq!(
            bf16_bits_to_f32(f32_to_bf16_bits(1.0_f32 + scale_bf16)),
            1.0_f32,
            "sanity: naive BF16 1+scale must quantize away 0.003"
        );
        let out_mod = run_cpu_bf16(&g_mod, &[vec![1.0; 4], vec![-1.0; 4], vec![0.003; 4]], &[]);
        for &v in &out_mod {
            assert!(
                (v - scale_bf16).abs() < 1e-4,
                "F32 modulate lost sub-ULP scale: got {v}, expected ~{scale_bf16}"
            );
        }

        // 2. GateResidual F32 gate activations (Linear, Tanh, Sigmoid).
        let x_vals = vec![1.0_f32, -2.0, 0.5, 3.0];
        let y_vals = vec![2.0_f32, 4.0, -1.5, 0.25];
        let g_vals = vec![0.35_f32, -0.75, 1.25, 0.01];
        for mode in [GateMode::Linear, GateMode::Tanh, GateMode::Sigmoid] {
            let g_gate = Net::record(
                &[
                    ("x", x_desc.clone()),
                    ("y", x_desc.clone()),
                    ("gate", mod_desc.clone()),
                ],
                &r,
                |net, ins| net.gate_residual(ins[0], ins[1], ins[2], mode),
            )
            .unwrap();
            let got = run_cpu_bf16(
                &g_gate,
                &[x_vals.clone(), y_vals.clone(), g_vals.clone()],
                &[],
            );
            for i in 0..4 {
                let xv = bf16_bits_to_f32(f32_to_bf16_bits(x_vals[i]));
                let yv = bf16_bits_to_f32(f32_to_bf16_bits(y_vals[i]));
                let gv = bf16_bits_to_f32(f32_to_bf16_bits(g_vals[i]));
                let eff = match mode {
                    GateMode::Linear => gv,
                    GateMode::Tanh => gv.tanh(),
                    GateMode::Sigmoid => (1.0 / (1.0 + (-f64::from(gv)).exp())) as f32,
                };
                let expected = bf16_bits_to_f32(f32_to_bf16_bits(xv + eff * yv));
                assert!(
                    (got[i] - expected).abs() <= 1e-6,
                    "GateResidual({mode:?}) lane {i}: got {}, expected {expected}",
                    got[i]
                );
            }
        }

        // 3. General N-D Pad + UpsampleNearest2x.
        let img_desc = TensorDesc::contiguous(vec![1, 1, 2, 2], DType::Bf16);
        let g_vis = Net::record(&[("x", img_desc)], &r, |net, ins| {
            let up = net.upsample_nearest_2x(ins[0])?;
            net.pad(up, &[(0, 0), (0, 0), (1, 0), (0, 1)])
        })
        .unwrap();
        let out_vis = run_cpu_bf16(&g_vis, &[vec![1.0, 2.0, 3.0, 4.0]], &[]);
        #[rustfmt::skip]
        let expected_vis = vec![
            0.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 1.0, 2.0, 2.0, 0.0,
            1.0, 1.0, 2.0, 2.0, 0.0,
            3.0, 3.0, 4.0, 4.0, 0.0,
            3.0, 3.0, 4.0, 4.0, 0.0,
        ];
        assert_eq!(out_vis, expected_vis);
    }

    #[test]
    fn mixed_f32_modulate_gate_quick_gelu_clamp_and_uneven_sp_masking() {
        use crate::exec::graph::{
            AttentionParams, CanonicalF32, GraphBuilder, PrecisionReq, UlyssesAttnMeta,
        };

        fn pack_f32(vals: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }

        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };

        // 1. Mixed F32 shift/scale/gate with BF16 x: `g = ±0.003` and `scale = 1e-4` survive exact.
        let mut b = GraphBuilder::new();
        let x = b.input("x", TensorDesc::contiguous(vec![1, 1, 4], DType::Bf16));
        let scale = b.input("scale", TensorDesc::contiguous(vec![1, 4], DType::F32));
        let gate = b.input("gate", TensorDesc::contiguous(vec![1], DType::F32));
        let m = b.push_op(
            "mod_noshift",
            OpKind::Modulate {
                eps: CanonicalF32::new(1e-6),
                norm_kind: NormKind::RmsNorm,
                zero_centered: false,
                weight: None,
                bias: None,
            },
            vec![x, scale],
            vec![(
                "mod_noshift.out".to_owned(),
                TensorDesc::contiguous(vec![1, 1, 4], DType::Bf16),
            )],
            PrecisionReq::exact_dense(),
            &[],
            &[],
        )[0];
        let y_g = b.push_op(
            "gate_scalar_f32",
            OpKind::GateResidual {
                mode: GateMode::Tanh,
            },
            vec![x, m, gate],
            vec![(
                "gate_scalar_f32.out".to_owned(),
                TensorDesc::contiguous(vec![1, 1, 4], DType::Bf16),
            )],
            PrecisionReq::exact_dense(),
            &[],
            &[],
        )[0];
        b.mark_output(y_g);
        let g = b.finish().unwrap();
        let plan = compile_plan_ladder(&g, ExecTarget::CpuRef, &budget)
            .unwrap()
            .primary()
            .unwrap()
            .clone();
        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm90));
        let mut ins = BTreeMap::new();
        ins.insert(x, pack_bf16(&[1.0; 4]));
        ins.insert(scale, pack_f32(&[0.05; 4]));
        ins.insert(gate, pack_f32(&[0.003]));
        let out = execute_plan(&g, &plan, &mut backend, &ins).unwrap();
        let got = unpack_bf16(&out.outputs[&y_g]);
        let expected = bf16_bits_to_f32(f32_to_bf16_bits(1.0 + 0.003_f32.tanh() * 1.05));
        for &v in &got {
            assert!((v - expected).abs() <= 1e-5, "got {v}, expected {expected}");
        }

        // 2. QuickGelu BF16 bit-exact: 0.8125 -> 0.6484375.
        let mut bq = GraphBuilder::new();
        let xq = bq.input("x", TensorDesc::contiguous(vec![1], DType::Bf16));
        let yq = bq.push_op(
            "qg",
            OpKind::QuickGelu,
            vec![xq],
            vec![(
                "qg.out".to_owned(),
                TensorDesc::contiguous(vec![1], DType::Bf16),
            )],
            PrecisionReq::exact_dense(),
            &[],
            &[],
        )[0];
        bq.mark_output(yq);
        let gq = bq.finish().unwrap();
        let got_qg = run_cpu_bf16(&gq, &[vec![0.8125]], &[]);
        assert_eq!(got_qg, vec![0.6484375]);

        // 3. Native Clamp preserves BF16 1/512 bit-exact (unlike relu(x+1)-1).
        let mut bc = GraphBuilder::new();
        let xc = bc.input("x", TensorDesc::contiguous(vec![3], DType::Bf16));
        let yc = bc.push_op(
            "cl",
            OpKind::Elementwise(ElementwiseOp::Clamp {
                min: CanonicalF32::new(-1.0),
                max: CanonicalF32::new(1.0),
            }),
            vec![xc],
            vec![(
                "cl.out".to_owned(),
                TensorDesc::contiguous(vec![3], DType::Bf16),
            )],
            PrecisionReq::exact_dense(),
            &[],
            &[],
        )[0];
        bc.mark_output(yc);
        let gc = bc.finish().unwrap();
        let tiny = 1.0_f32 / 512.0;
        let got_cl = run_cpu_bf16(&gc, &[vec![tiny, -2.5, 3.0]], &[]);
        assert_eq!(got_cl, vec![tiny, -1.0, 1.0]);

        // 4. Uneven shard key masking: padded key slot with huge value 1e4 never leaks into softmax.
        let params = AttentionParams {
            heads: 1,
            kv_heads: 1,
            head_dim: 2,
            mask: AttentionMask::Dense,
            scale: None,
        };
        let mut b_ref = GraphBuilder::new();
        let q3 = b_ref.input("q", TensorDesc::contiguous(vec![1, 3, 1, 2], DType::F32));
        let k3 = b_ref.input("k", TensorDesc::contiguous(vec![1, 3, 1, 2], DType::F32));
        let v3 = b_ref.input("v", TensorDesc::contiguous(vec![1, 3, 1, 2], DType::F32));
        let o3 = b_ref.attention(
            "ref",
            q3,
            k3,
            v3,
            params.clone(),
            PrecisionReq::exact_dense(),
            &[],
            &[],
        );
        b_ref.mark_output(o3);
        let g_ref = b_ref.finish().unwrap();

        let mut b_pad = GraphBuilder::new();
        let q4 = b_pad.input("q", TensorDesc::contiguous(vec![1, 4, 1, 2], DType::F32));
        let k4 = b_pad.input("k", TensorDesc::contiguous(vec![1, 4, 1, 2], DType::F32));
        let v4 = b_pad.input("v", TensorDesc::contiguous(vec![1, 4, 1, 2], DType::F32));
        let o4 = b_pad.attention(
            "pad",
            q4,
            k4,
            v4,
            params,
            PrecisionReq::exact_dense(),
            &[],
            &[],
        );
        let nid = b_pad.last_node_id().unwrap();
        b_pad.set_node_ulysses_meta(
            nid,
            UlyssesAttnMeta {
                global_seq_q: 3,
                global_seq_kv: 3,
            },
        );
        b_pad.mark_output(o4);
        let g_pad = b_pad.finish().unwrap();

        let q_valid = vec![1.0_f32, 0.0, 0.0, 1.0, 0.5, 0.5];
        let k_valid = vec![1.0_f32, 0.0, 0.0, 1.0, -0.5, 0.5];
        let v_valid = vec![10.0_f32, 20.0, 30.0, 40.0, 50.0, 60.0];
        let mut q_p = q_valid.clone();
        q_p.extend_from_slice(&[999.0, 999.0]);
        let mut k_p = k_valid.clone();
        k_p.extend_from_slice(&[1e4, 1e4]);
        let mut v_p = v_valid.clone();
        v_p.extend_from_slice(&[-1e4, 1e4]);

        let plan_ref = compile_plan_ladder(&g_ref, ExecTarget::CpuRef, &budget)
            .unwrap()
            .primary()
            .unwrap()
            .clone();
        let plan_pad = compile_plan_ladder(&g_pad, ExecTarget::CpuRef, &budget)
            .unwrap()
            .primary()
            .unwrap()
            .clone();
        let mut be = LiveExecBackend::new(Engine::cpu(SmArch::Sm90));
        let out_ref = execute_plan(
            &g_ref,
            &plan_ref,
            &mut be,
            &BTreeMap::from([
                (q3, pack_f32(&q_valid)),
                (k3, pack_f32(&k_valid)),
                (v3, pack_f32(&v_valid)),
            ]),
        )
        .unwrap();
        let out_pad = execute_plan(
            &g_pad,
            &plan_pad,
            &mut be,
            &BTreeMap::from([
                (q4, pack_f32(&q_p)),
                (k4, pack_f32(&k_p)),
                (v4, pack_f32(&v_p)),
            ]),
        )
        .unwrap();
        assert_eq!(
            &out_pad.outputs[&o4][..out_ref.outputs[&o3].len()],
            out_ref.outputs[&o3].as_slice(),
            "padded key/value tail leaked into softmax"
        );

        // 5. Topology mismatch refusal: distributed graph on single-rank backend refused before Ready.
        let mut b_dist = GraphBuilder::new();
        b_dist.set_ulysses_rank(UlyssesRankConfig::new(0, 2).unwrap());
        let qd = b_dist.input("q", TensorDesc::contiguous(vec![1, 2, 2, 4], DType::Bf16));
        let kd = b_dist.input("k", TensorDesc::contiguous(vec![1, 2, 2, 4], DType::Bf16));
        let vd = b_dist.input("v", TensorDesc::contiguous(vec![1, 2, 2, 4], DType::Bf16));
        let od = b_dist.attention_sequence_parallel(
            "sp",
            qd,
            kd,
            vd,
            AttentionParams {
                heads: 2,
                kv_heads: 2,
                head_dim: 4,
                mask: AttentionMask::Dense,
                scale: None,
            },
            PrecisionReq::exact_dense(),
            &[],
            &[],
        );
        b_dist.mark_output(od);
        let g_dist = b_dist.finish().unwrap();
        let err = be
            .resolve_ulysses_topology(&g_dist)
            .expect_err("distributed graph must refuse single-rank backend");
        assert!(
            err.to_string()
                .contains("distributed graph requires Ulysses rank 0/2")
        );
    }
}

#[cfg(test)]
mod cr444_runtime_safety_tests {
    use super::*;
    use crate::SmArch;
    use crate::author::{CheckpointWeightStore, MemoryWeightResolver, Net, compile_plan_for};
    use crate::exec::graph::{GraphBuilder, PrecisionReq};
    use crate::exec::planner::compile_plan_ladder;

    struct LegacyUnverifiedSource;
    impl WeightByteSource for LegacyUnverifiedSource {
        fn load_weight_bytes(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError> {
            Err(ExecError::MissingWeight {
                slot: slot.to_owned(),
                key: key.to_owned(),
            })
        }
    }

    #[test]
    fn encoded_weights_require_declared_packed_source_at_plan_and_prepare() {
        let mut r = MemoryWeightResolver::new();
        r.insert("model", "proj.weight", 256, WeightEncoding::Int8);
        let x = TensorDesc::contiguous(vec![1, 16], DType::Bf16);
        let g_int8 = Net::record(&[("x", x)], &r, |net, xs| net.linear("proj", xs[0], 16)).unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 64 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };

        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        backend.bind_weight_source(Arc::new(LegacyUnverifiedSource));
        let plan_err = compile_plan_for(&g_int8, &backend, &budget)
            .expect_err("legacy unverified source must be refused for Int8 weights at plan time");
        assert!(matches!(plan_err, PlanError::InvalidGraph(_)));

        // Defense-in-depth at `prepare()` even if a precompiled plan bypasses `compile_plan_for`.
        let mut rf = MemoryWeightResolver::new();
        rf.insert_f32("model", "proj.weight", [4, 4]).unwrap();
        let gf = Net::record(
            &[("x", TensorDesc::contiguous(vec![1, 4], DType::F32))],
            &rf,
            |net, xs| net.linear("proj", xs[0], 4),
        )
        .unwrap();
        let plan = compile_plan_ladder(&gf, ExecTarget::CpuRef, &budget)
            .unwrap()
            .plans
            .remove(0);
        let mut gf_int8 = gf.clone();
        gf_int8.pinned_weights[0].encoding = WeightEncoding::Int8;
        let prep_err = backend
            .prepare(&gf_int8, &plan)
            .expect_err("legacy unverified source must be refused for Int8 weights at prepare()");
        assert!(matches!(prep_err, ExecError::Unsupported { .. }));

        // CheckpointWeightStore declares canonical packed-layout support and passes validation.
        let store = Arc::new(CheckpointWeightStore::new());
        backend.bind_weight_source(store);
        backend
            .validate_weight_sources(&g_int8)
            .expect("CheckpointWeightStore declares packed Int8/Fp8/NvFp4 support");
    }

    #[test]
    fn surviving_device_outputs_accounted_before_ready_and_activation_striped_refuses_device_io() {
        // 1. Surviving device output bytes are enforced against `oom_limit_bytes` BEFORE Ready,
        //    and within-budget execution completes with 0 unplanned allocations.
        let desc = TensorDesc::contiguous([1, 4], DType::F32);
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", desc.clone());
        let y = gb.push_op(
            "add",
            OpKind::Elementwise(ElementwiseOp::Add),
            vec![x, x],
            vec![("y".to_owned(), desc.clone())],
            PrecisionReq::exact_dense(),
            &[],
            &[],
        )[0];
        gb.mark_output(y);
        let g = gb.finish().unwrap();
        let plan = compile_plan_ladder(
            &g,
            ExecTarget::CpuRef,
            &HardwareBudget {
                usable_vram_bytes: 64 << 20,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 1,
                block_compute_ms_hint: 1.0,
            },
        )
        .unwrap()
        .plans
        .remove(0);

        let surviving = CompiledPlan::surviving_output_bytes(&g, [y]);
        assert!(surviving >= 256);
        let tight_cfg = LiveBackendConfig {
            enable_cuda_graphs: false,
            oom_limit_bytes: Some(plan.peak_total_vram_bytes),
        };
        let mut be = LiveExecBackend::with_config(Engine::cpu(SmArch::Sm120), tight_cfg);
        let host_in = vec![0u8; 16];
        let ins = BTreeMap::from([(x, ExecInput::Host(&host_in))]);
        let dev_out = BTreeMap::from([(y, ExecOutputBinding::Device)]);
        let oom = be
            .execute_plan_with_bindings(&g, &plan, &ins, &dev_out)
            .expect_err("surviving device output bytes must trigger OOM before Ready");
        assert!(matches!(oom, ExecError::OutOfMemory { .. }));

        be.config_mut().oom_limit_bytes = Some(plan.peak_vram_with_surviving_outputs(&g, [y]));
        let ok = be
            .execute_plan_with_bindings(&g, &plan, &ins, &dev_out)
            .expect("within-budget surviving device output must succeed");
        assert_eq!(ok.allocations_during_run, 0);

        // 2. ActivationStriped refuses device inputs and device outputs with ExecError::Unsupported.
        let big_desc = TensorDesc::contiguous(vec![2050, 512], DType::F32);
        let mut gb_t = GraphBuilder::new();
        let bx = gb_t.input("bx", big_desc.clone());
        let b1 = gb_t.rms_norm("b_rms", bx, 1e-6, None, PrecisionReq::strict_f32());
        let b2 = gb_t.push_op(
            "b_add",
            OpKind::Elementwise(ElementwiseOp::Add),
            vec![b1, bx],
            vec![("b_out".to_owned(), big_desc.clone())],
            PrecisionReq::strict_f32(),
            &[],
            &[],
        )[0];
        gb_t.mark_output(b2);
        let g_t = gb_t.finish().unwrap();
        let ladder_t = compile_plan_ladder(
            &g_t,
            ExecTarget::CpuRef,
            &HardwareBudget {
                usable_vram_bytes: 64 << 20,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 1,
                block_compute_ms_hint: 5.0,
            },
        )
        .unwrap();
        let tiled = ladder_t
            .plans
            .iter()
            .find(|p| matches!(p.residency_mode, ResidencyMode::ActivationStriped { .. }))
            .expect("ActivationStriped rung");

        let mut be_t = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        let host_big = vec![0u8; 2050 * 512 * 4];
        let dev_big = be_t.import_tensor(big_desc, &host_big).unwrap();
        let err_in = be_t
            .execute_plan_with_bindings(
                &g_t,
                tiled,
                &BTreeMap::from([(bx, ExecInput::Device(dev_big))]),
                &BTreeMap::new(),
            )
            .expect_err("ActivationStriped must refuse ExecInput::Device");
        assert!(matches!(err_in, ExecError::Unsupported { .. }));
        let err_out = be_t
            .execute_plan_with_bindings(
                &g_t,
                tiled,
                &BTreeMap::from([(bx, ExecInput::Host(&host_big))]),
                &BTreeMap::from([(b2, ExecOutputBinding::Device)]),
            )
            .expect_err("ActivationStriped must refuse ExecOutputBinding::Device");
        assert!(matches!(err_out, ExecError::Unsupported { .. }));
    }

    /// L1: `LiveExecBackend` remembers declined captures per `(plan_layout_digest, segment_idx)`
    /// without re-recording on subsequent steps, and `OomStepDownRunner::run` defaults to eager.
    #[test]
    fn declined_capture_is_remembered_and_step_down_runner_defaults_eager() {
        let mut be = LiveExecBackend::with_config(
            Engine::cpu(SmArch::Sm120),
            LiveBackendConfig {
                enable_cuda_graphs: true,
                oom_limit_bytes: None,
            },
        );
        let digest = [0xABu8; 32];
        let mut record_attempts = 0usize;
        let mut eager_runs = 0usize;
        // Whole-plan capture declines once, then skips recording on step 2+.
        assert!(
            !be.attempt_capture_or_remember_declined(
                digest,
                None,
                || {
                    record_attempts += 1;
                    Ok(false)
                },
                || {
                    eager_runs += 1;
                    Ok(())
                },
            )
            .unwrap()
        );
        assert_eq!(record_attempts, 1);
        assert_eq!(eager_runs, 1);
        assert_eq!(be.declined_capture_count(), 1);
        assert!(
            !be.attempt_capture_or_remember_declined(
                digest,
                None,
                || {
                    record_attempts += 1;
                    Ok(true)
                },
                || {
                    eager_runs += 1;
                    Ok(())
                },
            )
            .unwrap()
        );
        assert_eq!(
            record_attempts, 1,
            "declined whole-plan capture must NOT be re-recorded on step 2"
        );
        assert_eq!(eager_runs, 2);

        // Per-segment graphlet capture remembers `(digest, Some(seg_idx))` independently.
        assert!(
            !be.attempt_capture_or_remember_declined(
                digest,
                Some(0),
                || {
                    record_attempts += 1;
                    Ok(false)
                },
                || {
                    eager_runs += 1;
                    Ok(())
                },
            )
            .unwrap()
        );
        assert!(
            be.attempt_capture_or_remember_declined(
                digest,
                Some(1),
                || {
                    record_attempts += 1;
                    Ok(true)
                },
                || {
                    eager_runs += 1;
                    Ok(())
                },
            )
            .unwrap()
        );
        assert!(
            !be.attempt_capture_or_remember_declined(
                digest,
                Some(0),
                || {
                    record_attempts += 1;
                    Ok(true)
                },
                || {
                    eager_runs += 1;
                    Ok(())
                },
            )
            .unwrap()
        );
        assert_eq!(
            record_attempts, 3,
            "declined graphlet seg 0 must NOT re-record while seg 1 remains capturable"
        );
        assert_eq!(eager_runs, 4);

        // Drain clears remembered declines so a fresh allocation layout may re-try capture.
        be.drain_ephemeral_keep_pinned();
        assert_eq!(be.declined_capture_count(), 0);

        // `OomStepDownRunner::default().run(...)` defaults to eager (`allow_graph_capture == false`).
        let desc = TensorDesc::contiguous([1, 4], DType::F32);
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", desc.clone());
        let y = gb.push_op(
            "add",
            OpKind::Elementwise(ElementwiseOp::Add),
            vec![x, x],
            vec![("y".to_owned(), desc)],
            PrecisionReq::exact_dense(),
            &[],
            &[],
        )[0];
        gb.mark_output(y);
        let g = gb.finish().unwrap();
        let ladder = compile_plan_ladder(
            &g,
            ExecTarget::CpuRef,
            &HardwareBudget {
                usable_vram_bytes: 64 << 20,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 1,
                block_compute_ms_hint: 1.0,
            },
        )
        .unwrap();
        let runner = crate::exec::OomStepDownRunner::default();
        assert!(!runner.allow_graph_capture);
        let ins = BTreeMap::from([(x, vec![0u8; 16])]);
        let (out, _receipt) = runner.run_host(&g, &ladder, &mut be, &ins).unwrap();
        assert_eq!(out.allocations_during_run, 0);
        assert_eq!(be.stats().cuda_graph_captures, 0);
        assert_eq!(be.stats().cuda_graphlet_captures, 0);
    }

    /// Q1 Option-B: persistent request tensors exceeding `oom_limit_bytes` move automatically
    /// into the planner-owned, `PinnedHostBudget`-charged host-RAM tier before Ready, stream
    /// cleanly as graph inputs with 0 unplanned allocations, and obey host-RAM budget exhaustion.
    #[test]
    fn planner_host_ram_tier_evicts_oversized_persistent_inputs_and_streams_zero_alloc() {
        let desc = TensorDesc::contiguous([1, 16], DType::F32); // 64 bytes
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", desc.clone());
        let y = gb.push_op(
            "add",
            OpKind::Elementwise(ElementwiseOp::Add),
            vec![x, x],
            vec![("y".to_owned(), desc.clone())],
            PrecisionReq::exact_dense(),
            &[],
            &[],
        )[0];
        gb.mark_output(y);
        let g = gb.finish().unwrap();
        let plan = compile_plan_ladder(
            &g,
            ExecTarget::CpuRef,
            &HardwareBudget {
                usable_vram_bytes: 64 << 20,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 1,
                block_compute_ms_hint: 1.0,
            },
        )
        .unwrap()
        .plans
        .remove(0);

        // Cap GPU memory tightly to `plan.peak_total_vram_bytes + 64` so 2 resident 64B tensors
        // (128B) + plan VRAM exceed the cap while plan VRAM + 0 surviving fits.
        let mut be = LiveExecBackend::with_config(
            Engine::cpu(SmArch::Sm120),
            LiveBackendConfig {
                enable_cuda_graphs: false,
                oom_limit_bytes: Some(plan.peak_total_vram_bytes + 64),
            },
        );
        be.set_host_ram_tier_budget(varena::PinnedHostBudget::with_limit(256));

        let vals_a: Vec<u8> = (0..16)
            .flat_map(|i| (i as f32 + 1.0).to_le_bytes())
            .collect();
        let vals_b: Vec<u8> = (0..16)
            .flat_map(|i| (i as f32 + 10.0).to_le_bytes())
            .collect();
        let h_a = be.import_tensor(desc.clone(), &vals_a).unwrap();
        let h_b = be.import_tensor(desc.clone(), &vals_b).unwrap();

        // Running with `h_a` must evict at least 64B to HostRamTier before Ready and still produce
        // exact `2 * h_a` with 0 post-Ready allocations!
        let out = be
            .execute_plan_with_bindings(
                &g,
                &plan,
                &BTreeMap::from([(x, ExecInput::Device(h_a))]),
                &BTreeMap::new(),
            )
            .expect("host-RAM tier eviction must prevent persistent-tensor OOM");
        assert_eq!(out.allocations_during_run, 0);
        assert!(be.stats().host_ram_evictions_total >= 1);
        assert!(be.stats().host_ram_tier_bytes >= 64);
        let got: Vec<f32> = out.host_outputs[&y]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let expected: Vec<f32> = (0..16).map(|i| 2.0 * (i as f32 + 1.0)).collect();
        assert_eq!(got, expected);

        // A single persistent tensor larger than the GPU cap imports directly to HostRamTier,
        // and fails loudly with OOM if it ALSO exceeds the PinnedHostBudget.
        be.set_host_ram_tier_budget(varena::PinnedHostBudget::with_limit(32));
        let big_elems = ((plan.peak_total_vram_bytes as usize + 4096) / 4).max(2048);
        let big_desc = TensorDesc::contiguous([1, big_elems], DType::F32);
        let err = be
            .import_tensor(big_desc, &vec![0u8; big_elems * 4])
            .expect_err("exceeding PinnedHostBudget must refuse cleanly");
        assert!(matches!(err, ExecError::OutOfMemory { .. }));
        let _ = h_b;
    }

    #[test]
    fn attention_padded_batch_size_2_matches_unpadded_reference_on_both_rows() {
        use crate::exec::graph::{AttentionParams, UlyssesAttnMeta};
        let (batch, phys_sq, valid_sq, phys_sk, valid_sk, heads, hd) = (2, 7, 4, 8, 5, 2, 4);
        let q_pad_desc = TensorDesc::new(vec![batch, phys_sq, heads, hd], DType::F32, Layout::Bshd);
        let k_pad_desc = TensorDesc::new(vec![batch, phys_sk, heads, hd], DType::F32, Layout::Bshd);
        let q_ref_desc =
            TensorDesc::new(vec![batch, valid_sq, heads, hd], DType::F32, Layout::Bshd);
        let k_ref_desc =
            TensorDesc::new(vec![batch, valid_sk, heads, hd], DType::F32, Layout::Bshd);

        let mut q_pad = vec![99.0_f32; batch * phys_sq * heads * hd];
        let mut k_pad = vec![-77.0_f32; batch * phys_sk * heads * hd];
        let mut v_pad = vec![55.0_f32; batch * phys_sk * heads * hd];
        let mut q_ref = vec![0.0_f32; batch * valid_sq * heads * hd];
        let mut k_ref = vec![0.0_f32; batch * valid_sk * heads * hd];
        let mut v_ref = vec![0.0_f32; batch * valid_sk * heads * hd];

        for b in 0..batch {
            for s in 0..valid_sq {
                for h in 0..heads {
                    for d in 0..hd {
                        let val = ((b * 100 + s * 13 + h * 7 + d) as f32) * 0.05 - 0.5;
                        q_pad[((b * phys_sq + s) * heads + h) * hd + d] = val;
                        q_ref[((b * valid_sq + s) * heads + h) * hd + d] = val;
                    }
                }
            }
            for s in 0..valid_sk {
                for h in 0..heads {
                    for d in 0..hd {
                        let kv = ((b * 200 + s * 11 + h * 5 + d) as f32) * 0.04 - 0.4;
                        let vv = ((b * 300 + s * 17 + h * 3 + d) as f32) * 0.03 + 0.1;
                        k_pad[((b * phys_sk + s) * heads + h) * hd + d] = kv;
                        v_pad[((b * phys_sk + s) * heads + h) * hd + d] = vv;
                        k_ref[((b * valid_sk + s) * heads + h) * hd + d] = kv;
                        v_ref[((b * valid_sk + s) * heads + h) * hd + d] = vv;
                    }
                }
            }
        }
        let to_bytes =
            |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let from_bytes = |bs: &[u8]| -> Vec<f32> {
            bs.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let params = AttentionParams {
            heads,
            kv_heads: heads,
            head_dim: hd,
            mask: AttentionMask::Dense,
            scale: None,
        };
        let budget = HardwareBudget {
            usable_vram_bytes: 64 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };

        // Padded graph with UlyssesAttnMeta carrying valid_sq / valid_sk.
        let mut g_pad_b = GraphBuilder::new();
        let qp = g_pad_b.input("q", q_pad_desc.clone());
        let kp = g_pad_b.input("k", k_pad_desc.clone());
        let vp = g_pad_b.input("v", k_pad_desc.clone());
        let op = g_pad_b.push_op(
            "attn_pad",
            OpKind::Attention(params.clone()),
            vec![qp, kp, vp],
            vec![("out".to_owned(), q_pad_desc.clone())],
            PrecisionReq::exact_dense(),
            &[],
            &[],
        )[0];
        g_pad_b.mark_output(op);
        let mut g_pad = g_pad_b.finish().unwrap();
        g_pad.nodes[0].ulysses_meta = Some(UlyssesAttnMeta {
            global_seq_q: valid_sq,
            global_seq_kv: valid_sk,
        });

        // Unpadded reference graph.
        let mut g_ref_b = GraphBuilder::new();
        let qr = g_ref_b.input("q", q_ref_desc.clone());
        let kr = g_ref_b.input("k", k_ref_desc.clone());
        let vr = g_ref_b.input("v", k_ref_desc.clone());
        let or = g_ref_b.push_op(
            "attn_ref",
            OpKind::Attention(params),
            vec![qr, kr, vr],
            vec![("out".to_owned(), q_ref_desc)],
            PrecisionReq::exact_dense(),
            &[],
            &[],
        )[0];
        g_ref_b.mark_output(or);
        let g_ref = g_ref_b.finish().unwrap();

        let p_pad = compile_plan_ladder(&g_pad, ExecTarget::CpuRef, &budget)
            .unwrap()
            .plans
            .remove(0);
        let p_ref = compile_plan_ladder(&g_ref, ExecTarget::CpuRef, &budget)
            .unwrap()
            .plans
            .remove(0);

        let mut be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        let (qb, kb, vb) = (to_bytes(&q_pad), to_bytes(&k_pad), to_bytes(&v_pad));
        let out_pad = from_bytes(
            &execute_plan(
                &g_pad,
                &p_pad,
                &mut be,
                &BTreeMap::from([(qp, qb), (kp, kb), (vp, vb)]),
            )
            .unwrap()
            .outputs[&op],
        );
        let (qrb, krb, vrb) = (to_bytes(&q_ref), to_bytes(&k_ref), to_bytes(&v_ref));
        let out_ref = from_bytes(
            &execute_plan(
                &g_ref,
                &p_ref,
                &mut be,
                &BTreeMap::from([(qr, qrb), (kr, krb), (vr, vrb)]),
            )
            .unwrap()
            .outputs[&or],
        );

        for b in 0..batch {
            for s in 0..valid_sq {
                for h in 0..heads {
                    for d in 0..hd {
                        let got = out_pad[((b * phys_sq + s) * heads + h) * hd + d];
                        let exp = out_ref[((b * valid_sq + s) * heads + h) * hd + d];
                        assert!(
                            (got - exp).abs() < 1e-5,
                            "batch={b} s={s} h={h} d={d}: padded={got} != ref={exp}"
                        );
                    }
                }
            }
            for s in valid_sq..phys_sq {
                for h in 0..heads {
                    for d in 0..hd {
                        let pad_v = out_pad[((b * phys_sq + s) * heads + h) * hd + d];
                        assert_eq!(pad_v, 0.0, "padded output slot must be zeroed");
                    }
                }
            }
        }
    }

    #[test]
    fn masked_attention_segment_kinds_key_len_and_biases_exact() {
        use crate::exec::graph::{AttentionParams, AttnExtraMeta};
        let to_bytes =
            |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let from_bytes = |bs: &[u8]| -> Vec<f32> {
            bs.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let budget = HardwareBudget {
            usable_vram_bytes: 64 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };

        // 1. Isolated segments: [Isolated(2), Isolated(2)] with identical Q/K and distinct V per token.
        let desc = TensorDesc::new(vec![1, 4, 1, 2], DType::F32, Layout::Bshd);
        let qk = to_bytes(&[1.0_f32; 8]);
        let v = to_bytes(&[
            10.0, 0.0, // seg 0, tok 0
            20.0, 0.0, // seg 0, tok 1
            100.0, 0.0, // seg 1, tok 0
            200.0, 0.0, // seg 1, tok 1
        ]);
        let run_masked = |extra: AttnExtraMeta,
                          mask: AttentionMask,
                          extra_in: Vec<(&str, TensorDesc, Vec<u8>)>|
         -> Vec<f32> {
            let mut gb = GraphBuilder::new();
            let q = gb.input("q", desc.clone());
            let k = gb.input("k", desc.clone());
            let vi = gb.input("v", desc.clone());
            let mut ins = vec![q, k, vi];
            let mut feed = vec![(q, qk.clone()), (k, qk.clone()), (vi, v.clone())];
            for (name, d, bytes) in extra_in {
                let id = gb.input(name, d);
                ins.push(id);
                feed.push((id, bytes));
            }
            let out = gb.push_op(
                "masked_attn",
                OpKind::MaskedAttention {
                    params: AttentionParams {
                        heads: 1,
                        kv_heads: 1,
                        head_dim: 2,
                        mask,
                        scale: Some(crate::exec::CanonicalF32::new(1.0)),
                    },
                    extra,
                },
                ins,
                vec![("out".to_owned(), desc.clone())],
                PrecisionReq::exact_dense().with_sparsity(mask.required_sparsity().mask()),
                &[],
                &[],
            )[0];
            gb.mark_output(out);
            let g = gb.finish().unwrap();
            let plan = compile_plan_ladder(&g, ExecTarget::CpuRef, &budget)
                .unwrap()
                .plans
                .remove(0);
            let mut be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
            let feed_map: BTreeMap<ValId, Vec<u8>> = feed.into_iter().collect();
            from_bytes(&execute_plan(&g, &plan, &mut be, &feed_map).unwrap().outputs[&out])
        };

        // Isolated: seg 0 sees avg(10,20)=15, seg 1 sees avg(100,200)=150.
        let iso = run_masked(
            AttnExtraMeta {
                q_segments: vec![(AttnSegKind::Isolated, 2), (AttnSegKind::Isolated, 2)],
                k_segments: vec![(AttnSegKind::Isolated, 2), (AttnSegKind::Isolated, 2)],
                key_len_input: None,
                bias_input: None,
            },
            AttentionMask::Dense,
            vec![],
        );
        assert!((iso[0] - 15.0).abs() < 1e-4 && (iso[2] - 15.0).abs() < 1e-4);
        assert!((iso[4] - 150.0).abs() < 1e-4 && (iso[6] - 150.0).abs() < 1e-4);

        // Causal: tok 0->10, tok 1->15, tok 2->avg(10,20,100), tok 3->avg(10,20,100,200).
        let cau = run_masked(
            AttnExtraMeta {
                q_segments: vec![(AttnSegKind::Causal, 4)],
                k_segments: vec![(AttnSegKind::Causal, 4)],
                key_len_input: None,
                bias_input: None,
            },
            AttentionMask::Dense,
            vec![],
        );
        assert!((cau[0] - 10.0).abs() < 1e-4);
        assert!((cau[2] - 15.0).abs() < 1e-4);
        assert!((cau[4] - (130.0 / 3.0)).abs() < 1e-4);
        assert!((cau[6] - (330.0 / 4.0)).abs() < 1e-4);

        // Block: [Block(2), Block(2)] -> seg 0 sees {0,1}=15, seg 1 sees {0,1,2,3}=82.5.
        let blk = run_masked(
            AttnExtraMeta {
                q_segments: vec![(AttnSegKind::Block, 2), (AttnSegKind::Block, 2)],
                k_segments: vec![(AttnSegKind::Block, 2), (AttnSegKind::Block, 2)],
                key_len_input: None,
                bias_input: None,
            },
            AttentionMask::Dense,
            vec![],
        );
        assert!((blk[0] - 15.0).abs() < 1e-4 && (blk[2] - 15.0).abs() < 1e-4);
        assert!((blk[4] - 82.5).abs() < 1e-4 && (blk[6] - 82.5).abs() < 1e-4);

        // key_len=2 masks out keys 2 and 3 (values 100 and 200) -> all queries see avg(10,20)=15.
        let kl_bytes = 2i64.to_le_bytes().to_vec();
        let kl_out = run_masked(
            AttnExtraMeta {
                q_segments: vec![],
                k_segments: vec![],
                key_len_input: Some(3),
                bias_input: None,
            },
            AttentionMask::Dense,
            vec![(
                "key_len",
                TensorDesc::contiguous(vec![1], DType::I64),
                kl_bytes,
            )],
        );
        for qi in 0..4 {
            assert!(
                (kl_out[qi * 2] - 15.0).abs() < 1e-4,
                "key_len=2 must mask tail keys"
            );
        }

        // key_len=0 produces exact zeros without NaN.
        let kl0 = run_masked(
            AttnExtraMeta {
                q_segments: vec![],
                k_segments: vec![],
                key_len_input: Some(3),
                bias_input: None,
            },
            AttentionMask::Dense,
            vec![(
                "key_len",
                TensorDesc::contiguous(vec![1], DType::I64),
                0i64.to_le_bytes().to_vec(),
            )],
        );
        assert!(
            kl0.iter().all(|&x| x == 0.0),
            "key_len=0 must produce exact 0 without NaN"
        );

        // Bias::Key heavily boosts key 3 (value 200).
        let kb = to_bytes(&[0.0, 0.0, 0.0, 50.0]);
        let key_biased = run_masked(
            AttnExtraMeta {
                q_segments: vec![],
                k_segments: vec![],
                key_len_input: None,
                bias_input: Some((3, AttnBiasKind::Key)),
            },
            AttentionMask::Dense,
            vec![("bias", TensorDesc::contiguous(vec![4], DType::F32), kb)],
        );
        assert!((key_biased[0] - 200.0).abs() < 1e-3);

        // Bias::Segment boosts seg 0 -> seg 1 (+50) and seg 1 -> seg 0 (+50).
        let sb = to_bytes(&[0.0, 50.0, 50.0, 0.0]);
        let seg_biased = run_masked(
            AttnExtraMeta {
                q_segments: vec![(AttnSegKind::Dense, 2), (AttnSegKind::Dense, 2)],
                k_segments: vec![(AttnSegKind::Dense, 2), (AttnSegKind::Dense, 2)],
                key_len_input: None,
                bias_input: Some((3, AttnBiasKind::Segment)),
            },
            AttentionMask::Dense,
            vec![("bias", TensorDesc::contiguous(vec![2, 2], DType::F32), sb)],
        );
        assert!(
            (seg_biased[0] - 150.0).abs() < 1e-3,
            "seg 0 boosted toward seg 1"
        );
        assert!(
            (seg_biased[4] - 15.0).abs() < 1e-3,
            "seg 1 boosted toward seg 0"
        );
    }

    #[test]
    fn ggml_q8_0_and_q4_k_cpu_ref_embedding_rmsnorm_and_linear_parity() {
        use crate::author::{CheckpointWeightStore, Net};
        use crate::exec::planner::compile_plan_ladder;

        // Build deterministic Q8_0 [vocab=4, dim=32] table and Q8_0 [out=4, in=32] linear weight.
        let make_q8_0_row = |scale: f32, seed: i8| -> (Vec<u8>, Vec<f32>) {
            let d_bits = f32_to_f16_bits(scale);
            let d = f16_bits_to_f32(d_bits);
            let mut bytes = Vec::with_capacity(34);
            bytes.extend_from_slice(&d_bits.to_le_bytes());
            let mut vals = Vec::with_capacity(32);
            for j in 0..32usize {
                let q = (((j as i32 * 5 + i32::from(seed) * 13) % 19) - 9) as i8;
                bytes.push(q as u8);
                vals.push(f32::from(q) * d);
            }
            (bytes, vals)
        };

        // Build deterministic Q4_K [out=3, in=256] super-block rows (144 bytes per row).
        let make_q4_k_row = |scale: f32, dmin_scale: f32, seed: u8| -> (Vec<u8>, Vec<f32>) {
            let d_bits = f32_to_f16_bits(scale);
            let dmin_bits = f32_to_f16_bits(dmin_scale);
            let mut blk = vec![0u8; 144];
            blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
            blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
            for i in 0..12 {
                blk[4 + i] = ((i as u8).wrapping_mul(7).wrapping_add(seed.wrapping_mul(3))) & 0x3F;
            }
            for i in 0..128 {
                let lo = ((i as u8).wrapping_add(seed)) & 0x0F;
                let hi = ((i as u8).wrapping_mul(3).wrapping_add(seed + 1)) & 0x0F;
                blk[16 + i] = lo | (hi << 4);
            }
            let mut ref_row = vec![0.0_f32; 256];
            dequantize_ggml_row_f32(WeightEncoding::GgmlQ4K, &blk, 256, &mut ref_row).unwrap();
            (blk, ref_row)
        };

        let mut emb_bytes = Vec::new();
        let mut emb_ref = Vec::new();
        for r in 0..4 {
            let (b, v) = make_q8_0_row(0.05 + 0.01 * r as f32, r as i8 + 1);
            emb_bytes.extend_from_slice(&b);
            emb_ref.push(v);
        }
        let norm_w: Vec<f32> = (0..32).map(|i| 0.8 + 0.02 * i as f32).collect();
        let mut lin_q8_bytes = Vec::new();
        let mut lin_q8_ref = Vec::new();
        for o in 0..4 {
            let (b, v) = make_q8_0_row(0.04 + 0.005 * o as f32, o as i8 - 2);
            lin_q8_bytes.extend_from_slice(&b);
            lin_q8_ref.push(v);
        }
        let bias_f32 = vec![0.25_f32, -0.5, 0.75, 1.0];

        // Mount into a real CheckpointWeightStore (also verifying GgmlQ8_0/Q4K packed-source check).
        let store = Arc::new(CheckpointWeightStore::new());
        store
            .insert_bytes(
                "model",
                "token_embd.weight",
                vec![4, 32],
                WeightEncoding::GgmlQ8_0,
                emb_bytes,
            )
            .unwrap();
        store
            .insert_f32("model", "attn_norm.weight", [32], &norm_w)
            .unwrap();
        store
            .insert_bytes(
                "model",
                "proj.weight",
                vec![4, 32],
                WeightEncoding::GgmlQ8_0,
                lin_q8_bytes,
            )
            .unwrap();
        store
            .insert_f32("model", "proj.bias", [4], &bias_f32)
            .unwrap();

        let ids_desc = TensorDesc::contiguous(vec![1, 3], DType::I32);
        let g = Net::record(&[("ids", ids_desc)], store.as_ref(), |net, xs| {
            let e = net.embedding("token_embd", xs[0])?;
            let n = net.rms_norm_weighted("attn_norm", e, 1e-6)?;
            net.linear_bias("proj", n, 4)
        })
        .unwrap();

        let budget = HardwareBudget {
            usable_vram_bytes: 64 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let plan = compile_plan_ladder(&g, ExecTarget::CpuRef, &budget)
            .unwrap()
            .plans
            .remove(0);
        let kernels: Vec<&str> = plan
            .arena
            .kernel_choices
            .iter()
            .map(|c| c.kernel_id.as_str())
            .collect();
        assert_eq!(
            kernels,
            vec![
                "cpu_ref_ggml_q8_0_embedding",
                "cpu_ref_rms_norm",
                "cpu_ref_ggml_q8_0_linear",
            ]
        );

        let mut be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        be.bind_weight_source(store);
        let token_ids = [2i32, 0, 3];
        let id_bytes: Vec<u8> = token_ids.iter().flat_map(|i| i.to_le_bytes()).collect();
        let out = execute_plan(&g, &plan, &mut be, &BTreeMap::from([(g.inputs[0], id_bytes)]))
            .unwrap();
        let out_bf16 = &out.outputs[&g.outputs[0]];
        let got: Vec<f32> = out_bf16
            .chunks_exact(2)
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        assert_eq!(got.len(), 12);

        // Compute direct BF16-rounded reference matching Embedding(BF16) -> RmsNorm(F32 w -> BF16) -> Linear(Q8_0 + F32 bias -> BF16).
        for (ti, &tok) in token_ids.iter().enumerate() {
            let e_bf16: Vec<f32> = emb_ref[tok as usize]
                .iter()
                .map(|&v| bf16_bits_to_f32(f32_to_bf16_bits(v)))
                .collect();
            let sum_sq: f32 = e_bf16.iter().map(|&v| v * v).sum();
            let inv_rms = 1.0_f32 / (sum_sq / 32.0 + 1e-6_f32).sqrt();
            let n_bf16: Vec<f32> = e_bf16
                .iter()
                .zip(norm_w.iter())
                .map(|(&v, &w)| bf16_bits_to_f32(f32_to_bf16_bits(v * inv_rms * w)))
                .collect();
            for o in 0..4 {
                let dot: f32 = n_bf16
                    .iter()
                    .zip(lin_q8_ref[o].iter())
                    .map(|(&x, &w)| x * w)
                    .sum::<f32>()
                    + bias_f32[o];
                let expect = bf16_bits_to_f32(f32_to_bf16_bits(dot));
                assert!(
                    (got[ti * 4 + o] - expect).abs() <= 1e-5,
                    "Q8_0 tok={ti} out={o}: got {} != expect {expect}",
                    got[ti * 4 + o]
                );
            }
        }

        // Also test Q4_K Linear (M=2, F32 activations + F32 bias) and Q4_K Embedding!
        let mut q4k_bytes = Vec::new();
        let mut q4k_ref = Vec::new();
        for o in 0..3 {
            let (b, v) = make_q4_k_row(0.02 + 0.005 * o as f32, 0.01, o as u8 + 1);
            q4k_bytes.extend_from_slice(&b);
            q4k_ref.push(v);
        }
        let q4k_bias = vec![0.1_f32, -0.2, 0.3];
        let q4_store = Arc::new(CheckpointWeightStore::new());
        q4_store
            .insert_bytes(
                "model",
                "w4k.weight",
                vec![3, 256],
                WeightEncoding::GgmlQ4K,
                q4k_bytes,
            )
            .unwrap();
        q4_store
            .insert_f32("model", "w4k.bias", [3], &q4k_bias)
            .unwrap();
        let x_desc = TensorDesc::contiguous(vec![2, 256], DType::F32);
        let g4 = Net::record(&[("x", x_desc)], q4_store.as_ref(), |net, xs| {
            net.linear_bias("w4k", xs[0], 3)
        })
        .unwrap();
        let p4 = compile_plan_ladder(&g4, ExecTarget::CpuRef, &budget)
            .unwrap()
            .plans
            .remove(0);
        assert_eq!(p4.arena.kernel_choices[0].kernel_id, "cpu_ref_ggml_q4k_linear");
        let mut be4 = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        be4.bind_weight_source(q4_store);
        let x_vals: Vec<f32> = (0..512).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let x_bytes: Vec<u8> = x_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out4 = execute_plan(&g4, &p4, &mut be4, &BTreeMap::from([(g4.inputs[0], x_bytes)]))
            .unwrap();
        let got4: Vec<f32> = out4.outputs[&g4.outputs[0]]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for m in 0..2 {
            for o in 0..3 {
                let expect: f32 = x_vals[m * 256..(m + 1) * 256]
                    .iter()
                    .zip(q4k_ref[o].iter())
                    .map(|(&x, &w)| x * w)
                    .sum::<f32>()
                    + q4k_bias[o];
                assert!(
                    (got4[m * 3 + o] - expect).abs() < 1e-4,
                    "Q4_K m={m} o={o}: got {} != expect {expect}",
                    got4[m * 3 + o]
                );
            }
        }
    }
}
