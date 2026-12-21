//! Execution context, deterministic 256B-aligned bump scratch arena, lexical `Scope`, and
//! O(chunk) VRAM streaming combinator (`strassen::ctx`).
//!
//! Eliminates manual `XxxScratch` structs and raw byte-offset math while guaranteeing
//! bit-identical bump offsets across `begin_step()` replays (100% CUDA Graph safe).

#![forbid(unsafe_code)]

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::kernels::SmArch;
use crate::toolkit::plan::{
    CudaSdpaCaps, DynamicBound, PlannedSdpaBindings, SdpaKernelDesc, SelectedCudaSdpaKernel,
    StepVerificationMode, StepVerificationReport, StepVerifier, VerificationFailure,
    resolve_planned_or_select_cuda_sdpa_kernel,
};
use crate::toolkit::quant_cache::QuantActCache;
use crate::v1::adapter::{AttentionPolicy, LoraSet, QuantPolicy};
use crate::v1::engine::{
    Engine, ProcessGroup, VmmTelemetry, decode_bytes_to_f32, encode_f32_to_bytes,
};
#[cfg(feature = "cuda")]
use crate::v1::graph::CaptureSegmentError;
use crate::v1::graph::{
    ActiveCaptureState, EagerThunk, GraphKey, GraphSegment, StepGraph, StepGraphStats,
    io_tensors_sig,
};
use crate::v1::tensor::{DType, IntoShape, PersistentHandle, StorageRef, Tensor};
use crate::{Error, Result};

/// Alignment of every bump allocation inside [`ScratchArena`] (matches CUDA TMA / vectorized
/// load alignment and `varena` part alignment).
pub const SCRATCH_ALIGN: usize = 256;

/// Default VRAM budget assumption (6 GiB consumer GPU floor) when none is explicitly configured.
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// Default initial scratch slab capacity (64 MiB logical reservation).
pub const DEFAULT_SCRATCH_CAPACITY_BYTES: usize = 64 * 1024 * 1024;

/// Minimum CUDA VMM physical page granularity (2 MiB) used to align scratch arena growth.
pub const SCRATCH_VMM_GRANULARITY_BYTES: usize = 2 * 1024 * 1024;

/// Alignment quantum (32 MiB, an exact multiple of 2 MiB VMM granularity and 256B `SCRATCH_ALIGN`)
/// for large (`>= 32 MiB`) scratch arena growth.
pub const SCRATCH_GROWTH_QUANTUM_BYTES: usize = 32 * 1024 * 1024;

/// Maximum linear headroom cushion (256 MiB) added when growing large scratch arenas, preventing
/// power-of-two doubling cliffs (`4.1 GiB -> 8 GiB`, `8.1 GiB -> 16 GiB`).
pub const SCRATCH_GROWTH_MAX_CUSHION_BYTES: usize = 256 * 1024 * 1024;

/// Compute the next [`ScratchArena`] capacity for `required_bytes` using VMM-granularity alignment
/// and a bounded linear cushion (`+12.5%`, capped at `256 MiB`) instead of power-of-two doubling:
/// - `< 2 MiB`: small power-of-two aligned to 256B so lightweight CPU/audio arenas stay compact.
/// - `2 MiB .. 32 MiB`: `required + max(12.5%, 2 MiB)` aligned up to 2 MiB VMM granularity.
/// - `>= 32 MiB`: `required + min(12.5%, 256 MiB)` aligned up to 32 MiB (`4.1 GiB -> 4.375 GiB`,
///   `8.1 GiB -> 8.375 GiB`, never doubling to `8 GiB` / `16 GiB`).
#[inline]
pub const fn next_scratch_capacity_bytes(required_bytes: usize) -> usize {
    if required_bytes == 0 {
        return 0;
    }
    if required_bytes < SCRATCH_VMM_GRANULARITY_BYTES {
        return match required_bytes.checked_next_power_of_two() {
            Some(v) => match checked_align_up_256(v) {
                Some(a) => a,
                None => match checked_align_up_256(required_bytes) {
                    Some(a) => a,
                    None => required_bytes,
                },
            },
            None => match checked_align_up_256(required_bytes) {
                Some(a) => a,
                None => required_bytes,
            },
        };
    }
    let raw_cushion = required_bytes / 8;
    let (quantum, cushion) = if required_bytes < SCRATCH_GROWTH_QUANTUM_BYTES {
        let c = if raw_cushion < SCRATCH_VMM_GRANULARITY_BYTES {
            SCRATCH_VMM_GRANULARITY_BYTES
        } else {
            raw_cushion
        };
        (SCRATCH_VMM_GRANULARITY_BYTES, c)
    } else {
        let c = if raw_cushion > SCRATCH_GROWTH_MAX_CUSHION_BYTES {
            SCRATCH_GROWTH_MAX_CUSHION_BYTES
        } else {
            raw_cushion
        };
        (SCRATCH_GROWTH_QUANTUM_BYTES, c)
    };
    let Some(with_cushion) = required_bytes.checked_add(cushion) else {
        return match checked_align_up_256(required_bytes) {
            Some(a) => a,
            None => required_bytes,
        };
    };
    let rem = with_cushion % quantum;
    let aligned = if rem == 0 {
        Some(with_cushion)
    } else {
        with_cushion.checked_add(quantum - rem)
    };
    match aligned {
        Some(v) => v,
        None => match checked_align_up_256(required_bytes) {
            Some(a) => a,
            None => required_bytes,
        },
    }
}

static NEXT_ARENA_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_PERSISTENT_ID: AtomicU64 = AtomicU64::new(1);

/// Checked round-up of `bytes` to the next multiple of [`SCRATCH_ALIGN`] (256 bytes).
/// Returns `None` if rounding would overflow `usize`.
#[inline]
pub const fn checked_align_up_256(bytes: usize) -> Option<usize> {
    let mask = SCRATCH_ALIGN - 1;
    match bytes.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Round `bytes` up to the next multiple of [`SCRATCH_ALIGN`] (256 bytes), saturating to
/// the largest 256-byte-aligned `usize` on overflow.
#[inline]
pub const fn align_up_256(bytes: usize) -> usize {
    match checked_align_up_256(bytes) {
        Some(v) => v,
        None => usize::MAX & !(SCRATCH_ALIGN - 1),
    }
}

#[derive(Debug, Clone, Copy)]
struct ScopeFrame {
    epoch: u64,
    mark_bytes: usize,
}

#[derive(Debug)]
struct ScratchState {
    capacity_bytes: usize,
    cursor: usize,
    high_water_bytes: usize,
    frozen: bool,
    step_index: u64,
    next_epoch: u64,
    reset_epoch: u64,
    next_write_version: u64,
    base_write_version: u64,
    write_spans: Vec<(usize, usize, u64)>,
    alloc_count: u64,
    scope_entries: u64,
    frames: Vec<ScopeFrame>,
}

/// Shared live-epoch tracker referenced by scratch-backed [`Tensor`] handles to detect
/// escaped scratch tensors after their owning [`Scope`] or step rewinds.
#[derive(Debug)]
pub(crate) struct ScratchEpochTracker {
    arena_id: u64,
    base_device_ptr: AtomicU64,
    quant_act_cache: QuantActCache,
    state: Mutex<ScratchState>,
}

impl ScratchEpochTracker {
    pub(crate) fn is_epoch_live(&self, epoch: u64) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.frames.iter().any(|f| f.epoch == epoch)
    }

    #[inline]
    pub(crate) fn base_device_ptr(&self) -> u64 {
        self.base_device_ptr.load(Ordering::Acquire)
    }

    pub(crate) fn write_version_for_range(&self, start: usize, end: usize) -> u64 {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.write_spans.iter().filter(|&&(s, e, _)| s < end && start < e).map(|&(_, _, v)| v).fold(st.base_write_version, u64::max)
    }

    pub(crate) fn bump_write_version_range(&self, start: usize, end: usize) -> u64 {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.next_write_version += 1;
        let ver = st.next_write_version;
        if let Some(slot) = st.write_spans.iter_mut().find(|(s, e, _)| *s == start && *e == end) {
            slot.2 = ver;
        } else if st.write_spans.len() >= 256 {
            st.base_write_version = ver;
            st.write_spans.clear();
        } else {
            st.write_spans.push((start, end, ver));
        }
        ver
    }
}

/// Allocation receipt returned by [`ScratchArena::alloc_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScratchAllocation {
    pub arena_id: u64,
    pub byte_offset: usize,
    pub byte_len: usize,
    pub aligned_bytes: usize,
    pub epoch: u64,
}

/// Deterministic 256-byte-aligned bump allocator with high-water tracking and lexical rewind.
///
/// Produces bit-identical offsets across `begin_step()` replays so captured CUDA graphs
/// reuse stable virtual addresses without per-model scratch structs.
#[derive(Debug, Clone)]
pub struct ScratchArena {
    inner: Arc<ScratchEpochTracker>,
}

impl ScratchArena {
    /// Create a new scratch arena with `initial_capacity_bytes` (rounded up to 256B).
    pub fn new(initial_capacity_bytes: usize) -> Self {
        let arena_id = NEXT_ARENA_ID.fetch_add(1, Ordering::Relaxed);
        let cap = align_up_256(initial_capacity_bytes);
        let state = ScratchState {
            capacity_bytes: cap,
            cursor: 0,
            high_water_bytes: 0,
            frozen: false,
            step_index: 0,
            next_epoch: 2,
            reset_epoch: 0,
            next_write_version: 0,
            base_write_version: 0,
            write_spans: Vec::new(),
            alloc_count: 0,
            scope_entries: 0,
            frames: vec![ScopeFrame {
                epoch: 1,
                mark_bytes: 0,
            }],
        };
        Self {
            inner: Arc::new(ScratchEpochTracker {
                arena_id,
                base_device_ptr: AtomicU64::new(0),
                quant_act_cache: QuantActCache::new(),
                state: Mutex::new(state),
            }),
        }
    }

    /// Unique identifier of this arena instance.
    #[inline]
    pub fn arena_id(&self) -> u64 {
        self.inner.arena_id
    }

    /// Live CUDA device base virtual address of this arena's backing slab (`0` on CPU/unallocated).
    #[inline]
    pub fn base_device_ptr(&self) -> u64 {
        self.inner.base_device_ptr.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn set_base_device_ptr(&self, ptr: u64) {
        self.inner.base_device_ptr.store(ptr, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn set_base_device_ptr_for_test(&self, ptr: u64) {
        self.set_base_device_ptr(ptr);
    }

    fn reset_state(&self, advance_step: bool) -> u64 {
        let out = {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if advance_step { st.step_index += 1; }
            st.cursor = 0;
            st.reset_epoch += 1;
            st.write_spans.clear();
            st.base_write_version = st.next_write_version;
            let root_epoch = st.next_epoch;
            st.next_epoch += 1;
            st.frames.clear();
            st.frames.push(ScopeFrame { epoch: root_epoch, mark_bytes: 0 });
            if advance_step { st.step_index } else { st.reset_epoch }
        };
        self.inner.quant_act_cache.clear();
        out
    }

    /// Reset bump cursor to `0` for the next denoising step, invalidating prior epochs & `QuantActCache`.
    pub fn begin_step(&self) -> u64 { self.reset_state(true) }

    /// Reset bump cursor to `0`, invalidate prior epochs, and clear `QuantActCache` without advancing `step_index`.
    pub fn reset_scratch(&self) -> u64 { self.reset_state(false) }

    /// Conservatively advance the scratch write version and invalidate [`QuantActCache`] for ops
    /// that mutate tensors in-place without passing output handles into `enter_verified_op`
    /// (`cr-416` N9: e.g. `RMSNorm::forward_residual_adaln_fp8`, `rms_norm_2d`, `group_norm`).
    pub(crate) fn invalidate_quant_act_write_version(&self) -> u64 {
        let ver = {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            st.next_write_version += 1;
            let ver = st.next_write_version;
            st.base_write_version = ver;
            st.write_spans.clear();
            ver
        };
        self.inner.quant_act_cache.clear();
        ver
    }

    #[inline]
    pub(crate) fn quant_act_cache(&self) -> &QuantActCache { &self.inner.quant_act_cache }
    pub fn current_epoch(&self) -> u64 { self.inner.state.lock().unwrap_or_else(|e| e.into_inner()).frames.last().map_or(0, |f| f.epoch) }
    pub fn has_active_scope(&self) -> bool { self.inner.state.lock().unwrap_or_else(|e| e.into_inner()).frames.len() > 1 }
    pub fn reset_epoch(&self) -> u64 { self.inner.state.lock().unwrap_or_else(|e| e.into_inner()).reset_epoch }

    /// Bump-allocate `byte_len` bytes aligned to [`SCRATCH_ALIGN`].
    ///
    /// During warmup (unfrozen), the arena grows once if capacity is exceeded; while frozen
    /// (CUDA graph capture), overflow fails loudly so base addresses never move mid-capture.
    pub fn alloc_bytes(&self, byte_len: usize) -> Result<ScratchAllocation> {
        self.alloc_bytes_with_grow(byte_len, |_, _, _| Ok(()))
    }

    /// Atomic bump-allocation that invokes `ensure_backing(arena_id, live_prefix_bytes, new_cap)`
    /// BEFORE committing any mutation to `capacity_bytes`, `cursor`, `high_water_bytes`, or
    /// `alloc_count`, guaranteeing zero arena/backing state desync if backing allocation fails.
    pub(crate) fn alloc_bytes_with_grow(
        &self,
        byte_len: usize,
        ensure_backing: impl FnOnce(u64, usize, usize) -> Result<()>,
    ) -> Result<ScratchAllocation> {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let aligned = if byte_len == 0 {
            0
        } else {
            checked_align_up_256(byte_len).ok_or_else(|| {
                Error::Schedule(format!(
                    "scratch allocation size {byte_len} B overflows 256B alignment"
                ))
            })?
        };
        let offset = st.cursor;
        let end = offset
            .checked_add(aligned)
            .ok_or_else(|| Error::Schedule("scratch arena byte offset overflow".into()))?;
        let new_capacity = if end > st.capacity_bytes {
            if st.frozen {
                return Err(Error::Schedule(format!(
                    "scratch arena {} overflow while frozen/capturing: requested end {end} B > capacity {} B",
                    self.inner.arena_id, st.capacity_bytes
                )));
            }
            let grown = next_scratch_capacity_bytes(end);
            ensure_backing(self.inner.arena_id, offset, grown)?;
            grown
        } else {
            st.capacity_bytes
        };
        st.capacity_bytes = new_capacity;
        st.cursor = end;
        if end > st.high_water_bytes {
            st.high_water_bytes = end;
        }
        st.alloc_count += 1;
        let epoch = st.frames.last().map_or(0, |f| f.epoch);
        Ok(ScratchAllocation {
            arena_id: self.inner.arena_id,
            byte_offset: offset,
            byte_len,
            aligned_bytes: aligned,
            epoch,
        })
    }

    /// Enter a lexical scratch scope; when the returned [`Scope`] drops (including on early
    /// error return), the bump cursor rewinds cleanly and the child epoch is invalidated.
    pub fn enter_scope(&self) -> Scope {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let epoch = st.next_epoch;
        st.next_epoch += 1;
        let mark_bytes = st.cursor;
        st.scope_entries += 1;
        st.frames.push(ScopeFrame { epoch, mark_bytes });
        Scope {
            inner: Arc::clone(&self.inner),
            epoch,
            mark_bytes,
        }
    }

    /// Freeze slab capacity prior to CUDA Graph capture (forbids growth).
    pub fn freeze(&self) {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.frozen = true;
    }

    /// Unfreeze slab capacity after CUDA Graph capture finishes.
    pub fn unfreeze(&self) {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.frozen = false;
    }

    pub fn is_frozen(&self) -> bool {
        let st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.frozen
    }

    pub fn cursor(&self) -> usize {
        let st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.cursor
    }

    pub fn high_water_bytes(&self) -> usize {
        let st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.high_water_bytes
    }

    pub fn reset_high_water(&self) {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.high_water_bytes = st.cursor;
    }

    pub fn capacity_bytes(&self) -> usize {
        let st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.capacity_bytes
    }

    pub fn alloc_count(&self) -> u64 {
        let st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.alloc_count
    }

    pub fn scope_entries(&self) -> u64 {
        let st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.scope_entries
    }

    pub fn is_epoch_live(&self, epoch: u64) -> bool {
        self.inner.is_epoch_live(epoch)
    }

    /// Rewind the bump cursor back to `mark_bytes` without popping the active frame
    /// (internal rollback helper used by [`StepCtx::scoped_out`] on error/panic).
    pub(crate) fn rewind_cursor(&self, mark_bytes: usize) {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if mark_bytes <= st.cursor {
            st.cursor = mark_bytes;
        }
    }

    /// Temporarily advance the bump cursor to `target_bytes` during segmented `StepGraph`
    /// eager-thunk replay so eager allocations never overwrite live pre-break scratch tensors.
    pub(crate) fn advance_cursor_for_replay(&self, target_bytes: usize) -> Result<()> {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if target_bytes > st.capacity_bytes {
            return Err(Error::Schedule(format!(
                "StepGraph replay eager-segment cursor {target_bytes} B exceeds scratch capacity {} B",
                st.capacity_bytes
            )));
        }
        if target_bytes > st.cursor {
            st.cursor = target_bytes;
            if target_bytes > st.high_water_bytes {
                st.high_water_bytes = target_bytes;
            }
        }
        Ok(())
    }

    pub(crate) fn tracker(&self) -> Arc<ScratchEpochTracker> {
        Arc::clone(&self.inner)
    }
}

/// RAII lexical scratch scope guard. Rewinds the [`ScratchArena`] bump cursor and invalidates
/// the child epoch on [`Drop`].
#[derive(Debug)]
pub struct Scope {
    inner: Arc<ScratchEpochTracker>,
    epoch: u64,
    mark_bytes: usize,
}

impl Scope {
    /// Epoch identifier of allocations made inside this scope.
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Saved bump cursor offset that will be restored when this scope exits.
    #[inline]
    pub fn mark_bytes(&self) -> usize {
        self.mark_bytes
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let rewound = {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = st.frames.iter().rposition(|f| f.epoch == self.epoch) {
                let mark = st.frames[pos].mark_bytes;
                st.frames.truncate(pos);
                st.cursor = mark;
                st.reset_epoch += 1;
                st.write_spans.retain(|&(s, _, _)| s < mark);
                true
            } else {
                false
            }
        };
        if rewound {
            self.inner.quant_act_cache.invalidate_scratch_epoch(self.epoch);
        }
    }
}

/// One lightweight `memory_viz`-style arena/VMM timeline event recorded when
/// [`StepCtx::with_timeline`] is enabled.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryTimelineEvent {
    pub seq: u64,
    pub step: u64,
    pub kind: String,
    pub cursor_bytes: usize,
    pub high_water_bytes: usize,
    pub vmm_resident_bytes: u64,
    pub vmm_evictions: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// Structured execution & memory telemetry collected across a [`StepCtx`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StepTelemetry {
    pub step_index: u64,
    pub scratch_high_water_bytes: usize,
    pub scratch_capacity_bytes: usize,
    pub scratch_allocations: u64,
    pub scope_entries: u64,
    pub chunk_iterations: u64,
    pub blocks_executed: u64,
    pub graph_captures: u64,
    pub graph_replays: u64,
    pub host_transfers: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vmm: Option<VmmTelemetry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub timeline: Vec<MemoryTimelineEvent>,
}

impl StepTelemetry {
    /// Export this telemetry snapshot (including scratch high-water, VMM residency/evictions, and
    /// any recorded `memory_viz`-style timeline events) as pretty-printed JSON.
    pub fn to_timeline_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

/// RAII guard for top-level verified op execution (zero overhead when no [`StepVerifier`] is attached).
#[must_use]
pub(crate) struct VerifiedOpGuard<'a>(Option<&'a StepCtx>);

struct DryRunScopeGuard { engine: Arc<Engine>, arena_id: u64, epoch: u64 }
impl Drop for DryRunScopeGuard {
    fn drop(&mut self) { self.engine.dry_run_release_epoch(self.arena_id, self.epoch); }
}

impl Drop for VerifiedOpGuard<'_> {
    fn drop(&mut self) {
        if let Some(ctx) = self.0 {
            ctx.verifier_op_depth.fetch_sub(1, Ordering::AcqRel);
            ctx.with_verifier(|v| v.observe_engine_persistent(ctx.engine.observed_engine_persistent_bytes()));
        }
    }
}

/// Panic-safe RAII lease holding a [`StepCtx`]-owned [`StepGraph`] during graphed execution.
pub(crate) struct OwnedStepGraphLease {
    graph: Option<StepGraph>,
    slot: Arc<Mutex<Option<StepGraph>>>,
    invalidation_pending: Arc<AtomicBool>,
    engine: Arc<Engine>,
}
impl OwnedStepGraphLease {
    #[inline]
    pub(crate) fn graph_mut(&mut self) -> &mut StepGraph { self.graph.as_mut().expect("leased StepGraph") }
    pub(crate) fn restore(mut self) {
        if let Some(mut g) = self.graph.take() {
            if self.invalidation_pending.swap(false, Ordering::AcqRel) { g.clear_and_destroy(&self.engine); }
            let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() { *slot = Some(g); } else { g.clear_and_destroy(&self.engine); }
        }
    }
}
impl Drop for OwnedStepGraphLease {
    fn drop(&mut self) { if let Some(mut g) = self.graph.take() { g.clear_and_destroy(&self.engine); } }
}

struct ActiveStepGeomGuard { slot: Arc<Mutex<Option<u64>>>, prev: Option<u64> }
impl Drop for ActiveStepGeomGuard {
    fn drop(&mut self) { *self.slot.lock().unwrap_or_else(|e| e.into_inner()) = self.prev; }
}

/// Unified per-step execution context carrying execution [`Engine`], scratch arena, multi-GPU
/// Ulysses [`ProcessGroup`], policies, LoRAs, cancellation, CUDA graph capture guards, and telemetry.
#[derive(Debug)]
pub struct StepCtx {
    engine: Arc<Engine>,
    dist: Option<Arc<ProcessGroup>>,
    scratch: ScratchArena,
    quant_policy: QuantPolicy,
    attn_policy: AttentionPolicy,
    loras: Arc<LoraSet>,
    cancel: Arc<AtomicBool>,
    capturing: Arc<AtomicBool>,
    no_graph_depth: Arc<AtomicUsize>,
    active_capture: Arc<Mutex<Option<ActiveCaptureState>>>,
    cuda_graphs_enabled: AtomicBool,
    step_graph: Arc<Mutex<Option<StepGraph>>>,
    graph_invalidation_pending: Arc<AtomicBool>,
    active_step_geom_hash: Arc<Mutex<Option<u64>>>,
    timeline_enabled: Arc<AtomicBool>,
    vram_budget_bytes: u64,
    /// Last observed [`Engine::scratch_slab_epoch`]; mismatch after
    /// [`Engine::release_ephemeral_buffers`] triggers transparent slab re-materialization.
    last_slab_epoch: AtomicU64,
    step_verification_mode: StepVerificationMode,
    planned_sdpa: Option<Arc<PlannedSdpaBindings>>,
    active_schedule_step: AtomicU64,
    verifier_active: AtomicBool,
    verifier_op_depth: AtomicUsize,
    verifier: Mutex<Option<StepVerifier>>,
    telemetry: Mutex<StepTelemetry>,
}

impl Default for StepCtx {
    fn default() -> Self {
        Self::new(DEFAULT_SCRATCH_CAPACITY_BYTES)
    }
}

impl Drop for StepCtx {
    fn drop(&mut self) {
        if let Some(mut g) = self.step_graph.lock().unwrap_or_else(|e| e.into_inner()).take() {
            g.clear_and_destroy(&self.engine);
        }
        self.engine.release_scratch_arena(self.scratch.arena_id());
        self.scratch.set_base_device_ptr(0);
    }
}

impl StepCtx {
    fn from_parts(engine: Arc<Engine>, scratch: ScratchArena, slab_epoch: u64, vram_budget_bytes: u64) -> Self {
        let cap = scratch.capacity_bytes();
        let step_verification_mode = engine.step_verification_mode();
        Self {
            engine, dist: None, scratch, quant_policy: QuantPolicy::auto(), attn_policy: AttentionPolicy::auto(),
            loras: LoraSet::empty_arc(), cancel: Arc::new(AtomicBool::new(false)),
            capturing: Arc::new(AtomicBool::new(false)), no_graph_depth: Arc::new(AtomicUsize::new(0)),
            active_capture: Arc::new(Mutex::new(None)), cuda_graphs_enabled: AtomicBool::new(false),
            step_graph: Arc::new(Mutex::new(None)), graph_invalidation_pending: Arc::new(AtomicBool::new(false)),
            active_step_geom_hash: Arc::new(Mutex::new(None)), timeline_enabled: Arc::new(AtomicBool::new(false)),
            vram_budget_bytes, last_slab_epoch: AtomicU64::new(slab_epoch),
            step_verification_mode,
            planned_sdpa: None,
            active_schedule_step: AtomicU64::new(u64::MAX),
            verifier_active: AtomicBool::new(false), verifier_op_depth: AtomicUsize::new(0),
            verifier: Mutex::new(None),
            telemetry: Mutex::new(StepTelemetry { scratch_capacity_bytes: cap, ..StepTelemetry::default() }),
        }
    }

    /// Construct a new CPU-backed `StepCtx` with `scratch_capacity_bytes` initial bump reservation.
    pub fn new(scratch_capacity_bytes: usize) -> Self {
        let engine = Engine::cpu(SmArch::Sm89);
        let scratch = ScratchArena::new(scratch_capacity_bytes);
        let slab_epoch = engine.scratch_slab_epoch();
        let _ = engine.ensure_scratch_capacity(scratch.arena_id(), 0, scratch.capacity_bytes());
        scratch.set_base_device_ptr(engine.scratch_base_device_ptr(scratch.arena_id()));
        Self::from_parts(engine, scratch, slab_epoch, DEFAULT_VRAM_BUDGET_BYTES)
    }

    /// Construct a `StepCtx` bound to a live CUDA or CPU [`Engine`] with an initial scratch slab.
    pub fn with_engine(engine: Arc<Engine>, scratch_capacity_bytes: usize) -> Result<Self> {
        engine.bind_current_thread_context()?;
        let scratch = ScratchArena::new(scratch_capacity_bytes);
        let slab_epoch = engine.scratch_slab_epoch();
        engine.ensure_scratch_capacity(scratch.arena_id(), 0, scratch.capacity_bytes())?;
        scratch.set_base_device_ptr(engine.scratch_base_device_ptr(scratch.arena_id()));
        let vram_budget_bytes = engine.vram_budget_bytes();
        Ok(Self::from_parts(engine, scratch, slab_epoch, vram_budget_bytes))
    }

    /// Enable or disable [`StepCtx`]-owned CUDA Graph capture/replay (auto-disabled during `DryRun` / `StepVerifier`).
    pub fn with_cuda_graphs(mut self, enabled: bool) -> Self { self.set_cuda_graphs_enabled(enabled); self }

    /// Toggle [`StepCtx`]-owned CUDA Graph capture/replay at runtime, destroying captured slots on disable.
    pub fn set_cuda_graphs_enabled(&mut self, enabled: bool) {
        self.cuda_graphs_enabled.store(enabled, Ordering::Release);
        let mut slot = self.step_graph.lock().unwrap_or_else(|e| e.into_inner());
        if enabled && !self.engine.is_dry_run() {
            match slot.as_mut() {
                Some(g) if g.is_enabled() => {}
                Some(g) => { g.clear_and_destroy(&self.engine); *slot = Some(StepGraph::new(true)); }
                None => *slot = Some(StepGraph::new(true)),
            }
        } else if let Some(mut g) = slot.take() {
            g.clear_and_destroy(&self.engine);
        }
    }

    /// True when owned CUDA Graphs are enabled and neither [`Engine::is_dry_run`] nor [`Self::has_step_verifier`] is active.
    #[inline]
    pub fn cuda_graphs_enabled(&self) -> bool {
        self.cuda_graphs_enabled.load(Ordering::Acquire) && !self.engine.is_dry_run() && !self.has_step_verifier()
            && self.step_graph.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_none_or(StepGraph::is_enabled)
    }

    /// Destroy all captured CUDA graphs held by this [`StepCtx`].
    pub fn invalidate_graphs(&mut self) {
        let mut slot = self.step_graph.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut g) = *slot {
            g.clear_and_destroy(&self.engine);
        } else if self.cuda_graphs_enabled.load(Ordering::Acquire) && !self.engine.is_dry_run() {
            self.graph_invalidation_pending.store(true, Ordering::Release);
        }
    }

    /// Snapshot warmup/capture/replay counters from this context's owned [`StepGraph`].
    pub fn graph_stats(&self) -> Option<StepGraphStats> {
        self.step_graph.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(StepGraph::stats)
    }

    /// Active structural step geometry hash set by [`Self::begin_step_with`] / [`Self::run_step`].
    #[inline]
    pub fn active_step_geom_hash(&self) -> Option<u64> {
        *self.active_step_geom_hash.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Begin a new step and store `io_tensors_sig(regime, io_tensors)` for automatic graph keying.
    pub fn begin_step_with(&mut self, regime: &str, io_tensors: &[&Tensor]) -> u64 {
        let _ = self.begin_step();
        let hash = io_tensors_sig(regime, io_tensors);
        *self.active_step_geom_hash.lock().unwrap_or_else(|e| e.into_inner()) = Some(hash);
        hash
    }

    /// Run one step with [`Self::begin_step_with`], restoring/clearing active step state on exit or error.
    pub fn run_step<R>(&mut self, regime: &str, io_tensors: &[&Tensor], f: impl FnOnce(&mut StepCtx) -> Result<R>) -> Result<R> {
        let _guard = ActiveStepGeomGuard { slot: Arc::clone(&self.active_step_geom_hash), prev: self.active_step_geom_hash() };
        let _ = self.begin_step_with(regime, io_tensors);
        f(self)
    }

    pub(crate) fn take_owned_graph_for_auto_step(&mut self) -> Option<(u64, OwnedStepGraphLease)> {
        if !self.cuda_graphs_enabled.load(Ordering::Acquire) || self.engine.is_dry_run() || self.has_step_verifier() || self.is_capturing() {
            return None;
        }
        let geom_hash = self.active_step_geom_hash()?;
        let graph = {
            let mut slot = self.step_graph.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_none_or(|g| !g.is_enabled()) { return None; }
            slot.take()?
        };
        Some((geom_hash, OwnedStepGraphLease {
            graph: Some(graph), slot: Arc::clone(&self.step_graph),
            invalidation_pending: Arc::clone(&self.graph_invalidation_pending), engine: Arc::clone(&self.engine),
        }))
    }

    /// Execute one graphed unit at `(slot, phase=0)` via the owned [`StepGraph`] when active, or eagerly otherwise.
    pub fn run_graphed_unit(&mut self, slot: usize, mut f: impl FnMut(&mut StepCtx) -> Result<()>) -> Result<()> {
        if let Some((geom_hash, mut lease)) = self.take_owned_graph_for_auto_step() {
            let res = lease.graph_mut().run(self, GraphKey::new(slot, 0, geom_hash), f).map(|_| ());
            lease.restore();
            res
        } else {
            f(self)
        }
    }

    /// Execute one graphed block at `(block_idx, phase=0)` returning `R` (`fallback_default` on graph replay).
    pub fn run_block_graphed<R>(&mut self, block_idx: usize, fallback_default: R, mut f: impl FnMut(&mut StepCtx) -> Result<R>) -> Result<R> {
        if let Some((geom_hash, mut lease)) = self.take_owned_graph_for_auto_step() {
            let mut out = Some(fallback_default);
            let res = lease.graph_mut().run(self, GraphKey::new(block_idx, 0, geom_hash), |c| { out = Some(f(c)?); Ok(()) });
            lease.restore();
            res?;
            Ok(out.expect("output populated or defaulted"))
        } else {
            f(self)
        }
    }

    /// Attach a multi-GPU Ulysses [`ProcessGroup`] (1×–8× sequence parallelism).
    pub fn with_dist(mut self, dist: Arc<ProcessGroup>) -> Self {
        self.dist = Some(dist);
        self
    }

    pub fn with_quant_policy(mut self, policy: QuantPolicy) -> Self {
        self.quant_policy = policy;
        self
    }

    /// Replace the active [`QuantPolicy`] in-place on this [`StepCtx`], returning the previous policy.
    pub fn replace_quant_policy(&mut self, policy: QuantPolicy) -> QuantPolicy {
        std::mem::replace(&mut self.quant_policy, policy)
    }

    pub fn with_attn_policy(mut self, policy: AttentionPolicy) -> Self {
        self.attn_policy = policy;
        self
    }

    /// Replace the active [`AttentionPolicy`] in-place on this [`StepCtx`], returning the previous policy.
    pub fn replace_attn_policy(&mut self, policy: AttentionPolicy) -> AttentionPolicy {
        std::mem::replace(&mut self.attn_policy, policy)
    }

    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.loras = loras;
        self
    }

    /// Replace the active runtime [`LoraSet`] in-place on this [`StepCtx`] without reallocating
    /// scratch slabs or reloading base model weights.
    pub fn set_loras(&mut self, loras: Arc<LoraSet>) {
        self.loras = loras;
    }

    pub fn with_cancel(mut self, cancel: Arc<AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }

    /// Replace the active cancellation flag in-place on this [`StepCtx`] without reallocating
    /// scratch slabs (used by warm runners reusing a single [`StepCtx`] across requests).
    pub fn set_cancel(&mut self, cancel: Arc<AtomicBool>) {
        self.cancel = cancel;
    }

    pub fn with_vram_budget_bytes(mut self, vram_budget_bytes: u64) -> Self {
        self.vram_budget_bytes = vram_budget_bytes;
        self
    }

    /// Configure the [`StepVerificationMode`] propagated to live pipeline verifiers
    /// ([`StepVerificationMode::ObserveOnly`] in production, [`StepVerificationMode::Strict`] in
    /// qualification / `cozy-eval` / GPU journeys / tests).
    pub fn with_step_verification_mode(mut self, mode: StepVerificationMode) -> Self {
        self.step_verification_mode = mode;
        self
    }

    /// Update the [`StepVerificationMode`] on this [`StepCtx`] in-place.
    pub fn set_step_verification_mode(&mut self, mode: StepVerificationMode) {
        self.step_verification_mode = mode;
    }

    /// Active [`StepVerificationMode`] configured on this [`StepCtx`] or its backing [`Engine`].
    #[inline]
    pub fn step_verification_mode(&self) -> StepVerificationMode {
        if self.step_verification_mode == StepVerificationMode::Strict
            || self.engine.step_verification_mode() == StepVerificationMode::Strict
        {
            StepVerificationMode::Strict
        } else {
            StepVerificationMode::ObserveOnly
        }
    }

    /// Bind Stage-2 [`PlannedSdpaBindings`] so eager SDPA obeys the admitted plan (`B1`).
    pub fn with_planned_sdpa_bindings(mut self, bindings: Option<Arc<PlannedSdpaBindings>>) -> Self { self.planned_sdpa = bindings; self }
    pub fn set_planned_sdpa_bindings(&mut self, bindings: Option<Arc<PlannedSdpaBindings>>) { self.planned_sdpa = bindings; }
    pub fn planned_sdpa_bindings(&self) -> Option<Arc<PlannedSdpaBindings>> { self.engine.planned_sdpa_bindings().or_else(|| self.planned_sdpa.clone()) }
    pub fn resolve_cuda_sdpa_kernel(&self, desc: &SdpaKernelDesc, caps: &CudaSdpaCaps) -> Result<SelectedCudaSdpaKernel> {
        let planned = self.planned_sdpa_bindings();
        resolve_planned_or_select_cuda_sdpa_kernel(planned.as_deref(), desc, caps).map_err(Error::Unsupported)
    }

    /// Enable lightweight `memory_viz`-style arena scope & VMM pin/eviction timeline recording
    /// on this [`StepCtx`] (disabled by default for zero overhead).
    pub fn with_timeline(self, enabled: bool) -> Self {
        self.timeline_enabled.store(enabled, Ordering::Release);
        self
    }

    /// Toggle lightweight timeline recording at runtime.
    pub fn set_timeline_enabled(&self, enabled: bool) {
        self.timeline_enabled.store(enabled, Ordering::Release);
    }

    /// Record one timeline event if timeline tracing is enabled on this context.
    pub fn record_timeline_event(&self, kind: &str, label: Option<&str>) {
        if !self.timeline_enabled.load(Ordering::Acquire) {
            return;
        }
        let vmm = self.engine.vmm_telemetry();
        let cursor_bytes = self.scratch.cursor();
        let high_water_bytes = self.scratch.high_water_bytes();
        let mut t = self.telemetry.lock().unwrap_or_else(|e| e.into_inner());
        let seq = t.timeline.len() as u64;
        let step = t.step_index;
        t.timeline.push(MemoryTimelineEvent {
            seq,
            step,
            kind: kind.to_owned(),
            cursor_bytes,
            high_water_bytes,
            vmm_resident_bytes: vmm.map_or(0, |v| v.resident_bytes),
            vmm_evictions: vmm.map_or(0, |v| v.evictions),
            label: label.map(str::to_owned),
        });
    }

    /// Export current [`StepTelemetry`] + recorded timeline events as pretty-printed JSON.
    pub fn export_timeline_json(&self) -> Result<String> {
        self.telemetry().to_timeline_json()
    }

    /// Re-materialize this context's Engine scratch slab if [`Engine::release_ephemeral_buffers`]
    /// unmapped or cleared it while the owning `WarmRunner` was demoted to host RAM. Single atomic
    /// load on the hot path (zero lock overhead when epochs match).
    #[inline]
    pub(crate) fn ensure_scratch_slab_materialized(&self) -> Result<()> {
        let current_epoch = self.engine.scratch_slab_epoch();
        if self.last_slab_epoch.load(Ordering::Acquire) != current_epoch {
            let cap = self.scratch.capacity_bytes();
            if cap > 0 {
                self.engine
                    .ensure_scratch_capacity(self.scratch.arena_id(), 0, cap)?;
            }
            self.scratch
                .set_base_device_ptr(self.engine.scratch_base_device_ptr(self.scratch.arena_id()));
            self.last_slab_epoch.store(current_epoch, Ordering::Release);
        }
        Ok(())
    }

    /// Synchronize [`ScratchArena::base_device_ptr`] from the live CUDA scratch slab VA on
    /// CUDA engines, returning the active base device pointer (`0` on CPU/unallocated).
    #[inline]
    pub(crate) fn sync_scratch_base_device_ptr(&self) -> u64 {
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let ptr = self.engine.scratch_base_device_ptr(self.scratch.arena_id());
            self.scratch.set_base_device_ptr(ptr);
            return ptr;
        }
        self.scratch.base_device_ptr()
    }

    /// Reset scratch bump cursor to `0` for a fresh denoising step.
    pub fn begin_step(&self) -> u64 {
        self.begin_step_inner(None)
    }

    /// Reset scratch bump cursor to `0` for explicit 0-based request schedule step `schedule_step`
    /// (`0..N`), ensuring warm [`StepCtx`] reuse across consecutive requests keeps
    /// [`DynamicBound::RegimeTransition`](crate::toolkit::plan::DynamicBound::RegimeTransition)
    /// aligned to the request's schedule step rather than the lifetime `begin_step` counter (`cr-415` N2).
    pub fn begin_schedule_step(&self, schedule_step: u64) -> u64 {
        self.begin_step_inner(Some(schedule_step))
    }

    fn begin_step_inner(&self, explicit_schedule_step: Option<u64>) -> u64 {
        let _ = self.engine.bind_current_thread_context();
        self.engine.dry_run_begin_step(self.scratch.arena_id());
        let step = self.scratch.begin_step();
        self.active_schedule_step
            .store(explicit_schedule_step.unwrap_or(u64::MAX), Ordering::Release);
        *self
            .active_step_geom_hash
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        if self.ensure_scratch_slab_materialized().is_ok() {
            self.engine
                .acquire_scratch_use_lease(self.scratch.arena_id());
        }
        {
            let mut t = self.telemetry.lock().unwrap_or_else(|e| e.into_inner());
            t.step_index = step;
        }
        self.with_verifier(|v| {
            v.on_begin_step(
                step,
                explicit_schedule_step,
                self.scratch.high_water_bytes(),
                self.engine.observed_engine_persistent_bytes(),
            )
        });
        self.record_timeline_event("begin_step", None);
        step
    }

    /// Reset scratch bump cursor to `0`, invalidate all prior scratch epochs, and clear
    /// [`QuantActCache`] cleanly without incrementing `step_index`.
    ///
    /// If the scratch arena's device base VA changed since graphs were captured, also destroys
    /// all [`StepCtx`]-owned captured CUDA graphs automatically.
    pub fn reset_scratch(&self) -> u64 {
        self.engine.dry_run_reset_arena(self.scratch.arena_id());
        let epoch = self.scratch.reset_scratch();
        let cur_ptr = self.sync_scratch_base_device_ptr();
        let mut slot = self.step_graph.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut g) = *slot
            && g.has_mismatched_scratch_base_ptr(cur_ptr)
        {
            g.clear_and_destroy(&self.engine);
        }
        drop(slot);
        self.record_timeline_event("reset_scratch", None);
        epoch
    }

    /// Write-versioned quantized activation cache scoped to this [`StepCtx`].
    #[inline]
    pub fn quant_act_cache(&self) -> &QuantActCache {
        self.scratch.quant_act_cache()
    }

    /// Fence any pending GPU work on this context's compute stream and release idle
    /// `ScratchUseGuard` leases and auto-pinned weight regions while preserving the fixed-VA
    /// scratch reservation.
    ///
    /// Call before returning a warm [`StepCtx`] to a runner cache at end-of-run (and before
    /// dropping on error) so `varena` Rung 2 & Rung 3 and `Engine`'s `WarmCache` hook can
    /// reclaim idle weights and trim idle scratch pages when another model runs on the same GPU,
    /// while preserving exact VAs so captured CUDA [`StepGraph`](crate::v1::graph::StepGraph)s
    /// still replay after the next [`Self::begin_step`] remaps and re-acquires the lease.
    pub fn release_idle_run_leases(&mut self) -> Result<()> {
        if self.is_capturing() {
            return Ok(());
        }
        self.engine.release_idle_run_leases(self.scratch.arena_id())?;
        // Force the next `begin_step()` / `alloc()` / `StepGraph::run()` to verify & remap
        // physical backing and re-acquire the lease even if `varena` Rung 3 directly tail-trimmed
        // the arena without bumping `engine.scratch_slab_epoch()`.
        self.last_slab_epoch.store(u64::MAX, Ordering::Release);
        self.record_timeline_event("release_idle_run_leases", None);
        Ok(())
    }

    /// Current 1-based step index incremented by [`Self::begin_step`] (`0` before the first step).
    pub fn step_index(&self) -> u64 {
        self.telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .step_index
    }

    /// Allocate a 256B-aligned temporary tensor from the deterministic bump scratch arena.
    pub fn alloc(&self, shape: impl IntoShape, dtype: DType) -> Result<Tensor> {
        self.ensure_scratch_slab_materialized()?;
        let shape = shape.into_shape()?;
        let byte_len = shape.byte_len(dtype)?;
        let alloc = self
            .scratch
            .alloc_bytes_with_grow(byte_len, |arena_id, live_prefix, new_cap| {
                self.engine
                    .ensure_scratch_capacity(arena_id, live_prefix, new_cap)?;
                self.scratch
                    .set_base_device_ptr(self.engine.scratch_base_device_ptr(arena_id));
                Ok(())
            })?;
        self.with_verifier(|v| v.observe_scratch_cursor(alloc.byte_offset.saturating_add(alloc.aligned_bytes)));
        let alias_group = self.engine.dry_run_alloc_scratch(alloc.arena_id, alloc.aligned_bytes as u64, alloc.epoch);
        Ok(Tensor::from_scratch(alloc.arena_id, alloc.byte_offset, alloc.byte_len, alloc.epoch, shape, dtype, self.scratch.tracker())?.with_alias_group(alias_group))
    }

    /// Allocate a temporary scratch tensor matching `other`'s shape and dtype.
    pub fn alloc_like(&self, other: &Tensor) -> Result<Tensor> {
        other.validate_live()?;
        self.alloc(other.dim_vec(), other.dtype())
    }

    /// Allocate a persistent tensor that survives across lexical scopes and denoising steps.
    pub fn alloc_persistent(&self, shape: impl IntoShape, dtype: DType) -> Result<Tensor> {
        if self.is_capturing() {
            return Err(Error::Schedule(
                "alloc_persistent is forbidden during CUDA graph capture; allocate persistent tensors before capture".into(),
            ));
        }
        let shape = shape.into_shape()?;
        let byte_len = shape.byte_len(dtype)?;
        let id = NEXT_PERSISTENT_ID.fetch_add(1, Ordering::Relaxed);
        let backing = self.engine.alloc_persistent_backing(byte_len)?;
        self.observe_verifier_persistent(byte_len as u64);
        let handle = Arc::new(PersistentHandle::with_backing(id, byte_len, None, backing));
        Tensor::from_persistent(handle, shape, dtype)
    }

    /// Allocate persistent storage initialized to all zero bits. On CUDA,
    /// order the clear on the compute stream before any kernel can read it.
    pub fn alloc_persistent_zeroed(&self, shape: impl IntoShape, dtype: DType) -> Result<Tensor> {
        let tensor = self.alloc_persistent(shape, dtype)?;
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() && tensor.byte_len() != 0 {
            let cuda = self.engine.cuda_inner()?;
            cuda.memset_d8_async(cuda.resolve_va(&tensor)?, 0, tensor.byte_len())?;
        }
        #[cfg(feature = "metal")]
        if self.engine.is_metal() && tensor.byte_len() != 0 {
            self.engine.upload_into_persistent(&tensor, &vec![0; tensor.byte_len()])?;
        }
        // CPU persistent storage is already zeroed by alloc_persistent_backing.
        Ok(tensor)
    }

    /// Execute `f` inside a lexical scratch [`Scope`]. Every temporary `alloc()` made inside `f`
    /// rewinds cleanly on exit (even if `f` returns an error), and its epoch is invalidated.
    pub fn scope<R>(&self, f: impl FnOnce(&StepCtx) -> Result<R>) -> Result<R> {
        let (guard, dry_guard) = self.enter_scope_with_dry_run();
        self.record_timeline_event("scope_enter", None);
        let res = f(self);
        drop((guard, dry_guard));
        self.record_timeline_event("scope_exit", None);
        res
    }

    /// Mutable variant of [`Self::scope`] allowing [`Self::no_graph`] calls inside a lexical
    /// scratch scope while still rewinding every temporary allocation on exit or panic.
    pub fn scope_mut<R>(&mut self, f: impl FnOnce(&mut StepCtx) -> Result<R>) -> Result<R> {
        let (guard, dry_guard) = self.enter_scope_with_dry_run();
        self.record_timeline_event("scope_enter", None);
        let res = f(self);
        drop((guard, dry_guard));
        self.record_timeline_event("scope_exit", None);
        res
    }

    fn enter_scope_with_dry_run(&self) -> (Scope, DryRunScopeGuard) {
        let guard = self.scratch.enter_scope();
        let (arena_id, epoch) = (self.scratch.arena_id(), guard.epoch());
        self.engine.dry_run_enter_scope(arena_id, epoch);
        (guard, DryRunScopeGuard { engine: Arc::clone(&self.engine), arena_id, epoch })
    }

    /// Declare an explicit worst-case dynamic memory bound inside a model forward pass
    /// (zero-cost no-op outside [`Engine::dry_run`]).
    #[inline]
    pub fn declare_dynamic_bound(&self, bound: DynamicBound) {
        if self.engine.is_dry_run() { self.engine.dry_run_declare_dynamic_bound(bound); }
    }

    /// Execute `f` inside an explicitly scoped [`crate::toolkit::plan::DynamicRegion`] on
    /// [`Engine::dry_run`] (zero-cost no-op on live execution backends).
    pub fn dynamic_region<R>(&self, bound: DynamicBound, f: impl FnOnce(&StepCtx) -> Result<R>) -> Result<R> {
        let start_op = self.engine.dry_run_op_len();
        let res = f(self);
        if let Some(s) = start_op { self.engine.dry_run_record_dynamic_region(bound, s); }
        res
    }

    /// Mutable variant of [`Self::dynamic_region`].
    pub fn dynamic_region_mut<R>(&mut self, bound: DynamicBound, f: impl FnOnce(&mut StepCtx) -> Result<R>) -> Result<R> {
        let start_op = self.engine.dry_run_op_len();
        let res = f(self);
        if let Some(s) = start_op { self.engine.dry_run_record_dynamic_region(bound, s); }
        res
    }

    /// Record one virtual op onto the active [`DryRunTape`] when running on [`Engine::dry_run`].
    #[inline]
    pub(crate) fn record_dry_run_op(&self, op_name: &str, inputs: &[&Tensor], outputs: &[&Tensor], tag: Option<String>) -> bool {
        if !self.engine.is_dry_run() { return false; }
        self.engine.dry_run_record_op(op_name, inputs, outputs, tag);
        true
    }

    /// Attach a live [`StepVerifier`] to this [`StepCtx`] (zero overhead when detached).
    pub fn attach_step_verifier(&self, mut verifier: StepVerifier) {
        let sched = self.active_schedule_step.load(Ordering::Acquire);
        let explicit_schedule_step = (sched != u64::MAX).then_some(sched);
        verifier.bind_baselines(
            self.step_index(),
            explicit_schedule_step,
            self.scratch.cursor(),
            self.scratch.high_water_bytes(),
            self.engine.observed_engine_persistent_bytes(),
        );
        *self.verifier.lock().unwrap_or_else(|e| e.into_inner()) = Some(verifier);
        self.verifier_op_depth.store(0, Ordering::Release);
        self.verifier_active.store(true, Ordering::Release);
    }

    /// Attach a live [`StepVerifier`] pinned explicitly to 0-based request schedule step `schedule_step`.
    pub fn attach_step_verifier_for_step(&self, verifier: StepVerifier, schedule_step: u64) {
        self.attach_step_verifier(verifier.with_schedule_step(schedule_step));
    }
    #[inline] pub fn has_step_verifier(&self) -> bool { self.verifier_active.load(Ordering::Acquire) }
    pub fn detach_step_verifier(&self) -> Option<StepVerifier> {
        self.verifier_active.store(false, Ordering::Release);
        self.verifier_op_depth.store(0, Ordering::Release);
        self.verifier.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
    /// Finalize & detach the active [`StepVerifier`] against real unclamped `ScratchArena` + engine-local persistent peaks.
    pub fn finish_step_verification(&self) -> std::result::Result<StepVerificationReport, VerificationFailure> {
        let Some(mut v) = self.detach_step_verifier() else {
            return Err(VerificationFailure::detached("no StepVerifier attached to StepCtx"));
        };
        v.finish_with_observed(
            self.scratch.high_water_bytes() as u64,
            self.engine.observed_engine_persistent_bytes(),
        )
    }
    #[inline]
    fn with_verifier(&self, f: impl FnOnce(&mut StepVerifier)) {
        if self.verifier_active.load(Ordering::Relaxed)
            && let Some(v) = self.verifier.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        { f(v); }
    }
    #[inline]
    pub(crate) fn enter_verified_op<'a>(&'a self, op_name: &str, outputs: &[&Tensor]) -> VerifiedOpGuard<'a> {
        for t in outputs {
            t.bump_write_version();
        }
        if !self.verifier_active.load(Ordering::Relaxed) { return VerifiedOpGuard(None); }
        let out_bytes = outputs.iter().fold(0u64, |acc, t| acc.saturating_add(t.byte_len() as u64));
        let all_pers = !outputs.is_empty() && outputs.iter().all(|t| matches!(t.storage(), StorageRef::Persistent(_)));
        self.enter_verified_op_cold(op_name, out_bytes, all_pers)
    }
    #[inline]
    pub(crate) fn enter_verified_op_bytes<'a>(&'a self, op_name: &str, out_bytes: u64, all_pers: bool) -> VerifiedOpGuard<'a> {
        // Ops entering by byte-size without output `&Tensor` slices (e.g. `rms_norm_fp8` which
        // mutates `residual` in-place, `rms_norm_2d`, `group_norm`) conservatively bump scratch
        // write versions and clear `QuantActCache` so neither scratch nor persistent mutated
        // tensors can ever yield a stale cached quantized activation (`cr-416` N9). Pure
        // out-of-place copy/cast helpers never mutate inputs and preserve sibling cache hits.
        if !matches!(op_name, "contiguous" | "to_dtype" | "to_layout") {
            self.scratch.invalidate_quant_act_write_version();
        }
        if !self.verifier_active.load(Ordering::Relaxed) { return VerifiedOpGuard(None); }
        self.enter_verified_op_cold(op_name, out_bytes, all_pers)
    }
    #[cold]
    fn enter_verified_op_cold<'a>(&'a self, op_name: &str, out_bytes: u64, all_pers: bool) -> VerifiedOpGuard<'a> {
        if self.verifier_op_depth.fetch_add(1, Ordering::AcqRel) == 0 {
            self.with_verifier(|v| v.record_live_op(op_name, out_bytes, all_pers, self.scratch.cursor(), self.engine.observed_engine_persistent_bytes()));
        }
        VerifiedOpGuard(Some(self))
    }
    #[cfg(feature = "cuda")]
    #[inline]
    pub(crate) fn suppress_verified_ops(&self) -> VerifiedOpGuard<'_> {
        if !self.verifier_active.load(Ordering::Relaxed) { return VerifiedOpGuard(None); }
        self.verifier_op_depth.fetch_add(1, Ordering::AcqRel);
        VerifiedOpGuard(Some(self))
    }
    #[cfg(feature = "cuda")]
    #[inline]
    pub(crate) fn record_verified_op(&self, op_name: &str, outputs: &[&Tensor]) {
        for t in outputs {
            t.bump_write_version();
        }
        if !self.verifier_active.load(Ordering::Relaxed) || self.verifier_op_depth.load(Ordering::Acquire) != 0 { return; }
        let out_bytes = outputs.iter().fold(0u64, |acc, t| acc.saturating_add(t.byte_len() as u64));
        let all_pers = !outputs.is_empty() && outputs.iter().all(|t| matches!(t.storage(), StorageRef::Persistent(_)));
        self.with_verifier(|v| v.record_live_op(op_name, out_bytes, all_pers, self.scratch.cursor(), self.engine.observed_engine_persistent_bytes()));
    }
    #[inline]
    fn observe_verifier_persistent(&self, bytes: u64) {
        self.with_verifier(|v| v.observe_persistent_alloc(bytes, self.engine.observed_engine_persistent_bytes()));
    }

    /// Breakable CUDA Graph escape hatch (`Capturing -> Eager -> Capturing`).
    ///
    /// Executes `f(self)` eagerly even when invoked inside an active [`crate::v1::graph::StepGraph`]
    /// capture region (e.g., for multi-GPU NCCL Ulysses All-to-All, dynamic host transfers, or
    /// Sol sparse-attention planning):
    /// - On outermost `0 -> 1` entry during capture: finishes & launches the open CUDA graph
    ///   segment, clears `is_capturing()`, drops `varena::GlobalCaptureGuard`, and records `f` as a
    ///   replayable `GraphSegment::Eager` thunk (never holding `cuda.runtime`!).
    /// - Keeps `ScratchArena` **frozen** across `no_graph` and during segmented replay so eager
    ///   allocations can NEVER reallocate/free the scratch slab whose device VA is already baked
    ///   into earlier graph segments (`from_host_*`, `to_host_*`, `alloc_persistent`, and NCCL are
    ///   gated on `is_capturing()`, not `scratch.is_frozen()`, and Step 0 Warmup already sized the
    ///   scratch slab).
    /// - **Closure lifetime invariant:** Tensors captured by `f` across `StepGraph` replays MUST be
    ///   persistent (`ctx.alloc_persistent`) or host-backed — never scratch tensors from an
    ///   enclosing scope whose epoch expires before Step 2+ replay. Any temporary scratch allocated
    ///   inside `f` must be wrapped in `c.scope(...)`.
    /// - Supports nested `no_graph` calls cleanly (`no_graph_depth`).
    /// - On outermost `1 -> 0` exit when `f` returns `Ok(())`: restores `is_capturing() == true`
    ///   and begins the next CUDA graph segment.
    /// - On error or panic inside `f`: never calls `cuStreamEndCapture` on an uncaptured stream
    ///   and leaves the owning `StepGraph` slot cleanly in `GraphState::WarmedUp`.
    pub fn no_graph<F>(&mut self, f: F) -> Result<()>
    where
        F: Fn(&mut StepCtx) -> Result<()> + Send + Sync + 'static,
    {
        struct NoGraphDepthGuard {
            depth: Arc<AtomicUsize>,
        }
        impl Drop for NoGraphDepthGuard {
            fn drop(&mut self) {
                self.depth.fetch_sub(1, Ordering::AcqRel);
            }
        }

        let thunk: EagerThunk = Arc::new(f);
        let prev_depth = self.no_graph_depth.fetch_add(1, Ordering::AcqRel);
        let depth_guard = NoGraphDepthGuard {
            depth: Arc::clone(&self.no_graph_depth),
        };

        // Outermost 0 -> 1 transition during an active StepGraph capture: close & launch the open
        // graph segment, release capture guards (while keeping `ScratchArena` frozen so Segment 0's
        // baked scratch VA can never be freed/moved!), and record `thunk` on the replay tape.
        let mut broke_capture = false;
        if prev_depth == 0 {
            let mut cap_slot = self
                .active_capture
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(ref mut st) = *cap_slot {
                broke_capture = true;
                let cursor_now = self.scratch.cursor();
                if st.segment_open {
                    st.segment_open = false;
                    #[cfg(test)]
                    if let Some((msg, recoverable)) = st.fail_no_graph_seg_for_test.take() {
                        #[cfg(feature = "cuda")]
                        if let Ok(cuda) = self.engine.cuda_inner() {
                            cuda.abort_capture_segment(st.varena_guard.take());
                        }
                        self.capturing.store(false, Ordering::Release);
                        st.failed = true;
                        if recoverable && st.segments.is_empty() {
                            st.recoverable_capture_err = Some(Error::Kernel(msg.clone()));
                        }
                        return Err(Error::Kernel(msg));
                    }
                    #[cfg(feature = "cuda")]
                    if self.engine.is_cuda() {
                        let cuda = self.engine.cuda_inner()?;
                        let slot = st.current_slot.take().ok_or_else(|| {
                            st.failed = true;
                            Error::Schedule(
                                "StepGraph internal error: missing active CUDA slot for open segment"
                                    .into(),
                            )
                        })?;
                        let guard = st.varena_guard.take();
                        let end_res = cuda.end_and_launch_capture_segment(slot, guard);
                        if let Err(seg_err) = end_res {
                            self.capturing.store(false, Ordering::Release);
                            st.failed = true;
                            match seg_err {
                                CaptureSegmentError::RecoverableCapture(err)
                                    if st.segments.is_empty() =>
                                {
                                    let msg = err.to_string();
                                    st.recoverable_capture_err = Some(err);
                                    return Err(Error::Kernel(msg));
                                }
                                CaptureSegmentError::RecoverableCapture(err)
                                | CaptureSegmentError::Fatal(err) => {
                                    return Err(err);
                                }
                            }
                        }
                        st.segments.push(GraphSegment::Graph(Some(slot)));
                        st.segment_cursors.push(cursor_now);
                    } else {
                        st.current_slot = None;
                        st.segments.push(GraphSegment::Graph(None));
                        st.segment_cursors.push(cursor_now);
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        st.current_slot = None;
                        st.segments.push(GraphSegment::Graph(None));
                        st.segment_cursors.push(cursor_now);
                    }
                    st.next_seg_idx = st.next_seg_idx.checked_add(1).ok_or_else(|| {
                        st.failed = true;
                        Error::Schedule(
                            "StepGraph exceeded maximum 65535 segments in one block".into(),
                        )
                    })?;
                }
                st.segments.push(GraphSegment::Eager(Arc::clone(&thunk)));
                st.segment_cursors.push(cursor_now);
                self.capturing.store(false, Ordering::Release);
            }
        }
        if broke_capture {
            self.record_timeline_event("graph_break_enter", None);
        }

        // Execute user eager thunk with ZERO capture/runtime locks held (ScratchArena stays frozen!).
        let res = thunk(self);
        drop(depth_guard);

        if broke_capture {
            self.record_timeline_event("graph_break_exit", None);
            let mut cap_slot = self
                .active_capture
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(ref mut st) = *cap_slot {
                if res.is_err() {
                    st.failed = true;
                    return res;
                }
                if st.failed {
                    return res;
                }
                // Outermost 1 -> 0 transition on Ok: re-enter capture for the next segment!
                self.capturing.store(true, Ordering::Release);
                #[cfg(feature = "cuda")]
                if self.engine.is_cuda() {
                    let cuda = match self.engine.cuda_inner() {
                        Ok(c) => c,
                        Err(err) => {
                            self.capturing.store(false, Ordering::Release);
                            st.failed = true;
                            return Err(err);
                        }
                    };
                    let protected: Vec<usize> = st.slot_leases.iter().map(|l| l.slot_idx).collect();
                    let next_lease = match cuda.graph_slot_for(
                        (st.slot_namespace, st.block_id, st.phase_id, st.next_seg_idx, st.structural_fp),
                        &st.owner,
                        &protected,
                        &st.caller_live_slots,
                    ) {
                        Ok(l) => l,
                        Err(err) => { self.capturing.store(false, Ordering::Release); st.failed = true; return Err(err); }
                    };
                    match cuda.begin_capture_segment(next_lease.slot_idx) {
                        Ok(guard) => { st.varena_guard = guard; st.slot_leases.push(next_lease); st.current_slot = Some(next_lease.slot_idx); st.segment_open = true; }
                        Err(seg_err) => { self.capturing.store(false, Ordering::Release); st.failed = true; return Err(seg_err.into_error()); }
                    }
                } else {
                    st.current_slot = None;
                    st.segment_open = true;
                }
                #[cfg(not(feature = "cuda"))]
                {
                    st.current_slot = None;
                    st.segment_open = true;
                }
            }
        }

        res
    }

    /// Current nesting depth of active [`Self::no_graph`] blocks (`0` when not inside `no_graph`).
    #[inline]
    pub fn no_graph_depth(&self) -> usize {
        self.no_graph_depth.load(Ordering::Acquire)
    }

    /// Execute a recorded [`EagerThunk`] during segmented [`crate::v1::graph::StepGraph`] replay
    /// while maintaining exact `no_graph_depth` nesting semantics (panic-safe RAII decrement).
    pub(crate) fn run_replayed_eager_thunk(&mut self, thunk: &EagerThunk) -> Result<()> {
        struct ReplayDepthGuard {
            depth: Arc<AtomicUsize>,
        }
        impl Drop for ReplayDepthGuard {
            fn drop(&mut self) {
                self.depth.fetch_sub(1, Ordering::AcqRel);
            }
        }
        self.no_graph_depth.fetch_add(1, Ordering::AcqRel);
        let _guard = ReplayDepthGuard {
            depth: Arc::clone(&self.no_graph_depth),
        };
        thunk(self)
    }

    /// Execute `f` with a newly allocated output tensor living in the **parent** scratch frame
    /// while all inner intermediates rewind cleanly on exit (zero copy!).
    ///
    /// If `f` returns an error or panics, an RAII rollback guard rewinds the parent scratch
    /// cursor back to its pre-`scoped_out` offset so zero scratch bytes leak.
    pub fn scoped_out(
        &self,
        out_shape: impl IntoShape,
        dtype: DType,
        f: impl FnOnce(&StepCtx, &mut Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        struct ScopedOutRollback<'a> {
            arena: &'a ScratchArena,
            engine: &'a Engine,
            pre_cursor: usize,
            out_alias_group: Option<u64>,
            armed: bool,
        }
        impl Drop for ScopedOutRollback<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.arena.rewind_cursor(self.pre_cursor);
                    if let Some(ag) = self.out_alias_group {
                        self.engine.dry_run_release_alias(ag);
                    }
                }
            }
        }

        let mut rollback = ScopedOutRollback {
            arena: &self.scratch,
            engine: &self.engine,
            pre_cursor: self.scratch.cursor(),
            out_alias_group: None,
            armed: true,
        };
        let mut out = self.alloc(out_shape, dtype)?;
        rollback.out_alias_group = out.alias_group();
        self.scope(|s| f(s, &mut out))?;
        out.validate_live()?;
        rollback.armed = false;
        Ok(out)
    }

    /// First-class row/sequence chunking combinator for 6 GiB VRAM streaming.
    ///
    /// Runs `f` over consecutive `start..end` ranges of width `<= max_chunk_rows`, each inside
    /// a fresh lexical [`Scope`] so peak scratch usage is `O(max_chunk_rows)` rather than
    /// `O(seq_len)`. Polls cancellation at every chunk boundary.
    pub fn chunked(
        &self,
        seq_len: usize,
        max_chunk_rows: usize,
        mut f: impl FnMut(&StepCtx, Range<usize>) -> Result<()>,
    ) -> Result<()> {
        if max_chunk_rows == 0 {
            return Err(Error::Config("chunked max_chunk_rows must be >= 1".into()));
        }
        if seq_len == 0 {
            return Ok(());
        }
        let mut start = 0usize;
        while start < seq_len {
            self.check_cancelled()?;
            let end = start.saturating_add(max_chunk_rows).min(seq_len);
            self.scope(|s| f(s, start..end))?;
            {
                let mut t = self.telemetry.lock().unwrap_or_else(|e| e.into_inner());
                t.chunk_iterations += 1;
            }
            start = end;
        }
        Ok(())
    }

    /// Compute a conservative chunk row count derived from current scratch headroom and
    /// VRAM budget so peak chunked working memory stays safely bounded on 6 GiB GPUs.
    pub fn recommended_chunk_rows(&self, bytes_per_row: usize) -> usize {
        if bytes_per_row == 0 {
            return usize::MAX;
        }
        let vram_target = (self.vram_budget_bytes / 16) as usize;
        let headroom = self
            .scratch
            .capacity_bytes()
            .saturating_sub(self.scratch.cursor());
        let budget = if headroom > 0 {
            headroom.min(vram_target.max(SCRATCH_ALIGN))
        } else {
            vram_target.max(SCRATCH_ALIGN)
        };
        let raw_rows = (budget / bytes_per_row).max(1);
        if raw_rows >= 64 {
            (raw_rows / 64) * 64
        } else {
            raw_rows
        }
    }

    /// Upload a host BF16 buffer into a device/engine-backed persistent tensor; rejected loudly
    /// while CUDA graph capture is active.
    pub fn from_host_bf16(&self, data: &[u8], shape: impl IntoShape) -> Result<Tensor> {
        self.reject_if_capturing("from_host_bf16")?;
        let shape = shape.into_shape()?;
        let expected_bytes = shape.byte_len(DType::Bf16)?;
        if data.len() != expected_bytes {
            return Err(Error::Config(format!(
                "from_host_bf16 byte length {} does not match shape {:?} bf16 ({expected_bytes} B)",
                data.len(),
                shape.as_slice()
            )));
        }
        self.record_host_transfer();
        let id = NEXT_PERSISTENT_ID.fetch_add(1, Ordering::Relaxed);
        let backing = self.engine.upload_persistent_bytes(data)?;
        self.observe_verifier_persistent(expected_bytes as u64);
        let handle = Arc::new(PersistentHandle::with_backing(
            id,
            expected_bytes,
            None,
            backing,
        ));
        Tensor::from_persistent(handle, shape, DType::Bf16)
    }

    /// Upload a host FP16 buffer into a device/engine-backed persistent tensor; rejected loudly
    /// while CUDA graph capture is active.
    pub fn from_host_fp16(&self, data: &[u8], shape: impl IntoShape) -> Result<Tensor> {
        self.reject_if_capturing("from_host_fp16")?;
        let shape = shape.into_shape()?;
        let expected_bytes = shape.byte_len(DType::Fp16)?;
        if data.len() != expected_bytes {
            return Err(Error::Config(format!(
                "from_host_fp16 byte length {} does not match shape {:?} fp16 ({expected_bytes} B)",
                data.len(),
                shape.as_slice()
            )));
        }
        self.record_host_transfer();
        let id = NEXT_PERSISTENT_ID.fetch_add(1, Ordering::Relaxed);
        let backing = self.engine.upload_persistent_bytes(data)?;
        self.observe_verifier_persistent(expected_bytes as u64);
        let handle = Arc::new(PersistentHandle::with_backing(
            id,
            expected_bytes,
            None,
            backing,
        ));
        Tensor::from_persistent(handle, shape, DType::Fp16)
    }

    /// Upload a host F32 slice encoded as FP16 into a device/engine-backed persistent tensor.
    pub fn from_host_f32_as_fp16(&self, data: &[f32], shape: impl IntoShape) -> Result<Tensor> {
        let shape = shape.into_shape()?;
        let expected_elems = shape.numel()?;
        if data.len() != expected_elems {
            return Err(Error::Config(format!(
                "from_host_f32_as_fp16 length {} does not match shape {:?} ({expected_elems} elems)",
                data.len(),
                shape.as_slice()
            )));
        }
        let bytes = encode_f32_to_bytes(data, DType::Fp16)?;
        self.from_host_fp16(&bytes, shape)
    }

    /// Upload a host F32 buffer into a device/engine-backed persistent tensor; rejected loudly
    /// while CUDA graph capture is active.
    pub fn from_host_f32(&self, data: &[f32], shape: impl IntoShape) -> Result<Tensor> {
        self.reject_if_capturing("from_host_f32")?;
        let shape = shape.into_shape()?;
        let expected_elems = shape.numel()?;
        if data.len() != expected_elems {
            return Err(Error::Config(format!(
                "from_host_f32 length {} does not match shape {:?} ({expected_elems} elems)",
                data.len(),
                shape.as_slice()
            )));
        }
        let bytes = encode_f32_to_bytes(data, DType::F32)?;
        self.record_host_transfer();
        let id = NEXT_PERSISTENT_ID.fetch_add(1, Ordering::Relaxed);
        let backing = self.engine.upload_persistent_bytes(&bytes)?;
        self.observe_verifier_persistent(bytes.len() as u64);
        let handle = Arc::new(PersistentHandle::with_backing(
            id,
            bytes.len(),
            None,
            backing,
        ));
        Tensor::from_persistent(handle, shape, DType::F32)
    }

    /// Upload a host I32 buffer into a device/engine-backed persistent tensor; rejected loudly
    /// while CUDA graph capture is active.
    pub fn from_host_i32(&self, data: &[i32], shape: impl IntoShape) -> Result<Tensor> {
        self.reject_if_capturing("from_host_i32")?;
        let shape = shape.into_shape()?;
        let expected_elems = shape.numel()?;
        if data.len() != expected_elems {
            return Err(Error::Config(format!(
                "from_host_i32 length {} does not match shape {:?} ({expected_elems} elems)",
                data.len(),
                shape.as_slice()
            )));
        }
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.record_host_transfer();
        let id = NEXT_PERSISTENT_ID.fetch_add(1, Ordering::Relaxed);
        let backing = self.engine.upload_persistent_bytes(&bytes)?;
        self.observe_verifier_persistent(bytes.len() as u64);
        let handle = Arc::new(PersistentHandle::with_backing(
            id,
            bytes.len(),
            None,
            backing,
        ));
        Tensor::from_persistent(handle, shape, DType::I32)
    }

    /// Upload a host `u64` device-pointer / index table into a stream-ordered persistent `I64`
    /// tensor; rejected loudly while CUDA graph capture is active.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn from_host_u64(&self, data: &[u64], shape: impl IntoShape) -> Result<Tensor> {
        self.reject_if_capturing("from_host_u64")?;
        let shape = shape.into_shape()?;
        let expected_elems = shape.numel()?;
        if data.len() != expected_elems {
            return Err(Error::Config(format!(
                "from_host_u64 length {} does not match shape {:?} ({expected_elems} elems)",
                data.len(),
                shape.as_slice()
            )));
        }
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.record_host_transfer();
        let id = NEXT_PERSISTENT_ID.fetch_add(1, Ordering::Relaxed);
        let backing = self.engine.upload_persistent_bytes(&bytes)?;
        self.observe_verifier_persistent(bytes.len() as u64);
        let handle = Arc::new(PersistentHandle::with_backing(
            id,
            bytes.len(),
            None,
            backing,
        ));
        Tensor::from_persistent(handle, shape, DType::I64)
    }

    /// Upload a host F32 slice encoded as BF16 into a device/engine-backed persistent tensor.
    pub fn from_host_f32_as_bf16(&self, data: &[f32], shape: impl IntoShape) -> Result<Tensor> {
        let shape = shape.into_shape()?;
        let expected_elems = shape.numel()?;
        if data.len() != expected_elems {
            return Err(Error::Config(format!(
                "from_host_f32_as_bf16 length {} does not match shape {:?} ({expected_elems} elems)",
                data.len(),
                shape.as_slice()
            )));
        }
        let bytes = encode_f32_to_bytes(data, DType::Bf16)?;
        self.from_host_bf16(&bytes, shape)
    }

    /// Update an existing persistent or scratch BF16 tensor in-place from host bytes (preserving
    /// its VA across denoising steps and warm-runner calls, and allowing zero-allocation host-to-
    /// scratch streaming); rejected loudly during CUDA graph capture.
    pub fn upload_bf16_into(&self, dst: &mut Tensor, data: &[u8]) -> Result<()> {
        self.reject_if_capturing("upload_bf16_into")?;
        if dst.dtype() != DType::Bf16 {
            return Err(Error::Config(format!(
                "upload_bf16_into requires BF16 destination tensor, got {}",
                dst.dtype()
            )));
        }
        self.record_host_transfer();
        self.engine.upload_into_tensor_bytes(dst, data)?;
        dst.bump_write_version();
        Ok(())
    }

    /// Update an existing persistent FP32 tensor in-place from an `f32` slice (preserving its VA
    /// across denoising steps and warm-runner calls); rejected loudly during CUDA graph capture.
    pub fn upload_f32_into(&self, dst: &mut Tensor, data: &[f32]) -> Result<()> {
        self.reject_if_capturing("upload_f32_into")?;
        if dst.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "upload_f32_into requires F32 destination tensor, got {}",
                dst.dtype()
            )));
        }
        if data.len() != dst.numel() {
            return Err(Error::Config(format!(
                "upload_f32_into length {} != tensor numel {} (shape {:?})",
                data.len(),
                dst.numel(),
                dst.shape()
            )));
        }
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.record_host_transfer();
        self.engine.upload_into_persistent(dst, &bytes)?;
        dst.bump_write_version();
        Ok(())
    }

    /// Update an existing persistent BF16 tensor in-place from an `f32` slice; rejected loudly
    /// during CUDA graph capture.
    pub fn upload_f32_as_bf16_into(&self, dst: &mut Tensor, data: &[f32]) -> Result<()> {
        if data.len() != dst.numel() {
            return Err(Error::Config(format!(
                "upload_f32_as_bf16_into length {} != tensor numel {} (shape {:?})",
                data.len(),
                dst.numel(),
                dst.shape()
            )));
        }
        let bytes = encode_f32_to_bytes(data, DType::Bf16)?;
        self.upload_bf16_into(dst, &bytes)
    }

    /// Upload contiguous host bytes into an existing contiguous `Persistent` or `Scratch` tensor
    /// in-place; rejected loudly while CUDA graph capture is active.
    pub(crate) fn upload_bytes_into(&self, dst: &mut Tensor, data: &[u8]) -> Result<()> {
        self.reject_if_capturing("upload_bytes_into")?;
        dst.validate_live()?;
        self.record_host_transfer();
        self.engine.upload_into_tensor_bytes(dst, data)?;
        dst.bump_write_version();
        Ok(())
    }

    /// Download a tensor's contiguous bytes from GPU or CPU storage; rejected loudly while CUDA
    /// graph capture is active or if a scratch tensor has escaped its scope.
    pub fn to_host_bytes(&self, tensor: &Tensor) -> Result<Vec<u8>> {
        self.reject_if_capturing("to_host_bytes")?;
        tensor.validate_live()?;
        self.record_host_transfer();
        self.engine.download_tensor_bytes(tensor)
    }

    /// Download and decode a contiguous tensor as `Vec<f32>`.
    pub fn to_host_f32(&self, tensor: &Tensor) -> Result<Vec<f32>> {
        let bytes = self.to_host_bytes(tensor)?;
        decode_bytes_to_f32(&bytes, tensor.dtype())
    }

    /// Shard a full-sequence tensor onto this rank's local sequence slice under Ulysses SP.
    ///
    /// Zero-copy no-op when `world_size() == 1`. Uses axis `0` for 2D/3D tensors (`[S, D]` /
    /// `[S, H, D]`) and axis `1` for 4D tensors (`[B, S, H, D]`).
    pub fn shard_sequence(&self, full: &Tensor) -> Result<Tensor> {
        full.validate_live()?;
        let seq_dim: isize = if full.ndim() == 4 { 1 } else { 0 };
        self.shard_sequence_dim(full, seq_dim)
    }

    /// Shard `full` along explicit sequence axis `seq_dim` for this rank's Ulysses SP slice.
    pub fn shard_sequence_dim(&self, full: &Tensor, seq_dim: isize) -> Result<Tensor> {
        full.validate_live()?;
        let Some(ref pg) = self.dist else {
            return Ok(full.clone());
        };
        if !pg.is_distributed() {
            return Ok(full.clone());
        }
        let seq_len = full.dim(seq_dim)?;
        let plan = pg.ulysses_plan(seq_len, 1, 1)?;
        let start = plan.seq_offset(pg.rank());
        let len = plan.seq_count(pg.rank());
        full.narrow(seq_dim, start, len)
    }

    /// Gather this rank's local sequence shard back into the full sequence tensor.
    ///
    /// Zero-copy no-op when `world_size() == 1`. When `world_size() > 1`, requires equal-sized
    /// shards across ranks and rejects 4D inputs with `batch > 1` loudly (since `ncclAllGather`
    /// concatenates along the outer axis).
    pub fn gather_sequence(&self, local: &Tensor) -> Result<Tensor> {
        local.validate_live()?;
        let Some(ref pg) = self.dist else {
            return Ok(local.clone());
        };
        if !pg.is_distributed() {
            return Ok(local.clone());
        }
        if self.is_capturing() {
            return Err(Error::Schedule(
                "gather_sequence (NCCL AllGather) cannot run inside a CUDA graph capture segment; wrap it in ctx.no_graph(...)".into(),
            ));
        }
        if local.ndim() == 4 && local.dim(0)? != 1 {
            return Err(Error::Unsupported(format!(
                "gather_sequence on 4D [B, S, H, D] tensor requires batch=1 (got shape {:?}); gather [S, H, D] or per-batch slice instead",
                local.shape()
            )));
        }
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let local_c = local.contiguous(self)?;
            let mut full_shape = local_c.dim_vec();
            let seq_axis = if full_shape.len() == 4 { 1 } else { 0 };
            full_shape.as_mut_slice()[seq_axis] = full_shape[seq_axis]
                .checked_mul(pg.world_size())
                .ok_or_else(|| Error::Config("gather_sequence output shape overflow".into()))?;
            let out = self.alloc(full_shape, local_c.dtype())?;
            let _verify = self.enter_verified_op("all_gather", &[&out]);
            let cuda = self.engine.cuda_inner()?;
            let send_va = cuda.resolve_va(&local_c)?;
            let recv_va = cuda.resolve_va(&out)?;
            pg.all_gather_bytes(&self.engine, send_va, recv_va, local_c.byte_len())?;
            return Ok(out);
        }
        if self.engine.is_dry_run() {
            let (mut shape, ax) = (local.dim_vec(), if local.ndim() == 4 { 1 } else { 0 });
            shape.as_mut_slice()[ax] = shape[ax].checked_mul(pg.world_size()).ok_or_else(|| Error::Config("gather_sequence output shape overflow".into()))?;
            let out = self.alloc(shape, local.dtype())?;
            self.engine.dry_run_record_collective_per_rank(&vec![out.byte_len() as u64; pg.world_size()]);
            self.engine.dry_run_record_op("all_gather", &[local], &[&out], None);
            return Ok(out);
        }
        Err(Error::Unsupported(format!(
            "gather_sequence with world_size={} requires a live multi-GPU NCCL ProcessGroup",
            pg.world_size()
        )))
    }

    /// Gather this rank's local sequence shard when the global sequence length is explicitly
    /// known (validates even divisibility for `ncclAllGather` and rejects uneven shards loudly).
    pub fn gather_sequence_exact(&self, local: &Tensor, global_seq_len: usize) -> Result<Tensor> {
        local.validate_live()?;
        let Some(ref pg) = self.dist else {
            return Ok(local.clone());
        };
        if !pg.is_distributed() {
            return Ok(local.clone());
        }
        if self.is_capturing() {
            return Err(Error::Schedule(
                "gather_sequence (NCCL AllGather) cannot run inside a CUDA graph capture segment; wrap it in ctx.no_graph(...)".into(),
            ));
        }
        if !global_seq_len.is_multiple_of(pg.world_size()) {
            return Err(Error::Unsupported(format!(
                "gather_sequence_exact requires global_seq_len ({global_seq_len}) divisible by world_size ({}); uneven NCCL AllGather requires padded shards",
                pg.world_size()
            )));
        }
        let seq_axis = if local.ndim() == 4 { 1 } else { 0 };
        let expected_local = global_seq_len / pg.world_size();
        if local.dim(seq_axis)? != expected_local {
            return Err(Error::Config(format!(
                "gather_sequence_exact local seq len {} != expected {expected_local} (global={global_seq_len}, world_size={})",
                local.dim(seq_axis)?,
                pg.world_size()
            )));
        }
        self.gather_sequence(local)
    }

    /// Gather uneven (including zero-row) per-rank sequence shards onto `dst_rank` via grouped P2P
    /// `ncclSend`/`ncclRecv` + local D2D copy.
    ///
    /// - Row axis is `1` for 4D `[1, S, H, D]` tensors and `0` for 2D/3D `[S, ...]` tensors.
    /// - Only `dst_rank` allocates the full `[..., sum(row_counts), ...]` output tensor
    ///   (`Ok(Some(out))`); non-destination ranks return `Ok(None)` with zero wasted VRAM.
    /// - Zero-copy no-op when `world_size() == 1` (returns `Ok(Some(local.clone()))`).
    pub fn gather_sequence_ragged(
        &self,
        local: &Tensor,
        row_counts: &[usize],
        dst_rank: usize,
    ) -> Result<Option<Tensor>> {
        let seq_axis = if local.ndim() == 4 { 1 } else { 0 };
        self.gather_sequence_ragged_dim(local, seq_axis, row_counts, dst_rank)
    }

    /// Gather uneven (including zero-row) per-rank sequence shards along `seq_axis` onto
    /// `dst_rank` via grouped P2P `ncclSend`/`ncclRecv`.
    ///
    /// All dimensions before `seq_axis` must equal `1` so rows along `seq_axis` are contiguous.
    pub fn gather_sequence_ragged_dim(
        &self,
        local: &Tensor,
        seq_axis: usize,
        row_counts: &[usize],
        dst_rank: usize,
    ) -> Result<Option<Tensor>> {
        local.validate_live()?;
        if seq_axis >= local.ndim() {
            return Err(Error::Config(format!(
                "gather_sequence_ragged_dim seq_axis ({seq_axis}) out of bounds for rank {}",
                local.ndim()
            )));
        }
        for ax in 0..seq_axis {
            if local.dim(ax as isize)? != 1 {
                return Err(Error::Unsupported(format!(
                    "gather_sequence_ragged_dim requires leading dim[{ax}] == 1 (got shape {:?})",
                    local.shape()
                )));
            }
        }
        let world_size = self.world_size();
        let rank = self.rank();
        if row_counts.len() != world_size {
            return Err(Error::Config(format!(
                "gather_sequence_ragged_dim row_counts len ({}) != world_size ({world_size})",
                row_counts.len()
            )));
        }
        if dst_rank >= world_size {
            return Err(Error::Config(format!(
                "gather_sequence_ragged_dim dst_rank ({dst_rank}) >= world_size ({world_size})"
            )));
        }
        let local_rows = local.dim(seq_axis as isize)?;
        if local_rows != row_counts[rank] {
            return Err(Error::Config(format!(
                "gather_sequence_ragged_dim rank {rank} local dim[{seq_axis}] ({local_rows}) != row_counts[{rank}] ({})",
                row_counts[rank]
            )));
        }
        let Some(ref pg) = self.dist else {
            return Ok(Some(local.clone()));
        };
        if !pg.is_distributed() {
            return Ok(Some(local.clone()));
        }
        if self.is_capturing() {
            return Err(Error::Schedule(
                "gather_sequence_ragged cannot run inside a CUDA graph capture segment; wrap it in ctx.no_graph(...)".into(),
            ));
        }

        let tail_elems: usize = local.shape()[seq_axis + 1..]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Config("gather_sequence_ragged tail element overflow".into()))?;
        let row_bytes = tail_elems
            .checked_mul(local.dtype().byte_size())
            .ok_or_else(|| Error::Config("gather_sequence_ragged row byte overflow".into()))?;
        let total_rows: usize = row_counts
            .iter()
            .try_fold(0usize, |acc, &r| acc.checked_add(r))
            .ok_or_else(|| Error::Config("gather_sequence_ragged total rows overflow".into()))?;
        let rank_byte_counts: Vec<usize> = row_counts
            .iter()
            .map(|&r| {
                r.checked_mul(row_bytes).ok_or_else(|| {
                    Error::Config("gather_sequence_ragged rank byte count overflow".into())
                })
            })
            .collect::<Result<Vec<_>>>()?;

        #[cfg(not(feature = "cuda"))]
        let _ = (total_rows, &rank_byte_counts);
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let send_bytes = rank_byte_counts[rank];
            let local_c = if send_bytes > 0 {
                Some(local.contiguous(self)?)
            } else {
                None
            };
            let out_opt = if rank == dst_rank {
                let mut full_shape = local.dim_vec();
                full_shape.as_mut_slice()[seq_axis] = total_rows;
                Some(self.alloc(full_shape, local.dtype())?)
            } else {
                None
            };
            let _verify = match out_opt.as_ref() {
                Some(o) => self.enter_verified_op("gather_ragged", &[o]),
                None => self.enter_verified_op("gather_ragged", &[]),
            };
            let cuda = self.engine.cuda_inner()?;
            let send_va = match local_c.as_ref() {
                Some(t) => Some(cuda.resolve_va(t)?),
                None => None,
            };
            let recv_va = match out_opt.as_ref() {
                Some(t) if total_rows > 0 && row_bytes > 0 => Some(cuda.resolve_va(t)?),
                _ => None,
            };
            pg.gather_bytes_ragged(
                &self.engine,
                send_va,
                send_bytes,
                &rank_byte_counts,
                recv_va,
                dst_rank,
            )?;
            return Ok(out_opt);
        }
        if self.engine.is_dry_run() {
            let total_bytes = (total_rows as u64).saturating_mul(row_bytes as u64);
            let per_rank: Vec<u64> = (0..world_size).map(|r| if r == dst_rank { total_bytes } else { rank_byte_counts[r] as u64 }).collect();
            self.engine.dry_run_record_collective_per_rank(&per_rank);
            if rank == dst_rank {
                let mut shape = local.dim_vec();
                shape.as_mut_slice()[seq_axis] = total_rows;
                let out = self.alloc(shape, local.dtype())?;
                self.engine.dry_run_record_op("gather_ragged", &[local], &[&out], None);
                return Ok(Some(out));
            }
            self.engine.dry_run_record_op("gather_ragged", &[local], &[], None);
            return Ok(None);
        }
        Err(Error::Unsupported(format!(
            "gather_sequence_ragged with world_size={} requires a live multi-GPU NCCL ProcessGroup",
            pg.world_size()
        )))
    }

    /// All-gather uneven (including zero-row) per-rank sequence shards along `seq_axis` onto
    /// every rank via grouped P2P `ncclSend`/`ncclRecv`.
    ///
    /// All dimensions before `seq_axis` must equal `1` so rows along `seq_axis` are contiguous.
    pub fn all_gather_sequence_ragged_dim(
        &self,
        local: &Tensor,
        seq_axis: usize,
        row_counts: &[usize],
    ) -> Result<Tensor> {
        local.validate_live()?;
        if seq_axis >= local.ndim() {
            return Err(Error::Config(format!(
                "all_gather_sequence_ragged_dim seq_axis ({seq_axis}) out of bounds for rank {}",
                local.ndim()
            )));
        }
        for ax in 0..seq_axis {
            if local.dim(ax as isize)? != 1 {
                return Err(Error::Unsupported(format!(
                    "all_gather_sequence_ragged_dim requires leading dim[{ax}] == 1 (got shape {:?})",
                    local.shape()
                )));
            }
        }
        let world_size = self.world_size();
        let rank = self.rank();
        if row_counts.len() != world_size {
            return Err(Error::Config(format!(
                "all_gather_sequence_ragged_dim row_counts len ({}) != world_size ({world_size})",
                row_counts.len()
            )));
        }
        let local_rows = local.dim(seq_axis as isize)?;
        if local_rows != row_counts[rank] {
            return Err(Error::Config(format!(
                "all_gather_sequence_ragged_dim rank {rank} local dim[{seq_axis}] ({local_rows}) != row_counts[{rank}] ({})",
                row_counts[rank]
            )));
        }
        let Some(ref pg) = self.dist else {
            return Ok(local.clone());
        };
        if !pg.is_distributed() {
            return Ok(local.clone());
        }
        if self.is_capturing() {
            return Err(Error::Schedule(
                "all_gather_sequence_ragged cannot run inside a CUDA graph capture segment; wrap it in ctx.no_graph(...)".into(),
            ));
        }

        let tail_elems: usize = local.shape()[seq_axis + 1..]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                Error::Config("all_gather_sequence_ragged tail element overflow".into())
            })?;
        let row_bytes = tail_elems
            .checked_mul(local.dtype().byte_size())
            .ok_or_else(|| Error::Config("all_gather_sequence_ragged row byte overflow".into()))?;
        let total_rows: usize = row_counts
            .iter()
            .try_fold(0usize, |acc, &r| acc.checked_add(r))
            .ok_or_else(|| {
                Error::Config("all_gather_sequence_ragged total rows overflow".into())
            })?;
        let rank_byte_counts: Vec<usize> = row_counts
            .iter()
            .map(|&r| {
                r.checked_mul(row_bytes).ok_or_else(|| {
                    Error::Config("all_gather_sequence_ragged rank byte count overflow".into())
                })
            })
            .collect::<Result<Vec<_>>>()?;

        #[cfg(not(feature = "cuda"))]
        let _ = (total_rows, &rank_byte_counts);
        #[cfg(feature = "cuda")]
        if self.engine.is_cuda() {
            let send_bytes = rank_byte_counts[rank];
            let local_c = if send_bytes > 0 {
                Some(local.contiguous(self)?)
            } else {
                None
            };
            let mut full_shape = local.dim_vec();
            full_shape.as_mut_slice()[seq_axis] = total_rows;
            let out = self.alloc(full_shape, local.dtype())?;
            let _verify = self.enter_verified_op("all_gather_ragged", &[&out]);
            if total_rows > 0 && row_bytes > 0 {
                let cuda = self.engine.cuda_inner()?;
                let send_va = match local_c.as_ref() {
                    Some(t) => Some(cuda.resolve_va(t)?),
                    None => None,
                };
                let recv_va = cuda.resolve_va(&out)?;
                pg.all_gather_bytes_ragged(
                    &self.engine,
                    send_va,
                    send_bytes,
                    &rank_byte_counts,
                    recv_va,
                )?;
            }
            return Ok(out);
        }
        if self.engine.is_dry_run() {
            let total_bytes = (total_rows as u64).saturating_mul(row_bytes as u64);
            self.engine.dry_run_record_collective_per_rank(&vec![total_bytes; world_size]);
            let mut shape = local.dim_vec();
            shape.as_mut_slice()[seq_axis] = total_rows;
            let out = self.alloc(shape, local.dtype())?;
            self.engine.dry_run_record_op("all_gather_ragged", &[local], &[&out], None);
            return Ok(out);
        }
        Err(Error::Unsupported(format!(
            "all_gather_sequence_ragged with world_size={} requires a live multi-GPU NCCL ProcessGroup",
            pg.world_size()
        )))
    }

    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    #[inline]
    pub fn dist(&self) -> Option<&Arc<ProcessGroup>> {
        self.dist.as_ref()
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.dist.as_ref().map_or(1, |d| d.world_size())
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.dist.as_ref().map_or(0, |d| d.rank())
    }

    /// Validate that `tensor` is still live (has not escaped a rewound scratch scope).
    pub fn validate_tensor(&self, tensor: &Tensor) -> Result<()> {
        tensor.validate_live()
    }

    /// Poll the cancellation token, returning an error if cancelled.
    pub fn check_cancelled(&self) -> Result<()> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(Error::Schedule("execution cancelled by caller".into()));
        }
        Ok(())
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn cancel_token(&self) -> &Arc<AtomicBool> {
        &self.cancel
    }

    #[inline]
    pub fn is_capturing(&self) -> bool {
        self.capturing.load(Ordering::Acquire)
    }

    #[inline]
    pub fn scratch(&self) -> &ScratchArena {
        &self.scratch
    }

    #[inline]
    pub fn quant_policy(&self) -> &QuantPolicy {
        &self.quant_policy
    }

    #[inline]
    pub fn attn_policy(&self) -> &AttentionPolicy {
        &self.attn_policy
    }

    #[inline]
    pub fn loras(&self) -> &Arc<LoraSet> {
        &self.loras
    }

    #[inline]
    pub fn vram_budget_bytes(&self) -> u64 {
        self.vram_budget_bytes
    }

    /// Snapshot current execution & scratch telemetry (including live VMM telemetry if active).
    pub fn telemetry(&self) -> StepTelemetry {
        let mut snap = self
            .telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        snap.scratch_high_water_bytes = self.scratch.high_water_bytes();
        snap.scratch_capacity_bytes = self.scratch.capacity_bytes();
        snap.scratch_allocations = self.scratch.alloc_count();
        snap.scope_entries = self.scratch.scope_entries();
        snap.vmm = self.engine.vmm_telemetry();
        snap
    }

    fn reject_if_capturing(&self, op: &str) -> Result<()> {
        if self.is_capturing() {
            return Err(Error::Schedule(format!(
                "host transfer {op} is forbidden during CUDA graph capture"
            )));
        }
        Ok(())
    }

    fn record_host_transfer(&self) {
        let mut t = self.telemetry.lock().unwrap_or_else(|e| e.into_inner());
        t.host_transfers += 1;
    }

    pub(crate) fn capturing_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.capturing)
    }

    pub(crate) fn active_capture_slot(&self) -> Arc<Mutex<Option<ActiveCaptureState>>> {
        Arc::clone(&self.active_capture)
    }

    pub(crate) fn record_block_executed(&self) {
        let mut t = self.telemetry.lock().unwrap_or_else(|e| e.into_inner());
        t.blocks_executed += 1;
    }

    pub(crate) fn record_graph_capture(&self) {
        let mut t = self.telemetry.lock().unwrap_or_else(|e| e.into_inner());
        t.graph_captures += 1;
    }

    pub(crate) fn record_graph_replay(&self) {
        let mut t = self.telemetry.lock().unwrap_or_else(|e| e.into_inner());
        t.graph_replays += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_arena_deterministic_offsets_across_step_replays() {
        let ctx = StepCtx::new(1024 * 1024);
        let run_step = |c: &StepCtx| -> Vec<usize> {
            c.begin_step();
            let mut offsets = Vec::new();
            let a = c.alloc([64, 128], DType::Bf16).unwrap();
            offsets.push(a.scratch_byte_offset().unwrap());
            c.scope(|s| {
                let b = s.alloc([32, 64], DType::F32).unwrap();
                let d = s.alloc([17], DType::U8).unwrap(); // verifies 256B alignment
                offsets.push(b.scratch_byte_offset().unwrap());
                offsets.push(d.scratch_byte_offset().unwrap());
                Ok(())
            })
            .unwrap();
            let e = c.alloc([16, 16], DType::Bf16).unwrap();
            offsets.push(e.scratch_byte_offset().unwrap());
            offsets
        };

        let step1 = run_step(&ctx);
        let step2 = run_step(&ctx);
        let step3 = run_step(&ctx);
        assert_eq!(step1, step2);
        assert_eq!(step2, step3);
        for &off in &step1 {
            assert_eq!(off % SCRATCH_ALIGN, 0, "offset {off} must be 256B aligned");
        }
        // `e` after scope exit reuses exact offset of `b`!
        assert_eq!(step1[3], step1[1]);
    }

    #[test]
    fn scope_exact_rewind_scoped_out_parent_retention_and_escape_detection() {
        let ctx = StepCtx::new(1024 * 1024);
        ctx.begin_step();
        assert_eq!(ctx.scratch().cursor(), 0);

        // Escaping scratch tensor from scope() is caught deterministically on CPU!
        let escaped = ctx
            .scope(|s| {
                let tmp = s.alloc([8, 16], DType::Bf16)?;
                assert!(tmp.is_live());
                assert!(tmp.validate_live().is_ok());
                Ok(tmp)
            })
            .unwrap();
        assert_eq!(
            ctx.scratch().cursor(),
            0,
            "scope must rewind cursor to exact mark"
        );
        assert!(!escaped.is_live());
        assert!(escaped.validate_live().is_err());
        assert!(ctx.validate_tensor(&escaped).is_err());
        assert!(escaped.view([128isize]).is_err());

        // Error inside scope still rewinds cursor cleanly via RAII Drop!
        let err_res: Result<()> = ctx.scope(|s| {
            let _t = s.alloc([64, 64], DType::F32)?;
            assert!(s.scratch().cursor() > 0);
            Err(Error::Config("simulated error".into()))
        });
        assert!(err_res.is_err());
        assert_eq!(ctx.scratch().cursor(), 0);

        // scoped_out allocates `out` in parent frame and rewinds all inner intermediates!
        let mut escaped_inner: Option<Tensor> = None;
        let out = ctx
            .scoped_out([16, 32], DType::Bf16, |s, out_t| {
                assert!(out_t.is_live());
                let inner = s.alloc([128, 128], DType::F32)?;
                assert!(inner.is_live());
                escaped_inner = Some(inner);
                Ok(())
            })
            .unwrap();
        let expected_cursor = align_up_256(16 * 32 * 2);
        assert_eq!(ctx.scratch().cursor(), expected_cursor);
        assert!(out.is_live());
        assert!(out.validate_live().is_ok());
        assert!(out.view([512isize]).is_ok());
        // Inner intermediate escaped from scoped_out is invalidated!
        let inner = escaped_inner.unwrap();
        assert!(!inner.is_live());
        assert!(inner.validate_live().is_err());

        // begin_step invalidates previous step's parent-frame tensor too!
        ctx.begin_step();
        assert!(!out.is_live());
        assert!(out.validate_live().is_err());

        // Nested scopes: inner rewind invalidates inner only; outer remains live until outer exits!
        let outer_t = ctx
            .scope(|outer| {
                let a = outer.alloc([4, 4], DType::Bf16)?;
                let inner_escaped = outer.scope(|inner| inner.alloc([8, 8], DType::Bf16))?;
                assert!(!inner_escaped.is_live());
                assert!(a.is_live());
                let like = outer.alloc_like(&a)?;
                assert_eq!(like.shape(), a.shape());
                assert_eq!(like.dtype(), a.dtype());
                Ok(a)
            })
            .unwrap();
        assert!(!outer_t.is_live());

        // Persistent tensors survive begin_step() and scopes!
        let p = ctx.alloc_persistent([2, 4], DType::F32).unwrap();
        ctx.begin_step();
        assert!(p.is_live());
        assert!(p.validate_live().is_ok());
    }

    #[test]
    fn chunked_enforces_o_chunk_peak_scratch_invariant() {
        let ctx = StepCtx::new(4 * 1024 * 1024);
        ctx.begin_step();

        let seq_len = 109_000usize; // MiniMax-H3 scale token count
        let max_chunk_rows = 2_048usize;
        let dim = 256usize;
        let mut covered = 0usize;
        let mut chunks_seen = 0usize;

        ctx.chunked(seq_len, max_chunk_rows, |s, range| {
            let rows = range.end - range.start;
            assert!(rows <= max_chunk_rows);
            // Allocate two chunk-sized intermediates per chunk
            let _a = s.alloc([rows, dim], DType::Bf16)?;
            let _b = s.alloc([rows, dim], DType::Bf16)?;
            covered += rows;
            chunks_seen += 1;
            Ok(())
        })
        .unwrap();

        assert_eq!(covered, seq_len);
        assert_eq!(chunks_seen, seq_len.div_ceil(max_chunk_rows));
        assert_eq!(ctx.scratch().cursor(), 0);
        let expected_peak = 2 * align_up_256(max_chunk_rows * dim * 2);
        assert_eq!(
            ctx.scratch().high_water_bytes(),
            expected_peak,
            "peak scratch must be O(max_chunk_rows), NOT O(seq_len)"
        );
        let full_seq_bytes = 2 * seq_len * dim * 2;
        assert!(ctx.scratch().high_water_bytes() * 40 < full_seq_bytes);

        // recommended_chunk_rows returns a sensible positive multiple of 64
        let rec = ctx.recommended_chunk_rows(dim * 2 * 4);
        assert!(rec >= 64 && rec.is_multiple_of(64));

        // chunked overflow guard: max_chunk_rows = usize::MAX must not overflow `start + max_chunk_rows`
        let mut ranges = Vec::new();
        ctx.chunked(10, usize::MAX, |_s, r| {
            ranges.push(r);
            Ok(())
        })
        .unwrap();
        assert_eq!(ranges, vec![0..10]);
    }

    #[test]
    fn align_up_overflow_and_scoped_out_rollback_on_error_and_panic() {
        // Overflow-safe alignment & ScratchArena::new / alloc_bytes
        assert_eq!(checked_align_up_256(usize::MAX), None);
        assert_eq!(align_up_256(usize::MAX), usize::MAX & !(SCRATCH_ALIGN - 1));
        let huge = ScratchArena::new(usize::MAX);
        assert_eq!(huge.capacity_bytes(), usize::MAX & !(SCRATCH_ALIGN - 1));
        assert!(huge.alloc_bytes(usize::MAX).is_err());

        // scoped_out rolls back parent cursor on Err!
        let ctx = StepCtx::new(64 * 1024);
        ctx.begin_step();
        let _prefix = ctx.alloc([8, 8], DType::Bf16).unwrap();
        let pre_cursor = ctx.scratch().cursor();
        assert!(pre_cursor > 0);

        let err = ctx.scoped_out([32, 32], DType::F32, |s, _out| {
            let _inner = s.alloc([16, 16], DType::F32)?;
            Err(Error::Config("simulated scoped_out failure".into()))
        });
        assert!(err.is_err());
        assert_eq!(
            ctx.scratch().cursor(),
            pre_cursor,
            "scoped_out must rewind parent cursor on Err"
        );

        // scoped_out rolls back parent cursor on panic!
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ctx.scoped_out([32, 32], DType::F32, |s, _out| {
                let _inner = s.alloc([16, 16], DType::F32)?;
                panic!("simulated scoped_out panic");
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(
            ctx.scratch().cursor(),
            pre_cursor,
            "scoped_out must rewind parent cursor on panic"
        );
    }

    #[test]
    fn step_telemetry_timeline_json_export() {
        let ctx = StepCtx::new(64 * 1024).with_timeline(true);
        ctx.begin_step();
        ctx.scope(|s| {
            let _a = s.alloc([32, 32], DType::Bf16)?;
            s.record_timeline_event("vmm_pin", Some("block_0"));
            Ok(())
        })
        .unwrap();
        let json = ctx.export_timeline_json().unwrap();
        let parsed: StepTelemetry = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.step_index, 1);
        assert!(parsed.scratch_high_water_bytes >= 32 * 32 * 2);
        assert!(parsed.timeline.iter().any(|e| e.kind == "begin_step"));
        assert!(parsed.timeline.iter().any(|e| e.kind == "scope_enter"));
        assert!(parsed.timeline.iter().any(|e| e.kind == "scope_exit"));
        assert!(
            parsed
                .timeline
                .iter()
                .any(|e| e.kind == "vmm_pin" && e.label.as_deref() == Some("block_0"))
        );
    }

    #[test]
    fn scratch_growth_uses_vmm_granularity_linear_cushion_not_power_of_two_doubling() {
        const MIB: usize = 1024 * 1024;
        const GIB: usize = 1024 * 1024 * 1024;

        // 4.1 GiB -> 4.375 GiB (4480 MiB), strictly within [4.2 GiB, 4.4 GiB] — NEVER 8 GiB!
        let req_4_1 = (41 * GIB) / 10;
        let cap_4_1 = next_scratch_capacity_bytes(req_4_1);
        assert_eq!(cap_4_1, 4480 * MIB);
        assert_eq!(cap_4_1 % SCRATCH_GROWTH_QUANTUM_BYTES, 0);
        assert_eq!(cap_4_1 % SCRATCH_VMM_GRANULARITY_BYTES, 0);
        assert_eq!(cap_4_1 % SCRATCH_ALIGN, 0);
        assert!(cap_4_1 >= req_4_1);
        assert!(cap_4_1 >= (42 * GIB) / 10 && cap_4_1 <= (44 * GIB) / 10);
        assert!(cap_4_1 < 5 * GIB);

        // 8.1 GiB -> 8.375 GiB (8576 MiB), strictly within [8.2 GiB, 8.4 GiB] — NEVER 16 GiB!
        let req_8_1 = (81 * GIB) / 10;
        let cap_8_1 = next_scratch_capacity_bytes(req_8_1);
        assert_eq!(cap_8_1, 8576 * MIB);
        assert_eq!(cap_8_1 % SCRATCH_GROWTH_QUANTUM_BYTES, 0);
        assert_eq!(cap_8_1 % SCRATCH_VMM_GRANULARITY_BYTES, 0);
        assert_eq!(cap_8_1 % SCRATCH_ALIGN, 0);
        assert!(cap_8_1 >= req_8_1);
        assert!(cap_8_1 >= (82 * GIB) / 10 && cap_8_1 <= (84 * GIB) / 10);
        assert!(cap_8_1 < 9 * GIB);

        // Boundary just over 4 GiB / 8 GiB saves ~3.7 GiB / ~7.7 GiB vs power-of-two doubling.
        let cap_just_over_4 = next_scratch_capacity_bytes(4 * GIB + 256);
        assert_eq!(cap_just_over_4, 4384 * MIB);
        let cap_just_over_8 = next_scratch_capacity_bytes(8 * GIB + 256);
        assert_eq!(cap_just_over_8, 8480 * MIB);

        // Small (< 2 MiB) arenas stay compact, and medium (2..32 MiB) align to 2 MiB VMM granularity.
        assert_eq!(next_scratch_capacity_bytes(5 * 1024), 8 * 1024);
        assert_eq!(next_scratch_capacity_bytes(4 * MIB), 6 * MIB);
        assert_eq!(next_scratch_capacity_bytes(512 * MIB), 576 * MIB);

        // End-to-end ScratchArena growth tracks exact linear capacity on 4.1 GiB and 8.1 GiB.
        let arena = ScratchArena::new(DEFAULT_SCRATCH_CAPACITY_BYTES);
        let _a = arena.alloc_bytes(req_4_1).unwrap();
        assert_eq!(arena.capacity_bytes(), cap_4_1);
        arena.begin_step();
        let _b = arena.alloc_bytes(req_8_1).unwrap();
        assert_eq!(arena.capacity_bytes(), cap_8_1);

        // Overflow safety near usize::MAX never wraps below required_bytes.
        let near_max = usize::MAX - 512;
        assert!(next_scratch_capacity_bytes(near_max) >= near_max);
    }

    #[test]
    fn release_idle_run_leases_forces_rematerialize_on_next_begin_step() {
        let mut ctx = StepCtx::new(64 * 1024).with_timeline(true);
        ctx.begin_step();
        let _t = ctx.alloc([16, 16], DType::F32).unwrap();
        assert_eq!(
            ctx.last_slab_epoch.load(Ordering::Acquire),
            ctx.engine().scratch_slab_epoch()
        );

        // End of warm run: release idle leases -> marks `last_slab_epoch` stale so the next
        // `begin_step` / `alloc` verifies & rematerializes even if Rung 3 trimmed directly.
        ctx.release_idle_run_leases().unwrap();
        assert_eq!(ctx.last_slab_epoch.load(Ordering::Acquire), u64::MAX);

        // Next warm run: `begin_step` re-synchronizes epoch & allows immediate scratch allocation.
        ctx.begin_step();
        assert_eq!(
            ctx.last_slab_epoch.load(Ordering::Acquire),
            ctx.engine().scratch_slab_epoch()
        );
        let _t2 = ctx.alloc([16, 16], DType::F32).unwrap();
        let events = ctx.telemetry().timeline;
        assert!(events.iter().any(|e| e.kind == "release_idle_run_leases"));
    }

    #[test]
    fn engine_release_all_idle_run_leases_invalidates_epoch_for_all_session_step_ctxs() {
        let engine = Engine::cpu(strassen_kernels::SmArch::Sm89);
        let host_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024).unwrap();
        let model_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024).unwrap();

        host_ctx.begin_step();
        model_ctx.begin_step();
        let _a = host_ctx.alloc([8, 8], DType::F32).unwrap();
        let _b = model_ctx.alloc([8, 8], DType::F32).unwrap();
        let epoch_before = engine.scratch_slab_epoch();
        assert_eq!(host_ctx.last_slab_epoch.load(Ordering::Acquire), epoch_before);
        assert_eq!(model_ctx.last_slab_epoch.load(Ordering::Acquire), epoch_before);

        // End of invocation on Engine releases leases for BOTH host_ctx and model-owned model_ctx.
        engine.release_all_idle_run_leases().unwrap();
        let epoch_after = engine.scratch_slab_epoch();
        assert!(epoch_after > epoch_before);
        assert!(!engine.has_active_scratch_leases());

        // Both contexts observe the stale epoch and rematerialize cleanly on next begin_step/alloc.
        assert_ne!(host_ctx.last_slab_epoch.load(Ordering::Acquire), epoch_after);
        assert_ne!(model_ctx.last_slab_epoch.load(Ordering::Acquire), epoch_after);
        model_ctx.begin_step();
        let _c = model_ctx.alloc([8, 8], DType::F32).unwrap();
        assert_eq!(model_ctx.last_slab_epoch.load(Ordering::Acquire), epoch_after);
    }

    #[test]
    fn step_verifier_live_execution_passes_matching_tape_and_rejects_overshoot_or_undeclared_op() {
        use crate::kernels::QuantLane;
        use crate::toolkit::plan::{DevicePrepPlan, MapWorkspaceResolver};
        use crate::v1::{nn, weights::WeightLoader};

        let run_block = |ctx: &StepCtx, rms: &nn::RMSNorm, lin: &nn::Linear, x: &mut Tensor| -> Result<()> {
            ctx.scope(|s| {
                let h = rms.forward(s, x)?;
                let act = nn::silu(s, &lin.forward(s, &h)?)?;
                nn::add_in_place(s, x, &act)
            })
        };
        let setup = |eng: Arc<Engine>| {
            let ctx = StepCtx::with_engine(Arc::clone(&eng), 64 * 1024).unwrap();
            let wl = WeightLoader::synthetic_on(eng, QuantLane::Bf16, 19);
            let x = ctx.alloc_persistent([1, 16, 32], DType::Bf16).unwrap();
            (ctx, wl.rms_norm("rms", 32, 1e-6).unwrap(), wl.linear("proj", 32, 32).unwrap(), x)
        };

        // 1. Stage 1 DryRun tape + Stage 2 plan.
        let dry_eng = Engine::dry_run(SmArch::Sm89, 1, 0);
        let (dry_ctx, dry_rms, dry_lin, mut dry_x) = setup(Arc::clone(&dry_eng));
        dry_ctx.begin_step();
        run_block(&dry_ctx, &dry_rms, &dry_lin, &mut dry_x).unwrap();
        let tape = dry_eng.finish_dry_run_tape().unwrap();
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);

        // 2. Real CPU execution matching the dry-run tape PASSES live StepVerifier.
        let (real_ctx, real_rms, real_lin, mut real_x) = setup(Engine::cpu(SmArch::Sm89));
        assert!(real_ctx.finish_step_verification().is_err());
        real_ctx.attach_step_verifier(StepVerifier::strict(&tape, &plan));
        assert!(real_ctx.has_step_verifier());
        real_ctx.begin_step();
        run_block(&real_ctx, &real_rms, &real_lin, &mut real_x).unwrap();
        let report = real_ctx.finish_step_verification().expect("matching real step must pass");
        assert!(!real_ctx.has_step_verifier());
        assert_eq!((report.observed_op_count, report.observed_op_fingerprint), (4, report.expected_op_fingerprint));
        assert!(report.observed_bytes <= report.planned_bytes);

        // 3. Injecting an extra undeclared scratch allocation (> planned peak) FAILS loudly!
        real_ctx.attach_step_verifier(StepVerifier::strict(&tape, &plan));
        real_ctx.begin_step();
        run_block(&real_ctx, &real_rms, &real_lin, &mut real_x).unwrap();
        real_ctx.scope(|s| s.alloc([1, 4096, 2048], DType::Bf16).map(|_| ())).unwrap();
        let err = real_ctx.finish_step_verification().unwrap_err();
        assert!(err.observed_bytes > err.planned_bytes && matches!(Error::from(err), Error::Config(_)));

        // 4. Injecting an extra undeclared op OR wrong op FAILS loudly with structural mismatch!
        real_ctx.attach_step_verifier(StepVerifier::strict(&tape, &plan));
        real_ctx.begin_step();
        run_block(&real_ctx, &real_rms, &real_lin, &mut real_x).unwrap();
        let _ = nn::silu(&real_ctx, &real_x).unwrap();
        assert!(real_ctx.finish_step_verification().unwrap_err().op_mismatch.is_some());

        real_ctx.attach_step_verifier(StepVerifier::strict(&tape, &plan));
        real_ctx.begin_step();
        real_ctx.scope(|s| {
            let act = nn::gelu_tanh(s, &real_lin.forward(s, &real_rms.forward(s, &real_x)?)?)?;
            nn::add_in_place(s, &mut real_x, &act)
        }).unwrap();
        assert!(real_ctx.finish_step_verification().unwrap_err().op_mismatch.as_deref().is_some_and(|m| m.contains("gelu_tanh")));
    }

    #[test]
    fn dry_run_arena_scratch_peak_matches_live_cursor_across_all_lifetime_cases() {
        use crate::toolkit::plan::{DevicePrepPlan, MapWorkspaceResolver};
        use crate::v1::nn;
        const MIB: u64 = 1024 * 1024;
        // [1, 2048, 2048] Bf16 = 8 MiB, [1, 1024, 2048] Bf16 = 4 MiB, [1, 1536, 2048] Bf16 = 6 MiB
        let check_case = |label: &str, expected_mib: u64, run: fn(&StepCtx) -> Result<()>| {
            let dry_eng = Engine::dry_run(SmArch::Sm89, 1, 0);
            let dry_ctx = StepCtx::with_engine(Arc::clone(&dry_eng), 64 * 1024).unwrap();
            dry_ctx.begin_step();
            run(&dry_ctx).unwrap();
            let tape = dry_eng.finish_dry_run_tape().unwrap();
            let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);

            let cpu_eng = Engine::cpu(SmArch::Sm89);
            let cpu_ctx = StepCtx::with_engine(cpu_eng, 64 * 1024).unwrap();
            cpu_ctx.begin_step();
            run(&cpu_ctx).unwrap();
            let live_hwm = cpu_ctx.scratch().high_water_bytes() as u64;

            assert_eq!(live_hwm, expected_mib * MIB, "{label}: live ScratchArena HWM");
            assert_eq!(tape.scratch_peak_bytes(), live_hwm, "{label}: dry-run exact scratch peak");
            assert_eq!(plan.activation_peak_bytes, expected_mib * MIB, "{label}: plan activation peak");
        };

        // (a) Delayed use: outer 8 MiB + nested 8 MiB temp, outer first read AFTER scope pop -> 16 MiB!
        check_case("delayed_use", 16, |ctx| {
            let outer = ctx.alloc([1, 2048, 2048], DType::Bf16)?; // 8 MiB
            ctx.scope(|s| {
                let _nested = s.alloc([1, 2048, 2048], DType::Bf16)?; // +8 MiB -> 16 MiB live
                Ok(())
            })?;
            let mut dst = ctx.alloc_persistent([1, 2048, 2048], DType::Bf16)?;
            nn::add_in_place(ctx, &mut dst, &outer)
        });

        // (b) Untouched root allocation: survives untouched AND across a subsequent begin_step() -> 8 MiB!
        check_case("untouched_root", 8, |ctx| {
            let _untouched = ctx.alloc([1, 2048, 2048], DType::Bf16)?; // 8 MiB
            ctx.begin_step();
            let _smaller = ctx.alloc([1, 1024, 2048], DType::Bf16)?; // 4 MiB after reset -> peak stays 8 MiB
            Ok(())
        });

        // (c) Narrowed output/view write: full 8 MiB backing, first write into 1 MiB narrow slice -> 8 MiB!
        check_case("narrowed_view_write", 8, |ctx| {
            let full = ctx.alloc([1, 2048, 2048], DType::Bf16)?; // 8 MiB
            let mut slice_1mib = full.narrow(1, 0, 256)?; // 1 MiB view sharing alias_group
            let src = ctx.alloc_persistent([1, 256, 2048], DType::Bf16)?;
            nn::add_in_place(ctx, &mut slice_1mib, &src)
        });

        // (d) Sibling sequential scopes: two sequential 8 MiB scopes reuse cursor -> 8 MiB (NOT 16 MiB)!
        check_case("sibling_scopes", 8, |ctx| {
            ctx.scope(|s| s.alloc([1, 2048, 2048], DType::Bf16).map(|_| ()))?;
            ctx.scope(|s| s.alloc([1, 2048, 2048], DType::Bf16).map(|_| ()))
        });

        // (e) scoped_out escape: 4 MiB output survives inner 4 MiB temp pop; +6 MiB afterward -> 10 MiB
        //     (proves both output survival > 8 MiB and inner-temp release < 14 MiB!).
        check_case("scoped_out_escape", 10, |ctx| {
            let _out = ctx.scoped_out([1, 1024, 2048], DType::Bf16, |s, _out| {
                let _inner = s.alloc([1, 1024, 2048], DType::Bf16)?; // 4 + 4 = 8 MiB
                Ok(())
            })?;
            let _after = ctx.alloc([1, 1536, 2048], DType::Bf16)?; // 4 + 6 = 10 MiB
            Ok(())
        });

        // (e2) scoped_out error rollback frees the escaped output allocation cleanly -> 8 MiB (NOT 10 MiB)!
        check_case("scoped_out_rollback", 8, |ctx| {
            let _ = ctx.scoped_out([1, 1024, 2048], DType::Bf16, |s, _out| {
                let _inner = s.alloc([1, 1024, 2048], DType::Bf16)?; // 4 + 4 = 8 MiB peak
                Err(Error::Config("simulated rollback".into()))
            });
            let _after = ctx.alloc([1, 1536, 2048], DType::Bf16)?; // 0 + 6 = 6 MiB <= 8 MiB
            Ok(())
        });

        // StepCtx::dynamic_region scopes TilePlanBound to inner ops while keeping outer ops strict!
        let dry_eng = Engine::dry_run(SmArch::Sm89, 1, 0);
        let dry_ctx = StepCtx::with_engine(Arc::clone(&dry_eng), 64 * 1024).unwrap();
        let x = dry_ctx.alloc_persistent([1, 16, 32], DType::Bf16).unwrap();
        let _ = nn::silu(&dry_ctx, &x).unwrap();
        dry_ctx.dynamic_region(DynamicBound::TilePlanBound { max_tiles: 4, tile_activation_bytes: 0, spatial_overlap_bytes: 0 }, |c| {
            let _ = nn::gelu_tanh(c, &x)?;
            Ok(())
        }).unwrap();
        let _ = nn::silu(&dry_ctx, &x).unwrap();
        let tape = dry_eng.finish_dry_run_tape().unwrap();
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);
        let cpu_ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 64 * 1024).unwrap();
        let cx = cpu_ctx.alloc_persistent([1, 16, 32], DType::Bf16).unwrap();
        cpu_ctx.attach_step_verifier(StepVerifier::strict(&tape, &plan));
        let _ = (nn::silu(&cpu_ctx, &cx).unwrap(), nn::gelu_tanh(&cpu_ctx, &cx).unwrap(), nn::gelu_tanh(&cpu_ctx, &cx).unwrap(), nn::silu(&cpu_ctx, &cx).unwrap());
        assert!(cpu_ctx.finish_step_verification().is_ok());
        cpu_ctx.attach_step_verifier(StepVerifier::strict(&tape, &plan));
        let _ = (nn::gelu_tanh(&cpu_ctx, &cx).unwrap(), nn::silu(&cpu_ctx, &cx).unwrap()); // missing pre silu!
        assert!(cpu_ctx.finish_step_verification().unwrap_err().op_mismatch.as_deref().is_some_and(|m| m.contains("index 0") && m.contains("silu")));
    }

    #[test]
    fn step_ctx_owned_step_graph_lifecycle_invalidation_and_dry_run_verifier_guards() {
        use crate::toolkit::plan::{DevicePrepPlan, MapWorkspaceResolver};
        use crate::v1::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
        use crate::v1::nn;

        let mut ctx = StepCtx::new(64 * 1024).with_cuda_graphs(true);
        assert!(ctx.cuda_graphs_enabled() && ctx.active_step_geom_hash().is_none());
        let x = ctx.alloc_persistent([1, 8, 16], DType::Bf16).unwrap();

        let (mut unit_runs, mut block_vals) = (0usize, Vec::new());
        for _ in 0..3 {
            let v = ctx.run_step("denoise", &[&x], |c| {
                assert!(c.active_step_geom_hash().is_some());
                c.run_graphed_unit(0, |gc| { unit_runs += 1; gc.scope(|s| s.alloc([8, 16], DType::Bf16).map(|_| ())) })?;
                c.run_block_graphed(1, 0usize, |gc| { gc.scope(|s| s.alloc([8, 16], DType::Bf16).map(|_| ()))?; Ok(42) })
            }).unwrap();
            block_vals.push(v);
            assert!(ctx.active_step_geom_hash().is_none());
        }
        assert_eq!((unit_runs, block_vals), (2, vec![42, 42, 0]));
        let st = ctx.graph_stats().unwrap();
        assert_eq!((st.warmups, st.captures, st.replays), (2, 2, 2));

        // Error in run_step clears active_step_geom_hash; VA change invalidates on reset_scratch; LoRA change invalidates via CtxStructuralSig.
        assert!(ctx.run_step::<()>("denoise", &[&x], |_| Err(Error::Config("boom".into()))).is_err());
        assert!(ctx.active_step_geom_hash().is_none());
        ctx.scratch().set_base_device_ptr_for_test(0x1000);
        let _ = ctx.reset_scratch();
        assert_eq!(ctx.graph_stats().unwrap().invalidations, 2);
        for _ in 0..2 { ctx.run_step("denoise", &[&x], |c| c.run_graphed_unit(0, |_| Ok(()))).unwrap(); }
        let d = LoraLayerDelta::new("q", 4, 4, 1, 1.0, vec![0.1; 4], vec![0.1; 4], None, LoraFormat::StandardLora).unwrap();
        ctx.set_loras(Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers("a", LoraFormat::StandardLora, 1.0, vec![d]))));
        let mut rewarmed = false;
        ctx.run_step("denoise", &[&x], |c| c.run_graphed_unit(0, |gc| { assert!(!gc.is_capturing()); rewarmed = true; Ok(()) })).unwrap();
        assert!(rewarmed);
        ctx.invalidate_graphs();
        assert!(ctx.cuda_graphs_enabled());

        // DryRun & StepVerifier disable owned graphs automatically.
        let dry_eng = Engine::dry_run(SmArch::Sm89, 1, 0);
        let mut dry_ctx = StepCtx::with_engine(Arc::clone(&dry_eng), 64 * 1024).unwrap().with_cuda_graphs(true);
        assert!(!dry_ctx.cuda_graphs_enabled() && dry_ctx.graph_stats().is_none());
        let dry_x = dry_ctx.alloc_persistent([1, 8, 16], DType::Bf16).unwrap();
        dry_ctx.run_step("denoise", &[&dry_x], |c| c.run_graphed_unit(0, |gc| nn::silu(gc, &dry_x).map(|_| ()))).unwrap();
        let tape = dry_eng.finish_dry_run_tape().unwrap();
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);

        let mut v_ctx = StepCtx::new(64 * 1024).with_cuda_graphs(true);
        let vx = v_ctx.alloc_persistent([1, 8, 16], DType::Bf16).unwrap();
        v_ctx.attach_step_verifier(StepVerifier::strict(&tape, &plan));
        assert!(!v_ctx.cuda_graphs_enabled());
        v_ctx.run_step("denoise", &[&vx], |c| c.run_graphed_unit(0, |gc| nn::silu(gc, &vx).map(|_| ()))).unwrap();
        assert!(v_ctx.finish_step_verification().is_ok());
        assert!(v_ctx.graph_stats().unwrap().warmups == 0 && v_ctx.cuda_graphs_enabled());
    }

    #[test]
    fn step_verifier_warm_ctx_schedule_step_and_engine_local_persistent_delta() {
        use crate::toolkit::plan::{
            DevicePrepPlan, DynamicBound, MapWorkspaceResolver, StepVerificationMode,
            VerificationLimitKind, step_verifier_mismatch_count,
        };
        use crate::v1::nn;

        // 1. Record a DryRun tape with pre-step persistent state and a RegimeTransition at step 4.
        let dry_eng = Engine::dry_run(SmArch::Sm89, 1, 0);
        let dry_ctx = StepCtx::with_engine(Arc::clone(&dry_eng), 64 * 1024).unwrap();
        let dry_x = dry_ctx.alloc_persistent([1, 64, 64], DType::Bf16).unwrap();
        dry_ctx.begin_step();
        dry_ctx.declare_dynamic_bound(DynamicBound::RegimeTransition {
            regime_name: "sparse@4".into(),
            transition_step: 4,
            worst_case_batch: 1,
            extra_bytes: 0,
        });
        dry_ctx.scope(|s| nn::silu(s, &dry_x).map(|_| ())).unwrap();
        let tape = dry_eng.finish_dry_run_tape().unwrap();
        assert_eq!(tape.step_persistent_delta_bytes, Some(0));
        assert!(tape.persistent_bytes >= dry_x.byte_len() as u64);
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);

        // 2. Warm StepCtx reused across 2 consecutive requests (request #1 advances lifetime
        //    begin_step counter past transition_step=4; request #2 schedule step 0 MUST STILL
        //    enforce strict op-structure checking!).
        let eng_a = Engine::cpu(SmArch::Sm89);
        let ctx_a = StepCtx::with_engine(Arc::clone(&eng_a), 64 * 1024).unwrap();
        let x_a = ctx_a.alloc_persistent([1, 64, 64], DType::Bf16).unwrap();
        for s in 0..8u64 {
            ctx_a.begin_schedule_step(s);
        }
        assert!(ctx_a.step_index() >= 8, "lifetime StepCtx counter must exceed transition_step=4");

        // Request #2, schedule step 0: wrong op (`gelu_tanh` instead of `silu`) MUST FAIL in Strict!
        ctx_a.begin_schedule_step(0);
        ctx_a.attach_step_verifier_for_step(StepVerifier::strict(&tape, &plan), 0);
        ctx_a.scope(|s| nn::gelu_tanh(s, &x_a).map(|_| ())).unwrap();
        let err = ctx_a.finish_step_verification().expect_err(
            "warm StepCtx at request #2 schedule step 0 must not skip op-structure verification",
        );
        assert!(err.op_mismatch.as_deref().is_some_and(|m| m.contains("gelu_tanh")));

        // Request #2, schedule step 0 in ObserveOnly: logs + increments counter + returns report!
        let mismatches_before = step_verifier_mismatch_count();
        ctx_a.begin_schedule_step(0);
        ctx_a.attach_step_verifier_for_step(StepVerifier::observe_only(&tape, &plan), 0);
        ctx_a.scope(|s| nn::gelu_tanh(s, &x_a).map(|_| ())).unwrap();
        let obs_report = ctx_a
            .finish_step_verification()
            .expect("ObserveOnly must not abort user render on drift");
        assert_eq!(obs_report.mode, StepVerificationMode::ObserveOnly);
        assert_eq!(obs_report.schedule_step_index, 0);
        assert!(obs_report.has_mismatch());
        assert!(step_verifier_mismatch_count() > mismatches_before);

        // 3. Engine-local persistent delta: an unrelated Engine B allocating 4 MiB persistent
        //    memory concurrently MUST NOT trigger a failure on Engine A's verified step, whereas
        //    an unplanned persistent allocation on Engine A itself MUST fail with PersistentBytes!
        let eng_b = Engine::cpu(SmArch::Sm89);
        let ctx_b = StepCtx::with_engine(Arc::clone(&eng_b), 64 * 1024).unwrap();
        ctx_a.begin_schedule_step(0);
        ctx_a.attach_step_verifier_for_step(StepVerifier::strict(&tape, &plan), 0);
        let _unrelated = ctx_b.alloc_persistent([1, 1024, 2048], DType::Bf16).unwrap();
        ctx_a.scope(|s| nn::silu(s, &x_a).map(|_| ())).unwrap();
        let clean = ctx_a
            .finish_step_verification()
            .expect("unrelated Engine persistent alloc must not fail Engine A");
        assert!(clean.is_clean() && clean.observed_persistent_bytes == 0);

        ctx_a.begin_schedule_step(0);
        ctx_a.attach_step_verifier_for_step(StepVerifier::strict(&tape, &plan), 0);
        let _unplanned_same_eng = ctx_a.alloc_persistent([1, 256, 256], DType::Bf16).unwrap();
        ctx_a.scope(|s| nn::silu(s, &x_a).map(|_| ())).unwrap();
        let pers_err = ctx_a
            .finish_step_verification()
            .expect_err("unplanned in-step persistent alloc on same Engine must fail Strict");
        assert_eq!(pers_err.limit_kind, Some(VerificationLimitKind::PersistentBytes));
        assert_eq!(pers_err.planned_persistent_bytes, 0);
        assert_eq!(pers_err.observed_persistent_bytes, 256 * 256 * 2);
    }

    #[test]
    fn enter_verified_op_bytes_bumps_write_version_and_invalidates_quant_act_cache() {
        use crate::toolkit::quant_cache::{CachedQuantAct, QuantActKey, QuantScheme, ROTATION_CONVROT_256};

        let ctx = StepCtx::new(512 * 1024);
        ctx.begin_step();
        let persist_res = ctx.alloc_persistent([8, 256], DType::Bf16).unwrap();
        ctx.scope(|s| {
            let scratch_t = s.alloc([8, 256], DType::Bf16)?;
            let v_scratch_before = scratch_t.write_version();
            let k_scratch = QuantActKey::from_tensor(&scratch_t, QuantScheme::Int8ConvRot, ROTATION_CONVROT_256, 0);
            let k_persist = QuantActKey::from_tensor(&persist_res, QuantScheme::Fp8Rowwise, 0, 0);
            let dummy = || -> Result<CachedQuantAct> {
                Ok(CachedQuantAct::new(
                    s.alloc([8, 256], DType::Fp8E4m3)?,
                    s.alloc([8], DType::F32)?,
                    Some(s.scratch().current_epoch()),
                    None,
                ))
            };
            s.quant_act_cache().insert(k_scratch, dummy()?);
            s.quant_act_cache().insert(k_persist, dummy()?);
            assert!(s.quant_act_cache().get(&k_scratch).is_some());
            assert!(s.quant_act_cache().get(&k_persist).is_some());

            // Pure out-of-place layout/cast helpers do NOT mutate inputs and preserve sibling cache.
            {
                let _g = s.enter_verified_op_bytes("contiguous", 4096, false);
            }
            assert_eq!(scratch_t.write_version(), v_scratch_before);
            assert!(s.quant_act_cache().get(&k_scratch).is_some());
            assert!(s.quant_act_cache().get(&k_persist).is_some());

            // Ops like `rms_norm_fp8` (in-place residual mutation) MUST bump scratch write_version
            // AND invalidate cached entries for both scratch and persistent tensors (N9)!
            {
                let _g = s.enter_verified_op_bytes("rms_norm_fp8", 4096, false);
            }
            assert!(
                scratch_t.write_version() > v_scratch_before,
                "enter_verified_op_bytes must bump scratch write_version"
            );
            assert!(
                s.quant_act_cache().get(&k_scratch).is_none(),
                "stale scratch QuantActCache entry must be invalidated"
            );
            assert!(
                s.quant_act_cache().get(&k_persist).is_none(),
                "stale persistent QuantActCache entry (e.g. mutated residual) must be invalidated"
            );
            Ok(())
        })
        .unwrap();
    }
}
