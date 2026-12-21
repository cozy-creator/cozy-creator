//! Transparent per-block CUDA Graph capture/replay state machine (`strassen::v1::graph`).
//!
//! Tracks the exact lifecycle `Warmup -> Captured -> Replayed` per `(block_id, phase_id)`,
//! invalidates captured entries automatically when `geometry_hash` changes, and enforces
//! capture-mode guards (forbidding host transfers and scratch slab growth during capture).

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use serde::{Deserialize, Serialize};

use crate::toolkit::graph_cache::{GraphKey as StructuralGraphKey, TensorSig, quant_policy_hash};
use crate::v1::adapter::AttentionPolicy;
use crate::v1::ctx::{ScratchArena, StepCtx};
use crate::v1::engine::{Engine, GraphSlotLease};
use crate::v1::tensor::Tensor;
use crate::{Error, Result};

/// Default bounded-LRU entry cap for [`StepGraph`] when not overridden via [`StepGraph::with_capacity`].
pub const DEFAULT_STEP_GRAPH_MAX_ENTRIES: usize = 1024;

/// Unique capture key for one per-block (or sub-phase) CUDA graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GraphKey {
    pub block_id: usize,
    pub phase_id: u16,
    pub geometry_hash: u64,
}

impl GraphKey {
    #[inline]
    pub const fn new(block_id: usize, phase_id: u16, geometry_hash: u64) -> Self {
        Self {
            block_id,
            phase_id,
            geometry_hash,
        }
    }
}

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv_mix(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes { h = (h ^ u64::from(b)).wrapping_mul(FNV_PRIME); }
    h
}

/// Deterministic 64-bit FNV-1a hash over integer geometry dimensions (`batch, seq, h, w, ...`).
pub fn geometry_hash(dims: &[usize]) -> u64 {
    dims.iter().fold(FNV_OFFSET_BASIS, |h, &d| fnv_mix(h, &(d as u64).to_le_bytes()))
}

impl AttentionPolicy {
    /// Deterministic structural hash over every dispatch-affecting [`AttentionPolicy`] field.
    pub fn structural_hash(&self) -> u64 {
        let Self {
            profile, backend, dense_step_backend, exact_backend, dense_first_steps,
            dense_last_steps, dense_layers, outlier_layers, protected_prefix, tau,
            sol_block_size, min_seq_len, explicit_backend,
        } = self;
        let mut h = FNV_OFFSET_BASIS;
        for tag in [profile.as_str(), backend.as_str(), dense_step_backend.as_str(), exact_backend.as_str()] {
            h = fnv_mix(fnv_mix(h, tag.as_bytes()), &[0xff]);
        }
        for v in [
            *dense_first_steps as u64, *dense_last_steps as u64, *protected_prefix as u64,
            u64::from(tau.to_bits()), *sol_block_size as u64, *min_seq_len as u64,
            u64::from(*explicit_backend), dense_layers.len() as u64,
        ] {
            h = fnv_mix(h, &v.to_le_bytes());
        }
        for &l in dense_layers { h = fnv_mix(h, &(l as u64).to_le_bytes()); }
        h = fnv_mix(h, &(outlier_layers.len() as u64).to_le_bytes());
        for &l in outlier_layers { h = fnv_mix(h, &(l as u64).to_le_bytes()); }
        h
    }
}

/// Deterministic structural + VA signature over `regime` and all active/persistent I/O tensors.
pub fn io_tensors_sig(regime: &str, io_tensors: &[&Tensor]) -> u64 {
    let mut h = fnv_mix(fnv_mix(FNV_OFFSET_BASIS, regime.as_bytes()), &[0xff]);
    h = fnv_mix(h, &(io_tensors.len() as u64).to_le_bytes());
    for t in io_tensors {
        let sig = TensorSig::from_tensor(t, 0);
        h = fnv_mix(h, &[sig.dtype as u8]);
        h = fnv_mix(h, &(sig.byte_offset as u64).to_le_bytes());
        h = fnv_mix(h, &sig.storage_fingerprint.to_le_bytes());
        for slice in [sig.shape.as_slice(), sig.strides.as_slice()] {
            h = fnv_mix(h, &(slice.len() as u64).to_le_bytes());
            for &v in slice { h = fnv_mix(h, &(v as u64).to_le_bytes()); }
        }
    }
    h
}

/// Lifecycle state of a tracked `(block_id, phase_id)` slot inside [`StepGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GraphState {
    /// Step-0 warmup completed for the active geometry; next call will capture.
    WarmedUp,
    /// Graph captured at fixed scratch cursor; subsequent calls replay directly.
    Captured,
}

/// Outcome returned by [`StepGraph::run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GraphRunOutcome {
    /// Graphs disabled: executed eagerly without capture.
    Eager,
    /// First invocation for this `(block_id, phase_id, geometry_hash)`: warmed up eagerly.
    Warmup,
    /// Second invocation: captured under strict capture-mode guards.
    Captured,
    /// Subsequent invocation: replayed captured graph directly without re-recording.
    Replayed,
}

/// Aggregate counters for [`StepGraph`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GraphStats {
    pub warmups: u64,
    pub captures: u64,
    pub replays: u64,
    pub eager_runs: u64,
    pub invalidations: u64,
    #[serde(default)]
    pub capture_fallbacks: u64,
    #[serde(default)]
    pub lru_evictions: u64,
}

/// Canonical alias for [`GraphStats`] exposed through [`StepCtx::graph_stats`].
pub type StepGraphStats = GraphStats;

/// Classified failure from starting, ending, instantiating, or launching a CUDA graph capture
/// segment.
#[derive(Debug)]
pub(crate) enum CaptureSegmentError {
    /// `cuStreamBeginCapture_v2`, `cuStreamEndCapture`, or `cuGraphInstantiate*` failed with a
    /// non-sticky driver error BEFORE any kernels in this segment executed on GPU.
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    RecoverableCapture(Error),
    /// Fatal or post-execution error (sticky GPU fault, `cuGraphLaunch` failure, slot collision,
    /// nested capture, scratch leak, or failure after an earlier `no_graph` segment already ran).
    Fatal(Error),
}

impl CaptureSegmentError {
    #[cfg(feature = "cuda")]
    pub(crate) fn into_error(self) -> Error {
        match self {
            Self::RecoverableCapture(err) | Self::Fatal(err) => err,
        }
    }
}

/// Replayable eager closure recorded inside a [`StepCtx::no_graph`] breakable graph segment.
pub type EagerThunk = Arc<dyn Fn(&mut StepCtx) -> Result<()> + Send + Sync>;

/// One segment in a captured [`StepGraph`] replay tape (supports breakable CUDA graphs via
/// [`StepCtx::no_graph`]).
#[derive(Clone)]
pub enum GraphSegment {
    /// Captured CUDA graph segment (`Some(slot_idx)` on live CUDA, `None` on CPU dry-run).
    Graph(Option<usize>),
    /// Eager host/NCCL/dynamic thunk executed between graph segments during capture & replay.
    Eager(EagerThunk),
}

impl fmt::Debug for GraphSegment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(slot) => f.debug_tuple("Graph").field(slot).finish(),
            Self::Eager(_) => f.write_str("Eager(<fn>)"),
        }
    }
}

/// Active capture session shared between [`StepGraph::run`] and [`StepCtx::no_graph`].
pub(crate) struct ActiveCaptureState {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) slot_namespace: u16,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) owner: Weak<()>,
    pub(crate) block_id: usize,
    pub(crate) phase_id: u16,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) structural_fp: u64,
    pub(crate) next_seg_idx: u16,
    pub(crate) current_slot: Option<usize>,
    pub(crate) slot_leases: Vec<GraphSlotLease>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) caller_live_slots: Vec<usize>,
    pub(crate) segment_open: bool,
    pub(crate) failed: bool,
    pub(crate) segments: Vec<GraphSegment>,
    pub(crate) segment_cursors: Vec<usize>,
    pub(crate) recoverable_capture_err: Option<Error>,
    #[cfg(feature = "cuda")]
    pub(crate) varena_guard: Option<varena::CaptureGuard>,
    #[cfg(test)]
    pub(crate) fail_finish_for_test: Option<(String, bool)>,
    #[cfg(test)]
    pub(crate) fail_no_graph_seg_for_test: Option<(String, bool)>,
}

impl fmt::Debug for ActiveCaptureState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ActiveCaptureState")
            .field("slot_namespace", &self.slot_namespace)
            .field("block_id", &self.block_id)
            .field("phase_id", &self.phase_id)
            .field("next_seg_idx", &self.next_seg_idx)
            .field("current_slot", &self.current_slot)
            .field("segment_open", &self.segment_open)
            .field("failed", &self.failed)
            .field("segments_len", &self.segments.len())
            .finish()
    }
}

/// RAII guard keeping `ScratchArena` frozen while replaying a `GraphSegment::Eager` thunk so
/// eager allocations can never grow/reallocate the scratch slab whose CUDA VA is baked into
/// captured `CUgraphExec` segments.
struct ReplayFreezeGuard {
    scratch: ScratchArena,
    was_frozen: bool,
}

impl ReplayFreezeGuard {
    fn enter(scratch: &ScratchArena) -> Self {
        let was_frozen = scratch.is_frozen();
        scratch.freeze();
        Self {
            scratch: scratch.clone(),
            was_frozen,
        }
    }
}

impl Drop for ReplayFreezeGuard {
    fn drop(&mut self) {
        if !self.was_frozen {
            self.scratch.unfreeze();
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CtxStructuralSig {
    scratch_gen: u64, scratch_arena_id: u64, scratch_base_ptr: u64,
    lora_epoch: u64, quant_policy_hash: u64, attn_policy_hash: u64,
    comm_gen: u64, ordered_physical_ranks: Vec<u32>,
}

impl CtxStructuralSig {
    fn from_ctx(ctx: &StepCtx) -> Self {
        let (comm_gen, ordered_physical_ranks) = ctx.dist().map_or((0, vec![0]), |pg| (pg.comm_generation(), pg.ordered_physical_ranks().to_vec()));
        Self {
            scratch_gen: ctx.engine().graph_scratch_generation(),
            scratch_arena_id: ctx.scratch().arena_id(),
            scratch_base_ptr: ctx.sync_scratch_base_device_ptr(),
            lora_epoch: ctx.loras().fingerprint(),
            quant_policy_hash: quant_policy_hash(ctx.quant_policy()),
            attn_policy_hash: ctx.attn_policy().structural_hash(),
            comm_gen, ordered_physical_ranks,
        }
    }
    fn fingerprint(&self) -> u64 {
        let mut h = FNV_OFFSET_BASIS;
        for v in [
            self.scratch_gen, self.scratch_arena_id, self.scratch_base_ptr, self.lora_epoch,
            self.quant_policy_hash, self.attn_policy_hash, self.comm_gen, self.ordered_physical_ranks.len() as u64,
        ] {
            h = fnv_mix(h, &v.to_le_bytes());
        }
        for &r in &self.ordered_physical_ranks { h = fnv_mix(h, &r.to_le_bytes()); }
        h
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum StepGraphSlot { BlockPhase(usize, u16), Structural(Box<StructuralGraphKey>) }

#[derive(Debug, Clone)]
struct GraphEntry {
    geometry_hash: u64,
    ctx_sig: CtxStructuralSig,
    state: GraphState,
    cursor_start: usize,
    cursor_end: usize,
    replays: u64,
    last_used_tick: u64,
    slot_leases: Vec<GraphSlotLease>,
    segments: Vec<GraphSegment>,
    segment_cursors: Vec<usize>,
    captured_ops: crate::v1::telemetry::CapturedKernelOps,
    has_eager_segments: bool,
}

/// RAII guard ensuring `capturing`, scratch-arena `frozen`, `active_capture`, and any open CUDA
/// stream capture + `varena::GlobalCaptureGuard` are ALWAYS unwound cleanly (never calling
/// `cuStreamEndCapture` on an uncaptured stream when a panic/error happened inside `no_graph`).
struct CaptureGuard {
    scratch: ScratchArena,
    capturing: Arc<AtomicBool>,
    active_capture: Arc<Mutex<Option<ActiveCaptureState>>>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    engine: Arc<Engine>,
    finished: bool,
}

impl CaptureGuard {
    #[allow(clippy::too_many_arguments)]
    fn enter(
        ctx: &StepCtx,
        slot_namespace: u16,
        owner: Weak<()>,
        block_id: usize,
        phase_id: u16,
        structural_fp: u64,
        caller_live_slots: Vec<usize>,
        #[cfg(test)] fail_begin_for_test: Option<(String, bool)>,
        #[cfg(test)] fail_finish_for_test: Option<(String, bool)>,
        #[cfg(test)] fail_no_graph_seg_for_test: Option<(String, bool)>,
    ) -> std::result::Result<Self, CaptureSegmentError> {
        let scratch = ctx.scratch().clone();
        let capturing = ctx.capturing_flag();
        let active_capture = ctx.active_capture_slot();
        let engine = Arc::clone(ctx.engine());
        if capturing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(CaptureSegmentError::Fatal(Error::Schedule(
                "nested StepGraph capture is forbidden; already capturing on this StepCtx".into(),
            )));
        }
        scratch.freeze();

        #[cfg(test)]
        if let Some((msg, recoverable)) = fail_begin_for_test {
            capturing.store(false, Ordering::Release);
            scratch.unfreeze();
            return Err(if recoverable {
                CaptureSegmentError::RecoverableCapture(Error::Kernel(msg))
            } else {
                CaptureSegmentError::Fatal(Error::Kernel(msg))
            });
        }

        #[cfg(feature = "cuda")]
        let (current_slot, slot_leases, varena_guard) = if engine.is_cuda() {
            let begin_res = (|| -> std::result::Result<_, CaptureSegmentError> {
                let cuda = engine.cuda_inner().map_err(CaptureSegmentError::Fatal)?;
                let lease = cuda
                    .graph_slot_for(
                        (slot_namespace, block_id, phase_id, 0, structural_fp),
                        &owner,
                        &[],
                        &caller_live_slots,
                    )
                    .map_err(CaptureSegmentError::Fatal)?;
                let guard = cuda.begin_capture_segment(lease.slot_idx)?;
                Ok((lease, guard))
            })();
            match begin_res {
                Ok((lease, guard)) => (Some(lease.slot_idx), vec![lease], guard),
                Err(err) => {
                    capturing.store(false, Ordering::Release);
                    scratch.unfreeze();
                    return Err(err);
                }
            }
        } else {
            (None, Vec::new(), None)
        };
        #[cfg(not(feature = "cuda"))]
        let (current_slot, slot_leases): (Option<usize>, Vec<GraphSlotLease>) = (None, Vec::new());

        {
            let mut slot = active_capture.lock().unwrap_or_else(|e| e.into_inner());
            *slot = Some(ActiveCaptureState {
                slot_namespace,
                owner,
                block_id,
                phase_id,
                structural_fp,
                next_seg_idx: 0,
                current_slot,
                slot_leases,
                caller_live_slots,
                segment_open: true,
                failed: false,
                segments: Vec::new(),
                segment_cursors: Vec::new(),
                recoverable_capture_err: None,
                #[cfg(feature = "cuda")]
                varena_guard,
                #[cfg(test)]
                fail_finish_for_test,
                #[cfg(test)]
                fail_no_graph_seg_for_test,
            });
        }

        Ok(Self {
            scratch,
            capturing,
            active_capture,
            engine,
            finished: false,
        })
    }

    /// Unwind capture state after `record(ctx)` returned an error, returning
    /// `Some(capture_err)` ONLY when capture/instantiation failed on Segment 0 before ANY GPU
    /// work in the block executed and the scratch cursor fully rewound to `cursor_start`.
    fn abort_and_take_recoverable_fallback(
        mut self,
        cursor_start: usize,
        cursor_after_err: usize,
    ) -> Option<Error> {
        let state = {
            let mut slot = self.active_capture.lock().unwrap_or_else(|e| e.into_inner());
            slot.take()
        };
        let mut fallback = None;
        if let Some(mut st) = state {
            if st.segment_open {
                st.segment_open = false;
                #[cfg(feature = "cuda")]
                if let Ok(cuda) = self.engine.cuda_inner() {
                    cuda.abort_capture_segment(st.varena_guard.take());
                }
            }
            #[cfg(feature = "cuda")]
            drop(st.varena_guard.take());
            if !st.slot_leases.is_empty() {
                self.engine.destroy_graph_slots(&st.slot_leases);
            }
            if st.segments.is_empty() && cursor_after_err == cursor_start {
                fallback = st.recoverable_capture_err.take();
            }
        }
        self.finished = true;
        self.capturing.store(false, Ordering::Release);
        self.scratch.unfreeze();
        fallback
    }

    fn finish(
        mut self,
        cursor_start: usize,
        cursor_end: usize,
    ) -> std::result::Result<(Vec<GraphSegment>, Vec<usize>, Vec<GraphSlotLease>), CaptureSegmentError> {
        let state = {
            let mut slot = self.active_capture.lock().unwrap_or_else(|e| e.into_inner());
            slot.take()
        };
        let Some(mut st) = state else {
            self.finished = true;
            self.capturing.store(false, Ordering::Release);
            self.scratch.unfreeze();
            return Err(CaptureSegmentError::Fatal(Error::Schedule(
                "StepGraph internal error: missing active capture state on finish".into(),
            )));
        };

        if st.failed {
            if st.segment_open {
                st.segment_open = false;
                #[cfg(feature = "cuda")]
                if let Ok(cuda) = self.engine.cuda_inner() {
                    cuda.abort_capture_segment(st.varena_guard.take());
                }
            }
            if !st.slot_leases.is_empty() {
                self.engine.destroy_graph_slots(&st.slot_leases);
            }
            self.finished = true;
            self.capturing.store(false, Ordering::Release);
            self.scratch.unfreeze();
            return Err(CaptureSegmentError::Fatal(Error::Schedule(format!(
                "StepGraph capture for block {} phase {} aborted after a failing no_graph segment",
                st.block_id, st.phase_id
            ))));
        }

        if cursor_end != cursor_start {
            if st.segment_open {
                st.segment_open = false;
                #[cfg(feature = "cuda")]
                if let Ok(cuda) = self.engine.cuda_inner() {
                    cuda.abort_capture_segment(st.varena_guard.take());
                }
            }
            if !st.slot_leases.is_empty() {
                self.engine.destroy_graph_slots(&st.slot_leases);
            }
            self.finished = true;
            self.capturing.store(false, Ordering::Release);
            self.scratch.unfreeze();
            return Err(CaptureSegmentError::Fatal(Error::Schedule(format!(
                "StepGraph capture for block {} phase {} left scratch cursor at {cursor_end} B != start {cursor_start} B (wrap block intermediates in ctx.scope)",
                st.block_id, st.phase_id
            ))));
        }

        if st.segment_open {
            st.segment_open = false;
            #[cfg_attr(not(any(feature = "cuda", test)), allow(unused_variables))]
            let had_prior_segments = !st.segments.is_empty();
            #[cfg(test)]
            if let Some((msg, recoverable)) = st.fail_finish_for_test.take() {
                #[cfg(feature = "cuda")]
                if let Ok(cuda) = self.engine.cuda_inner() {
                    cuda.abort_capture_segment(st.varena_guard.take());
                }
                self.finished = true;
                self.capturing.store(false, Ordering::Release);
                self.scratch.unfreeze();
                return Err(if recoverable && !had_prior_segments {
                    CaptureSegmentError::RecoverableCapture(Error::Kernel(msg))
                } else {
                    CaptureSegmentError::Fatal(Error::Kernel(msg))
                });
            }
            #[cfg(feature = "cuda")]
            if self.engine.is_cuda() {
                let cuda = match self.engine.cuda_inner() {
                    Ok(c) => c,
                    Err(e) => {
                        drop(st.varena_guard.take());
                        self.finished = true;
                        self.capturing.store(false, Ordering::Release);
                        self.scratch.unfreeze();
                        return Err(CaptureSegmentError::Fatal(e));
                    }
                };
                let guard = st.varena_guard.take();
                let Some(slot_idx) = st.current_slot.take() else {
                    cuda.abort_capture_segment(guard);
                    self.finished = true;
                    self.capturing.store(false, Ordering::Release);
                    self.scratch.unfreeze();
                    return Err(CaptureSegmentError::Fatal(Error::Schedule(
                        "StepGraph internal error: missing active CUDA slot on finish".into(),
                    )));
                };
                let res = cuda.end_and_launch_capture_segment(slot_idx, guard);
                self.finished = true;
                self.capturing.store(false, Ordering::Release);
                self.scratch.unfreeze();
                match res {
                    Ok(()) => {
                        st.segments.push(GraphSegment::Graph(Some(slot_idx)));
                        st.segment_cursors.push(cursor_end);
                        return Ok((st.segments, st.segment_cursors, st.slot_leases));
                    }
                    Err(CaptureSegmentError::RecoverableCapture(err)) if !had_prior_segments => {
                        self.engine.destroy_graph_slots(&st.slot_leases);
                        return Err(CaptureSegmentError::RecoverableCapture(err));
                    }
                    Err(seg_err) => {
                        self.engine.destroy_graph_slots(&st.slot_leases);
                        return Err(CaptureSegmentError::Fatal(seg_err.into_error()));
                    }
                }
            }
            st.current_slot = None;
            st.segments.push(GraphSegment::Graph(None));
            st.segment_cursors.push(cursor_end);
        }

        self.finished = true;
        self.capturing.store(false, Ordering::Release);
        self.scratch.unfreeze();
        Ok((st.segments, st.segment_cursors, st.slot_leases))
    }
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        if !self.finished {
            let state = {
                let mut slot = self.active_capture.lock().unwrap_or_else(|e| e.into_inner());
                slot.take()
            };
            if let Some(mut st) = state {
                // ONLY call `cuStreamEndCapture` if a graph segment is actively open!
                // If an error or panic occurred inside `ctx.no_graph(...)`, `segment_open` is
                // already `false` and the stream is NOT capturing.
                if st.segment_open {
                    st.segment_open = false;
                    #[cfg(feature = "cuda")]
                    if let Ok(cuda) = self.engine.cuda_inner() {
                        cuda.abort_capture_segment(st.varena_guard.take());
                    }
                }
                #[cfg(feature = "cuda")]
                drop(st.varena_guard.take());
                if !st.slot_leases.is_empty() {
                    self.engine.destroy_graph_slots(&st.slot_leases);
                }
            }
            self.capturing.store(false, Ordering::Release);
            self.scratch.unfreeze();
        }
    }
}

/// Safe, zero-unsafe bounded-LRU per-block / structural capture/replay coordinator.
#[derive(Debug, Clone)]
pub struct StepGraph {
    enabled: bool,
    slot_namespace: u16,
    max_entries: usize,
    lru_tick: u64,
    owner: Arc<()>,
    entries: HashMap<StepGraphSlot, GraphEntry>,
    stats: GraphStats,
    #[cfg(test)]
    fail_next_begin_capture_for_test: Option<(String, bool)>,
    #[cfg(test)]
    fail_next_capture_finish_for_test: Option<(String, bool)>,
    #[cfg(test)]
    fail_next_no_graph_seg_for_test: Option<(String, bool)>,
}

impl Default for StepGraph {
    fn default() -> Self {
        Self::new(true)
    }
}

impl StepGraph {
    /// Construct a new `StepGraph` (`enabled = false` bypasses capture/replay cleanly).
    pub fn new(enabled: bool) -> Self {
        Self::with_slot_namespace_and_capacity(enabled, 0, DEFAULT_STEP_GRAPH_MAX_ENTRIES)
    }

    pub fn with_capacity(enabled: bool, max_entries: usize) -> Self { Self::with_slot_namespace_and_capacity(enabled, 0, max_entries) }
    pub fn with_slot_namespace(enabled: bool, slot_namespace: u16) -> Self { Self::with_slot_namespace_and_capacity(enabled, slot_namespace, DEFAULT_STEP_GRAPH_MAX_ENTRIES) }
    pub fn with_slot_namespace_and_capacity(enabled: bool, slot_namespace: u16, max_entries: usize) -> Self {
        Self {
            enabled,
            slot_namespace,
            max_entries: max_entries.max(1),
            lru_tick: 0,
            owner: Arc::new(()),
            entries: HashMap::new(),
            stats: GraphStats::default(),
            #[cfg(test)] fail_next_begin_capture_for_test: None,
            #[cfg(test)] fail_next_capture_finish_for_test: None,
            #[cfg(test)] fail_next_no_graph_seg_for_test: None,
        }
    }
    #[inline] pub fn slot_namespace(&self) -> u16 { self.slot_namespace }
    #[inline] pub fn max_entries(&self) -> usize { self.max_entries }

    #[cfg(test)]
    pub(crate) fn resolve_slot_for_test(&self, table: &mut crate::v1::engine::GraphSlotTable, b: usize, p: u16, s: u16) -> Result<usize> {
        self.resolve_structural_slot_for_test(table, b, p, s, 0).map(|(l, _)| l.slot_idx)
    }
    #[cfg(test)]
    pub(crate) fn resolve_structural_slot_for_test(&self, table: &mut crate::v1::engine::GraphSlotTable, b: usize, p: u16, s: u16, fp: u64) -> Result<(GraphSlotLease, Vec<usize>)> {
        let owner = Arc::downgrade(&self.owner);
        table.resolve_with_evictions((self.slot_namespace, b, p, s, fp), &owner, &[], &[])
    }
    #[cfg(test)]
    pub(crate) fn resolve_structural_slot_protected_for_test(
        &self,
        table: &mut crate::v1::engine::GraphSlotTable,
        b: usize,
        p: u16,
        s: u16,
        fp: u64,
        hard_protected: &[usize],
        preferred_protected: &[usize],
    ) -> Result<(GraphSlotLease, Vec<usize>)> {
        let owner = Arc::downgrade(&self.owner);
        table.resolve_with_evictions((self.slot_namespace, b, p, s, fp), &owner, hard_protected, preferred_protected)
    }

    #[inline] pub fn is_enabled(&self) -> bool { self.enabled }
    #[inline] pub fn entry_count(&self) -> usize { self.entries.len() }
    pub fn state_of(&self, b: usize, p: u16) -> Option<GraphState> { self.entries.get(&StepGraphSlot::BlockPhase(b, p)).map(|e| e.state) }
    pub fn state_of_structural(&self, key: &StructuralGraphKey) -> Option<GraphState> { self.entries.get(&StepGraphSlot::Structural(Box::new(key.clone()))).map(|e| e.state) }
    pub fn geometry_of(&self, b: usize, p: u16) -> Option<u64> { self.entries.get(&StepGraphSlot::BlockPhase(b, p)).map(|e| e.geometry_hash) }
    pub fn scratch_gen_of(&self, b: usize, p: u16) -> Option<u64> { self.entries.get(&StepGraphSlot::BlockPhase(b, p)).map(|e| e.ctx_sig.scratch_gen) }
    pub fn scratch_arena_id_of(&self, b: usize, p: u16) -> Option<u64> { self.entries.get(&StepGraphSlot::BlockPhase(b, p)).map(|e| e.ctx_sig.scratch_arena_id) }
    pub fn scratch_base_ptr_of(&self, b: usize, p: u16) -> Option<u64> { self.entries.get(&StepGraphSlot::BlockPhase(b, p)).map(|e| e.ctx_sig.scratch_base_ptr) }
    pub fn attn_policy_hash_of(&self, b: usize, p: u16) -> Option<u64> { self.entries.get(&StepGraphSlot::BlockPhase(b, p)).map(|e| e.ctx_sig.attn_policy_hash) }
    pub fn segment_count(&self, b: usize, p: u16) -> Option<usize> { self.entries.get(&StepGraphSlot::BlockPhase(b, p)).map(|e| e.segments.len()) }
    pub fn has_eager_segments(&self, b: usize, p: u16) -> Option<bool> { self.entries.get(&StepGraphSlot::BlockPhase(b, p)).map(|e| e.has_eager_segments) }

    pub(crate) fn has_mismatched_scratch_base_ptr(&self, cur_base_ptr: u64) -> bool {
        self.entries.values().any(|e| e.ctx_sig.scratch_base_ptr != cur_base_ptr)
    }

    /// True when every block `block_id_offset..block_id_offset + block_count` at `phase_id` is
    /// `Captured` for `(geometry_hash, ctx)` with live GPU slot leases.
    pub fn all_blocks_captured_for(&self, block_id_offset: usize, block_count: usize, phase_id: u16, geometry_hash: u64, ctx: &StepCtx) -> bool {
        let ctx_sig = CtxStructuralSig::from_ctx(ctx);
        (0..block_count).all(|i| {
            self.entries.get(&StepGraphSlot::BlockPhase(block_id_offset + i, phase_id)).is_some_and(|e| {
                e.state == GraphState::Captured && e.geometry_hash == geometry_hash && e.ctx_sig == ctx_sig
                    && e.slot_leases.iter().all(|&l| ctx.engine().is_graph_slot_live(l))
            })
        })
    }

    /// Maximum segment count across all currently captured entries (`1` for pure monolithic graphs).
    pub fn max_captured_segments(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.state == GraphState::Captured)
            .map(|e| e.segments.len())
            .max()
            .unwrap_or(0)
    }

    /// True if ANY captured entry currently contains a `no_graph` eager break segment.
    pub fn any_eager_segments(&self) -> bool {
        self.entries
            .values()
            .any(|e| e.state == GraphState::Captured && e.has_eager_segments)
    }

    /// Aggregate warmup / capture / replay / invalidation statistics.
    #[inline]
    pub fn stats(&self) -> GraphStats {
        self.stats
    }

    fn destroy_entry_graph_slots(engine: &Engine, entry: &GraphEntry) {
        if !entry.slot_leases.is_empty() {
            engine.destroy_graph_slots(&entry.slot_leases);
        }
    }

    /// Evict least-recently-used entries down to `target_entries`, destroying their GPU slots.
    pub fn trim(&mut self, engine: &Engine, target_entries: usize) -> usize {
        let mut evicted = 0;
        while self.entries.len() > target_entries {
            let Some(k) = self.entries.iter().min_by_key(|(_, e)| e.last_used_tick).map(|(k, _)| k.clone()) else { break };
            if let Some(victim) = self.entries.remove(&k) {
                Self::destroy_entry_graph_slots(engine, &victim);
                self.stats.lru_evictions += 1;
                evicted += 1;
            }
        }
        evicted
    }

    fn evict_lru_for_insert(&mut self, engine: &Engine) {
        if self.entries.len() >= self.max_entries { self.trim(engine, self.max_entries.saturating_sub(1)); }
    }

    #[inline]
    fn next_tick(&mut self) -> u64 { self.lru_tick = self.lru_tick.wrapping_add(1); self.lru_tick }

    /// Destroy all captured CUDA graph slots on `engine` and invalidate every entry cleanly so
    /// GPU graph slots never leak across warm-session resets or LoRA hot-swaps.
    pub fn clear_and_destroy(&mut self, engine: &Engine) {
        let leases: Vec<GraphSlotLease> = self
            .entries
            .values()
            .flat_map(|entry| entry.slot_leases.iter().copied())
            .collect();
        if !leases.is_empty() {
            engine.destroy_graph_slots(&leases);
        }
        self.invalidate_all();
    }

    /// Invalidate every captured/warmed graph entry (e.g., after LoRA hot-swap or re-bake).
    pub fn invalidate_all(&mut self) {
        if !self.entries.is_empty() {
            let n = self.entries.len() as u64;
            self.stats.invalidations += n;
            crate::v1::telemetry::inc_graph_invalidation(n);
            self.entries.clear();
        }
    }

    /// Invalidate all entries not matching `geometry_hash`.
    pub fn invalidate_except_geometry(&mut self, geometry_hash: u64) {
        let before = self.entries.len();
        self.entries.retain(|_, e| e.geometry_hash == geometry_hash);
        let removed = (before - self.entries.len()) as u64;
        self.stats.invalidations += removed;
        crate::v1::telemetry::inc_graph_invalidation(removed);
    }

    fn fallback_to_eager_after_capture_failure(
        &mut self,
        ctx: &mut StepCtx,
        key: GraphKey,
        stage: &'static str,
        err: &Error,
        record: &mut impl FnMut(&mut StepCtx) -> Result<()>,
    ) -> Result<GraphRunOutcome> {
        tracing::warn!(
            block_id = key.block_id,
            phase_id = key.phase_id,
            slot_namespace = self.slot_namespace,
            geometry_hash = key.geometry_hash,
            stage,
            error = %err,
            "StepGraph CUDA capture/instantiation failed before block execution; \
             disabling CUDA graphs for this StepGraph and falling back to eager execution"
        );
        self.enabled = false;
        let leases: Vec<GraphSlotLease> = self
            .entries
            .values()
            .flat_map(|entry| entry.slot_leases.iter().copied())
            .collect();
        ctx.engine().destroy_graph_slots(&leases);
        self.invalidate_all();
        self.stats.capture_fallbacks += 1;
        crate::v1::telemetry::inc_graph_capture_fallback();
        record(ctx)?;
        self.stats.eager_runs += 1;
        crate::v1::telemetry::inc_graph_eager();
        Ok(GraphRunOutcome::Eager)
    }

    /// Execute one block/phase under the `Warmup -> Captured -> Replayed` state machine.
    ///
    /// - When disabled, runs `record(ctx)` eagerly.
    /// - On first call for `(block_id, phase_id, geometry_hash)`, warms up eagerly (allowing
    ///   one-time scratch slab sizing).
    /// - On second call for the same geometry, enables capture mode (`ctx.is_capturing() == true`,
    ///   frozen scratch slab), rejecting any host transfers or dynamic slab growth. If CUDA stream
    ///   capture or graph instantiation fails with a non-sticky driver error before any GPU work
    ///   in the block has executed, logs a detailed warning, disables graphs on this `StepGraph`,
    ///   and executes `record(ctx)` eagerly so generation never crashes.
    /// - On third and subsequent calls for the same geometry, validates deterministic scratch
    ///   cursor alignment and replays directly without re-recording `record`.
    /// - If `geometry_hash` changes, automatically invalidates the stale entry and re-warms.
    pub fn run(&mut self, ctx: &mut StepCtx, key: GraphKey, record: impl FnMut(&mut StepCtx) -> Result<()>) -> Result<GraphRunOutcome> {
        self.run_slot(ctx, StepGraphSlot::BlockPhase(key.block_id, key.phase_id), key.block_id, key.phase_id, key.geometry_hash, record)
    }

    /// Execute one block/phase keyed by structural [`StructuralGraphKey`] under bounded-LRU eviction.
    pub fn run_structural(&mut self, ctx: &mut StepCtx, key: StructuralGraphKey, record: impl FnMut(&mut StepCtx) -> Result<()>) -> Result<GraphRunOutcome> {
        let (block_id, phase_id, fp) = (key.block_idx, key.phase, key.fingerprint());
        self.run_slot(ctx, StepGraphSlot::Structural(Box::new(key)), block_id, phase_id, fp, record)
    }

    fn run_slot(&mut self, ctx: &mut StepCtx, slot: StepGraphSlot, block_id: usize, phase_id: u16, geometry_hash: u64, mut record: impl FnMut(&mut StepCtx) -> Result<()>) -> Result<GraphRunOutcome> {
        ctx.check_cancelled()?;
        ctx.ensure_scratch_slab_materialized()?;
        if !self.enabled || ctx.engine().is_metal() || ctx.engine().is_dry_run() || ctx.has_step_verifier() {
            record(ctx)?;
            self.stats.eager_runs += 1;
            crate::v1::telemetry::inc_graph_eager();
            return Ok(GraphRunOutcome::Eager);
        }

        let ctx_sig = CtxStructuralSig::from_ctx(ctx);
        let structural_fp = geometry_hash ^ ctx_sig.fingerprint();
        let invalidated = self.entries.get(&slot).is_some_and(|e| {
            e.geometry_hash != geometry_hash || e.ctx_sig != ctx_sig || !e.slot_leases.iter().all(|&l| ctx.engine().is_graph_slot_live(l))
        });
        if invalidated {
            if let Some(evicted) = self.entries.remove(&slot) {
                Self::destroy_entry_graph_slots(ctx.engine(), &evicted);
            }
            self.stats.invalidations += 1;
            crate::v1::telemetry::inc_graph_invalidation(1);
        }

        let fallback_key = GraphKey::new(block_id, phase_id, geometry_hash);
        let state = self.entries.get(&slot).map(|e| e.state);
        match state {
            None => {
                // Step 0: Warmup eagerly (unfrozen scratch may grow once to high-water mark).
                let cursor_start = ctx.scratch().cursor();
                record(ctx)?;
                let cursor_end = ctx.scratch().cursor();
                let post_sig = CtxStructuralSig::from_ctx(ctx);
                self.evict_lru_for_insert(ctx.engine());
                let tick = self.next_tick();
                self.entries.insert(
                    slot,
                    GraphEntry {
                        geometry_hash,
                        ctx_sig: post_sig,
                        state: GraphState::WarmedUp,
                        cursor_start,
                        cursor_end,
                        replays: 0,
                        last_used_tick: tick,
                        slot_leases: Vec::new(),
                        segments: Vec::new(),
                        segment_cursors: Vec::new(),
                        captured_ops: crate::v1::telemetry::CapturedKernelOps::default(),
                        has_eager_segments: false,
                    },
                );
                self.stats.warmups += 1;
                crate::v1::telemetry::inc_graph_warmup();
                Ok(GraphRunOutcome::Warmup)
            }
            Some(GraphState::WarmedUp) => {
                // Step 1: Capture under strict capture-mode guards (+ live segmented `CUgraphExec`
                // + `varena::enter_capture` when backed by a live CUDA `Engine`).
                // Supports breakable CUDA graphs via `ctx.no_graph(...)`!
                let cursor_start = ctx.scratch().cursor();
                #[cfg(test)]
                let fail_begin_for_test = self.fail_next_begin_capture_for_test.take();
                #[cfg(test)]
                let fail_finish_for_test = self.fail_next_capture_finish_for_test.take();
                #[cfg(test)]
                let fail_no_graph_seg_for_test = self.fail_next_no_graph_seg_for_test.take();
                let caller_live_slots: Vec<usize> = self
                    .entries
                    .iter()
                    .filter(|(k, e)| {
                        **k != slot
                            && e.state == GraphState::Captured
                            && e.geometry_hash == geometry_hash
                            && e.ctx_sig == ctx_sig
                    })
                    .flat_map(|(_, e)| e.slot_leases.iter().map(|l| l.slot_idx))
                    .collect();
                let guard = match CaptureGuard::enter(
                    ctx,
                    self.slot_namespace,
                    Arc::downgrade(&self.owner),
                    block_id,
                    phase_id,
                    structural_fp,
                    caller_live_slots,
                    #[cfg(test)]
                    fail_begin_for_test,
                    #[cfg(test)]
                    fail_finish_for_test,
                    #[cfg(test)]
                    fail_no_graph_seg_for_test,
                ) {
                    Ok(g) => g,
                    Err(CaptureSegmentError::RecoverableCapture(err)) => {
                        return self.fallback_to_eager_after_capture_failure(
                            ctx,
                            fallback_key,
                            "begin_capture",
                            &err,
                            &mut record,
                        );
                    }
                    Err(CaptureSegmentError::Fatal(err)) => return Err(err),
                };

                let snap_before_capture = crate::v1::telemetry::snapshot_current();
                if let Err(rec_err) = record(ctx) {
                    let cursor_after_err = ctx.scratch().cursor();
                    if let Some(cap_err) =
                        guard.abort_and_take_recoverable_fallback(cursor_start, cursor_after_err)
                    {
                        return self.fallback_to_eager_after_capture_failure(
                            ctx,
                            fallback_key,
                            "no_graph_segment_0",
                            &cap_err,
                            &mut record,
                        );
                    }
                    return Err(rec_err);
                }
                let snap_after_capture = crate::v1::telemetry::snapshot_current();

                let cursor_end = ctx.scratch().cursor();
                let (segments, segment_cursors, slot_leases) =
                    match guard.finish(cursor_start, cursor_end) {
                        Ok(res) => res,
                        Err(CaptureSegmentError::RecoverableCapture(err)) => {
                            return self.fallback_to_eager_after_capture_failure(
                                ctx,
                                fallback_key,
                                "end_or_instantiate",
                                &err,
                                &mut record,
                            );
                        }
                        Err(CaptureSegmentError::Fatal(err)) => return Err(err),
                    };
                let post_sig = CtxStructuralSig::from_ctx(ctx);
                let tick = self.next_tick();
                let entry = self
                    .entries
                    .get_mut(&slot)
                    .expect("warmed-up StepGraph entry present after capture");
                if post_sig != ctx_sig {
                    // An eager break (e.g. `ctx.no_graph(...)`) reallocated scratch or mutated
                    // policies mid-capture, so earlier captured segments may have baked stale VAs.
                    // Destroy their GPU graph slots via generation-guarded leases, stay WarmedUp,
                    // and recapture on the next step.
                    if !slot_leases.is_empty() {
                        ctx.engine().destroy_graph_slots(&slot_leases);
                    }
                    entry.ctx_sig = post_sig;
                    entry.state = GraphState::WarmedUp;
                    entry.cursor_start = cursor_start;
                    entry.cursor_end = cursor_end;
                    entry.last_used_tick = tick;
                    entry.slot_leases.clear();
                    entry.segments.clear();
                    entry.segment_cursors.clear();
                    self.stats.invalidations += 1;
                    self.stats.warmups += 1;
                    return Ok(GraphRunOutcome::Warmup);
                }
                let has_eager_segments = segments
                    .iter()
                    .any(|seg| matches!(seg, GraphSegment::Eager(_)));
                entry.ctx_sig = post_sig;
                entry.state = GraphState::Captured;
                entry.cursor_start = cursor_start;
                entry.cursor_end = cursor_end;
                entry.last_used_tick = tick;
                entry.slot_leases = slot_leases;
                entry.segments = segments;
                entry.segment_cursors = segment_cursors;
                entry.captured_ops = crate::v1::telemetry::CapturedKernelOps::from_delta(
                    snap_before_capture,
                    snap_after_capture,
                );
                entry.has_eager_segments = has_eager_segments;
                self.stats.captures += 1;
                crate::v1::telemetry::inc_graph_capture();
                ctx.record_graph_capture();
                Ok(GraphRunOutcome::Captured)
            }
            Some(GraphState::Captured) => {
                // Step 2+: Replay directly (graph segments + interleaved eager thunks in exact order);
                // verify deterministic scratch cursor alignment!
                let tick = self.next_tick();
                let entry = self
                    .entries
                    .get_mut(&slot)
                    .expect("captured StepGraph entry present on replay");
                let cursor_now = ctx.scratch().cursor();
                if cursor_now != entry.cursor_start {
                    return Err(Error::Schedule(format!(
                        "StepGraph replay for block {} phase {} observed scratch cursor {cursor_now} B != captured {} B (non-deterministic bump offset)",
                        block_id, phase_id, entry.cursor_start
                    )));
                }
                if entry.cursor_end != entry.cursor_start {
                    return Err(Error::Schedule(format!(
                        "StepGraph replay for block {} phase {} cannot replay an un-scoped graph that left scratch cursor at {} B != start {} B",
                        block_id, phase_id, entry.cursor_end, entry.cursor_start
                    )));
                }
                for (seg, &seg_cursor) in entry.segments.iter().zip(entry.segment_cursors.iter()) {
                    match seg {
                        GraphSegment::Graph(cuda_slot) => {
                            #[cfg(feature = "cuda")]
                            if let Some(slot_idx) = *cuda_slot {
                                let cuda = ctx.engine().cuda_inner()?;
                                cuda.launch_graph(slot_idx)?;
                            }
                            #[cfg(not(feature = "cuda"))]
                            let _ = cuda_slot;
                        }
                        GraphSegment::Eager(thunk) => {
                            let _freeze_guard = ReplayFreezeGuard::enter(ctx.scratch());
                            let _replay_scope = ctx.scratch().enter_scope();
                            let expected_cursor = if seg_cursor > entry.cursor_start {
                                ctx.scratch().advance_cursor_for_replay(seg_cursor)?;
                                seg_cursor
                            } else {
                                entry.cursor_start
                            };
                            ctx.run_replayed_eager_thunk(thunk)?;
                            let after = ctx.scratch().cursor();
                            if after != expected_cursor {
                                return Err(Error::Schedule(format!(
                                    "StepGraph replay eager segment for block {} phase {} leaked scratch cursor {after} B != {expected_cursor} B",
                                    block_id, phase_id
                                )));
                            }
                        }
                    }
                }
                if !entry.has_eager_segments {
                    entry.captured_ops.credit_replay();
                }
                entry.last_used_tick = tick;
                entry.replays += 1;
                self.stats.replays += 1;
                crate::v1::telemetry::inc_graph_replay();
                ctx.record_graph_replay();
                Ok(GraphRunOutcome::Replayed)
            }
        }
    }
}

/// Default bounded-LRU regime capacity for [`RegimeStepGraphCache`] (covers Dense/Sparse ×
/// Cond/Uncond video regimes concurrently without recapture).
pub const DEFAULT_REGIME_CACHE_CAPACITY: usize = 4;

fn add_graph_stats(dst: &mut GraphStats, src: GraphStats) {
    dst.warmups += src.warmups; dst.captures += src.captures; dst.replays += src.replays;
    dst.eager_runs += src.eager_runs; dst.invalidations += src.invalidations;
    dst.capture_fallbacks += src.capture_fallbacks; dst.lru_evictions += src.lru_evictions;
}

#[derive(Debug, Clone)]
struct RegimeSlot { graph: StepGraph, last_used_tick: u64 }

/// Bounded-LRU multi-regime [`StepGraph`] cache (`strassen::graph::RegimeStepGraphCache`).
///
/// Each regime key `K` (e.g., dense vs sparse attention, cond vs uncond CFG, stage 1 vs stage 2)
/// owns a dedicated [`StepGraph`] with its own CUDA slot namespace so switching regimes preserves
/// captured CUDA graphs. Structural changes in `io_tensors` ([`io_tensors_sig`]) or [`StepCtx`]
/// state auto-invalidate only the affected regime; `Engine::dry_run()` and active
/// [`StepVerifier`](crate::plan::StepVerifier) runs bypass eagerly without mutating warm slots.
#[derive(Debug, Clone)]
pub struct RegimeStepGraphCache<K: Eq + Hash + Clone> {
    enabled: bool,
    max_regimes: usize,
    base_slot_namespace: u16,
    next_ns_offset: u16,
    free_namespaces: Vec<u16>,
    lru_tick: u64,
    regimes: HashMap<K, RegimeSlot>,
    archived_stats: GraphStats,
    regime_evictions: u64,
}

impl<K: Eq + Hash + Clone> Default for RegimeStepGraphCache<K> {
    fn default() -> Self { Self::new(true) }
}

impl<K: Eq + Hash + Clone> RegimeStepGraphCache<K> {
    /// Create a regime cache with the default capacity ([`DEFAULT_REGIME_CACHE_CAPACITY`] = 4).
    pub fn new(enabled: bool) -> Self { Self::with_base_namespace_and_capacity(enabled, 0, DEFAULT_REGIME_CACHE_CAPACITY) }
    /// Create a regime cache with an explicit bounded LRU capacity (clamped to `>= 1`).
    pub fn with_capacity(enabled: bool, max_regimes: usize) -> Self { Self::with_base_namespace_and_capacity(enabled, 0, max_regimes) }
    /// Create a regime cache anchored at `base_slot_namespace` with bounded capacity `max_regimes`.
    pub fn with_base_namespace_and_capacity(enabled: bool, base_slot_namespace: u16, max_regimes: usize) -> Self {
        Self {
            enabled, max_regimes: max_regimes.max(1), base_slot_namespace, next_ns_offset: 0,
            free_namespaces: Vec::new(), lru_tick: 0, regimes: HashMap::new(),
            archived_stats: GraphStats::default(), regime_evictions: 0,
        }
    }

    #[inline] pub fn is_enabled(&self) -> bool { self.enabled }
    #[inline] pub fn max_regimes(&self) -> usize { self.max_regimes }
    #[inline] pub fn len(&self) -> usize { self.regimes.len() }
    #[inline] pub fn is_empty(&self) -> bool { self.regimes.is_empty() }
    #[inline] pub fn contains(&self, regime: &K) -> bool { self.regimes.contains_key(regime) }
    #[inline] pub fn get(&self, regime: &K) -> Option<&StepGraph> { self.regimes.get(regime).map(|s| &s.graph) }
    #[inline] pub fn regime_state(&self, regime: &K) -> Option<GraphState> { self.get(regime).and_then(|g| g.state_of(0, 0)) }
    #[inline] pub fn regime_slot_namespace(&self, regime: &K) -> Option<u16> { self.get(regime).map(StepGraph::slot_namespace) }
    #[inline] pub fn regime_evictions(&self) -> u64 { self.regime_evictions }

    #[inline]
    fn next_tick(&mut self) -> u64 { self.lru_tick = self.lru_tick.wrapping_add(1); self.lru_tick }

    fn alloc_namespace(&mut self) -> u16 {
        if let Some(ns) = self.free_namespaces.pop() { return ns; }
        let ns = self.base_slot_namespace.wrapping_add(self.next_ns_offset);
        self.next_ns_offset = self.next_ns_offset.wrapping_add(1);
        ns
    }

    fn evict_one_lru(&mut self, engine: &Engine) -> bool {
        let Some(victim_key) = self.regimes.iter().min_by_key(|(_, s)| s.last_used_tick).map(|(k, _)| k.clone()) else {
            return false;
        };
        if let Some(mut victim) = self.regimes.remove(&victim_key) {
            victim.graph.clear_and_destroy(engine);
            add_graph_stats(&mut self.archived_stats, victim.graph.stats());
            self.archived_stats.lru_evictions += 1;
            self.regime_evictions += 1;
            self.free_namespaces.push(victim.graph.slot_namespace());
            return true;
        }
        false
    }

    /// Look up or allocate the dedicated [`StepGraph`] for `regime`, touching LRU recency and
    /// evicting the LRU regime (destroying its GPU graph slots on `engine`) when at capacity.
    pub fn get_or_insert_mut(&mut self, engine: &Engine, regime: K) -> &mut StepGraph {
        let tick = self.next_tick();
        if !self.regimes.contains_key(&regime) {
            while self.regimes.len() >= self.max_regimes && self.evict_one_lru(engine) {}
            let ns = self.alloc_namespace();
            self.regimes.insert(regime.clone(), RegimeSlot {
                graph: StepGraph::with_slot_namespace(self.enabled, ns),
                last_used_tick: tick,
            });
        }
        let slot = self.regimes.get_mut(&regime).expect("regime slot present");
        slot.last_used_tick = tick;
        &mut slot.graph
    }

    /// Execute one graphed step under `regime` keyed by `io_tensors` ([`io_tensors_sig`]) and
    /// [`StepCtx`] structural state, preserving captured graphs across regime switches.
    pub fn run_regime(&mut self, ctx: &mut StepCtx, regime: K, io_tensors: &[&Tensor], f: impl FnMut(&mut StepCtx) -> Result<()>) -> Result<GraphRunOutcome> {
        self.run_regime_block(ctx, regime, 0, 0, io_tensors, f)
    }

    /// Execute one `(block_id, phase_id)` unit inside `regime`'s dedicated [`StepGraph`].
    pub fn run_regime_block(&mut self, ctx: &mut StepCtx, regime: K, block_id: usize, phase_id: u16, io_tensors: &[&Tensor], mut f: impl FnMut(&mut StepCtx) -> Result<()>) -> Result<GraphRunOutcome> {
        ctx.check_cancelled()?;
        ctx.ensure_scratch_slab_materialized()?;
        if !self.enabled || ctx.engine().is_metal() || ctx.engine().is_dry_run() || ctx.has_step_verifier() {
            f(ctx)?;
            self.archived_stats.eager_runs += 1;
            crate::v1::telemetry::inc_graph_eager();
            return Ok(GraphRunOutcome::Eager);
        }
        let geom = io_tensors_sig("", io_tensors);
        let graph = self.get_or_insert_mut(ctx.engine(), regime);
        graph.run(ctx, GraphKey::new(block_id, phase_id, geom), f)
    }

    /// Evict least-recently-used regimes down to `target_regimes`, destroying their GPU slots.
    pub fn trim(&mut self, engine: &Engine, target_regimes: usize) -> usize {
        let mut evicted = 0;
        while self.regimes.len() > target_regimes && self.evict_one_lru(engine) { evicted += 1; }
        evicted
    }

    /// Evict every regime other than `keep` (destroying their GPU slots on `engine`).
    pub fn evict_except(&mut self, engine: &Engine, keep: &K) -> usize {
        let victims: Vec<K> = self.regimes.keys().filter(|k| *k != keep).cloned().collect();
        let count = victims.len();
        for key in victims {
            if let Some(mut slot) = self.regimes.remove(&key) {
                slot.graph.clear_and_destroy(engine);
                add_graph_stats(&mut self.archived_stats, slot.graph.stats());
                self.free_namespaces.push(slot.graph.slot_namespace());
            }
        }
        count
    }

    /// Deterministically invalidate and clear all cached regimes (archiving counters and resetting
    /// namespace allocation). Prefer [`Self::destroy_all`] when an [`Engine`] is available.
    pub fn clear(&mut self) {
        for (_, mut slot) in self.regimes.drain() {
            slot.graph.invalidate_all();
            add_graph_stats(&mut self.archived_stats, slot.graph.stats());
        }
        self.free_namespaces.clear();
        self.next_ns_offset = 0;
    }

    /// Destroy all captured GPU graph slots on `engine` and clear every cached regime cleanly.
    pub fn destroy_all(&mut self, engine: &Engine) {
        for (_, mut slot) in self.regimes.drain() {
            slot.graph.clear_and_destroy(engine);
            add_graph_stats(&mut self.archived_stats, slot.graph.stats());
        }
        self.free_namespaces.clear();
        self.next_ns_offset = 0;
    }

    /// Aggregate statistics summed deterministically across all live and evicted/cleared regimes.
    pub fn stats(&self) -> StepGraphStats {
        let mut total = self.archived_stats;
        for slot in self.regimes.values() { add_graph_stats(&mut total, slot.graph.stats()); }
        total
    }
}

/// Declarative block scheduling and memory estimates for model authors.
pub use crate::raw_graph::{
    BlockGraphSpec, BlockKernelOp, BlockStreamSchedule, ResidencyMode, ScheduleVerification, VmmBudget,
    build_block_stream_schedule, verify_multi_step_schedule, verify_schedule,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v1::tensor::DType;

    #[test]
    fn step_graph_warmup_capture_replay_and_geometry_invalidation() {
        let mut ctx = StepCtx::new(64 * 1024);
        let mut graph = StepGraph::new(true);
        let geom_a = geometry_hash(&[1, 4096, 3072]);
        let geom_b = geometry_hash(&[1, 1024, 3072]);
        assert_ne!(geom_a, geom_b);

        let mut record_invocations = 0usize;
        let key_a = GraphKey::new(0, 0, geom_a);

        // Step 0 -> Warmup (record executes, capturing == false)
        ctx.begin_step();
        let o0 = graph
            .run(&mut ctx, key_a, |c| {
                assert!(!c.is_capturing());
                record_invocations += 1;
                c.scope(|s| {
                    let _t = s.alloc([64, 64], DType::Bf16)?;
                    Ok(())
                })
            })
            .unwrap();
        assert_eq!(o0, GraphRunOutcome::Warmup);
        assert_eq!(graph.state_of(0, 0), Some(GraphState::WarmedUp));
        assert_eq!(record_invocations, 1);

        // Step 1 -> Capture (record executes, capturing == true, scratch frozen)
        ctx.begin_step();
        let o1 = graph
            .run(&mut ctx, key_a, |c| {
                assert!(c.is_capturing());
                assert!(c.scratch().is_frozen());
                record_invocations += 1;
                c.scope(|s| {
                    let _t = s.alloc([64, 64], DType::Bf16)?;
                    Ok(())
                })
            })
            .unwrap();
        assert_eq!(o1, GraphRunOutcome::Captured);
        assert!(!ctx.is_capturing());
        assert!(!ctx.scratch().is_frozen());
        assert_eq!(graph.state_of(0, 0), Some(GraphState::Captured));
        assert_eq!(record_invocations, 2);

        // Step 2 -> Replay (record closure is NOT re-run!)
        ctx.begin_step();
        let o2 = graph
            .run(&mut ctx, key_a, |_| {
                record_invocations += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(o2, GraphRunOutcome::Replayed);
        assert_eq!(record_invocations, 2);

        // Geometry change -> automatic invalidation and fresh Warmup!
        let key_b = GraphKey::new(0, 0, geom_b);
        ctx.begin_step();
        let o3 = graph
            .run(&mut ctx, key_b, |c| {
                assert!(!c.is_capturing());
                record_invocations += 1;
                c.scope(|s| {
                    let _t = s.alloc([32, 64], DType::Bf16)?;
                    Ok(())
                })
            })
            .unwrap();
        assert_eq!(o3, GraphRunOutcome::Warmup);
        assert_eq!(graph.geometry_of(0, 0), Some(geom_b));
        assert_eq!(graph.stats().invalidations, 1);
        assert_eq!(record_invocations, 3);
    }

    #[test]
    fn step_graph_scratch_generation_bump_invalidates_captured_slot() {
        let mut ctx = StepCtx::new(64 * 1024);
        let mut graph = StepGraph::new(true);
        let key = GraphKey::new(3, 0, geometry_hash(&[1, 128, 128]));

        let mut runs = 0usize;
        // Step 0 -> Warmup
        ctx.begin_step();
        assert_eq!(
            graph
                .run(&mut ctx, key, |_| {
                    runs += 1;
                    Ok(())
                })
                .unwrap(),
            GraphRunOutcome::Warmup
        );
        // Step 1 -> Capture
        ctx.begin_step();
        assert_eq!(
            graph
                .run(&mut ctx, key, |_| {
                    runs += 1;
                    Ok(())
                })
                .unwrap(),
            GraphRunOutcome::Captured
        );
        // Step 2 -> Replay
        ctx.begin_step();
        assert_eq!(
            graph
                .run(&mut ctx, key, |_| {
                    runs += 1;
                    Ok(())
                })
                .unwrap(),
            GraphRunOutcome::Replayed
        );
        assert_eq!(runs, 2);
        assert_eq!(graph.stats().invalidations, 0);

        // Simulate cuDNN / Conv2d scratch reallocation bumping the engine scratch generation.
        ctx.engine().bump_graph_scratch_generation_for_test();

        // Next call MUST invalidate the stale captured slot and re-warm eagerly (not replay!).
        ctx.begin_step();
        assert_eq!(
            graph
                .run(&mut ctx, key, |c| {
                    assert!(!c.is_capturing());
                    runs += 1;
                    Ok(())
                })
                .unwrap(),
            GraphRunOutcome::Warmup
        );
        assert_eq!(runs, 3);
        assert_eq!(graph.stats().invalidations, 1);
        assert_eq!(graph.state_of(3, 0), Some(GraphState::WarmedUp));

        // Subsequent steps re-capture and replay cleanly at the new generation.
        ctx.begin_step();
        assert_eq!(
            graph
                .run(&mut ctx, key, |c| {
                    assert!(c.is_capturing());
                    runs += 1;
                    Ok(())
                })
                .unwrap(),
            GraphRunOutcome::Captured
        );
        ctx.begin_step();
        assert_eq!(
            graph
                .run(&mut ctx, key, |_| {
                    runs += 1;
                    Ok(())
                })
                .unwrap(),
            GraphRunOutcome::Replayed
        );
        assert_eq!(runs, 4);
        assert_eq!(graph.stats().invalidations, 1);
    }

    #[test]
    fn step_graph_mid_capture_scratch_generation_bump_defers_capture() {
        let mut ctx = StepCtx::new(64 * 1024);
        let mut graph = StepGraph::new(true);
        let key = GraphKey::new(4, 0, geometry_hash(&[1, 64, 64]));

        // Step 0 -> Warmup
        ctx.begin_step();
        assert_eq!(
            graph.run(&mut ctx, key, |_| Ok(())).unwrap(),
            GraphRunOutcome::Warmup
        );
        assert_eq!(graph.state_of(4, 0), Some(GraphState::WarmedUp));

        // Step 1 -> Capture attempt where a `no_graph` eager break bumps scratch generation
        // mid-capture: MUST NOT mark Captured (returns Warmup and clears stale segments)!
        ctx.begin_step();
        let o1 = graph
            .run(&mut ctx, key, |c| {
                c.no_graph(|ec| {
                    ec.engine().bump_graph_scratch_generation_for_test();
                    Ok(())
                })
            })
            .unwrap();
        assert_eq!(o1, GraphRunOutcome::Warmup);
        assert_eq!(graph.state_of(4, 0), Some(GraphState::WarmedUp));
        assert_eq!(graph.segment_count(4, 0), Some(0));
        assert_eq!(graph.stats().captures, 0);
        assert_eq!(graph.stats().invalidations, 1);

        // Step 2 -> Clean capture at the new stable generation -> Step 3 replays cleanly!
        ctx.begin_step();
        assert_eq!(
            graph
                .run(&mut ctx, key, |c| {
                    assert!(c.is_capturing());
                    Ok(())
                })
                .unwrap(),
            GraphRunOutcome::Captured
        );
        assert_eq!(graph.state_of(4, 0), Some(GraphState::Captured));

        ctx.begin_step();
        assert_eq!(
            graph
                .run(&mut ctx, key, |_| {
                    panic!("captured graph should replay without re-running closure")
                })
                .unwrap(),
            GraphRunOutcome::Replayed
        );
    }

    #[test]
    fn step_graph_rejects_host_transfers_and_scratch_growth_during_capture() {
        let mut ctx = StepCtx::new(4096);
        let mut graph = StepGraph::new(true);
        let key = GraphKey::new(1, 0, geometry_hash(&[1, 64]));

        // Step 0 warmup succeeds
        ctx.begin_step();
        graph.run(&mut ctx, key, |_| Ok(())).unwrap();

        // Step 1 capture rejects host transfer loudly AND cleans up capture flag on error!
        ctx.begin_step();
        let err = graph.run(&mut ctx, key, |c| {
            let _bad = c.from_host_f32(&[1.0, 2.0, 3.0, 4.0], [4])?;
            Ok(())
        });
        assert!(err.is_err());
        assert!(!ctx.is_capturing(), "capture flag must be cleared on error");
        assert!(
            !ctx.scratch().is_frozen(),
            "scratch freeze must be cleared on error"
        );
        assert_eq!(
            graph.state_of(1, 0),
            Some(GraphState::WarmedUp),
            "failed capture must not mark graph Captured"
        );

        // Capture also rejects scratch slab overflow when frozen!
        ctx.begin_step();
        let err_grow = graph.run(&mut ctx, key, |c| {
            c.scope(|s| {
                let _too_big = s.alloc([1024, 1024], DType::F32)?;
                Ok(())
            })
        });
        assert!(err_grow.is_err());
        assert!(!ctx.is_capturing());
        assert!(!ctx.scratch().is_frozen());

        // Capture also rejects alloc_persistent and to_host_bytes!
        let host_t = ctx.from_host_f32(&[1.0, 2.0], [2]).unwrap();
        ctx.begin_step();
        let err_dl = graph.run(&mut ctx, key, |c| {
            let _b = c.to_host_bytes(&host_t)?;
            Ok(())
        });
        assert!(err_dl.is_err());

        ctx.begin_step();
        let err_p = graph.run(&mut ctx, key, |c| {
            let _p = c.alloc_persistent([4], DType::Bf16)?;
            Ok(())
        });
        assert!(err_p.is_err());

        // Disabled StepGraph runs eagerly without setting capturing flag
        let mut eager = StepGraph::new(false);
        ctx.begin_step();
        let out = eager
            .run(&mut ctx, key, |c| {
                assert!(!c.is_capturing());
                Ok(())
            })
            .unwrap();
        assert_eq!(out, GraphRunOutcome::Eager);
        assert_eq!(eager.stats().eager_runs, 1);

        // Un-scoped capture (cursor_end != cursor_start) fails IMMEDIATELY at capture time
        // and stays WarmedUp instead of transitioning to Captured!
        let unscoped_key = GraphKey::new(2, 0, geometry_hash(&[1, 16]));
        ctx.begin_step();
        assert_eq!(
            graph.run(&mut ctx, unscoped_key, |_| Ok(())).unwrap(),
            GraphRunOutcome::Warmup
        );
        ctx.begin_step();
        let err_unscoped = graph.run(&mut ctx, unscoped_key, |c| {
            let _leaked = c.alloc([16, 16], DType::Bf16)?;
            Ok(())
        });
        assert!(err_unscoped.is_err());
        assert_eq!(graph.state_of(2, 0), Some(GraphState::WarmedUp));

        // Nested capture on the same StepCtx is rejected loudly via compare_exchange!
        let mut inner_graph = StepGraph::new(true);
        let inner_key = GraphKey::new(9, 0, geometry_hash(&[1, 8]));
        ctx.begin_step();
        inner_graph.run(&mut ctx, inner_key, |_| Ok(())).unwrap(); // warm up inner_graph
        ctx.begin_step();
        let err_nested = graph.run(&mut ctx, unscoped_key, |c| {
            inner_graph.run(c, inner_key, |_| Ok(()))?;
            Ok(())
        });
        assert!(err_nested.is_err());
        assert!(!ctx.is_capturing());
        assert!(!ctx.scratch().is_frozen());
    }

    #[test]
    fn breakable_cuda_graphs_no_graph_segmented_replay_nested_and_rollback() {
        let mut ctx = StepCtx::new(64 * 1024);
        let mut graph = StepGraph::new(true);
        let key = GraphKey::new(7, 0, geometry_hash(&[1, 128, 64]));

        let trace = Arc::new(Mutex::new(Vec::<String>::new()));

        let run_block =
            |c: &mut StepCtx, tr: &Arc<Mutex<Vec<String>>>, expect_frozen: bool| -> Result<()> {
                let t1 = Arc::clone(tr);
                let t2 = Arc::clone(tr);
                c.scope_mut(|s| {
                    // Segment 0: normal captured scratch allocation
                    let _pre = s.alloc([16, 16], DType::Bf16)?;
                    let pre_cursor = s.scratch().cursor();
                    assert!(pre_cursor > 0);

                    // First eager break (supports host transfer + nested no_graph, while keeping
                    // ScratchArena frozen during capture & replay so baked graph VAs never move!)
                    s.no_graph(move |ec| {
                        assert!(!ec.is_capturing());
                        assert_eq!(
                            ec.scratch().is_frozen(),
                            expect_frozen,
                            "ScratchArena must stay frozen across no_graph during capture & replay"
                        );
                        assert_eq!(ec.no_graph_depth(), 1);
                        let _host_ok = ec.from_host_f32(&[1.0, 2.0], [2])?;
                        t1.lock().unwrap().push("eager_1_outer_start".into());
                        let t1_in = Arc::clone(&t1);
                        ec.no_graph(move |nested| {
                            assert!(!nested.is_capturing());
                            assert_eq!(nested.scratch().is_frozen(), expect_frozen);
                            assert_eq!(nested.no_graph_depth(), 2);
                            t1_in.lock().unwrap().push("eager_1_nested".into());
                            nested.scope(|ns| {
                                let _tmp = ns.alloc([8, 8], DType::F32)?;
                                Ok(())
                            })
                        })?;
                        assert_eq!(ec.no_graph_depth(), 1);
                        assert!(!ec.is_capturing());
                        t1.lock().unwrap().push("eager_1_outer_end".into());
                        Ok(())
                    })?;

                    // Second eager break
                    s.no_graph(move |ec| {
                        assert!(!ec.is_capturing());
                        assert_eq!(ec.scratch().is_frozen(), expect_frozen);
                        assert_eq!(ec.no_graph_depth(), 1);
                        t2.lock().unwrap().push("eager_2".into());
                        Ok(())
                    })?;

                    // Segment 2: trailing captured allocation (rewinds on scope_mut exit)
                    let _post = s.alloc([16, 16], DType::Bf16)?;
                    Ok(())
                })
            };

        // Step 0: Warmup (ScratchArena unfrozen so one-time slab sizing works)
        ctx.begin_step();
        let o0 = graph
            .run(&mut ctx, key, |c| run_block(c, &trace, false))
            .unwrap();
        assert_eq!(o0, GraphRunOutcome::Warmup);
        assert_eq!(ctx.scratch().cursor(), 0);
        assert_eq!(
            *trace.lock().unwrap(),
            vec![
                "eager_1_outer_start",
                "eager_1_nested",
                "eager_1_outer_end",
                "eager_2"
            ]
        );
        trace.lock().unwrap().clear();

        // Step 1: Capture (produces 5 segments: Graph0 -> Eager1 -> Graph1 -> Eager2 -> Graph2,
        // with ScratchArena frozen throughout!)
        ctx.begin_step();
        let o1 = graph
            .run(&mut ctx, key, |c| {
                assert!(c.is_capturing());
                run_block(c, &trace, true)?;
                assert!(c.is_capturing(), "capture must be active after no_graph returns Ok");
                assert!(c.scratch().is_frozen());
                Ok(())
            })
            .unwrap();
        assert_eq!(o1, GraphRunOutcome::Captured);
        assert!(!ctx.is_capturing());
        assert!(!ctx.scratch().is_frozen());
        assert_eq!(ctx.no_graph_depth(), 0);
        assert_eq!(ctx.scratch().cursor(), 0);
        assert_eq!(graph.segment_count(7, 0), Some(5));
        assert_eq!(
            *trace.lock().unwrap(),
            vec![
                "eager_1_outer_start",
                "eager_1_nested",
                "eager_1_outer_end",
                "eager_2"
            ]
        );
        trace.lock().unwrap().clear();

        // Step 2: Replay (outer closure is NOT called, but Eager1 & Eager2 replay in exact order!)
        ctx.begin_step();
        let mut outer_called = false;
        let o2 = graph
            .run(&mut ctx, key, |_| {
                outer_called = true;
                Ok(())
            })
            .unwrap();
        assert_eq!(o2, GraphRunOutcome::Replayed);
        assert!(!outer_called, "outer record closure must not re-run on replay");
        assert_eq!(ctx.scratch().cursor(), 0);
        assert_eq!(
            *trace.lock().unwrap(),
            vec![
                "eager_1_outer_start",
                "eager_1_nested",
                "eager_1_outer_end",
                "eager_2"
            ]
        );

        // Error rollback inside `no_graph`: guards unwind cleanly and slot stays WarmedUp!
        let err_key = GraphKey::new(8, 0, geometry_hash(&[1, 32]));
        ctx.begin_step();
        assert_eq!(
            graph.run(&mut ctx, err_key, |_| Ok(())).unwrap(),
            GraphRunOutcome::Warmup
        );
        ctx.begin_step();
        let err = graph.run(&mut ctx, err_key, |c| {
            c.no_graph(|_| Err(Error::Schedule("simulated eager break error".into())))
        });
        assert!(err.is_err());
        assert!(!ctx.is_capturing());
        assert!(!ctx.scratch().is_frozen());
        assert_eq!(ctx.no_graph_depth(), 0);
        assert_eq!(ctx.scratch().cursor(), 0);
        assert_eq!(
            graph.state_of(8, 0),
            Some(GraphState::WarmedUp),
            "failing no_graph must leave slot WarmedUp"
        );

        // Panic rollback inside `no_graph`: guards unwind cleanly and slot stays WarmedUp!
        ctx.begin_step();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = graph.run(&mut ctx, err_key, |c| {
                c.no_graph(|_| panic!("simulated panic inside no_graph"))
            });
        }));
        assert!(panicked.is_err());
        assert!(!ctx.is_capturing());
        assert!(!ctx.scratch().is_frozen());
        assert_eq!(ctx.no_graph_depth(), 0);
        assert_eq!(ctx.scratch().cursor(), 0);
        assert_eq!(graph.state_of(8, 0), Some(GraphState::WarmedUp));

        // Scratch slab growth inside `no_graph` MUST be refused loudly during BOTH capture AND
        // replay (preventing CUDA graph baked-VA UAF)!
        let cap_before = ctx.scratch().capacity_bytes();
        let grow_key = GraphKey::new(9, 0, geometry_hash(&[1, 64]));
        let trigger_overflow = Arc::new(AtomicBool::new(false));
        let trigger_cap = Arc::clone(&trigger_overflow);
        let run_growable = move |c: &mut StepCtx| -> Result<()> {
            let trig = Arc::clone(&trigger_cap);
            c.no_graph(move |ec| {
                if trig.load(Ordering::Acquire) {
                    ec.scope(|s| {
                        let _too_big = s.alloc([1024, 1024], DType::F32)?;
                        Ok(())
                    })
                } else {
                    Ok(())
                }
            })
        };
        // Warmup -> Capture succeeds without overflow
        ctx.begin_step();
        assert_eq!(
            graph.run(&mut ctx, grow_key, &run_growable).unwrap(),
            GraphRunOutcome::Warmup
        );
        // Overflow during capture is rejected loudly!
        trigger_overflow.store(true, Ordering::Release);
        ctx.begin_step();
        assert!(
            graph.run(&mut ctx, grow_key, &run_growable).is_err(),
            "scratch growth inside no_graph during capture must fail loudly"
        );
        assert_eq!(ctx.scratch().capacity_bytes(), cap_before);
        assert!(!ctx.scratch().is_frozen());
        assert_eq!(graph.state_of(9, 0), Some(GraphState::WarmedUp));

        // Now capture cleanly, then trigger overflow on Step 2 REPLAY — must also fail loudly!
        trigger_overflow.store(false, Ordering::Release);
        ctx.begin_step();
        assert_eq!(
            graph.run(&mut ctx, grow_key, &run_growable).unwrap(),
            GraphRunOutcome::Captured
        );
        trigger_overflow.store(true, Ordering::Release);
        ctx.begin_step();
        assert!(
            graph.run(&mut ctx, grow_key, |_| Ok(())).is_err(),
            "scratch growth inside Eager replay segment must fail loudly"
        );
        assert_eq!(ctx.scratch().capacity_bytes(), cap_before);
        assert!(!ctx.scratch().is_frozen());
        assert_eq!(ctx.scratch().cursor(), 0);
    }

    #[test]
    fn step_graph_slot_table_refuses_live_collision_and_reuses_dropped_owner() {
        use crate::v1::engine::GraphSlotTable;

        let mut table = GraphSlotTable::new(4);

        // 1. Two live default-namespace StepGraphs sharing `(block_id, phase_id, seg_idx)` MUST fail loudly.
        let graph_a = StepGraph::new(true);
        let graph_b = StepGraph::new(true);
        assert_eq!(graph_a.slot_namespace(), 0);
        assert_eq!(graph_b.slot_namespace(), 0);

        let slot_a = graph_a.resolve_slot_for_test(&mut table, 0, 0, 0).unwrap();
        assert_eq!(slot_a, 0);

        // Same live owner recapturing (e.g. after geometry invalidation) reuses its own slot cleanly.
        assert_eq!(
            graph_a.resolve_slot_for_test(&mut table, 0, 0, 0).unwrap(),
            slot_a
        );

        let err = graph_b
            .resolve_slot_for_test(&mut table, 0, 0, 0)
            .expect_err("two live StepGraph instances on the same slot must fail loudly");
        assert!(
            matches!(err, Error::Schedule(ref msg) if msg.contains("StepGraph slot collision")),
            "expected StepGraph slot collision error, got {err:?}"
        );

        // 2. Distinct namespaces (`0` vs `1`) coexist live without colliding.
        let graph_ns1 = StepGraph::with_slot_namespace(true, 1);
        assert_eq!(graph_ns1.slot_namespace(), 1);
        let slot_ns1 = graph_ns1
            .resolve_slot_for_test(&mut table, 0, 0, 0)
            .unwrap();
        assert_eq!(slot_ns1, 1);
        assert_ne!(slot_ns1, slot_a);

        // 3. Dropping `graph_a` allows a fresh StepGraph (e.g. next WarmRunner request) to
        //    cleanly reuse `slot_a` with ZERO slot leak even across many requests!
        drop(graph_a);
        drop(graph_b);
        for _ in 0..16 {
            let next_req = StepGraph::new(true);
            let reused = next_req.resolve_slot_for_test(&mut table, 0, 0, 0).unwrap();
            assert_eq!(reused, slot_a);
        }

        // 4. ActiveCaptureState propagates `slot_namespace` and `owner` across `no_graph` breaks.
        let mut ctx = StepCtx::new(64 * 1024);
        let mut ns_graph = StepGraph::with_slot_namespace(true, 7);
        let expected_owner = Arc::downgrade(&ns_graph.owner);
        let key = GraphKey::new(2, 3, geometry_hash(&[1, 32]));
        ctx.begin_step();
        assert_eq!(
            ns_graph.run(&mut ctx, key, |_| Ok(())).unwrap(),
            GraphRunOutcome::Warmup
        );
        ctx.begin_step();
        let observed = Arc::new(Mutex::new(None));
        let observed_cap = Arc::clone(&observed);
        assert_eq!(
            ns_graph
                .run(&mut ctx, key, |c| {
                    let obs_inner = Arc::clone(&observed_cap);
                    let active_slot = c.active_capture_slot();
                    {
                        let guard = active_slot.lock().unwrap();
                        let st = guard.as_ref().expect("active capture state during capture");
                        *obs_inner.lock().unwrap() =
                            Some((st.slot_namespace, Weak::ptr_eq(&st.owner, &expected_owner)));
                    }
                    c.no_graph(|_| Ok(()))
                })
                .unwrap(),
            GraphRunOutcome::Captured
        );
        assert_eq!(*observed.lock().unwrap(), Some((7, true)));
    }

    #[test]
    fn release_ephemeral_buffers_rematerializes_scratch_slab_on_reinvoke_and_recaptures_graph() {
        use crate::kernels::SmArch;
        use crate::v1::engine::Engine;
        use crate::v1::nn::norm::RMSNorm;
        use crate::v1::tensor::DType;

        let engine = Engine::cpu(SmArch::Sm89);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024).unwrap();
        let mut graph = StepGraph::new(true);
        let key = GraphKey::new(0, 0, geometry_hash(&[1, 4]));
        let norm = RMSNorm::no_affine(4, 1e-6);
        let input = ctx.from_host_f32(&[3.0, 4.0, 0.0, 0.0], [1, 4]).unwrap();

        // Warmup -> Capture -> Replay on the initial scratch slab (wrapping block intermediates
        // in `c.scope(...)` so scratch cursor rewinds cleanly, matching real Strassen models).
        for expected in [
            GraphRunOutcome::Warmup,
            GraphRunOutcome::Captured,
            GraphRunOutcome::Replayed,
        ] {
            ctx.begin_step();
            let outcome = graph
                .run(&mut ctx, key, |c| {
                    c.scope(|s| {
                        let _ = norm.forward(s, &input)?;
                        Ok(())
                    })
                })
                .unwrap();
            assert_eq!(outcome, expected);
        }
        let out_initial = ctx
            .to_host_f32(&norm.forward(&ctx, &input).unwrap())
            .unwrap();
        assert_eq!(out_initial.len(), 4);
        assert!((out_initial[0] - 1.2).abs() < 1e-4);
        assert!((out_initial[1] - 1.6).abs() < 1e-4);

        // Simulate `Map(Level::Ram)` releasing all ephemeral GPU/CPU scratch slabs & graphs.
        assert_eq!(engine.scratch_slab_epoch(), 0);
        engine.release_ephemeral_buffers();
        assert_eq!(engine.scratch_slab_epoch(), 1);

        // Re-invoke path 1 (`begin_step` -> smaller-than-prior-capacity `alloc` -> op + recapture):
        // MUST transparently re-materialize the scratch slab without "no slab backing" errors and
        // invalidate + recapture the StepGraph cleanly.
        ctx.begin_step();
        let outcome_re_warm = graph
            .run(&mut ctx, key, |c| {
                c.scope(|s| {
                    let small_tmp = s.alloc([1, 4], DType::F32)?;
                    assert_eq!(small_tmp.byte_len(), 16);
                    let _ = norm.forward(s, &input)?;
                    Ok(())
                })
            })
            .unwrap();
        assert_eq!(outcome_re_warm, GraphRunOutcome::Warmup);
        assert_eq!(graph.stats().invalidations, 1);
        let out_after = ctx
            .to_host_f32(&norm.forward(&ctx, &input).unwrap())
            .unwrap();
        assert_eq!(out_after, out_initial);

        // Subsequent steps re-capture and replay cleanly.
        ctx.begin_step();
        assert_eq!(
            graph
                .run(&mut ctx, key, |c| {
                    c.scope(|s| {
                        let _ = norm.forward(s, &input)?;
                        Ok(())
                    })
                })
                .unwrap(),
            GraphRunOutcome::Captured
        );
        ctx.begin_step();
        assert_eq!(
            graph
                .run(&mut ctx, key, |c| {
                    c.scope(|s| {
                        let _ = norm.forward(s, &input)?;
                        Ok(())
                    })
                })
                .unwrap(),
            GraphRunOutcome::Replayed
        );

        // Re-invoke path 2: direct `alloc` + op WITHOUT `begin_step` (e.g. single-shot BiRefNet /
        // UpscaleDat2 / VAE runners) after a second `release_ephemeral_buffers()`.
        engine.release_ephemeral_buffers();
        assert_eq!(engine.scratch_slab_epoch(), 2);
        let direct_y = norm.forward(&ctx, &input).unwrap();
        assert_eq!(ctx.to_host_f32(&direct_y).unwrap(), out_initial);
    }

    #[test]
    fn vmm_stable_va_scratch_preserves_captured_step_graph_across_release_ephemeral_buffers() {
        use crate::kernels::SmArch;
        use crate::v1::engine::Engine;
        use crate::v1::nn::norm::RMSNorm;

        const GRAN: usize = 2 * 1024 * 1024;
        const RESERVE: usize = 16 * 1024 * 1024;
        let engine = Engine::cpu_with_stable_va_scratch(SmArch::Sm89, GRAN, RESERVE);
        let norm = RMSNorm::no_affine(4, 1e-6);

        {
            let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024).unwrap();
            let arena_id = ctx.scratch().arena_id();
            let va_initial = engine
                .cpu_vmm_slab_va(arena_id)
                .expect("VMM slab should be reserved on StepCtx creation");
            assert_eq!(engine.cpu_vmm_slab_mapped_bytes(arena_id), Some(GRAN));

            let mut graph = StepGraph::new(true);
            let key = GraphKey::new(0, 0, geometry_hash(&[1, 4]));
            let input = ctx.from_host_f32(&[3.0, 4.0, 0.0, 0.0], [1, 4]).unwrap();

            for expected in [
                GraphRunOutcome::Warmup,
                GraphRunOutcome::Captured,
                GraphRunOutcome::Replayed,
            ] {
                ctx.begin_step();
                let outcome = graph
                    .run(&mut ctx, key, |c| {
                        c.scope(|s| {
                            let _ = norm.forward(s, &input)?;
                            Ok(())
                        })
                    })
                    .unwrap();
                assert_eq!(outcome, expected);
            }
            let out_initial = ctx
                .scope(|s| s.to_host_f32(&norm.forward(s, &input)?))
                .unwrap();

            // Simulate `Map(Level::Ram)`: unmap physical pages while preserving exact VA!
            assert_eq!(engine.scratch_slab_epoch(), 0);
            assert_eq!(engine.graph_scratch_generation(), 0);
            engine.release_ephemeral_buffers();
            assert_eq!(engine.scratch_slab_epoch(), 1);
            assert_eq!(
                engine.graph_scratch_generation(),
                0,
                "VMM-backed release_ephemeral_buffers must NOT bump graph_scratch_generation"
            );
            assert_eq!(engine.cpu_vmm_slab_va(arena_id), Some(va_initial));
            assert_eq!(engine.cpu_vmm_slab_mapped_bytes(arena_id), Some(0));
            let st_unmapped = engine.cpu_vmm_stats().unwrap();
            assert_eq!(st_unmapped.live_handles, 0);
            assert_eq!(st_unmapped.live_physical_bytes, 0);
            assert_eq!(st_unmapped.live_reservations, 1);

            // Re-invoke path 1 (`begin_step` -> `StepGraph::run`): physical pages remap back into
            // the identical VA and `StepGraph::run` immediately returns `Replayed` (zero recapture!).
            ctx.begin_step();
            assert_eq!(engine.cpu_vmm_slab_va(arena_id), Some(va_initial));
            assert_eq!(engine.cpu_vmm_slab_mapped_bytes(arena_id), Some(GRAN));
            let outcome_after_swap = graph
                .run(&mut ctx, key, |_| {
                    panic!("captured graph must replay directly without re-recording")
                })
                .unwrap();
            assert_eq!(outcome_after_swap, GraphRunOutcome::Replayed);
            assert_eq!(graph.state_of(0, 0), Some(GraphState::Captured));
            assert_eq!(graph.stats().invalidations, 0);
            assert_eq!(graph.stats().captures, 1);
            assert_eq!(graph.stats().replays, 2);
            let out_after = ctx
                .scope(|s| s.to_host_f32(&norm.forward(s, &input)?))
                .unwrap();
            assert_eq!(out_after, out_initial);

            // Re-invoke path 2: direct `StepGraph::run` WITHOUT `begin_step` after a second
            // `release_ephemeral_buffers()` must still remap physical backing before replay!
            engine.release_ephemeral_buffers();
            assert_eq!(engine.scratch_slab_epoch(), 2);
            assert_eq!(engine.graph_scratch_generation(), 0);
            assert_eq!(engine.cpu_vmm_slab_mapped_bytes(arena_id), Some(0));
            let outcome_direct = graph
                .run(&mut ctx, key, |_| {
                    panic!("captured graph must replay directly without re-recording")
                })
                .unwrap();
            assert_eq!(outcome_direct, GraphRunOutcome::Replayed);
            assert_eq!(engine.cpu_vmm_slab_va(arena_id), Some(va_initial));
            assert_eq!(engine.cpu_vmm_slab_mapped_bytes(arena_id), Some(GRAN));
            assert_eq!(graph.stats().invalidations, 0);
            assert_eq!(graph.stats().replays, 3);
        }

        // Dropping `StepCtx` releases the VMM slab completely (zero leaked reservations/handles).
        let st_final = engine.cpu_vmm_stats().unwrap();
        assert_eq!(st_final.live_reservations, 0);
        assert_eq!(st_final.live_handles, 0);
        assert_eq!(st_final.live_physical_bytes, 0);
    }

    #[test]
    fn vmm_scratch_overflow_raw_fallback_invalidates_captured_step_graph() {
        use crate::kernels::SmArch;
        use crate::v1::engine::Engine;
        use crate::v1::tensor::DType;

        const GRAN: usize = 2 * 1024 * 1024;
        const RESERVE: usize = 4 * 1024 * 1024;
        let engine = Engine::cpu_with_stable_va_scratch(SmArch::Sm89, GRAN, RESERVE);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024).unwrap();
        let arena_id = ctx.scratch().arena_id();
        let mut graph = StepGraph::new(true);
        let key = GraphKey::new(1, 0, geometry_hash(&[1, 16]));

        for expected in [
            GraphRunOutcome::Warmup,
            GraphRunOutcome::Captured,
            GraphRunOutcome::Replayed,
        ] {
            ctx.begin_step();
            let outcome = graph
                .run(&mut ctx, key, |c| {
                    c.scope(|s| {
                        let _ = s.alloc([1, 16], DType::F32)?;
                        Ok(())
                    })
                })
                .unwrap();
            assert_eq!(outcome, expected);
        }
        assert!(engine.cpu_vmm_slab_va(arena_id).is_some());
        assert_eq!(engine.graph_scratch_generation(), 0);

        // Allocate > RESERVE (5 MiB) outside capture -> triggers safe fallback to non-VMM raw slab.
        ctx.begin_step();
        let _big = ctx.alloc([5 * 1024 * 1024], DType::U8).unwrap();
        assert!(
            engine.cpu_vmm_slab_va(arena_id).is_none(),
            "overflowing reservation must drop VMM slab and fall back to raw backing"
        );
        assert_eq!(engine.graph_scratch_generation(), 1);
        assert_eq!(engine.cpu_vmm_stats().unwrap().live_reservations, 0);

        // Now `release_ephemeral_buffers()` sees a raw fallback slab and bumps generation cleanly.
        engine.release_ephemeral_buffers();
        assert_eq!(engine.graph_scratch_generation(), 2);

        // Next `StepGraph::run` MUST detect invalidation and recapture cleanly (`Warmup`).
        ctx.begin_step();
        let outcome = graph
            .run(&mut ctx, key, |c| {
                c.scope(|s| {
                    let _ = s.alloc([1, 16], DType::F32)?;
                    Ok(())
                })
            })
            .unwrap();
        assert_eq!(outcome, GraphRunOutcome::Warmup);
        assert_eq!(graph.stats().invalidations, 1);
    }

    #[test]
    fn vmm_stable_va_scratch_survives_release_ephemeral_buffers_between_warmup_and_capture() {
        use crate::kernels::SmArch;
        use crate::v1::engine::Engine;
        use crate::v1::nn::norm::RMSNorm;

        const GRAN: usize = 2 * 1024 * 1024;
        const RESERVE: usize = 16 * 1024 * 1024;
        let engine = Engine::cpu_with_stable_va_scratch(SmArch::Sm89, GRAN, RESERVE);
        let norm = RMSNorm::no_affine(4, 1e-6);

        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024).unwrap();
        let arena_id = ctx.scratch().arena_id();
        let va_initial = engine
            .cpu_vmm_slab_va(arena_id)
            .expect("VMM slab should be reserved");
        let mut graph = StepGraph::new(true);
        let key = GraphKey::new(2, 0, geometry_hash(&[1, 4]));
        let input = ctx.from_host_f32(&[3.0, 4.0, 0.0, 0.0], [1, 4]).unwrap();

        // Step 0: Warmup.
        ctx.begin_step();
        let out_warm = graph
            .run(&mut ctx, key, |c| {
                c.scope(|s| {
                    let _ = norm.forward(s, &input)?;
                    Ok(())
                })
            })
            .unwrap();
        assert_eq!(out_warm, GraphRunOutcome::Warmup);
        assert_eq!(graph.state_of(2, 0), Some(GraphState::WarmedUp));

        // Demote to host RAM right between Warmup and Capture!
        engine.release_ephemeral_buffers();
        assert_eq!(engine.scratch_slab_epoch(), 1);
        assert_eq!(engine.graph_scratch_generation(), 0);
        assert_eq!(engine.cpu_vmm_slab_va(arena_id), Some(va_initial));
        assert_eq!(engine.cpu_vmm_slab_mapped_bytes(arena_id), Some(0));

        // Step 1: Promote back and capture directly (physical pages remap at identical VA BEFORE
        // capture starts; zero invalidation or extra warmup step!).
        ctx.begin_step();
        assert_eq!(engine.cpu_vmm_slab_mapped_bytes(arena_id), Some(GRAN));
        assert_eq!(engine.cpu_vmm_slab_va(arena_id), Some(va_initial));
        let out_cap = graph
            .run(&mut ctx, key, |c| {
                c.scope(|s| {
                    let _ = norm.forward(s, &input)?;
                    Ok(())
                })
            })
            .unwrap();
        assert_eq!(out_cap, GraphRunOutcome::Captured);
        assert_eq!(graph.state_of(2, 0), Some(GraphState::Captured));
        assert_eq!(graph.stats().invalidations, 0);
        assert_eq!(graph.stats().warmups, 1);
        assert_eq!(graph.stats().captures, 1);

        // Step 2: Replay directly.
        ctx.begin_step();
        let out_replay = graph
            .run(&mut ctx, key, |_| {
                panic!("captured graph must replay without re-recording")
            })
            .unwrap();
        assert_eq!(out_replay, GraphRunOutcome::Replayed);
        assert_eq!(graph.stats().invalidations, 0);
        assert_eq!(graph.stats().replays, 1);
    }

    #[test]
    fn step_graph_capture_instantiate_failure_falls_back_to_eager_without_double_execution() {
        let mut ctx = StepCtx::new(64 * 1024);
        let mut graph = StepGraph::new(true);
        let key0 = GraphKey::new(0, 0, geometry_hash(&[1, 16448, 3072]));
        let key1 = GraphKey::new(1, 0, geometry_hash(&[1, 16448, 3072]));

        // Track host-side capture recording calls vs real non-capturing GPU executions.
        // On CUDA, stream capture records kernels without executing them on GPU; only
        // non-capturing calls (or `cuGraphLaunch`) mutate GPU state.
        let mut capture_records = 0usize;
        let mut executed_on_gpu = 0usize;

        // Step 0: Warmup both blocks eagerly.
        ctx.begin_step();
        for key in [key0, key1] {
            let o = graph
                .run(&mut ctx, key, |c| {
                    assert!(!c.is_capturing());
                    executed_on_gpu += 1;
                    c.scope(|s| {
                        let _t = s.alloc([64, 64], DType::Bf16)?;
                        Ok(())
                    })
                })
                .unwrap();
            assert_eq!(o, GraphRunOutcome::Warmup);
        }
        assert_eq!(executed_on_gpu, 2);

        // Step 1: Inject a recoverable `cuGraphInstantiateWithParams` failure on block 0.
        graph.fail_next_capture_finish_for_test = Some((
            "cuGraphInstantiateWithParams failed: CUDA_ERROR_INVALID_VALUE (CUresult 1)".into(),
            true,
        ));
        ctx.begin_step();
        let o_b0 = graph
            .run(&mut ctx, key0, |c| {
                if c.is_capturing() {
                    capture_records += 1;
                } else {
                    executed_on_gpu += 1;
                }
                c.scope(|s| {
                    let _t = s.alloc([64, 64], DType::Bf16)?;
                    Ok(())
                })
            })
            .expect("recoverable instantiation failure must fall back to eager cleanly");
        assert_eq!(o_b0, GraphRunOutcome::Eager);
        assert_eq!(capture_records, 1);
        assert_eq!(
            executed_on_gpu, 3,
            "block 0 must execute eagerly exactly once after unlaunched capture failure"
        );
        assert!(!graph.is_enabled(), "StepGraph must disable itself after fallback");
        assert_eq!(graph.entry_count(), 0);
        assert!(!ctx.is_capturing());
        assert!(!ctx.scratch().is_frozen());
        assert_eq!(ctx.scratch().cursor(), 0);
        assert_eq!(graph.stats().capture_fallbacks, 1);
        assert_eq!(graph.stats().eager_runs, 1);
        assert_eq!(graph.stats().captures, 0);

        // Block 1 and subsequent steps run eagerly without re-attempting capture.
        let o_b1 = graph
            .run(&mut ctx, key1, |c| {
                assert!(!c.is_capturing());
                executed_on_gpu += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(o_b1, GraphRunOutcome::Eager);
        assert_eq!(executed_on_gpu, 4);
        assert_eq!(graph.stats().capture_fallbacks, 1);
        assert_eq!(graph.stats().eager_runs, 2);
    }

    #[test]
    fn step_graph_no_graph_segment_0_fallback_safe_and_segment_1_refuses_double_exec() {
        let mut ctx = StepCtx::new(64 * 1024);

        // Case A: Segment 0 fails instantiation when entering `no_graph` (BEFORE Segment 0
        // launched and BEFORE the eager thunk ran). Fallback must run the whole block eagerly
        // so the eager thunk executes EXACTLY ONCE.
        let mut graph_a = StepGraph::new(true);
        let key_a = GraphKey::new(0, 0, geometry_hash(&[2, 4096, 3072]));
        let eager_runs_a = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        ctx.begin_step();
        let ea = Arc::clone(&eager_runs_a);
        assert_eq!(
            graph_a
                .run(&mut ctx, key_a, |c| {
                    let ea_in = Arc::clone(&ea);
                    c.scope_mut(|s| {
                        let _pre = s.alloc([16, 16], DType::Bf16)?;
                        s.no_graph(move |_ec| {
                            ea_in.fetch_add(1, Ordering::AcqRel);
                            Ok(())
                        })?;
                        let _post = s.alloc([16, 16], DType::Bf16)?;
                        Ok(())
                    })
                })
                .unwrap(),
            GraphRunOutcome::Warmup
        );
        assert_eq!(eager_runs_a.load(Ordering::Acquire), 1);

        graph_a.fail_next_no_graph_seg_for_test = Some((
            "cuGraphInstantiateWithParams failed: CUDA_ERROR_INVALID_VALUE (CUresult 1)".into(),
            true,
        ));
        ctx.begin_step();
        let ea = Arc::clone(&eager_runs_a);
        let out_a = graph_a
            .run(&mut ctx, key_a, |c| {
                let ea_in = Arc::clone(&ea);
                c.scope_mut(|s| {
                    let _pre = s.alloc([16, 16], DType::Bf16)?;
                    s.no_graph(move |_ec| {
                        ea_in.fetch_add(1, Ordering::AcqRel);
                        Ok(())
                    })?;
                    let _post = s.alloc([16, 16], DType::Bf16)?;
                    Ok(())
                })
            })
            .expect("Segment 0 failure before no_graph thunk must fall back cleanly");
        assert_eq!(out_a, GraphRunOutcome::Eager);
        assert_eq!(
            eager_runs_a.load(Ordering::Acquire),
            2,
            "eager thunk must run exactly once on Step 1 fallback (never zero, never twice)"
        );
        assert!(!graph_a.is_enabled());
        assert_eq!(graph_a.stats().capture_fallbacks, 1);
        assert!(!ctx.is_capturing());
        assert!(!ctx.scratch().is_frozen());
        assert_eq!(ctx.no_graph_depth(), 0);
        assert_eq!(ctx.scratch().cursor(), 0);

        // Case B: Segment 0 + `no_graph` eager thunk ALREADY executed on GPU, then Segment 1
        // fails instantiation at `finish`. MUST NOT re-run `record` (would double-execute
        // Segment 0 and any NCCL collective)!
        let mut graph_b = StepGraph::new(true);
        let key_b = GraphKey::new(1, 0, geometry_hash(&[2, 4096, 3072]));
        let eager_runs_b = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        ctx.begin_step();
        let eb = Arc::clone(&eager_runs_b);
        assert_eq!(
            graph_b
                .run(&mut ctx, key_b, |c| {
                    let eb_in = Arc::clone(&eb);
                    c.scope_mut(|s| {
                        let _pre = s.alloc([16, 16], DType::Bf16)?;
                        s.no_graph(move |_ec| {
                            eb_in.fetch_add(1, Ordering::AcqRel);
                            Ok(())
                        })?;
                        let _post = s.alloc([16, 16], DType::Bf16)?;
                        Ok(())
                    })
                })
                .unwrap(),
            GraphRunOutcome::Warmup
        );
        assert_eq!(eager_runs_b.load(Ordering::Acquire), 1);

        graph_b.fail_next_capture_finish_for_test = Some((
            "cuGraphInstantiateWithParams failed on Segment 1".into(),
            true,
        ));
        ctx.begin_step();
        let eb = Arc::clone(&eager_runs_b);
        let err_b = graph_b
            .run(&mut ctx, key_b, |c| {
                let eb_in = Arc::clone(&eb);
                c.scope_mut(|s| {
                    let _pre = s.alloc([16, 16], DType::Bf16)?;
                    s.no_graph(move |_ec| {
                        eb_in.fetch_add(1, Ordering::AcqRel);
                        Ok(())
                    })?;
                    let _post = s.alloc([16, 16], DType::Bf16)?;
                    Ok(())
                })
            })
            .expect_err("Segment 1 failure after executed no_graph thunk must NOT double-execute");
        assert!(err_b.to_string().contains("Segment 1"), "{err_b}");
        assert_eq!(
            eager_runs_b.load(Ordering::Acquire),
            2,
            "eager thunk must not be re-executed after already running on Step 1"
        );
        assert_eq!(graph_b.stats().capture_fallbacks, 0);
        assert!(!ctx.is_capturing());
        assert!(!ctx.scratch().is_frozen());
        assert_eq!(ctx.no_graph_depth(), 0);
        assert_eq!(ctx.scratch().cursor(), 0);
    }

    #[test]
    fn step_graph_sticky_capture_error_never_swallowed_and_begin_capture_falls_back() {
        let mut ctx = StepCtx::new(64 * 1024);

        // 1. Sticky (non-recoverable) CUDA fault during capture finish MUST propagate loudly!
        let mut graph_sticky = StepGraph::new(true);
        let key_s = GraphKey::new(0, 0, geometry_hash(&[1, 128]));
        ctx.begin_step();
        graph_sticky.run(&mut ctx, key_s, |_| Ok(())).unwrap();

        graph_sticky.fail_next_capture_finish_for_test = Some((
            "cuGraphInstantiateWithParams failed: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)".into(),
            false,
        ));
        let mut calls = 0usize;
        ctx.begin_step();
        let err = graph_sticky
            .run(&mut ctx, key_s, |_| {
                calls += 1;
                Ok(())
            })
            .expect_err("sticky CUDA fault must not be swallowed by eager fallback");
        assert!(err.to_string().contains("CUDA_ERROR_ILLEGAL_ADDRESS"), "{err}");
        assert_eq!(calls, 1, "record must not be replayed after sticky GPU fault");
        assert_eq!(graph_sticky.stats().capture_fallbacks, 0);
        assert!(!ctx.is_capturing());
        assert!(!ctx.scratch().is_frozen());

        // 2. Recoverable `cuStreamBeginCapture_v2` failure disables graphs and runs eagerly once.
        let mut graph_begin = StepGraph::new(true);
        let key_b = GraphKey::new(1, 0, geometry_hash(&[1, 128]));
        ctx.begin_step();
        graph_begin.run(&mut ctx, key_b, |_| Ok(())).unwrap();

        graph_begin.fail_next_begin_capture_for_test = Some((
            "cuStreamBeginCapture_v2 failed: CUDA_ERROR_NOT_SUPPORTED (CUresult 801)".into(),
            true,
        ));
        let mut eager_calls = 0usize;
        ctx.begin_step();
        let out = graph_begin
            .run(&mut ctx, key_b, |c| {
                assert!(!c.is_capturing());
                assert!(!c.scratch().is_frozen());
                eager_calls += 1;
                Ok(())
            })
            .expect("recoverable begin_capture failure must fall back cleanly to eager");
        assert_eq!(out, GraphRunOutcome::Eager);
        assert_eq!(eager_calls, 1);
        assert!(!graph_begin.is_enabled());
        assert_eq!(graph_begin.stats().capture_fallbacks, 1);
        assert_eq!(graph_begin.stats().eager_runs, 1);
    }

    #[test]
    fn step_graph_invalidates_on_new_step_ctx_arena_or_base_ptr_change() {
        let engine = Engine::cpu(crate::kernels::SmArch::Sm89);
        let mut graph = StepGraph::new(true);
        let key = GraphKey::new(7, 0, geometry_hash(&[1, 4096, 3072]));

        let mut record_calls = 0usize;
        let first_arena_id;
        {
            let mut ctx1 = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024).unwrap();
            ctx1.scratch().set_base_device_ptr_for_test(0x7f00_0000_0000);
            first_arena_id = ctx1.scratch().arena_id();

            // Step 0: Warmup
            ctx1.begin_step();
            assert_eq!(
                graph
                    .run(&mut ctx1, key, |c| {
                        record_calls += 1;
                        c.scope(|s| {
                            let _tmp = s.alloc([32, 32], DType::Bf16)?;
                            Ok(())
                        })
                    })
                    .unwrap(),
                GraphRunOutcome::Warmup
            );
            // Step 1: Capture
            ctx1.begin_step();
            assert_eq!(
                graph
                    .run(&mut ctx1, key, |c| {
                        assert!(c.is_capturing());
                        record_calls += 1;
                        c.scope(|s| {
                            let _tmp = s.alloc([32, 32], DType::Bf16)?;
                            Ok(())
                        })
                    })
                    .unwrap(),
                GraphRunOutcome::Captured
            );
            // Step 2: Reusing the SAME StepCtx replays cleanly without re-running `record`!
            ctx1.begin_step();
            assert_eq!(
                graph
                    .run(&mut ctx1, key, |_| {
                        record_calls += 1;
                        Ok(())
                    })
                    .unwrap(),
                GraphRunOutcome::Replayed
            );
            assert_eq!(record_calls, 2);
            assert_eq!(graph.scratch_arena_id_of(7, 0), Some(first_arena_id));
            assert_eq!(graph.scratch_base_ptr_of(7, 0), Some(0x7f00_0000_0000));
            assert_eq!(graph.stats().invalidations, 0);

            // Simulate the SAME arena's backing CUDA VA moving: MUST invalidate & re-warm!
            ctx1.scratch().set_base_device_ptr_for_test(0x7f00_1000_0000);
            ctx1.begin_step();
            assert_eq!(
                graph
                    .run(&mut ctx1, key, |c| {
                        assert!(!c.is_capturing());
                        record_calls += 1;
                        Ok(())
                    })
                    .unwrap(),
                GraphRunOutcome::Warmup
            );
            assert_eq!(record_calls, 3);
            assert_eq!(graph.stats().invalidations, 1);
            assert_eq!(graph.scratch_base_ptr_of(7, 0), Some(0x7f00_1000_0000));

            // Re-capture on ctx1 before dropping ctx1!
            ctx1.begin_step();
            assert_eq!(
                graph
                    .run(&mut ctx1, key, |_| {
                        record_calls += 1;
                        Ok(())
                    })
                    .unwrap(),
                GraphRunOutcome::Captured
            );
            assert_eq!(graph.state_of(7, 0), Some(GraphState::Captured));
            // Drop ctx1 here (unmapping ScratchArena #1)!
        }

        // Warm Run 2 with a BRAND-NEW StepCtx #2 on the SAME Engine and SAME GraphKey
        // (even if the OS/driver happened to return the EXACT SAME base VA!):
        // MUST invalidate and re-warm instead of replaying stale ScratchArena #1 pointers!
        let mut ctx2 = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024).unwrap();
        ctx2.scratch().set_base_device_ptr_for_test(0x7f00_1000_0000);
        assert_ne!(ctx2.scratch().arena_id(), first_arena_id);

        ctx2.begin_step();
        assert_eq!(
            graph
                .run(&mut ctx2, key, |c| {
                    assert!(
                        !c.is_capturing(),
                        "new StepCtx must invalidate and re-warm, never replay"
                    );
                    record_calls += 1;
                    Ok(())
                })
                .unwrap(),
            GraphRunOutcome::Warmup
        );
        assert_eq!(record_calls, 5);
        assert_eq!(graph.stats().invalidations, 2);
        assert_eq!(graph.state_of(7, 0), Some(GraphState::WarmedUp));
        assert_eq!(graph.scratch_arena_id_of(7, 0), Some(ctx2.scratch().arena_id()));

        // Re-capture and replay cleanly on StepCtx #2!
        ctx2.begin_step();
        assert_eq!(
            graph
                .run(&mut ctx2, key, |_| {
                    record_calls += 1;
                    Ok(())
                })
                .unwrap(),
            GraphRunOutcome::Captured
        );
        ctx2.begin_step();
        assert_eq!(
            graph
                .run(&mut ctx2, key, |_| {
                    record_calls += 1;
                    Ok(())
                })
                .unwrap(),
            GraphRunOutcome::Replayed
        );
        assert_eq!(record_calls, 6);
    }

    #[test]
    fn bounded_lru_graph_slot_table_recycles_discarded_and_evicts_lru_owners() {
        use crate::v1::engine::GraphSlotTable;
        let mut table = GraphSlotTable::new(2);
        {
            let (o1, o2) = (StepGraph::with_slot_namespace(true, 10), StepGraph::with_slot_namespace(true, 11));
            let (l1, e1) = o1.resolve_structural_slot_for_test(&mut table, 0, 0, 0, 1).unwrap();
            let (l2, e2) = o2.resolve_structural_slot_for_test(&mut table, 0, 0, 0, 2).unwrap();
            assert_eq!((l1.slot_idx, l2.slot_idx, e1.len(), e2.len(), table.active_slots(), table.free_slots()), (0, 1, 0, 0, 2, 0));
        }
        // (a1) Discarded owners in 2-slot table reclaim dead slots cleanly (fixes Codex P0 exhaustion bug).
        let o3 = StepGraph::with_slot_namespace(true, 12);
        let (l3, evicted_dead) = o3.resolve_structural_slot_for_test(&mut table, 0, 0, 0, 3).unwrap();
        assert_eq!((evicted_dead, l3.slot_idx, table.dead_reclaimed(), table.active_slots(), table.free_slots()), (vec![0, 1], 0, 2, 1, 1));
        // (a2) 3 live owners in 2-slot table evict LRU owner and invalidate its lease.
        let (o4, o5) = (StepGraph::with_slot_namespace(true, 13), StepGraph::with_slot_namespace(true, 14));
        let (l4, _) = o4.resolve_structural_slot_for_test(&mut table, 0, 0, 0, 4).unwrap();
        table.touch(l4.slot_idx);
        let (l5, evicted_lru) = o5.resolve_structural_slot_for_test(&mut table, 0, 0, 0, 5).unwrap();
        assert_eq!((evicted_lru, l5.slot_idx, table.lru_evictions()), (vec![l3.slot_idx], l3.slot_idx, 1));
        assert!(!table.is_lease_live(l3) && table.is_lease_live(l4) && table.is_lease_live(l5));
        // (b) Stale evicted lease `l3` (same raw slot_idx as live `l5`!) MUST NOT destroy or
        //     release `l5`'s live slot (N8 generation guard).
        assert_eq!(l3.slot_idx, l5.slot_idx);
        assert!(table.release_leases(&[l3]).is_empty());
        assert!(table.is_lease_live(l5), "stale lease must never evict or invalidate new owner l5");
        assert_eq!((table.active_slots(), table.free_slots()), (2, 0));
        // (c) Generation-matched release, trim, and clear free physical slots cleanly.
        assert_eq!(table.release_leases(&[l4]), vec![l4.slot_idx]);
        assert_eq!((!table.is_lease_live(l4), table.trim_to(0), table.active_slots(), table.free_slots()), (true, vec![l5.slot_idx], 0, 2));
        table.clear();
        assert!(table.is_empty());

        // (d) `preferred_protected` spares caller's other live segments by evicting another owner's
        //     slot first, while still falling back to LRU when caller owns every slot.
        let mut ptable = GraphSlotTable::new(2);
        let (owner_a, owner_b) = (StepGraph::with_slot_namespace(true, 20), StepGraph::with_slot_namespace(true, 21));
        let (a0, _) = owner_a.resolve_structural_slot_for_test(&mut ptable, 0, 0, 0, 10).unwrap();
        let (b0, _) = owner_b.resolve_structural_slot_for_test(&mut ptable, 0, 0, 0, 20).unwrap();
        // Touch b0 so b0 is MORE recent than a0; protecting a0 still evicts b0 instead of a0!
        ptable.touch(b0.slot_idx);
        let (a1, ev_b) = owner_a
            .resolve_structural_slot_protected_for_test(&mut ptable, 1, 0, 0, 11, &[], &[a0.slot_idx])
            .unwrap();
        assert_eq!(ev_b, vec![b0.slot_idx]);
        assert!(ptable.is_lease_live(a0) && ptable.is_lease_live(a1) && !ptable.is_lease_live(b0));
        // When ALL slots belong to owner_a, preferred_protected degrades cleanly via LRU (no error).
        let (a2, ev_a0) = owner_a
            .resolve_structural_slot_protected_for_test(&mut ptable, 2, 0, 0, 12, &[], &[a0.slot_idx, a1.slot_idx])
            .unwrap();
        assert_eq!(ev_a0, vec![a0.slot_idx]);
        assert!(!ptable.is_lease_live(a0) && ptable.is_lease_live(a1) && ptable.is_lease_live(a2));
        // Hard-protected slots (in-flight capture segments) are never evicted.
        assert!(owner_a
            .resolve_structural_slot_protected_for_test(&mut ptable, 3, 0, 0, 13, &[a1.slot_idx, a2.slot_idx], &[])
            .is_err());
    }

    #[test]
    fn step_graph_bounded_lru_structural_key_recaptures_on_mutations_and_trims() {
        use crate::toolkit::graph_cache::{GraphCache, TensorSig};
        use crate::v1::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, QuantPolicy};
        let mut ctx = StepCtx::new(64 * 1024);
        let mut graph = StepGraph::with_capacity(true, 2);
        let mk = |shape: &[usize], dt: DType, comm: u64, ranks: Vec<u32>, lora: u64, qp: &QuantPolicy| {
            StructuralGraphKey::builder(0, 0).model_instance_id(7).comm(comm, ranks).lora_epoch(lora).quant_policy(qp)
                .push_io_sig(TensorSig::from_contiguous(shape, dt, 0).unwrap()).build()
        };
        let (qp_auto, qp_fp8) = (QuantPolicy::auto(), QuantPolicy::force_fp8());
        let (k0, k1, k2) = (mk(&[1, 64, 128], DType::Bf16, 1, vec![0, 1], 1, &qp_auto), mk(&[1, 128, 128], DType::Bf16, 1, vec![0, 1], 1, &qp_auto), mk(&[1, 256, 128], DType::Bf16, 1, vec![0, 1], 1, &qp_auto));
        for k in [&k0, &k1] {
            for exp in [GraphRunOutcome::Warmup, GraphRunOutcome::Captured] {
                ctx.begin_step();
                assert_eq!(graph.run_structural(&mut ctx, k.clone(), |_| Ok(())).unwrap(), exp);
            }
        }
        ctx.begin_step();
        assert_eq!(graph.run_structural(&mut ctx, k1.clone(), |_| panic!("must replay")).unwrap(), GraphRunOutcome::Replayed);
        ctx.begin_step();
        assert_eq!(graph.run_structural(&mut ctx, k2.clone(), |_| Ok(())).unwrap(), GraphRunOutcome::Warmup);
        assert_eq!((graph.entry_count(), graph.stats().lru_evictions, graph.state_of_structural(&k0), graph.state_of_structural(&k1)), (2, 1, None, Some(GraphState::Captured)));

        // Mutating shape, dtype, comm_gen, ordered_physical_ranks, lora_epoch, or quant_policy forces miss/recapture.
        let mut g = StepGraph::with_capacity(true, 16);
        for exp in [GraphRunOutcome::Warmup, GraphRunOutcome::Captured, GraphRunOutcome::Replayed] {
            ctx.begin_step();
            assert_eq!(g.run_structural(&mut ctx, k0.clone(), |_| Ok(())).unwrap(), exp);
        }
        for mutated in [
            mk(&[1, 96, 128], DType::Bf16, 1, vec![0, 1], 1, &qp_auto),
            mk(&[1, 64, 128], DType::Fp16, 1, vec![0, 1], 1, &qp_auto),
            mk(&[1, 64, 128], DType::Bf16, 2, vec![0, 1], 1, &qp_auto),
            mk(&[1, 64, 128], DType::Bf16, 1, vec![1, 0], 1, &qp_auto),
            mk(&[1, 64, 128], DType::Bf16, 1, vec![0, 1], 2, &qp_auto),
            mk(&[1, 64, 128], DType::Bf16, 1, vec![0, 1], 1, &qp_fp8),
        ] {
            ctx.begin_step();
            assert_eq!(g.run_structural(&mut ctx, mutated, |_| Ok(())).unwrap(), GraphRunOutcome::Warmup);
        }
        let d = LoraLayerDelta::new("q", 4, 4, 1, 1.0, vec![0.1; 4], vec![0.1; 4], None, LoraFormat::StandardLora).unwrap();
        ctx.set_loras(Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers("a", LoraFormat::StandardLora, 1.0, vec![d]))));
        ctx.begin_step();
        assert_eq!(g.run_structural(&mut ctx, k0.clone(), |_| Ok(())).unwrap(), GraphRunOutcome::Warmup);

        // Trim & clear release entries/slots cleanly.
        assert!(g.trim(ctx.engine(), 2) >= 4 && g.entry_count() == 2);
        g.clear_and_destroy(ctx.engine());
        assert_eq!(g.entry_count(), 0);
        let cache: GraphCache<usize> = GraphCache::new(3);
        let owner = cache.create_owner();
        for k in [k0, k1, k2] { owner.get_or_capture(k, |s| Ok((s, s)), |s, _| Ok(s)).unwrap(); }
        assert_eq!((cache.trim(1), cache.stats().active_slots, cache.stats().free_slots), (2, 1, 2));
    }

    #[test]
    fn attn_policy_structural_hash_and_ctx_sig_invalidate_graphs_on_any_policy_change() {
        use crate::v1::adapter::{AttentionBackend, AttentionPolicy, InferenceProfile};
        let base = AttentionPolicy::auto();
        for (i, v) in [
            base.clone().with_profile(InferenceProfile::Fast),
            base.clone().with_backend(AttentionBackend::Int8Mma),
            base.clone().with_dense_step_backend(AttentionBackend::Cudnn),
            base.clone().with_exact_backend(AttentionBackend::FlashAttention),
            base.clone().with_dense_windows(2, 0),
            base.clone().with_dense_windows(0, 4),
            base.clone().with_dense_layers(vec![0, 1]),
            base.clone().with_outlier_layers(vec![1]),
            base.clone().with_protected_prefix(128),
            base.clone().with_tau(1.75),
            base.clone().with_min_seq_len(2048),
        ].iter().enumerate() {
            assert_ne!(base.structural_hash(), v.structural_hash(), "variant {i}");
        }
        let mut ctx = StepCtx::new(64 * 1024).with_attn_policy(base.clone());
        let mut graph = StepGraph::new(true);
        let key = GraphKey::new(0, 0, geometry_hash(&[1, 128, 64]));
        for exp in [GraphRunOutcome::Warmup, GraphRunOutcome::Captured, GraphRunOutcome::Replayed] {
            ctx.begin_step();
            assert_eq!(graph.run(&mut ctx, key, |_| Ok(())).unwrap(), exp);
        }
        assert_eq!(graph.attn_policy_hash_of(0, 0), Some(base.structural_hash()));
        let mutated = base.with_outlier_layers(vec![0, 3]);
        ctx.replace_attn_policy(mutated.clone());
        ctx.begin_step();
        let mut rewarmed = false;
        assert_eq!(graph.run(&mut ctx, key, |c| { assert!(!c.is_capturing()); rewarmed = true; Ok(()) }).unwrap(), GraphRunOutcome::Warmup);
        assert!(rewarmed && graph.stats().invalidations == 1 && graph.attn_policy_hash_of(0, 0) == Some(mutated.structural_hash()));

        let (t1, t2, t_f32) = (ctx.alloc_persistent([4, 8], DType::Bf16).unwrap(), ctx.alloc_persistent([4, 8], DType::Bf16).unwrap(), ctx.alloc_persistent([4, 8], DType::F32).unwrap());
        let t_t = t1.transpose(0, 1).unwrap();
        assert_eq!(io_tensors_sig("denoise", &[&t1]), io_tensors_sig("denoise", &[&t1.clone()]));
        for other in [io_tensors_sig("sparse", &[&t1]), io_tensors_sig("denoise", &[&t2]), io_tensors_sig("denoise", &[&t_f32]), io_tensors_sig("denoise", &[&t_t])] {
            assert_ne!(io_tensors_sig("denoise", &[&t1]), other);
        }
    }

    #[test]
    fn regime_step_graph_cache_preserves_slots_evicts_lru_and_invalidates_structurally() {
        use crate::v1::adapter::{AttentionBackend, AttentionPolicy};
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        enum Regime { Dense, Sparse, Uncond }

        let mut ctx = StepCtx::new(64 * 1024);
        let (x1, x2) = (ctx.alloc_persistent([1, 8, 16], DType::Bf16).unwrap(), ctx.alloc_persistent([1, 8, 16], DType::Bf16).unwrap());
        let mut cache: RegimeStepGraphCache<Regime> = RegimeStepGraphCache::with_capacity(true, 2);
        assert_eq!((cache.max_regimes(), cache.len(), cache.is_empty()), (2, 0, true));

        let (mut dense_runs, mut sparse_runs) = (0usize, 0usize);
        for exp in [GraphRunOutcome::Warmup, GraphRunOutcome::Captured, GraphRunOutcome::Replayed] {
            ctx.begin_step();
            assert_eq!(cache.run_regime(&mut ctx, Regime::Dense, &[&x1], |c| { dense_runs += 1; c.scope(|s| s.alloc([8, 16], DType::Bf16).map(|_| ())) }).unwrap(), exp);
            ctx.begin_step();
            assert_eq!(cache.run_regime(&mut ctx, Regime::Sparse, &[&x1], |c| { sparse_runs += 1; c.scope(|s| s.alloc([8, 16], DType::Bf16).map(|_| ())) }).unwrap(), exp);
        }
        assert_eq!((dense_runs, sparse_runs, cache.len(), cache.regime_state(&Regime::Dense), cache.regime_state(&Regime::Sparse)), (2, 2, 2, Some(GraphState::Captured), Some(GraphState::Captured)));
        assert_ne!(cache.regime_slot_namespace(&Regime::Dense), cache.regime_slot_namespace(&Regime::Sparse));
        let st = cache.stats();
        assert_eq!((st.warmups, st.captures, st.replays, st.invalidations), (2, 2, 2, 0));

        // Touch Dense so Sparse becomes LRU, then insert Uncond -> Sparse evicted, Dense stays Captured!
        ctx.begin_step();
        assert_eq!(cache.run_regime(&mut ctx, Regime::Dense, &[&x1], |_| panic!("must replay")).unwrap(), GraphRunOutcome::Replayed);
        ctx.begin_step();
        assert_eq!(cache.run_regime(&mut ctx, Regime::Uncond, &[&x1], |_| Ok(())).unwrap(), GraphRunOutcome::Warmup);
        assert_eq!((cache.len(), cache.contains(&Regime::Dense), cache.contains(&Regime::Sparse), cache.contains(&Regime::Uncond), cache.regime_evictions(), cache.stats().lru_evictions), (2, true, false, true, 1, 1));
        assert_eq!(cache.regime_state(&Regime::Dense), Some(GraphState::Captured));

        // io_tensors_sig change (x1 -> x2) & CtxStructuralSig (AttentionPolicy) change both re-warm!
        let (mut rewarmed_io, mut rewarmed_sig) = (false, false);
        ctx.begin_step();
        assert_eq!(cache.run_regime(&mut ctx, Regime::Dense, &[&x2], |c| { assert!(!c.is_capturing()); rewarmed_io = true; Ok(()) }).unwrap(), GraphRunOutcome::Warmup);
        ctx.begin_step();
        assert_eq!(cache.run_regime(&mut ctx, Regime::Dense, &[&x2], |_| Ok(())).unwrap(), GraphRunOutcome::Captured);
        ctx.replace_attn_policy(AttentionPolicy::auto().with_backend(AttentionBackend::Cudnn));
        ctx.begin_step();
        assert_eq!(cache.run_regime(&mut ctx, Regime::Dense, &[&x2], |c| { assert!(!c.is_capturing()); rewarmed_sig = true; Ok(()) }).unwrap(), GraphRunOutcome::Warmup);
        assert!(rewarmed_io && rewarmed_sig);

        assert_eq!(cache.evict_except(ctx.engine(), &Regime::Dense), 1);
        assert_eq!((cache.len(), cache.contains(&Regime::Dense)), (1, true));
        cache.destroy_all(ctx.engine());
        assert!(cache.is_empty() && cache.stats().captures >= 3 && cache.stats().replays >= 3);
        ctx.begin_step();
        assert_eq!(cache.run_regime(&mut ctx, Regime::Dense, &[&x1], |_| Ok(())).unwrap(), GraphRunOutcome::Warmup);
        assert_eq!(cache.regime_slot_namespace(&Regime::Dense), Some(0));
        cache.clear();
        assert!(cache.is_empty());
    }

    #[test]
    fn regime_step_graph_cache_bypasses_dry_run_and_step_verifier_without_evicting_warm_slots() {
        use crate::kernels::SmArch;
        use crate::toolkit::plan::{DevicePrepPlan, MapWorkspaceResolver, StepVerifier};
        use crate::v1::nn;

        let dry_eng = Engine::dry_run(SmArch::Sm89, 1, 0);
        let mut dry_ctx = StepCtx::with_engine(Arc::clone(&dry_eng), 64 * 1024).unwrap();
        let dry_x = dry_ctx.alloc_persistent([1, 8, 16], DType::Bf16).unwrap();
        let mut dry_cache: RegimeStepGraphCache<&str> = RegimeStepGraphCache::new(true);
        assert_eq!(dry_cache.max_regimes(), DEFAULT_REGIME_CACHE_CAPACITY);
        assert_eq!(dry_cache.run_regime(&mut dry_ctx, "dense", &[&dry_x], |c| nn::silu(c, &dry_x).map(|_| ())).unwrap(), GraphRunOutcome::Eager);
        assert!(dry_cache.is_empty() && dry_cache.stats().eager_runs == 1);
        let tape = dry_eng.finish_dry_run_tape().unwrap();
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);

        let mut ctx = StepCtx::new(64 * 1024);
        let x = ctx.alloc_persistent([1, 8, 16], DType::Bf16).unwrap();
        let mut cache: RegimeStepGraphCache<&str> = RegimeStepGraphCache::new(true);
        for exp in [GraphRunOutcome::Warmup, GraphRunOutcome::Captured] {
            ctx.begin_step();
            assert_eq!(cache.run_regime(&mut ctx, "dense", &[&x], |c| c.scope(|s| nn::silu(s, &x).map(|_| ()))).unwrap(), exp);
        }
        ctx.attach_step_verifier(StepVerifier::strict(&tape, &plan));
        ctx.begin_step();
        assert_eq!(cache.run_regime(&mut ctx, "dense", &[&x], |c| c.scope(|s| nn::silu(s, &x).map(|_| ()))).unwrap(), GraphRunOutcome::Eager);
        assert!(ctx.finish_step_verification().is_ok());
        ctx.begin_step();
        assert_eq!(cache.run_regime(&mut ctx, "dense", &[&x], |_| panic!("must replay")).unwrap(), GraphRunOutcome::Replayed);
        let st = cache.stats();
        assert_eq!((st.warmups, st.captures, st.replays, st.eager_runs), (1, 1, 1, 1));
    }
}
