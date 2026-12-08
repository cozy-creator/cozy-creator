//! Execution context, deterministic 256B-aligned bump scratch arena, lexical `Scope`, and
//! O(chunk) VRAM streaming combinator (`strassen::ctx`).
//!
//! Eliminates manual `XxxScratch` structs and raw byte-offset math while guaranteeing
//! bit-identical bump offsets across `begin_step()` replays (100% CUDA Graph safe).

#![forbid(unsafe_code)]

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::v1::adapter::{AttentionPolicy, LoraSet, QuantPolicy};
use crate::v1::tensor::{DType, IntoShape, PersistentHandle, Tensor};
use crate::{Error, Result};

/// Alignment of every bump allocation inside [`ScratchArena`] (matches CUDA TMA / vectorized
/// load alignment and `varena` part alignment).
pub const SCRATCH_ALIGN: usize = 256;

/// Default VRAM budget assumption (6 GiB consumer GPU floor) when none is explicitly configured.
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// Default initial scratch slab capacity (64 MiB logical reservation).
pub const DEFAULT_SCRATCH_CAPACITY_BYTES: usize = 64 * 1024 * 1024;

static NEXT_ARENA_ID: AtomicU64 = AtomicU64::new(1);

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
    alloc_count: u64,
    scope_entries: u64,
    frames: Vec<ScopeFrame>,
}

/// Shared live-epoch tracker referenced by scratch-backed [`Tensor`] handles to detect
/// escaped scratch tensors after their owning [`Scope`] or step rewinds.
#[derive(Debug)]
pub(crate) struct ScratchEpochTracker {
    arena_id: u64,
    state: Mutex<ScratchState>,
}

impl ScratchEpochTracker {
    pub(crate) fn is_epoch_live(&self, epoch: u64) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.frames.iter().any(|f| f.epoch == epoch)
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
                state: Mutex::new(state),
            }),
        }
    }

    /// Unique identifier of this arena instance.
    #[inline]
    pub fn arena_id(&self) -> u64 {
        self.inner.arena_id
    }

    /// Reset the bump cursor to `0` for the next denoising step, invalidating all scratch
    /// epochs from the previous step while preserving capacity and high-water statistics.
    pub fn begin_step(&self) -> u64 {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.step_index += 1;
        st.cursor = 0;
        let root_epoch = st.next_epoch;
        st.next_epoch += 1;
        st.frames.clear();
        st.frames.push(ScopeFrame {
            epoch: root_epoch,
            mark_bytes: 0,
        });
        st.step_index
    }

    /// Bump-allocate `byte_len` bytes aligned to [`SCRATCH_ALIGN`].
    ///
    /// During warmup (unfrozen), the arena grows once if capacity is exceeded; while frozen
    /// (CUDA graph capture), overflow fails loudly so base addresses never move mid-capture.
    pub fn alloc_bytes(&self, byte_len: usize) -> Result<ScratchAllocation> {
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
        if end > st.capacity_bytes {
            if st.frozen {
                return Err(Error::Schedule(format!(
                    "scratch arena {} overflow while frozen/capturing: requested end {end} B > capacity {} B",
                    self.inner.arena_id, st.capacity_bytes
                )));
            }
            let grown = end
                .checked_next_power_of_two()
                .and_then(checked_align_up_256)
                .unwrap_or(end);
            st.capacity_bytes = grown;
        }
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
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = st.frames.iter().rposition(|f| f.epoch == self.epoch) {
            let mark = st.frames[pos].mark_bytes;
            st.frames.truncate(pos);
            st.cursor = mark;
        }
    }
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
}

/// Unified per-step execution context carrying scratch arena, policies, LoRAs, cancellation,
/// CUDA graph capture guards, and telemetry.
#[derive(Debug)]
pub struct StepCtx {
    scratch: ScratchArena,
    quant_policy: QuantPolicy,
    attn_policy: AttentionPolicy,
    loras: Arc<LoraSet>,
    cancel: Arc<AtomicBool>,
    capturing: Arc<AtomicBool>,
    vram_budget_bytes: u64,
    next_persistent_id: AtomicU64,
    telemetry: Mutex<StepTelemetry>,
}

impl Default for StepCtx {
    fn default() -> Self {
        Self::new(DEFAULT_SCRATCH_CAPACITY_BYTES)
    }
}

impl StepCtx {
    /// Construct a new `StepCtx` with `scratch_capacity_bytes` initial bump reservation.
    pub fn new(scratch_capacity_bytes: usize) -> Self {
        let scratch = ScratchArena::new(scratch_capacity_bytes);
        let cap = scratch.capacity_bytes();
        Self {
            scratch,
            quant_policy: QuantPolicy::auto(),
            attn_policy: AttentionPolicy::auto(),
            loras: LoraSet::empty_arc(),
            cancel: Arc::new(AtomicBool::new(false)),
            capturing: Arc::new(AtomicBool::new(false)),
            vram_budget_bytes: DEFAULT_VRAM_BUDGET_BYTES,
            next_persistent_id: AtomicU64::new(1),
            telemetry: Mutex::new(StepTelemetry {
                scratch_capacity_bytes: cap,
                ..StepTelemetry::default()
            }),
        }
    }

    pub fn with_quant_policy(mut self, policy: QuantPolicy) -> Self {
        self.quant_policy = policy;
        self
    }

    pub fn with_attn_policy(mut self, policy: AttentionPolicy) -> Self {
        self.attn_policy = policy;
        self
    }

    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.loras = loras;
        self
    }

    pub fn with_cancel(mut self, cancel: Arc<AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }

    pub fn with_vram_budget_bytes(mut self, vram_budget_bytes: u64) -> Self {
        self.vram_budget_bytes = vram_budget_bytes;
        self
    }

    /// Reset scratch bump cursor to `0` for a fresh denoising step.
    pub fn begin_step(&self) -> u64 {
        let step = self.scratch.begin_step();
        let mut t = self.telemetry.lock().unwrap_or_else(|e| e.into_inner());
        t.step_index = step;
        step
    }

    /// Allocate a 256B-aligned temporary tensor from the deterministic bump scratch arena.
    pub fn alloc(&self, shape: impl IntoShape, dtype: DType) -> Result<Tensor> {
        let shape = shape.into_shape()?;
        let byte_len = shape.byte_len(dtype)?;
        let alloc = self.scratch.alloc_bytes(byte_len)?;
        Tensor::from_scratch(
            alloc.arena_id,
            alloc.byte_offset,
            alloc.byte_len,
            alloc.epoch,
            shape,
            dtype,
            self.scratch.tracker(),
        )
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
        let id = self.next_persistent_id.fetch_add(1, Ordering::Relaxed);
        let handle = Arc::new(PersistentHandle::new(id, byte_len, None));
        Tensor::from_persistent(handle, shape, dtype)
    }

    /// Execute `f` inside a lexical scratch [`Scope`]. Every temporary `alloc()` made inside `f`
    /// rewinds cleanly on exit (even if `f` returns an error), and its epoch is invalidated.
    pub fn scope<R>(&self, f: impl FnOnce(&StepCtx) -> Result<R>) -> Result<R> {
        let _guard = self.scratch.enter_scope();
        f(self)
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
            pre_cursor: usize,
            armed: bool,
        }
        impl Drop for ScopedOutRollback<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.arena.rewind_cursor(self.pre_cursor);
                }
            }
        }

        let mut rollback = ScopedOutRollback {
            arena: &self.scratch,
            pre_cursor: self.scratch.cursor(),
            armed: true,
        };
        let mut out = self.alloc(out_shape, dtype)?;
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

    /// Upload a host BF16 buffer into a tensor; rejected loudly while CUDA graph capture is active.
    pub fn from_host_bf16(&self, data: &[u8], shape: impl IntoShape) -> Result<Tensor> {
        self.reject_if_capturing("from_host_bf16")?;
        self.record_host_transfer();
        Tensor::from_host_bf16(data, shape)
    }

    /// Upload a host F32 buffer into a tensor; rejected loudly while CUDA graph capture is active.
    pub fn from_host_f32(&self, data: &[f32], shape: impl IntoShape) -> Result<Tensor> {
        self.reject_if_capturing("from_host_f32")?;
        self.record_host_transfer();
        Tensor::from_host_f32(data, shape)
    }

    /// Download a host-backed tensor's contiguous bytes; rejected loudly while CUDA graph capture
    /// is active or if a scratch tensor has escaped its scope.
    pub fn to_host_bytes(&self, tensor: &Tensor) -> Result<Vec<u8>> {
        self.reject_if_capturing("to_host_bytes")?;
        tensor.validate_live()?;
        self.record_host_transfer();
        Ok(tensor.host_bytes()?.to_vec())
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

    /// Snapshot current execution & scratch telemetry.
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
}
