//! Minimal lock-free step-boundary yield & cancel gate (`cr-497`).
//!
//! Replaces the legacy cross-process parking and multi-rank gang barrier state machine with a
//! lock-free `AtomicBool` fast path:
//! - `Command::Yield` sets `clean_yield_requested` via [`StepYieldGate::request_clean_yield`]
//!   (1 atomic store; rank 0 broadcasts the 1-byte decision to followers over NCCL so every rank
//!   exits cleanly with `terminal == "paused"` + a tiny host-RAM checkpoint).
//! - Single-rank compatibility helpers (`enter_loop`, `request_yield`,
//!   `maybe_yield_at_step_boundary*`) remain tiny (~100 LOC) for model crates not yet migrated to
//!   `Request::sample_resumable`.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::{Error, Result};

/// Outcome of waiting for a single-rank pipeline to suspend at a step boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum YieldWaitOutcome {
    Yielded { step_idx: usize, freed_vram_bytes: u64 },
    NotYieldable { reason: String, eta_ms: u64 },
    Completed,
    Cancelled,
}

/// Snapshot of [`StepYieldGate`] telemetry & coordination state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepYieldStats {
    pub yield_count: u64,
    pub pending_requests: usize,
    pub is_yielded: bool,
    pub is_cancelled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkerPhase {
    Running,
    Suspending,
    Yielded { step_idx: usize, freed_vram_bytes: u64 },
    Resuming,
    Finished,
}

struct YieldState {
    phase: WorkerPhase,
    pending_requests: usize,
    yield_count: u64,
    active_loops: usize,
    not_yieldable: Option<(String, u64)>,
}

/// Lock-free cooperative step-boundary yield & cancel gate (`cr-497`).
pub struct StepYieldGate {
    cancelled: AtomicBool,
    yield_requested: AtomicBool,
    clean_yield_requested: AtomicBool,
    state: Mutex<YieldState>,
    cv: Condvar,
}

impl std::fmt::Debug for StepYieldGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.stats();
        f.debug_struct("StepYieldGate")
            .field("yield_requested", &self.is_yield_requested())
            .field("yield_count", &s.yield_count)
            .field("pending_requests", &s.pending_requests)
            .field("is_yielded", &s.is_yielded)
            .field("is_cancelled", &s.is_cancelled)
            .finish()
    }
}

impl Default for StepYieldGate {
    fn default() -> Self {
        Self::new()
    }
}

impl StepYieldGate {
    /// Construct a fresh [`StepYieldGate`] in the unrequested `Running` state.
    pub fn new() -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            yield_requested: AtomicBool::new(false),
            clean_yield_requested: AtomicBool::new(false),
            state: Mutex::new(YieldState {
                phase: WorkerPhase::Running,
                pending_requests: 0,
                yield_count: 0,
                active_loops: 0,
                not_yieldable: None,
            }),
            cv: Condvar::new(),
        }
    }

    /// Construct an `Arc<StepYieldGate>` ready to share between the runtime and a pipeline.
    pub fn new_arc() -> Arc<Self> {
        Arc::new(Self::new())
    }

    /// Lock-free cooperative request to pause the active invocation at its next natural step
    /// boundary and exit cleanly with `Outcome.terminal == "paused"` (`cr-497`).
    #[inline]
    pub fn request_clean_yield(&self) {
        if !self.cancelled.load(Ordering::Acquire) {
            self.clean_yield_requested.store(true, Ordering::Release);
        }
    }

    /// Lock-free check (`1` atomic load) whether a clean step-boundary pause has been requested
    /// (`cr-497`).
    #[inline]
    pub fn is_clean_yield_requested(&self) -> bool {
        self.clean_yield_requested.load(Ordering::Acquire)
    }

    /// Lock-free check (`1` atomic load) whether a single-rank yield lease is pending.
    #[inline]
    pub fn is_yield_requested(&self) -> bool {
        self.yield_requested.load(Ordering::Acquire)
    }

    /// Lock-free check (`1` atomic load) whether cancellation was signalled.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Declare that this pipeline is in a non-yieldable phase (e.g. `PeakDecode` or final step).
    pub fn mark_not_yieldable(&self, reason: impl Into<String>, eta_ms: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.not_yieldable = Some((reason.into(), eta_ms));
        self.cv.notify_all();
    }

    /// Clear any active non-yieldable phase declaration.
    pub fn clear_not_yieldable(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.not_yieldable = None;
    }

    /// Return the active non-yieldable declaration, if any.
    pub fn not_yieldable(&self) -> Option<(String, u64)> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).not_yieldable.clone()
    }

    /// Snapshot current coordination & telemetry counters.
    pub fn stats(&self) -> StepYieldStats {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        StepYieldStats {
            yield_count: state.yield_count,
            pending_requests: state.pending_requests,
            is_yielded: matches!(state.phase, WorkerPhase::Yielded { .. }),
            is_cancelled: self.cancelled.load(Ordering::Acquire),
        }
    }

    /// Reset a finished or cancelled gate back to `Running` for reuse.
    pub fn reset(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.cancelled.store(false, Ordering::Release);
        self.clean_yield_requested.store(false, Ordering::Release);
        state.not_yieldable = None;
        if state.phase == WorkerPhase::Finished && state.active_loops == 0 {
            state.phase = WorkerPhase::Running;
        }
        self.yield_requested.store(state.pending_requests > 0, Ordering::Release);
        self.cv.notify_all();
    }

    /// Signal cancellation, waking any waiting thread immediately.
    pub fn cancel(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.cancelled.store(true, Ordering::Release);
        self.clean_yield_requested.store(false, Ordering::Release);
        self.yield_requested.store(false, Ordering::Release);
        state.phase = WorkerPhase::Finished;
        self.cv.notify_all();
    }

    /// Register entry into a yieldable denoising loop.
    pub fn enter_loop(self: &Arc<Self>) -> StepYieldLoopGuard {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active_loops = state.active_loops.saturating_add(1);
        if state.phase == WorkerPhase::Finished && !self.cancelled.load(Ordering::Acquire) {
            state.phase = WorkerPhase::Running;
        }
        StepYieldLoopGuard { gate: Arc::clone(self) }
    }

    /// Request a single-rank step-boundary yield window (used by single-rank model unit tests).
    pub fn request_yield(self: &Arc<Self>) -> YieldHandle {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.cancelled.load(Ordering::Acquire) {
            return YieldHandle { gate: Arc::clone(self), released: AtomicBool::new(true) };
        }
        state.pending_requests = state.pending_requests.saturating_add(1);
        self.yield_requested.store(true, Ordering::Release);
        YieldHandle { gate: Arc::clone(self), released: AtomicBool::new(false) }
    }

    /// Lock-free fast-path step-boundary yield check (0 ns when unrequested).
    #[inline]
    pub fn maybe_yield_at_step_boundary(
        &self,
        step_idx: usize,
        cancel: Option<&AtomicBool>,
        on_suspend: impl FnOnce() -> Result<u64>,
        on_resume: impl FnOnce() -> Result<()>,
    ) -> Result<bool> {
        if !self.yield_requested.load(Ordering::Acquire) {
            return Ok(false);
        }
        self.maybe_yield_at_step_boundary_slow(step_idx, cancel, &mut (), |_| on_suspend(), |_| on_resume())
    }

    /// Context-threading variant of [`Self::maybe_yield_at_step_boundary`].
    #[inline]
    pub fn maybe_yield_at_step_boundary_with<C>(
        &self,
        step_idx: usize,
        cancel: Option<&AtomicBool>,
        ctx: &mut C,
        on_suspend: impl FnOnce(&mut C) -> Result<u64>,
        on_resume: impl FnOnce(&mut C) -> Result<()>,
    ) -> Result<bool> {
        if !self.yield_requested.load(Ordering::Acquire) {
            return Ok(false);
        }
        self.maybe_yield_at_step_boundary_slow(step_idx, cancel, ctx, on_suspend, on_resume)
    }

    #[cold]
    #[inline(never)]
    fn maybe_yield_at_step_boundary_slow<C>(
        &self,
        step_idx: usize,
        cancel: Option<&AtomicBool>,
        ctx: &mut C,
        on_suspend: impl FnOnce(&mut C) -> Result<u64>,
        on_resume: impl FnOnce(&mut C) -> Result<()>,
    ) -> Result<bool> {
        if self.cancelled.load(Ordering::Acquire) || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            self.cancel();
            return Err(Error::Cancelled);
        }
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if self.cancelled.load(Ordering::Acquire) {
                return Err(Error::Cancelled);
            }
            if state.pending_requests == 0 {
                self.yield_requested.store(false, Ordering::Release);
                return Ok(false);
            }
            state.phase = WorkerPhase::Suspending;
        }
        let mut suspend_guard = PhaseResetOnUnwind { gate: self, armed: true };
        let freed_vram_bytes = on_suspend(ctx)?;
        suspend_guard.armed = false;

        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if self.cancelled.load(Ordering::Acquire) || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                self.cancelled.store(true, Ordering::Release);
                state.phase = WorkerPhase::Finished;
                self.yield_requested.store(false, Ordering::Release);
                self.cv.notify_all();
                return Err(Error::Cancelled);
            }
            state.phase = WorkerPhase::Yielded { step_idx, freed_vram_bytes };
            state.yield_count = state.yield_count.saturating_add(1);
            self.cv.notify_all();
            while state.pending_requests > 0
                && !self.cancelled.load(Ordering::Acquire)
                && !cancel.is_some_and(|c| c.load(Ordering::Acquire))
            {
                let (next, _) = self
                    .cv
                    .wait_timeout(state, Duration::from_millis(50))
                    .unwrap_or_else(|e| e.into_inner());
                state = next;
            }
            if self.cancelled.load(Ordering::Acquire) || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                self.cancelled.store(true, Ordering::Release);
                state.phase = WorkerPhase::Finished;
                self.yield_requested.store(false, Ordering::Release);
                self.cv.notify_all();
                return Err(Error::Cancelled);
            }
            state.phase = WorkerPhase::Resuming;
        }

        let mut resume_guard = PhaseResetOnUnwind { gate: self, armed: true };
        on_resume(ctx)?;
        resume_guard.armed = false;

        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if self.cancelled.load(Ordering::Acquire) || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                self.cancelled.store(true, Ordering::Release);
                state.phase = WorkerPhase::Finished;
                self.yield_requested.store(false, Ordering::Release);
                self.cv.notify_all();
                return Err(Error::Cancelled);
            }
            state.phase = WorkerPhase::Running;
            self.cv.notify_all();
        }
        Ok(true)
    }

    fn release_one_request(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.pending_requests = state.pending_requests.saturating_sub(1);
        if state.pending_requests == 0 {
            self.yield_requested.store(false, Ordering::Release);
        }
        self.cv.notify_all();
    }
}

struct PhaseResetOnUnwind<'a> {
    gate: &'a StepYieldGate,
    armed: bool,
}
impl Drop for PhaseResetOnUnwind<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
            state.phase = WorkerPhase::Finished;
            self.gate.cv.notify_all();
        }
    }
}

/// RAII loop-scope guard returned by [`StepYieldGate::enter_loop`].
pub struct StepYieldLoopGuard {
    gate: Arc<StepYieldGate>,
}
impl Drop for StepYieldLoopGuard {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active_loops = state.active_loops.saturating_sub(1);
        if state.active_loops == 0 {
            state.phase = WorkerPhase::Finished;
            self.gate.cv.notify_all();
        }
    }
}

/// RAII single-rank yield lease returned by [`StepYieldGate::request_yield`].
pub struct YieldHandle {
    gate: Arc<StepYieldGate>,
    released: AtomicBool,
}
impl YieldHandle {
    pub fn wait_until_yielded(&self) -> YieldWaitOutcome {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if self.gate.cancelled.load(Ordering::Acquire) || self.released.load(Ordering::Acquire) {
                return YieldWaitOutcome::Cancelled;
            }
            if let Some((ref reason, eta_ms)) = state.not_yieldable {
                return YieldWaitOutcome::NotYieldable { reason: reason.clone(), eta_ms };
            }
            match state.phase {
                WorkerPhase::Yielded { step_idx, freed_vram_bytes } => {
                    return YieldWaitOutcome::Yielded { step_idx, freed_vram_bytes };
                }
                WorkerPhase::Finished => return YieldWaitOutcome::Completed,
                WorkerPhase::Running | WorkerPhase::Suspending | WorkerPhase::Resuming => {
                    state = self.gate.cv.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
    }

    pub fn release_now(&self) {
        if !self.released.swap(true, Ordering::AcqRel) {
            self.gate.release_one_request();
        }
    }

    pub fn release_yield(self) {
        self.release_now();
    }
}
impl Drop for YieldHandle {
    fn drop(&mut self) {
        self.release_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_yield_flag_is_independent_of_legacy_parking_and_resets_cleanly() {
        let gate = StepYieldGate::new_arc();
        assert!(!gate.is_clean_yield_requested());
        assert!(!gate.is_yield_requested());
        assert!(!gate.is_cancelled());

        gate.request_clean_yield();
        assert!(gate.is_clean_yield_requested());
        assert!(!gate.is_yield_requested(), "clean yield must not trigger legacy parking path");
        assert!(!gate.maybe_yield_at_step_boundary(0, None, || Ok(1), || Ok(())).unwrap());

        gate.mark_not_yieldable("peak_decode", 500);
        assert_eq!(gate.not_yieldable(), Some(("peak_decode".into(), 500)));
        gate.clear_not_yieldable();
        assert_eq!(gate.not_yieldable(), None);

        gate.reset();
        assert!(!gate.is_clean_yield_requested());

        gate.request_clean_yield();
        assert!(gate.is_clean_yield_requested());
        gate.cancel();
        assert!(gate.is_cancelled());
        assert!(!gate.is_clean_yield_requested());
        assert!(!gate.is_yield_requested());
        gate.reset();
        assert!(!gate.is_cancelled());
    }
}
