//! Zero-overhead cooperative step-boundary yield gate for Tier 2 VMM slab suspend/resume
//! (`xs-262`).
//!
//! Between denoising step `i` and step `i + 1`, a long-running Strassen diffusion pipeline holds
//! only its compact persistent latents (`~50–200 MiB`) while tens of GiB of DiT weights live in
//! `varena` VMM slabs backed by the per-machine pinned host-RAM weight pool.
//!
//! [`StepYieldGate`] coordinates preemption by an interactive request (e.g. `Expand prompt` /
//! `qwen4/ask`) with:
//! - **0 ns steady-state fast path:** a single lock-free `AtomicBool::load(Ordering::Acquire)`
//!   when no yield is requested (zero mutexes, zero allocations, zero syscalls).
//! - **Automatic request coalescing:** multiple concurrent interactive requesters share ONE
//!   suspend/resume window via a reference-counted [`YieldHandle`] (with automatic RAII release on
//!   `Drop` so panics or early returns can never strand a paused worker).
//! - **Liveness & cancellation safety:** [`StepYieldLoopGuard`] wakes any waiting requester with
//!   [`YieldWaitOutcome::Completed`] when the denoising loop finishes or aborts before another step
//!   boundary; cancelling via [`StepYieldGate::cancel`] wakes a paused worker immediately and skips
//!   `on_resume` (avoiding wasted PCIe weight reloads for cancelled runs).

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::{Error, Result};

/// Outcome of waiting for a running Strassen pipeline to suspend at a step boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YieldWaitOutcome {
    /// Worker completed `on_suspend` after `step_idx` and is now paused with `freed_vram_bytes`
    /// reclaimed until every live [`YieldHandle`] is released or dropped.
    Yielded {
        step_idx: usize,
        freed_vram_bytes: u64,
    },
    /// Worker finished or exited its denoising loop before reaching another yieldable step
    /// boundary (e.g. it was already on its final step), so the GPU is releasing naturally.
    Completed,
    /// The yield gate or underlying run was cancelled before yielding.
    Cancelled,
}

/// Snapshot of [`StepYieldGate`] telemetry & coordination state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepYieldStats {
    /// Cumulative number of step-boundary suspend cycles completed on this gate.
    pub yield_count: u64,
    /// Number of currently live [`YieldHandle`] leases requesting or holding a yield window.
    pub pending_requests: usize,
    /// `true` while the worker is paused inside a yield window.
    pub is_yielded: bool,
    /// `true` if [`StepYieldGate::cancel`] has been triggered.
    pub is_cancelled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkerPhase {
    Running,
    Suspending,
    Yielded {
        step_idx: usize,
        freed_vram_bytes: u64,
    },
    Resuming,
    Finished,
}

struct YieldState {
    phase: WorkerPhase,
    pending_requests: usize,
    cancelled: bool,
    yield_count: u64,
    active_loops: usize,
}

/// Lock-free-fast-path step-boundary yield gate coordinating Tier 2 `varena` VMM slab
/// suspend/resume between a Strassen denoising loop and interactive preemption requesters.
pub struct StepYieldGate {
    yield_requested: AtomicBool,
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
            yield_requested: AtomicBool::new(false),
            state: Mutex::new(YieldState {
                phase: WorkerPhase::Running,
                pending_requests: 0,
                cancelled: false,
                yield_count: 0,
                active_loops: 0,
            }),
            cv: Condvar::new(),
        }
    }

    /// Construct an `Arc<StepYieldGate>` ready to share between the scheduler and a pipeline.
    pub fn new_arc() -> Arc<Self> {
        Arc::new(Self::new())
    }

    /// Lock-free check (`1` atomic load) whether any interactive requester is asking to yield.
    #[inline]
    pub fn is_yield_requested(&self) -> bool {
        self.yield_requested.load(Ordering::Acquire)
    }

    /// Snapshot current coordination & telemetry counters.
    pub fn stats(&self) -> StepYieldStats {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        StepYieldStats {
            yield_count: state.yield_count,
            pending_requests: state.pending_requests,
            is_yielded: matches!(state.phase, WorkerPhase::Yielded { .. }),
            is_cancelled: state.cancelled,
        }
    }

    /// Reset a finished or cancelled gate back to `Running` for reuse on a subsequent invocation.
    pub fn reset(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.cancelled = false;
        if state.phase == WorkerPhase::Finished && state.active_loops == 0 {
            state.phase = WorkerPhase::Running;
        }
        self.yield_requested
            .store(state.pending_requests > 0, Ordering::Release);
        self.cv.notify_all();
    }

    /// Signal cancellation to this gate, immediately waking any worker paused in
    /// [`Self::maybe_yield_at_step_boundary`] (so it returns `Err(Error::Cancelled)` without
    /// running `on_resume`) and waking any requester blocked in [`YieldHandle::wait_until_yielded`]
    /// with [`YieldWaitOutcome::Cancelled`].
    pub fn cancel(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.cancelled = true;
        self.yield_requested.store(false, Ordering::Release);
        self.cv.notify_all();
    }

    /// Register entry into a yieldable denoising loop.
    ///
    /// Dropping the returned [`StepYieldLoopGuard`] marks the loop `Finished` and wakes any
    /// waiting [`YieldHandle`] with [`YieldWaitOutcome::Completed`] so requesters never block when
    /// a yield arrives on the final step or right as the run exits/errors.
    pub fn enter_loop(self: &Arc<Self>) -> StepYieldLoopGuard {
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.active_loops = state.active_loops.saturating_add(1);
            if state.phase == WorkerPhase::Finished && !state.cancelled {
                state.phase = WorkerPhase::Running;
            }
        }
        StepYieldLoopGuard {
            gate: Arc::clone(self),
        }
    }

    /// Request that the active denoising worker yield its `varena` VMM slabs at the next step
    /// boundary.
    ///
    /// Sets `yield_requested = true` and returns a [`YieldHandle`] whose
    /// [`YieldHandle::wait_until_yielded`] blocks until `on_suspend` completes (or the worker
    /// finishes/cancels). Releasing or dropping the [`YieldHandle`] allows the worker to resume
    /// cleanly; multiple concurrent handles coalesce into a single suspend/resume window.
    pub fn request_yield(self: &Arc<Self>) -> YieldHandle {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.cancelled {
            return YieldHandle {
                gate: Arc::clone(self),
                released: true,
            };
        }
        state.pending_requests = state.pending_requests.saturating_add(1);
        self.yield_requested.store(true, Ordering::Release);
        YieldHandle {
            gate: Arc::clone(self),
            released: false,
        }
    }

    /// Cooperative step-boundary yield point called between denoise step `step_idx` and
    /// `step_idx + 1`.
    ///
    /// - **Fast path (`!yield_requested`):** single `AtomicBool::load(Ordering::Acquire)`,
    ///   immediately returning `Ok(false)` with **0 ns lock overhead**.
    /// - **Yield path (`yield_requested`):** invokes `on_suspend()` (returning reclaimed VRAM
    ///   bytes), signals [`YieldWaitOutcome::Yielded`] to waiting [`YieldHandle`]s, sleeps until
    ///   every [`YieldHandle`] calls `release_yield()` (or drops), then invokes `on_resume()` and
    ///   returns `Ok(true)`.
    /// - If `cancel` is set or [`Self::cancel`] is called while paused, wakes immediately and
    ///   returns `Err(Error::Cancelled)` **without** calling `on_resume()`.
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
        self.maybe_yield_at_step_boundary_slow(
            step_idx,
            cancel,
            &mut (),
            |_| on_suspend(),
            |_| on_resume(),
        )
    }

    /// Context-threading variant of [`Self::maybe_yield_at_step_boundary`] that passes `&mut C`
    /// sequentially to `on_suspend` and then `on_resume` (avoiding double-mutable-borrow conflicts
    /// when both closures need mutable access to `StreamedBlocks`).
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
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            self.cancel();
            return Err(Error::Cancelled);
        }

        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.cancelled {
                return Err(Error::Cancelled);
            }
            if state.pending_requests == 0 {
                self.yield_requested.store(false, Ordering::Release);
                return Ok(false);
            }
            state.phase = WorkerPhase::Suspending;
        }

        // Guard against panics or errors inside `on_suspend` so waiters never hang.
        let mut suspend_guard = PhaseResetOnUnwind {
            gate: self,
            armed: true,
        };
        let freed_vram_bytes = on_suspend(ctx)?;
        suspend_guard.armed = false;

        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.cancelled || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                state.cancelled = true;
                state.phase = WorkerPhase::Finished;
                self.yield_requested.store(false, Ordering::Release);
                self.cv.notify_all();
                return Err(Error::Cancelled);
            }
            state.phase = WorkerPhase::Yielded {
                step_idx,
                freed_vram_bytes,
            };
            state.yield_count = state.yield_count.saturating_add(1);
            self.cv.notify_all();

            while state.pending_requests > 0
                && !state.cancelled
                && !cancel.is_some_and(|c| c.load(Ordering::Acquire))
            {
                state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }

            if state.cancelled || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                state.cancelled = true;
                state.phase = WorkerPhase::Finished;
                self.yield_requested.store(false, Ordering::Release);
                self.cv.notify_all();
                return Err(Error::Cancelled);
            }

            state.phase = WorkerPhase::Resuming;
        }

        let mut resume_guard = PhaseResetOnUnwind {
            gate: self,
            armed: true,
        };
        on_resume(ctx)?;
        resume_guard.armed = false;

        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.cancelled || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                state.cancelled = true;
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
            self.cv.notify_all();
        }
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
///
/// Dropping this guard notifies any requester waiting in [`YieldHandle::wait_until_yielded`] with
/// [`YieldWaitOutcome::Completed`].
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

/// RAII yield lease returned by [`StepYieldGate::request_yield`].
///
/// Call [`Self::wait_until_yielded`] to block until the worker has unmapped its VMM slabs, perform
/// interactive work on the GPU, then call [`Self::release_yield`] (or drop the handle) to wake the
/// worker and resume denoising bit-identically.
pub struct YieldHandle {
    gate: Arc<StepYieldGate>,
    released: bool,
}

impl YieldHandle {
    /// Block until the denoising worker completes `on_suspend` at a step boundary, finishes its
    /// loop, or is cancelled.
    pub fn wait_until_yielded(&self) -> YieldWaitOutcome {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if state.cancelled || self.released {
                return YieldWaitOutcome::Cancelled;
            }
            match state.phase {
                WorkerPhase::Yielded {
                    step_idx,
                    freed_vram_bytes,
                } => {
                    return YieldWaitOutcome::Yielded {
                        step_idx,
                        freed_vram_bytes,
                    };
                }
                WorkerPhase::Finished => return YieldWaitOutcome::Completed,
                WorkerPhase::Running | WorkerPhase::Suspending | WorkerPhase::Resuming => {
                    state = self.gate.cv.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
    }

    /// Release this yield lease and wake the paused worker once no other coalesced yield leases
    /// remain active.
    pub fn release_yield(mut self) {
        if !self.released {
            self.released = true;
            self.gate.release_one_request();
        }
    }
}

impl Drop for YieldHandle {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            self.gate.release_one_request();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn fast_path_is_lock_free_noop_when_unrequested() {
        let gate = StepYieldGate::new_arc();
        let _loop_guard = gate.enter_loop();
        let cancel = AtomicBool::new(false);
        let suspend_calls = AtomicUsize::new(0);
        let resume_calls = AtomicUsize::new(0);

        for step in 0..8 {
            assert!(!gate.is_yield_requested());
            let yielded = gate
                .maybe_yield_at_step_boundary(
                    step,
                    Some(&cancel),
                    || {
                        suspend_calls.fetch_add(1, Ordering::Relaxed);
                        Ok(123)
                    },
                    || {
                        resume_calls.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    },
                )
                .unwrap();
            assert!(!yielded);
        }
        assert_eq!(suspend_calls.load(Ordering::Relaxed), 0);
        assert_eq!(resume_calls.load(Ordering::Relaxed), 0);
        assert_eq!(gate.stats().yield_count, 0);
    }

    #[test]
    fn suspend_signal_resume_handshake_runs_in_strict_order() {
        let gate = StepYieldGate::new_arc();
        let events = Arc::new(Mutex::new(Vec::<&'static str>::new()));

        let worker_gate = Arc::clone(&gate);
        let worker_events = Arc::clone(&events);
        let handle = gate.request_yield();
        assert!(gate.is_yield_requested());

        let worker = std::thread::spawn(move || {
            let _loop_guard = worker_gate.enter_loop();
            let cancel = AtomicBool::new(false);
            let mut state_val = 41usize;
            let yielded = worker_gate
                .maybe_yield_at_step_boundary_with(
                    3,
                    Some(&cancel),
                    &mut state_val,
                    |val| {
                        *val += 1;
                        worker_events.lock().unwrap().push("suspend");
                        Ok(24 * 1024 * 1024 * 1024)
                    },
                    |val| {
                        assert_eq!(*val, 42);
                        worker_events.lock().unwrap().push("resume");
                        Ok(())
                    },
                )
                .unwrap();
            assert!(yielded);
            state_val
        });

        let outcome = handle.wait_until_yielded();
        assert_eq!(
            outcome,
            YieldWaitOutcome::Yielded {
                step_idx: 3,
                freed_vram_bytes: 24 * 1024 * 1024 * 1024,
            }
        );
        assert!(gate.stats().is_yielded);
        events.lock().unwrap().push("interactive_vlm");
        handle.release_yield();

        let final_val = worker.join().unwrap();
        assert_eq!(final_val, 42);
        assert_eq!(
            *events.lock().unwrap(),
            vec!["suspend", "interactive_vlm", "resume"]
        );
        assert!(!gate.is_yield_requested());
        assert_eq!(gate.stats().yield_count, 1);
    }

    #[test]
    fn concurrent_yield_requests_coalesce_into_single_suspend_resume_window() {
        let gate = StepYieldGate::new_arc();
        let suspend_calls = Arc::new(AtomicUsize::new(0));
        let resume_calls = Arc::new(AtomicUsize::new(0));

        let h1 = gate.request_yield();
        let h2 = gate.request_yield();
        assert_eq!(gate.stats().pending_requests, 2);

        let wg = Arc::clone(&gate);
        let sc = Arc::clone(&suspend_calls);
        let rc = Arc::clone(&resume_calls);
        let worker = std::thread::spawn(move || {
            let _loop_guard = wg.enter_loop();
            wg.maybe_yield_at_step_boundary(
                1,
                None,
                || {
                    sc.fetch_add(1, Ordering::Relaxed);
                    Ok(8 * 1024)
                },
                || {
                    rc.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )
            .unwrap()
        });

        assert_eq!(
            h1.wait_until_yielded(),
            YieldWaitOutcome::Yielded {
                step_idx: 1,
                freed_vram_bytes: 8 * 1024,
            }
        );
        assert_eq!(
            h2.wait_until_yielded(),
            YieldWaitOutcome::Yielded {
                step_idx: 1,
                freed_vram_bytes: 8 * 1024,
            }
        );

        // Releasing first handle MUST keep worker paused until second handle also releases.
        h1.release_yield();
        assert!(gate.is_yield_requested());
        assert!(gate.stats().is_yielded);
        assert_eq!(resume_calls.load(Ordering::Relaxed), 0);

        // Dropping second handle automatically releases and resumes once.
        drop(h2);
        assert!(worker.join().unwrap());
        assert_eq!(suspend_calls.load(Ordering::Relaxed), 1);
        assert_eq!(resume_calls.load(Ordering::Relaxed), 1);
        assert_eq!(gate.stats().yield_count, 1);
    }

    #[test]
    fn cancellation_while_yielded_wakes_worker_and_skips_resume() {
        let gate = StepYieldGate::new_arc();
        let resume_called = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));

        let handle = gate.request_yield();
        let wg = Arc::clone(&gate);
        let wc = Arc::clone(&cancel);
        let wr = Arc::clone(&resume_called);
        let worker = std::thread::spawn(move || {
            let _loop_guard = wg.enter_loop();
            wg.maybe_yield_at_step_boundary(
                2,
                Some(&wc),
                || Ok(16 * 1024),
                || {
                    wr.store(true, Ordering::Release);
                    Ok(())
                },
            )
        });

        assert_eq!(
            handle.wait_until_yielded(),
            YieldWaitOutcome::Yielded {
                step_idx: 2,
                freed_vram_bytes: 16 * 1024,
            }
        );

        // Cancel the background render while yielded: worker MUST wake immediately without
        // waiting for `handle.release_yield()` and MUST NOT invoke `on_resume()`.
        cancel.store(true, Ordering::Release);
        gate.cancel();

        let res = worker.join().unwrap();
        assert!(matches!(res, Err(Error::Cancelled)));
        assert!(
            !resume_called.load(Ordering::Acquire),
            "cancelled worker must skip on_resume to avoid wasted PCIe weight reload"
        );
        handle.release_yield();
    }

    #[test]
    fn loop_completion_wakes_waiting_requester_without_deadlock() {
        let gate = StepYieldGate::new_arc();
        let handle = gate.request_yield();

        let wg = Arc::clone(&gate);
        let worker = std::thread::spawn(move || {
            let _loop_guard = wg.enter_loop();
            // Worker finishes final step without hitting another step boundary.
        });

        assert_eq!(handle.wait_until_yielded(), YieldWaitOutcome::Completed);
        worker.join().unwrap();
        handle.release_yield();

        // Reset allows reusing the gate for a subsequent run cleanly.
        gate.reset();
        let _loop_guard = gate.enter_loop();
        assert!(!gate.is_yield_requested());
        assert!(!gate.stats().is_cancelled);
    }
}
