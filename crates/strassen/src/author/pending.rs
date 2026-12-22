//! Eager stage handles (`Pending<'r, T>`) with `.reusable()` lineage enforcement
//! (`API-REVISION.md` A7 & A17).
//!
//! Borrows NO `&mut Request<'r>`, cancels on drop when unawaited, and is unconditionally `Unpin`
//! with `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::future::{Future, IntoFuture};
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use crate::author::net::{AuthorError, AuthorResult};

type Brand<'r> = PhantomData<fn(&'r ()) -> &'r ()>;

struct PendingStageInner<T> {
    outcome: Option<AuthorResult<T>>,
    waker: Option<Waker>,
    cancelled: bool,
    cancel_hook: Option<Box<dyn FnOnce() + Send>>,
}

/// Single-shot completion sender paired with [`Pending<'r, T>`].
pub struct PendingCompleter<T> {
    state: Arc<Mutex<PendingStageInner<T>>>,
    completed: bool,
}

impl<T> PendingCompleter<T> {
    /// Complete the pending stage and wake any parked future.
    pub fn complete(mut self, outcome: AuthorResult<T>) {
        self.completed = true;
        let waker = {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if g.outcome.is_some() {
                return;
            }
            g.outcome = Some(outcome);
            g.cancel_hook = None;
            g.waker.take()
        };
        if let Some(w) = waker {
            w.wake();
        }
    }
}

impl<T> Drop for PendingCompleter<T> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        let waker = {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if g.outcome.is_some() {
                return;
            }
            let err = if g.cancelled {
                AuthorError::Cancelled
            } else {
                AuthorError::InvalidOp {
                    op: "Pending".into(),
                    detail: "pending stage disconnected before completion".into(),
                }
            };
            g.outcome = Some(Err(err));
            g.cancel_hook = None;
            g.waker.take()
        };
        if let Some(w) = waker {
            w.wake();
        }
    }
}

/// Eager stage handle returned by `Request::{compute, compute_many, readback, readback_many,
/// encode_text, encode_texts, open_image, import_image, image, image_from_host, open_video,
/// audio, export, import_artifact, tile_map}` (`API-REVISION.md` A7 & A17).
///
/// Borrows NO `&mut Request<'r>` so callers can enqueue multiple independent stages and join via
/// `.await`. Dropping an unawaited `Pending` cancels its stage.
#[must_use = "Pending stage handle must be awaited or explicitly cancelled"]
pub struct Pending<'r, T> {
    state: Arc<Mutex<PendingStageInner<T>>>,
    reusable: bool,
    lineage_error: Option<String>,
    on_reusable: Option<Box<dyn FnOnce() + Send>>,
    deferred: Option<Box<dyn FnOnce(bool) -> AuthorResult<T> + 'r>>,
    consumed: bool,
    _brand: Brand<'r>,
}

impl<'r, T> Pending<'r, T> {
    /// Wrap an already-computed Phase 1 stage result as an eager [`Pending<'r, T>`] handle.
    pub(crate) fn ready(outcome: AuthorResult<T>) -> Self {
        Self::ready_with_lineage(outcome, None)
    }

    /// Wrap an already-computed Phase 1 stage result with an explicit `.reusable()` lineage check.
    /// When `lineage_error` is `Some(reason)`, calling `.reusable()` causes `.await` to fail with
    /// [`AuthorError::MissingLineage`].
    pub(crate) fn ready_with_lineage(
        outcome: AuthorResult<T>,
        lineage_error: Option<String>,
    ) -> Self {
        Self::ready_with_reusable_hook(outcome, lineage_error, None)
    }

    /// Wrap an already-computed Phase 1 stage result with a lineage check and an optional hook
    /// invoked when the caller opts into cross-request reuse via `.reusable()`.
    pub(crate) fn ready_with_reusable_hook(
        outcome: AuthorResult<T>,
        lineage_error: Option<String>,
        on_reusable: Option<Box<dyn FnOnce() + Send>>,
    ) -> Self {
        Self {
            state: Arc::new(Mutex::new(PendingStageInner {
                outcome: Some(outcome),
                waker: None,
                cancelled: false,
                cancel_hook: None,
            })),
            reusable: false,
            lineage_error,
            on_reusable,
            deferred: None,
            consumed: false,
            _brand: PhantomData,
        }
    }

    /// Wrap a deferred computation whose reuse policy (`reusable: bool`) is known ONLY once the
    /// caller chooses `.await` vs `.reusable().await` (`AUDIT.md` P1: opt-in before lookup).
    pub(crate) fn deferred(
        lineage_error: Option<String>,
        runner: impl FnOnce(bool) -> AuthorResult<T> + 'r,
    ) -> Self {
        Self {
            state: Arc::new(Mutex::new(PendingStageInner {
                outcome: None,
                waker: None,
                cancelled: false,
                cancel_hook: None,
            })),
            reusable: false,
            lineage_error,
            on_reusable: None,
            deferred: Some(Box::new(runner)),
            consumed: false,
            _brand: PhantomData,
        }
    }

    /// Construct an asynchronous channel-backed [`Pending<'r, T>`] pair (host runtime use only;
    /// `PendingCompleter` is never exported in `strassen::prelude`).
    #[doc(hidden)]
    pub fn channel(
        on_cancel: impl FnOnce() + Send + 'static,
        lineage_error: Option<String>,
    ) -> (Self, PendingCompleter<T>) {
        let state = Arc::new(Mutex::new(PendingStageInner {
            outcome: None,
            waker: None,
            cancelled: false,
            cancel_hook: Some(Box::new(on_cancel)),
        }));
        (
            Self {
                state: Arc::clone(&state),
                reusable: false,
                lineage_error,
                on_reusable: None,
                deferred: None,
                consumed: false,
                _brand: PhantomData,
            },
            PendingCompleter {
                state,
                completed: false,
            },
        )
    }

    /// Mark this stage's result for engine-owned cross-request reuse (`API-REVISION.md` A17).
    ///
    /// If any input to this stage lacks verifiable content lineage, awaiting yields
    /// [`AuthorError::MissingLineage`] instead of silently caching or ignoring the request.
    pub fn reusable(mut self) -> Self {
        self.reusable = true;
        if self.lineage_error.is_none()
            && let Some(hook) = self.on_reusable.take()
        {
            hook();
        }
        self
    }

    /// Whether `.reusable()` was requested on this stage handle.
    #[inline]
    pub fn is_reusable(&self) -> bool {
        self.reusable
    }

    /// Idempotently cancel this pending stage.
    pub fn cancel(&self) {
        cancel_inner(&self.state);
    }
}

fn cancel_inner<T>(state: &Mutex<PendingStageInner<T>>) {
    let (hook, waker) = {
        let mut g = state.lock().unwrap_or_else(|e| e.into_inner());
        if g.cancelled || g.outcome.is_some() {
            return;
        }
        g.cancelled = true;
        g.outcome = Some(Err(AuthorError::Cancelled));
        (g.cancel_hook.take(), g.waker.take())
    };
    if let Some(hook) = hook {
        hook();
    }
    if let Some(waker) = waker {
        waker.wake();
    }
}

impl<T> Drop for Pending<'_, T> {
    fn drop(&mut self) {
        if !self.consumed {
            cancel_inner(&self.state);
        }
    }
}

/// Future returned by [`Pending<'r, T>::into_future`]. Unconditionally `Unpin` for all `T`.
pub struct PendingFuture<'r, T> {
    state: Arc<Mutex<PendingStageInner<T>>>,
    reusable: bool,
    lineage_error: Option<String>,
    deferred: Option<Box<dyn FnOnce(bool) -> AuthorResult<T> + 'r>>,
    completed: bool,
    _brand: Brand<'r>,
}

impl<'r, T> IntoFuture for Pending<'r, T> {
    type Output = AuthorResult<T>;
    type IntoFuture = PendingFuture<'r, T>;

    fn into_future(mut self) -> Self::IntoFuture {
        self.consumed = true;
        PendingFuture {
            state: Arc::clone(&self.state),
            reusable: self.reusable,
            lineage_error: self.lineage_error.take(),
            deferred: self.deferred.take(),
            completed: false,
            _brand: PhantomData,
        }
    }
}

impl<T> Future for PendingFuture<'_, T> {
    type Output = AuthorResult<T>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if this.reusable
            && let Some(reason) = this.lineage_error.take()
        {
            this.completed = true;
            this.deferred = None;
            cancel_inner(&this.state);
            return Poll::Ready(Err(AuthorError::MissingLineage {
                op: "Pending::reusable".into(),
                detail: reason,
            }));
        }
        if let Some(runner) = this.deferred.take() {
            let cancelled = {
                let g = this.state.lock().unwrap_or_else(|e| e.into_inner());
                g.cancelled
            };
            this.completed = true;
            if cancelled {
                return Poll::Ready(Err(AuthorError::Cancelled));
            }
            return Poll::Ready(runner(this.reusable));
        }
        let mut g = this.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(outcome) = g.outcome.take() {
            this.completed = true;
            return Poll::Ready(outcome);
        }
        g.waker = Some(cx.waker().clone());
        Poll::Pending
    }
}

impl<T> Drop for PendingFuture<'_, T> {
    fn drop(&mut self) {
        if !self.completed {
            cancel_inner(&self.state);
        }
    }
}

struct ThreadWake(std::thread::Thread);

impl std::task::Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// Synchronously drive an in-process `IntoFuture` to completion without async runtime overhead.
pub(crate) fn block_on<F: IntoFuture>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut pinned = std::pin::pin!(fut.into_future());
    loop {
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => std::thread::park(),
        }
    }
}
