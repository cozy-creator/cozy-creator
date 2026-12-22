//! Asynchronous, eager, nonblocking child-operation dispatch (`cr-434` §8, `cl-1449`).
//! Strictly `#![forbid(unsafe_code)]`, zero `tokio` / `cozy-runtime` / `engine` dependency.

#![forbid(unsafe_code)]

use std::fmt;
use std::future::{Future, IntoFuture};
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::author::net::{AuthorError, AuthorResult};
use crate::author::pipeline::OperationId;

/// Typed callable operation descriptor (`cr-434` §8) — zero closure escape hatch.
pub struct Operation<I, O> {
    module: &'static str,
    export: &'static str,
    _marker: PhantomData<fn(I) -> O>,
}
impl<I, O> Operation<I, O> {
    pub const fn new(module: &'static str, export: &'static str) -> Self {
        Self {
            module,
            export,
            _marker: PhantomData,
        }
    }
    #[inline]
    pub const fn module(&self) -> &'static str {
        self.module
    }
    #[inline]
    pub const fn export(&self) -> &'static str {
        self.export
    }
    #[inline]
    pub const fn package(self) -> &'static str {
        self.module
    }
    #[inline]
    pub const fn name(self) -> &'static str {
        self.export
    }
    #[inline]
    pub const fn id(&self) -> OperationId {
        OperationId::new(self.module, self.export)
    }
}
impl<I, O> Copy for Operation<I, O> {}
impl<I, O> Clone for Operation<I, O> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<I, O> PartialEq for Operation<I, O> {
    fn eq(&self, o: &Self) -> bool {
        self.module == o.module && self.export == o.export
    }
}
impl<I, O> Eq for Operation<I, O> {}
impl<I, O> Hash for Operation<I, O> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.module.hash(state);
        self.export.hash(state);
    }
}
impl<I, O> fmt::Debug for Operation<I, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Operation({}.{})", self.module, self.export)
    }
}

#[derive(Debug)]
struct CancelNode {
    local: Arc<AtomicBool>,
    parent: Option<Arc<CancelNode>>,
}
impl CancelNode {
    fn is_cancelled(&self) -> bool {
        self.local.load(Ordering::Acquire) || self.parent.as_deref().is_some_and(Self::is_cancelled)
    }
}

/// Strictly downward parent-derived cancellation token (`cr-434` §8).
#[derive(Debug, Clone)]
pub struct CancelToken {
    node: Arc<CancelNode>,
}
impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}
impl CancelToken {
    pub fn new() -> Self {
        Self::from_flag(Arc::new(AtomicBool::new(false)))
    }
    pub fn from_flag(flag: Arc<AtomicBool>) -> Self {
        Self {
            node: Arc::new(CancelNode {
                local: flag,
                parent: None,
            }),
        }
    }
    pub fn child(&self) -> Self {
        Self {
            node: Arc::new(CancelNode {
                local: Arc::new(AtomicBool::new(false)),
                parent: Some(Arc::clone(&self.node)),
            }),
        }
    }
    #[inline]
    pub fn cancel(&self) {
        self.node.local.store(true, Ordering::Release);
    }
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.node.is_cancelled()
    }
    #[inline]
    pub fn is_self_cancelled(&self) -> bool {
        self.node.local.load(Ordering::Acquire)
    }
    #[inline]
    pub fn is_parent_cancelled(&self) -> bool {
        self.node
            .parent
            .as_deref()
            .is_some_and(CancelNode::is_cancelled)
    }
    #[inline]
    pub fn local_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.node.local)
    }
}

/// RAII guard returned by [`ChildWaitPermit::suspend_for_child_wait`]; reacquires permit on drop.
pub struct PermitReleaseGuard {
    on_resume: Option<Box<dyn FnOnce() + Send>>,
}
impl PermitReleaseGuard {
    pub fn new(on_resume: impl FnOnce() + Send + 'static) -> Self {
        Self {
            on_resume: Some(Box::new(on_resume)),
        }
    }
    pub fn noop() -> Self {
        Self { on_resume: None }
    }
}
impl fmt::Debug for PermitReleaseGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PermitReleaseGuard({})", self.on_resume.is_some())
    }
}
impl Drop for PermitReleaseGuard {
    fn drop(&mut self) {
        if let Some(resume) = self.on_resume.take() {
            resume();
        }
    }
}

/// Host callback releasing exclusive GPU/compute permits while a parent parks awaiting a child.
///
/// Must explicitly succeed with a [`PermitReleaseGuard`] or return a typed error (never silently
/// return a no-op guard on a GPU parent whose grant was not released!).
pub trait ChildWaitPermit: Send + Sync {
    fn suspend_for_child_wait(&self) -> AuthorResult<PermitReleaseGuard>;
}

/// Artifact/byte grant returned alongside a settled child answer (`cr-444` Spec #5 / `review-5400-author` S9).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ChildByteGrant {
    pub output_id: String,
    pub kind: String,
    pub digest: String,
    pub local: String,
    pub length: u64,
    pub content_bytes: u64,
    pub media_type: String,
}

/// Raw JSON outcome delivered on child settlement.
pub type ChildRawOutcome = AuthorResult<String>;

struct PendingState {
    outcome: Option<ChildRawOutcome>,
    byte_grants: Vec<ChildByteGrant>,
    waker: Option<Waker>,
    cancelled: bool,
    cancel_hook: Option<Box<dyn FnOnce() + Send>>,
}

fn settle_state(
    state: &Mutex<PendingState>,
    outcome: ChildRawOutcome,
    byte_grants: Vec<ChildByteGrant>,
) {
    let waker = {
        let mut g = state.lock().unwrap_or_else(|e| e.into_inner());
        if g.outcome.is_some() {
            return;
        }
        g.outcome = Some(outcome);
        g.byte_grants = byte_grants;
        g.cancel_hook = None;
        g.waker.take()
    };
    if let Some(w) = waker {
        w.wake();
    }
}

/// Single-shot completion sender paired with [`PendingChild`]; wakes parked futures on settle.
pub struct ChildCompleter {
    call_index: u64,
    child_cancel: CancelToken,
    state: Arc<Mutex<PendingState>>,
    completed: bool,
}
impl ChildCompleter {
    pub fn complete(self, outcome: ChildRawOutcome) {
        self.complete_with_grants(outcome, Vec::new());
    }

    pub fn complete_with_grants(
        mut self,
        outcome: ChildRawOutcome,
        byte_grants: Vec<ChildByteGrant>,
    ) {
        self.completed = true;
        settle_state(&self.state, outcome, byte_grants);
    }
}
impl Drop for ChildCompleter {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        let cancelled = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cancelled;
        let err = if cancelled || self.child_cancel.is_cancelled() {
            if self.child_cancel.is_parent_cancelled() {
                AuthorError::Cancelled
            } else {
                AuthorError::ChildCancelled {
                    call_index: self.call_index,
                }
            }
        } else {
            AuthorError::ChildDispatch {
                code: "child_disconnected".into(),
                detail: "child channel closed".into(),
            }
        };
        settle_state(&self.state, Err(err), Vec::new());
    }
}

/// Wakeable asynchronous handle returned by [`ChildDispatcher::submit`].
pub struct PendingChild {
    call_index: u64,
    child_cancel: CancelToken,
    state: Arc<Mutex<PendingState>>,
}
impl PendingChild {
    pub fn channel(
        call_index: u64,
        child_cancel: CancelToken,
        on_cancel: impl FnOnce() + Send + 'static,
    ) -> (Self, ChildCompleter) {
        let state = Arc::new(Mutex::new(PendingState {
            outcome: None,
            byte_grants: Vec::new(),
            waker: None,
            cancelled: false,
            cancel_hook: Some(Box::new(on_cancel)),
        }));
        (
            Self {
                call_index,
                child_cancel: child_cancel.clone(),
                state: Arc::clone(&state),
            },
            ChildCompleter {
                call_index,
                child_cancel,
                state,
                completed: false,
            },
        )
    }
    pub fn ready(call_index: u64, child_cancel: CancelToken, outcome: ChildRawOutcome) -> Self {
        Self::ready_with_grants(call_index, child_cancel, outcome, Vec::new())
    }
    pub fn ready_with_grants(
        call_index: u64,
        child_cancel: CancelToken,
        outcome: ChildRawOutcome,
        byte_grants: Vec<ChildByteGrant>,
    ) -> Self {
        let state = Arc::new(Mutex::new(PendingState {
            outcome: Some(outcome),
            byte_grants,
            waker: None,
            cancelled: false,
            cancel_hook: None,
        }));
        Self {
            call_index,
            child_cancel,
            state,
        }
    }
    #[inline]
    pub const fn call_index(&self) -> u64 {
        self.call_index
    }
    #[inline]
    pub fn child_cancel(&self) -> &CancelToken {
        &self.child_cancel
    }
    pub fn is_settled(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .outcome
            .is_some()
    }
    pub fn byte_grants(&self) -> Vec<ChildByteGrant> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .byte_grants
            .clone()
    }

    /// Idempotently cancel ONLY this child subtree and invoke its backend cancel hook.
    /// If the child already published an outcome, that outcome is preserved cleanly.
    pub fn cancel(&self) {
        self.child_cancel.cancel();
        let (hook, waker) = {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if g.cancelled {
                return;
            }
            g.cancelled = true;
            if g.outcome.is_some() {
                g.cancel_hook = None;
                return;
            }
            let hook = g.cancel_hook.take();
            let err = if self.child_cancel.is_parent_cancelled() {
                AuthorError::Cancelled
            } else {
                AuthorError::ChildCancelled {
                    call_index: self.call_index,
                }
            };
            g.outcome = Some(Err(err));
            let waker = g.waker.take();
            (hook, waker)
        };
        if let Some(hook) = hook {
            hook();
        }
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    fn take_or_poll(&mut self, cx: Option<&mut Context<'_>>) -> Poll<ChildRawOutcome> {
        let hook = {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(outcome) = g.outcome.take() {
                return Poll::Ready(outcome);
            }
            if self.child_cancel.is_cancelled() {
                g.cancelled = true;
                g.cancel_hook.take()
            } else {
                if let Some(cx) = cx {
                    g.waker = Some(cx.waker().clone());
                }
                return Poll::Pending;
            }
        };
        if let Some(hook) = hook {
            hook();
        }
        let err = if self.child_cancel.is_parent_cancelled() {
            AuthorError::Cancelled
        } else {
            AuthorError::ChildCancelled {
                call_index: self.call_index,
            }
        };
        Poll::Ready(Err(err))
    }
    pub fn poll_outcome(&mut self, cx: &mut Context<'_>) -> Poll<ChildRawOutcome> {
        self.take_or_poll(Some(cx))
    }
}

/// Bounded, synchronous, nonblocking child-operation dispatcher (`cr-434` §8, `cl-1449`).
pub trait ChildDispatcher: Send + Sync {
    fn submit(
        &self,
        call_index: u64,
        op_module: &str,
        op_export: &str,
        payload_json: String,
        child_cancel: CancelToken,
    ) -> AuthorResult<PendingChild>;
    fn wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
        None
    }
    /// Optional authoritative invocation-scoped monotonic `call_index` allocator.
    fn next_call_index(&self) -> Option<u64> {
        None
    }
}

/// Shared nonblocking spawn helper used by `Request::spawn` and `strassen_model::RunCtx::spawn`.
pub fn spawn_via_dispatcher<'r, I: Serialize, O: DeserializeOwned + 'r>(
    call_index: u64,
    op: Operation<I, O>,
    args: I,
    parent_cancel: &CancelToken,
    dispatcher: Option<&dyn ChildDispatcher>,
    host_wait_permit: Option<Arc<dyn ChildWaitPermit>>,
) -> Child<'r, O> {
    let child_cancel = parent_cancel.child();
    let wait_permit = host_wait_permit.or_else(|| dispatcher.and_then(|d| d.wait_permit()));
    let pending = if child_cancel.is_cancelled() {
        PendingChild::ready(call_index, child_cancel, Err(AuthorError::Cancelled))
    } else {
        match serde_json::to_string(&args) {
            Err(e) => PendingChild::ready(
                call_index,
                child_cancel,
                Err(AuthorError::ChildSerialization(format!(
                    "{}.{}: {e}",
                    op.module(),
                    op.export()
                ))),
            ),
            Ok(payload) => match dispatcher {
                None => PendingChild::ready(
                    call_index,
                    child_cancel,
                    Err(AuthorError::ChildDispatch {
                        code: "child_dispatcher_unavailable".into(),
                        detail: format!(
                            "no ChildDispatcher wired for {}.{}",
                            op.module(),
                            op.export()
                        ),
                    }),
                ),
                Some(disp) => disp
                    .submit(
                        call_index,
                        op.module(),
                        op.export(),
                        payload,
                        child_cancel.clone(),
                    )
                    .unwrap_or_else(|e| PendingChild::ready(call_index, child_cancel, Err(e))),
            },
        }
    };
    Child {
        child_id: call_index,
        operation: op.id(),
        pending: Some(pending),
        wait_permit,
        _scope: PhantomData,
        _output: PhantomData,
    }
}

fn decode_output<O: DeserializeOwned>(op: OperationId, raw: ChildRawOutcome) -> AuthorResult<O> {
    serde_json::from_str::<O>(&raw?).map_err(|e| {
        AuthorError::ChildSerialization(format!("{}.{}: {e}", op.package, op.operation))
    })
}

/// Must-use, independently awaitable handle to an async child operation (`cr-434` §8).
/// Dropping an unjoined `Child` cancels ONLY this child (never its parent or siblings).
#[must_use = "Child must be awaited, collected into Children, or explicitly cancelled"]
pub struct Child<'r, O> {
    child_id: u64,
    operation: OperationId,
    pending: Option<PendingChild>,
    wait_permit: Option<Arc<dyn ChildWaitPermit>>,
    _scope: PhantomData<fn(&'r ()) -> &'r ()>,
    _output: PhantomData<fn() -> O>,
}
impl<'r, O> Child<'r, O> {
    #[inline]
    pub const fn id(&self) -> u64 {
        self.child_id
    }
    #[inline]
    pub const fn child_id(&self) -> u64 {
        self.child_id
    }
    #[inline]
    pub const fn operation(&self) -> OperationId {
        self.operation
    }
    pub fn cancel(&self) {
        if let Some(p) = self.pending.as_ref() {
            p.cancel();
        }
    }
    pub fn is_cancelled(&self) -> bool {
        self.pending
            .as_ref()
            .is_some_and(|p| p.child_cancel().is_cancelled())
    }
    pub fn byte_grants(&self) -> Vec<ChildByteGrant> {
        self.pending
            .as_ref()
            .map(PendingChild::byte_grants)
            .unwrap_or_default()
    }
}
impl<O> Drop for Child<'_, O> {
    fn drop(&mut self) {
        if let Some(p) = self.pending.take() {
            p.cancel();
        }
    }
}

/// Future returned by `Child<'r, O>::into_future`; releases parent wait permit while parked.
pub struct ChildFuture<'r, O> {
    operation: OperationId,
    pending: PendingChild,
    wait_permit: Option<Arc<dyn ChildWaitPermit>>,
    active_guard: Option<PermitReleaseGuard>,
    completed: bool,
    _scope: PhantomData<fn(&'r ()) -> &'r ()>,
    _output: PhantomData<fn() -> O>,
}
impl<'r, O: DeserializeOwned + 'r> IntoFuture for Child<'r, O> {
    type Output = AuthorResult<O>;
    type IntoFuture = ChildFuture<'r, O>;
    fn into_future(mut self) -> Self::IntoFuture {
        ChildFuture {
            operation: self.operation,
            pending: self.pending.take().expect("Child consumed once"),
            wait_permit: self.wait_permit.take(),
            active_guard: None,
            completed: false,
            _scope: PhantomData,
            _output: PhantomData,
        }
    }
}
impl<'r, O: DeserializeOwned + 'r> Future for ChildFuture<'r, O> {
    type Output = AuthorResult<O>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if let Poll::Ready(raw) = this.pending.take_or_poll(Some(cx)) {
            this.completed = true;
            this.active_guard = None;
            return Poll::Ready(decode_output(this.operation, raw));
        }
        if this.active_guard.is_none()
            && let Some(permit) = this.wait_permit.as_ref()
        {
            match permit.suspend_for_child_wait() {
                Ok(guard) => {
                    this.active_guard = Some(guard);
                    if let Poll::Ready(raw) = this.pending.take_or_poll(None) {
                        this.completed = true;
                        this.active_guard = None;
                        return Poll::Ready(decode_output(this.operation, raw));
                    }
                }
                Err(err) => {
                    this.pending.cancel();
                    this.completed = true;
                    return Poll::Ready(Err(err));
                }
            }
        }
        Poll::Pending
    }
}
impl<O> Drop for ChildFuture<'_, O> {
    fn drop(&mut self) {
        if !self.completed {
            self.pending.cancel();
        }
        self.active_guard = None;
    }
}

/// Structured join group assigning stable insertion slots (`cr-434` §8).
pub struct Children<'r, O> {
    slots: Vec<Option<Child<'r, O>>>,
    remaining: usize,
    cursor: usize,
}
impl<'r, O> Default for Children<'r, O> {
    fn default() -> Self {
        Self::from_vec(Vec::new())
    }
}
impl<'r, O> Children<'r, O> {
    pub fn new() -> Self {
        Self::from_vec(Vec::new())
    }
    pub fn from_vec(children: Vec<Child<'r, O>>) -> Self {
        let remaining = children.len();
        Self {
            slots: children.into_iter().map(Some).collect(),
            remaining,
            cursor: 0,
        }
    }
    pub fn push(&mut self, child: Child<'r, O>) -> usize {
        let s = self.slots.len();
        self.slots.push(Some(child));
        self.remaining += 1;
        s
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.slots.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
    #[inline]
    pub fn remaining(&self) -> usize {
        self.remaining
    }
    pub fn cancel_slot(&mut self, slot: usize) {
        if let Some(Some(c)) = self.slots.get_mut(slot) {
            c.cancel();
        }
    }
    pub fn cancel_all(&mut self) {
        for c in self.slots.iter_mut().flatten() {
            c.cancel();
        }
    }
    pub fn next_completed(&mut self) -> NextCompleted<'_, 'r, O> {
        NextCompleted {
            children: self,
            active_guard: None,
        }
    }
}
impl<'r, O, const N: usize> From<[Child<'r, O>; N]> for Children<'r, O> {
    fn from(children: [Child<'r, O>; N]) -> Self {
        Self::from_vec(children.into_iter().collect())
    }
}
impl<'r, O> From<Vec<Child<'r, O>>> for Children<'r, O> {
    fn from(children: Vec<Child<'r, O>>) -> Self {
        Self::from_vec(children)
    }
}

/// Future returned by [`Children::next_completed`].
pub struct NextCompleted<'a, 'r, O> {
    children: &'a mut Children<'r, O>,
    active_guard: Option<PermitReleaseGuard>,
}
impl<'r, O: DeserializeOwned + 'r> NextCompleted<'_, 'r, O> {
    fn poll_slots(&mut self, mut cx: Option<&mut Context<'_>>) -> Option<(usize, AuthorResult<O>)> {
        let n = self.children.slots.len();
        if n == 0 {
            return None;
        }
        let start = self.children.cursor % n;
        for offset in 0..n {
            let idx = (start + offset) % n;
            let polled = self.children.slots[idx]
                .as_mut()
                .and_then(|c| c.pending.as_mut())
                .map(|p| p.take_or_poll(cx.as_mut().map(|c| &mut **c)));
            if let Some(Poll::Ready(raw)) = polled {
                let mut child = self.children.slots[idx].take().expect("occupied slot");
                let _ = child.pending.take();
                self.children.remaining -= 1;
                self.children.cursor = (idx + 1) % n;
                self.active_guard = None;
                return Some((idx, decode_output(child.operation, raw)));
            }
        }
        None
    }
}
impl<'r, O: DeserializeOwned + 'r> Future for NextCompleted<'_, 'r, O> {
    type Output = Option<(usize, AuthorResult<O>)>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if this.children.remaining == 0 {
            this.active_guard = None;
            return Poll::Ready(None);
        }
        if let Some(done) = this.poll_slots(None).or_else(|| this.poll_slots(Some(cx))) {
            return Poll::Ready(Some(done));
        }
        if this.active_guard.is_none()
            && let Some((slot_idx, permit)) = this
                .children
                .slots
                .iter()
                .enumerate()
                .find_map(|(i, c)| c.as_ref().and_then(|ch| ch.wait_permit.clone()).map(|p| (i, p)))
        {
            match permit.suspend_for_child_wait() {
                Ok(guard) => {
                    this.active_guard = Some(guard);
                    if let Some(done) = this.poll_slots(None) {
                        return Poll::Ready(Some(done));
                    }
                }
                Err(err) => {
                    if let Some(mut ch) = this.children.slots[slot_idx].take() {
                        ch.cancel();
                        let _ = ch.pending.take();
                        this.children.remaining = this.children.remaining.saturating_sub(1);
                    }
                    return Poll::Ready(Some((slot_idx, Err(err))));
                }
            }
        }
        Poll::Pending
    }
}
impl<O> Drop for NextCompleted<'_, '_, O> {
    fn drop(&mut self) {
        self.active_guard = None;
    }
}

#[cfg(test)]
pub(crate) fn block_on<F: IntoFuture>(fut: F) -> F::Output {
    use std::task::Wake;
    struct W(std::thread::Thread);
    impl Wake for W {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(W(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = std::pin::pin!(fut.into_future());
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::park(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex};

    use super::*;
    use crate::author::pipeline::{LocalComputeHost, Request, RequestSpec};
    use crate::exec::cuda_backend::LiveExecBackend;
    use crate::exec::planner::HardwareBudget;
    use crate::{Engine, SmArch};

    const WORK: Operation<u32, u32> = Operation::new("demo", "work");
    struct Queued {
        payload: String,
        cancel: CancelToken,
        completer: ChildCompleter,
    }
    struct ManualDisp {
        cap: usize,
        entries: Mutex<BTreeMap<u64, Queued>>,
        cancelled: Arc<Mutex<Vec<u64>>>,
        cancel_calls: Arc<AtomicUsize>,
    }
    impl ManualDisp {
        fn new(cap: usize) -> Arc<Self> {
            Arc::new(Self {
                cap,
                entries: Mutex::default(),
                cancelled: Arc::default(),
                cancel_calls: Arc::default(),
            })
        }
        fn take(&self, id: u64) -> Queued {
            self.entries.lock().unwrap().remove(&id).unwrap()
        }
    }
    impl ChildDispatcher for ManualDisp {
        fn submit(
            &self,
            id: u64,
            _: &str,
            _: &str,
            payload: String,
            cancel: CancelToken,
        ) -> AuthorResult<PendingChild> {
            let mut map = self.entries.lock().unwrap();
            if map.len() >= self.cap {
                return Err(AuthorError::ChildQueueFull { capacity: self.cap });
            }
            let (ids, calls) = (Arc::clone(&self.cancelled), Arc::clone(&self.cancel_calls));
            let (p, c) = PendingChild::channel(id, cancel.clone(), move || {
                calls.fetch_add(1, Ordering::Relaxed);
                ids.lock().unwrap().push(id);
            });
            map.insert(
                id,
                Queued {
                    payload,
                    cancel,
                    completer: c,
                },
            );
            Ok(p)
        }
    }
    fn host(
        disp: Arc<dyn ChildDispatcher>,
        cancel: Arc<AtomicBool>,
    ) -> LocalComputeHost<LiveExecBackend> {
        let budget = HardwareBudget {
            usable_vram_bytes: 64 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        LocalComputeHost::new(
            RequestSpec::new(1, OperationId::new("root", "run"), budget).with_cancel(cancel),
            LiveExecBackend::new(Engine::cpu(SmArch::Sm120)),
        )
        .with_child_dispatcher(disp)
    }

    #[test]
    fn spawn_is_nonblocking_and_enforces_bounded_queue() {
        let d = ManualDisp::new(2);
        let mut h = host(
            Arc::clone(&d) as Arc<dyn ChildDispatcher>,
            Arc::new(AtomicBool::new(false)),
        );
        let mut r = Request::new(&mut h);
        let (c1, c2, c3) = (r.spawn(WORK, 10), r.spawn(WORK, 20), r.spawn(WORK, 30));
        assert_eq!(d.entries.lock().unwrap().len(), 2);
        assert!(matches!(
            block_on(c3),
            Err(AuthorError::ChildQueueFull { capacity: 2 })
        ));
        let (e1, e2) = (d.take(c1.child_id()), d.take(c2.child_id()));
        let t = std::thread::spawn(move || {
            for e in [e2, e1] {
                let v: u32 = serde_json::from_str(&e.payload).unwrap();
                e.completer.complete(Ok((v + 1).to_string()));
            }
        });
        assert_eq!((block_on(c2).unwrap(), block_on(c1).unwrap()), (21, 11));
        t.join().unwrap();
    }

    #[test]
    fn drop_and_cancel_only_signal_child_never_parent_or_siblings() {
        let (d, pf) = (ManualDisp::new(8), Arc::new(AtomicBool::new(false)));
        let mut h = host(Arc::clone(&d) as Arc<dyn ChildDispatcher>, Arc::clone(&pf));
        let mut r = Request::new(&mut h);
        let (mut c_drop, c_keep) = (r.spawn(WORK, 1), r.spawn(WORK, 2));
        let (drop_id, e_drop, e_keep) = (
            c_drop.child_id(),
            d.take(c_drop.child_id()),
            d.take(c_keep.child_id()),
        );
        c_drop.cancel();
        c_drop.cancel();
        drop(c_drop);
        assert!(
            e_drop.cancel.is_cancelled()
                && !e_keep.cancel.is_cancelled()
                && !pf.load(Ordering::Acquire)
                && r.check_cancelled().is_ok()
        );
        assert_eq!(
            (
                d.cancel_calls.load(Ordering::Relaxed),
                d.cancelled.lock().unwrap().clone()
            ),
            (1, vec![drop_id])
        );
        e_keep.completer.complete(Ok("99".into()));
        assert_eq!(block_on(c_keep).unwrap(), 99);
        let c_down = r.spawn(WORK, 3);
        let e_down = d.take(c_down.child_id());
        pf.store(true, Ordering::Release);
        assert!(
            c_down.is_cancelled()
                && e_down.cancel.is_cancelled()
                && matches!(block_on(c_down), Err(AuthorError::Cancelled))
        );
    }

    #[test]
    fn children_next_completed_preserves_stable_slots_partial_and_fail_fast() {
        let (d, pf) = (ManualDisp::new(8), Arc::new(AtomicBool::new(false)));
        let mut h = host(Arc::clone(&d) as Arc<dyn ChildDispatcher>, Arc::clone(&pf));
        let mut r = Request::new(&mut h);
        let (c0, c1, c2, c3) = (
            r.spawn(WORK, 0),
            r.spawn(WORK, 1),
            r.spawn(WORK, 2),
            r.spawn(WORK, 3),
        );
        let (e0, e1, e2, e3) = (
            d.take(c0.child_id()),
            d.take(c1.child_id()),
            d.take(c2.child_id()),
            d.take(c3.child_id()),
        );
        let mut jobs = Children::from([c0, c1, c2, c3]);
        e3.completer.complete(Ok("300".into()));
        assert_eq!(block_on(jobs.next_completed()).unwrap().0, 3);
        e1.completer.complete(Err(AuthorError::ChildDispatch {
            code: "boom".into(),
            detail: "s1".into(),
        }));
        assert!(
            matches!(block_on(jobs.next_completed()).unwrap(), (1, Err(AuthorError::ChildDispatch { ref code, .. })) if code == "boom")
        );
        jobs.cancel_slot(0);
        assert!(
            e0.cancel.is_cancelled()
                && !e2.cancel.is_cancelled()
                && matches!(
                    block_on(jobs.next_completed()).unwrap(),
                    (0, Err(AuthorError::ChildCancelled { .. }))
                )
        );
        e2.completer.complete(Ok("200".into()));
        assert_eq!(block_on(jobs.next_completed()).unwrap().1.unwrap(), 200);
        assert!(block_on(jobs.next_completed()).is_none() && !pf.load(Ordering::Acquire));
        let (f0, f1, f2) = (r.spawn(WORK, 1), r.spawn(WORK, 2), r.spawn(WORK, 3));
        let (fe0, fe1, fe2) = (
            d.take(f0.child_id()),
            d.take(f1.child_id()),
            d.take(f2.child_id()),
        );
        let mut ff = Children::from_vec(vec![f0, f1, f2]);
        fe1.completer.complete(Err(AuthorError::ChildDispatch {
            code: "ff".into(),
            detail: "stop".into(),
        }));
        assert!(block_on(ff.next_completed()).unwrap().1.is_err());
        drop(ff);
        assert!(
            fe0.cancel.is_cancelled() && fe2.cancel.is_cancelled() && !pf.load(Ordering::Acquire)
        );
    }

    #[test]
    fn nested_a_to_b_no_deadlock_when_parent_releases_compute_permit() {
        struct GpuPermit {
            held: Mutex<bool>,
            cv: Condvar,
            releases: AtomicUsize,
        }
        impl GpuPermit {
            fn acquire(&self) {
                let mut g = self.held.lock().unwrap();
                while *g {
                    g = self.cv.wait(g).unwrap();
                }
                *g = true;
            }
            fn release(&self) {
                *self.held.lock().unwrap() = false;
                self.releases.fetch_add(1, Ordering::Relaxed);
                self.cv.notify_one();
            }
        }
        struct Hook(Arc<GpuPermit>);
        impl ChildWaitPermit for Hook {
            fn suspend_for_child_wait(&self) -> AuthorResult<PermitReleaseGuard> {
                self.0.release();
                let p = Arc::clone(&self.0);
                Ok(PermitReleaseGuard::new(move || p.acquire()))
            }
        }
        struct WorkerDisp {
            gpu: Arc<GpuPermit>,
            permit: Arc<dyn ChildWaitPermit>,
        }
        impl ChildDispatcher for WorkerDisp {
            fn submit(
                &self,
                id: u64,
                _: &str,
                _: &str,
                payload: String,
                cancel: CancelToken,
            ) -> AuthorResult<PendingChild> {
                let (p, c) = PendingChild::channel(id, cancel, || {});
                let gpu = Arc::clone(&self.gpu);
                std::thread::spawn(move || {
                    gpu.acquire();
                    let v: u32 = serde_json::from_str(&payload).unwrap();
                    gpu.release();
                    c.complete(Ok((v * 2).to_string()));
                });
                Ok(p)
            }
            fn wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
                Some(Arc::clone(&self.permit))
            }
        }
        let gpu = Arc::new(GpuPermit {
            held: Mutex::new(false),
            cv: Condvar::new(),
            releases: AtomicUsize::new(0),
        });
        let permit: Arc<dyn ChildWaitPermit> = Arc::new(Hook(Arc::clone(&gpu)));
        let disp: Arc<dyn ChildDispatcher> = Arc::new(WorkerDisp {
            gpu: Arc::clone(&gpu),
            permit: Arc::clone(&permit),
        });
        gpu.acquire();
        let mut h = host(disp, Arc::new(AtomicBool::new(false))).with_wait_permit(permit);
        assert_eq!(block_on(Request::new(&mut h).spawn(WORK, 21)).unwrap(), 42);
        assert!(*gpu.held.lock().unwrap() && gpu.releases.load(Ordering::Relaxed) >= 2);
        gpu.release();
    }
}
