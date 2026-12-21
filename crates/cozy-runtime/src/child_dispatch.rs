//! Nonblocking `executor-api` IPC [`strassen::author::ChildDispatcher`] (`cr-434` §8, `cl-1449`),
//! sharing `Engine::calls::Calls::seam` with Wasm packages.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use executor_api::Answer;
use serde_json::{Value, json};
use strassen::author::{
    AuthorError, AuthorResult, CancelToken, ChildDispatcher, ChildWaitPermit, PendingChild,
    PermitReleaseGuard,
};

use crate::model_need::{AnswerDemux, FrameSink};

/// Default bounded in-flight child call ceiling per `cozy-runtime` IPC session.
pub const DEFAULT_IPC_MAX_IN_FLIGHT_CHILDREN: usize = 64;
const CHILD_POLL_SLEEP: Duration = Duration::from_millis(20);

/// Parent wait-permit hook forwarding `Request::GpuRelease` to `Engine::calls` while suspended.
pub struct IpcGpuReleasePermit { sink: Arc<dyn FrameSink>, demux: Arc<AnswerDemux>, request_seq: Arc<AtomicU64> }
impl IpcGpuReleasePermit {
    pub(crate) fn new(sink: Arc<dyn FrameSink>, demux: Arc<AnswerDemux>, request_seq: Arc<AtomicU64>) -> Self { Self { sink, demux, request_seq } }
}
impl ChildWaitPermit for IpcGpuReleasePermit {
    fn suspend_for_child_wait(&self) -> PermitReleaseGuard {
        let seq = self.request_seq.fetch_add(1, Ordering::Relaxed);
        let _discard = self.demux.register(seq);
        let _ = self.sink.send_frame(&json!({ "event": "request", "seq": seq, "kind": "gpu_release" }));
        PermitReleaseGuard::noop()
    }
}

struct InFlightGuard(Arc<AtomicUsize>);
impl Drop for InFlightGuard { fn drop(&mut self) { self.0.fetch_sub(1, Ordering::AcqRel); } }

/// Asynchronous [`ChildDispatcher`] bridging `cozy-runtime` to `Engine::calls` over split IPC.
pub struct IpcChildDispatcher {
    sink: Arc<dyn FrameSink>, demux: Arc<AnswerDemux>, request_seq: Arc<AtomicU64>,
    max_in_flight: usize, in_flight: Arc<AtomicUsize>, wait_permit: Option<Arc<dyn ChildWaitPermit>>,
}
impl IpcChildDispatcher {
    pub(crate) fn new(sink: Arc<dyn FrameSink>, demux: Arc<AnswerDemux>, request_seq: Arc<AtomicU64>) -> Self {
        Self { sink, demux, request_seq, max_in_flight: DEFAULT_IPC_MAX_IN_FLIGHT_CHILDREN, in_flight: Arc::new(AtomicUsize::new(0)), wait_permit: None }
    }
    pub fn with_max_in_flight(mut self, max: usize) -> Self { self.max_in_flight = max.max(1); self }
    pub fn with_wait_permit(mut self, permit: Arc<dyn ChildWaitPermit>) -> Self { self.wait_permit = Some(permit); self }
    fn try_reserve_slot(&self) -> AuthorResult<InFlightGuard> {
        let mut cur = self.in_flight.load(Ordering::Acquire);
        loop {
            if cur >= self.max_in_flight { return Err(AuthorError::ChildQueueFull { capacity: self.max_in_flight }); }
            match self.in_flight.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(InFlightGuard(Arc::clone(&self.in_flight))),
                Err(next) => cur = next,
            }
        }
    }
}

fn dispatch_err(code: impl Into<String>, detail: impl Into<String>) -> AuthorError {
    AuthorError::ChildDispatch { code: code.into(), detail: detail.into() }
}
fn send_cancel_once(sent: &AtomicBool, sink: &dyn FrameSink, demux: &AnswerDemux, seq: &AtomicU64, call_index: u64) {
    if sent.swap(true, Ordering::AcqRel) { return; }
    let cseq = seq.fetch_add(1, Ordering::Relaxed);
    let _discard = demux.register(cseq);
    let _ = sink.send_frame(&json!({ "event": "request", "seq": cseq, "kind": "child_cancel", "call_index": call_index }));
}
fn wrap_serving_payload(payload_json: &str) -> AuthorResult<String> {
    let parsed: Value = serde_json::from_str(payload_json).map_err(|e| AuthorError::ChildSerialization(e.to_string()))?;
    let env = match parsed {
        Value::Object(ref m) if m.get("payload").is_some_and(Value::is_object) => parsed,
        Value::Object(_) => json!({ "payload": parsed, "models": {} }),
        other => json!({ "payload": { "input": other }, "models": {} }),
    };
    serde_json::to_string(&env).map_err(|e| AuthorError::ChildSerialization(e.to_string()))
}
fn classify_answer(ans: Answer) -> Option<AuthorResult<String>> {
    if !ans.ok {
        return Some(Err(if ans.code == "child_canceled" { AuthorError::Cancelled } else {
            dispatch_err(if ans.code.is_empty() { "child_call_failed".into() } else { ans.code }, ans.detail)
        }));
    }
    match ans.state.as_str() {
        "completed" | "succeeded" => Some(Ok(if ans.result.is_empty() { "null".into() } else { ans.result })),
        "canceled" | "cancelled" => Some(Err(AuthorError::Cancelled)),
        "failed" | "refused" => Some(Err(dispatch_err(if ans.code.is_empty() { ans.state } else { ans.code }, ans.detail))),
        _ => None,
    }
}

impl ChildDispatcher for IpcChildDispatcher {
    fn submit(&self, call_index: u64, op_module: &str, op_export: &str, payload_json: String, child_cancel: CancelToken) -> AuthorResult<PendingChild> {
        if child_cancel.is_cancelled() { return Err(AuthorError::Cancelled); }
        let slot_guard = self.try_reserve_slot()?;
        let serving_payload = wrap_serving_payload(&payload_json)?;
        let seq = self.request_seq.fetch_add(1, Ordering::Relaxed);
        let first_rx = self.demux.register(seq).ok_or_else(|| dispatch_err("ipc_closed", "IPC demux closed"))?;
        let frame = json!({ "event": "request", "seq": seq, "kind": "child_call", "call_index": call_index,
            "module": op_module, "export": op_export, "payload": serving_payload, "progress_label": format!("{op_module}:{op_export}") });
        if let Err(err) = self.sink.send_frame(&frame) { self.demux.cancel_waiter(seq); return Err(dispatch_err("ipc_write_failed", err.to_string())); }

        let (active_seq, cancel_sent) = (Arc::new(AtomicU64::new(seq)), Arc::new(AtomicBool::new(false)));
        let (cs, cd, cr, ca, cf) = (Arc::clone(&self.sink), Arc::clone(&self.demux), Arc::clone(&self.request_seq), Arc::clone(&active_seq), Arc::clone(&cancel_sent));
        let (pending, completer) = PendingChild::channel(call_index, child_cancel.clone(), move || {
            send_cancel_once(&cf, &*cs, &cd, &cr, call_index);
            cd.cancel_waiter(ca.load(Ordering::Acquire));
        });

        let (sink, demux, request_seq) = (Arc::clone(&self.sink), Arc::clone(&self.demux), Arc::clone(&self.request_seq));
        std::thread::Builder::new().name(format!("child-ipc-{call_index}")).spawn(move || {
            let _guard = slot_guard;
            let mut rx = first_rx;
            loop {
                let Ok(ans) = rx.recv() else {
                    completer.complete(Err(if child_cancel.is_cancelled() { AuthorError::Cancelled } else { dispatch_err("ipc_closed", "IPC channel closed") }));
                    return;
                };
                if let Some(outcome) = classify_answer(ans) { completer.complete(outcome); return; }
                for step in 0..2 {
                    if child_cancel.is_cancelled() { send_cancel_once(&cancel_sent, &*sink, &demux, &request_seq, call_index); completer.complete(Err(AuthorError::Cancelled)); return; }
                    if step == 0 { std::thread::sleep(CHILD_POLL_SLEEP); }
                }
                let pseq = request_seq.fetch_add(1, Ordering::Relaxed);
                let Some(next_rx) = demux.register(pseq) else { completer.complete(Err(dispatch_err("ipc_closed", "IPC demux closed"))); return; };
                active_seq.store(pseq, Ordering::Release);
                if let Err(err) = sink.send_frame(&json!({ "event": "request", "seq": pseq, "kind": "child_poll", "call_index": call_index })) {
                    demux.cancel_waiter(pseq);
                    completer.complete(Err(dispatch_err("ipc_write_failed", err.to_string())));
                    return;
                }
                rx = next_rx;
            }
        }).map_err(|e| { self.demux.cancel_waiter(seq); dispatch_err("child_watcher_spawn_failed", e.to_string()) })?;
        Ok(pending)
    }
    fn wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> { self.wait_permit.clone() }
}
