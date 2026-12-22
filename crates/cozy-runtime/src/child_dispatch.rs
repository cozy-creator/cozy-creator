//! Nonblocking `executor-api` IPC [`strassen::author::ChildDispatcher`] (`cr-434` §8, `cl-1449`),
//! sharing `Engine::calls::Calls::seam` with Wasm packages.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use executor_api::{Answer, ByteGrant};
use serde_json::{Value, json};
use strassen::author::{
    AuthorError, AuthorResult, CancelToken, ChildByteGrant, ChildDispatcher, ChildWaitPermit,
    PendingChild, PermitReleaseGuard,
};

use crate::model_need::{AnswerDemux, FrameSink};

/// Default bounded in-flight child call ceiling per `cozy-runtime` IPC session.
pub const DEFAULT_IPC_MAX_IN_FLIGHT_CHILDREN: usize = 64;
/// Explicit internal envelope marker distinguishing pre-wrapped serving envelopes from arbitrary
/// typed operation inputs that happen to contain a `"payload"` field (`review-5400-author` S9).
pub const SERVING_ENVELOPE_MARKER: &str = "__cozy_serving_envelope__";
const CHILD_POLL_SLEEP: Duration = Duration::from_millis(20);

/// Parsed engine acknowledgment of `Request::GpuRelease` (`cr-444` Spec #5 / `review-5400-author` S4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuReleaseResponse {
    /// Engine released the parent's GPU lane/grant; pass `grant_token` back on `gpu_reacquire`.
    Released { grant_token: String },
    /// Engine explicitly confirmed this parent holds no GPU grant (deviceless / workflow-only).
    NoGrantHeld,
    /// Engine refused GPU release or returned an error/unrecognized state.
    Refused { reason: String },
}

/// Parse an engine [`Answer`] to `kind = "gpu_release"` without ever discarding failures.
pub fn parse_gpu_release_answer(ans: Answer) -> GpuReleaseResponse {
    if !ans.ok {
        let reason = if ans.detail.is_empty() {
            if ans.code.is_empty() {
                "gpu_release_refused".to_owned()
            } else {
                ans.code
            }
        } else if ans.code.is_empty() {
            ans.detail
        } else {
            format!("{}: {}", ans.code, ans.detail)
        };
        return GpuReleaseResponse::Refused { reason };
    }
    match ans.state.as_str() {
        "released" => {
            if ans.result.is_empty() {
                GpuReleaseResponse::Refused {
                    reason: "engine replied state=released without grant_token".to_owned(),
                }
            } else {
                GpuReleaseResponse::Released {
                    grant_token: ans.result,
                }
            }
        }
        "no_grant_held" => GpuReleaseResponse::NoGrantHeld,
        other => GpuReleaseResponse::Refused {
            reason: format!("unexpected gpu_release state '{other}'"),
        },
    }
}

/// Parent wait-permit hook forwarding `Request::GpuRelease` to `Engine::calls` while suspended,
/// refusing loudly if the engine refuses or IPC fails, and sending `Request::GpuReacquire` on drop.
pub struct IpcGpuReleasePermit {
    sink: Arc<dyn FrameSink>,
    demux: Arc<AnswerDemux>,
    request_seq: Arc<AtomicU64>,
}

impl IpcGpuReleasePermit {
    pub(crate) fn new(
        sink: Arc<dyn FrameSink>,
        demux: Arc<AnswerDemux>,
        request_seq: Arc<AtomicU64>,
    ) -> Self {
        Self {
            sink,
            demux,
            request_seq,
        }
    }
}

impl ChildWaitPermit for IpcGpuReleasePermit {
    fn suspend_for_child_wait(&self) -> AuthorResult<PermitReleaseGuard> {
        let seq = self.request_seq.fetch_add(1, Ordering::Relaxed);
        let rx = self.demux.register(seq).ok_or_else(|| {
            AuthorError::ResourceExhausted(
                "cannot suspend GPU parent for child wait: IPC demux closed".to_owned(),
            )
        })?;
        if let Err(err) = self
            .sink
            .send_frame(&json!({ "event": "request", "seq": seq, "kind": "gpu_release" }))
        {
            self.demux.cancel_waiter(seq);
            return Err(AuthorError::ResourceExhausted(format!(
                "gpu_release IPC send failed: {err}"
            )));
        }
        let ans = rx.recv().map_err(|_| {
            AuthorError::ResourceExhausted(
                "gpu_release IPC channel closed before engine acknowledged release".to_owned(),
            )
        })?;
        match parse_gpu_release_answer(ans) {
            GpuReleaseResponse::NoGrantHeld => Ok(PermitReleaseGuard::noop()),
            GpuReleaseResponse::Released { grant_token } => {
                let sink = Arc::clone(&self.sink);
                let demux = Arc::clone(&self.demux);
                let request_seq = Arc::clone(&self.request_seq);
                Ok(PermitReleaseGuard::new(move || {
                    let rseq = request_seq.fetch_add(1, Ordering::Relaxed);
                    let rx = demux.register(rseq);
                    if sink
                        .send_frame(&json!({
                            "event": "request",
                            "seq": rseq,
                            "kind": "gpu_reacquire",
                            "grant_token": grant_token,
                        }))
                        .is_err()
                    {
                        demux.cancel_waiter(rseq);
                        return;
                    }
                    if let Some(rx) = rx {
                        let _ = rx.recv();
                    }
                }))
            }
            GpuReleaseResponse::Refused { reason } => {
                if reason.contains("multi-GPU") || reason.contains("unsupported") {
                    Err(AuthorError::Unsupported {
                        op: "gpu_release".into(),
                        detail: reason,
                    })
                } else {
                    Err(AuthorError::ResourceExhausted(reason))
                }
            }
        }
    }
}

struct InFlightGuard(Arc<AtomicUsize>);
impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Asynchronous [`ChildDispatcher`] bridging `cozy-runtime` to `Engine::calls` over split IPC.
pub struct IpcChildDispatcher {
    sink: Arc<dyn FrameSink>,
    demux: Arc<AnswerDemux>,
    request_seq: Arc<AtomicU64>,
    next_call_index: Arc<AtomicU64>,
    max_in_flight: usize,
    in_flight: Arc<AtomicUsize>,
    wait_permit: Option<Arc<dyn ChildWaitPermit>>,
}

impl IpcChildDispatcher {
    pub(crate) fn new(
        sink: Arc<dyn FrameSink>,
        demux: Arc<AnswerDemux>,
        request_seq: Arc<AtomicU64>,
    ) -> Self {
        Self {
            sink,
            demux,
            request_seq,
            next_call_index: Arc::new(AtomicU64::new(0)),
            max_in_flight: DEFAULT_IPC_MAX_IN_FLIGHT_CHILDREN,
            in_flight: Arc::new(AtomicUsize::new(0)),
            wait_permit: None,
        }
    }

    pub fn with_max_in_flight(mut self, max: usize) -> Self {
        self.max_in_flight = max.max(1);
        self
    }

    pub fn with_wait_permit(mut self, permit: Arc<dyn ChildWaitPermit>) -> Self {
        self.wait_permit = Some(permit);
        self
    }

    fn try_reserve_slot(&self) -> AuthorResult<InFlightGuard> {
        let mut cur = self.in_flight.load(Ordering::Acquire);
        loop {
            if cur >= self.max_in_flight {
                return Err(AuthorError::ChildQueueFull {
                    capacity: self.max_in_flight,
                });
            }
            match self.in_flight.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(InFlightGuard(Arc::clone(&self.in_flight))),
                Err(next) => cur = next,
            }
        }
    }
}

fn dispatch_err(code: impl Into<String>, detail: impl Into<String>) -> AuthorError {
    AuthorError::ChildDispatch {
        code: code.into(),
        detail: detail.into(),
    }
}

fn cancel_err_for(call_index: u64, child_cancel: &CancelToken) -> AuthorError {
    if child_cancel.is_parent_cancelled() {
        AuthorError::Cancelled
    } else {
        AuthorError::ChildCancelled { call_index }
    }
}

fn send_cancel_once(
    sent: &AtomicBool,
    sink: &dyn FrameSink,
    demux: &AnswerDemux,
    seq: &AtomicU64,
    call_index: u64,
) {
    if sent.swap(true, Ordering::AcqRel) {
        return;
    }
    let cseq = seq.fetch_add(1, Ordering::Relaxed);
    let _discard = demux.register(cseq);
    let _ = sink.send_frame(&json!({
        "event": "request",
        "seq": cseq,
        "kind": "child_cancel",
        "call_index": call_index
    }));
}

fn wrap_serving_payload(payload_json: &str) -> AuthorResult<String> {
    let parsed: Value = serde_json::from_str(payload_json)
        .map_err(|e| AuthorError::ChildSerialization(e.to_string()))?;
    let env = match parsed {
        Value::Object(mut m)
            if m.get(SERVING_ENVELOPE_MARKER)
                .and_then(Value::as_bool)
                .unwrap_or(false) =>
        {
            m.remove(SERVING_ENVELOPE_MARKER);
            Value::Object(m)
        }
        Value::Object(_) => json!({ "payload": parsed, "models": {} }),
        other => json!({ "payload": { "input": other }, "models": {} }),
    };
    serde_json::to_string(&env).map_err(|e| AuthorError::ChildSerialization(e.to_string()))
}

fn map_byte_grants(grants: Vec<ByteGrant>) -> Vec<ChildByteGrant> {
    grants
        .into_iter()
        .map(|g| ChildByteGrant {
            output_id: g.output_id,
            kind: g.kind,
            digest: g.digest,
            local: g.local.to_string_lossy().into_owned(),
            length: g.length,
            content_bytes: g.content_bytes,
            media_type: g.media_type,
        })
        .collect()
}

fn classify_answer(
    ans: Answer,
    call_index: u64,
    child_cancel: &CancelToken,
) -> Option<(AuthorResult<String>, Vec<ChildByteGrant>)> {
    let grants = map_byte_grants(ans.byte_grants);
    if !ans.ok {
        let err = if ans.code == "child_canceled" {
            cancel_err_for(call_index, child_cancel)
        } else {
            dispatch_err(
                if ans.code.is_empty() {
                    "child_call_failed".into()
                } else {
                    ans.code
                },
                ans.detail,
            )
        };
        return Some((Err(err), grants));
    }
    match ans.state.as_str() {
        "completed" | "succeeded" => Some((
            Ok(if ans.result.is_empty() {
                "null".into()
            } else {
                ans.result
            }),
            grants,
        )),
        "canceled" | "cancelled" => Some((Err(cancel_err_for(call_index, child_cancel)), grants)),
        "failed" | "refused" => Some((
            Err(dispatch_err(
                if ans.code.is_empty() {
                    ans.state
                } else {
                    ans.code
                },
                ans.detail,
            )),
            grants,
        )),
        _ => None,
    }
}

impl ChildDispatcher for IpcChildDispatcher {
    fn submit(
        &self,
        call_index: u64,
        op_module: &str,
        op_export: &str,
        payload_json: String,
        child_cancel: CancelToken,
    ) -> AuthorResult<PendingChild> {
        if child_cancel.is_cancelled() {
            return Err(cancel_err_for(call_index, &child_cancel));
        }
        let slot_guard = self.try_reserve_slot()?;
        let serving_payload = wrap_serving_payload(&payload_json)?;
        let seq = self.request_seq.fetch_add(1, Ordering::Relaxed);
        let first_rx = self
            .demux
            .register(seq)
            .ok_or_else(|| dispatch_err("ipc_closed", "IPC demux closed"))?;
        let frame = json!({
            "event": "request",
            "seq": seq,
            "kind": "child_call",
            "call_index": call_index,
            "module": op_module,
            "export": op_export,
            "payload": serving_payload,
            "progress_label": format!("{op_module}:{op_export}")
        });
        if let Err(err) = self.sink.send_frame(&frame) {
            self.demux.cancel_waiter(seq);
            return Err(dispatch_err("ipc_write_failed", err.to_string()));
        }

        let (active_seq, cancel_sent) = (
            Arc::new(AtomicU64::new(seq)),
            Arc::new(AtomicBool::new(false)),
        );
        let (cs, cd, cr, ca, cf) = (
            Arc::clone(&self.sink),
            Arc::clone(&self.demux),
            Arc::clone(&self.request_seq),
            Arc::clone(&active_seq),
            Arc::clone(&cancel_sent),
        );
        let (pending, completer) = PendingChild::channel(call_index, child_cancel.clone(), move || {
            send_cancel_once(&cf, &*cs, &cd, &cr, call_index);
            cd.cancel_waiter(ca.load(Ordering::Acquire));
        });

        let (sink, demux, request_seq, cancel_sent_w) = (
            Arc::clone(&self.sink),
            Arc::clone(&self.demux),
            Arc::clone(&self.request_seq),
            Arc::clone(&cancel_sent),
        );
        let spawn_res = std::thread::Builder::new()
            .name(format!("child-ipc-{call_index}"))
            .spawn(move || {
                let _guard = slot_guard;
                let mut rx = first_rx;
                loop {
                    let Ok(ans) = rx.recv() else {
                        let err = if child_cancel.is_cancelled() {
                            cancel_err_for(call_index, &child_cancel)
                        } else {
                            dispatch_err("ipc_closed", "IPC channel closed")
                        };
                        completer.complete(Err(err));
                        return;
                    };
                    if let Some((outcome, grants)) =
                        classify_answer(ans, call_index, &child_cancel)
                    {
                        completer.complete_with_grants(outcome, grants);
                        return;
                    }
                    for step in 0..2 {
                        if child_cancel.is_cancelled() {
                            send_cancel_once(
                                &cancel_sent_w,
                                &*sink,
                                &demux,
                                &request_seq,
                                call_index,
                            );
                            completer.complete(Err(cancel_err_for(call_index, &child_cancel)));
                            return;
                        }
                        if step == 0 {
                            std::thread::sleep(CHILD_POLL_SLEEP);
                        }
                    }
                    let pseq = request_seq.fetch_add(1, Ordering::Relaxed);
                    let Some(next_rx) = demux.register(pseq) else {
                        completer.complete(Err(dispatch_err("ipc_closed", "IPC demux closed")));
                        return;
                    };
                    active_seq.store(pseq, Ordering::Release);
                    if let Err(err) = sink.send_frame(&json!({
                        "event": "request",
                        "seq": pseq,
                        "kind": "child_poll",
                        "call_index": call_index
                    })) {
                        demux.cancel_waiter(pseq);
                        completer.complete(Err(dispatch_err("ipc_write_failed", err.to_string())));
                        return;
                    }
                    rx = next_rx;
                }
            });
        if let Err(e) = spawn_res {
            // `child_call` was already transmitted; cancel it cleanly so no orphan child remains.
            send_cancel_once(
                &cancel_sent,
                &*self.sink,
                &self.demux,
                &self.request_seq,
                call_index,
            );
            self.demux.cancel_waiter(seq);
            return Err(dispatch_err("child_watcher_spawn_failed", e.to_string()));
        }
        Ok(pending)
    }

    fn wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
        self.wait_permit.clone()
    }

    fn next_call_index(&self) -> Option<u64> {
        Some(self.next_call_index.fetch_add(1, Ordering::Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Mutex;

    use super::*;

    struct MockSink {
        frames: Mutex<Vec<Value>>,
        demux: Arc<AnswerDemux>,
        responder: Mutex<Box<dyn FnMut(&Value) -> Option<Answer> + Send>>,
        fail_send: AtomicBool,
    }

    impl MockSink {
        fn new(
            demux: Arc<AnswerDemux>,
            responder: impl FnMut(&Value) -> Option<Answer> + Send + 'static,
        ) -> Arc<Self> {
            Arc::new(Self {
                frames: Mutex::new(Vec::new()),
                demux,
                responder: Mutex::new(Box::new(responder)),
                fail_send: AtomicBool::new(false),
            })
        }
    }

    impl FrameSink for MockSink {
        fn send_frame(&self, frame: &Value) -> std::io::Result<()> {
            if self.fail_send.load(Ordering::Acquire) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "mock send failed",
                ));
            }
            self.frames.lock().unwrap().push(frame.clone());
            if let Some(ans) = (self.responder.lock().unwrap())(frame) {
                self.demux.deliver(ans);
            }
            Ok(())
        }
    }

    #[test]
    fn gpu_release_permit_handles_released_reacquire_no_grant_held_refused_and_ipc_error() {
        // 1. Released -> guard drops -> sends gpu_reacquire with grant_token.
        let demux = Arc::new(AnswerDemux::new(None));
        let seq = Arc::new(AtomicU64::new(1));
        let sink = MockSink::new(Arc::clone(&demux), |frame| {
            let s = frame["seq"].as_u64().unwrap();
            match frame["kind"].as_str().unwrap() {
                "gpu_release" => {
                    let mut a = Answer::ok(s);
                    a.state = "released".into();
                    a.result = "gpu-grant-42".into();
                    Some(a)
                }
                "gpu_reacquire" => {
                    assert_eq!(frame["grant_token"].as_str(), Some("gpu-grant-42"));
                    let mut a = Answer::ok(s);
                    a.state = "reacquired".into();
                    a.result = "gpu-grant-42".into();
                    Some(a)
                }
                _ => None,
            }
        });
        let permit = IpcGpuReleasePermit::new(
            Arc::clone(&sink) as Arc<dyn FrameSink>,
            Arc::clone(&demux),
            Arc::clone(&seq),
        );
        let guard = permit
            .suspend_for_child_wait()
            .expect("released grant must return guard");
        assert_eq!(sink.frames.lock().unwrap().len(), 1);
        drop(guard);
        let sent = sink.frames.lock().unwrap();
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[0]["kind"], "gpu_release");
        assert_eq!(sent[1]["kind"], "gpu_reacquire");
        assert_eq!(sent[1]["grant_token"], "gpu-grant-42");

        // 2. NoGrantHeld -> explicitly acknowledged Ok(noop), zero reacquire frame on drop.
        let demux2 = Arc::new(AnswerDemux::new(None));
        let sink2 = MockSink::new(Arc::clone(&demux2), |frame| {
            let mut a = Answer::ok(frame["seq"].as_u64().unwrap());
            a.state = "no_grant_held".into();
            Some(a)
        });
        let permit2 = IpcGpuReleasePermit::new(
            Arc::clone(&sink2) as Arc<dyn FrameSink>,
            Arc::clone(&demux2),
            Arc::new(AtomicU64::new(1)),
        );
        let g2 = permit2
            .suspend_for_child_wait()
            .expect("no_grant_held must succeed");
        drop(g2);
        assert_eq!(sink2.frames.lock().unwrap().len(), 1);

        // 3. Refused -> typed error (NEVER silent noop!).
        let demux3 = Arc::new(AnswerDemux::new(None));
        let sink3 = MockSink::new(Arc::clone(&demux3), |frame| {
            Some(Answer::refused(
                frame["seq"].as_u64().unwrap(),
                "gpu_release_refused",
                "multi-GPU gang parent cannot release a single rank",
            ))
        });
        let permit3 = IpcGpuReleasePermit::new(
            Arc::clone(&sink3) as Arc<dyn FrameSink>,
            Arc::clone(&demux3),
            Arc::new(AtomicU64::new(1)),
        );
        let err3 = permit3
            .suspend_for_child_wait()
            .expect_err("refused release must error loudly");
        assert!(
            matches!(err3, AuthorError::Unsupported { .. }),
            "got {err3:?}"
        );

        // 4. IPC send error -> typed ResourceExhausted error.
        sink3.fail_send.store(true, Ordering::Release);
        let err4 = permit3
            .suspend_for_child_wait()
            .expect_err("send failure must error loudly");
        assert!(
            matches!(err4, AuthorError::ResourceExhausted(_)),
            "got {err4:?}"
        );
    }

    #[test]
    fn wrap_serving_payload_preserves_sibling_fields_next_to_payload() {
        // An ordinary typed Operation input containing a "payload" object AND sibling fields MUST
        // be wrapped rather than mistaken for a pre-wrapped serving envelope!
        let input = r#"{"payload":{"x":1},"seed":42,"steps":8}"#;
        let wrapped = wrap_serving_payload(input).unwrap();
        let v: Value = serde_json::from_str(&wrapped).unwrap();
        assert_eq!(v["payload"]["seed"], 42);
        assert_eq!(v["payload"]["steps"], 8);
        assert_eq!(v["payload"]["payload"]["x"], 1);

        // Explicit internal marker unwraps once cleanly.
        let pre = format!(
            r#"{{"{SERVING_ENVELOPE_MARKER}":true,"payload":{{"a":2}},"models":{{}}}}"#
        );
        let unwrapped = wrap_serving_payload(&pre).unwrap();
        let v2: Value = serde_json::from_str(&unwrapped).unwrap();
        assert_eq!(v2["payload"]["a"], 2);
        assert!(v2.get(SERVING_ENVELOPE_MARKER).is_none());
    }

    #[test]
    fn classify_answer_preserves_byte_grants_and_distinguishes_child_cancel() {
        let parent = CancelToken::new();
        let child = parent.child();
        let mut ans = Answer::ok(1);
        ans.state = "completed".into();
        ans.result = r#"{"ok":true}"#.into();
        ans.byte_grants.push(ByteGrant {
            output_id: "img-0".into(),
            kind: "artifact".into(),
            digest: "sha256:abc".into(),
            local: PathBuf::from("/tmp/img.png"),
            length: 4096,
            content_bytes: 4096,
            media_type: "image/png".into(),
        });
        let (res, grants) = classify_answer(ans, 7, &child).unwrap();
        assert_eq!(res.unwrap(), r#"{"ok":true}"#);
        assert_eq!(grants.len(), 1);
        assert_eq!(grants[0].output_id, "img-0");
        assert_eq!(grants[0].media_type, "image/png");

        // Child-only cancel -> ChildCancelled { call_index: 7 }, NOT parent Cancelled.
        let mut canceled_ans = Answer::ok(2);
        canceled_ans.state = "canceled".into();
        let (cres, _) = classify_answer(canceled_ans, 7, &child).unwrap();
        assert!(matches!(cres, Err(AuthorError::ChildCancelled { call_index: 7 })));

        // Parent cancel -> AuthorError::Cancelled.
        parent.cancel();
        let mut pcanceled = Answer::ok(3);
        pcanceled.state = "canceled".into();
        let (pres, _) = classify_answer(pcanceled, 7, &child).unwrap();
        assert!(matches!(pres, Err(AuthorError::Cancelled)));
    }
}
