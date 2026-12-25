//! Nonblocking `executor-api` IPC [`strassen::author::ChildDispatcher`] (`cr-434` §8, `cl-1449`),
//! sharing `Engine::calls::Calls::seam` with Wasm packages.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use base64::Engine as _;
use executor_api::{Answer, ByteGrant};
use platform::shm::SharedSlabRo;
use serde_json::{Value, json};
use strassen::author::{
    AuthorError, AuthorResult, CancelToken, ChildByteGrant, ChildDispatcher, ChildEvent,
    ChildGrantBytes, ChildWaitPermit, PendingChild, PermitReleaseGuard,
};

use crate::model_need::{AnswerDemux, DeliveredAnswer, FrameSink, sink_of_request};

/// Default bounded in-flight child call ceiling per `cozy-runtime` IPC session.
pub const DEFAULT_IPC_MAX_IN_FLIGHT_CHILDREN: usize = 64;
/// Explicit internal envelope marker distinguishing pre-wrapped serving envelopes from arbitrary
/// typed operation inputs that happen to contain a `"payload"` field (`review-5400-author` S9).
pub const SERVING_ENVELOPE_MARKER: &str = "__cozy_serving_envelope__";
/// Optional saved-file list carried inside a [`SERVING_ENVELOPE_MARKER`] envelope and lifted onto
/// `executor_api::ChildCall.saved` so weightless parents can pass derived files to child calls.
pub const SERVING_SAVED_KEY: &str = "__cozy_saved__";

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

/// Parse an engine [`Answer`] to `kind = "gpu_reacquire"` without discarding refusals
/// (`review-5400-delta` A15).
pub fn parse_gpu_reacquire_answer(ans: Answer) -> Result<(), String> {
    if !ans.ok {
        let reason = if ans.detail.is_empty() {
            if ans.code.is_empty() {
                "gpu_reacquire_refused".to_owned()
            } else {
                ans.code
            }
        } else if ans.code.is_empty() {
            ans.detail
        } else {
            format!("{}: {}", ans.code, ans.detail)
        };
        return Err(reason);
    }
    match ans.state.as_str() {
        "reacquired" | "no_grant_held" => Ok(()),
        other => Err(format!("unexpected gpu_reacquire state '{other}'")),
    }
}

#[derive(Default)]
struct ActiveSuspension {
    waiters: usize,
    deferred_reacquire: bool,
    grant_token: Option<String>,
}

/// Parent wait-permit hook forwarding `Request::GpuRelease` to `Engine::calls` while suspended,
/// reference-counting concurrent child waiters (`review-5400-delta` A2), refusing loudly if the
/// engine refuses or IPC fails, sending `Request::GpuReacquire` ONLY when the last waiter drops,
/// and poisoning the permit if `gpu_reacquire` fails (`review-5400-delta` A15).
pub struct IpcGpuReleasePermit {
    sink: Arc<dyn FrameSink>,
    demux: Arc<AnswerDemux>,
    request_seq: Arc<AtomicU64>,
    active: Arc<Mutex<ActiveSuspension>>,
    reacquire_error: Arc<Mutex<Option<String>>>,
    on_before_release: Option<Arc<dyn Fn() -> Result<(), String> + Send + Sync>>,
    on_after_reacquire: Option<Arc<dyn Fn() -> Result<(), String> + Send + Sync>>,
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
            active: Arc::new(Mutex::new(ActiveSuspension::default())),
            reacquire_error: Arc::new(Mutex::new(None)),
            on_before_release: None,
            on_after_reacquire: None,
        }
    }

    /// Attach optional worker-side GPU drain (before sending `gpu_release`) and health-check
    /// (after `gpu_reacquire` succeeds) hooks (`cr-434` Item 5).
    pub(crate) fn with_hooks(
        mut self,
        on_before_release: Arc<dyn Fn() -> Result<(), String> + Send + Sync>,
        on_after_reacquire: Arc<dyn Fn() -> Result<(), String> + Send + Sync>,
    ) -> Self {
        self.on_before_release = Some(on_before_release);
        self.on_after_reacquire = Some(on_after_reacquire);
        self
    }

    /// The permit of `request_id` alone, whose grant it releases and takes back.
    fn of_request(&self, request_id: &str) -> Self {
        Self {
            sink: sink_of_request(&self.sink, request_id),
            demux: Arc::clone(&self.demux),
            request_seq: Arc::clone(&self.request_seq),
            active: Arc::default(),
            reacquire_error: Arc::clone(&self.reacquire_error),
            on_before_release: self.on_before_release.clone(),
            on_after_reacquire: self.on_after_reacquire.clone(),
        }
    }

    fn record_reacquire_failure(slot: &Mutex<Option<String>>, reason: String) {
        let mut g = slot.lock().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            *g = Some(reason);
        }
    }

    fn release_locked(&self, active: &mut ActiveSuspension) -> AuthorResult<()> {
        if active.waiters > 0 || active.deferred_reacquire {
            return Ok(());
        }
        if let Some(ref before_release) = self.on_before_release {
            if let Err(reason) = before_release() {
                return Err(AuthorError::ResourceExhausted(format!(
                    "gpu_release pre-drain failed: {reason}"
                )));
            }
        }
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
        let ans = rx
            .recv()
            .map_err(|_| {
                AuthorError::ResourceExhausted(
                    "gpu_release IPC channel closed before engine acknowledged release".to_owned(),
                )
            })?
            .into_answer();
        match parse_gpu_release_answer(ans) {
            GpuReleaseResponse::NoGrantHeld => {
                active.grant_token = None;
            }
            GpuReleaseResponse::Released { grant_token } => {
                active.grant_token = Some(grant_token);
            }
            GpuReleaseResponse::Refused { reason } => {
                if reason.contains("multi-GPU")
                    || reason.contains("unsupported")
                    || reason.contains("not yet supported")
                {
                    return Err(AuthorError::Unsupported {
                        op: "gpu_release".into(),
                        detail: reason,
                    });
                }
                return Err(AuthorError::ResourceExhausted(reason));
            }
        }
        Ok(())
    }

    fn reacquire_token(
        sink: &Arc<dyn FrameSink>,
        demux: &Arc<AnswerDemux>,
        request_seq: &Arc<AtomicU64>,
        reacquire_error: &Arc<Mutex<Option<String>>>,
        on_after_reacquire: Option<&Arc<dyn Fn() -> Result<(), String> + Send + Sync>>,
        grant_token: String,
    ) {
        let rseq = request_seq.fetch_add(1, Ordering::Relaxed);
        let Some(rx) = demux.register(rseq) else {
            Self::record_reacquire_failure(
                reacquire_error,
                "gpu_reacquire IPC demux closed".to_owned(),
            );
            return;
        };
        if let Err(err) = sink.send_frame(&json!({
            "event": "request",
            "seq": rseq,
            "kind": "gpu_reacquire",
            "grant_token": grant_token,
        })) {
            demux.cancel_waiter(rseq);
            Self::record_reacquire_failure(
                reacquire_error,
                format!("gpu_reacquire IPC send failed: {err}"),
            );
            return;
        }
        match rx.recv() {
            Ok(delivered) => {
                let ans = delivered.into_answer();
                if let Err(reason) = parse_gpu_reacquire_answer(ans) {
                    Self::record_reacquire_failure(reacquire_error, reason);
                } else if let Some(after_reacquire) = on_after_reacquire {
                    if let Err(reason) = after_reacquire() {
                        Self::record_reacquire_failure(reacquire_error, reason);
                    }
                }
            }
            Err(_) => {
                Self::record_reacquire_failure(
                    reacquire_error,
                    "gpu_reacquire IPC channel closed before engine acknowledged reacquire"
                        .to_owned(),
                );
            }
        }
    }
}

impl Drop for IpcGpuReleasePermit {
    fn drop(&mut self) {
        let _ = self.ensure_device_ready();
    }
}

impl ChildWaitPermit for IpcGpuReleasePermit {
    fn suspend_for_child_wait(&self) -> AuthorResult<PermitReleaseGuard> {
        if let Some(err) = self.reacquire_error() {
            return Err(err);
        }
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = self.reacquire_error() {
            return Err(err);
        }
        self.release_locked(&mut active)?;
        active.deferred_reacquire = false;
        if active.grant_token.is_none() {
            return Ok(PermitReleaseGuard::noop());
        }
        active.waiters = active.waiters.saturating_add(1);
        drop(active);

        let sink = Arc::clone(&self.sink);
        let demux = Arc::clone(&self.demux);
        let request_seq = Arc::clone(&self.request_seq);
        let active_arc = Arc::clone(&self.active);
        let reacquire_error = Arc::clone(&self.reacquire_error);
        let on_after_reacquire = self.on_after_reacquire.clone();
        Ok(PermitReleaseGuard::new(move || {
            let mut g = active_arc.lock().unwrap_or_else(|e| e.into_inner());
            g.waiters = g.waiters.saturating_sub(1);
            if g.waiters > 0 || g.deferred_reacquire {
                return;
            }
            let Some(grant_token) = g.grant_token.take() else {
                return;
            };
            Self::reacquire_token(
                &sink,
                &demux,
                &request_seq,
                &reacquire_error,
                on_after_reacquire.as_ref(),
                grant_token,
            );
        }))
    }

    fn suspend_until_device_access(&self) -> AuthorResult<()> {
        if let Some(err) = self.reacquire_error() {
            return Err(err);
        }
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = self.reacquire_error() {
            return Err(err);
        }
        self.release_locked(&mut active)?;
        active.deferred_reacquire = true;
        Ok(())
    }

    fn suspended(&self) -> bool {
        self.active.lock().unwrap_or_else(|e| e.into_inner()).grant_token.is_some()
    }

    fn resume_if_uncontended(&self) -> AuthorResult<bool> {
        {
            let mut g = self.active.lock().unwrap_or_else(|e| e.into_inner());
            if g.waiters > 0 && g.grant_token.is_some() {
                return self.reacquire_error().map_or(Ok(false), Err);
            }
            if g.deferred_reacquire && g.waiters == 0 {
                g.deferred_reacquire = false;
                if let Some(grant_token) = g.grant_token.take() {
                    Self::reacquire_token(
                        &self.sink,
                        &self.demux,
                        &self.request_seq,
                        &self.reacquire_error,
                        self.on_after_reacquire.as_ref(),
                        grant_token,
                    );
                }
            }
        }
        if let Some(err) = self.reacquire_error() {
            return Err(err);
        }
        Ok(true)
    }

    fn reacquire_error(&self) -> Option<AuthorError> {
        self.reacquire_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .map(|reason| {
                AuthorError::ResourceExhausted(format!(
                    "gpu_reacquire failed (parent grant poisoned): {reason}"
                ))
            })
    }
}

struct InFlightGuard(Arc<AtomicUsize>);
impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Asynchronous [`ChildDispatcher`] bridging `cozy-runtime` to `Engine::calls` over split IPC.
#[derive(Clone)]
pub struct IpcChildDispatcher {
    sink: Arc<dyn FrameSink>,
    demux: Arc<AnswerDemux>,
    request_seq: Arc<AtomicU64>,
    next_call_index: Arc<AtomicU64>,
    max_in_flight: usize,
    in_flight: Arc<AtomicUsize>,
    wait_permit: Option<Arc<IpcGpuReleasePermit>>,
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

    pub fn with_wait_permit(mut self, permit: Arc<IpcGpuReleasePermit>) -> Self {
        self.wait_permit = Some(permit);
        self
    }

    /// This dispatcher for the calls of `request_id` alone.
    pub(crate) fn of_request(&self, request_id: &str) -> Self {
        Self {
            sink: sink_of_request(&self.sink, request_id),
            wait_permit: self.wait_permit.as_ref().map(|permit| Arc::new(permit.of_request(request_id))),
            ..self.clone()
        }
    }

    /// Clone this dispatcher sharing the same IPC sink/demux/sequence/in-flight counters,
    /// without any GPU wait-permit hook.
    pub fn without_wait_permit(&self) -> Self {
        Self {
            sink: Arc::clone(&self.sink),
            demux: Arc::clone(&self.demux),
            request_seq: Arc::clone(&self.request_seq),
            next_call_index: Arc::clone(&self.next_call_index),
            max_in_flight: self.max_in_flight,
            in_flight: Arc::clone(&self.in_flight),
            wait_permit: None,
        }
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

fn wrap_serving_payload(payload_json: &str) -> AuthorResult<(String, Vec<Value>)> {
    let parsed: Value = serde_json::from_str(payload_json)
        .map_err(|e| AuthorError::ChildSerialization(e.to_string()))?;
    let mut saved = Vec::new();
    let env = match parsed {
        Value::Object(mut m)
            if m.get(SERVING_ENVELOPE_MARKER)
                .and_then(Value::as_bool)
                .unwrap_or(false) =>
        {
            m.remove(SERVING_ENVELOPE_MARKER);
            if let Some(Value::Array(items)) = m.remove(SERVING_SAVED_KEY) {
                saved = items;
            }
            Value::Object(m)
        }
        Value::Object(_) => json!({ "payload": parsed, "models": {} }),
        other => json!({ "payload": { "input": other }, "models": {} }),
    };
    let encoded =
        serde_json::to_string(&env).map_err(|e| AuthorError::ChildSerialization(e.to_string()))?;
    Ok((encoded, saved))
}

struct SharedSlabSlice(Arc<SharedSlabRo>);
impl AsRef<[u8]> for SharedSlabSlice {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

fn map_byte_grants(
    grants: Vec<ByteGrant>,
    slabs: Vec<Arc<SharedSlabRo>>,
) -> AuthorResult<Vec<ChildByteGrant>> {
    let mut slab_iter = slabs.into_iter();
    let mut out = Vec::with_capacity(grants.len());
    for g in grants {
        let bytes = if g.slab_fd {
            let slab = slab_iter.next().ok_or_else(|| {
                dispatch_err(
                    "missing_byte_grant_slab",
                    format!(
                        "child byte grant {} ({}) declared slab_fd=true but no SharedSlabRo FD arrived",
                        g.output_id, g.digest
                    ),
                )
            })?;
            if g.length > 0 && slab.len() as u64 != g.length {
                return Err(dispatch_err(
                    "byte_grant_length_mismatch",
                    format!(
                        "child byte grant {} ({}) slab length {} != declared {}",
                        g.output_id,
                        g.digest,
                        slab.len(),
                        g.length
                    ),
                ));
            }
            Some(ChildGrantBytes::from_shared(SharedSlabSlice(slab)))
        } else if let Some(b64) = g.inline_bytes_b64.as_deref() {
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(b64)
                .map_err(|e| {
                    dispatch_err(
                        "invalid_byte_grant_b64",
                        format!(
                            "child byte grant {} ({}) carried invalid base64: {e}",
                            g.output_id, g.digest
                        ),
                    )
                })?;
            if g.length > 0 && decoded.len() as u64 != g.length {
                return Err(dispatch_err(
                    "byte_grant_length_mismatch",
                    format!(
                        "child byte grant {} ({}) inline length {} != declared {}",
                        g.output_id,
                        g.digest,
                        decoded.len(),
                        g.length
                    ),
                ));
            }
            Some(ChildGrantBytes::from_vec(decoded))
        } else {
            None
        };
        out.push(ChildByteGrant {
            output_id: g.output_id,
            kind: g.kind,
            digest: g.digest,
            local: g.local.to_string_lossy().into_owned(),
            length: g.length,
            content_bytes: g.content_bytes,
            media_type: g.media_type,
            blob_id: g.blob_id,
            bytes,
        });
    }
    Ok(out)
}

fn normalize_hex_sha256(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let hex = trimmed.strip_prefix("sha256:").unwrap_or(trimmed);
    if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(hex.to_ascii_lowercase())
    } else {
        None
    }
}

/// Preserve and hydrate typed artifact handle wire fields (`artifact_id`, `media_type`, `width`,
/// `height`, lowercase 64-hex `content_digest`, `byte_len`, `byte_grant`) across `Engine::calls`
/// child results (`review-5400-delta` A14).
fn hydrate_artifact_handles(result_json: &str, grants: &[ChildByteGrant]) -> String {
    let Ok(mut root) = serde_json::from_str::<Value>(result_json) else {
        return result_json.to_owned();
    };
    fn walk(value: &mut Value, path: &mut Vec<String>, grants: &[ChildByteGrant]) {
        match value {
            Value::Object(map) => {
                let cur_path = path.join(".");
                let is_artifact_leaf = map.contains_key("artifact_id")
                    || map.contains_key("asset_ref")
                    || map
                        .get("content_digest")
                        .and_then(Value::as_str)
                        .and_then(normalize_hex_sha256)
                        .is_some()
                    || map
                        .get("digest")
                        .and_then(Value::as_str)
                        .and_then(normalize_hex_sha256)
                        .is_some();
                if is_artifact_leaf {
                    let existing_hex = map
                        .get("content_digest")
                        .and_then(Value::as_str)
                        .and_then(normalize_hex_sha256)
                        .or_else(|| {
                            map.get("digest")
                                .and_then(Value::as_str)
                                .and_then(normalize_hex_sha256)
                        })
                        .or_else(|| {
                            map.get("asset_ref")
                                .and_then(Value::as_str)
                                .and_then(normalize_hex_sha256)
                        });
                    let matched_grant = grants.iter().find(|g| {
                        g.output_id == cur_path
                            || existing_hex.as_deref().is_some_and(|hex| {
                                normalize_hex_sha256(&g.digest).as_deref() == Some(hex)
                            })
                    });
                    let final_hex = existing_hex.or_else(|| {
                        matched_grant.and_then(|g| normalize_hex_sha256(&g.digest))
                    });
                    if let Some(ref hex) = final_hex {
                        map.insert("content_digest".into(), Value::String(hex.clone()));
                    }
                    if !map.contains_key("artifact_id")
                        && let Some(ref hex) = final_hex
                    {
                        map.insert(
                            "artifact_id".into(),
                            Value::String(format!("art-{}", &hex[..16])),
                        );
                    }
                    if !map.contains_key("media_type")
                        && let Some(g) = matched_grant
                        && !g.media_type.is_empty()
                    {
                        map.insert("media_type".into(), Value::String(g.media_type.clone()));
                    }
                    if !map.contains_key("byte_len") {
                        if let Some(sz) = map
                            .get("size_bytes")
                            .or_else(|| map.get("length"))
                            .and_then(Value::as_u64)
                        {
                            map.insert("byte_len".into(), json!(sz));
                        } else if let Some(g) = matched_grant {
                            map.insert("byte_len".into(), json!(g.length));
                        }
                    }
                    if !map.contains_key("byte_grant")
                        && let Some(g) = matched_grant
                        && !g.digest.is_empty()
                    {
                        map.insert("byte_grant".into(), Value::String(g.digest.clone()));
                    }
                    return;
                }
                for (k, v) in map.iter_mut() {
                    path.push(k.clone());
                    walk(v, path, grants);
                    path.pop();
                }
            }
            Value::Array(items) => {
                for (i, item) in items.iter_mut().enumerate() {
                    path.push(i.to_string());
                    walk(item, path, grants);
                    path.pop();
                }
            }
            _ => {}
        }
    }
    walk(&mut root, &mut Vec::new(), grants);
    serde_json::to_string(&root).unwrap_or_else(|_| result_json.to_owned())
}

fn classify_answer(
    delivered: impl Into<DeliveredAnswer>,
    call_index: u64,
    child_cancel: &CancelToken,
) -> Option<(AuthorResult<String>, Vec<ChildByteGrant>)> {
    let DeliveredAnswer { answer: ans, slabs } = delivered.into();
    if !ans.ok {
        let grants = map_byte_grants(ans.byte_grants, slabs).unwrap_or_default();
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
        "completed" | "succeeded" => {
            let grants = match map_byte_grants(ans.byte_grants, slabs) {
                Ok(g) => g,
                Err(err) => return Some((Err(err), Vec::new())),
            };
            let hydrated = if ans.result.is_empty() {
                "null".into()
            } else {
                hydrate_artifact_handles(&ans.result, &grants)
            };
            Some((Ok(hydrated), grants))
        }
        "canceled" | "cancelled" => Some((Err(cancel_err_for(call_index, child_cancel)), Vec::new())),
        "failed" | "refused" => Some((
            Err(dispatch_err(
                if ans.code.is_empty() {
                    ans.state
                } else {
                    ans.code
                },
                ans.detail,
            )),
            Vec::new(),
        )),
        _ => None,
    }
}

impl IpcChildDispatcher {
    fn submit_wire(
        &self,
        call_index: u64,
        op_module: &str,
        op_export: &str,
        typed: bool,
        schema_hash: u64,
        payload_json: String,
        child_cancel: CancelToken,
    ) -> AuthorResult<PendingChild> {
        if child_cancel.is_cancelled() {
            return Err(cancel_err_for(call_index, &child_cancel));
        }
        let slot_guard = self.try_reserve_slot()?;
        let (serving_payload, saved) = wrap_serving_payload(&payload_json)?;
        let seq = self.request_seq.fetch_add(1, Ordering::Relaxed);
        let first_rx = self
            .demux
            .register(seq)
            .ok_or_else(|| dispatch_err("ipc_closed", "IPC demux closed"))?;
        let mut frame = json!({
            "event": "request",
            "seq": seq,
            "kind": "child_call",
            "call_index": call_index,
            "module": op_module,
            "export": op_export,
            "payload": serving_payload,
            "progress_label": format!("{op_module}:{op_export}")
        });
        if let Some(obj) = frame.as_object_mut() {
            if !saved.is_empty() {
                obj.insert("saved".into(), Value::Array(saved));
            }
            if typed {
                obj.insert("typed".into(), json!(true));
            }
            if schema_hash != 0 {
                obj.insert("schema_hash".into(), json!(format!("{schema_hash:016x}")));
            }
        }
        if let Err(err) = self.sink.send_frame(&frame) {
            self.demux.cancel_waiter(seq);
            return Err(dispatch_err("ipc_write_failed", err.to_string()));
        }

        let cancel_sent = Arc::new(AtomicBool::new(false));
        let (cs, cd, cr, cf) = (
            Arc::clone(&self.sink),
            Arc::clone(&self.demux),
            Arc::clone(&self.request_seq),
            Arc::clone(&cancel_sent),
        );
        // Wire direct `CancelToken::cancel()` (parent or child) to cancel the child RPC and drop
        // the `AnswerDemux` waiter immediately so `first_rx` wakes with zero delay (`cl-1495`).
        {
            let (cs2, cd2, cr2, cf2) = (
                Arc::clone(&self.sink),
                Arc::clone(&self.demux),
                Arc::clone(&self.request_seq),
                Arc::clone(&cancel_sent),
            );
            child_cancel.on_cancel(move || {
                send_cancel_once(&cf2, &*cs2, &cd2, &cr2, call_index);
                cd2.cancel_waiter(seq);
            });
        }
        let (pending, completer) = PendingChild::channel(call_index, child_cancel.clone(), move || {
            send_cancel_once(&cf, &*cs, &cd, &cr, call_index);
            cd.cancel_waiter(seq);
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
                let mut last_progress_seq = 0u64;
                // Single-hop multiplexed completion push (`cl-1495`): Engine pushes intermediate
                // `state == "progress"` updates and the final terminal answer directly under
                // `seq` on the existing worker socket — zero `ChildPoll` round-trips!
                // Direct `CancelToken::cancel()` wakes `first_rx` instantaneously via `on_cancel`;
                // the 50 ms timeout acts solely as a backstop if an external raw `AtomicBool`
                // cancel flag is flipped without calling `CancelToken::cancel()`.
                loop {
                    let delivered = match first_rx.recv_timeout(Duration::from_millis(50)) {
                        Ok(delivered) => delivered,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            if child_cancel.is_cancelled() {
                                send_cancel_once(
                                    &cancel_sent_w,
                                    &*sink,
                                    &demux,
                                    &request_seq,
                                    call_index,
                                );
                                demux.cancel_waiter(seq);
                                completer.complete(Err(cancel_err_for(call_index, &child_cancel)));
                                return;
                            }
                            continue;
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            let err = if child_cancel.is_cancelled() {
                                send_cancel_once(
                                    &cancel_sent_w,
                                    &*sink,
                                    &demux,
                                    &request_seq,
                                    call_index,
                                );
                                cancel_err_for(call_index, &child_cancel)
                            } else {
                                dispatch_err("ipc_closed", "IPC channel closed")
                            };
                            completer.complete(Err(err));
                            return;
                        }
                    };
                    if let Some(ref prog) = delivered.answer.progress
                        && prog.sequence > last_progress_seq
                    {
                        last_progress_seq = prog.sequence;
                        let payload = &prog.payload.0;
                        let step = payload
                            .get("position")
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as usize;
                        let total = payload
                            .get("total")
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as usize;
                        let message = payload
                            .get("stage")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        completer.push_event(ChildEvent::Progress {
                            step,
                            total,
                            message,
                        });
                    }
                    if let Some((outcome, grants)) =
                        classify_answer(delivered, call_index, &child_cancel)
                    {
                        completer.complete_with_grants(outcome, grants);
                        return;
                    }
                    if child_cancel.is_cancelled() {
                        send_cancel_once(
                            &cancel_sent_w,
                            &*sink,
                            &demux,
                            &request_seq,
                            call_index,
                        );
                        demux.cancel_waiter(seq);
                        completer.complete(Err(cancel_err_for(call_index, &child_cancel)));
                        return;
                    }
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
        self.submit_wire(
            call_index,
            op_module,
            op_export,
            false,
            0,
            payload_json,
            child_cancel,
        )
    }

    fn submit_checked(
        &self,
        call_index: u64,
        op_module: &str,
        op_export: &str,
        schema_hash: u64,
        payload_json: String,
        child_cancel: CancelToken,
    ) -> AuthorResult<PendingChild> {
        self.submit_wire(
            call_index,
            op_module,
            op_export,
            true,
            schema_hash,
            payload_json,
            child_cancel,
        )
    }

    fn wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
        self.wait_permit.clone().map(|permit| permit as Arc<dyn ChildWaitPermit>)
    }

    fn next_call_index(&self) -> Option<u64> {
        Some(self.next_call_index.fetch_add(1, Ordering::Relaxed))
    }
}

/// Delegating [`ChildDispatcher`] wrapper for weightless (`degree == 0`, 0 GPU lease) packages:
/// forwards all child submission and call-index operations to the inner dispatcher while
/// suppressing [`ChildDispatcher::wait_permit`] so `spawn_via_dispatcher` never falls back to
/// `IpcGpuReleasePermit` or emits spurious `gpu-0` `ResidencyReport` / `gpu_release` IPC calls.
pub(crate) struct WeightlessChildDispatcher(pub(crate) Arc<dyn ChildDispatcher>);

impl ChildDispatcher for WeightlessChildDispatcher {
    fn submit(
        &self,
        call_index: u64,
        op_module: &str,
        op_export: &str,
        payload_json: String,
        child_cancel: CancelToken,
    ) -> AuthorResult<PendingChild> {
        self.0
            .submit(call_index, op_module, op_export, payload_json, child_cancel)
    }

    fn submit_checked(
        &self,
        call_index: u64,
        op_module: &str,
        op_export: &str,
        schema_hash: u64,
        payload_json: String,
        child_cancel: CancelToken,
    ) -> AuthorResult<PendingChild> {
        self.0.submit_checked(
            call_index,
            op_module,
            op_export,
            schema_hash,
            payload_json,
            child_cancel,
        )
    }

    fn wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
        None
    }

    fn next_call_index(&self) -> Option<u64> {
        self.0.next_call_index()
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::time::Duration;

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
        let sink_dyn = Arc::clone(&sink) as Arc<dyn FrameSink>;
        let permit = IpcGpuReleasePermit::new(Arc::clone(&sink_dyn), Arc::clone(&demux), Arc::clone(&seq));
        let permit = IpcChildDispatcher::new(sink_dyn, demux, seq).with_wait_permit(Arc::new(permit)).of_request("job-7").wait_permit().unwrap();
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
        assert!(sent.iter().all(|frame| frame["request_id"] == "job-7"), "{sent:?}");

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
        let (wrapped, saved0) = wrap_serving_payload(input).unwrap();
        assert!(saved0.is_empty());
        let v: Value = serde_json::from_str(&wrapped).unwrap();
        assert_eq!(v["payload"]["seed"], 42);
        assert_eq!(v["payload"]["steps"], 8);
        assert_eq!(v["payload"]["payload"]["x"], 1);

        // Explicit internal marker unwraps once cleanly and lifts optional __cozy_saved__.
        let pre = format!(
            r#"{{"{SERVING_ENVELOPE_MARKER}":true,"payload":{{"a":2}},"models":{{}},"{SERVING_SAVED_KEY}":[{{"asset_ref":"sha256:aa","digest":"sha256:aa","media_type":"image/png"}}]}}"#
        );
        let (unwrapped, saved1) = wrap_serving_payload(&pre).unwrap();
        let v2: Value = serde_json::from_str(&unwrapped).unwrap();
        assert_eq!(v2["payload"]["a"], 2);
        assert!(v2.get(SERVING_ENVELOPE_MARKER).is_none());
        assert!(v2.get(SERVING_SAVED_KEY).is_none());
        assert_eq!(saved1.len(), 1);
        assert_eq!(saved1[0]["digest"], "sha256:aa");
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
            ..ByteGrant::default()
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

    #[test]
    fn ipc_gpu_release_permit_refcounts_concurrent_waiters_and_poisons_on_failed_reacquire() {
        // 1. Two concurrent waiters share ONE gpu_release and ONE gpu_reacquire on last drop!
        let demux = Arc::new(AnswerDemux::new(None));
        let seq = Arc::new(AtomicU64::new(1));
        let sink = MockSink::new(Arc::clone(&demux), |frame| {
            let s = frame["seq"].as_u64().unwrap();
            match frame["kind"].as_str().unwrap() {
                "gpu_release" => {
                    let mut a = Answer::ok(s);
                    a.state = "released".into();
                    a.result = "gpu-grant-shared".into();
                    Some(a)
                }
                "gpu_reacquire" => {
                    let mut a = Answer::ok(s);
                    a.state = "reacquired".into();
                    a.result = "gpu-grant-shared".into();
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
        let g1 = permit.suspend_for_child_wait().expect("waiter 1 succeeds");
        let g2 = permit
            .suspend_for_child_wait()
            .expect("waiter 2 shares active suspension without double-release refusal");
        assert_eq!(sink.frames.lock().unwrap().len(), 1);
        drop(g1);
        assert_eq!(
            sink.frames.lock().unwrap().len(),
            1,
            "dropping 1st of 2 concurrent waiters must NOT reacquire yet"
        );
        drop(g2);
        let sent = sink.frames.lock().unwrap();
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[0]["kind"], "gpu_release");
        assert_eq!(sent[1]["kind"], "gpu_reacquire");
        assert!(permit.reacquire_error().is_none());

        // 2. Refused `gpu_reacquire` poisons the permit loudly (NEVER silent continuation!).
        let demux_fail = Arc::new(AnswerDemux::new(None));
        let sink_fail = MockSink::new(Arc::clone(&demux_fail), |frame| {
            let s = frame["seq"].as_u64().unwrap();
            match frame["kind"].as_str().unwrap() {
                "gpu_release" => {
                    let mut a = Answer::ok(s);
                    a.state = "released".into();
                    a.result = "gpu-grant-99".into();
                    Some(a)
                }
                "gpu_reacquire" => Some(Answer::refused(
                    s,
                    "gpu_reacquire_refused",
                    "parent run was canceled",
                )),
                _ => None,
            }
        });
        let permit_fail = IpcGpuReleasePermit::new(
            Arc::clone(&sink_fail) as Arc<dyn FrameSink>,
            Arc::clone(&demux_fail),
            Arc::new(AtomicU64::new(1)),
        );
        let gf = permit_fail.suspend_for_child_wait().unwrap();
        assert!(permit_fail.reacquire_error().is_none());
        drop(gf);
        let poison = permit_fail
            .reacquire_error()
            .expect("failed gpu_reacquire must poison permit");
        assert!(
            matches!(poison, AuthorError::ResourceExhausted(ref msg) if msg.contains("parent run was canceled")),
            "got {poison:?}"
        );
        let next_try = permit_fail
            .suspend_for_child_wait()
            .expect_err("poisoned permit must refuse further waits");
        assert!(matches!(next_try, AuthorError::ResourceExhausted(_)));
    }

    #[test]
    fn image_artifact_handle_roundtrips_child_call_with_hex_digest_and_metadata_intact() {
        let digest = [0xab_u8; 32];
        let expected_hex = "ab".repeat(32);
        let img = strassen::author::Image::from_handle(
            "img-7-abababababababab",
            "image/png",
            128,
            64,
            digest,
            4096,
            Some("grant:img:7:abababababababab".into()),
        )
        .unwrap();

        // Outgoing child call payload serializes `content_digest` as 64 lowercase hex chars!
        let raw_payload = serde_json::to_string(&json!({ "image": img })).unwrap();
        let (wrapped, saved) = wrap_serving_payload(&raw_payload).unwrap();
        assert!(saved.is_empty());
        let wire: Value = serde_json::from_str(&wrapped).unwrap();
        assert_eq!(wire["payload"]["image"]["artifact_id"], "img-7-abababababababab");
        assert_eq!(wire["payload"]["image"]["media_type"], "image/png");
        assert_eq!(wire["payload"]["image"]["width"], 128);
        assert_eq!(wire["payload"]["image"]["height"], 64);
        assert_eq!(wire["payload"]["image"]["content_digest"], expected_hex);
        assert_eq!(
            wire["payload"]["image"]["byte_grant"],
            "grant:img:7:abababababababab"
        );

        // Incoming Engine::calls answer preserving Image handle + engine asset_ref/digest fields.
        let parent = CancelToken::new();
        let child = parent.child();
        let mut ans = Answer::ok(10);
        ans.state = "succeeded".into();
        ans.result = json!({
            "artifact_id": "img-7-abababababababab",
            "media_type": "image/png",
            "width": 128,
            "height": 64,
            "content_digest": expected_hex,
            "byte_len": 4096,
            "byte_grant": "grant:img:7:abababababababab",
            "asset_ref": format!("sha256:{expected_hex}"),
            "digest": format!("sha256:{expected_hex}"),
            "size_bytes": 4096
        })
        .to_string();
        ans.byte_grants.push(ByteGrant {
            output_id: String::new(),
            kind: "image".into(),
            digest: format!("sha256:{expected_hex}"),
            local: PathBuf::from("/tmp/img.png"),
            length: 4096,
            content_bytes: 4096,
            media_type: "image/png".into(),
            ..ByteGrant::default()
        });
        let (res, grants) = classify_answer(ans, 0, &child).unwrap();
        assert_eq!(grants.len(), 1);
        let decoded: strassen::author::Image =
            serde_json::from_str(&res.unwrap()).expect("Image must deserialize cleanly");
        assert_eq!(decoded.artifact_id(), "img-7-abababababababab");
        assert_eq!(decoded.media_type(), "image/png");
        assert_eq!(decoded.width(), 128);
        assert_eq!(decoded.height(), 64);
        assert_eq!(decoded.content_digest(), digest);
        assert_eq!(decoded.byte_grant(), Some("grant:img:7:abababababababab"));

        // Also verify engine-rewritten leaf (with `asset_ref`/`digest`/`width`/`height` only)
        // hydrates cleanly into a valid `Image` handle!
        let mut ans_rewritten = Answer::ok(11);
        ans_rewritten.state = "succeeded".into();
        ans_rewritten.result = json!({
            "asset_ref": format!("sha256:{expected_hex}"),
            "digest": format!("sha256:{expected_hex}"),
            "media_type": "image/webp",
            "width": 256,
            "height": 256,
            "size_bytes": 8192
        })
        .to_string();
        ans_rewritten.byte_grants.push(ByteGrant {
            output_id: String::new(),
            kind: "image".into(),
            digest: format!("sha256:{expected_hex}"),
            local: PathBuf::from("/tmp/img.webp"),
            length: 8192,
            content_bytes: 8192,
            media_type: "image/webp".into(),
            ..ByteGrant::default()
        });
        let (res2, _) = classify_answer(ans_rewritten, 1, &child).unwrap();
        let decoded2: strassen::author::Image = serde_json::from_str(&res2.unwrap())
            .expect("hydrated engine leaf must deserialize as Image");
        assert_eq!(decoded2.width(), 256);
        assert_eq!(decoded2.height(), 256);
        assert_eq!(decoded2.media_type(), "image/webp");
        assert_eq!(decoded2.content_digest(), digest);
        assert!(decoded2.byte_grant().is_some());
    }

    #[test]
    fn ipc_gpu_release_permit_hooks_drain_once_across_join_and_propagate_poison() {
        let demux = Arc::new(AnswerDemux::new(None));
        let seq = Arc::new(AtomicU64::new(1));
        let sink = MockSink::new(Arc::clone(&demux), |frame| {
            let s = frame["seq"].as_u64().unwrap();
            match frame["kind"].as_str().unwrap() {
                "gpu_release" => {
                    let mut a = Answer::ok(s);
                    a.state = "released".into();
                    a.result = "gpu-grant-hooked".into();
                    Some(a)
                }
                "gpu_reacquire" => {
                    let mut a = Answer::ok(s);
                    a.state = "reacquired".into();
                    a.result = "gpu-grant-hooked".into();
                    Some(a)
                }
                _ => None,
            }
        });
        let drain_calls = Arc::new(AtomicUsize::new(0));
        let reacquire_checks = Arc::new(AtomicUsize::new(0));
        let fail_after = Arc::new(AtomicBool::new(false));
        let permit = IpcGpuReleasePermit::new(
            Arc::clone(&sink) as Arc<dyn FrameSink>,
            Arc::clone(&demux),
            Arc::clone(&seq),
        )
        .with_hooks(
            {
                let drain_calls = Arc::clone(&drain_calls);
                Arc::new(move || {
                    drain_calls.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                })
            },
            {
                let reacquire_checks = Arc::clone(&reacquire_checks);
                let fail_after = Arc::clone(&fail_after);
                Arc::new(move || {
                    reacquire_checks.fetch_add(1, Ordering::AcqRel);
                    if fail_after.load(Ordering::Acquire) {
                        Err("CUDA context poisoned during child wait".into())
                    } else {
                        Ok(())
                    }
                })
            },
        );

        let g1 = permit.suspend_for_child_wait().expect("waiter 1");
        let g2 = permit.suspend_for_child_wait().expect("waiter 2");
        assert_eq!(drain_calls.load(Ordering::Acquire), 1);
        drop(g1);
        assert_eq!(reacquire_checks.load(Ordering::Acquire), 0);
        drop(g2);
        assert_eq!(reacquire_checks.load(Ordering::Acquire), 1);
        assert!(permit.reacquire_error().is_none());

        // Poison on reacquire hook latches Sticky error and refuses subsequent waits.
        fail_after.store(true, Ordering::Release);
        let g3 = permit.suspend_for_child_wait().expect("waiter 3");
        drop(g3);
        let poison = permit
            .reacquire_error()
            .expect("poisoned reacquire hook must latch error");
        assert!(matches!(poison, AuthorError::ResourceExhausted(ref m) if m.contains("poisoned")));
        assert!(permit.suspend_for_child_wait().is_err());
    }

    #[test]
    fn ipc_gpu_release_permit_lazy_event_wait_allows_cancel_before_reacquire() {
        let demux = Arc::new(AnswerDemux::new(None));
        let seq = Arc::new(AtomicU64::new(1));
        let release_count = Arc::new(AtomicUsize::new(0));
        let reacquire_count = Arc::new(AtomicUsize::new(0));
        let rc = Arc::clone(&release_count);
        let ac = Arc::clone(&reacquire_count);
        let sink = MockSink::new(Arc::clone(&demux), move |frame| {
            let s = frame["seq"].as_u64().unwrap();
            match frame["kind"].as_str().unwrap() {
                "gpu_release" => {
                    rc.fetch_add(1, Ordering::AcqRel);
                    let mut a = Answer::ok(s);
                    a.state = "released".into();
                    a.result = "gpu-grant-lazy".into();
                    Some(a)
                }
                "gpu_reacquire" => {
                    ac.fetch_add(1, Ordering::AcqRel);
                    let mut a = Answer::ok(s);
                    a.state = "reacquired".into();
                    a.result = "gpu-grant-lazy".into();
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
        // Repeated lazy event waits share ONE release and do NOT reacquire yet.
        permit.suspend_until_device_access().unwrap();
        permit.suspend_until_device_access().unwrap();
        assert_eq!(release_count.load(Ordering::Acquire), 1);
        assert_eq!(reacquire_count.load(Ordering::Acquire), 0);

        // Next device access triggers exactly ONE reacquire.
        permit.ensure_device_ready().unwrap();
        assert_eq!(reacquire_count.load(Ordering::Acquire), 1);
        // Subsequent ensure_device_ready() while already holding grant is a no-op.
        permit.ensure_device_ready().unwrap();
        assert_eq!(reacquire_count.load(Ordering::Acquire), 1);
    }

    #[test]
    fn submit_checked_transmits_schema_hash_on_wire_child_call_frame() {
        let demux = Arc::new(AnswerDemux::new(None));
        let seq = Arc::new(AtomicU64::new(1));
        let sink = MockSink::new(Arc::clone(&demux), |frame| {
            let mut ans = Answer::ok(frame["seq"].as_u64().unwrap());
            ans.state = "completed".into();
            ans.result = r#"{"ok":true}"#.into();
            Some(ans)
        });
        let disp = IpcChildDispatcher::new(
            Arc::clone(&sink) as Arc<dyn FrameSink>,
            Arc::clone(&demux),
            Arc::clone(&seq),
        );
        let cancel = CancelToken::new();
        let pending = disp
            .submit_checked(
                0,
                "_/flux.3-klein",
                "generate_turbo",
                0x0123_4567_89ab_cdef,
                r#"{"prompt":"hi"}"#.into(),
                cancel.child(),
            )
            .expect("submit_checked succeeds");
        for _ in 0..200 {
            if pending.is_settled() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(pending.is_settled(), "checked child must complete");

        let pending_untyped = disp
            .submit(
                1,
                "_/flux.3-klein",
                "generate_turbo",
                r#"{"prompt":"hi"}"#.into(),
                cancel.child(),
            )
            .expect("legacy untyped submit succeeds");
        for _ in 0..200 {
            if pending_untyped.is_settled() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(pending_untyped.is_settled(), "untyped child must complete");

        let frames = sink.frames.lock().unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0]["kind"], "child_call");
        assert_eq!(frames[0]["typed"], true);
        assert_eq!(frames[0]["schema_hash"], "0123456789abcdef");
        assert!(
            frames[1].get("typed").is_none(),
            "legacy untyped submit must omit wire typed flag"
        );
        assert!(
            frames[1].get("schema_hash").is_none(),
            "legacy untyped submit must omit wire schema_hash field"
        );
    }

    #[test]
    fn single_hop_multiplexed_call_receives_progress_and_completion_without_polling() {
        let demux = Arc::new(AnswerDemux::new(None));
        let seq = Arc::new(AtomicU64::new(10));
        let recorded_seq = Arc::new(AtomicU64::new(0));
        let recorded_seq_cb = Arc::clone(&recorded_seq);
        let sink = MockSink::new(Arc::clone(&demux), move |frame| {
            recorded_seq_cb.store(frame["seq"].as_u64().unwrap(), Ordering::Release);
            None
        });
        let disp = IpcChildDispatcher::new(
            Arc::clone(&sink) as Arc<dyn FrameSink>,
            Arc::clone(&demux),
            Arc::clone(&seq),
        );
        let cancel = CancelToken::new();
        let pending = disp
            .submit(
                0,
                "_/qwen4",
                "ask",
                r#"{"prompt":"enhance"}"#.into(),
                cancel.child(),
            )
            .expect("submit succeeds");
        let wire_seq = recorded_seq.load(Ordering::Acquire);
        assert_eq!(wire_seq, 10);

        // Push an intermediate progress update on the SAME `seq`.
        let mut prog_ans = Answer::ok(wire_seq);
        prog_ans.state = "progress".into();
        prog_ans.progress = Some(executor_api::CallProgress {
            sequence: 1,
            payload: executor_api::Json(json!({"stage": "decoding", "position": 2, "total": 4})),
        });
        demux.deliver(prog_ans);
        std::thread::sleep(Duration::from_millis(5));
        assert!(!pending.is_settled(), "progress frame must not settle child");

        // Push final completion directly on the SAME `seq` — zero `child_poll` frames sent!
        let mut done_ans = Answer::ok(wire_seq);
        done_ans.state = "succeeded".into();
        done_ans.result = r#"{"text":"enhanced prompt"}"#.into();
        demux.deliver(done_ans);

        for _ in 0..200 {
            if pending.is_settled() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(pending.is_settled(), "child must settle on direct completion push");
        let frames = sink.frames.lock().unwrap();
        assert_eq!(frames.len(), 1, "must send only one child_call frame (zero child_poll): {frames:?}");
        assert_eq!(frames[0]["kind"], "child_call");
    }

    #[test]
    fn byte_grants_deliver_inline_under_4mib_and_scm_rights_slab_over_4mib() {
        let cancel = CancelToken::new();

        // 1. `< 4 MiB` inline media arrives in `ChildByteGrant::read_bytes()` with empty `local`.
        let small_bytes = vec![0x42u8; 64 * 1024];
        let small_b64 = base64::engine::general_purpose::STANDARD.encode(&small_bytes);
        let mut ans_small = Answer::ok(1);
        ans_small.state = "succeeded".into();
        ans_small.result = r#"{"image":{"asset_ref":"sha256:0000000000000000000000000000000000000000000000000000000000000001"}}"#.into();
        ans_small.byte_grants.push(ByteGrant {
            output_id: "image".into(),
            kind: "image".into(),
            digest: "sha256:0000000000000000000000000000000000000000000000000000000000000001".into(),
            blob_id: "sha256:0000000000000000000000000000000000000000000000000000000000000001".into(),
            local: PathBuf::new(),
            inline_bytes_b64: Some(small_b64),
            slab_fd: false,
            length: small_bytes.len() as u64,
            content_bytes: small_bytes.len() as u64,
            media_type: "image/png".into(),
        });
        let (res_small, grants_small) = classify_answer(ans_small, 0, &cancel).unwrap();
        assert!(res_small.is_ok());
        assert_eq!(grants_small.len(), 1);
        assert_eq!(grants_small[0].as_bytes(), Some(small_bytes.as_slice()));
        assert_eq!(grants_small[0].read_bytes().unwrap().as_ref(), small_bytes.as_slice());

        // 2. `>= 4 MiB` media arrives zero-copy over `SCM_RIGHTS` (`SharedSlabRo`).
        let big_bytes: Vec<u8> = (0..(5 * 1024 * 1024)).map(|i| (i % 251) as u8).collect();
        let mut slab = platform::shm::SharedSlab::create("test-grant-5m", big_bytes.len()).unwrap();
        slab.as_mut_slice().copy_from_slice(&big_bytes);
        let ro = slab.seal().unwrap();
        let (tx, rx) = platform::ipc::pair().unwrap();
        platform::shm::send_slab_fd(&tx, &ro).unwrap();
        let recv_ro = Arc::new(platform::shm::recv_slab_fd(&rx).unwrap());

        let mut ans_big = Answer::ok(2);
        ans_big.state = "succeeded".into();
        ans_big.result = r#"{"video":{"asset_ref":"sha256:0000000000000000000000000000000000000000000000000000000000000002"}}"#.into();
        ans_big.byte_grants.push(ByteGrant {
            output_id: "video".into(),
            kind: "video".into(),
            digest: "sha256:0000000000000000000000000000000000000000000000000000000000000002".into(),
            blob_id: "sha256:0000000000000000000000000000000000000000000000000000000000000002".into(),
            local: PathBuf::new(),
            inline_bytes_b64: None,
            slab_fd: true,
            length: big_bytes.len() as u64,
            content_bytes: big_bytes.len() as u64,
            media_type: "video/mp4".into(),
        });
        let (res_big, grants_big) =
            classify_answer(DeliveredAnswer::new(ans_big, vec![recv_ro]), 1, &cancel).unwrap();
        assert!(res_big.is_ok());
        assert_eq!(grants_big.len(), 1);
        assert_eq!(grants_big[0].as_bytes(), Some(big_bytes.as_slice()));
        assert_eq!(grants_big[0].blob_id, "sha256:0000000000000000000000000000000000000000000000000000000000000002");
    }

    #[test]
    fn direct_cancel_token_cancellation_wakes_ipc_child_immediately_and_pending_keeps_waiter() {
        let demux = Arc::new(AnswerDemux::new(None));
        let seq = Arc::new(AtomicU64::new(100));
        let sink = MockSink::new(Arc::clone(&demux), |_| None);
        let disp = IpcChildDispatcher::new(
            Arc::clone(&sink) as Arc<dyn FrameSink>,
            Arc::clone(&demux),
            Arc::clone(&seq),
        );
        let parent_cancel = CancelToken::new();
        let child_cancel = parent_cancel.child();
        let pending = disp
            .submit(0, "_/qwen4", "ask", r#"{"prompt":"wait"}"#.into(), child_cancel)
            .expect("submit");

        // Intermediate `"pending"` frame MUST NOT remove the waiter from `AnswerDemux`.
        let mut pending_ans = Answer::ok(100);
        pending_ans.state = "pending".into();
        demux.deliver(pending_ans);
        std::thread::sleep(Duration::from_millis(10));
        assert!(!pending.is_settled(), "pending frame must leave child waiting");

        // Direct `parent_cancel.cancel()` (without calling `pending.cancel()`) must wake
        // `child-ipc` immediately and transmit `child_cancel`!
        let t0 = std::time::Instant::now();
        parent_cancel.cancel();
        while !pending.is_settled() && t0.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(pending.is_settled(), "direct CancelToken::cancel() must wake child wait immediately");
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "cancel wakeup took too long: {:?}",
            t0.elapsed()
        );
        let frames = sink.frames.lock().unwrap();
        assert!(
            frames.iter().any(|f| f["kind"] == "child_cancel" && f["call_index"] == 0),
            "must transmit child_cancel on direct CancelToken cancel: {frames:?}"
        );

        // Verify dead-waiter pruning on intermediate progress after receiver drops.
        let rx_dead = demux.register(999).expect("register");
        drop(rx_dead);
        let mut prog = Answer::ok(999);
        prog.state = "progress".into();
        demux.deliver(prog);
        // Subsequent frame on seq=999 falls through (waiter was pruned, not stuck in map).
        let (fb_tx, fb_rx) = mpsc::channel();
        let demux_fb = AnswerDemux::new(Some(fb_tx));
        let rx_dead2 = demux_fb.register(555).expect("register");
        drop(rx_dead2);
        let mut p1 = Answer::ok(555);
        p1.state = "progress".into();
        demux_fb.deliver(p1);
        let mut p2 = Answer::ok(555);
        p2.state = "progress".into();
        demux_fb.deliver(p2);
        assert!(
            fb_rx.try_recv().is_ok(),
            "dead waiter must be pruned so subsequent frame does not hit dead channel"
        );
    }

    #[test]
    fn without_wait_permit_strips_gpu_release_permit_while_sharing_sequence_counters() {
        let demux = Arc::new(AnswerDemux::new(None));
        let seq = Arc::new(AtomicU64::new(1));
        let sink = MockSink::new(Arc::clone(&demux), |_| None);
        let permit = Arc::new(IpcGpuReleasePermit::new(
            Arc::clone(&sink) as Arc<dyn FrameSink>,
            Arc::clone(&demux),
            Arc::clone(&seq),
        ));
        let with_permit = IpcChildDispatcher::new(
            Arc::clone(&sink) as Arc<dyn FrameSink>,
            Arc::clone(&demux),
            Arc::clone(&seq),
        )
        .with_wait_permit(permit);
        assert!(with_permit.wait_permit().is_some());

        let weightless = with_permit.without_wait_permit();
        assert!(
            weightless.wait_permit().is_none(),
            "weightless dispatcher must not expose IpcGpuReleasePermit"
        );
        let wrapped = WeightlessChildDispatcher(Arc::new(with_permit));
        assert!(
            wrapped.wait_permit().is_none(),
            "WeightlessChildDispatcher must suppress inner wait_permit"
        );
        assert_eq!(wrapped.next_call_index(), Some(0));
        assert_eq!(weightless.next_call_index(), Some(1));
    }
}
