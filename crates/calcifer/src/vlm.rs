//! Shared fast Vision-Language Model (VLM) client for Calcifer.
//!
//! Used by both per-asset auto-captioning (`POST /v1/projects/{id}/assets/{name}/caption`) and
//! the Universal Live Prompt Rewriter (`POST /v1/projects/{id}/rewrite`).
//!
//! Resolution order (`VlmBackend::resolve`):
//! 1. Explicit OpenAI-compatible BYOK endpoint (`COZY_VLM_BASE_URL`, optional `COZY_VLM_API_KEY`,
//!    `COZY_VLM_MODEL` defaulting to `"openuncensored/qwen4-35b-a3b-uncensored"`).
//! 2. Local `cozy-llama` HTTP server (`COZY_LLAMA_URL`).
//! 3. Ready GPU machine via Calcifer `qwen4/ask` run (Tier 1 remote warm GPU machine, else Tier 2
//!    local GPU machine), pinned strictly to an already-ready machine so it never triggers a rental.
//! 4. Actionable `Kind::Unavailable` (`vlm_unavailable`) refusal when no backend is available.
use std::{collections::VecDeque, fmt, sync::Arc, time::Duration};

use ::api::{
    calcifer::{Event, MachineKind, MachineState, On, RunRequest, Status},
    error::{Error, Kind},
    ids::RunId,
};
use base64::Engine as _;
use futures_util::{
    StreamExt as _,
    stream::{self, BoxStream},
};
use serde_json::{Map, Value, json};
use tokio::{
    sync::{broadcast, watch},
    time::Instant,
};

use crate::api::Api;

/// Default model name sent to OpenAI-compatible VLM endpoints (`COZY_VLM_BASE_URL` / `COZY_LLAMA_URL`).
pub(crate) const DEFAULT_VLM_MODEL: &str = "openuncensored/qwen4-35b-a3b-uncensored";
/// Default TensorHub checkpoint used when routing through a ready GPU machine's `qwen4/ask` tool
/// (`0.2.0` publishes the 4-bit `q4_k_m` GGUF lane + bundled `mmproj`; Owner decision 2026-12-13).
pub(crate) const DEFAULT_QWEN4_CHECKPOINT: &str = "openuncensored/qwen4-35b-a3b-uncensored@0.2.0";
/// Default upper bound for a single VLM chat completion or streaming rewrite.
pub(crate) const DEFAULT_TIMEOUT: Duration = Duration::from_secs(90);
/// Maximum error response body bytes captured from a failing HTTP VLM backend.
const MAX_ERROR_BODY: usize = 4096;
/// Maximum buffered length of a single SSE line from an upstream VLM stream (1 MiB).
const MAX_SSE_LINE_BYTES: usize = 1 << 20;

/// An image attached to a multimodal VLM user turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VlmImage {
    pub(crate) mime_type: String,
    /// Standard base64-encoded image bytes (without the `data:<mime>;base64,` prefix).
    pub(crate) base64: String,
    /// Optional project CAS digest (`sha256:<hex>`) so Calcifer machine runs can reference the
    /// file directly without re-staging bytes.
    pub(crate) file_sha256: Option<String>,
}

impl VlmImage {
    /// Encodes raw image bytes into a multimodal `VlmImage`, detecting its MIME type via magic bytes.
    pub(crate) fn from_bytes(bytes: &[u8], file_sha256: Option<String>) -> Self {
        let mime_type = infer::get(bytes)
            .map(|kind| kind.mime_type().to_owned())
            .unwrap_or_else(|| "image/png".to_owned());
        let base64 = base64::engine::general_purpose::STANDARD.encode(bytes);
        Self {
            mime_type,
            base64,
            file_sha256,
        }
    }

    /// Creates a digest-only image reference for `CalciferRun` backends without reading or
    /// base64-encoding file bytes from disk.
    pub(crate) fn from_sha256(file_sha256: String) -> Self {
        Self {
            mime_type: String::new(),
            base64: String::new(),
            file_sha256: Some(file_sha256),
        }
    }

    /// Formats this image as an OpenAI-compatible `data:<mime>;base64,...` URI.
    pub(crate) fn data_uri(&self) -> String {
        format!("data:{};base64,{}", self.mime_type, self.base64)
    }
}

/// Parameters for a single VLM chat request (streaming or non-streaming).
#[derive(Clone)]
pub(crate) struct ChatRequest {
    pub(crate) system: String,
    pub(crate) user: String,
    pub(crate) images: Vec<VlmImage>,
    pub(crate) max_tokens: u32,
    pub(crate) temperature: f32,
    pub(crate) timeout: Duration,
    /// Optional cancellation signal; when `true`, the request aborts promptly.
    pub(crate) cancel: Option<watch::Receiver<bool>>,
}

impl fmt::Debug for ChatRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatRequest")
            .field("system_len", &self.system.len())
            .field("user_len", &self.user.len())
            .field("images", &self.images.len())
            .field("max_tokens", &self.max_tokens)
            .field("temperature", &self.temperature)
            .field("timeout", &self.timeout)
            .field("has_cancel", &self.cancel.is_some())
            .finish()
    }
}

/// Resolved backend for fast VLM chat completions.
#[derive(Clone)]
pub(crate) enum VlmBackend {
    /// OpenAI-compatible `/v1/chat/completions` endpoint (BYOK or local `cozy-llama` HTTP server).
    OpenAi {
        base_url: String,
        api_key: Option<String>,
        model: String,
    },
    /// Ready GPU machine reachable through Calcifer's `qwen4/ask` run path.
    CalciferRun {
        api: Arc<Api>,
        project_id: String,
        machine: String,
        checkpoint: String,
    },
}

impl fmt::Debug for VlmBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OpenAi {
                base_url,
                api_key,
                model,
            } => f
                .debug_struct("VlmBackend::OpenAi")
                .field("base_url", base_url)
                .field("api_key", &api_key.as_ref().map(|_| "[redacted]"))
                .field("model", model)
                .finish(),
            Self::CalciferRun {
                project_id,
                machine,
                checkpoint,
                ..
            } => f
                .debug_struct("VlmBackend::CalciferRun")
                .field("project_id", project_id)
                .field("machine", machine)
                .field("checkpoint", checkpoint)
                .finish(),
        }
    }
}

impl VlmBackend {
    /// Resolves the highest-priority available VLM backend.
    ///
    /// Order:
    /// 1. `COZY_VLM_BASE_URL` (explicit BYOK OpenAI-compatible VLM).
    /// 2. `COZY_LLAMA_URL` (local `cozy-llama` OpenAI-compatible HTTP server).
    /// 3. Ready GPU machine via Calcifer (`qwen4/ask`), preferring remote warm machines over local.
    /// 4. Actionable `vlm_unavailable` refusal.
    pub(crate) fn resolve(calcifer_ctx: Option<(&Arc<Api>, &str)>) -> Result<Self, Error> {
        if let Some(env_backend) = Self::resolve_from_env() {
            return Ok(env_backend);
        }
        if let Some((api, project_id)) = calcifer_ctx
            && let Some(machine_backend) = Self::resolve_machine(api, project_id)
        {
            return Ok(machine_backend);
        }
        Err(Error::new(
            Kind::Unavailable,
            "vlm_unavailable",
            "No VLM backend is available. Configure COZY_VLM_BASE_URL (or COZY_LLAMA_URL), or connect a ready GPU machine.",
        )
        .remedy(
            "Set COZY_VLM_BASE_URL to an OpenAI-compatible VLM endpoint, set COZY_LLAMA_URL to a local cozy-llama server, or start a ready GPU machine.",
        ))
    }

    /// Resolves an OpenAI-compatible backend from environment variables alone.
    pub(crate) fn resolve_from_env() -> Option<Self> {
        let vlm_base = env_non_empty("COZY_VLM_BASE_URL");
        let vlm_key = env_non_empty("COZY_VLM_API_KEY");
        let vlm_model = env_non_empty("COZY_VLM_MODEL");
        let llama_url = env_non_empty("COZY_LLAMA_URL");
        let llama_key = env_non_empty("COZY_LLAMA_API_KEY");
        Self::resolve_from_vars(
            vlm_base.as_deref(),
            vlm_key.as_deref(),
            vlm_model.as_deref(),
            llama_url.as_deref(),
            llama_key.as_deref(),
        )
    }

    /// Pure helper for env-var resolution (kept pure so tests never mutate process environment).
    /// `COZY_VLM_API_KEY` is attached ONLY to `COZY_VLM_BASE_URL`, never leaked to `COZY_LLAMA_URL`.
    pub(crate) fn resolve_from_vars(
        vlm_base_url: Option<&str>,
        vlm_api_key: Option<&str>,
        vlm_model: Option<&str>,
        llama_url: Option<&str>,
        llama_api_key: Option<&str>,
    ) -> Option<Self> {
        let model = vlm_model
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_VLM_MODEL)
            .to_owned();

        if let Some(base_url) = vlm_base_url.map(str::trim).filter(|s| !s.is_empty()) {
            let api_key = vlm_api_key
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            return Some(Self::OpenAi {
                base_url: base_url.to_owned(),
                api_key,
                model,
            });
        }
        if let Some(base_url) = llama_url.map(str::trim).filter(|s| !s.is_empty()) {
            let api_key = llama_api_key
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            return Some(Self::OpenAi {
                base_url: base_url.to_owned(),
                api_key,
                model,
            });
        }
        None
    }

    /// Selects an already-ready GPU machine reachable via Calcifer (`qwen4/ask`), preferring
    /// Tier 1 remote warm machines (`Rental` / `Added`) over Tier 2 `Local`.
    fn resolve_machine(api: &Arc<Api>, project_id: &str) -> Option<Self> {
        let rows = api.calcifer.store().live_machines().ok()?;
        let is_ready_gpu = |row: &crate::store::MachineRow| -> bool {
            row.state == MachineState::Ready
                && row.endpoint.is_some()
                && api.machines.closing(&row.name).is_none()
                && api
                    .machines
                    .live_frame(&row.name)
                    .is_some_and(|frame| !frame.gpus.is_empty())
        };

        let remote = rows.iter().find(|row| {
            matches!(row.kind, MachineKind::Rental | MachineKind::Added) && is_ready_gpu(row)
        });
        let local = rows.iter().find(|row| {
            row.kind == MachineKind::Local
                && platform::Os::CURRENT.local_inference()
                && is_ready_gpu(row)
        });
        let chosen = remote.or(local)?;
        let checkpoint =
            env_non_empty("COZY_VLM_MODEL").unwrap_or_else(|| DEFAULT_QWEN4_CHECKPOINT.to_owned());

        Some(Self::CalciferRun {
            api: api.clone(),
            project_id: project_id.to_owned(),
            machine: chosen.name.clone(),
            checkpoint,
        })
    }
}

fn env_non_empty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

/// Resolves the OpenAI Chat Completions URL from a configured base URL.
pub(crate) fn chat_completions_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_owned()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

/// Builds the OpenAI-compatible `/v1/chat/completions` JSON request body (text-only or multimodal).
pub(crate) fn build_openai_payload(model: &str, req: &ChatRequest, stream: bool) -> Value {
    let mut messages = Vec::new();
    if !req.system.trim().is_empty() {
        messages.push(json!({
            "role": "system",
            "content": req.system,
        }));
    }
    let user_content = if req.images.is_empty() {
        Value::String(req.user.clone())
    } else {
        let mut parts = Vec::with_capacity(req.images.len() + 1);
        for image in &req.images {
            parts.push(json!({
                "type": "image_url",
                "image_url": {
                    "url": image.data_uri(),
                },
            }));
        }
        parts.push(json!({
            "type": "text",
            "text": req.user,
        }));
        Value::Array(parts)
    };
    messages.push(json!({
        "role": "user",
        "content": user_content,
    }));

    json!({
        "model": model,
        "messages": messages,
        "max_tokens": req.max_tokens,
        "temperature": req.temperature,
        "stream": stream,
    })
}

/// Builds an HTTP client with TLS roots configured for both HTTPS BYOK endpoints and localhost HTTP.
fn http_client(timeout: Duration) -> Result<reqwest::Client, Error> {
    tensorfs::fetch::http(&[])
        .map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "vlm_http_client",
                format!("Failed to initialize VLM HTTP client: {e}"),
            )
        })?
        .timeout(timeout)
        .build()
        .map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "vlm_http_client",
                format!("Failed to build VLM HTTP client: {e}"),
            )
        })
}

/// Strips `<think>...</think>` reasoning blocks cleanly across arbitrary streaming chunk boundaries.
#[derive(Debug, Default)]
pub(crate) struct ThinkStripper {
    in_think: bool,
    pending: String,
    trim_after_think: bool,
    emitted_any: bool,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

impl ThinkStripper {
    /// Feeds a streamed delta chunk and returns any visible text safe to emit immediately.
    pub(crate) fn push(&mut self, chunk: &str) -> String {
        if chunk.is_empty() {
            return String::new();
        }
        self.pending.push_str(chunk);
        let mut out = String::new();

        loop {
            if self.in_think {
                if let Some(idx) = find_ascii_ci(&self.pending, THINK_CLOSE) {
                    self.pending.drain(..idx + THINK_CLOSE.len());
                    self.in_think = false;
                    if !self.emitted_any {
                        self.trim_after_think = true;
                    }
                    continue;
                }
                let keep = trailing_prefix_len(&self.pending, THINK_CLOSE);
                let drop_len = self.pending.len() - keep;
                if drop_len > 0 {
                    self.pending.drain(..drop_len);
                }
                break;
            }

            if self.trim_after_think {
                let trimmed_len = self.pending.len() - self.pending.trim_start().len();
                if trimmed_len > 0 {
                    self.pending.drain(..trimmed_len);
                }
                if self.pending.is_empty() {
                    break;
                }
                if !self.pending.starts_with('<') {
                    self.trim_after_think = false;
                }
            }

            if let Some(idx) = find_ascii_ci(&self.pending, THINK_OPEN) {
                let visible = &self.pending[..idx];
                if !visible.is_empty() {
                    out.push_str(visible);
                    self.emitted_any = true;
                    self.trim_after_think = false;
                }
                self.pending.drain(..idx + THINK_OPEN.len());
                self.in_think = true;
                continue;
            }

            let keep = trailing_prefix_len(&self.pending, THINK_OPEN);
            let emit_len = self.pending.len() - keep;
            if emit_len > 0 {
                out.push_str(&self.pending[..emit_len]);
                self.pending.drain(..emit_len);
                self.emitted_any = true;
                self.trim_after_think = false;
            }
            break;
        }

        out
    }

    /// Flushes any buffered visible text at end-of-stream. Unclosed `<think>` content is discarded.
    pub(crate) fn finish(&mut self) -> String {
        if self.in_think {
            self.pending.clear();
            return String::new();
        }
        let mut rest = std::mem::take(&mut self.pending);
        if self.trim_after_think {
            let trimmed = rest.trim_start().to_owned();
            rest = trimmed;
        }
        rest
    }
}

/// Strips all `<think>...</think>` blocks from a complete non-streamed response.
pub(crate) fn strip_think_blocks(text: &str) -> String {
    let mut stripper = ThinkStripper::default();
    let mut out = stripper.push(text);
    out.push_str(&stripper.finish());
    out
}

/// Finds the first ASCII case-insensitive occurrence of pure-ASCII `needle` inside `haystack`.
fn find_ascii_ci(haystack: &str, needle: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return None;
    }
    h.windows(n.len())
        .position(|window| window.eq_ignore_ascii_case(n))
}

/// Returns the longest suffix length of `text` (strictly `< tag.len()`) matching a prefix of
/// pure-ASCII `tag` case-insensitively. Because `tag` is pure ASCII, any matched suffix consists
/// purely of ASCII bytes and therefore always starts on a valid UTF-8 character boundary.
fn trailing_prefix_len(text: &str, tag: &str) -> usize {
    let bytes = text.as_bytes();
    let tag_bytes = tag.as_bytes();
    let max_len = bytes.len().min(tag_bytes.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        if bytes[bytes.len() - len..].eq_ignore_ascii_case(&tag_bytes[..len]) {
            return len;
        }
    }
    0
}

/// One parsed event from an OpenAI-compatible SSE stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SseEvent {
    Delta(String),
    Done,
}

/// Incremental OpenAI SSE (`data: {...}\n\n`) byte-stream parser.
#[derive(Debug, Default)]
pub(crate) struct SseParser {
    buf: Vec<u8>,
}

impl SseParser {
    /// Pushes raw HTTP bytes and returns all parsed SSE events from complete lines.
    pub(crate) fn push(&mut self, bytes: &[u8]) -> Result<Vec<SseEvent>, Error> {
        let mut events = Vec::new();
        let mut rest = bytes;
        while let Some(pos) = rest.iter().position(|&b| b == b'\n') {
            let segment = &rest[..pos];
            if self.buf.len().saturating_add(segment.len()) > MAX_SSE_LINE_BYTES {
                self.buf.clear();
                return Err(Error::new(
                    Kind::Unavailable,
                    "vlm_stream_line_too_long",
                    "VLM stream line exceeded the 1 MiB limit.",
                ));
            }
            self.buf.extend_from_slice(segment);
            let mut line_bytes = std::mem::take(&mut self.buf);
            if line_bytes.ends_with(b"\r") {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes);
            if let Some(event) = parse_sse_line(&line)? {
                events.push(event);
            }
            rest = &rest[pos + 1..];
        }
        if self.buf.len().saturating_add(rest.len()) > MAX_SSE_LINE_BYTES {
            self.buf.clear();
            return Err(Error::new(
                Kind::Unavailable,
                "vlm_stream_line_too_long",
                "VLM stream line exceeded the 1 MiB limit.",
            ));
        }
        self.buf.extend_from_slice(rest);
        Ok(events)
    }

    /// Parses any trailing unterminated line at EOF.
    pub(crate) fn finish(&mut self) -> Result<Vec<SseEvent>, Error> {
        if self.buf.is_empty() {
            return Ok(Vec::new());
        }
        let mut line_bytes = std::mem::take(&mut self.buf);
        if line_bytes.ends_with(b"\r") {
            line_bytes.pop();
        }
        let line = String::from_utf8_lossy(&line_bytes);
        let mut events = Vec::new();
        if let Some(event) = parse_sse_line(&line)? {
            events.push(event);
        }
        Ok(events)
    }
}

/// Parses a single OpenAI SSE line (`data: {...}` or `data: [DONE]`).
pub(crate) fn parse_sse_line(line: &str) -> Result<Option<SseEvent>, Error> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return Ok(None);
    }
    let Some(rest) = trimmed.strip_prefix("data:") else {
        return Ok(None);
    };
    let payload = rest.trim();
    if payload.is_empty() {
        return Ok(None);
    }
    if payload == "[DONE]" {
        return Ok(Some(SseEvent::Done));
    }
    let value: Value = serde_json::from_str(payload).map_err(|e| {
        Error::new(
            Kind::Unavailable,
            "vlm_stream_parse",
            format!("VLM stream emitted invalid JSON: {e}"),
        )
    })?;
    if let Some(err_val) = value.get("error").filter(|v| !v.is_null()) {
        let message = err_val
            .get("message")
            .and_then(Value::as_str)
            .or_else(|| err_val.as_str())
            .unwrap_or("VLM backend reported a streaming error")
            .to_owned();
        return Err(Error::new(Kind::Unavailable, "vlm_stream_error", message));
    }
    let content = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("delta"))
        .and_then(|delta| delta.get("content"))
        .and_then(Value::as_str);
    match content {
        Some(text) if !text.is_empty() => Ok(Some(SseEvent::Delta(text.to_owned()))),
        _ => Ok(None),
    }
}

/// Parses a non-streaming OpenAI `/v1/chat/completions` JSON response and strips `<think>` blocks.
pub(crate) fn parse_openai_completion(body: &str) -> Result<String, Error> {
    let value: Value = serde_json::from_str(body).map_err(|e| {
        Error::new(
            Kind::Unavailable,
            "vlm_response_parse",
            format!("VLM backend returned invalid JSON: {e}"),
        )
    })?;
    if let Some(err_val) = value.get("error").filter(|v| !v.is_null()) {
        let message = err_val
            .get("message")
            .and_then(Value::as_str)
            .or_else(|| err_val.as_str())
            .unwrap_or("VLM backend returned an error")
            .to_owned();
        return Err(Error::new(Kind::Unavailable, "vlm_error", message));
    }
    let content_val = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("message"))
        .and_then(|message| message.get("content"));
    let raw = match content_val {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => {
            return Err(Error::new(
                Kind::Unavailable,
                "vlm_empty_response",
                "VLM backend returned no assistant message content.",
            ));
        }
    };
    Ok(strip_think_blocks(&raw).trim().to_owned())
}

/// Streams assistant text deltas from the resolved VLM backend with `<think>...</think>` stripped.
pub(crate) async fn stream_chat(
    backend: &VlmBackend,
    req: ChatRequest,
) -> Result<BoxStream<'static, Result<String, Error>>, Error> {
    if is_canceled(req.cancel.as_ref()) {
        return Err(Error::new(
            Kind::Conflict,
            "canceled",
            "VLM request was canceled.",
        ));
    }
    match backend {
        VlmBackend::OpenAi {
            base_url,
            api_key,
            model,
        } => stream_openai(base_url, api_key.as_deref(), model, req).await,
        VlmBackend::CalciferRun {
            api,
            project_id,
            machine,
            checkpoint,
        } => stream_calcifer_run(api, project_id, machine, checkpoint, req).await,
    }
}

/// Executes a non-streaming VLM completion and returns the cleaned text (with `<think>` stripped).
pub(crate) async fn complete_chat(backend: &VlmBackend, req: ChatRequest) -> Result<String, Error> {
    if is_canceled(req.cancel.as_ref()) {
        return Err(Error::new(
            Kind::Conflict,
            "canceled",
            "VLM request was canceled.",
        ));
    }
    match backend {
        VlmBackend::OpenAi {
            base_url,
            api_key,
            model,
        } => complete_openai(base_url, api_key.as_deref(), model, req).await,
        VlmBackend::CalciferRun { .. } => {
            let mut stream = stream_chat(backend, req).await?;
            let mut out = String::new();
            while let Some(chunk) = stream.next().await {
                out.push_str(&chunk?);
            }
            Ok(out.trim().to_owned())
        }
    }
}

fn is_canceled(cancel: Option<&watch::Receiver<bool>>) -> bool {
    cancel.is_some_and(|rx| *rx.borrow())
}

async fn wait_canceled(cancel: Option<&mut watch::Receiver<bool>>) {
    match cancel {
        Some(rx) => {
            let _ = rx.wait_for(|v| *v).await;
        }
        None => std::future::pending::<()>().await,
    }
}

fn map_http_status_error(status: reqwest::StatusCode, body: &str) -> Error {
    let snippet: String = body.trim().chars().take(512).collect();
    let kind = if matches!(status.as_u16(), 401 | 403) {
        Kind::Credential
    } else {
        Kind::Unavailable
    };
    let msg = if snippet.is_empty() {
        format!("VLM backend returned HTTP {}", status.as_u16())
    } else {
        format!("VLM backend returned HTTP {}: {snippet}", status.as_u16())
    };
    Error::new(kind, "vlm_http_error", msg)
}

async fn send_openai_request(
    base_url: &str,
    api_key: Option<&str>,
    model: &str,
    req: &ChatRequest,
    stream: bool,
    mut cancel: Option<watch::Receiver<bool>>,
) -> Result<reqwest::Response, Error> {
    let client = http_client(req.timeout)?;
    let url = chat_completions_url(base_url);
    let payload = build_openai_payload(model, req, stream);
    let mut builder = client.post(&url).json(&payload);
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        builder = builder.bearer_auth(key);
    }
    let send_fut = builder.send();
    let response = tokio::select! {
        res = send_fut => res.map_err(|e| {
            let safe = e.without_url();
            tracing::warn!(error = %safe, "VLM HTTP request failed");
            Error::new(
                Kind::Unavailable,
                "vlm_request_failed",
                format!("Failed to reach configured VLM endpoint: {safe}"),
            )
        })?,
        () = wait_canceled(cancel.as_mut()) => {
            return Err(Error::new(Kind::Conflict, "canceled", "VLM request was canceled."));
        }
    };
    let status = response.status();
    if !status.is_success() {
        let body = response
            .text()
            .await
            .unwrap_or_default()
            .chars()
            .take(MAX_ERROR_BODY)
            .collect::<String>();
        return Err(map_http_status_error(status, &body));
    }
    Ok(response)
}

async fn complete_openai(
    base_url: &str,
    api_key: Option<&str>,
    model: &str,
    req: ChatRequest,
) -> Result<String, Error> {
    let deadline = Instant::now() + req.timeout;
    let mut cancel = req.cancel.clone();
    let response =
        send_openai_request(base_url, api_key, model, &req, false, cancel.clone()).await?;
    let body = tokio::select! {
        res = response.text() => res.map_err(|e| {
            Error::new(Kind::Unavailable, "vlm_read_failed", format!("Failed to read VLM response: {e}"))
        })?,
        () = tokio::time::sleep_until(deadline) => {
            return Err(Error::new(Kind::Unavailable, "vlm_timeout", "Timed out waiting for VLM response."));
        }
        () = wait_canceled(cancel.as_mut()) => {
            return Err(Error::new(Kind::Conflict, "canceled", "VLM request was canceled."));
        }
    };
    parse_openai_completion(&body)
}

struct OpenAiStreamState {
    bytes: BoxStream<'static, Result<bytes::Bytes, reqwest::Error>>,
    parser: SseParser,
    stripper: ThinkStripper,
    pending: VecDeque<Result<String, Error>>,
    deadline: Instant,
    cancel: Option<watch::Receiver<bool>>,
    done: bool,
}

async fn stream_openai(
    base_url: &str,
    api_key: Option<&str>,
    model: &str,
    req: ChatRequest,
) -> Result<BoxStream<'static, Result<String, Error>>, Error> {
    let deadline = Instant::now() + req.timeout;
    let cancel = req.cancel.clone();
    let response =
        send_openai_request(base_url, api_key, model, &req, true, cancel.clone()).await?;
    let state = OpenAiStreamState {
        bytes: response.bytes_stream().boxed(),
        parser: SseParser::default(),
        stripper: ThinkStripper::default(),
        pending: VecDeque::new(),
        deadline,
        cancel,
        done: false,
    };

    let s = stream::unfold(state, |mut st| async move {
        loop {
            if let Some(item) = st.pending.pop_front() {
                let is_err = item.is_err();
                if is_err {
                    st.done = true;
                }
                return Some((item, st));
            }
            if st.done {
                return None;
            }
            let next_chunk = tokio::select! {
                chunk = st.bytes.next() => chunk,
                () = tokio::time::sleep_until(st.deadline) => {
                    st.done = true;
                    return Some((Err(Error::new(Kind::Unavailable, "vlm_timeout", "Timed out while streaming from VLM backend.")), st));
                }
                () = wait_canceled(st.cancel.as_mut()) => {
                    st.done = true;
                    return Some((Err(Error::new(Kind::Conflict, "canceled", "VLM stream was canceled.")), st));
                }
            };
            match next_chunk {
                Some(Ok(chunk)) => match st.parser.push(&chunk) {
                    Ok(events) => {
                        for event in events {
                            match event {
                                SseEvent::Delta(delta) => {
                                    let visible = st.stripper.push(&delta);
                                    if !visible.is_empty() {
                                        st.pending.push_back(Ok(visible));
                                    }
                                }
                                SseEvent::Done => {
                                    let tail = st.stripper.finish();
                                    if !tail.is_empty() {
                                        st.pending.push_back(Ok(tail));
                                    }
                                    st.done = true;
                                    break;
                                }
                            }
                        }
                    }
                    Err(err) => {
                        st.done = true;
                        return Some((Err(err), st));
                    }
                },
                Some(Err(err)) => {
                    st.done = true;
                    return Some((
                        Err(Error::new(
                            Kind::Unavailable,
                            "vlm_stream_io",
                            format!("VLM stream interrupted: {err}"),
                        )),
                        st,
                    ));
                }
                None => {
                    if let Ok(events) = st.parser.finish() {
                        for event in events {
                            if let SseEvent::Delta(delta) = event {
                                let visible = st.stripper.push(&delta);
                                if !visible.is_empty() {
                                    st.pending.push_back(Ok(visible));
                                }
                            }
                        }
                    }
                    let tail = st.stripper.finish();
                    if !tail.is_empty() {
                        st.pending.push_back(Ok(tail));
                    }
                    st.done = true;
                }
            }
        }
    });

    Ok(s.boxed())
}

struct CalciferRunGuard {
    api: Arc<Api>,
    id: RunId,
    ended: bool,
}

impl Drop for CalciferRunGuard {
    fn drop(&mut self) {
        if !self.ended
            && let Err(err) = self.api.calcifer.cancel(&self.id)
        {
            tracing::warn!(run = %self.id, "canceling VLM run after caller dropped stream: {err}");
        }
    }
}

struct CalciferRunStreamState {
    guard: CalciferRunGuard,
    tail: broadcast::Receiver<(RunId, Event)>,
    stop: watch::Receiver<bool>,
    cancel: Option<watch::Receiver<bool>>,
    deadline: Instant,
    stripper: ThinkStripper,
    emitted_raw: String,
    pending: VecDeque<Result<String, Error>>,
    done: bool,
}

fn extract_qwen_result_text(result: Option<&Value>) -> Option<String> {
    let obj = result?.as_object()?;
    if let Some(texts) = obj.get("texts").and_then(Value::as_array)
        && let Some(first) = texts.first().and_then(Value::as_str)
    {
        return Some(first.to_owned());
    }
    obj.get("text").and_then(Value::as_str).map(str::to_owned)
}

async fn stream_calcifer_run(
    api: &Arc<Api>,
    project_id: &str,
    machine: &str,
    checkpoint: &str,
    req: ChatRequest,
) -> Result<BoxStream<'static, Result<String, Error>>, Error> {
    let deadline = Instant::now() + req.timeout;
    let mut image_digests = Vec::with_capacity(req.images.len());
    for img in &req.images {
        if let Some(sha) = &img.file_sha256 {
            image_digests.push(sha.clone());
        } else {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(img.base64.trim())
                .map_err(|_| {
                    Error::new(
                        Kind::Validation,
                        "vlm_invalid_image",
                        "VLM image is not valid base64.",
                    )
                })?;
            let api_stage = api.clone();
            let proj_stage = project_id.to_owned();
            let digest = tokio::task::spawn_blocking(move || {
                crate::runs::files::hold_in(&api_stage, &proj_stage, &bytes)
            })
            .await
            .map_err(|e| Error::new(Kind::Internal, "vlm_stage_task", e.to_string()))??;
            image_digests.push(digest.to_string());
        }
    }

    let mut input = Map::new();
    input.insert("prompt".into(), Value::String(req.user));
    if !req.system.trim().is_empty() {
        input.insert("system".into(), Value::String(req.system));
    }
    if !image_digests.is_empty() {
        input.insert(
            "images".into(),
            Value::Array(image_digests.into_iter().map(Value::String).collect()),
        );
    }
    input.insert("thinking".into(), Value::Bool(false));
    input.insert("max_tokens".into(), Value::from(req.max_tokens));
    input.insert(
        "temperature".into(),
        Value::from(f64::from(req.temperature)),
    );

    let ask = RunRequest {
        target: "qwen4/ask".to_owned(),
        on: vec![On::Machine(machine.to_owned())],
        hub: crate::runs::hub(api, ""),
        input: Some(input),
        terms: vec![format!("model.model={checkpoint}")],
        project: Some(project_id.to_owned()),
        ..Default::default()
    };

    let tail = api.calcifer.subscribe();
    let mut nonce = [0u8; 12];
    getrandom::fill(&mut nonce).expect("OS provides randomness");
    let key = format!("vlm-{}", hex::encode(nonce));
    let submitted = crate::runs::request(api, &key, ask).await?;
    if submitted.preparing {
        return Err(Error::new(
            Kind::Unavailable,
            "vlm_preparing",
            format!(
                "Machine {machine} is still installing or preparing the VLM runtime. Retry once it finishes."
            ),
        )
        .remedy("Wait for machine preparation to complete and retry."));
    }

    let mut pending = VecDeque::new();
    let mut stripper = ThinkStripper::default();
    let mut ended = false;
    let mut done = false;

    if matches!(
        submitted.run.status,
        Status::Completed | Status::Failed | Status::Canceled
    ) {
        ended = true;
        done = true;
        if submitted.run.status == Status::Completed {
            if let Some(full) = extract_qwen_result_text(submitted.run.result.as_ref()) {
                let mut visible = stripper.push(&full);
                visible.push_str(&stripper.finish());
                if !visible.is_empty() {
                    pending.push_back(Ok(visible));
                }
            }
        } else {
            let msg = submitted
                .run
                .reason
                .as_ref()
                .map(|r| r.message.clone())
                .unwrap_or_else(|| "VLM run failed on machine.".to_owned());
            pending.push_back(Err(Error::new(Kind::Unavailable, "vlm_run_failed", msg)));
        }
    }

    let state = CalciferRunStreamState {
        guard: CalciferRunGuard {
            api: api.clone(),
            id: submitted.run.id,
            ended,
        },
        tail,
        stop: api.stop_signal(),
        cancel: req.cancel,
        deadline,
        stripper,
        emitted_raw: String::new(),
        pending,
        done,
    };

    let s = stream::unfold(state, |mut st| async move {
        loop {
            if let Some(item) = st.pending.pop_front() {
                if item.is_err() {
                    st.done = true;
                }
                return Some((item, st));
            }
            if st.done {
                return None;
            }
            let received = tokio::select! {
                ev = st.tail.recv() => ev,
                () = tokio::time::sleep_until(st.deadline) => {
                    st.done = true;
                    return Some((Err(Error::new(Kind::Unavailable, "vlm_timeout", "Timed out waiting for VLM machine run.")), st));
                }
                () = wait_canceled(Some(&mut st.stop)) => {
                    st.done = true;
                    return Some((Err(Error::new(Kind::Unavailable, "calcifer_stopping", "Calcifer is stopping.")), st));
                }
                () = wait_canceled(st.cancel.as_mut()) => {
                    st.done = true;
                    return Some((Err(Error::new(Kind::Conflict, "canceled", "VLM request was canceled.")), st));
                }
            };

            match received {
                Ok((id, event)) if id == st.guard.id => match event {
                    Event::OutputTextDelta { delta, .. } => {
                        if !delta.is_empty() {
                            st.emitted_raw.push_str(&delta);
                            let visible = st.stripper.push(&delta);
                            if !visible.is_empty() {
                                st.pending.push_back(Ok(visible));
                            }
                        }
                    }
                    Event::Completed { run, .. } => {
                        st.guard.ended = true;
                        st.done = true;
                        if let Some(full) = extract_qwen_result_text(run.result.as_ref())
                            && let Some(rest) = full.strip_prefix(st.emitted_raw.as_str())
                            && !rest.is_empty()
                        {
                            let visible = st.stripper.push(rest);
                            if !visible.is_empty() {
                                st.pending.push_back(Ok(visible));
                            }
                        }
                        let tail = st.stripper.finish();
                        if !tail.is_empty() {
                            st.pending.push_back(Ok(tail));
                        }
                    }
                    Event::Failed { run, .. } | Event::Canceled { run, .. } => {
                        st.guard.ended = true;
                        st.done = true;
                        let msg = run
                            .reason
                            .as_ref()
                            .map(|r| r.message.clone())
                            .unwrap_or_else(|| "VLM machine run did not complete.".to_owned());
                        st.pending.push_back(Err(Error::new(
                            Kind::Unavailable,
                            "vlm_run_failed",
                            msg,
                        )));
                    }
                    _ => {}
                },
                Ok(_) => {}
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    // Recover any missed deltas or terminal state from the run record.
                    if let Ok(Some(row)) = st
                        .guard
                        .api
                        .calcifer
                        .run_store(st.guard.id.as_str())
                        .and_then(|store| store.run(st.guard.id.as_str()))
                        && let Ok(run) = st.guard.api.calcifer.record(&row)
                    {
                        if let Some(first_text) = run.text.first()
                            && let Some(rest) =
                                first_text.text.strip_prefix(st.emitted_raw.as_str())
                            && !rest.is_empty()
                        {
                            st.emitted_raw.push_str(rest);
                            let visible = st.stripper.push(rest);
                            if !visible.is_empty() {
                                st.pending.push_back(Ok(visible));
                            }
                        }
                        if matches!(
                            run.status,
                            Status::Completed | Status::Failed | Status::Canceled
                        ) {
                            st.guard.ended = true;
                            st.done = true;
                            if run.status == Status::Completed {
                                if let Some(full) = extract_qwen_result_text(run.result.as_ref())
                                    && let Some(rest) = full.strip_prefix(st.emitted_raw.as_str())
                                    && !rest.is_empty()
                                {
                                    let visible = st.stripper.push(rest);
                                    if !visible.is_empty() {
                                        st.pending.push_back(Ok(visible));
                                    }
                                }
                                let tail = st.stripper.finish();
                                if !tail.is_empty() {
                                    st.pending.push_back(Ok(tail));
                                }
                            } else {
                                let msg = run
                                    .reason
                                    .as_ref()
                                    .map(|r| r.message.clone())
                                    .unwrap_or_else(|| "VLM machine run failed.".to_owned());
                                st.pending.push_back(Err(Error::new(
                                    Kind::Unavailable,
                                    "vlm_run_failed",
                                    msg,
                                )));
                            }
                        }
                    }
                }
                Err(broadcast::error::RecvError::Closed) => {
                    st.done = true;
                }
            }
        }
    });

    Ok(s.boxed())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_from_vars_prefers_explicit_vlm_then_llama_then_none() {
        let byok = VlmBackend::resolve_from_vars(
            Some("https://vlm.example.com/v1"),
            Some("sk-secret"),
            Some("custom-model"),
            Some("http://127.0.0.1:8080"),
            Some("llama-key"),
        );
        match byok {
            Some(VlmBackend::OpenAi {
                base_url,
                api_key,
                model,
            }) => {
                assert_eq!(base_url, "https://vlm.example.com/v1");
                assert_eq!(api_key.as_deref(), Some("sk-secret"));
                assert_eq!(model, "custom-model");
            }
            other => panic!("expected OpenAi BYOK backend, got {other:?}"),
        }

        // `COZY_VLM_API_KEY` must NEVER leak onto the `COZY_LLAMA_URL` fallback branch.
        let llama = VlmBackend::resolve_from_vars(
            Some("   "),
            Some("sk-byok-secret-must-not-leak"),
            None,
            Some("http://127.0.0.1:8080"),
            None,
        );
        match llama {
            Some(VlmBackend::OpenAi {
                base_url,
                api_key,
                model,
            }) => {
                assert_eq!(base_url, "http://127.0.0.1:8080");
                assert_eq!(api_key, None);
                assert_eq!(model, DEFAULT_VLM_MODEL);
            }
            other => panic!("expected OpenAi llama backend, got {other:?}"),
        }

        let llama_with_own_key = VlmBackend::resolve_from_vars(
            None,
            Some("sk-byok-secret"),
            None,
            Some("http://127.0.0.1:8080"),
            Some("sk-llama-local"),
        );
        match llama_with_own_key {
            Some(VlmBackend::OpenAi { api_key, .. }) => {
                assert_eq!(api_key.as_deref(), Some("sk-llama-local"));
            }
            other => panic!("expected OpenAi llama backend with own key, got {other:?}"),
        }

        assert!(VlmBackend::resolve_from_vars(None, None, None, None, None).is_none());
    }

    #[test]
    fn sse_parser_rejects_oversized_lines() {
        let mut parser = SseParser::default();
        let oversized = vec![b'a'; MAX_SSE_LINE_BYTES + 1];
        let err = parser.push(&oversized).unwrap_err();
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "vlm_stream_line_too_long");
    }

    #[test]
    fn chat_completions_url_normalizes_trailing_slashes_and_v1() {
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8080"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8080/"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("https://api.example.com/v1/"),
            "https://api.example.com/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("https://api.example.com/v1/chat/completions"),
            "https://api.example.com/v1/chat/completions"
        );
    }

    #[test]
    fn build_openai_payload_supports_text_only_and_multimodal_images() {
        let text_req = ChatRequest {
            system: "You are a prompt expert.".into(),
            user: "Expand <hero> walking in rain".into(),
            images: vec![],
            max_tokens: 512,
            temperature: 0.4,
            timeout: DEFAULT_TIMEOUT,
            cancel: None,
        };
        let payload = build_openai_payload("qwen4", &text_req, true);
        assert_eq!(payload["model"], json!("qwen4"));
        assert_eq!(payload["stream"], json!(true));
        assert_eq!(payload["max_tokens"], json!(512));
        assert_eq!(payload["messages"].as_array().unwrap().len(), 2);
        assert_eq!(payload["messages"][0]["role"], json!("system"));
        assert_eq!(
            payload["messages"][1]["content"],
            json!("Expand <hero> walking in rain")
        );

        // Minimal PNG header so `infer` detects `image/png`.
        let png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";
        let img = VlmImage::from_bytes(png_bytes, Some("sha256:abc".into()));
        assert_eq!(img.mime_type, "image/png");
        let mm_req = ChatRequest {
            images: vec![img.clone()],
            ..text_req
        };
        let mm_payload = build_openai_payload("qwen4", &mm_req, false);
        assert_eq!(mm_payload["stream"], json!(false));
        let parts = mm_payload["messages"][1]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], json!("image_url"));
        assert_eq!(parts[0]["image_url"]["url"], json!(img.data_uri()));
        assert_eq!(parts[1]["type"], json!("text"));
        assert_eq!(parts[1]["text"], json!("Expand <hero> walking in rain"));
    }

    #[test]
    fn think_stripper_handles_split_tags_mentions_and_unclosed_blocks() {
        // Tag split arbitrarily across chunk boundaries, with leading newlines after </think>,
        // while preserving `<hero>` and `<edit:hero>` mention brackets intact!
        let chunks = [
            "<th",
            "ink>internal reasoning <hero>",
            " more thought</th",
            "ink>\n\nA cinematic shot of <",
            "hero> beside <edit:hero>",
            " in golden light.<think>tail thought",
            "</think> Done.",
        ];
        let mut stripper = ThinkStripper::default();
        let mut out = String::new();
        for c in chunks {
            out.push_str(&stripper.push(c));
        }
        out.push_str(&stripper.finish());
        assert_eq!(
            out,
            "A cinematic shot of <hero> beside <edit:hero> in golden light. Done."
        );

        // Unclosed `<think>` at end of stream must never leak reasoning traces.
        assert_eq!(
            strip_think_blocks("Visible prompt <hero> <think>leaked reasoning"),
            "Visible prompt <hero> "
        );

        // Pure visible text with `<` mentions passes through cleanly.
        assert_eq!(
            strip_think_blocks("Keep <edit:mara> holding <sword>"),
            "Keep <edit:mara> holding <sword>"
        );
    }

    #[test]
    fn sse_parser_handles_deltas_split_lines_comments_done_and_errors() {
        let mut parser = SseParser::default();

        // Split across TCP chunks and CRLF line endings + comment heartbeat + reasoning_content ignored.
        let part1 = b": keep-alive\r\n\r\ndata: {\"choices\":[{\"delta\":{\"reasoning_content\":\"secret\"}}]}\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"Hel";
        let part2 = b"lo \"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"<hero>\"}}]}\ndata: [DONE]\n";

        let ev1 = parser.push(part1).unwrap();
        assert!(ev1.is_empty());

        let ev2 = parser.push(part2).unwrap();
        assert_eq!(
            ev2,
            vec![
                SseEvent::Delta("Hello ".into()),
                SseEvent::Delta("<hero>".into()),
                SseEvent::Done,
            ]
        );

        // Stream-level JSON error produces an actionable Unavailable error.
        let mut err_parser = SseParser::default();
        let err = err_parser
            .push(b"data: {\"error\":{\"message\":\"context length exceeded\"}}\n")
            .unwrap_err();
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "vlm_stream_error");
        assert!(err.message.contains("context length exceeded"));
    }

    #[test]
    fn parse_openai_completion_strips_think_and_reports_errors() {
        let ok_body = r#"{"choices":[{"message":{"content":"<think>plan</think>\n\nA tall red-haired woman in a waxed canvas coat."}}]}"#;
        assert_eq!(
            parse_openai_completion(ok_body).unwrap(),
            "A tall red-haired woman in a waxed canvas coat."
        );

        let err_body = r#"{"error":{"message":"invalid api key"}}"#;
        let err = parse_openai_completion(err_body).unwrap_err();
        assert_eq!(err.code, "vlm_error");
        assert!(err.message.contains("invalid api key"));

        let empty_body = r#"{"choices":[]}"#;
        let err_empty = parse_openai_completion(empty_body).unwrap_err();
        assert_eq!(err_empty.code, "vlm_empty_response");
    }

    #[test]
    fn debug_redacts_api_key() {
        let backend = VlmBackend::OpenAi {
            base_url: "https://example.com/v1".into(),
            api_key: Some("super-secret-token".into()),
            model: DEFAULT_VLM_MODEL.into(),
        };
        let rendered = format!("{backend:?}");
        assert!(!rendered.contains("super-secret-token"));
        assert!(rendered.contains("[redacted]"));
    }
}
