//! Native HTTP/2 (`reqwest` + `tokio`) backend for `cozy-sdk`.

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use base64::Engine as _;
use futures_util::StreamExt as _;
use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};
use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};
use tokio::sync::Semaphore;

use crate::artifact::{ArtifactBackend, ScopedArtifact};
use crate::ctx::{CallOutput, LaunchWorkflowOptions};
use crate::error::CozyError;
use crate::types::{
    ArtifactRef, CallSpec, LOCAL_FILE_SENTINEL_KEY, LlmRequest, LlmResponse, LogLevel, MediaInput,
    RewriteRequest, RewriteResponse, STAGED_INPUT_PREFIX, WorkflowEvent, WorkflowEventKind,
    WorkflowList, WorkflowRequest, WorkflowState, extract_text_result, normalize_target,
    validate_memo_key, validate_wasm_bytes,
};

const DEFAULT_MAX_BATCH_CONCURRENCY: usize = 8;
const MAX_PREPARE_RETRIES: usize = 5;
const DEFAULT_LLM_TARGET: &str = "qwen3.5/ask";

/// Configuration for connecting a native [`crate::CozyCtx`] to Calcifer / Engine over HTTP/2.
#[derive(Clone, Debug)]
pub struct ClientConfig {
    /// Explicit Calcifer HTTP(S) base URL (overrides `COZY_API_URL` and `calcifer.lock.holder`).
    pub base_url: Option<String>,
    /// Explicit Calcifer bearer token (overrides `COZY_API_TOKEN` and `calcifer.lock.holder`).
    pub token: Option<String>,
    /// Explicit path to `calcifer.lock.holder` for auto-discovery.
    pub holder_path: Option<PathBuf>,
    /// Explicit Cozy project ID or name (overrides `COZY_PROJECT` and `/v1/projects` discovery).
    pub project: Option<String>,
    /// Maximum concurrent in-flight HTTP calls during [`crate::CozyCtx::join_all`] (default: 8).
    pub max_batch_concurrency: usize,
    /// Optional directory for persisting `memo_put`/`memo_get` entries across native process runs.
    pub memo_dir: Option<PathBuf>,
    /// Optional workflow parameters JSON exposed via `ctx.params_json()` / `ctx.params()`.
    pub params: Value,
    /// Optional named input artifacts exposed via `ctx.get_input(name)`.
    pub inputs: BTreeMap<String, ArtifactRef>,
    /// Request timeout for non-streaming HTTP calls (default: 60s).
    pub request_timeout: Duration,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            base_url: None,
            token: None,
            holder_path: None,
            project: None,
            max_batch_concurrency: DEFAULT_MAX_BATCH_CONCURRENCY,
            memo_dir: None,
            params: Value::Object(Map::new()),
            inputs: BTreeMap::new(),
            request_timeout: Duration::from_secs(60),
        }
    }
}

impl ClientConfig {
    /// Configure an explicit HTTP(S) base URL (for example `http://127.0.0.1:8080`).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Configure an explicit bearer token.
    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        self.token = Some(token.into());
        self
    }

    /// Configure an explicit Cozy project ID or name.
    pub fn with_project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    /// Configure maximum parallel fan-out concurrency for `join_all`.
    pub fn with_max_batch_concurrency(mut self, max: usize) -> Self {
        self.max_batch_concurrency = max.clamp(1, 32);
        self
    }

    /// Configure an optional disk directory for native `memo_get`/`memo_put` persistence.
    pub fn with_memo_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.memo_dir = Some(dir.into());
        self
    }

    /// Supply workflow JSON parameters for native runs.
    pub fn with_params(mut self, params: Value) -> Self {
        self.params = params;
        self
    }

    /// Register a named input artifact for native runs.
    pub fn with_input(mut self, name: impl Into<String>, art: ArtifactRef) -> Self {
        self.inputs.insert(name.into(), art);
        self
    }
}

#[derive(Debug, Deserialize)]
struct HolderRecord {
    address: String,
    #[serde(default)]
    token: String,
}

#[derive(Debug, Deserialize)]
struct ProjectsResponse {
    #[serde(default)]
    projects: Vec<ProjectEntry>,
}

#[derive(Debug, Deserialize)]
struct ProjectEntry {
    id: String,
}

#[derive(Debug, Clone, Deserialize)]
struct OutputItemWire {
    #[serde(default)]
    id: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    index: u32,
    #[serde(default)]
    length: Option<u64>,
    #[serde(default)]
    media_type: Option<String>,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    width: Option<u32>,
    #[serde(default)]
    height: Option<u32>,
    #[serde(default)]
    duration_ms: Option<u64>,
    #[serde(default)]
    artifact: Option<String>,
    #[serde(default)]
    run_ref: Option<String>,
    #[serde(default)]
    lease_id: Option<String>,
    #[serde(default)]
    lease_expires_at_ms: Option<i64>,
}

impl OutputItemWire {
    fn into_artifact_ref(self, run_id: &str, machine: Option<&str>) -> ArtifactRef {
        let id = if let Some(ref art) = self.artifact
            && !art.is_empty()
        {
            art.clone()
        } else if let Some(ref sha) = self.sha256
            && !sha.is_empty()
        {
            if sha.starts_with("artifact:") {
                sha.clone()
            } else if sha.starts_with("sha256:") {
                format!("artifact:{sha}")
            } else {
                format!("artifact:sha256:{sha}")
            }
        } else if let Some(ref rr) = self.run_ref
            && !rr.is_empty()
        {
            rr.clone()
        } else if self.index == 0 {
            format!("run:{run_id}/{}", self.name)
        } else {
            format!("run:{run_id}/{}/{}", self.name, self.index)
        };

        let sha256 = self.sha256.or_else(|| {
            id.strip_prefix("artifact:")
                .filter(|s| s.starts_with("sha256:"))
                .map(str::to_owned)
        });

        ArtifactRef {
            id,
            media_type: self.media_type.filter(|s| !s.is_empty()),
            run_id: Some(run_id.to_owned()),
            output: (!self.name.is_empty()).then_some(self.name),
            index: self.index,
            sha256,
            run_ref: self.run_ref,
            lease_id: self.lease_id,
            lease_expires_at_ms: self.lease_expires_at_ms,
            machine: machine.map(str::to_owned),
            url: self.url,
            length: self.length,
            width: self.width,
            height: self.height,
            duration_ms: self.duration_ms,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RunReasonWire {
    #[serde(default)]
    code: String,
    #[serde(default)]
    message: String,
}

#[derive(Debug, Clone, Deserialize)]
struct RunRecordWire {
    id: String,
    status: String,
    #[serde(default)]
    machine: Option<String>,
    #[serde(default)]
    reason: Option<RunReasonWire>,
    #[serde(default)]
    output: Vec<OutputItemWire>,
    #[serde(default)]
    result: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct SubmittedWire {
    run: RunRecordWire,
    #[serde(default)]
    preparing: bool,
}

#[derive(Debug, Deserialize)]
struct RunEventWire {
    #[serde(rename = "type", default)]
    event_type: String,
    #[serde(default)]
    run: Option<RunRecordWire>,
    #[serde(default)]
    item: Option<OutputItemWire>,
    #[serde(default)]
    delta: Option<String>,
    #[serde(default)]
    attempt: Option<u32>,
    #[serde(default)]
    output_index: u32,
    #[serde(default)]
    item_id: String,
    #[serde(default)]
    byte_offset: Option<usize>,
}

/// What a run's text outputs have said: each word once, and all of them one attempt's, for a later one starts them over.
#[derive(Debug, Default)]
struct Said {
    attempt: u32,
    texts: BTreeMap<(u32, String), String>,
}

impl Said {
    fn hear(&mut self, event: RunEventWire) {
        let Some(delta) = event.delta else {
            return;
        };
        let attempt = event.attempt.unwrap_or_default();
        if attempt < self.attempt {
            return;
        }
        if attempt > self.attempt {
            *self = Self {
                attempt,
                ..Self::default()
            };
        }
        if event.event_type != "output_text.delta" {
            return;
        }
        let text = self
            .texts
            .entry((event.output_index, event.item_id))
            .or_default();
        let known = text
            .len()
            .checked_sub(event.byte_offset.unwrap_or(text.len()));
        if let Some(new) = known.and_then(|known| delta.get(known..)) {
            text.push_str(new);
        }
    }

    fn text(self) -> String {
        self.texts.into_values().collect()
    }
}

fn encode_segment(segment: &str) -> String {
    utf8_percent_encode(segment, NON_ALPHANUMERIC).to_string()
}

fn normalize_base_url(raw: &str, allow_implicit_http: bool) -> Result<String, CozyError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CozyError::validation("invalid_url", "URL cannot be empty"));
    }
    let candidate = if allow_implicit_http && !trimmed.contains("://") {
        format!("http://{trimmed}")
    } else {
        trimmed.to_owned()
    };
    let parsed = url::Url::parse(&candidate).map_err(|e| {
        CozyError::validation(
            "invalid_url",
            format!("invalid HTTP(S) URL {raw:?}: {e}"),
        )
    })?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return Err(CozyError::validation(
            "invalid_url",
            format!("only http:// and https:// URLs are allowed, got {raw:?}"),
        ));
    }
    Ok(parsed.as_str().trim_end_matches('/').to_owned())
}

fn default_holder_path() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(cozy_home) = std::env::var("COZY_HOME") {
        let trimmed = cozy_home.trim();
        if !trimmed.is_empty() {
            candidates.push(PathBuf::from(trimmed).join("run").join("calcifer.lock.holder"));
        }
    } else {
        #[cfg(target_os = "linux")]
        if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() && Path::new(trimmed).is_absolute() {
                candidates.push(PathBuf::from(trimmed).join("cozy").join("calcifer.lock.holder"));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                candidates.push(
                    PathBuf::from(trimmed)
                        .join(".cozy")
                        .join("run")
                        .join("calcifer.lock.holder"),
                );
            }
        }
    }
    for cand in &candidates {
        if cand.is_file() {
            return Some(cand.clone());
        }
    }
    candidates.into_iter().next()
}

fn resolve_connection(config: &ClientConfig) -> Result<(String, Option<String>), CozyError> {
    let explicit_url = config
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            std::env::var("COZY_API_URL")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        });
    let explicit_token = config
        .token
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            std::env::var("COZY_API_TOKEN")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        });

    if let Some(url) = explicit_url {
        return Ok((normalize_base_url(&url, false)?, explicit_token));
    }

    let holder_path = config
        .holder_path
        .clone()
        .or_else(default_holder_path)
        .ok_or_else(|| {
            CozyError::unavailable(
                "calcifer_not_running",
                "cannot auto-discover Calcifer lock holder; set COZY_API_URL or pass ClientConfig::with_base_url",
                true,
            )
        })?;
    let raw = std::fs::read_to_string(&holder_path).map_err(|e| {
        CozyError::unavailable(
            "calcifer_not_running",
            format!("cannot read Calcifer lock holder {}: {e}", holder_path.display()),
            true,
        )
    })?;
    let holder: HolderRecord = serde_json::from_str(raw.trim()).map_err(|e| {
        CozyError::unavailable(
            "calcifer_holder_invalid",
            format!("invalid Calcifer lock holder JSON {}: {e}", holder_path.display()),
            false,
        )
    })?;
    let base_url = normalize_base_url(&holder.address, true)?;
    let token = explicit_token.or_else(|| {
        let t = holder.token.trim();
        (!t.is_empty()).then(|| t.to_owned())
    });
    Ok((base_url, token))
}

fn guess_media_type(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("avif") => "image/avif",
        Some("mp4") => "video/mp4",
        Some("webm") => "video/webm",
        Some("wav") => "audio/wav",
        Some("mp3") => "audio/mpeg",
        Some("flac") => "audio/flac",
        Some("ogg") => "audio/ogg",
        Some("json") => "application/json",
        Some("txt") => "text/plain",
        Some("wasm") => "application/wasm",
        _ => "application/octet-stream",
    }
}

/// The memo entry of a call with a key: its target's and input's too.
fn call_memo(key: &str, target: &str, input: &Value) -> Result<String, CozyError> {
    validate_memo_key(key)?;
    let call = serde_json::json!([key, target, input]).to_string();
    Ok(format!("call:{}", hex::encode(Sha256::digest(call.as_bytes()))))
}

fn new_idempotency_key() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let digest = Sha256::digest(format!("cozy-sdk-{pid}-{nanos}-{seq}").as_bytes());
    hex::encode(&digest[..16])
}

#[derive(Debug, Default)]
struct SseFrame {
    event: Option<String>,
    data: String,
}

struct SseParser {
    buffer: String,
    event: Option<String>,
    data_lines: Vec<String>,
}

impl SseParser {
    fn new() -> Self {
        Self {
            buffer: String::new(),
            event: None,
            data_lines: Vec::new(),
        }
    }

    fn push_bytes(&mut self, bytes: &[u8]) -> Vec<SseFrame> {
        let mut frames = Vec::new();
        self.buffer.push_str(&String::from_utf8_lossy(bytes));
        while let Some(nl) = self.buffer.find('\n') {
            let line = self.buffer[..nl].trim_end_matches('\r').to_owned();
            self.buffer.drain(..=nl);
            if let Some(frame) = self.process_line(&line) {
                frames.push(frame);
            }
        }
        frames
    }

    fn finish(&mut self) -> Vec<SseFrame> {
        let mut frames = Vec::new();
        if !self.buffer.is_empty() {
            let rem = std::mem::take(&mut self.buffer);
            let line = rem.trim_end_matches('\r');
            if let Some(frame) = self.process_line(line) {
                frames.push(frame);
            }
        }
        if let Some(frame) = self.flush() {
            frames.push(frame);
        }
        frames
    }

    fn process_line(&mut self, line: &str) -> Option<SseFrame> {
        if line.is_empty() {
            return self.flush();
        }
        if line.starts_with(':') {
            return None;
        }
        let (field, raw_val) = match line.split_once(':') {
            Some((k, v)) => (k, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => self.event = Some(raw_val.to_owned()),
            "data" => self.data_lines.push(raw_val.to_owned()),
            _ => {}
        }
        None
    }

    fn flush(&mut self) -> Option<SseFrame> {
        if self.data_lines.is_empty() {
            self.event = None;
            return None;
        }
        let frame = SseFrame {
            event: self.event.take(),
            data: self.data_lines.join("\n"),
        };
        self.data_lines.clear();
        Some(frame)
    }
}

/// Shared native HTTP/2 state backing [`crate::CozyCtx`] and its [`ScopedArtifact`] handles.
pub(crate) struct NativeBackend {
    http: reqwest::Client,
    base_url: String,
    token: Option<String>,
    explicit_project: Option<String>,
    resolved_project: tokio::sync::RwLock<Option<String>>,
    max_batch_concurrency: usize,
    memo_store: RwLock<HashMap<String, Vec<u8>>>,
    memo_dir: Option<PathBuf>,
    params: Value,
    inputs: BTreeMap<String, ArtifactRef>,
    emitted_outputs: RwLock<BTreeMap<String, ArtifactRef>>,
}

impl NativeBackend {
    pub(crate) fn new(config: ClientConfig) -> Result<Arc<Self>, CozyError> {
        let (base_url, token) = resolve_connection(&config)?;
        let mut default_headers = HeaderMap::new();
        let proc_tag = format!("cozy-sdk-rust/{}", std::process::id());
        if let Ok(hv) = HeaderValue::from_str(&proc_tag) {
            default_headers.insert("Cozy-Process", hv);
        }
        if let Some(ref tok) = token
            && let Ok(hv) = HeaderValue::from_str(&format!("Bearer {tok}"))
        {
            default_headers.insert(AUTHORIZATION, hv);
        }
        let http = reqwest::Client::builder()
            .default_headers(default_headers)
            .http2_adaptive_window(true)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| CozyError::Io(format!("failed to build HTTP client: {e}")))?;

        let explicit_project = config
            .project
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                std::env::var("COZY_PROJECT")
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
            });

        Ok(Arc::new(Self {
            http,
            base_url,
            token,
            explicit_project,
            resolved_project: tokio::sync::RwLock::new(None),
            max_batch_concurrency: config.max_batch_concurrency.clamp(1, 32),
            memo_store: RwLock::new(HashMap::new()),
            memo_dir: config.memo_dir,
            params: config.params,
            inputs: config.inputs,
            emitted_outputs: RwLock::new(BTreeMap::new()),
        }))
    }

    pub(crate) fn base_url(&self) -> &str {
        &self.base_url
    }

    pub(crate) fn params_json(&self) -> String {
        self.params.to_string()
    }

    pub(crate) fn get_input(self: &Arc<Self>, name: &str) -> Option<ScopedArtifact> {
        self.inputs.get(name).cloned().map(|info| {
            let mut art = ScopedArtifact::new_native(info, Some(Arc::clone(self) as Arc<dyn ArtifactBackend>));
            art.persist();
            art
        })
    }

    pub(crate) fn emit_output(&self, name: &str, art: &mut ScopedArtifact) -> Result<(), CozyError> {
        if name.trim().is_empty() {
            return Err(CozyError::validation(
                "invalid_output_name",
                "output name must not be empty",
            ));
        }
        art.persist();
        let mut guard = self
            .emitted_outputs
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.insert(name.to_owned(), art.artifact_ref());
        Ok(())
    }

    pub(crate) fn emitted_outputs(&self) -> BTreeMap<String, ArtifactRef> {
        self.emitted_outputs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    async fn send_checked(
        &self,
        req: reqwest::RequestBuilder,
        method: &str,
        path: &str,
    ) -> Result<reqwest::Response, CozyError> {
        let resp = req.send().await.map_err(|e| {
            CozyError::unavailable(
                "calcifer_unreachable",
                format!("{method} {path} failed to reach {}: {e}", self.base_url),
                true,
            )
        })?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(CozyError::from_http_response(
                status.as_u16(),
                &body,
                &format!("{method} {path} failed with HTTP {}", status.as_u16()),
            ));
        }
        Ok(resp)
    }

    async fn resolve_project(&self, auto_discover: bool) -> Result<Option<String>, CozyError> {
        if let Some(ref p) = self.explicit_project {
            return Ok(Some(p.clone()));
        }
        if let Some(ref cached) = *self.resolved_project.read().await {
            return Ok(Some(cached.clone()));
        }
        if !auto_discover {
            return Ok(None);
        }
        let resp = self
            .send_checked(
                self.http
                    .get(self.url("/v1/projects"))
                    .query(&[("limit", "1")])
                    .header(ACCEPT, "application/json"),
                "GET",
                "/v1/projects",
            )
            .await?;
        let data: ProjectsResponse = resp.json().await.map_err(|e| {
            CozyError::validation("invalid_response", format!("GET /v1/projects invalid JSON: {e}"))
        })?;
        if let Some(first) = data.projects.into_iter().find(|p| !p.id.is_empty()) {
            let mut guard = self.resolved_project.write().await;
            *guard = Some(first.id.clone());
            return Ok(Some(first.id));
        }
        Ok(None)
    }

    pub(crate) async fn upload_bytes(
        &self,
        bytes: &[u8],
        media_type: &str,
        project: Option<&str>,
    ) -> Result<String, CozyError> {
        let digest = format!("sha256:{}", hex::encode(Sha256::digest(bytes)));
        let path = match project {
            Some(_) => format!("/v1/project-files/{}", encode_segment(&digest)),
            None => format!("/v1/files/{}", encode_segment(&digest)),
        };
        let mut req = self
            .http
            .put(self.url(&path))
            .header(CONTENT_TYPE, media_type)
            .header(ACCEPT, "application/json")
            .body(bytes.to_vec());
        if let Some(p) = project {
            req = req.query(&[("project", p)]);
        }
        if !bytes.is_empty() {
            req = req.header(
                "Content-Range",
                format!("bytes 0-{}/{}", bytes.len() - 1, bytes.len()),
            );
        }
        let resp = self.send_checked(req, "PUT", &path).await?;
        let text = resp.text().await.unwrap_or_default();
        if let Ok(val) = serde_json::from_str::<Value>(&text)
            && let Some(d) = val.get("digest").and_then(Value::as_str)
            && !d.is_empty()
        {
            return Ok(d.to_owned());
        }
        Ok(digest)
    }

    pub(crate) async fn upload_file(
        &self,
        path: &Path,
        project: Option<&str>,
    ) -> Result<String, CozyError> {
        let bytes = tokio::fs::read(path)
            .await
            .map_err(|e| CozyError::Io(format!("cannot read input file {}: {e}", path.display())))?;
        let mime = guess_media_type(path);
        self.upload_bytes(&bytes, mime, project).await
    }

    fn prepare_json_value<'a>(
        &'a self,
        value: Value,
        project: Option<&'a str>,
    ) -> Pin<Box<dyn Future<Output = Result<Value, CozyError>> + Send + 'a>> {
        Box::pin(async move {
            match value {
                Value::Object(map) => {
                    if map.len() == 1
                        && let Some(raw_path) =
                            map.get(LOCAL_FILE_SENTINEL_KEY).and_then(Value::as_str)
                    {
                        let digest = self.upload_file(Path::new(raw_path), project).await?;
                        return Ok(Value::String(digest));
                    }
                    let mut out = Map::with_capacity(map.len());
                    for (k, v) in map {
                        out.insert(k, self.prepare_json_value(v, project).await?);
                    }
                    Ok(Value::Object(out))
                }
                Value::Array(items) => {
                    let mut out = Vec::with_capacity(items.len());
                    for item in items {
                        out.push(self.prepare_json_value(item, project).await?);
                    }
                    Ok(Value::Array(out))
                }
                other => Ok(other),
            }
        })
    }

    pub(crate) async fn call(self: &Arc<Self>, spec: CallSpec) -> Result<CallOutput, CozyError> {
        let target = normalize_target(&spec.target)?;
        let memo = spec.memo_key.as_deref().map(|key| call_memo(key, &target, &spec.input)).transpose()?;
        if let Some(ref key) = memo {
            if let Some(cached_bytes) = self.memo_get(key)?
                && let Ok(cached) = serde_json::from_slice::<CachedCallWire>(&cached_bytes)
            {
                let artifacts = cached
                    .artifacts
                    .into_iter()
                    .map(|info| {
                        let mut art = ScopedArtifact::new_native(
                            info,
                            Some(Arc::clone(self) as Arc<dyn ArtifactBackend>),
                        );
                        art.persist();
                        art
                    })
                    .collect();
                return Ok(CallOutput {
                    result: cached.result,
                    artifacts,
                    run_id: cached.run_id,
                    streamed_text: cached.streamed_text,
                });
            }
        }

        let is_maintenance = target.starts_with("cozy/");
        let project = self.resolve_project(!is_maintenance).await?;
        if !is_maintenance && project.is_none() {
            return Err(CozyError::validation(
                "project_required",
                "running a Cozy model requires a project; pass ClientConfig::with_project or set COZY_PROJECT",
            ));
        }

        let prepared_input = self
            .prepare_json_value(spec.input, project.as_deref())
            .await?;
        let mut body = Map::new();
        body.insert("target".into(), Value::String(target.clone()));
        if let Value::Object(ref obj) = prepared_input {
            if !obj.is_empty() {
                body.insert("input".into(), prepared_input);
            }
        } else if !prepared_input.is_null() {
            body.insert("input".into(), prepared_input);
        }

        let submit_path = match project.as_deref() {
            Some(p) => format!("/v1/projects/{}/runs/submit", encode_segment(p)),
            None => "/v1/runs".to_owned(),
        };
        let idem_key = new_idempotency_key();
        let mut prepares = 0usize;

        let (final_run, streamed_text) = loop {
            let resp = self
                .send_checked(
                    self.http
                        .post(self.url(&submit_path))
                        .header(ACCEPT, "application/json")
                        .header("Idempotency-Key", &idem_key)
                        .json(&Value::Object(body.clone())),
                    "POST",
                    &submit_path,
                )
                .await?;
            let submitted: SubmittedWire = resp.json().await.map_err(|e| {
                CozyError::validation(
                    "invalid_response",
                    format!("POST {submit_path} invalid JSON: {e}"),
                )
            })?;

            if submitted.preparing {
                prepares += 1;
                if prepares > MAX_PREPARE_RETRIES {
                    return Err(CozyError::host(
                        "prepare_loop_exceeded",
                        format!("exceeded {MAX_PREPARE_RETRIES} prepare retries for {target}"),
                        false,
                    ));
                }
                let (prep_final, _) = if is_terminal_run_status(&submitted.run.status) {
                    (submitted.run, String::new())
                } else {
                    self.follow_run(submitted.run, project.as_deref()).await?
                };
                check_run_terminal_failure(&prep_final)?;
                continue;
            }

            if is_terminal_run_status(&submitted.run.status) {
                check_run_terminal_failure(&submitted.run)?;
                break (submitted.run, String::new());
            }

            let (done, text) = self.follow_run(submitted.run, project.as_deref()).await?;
            check_run_terminal_failure(&done)?;
            break (done, text);
        };

        let machine = final_run.machine.as_deref();
        let run_id = final_run.id.clone();
        let artifact_refs: Vec<ArtifactRef> = final_run
            .output
            .into_iter()
            .map(|item| item.into_artifact_ref(&run_id, machine))
            .collect();
        let result = final_run.result.unwrap_or(Value::Null);

        if let Some(ref key) = memo {
            let cached = CachedCallWire {
                result: result.clone(),
                artifacts: artifact_refs.clone(),
                run_id: Some(run_id.clone()),
                streamed_text: streamed_text.clone(),
            };
            if let Ok(bytes) = serde_json::to_vec(&cached) {
                let _ = self.memo_put(key, &bytes);
            }
        }

        let artifacts = artifact_refs
            .into_iter()
            .map(|info| {
                ScopedArtifact::new_native(info, Some(Arc::clone(self) as Arc<dyn ArtifactBackend>))
            })
            .collect();

        Ok(CallOutput {
            result,
            artifacts,
            run_id: Some(run_id),
            streamed_text,
        })
    }

    async fn follow_run(
        &self,
        initial: RunRecordWire,
        project: Option<&str>,
    ) -> Result<(RunRecordWire, String), CozyError> {
        let mut current = initial;
        let mut outputs = current.output.clone();
        let mut said = Said::default();
        let events_path = match project {
            Some(p) => format!(
                "/v1/projects/{}/runs/{}/events",
                encode_segment(p),
                encode_segment(&current.id),
            ),
            None => format!("/v1/runs/{}/events", encode_segment(&current.id)),
        };

        let resp = self
            .send_checked(
                self.http
                    .get(self.url(&events_path))
                    .header(ACCEPT, "text/event-stream"),
                "GET",
                &events_path,
            )
            .await?;

        let mut parser = SseParser::new();
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let bytes = chunk.map_err(|e| {
                CozyError::unavailable(
                    "stream_interrupted",
                    format!("SSE stream error on {events_path}: {e}"),
                    true,
                )
            })?;
            for frame in parser.push_bytes(&bytes) {
                apply_run_sse_frame(&frame, &mut current, &mut outputs, &mut said)?;
            }
        }
        for frame in parser.finish() {
            apply_run_sse_frame(&frame, &mut current, &mut outputs, &mut said)?;
        }
        current.output = outputs;
        Ok((current, said.text()))
    }

    pub(crate) async fn join_all(
        self: &Arc<Self>,
        specs: Vec<CallSpec>,
    ) -> Result<Vec<Result<CallOutput, CozyError>>, CozyError> {
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        let sem = Arc::new(Semaphore::new(self.max_batch_concurrency));
        let futs = specs.into_iter().map(|spec| {
            let backend = Arc::clone(self);
            let sem = Arc::clone(&sem);
            async move {
                let _permit = sem.acquire_owned().await.map_err(|_| {
                    CozyError::unavailable("semaphore_closed", "batch semaphore closed", false)
                })?;
                backend.call(spec).await
            }
        });
        Ok(futures_util::future::join_all(futs).await)
    }

    pub(crate) async fn llm_ask(
        self: &Arc<Self>,
        req: LlmRequest,
    ) -> Result<LlmResponse, CozyError> {
        let model = match req.model.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(m) if m.contains('/') => normalize_target(m)?,
            Some(m) => normalize_target(&format!("{m}/ask"))?,
            None => DEFAULT_LLM_TARGET.to_owned(),
        };
        let mut input = Map::new();
        input.insert("prompt".into(), Value::String(req.prompt));
        if !req.images.is_empty() {
            let imgs: Vec<Value> = req
                .images
                .into_iter()
                .map(|m| serde_json::to_value(m))
                .collect::<Result<_, _>>()?;
            input.insert("images".into(), Value::Array(imgs));
        }
        if let Some(system) = req.system {
            input.insert("system".into(), Value::String(system));
        }
        if let Some(max_tokens) = req.max_tokens {
            input.insert("max_tokens".into(), json!(max_tokens));
        }
        if let Some(temperature) = req.temperature {
            input.insert("temperature".into(), json!(temperature));
        }
        if let Some(schema) = req.json_schema {
            input.insert("schema".into(), schema);
        }

        let output = self.call(CallSpec::new(model.clone(), Value::Object(input))).await?;
        let finish_reason = output
            .result
            .get("finish_reason")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let text = if let Some(t) = extract_text_result(Some(&output.result), &output.streamed_text)
        {
            t
        } else if !output.result.is_null() {
            output.result.to_string()
        } else {
            String::new()
        };
        Ok(LlmResponse {
            text,
            model,
            finish_reason,
        })
    }

    pub(crate) async fn rewrite(&self, req: RewriteRequest) -> Result<RewriteResponse, CozyError> {
        let project = self.resolve_project(true).await?.ok_or_else(|| {
            CozyError::validation(
                "project_required",
                "prompt rewriting requires a Cozy project; set COZY_PROJECT or ClientConfig::with_project",
            )
        })?;
        let mut payload = Map::new();
        payload.insert("prompt".into(), Value::String(req.prompt));
        if !req.model.trim().is_empty() {
            let norm = normalize_target(&req.model)?;
            payload.insert("tool".into(), Value::String(norm.clone()));
            payload.insert("model".into(), Value::String(norm));
        }
        if let Some(mode) = req.mode {
            payload.insert("mode".into(), Value::String(mode));
        }
        if let Some(ar) = req.aspect_ratio {
            payload.insert("aspect_ratio".into(), Value::String(ar));
        }
        if let Some(dialect) = req.dialect {
            payload.insert("dialect".into(), Value::String(dialect));
        }
        if let Some(style) = req.style {
            payload.insert("style".into(), Value::String(style));
        }

        let path = format!("/v1/projects/{}/rewrite", encode_segment(&project));
        let resp = self
            .send_checked(
                self.http
                    .post(self.url(&path))
                    .header(ACCEPT, "text/event-stream, application/json")
                    .json(&Value::Object(payload)),
                "POST",
                &path,
            )
            .await?;

        let ct = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        if ct.contains("text/event-stream") {
            let mut pos = String::new();
            let mut neg = String::new();
            let mut done: Option<Value> = None;
            let mut parser = SseParser::new();
            let mut stream = resp.bytes_stream();
            while let Some(chunk) = stream.next().await {
                let bytes = chunk.map_err(|e| {
                    CozyError::unavailable(
                        "stream_interrupted",
                        format!("rewrite SSE error: {e}"),
                        true,
                    )
                })?;
                for frame in parser.push_bytes(&bytes) {
                    apply_rewrite_frame(&frame, &mut pos, &mut neg, &mut done)?;
                }
            }
            for frame in parser.finish() {
                apply_rewrite_frame(&frame, &mut pos, &mut neg, &mut done)?;
            }
            if let Some(val) = done {
                return Ok(decode_rewrite_response(&val, &req.model));
            }
            return Ok(RewriteResponse {
                prompt: pos,
                negative_prompt: (!neg.is_empty()).then_some(neg),
                model: req.model,
            });
        }

        let val: Value = resp.json().await.map_err(|e| {
            CozyError::validation("invalid_response", format!("POST {path} invalid JSON: {e}"))
        })?;
        Ok(decode_rewrite_response(&val, &req.model))
    }

    pub(crate) fn memo_get(&self, key: &str) -> Result<Option<Vec<u8>>, CozyError> {
        validate_memo_key(key)?;
        if let Some(hit) = self
            .memo_store
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .cloned()
        {
            return Ok(Some(hit));
        }
        if let Some(ref dir) = self.memo_dir {
            let file = dir.join(format!("{}.bin", hex::encode(Sha256::digest(key.as_bytes()))));
            if let Ok(bytes) = std::fs::read(&file) {
                self.memo_store
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(key.to_owned(), bytes.clone());
                return Ok(Some(bytes));
            }
        }
        Ok(None)
    }

    pub(crate) fn memo_put(&self, key: &str, value: &[u8]) -> Result<(), CozyError> {
        validate_memo_key(key)?;
        self.memo_store
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key.to_owned(), value.to_vec());
        if let Some(ref dir) = self.memo_dir {
            std::fs::create_dir_all(dir)
                .map_err(|e| CozyError::Io(format!("create memo dir {}: {e}", dir.display())))?;
            let file = dir.join(format!("{}.bin", hex::encode(Sha256::digest(key.as_bytes()))));
            std::fs::write(&file, value)
                .map_err(|e| CozyError::Io(format!("write memo file {}: {e}", file.display())))?;
        }
        Ok(())
    }

    pub(crate) async fn discover(&self, query: &Value) -> Result<Value, CozyError> {
        let mut params: Vec<(String, String)> = Vec::new();
        if let Some(obj) = query.as_object() {
            for (k, v) in obj {
                match v {
                    Value::String(s) if !s.trim().is_empty() => {
                        params.push((k.clone(), s.trim().to_owned()));
                    }
                    Value::Number(n) => params.push((k.clone(), n.to_string())),
                    Value::Bool(b) => params.push((k.clone(), b.to_string())),
                    _ => {}
                }
            }
        }
        let resp = self
            .send_checked(
                self.http
                    .get(self.url("/v1/discover"))
                    .query(&params)
                    .header(ACCEPT, "application/json"),
                "GET",
                "/v1/discover",
            )
            .await?;
        resp.json().await.map_err(|e| {
            CozyError::validation("invalid_response", format!("GET /v1/discover invalid JSON: {e}"))
        })
    }

    pub(crate) async fn guide(&self, model: &str) -> Result<Value, CozyError> {
        let resp = self
            .send_checked(
                self.http
                    .get(self.url("/v1/guides"))
                    .query(&[("lineage", model.trim())])
                    .header(ACCEPT, "application/json"),
                "GET",
                "/v1/guides",
            )
            .await?;
        resp.json().await.map_err(|e| {
            CozyError::validation("invalid_response", format!("GET /v1/guides invalid JSON: {e}"))
        })
    }

    pub(crate) async fn prefetch(&self, models: &[&str]) -> Result<Value, CozyError> {
        let normalized: Vec<String> = models
            .iter()
            .map(|m| normalize_target(m))
            .collect::<Result<_, _>>()?;
        let resp = self
            .send_checked(
                self.http
                    .put(self.url("/v1/upcoming"))
                    .header(ACCEPT, "application/json")
                    .json(&json!({ "models": normalized })),
                "PUT",
                "/v1/upcoming",
            )
            .await?;
        resp.json().await.map_err(|e| {
            CozyError::validation("invalid_response", format!("PUT /v1/upcoming invalid JSON: {e}"))
        })
    }

    pub(crate) async fn launch_workflow(
        &self,
        req: WorkflowRequest,
    ) -> Result<WorkflowState, CozyError> {
        let resp = self
            .send_checked(
                self.http
                    .post(self.url("/v1/workflows"))
                    .header(ACCEPT, "application/json")
                    .json(&req),
                "POST",
                "/v1/workflows",
            )
            .await?;
        resp.json().await.map_err(|e| {
            CozyError::validation(
                "invalid_response",
                format!("POST /v1/workflows invalid JSON: {e}"),
            )
        })
    }

    pub(crate) async fn launch_workflow_bytes(
        &self,
        wasm_bytes: &[u8],
        opts: LaunchWorkflowOptions,
    ) -> Result<WorkflowState, CozyError> {
        let sha256 = validate_wasm_bytes(wasm_bytes)?;
        let project = self.resolve_project(false).await?;
        let mut wire_inputs = BTreeMap::new();
        for (name, media) in opts.inputs {
            let wire = match media {
                MediaInput::Ref(r) => r,
                MediaInput::LocalFile(p) => {
                    let digest = self.upload_file(&p, project.as_deref()).await?;
                    format!("{STAGED_INPUT_PREFIX}{digest}")
                }
            };
            wire_inputs.insert(name, wire);
        }
        let req = WorkflowRequest {
            id: opts.id.unwrap_or_default(),
            name: opts.name.unwrap_or_default(),
            wasm_base64: base64::engine::general_purpose::STANDARD.encode(wasm_bytes),
            wasm_sha256: Some(sha256),
            params: opts.params,
            inputs: wire_inputs,
            timeout_s: opts.timeout_s,
            machine: opts.machine,
        };
        self.launch_workflow(req).await
    }

    pub(crate) async fn list_workflows(
        &self,
        machine: Option<&str>,
    ) -> Result<WorkflowList, CozyError> {
        let mut req = self
            .http
            .get(self.url("/v1/workflows"))
            .header(ACCEPT, "application/json");
        if let Some(m) = machine.map(str::trim).filter(|s| !s.is_empty()) {
            req = req.query(&[("machine", m)]);
        }
        let resp = self.send_checked(req, "GET", "/v1/workflows").await?;
        resp.json().await.map_err(|e| {
            CozyError::validation(
                "invalid_response",
                format!("GET /v1/workflows invalid JSON: {e}"),
            )
        })
    }

    pub(crate) async fn get_workflow(
        &self,
        id: &str,
        machine: Option<&str>,
    ) -> Result<WorkflowState, CozyError> {
        let path = format!("/v1/workflows/{}", encode_segment(id));
        let mut req = self
            .http
            .get(self.url(&path))
            .header(ACCEPT, "application/json");
        if let Some(m) = machine.map(str::trim).filter(|s| !s.is_empty()) {
            req = req.query(&[("machine", m)]);
        }
        let resp = self.send_checked(req, "GET", &path).await?;
        resp.json().await.map_err(|e| {
            CozyError::validation("invalid_response", format!("GET {path} invalid JSON: {e}"))
        })
    }

    pub(crate) async fn watch_workflow(
        &self,
        id: &str,
        machine: Option<&str>,
        after: u64,
        mut on_event: impl FnMut(WorkflowEvent),
    ) -> Result<WorkflowState, CozyError> {
        let path = format!("/v1/workflows/{}", encode_segment(id));
        let mut req = self
            .http
            .get(self.url(&path))
            .header(ACCEPT, "text/event-stream");
        let mut query: Vec<(&str, String)> = Vec::new();
        if let Some(m) = machine.map(str::trim).filter(|s| !s.is_empty()) {
            query.push(("machine", m.to_owned()));
        }
        if after > 0 {
            query.push(("after", after.to_string()));
            req = req.header("Last-Event-ID", after.to_string());
        }
        if !query.is_empty() {
            req = req.query(&query);
        }

        let resp = self.send_checked(req, "GET", &path).await?;
        let mut parser = SseParser::new();
        let mut final_state: Option<WorkflowState> = None;
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let bytes = chunk.map_err(|e| {
                CozyError::unavailable(
                    "workflow_stream_interrupted",
                    format!("workflow SSE error on {path}: {e}"),
                    true,
                )
            })?;
            for frame in parser.push_bytes(&bytes) {
                if frame.data.trim().is_empty() {
                    continue;
                }
                let ev: WorkflowEvent = serde_json::from_str(&frame.data).map_err(|e| {
                    CozyError::validation(
                        "invalid_sse_event",
                        format!("malformed workflow SSE event on {path}: {e}"),
                    )
                })?;
                if let WorkflowEventKind::Done { ref state } = ev.kind {
                    final_state = Some(state.clone());
                }
                on_event(ev);
            }
        }
        for frame in parser.finish() {
            if frame.data.trim().is_empty() {
                continue;
            }
            let ev: WorkflowEvent = serde_json::from_str(&frame.data).map_err(|e| {
                CozyError::validation(
                    "invalid_sse_event",
                    format!("malformed workflow SSE event on {path}: {e}"),
                )
            })?;
            if let WorkflowEventKind::Done { ref state } = ev.kind {
                final_state = Some(state.clone());
            }
            on_event(ev);
        }

        match final_state {
            Some(state) => Ok(state),
            None => self.get_workflow(id, machine).await,
        }
    }

    pub(crate) async fn cancel_workflow(
        &self,
        id: &str,
        machine: Option<&str>,
    ) -> Result<WorkflowState, CozyError> {
        let path = format!("/v1/workflows/{}", encode_segment(id));
        let mut req = self
            .http
            .delete(self.url(&path))
            .header(ACCEPT, "application/json");
        if let Some(m) = machine.map(str::trim).filter(|s| !s.is_empty()) {
            req = req.query(&[("machine", m)]);
        }
        let resp = self.send_checked(req, "DELETE", &path).await?;
        resp.json().await.map_err(|e| {
            CozyError::validation("invalid_response", format!("DELETE {path} invalid JSON: {e}"))
        })
    }

    pub(crate) async fn download_workflow_output(
        &self,
        id: &str,
        name: &str,
        machine: Option<&str>,
    ) -> Result<Vec<u8>, CozyError> {
        let path = format!(
            "/v1/workflows/{}/outputs/{}",
            encode_segment(id),
            encode_segment(name),
        );
        let mut req = self.http.get(self.url(&path)).header(ACCEPT, "*/*");
        if let Some(m) = machine.map(str::trim).filter(|s| !s.is_empty()) {
            req = req.query(&[("machine", m)]);
        }
        let resp = self.send_checked(req, "GET", &path).await?;
        let bytes = resp.bytes().await.map_err(|e| {
            CozyError::Io(format!("failed reading workflow output {id}/{name}: {e}"))
        })?;
        Ok(bytes.to_vec())
    }

    pub(crate) fn log(&self, level: LogLevel, msg: &str) {
        let _ = (level, msg);
    }

    pub(crate) fn progress(&self, stage: &str, fraction: Option<f32>, detail: Option<&str>) {
        let _ = (stage, fraction, detail);
    }
}

impl ArtifactBackend for NativeBackend {
    fn release_best_effort(&self, artifact: &ArtifactRef) {
        let reference = artifact.release_reference().trim().to_owned();
        if reference.is_empty() {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let http = self.http.clone();
        let url = self.url("/v1/artifacts/release");
        let machine = artifact.machine.clone();
        let project = self.explicit_project.clone();
        let token = self.token.clone();
        handle.spawn(async move {
            let mut payload = Map::new();
            payload.insert("reference".into(), Value::String(reference));
            if let Some(m) = machine {
                payload.insert("machine".into(), Value::String(m));
            }
            if let Some(p) = project {
                payload.insert("project".into(), Value::String(p));
            }
            let mut req = http
                .post(url)
                .header(ACCEPT, "application/json")
                .json(&Value::Object(payload));
            if let Some(t) = token {
                req = req.header(AUTHORIZATION, format!("Bearer {t}"));
            }
            let _ = req.send().await;
        });
    }

    fn read_bytes<'a>(
        &'a self,
        artifact: &'a ArtifactRef,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, CozyError>> + Send + 'a>> {
        Box::pin(async move {
            if let Some(ref url) = artifact.url
                && (url.starts_with("http://") || url.starts_with("https://"))
            {
                let resp = self
                    .send_checked(self.http.get(url).header(ACCEPT, "*/*"), "GET", url)
                    .await?;
                let bytes = resp.bytes().await.map_err(|e| CozyError::Io(e.to_string()))?;
                return Ok(bytes.to_vec());
            }
            let run_id = artifact.run_id.as_deref().ok_or_else(|| {
                CozyError::validation(
                    "artifact_unreadable",
                    format!("artifact {:?} has no run_id/output to download", artifact.id),
                )
            })?;
            let output_name = artifact.output.as_deref().unwrap_or("image");
            let project = self.resolve_project(false).await?;
            let path = match project.as_deref() {
                Some(p) => format!(
                    "/v1/projects/{}/runs/{}/outputs/{}",
                    encode_segment(p),
                    encode_segment(run_id),
                    encode_segment(output_name),
                ),
                None => format!(
                    "/v1/runs/{}/outputs/{}",
                    encode_segment(run_id),
                    encode_segment(output_name),
                ),
            };
            let mut req = self.http.get(self.url(&path)).header(ACCEPT, "*/*");
            if artifact.index > 0 {
                req = req.query(&[("index", artifact.index.to_string())]);
            }
            let resp = self.send_checked(req, "GET", &path).await?;
            let bytes = resp.bytes().await.map_err(|e| CozyError::Io(e.to_string()))?;
            Ok(bytes.to_vec())
        })
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct CachedCallWire {
    result: Value,
    artifacts: Vec<ArtifactRef>,
    run_id: Option<String>,
    streamed_text: String,
}

fn is_terminal_run_status(status: &str) -> bool {
    matches!(status, "completed" | "failed" | "canceled")
}

fn check_run_terminal_failure(run: &RunRecordWire) -> Result<(), CozyError> {
    if run.status == "failed" {
        let code = run
            .reason
            .as_ref()
            .filter(|r| !r.code.is_empty())
            .map_or_else(|| "run_failed".to_owned(), |r| r.code.clone());
        let message = run
            .reason
            .as_ref()
            .filter(|r| !r.message.is_empty())
            .map_or_else(|| format!("run {} failed", run.id), |r| r.message.clone());
        return Err(CozyError::RunFailed {
            run_id: run.id.clone(),
            code,
            message,
            canceled: false,
        });
    }
    if run.status == "canceled" {
        let code = run
            .reason
            .as_ref()
            .filter(|r| !r.code.is_empty())
            .map_or_else(|| "run_canceled".to_owned(), |r| r.code.clone());
        let message = run
            .reason
            .as_ref()
            .filter(|r| !r.message.is_empty())
            .map_or_else(|| format!("run {} was canceled", run.id), |r| r.message.clone());
        return Err(CozyError::RunFailed {
            run_id: run.id.clone(),
            code,
            message,
            canceled: true,
        });
    }
    Ok(())
}

fn apply_run_sse_frame(
    frame: &SseFrame,
    current: &mut RunRecordWire,
    outputs: &mut Vec<OutputItemWire>,
    said: &mut Said,
) -> Result<(), CozyError> {
    if frame.data.trim().is_empty() {
        return Ok(());
    }
    let mut ev: RunEventWire = serde_json::from_str(&frame.data).map_err(|e| {
        CozyError::validation("invalid_sse_event", format!("malformed run SSE JSON: {e}"))
    })?;
    if let Some(run) = ev.run.take() {
        if !run.output.is_empty() {
            *outputs = run.output.clone();
        }
        *current = run;
    }
    if let Some(item) = ev.item.take() {
        if let Some(existing) = outputs.iter_mut().find(|o| {
            (!o.id.is_empty() && o.id == item.id) || (o.name == item.name && o.index == item.index)
        }) {
            *existing = item;
        } else {
            outputs.push(item);
        }
    }
    said.hear(ev);
    Ok(())
}

fn apply_rewrite_frame(
    frame: &SseFrame,
    pos: &mut String,
    neg: &mut String,
    done: &mut Option<Value>,
) -> Result<(), CozyError> {
    if frame.data.trim().is_empty() {
        return Ok(());
    }
    let val: Value = serde_json::from_str(&frame.data).map_err(|e| {
        CozyError::validation(
            "invalid_sse_event",
            format!("malformed rewrite SSE JSON: {e}"),
        )
    })?;
    if frame.event.as_deref() == Some("error") {
        let code = val
            .get("code")
            .and_then(Value::as_str)
            .unwrap_or("rewrite_failed");
        let msg = val
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("prompt rewrite failed");
        return Err(CozyError::host(code, msg, false));
    }
    if frame.event.as_deref() == Some("done") {
        *done = Some(val);
    } else {
        if let Some(d) = val.get("delta").and_then(Value::as_str) {
            pos.push_str(d);
        }
        if let Some(nd) = val.get("negative_delta").and_then(Value::as_str) {
            neg.push_str(nd);
        }
    }
    Ok(())
}

fn decode_rewrite_response(val: &Value, fallback_model: &str) -> RewriteResponse {
    let prompt = val
        .get("prompt")
        .or_else(|| val.get("text"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let negative_prompt = val
        .get("negative_prompt")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let model = val
        .get("model")
        .or_else(|| val.get("model_key"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_model)
        .to_owned();
    RewriteResponse {
        prompt,
        negative_prompt,
        model,
    }
}
