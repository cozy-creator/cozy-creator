//! Shared data types, wire contracts, target normalization, and JSON extraction helpers.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use sha2::{Digest as _, Sha256};

use crate::artifact::ScopedArtifact;
use crate::error::CozyError;

/// Canonical WIT workflow contract version (`cozy:workflow@0.2.0`).
pub const WIT_WORKFLOW_CONTRACT: &str = "cozy:workflow@0.2.0";
/// Canonical WIT media operations contract version (`cozy:media@0.2.0`).
pub const WIT_MEDIA_CONTRACT: &str = "cozy:media@0.2.0";
/// Canonical WIT plugin contract version (`cozy:plugin@0.2.0`).
pub const WIT_PLUGIN_CONTRACT: &str = "cozy:plugin@0.2.0";

/// Maximum permitted `.wasm` workflow binary size (32 MiB decoded).
pub const MAX_WORKFLOW_WASM_BYTES: usize = 32 * 1024 * 1024;
/// Standard WebAssembly binary magic header (`\0asm`).
pub const WASM_MAGIC: &[u8; 4] = b"\0asm";
/// Prefix marking a local file already staged on Calcifer for `/v1/workflows`.
pub const STAGED_INPUT_PREFIX: &str = "staged:";
/// Internal JSON sentinel marking a local filesystem path to upload before native run submission.
pub(crate) const LOCAL_FILE_SENTINEL_KEY: &str = "__cozy_local_file";

/// Structured log severity matching `cozy:workflow/host@0.2.0.log-level`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogLevel {
    Debug,
    Info,
    Warn,
    Error,
}

impl LogLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Debug => "debug",
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }
}

/// Detached wire reference to an artifact (`artifact:sha256:...`, `run:...`, `attempt:...`, `sha256:...`).
///
/// Unlike [`ScopedArtifact`], an [`ArtifactRef`] does NOT own an early-release RAII drop guard.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactRef {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(default)]
    pub index: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_expires_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
}

impl ArtifactRef {
    /// Construct a minimal [`ArtifactRef`] from a wire ID and optional media type.
    pub fn new(id: impl Into<String>, media_type: Option<String>) -> Self {
        let id = id.into();
        let sha256 = id
            .strip_prefix("artifact:")
            .filter(|s| s.starts_with("sha256:"))
            .map(str::to_owned)
            .or_else(|| id.starts_with("sha256:").then(|| id.clone()));
        Self {
            id,
            media_type,
            sha256,
            ..Self::default()
        }
    }

    /// Construct a content-addressed `artifact:sha256:<hex>` reference.
    pub fn from_sha256(digest: &str) -> Self {
        let clean = digest.trim();
        let (id, sha) = if let Some(rest) = clean.strip_prefix("artifact:") {
            (clean.to_owned(), rest.to_owned())
        } else if clean.starts_with("sha256:") {
            (format!("artifact:{clean}"), clean.to_owned())
        } else {
            (format!("artifact:sha256:{clean}"), format!("sha256:{clean}"))
        };
        Self {
            id,
            sha256: Some(sha),
            ..Self::default()
        }
    }

    /// Construct a `run:<run_id>/<output>[/<index>]` reference.
    pub fn from_run(run_id: impl Into<String>, output: impl Into<String>, index: u32) -> Self {
        let run_id = run_id.into();
        let output = output.into();
        let id = if index == 0 {
            format!("run:{run_id}/{output}")
        } else {
            format!("run:{run_id}/{output}/{index}")
        };
        Self {
            id: id.clone(),
            run_id: Some(run_id),
            output: Some(output),
            index,
            run_ref: Some(id),
            ..Self::default()
        }
    }

    /// Parse a canonical wire artifact reference (`artifact:sha256:...`, `run:...`, `attempt:...`, `sha256:...`).
    pub fn parse(raw: &str) -> Result<Self, CozyError> {
        let text = raw.trim();
        if let Some(sha) = text.strip_prefix("artifact:sha256:")
            && !sha.is_empty()
        {
            return Ok(Self {
                id: text.to_owned(),
                sha256: Some(format!("sha256:{sha}")),
                ..Self::default()
            });
        }
        if text.starts_with("sha256:") && text.len() > "sha256:".len() {
            return Ok(Self {
                id: text.to_owned(),
                sha256: Some(text.to_owned()),
                ..Self::default()
            });
        }
        if let Some(rest) = text.strip_prefix("run:") {
            let parts: Vec<&str> = rest.split('/').collect();
            if parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty() {
                return Ok(Self::from_run(parts[0], parts[1], 0));
            }
            if parts.len() == 3
                && !parts[0].is_empty()
                && !parts[1].is_empty()
                && let Ok(idx) = parts[2].parse::<u32>()
            {
                return Ok(Self::from_run(parts[0], parts[1], idx));
            }
        }
        if text.starts_with("attempt:") && text.len() > "attempt:".len() {
            return Ok(Self {
                id: text.to_owned(),
                ..Self::default()
            });
        }
        Err(CozyError::validation(
            "artifact_ref_invalid",
            format!(
                "invalid artifact reference {raw:?}; expected artifact:sha256:<hex>, run:<id>/<out>, attempt:<id>/<kind>/<idx>, or sha256:<hex>"
            ),
        ))
    }

    /// Canonical wire string for passing this artifact into downstream tool calls.
    pub fn to_wire(&self) -> &str {
        &self.id
    }

    /// Reference identifier sent to `POST /v1/artifacts/release` when releasing a lease early.
    pub fn release_reference(&self) -> &str {
        self.lease_id.as_deref().unwrap_or(&self.id)
    }
}

impl fmt::Display for ArtifactRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.id)
    }
}

/// Media input accepted by typed generated model requests: an existing artifact reference,
/// a [`ScopedArtifact`], a staged digest string, or (on native) a local filesystem path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MediaInput {
    /// Canonical artifact/staged reference string (`artifact:sha256:...`, `run:...`, `sha256:...`).
    Ref(String),
    /// Local filesystem path to stream-upload to Calcifer automatically on native targets.
    LocalFile(PathBuf),
}

impl Default for MediaInput {
    fn default() -> Self {
        Self::Ref(String::new())
    }
}

impl MediaInput {
    /// Construct a [`MediaInput`] referencing a local filesystem path for automatic upload.
    pub fn from_file(path: impl Into<PathBuf>) -> Self {
        Self::LocalFile(path.into())
    }
}

impl From<String> for MediaInput {
    fn from(value: String) -> Self {
        Self::Ref(value)
    }
}

impl From<&str> for MediaInput {
    fn from(value: &str) -> Self {
        Self::Ref(value.to_owned())
    }
}

impl From<ArtifactRef> for MediaInput {
    fn from(value: ArtifactRef) -> Self {
        Self::Ref(value.id)
    }
}

impl From<&ArtifactRef> for MediaInput {
    fn from(value: &ArtifactRef) -> Self {
        Self::Ref(value.id.clone())
    }
}

impl From<&ScopedArtifact> for MediaInput {
    fn from(value: &ScopedArtifact) -> Self {
        Self::Ref(value.id().to_owned())
    }
}

impl From<PathBuf> for MediaInput {
    fn from(path: PathBuf) -> Self {
        Self::LocalFile(path)
    }
}

impl From<&Path> for MediaInput {
    fn from(path: &Path) -> Self {
        Self::LocalFile(path.to_path_buf())
    }
}

impl Serialize for MediaInput {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Ref(r) => serializer.serialize_str(r),
            Self::LocalFile(path) => {
                let mut map = BTreeMap::new();
                map.insert(LOCAL_FILE_SENTINEL_KEY, path.to_string_lossy().into_owned());
                map.serialize(serializer)
            }
        }
    }
}

impl<'de> Deserialize<'de> for MediaInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        match value {
            Value::String(s) => Ok(Self::Ref(s)),
            Value::Object(map) => {
                if let Some(path) = map.get(LOCAL_FILE_SENTINEL_KEY).and_then(Value::as_str) {
                    Ok(Self::LocalFile(PathBuf::from(path)))
                } else {
                    Err(serde::de::Error::custom(
                        "expected media string reference or local file marker",
                    ))
                }
            }
            _ => Err(serde::de::Error::custom("expected media input string")),
        }
    }
}

/// Union field accepting either a direct [`MediaInput`] or a structured object `T`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MediaOr<T> {
    Media(MediaInput),
    Object(T),
}

impl<T> Default for MediaOr<T> {
    fn default() -> Self {
        Self::Media(MediaInput::default())
    }
}

impl<T> From<MediaInput> for MediaOr<T> {
    fn from(media: MediaInput) -> Self {
        Self::Media(media)
    }
}

impl<T> From<&ScopedArtifact> for MediaOr<T> {
    fn from(art: &ScopedArtifact) -> Self {
        Self::Media(MediaInput::from(art))
    }
}

impl<T> From<ArtifactRef> for MediaOr<T> {
    fn from(art: ArtifactRef) -> Self {
        Self::Media(MediaInput::from(art))
    }
}

impl<T> From<&str> for MediaOr<T> {
    fn from(s: &str) -> Self {
        Self::Media(MediaInput::from(s))
    }
}

impl<T> From<String> for MediaOr<T> {
    fn from(s: String) -> Self {
        Self::Media(MediaInput::from(s))
    }
}

/// One media reference bound inside a structured [`PromptInput`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptReference {
    pub name: String,
    pub media: MediaInput,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Plain text prompt or structured prompt with ordered media references.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PromptInput {
    Text(String),
    Structured {
        text: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        references: Vec<PromptReference>,
    },
}

impl Default for PromptInput {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

impl From<String> for PromptInput {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

impl From<&str> for PromptInput {
    fn from(text: &str) -> Self {
        Self::Text(text.to_owned())
    }
}

/// Specification for a single Cozy tool invocation (`call` or `join_all` / `call-batch`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallSpec {
    pub target: String,
    pub input: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memo_key: Option<String>,
}

impl CallSpec {
    /// Construct a [`CallSpec`] from a canonical target string and JSON payload.
    pub fn new(target: impl Into<String>, input: Value) -> Self {
        Self {
            target: target.into(),
            input,
            memo_key: None,
        }
    }

    /// Construct a [`CallSpec`] by serializing a typed request struct.
    pub fn from_typed<Req: Serialize + ?Sized>(
        target: impl Into<String>,
        req: &Req,
    ) -> Result<Self, CozyError> {
        let input = serde_json::to_value(req)?;
        Ok(Self::new(target, input))
    }

    /// Keep this call's result under `key`: the same call with it again (target and input) is answered from there.
    pub fn with_memo_key(mut self, key: impl Into<String>) -> Self {
        self.memo_key = Some(key.into());
        self
    }
}

/// Trait implemented by every code-generated typed model request struct in [`crate::models`].
pub trait ModelRequest: Serialize {
    /// Canonical `package/function` target string (e.g. `"flux.3-klein/image"`).
    const TARGET: &'static str;

    /// Convert this typed request into a [`CallSpec`] for `CozyCtx::call` or `CozyCtx::join_all`.
    fn to_call_spec(&self) -> Result<CallSpec, CozyError> {
        CallSpec::from_typed(Self::TARGET, self)
    }

    /// Convert this typed request into a memoized [`CallSpec`].
    fn to_memo_call_spec(&self, memo_key: impl Into<String>) -> Result<CallSpec, CozyError> {
        Ok(self.to_call_spec()?.with_memo_key(memo_key))
    }
}

/// Request to a local Cozy LLM/VLM model matching `cozy:workflow/host@0.2.0.llm-request`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LlmRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<MediaInput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_schema: Option<Value>,
}

impl LlmRequest {
    /// Construct a new single-turn LLM/VLM prompt request.
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            ..Self::default()
        }
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.system = Some(system.into());
        self
    }

    pub fn with_image(mut self, image: impl Into<MediaInput>) -> Self {
        self.images.push(image.into());
        self
    }

    pub fn with_images<I, M>(mut self, images: I) -> Self
    where
        I: IntoIterator<Item = M>,
        M: Into<MediaInput>,
    {
        self.images.extend(images.into_iter().map(Into::into));
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    pub fn with_json_schema(mut self, schema: Value) -> Self {
        self.json_schema = Some(schema);
        self
    }
}

/// Response returned by `CozyCtx::llm().ask(...)`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmResponse {
    pub text: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

/// Prompt rewrite request matching `cozy:workflow/host@0.2.0.rewrite-request` and
/// `POST /v1/projects/{id}/rewrite`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewriteRequest {
    pub prompt: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialect: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
}

impl RewriteRequest {
    /// Construct a prompt rewrite request targeting `model` (e.g. `"flux.3-klein/image"`).
    pub fn new(prompt: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            model: model.into(),
            ..Self::default()
        }
    }

    pub fn with_dialect(mut self, dialect: impl Into<String>) -> Self {
        self.dialect = Some(dialect.into());
        self
    }

    pub fn with_style(mut self, style: impl Into<String>) -> Self {
        self.style = Some(style.into());
        self
    }

    pub fn with_aspect_ratio(mut self, aspect_ratio: impl Into<String>) -> Self {
        self.aspect_ratio = Some(aspect_ratio.into());
        self
    }

    pub fn with_mode(mut self, mode: impl Into<String>) -> Self {
        self.mode = Some(mode.into());
        self
    }
}

/// Rewritten prompt response matching `cozy:workflow/host@0.2.0.rewrite-response`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewriteResponse {
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    pub model: String,
}

/// Wire request body for `POST /v1/workflows`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkflowRequest {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    pub wasm_base64: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_s: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
}

/// Lifecycle state of a detached `.wasm` workflow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkflowStatus {
    #[default]
    Running,
    Succeeded,
    Failed,
    Canceled,
    #[serde(other)]
    Unknown,
}

impl WorkflowStatus {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Canceled)
    }
}

/// One named output emitted by a detached `.wasm` workflow.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowOutput {
    pub name: String,
    pub artifact_ref: String,
}

/// Snapshot of a detached `.wasm` workflow (`POST`/`GET`/`DELETE /v1/workflows[/{id}]`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkflowState {
    pub id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    pub status: WorkflowStatus,
    pub wasm_sha256: String,
    pub started_at_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<WorkflowOutput>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub child_runs: Vec<String>,
    #[serde(default)]
    pub fuel_consumed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
}

/// Response for `GET /v1/workflows`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkflowList {
    #[serde(default)]
    pub workflows: Vec<WorkflowState>,
}

/// One RAM-only SSE event emitted by `GET /v1/workflows/{id}` (`Accept: text/event-stream`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkflowEvent {
    pub seq: u64,
    pub at_ms: i64,
    #[serde(flatten)]
    pub kind: WorkflowEventKind,
}

/// Payload variants of [`WorkflowEvent`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum WorkflowEventKind {
    Status {
        state: WorkflowState,
    },
    Log {
        level: String,
        message: String,
    },
    Progress {
        stage: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fraction: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    Step {
        target: String,
        run_id: String,
        status: String,
    },
    Output {
        name: String,
        artifact_ref: String,
    },
    Done {
        state: WorkflowState,
    },
}

/// Validate `.wasm` binary bytes (`\0asm` magic + 32 MiB cap), returning lowercase SHA-256 hex.
pub fn validate_wasm_bytes(bytes: &[u8]) -> Result<String, CozyError> {
    if bytes.len() < 8 {
        return Err(CozyError::validation(
            "wasm_module_invalid",
            "workflow payload is smaller than the 8-byte WebAssembly header; only compiled .wasm modules are accepted",
        ));
    }
    if bytes.len() > MAX_WORKFLOW_WASM_BYTES {
        return Err(CozyError::validation(
            "wasm_module_invalid",
            format!(
                "workflow .wasm size {} bytes exceeds {} MiB limit",
                bytes.len(),
                MAX_WORKFLOW_WASM_BYTES / (1024 * 1024),
            ),
        ));
    }
    if &bytes[..4] != WASM_MAGIC {
        return Err(CozyError::validation(
            "wasm_module_invalid",
            "missing WebAssembly magic header (\\0asm): only compiled sandboxed .wasm workflows are accepted",
        ));
    }
    Ok(hex::encode(Sha256::digest(bytes)))
}

/// Normalize a canonical Cozy package target (`[org/]package[/function][@release]`),
/// dropping any explicit first-party `_/` prefix.
pub fn normalize_target(raw: &str) -> Result<String, CozyError> {
    let text = raw.trim();
    if text.is_empty() {
        return Err(CozyError::validation(
            "target_malformed",
            "target cannot be empty; pass `[org/]package/function[@release]`",
        ));
    }
    if text.starts_with("./")
        || text.starts_with("../")
        || text.starts_with('/')
        || text.starts_with('~')
        || text.starts_with("https://")
        || text.starts_with("git+https://")
        || matches!(text, "." | ".." | "~")
        || text.ends_with(".wasm")
        || text.contains(".wasm/")
    {
        return Ok(text.to_owned());
    }

    let (path_part, release) = match text.split_once('@') {
        Some((lhs, rhs)) => {
            let rel = rhs.trim();
            if rel.is_empty() || !is_valid_segment(rel) {
                return Err(CozyError::validation(
                    "target_malformed",
                    format!("{raw:?} has an invalid release qualifier"),
                ));
            }
            if rel.eq_ignore_ascii_case("latest") {
                (lhs, None)
            } else {
                (lhs, Some(rel))
            }
        }
        None => (text, None),
    };

    let parts: Vec<&str> = path_part.split('/').collect();
    if parts.len() > 3 || parts.iter().any(|p| p.is_empty() || !is_valid_segment(p)) {
        return Err(CozyError::validation(
            "target_malformed",
            format!("{raw:?} is not `[org/]package[/function][@release]`"),
        ));
    }

    let (org, pkg, func): (Option<String>, String, Option<&str>) = match parts.as_slice() {
        [p] => (None, p.to_ascii_lowercase(), None),
        ["_", p] => (None, p.to_ascii_lowercase(), None),
        [p, f] => (None, p.to_ascii_lowercase(), Some(*f)),
        ["_", p, f] => (None, p.to_ascii_lowercase(), Some(*f)),
        [o, p, f] => (Some(o.to_ascii_lowercase()), p.to_ascii_lowercase(), Some(*f)),
        _ => unreachable!("parts.len() <= 3 checked above"),
    };

    let base = match (org, func) {
        (Some(o), Some(f)) => format!("{o}/{pkg}/{f}"),
        (Some(o), None) => format!("{o}/{pkg}"),
        (None, Some(f)) => format!("{pkg}/{f}"),
        (None, None) => pkg,
    };

    Ok(match release {
        Some(rel) => format!("{base}@{rel}"),
        None => base,
    })
}

fn is_valid_segment(seg: &str) -> bool {
    seg.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Validate a memoization key (`1..=256` bytes, no whitespace or control characters).
pub fn validate_memo_key(key: &str) -> Result<(), CozyError> {
    if key.is_empty() || key.len() > 256 {
        return Err(CozyError::validation(
            "invalid_memo_key",
            "memo key must be 1..=256 bytes",
        ));
    }
    if key.bytes().any(|b| b.is_ascii_control() || b.is_ascii_whitespace()) {
        return Err(CozyError::validation(
            "invalid_memo_key",
            format!("memo key {key:?} must not contain whitespace or control characters"),
        ));
    }
    Ok(())
}

/// Parse a JSON value from LLM text output, stripping optional surrounding markdown code fences.
pub fn parse_json_payload(raw_text: &str) -> Result<Value, CozyError> {
    let mut cleaned = raw_text.trim();
    if let Some(rest) = cleaned.strip_prefix("```") {
        let rest = rest.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        if let Some(body) = rest.strip_prefix('\n').or_else(|| rest.strip_prefix("\r\n"))
            && let Some(inner) = body.trim_end().strip_suffix("```")
        {
            cleaned = inner.trim();
        }
    }
    serde_json::from_str(cleaned).map_err(|e| {
        CozyError::validation(
            "invalid_json_output",
            format!("model returned invalid JSON output: {e}"),
        )
    })
}

/// Parse a typed JSON payload `T` from an LLM response text (handling markdown fences).
pub fn parse_typed_json<T: DeserializeOwned>(raw_text: &str) -> Result<T, CozyError> {
    let val = parse_json_payload(raw_text)?;
    serde_json::from_value(val).map_err(|e| {
        CozyError::validation(
            "invalid_json_output",
            format!("failed to decode JSON response into target type: {e}"),
        )
    })
}

/// The words a result answers with: a language model's first text, else those of a field that usually holds them.
pub(crate) fn answer(result: &Value) -> Option<&str> {
    result
        .as_str()
        .or_else(|| result["texts"][0].as_str())
        .or_else(|| {
            ["text", "response", "output", "content", "answer"]
                .into_iter()
                .find_map(|key| result[key].as_str())
        })
}

/// Extract the primary text field from a completed run result payload.
pub fn extract_text_result(result: Option<&Value>, streamed_text: &str) -> Option<String> {
    result
        .and_then(answer)
        .or_else(|| (!streamed_text.is_empty()).then_some(streamed_text))
        .map(str::to_owned)
}
