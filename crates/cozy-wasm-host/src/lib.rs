//! Unified zero-unsafe, zero-WASI WebAssembly Component Model sandbox host for Cozy
//! (`cozy:plugin@0.2.0`, `cozy:workflow@0.2.0`, `cozy:media@0.2.0`) powered by `wasmtime`.
//!
//! Security & safety invariants:
//! - `#![forbid(unsafe_code)]`: safe `Component::new` compilation only; never `unsafe Component::deserialize`.
//! - Zero WASI capabilities: the `Linker` exposes ONLY explicit Cozy `@0.2.0` WIT interfaces
//!   (`cozy:plugin/host@0.2.0` + `cozy:media/ops@0.2.0` for plugins; `cozy:workflow/host@0.2.0`
//!   + `cozy:media/ops@0.2.0` for detached workflows). Any component importing `wasi:*` or any
//!   ambient host OS API is rejected at `instantiate_pre` link time.
//! - Strict memory ceiling (`TrackingLimits`), deterministic fuel metering (`consume_fuel`),
//!   and condvar-woken cooperative epoch interruption (`WatchdogGuard`).
//! - Native-speed `cozy:media/ops@0.2.0` backed by `strassen-media` behind native Component
//!   Model RAII `resource image` & `resource audio` handles with pre-decode header bounds.
//! - Native Component Model RAII `resource artifact` handles with automatic host cleanup on drop.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod media;
pub mod plugin;
pub mod sandbox;
pub mod workflow;

use std::fs::{self, OpenOptions};
use std::io::Read;
use std::path::Path;
use std::time::Duration;

use platform::durable;
use sha2::{Digest as _, Sha256};
use thiserror::Error;

pub use media::{
    MAX_MEDIA_BUFFER_BYTES, MAX_MEDIA_DIMENSION, MAX_MEDIA_HANDLES, MAX_TOTAL_MEDIA_BYTES,
    MediaAudioInfo, MediaHandleTable, MediaImageInfo,
};
pub use plugin::{
    CompiledPlugin, EventSink, NullEventSink, PluginHostBackend, PluginInvokeContext,
    PluginInvokeResult, UnavailablePluginBackend, WasmHostEvent,
};
pub use sandbox::{
    CancelSignal, ComponentWorldInfo, EventBudget, inspect_component_world,
};
pub use workflow::{
    ArtifactDescriptor, CallOutput, CallSpec, CompiledWorkflow, LlmRequest, LlmResponse,
    RewriteRequest, RewriteResponse, WorkflowHostBackend, WorkflowRunContext, WorkflowRunResult,
};

/// Canonical WIT contract version for Cozy `.wasm` plugins (`cozy:plugin@0.2.0`).
pub const WIT_PLUGIN_CONTRACT_VERSION: &str = "cozy:plugin@0.2.0";
/// Canonical WIT host interface imported by Cozy `.wasm` plugins.
pub const WIT_PLUGIN_HOST_INTERFACE: &str = "cozy:plugin/host@0.2.0";
/// Canonical WIT contract version for detached `.wasm` workflows (`cozy:workflow@0.2.0`).
pub const WIT_WORKFLOW_CONTRACT_VERSION: &str = "cozy:workflow@0.2.0";
/// Canonical WIT host interface imported by detached `.wasm` workflows.
pub const WIT_WORKFLOW_HOST_INTERFACE: &str = "cozy:workflow/host@0.2.0";
/// Canonical WIT native media operations interface (`cozy:media/ops@0.2.0`).
pub const WIT_MEDIA_CONTRACT_VERSION: &str = "cozy:media/ops@0.2.0";

/// Maximum permitted `.wasm` module size (32 MiB).
pub const MAX_WASM_MODULE_BYTES: usize = 32 * 1024 * 1024;
/// Default linear memory ceiling per Wasm invocation (256 MiB).
pub const DEFAULT_MAX_MEMORY_BYTES: usize = 256 * 1024 * 1024;
/// Default instruction fuel budget per Wasm invocation.
pub const DEFAULT_MAX_FUEL: u64 = 10_000_000_000;
/// Default maximum table elements per Wasm invocation.
pub const DEFAULT_MAX_TABLE_ELEMENTS: usize = 10_000;
/// Default per-input / per-artifact read cap (64 MiB).
pub const DEFAULT_MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
/// Default aggregate spool output cap (256 MiB).
pub const DEFAULT_MAX_OUTPUT_BYTES: u64 = 256 * 1024 * 1024;
/// Default maximum number of spool/emitted outputs per invocation.
pub const DEFAULT_MAX_OUTPUT_COUNT: usize = 256;
/// Maximum byte length of the JSON result returned by `invoke()` or `run()` (16 MiB).
pub const MAX_RESULT_JSON_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum number of tool/builtin sub-calls per invocation.
pub const DEFAULT_MAX_TOOL_CALLS: u32 = 256;
/// Default maximum items permitted in one `call-batch` invocation.
pub const DEFAULT_MAX_BATCH_SIZE: usize = 32;
/// Default maximum concurrent child calls during `call-batch`.
pub const DEFAULT_MAX_BATCH_CONCURRENCY: usize = 8;
/// Maximum byte length of a single memo value (16 MiB).
pub const MAX_MEMO_VALUE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum byte length of a single guest log message (16 KiB).
pub const MAX_LOG_BYTES: usize = 16 * 1024;
/// Maximum byte length of a single guest progress stage or detail string (4 KiB).
pub const MAX_PROGRESS_STR_BYTES: usize = 4 * 1024;
/// Polling fallback interval for epoch interruption when cancelling via an external raw flag.
pub const EPOCH_POLL_INTERVAL_MS: u64 = 10;
/// Maximum byte length of a single guest preview frame emitted via `report-preview` (8 MiB).
pub const MAX_PREVIEW_BYTES: usize = 8 * 1024 * 1024;
/// Default maximum number of `report-preview` frames emitted per invocation.
pub const DEFAULT_MAX_PREVIEW_COUNT: usize = 64;
/// Default aggregate byte cap across all `report-preview` frames per invocation (32 MiB).
pub const DEFAULT_MAX_TOTAL_PREVIEW_BYTES: u64 = 32 * 1024 * 1024;
/// Default maximum number of `progress` events emitted per invocation.
pub const DEFAULT_MAX_PROGRESS_EVENTS: usize = 512;
/// Default aggregate byte cap across all `progress` strings per invocation (512 KiB).
pub const DEFAULT_MAX_TOTAL_PROGRESS_BYTES: u64 = 512 * 1024;
/// Default maximum number of `log` events emitted per invocation.
pub const DEFAULT_MAX_LOG_EVENTS: usize = 1_024;
/// Default aggregate byte cap across all `log` messages per invocation (2 MiB).
pub const DEFAULT_MAX_TOTAL_LOG_BYTES: u64 = 2 * 1024 * 1024;
/// Maximum live RAII artifact handles held simultaneously in one store.
pub const MAX_ARTIFACT_HANDLES: usize = 512;

/// Standard WebAssembly binary magic header (`\0asm`).
const WASM_MAGIC: &[u8; 4] = b"\0asm";

/// Sandbox limits applied to each `.wasm` plugin or workflow invocation.
#[derive(Clone, Debug)]
pub struct WasmSandboxConfig {
    pub max_memory_bytes: usize,
    pub max_fuel: u64,
    pub max_table_elements: usize,
    pub max_input_bytes: usize,
    pub max_output_bytes: u64,
    pub max_output_count: usize,
    pub max_result_json_bytes: usize,
    pub max_tool_calls: u32,
    pub max_batch_size: usize,
    pub max_batch_concurrency: usize,
    pub max_preview_count: usize,
    pub max_total_preview_bytes: u64,
    pub max_progress_events: usize,
    pub max_total_progress_bytes: u64,
    pub max_log_events: usize,
    pub max_total_log_bytes: u64,
    pub epoch_poll_interval: Duration,
}

impl Default for WasmSandboxConfig {
    fn default() -> Self {
        Self {
            max_memory_bytes: DEFAULT_MAX_MEMORY_BYTES,
            max_fuel: DEFAULT_MAX_FUEL,
            max_table_elements: DEFAULT_MAX_TABLE_ELEMENTS,
            max_input_bytes: DEFAULT_MAX_INPUT_BYTES,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_output_count: DEFAULT_MAX_OUTPUT_COUNT,
            max_result_json_bytes: MAX_RESULT_JSON_BYTES,
            max_tool_calls: DEFAULT_MAX_TOOL_CALLS,
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            max_batch_concurrency: DEFAULT_MAX_BATCH_CONCURRENCY,
            max_preview_count: DEFAULT_MAX_PREVIEW_COUNT,
            max_total_preview_bytes: DEFAULT_MAX_TOTAL_PREVIEW_BYTES,
            max_progress_events: DEFAULT_MAX_PROGRESS_EVENTS,
            max_total_progress_bytes: DEFAULT_MAX_TOTAL_PROGRESS_BYTES,
            max_log_events: DEFAULT_MAX_LOG_EVENTS,
            max_total_log_bytes: DEFAULT_MAX_TOTAL_LOG_BYTES,
            epoch_poll_interval: Duration::from_millis(EPOCH_POLL_INTERVAL_MS),
        }
    }
}

/// Structured error exchanged across the `@0.2.0` WIT boundary (`record error`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostError {
    pub code: String,
    pub message: String,
    pub retryable: bool,
}

impl HostError {
    pub fn new(
        code: impl Into<String>,
        message: impl Into<String>,
        retryable: bool,
    ) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            retryable,
        }
    }

    pub fn invalid_input(message: impl Into<String>) -> Self {
        Self::new("invalid_input", message, false)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new("internal_error", message, false)
    }

    pub fn unavailable(message: impl Into<String>) -> Self {
        Self::new("unavailable", message, true)
    }

    pub fn cancelled() -> Self {
        Self::new("cancelled", "execution cancelled", false)
    }

    pub fn timed_out() -> Self {
        Self::new("workflow_timeout", "execution deadline exceeded", true)
    }
}

impl std::fmt::Display for HostError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.code.is_empty() {
            f.write_str(&self.message)
        } else {
            write!(f, "{}: {}", self.code, self.message)
        }
    }
}

/// Structured log severity matching `enum log-level` in `@0.2.0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
            Self::Warn => "warning",
            Self::Error => "error",
        }
    }
}

/// Typed failure returned by the sandboxed Wasm host.
#[derive(Debug, Error)]
pub enum WasmError {
    #[error("invalid .wasm module: {0}")]
    InvalidModule(String),
    #[error(".wasm SHA-256 mismatch: expected {expected}, got {actual}")]
    DigestMismatch { expected: String, actual: String },
    #[error("failed to compile .wasm component: {0}")]
    Compile(String),
    #[error("failed to link/instantiate .wasm component: {0}")]
    Instantiate(String),
    #[error("wasm execution exceeded fuel budget")]
    FuelExhausted,
    #[error("wasm execution exceeded memory limit: {0}")]
    MemoryLimitExceeded(String),
    #[error("wasm execution exceeded output limit: {0}")]
    OutputLimitExceeded(String),
    #[error("wasm execution cancelled")]
    Cancelled,
    #[error("wasm execution timed out")]
    TimedOut,
    #[error("wasm guest returned error ({code}): {message}")]
    GuestError {
        code: String,
        message: String,
        retryable: bool,
    },
    #[error("wasm guest trapped: {0}")]
    Trap(String),
    #[error("wasm host I/O error: {0}")]
    Io(String),
    #[error("wasm runtime is disabled in this build (compile with `--features wasm`)")]
    Disabled,
}

impl WasmError {
    /// Machine-readable error code surfaced in `executor-api` and workflow replies.
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidModule(_) => "wasm_module_invalid",
            Self::DigestMismatch { .. } => "wasm_sha256_mismatch",
            Self::Compile(_) => "wasm_compile_failed",
            Self::Instantiate(_) => "wasm_instantiate_failed",
            Self::FuelExhausted => "wasm_fuel_exhausted",
            Self::MemoryLimitExceeded(_) => "wasm_memory_limit_exceeded",
            Self::OutputLimitExceeded(_) => "wasm_output_limit_exceeded",
            Self::Cancelled => "cancelled",
            Self::TimedOut => "workflow_timeout",
            Self::GuestError { .. } => "wasm_guest_error",
            Self::Trap(_) => "wasm_trap",
            Self::Io(_) => "wasm_io_error",
            Self::Disabled => "wasm_runtime_disabled",
        }
    }
}

/// Validate `.wasm` bytes against size cap, magic header, and optional expected SHA-256.
pub fn validate_wasm_bytes(
    bytes: &[u8],
    expected_sha256: Option<&str>,
) -> Result<String, WasmError> {
    if bytes.len() < 8 {
        return Err(WasmError::InvalidModule(
            "module is smaller than the 8-byte WebAssembly header".into(),
        ));
    }
    if bytes.len() > MAX_WASM_MODULE_BYTES {
        return Err(WasmError::InvalidModule(format!(
            "module size {} bytes exceeds {} MiB limit",
            bytes.len(),
            MAX_WASM_MODULE_BYTES / (1024 * 1024)
        )));
    }
    if &bytes[..4] != WASM_MAGIC {
        return Err(WasmError::InvalidModule(
            "missing WebAssembly magic header (\\0asm)".into(),
        ));
    }
    let actual = hex::encode(Sha256::digest(bytes));
    if let Some(expected) = expected_sha256 {
        let normalized = expected
            .trim()
            .strip_prefix("sha256:")
            .unwrap_or(expected.trim())
            .to_ascii_lowercase();
        if normalized.len() != 64 || !normalized.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(WasmError::InvalidModule(format!(
                "invalid expected SHA-256 digest: {expected:?}"
            )));
        }
        if actual != normalized {
            return Err(WasmError::DigestMismatch {
                expected: normalized,
                actual,
            });
        }
    }
    Ok(actual)
}

/// Read a `.wasm` file safely without following symlinks, enforcing [`MAX_WASM_MODULE_BYTES`].
pub fn read_wasm_file_bounded(path: &Path) -> Result<Vec<u8>, WasmError> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| WasmError::Io(format!("cannot stat {}: {e}", path.display())))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(WasmError::InvalidModule(format!(
            "refusing to load symlink or non-regular file: {}",
            path.display()
        )));
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    let mut file = durable::open_nofollow(path, &opts)
        .map_err(|e| WasmError::Io(format!("cannot open {}: {e}", path.display())))?;
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(MAX_WASM_MODULE_BYTES));
    file.by_ref()
        .take((MAX_WASM_MODULE_BYTES as u64) + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| WasmError::Io(format!("cannot read {}: {e}", path.display())))?;
    if bytes.len() > MAX_WASM_MODULE_BYTES {
        return Err(WasmError::InvalidModule(format!(
            "module {} exceeds {} MiB limit",
            path.display(),
            MAX_WASM_MODULE_BYTES / (1024 * 1024)
        )));
    }
    Ok(bytes)
}

#[cfg(feature = "wasm")]
pub(crate) fn truncate_utf8_slice(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Validate an output name (`1..=128` safe ASCII characters, no traversal).
pub fn validate_output_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > 128 {
        return Err("output name must be 1..=128 bytes".into());
    }
    if name.starts_with('.') || name.contains("..") {
        return Err(format!("invalid output name {name:?}"));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'[' | b']'))
    {
        return Err(format!(
            "output name {name:?} contains disallowed characters"
        ));
    }
    Ok(())
}

/// Validate a memo key (`1..=128` safe ASCII characters, no traversal or control chars).
pub fn validate_memo_key(key: &str) -> Result<(), String> {
    if key.is_empty() || key.len() > 128 {
        return Err("memo key must be 1..=128 bytes".into());
    }
    if key.starts_with('.') || key.contains("..") {
        return Err(format!("invalid memo key {key:?}"));
    }
    if !key
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':' | b'/'))
    {
        return Err(format!("memo key {key:?} contains disallowed characters"));
    }
    Ok(())
}

/// Validate an IANA MIME type string and classify it into `"image" | "video" | "audio" | "file"`.
pub fn validate_mime(mime: &str) -> Result<&'static str, String> {
    let trimmed = mime.trim();
    if trimmed.is_empty()
        || trimmed.len() > 128
        || !trimmed.contains('/')
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err(format!("invalid MIME type {mime:?}"));
    }
    let lower = trimmed.to_ascii_lowercase();
    let kind = if lower.starts_with("image/") {
        "image"
    } else if lower.starts_with("video/") {
        "video"
    } else if lower.starts_with("audio/") {
        "audio"
    } else {
        "file"
    };
    Ok(kind)
}
