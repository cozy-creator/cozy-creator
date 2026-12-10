//! Sandboxed WebAssembly Component Model plugin host (`cozy:package@0.1.0`) powered by `wasmtime`.
//!
//! Security & safety invariants:
//! - `#![forbid(unsafe_code)]` (inherited from crate root; uses safe `Component::new` only,
//!   never `unsafe Component::deserialize`).
//! - Zero WASI capabilities: the `Linker` exposes ONLY `cozy:package/host@0.1.0`. Any module
//!   importing `wasi:filesystem/*`, `wasi:sockets/*`, `wasi:cli/*`, or any ambient host OS API
//!   is rejected at link/compile time (`instantiate_pre`).
//! - Strict memory ceiling enforced via `ResourceLimiter` (default 256 MiB linear memory cap).
//! - Deterministic fuel metering (`consume_fuel`) AND cooperative epoch interruption
//!   (`epoch_interruption`) so out-of-band `Command::Cancel` preempts infinite Wasm loops in
//!   ~10–50 ms.
//! - Allowlisted `read-input` and spool-confined `write-output` with `open_nofollow` and
//!   `max_output_bytes` enforcement.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use executor_api::Output;
use platform::durable;
use tensorfs::sha256::hex_digest;
use thiserror::Error;

/// Maximum permitted `.wasm` module size (32 MiB, matching `calcifer::packages_store`).
pub const MAX_WASM_MODULE_BYTES: usize = 32 * 1024 * 1024;
/// Default linear memory ceiling per Wasm invocation (256 MiB).
pub const DEFAULT_MAX_MEMORY_BYTES: usize = 256 * 1024 * 1024;
/// Default instruction fuel budget per Wasm invocation.
pub const DEFAULT_MAX_FUEL: u64 = 10_000_000_000;
/// Default maximum table elements per Wasm invocation.
pub const DEFAULT_MAX_TABLE_ELEMENTS: usize = 10_000;
/// Default per-input read cap (64 MiB).
pub const DEFAULT_MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
/// Default aggregate spool output cap (256 MiB).
pub const DEFAULT_MAX_OUTPUT_BYTES: u64 = 256 * 1024 * 1024;
/// Default maximum number of spool outputs per invocation (prevents 0-byte inode DoS).
pub const DEFAULT_MAX_OUTPUT_COUNT: usize = 256;
/// Maximum byte length of the JSON result returned by `invoke()` (16 MiB).
pub const MAX_RESULT_JSON_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum number of `call-builtin` sub-calls per invocation (prevents call-bombs).
pub const DEFAULT_MAX_BUILTIN_CALLS: u32 = 64;
/// Maximum byte length of a single guest log message.
pub const MAX_LOG_BYTES: usize = 16 * 1024;
/// Maximum byte length of a single guest progress stage or detail string.
pub const MAX_PROGRESS_STR_BYTES: usize = 4 * 1024;
/// Polling cadence for the cooperative cancellation / deadline epoch watchdog.
pub const EPOCH_POLL_INTERVAL_MS: u64 = 10;
/// Canonical WIT package version implemented by this host.
pub const WIT_CONTRACT_VERSION: &str = "cozy:package@0.1.0";
/// Standard WebAssembly binary magic header (`\0asm`).
const WASM_MAGIC: &[u8; 4] = b"\0asm";

/// Sandbox limits applied to each `.wasm` plugin invocation.
#[derive(Clone, Debug)]
pub struct WasmSandboxConfig {
    pub max_memory_bytes: usize,
    pub max_fuel: u64,
    pub max_table_elements: usize,
    pub max_input_bytes: usize,
    pub max_output_bytes: u64,
    pub max_output_count: usize,
    pub max_result_json_bytes: usize,
    pub max_builtin_calls: u32,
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
            max_builtin_calls: DEFAULT_MAX_BUILTIN_CALLS,
            epoch_poll_interval: Duration::from_millis(EPOCH_POLL_INTERVAL_MS),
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
    #[error("wasm plugin returned error: {0}")]
    GuestError(String),
    #[error("wasm plugin trapped: {0}")]
    Trap(String),
    #[error("wasm host I/O error: {0}")]
    Io(String),
    #[error("wasm plugin runtime is disabled in this build (compile with `--features wasm`)")]
    Disabled,
}

impl WasmError {
    /// Machine-readable error code surfaced in `executor-api` replies.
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
            Self::GuestError(_) => "wasm_guest_error",
            Self::Trap(_) => "wasm_trap",
            Self::Io(_) => "wasm_io_error",
            Self::Disabled => "wasm_runtime_disabled",
        }
    }
}

/// Live events emitted by a guest plugin via `report-progress` and `log`.
#[derive(Clone, Debug, PartialEq)]
pub enum WasmHostEvent {
    Progress {
        stage: String,
        fraction: Option<f32>,
        detail: Option<String>,
    },
    Log {
        level: &'static str,
        msg: String,
    },
}

/// Host sink receiving progress and log events during a Wasm invocation.
pub trait EventSink: Send {
    fn on_event(&mut self, event: WasmHostEvent);
}

/// No-op event sink used for offline `describe()` calls or silent invocations.
pub struct NullEventSink;
impl EventSink for NullEventSink {
    fn on_event(&mut self, _event: WasmHostEvent) {}
}

/// Host callback implementing `cozy:package/host.call-builtin`.
pub trait BuiltinCaller: Send {
    fn call_builtin(&mut self, target: &str, request_json: &str) -> Result<String, String>;
}

/// Default built-in caller refusing calls when no Engine/broker callback is attached.
pub struct UnavailableBuiltinCaller;
impl BuiltinCaller for UnavailableBuiltinCaller {
    fn call_builtin(&mut self, target: &str, _request_json: &str) -> Result<String, String> {
        Err(format!(
            "builtin_unavailable: call-builtin({target:?}) requires an attached Engine/Strassen dispatcher"
        ))
    }
}

/// Per-invocation context passed into [`CompiledWasmPlugin::invoke`].
pub struct WasmInvokeContext {
    pub request_id: String,
    pub entrypoint: String,
    pub request_json: String,
    pub spool: PathBuf,
    pub max_output_bytes: u64,
    pub allowed_inputs: BTreeMap<String, PathBuf>,
    pub cancel_flag: Arc<AtomicBool>,
    pub deadline: Option<Instant>,
}

/// Successful outcome of a single Wasm invocation.
#[derive(Clone, Debug)]
pub struct WasmInvokeResult {
    pub response_json: String,
    pub outputs: Vec<Output>,
    pub fuel_consumed: u64,
}

/// Validate `.wasm` bytes against size cap, magic header, and optional expected SHA-256.
pub fn validate_wasm_bytes(bytes: &[u8], expected_sha256: Option<&str>) -> Result<String, WasmError> {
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
    let actual = hex_digest(bytes);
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

fn normalize_log_level(level: &str) -> &'static str {
    match level.trim().to_ascii_lowercase().as_str() {
        "debug" | "trace" => "debug",
        "warn" | "warning" => "warning",
        "error" | "critical" | "fatal" => "error",
        _ => "info",
    }
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

fn validate_output_name(name: &str) -> Result<(), String> {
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
        return Err(format!("output name {name:?} contains disallowed characters"));
    }
    Ok(())
}

fn validate_mime(mime: &str) -> Result<&'static str, String> {
    let trimmed = mime.trim();
    if trimmed.is_empty()
        || trimmed.len() > 128
        || !trimmed.contains('/')
        || trimmed.bytes().any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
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

fn write_spool_output_checked(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create spool dir {}: {e}", parent.display()))?;
        if let Ok(meta) = fs::symlink_metadata(parent)
            && meta.file_type().is_symlink()
        {
            return Err(format!("refusing to write through symlink spool {}", parent.display()));
        }
    }
    crate::server::write_spool_file_checked_pub(path, bytes)
        .map_err(|e| format!("failed to write output {}: {e}", path.display()))
}

#[cfg(feature = "wasm")]
mod runtime {
    use super::*;
    use wasmtime::component::{Component, InstancePre, Linker};
    use wasmtime::{Config, Engine, OptLevel, ResourceLimiter, Store, StoreLimits, StoreLimitsBuilder, Trap};

    wasmtime::component::bindgen!({
        path: "wit",
        world: "plugin",
    });

    struct TrackingLimits {
        inner: StoreLimits,
        max_memory_bytes: usize,
        total_memory_bytes: usize,
        memory_denied: bool,
    }

    impl TrackingLimits {
        fn new(max_memory_bytes: usize, max_table_elements: usize) -> Self {
            let inner = StoreLimitsBuilder::new()
                .memory_size(max_memory_bytes)
                .table_elements(max_table_elements)
                .instances(10)
                .tables(10)
                .memories(2)
                .trap_on_grow_failure(false)
                .build();
            Self {
                inner,
                max_memory_bytes,
                total_memory_bytes: 0,
                memory_denied: false,
            }
        }
    }

    impl ResourceLimiter for TrackingLimits {
        fn memory_growing(
            &mut self,
            current: usize,
            desired: usize,
            maximum: Option<usize>,
        ) -> wasmtime::Result<bool> {
            let next_total = self
                .total_memory_bytes
                .saturating_sub(current)
                .saturating_add(desired);
            if next_total > self.max_memory_bytes {
                self.memory_denied = true;
                return Ok(false);
            }
            match self.inner.memory_growing(current, desired, maximum) {
                Ok(true) => {
                    self.total_memory_bytes = next_total;
                    Ok(true)
                }
                Ok(false) => {
                    self.memory_denied = true;
                    Ok(false)
                }
                Err(err) => {
                    self.memory_denied = true;
                    Err(err)
                }
            }
        }

        fn table_growing(
            &mut self,
            current: usize,
            desired: usize,
            maximum: Option<usize>,
        ) -> wasmtime::Result<bool> {
            self.inner.table_growing(current, desired, maximum)
        }

        fn instances(&self) -> usize {
            self.inner.instances()
        }

        fn tables(&self) -> usize {
            self.inner.tables()
        }

        fn memories(&self) -> usize {
            self.inner.memories()
        }
    }

    struct HostState {
        limits: TrackingLimits,
        request_id: String,
        spool: PathBuf,
        max_input_bytes: usize,
        max_output_bytes: u64,
        max_output_count: usize,
        max_builtin_calls: u32,
        builtin_calls: u32,
        total_output_bytes: u64,
        allowed_inputs: BTreeMap<String, PathBuf>,
        outputs: Vec<Output>,
        sink: Box<dyn EventSink>,
        builtins: Box<dyn BuiltinCaller>,
    }

    impl cozy::package::host::Host for HostState {
        fn report_progress(
            &mut self,
            stage: String,
            fraction: Option<f32>,
            detail: Option<String>,
        ) {
            let stage = truncate_utf8(&stage, MAX_PROGRESS_STR_BYTES);
            let fraction = fraction.filter(|f| f.is_finite()).map(|f| f.clamp(0.0, 1.0));
            let detail = detail.map(|d| truncate_utf8(&d, MAX_PROGRESS_STR_BYTES));
            self.sink.on_event(WasmHostEvent::Progress {
                stage,
                fraction,
                detail,
            });
        }

        fn log(&mut self, level: String, msg: String) {
            let level = normalize_log_level(&level);
            let msg = truncate_utf8(&msg, MAX_LOG_BYTES);
            self.sink.on_event(WasmHostEvent::Log { level, msg });
        }

        fn call_builtin(
            &mut self,
            target: String,
            request_json: String,
        ) -> Result<String, String> {
            if target.trim().is_empty() {
                return Err("call-builtin target must not be empty".into());
            }
            if self.builtin_calls >= self.max_builtin_calls {
                return Err(format!(
                    "builtin_call_limit_exceeded: invocation exceeded max {} call-builtin calls",
                    self.max_builtin_calls
                ));
            }
            self.builtin_calls += 1;
            self.builtins.call_builtin(target.trim(), &request_json)
        }

        fn read_input(&mut self, handle: String) -> Result<Vec<u8>, String> {
            if handle.is_empty() || handle.contains("..") || handle.contains('\0') {
                return Err(format!("invalid input handle: {handle:?}"));
            }
            let Some(path) = self.allowed_inputs.get(&handle) else {
                return Err(format!("input_not_found: handle {handle:?} is not allowlisted"));
            };
            let meta = fs::symlink_metadata(path)
                .map_err(|e| format!("cannot stat input {handle:?}: {e}"))?;
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(format!("refusing symlink or non-regular input {handle:?}"));
            }
            let mut opts = OpenOptions::new();
            opts.read(true);
            let mut file = durable::open_nofollow(path, &opts)
                .map_err(|e| format!("cannot open input {handle:?}: {e}"))?;
            let mut bytes = Vec::with_capacity((meta.len() as usize).min(self.max_input_bytes));
            file.by_ref()
                .take((self.max_input_bytes as u64) + 1)
                .read_to_end(&mut bytes)
                .map_err(|e| format!("cannot read input {handle:?}: {e}"))?;
            if bytes.len() > self.max_input_bytes {
                return Err(format!(
                    "input {handle:?} exceeds {} byte limit",
                    self.max_input_bytes
                ));
            }
            Ok(bytes)
        }

        fn write_output(
            &mut self,
            name: String,
            mime: String,
            bytes: Vec<u8>,
        ) -> Result<String, String> {
            validate_output_name(&name)?;
            let kind = validate_mime(&mime)?;
            if self.outputs.len() >= self.max_output_count {
                return Err(format!(
                    "output_count_limit_exceeded: invocation exceeded max {} spool outputs",
                    self.max_output_count
                ));
            }
            let size = bytes.len() as u64;
            let next_total = self.total_output_bytes.saturating_add(size);
            if next_total > self.max_output_bytes {
                return Err(format!(
                    "output budget exceeded ({next_total} > {} bytes)",
                    self.max_output_bytes
                ));
            }
            let idx = self.outputs.len();
            let asset_ref = format!("attempt:{}/{kind}/{idx}", self.request_id);
            let spool_file = self.spool.join(format!("{kind}-{idx}"));
            write_spool_output_checked(&spool_file, &bytes)?;
            self.total_output_bytes = next_total;
            self.outputs.push(Output {
                output_id: name,
                asset_ref: asset_ref.clone(),
                kind: kind.to_owned(),
                media_type: mime.trim().to_owned(),
                size_bytes: Some(size),
            });
            Ok(asset_ref)
        }
    }

    /// Guard that signals and joins the epoch-interruption watchdog thread on drop.
    struct WatchdogGuard {
        done: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl WatchdogGuard {
        fn spawn(
            engine: Engine,
            cancel_flag: Arc<AtomicBool>,
            deadline: Option<Instant>,
            poll_interval: Duration,
        ) -> Result<Self, WasmError> {
            let done = Arc::new(AtomicBool::new(false));
            let done_bg = Arc::clone(&done);
            let handle = std::thread::Builder::new()
                .name("cozy-wasm-epoch".into())
                .spawn(move || {
                    while !done_bg.load(Ordering::Relaxed) {
                        let timed_out = deadline.is_some_and(|dl| Instant::now() >= dl);
                        if cancel_flag.load(Ordering::Relaxed) || timed_out {
                            engine.increment_epoch();
                            break;
                        }
                        std::thread::sleep(poll_interval);
                    }
                })
                .map_err(|e| WasmError::Io(format!("failed to spawn epoch watchdog: {e}")))?;
            Ok(Self {
                done,
                handle: Some(handle),
            })
        }
    }

    impl Drop for WatchdogGuard {
        fn drop(&mut self) {
            self.done.store(true, Ordering::Relaxed);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    /// Precompiled, link-validated WebAssembly Component Model plugin ready for sandboxed invocation.
    pub struct CompiledWasmPlugin {
        engine: Engine,
        instance_pre: InstancePre<HostState>,
        sha256: String,
        size_bytes: u64,
        config: WasmSandboxConfig,
    }

    impl CompiledWasmPlugin {
        /// Validate, compile, and link-check `.wasm` bytes against the zero-WASI `cozy:package@0.1.0` host.
        pub fn from_bytes(
            bytes: &[u8],
            expected_sha256: Option<&str>,
            config: WasmSandboxConfig,
        ) -> Result<Self, WasmError> {
            let sha256 = validate_wasm_bytes(bytes, expected_sha256)?;
            let mut engine_cfg = Config::new();
            engine_cfg.wasm_component_model(true);
            engine_cfg.consume_fuel(true);
            engine_cfg.epoch_interruption(true);
            engine_cfg.cranelift_opt_level(OptLevel::Speed);
            let engine = Engine::new(&engine_cfg)
                .map_err(|e| WasmError::Compile(format!("engine init: {e}")))?;

            // Safe Component Model compilation — zero `unsafe`, validates component binary.
            let component = Component::new(&engine, bytes)
                .map_err(|e| WasmError::Compile(format!("{e}")))?;

            // Strictly link ONLY `cozy:package/host@0.1.0` — zero WASI FS/net/env/process imports.
            let mut linker: Linker<HostState> = Linker::new(&engine);
            Plugin::add_to_linker::<_, wasmtime::component::HasSelf<_>>(&mut linker, |state| state)
                .map_err(|e| WasmError::Instantiate(format!("linker setup: {e}")))?;
            let instance_pre = linker
                .instantiate_pre(&component)
                .map_err(|e| WasmError::Instantiate(format!("{e}")))?;

            Ok(Self {
                engine,
                instance_pre,
                sha256,
                size_bytes: bytes.len() as u64,
                config,
            })
        }

        /// Load, verify, compile, and link-check a `.wasm` component file from disk.
        pub fn from_file(
            path: &Path,
            expected_sha256: Option<&str>,
            config: WasmSandboxConfig,
        ) -> Result<Self, WasmError> {
            let bytes = read_wasm_file_bounded(path)?;
            Self::from_bytes(&bytes, expected_sha256, config)
        }

        pub fn sha256(&self) -> &str {
            &self.sha256
        }

        pub fn size_bytes(&self) -> u64 {
            self.size_bytes
        }

        pub fn config(&self) -> &WasmSandboxConfig {
            &self.config
        }

        /// Call the optional `describe() -> string` export if the component provides it.
        pub fn describe(&self) -> Result<Option<String>, WasmError> {
            let state = HostState {
                limits: TrackingLimits::new(
                    self.config.max_memory_bytes.min(64 * 1024 * 1024),
                    self.config.max_table_elements,
                ),
                request_id: "describe".into(),
                spool: PathBuf::new(),
                max_input_bytes: 0,
                max_output_bytes: 0,
                max_output_count: 0,
                max_builtin_calls: 0,
                builtin_calls: 0,
                total_output_bytes: 0,
                allowed_inputs: BTreeMap::new(),
                outputs: Vec::new(),
                sink: Box::new(NullEventSink),
                builtins: Box::new(UnavailableBuiltinCaller),
            };
            let mut store = Store::new(&self.engine, state);
            store.limiter(|s| &mut s.limits);
            store
                .set_fuel(self.config.max_fuel.min(100_000_000))
                .map_err(|e| WasmError::Instantiate(format!("set_fuel: {e}")))?;
            store.set_epoch_deadline(1);

            let instance = self
                .instance_pre
                .instantiate(&mut store)
                .map_err(|e| classify_wasm_error(&store, e, false))?;
            let Ok(func) = instance.get_typed_func::<(), (String,)>(&mut store, "describe") else {
                return Ok(None);
            };
            let (doc,) = func
                .call(&mut store, ())
                .map_err(|e| classify_wasm_error(&store, e, false))?;
            Ok(Some(doc))
        }

        /// Execute `invoke(entrypoint, request-json)` inside a fresh, isolated `wasmtime::Store`.
        pub fn invoke(
            &self,
            ctx: WasmInvokeContext,
            sink: Box<dyn EventSink>,
            builtins: Box<dyn BuiltinCaller>,
        ) -> Result<WasmInvokeResult, WasmError> {
            if ctx.cancel_flag.load(Ordering::Relaxed) {
                return Err(WasmError::Cancelled);
            }
            let max_output_bytes = if ctx.max_output_bytes > 0 {
                ctx.max_output_bytes.min(self.config.max_output_bytes)
            } else {
                self.config.max_output_bytes
            };
            let state = HostState {
                limits: TrackingLimits::new(
                    self.config.max_memory_bytes,
                    self.config.max_table_elements,
                ),
                request_id: ctx.request_id,
                spool: ctx.spool,
                max_input_bytes: self.config.max_input_bytes,
                max_output_bytes,
                max_output_count: self.config.max_output_count,
                max_builtin_calls: self.config.max_builtin_calls,
                builtin_calls: 0,
                total_output_bytes: 0,
                allowed_inputs: ctx.allowed_inputs,
                outputs: Vec::new(),
                sink,
                builtins,
            };
            let mut store = Store::new(&self.engine, state);
            store.limiter(|s| &mut s.limits);
            store
                .set_fuel(self.config.max_fuel)
                .map_err(|e| WasmError::Instantiate(format!("set_fuel: {e}")))?;
            store.set_epoch_deadline(1);

            let _watchdog = WatchdogGuard::spawn(
                self.engine.clone(),
                Arc::clone(&ctx.cancel_flag),
                ctx.deadline,
                self.config.epoch_poll_interval,
            )?;

            let instance = self
                .instance_pre
                .instantiate(&mut store)
                .map_err(|e| classify_wasm_error(&store, e, ctx.cancel_flag.load(Ordering::Relaxed)))?;
            let plugin = Plugin::new(&mut store, &instance)
                .map_err(|e| WasmError::Instantiate(format!("{e}")))?;

            let call_res = plugin.call_invoke(&mut store, &ctx.entrypoint, &ctx.request_json);
            let cancelled = ctx.cancel_flag.load(Ordering::Acquire)
                || ctx.deadline.is_some_and(|dl| Instant::now() >= dl);
            drop(_watchdog);

            if cancelled {
                return Err(WasmError::Cancelled);
            }
            let guest_result = call_res.map_err(|e| classify_wasm_error(&store, e, cancelled))?;
            let response_json = guest_result.map_err(WasmError::GuestError)?;
            if response_json.len() > self.config.max_result_json_bytes {
                return Err(WasmError::OutputLimitExceeded(format!(
                    "invoke response JSON size {} bytes exceeds {} byte limit",
                    response_json.len(),
                    self.config.max_result_json_bytes
                )));
            }
            let remaining_fuel = store.get_fuel().unwrap_or(0);
            let fuel_consumed = self.config.max_fuel.saturating_sub(remaining_fuel);
            let outputs = std::mem::take(&mut store.data_mut().outputs);

            Ok(WasmInvokeResult {
                response_json,
                outputs,
                fuel_consumed,
            })
        }
    }

    fn classify_wasm_error(
        store: &Store<HostState>,
        err: wasmtime::Error,
        cancelled: bool,
    ) -> WasmError {
        if cancelled {
            return WasmError::Cancelled;
        }
        if let Some(trap) = err.downcast_ref::<Trap>() {
            match trap {
                Trap::Interrupt => return WasmError::Cancelled,
                Trap::OutOfFuel => return WasmError::FuelExhausted,
                _ => {}
            }
        }
        let msg = format!("{err:#}");
        if store.data().limits.memory_denied
            || msg.contains("memory minimum size")
            || msg.contains("exceeds memory limits")
            || msg.contains("memory_size")
            || msg.contains("failed to grow memory")
        {
            return WasmError::MemoryLimitExceeded(msg);
        }
        if msg.contains("all fuel consumed") || msg.contains("out of fuel") {
            return WasmError::FuelExhausted;
        }
        if msg.contains("epoch") && msg.contains("interrupt") {
            return WasmError::Cancelled;
        }
        WasmError::Trap(msg)
    }
}

#[cfg(not(feature = "wasm"))]
mod runtime {
    use super::*;

    pub struct CompiledWasmPlugin {
        sha256: String,
        size_bytes: u64,
        config: WasmSandboxConfig,
    }

    impl CompiledWasmPlugin {
        pub fn from_bytes(
            bytes: &[u8],
            expected_sha256: Option<&str>,
            config: WasmSandboxConfig,
        ) -> Result<Self, WasmError> {
            let _ = validate_wasm_bytes(bytes, expected_sha256)?;
            let _ = config;
            Err(WasmError::Disabled)
        }

        pub fn from_file(
            path: &Path,
            expected_sha256: Option<&str>,
            config: WasmSandboxConfig,
        ) -> Result<Self, WasmError> {
            let bytes = read_wasm_file_bounded(path)?;
            Self::from_bytes(&bytes, expected_sha256, config)
        }

        pub fn sha256(&self) -> &str {
            &self.sha256
        }

        pub fn size_bytes(&self) -> u64 {
            self.size_bytes
        }

        pub fn config(&self) -> &WasmSandboxConfig {
            &self.config
        }

        pub fn describe(&self) -> Result<Option<String>, WasmError> {
            Err(WasmError::Disabled)
        }

        pub fn invoke(
            &self,
            _ctx: WasmInvokeContext,
            _sink: Box<dyn EventSink>,
            _builtins: Box<dyn BuiltinCaller>,
        ) -> Result<WasmInvokeResult, WasmError> {
            Err(WasmError::Disabled)
        }
    }
}

pub use runtime::CompiledWasmPlugin;
