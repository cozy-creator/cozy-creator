//! Sandboxed WebAssembly Component Model plugin & workflow host
//! (`cozy:package@0.1.0`, `cozy:media@0.1.0`, `cozy:workflow@0.1.0`) powered by `wasmtime`.
//!
//! Security & safety invariants:
//! - `#![forbid(unsafe_code)]` (inherited from crate root; uses safe `Component::new` only,
//!   never `unsafe Component::deserialize`).
//! - Zero WASI capabilities: the `Linker` exposes ONLY the explicit Cozy WIT interfaces
//!   (`cozy:package/host@0.1.0` + `cozy:media/ops@0.1.0` for plugins; `cozy:workflow/host@0.1.0`
//!   + `cozy:media/ops@0.1.0` for detached workflows). Any module importing `wasi:filesystem/*`,
//!   `wasi:sockets/*`, `wasi:cli/*`, or any ambient host OS API is rejected at link/compile time
//!   (`instantiate_pre`).
//! - Strict memory ceiling enforced via `ResourceLimiter` (default 256 MiB linear memory cap).
//! - Deterministic fuel metering (`consume_fuel`) AND cooperative epoch interruption
//!   (`epoch_interruption`) so out-of-band cancellation or wall-clock deadlines preempt infinite
//!   Wasm loops in ~10–50 ms.
//! - Native-speed `cozy:media/ops@0.1.0` backed by `strassen-media` behind bounded opaque handles
//!   so `.wasm` modules never run slow pixel/audio loops in linear memory.
//! - Allowlisted `read-input` and spool-confined `write-output` with `open_nofollow` and
//!   `max_output_bytes` enforcement.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use executor_api::{Output, StagedInputs};
use platform::durable;
use strassen_media::{
    RoundingMode, decode_webp_lossless_header, decode_webp_lossless_rgba, encode_png_rgb,
    encode_ppm_rgb, encode_webp_rgb, resize_bilinear_rgb8, resize_lanczos3_rgb8, try_decode_ppm_p6,
    try_decode_wav_stereo_f32,
};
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
/// Maximum byte length of the JSON result returned by `invoke()` or `run()` (16 MiB).
pub const MAX_RESULT_JSON_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum number of `call-builtin` / `call-tool` sub-calls per invocation.
pub const DEFAULT_MAX_BUILTIN_CALLS: u32 = 64;
/// Maximum byte length of a single guest log message.
pub const MAX_LOG_BYTES: usize = 16 * 1024;
/// Maximum byte length of a single guest progress stage or detail string.
pub const MAX_PROGRESS_STR_BYTES: usize = 4 * 1024;
/// Polling cadence for the cooperative cancellation / deadline epoch watchdog.
pub const EPOCH_POLL_INTERVAL_MS: u64 = 10;
/// Canonical WIT host world version implemented by this host (`cozy.package/1`, `xs-247`).
pub const WIT_CONTRACT_VERSION: &str = "cozy:package/host@0.1.0";
/// Maximum byte length of a single guest preview frame emitted via `report-preview` (8 MiB).
pub const MAX_PREVIEW_BYTES: usize = 8 * 1024 * 1024;
/// Default maximum number of `report-preview` frames emitted per invocation.
pub const DEFAULT_MAX_PREVIEW_COUNT: usize = 64;
/// Default aggregate byte cap across all `report-preview` frames per invocation (32 MiB).
pub const DEFAULT_MAX_TOTAL_PREVIEW_BYTES: u64 = 32 * 1024 * 1024;
/// Default maximum number of `report-progress` events emitted per invocation.
pub const DEFAULT_MAX_PROGRESS_EVENTS: usize = 512;
/// Default aggregate byte cap across all `report-progress` strings per invocation (512 KiB).
pub const DEFAULT_MAX_TOTAL_PROGRESS_BYTES: u64 = 512 * 1024;
/// Default maximum number of `log` events emitted per invocation (plugin and workflow worlds).
pub const DEFAULT_MAX_LOG_EVENTS: usize = 1_024;
/// Default aggregate byte cap across all `log` messages per invocation (2 MiB).
pub const DEFAULT_MAX_TOTAL_LOG_BYTES: u64 = 2 * 1024 * 1024;
/// Canonical WIT workflow world version implemented by this host (`WORKFLOWS_V1`).
pub const WIT_WORKFLOW_CONTRACT_VERSION: &str = "cozy:workflow/runtime@0.1.0";
/// Canonical WIT media interface version implemented by this host.
pub const WIT_MEDIA_CONTRACT_VERSION: &str = "cozy:media/ops@0.1.0";
/// Maximum number of live opaque media handles per Wasm store.
pub const MAX_MEDIA_HANDLES: usize = 64;
/// Maximum size in bytes of a single decoded image or audio buffer in host media memory (32 MiB).
pub const MAX_MEDIA_BUFFER_BYTES: usize = 32 * 1024 * 1024;
/// Maximum aggregate decoded media bytes held simultaneously in one Wasm store (128 MiB).
pub const MAX_TOTAL_MEDIA_BYTES: usize = 128 * 1024 * 1024;
/// Maximum image width or height accepted by `cozy:media/ops`.
pub const MAX_MEDIA_DIMENSION: u32 = 8192;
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
    pub max_builtin_calls: u32,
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
            max_builtin_calls: DEFAULT_MAX_BUILTIN_CALLS,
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
            Self::GuestError(_) => "wasm_guest_error",
            Self::Trap(_) => "wasm_trap",
            Self::Io(_) => "wasm_io_error",
            Self::Disabled => "wasm_runtime_disabled",
        }
    }
}

/// Live events emitted by a guest plugin via `report-progress`, `log`, and `report-preview`.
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
    Preview {
        mime: String,
        bytes: Vec<u8>,
    },
}

/// Inspected Component Model imports and exports of a `.wasm` binary (`cozy:package/host@0.1.0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentWorldInfo {
    pub imports: Vec<String>,
    pub exports: Vec<String>,
    pub imports_cozy_host: bool,
    pub imports_cozy_media: bool,
    pub exports_invoke: bool,
    pub exports_describe: bool,
    pub disallowed_imports: Vec<String>,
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

/// Host callback implementing `cozy:package/host@0.1.0.call`.
pub trait BuiltinCaller: Send {
    fn call_builtin(&mut self, function: &str, request_json: &str) -> Result<String, String>;
}

/// Canonical alias for [`BuiltinCaller`] matching the `cozy:package/host@0.1.0` `call` verb.
pub use BuiltinCaller as PackageCaller;

/// Default caller refusing `call` when no Engine/broker callback is attached.
pub struct UnavailableBuiltinCaller;
impl BuiltinCaller for UnavailableBuiltinCaller {
    fn call_builtin(&mut self, function: &str, _request_json: &str) -> Result<String, String> {
        Err(format!(
            "builtin_unavailable: call({function:?}) requires an attached Engine/Strassen dispatcher"
        ))
    }
}

/// Host callbacks implementing `cozy:workflow/host@0.1.0` for detached `.wasm` workflows.
pub trait WorkflowHost: Send {
    fn call_tool(&mut self, target: &str, json_input: &str, stays: bool) -> Result<String, String>;

    fn rewrite(&mut self, prompt: &str, model: &str) -> Result<String, String>;

    fn guide(&mut self, model: &str) -> Result<String, String>;

    fn discover(&mut self, query_json: &str) -> Result<String, String>;

    fn emit_output(&mut self, name: &str, artifact_ref: &str) -> Result<(), String>;

    fn log(&mut self, level: &'static str, msg: String);
}

/// Per-invocation context passed into [`CompiledWasmPlugin::invoke`].
pub struct WasmInvokeContext {
    pub request_id: String,
    pub entrypoint: String,
    pub request_json: String,
    pub spool: PathBuf,
    pub max_output_bytes: u64,
    pub allowed_inputs: StagedInputs,
    pub cancel_flag: Arc<AtomicBool>,
    pub deadline: Option<Instant>,
    /// Whether live previews were explicitly enabled/requested for this invocation.
    /// When `false`, `report-preview` drops frames at the host boundary without queuing.
    pub previews_enabled: bool,
}

/// Successful outcome of a single Wasm plugin invocation.
#[derive(Clone, Debug)]
pub struct WasmInvokeResult {
    pub response_json: String,
    pub outputs: Vec<Output>,
    pub fuel_consumed: u64,
}

/// Per-execution context passed into [`CompiledWasmWorkflow::run`].
pub struct WasmWorkflowContext {
    pub workflow_id: String,
    pub params: BTreeMap<String, String>,
    pub inputs: BTreeMap<String, String>,
    pub cancel_flag: Arc<AtomicBool>,
    pub deadline: Option<Instant>,
}

/// Successful outcome of a detached `.wasm` workflow execution.
#[derive(Clone, Debug)]
pub struct WasmWorkflowResult {
    pub response_json: String,
    pub fuel_consumed: u64,
}

/// Metadata returned by `cozy:media/ops.image-meta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaImageInfo {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
}

/// Metadata returned by `cozy:media/ops.audio-meta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaAudioInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
}

struct DecodedImage {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

struct DecodedAudio {
    sample_rate: u32,
    left: Vec<f32>,
    right: Vec<f32>,
}

/// Bounded per-store opaque handle table backing `cozy:media/ops@0.1.0` via `strassen-media`.
pub struct MediaHandleTable {
    next_handle: u32,
    images: BTreeMap<u32, DecodedImage>,
    audios: BTreeMap<u32, DecodedAudio>,
    total_bytes: usize,
}

impl Default for MediaHandleTable {
    fn default() -> Self {
        Self::new()
    }
}

impl MediaHandleTable {
    pub fn new() -> Self {
        Self {
            next_handle: 1,
            images: BTreeMap::new(),
            audios: BTreeMap::new(),
            total_bytes: 0,
        }
    }

    fn alloc_handle(&mut self) -> Result<u32, String> {
        let count = self.images.len().saturating_add(self.audios.len());
        if count >= MAX_MEDIA_HANDLES {
            return Err(format!(
                "media_handle_limit_exceeded: at most {MAX_MEDIA_HANDLES} live media handles permitted"
            ));
        }
        let handle = self.next_handle;
        self.next_handle = self.next_handle.checked_add(1).ok_or_else(|| {
            "media_handle_overflow: exhausted opaque media handle space".to_owned()
        })?;
        Ok(handle)
    }

    fn reserve_bytes(&mut self, bytes: usize) -> Result<(), String> {
        if bytes > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "media_buffer_limit_exceeded: decoded buffer {bytes} bytes exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit"
            ));
        }
        let next = self.total_bytes.saturating_add(bytes);
        if next > MAX_TOTAL_MEDIA_BYTES {
            return Err(format!(
                "media_memory_limit_exceeded: aggregate media buffers {next} bytes exceed {MAX_TOTAL_MEDIA_BYTES} byte limit"
            ));
        }
        self.total_bytes = next;
        Ok(())
    }

    fn check_image_budget(
        &self,
        width: u32,
        height: u32,
        decode_channels: usize,
    ) -> Result<usize, String> {
        if width == 0 || height == 0 || width > MAX_MEDIA_DIMENSION || height > MAX_MEDIA_DIMENSION
        {
            return Err(format!(
                "decode_image: dimensions {width}x{height} out of 1..={MAX_MEDIA_DIMENSION} range"
            ));
        }
        let count = self.images.len().saturating_add(self.audios.len());
        if count >= MAX_MEDIA_HANDLES {
            return Err(format!(
                "media_handle_limit_exceeded: at most {MAX_MEDIA_HANDLES} live media handles permitted"
            ));
        }
        let decode_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(decode_channels))
            .ok_or_else(|| "decode_image: pixel buffer size overflow".to_owned())?;
        if decode_bytes > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "media_buffer_limit_exceeded: decoded image {width}x{height} ({decode_bytes} bytes) exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit"
            ));
        }
        let rgb_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| "decode_image: RGB buffer size overflow".to_owned())?;
        if self.total_bytes.saturating_add(rgb_bytes) > MAX_TOTAL_MEDIA_BYTES {
            return Err(format!(
                "media_memory_limit_exceeded: decoded image would exceed {MAX_TOTAL_MEDIA_BYTES} byte aggregate media limit"
            ));
        }
        Ok(rgb_bytes)
    }

    pub fn decode_image(&mut self, bytes: &[u8]) -> Result<u32, String> {
        if bytes.is_empty() {
            return Err("decode_image: empty image payload".into());
        }
        if bytes.len() > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "decode_image: encoded payload {} bytes exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit",
                bytes.len()
            ));
        }
        let (width, height, rgb) = if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
            let (w, h) = precheck_png_header(bytes)?;
            let _ = self.check_image_budget(w, h, 4)?;
            strassen_media::image::try_decode_png(bytes, false)
                .ok_or_else(|| "decode_image: unsupported or corrupt PNG payload".to_owned())?
        } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            let header = decode_webp_lossless_header(bytes)
                .map_err(|e| format!("decode_image (webp header): {e}"))?;
            let _ = self.check_image_budget(header.width, header.height, 4)?;
            let (rgba, w, h) = decode_webp_lossless_rgba(bytes)
                .map_err(|e| format!("decode_image (webp): {e}"))?;
            (
                w,
                h,
                strassen_media::image::composite_rgba8_over_white_in_place(rgba),
            )
        } else if bytes.starts_with(b"P6") {
            let (w, h) = precheck_ppm_header(bytes)?;
            let _ = self.check_image_budget(w, h, 3)?;
            try_decode_ppm_p6(bytes)
                .ok_or_else(|| "decode_image: corrupt PPM P6 payload".to_owned())?
        } else {
            return Err(
                "decode_image: unsupported image format (expected 8-bit PNG, lossless WebP, or PPM P6)"
                    .into(),
            );
        };
        if width == 0 || height == 0 || width > MAX_MEDIA_DIMENSION || height > MAX_MEDIA_DIMENSION
        {
            return Err(format!(
                "decode_image: dimensions {width}x{height} out of 1..={MAX_MEDIA_DIMENSION} range"
            ));
        }
        self.reserve_bytes(rgb.len())?;
        let handle = match self.alloc_handle() {
            Ok(h) => h,
            Err(e) => {
                self.total_bytes = self.total_bytes.saturating_sub(rgb.len());
                return Err(e);
            }
        };
        self.images
            .insert(handle, DecodedImage { width, height, rgb });
        Ok(handle)
    }

    pub fn image_meta(&self, handle: u32) -> Result<MediaImageInfo, String> {
        let img = self
            .images
            .get(&handle)
            .ok_or_else(|| format!("unknown image handle {handle}"))?;
        Ok(MediaImageInfo {
            width: img.width,
            height: img.height,
            channels: 3,
        })
    }

    pub fn resize_image(
        &mut self,
        handle: u32,
        width: u32,
        height: u32,
        filter: &str,
    ) -> Result<u32, String> {
        if width == 0 || height == 0 || width > MAX_MEDIA_DIMENSION || height > MAX_MEDIA_DIMENSION
        {
            return Err(format!(
                "resize_image: target dimensions {width}x{height} out of 1..={MAX_MEDIA_DIMENSION} range"
            ));
        }
        let dst_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| "resize_image: target buffer size overflow".to_owned())?;
        if dst_bytes > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "resize_image: target buffer {dst_bytes} bytes exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit"
            ));
        }
        if self.total_bytes.saturating_add(dst_bytes) > MAX_TOTAL_MEDIA_BYTES {
            return Err(format!(
                "media_memory_limit_exceeded: resize target would exceed {MAX_TOTAL_MEDIA_BYTES} byte limit"
            ));
        }
        let src = self
            .images
            .get(&handle)
            .ok_or_else(|| format!("unknown image handle {handle}"))?;
        let resized = match filter.trim().to_ascii_lowercase().as_str() {
            "" | "lanczos" | "lanczos3" => resize_lanczos3_rgb8(
                &src.rgb,
                src.width as usize,
                src.height as usize,
                width as usize,
                height as usize,
                RoundingMode::HalfAwayFromZero,
            ),
            "bilinear" => resize_bilinear_rgb8(
                &src.rgb,
                src.width as usize,
                src.height as usize,
                width as usize,
                height as usize,
                RoundingMode::HalfAwayFromZero,
            ),
            other => {
                return Err(format!(
                    "resize_image: unsupported filter {other:?} (expected lanczos3 or bilinear)"
                ));
            }
        }
        .map_err(|e| format!("resize_image: {e}"))?;
        self.reserve_bytes(resized.len())?;
        let new_handle = match self.alloc_handle() {
            Ok(h) => h,
            Err(e) => {
                self.total_bytes = self.total_bytes.saturating_sub(resized.len());
                return Err(e);
            }
        };
        self.images.insert(
            new_handle,
            DecodedImage {
                width,
                height,
                rgb: resized,
            },
        );
        Ok(new_handle)
    }

    pub fn encode_image(&self, handle: u32, format: &str) -> Result<Vec<u8>, String> {
        let img = self
            .images
            .get(&handle)
            .ok_or_else(|| format!("unknown image handle {handle}"))?;
        match format.trim().to_ascii_lowercase().as_str() {
            "" | "png" => encode_png_rgb(&img.rgb, img.width, img.height),
            "webp" => encode_webp_rgb(&img.rgb, img.width, img.height),
            "ppm" => encode_ppm_rgb(&img.rgb, img.width, img.height),
            other => {
                return Err(format!(
                    "encode_image: unsupported format {other:?} (expected png, webp, or ppm)"
                ));
            }
        }
        .map_err(|e| format!("encode_image: {e}"))
    }

    pub fn drop_image(&mut self, handle: u32) {
        if let Some(img) = self.images.remove(&handle) {
            self.total_bytes = self.total_bytes.saturating_sub(img.rgb.len());
        }
    }

    pub fn decode_audio(&mut self, bytes: &[u8]) -> Result<u32, String> {
        if bytes.is_empty() {
            return Err("decode_audio: empty audio payload".into());
        }
        if bytes.len() > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "decode_audio: encoded payload {} bytes exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit",
                bytes.len()
            ));
        }
        let count = self.images.len().saturating_add(self.audios.len());
        if count >= MAX_MEDIA_HANDLES {
            return Err(format!(
                "media_handle_limit_exceeded: at most {MAX_MEDIA_HANDLES} live media handles permitted"
            ));
        }
        let (sample_rate, estimated_bytes) = precheck_wav_header(bytes)?;
        if estimated_bytes > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "media_buffer_limit_exceeded: decoded audio {estimated_bytes} bytes exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit"
            ));
        }
        if self.total_bytes.saturating_add(estimated_bytes) > MAX_TOTAL_MEDIA_BYTES {
            return Err(format!(
                "media_memory_limit_exceeded: decoded audio would exceed {MAX_TOTAL_MEDIA_BYTES} byte aggregate media limit"
            ));
        }
        let (left, right) = try_decode_wav_stereo_f32(bytes)
            .ok_or_else(|| "decode_audio: unsupported audio format (expected uncompressed RIFF/WAVE PCM16 or float32)".to_owned())?;
        let byte_len = (left.len().saturating_add(right.len())).saturating_mul(4);
        self.reserve_bytes(byte_len)?;
        let handle = match self.alloc_handle() {
            Ok(h) => h,
            Err(e) => {
                self.total_bytes = self.total_bytes.saturating_sub(byte_len);
                return Err(e);
            }
        };
        self.audios.insert(
            handle,
            DecodedAudio {
                sample_rate,
                left,
                right,
            },
        );
        Ok(handle)
    }

    pub fn audio_meta(&self, handle: u32) -> Result<MediaAudioInfo, String> {
        let audio = self
            .audios
            .get(&handle)
            .ok_or_else(|| format!("unknown audio handle {handle}"))?;
        Ok(MediaAudioInfo {
            sample_rate: audio.sample_rate,
            channels: 2,
            frames: audio.left.len() as u64,
        })
    }

    pub fn encode_audio(&self, handle: u32, format: &str) -> Result<Vec<u8>, String> {
        let audio = self
            .audios
            .get(&handle)
            .ok_or_else(|| format!("unknown audio handle {handle}"))?;
        match format.trim().to_ascii_lowercase().as_str() {
            "" | "wav" => encode_wav_stereo_pcm16(audio.sample_rate, &audio.left, &audio.right),
            other => Err(format!(
                "encode_audio: unsupported format {other:?} (expected wav)"
            )),
        }
    }

    pub fn drop_audio(&mut self, handle: u32) {
        if let Some(audio) = self.audios.remove(&handle) {
            let byte_len = (audio.left.len().saturating_add(audio.right.len())).saturating_mul(4);
            self.total_bytes = self.total_bytes.saturating_sub(byte_len);
        }
    }
}

fn precheck_png_header(bytes: &[u8]) -> Result<(u32, u32), String> {
    if bytes.len() < 24 || &bytes[12..16] != b"IHDR" {
        return Err("decode_image: malformed PNG IHDR header".into());
    }
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    Ok((width, height))
}

fn precheck_ppm_header(bytes: &[u8]) -> Result<(u32, u32), String> {
    if !bytes.starts_with(b"P6") {
        return Err("decode_image: expected PPM P6 header".into());
    }
    let mut pos = 2usize;
    let mut nums = [0u32; 3];
    for slot in &mut nums {
        while pos < bytes.len() {
            let b = bytes[pos];
            if b.is_ascii_whitespace() {
                pos += 1;
            } else if b == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
            } else {
                break;
            }
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() && pos - start < 16 {
            pos += 1;
        }
        if start == pos {
            return Err("decode_image: malformed PPM P6 dimensions".into());
        }
        let token = std::str::from_utf8(&bytes[start..pos])
            .map_err(|_| "decode_image: invalid PPM header UTF-8".to_owned())?;
        *slot = token
            .parse::<u32>()
            .map_err(|_| "decode_image: PPM dimension overflow".to_owned())?;
    }
    if nums[2] != 255 {
        return Err(format!(
            "decode_image: unsupported PPM maxval {} (expected 255)",
            nums[2]
        ));
    }
    Ok((nums[0], nums[1]))
}

fn precheck_wav_header(bytes: &[u8]) -> Result<(u32, usize), String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("decode_audio: expected RIFF/WAVE header".into());
    }
    let mut pos = 12usize;
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_size: Option<usize> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let body_start = pos + 8;
        let body_end = body_start
            .checked_add(size)
            .ok_or_else(|| "decode_audio: WAV chunk size overflow".to_owned())?;
        if id == b"fmt " && size >= 16 && body_end <= bytes.len() {
            audio_fmt = u16::from_le_bytes([bytes[body_start], bytes[body_start + 1]]);
            channels = u16::from_le_bytes([bytes[body_start + 2], bytes[body_start + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[body_start + 4],
                bytes[body_start + 5],
                bytes[body_start + 6],
                bytes[body_start + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[body_start + 14], bytes[body_start + 15]]);
        } else if id == b"data" {
            data_size = Some(size);
        }
        if body_end > bytes.len() {
            if data_size.is_some() {
                break;
            }
            return Err("decode_audio: truncated WAV chunk".into());
        }
        pos = body_end
            .checked_add(size & 1)
            .ok_or_else(|| "decode_audio: WAV offset overflow".to_owned())?;
    }
    let data_bytes = data_size.ok_or_else(|| "decode_audio: missing WAV data chunk".to_owned())?;
    if !matches!(channels, 1 | 2) || !matches!((audio_fmt, bits_per_sample), (1, 16) | (3, 32)) {
        return Err(
            "decode_audio: unsupported WAV format (expected mono/stereo PCM16 or float32)".into(),
        );
    }
    let bytes_per_frame = usize::from(channels) * usize::from(bits_per_sample / 8);
    let frames = data_bytes / bytes_per_frame.max(1);
    let decoded_bytes = frames
        .checked_mul(8)
        .ok_or_else(|| "decode_audio: decoded audio buffer overflow".to_owned())?;
    Ok((
        if sample_rate > 0 { sample_rate } else { 44_100 },
        decoded_bytes,
    ))
}

fn encode_wav_stereo_pcm16(
    sample_rate: u32,
    left: &[f32],
    right: &[f32],
) -> Result<Vec<u8>, String> {
    let frames = left.len().min(right.len());
    let data_bytes = frames
        .checked_mul(4)
        .ok_or_else(|| "encode_audio: WAV length overflow".to_owned())?;
    let data_u32 = u32::try_from(data_bytes)
        .map_err(|_| "encode_audio: WAV payload exceeds 4 GiB RIFF limit".to_owned())?;
    let riff_size = data_u32
        .checked_add(36)
        .ok_or_else(|| "encode_audio: RIFF chunk size overflow".to_owned())?;
    let sr = sample_rate.max(1);
    let byte_rate = sr.saturating_mul(4);

    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&2u16.to_le_bytes()); // stereo
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_u32.to_le_bytes());
    for i in 0..frames {
        let l = (left[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (right[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&l.to_le_bytes());
        out.extend_from_slice(&r.to_le_bytes());
    }
    Ok(out)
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

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
fn normalize_log_level(level: &str) -> &'static str {
    match level.trim().to_ascii_lowercase().as_str() {
        "debug" | "trace" => "debug",
        "warn" | "warning" => "warning",
        "error" | "critical" | "fatal" => "error",
        _ => "info",
    }
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
fn truncate_utf8_slice(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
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
        return Err(format!(
            "output name {name:?} contains disallowed characters"
        ));
    }
    Ok(())
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
fn validate_mime(mime: &str) -> Result<&'static str, String> {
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

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
fn write_spool_output_checked(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create spool dir {}: {e}", parent.display()))?;
        if let Ok(meta) = fs::symlink_metadata(parent)
            && meta.file_type().is_symlink()
        {
            return Err(format!(
                "refusing to write through symlink spool {}",
                parent.display()
            ));
        }
    }
    crate::server::write_spool_file_checked_pub(path, bytes)
        .map_err(|e| format!("failed to write output {}: {e}", path.display()))
}

#[cfg(feature = "wasm")]
mod runtime {
    use super::*;
    use wasmtime::component::{Component, InstancePre, Linker};
    use wasmtime::{
        Config, Engine, OptLevel, ResourceLimiter, Store, StoreLimits, StoreLimitsBuilder, Trap,
        UpdateDeadline,
    };

    #[allow(unreachable_pub)]
    mod plugin_bindings {
        wasmtime::component::bindgen!({
            path: "wit",
            world: "plugin",
        });
    }

    #[allow(unreachable_pub)]
    mod workflow_bindings {
        wasmtime::component::bindgen!({
            path: "wit",
            world: "cozy:workflow/runtime@0.1.0",
        });
    }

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

    /// Per-invocation count and byte budget enforced on guest-emitted events across
    /// both the plugin (`cozy:package/host`) and workflow (`cozy:workflow/host`) worlds.
    struct EventBudget {
        max_preview_count: usize,
        max_total_preview_bytes: u64,
        preview_count: usize,
        total_preview_bytes: u64,
        max_progress_events: usize,
        max_total_progress_bytes: u64,
        progress_events: usize,
        total_progress_bytes: u64,
        progress_warned: bool,
        max_log_events: usize,
        max_total_log_bytes: u64,
        log_events: usize,
        total_log_bytes: u64,
        log_warned: bool,
    }

    impl EventBudget {
        fn from_config(cfg: &WasmSandboxConfig) -> Self {
            Self {
                max_preview_count: cfg.max_preview_count,
                max_total_preview_bytes: cfg.max_total_preview_bytes,
                preview_count: 0,
                total_preview_bytes: 0,
                max_progress_events: cfg.max_progress_events,
                max_total_progress_bytes: cfg.max_total_progress_bytes,
                progress_events: 0,
                total_progress_bytes: 0,
                progress_warned: false,
                max_log_events: cfg.max_log_events,
                max_total_log_bytes: cfg.max_total_log_bytes,
                log_events: 0,
                total_log_bytes: 0,
                log_warned: false,
            }
        }

        fn disabled() -> Self {
            Self {
                max_preview_count: 0,
                max_total_preview_bytes: 0,
                preview_count: 0,
                total_preview_bytes: 0,
                max_progress_events: 0,
                max_total_progress_bytes: 0,
                progress_events: 0,
                total_progress_bytes: 0,
                progress_warned: true,
                max_log_events: 0,
                max_total_log_bytes: 0,
                log_events: 0,
                total_log_bytes: 0,
                log_warned: true,
            }
        }

        fn consume_preview(&mut self, bytes: usize) -> Result<(), String> {
            if self.preview_count >= self.max_preview_count {
                return Err(format!(
                    "preview_count_limit_exceeded: invocation exceeded max {} preview frames",
                    self.max_preview_count
                ));
            }
            let next_bytes = self.total_preview_bytes.saturating_add(bytes as u64);
            if next_bytes > self.max_total_preview_bytes {
                return Err(format!(
                    "preview_budget_exceeded: total preview bytes ({next_bytes}) exceeds {} byte limit",
                    self.max_total_preview_bytes
                ));
            }
            self.preview_count += 1;
            self.total_preview_bytes = next_bytes;
            Ok(())
        }

        fn consume_progress(&mut self, bytes: usize, scope_id: &str) -> bool {
            if self.progress_events >= self.max_progress_events {
                if !self.progress_warned {
                    self.progress_warned = true;
                    tracing::warn!(
                        scope_id,
                        max_progress_events = self.max_progress_events,
                        "wasm guest exceeded per-invocation progress event count cap; dropping further progress events"
                    );
                }
                return false;
            }
            let next_bytes = self.total_progress_bytes.saturating_add(bytes as u64);
            if next_bytes > self.max_total_progress_bytes {
                if !self.progress_warned {
                    self.progress_warned = true;
                    tracing::warn!(
                        scope_id,
                        max_total_progress_bytes = self.max_total_progress_bytes,
                        "wasm guest exceeded per-invocation progress byte budget; dropping further progress events"
                    );
                }
                return false;
            }
            self.progress_events += 1;
            self.total_progress_bytes = next_bytes;
            true
        }

        fn consume_log(&mut self, bytes: usize, scope_id: &str) -> bool {
            if self.log_events >= self.max_log_events {
                if !self.log_warned {
                    self.log_warned = true;
                    tracing::warn!(
                        scope_id,
                        max_log_events = self.max_log_events,
                        "wasm guest exceeded per-invocation log event count cap; dropping further log events"
                    );
                }
                return false;
            }
            let next_bytes = self.total_log_bytes.saturating_add(bytes as u64);
            if next_bytes > self.max_total_log_bytes {
                if !self.log_warned {
                    self.log_warned = true;
                    tracing::warn!(
                        scope_id,
                        max_total_log_bytes = self.max_total_log_bytes,
                        "wasm guest exceeded per-invocation log byte budget; dropping further log events"
                    );
                }
                return false;
            }
            self.log_events += 1;
            self.total_log_bytes = next_bytes;
            true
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
        previews_enabled: bool,
        event_budget: EventBudget,
        allowed_inputs: StagedInputs,
        outputs: Vec<Output>,
        sink: Box<dyn EventSink>,
        builtins: Box<dyn BuiltinCaller>,
        media: MediaHandleTable,
    }

    impl plugin_bindings::cozy::package::host::Host for HostState {
        fn report_progress(
            &mut self,
            stage: String,
            fraction: Option<f32>,
            detail: Option<String>,
        ) {
            let stage_slice = truncate_utf8_slice(&stage, MAX_PROGRESS_STR_BYTES);
            let detail_slice = detail
                .as_deref()
                .map(|d| truncate_utf8_slice(d, MAX_PROGRESS_STR_BYTES));
            let event_bytes = stage_slice
                .len()
                .saturating_add(detail_slice.map_or(0, str::len));
            if !self
                .event_budget
                .consume_progress(event_bytes, &self.request_id)
            {
                return;
            }
            let fraction = fraction
                .filter(|f| f.is_finite())
                .map(|f| f.clamp(0.0, 1.0));
            self.sink.on_event(WasmHostEvent::Progress {
                stage: stage_slice.to_owned(),
                fraction,
                detail: detail_slice.map(|d| d.to_owned()),
            });
        }

        fn log(&mut self, level: String, msg: String) {
            let msg_slice = truncate_utf8_slice(&msg, MAX_LOG_BYTES);
            if !self
                .event_budget
                .consume_log(msg_slice.len(), &self.request_id)
            {
                return;
            }
            let level = normalize_log_level(&level);
            self.sink.on_event(WasmHostEvent::Log {
                level,
                msg: msg_slice.to_owned(),
            });
        }

        fn call(&mut self, function: String, request_json: String) -> Result<String, String> {
            if function.trim().is_empty() {
                return Err("call function must not be empty".into());
            }
            if self.builtin_calls >= self.max_builtin_calls {
                return Err(format!(
                    "builtin_call_limit_exceeded: invocation exceeded max {} call sub-calls",
                    self.max_builtin_calls
                ));
            }
            self.builtin_calls += 1;
            self.builtins.call_builtin(function.trim(), &request_json)
        }

        fn report_preview(&mut self, mime: String, bytes: Vec<u8>) -> Result<(), String> {
            if !self.previews_enabled {
                return Ok(());
            }
            let _ = validate_mime(&mime)?;
            if bytes.is_empty() {
                return Err("report-preview bytes must not be empty".into());
            }
            if bytes.len() > MAX_PREVIEW_BYTES {
                return Err(format!(
                    "report-preview payload {} bytes exceeds {} byte limit",
                    bytes.len(),
                    MAX_PREVIEW_BYTES
                ));
            }
            self.event_budget.consume_preview(bytes.len())?;
            self.sink.on_event(WasmHostEvent::Preview {
                mime: mime.trim().to_owned(),
                bytes,
            });
            Ok(())
        }

        fn read_input(&mut self, handle: String) -> Result<Vec<u8>, String> {
            if handle.is_empty() || handle.contains("..") || handle.contains('\0') {
                return Err(format!("invalid input handle: {handle:?}"));
            }
            let Some(path) = self.allowed_inputs.get(&handle) else {
                return Err(format!(
                    "input_not_found: handle {handle:?} is not allowlisted"
                ));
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

    impl plugin_bindings::cozy::media::ops::Host for HostState {
        fn decode_image(&mut self, bytes: Vec<u8>) -> Result<u32, String> {
            self.media.decode_image(&bytes)
        }

        fn image_meta(
            &mut self,
            handle: u32,
        ) -> Result<plugin_bindings::cozy::media::ops::ImageInfo, String> {
            let info = self.media.image_meta(handle)?;
            Ok(plugin_bindings::cozy::media::ops::ImageInfo {
                width: info.width,
                height: info.height,
                channels: info.channels,
            })
        }

        fn resize_image(
            &mut self,
            handle: u32,
            width: u32,
            height: u32,
            filter: String,
        ) -> Result<u32, String> {
            self.media.resize_image(handle, width, height, &filter)
        }

        fn encode_image(&mut self, handle: u32, format: String) -> Result<Vec<u8>, String> {
            self.media.encode_image(handle, &format)
        }

        fn drop_image(&mut self, handle: u32) {
            self.media.drop_image(handle);
        }

        fn decode_audio(&mut self, bytes: Vec<u8>) -> Result<u32, String> {
            self.media.decode_audio(&bytes)
        }

        fn audio_meta(
            &mut self,
            handle: u32,
        ) -> Result<plugin_bindings::cozy::media::ops::AudioInfo, String> {
            let info = self.media.audio_meta(handle)?;
            Ok(plugin_bindings::cozy::media::ops::AudioInfo {
                sample_rate: info.sample_rate,
                channels: info.channels,
                frames: info.frames,
            })
        }

        fn encode_audio(&mut self, handle: u32, format: String) -> Result<Vec<u8>, String> {
            self.media.encode_audio(handle, &format)
        }

        fn drop_audio(&mut self, handle: u32) {
            self.media.drop_audio(handle);
        }
    }

    struct WorkflowHostState {
        limits: TrackingLimits,
        workflow_id: String,
        params: BTreeMap<String, String>,
        inputs: BTreeMap<String, String>,
        max_tool_calls: u32,
        tool_calls: u32,
        max_outputs: usize,
        emitted_outputs: usize,
        event_budget: EventBudget,
        cancel_flag: Arc<AtomicBool>,
        timed_out: Arc<AtomicBool>,
        host: Box<dyn WorkflowHost>,
        media: MediaHandleTable,
    }

    impl workflow_bindings::cozy::workflow::host::Host for WorkflowHostState {
        fn call_tool(
            &mut self,
            target: String,
            json_input: String,
            stays: bool,
        ) -> Result<String, String> {
            if self.cancel_flag.load(Ordering::Acquire) {
                return Err("cancelled: workflow cancellation requested".into());
            }
            if self.timed_out.load(Ordering::Acquire) {
                return Err("workflow_timeout: workflow deadline exceeded".into());
            }
            if target.trim().is_empty() {
                return Err("call-tool target must not be empty".into());
            }
            if self.tool_calls >= self.max_tool_calls {
                return Err(format!(
                    "tool_call_limit_exceeded: workflow exceeded max {} call-tool calls",
                    self.max_tool_calls
                ));
            }
            self.tool_calls += 1;
            self.host.call_tool(target.trim(), &json_input, stays)
        }

        fn rewrite(&mut self, prompt: String, model: String) -> Result<String, String> {
            if self.cancel_flag.load(Ordering::Acquire) {
                return Err("cancelled: workflow cancellation requested".into());
            }
            if self.timed_out.load(Ordering::Acquire) {
                return Err("workflow_timeout: workflow deadline exceeded".into());
            }
            self.host.rewrite(&prompt, model.trim())
        }

        fn guide(&mut self, model: String) -> Result<String, String> {
            self.host.guide(model.trim())
        }

        fn discover(&mut self, query_json: String) -> Result<String, String> {
            self.host.discover(&query_json)
        }

        fn emit_output(&mut self, name: String, artifact_ref: String) -> Result<(), String> {
            validate_output_name(&name)?;
            if artifact_ref.trim().is_empty() || artifact_ref.len() > 1024 {
                return Err("artifact-ref must be 1..=1024 bytes".into());
            }
            if self.emitted_outputs >= self.max_outputs {
                return Err(format!(
                    "output_count_limit_exceeded: workflow exceeded max {} emitted outputs",
                    self.max_outputs
                ));
            }
            self.emitted_outputs += 1;
            self.host.emit_output(&name, artifact_ref.trim())
        }

        fn log(&mut self, level: String, msg: String) {
            let msg_slice = truncate_utf8_slice(&msg, MAX_LOG_BYTES);
            if !self
                .event_budget
                .consume_log(msg_slice.len(), &self.workflow_id)
            {
                return;
            }
            let level = normalize_log_level(&level);
            self.host.log(level, msg_slice.to_owned());
        }

        fn get_param(&mut self, name: String) -> Option<String> {
            self.params.get(&name).cloned()
        }

        fn get_input(&mut self, name: String) -> Option<String> {
            self.inputs.get(&name).cloned()
        }
    }

    impl workflow_bindings::cozy::media::ops::Host for WorkflowHostState {
        fn decode_image(&mut self, bytes: Vec<u8>) -> Result<u32, String> {
            self.media.decode_image(&bytes)
        }

        fn image_meta(
            &mut self,
            handle: u32,
        ) -> Result<workflow_bindings::cozy::media::ops::ImageInfo, String> {
            let info = self.media.image_meta(handle)?;
            Ok(workflow_bindings::cozy::media::ops::ImageInfo {
                width: info.width,
                height: info.height,
                channels: info.channels,
            })
        }

        fn resize_image(
            &mut self,
            handle: u32,
            width: u32,
            height: u32,
            filter: String,
        ) -> Result<u32, String> {
            self.media.resize_image(handle, width, height, &filter)
        }

        fn encode_image(&mut self, handle: u32, format: String) -> Result<Vec<u8>, String> {
            self.media.encode_image(handle, &format)
        }

        fn drop_image(&mut self, handle: u32) {
            self.media.drop_image(handle);
        }

        fn decode_audio(&mut self, bytes: Vec<u8>) -> Result<u32, String> {
            self.media.decode_audio(&bytes)
        }

        fn audio_meta(
            &mut self,
            handle: u32,
        ) -> Result<workflow_bindings::cozy::media::ops::AudioInfo, String> {
            let info = self.media.audio_meta(handle)?;
            Ok(workflow_bindings::cozy::media::ops::AudioInfo {
                sample_rate: info.sample_rate,
                channels: info.channels,
                frames: info.frames,
            })
        }

        fn encode_audio(&mut self, handle: u32, format: String) -> Result<Vec<u8>, String> {
            self.media.encode_audio(handle, &format)
        }

        fn drop_audio(&mut self, handle: u32) {
            self.media.drop_audio(handle);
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
            timed_out: Arc<AtomicBool>,
            deadline: Option<Instant>,
            poll_interval: Duration,
        ) -> Result<Self, WasmError> {
            let done = Arc::new(AtomicBool::new(false));
            let done_bg = Arc::clone(&done);
            let handle = std::thread::Builder::new()
                .name("cozy-wasm-epoch".into())
                .spawn(move || {
                    while !done_bg.load(Ordering::Relaxed) {
                        let expired = deadline.is_some_and(|dl| Instant::now() >= dl);
                        if expired {
                            timed_out.store(true, Ordering::Release);
                        }
                        if cancel_flag.load(Ordering::Acquire) || expired {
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

    fn build_sandbox_engine() -> Result<Engine, WasmError> {
        let mut engine_cfg = Config::new();
        engine_cfg.wasm_component_model(true);
        engine_cfg.consume_fuel(true);
        engine_cfg.epoch_interruption(true);
        engine_cfg.cranelift_opt_level(OptLevel::Speed);
        Engine::new(&engine_cfg).map_err(|e| WasmError::Compile(format!("engine init: {e}")))
    }

    /// Inspect a `.wasm` component binary's WIT imports and exports without instantiating it.
    pub fn inspect_component_world(bytes: &[u8]) -> Result<ComponentWorldInfo, WasmError> {
        let _ = validate_wasm_bytes(bytes, None)?;
        let engine = build_sandbox_engine()?;
        let component =
            Component::new(&engine, bytes).map_err(|e| WasmError::Compile(format!("{e}")))?;
        let ty = component.component_type();
        let imports: Vec<String> = ty.imports(&engine).map(|(name, _)| name.to_owned()).collect();
        let exports: Vec<String> = ty.exports(&engine).map(|(name, _)| name.to_owned()).collect();
        let imports_cozy_host = imports.iter().any(|i| i == WIT_CONTRACT_VERSION);
        let imports_cozy_media = imports.iter().any(|i| i == WIT_MEDIA_CONTRACT_VERSION);
        let exports_invoke = exports.iter().any(|e| e == "invoke");
        let exports_describe = exports.iter().any(|e| e == "describe");
        let disallowed_imports = imports
            .iter()
            .filter(|name| {
                name.as_str() != WIT_CONTRACT_VERSION && name.as_str() != WIT_MEDIA_CONTRACT_VERSION
            })
            .cloned()
            .collect();
        Ok(ComponentWorldInfo {
            imports,
            exports,
            imports_cozy_host,
            imports_cozy_media,
            exports_invoke,
            exports_describe,
            disallowed_imports,
        })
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
            let engine = build_sandbox_engine()?;

            // Safe Component Model compilation — zero `unsafe`, validates component binary.
            let component =
                Component::new(&engine, bytes).map_err(|e| WasmError::Compile(format!("{e:#}")))?;

            // Strictly link ONLY `cozy:package/host@0.1.0` + `cozy:media/ops@0.1.0` — zero WASI imports.
            let mut linker: Linker<HostState> = Linker::new(&engine);
            plugin_bindings::Plugin::add_to_linker::<_, wasmtime::component::HasSelf<_>>(
                &mut linker,
                |state| state,
            )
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
                previews_enabled: false,
                event_budget: EventBudget::disabled(),
                allowed_inputs: StagedInputs::empty(),
                outputs: Vec::new(),
                sink: Box::new(NullEventSink),
                builtins: Box::new(UnavailableBuiltinCaller),
                media: MediaHandleTable::new(),
            };
            let mut store = Store::new(&self.engine, state);
            store.limiter(|s| &mut s.limits);
            store
                .set_fuel(self.config.max_fuel.min(100_000_000))
                .map_err(|e| WasmError::Instantiate(format!("set_fuel: {e}")))?;
            store.set_epoch_deadline(1);
            // Isolate `describe()` from sibling stores' epoch increments on this shared Engine.
            store.epoch_deadline_callback(|_| Ok(UpdateDeadline::Continue(1)));

            let instance = self
                .instance_pre
                .instantiate(&mut store)
                .map_err(|e| classify_error(&store.data().limits, e, false, false))?;
            let Ok(func) = instance.get_typed_func::<(), (String,)>(&mut store, "describe") else {
                return Ok(None);
            };
            let (doc,) = func
                .call(&mut store, ())
                .map_err(|e| classify_error(&store.data().limits, e, false, false))?;
            Ok(Some(doc))
        }

        /// Execute `invoke(entrypoint, request-json)` inside a fresh, isolated `wasmtime::Store`.
        pub fn invoke(
            &self,
            ctx: WasmInvokeContext,
            sink: Box<dyn EventSink>,
            builtins: Box<dyn BuiltinCaller>,
        ) -> Result<WasmInvokeResult, WasmError> {
            if ctx.cancel_flag.load(Ordering::Acquire) {
                return Err(WasmError::Cancelled);
            }
            if ctx.deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(WasmError::TimedOut);
            }
            let timed_out = Arc::new(AtomicBool::new(false));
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
                previews_enabled: ctx.previews_enabled,
                event_budget: EventBudget::from_config(&self.config),
                allowed_inputs: ctx.allowed_inputs,
                outputs: Vec::new(),
                sink,
                builtins,
                media: MediaHandleTable::new(),
            };
            let mut store = Store::new(&self.engine, state);
            store.limiter(|s| &mut s.limits);
            store
                .set_fuel(self.config.max_fuel)
                .map_err(|e| WasmError::Instantiate(format!("set_fuel: {e}")))?;
            store.set_epoch_deadline(1);
            // Per-store epoch callback: only interrupt THIS store when ITS cancel_flag or deadline
            // fired, so concurrent stores sharing `self.engine` never interrupt each other.
            let cb_cancel = Arc::clone(&ctx.cancel_flag);
            let cb_timed_out = Arc::clone(&timed_out);
            let cb_deadline = ctx.deadline;
            store.epoch_deadline_callback(move |_| {
                if cb_cancel.load(Ordering::Acquire) {
                    return Ok(UpdateDeadline::Interrupt);
                }
                if cb_timed_out.load(Ordering::Acquire)
                    || cb_deadline.is_some_and(|dl| Instant::now() >= dl)
                {
                    cb_timed_out.store(true, Ordering::Release);
                    return Ok(UpdateDeadline::Interrupt);
                }
                Ok(UpdateDeadline::Continue(1))
            });

            let _watchdog = WatchdogGuard::spawn(
                self.engine.clone(),
                Arc::clone(&ctx.cancel_flag),
                Arc::clone(&timed_out),
                ctx.deadline,
                self.config.epoch_poll_interval,
            )?;

            let instance = self.instance_pre.instantiate(&mut store).map_err(|e| {
                classify_error(
                    &store.data().limits,
                    e,
                    ctx.cancel_flag.load(Ordering::Acquire),
                    timed_out.load(Ordering::Acquire),
                )
            })?;
            let plugin = plugin_bindings::Plugin::new(&mut store, &instance)
                .map_err(|e| WasmError::Instantiate(format!("{e}")))?;

            let call_res = plugin.call_invoke(&mut store, &ctx.entrypoint, &ctx.request_json);
            let cancelled = ctx.cancel_flag.load(Ordering::Acquire);
            let expired = timed_out.load(Ordering::Acquire)
                || ctx.deadline.is_some_and(|dl| Instant::now() >= dl);
            drop(_watchdog);

            if cancelled {
                return Err(WasmError::Cancelled);
            }
            if expired {
                return Err(WasmError::TimedOut);
            }
            let guest_result = call_res
                .map_err(|e| classify_error(&store.data().limits, e, cancelled, expired))?;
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

    /// Precompiled, link-validated detached `.wasm` workflow implementing
    /// `cozy:workflow/runtime@0.1.0` with zero WASI capabilities.
    pub struct CompiledWasmWorkflow {
        engine: Engine,
        instance_pre: InstancePre<WorkflowHostState>,
        sha256: String,
        size_bytes: u64,
        config: WasmSandboxConfig,
    }

    impl CompiledWasmWorkflow {
        /// Validate, compile, and link-check `.wasm` bytes against `cozy:workflow/runtime@0.1.0`.
        pub fn from_bytes(
            bytes: &[u8],
            expected_sha256: Option<&str>,
            config: WasmSandboxConfig,
        ) -> Result<Self, WasmError> {
            let sha256 = validate_wasm_bytes(bytes, expected_sha256)?;
            let engine = build_sandbox_engine()?;
            let component =
                Component::new(&engine, bytes).map_err(|e| WasmError::Compile(format!("{e:#}")))?;

            let mut linker: Linker<WorkflowHostState> = Linker::new(&engine);
            workflow_bindings::Runtime::add_to_linker::<_, wasmtime::component::HasSelf<_>>(
                &mut linker,
                |state| state,
            )
            .map_err(|e| WasmError::Instantiate(format!("workflow linker setup: {e}")))?;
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

        pub fn sha256(&self) -> &str {
            &self.sha256
        }

        pub fn size_bytes(&self) -> u64 {
            self.size_bytes
        }

        pub fn config(&self) -> &WasmSandboxConfig {
            &self.config
        }

        /// Execute `run() -> result<string, string>` inside an isolated `wasmtime::Store`.
        pub fn run(
            &self,
            ctx: WasmWorkflowContext,
            host: Box<dyn WorkflowHost>,
        ) -> Result<WasmWorkflowResult, WasmError> {
            if ctx.cancel_flag.load(Ordering::Acquire) {
                return Err(WasmError::Cancelled);
            }
            if ctx.deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(WasmError::TimedOut);
            }
            let timed_out = Arc::new(AtomicBool::new(false));
            let state = WorkflowHostState {
                limits: TrackingLimits::new(
                    self.config.max_memory_bytes,
                    self.config.max_table_elements,
                ),
                workflow_id: ctx.workflow_id,
                params: ctx.params,
                inputs: ctx.inputs,
                max_tool_calls: self.config.max_builtin_calls,
                tool_calls: 0,
                max_outputs: self.config.max_output_count,
                emitted_outputs: 0,
                event_budget: EventBudget::from_config(&self.config),
                cancel_flag: Arc::clone(&ctx.cancel_flag),
                timed_out: Arc::clone(&timed_out),
                host,
                media: MediaHandleTable::new(),
            };
            let mut store = Store::new(&self.engine, state);
            store.limiter(|s| &mut s.limits);
            store
                .set_fuel(self.config.max_fuel)
                .map_err(|e| WasmError::Instantiate(format!("set_fuel: {e}")))?;
            store.set_epoch_deadline(1);
            let cb_cancel = Arc::clone(&ctx.cancel_flag);
            let cb_timed_out = Arc::clone(&timed_out);
            let cb_deadline = ctx.deadline;
            store.epoch_deadline_callback(move |_| {
                if cb_cancel.load(Ordering::Acquire) {
                    return Ok(UpdateDeadline::Interrupt);
                }
                if cb_timed_out.load(Ordering::Acquire)
                    || cb_deadline.is_some_and(|dl| Instant::now() >= dl)
                {
                    cb_timed_out.store(true, Ordering::Release);
                    return Ok(UpdateDeadline::Interrupt);
                }
                Ok(UpdateDeadline::Continue(1))
            });

            let _watchdog = WatchdogGuard::spawn(
                self.engine.clone(),
                Arc::clone(&ctx.cancel_flag),
                Arc::clone(&timed_out),
                ctx.deadline,
                self.config.epoch_poll_interval,
            )?;

            let instance = self.instance_pre.instantiate(&mut store).map_err(|e| {
                classify_error(
                    &store.data().limits,
                    e,
                    ctx.cancel_flag.load(Ordering::Acquire),
                    timed_out.load(Ordering::Acquire),
                )
            })?;
            let runtime = workflow_bindings::Runtime::new(&mut store, &instance)
                .map_err(|e| WasmError::Instantiate(format!("{e}")))?;

            let call_res = runtime.call_run(&mut store);
            let cancelled = ctx.cancel_flag.load(Ordering::Acquire);
            let expired = timed_out.load(Ordering::Acquire)
                || ctx.deadline.is_some_and(|dl| Instant::now() >= dl);
            drop(_watchdog);

            if cancelled {
                return Err(WasmError::Cancelled);
            }
            if expired {
                return Err(WasmError::TimedOut);
            }
            let guest_result = call_res
                .map_err(|e| classify_error(&store.data().limits, e, cancelled, expired))?;
            let response_json = guest_result.map_err(WasmError::GuestError)?;
            if response_json.len() > self.config.max_result_json_bytes {
                return Err(WasmError::OutputLimitExceeded(format!(
                    "workflow run() response size {} bytes exceeds {} byte limit",
                    response_json.len(),
                    self.config.max_result_json_bytes
                )));
            }
            let remaining_fuel = store.get_fuel().unwrap_or(0);
            let fuel_consumed = self.config.max_fuel.saturating_sub(remaining_fuel);

            Ok(WasmWorkflowResult {
                response_json,
                fuel_consumed,
            })
        }
    }

    fn classify_error(
        limits: &TrackingLimits,
        err: wasmtime::Error,
        cancelled: bool,
        timed_out: bool,
    ) -> WasmError {
        if cancelled {
            return WasmError::Cancelled;
        }
        if timed_out {
            return WasmError::TimedOut;
        }
        if let Some(trap) = err.downcast_ref::<Trap>() {
            match trap {
                Trap::Interrupt => return WasmError::Cancelled,
                Trap::OutOfFuel => return WasmError::FuelExhausted,
                _ => {}
            }
        }
        let msg = format!("{err:#}");
        if limits.memory_denied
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

    pub fn inspect_component_world(bytes: &[u8]) -> Result<ComponentWorldInfo, WasmError> {
        let _ = validate_wasm_bytes(bytes, None)?;
        Err(WasmError::Disabled)
    }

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

    pub struct CompiledWasmWorkflow {
        sha256: String,
        size_bytes: u64,
        config: WasmSandboxConfig,
    }

    impl CompiledWasmWorkflow {
        pub fn from_bytes(
            bytes: &[u8],
            expected_sha256: Option<&str>,
            config: WasmSandboxConfig,
        ) -> Result<Self, WasmError> {
            let _ = validate_wasm_bytes(bytes, expected_sha256)?;
            let _ = config;
            Err(WasmError::Disabled)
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

        pub fn run(
            &self,
            _ctx: WasmWorkflowContext,
            _host: Box<dyn WorkflowHost>,
        ) -> Result<WasmWorkflowResult, WasmError> {
            Err(WasmError::Disabled)
        }
    }
}

pub use runtime::{CompiledWasmPlugin, CompiledWasmWorkflow, inspect_component_world};
