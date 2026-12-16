//! Cross-platform `cozy-llama` hidden-state extraction IPC client (`xs-238` Track E).
//!
//! Speaks the exact `crates/llm/src/server.rs` `executor-api` 4-byte big-endian length-prefixed
//! JSON wire protocol (`Hello -> Start -> [Load] -> PrepareRequest("encode_hidden_states") ->
//! Invoke`) over `platform::ipc::LocalStream` (Unix domain sockets on Linux/macOS, Windows Named
//! Pipes on Windows).
//!
//! Also supports deterministic precomputed `.safetensors` hidden-state overrides (matching
//! `crates/llm/src/engine.rs::encode_hidden_states_safetensors`) and refuses silent fallback to
//! fake random embeddings unless explicitly requested in a test/synthetic flag.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command as ProcessCommand, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use executor_api::{
    Answer, Binding, Cancel, Command, Frame, Invoke, Json, Level, Load, MAX_FRAME, Map,
    PrepareRequest, RESULT_DOCUMENT, Release, Request, Start, read_frame, write_frame,
};
use platform::ipc::LocalStream;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::{Error, Result};

/// Default environment variable pointing to a running `cozy-llama` IPC endpoint.
pub const ENV_COZY_LLAMA_SOCKET: &str = "COZY_LLAMA_SOCKET";
/// Compatibility alias environment variable for the `cozy-llama` IPC endpoint.
pub const ENV_COZY_LLM_SOCKET: &str = "COZY_LLM_SOCKET";
/// Optional environment variable specifying the TensorFS checkpoint snapshot passed to `cozy-llama`.
pub const ENV_COZY_LLAMA_MODEL_SNAPSHOT: &str = "COZY_LLAMA_MODEL_SNAPSHOT";
/// Optional environment variable specifying the TensorFS store root passed to `cozy-llama`.
pub const ENV_COZY_LLAMA_MODEL_STORE: &str = "COZY_LLAMA_MODEL_STORE";
/// Optional environment variable specifying the checkpoint component name (e.g. `"text_encoder"`)
/// passed in `Binding.components` to `cozy-llama`.
pub const ENV_COZY_LLAMA_MODEL_COMPONENT: &str = "COZY_LLAMA_MODEL_COMPONENT";
/// Environment variable overriding the native `cozy-llama` / `cozy-llm` companion binary path.
pub const ENV_COZY_NATIVE_LLM_BIN: &str = "COZY_NATIVE_LLM_BIN";
/// Environment variable toggling shared per-GPU multi-client `cozy-llama` daemon reuse
/// (`0`/`false` disables sharing and spawns a private per-session companion child).
pub const ENV_COZY_LLAMA_SHARED: &str = "COZY_LLAMA_SHARED";
/// Optional directory where shared per-GPU `cozy-llama` IPC sockets and lockfiles are stored.
pub const ENV_COZY_LLAMA_SHARED_DIR: &str = "COZY_LLAMA_SHARED_DIR";

/// Default idle shutdown timeout (seconds) for auto-spawned shared per-GPU `cozy-llama` daemons
/// once zero clients remain connected (10 minutes, aligned with Engine's executor lifecycle so
/// pinned host-RAM weight caches are not wiped prematurely between runs).
const DEFAULT_SHARED_DAEMON_IDLE_TIMEOUT_SECS: u64 = 600;

/// Default maximum wait for an auto-spawned companion `cozy-llama` process to open its IPC socket.
const DEFAULT_AUTO_SPAWN_TIMEOUT: Duration = Duration::from_secs(15);
/// Maximum length (bytes) for an auto-spawned Unix domain socket path (`SUN_LEN` is 104 on macOS).
#[cfg(unix)]
const MAX_UNIX_SOCKET_PATH_BYTES: usize = 90;

#[cfg(windows)]
const COMPANION_BIN_NAMES: &[&str] = &["cozy-llama.exe", "cozy-llm.exe"];
#[cfg(not(windows))]
const COMPANION_BIN_NAMES: &[&str] = &["cozy-llama", "cozy-llm"];

/// Canonical MiniMax-H3 Qwen3-VL target layer (`l_out-49`, i.e., `outputs.hidden_states[50]`,
/// pre-final-norm `[1, S, 5120]`).
pub const H3_QWEN3_VL_LAYER_OUT: usize = 49;
/// Canonical MiniMax-H3 Qwen3-VL hidden dimension.
pub const H3_QWEN3_VL_HIDDEN_DIM: usize = 5120;

/// Canonical FLUX.2 `[dev]` Mistral-Small-3.2 target layers (`[9, 19, 29]`, concat dim `15360`).
pub const FLUX2_DEV_LAYERS: [usize; 3] = [9, 19, 29];
/// Canonical FLUX.2 `[klein]` Qwen3 target layers (`[8, 17, 26]`, concat dim `12288` or `7680`).
pub const FLUX2_KLEIN_LAYERS: [usize; 3] = [8, 17, 26];

/// Default maximum hidden-state artifact byte limit (`512 MiB`).
pub const DEFAULT_LLM_MAX_OUTPUT_BYTES: u64 = 512 * 1024 * 1024;

static NEXT_REQ_SEQ: AtomicU64 = AtomicU64::new(1);

/// Poll interval while waiting for byte 0 of a `cozy-llama` reply frame when a cancel flag is
/// armed, ensuring cancellation is observed promptly without ever corrupting frame boundaries.
const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(150);
/// Grace window after sending `Command::Cancel` to let `cozy-llama` finish cooperatively (keeping
/// the IPC stream and loaded weights warm) before forcibly shutting down the stream.
const CANCEL_GRACE: Duration = Duration::from_secs(2);

/// Optional cooperative cancellation flag passed into [`LlmClientConfig`] so long-running
/// `cozy-llama` RPCs (`Load`, `PrepareRequest`, `Invoke`) abort promptly when a run is cancelled.
#[derive(Clone, Default)]
pub struct CancelFlag(pub Option<Arc<AtomicBool>>);

impl CancelFlag {
    pub fn is_cancelled(&self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }
}

impl std::fmt::Debug for CancelFlag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Some(flag) => f
                .debug_tuple("CancelFlag")
                .field(&flag.load(Ordering::Relaxed))
                .finish(),
            None => f.write_str("CancelFlag(None)"),
        }
    }
}

impl PartialEq for CancelFlag {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for CancelFlag {}

/// Bidirectional byte stream supported by [`CozyLlamaClient`] (defaulting to
/// [`platform::ipc::LocalStream`]) with read-timeout polling and forcible shutdown for bounded
/// cancellation.
pub trait LlmIpcStream: Read + Write {
    fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        let _ = timeout;
        Ok(())
    }

    fn shutdown(&self, how: std::net::Shutdown) -> io::Result<()> {
        let _ = how;
        Ok(())
    }
}

impl LlmIpcStream for LocalStream {
    fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        LocalStream::set_read_timeout(self, timeout)
    }

    fn shutdown(&self, how: std::net::Shutdown) -> io::Result<()> {
        LocalStream::shutdown(self, how)
    }
}

/// Optional parent-IPC `Request::ModelNeed` relay passed into [`LlmClientConfig`] so a
/// companion `cozy-llama` process can transparently fetch missing TensorFS chunks/assets through
/// `cozy-runtime` -> `engine` without holding Hub credentials.
#[derive(Clone, Default)]
pub struct ModelNeedRelay(pub Option<Arc<dyn tensorfs::store::ObjectFetcher>>);

impl std::fmt::Debug for ModelNeedRelay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Some(_) => f.write_str("ModelNeedRelay(Some(..))"),
            None => f.write_str("ModelNeedRelay(None)"),
        }
    }
}

impl PartialEq for ModelNeedRelay {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for ModelNeedRelay {}

/// Configuration for resolving `cozy-llama` text/multimodal hidden-state embeddings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmClientConfig {
    /// Cross-platform IPC endpoint (Unix domain socket or Windows Named Pipe) for `cozy-llama`.
    pub endpoint: Option<PathBuf>,
    /// CUDA device specification forwarded to `cozy-llama` in `Start.devices` and `Load.devices`
    /// (e.g. `"cuda:0"`), so live `cozy-llama` offloads layers to GPU instead of running CPU-only.
    pub devices: String,
    /// Construction name hosted on the `cozy-llama` worker (defaults to `"default"`).
    pub construction: String,
    /// Optional model checkpoint binding to send in `Command::Load` after connecting.
    pub model_snapshot: Option<PathBuf>,
    /// Optional TensorFS store path accompanying `model_snapshot`.
    pub model_store: Option<PathBuf>,
    /// Optional component name inside `model_snapshot` (e.g. `"text_encoder"`) sent in
    /// `Binding.components` during `Command::Load`.
    pub model_component: Option<String>,
    /// Optional PEFT LoRA adapter checkpoint (`sha256:...` or path) baked onto `model_snapshot`
    /// inside `cozy-llama` (e.g. Ideogram 4.6 `magic_prompt_lora`).
    pub lora_snapshot: Option<PathBuf>,
    /// Optional TensorFS store path accompanying `lora_snapshot` (defaults to `model_store`).
    pub lora_store: Option<PathBuf>,
    /// Optional component name inside `lora_snapshot` (e.g. `"model"`).
    pub lora_component: Option<String>,
    /// Optional content-addressed weight-tensor SHA-256 fingerprint (`component_weights_fingerprint`)
    /// identifying the LLM's weight tensors strictly excluding tokenizer/chat-template/header
    /// metadata. When two checkpoints share identical weights, `cozy-llama` reuses the resident
    /// GPU model with 0s reload while refreshing lightweight tokenizer/chat-template assets.
    pub weights_fingerprint: Option<String>,
    /// Optional precomputed `.safetensors` hidden-state override (deterministic parity / offline
    /// GPU benchmarks without running `cozy-llama` twice).
    pub precomputed_safetensors: Option<PathBuf>,
    /// Explicit opt-in for synthetic deterministic embeddings in CPU smoke/test runs.
    /// Defaults to `false` so production NEVER silently falls back to fake random embeddings.
    pub allow_synthetic_fallback: bool,
    /// When `endpoint` is `None` and no precomputed hidden-state file is configured, lazily spawn
    /// a companion `cozy-llama` child process owned by [`CozyLlamaClient`] and cleaned up on `Drop`.
    ///
    /// Defaults to `false` in [`LlmClientConfig::default`] (preserving strict unit-test missing-
    /// endpoint refusal) and `true` in [`LlmClientConfig::from_env`] / live `ServerConfig::default`.
    pub auto_spawn: bool,
    /// Optional explicit path to the companion `cozy-llama` binary for `auto_spawn`.
    pub companion_bin: Option<PathBuf>,
    /// Optional working root directory passed as `--root <DIR>` to an auto-spawned `cozy-llama`.
    pub companion_root: Option<PathBuf>,
    /// When `endpoint` is `None` and `auto_spawn` is `true`, share a single persistent
    /// multi-client `cozy-llama` daemon per GPU across sibling `cozy-runtime` processes instead of
    /// spawning a private single-client child per package.
    ///
    /// Defaults to `false` in [`LlmClientConfig::default`] (preserving isolated unit tests) and
    /// `true` in [`LlmClientConfig::from_env`] unless `COZY_LLAMA_SHARED=0`.
    pub shared_daemon: bool,
    /// Optional explicit directory for per-GPU shared `cozy-llama` IPC sockets.
    pub shared_daemon_dir: Option<PathBuf>,
    /// Optional `--max-loaded <N>` residency cap passed when auto-spawning a shared
    /// `cozy-llama --multi-client` daemon (`None` defaults to `1`, or `8` when
    /// `shared_daemon_max_vram_bytes` is set).
    pub shared_daemon_max_loaded: Option<usize>,
    /// Optional `--max-vram-bytes <BYTES>` VRAM-budgeted multi-TE LRU cap passed when
    /// auto-spawning a shared `cozy-llama --multi-client` daemon (`None` disables multi-TE LRU
    /// and preserves single-model `--max-loaded 1` behavior).
    pub shared_daemon_max_vram_bytes: Option<u64>,
    /// Maximum allowed hidden-state spool artifact bytes.
    pub max_output_bytes: u64,
    /// Optional explicit directory under which temporary IPC spool subdirectories are created.
    pub spool_root: Option<PathBuf>,
    /// Optional `Request::ModelNeed` relay forwarding `cozy-llama` fetch-on-miss requests up to
    /// `engine` over `cozy-runtime`'s parent IPC channel.
    pub model_need_relay: ModelNeedRelay,
    /// Optional cooperative cancellation flag interrupting in-flight `cozy-llama` RPCs.
    pub cancel_flag: CancelFlag,
    /// Optional pre-computed stored weight footprint (bytes) of the target LLM component in
    /// `model_snapshot` (populated directly from an already-opened `Checkpoint` header when
    /// available). Used by [`SharedLlmClientCache::with_checked_out_for`] to ensure sufficient
    /// live GPU VRAM before `cozy-llama` plans `n_gpu_layers`; when `None`, falls back to
    /// inspecting `(model_snapshot, model_store, model_component)` metadata.
    pub estimated_weight_bytes: Option<u64>,
}

impl Default for LlmClientConfig {
    fn default() -> Self {
        Self {
            endpoint: None,
            devices: String::new(),
            construction: "default".into(),
            model_snapshot: None,
            model_store: None,
            model_component: None,
            lora_snapshot: None,
            lora_store: None,
            lora_component: None,
            weights_fingerprint: None,
            precomputed_safetensors: None,
            allow_synthetic_fallback: false,
            auto_spawn: false,
            companion_bin: None,
            companion_root: None,
            shared_daemon: false,
            shared_daemon_dir: None,
            shared_daemon_max_loaded: None,
            shared_daemon_max_vram_bytes: None,
            max_output_bytes: DEFAULT_LLM_MAX_OUTPUT_BYTES,
            spool_root: None,
            model_need_relay: ModelNeedRelay::default(),
            cancel_flag: CancelFlag::default(),
            estimated_weight_bytes: None,
        }
    }
}

impl LlmClientConfig {
    /// Construct configuration populated from process environment variables (`COZY_LLAMA_SOCKET` /
    /// `COZY_LLM_SOCKET`, `COZY_LLAMA_MODEL_SNAPSHOT`, `COZY_LLAMA_MODEL_STORE`,
    /// `COZY_LLAMA_MODEL_COMPONENT`, `COZY_LLAMA_SHARED`, and `COZY_LLAMA_SHARED_DIR`), with
    /// `auto_spawn` and `shared_daemon` enabled for live pods.
    ///
    /// Precomputed `.safetensors` hidden-state overrides are never loaded implicitly from the
    /// environment in production; pass `--precomputed-hidden-states` or set
    /// `precomputed_safetensors` explicitly for offline/test parity runs.
    pub fn from_env() -> Self {
        let endpoint = std::env::var_os(ENV_COZY_LLAMA_SOCKET)
            .or_else(|| std::env::var_os(ENV_COZY_LLM_SOCKET))
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let model_snapshot = std::env::var_os(ENV_COZY_LLAMA_MODEL_SNAPSHOT)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let model_store = std::env::var_os(ENV_COZY_LLAMA_MODEL_STORE)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let model_component = std::env::var(ENV_COZY_LLAMA_MODEL_COMPONENT)
            .ok()
            .filter(|v| !v.is_empty());
        let shared_daemon = std::env::var(ENV_COZY_LLAMA_SHARED)
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
            .unwrap_or(true);
        let shared_daemon_dir = std::env::var_os(ENV_COZY_LLAMA_SHARED_DIR)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self {
            endpoint,
            model_snapshot,
            model_store,
            model_component,
            precomputed_safetensors: None,
            auto_spawn: true,
            shared_daemon,
            shared_daemon_dir,
            ..Self::default()
        }
    }

    /// Resolve effective configuration by merging explicit fields with environment defaults.
    pub fn with_env_defaults(&self) -> Self {
        let env_cfg = Self::from_env();
        Self {
            endpoint: self.endpoint.clone().or(env_cfg.endpoint),
            devices: self.devices.clone(),
            construction: self.construction.clone(),
            model_snapshot: self.model_snapshot.clone().or(env_cfg.model_snapshot),
            model_store: self.model_store.clone().or(env_cfg.model_store),
            model_component: self.model_component.clone().or(env_cfg.model_component),
            lora_snapshot: self.lora_snapshot.clone(),
            lora_store: self.lora_store.clone(),
            lora_component: self.lora_component.clone(),
            weights_fingerprint: self.weights_fingerprint.clone(),
            precomputed_safetensors: self
                .precomputed_safetensors
                .clone()
                .or(env_cfg.precomputed_safetensors),
            allow_synthetic_fallback: self.allow_synthetic_fallback,
            auto_spawn: self.auto_spawn,
            companion_bin: self.companion_bin.clone().or(env_cfg.companion_bin),
            companion_root: self.companion_root.clone().or(env_cfg.companion_root),
            shared_daemon: self.shared_daemon,
            shared_daemon_dir: self.shared_daemon_dir.clone().or(env_cfg.shared_daemon_dir),
            shared_daemon_max_loaded: self.shared_daemon_max_loaded,
            shared_daemon_max_vram_bytes: self.shared_daemon_max_vram_bytes,
            max_output_bytes: self.max_output_bytes,
            spool_root: self.spool_root.clone(),
            model_need_relay: self.model_need_relay.clone(),
            cancel_flag: self.cancel_flag.clone(),
            estimated_weight_bytes: self.estimated_weight_bytes,
        }
    }

    /// Returns `true` when this configuration targets a multi-TE VRAM-budgeted LRU `cozy-llama`
    /// daemon (where `cozy-llama` itself manages LRU eviction instead of the client pre-releasing
    /// the prior construction on every model switch).
    ///
    /// Explicit `shared_daemon_max_loaded == Some(1)` always enforces strict single-model
    /// residency (matching `cozy-llama --max-loaded 1`).
    pub const fn is_multi_te_lru(&self) -> bool {
        if matches!(self.shared_daemon_max_loaded, Some(1)) {
            return false;
        }
        matches!(self.shared_daemon_max_vram_bytes, Some(b) if b > 0)
            || matches!(self.shared_daemon_max_loaded, Some(n) if n > 1)
    }
}

/// Compute the stored weight footprint (bytes) of `component` inside an opened TensorFS
/// [`tensorfs::store::Checkpoint`] by summing only that component's tensor storage locations
/// (so bundled checkpoints containing both a DiT and a text encoder only count the LLM component).
///
/// - When `component` is `Some(non_empty)`, resolves ONLY that named component (never falling back
///   to another component such as `"transformer"` or all header objects); if that component has no
///   tensor entries (e.g. bundled GGUF asset), sums `comp.assets.values()`.
/// - Only falls back to summing all `checkpoint.header().objects()` when `component` is `None`/empty.
pub fn estimate_llm_component_stored_bytes(
    checkpoint: &tensorfs::store::Checkpoint,
    component: Option<&str>,
) -> u64 {
    let requested = component.map(str::trim).filter(|c| !c.is_empty());
    let comp = match requested {
        Some(name) => match checkpoint.header().component(name) {
            Some(c) => Some(c),
            None => return 0,
        },
        None => checkpoint
            .components()
            .iter()
            .find(|c| !c.tensors.is_empty())
            .or_else(|| checkpoint.components().first()),
    };
    if let Some(comp) = comp {
        let mut tensor_bytes = 0u64;
        for tensor in &comp.tensors {
            for (_, loc) in tensor.locations() {
                tensor_bytes = tensor_bytes.saturating_add(loc.length);
            }
        }
        if tensor_bytes > 0 {
            return tensor_bytes;
        }
        let asset_bytes = comp
            .assets
            .values()
            .fold(0u64, |acc, o| acc.saturating_add(o.length));
        if asset_bytes > 0 {
            return asset_bytes;
        }
        if requested.is_some() {
            return 0;
        }
    }
    checkpoint
        .header()
        .objects()
        .fold(0u64, |acc, o| acc.saturating_add(o.length))
}

/// Resolve the stored weight footprint (bytes) of the target LLM described by `config`:
/// prefers pre-computed [`LlmClientConfig::estimated_weight_bytes`], falling back to a lightweight
/// header-only inspection of `(model_snapshot, model_store, model_component)` (never mutating a
/// non-store directory on disk).
pub(crate) fn estimate_config_llm_weight_bytes(config: &LlmClientConfig) -> Option<u64> {
    if let Some(bytes) = config.estimated_weight_bytes.filter(|&b| b > 0) {
        return Some(bytes);
    }
    let snap = config.model_snapshot.as_deref()?;
    let raw = snap.to_string_lossy();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let digest = trimmed.strip_prefix("sha256:").unwrap_or(trimmed);
    if digest.len() == 64
        && digest.bytes().all(|b| b.is_ascii_hexdigit())
        && let Some(store_root) = config
            .model_store
            .as_deref()
            .or(config.companion_root.as_deref())
            .filter(|p| p.join("blobs").is_dir())
        && let Ok(store) = tensorfs::store::Store::open(store_root)
        && let Ok(ck) = store.checkpoint_by_digest(&digest.to_ascii_lowercase())
    {
        let bytes = estimate_llm_component_stored_bytes(&ck, config.model_component.as_deref());
        if bytes > 0 {
            return Some(bytes);
        }
    }
    if snap.is_dir() {
        if let Ok(ck) = tensorfs::store::Checkpoint::folder(snap, None) {
            let bytes =
                estimate_llm_component_stored_bytes(&ck, config.model_component.as_deref());
            if bytes > 0 {
                return Some(bytes);
            }
        }
        // Fallback for plain model folders holding `.safetensors` / `.gguf` files directly.
        if let Ok(entries) = fs::read_dir(snap) {
            let mut sum = 0u64;
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file()
                    && path.extension().is_some_and(|ext| {
                        ext.eq_ignore_ascii_case("safetensors") || ext.eq_ignore_ascii_case("gguf")
                    })
                    && let Ok(meta) = entry.metadata()
                {
                    sum = sum.saturating_add(meta.len());
                }
            }
            if sum > 0 {
                return Some(sum);
            }
        }
    } else if snap.is_file() {
        // Thin `.cozytensors` header files are only a few KiB on disk; parse their header via
        // `Checkpoint::folder` before falling back to raw file length for `.gguf`/`.safetensors`.
        if snap
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("cozytensors"))
            && let Ok(ck) = tensorfs::store::Checkpoint::folder(snap, None)
        {
            let bytes =
                estimate_llm_component_stored_bytes(&ck, config.model_component.as_deref());
            if bytes > 0 {
                return Some(bytes);
            }
        }
        if let Ok(meta) = fs::metadata(snap)
            && meta.len() > 0
        {
            return Some(meta.len());
        }
    }
    None
}

/// Continuous pre-load GPU VRAM target (bytes) required so `cozy-llama` plans full GPU offload
/// (`planned_ngl = -1`) instead of spilling layers to CPU when a warm DiT/VAE occupies the GPU:
/// - `1.10 * stored_weight_bytes` covers FP8/INT8 -> Q8_0 (`34/32 = 1.0625x`), optional `mmproj`
///   weights, and allocator alignment rounding.
/// - `1.5 GiB` compute scratch reserve (matching `cozy-llama`'s `DEFAULT_COMPUTE_SCRATCH_RESERVE_BYTES`).
/// - Scaled KV-cache reserve `clamp(stored_weight_bytes / 8, 512 MiB, 4 GiB)`.
/// - Capped at `total_vram_bytes - MIN_DRIVER_OVERHEAD_BYTES` when `total_vram_bytes > 0` so models
///   larger than a tight GPU still trigger full relief and get maximum possible GPU layers.
/// Compute conservative live GPU VRAM required by `cozy-llama` for `stored_weight_bytes`
/// (weights + 10% overhead + compute reserve + KV reserve), optionally clamped to
/// `total_vram_bytes - MIN_DRIVER_OVERHEAD_BYTES` when `total_vram_bytes > 0`.
pub(crate) fn required_llm_vram_bytes(stored_weight_bytes: u64, total_vram_bytes: u64) -> u64 {
    if stored_weight_bytes == 0 {
        return 0;
    }
    let weights_with_overhead = stored_weight_bytes.saturating_add(stored_weight_bytes / 10);
    let compute_reserve = 1536 * 1024 * 1024;
    let kv_reserve = (stored_weight_bytes / 8).clamp(512 * 1024 * 1024, 4 * 1024 * 1024 * 1024);
    let raw = weights_with_overhead
        .saturating_add(compute_reserve)
        .saturating_add(kv_reserve);
    if total_vram_bytes > 0 {
        raw.min(total_vram_bytes.saturating_sub(crate::server::MIN_DRIVER_OVERHEAD_BYTES))
    } else {
        raw
    }
}

/// Determine whether executing `config` against `client` will require `cozy-llama` to load weights
/// onto GPU, and whether an existing differently-weighted construction in `cozy-llama` will be
/// released first.
///
/// Mirrors [`CozyLlamaClient::with_reused_client`] so an already-resident model (or a different
/// snapshot sharing identical `weights_fingerprint` and LoRA binding) is never misclassified as
/// needing a reload.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
pub(crate) fn client_needs_gpu_load(
    client: Option<&CozyLlamaClient>,
    config: &LlmClientConfig,
) -> (bool, bool) {
    let Some(client) = client else {
        return (config.model_snapshot.is_some(), false);
    };
    let device_changed = !config.devices.is_empty() && client.devices != config.devices;
    if device_changed {
        return (config.model_snapshot.is_some(), false);
    }
    let norm_comp = config.model_component.as_deref().filter(|c| !c.is_empty());
    let norm_lora_comp = config.lora_component.as_deref().filter(|c| !c.is_empty());
    let binding_changed = config.model_snapshot.is_some()
        && (client.loaded_snapshot != config.model_snapshot
            || client.loaded_store != config.model_store
            || client.loaded_component.as_deref() != norm_comp
            || client.loaded_lora_snapshot != config.lora_snapshot
            || client.loaded_lora_store != config.lora_store
            || client.loaded_lora_component.as_deref() != norm_lora_comp);
    let needs_load = client.construction != config.construction
        || (!client.loaded && config.model_snapshot.is_some())
        || binding_changed;
    if !needs_load {
        return (false, false);
    }
    let same_weights = client.loaded
        && client.loaded_weights_fingerprint.is_some()
        && client.loaded_weights_fingerprint == config.weights_fingerprint
        && client.loaded_lora_snapshot == config.lora_snapshot
        && client.loaded_lora_store == config.lora_store
        && client.loaded_lora_component.as_deref() == norm_lora_comp;
    if same_weights {
        return (false, false);
    }
    let multi_te_lru = config.is_multi_te_lru() && client.is_shared_daemon();
    (
        true,
        !multi_te_lru && client.loaded && !client.construction.is_empty(),
    )
}

/// Decide whether a pre-`Load` cancellation in [`CozyLlamaClient::with_reused_client`] should
/// restore `(old_construction, loaded = true)`.
///
/// Only restores when `old_construction` was intentionally kept warm (`same_weights`, or
/// `multi_te_lru` when the client was ALREADY loaded before the cancelled switch), never flipping
/// an unloaded client back to `loaded = true`.
const fn should_restore_loaded_on_load_cancel(
    same_weights: bool,
    multi_te_lru: bool,
    old_loaded: bool,
    old_construction: &str,
) -> bool {
    (same_weights || (multi_te_lru && old_loaded)) && !old_construction.is_empty()
}

#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
fn parse_cuda_device_ordinal(devices: &str) -> Option<i32> {
    let first = devices.split(',').next()?.trim();
    if first.is_empty() {
        return None;
    }
    let lower = first.to_ascii_lowercase();
    if lower == "cpu" || lower == "metal" || lower.starts_with("metal:") {
        return None;
    }
    if let Some(rest) = lower.strip_prefix("cuda:") {
        return rest.trim().parse::<i32>().ok().filter(|&d| d >= 0);
    }
    if lower == "cuda" {
        return Some(0);
    }
    lower.parse::<i32>().ok().filter(|&d| d >= 0)
}

/// Resolve the target CUDA ordinal for pre-LLM VRAM relief:
/// - When `config_devices` is non-empty, honors it strictly (returning `None` for `"cpu"` /
///   `"metal"` so non-CUDA LLM calls never trigger GPU relief).
/// - Falls back to `reclaim_device` only when `config_devices` is empty.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn resolve_pre_llm_cuda_device(
    config_devices: &str,
    reclaim_device: i32,
) -> Option<i32> {
    if !config_devices.trim().is_empty() {
        return parse_cuda_device_ordinal(config_devices);
    }
    (reclaim_device >= 0).then_some(reclaim_device)
}

/// Compute conservative GPU VRAM bytes guaranteed to be freed by `cozy-llama` when releasing an
/// existing differently-weighted construction prior to loading a replacement:
/// - Uses ONLY actual GPU-live allocator bytes (`vram_live_bytes` / `allocator.live_bytes`) from
///   the RPC snapshot (ignoring `resident_weight_bytes`, which includes CPU-offloaded weights on
///   partial-offload loads, and returning `0` when loaded on another device or already unloaded).
/// - Clamps against live per-PID NVML bytes when available (`Some(nvml)`), so an exited or
///   peer-unloaded shared daemon contributes `0`.
/// - Subtracts a conservative 512 MiB buffer for `ggml-cuda` residual context overhead.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn releasable_llm_vram_credit_bytes(
    will_release_old: bool,
    device: i32,
    rpc_snapshot: Option<&LlmMemorySnapshot>,
    nvml_pid_bytes: Option<u64>,
) -> u64 {
    if !will_release_old {
        return 0;
    }
    let gpu_live = rpc_snapshot.and_then(|snap| {
        if snap.loaded_constructions == 0 || snap.device.is_some_and(|d| d != device) {
            return Some(0);
        }
        match (
            snap.vram_live_bytes,
            snap.allocator.as_ref().map(|a| a.live_bytes),
        ) {
            (Some(v), Some(a)) => Some(v.max(a)),
            (Some(v), None) => Some(v),
            (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    });
    let current_gpu_vram = match (gpu_live, nvml_pid_bytes) {
        (Some(live), Some(nvml)) => live.min(nvml),
        (Some(live), None) => live,
        (None, Some(nvml)) => nvml,
        (None, None) => 0,
    };
    current_gpu_vram.saturating_sub(512 * 1024 * 1024)
}

/// Compute conservative GPU VRAM bytes that a multi-TE VRAM-budgeted `cozy-llama` daemon will
/// evict via its in-process LRU (`evict_lru_for_incoming`) before loading an incoming model of
/// size `needed_llm_bytes` under `max_vram_budget`.
///
/// Returns `0` when the incoming model fits alongside `resident_llm_bytes` within the budget
/// (e.g. `fibo-vlm` 5.2 GB + `fibo` TE 5.2 GB <= 40 GiB) or when no VRAM budget is active.
/// When `resident_llm_bytes + needed_llm_bytes > budget` (e.g. 29 GiB `minimax-h3-image-pe` +
/// 35 GiB `qwen3-vl-32b` TE > 40 GiB on a single 80 GiB H100), returns the guaranteed eviction
/// floor `(resident + needed - budget).min(resident)` so pre-LLM VRAM relief does not needlessly
/// demote a warm DiT on the same GPU.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn multi_te_expected_lru_eviction_credit(
    resident_llm_bytes: u64,
    needed_llm_bytes: u64,
    max_vram_budget: Option<u64>,
) -> u64 {
    let Some(budget) = max_vram_budget.filter(|&b| b > 0) else {
        return 0;
    };
    resident_llm_bytes
        .saturating_add(needed_llm_bytes)
        .saturating_sub(budget)
        .min(resident_llm_bytes)
}

/// Derive the VRAM headroom requested from idle `varena` peers before spawning `cozy-llama` from
/// the actual model footprint (`estimate_config_llm_weight_bytes` via [`required_llm_vram_bytes`])
/// clamped to `total_vram_bytes`, rather than blindly demanding a hardcoded 36 GiB (which evicted
/// every warm DiT on 24–32 GiB GPUs even for a 4 GB `fibo-vlm` or 1.2 GB `anima` encoder).
///
/// When weight size cannot be estimated (e.g. direct spawn without snapshot metadata), falls back
/// conservatively to half of usable GPU VRAM (or 8 GiB when total VRAM is unknown).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn companion_llama_spawn_headroom_bytes(
    config: &LlmClientConfig,
    total_vram_bytes: u64,
) -> u64 {
    if let Some(stored_bytes) = estimate_config_llm_weight_bytes(config)
        && stored_bytes > 0
    {
        return required_llm_vram_bytes(stored_bytes, total_vram_bytes);
    }
    if total_vram_bytes > 0 {
        (total_vram_bytes / 2)
            .min(total_vram_bytes.saturating_sub(crate::server::MIN_DRIVER_OVERHEAD_BYTES))
    } else {
        8 * 1024 * 1024 * 1024
    }
}

fn normalize_llm_component_tag(component: Option<&str>) -> Option<String> {
    component
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .map(|c| {
            c.chars()
                .map(|ch| {
                    if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                        ch.to_ascii_lowercase()
                    } else {
                        '_'
                    }
                })
                .take(32)
                .collect::<String>()
        })
        .filter(|c| !c.is_empty())
}

/// Canonical DiT-family-agnostic `cozy-llama` construction key derived from a component's
/// weight-tensor SHA-256 fingerprint (`tensorfs::store::component_weights_fingerprint`).
///
/// Owner decision (2026-12-10, #4297): Two checkpoints sharing identical GPU weights with
/// different tokenizer/chat-template/processor metadata (e.g. `dreamfast/qwen3-vl-4b-heretic`
/// vs `-fibo` vs `-klein`) derive the exact same `cozy-llama` GPU weight key and share one
/// resident GPU model with 0s reload.
pub fn llm_construction_key_for_weights(
    weights_fingerprint: &str,
    component: Option<&str>,
) -> String {
    let trimmed = weights_fingerprint
        .trim()
        .strip_prefix("sha256:")
        .unwrap_or_else(|| weights_fingerprint.trim());
    let tag: String = if trimmed.len() >= 16 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        trimmed[..16].to_ascii_lowercase()
    } else {
        tensorfs::sha256::hex_digest(trimmed.as_bytes())[..16].to_owned()
    };
    match normalize_llm_component_tag(component) {
        Some(c) => format!("llm-w-{tag}-{c}"),
        None => format!("llm-w-{tag}"),
    }
}

/// Derive the canonical weight-hash-keyed `cozy-llama` construction key from an opened TensorFS
/// [`tensorfs::store::Checkpoint`], falling back to [`llm_construction_key`] if the component
/// cannot be fingerprinted.
pub fn llm_construction_key_for_checkpoint(
    checkpoint: &tensorfs::store::Checkpoint,
    snapshot: &Path,
    component: Option<&str>,
) -> (String, Option<String>) {
    let comp_name = component
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .or_else(|| {
            checkpoint
                .components()
                .iter()
                .find(|c| !c.tensors.is_empty())
                .map(|c| c.name.as_str())
        });
    if let Some(name) = comp_name
        && let Ok(fp) = tensorfs::store::component_weights_fingerprint(checkpoint, name)
    {
        return (llm_construction_key_for_weights(&fp, component), Some(fp));
    }
    (llm_construction_key(snapshot, component), None)
}

/// Canonical DiT-family-agnostic `cozy-llama` construction key derived from `(snapshot_sha,
/// component)` (fallback when no opened `Checkpoint` is available for weight-tensor hashing).
pub fn llm_construction_key(snapshot: &Path, component: Option<&str>) -> String {
    let raw = snapshot.to_string_lossy();
    let trimmed = raw.strip_prefix("sha256:").unwrap_or(&raw);
    let tag: String = if trimmed.len() >= 12 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        trimmed[..12].to_ascii_lowercase()
    } else {
        tensorfs::sha256::hex_digest(raw.as_bytes())[..12].to_owned()
    };
    match normalize_llm_component_tag(component) {
        Some(c) => format!("llm-{tag}-{c}"),
        None => format!("llm-{tag}"),
    }
}

/// Qwen3-VL presentation mode understood by `crates/llm/src/vision.rs::Qwen3VlPromptMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Qwen3VlMode {
    T2va,
    Fl2va,
    Ref2va,
    #[serde(rename = "minimax_h3_image")]
    MinimaxH3Image,
    #[serde(rename = "qwen_image_2")]
    QwenImage2,
}

impl Qwen3VlMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::T2va => "t2va",
            Self::Fl2va => "fl2va",
            Self::Ref2va => "ref2va",
            Self::MinimaxH3Image => "minimax_h3_image",
            Self::QwenImage2 => "qwen_image_2",
        }
    }
}

/// FLUX.2 text-encoder extraction profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flux2EncoderProfile {
    /// FLUX.2 `[dev]` Mistral-Small-3.2: layers `[9, 19, 29]` concatenated to `[1, 512, 15360]`.
    Dev,
    /// FLUX.2 `[klein]` 9B Qwen3-8B: layers `[8, 17, 26]` concatenated to `[1, 512, 12288]`.
    Klein9B,
    /// FLUX.2 `[klein]` 4B Qwen3-4B: layers `[8, 17, 26]` concatenated to `[1, 512, 7680]`.
    Klein4B,
}

impl Flux2EncoderProfile {
    /// Resolve FLUX.2 text-encoder profile from the loaded `Flux2Model::variant_name()`.
    pub fn from_variant_name(variant: &str) -> Self {
        match variant {
            "flux-2-klein-4b" => Self::Klein4B,
            "flux-2-klein-9b" => Self::Klein9B,
            _ => Self::Dev,
        }
    }

    /// Zero-based `LayerOut` indices requested from `cozy-llama`.
    pub const fn target_layers(self) -> &'static [usize] {
        match self {
            Self::Dev => &FLUX2_DEV_LAYERS,
            Self::Klein9B | Self::Klein4B => &FLUX2_KLEIN_LAYERS,
        }
    }

    /// Expected concatenated hidden dimension (`3 * layer_dim`).
    pub const fn hidden_dim(self) -> usize {
        match self {
            Self::Dev => 15_360,
            Self::Klein9B => 12_288,
            Self::Klein4B => 7_680,
        }
    }

    /// Target FLUX.2 sequence length (`512`).
    pub const fn target_seq_len(self) -> usize {
        flux_2::FLUX2_MAX_TEXT_TOKENS as usize
    }
}

/// RGB24 image passed to `cozy-llama` multimodal hidden-state extraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmRgbImage {
    pub width: u32,
    pub height: u32,
    /// Tightly-packed RGB24 bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
    pub id: Option<String>,
}

impl LlmRgbImage {
    pub fn new(width: u32, height: u32, rgb: Vec<u8>) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Error::Config("LlmRgbImage dimensions overflow".into()))?;
        if width == 0 || height == 0 || rgb.len() != expected {
            return Err(Error::Config(format!(
                "LlmRgbImage {width}x{height} expected {expected} RGB bytes, got {}",
                rgb.len()
            )));
        }
        Ok(Self {
            width,
            height,
            rgb,
            id: None,
        })
    }

    fn to_wire_json(&self) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert("width".into(), json!(self.width));
        obj.insert("height".into(), json!(self.height));
        obj.insert("rgb_base64".into(), json!(encode_base64(&self.rgb)));
        if let Some(ref id) = self.id {
            obj.insert("id".into(), json!(id));
        }
        Value::Object(obj)
    }
}

/// Video clip (ordered RGB24 frames) passed to `cozy-llama` multimodal hidden-state extraction.
#[derive(Debug, Clone, PartialEq)]
pub struct LlmVideoClip {
    pub frames: Vec<LlmRgbImage>,
    pub has_audio: bool,
    pub source_fps: Option<f64>,
    pub sample_fps: f64,
    pub temporal_patch: usize,
    pub timestamps_sec: Option<Vec<f64>>,
}

impl LlmVideoClip {
    fn to_wire_json(&self) -> Value {
        let frames: Vec<Value> = self.frames.iter().map(LlmRgbImage::to_wire_json).collect();
        let mut obj = serde_json::Map::new();
        obj.insert("frames".into(), Value::Array(frames));
        obj.insert("has_audio".into(), json!(self.has_audio));
        obj.insert("sample_fps".into(), json!(self.sample_fps));
        obj.insert("temporal_patch".into(), json!(self.temporal_patch));
        if let Some(fps) = self.source_fps {
            obj.insert("source_fps".into(), json!(fps));
        }
        if let Some(ref ts) = self.timestamps_sec {
            obj.insert("timestamps_sec".into(), json!(ts));
        }
        Value::Object(obj)
    }
}

/// Ordered reference entry matching `crates/llm/src/vision.rs::ReferenceInputPayload`.
#[derive(Debug, Clone, PartialEq)]
pub enum LlmRefMedia {
    Audio,
    Image(LlmRgbImage),
    Video(LlmVideoClip),
}

impl LlmRefMedia {
    fn to_wire_json(&self) -> Value {
        match self {
            Self::Audio => json!({ "kind": "audio" }),
            Self::Image(img) => {
                let mut val = img.to_wire_json();
                if let Some(map) = val.as_object_mut() {
                    map.insert("kind".into(), json!("image"));
                }
                val
            }
            Self::Video(vid) => {
                let mut val = vid.to_wire_json();
                if let Some(map) = val.as_object_mut() {
                    map.insert("kind".into(), json!("video"));
                }
                val
            }
        }
    }
}

/// Low-level `encode_hidden_states` request matching `crates/llm/src/server.rs::HiddenStateRequest`.
#[derive(Debug, Clone)]
pub struct LlmHiddenStateQuery {
    pub prompt: String,
    /// Zero-based `LayerOut(idx)` indices (unless `hf_hidden_state_index == true`).
    pub layers: Vec<usize>,
    /// When set, requests Gemma-3/4 all-layer extraction (`gemma4_all_layers = N`, producing
    /// `N + 1` stacked layers including token embedding) for LTX-2.5.
    pub gemma4_all_layers: Option<usize>,
    /// Optional hidden-state packing mode (`"gemma_interleaved"` for LTX-2.5).
    pub packing: Option<String>,
    pub hf_hidden_state_index: bool,
    /// When `true`, also append `HiddenStateTarget::FinalNorm` (`result_norm`) after `layers`
    /// (used by `p-h3-image` Qwen3-VL-4B layers `[12, 18, 24, 30]` + post-final-norm layer `35`).
    pub include_final_norm: bool,
    pub concat_layers: bool,
    pub add_special_tokens: bool,
    pub parse_special: bool,
    pub qwen3vl_mode: Option<Qwen3VlMode>,
    pub references: Vec<LlmRefMedia>,
    pub pad_multiple: Option<usize>,
    pub max_length: Option<usize>,
    pub drop_idx: usize,
    pub return_image_pad_mask: bool,
    /// Optional explicit output dtype (`"bf16"` when `None`, `"f32"` for Fibo 2.0 unit-RMSNorm).
    pub dtype: Option<String>,
    /// Optional early-exit decoder layer count (`max_layer`, e.g. `35` for Fibo 2.0).
    pub max_layer: Option<usize>,
    /// Optional inline RGB images aligned 1:1 with `<__media__>` markers (used by Fibo 2.0).
    pub images: Vec<LlmRgbImage>,
    /// Optional validation of returned hidden dimension.
    pub expected_hidden_dim: Option<usize>,
}

impl LlmHiddenStateQuery {
    /// Build a MiniMax-H3 Qwen3-VL `l_out-49` multimodal hidden-state request.
    ///
    /// - Requests `layers = [49]` (`HiddenStateTarget::LayerOut(49)` = `outputs.hidden_states[50]`,
    ///   pre-final-norm `[1, S, 5120]`).
    /// - Sets `add_special_tokens = false`, `parse_special = true`, `dtype = "bf16"`,
    ///   `format = "safetensors"`, and attaches `qwen3vl_mode` + ordered `references`.
    pub fn minimax_h3_qwen3_vl(
        prompt: impl Into<String>,
        mode: Qwen3VlMode,
        references: Vec<LlmRefMedia>,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        let mut prompt = prompt.into();
        if prompt.is_empty() && references.is_empty() {
            // Qwen3-VL text-only extraction runs with `add_special_tokens = false`; normalize an
            // empty prompt (e.g. `minimax-h3/upscale` default or unprompted `minimax-h3-image`)
            // to a single neutral space so tokenization produces 1 valid text token instead of 0.
            prompt.push(' ');
        }
        Self {
            prompt,
            layers: vec![H3_QWEN3_VL_LAYER_OUT],
            gemma4_all_layers: None,
            packing: None,
            hf_hidden_state_index: false,
            include_final_norm: false,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: true,
            qwen3vl_mode: Some(mode),
            references,
            pad_multiple: None,
            max_length: None,
            drop_idx: 0,
            return_image_pad_mask: false,
            dtype: None,
            max_layer: None,
            images: Vec::new(),
            expected_hidden_dim,
        }
    }

    /// Build an Ideogram 4.6 dev Qwen3-VL-8B-Instruct 13-layer raw interleaved hidden-state
    /// request (`l_out-{0,3,6,9,12,15,18,21,24,27,30,33,35}`, `packing = "gemma_interleaved"`,
    /// `[S, 13 * 4096 = 53248]` BF16).
    ///
    /// Uses `add_generation_prompt = !has_references` (`<|im_start|>assistant\n` for T2I only).
    pub fn ideogram_4_6(
        prompt: &str,
        has_references: bool,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        Self {
            prompt: ideogram_4_6::ideogram46_format_prompt(prompt, has_references),
            layers: ideogram_4_6::IDEOGRAM46_QWEN3_VL_ACTIVATION_LAYERS.to_vec(),
            gemma4_all_layers: None,
            packing: Some("gemma_interleaved".into()),
            hf_hidden_state_index: false,
            include_final_norm: false,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: true,
            qwen3vl_mode: None,
            references: Vec::new(),
            pad_multiple: None,
            max_length: Some(ideogram_4_6::IDEOGRAM46_MAX_TEXT_TOKENS),
            drop_idx: 0,
            return_image_pad_mask: false,
            dtype: None,
            max_layer: None,
            images: Vec::new(),
            expected_hidden_dim,
        }
    }

    /// Build a Hy-Nomas `Qwen2.5-VL-7B` hidden-state extraction request targeting
    /// `hidden_states[-3]` = `l_out-25` (`skip_layer = 2`, 3584-dim, NO final norm),
    /// formatted with `PROMPT_TEMPLATE_ENCODE_VIDEO_JSON`.
    pub fn hy_nomas(
        prompt: &str,
        turn_index: usize,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        Self {
            prompt: hy_nomas::hy_nomas_format_qwen_prompt(prompt, turn_index, true),
            layers: vec![hy_nomas::HY_NOMAS_QWEN25_VL_LAYER_OUT],
            gemma4_all_layers: None,
            packing: None,
            hf_hidden_state_index: false,
            include_final_norm: false,
            concat_layers: false,
            add_special_tokens: false,
            parse_special: true,
            qwen3vl_mode: None,
            references: Vec::new(),
            pad_multiple: None,
            max_length: Some(
                hy_nomas::config::HY_NOMAS_MAX_TEXT_TOKENS
                    + hy_nomas::HY_NOMAS_SYSTEM_PROMPT_DROP_IDX,
            ),
            drop_idx: hy_nomas::HY_NOMAS_SYSTEM_PROMPT_DROP_IDX,
            return_image_pad_mask: false,
            dtype: None,
            max_layer: Some(hy_nomas::HY_NOMAS_QWEN25_VL_MAX_LAYER),
            images: Vec::new(),
            expected_hidden_dim,
        }
    }

    /// Build a MiniMax-H3-Image Qwen3-VL layer-50 (`l_out-49`) hidden-state request.
    ///
    /// Uses `MinimaxH3Image` multimodal framing (`Picture i: ` + vision block, no angle brackets
    /// around the prefix label, matching `Diffusers::MiniMaxH3ImageEditTextEncoderStep`) when
    /// reference pictures are attached, otherwise `T2va`.
    pub fn minimax_h3_image_qwen3_vl(
        prompt: impl Into<String>,
        references: Vec<LlmRefMedia>,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        let mode = if references.is_empty() {
            Qwen3VlMode::T2va
        } else {
            Qwen3VlMode::MinimaxH3Image
        };
        Self::minimax_h3_qwen3_vl(prompt, mode, references, expected_hidden_dim)
    }

    /// Build a Qwen-Image 2.1 Qwen3-VL hidden-state request (final-norm `[S, 4096]` BF16,
    /// always using `Qwen3VlMode::QwenImage2` for both T2I and TI2I edits, with dynamic or
    /// explicit `drop_idx` system-prompt prefix slicing and `image_pad_mask`).
    pub fn qwen_image_2(
        prompt: impl Into<String>,
        references: Vec<LlmRefMedia>,
        drop_idx: usize,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        Self {
            prompt: prompt.into(),
            layers: Vec::new(), // empty -> `HiddenStateTarget::FinalNorm`
            gemma4_all_layers: None,
            packing: None,
            hf_hidden_state_index: false,
            include_final_norm: false,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: true,
            qwen3vl_mode: Some(Qwen3VlMode::QwenImage2),
            references,
            pad_multiple: None,
            max_length: Some(4096),
            drop_idx,
            return_image_pad_mask: true,
            dtype: None,
            max_layer: None,
            images: Vec::new(),
            expected_hidden_dim,
        }
    }

    /// Build an LTX-2.5 Gemma-3 / Gemma-4 49-layer (`embedding + 48 transformer layers`)
    /// raw interleaved hidden-state request (`[S, 49 * 3840 = 188160]` BF16,
    /// `packing = "gemma_interleaved"`).
    pub fn ltx25_gemma(
        prompt: impl Into<String>,
        num_transformer_layers: usize,
        max_length: usize,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        Self {
            prompt: prompt.into(),
            layers: Vec::new(),
            gemma4_all_layers: Some(num_transformer_layers),
            packing: Some("gemma_interleaved".into()),
            hf_hidden_state_index: false,
            include_final_norm: false,
            concat_layers: true,
            add_special_tokens: true,
            parse_special: true,
            qwen3vl_mode: None,
            references: Vec::new(),
            pad_multiple: None,
            max_length: Some(max_length),
            drop_idx: 0,
            return_image_pad_mask: false,
            dtype: None,
            max_layer: None,
            images: Vec::new(),
            expected_hidden_dim,
        }
    }

    /// Diffusers' exact FLUX.2 `[dev]` Mistral-Small-3.2 system message
    /// (`diffusers/pipelines/flux2/system_messages.py::SYSTEM_MESSAGE`).
    pub const FLUX2_DEV_SYSTEM_MESSAGE: &'static str = "You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object attribution and actions without speculation.";

    /// Format a user prompt with Diffusers' Mistral-Small-3.2 chat template for FLUX.2 `[dev]`:
    /// `[SYSTEM_PROMPT]{SYSTEM_MESSAGE}[/SYSTEM_PROMPT][INST]{cleaned_prompt}[/INST]`
    /// (stripping literal `[IMG]` tokens, matching `Flux2Pipeline._get_mistral_3_small_prompt_embeds`,
    /// while leaving already-templated prompts untouched).
    pub fn format_flux2_dev_prompt(prompt: &str) -> String {
        if prompt.contains("[SYSTEM_PROMPT]") && prompt.contains("[INST]") {
            return prompt.to_owned();
        }
        let cleaned = prompt.replace("[IMG]", "");
        format!(
            "[SYSTEM_PROMPT]{}[/SYSTEM_PROMPT][INST]{cleaned}[/INST]",
            Self::FLUX2_DEV_SYSTEM_MESSAGE
        )
    }

    /// Format a user prompt with Diffusers' exact Qwen3 chat template for FLUX.2 `[klein]`
    /// (`Flux2KleinPipeline._get_qwen3_prompt_embeds`, `add_generation_prompt=True`,
    /// `enable_thinking=False`):
    /// `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
    /// (leaving already-templated prompts containing `<|im_start|>` untouched).
    pub fn format_flux2_klein_prompt(prompt: &str) -> String {
        if prompt.contains("<|im_start|>") {
            return prompt.to_owned();
        }
        format!(
            "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    }

    /// Build a FLUX.2 (`[dev]` Mistral-Small-3.2 or `[klein]` Qwen3) hidden-state request.
    pub fn flux2(prompt: impl Into<String>, profile: Flux2EncoderProfile) -> Self {
        let raw_prompt = prompt.into();
        let formatted_prompt = match profile {
            Flux2EncoderProfile::Dev => Self::format_flux2_dev_prompt(&raw_prompt),
            Flux2EncoderProfile::Klein4B | Flux2EncoderProfile::Klein9B => {
                Self::format_flux2_klein_prompt(&raw_prompt)
            }
        };
        Self {
            prompt: formatted_prompt,
            layers: profile.target_layers().to_vec(),
            gemma4_all_layers: None,
            packing: None,
            hf_hidden_state_index: false,
            include_final_norm: false,
            concat_layers: true,
            add_special_tokens: true,
            parse_special: true,
            qwen3vl_mode: None,
            references: Vec::new(),
            pad_multiple: None,
            max_length: Some(profile.target_seq_len()),
            drop_idx: 0,
            return_image_pad_mask: false,
            dtype: None,
            max_layer: None,
            images: Vec::new(),
            expected_hidden_dim: Some(profile.hidden_dim()),
        }
    }

    /// Build a `p-h3-image` Qwen3-VL-4B hidden-state request tapping 0-based decoder layers
    /// `[12, 18, 24, 30]` (`l_out-{12,18,24,30}`, HF hidden states `13, 19, 25, 31`) plus final
    /// post-RMSNorm layer `35` (`include_final_norm = true` -> `result_norm`, HF hidden state `36`)
    /// with `hf_hidden_state_index = false`, `concat_layers = true`, and up to
    /// [`minimax_h3::PH3_IMAGE_MAX_PICTURES`] (8) multimodal reference images.
    ///
    /// Mirrors `packages/p-h3-image/p_h3_image/model.py`: whenever `references` is non-empty,
    /// prepends `"Edit <Picture 1>. "` unless the prompt (ignoring leading whitespace) already
    /// begins with `"Edit <Picture 1>."` or `"subject_definitions:"`.
    pub fn p_h3_image_qwen3_vl(
        prompt: impl Into<String>,
        references: Vec<LlmRefMedia>,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        let mode = if references.is_empty() {
            Qwen3VlMode::T2va
        } else {
            Qwen3VlMode::Ref2va
        };
        let raw_prompt = prompt.into();
        let mut formatted_prompt = if !references.is_empty()
            && !raw_prompt.trim_start().starts_with("Edit <Picture 1>.")
            && !raw_prompt.trim_start().starts_with("subject_definitions:")
        {
            format!("Edit <Picture 1>. {raw_prompt}")
        } else {
            raw_prompt
        };
        if formatted_prompt.is_empty() && references.is_empty() {
            formatted_prompt.push(' ');
        }
        Self {
            prompt: formatted_prompt,
            // 0-based decoder outputs l_out-{12,18,24,30}; the 5th layer (decoder layer 35,
            // HF hidden state 36) is tied to post-final-norm `last_hidden_state` (`result_norm`).
            layers: minimax_h3::PH3_IMAGE_TEXT_LAYERS[..4].to_vec(),
            gemma4_all_layers: None,
            packing: None,
            hf_hidden_state_index: false,
            include_final_norm: true,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: true,
            qwen3vl_mode: Some(mode),
            references,
            pad_multiple: None,
            max_length: None,
            drop_idx: 0,
            return_image_pad_mask: false,
            dtype: None,
            max_layer: None,
            images: Vec::new(),
            expected_hidden_dim,
        }
    }

    /// Build a `flux-3-klein` Qwen3-VL-4B hidden-state request tapping HF hidden-state layers
    /// `FLUX3_TEXT_LAYERS` `[4, 8, 12, 16, 20, 24, 28, 32]` (`hf_hidden_state_index = true`,
    /// `concat_layers = true`, `pad_multiple = Some(80)`, `max_length = Some(4096)`), formatted
    /// with Qwen3-VL-4B-Instruct's `apply_chat_template([{"role": "user", "content": prompt}],
    /// add_generation_prompt=True)`:
    /// `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n` (`parse_special = true`,
    /// `add_special_tokens = false`).
    pub fn flux3_klein_qwen3_vl(
        prompt: impl Into<String>,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        let formatted = format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            prompt.into()
        );
        Self {
            prompt: formatted,
            layers: flux_3_klein::FLUX3_TEXT_LAYERS.to_vec(),
            gemma4_all_layers: None,
            packing: None,
            hf_hidden_state_index: true,
            include_final_norm: false,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: true,
            qwen3vl_mode: None,
            references: Vec::new(),
            pad_multiple: Some(flux_3_klein::FLUX3_PAD_MULTIPLE),
            max_length: Some(flux_3_klein::FLUX3_MAX_TEXT_TOKENS),
            drop_idx: 0,
            return_image_pad_mask: false,
            dtype: None,
            max_layer: None,
            images: Vec::new(),
            expected_hidden_dim,
        }
    }

    /// Build a `krea-2` Qwen3-VL-4B hidden-state request tapping 0-based decoder layer outputs
    /// `KREA2_TEXT_LAYER_OUT_INDICES` `[1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34]`
    /// (`hf_hidden_state_index = false`, `drop_idx = 34`, `max_length = Some(546)`,
    /// `concat_layers = true`) formatted with `KREA2_PROMPT_PREFIX + prompt + KREA2_PROMPT_SUFFIX`.
    pub fn krea2_qwen3_vl(
        prompt: impl Into<String>,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        let formatted = format!(
            "{}{}{}",
            krea_2::KREA2_PROMPT_PREFIX,
            prompt.into(),
            krea_2::KREA2_PROMPT_SUFFIX
        );
        Self {
            prompt: formatted,
            layers: krea_2::KREA2_TEXT_LAYER_OUT_INDICES.to_vec(),
            gemma4_all_layers: None,
            packing: None,
            hf_hidden_state_index: false,
            include_final_norm: false,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: true,
            qwen3vl_mode: None,
            references: Vec::new(),
            pad_multiple: None,
            max_length: Some(krea_2::KREA2_PREFIX_TOKENS + krea_2::KREA2_MAX_TEXT_TOKENS),
            drop_idx: krea_2::KREA2_PREFIX_TOKENS,
            return_image_pad_mask: false,
            dtype: None,
            max_layer: None,
            images: Vec::new(),
            expected_hidden_dim,
        }
    }

    /// Build a multimodal `krea-2` Qwen3-VL-4B hidden-state request with inline reference/control
    /// pictures (`<__media__>` markers, optionally prefixed with `Picture N: ` when `labels == true`
    /// for ai-toolkit control adapters, or bare `<__media__>` when `labels == false` for Identity Edit).
    ///
    /// When `images` is empty, returns the exact same query as [`Self::krea2_qwen3_vl`].
    pub fn krea2_qwen3_vl_with_pictures(
        prompt: impl Into<String>,
        images: Vec<LlmRgbImage>,
        labels: bool,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        if images.is_empty() {
            return Self::krea2_qwen3_vl(prompt, expected_hidden_dim);
        }
        let mut heads = String::new();
        for idx in 1..=images.len() {
            if labels {
                heads.push_str(&format!("Picture {idx}: <__media__>"));
            } else {
                heads.push_str("<__media__>");
            }
        }
        let formatted = format!(
            "{}{}{}{}",
            krea_2::KREA2_PROMPT_PREFIX,
            heads,
            prompt.into(),
            krea_2::KREA2_PROMPT_SUFFIX
        );
        Self {
            prompt: formatted,
            layers: krea_2::KREA2_TEXT_LAYER_OUT_INDICES.to_vec(),
            gemma4_all_layers: None,
            packing: None,
            hf_hidden_state_index: false,
            include_final_norm: false,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: true,
            qwen3vl_mode: None,
            references: Vec::new(),
            pad_multiple: None,
            // Multimodal VLM sequences include visual tokens before prompt text; do not truncate
            // at text-only 546 tokens.
            max_length: None,
            drop_idx: krea_2::KREA2_PREFIX_TOKENS,
            return_image_pad_mask: false,
            dtype: None,
            max_layer: None,
            images,
            expected_hidden_dim,
        }
    }

    /// Build a Kandinsky 6.0 Qwen2.5-VL-7B `FinalNorm` (`hidden_states[-1]`, `[S, 3584]`)
    /// hidden-state request using Kandinsky 6.0's exact prompt template
    /// (`kandinsky_6::format_kandinsky6_qwen_prompt`, cropping the first `129` system/header tokens,
    /// `max_length = 1024 + 129`, `parse_special = true`, `add_special_tokens = false`).
    pub fn kandinsky6_qwen25vl(
        prompt: impl Into<String>,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        let formatted = kandinsky_6::format_kandinsky6_qwen_prompt(&prompt.into());
        Self {
            prompt: formatted,
            layers: Vec::new(),
            gemma4_all_layers: None,
            packing: None,
            hf_hidden_state_index: false,
            include_final_norm: false,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: true,
            qwen3vl_mode: None,
            references: Vec::new(),
            pad_multiple: None,
            max_length: Some(
                kandinsky_6::KANDINSKY6_TEXT_MAX_LEN + kandinsky_6::KANDINSKY6_QWEN_CROP_START,
            ),
            drop_idx: kandinsky_6::KANDINSKY6_QWEN_CROP_START,
            return_image_pad_mask: false,
            dtype: None,
            max_layer: None,
            images: Vec::new(),
            expected_hidden_dim,
        }
    }

    /// Build a `moss-image` Qwen3.5-9B `FinalNorm` (`layers = []`) hidden-state request using
    /// MOSS-Image's chat template `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n`
    /// (`add_special_tokens = false`, `parse_special = true`, `max_length = Some(4096)`).
    pub fn moss_image_qwen35(
        prompt: impl Into<String>,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        let formatted = format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n",
            prompt.into()
        );
        Self {
            prompt: formatted,
            layers: Vec::new(),
            gemma4_all_layers: None,
            packing: None,
            hf_hidden_state_index: false,
            include_final_norm: false,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: true,
            qwen3vl_mode: None,
            references: Vec::new(),
            pad_multiple: None,
            max_length: Some(moss_image::MOSS_MAX_TEXT_TOKENS),
            drop_idx: 0,
            return_image_pad_mask: false,
            dtype: None,
            max_layer: None,
            images: Vec::new(),
            expected_hidden_dim,
        }
    }

    /// Build a Bria Fibo 2.0 Qwen3-VL-4B hidden-state request tapping the 15 unique 0-based
    /// decoder layer outputs `[4,6,8,10,12,15,17,19,21,23,26,28,30,32,34]` (`max_layer = 35`,
    /// `dtype = "f32"` for exact float32 per-layer unit-RMSNorm before BF16 bundle assembly,
    /// inline `<__media__>` RGB bitmaps).
    pub fn fibo2(
        prompt: impl Into<String>,
        images: Vec<LlmRgbImage>,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        let formatted = fibo_2::wrap_qwen3_vl_chat_turn(&prompt.into());
        Self {
            prompt: formatted,
            layers: fibo_2::FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES.to_vec(),
            gemma4_all_layers: None,
            packing: None,
            hf_hidden_state_index: false,
            include_final_norm: false,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: true,
            qwen3vl_mode: None,
            references: Vec::new(),
            pad_multiple: None,
            max_length: Some(fibo_2::FIBO2_MAX_TEXT_TOKENS),
            drop_idx: 0,
            return_image_pad_mask: false,
            dtype: Some("f32".to_owned()),
            max_layer: Some(fibo_2::FIBO2_TEXT_MAX_LAYER),
            images,
            expected_hidden_dim,
        }
    }

    /// Build an `anima` Qwen3-0.6B `FinalNorm` (`layers = []`) raw-prompt hidden-state request
    /// (`add_special_tokens = false`, `parse_special = false`, `max_length = Some(512)`,
    /// NO chat template).
    pub fn anima_qwen3(
        prompt: impl Into<String>,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        let mut prompt = prompt.into();
        if prompt.is_empty() {
            prompt.push(' ');
        }
        Self {
            prompt,
            layers: Vec::new(),
            gemma4_all_layers: None,
            packing: None,
            hf_hidden_state_index: false,
            include_final_norm: true,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: false,
            qwen3vl_mode: None,
            references: Vec::new(),
            pad_multiple: None,
            max_length: Some(anima::ANIMA_MAX_TEXT_TOKENS),
            drop_idx: 0,
            return_image_pad_mask: false,
            dtype: None,
            max_layer: None,
            images: Vec::new(),
            expected_hidden_dim,
        }
    }

    /// Serialize into the exact `PrepareRequest.payload` JSON object accepted by
    /// `crates/llm/src/server.rs::HiddenStateRequest::from_payload`.
    pub fn to_prepare_payload(&self) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert("mode".into(), json!("encode_hidden_states"));
        obj.insert("prompt".into(), json!(self.prompt));
        obj.insert("layers".into(), json!(self.layers));
        if let Some(n) = self.gemma4_all_layers {
            obj.insert("gemma4_all_layers".into(), json!(n));
        }
        if let Some(ref packing) = self.packing {
            obj.insert("packing".into(), json!(packing));
        }
        obj.insert("hf_hidden_state_index".into(), json!(self.hf_hidden_state_index));
        if self.include_final_norm {
            obj.insert("include_final_norm".into(), json!(true));
        }
        obj.insert(
            "dtype".into(),
            json!(self.dtype.as_deref().unwrap_or("bf16")),
        );
        if let Some(ml) = self.max_layer {
            obj.insert("max_layer".into(), json!(ml));
        }
        // Request zero-serialization raw `.bin` tensor bytes from `cozy-llama`
        // (`HiddenStateSpoolFormat::Bin`, Owner decision 2026-12-13: zero `.safetensors` on live
        // IPC; decoder still accepts `.safetensors` from legacy mocks).
        obj.insert("format".into(), json!("bin"));
        obj.insert("concat_layers".into(), json!(self.concat_layers));
        obj.insert("add_special_tokens".into(), json!(self.add_special_tokens));
        obj.insert("parse_special".into(), json!(self.parse_special));
        if let Some(mode) = self.qwen3vl_mode {
            obj.insert("qwen3vl_mode".into(), json!(mode.as_str()));
        }
        if !self.references.is_empty() {
            let refs: Vec<Value> = self.references.iter().map(LlmRefMedia::to_wire_json).collect();
            obj.insert("references".into(), Value::Array(refs));
        }
        if !self.images.is_empty() {
            let imgs: Vec<Value> = self.images.iter().map(LlmRgbImage::to_wire_json).collect();
            obj.insert("images".into(), Value::Array(imgs));
        }
        if let Some(pm) = self.pad_multiple {
            obj.insert("pad_multiple".into(), json!(pm));
        }
        if let Some(ml) = self.max_length {
            obj.insert("max_length".into(), json!(ml));
        }
        if self.drop_idx > 0 {
            obj.insert("drop_idx".into(), json!(self.drop_idx));
        }
        if self.return_image_pad_mask {
            obj.insert("return_image_pad_mask".into(), json!(true));
        }
        Value::Object(obj)
    }
}

/// Low-level `generate` request matching `crates/llm/src/server.rs::GenerationRequest`
/// (used by optional Bria `fibo-vlm` & `fibo-edit-vlm` caption upsamplers).
#[derive(Debug, Clone)]
pub struct LlmGenerateQuery {
    pub prompt: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<i32>,
    pub presence_penalty: Option<f32>,
    pub seed: u32,
    pub stop: Vec<String>,
    pub images: Vec<LlmRgbImage>,
    /// Optional explicit minimum context length (`n_ctx`) forwarded to `cozy-llama`.
    /// When `None`, `cozy-llama` keeps its default `4096` context and auto-grows on demand
    /// when `prompt_tokens + max_tokens` exceeds the active window.
    pub n_ctx: Option<u32>,
}

impl LlmGenerateQuery {
    /// Override the minimum context length (`n_ctx`) requested from `cozy-llama`.
    pub fn with_n_ctx(mut self, n_ctx: u32) -> Self {
        self.n_ctx = Some(n_ctx);
        self
    }

    /// Build a `fibo-vlm` / `fibo-edit-vlm` prompt-to-JSON generation query.
    pub fn fibo2_upsampler(
        prompt: &str,
        edit_image: Option<LlmRgbImage>,
        seed: u64,
    ) -> Self {
        let is_edit = edit_image.is_some();
        Self {
            prompt: fibo_2::format_upsampler_prompt(prompt, is_edit),
            max_tokens: fibo_2::FIBO2_UPSAMPLER_MAX_TOKENS,
            temperature: if is_edit {
                fibo_2::FIBO2_EDIT_UPSAMPLER_TEMPERATURE
            } else {
                fibo_2::FIBO2_UPSAMPLER_TEMPERATURE
            },
            top_p: fibo_2::FIBO2_UPSAMPLER_TOP_P,
            top_k: Some(fibo_2::FIBO2_UPSAMPLER_TOP_K),
            presence_penalty: None,
            seed: (seed & 0xFFFF_FFFF) as u32,
            stop: fibo_2::FIBO2_UPSAMPLER_STOP_TOKENS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            images: edit_image.into_iter().collect(),
            n_ctx: None,
        }
    }

    /// Build a `MiniMax-H3-Image-PE` (`minimaxai/minimax-h3-image-pe@0.1.0`) prompt-expansion
    /// generation query matching `packages/minimax-h3-image/minimax_h3_image/expander.py`.
    pub fn minimax_h3_image_expander(
        chat_prompt: String,
        images: Vec<LlmRgbImage>,
        seed: u64,
    ) -> Self {
        Self {
            prompt: chat_prompt,
            max_tokens: minimax_h3::image_h3::H3_IMAGE_PE_MAX_TOKENS,
            temperature: minimax_h3::image_h3::H3_IMAGE_PE_TEMPERATURE,
            top_p: minimax_h3::image_h3::H3_IMAGE_PE_TOP_P,
            top_k: Some(minimax_h3::image_h3::H3_IMAGE_PE_TOP_K),
            presence_penalty: Some(minimax_h3::image_h3::H3_IMAGE_PE_PRESENCE_PENALTY),
            seed: (seed & 0xFFFF_FFFF) as u32,
            stop: minimax_h3::image_h3::H3_IMAGE_PE_STOP_TOKENS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            images,
            n_ctx: None,
        }
    }

    /// Build an Ideogram 4.6 Magic Prompt generation query (`magic_prompt_lora/generation_config.json`:
    /// `temperature=0.7`, `top_p=0.8`, `top_k=20`, `max_tokens=4096`, `n_ctx=8192`).
    pub fn ideogram46_magic_prompt(
        chat_prompt: String,
        images: Vec<LlmRgbImage>,
        seed: u64,
    ) -> Self {
        Self {
            prompt: chat_prompt,
            max_tokens: ideogram_4_6::IDEOGRAM46_MAGIC_PROMPT_MAX_TOKENS,
            temperature: ideogram_4_6::IDEOGRAM46_MAGIC_PROMPT_TEMPERATURE,
            top_p: ideogram_4_6::IDEOGRAM46_MAGIC_PROMPT_TOP_P,
            top_k: Some(ideogram_4_6::IDEOGRAM46_MAGIC_PROMPT_TOP_K),
            presence_penalty: None,
            seed: (seed & 0xFFFF_FFFF) as u32,
            stop: ideogram_4_6::IDEOGRAM46_MAGIC_PROMPT_STOP_TOKENS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            images,
            n_ctx: Some(ideogram_4_6::IDEOGRAM46_MAGIC_PROMPT_MIN_N_CTX),
        }
    }

    /// Build a `Qwen-Image-2.1-PE-T2I` / `PE-I2I` prompt-expansion generation query matching
    /// official upstream `QwenLM/Qwen-Image-2.1@ab96caa9` (`prompt_rewrite/pe_core.py::PROFILES`):
    /// `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5` (T2I) / `0.0` (I2I),
    /// `max_tokens=16256` (T2I) / `24000` (I2I).
    pub fn qwen_image_2_expander(
        chat_prompt: String,
        images: Vec<LlmRgbImage>,
        seed: u64,
    ) -> Self {
        let is_edit = !images.is_empty();
        Self {
            prompt: chat_prompt,
            max_tokens: if is_edit {
                qwen_image_2::QWEN2_PE_I2I_MAX_TOKENS
            } else {
                qwen_image_2::QWEN2_PE_T2I_MAX_TOKENS
            },
            temperature: qwen_image_2::QWEN2_PE_TEMPERATURE,
            top_p: qwen_image_2::QWEN2_PE_TOP_P,
            top_k: Some(qwen_image_2::QWEN2_PE_TOP_K),
            presence_penalty: Some(if is_edit {
                qwen_image_2::QWEN2_PE_I2I_PRESENCE_PENALTY
            } else {
                qwen_image_2::QWEN2_PE_T2I_PRESENCE_PENALTY
            }),
            seed: (seed & 0xFFFF_FFFF) as u32,
            stop: qwen_image_2::QWEN2_PE_STOP_TOKENS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            images,
            n_ctx: None,
        }
    }

    pub fn to_prepare_payload(&self) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert("mode".into(), json!("generate"));
        obj.insert("prompt".into(), json!(self.prompt));
        obj.insert("max_tokens".into(), json!(self.max_tokens));
        obj.insert("temperature".into(), json!(self.temperature));
        obj.insert("top_p".into(), json!(self.top_p));
        if let Some(k) = self.top_k {
            obj.insert("top_k".into(), json!(k));
        }
        if let Some(pp) = self.presence_penalty {
            obj.insert("presence_penalty".into(), json!(pp));
        }
        obj.insert("seed".into(), json!(self.seed));
        if !self.stop.is_empty() {
            obj.insert("stop".into(), json!(self.stop));
        }
        if !self.images.is_empty() {
            let imgs: Vec<Value> = self.images.iter().map(LlmRgbImage::to_wire_json).collect();
            obj.insert("images".into(), Value::Array(imgs));
        }
        if let Some(n_ctx) = self.n_ctx {
            obj.insert("n_ctx".into(), json!(n_ctx));
        }
        Value::Object(obj)
    }
}

/// Decoded float32 hidden states returned by `cozy-llama` (`dtype = "f32"`), preserving full
/// FP32 precision for Fibo 2.0's per-layer unit-RMSNorm before BF16 bundle assembly.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedHiddenStatesF32 {
    pub data_f32: Vec<f32>,
    pub seq_len: usize,
    pub hidden_dim: usize,
    pub captured_layers: Vec<String>,
}

/// Decoded hidden-state tensor payload returned by `cozy-llama` or a precomputed `.safetensors` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedHiddenStates {
    /// Tightly-packed little-endian BF16 bytes of shape `[seq_len, hidden_dim]`.
    pub hidden_states_bf16: Vec<u8>,
    /// Sequence length `S` (number of rows).
    pub seq_len: usize,
    /// Hidden width `D` (e.g. `5120` for Qwen3-VL, `15360`/`12288`/`7680` for FLUX.2).
    pub hidden_dim: usize,
    /// Per-token modality tags (`1 = text`, `0 = vision`). Length equals `seq_len`.
    pub token_tags: Vec<u8>,
    /// Optional attention mask (`1 = real`, `0 = right-pad`).
    pub attention_mask: Option<Vec<u8>>,
    /// Optional Qwen-Image-2 image-pad mask (`true` for `<|image_pad|>` positions).
    pub image_pad_mask: Option<Vec<bool>>,
    /// Captured layer labels reported by `cozy-llama` (e.g. `["l_out-49"]`).
    pub captured_layers: Vec<String>,
}

impl ExtractedHiddenStates {
    /// Right-pad or truncate `[seq_len, hidden_dim]` to `[target_seq_len, hidden_dim]` with zero
    /// BF16 rows, updating `token_tags` and `attention_mask` consistently (used for FLUX.2 `512`).
    pub fn fit_seq_len(&self, target_seq_len: usize) -> Result<Self> {
        if target_seq_len == 0 {
            return Err(Error::Config("target_seq_len must be > 0".into()));
        }
        let row_bytes = self
            .hidden_dim
            .checked_mul(2)
            .ok_or_else(|| Error::Config("hidden_dim byte width overflow".into()))?;
        let copy_rows = self.seq_len.min(target_seq_len);
        let mut out_bytes = vec![0u8; target_seq_len * row_bytes];
        out_bytes[..copy_rows * row_bytes]
            .copy_from_slice(&self.hidden_states_bf16[..copy_rows * row_bytes]);

        let mut tags = vec![1u8; target_seq_len];
        tags[..copy_rows].copy_from_slice(&self.token_tags[..copy_rows]);

        let mut attn = vec![0u8; target_seq_len];
        if let Some(ref src_mask) = self.attention_mask {
            let n = src_mask.len().min(copy_rows);
            attn[..n].copy_from_slice(&src_mask[..n]);
        } else {
            for m in &mut attn[..copy_rows] {
                *m = 1;
            }
        }

        let image_pad_mask = self.image_pad_mask.as_ref().map(|src| {
            let mut m = vec![false; target_seq_len];
            let n = src.len().min(copy_rows);
            m[..n].copy_from_slice(&src[..n]);
            m
        });

        Ok(Self {
            hidden_states_bf16: out_bytes,
            seq_len: target_seq_len,
            hidden_dim: self.hidden_dim,
            token_tags: tags,
            attention_mask: Some(attn),
            image_pad_mask,
            captured_layers: self.captured_layers.clone(),
        })
    }
}

/// RAII guard owning a lazily auto-spawned companion `cozy-llama` child process and its private
/// IPC socket directory.
///
/// Declared after `stream` in [`CozyLlamaClient`] so dropping the client closes the IPC socket
/// first (sending clean EOF to `cozy-llama`), allowing graceful exit before escalating to
/// `kill()` + `wait()` and deleting the private socket directory.
struct ManagedLlamaProcess {
    child: Child,
    socket_dir: PathBuf,
    #[allow(dead_code)]
    binary: PathBuf,
}

impl ManagedLlamaProcess {
    /// Capture companion exit status (polling briefly if the child is still flushing on crash)
    /// and the trailing excerpt of `stderr.log` BEFORE `Drop` deletes `socket_dir`.
    fn crash_diagnostics(&mut self) -> String {
        let mut exit_status = None;
        for _ in 0..8 {
            match self.child.try_wait() {
                Ok(Some(st)) => {
                    exit_status = Some(st);
                    break;
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(25)),
                Err(_) => break,
            }
        }
        let status_note = match exit_status {
            Some(st) => format!(" (companion exited with {st})"),
            None => " (companion still running)".to_owned(),
        };
        let stderr_excerpt = read_stderr_excerpt(&self.socket_dir.join("stderr.log"));
        format!("{status_note}{stderr_excerpt}")
    }

    #[cfg(test)]
    fn id(&self) -> u32 {
        self.child.id()
    }

    #[cfg(test)]
    fn socket_dir(&self) -> &Path {
        &self.socket_dir
    }
}

impl Drop for ManagedLlamaProcess {
    fn drop(&mut self) {
        // Give `cozy-llama` a brief window to exit cleanly on socket EOF and release GPU memory.
        let mut exited = false;
        for _ in 0..20 {
            match self.child.try_wait() {
                Ok(Some(_)) => {
                    exited = true;
                    break;
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(25)),
                Err(_) => break,
            }
        }
        if !exited {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        let _ = fs::remove_dir_all(&self.socket_dir);
    }
}

/// Authoritative allocator snapshot returned inside `cozy-llama`'s `Frame.memory["allocator"]`
/// (wire-compatible with `cozy_llm::allocator::BudgetSnapshot`).
///
/// Every field uses `#[serde(default)]` for strict backward compatibility with older `cozy-llama`
/// binaries.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmAllocatorSnapshot {
    pub budget_bytes: Option<u64>,
    pub live_bytes: u64,
    pub peak_bytes: u64,
    pub active_allocations: u64,
    pub total_allocations: u64,
    pub total_bytes_allocated: u64,
    pub total_frees: u64,
    pub refused_allocations: u64,
    pub mismatched_frees: u64,
}

/// Authoritative 1:1 memory residency snapshot reported by `cozy-llama` via `Frame.memory` on
/// `Hello`, `Start`, `Load`, `Map`, and `Invoke` replies (and on-demand via
/// [`CozyLlamaClient::query_memory_snapshot`]).
///
/// Replaces PID-namespace-broken NVML heuristics inside Docker containers, WSL2, Windows, macOS
/// Metal, and Linux with direct accounting from `cozy-llama`'s `AllocatorBridge::snapshot()` and
/// residency table. Every field is `#[serde(default)]` for backward wire compatibility.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmMemorySnapshot {
    pub allocator: Option<LlmAllocatorSnapshot>,
    pub vram_live_bytes: Option<u64>,
    pub resident_weight_bytes: u64,
    pub loaded_constructions: u64,
    pub host_rss_bytes: Option<u64>,
    pub peak_host_rss_bytes: Option<u64>,
    pub device: Option<i32>,
}

impl LlmMemorySnapshot {
    /// Decode an [`LlmMemorySnapshot`] from an optional `executor_api::Frame::memory` JSON map.
    /// Returns `None` when `memory` is absent or carries neither allocator nor residency fields
    /// (e.g. legacy `cozy-llama` binaries).
    pub fn from_frame_memory(memory: Option<&serde_json::Map<String, Value>>) -> Option<Self> {
        let map = memory?;
        if map.is_empty() {
            return None;
        }
        let parsed: Self = serde_json::from_value(Value::Object(map.clone())).ok()?;
        if parsed.allocator.is_none()
            && parsed.vram_live_bytes.is_none()
            && parsed.host_rss_bytes.is_none()
            && parsed.peak_host_rss_bytes.is_none()
            && parsed.resident_weight_bytes == 0
            && parsed.loaded_constructions == 0
        {
            return None;
        }
        Some(parsed)
    }

    /// Authoritative live GPU VRAM bytes held by `cozy-llama` according to its own allocator
    /// bridge and residency table (`None` only when connected to a legacy binary that omitted
    /// allocator, `vram_live_bytes`, and GPU residency fields).
    ///
    /// On Metal / non-`varena` builds where `AllocatorBridge::live_bytes` may be `0` while GPU
    /// weights remain resident (`loaded_constructions > 0` and `device` is not CPU-only `< 0`),
    /// folds in `resident_weight_bytes` so live VRAM is never under-reported as `0 B`.
    pub fn authoritative_vram_bytes(&self) -> Option<u64> {
        let alloc_live = match (
            self.vram_live_bytes,
            self.allocator.as_ref().map(|a| a.live_bytes),
        ) {
            (Some(v), Some(a)) => Some(v.max(a)),
            (Some(v), None) => Some(v),
            (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let gpu_resident_weights =
            if self.loaded_constructions > 0 && self.device.is_none_or(|d| d >= 0) {
                self.resident_weight_bytes
            } else {
                0
            };
        match alloc_live {
            Some(live) => Some(live.max(gpu_resident_weights)),
            None if gpu_resident_weights > 0 => Some(gpu_resident_weights),
            None => None,
        }
    }

    /// Authoritative host RAM bytes reported by `cozy-llama` (prefers live `VmRSS`, falling back
    /// to peak `VmHWM`).
    pub fn authoritative_host_ram_bytes(&self) -> u64 {
        self.host_rss_bytes.or(self.peak_host_rss_bytes).unwrap_or(0)
    }

    /// Active allocator allocation count reported by `AllocatorBridge::snapshot()`.
    pub fn active_allocations(&self) -> u64 {
        self.allocator
            .as_ref()
            .map_or(0, |a| a.active_allocations)
    }

    /// Authoritatively verify whether `Map(Level::Ram)` left `cozy-llama` at or below
    /// `residual_limit_bytes` with zero loaded constructions. Returns `None` when the remote
    /// `cozy-llama` binary did not report authoritative allocator VRAM bytes.
    pub fn verified_unloaded(&self, residual_limit_bytes: u64) -> Option<bool> {
        let live = self.authoritative_vram_bytes()?;
        Some(live <= residual_limit_bytes && self.loaded_constructions == 0)
    }
}

/// Persistent `cozy-llama` IPC client over any bidirectional `LlmIpcStream` (defaults to
/// cross-platform `platform::ipc::LocalStream`).
pub struct CozyLlamaClient<S: LlmIpcStream = LocalStream> {
    // Field order matters: `stream` MUST drop before `managed_child` so `cozy-llama` receives a
    // clean EOF before `ManagedLlamaProcess::drop` waits / kills / reaps it.
    stream: S,
    managed_child: Option<ManagedLlamaProcess>,
    /// IPC endpoint path of the connected daemon (populated for explicit `--llm-socket` and
    /// auto-spawned shared per-GPU daemons so `LlmSidecarVramDonor` can reconnect on demand).
    endpoint_path: Option<PathBuf>,
    /// PID reported by the remote `cozy-llama` process in its `Hello` reply (covers both
    /// auto-spawned managed children and shared per-GPU multi-client daemons).
    remote_pid: Option<u32>,
    /// Parent logical device string (e.g. `"cuda:1"`) used for cache/config identity matching.
    devices: String,
    /// Wire device string sent to `cozy-llama` in `Start.devices` / `Load.devices`.
    /// When `cozy-runtime` spawns an isolated per-GPU child via `CUDA_VISIBLE_DEVICES=<phys>`,
    /// this is `"cuda:0"` so `llama.cpp`, `libmtmd`, `ggml-cuda`, and `varena` strictly target
    /// that single isolated physical GPU; for external explicit endpoints it mirrors `devices`.
    wire_devices: String,
    construction: String,
    max_output_bytes: u64,
    spool_root: Option<PathBuf>,
    started: bool,
    loaded: bool,
    loaded_snapshot: Option<PathBuf>,
    loaded_store: Option<PathBuf>,
    loaded_component: Option<String>,
    loaded_lora_snapshot: Option<PathBuf>,
    loaded_lora_store: Option<PathBuf>,
    loaded_lora_component: Option<String>,
    loaded_weights_fingerprint: Option<String>,
    /// VRAM bytes reported by `cozy-llama`'s `Load.facts` (`max(allocator_bytes, filled_bytes)`),
    /// reset to `0` on `unload_to_ram()`. Used together with [`Self::last_memory_snapshot`] for
    /// 1:1 authoritative accounting across Docker PID namespaces, WSL2, Windows, macOS, and Linux.
    loaded_vram_bytes: u64,
    /// Most recent authoritative memory residency snapshot piggybacked on `cozy-llama` RPC replies.
    last_memory_snapshot: Option<LlmMemorySnapshot>,
    model_need_fetcher: Option<Arc<dyn tensorfs::store::ObjectFetcher>>,
    cancel_flag: Option<Arc<AtomicBool>>,
    /// Set when an in-flight RPC was forcefully aborted (stream shutdown / mid-request I/O error)
    /// so `with_reused_client` always discards this client instead of reusing a broken stream.
    unsettled: bool,
}

impl<S: LlmIpcStream> CozyLlamaClient<S> {
    /// OS process ID of the managed companion `cozy-llama` child process, when auto-spawned.
    pub fn child_pid(&self) -> Option<u32> {
        self.managed_child.as_ref().map(|child| child.child.id())
    }

    /// OS process ID of the `cozy-llama` daemon (either managed child or shared GPU daemon
    /// reported in `Hello.pid`), used by `LlmSidecarVramDonor` for NVML accounting.
    pub fn daemon_pid(&self) -> Option<u32> {
        self.child_pid().or(self.remote_pid)
    }

    /// Returns `true` when connected to a shared / externally-managed `cozy-llama` daemon rather
    /// than a private child process owned by this client.
    pub fn is_shared_daemon(&self) -> bool {
        self.managed_child.is_none()
    }

    /// IPC endpoint path of the connected shared/external daemon, if any.
    pub fn endpoint_path(&self) -> Option<&Path> {
        self.endpoint_path.as_deref()
    }

    /// Returns `true` when this client currently has a loaded model construction on the remote
    /// `cozy-llama` daemon.
    pub fn is_loaded(&self) -> bool {
        self.loaded
    }

    /// Reported resident VRAM bytes of the currently loaded model in `cozy-llama` (`0` when
    /// unloaded or unknown). Prefers the authoritative RPC `AllocatorBridge::snapshot()` when
    /// available.
    pub fn loaded_vram_bytes(&self) -> u64 {
        let rpc_vram = self
            .last_memory_snapshot
            .as_ref()
            .and_then(LlmMemorySnapshot::authoritative_vram_bytes);
        if self.loaded {
            rpc_vram.unwrap_or(0).max(self.loaded_vram_bytes)
        } else {
            rpc_vram.unwrap_or(0)
        }
    }

    /// Most recent authoritative [`LlmMemorySnapshot`] received from `cozy-llama`, if any.
    pub fn last_memory_snapshot(&self) -> Option<&LlmMemorySnapshot> {
        self.last_memory_snapshot.as_ref()
    }

    /// Query a fresh, authoritative [`LlmMemorySnapshot`] from `cozy-llama` over the existing IPC
    /// stream via a lightweight zero-side-effect `Command::Hello` status round-trip.
    pub fn query_memory_snapshot(&mut self) -> Result<Option<LlmMemorySnapshot>> {
        let reply = self.send_and_recv(&Command::Hello)?;
        if !reply.ok {
            return Err(Error::TextEncoder(format_cozy_llama_refusal(
                "Hello",
                &reply.code,
                &reply.detail,
                self.loaded_snapshot.as_deref(),
                self.loaded_component.as_deref(),
            )));
        }
        Ok(self.last_memory_snapshot.clone())
    }

    /// Returns `true` when this client is already loaded with the exact `(devices, construction,
    /// snapshot, store, component)` requested by `config`.
    pub fn matches_loaded_config(&self, config: &LlmClientConfig) -> bool {
        if !self.loaded {
            return false;
        }
        if !config.devices.is_empty() && self.devices != config.devices {
            return false;
        }
        if self.construction != config.construction {
            return false;
        }
        let norm_comp = config.model_component.as_deref().filter(|c| !c.is_empty());
        let norm_lora_comp = config.lora_component.as_deref().filter(|c| !c.is_empty());
        self.loaded_snapshot == config.model_snapshot
            && self.loaded_store == config.model_store
            && self.loaded_component.as_deref() == norm_comp
            && self.loaded_lora_snapshot == config.lora_snapshot
            && self.loaded_lora_store == config.lora_store
            && self.loaded_lora_component.as_deref() == norm_lora_comp
    }

    /// Synchronously unload all resident model weights inside the connected `cozy-llama` process
    /// via `Command::Map(Level::Ram)` (releasing 8–24 GiB of LLM VRAM while keeping the process
    /// and CUDA context warm for fast subsequent `Load`) and return the post-unload authoritative
    /// [`LlmMemorySnapshot`] piggybacked on the reply (if supported by the server).
    pub fn unload_to_ram_with_snapshot(&mut self) -> Result<Option<LlmMemorySnapshot>> {
        if !self.started {
            return Ok(self.last_memory_snapshot.clone());
        }
        let target = if self.loaded && !self.construction.is_empty() {
            self.construction.clone()
        } else {
            "*".to_owned()
        };
        let reply = self.send_and_recv(&Command::Map(Map {
            construction: "*".into(),
            level: Level::Ram,
            ..Default::default()
        }))?;
        let snapshot = LlmMemorySnapshot::from_frame_memory(reply.memory.as_ref());
        if !reply.ok {
            // Graceful fallback for older `cozy-llama` binaries that don't support wildcard
            // `Map(Level::Ram)`: send fire-and-forget `Release` for the active construction.
            if target != "*" {
                let _ = write_frame(
                    &mut self.stream,
                    &Command::Release(Release {
                        constructions: vec![target],
                    }),
                );
            }
        }
        self.loaded = false;
        self.loaded_snapshot = None;
        self.loaded_store = None;
        self.loaded_component = None;
        self.loaded_lora_snapshot = None;
        self.loaded_lora_store = None;
        self.loaded_lora_component = None;
        self.loaded_weights_fingerprint = None;
        self.loaded_vram_bytes = 0;
        Ok(snapshot)
    }

    /// Synchronously unload all resident model weights inside the connected `cozy-llama` process
    /// via `Command::Map(Level::Ram)` (releasing 8–24 GiB of LLM VRAM while keeping the process
    /// and CUDA context warm for fast subsequent `Load`).
    pub fn unload_to_ram(&mut self) -> Result<()> {
        let _ = self.unload_to_ram_with_snapshot()?;
        Ok(())
    }

    /// Synchronously demote a single loaded construction from GPU VRAM to host RAM via
    /// `Command::Map(Level::Ram)` before loading a replacement model on a single-slot daemon.
    ///
    /// Unlike `Command::Release` (which permanently drops both GPU weights AND
    /// `PinnedGgufHostCache`), `Map(Level::Ram)` frees 100% of GPU VRAM while preserving
    /// `cozy-llama`'s page-locked host-RAM weight cache so PE<->TE swaps reload over PCIe in
    /// ~2–3 s instead of hitting disk mmap or cold CPU transcoding. Falls back to fire-and-forget
    /// `Command::Release` only if a legacy `cozy-llama` binary rejects `Map(Level::Ram)` with a
    /// refusal other than `construction_not_loaded`.
    fn demote_construction_to_ram(&mut self, construction: &str) -> Result<()> {
        let reply = self.send_and_recv(&Command::Map(Map {
            construction: construction.to_owned(),
            level: Level::Ram,
            ..Default::default()
        }))?;
        if !reply.ok && reply.code != "construction_not_loaded" {
            write_frame(
                &mut self.stream,
                &Command::Release(Release {
                    constructions: vec![construction.to_owned()],
                }),
            )
            .map_err(Error::Io)?;
        }
        Ok(())
    }
}

impl CozyLlamaClient<LocalStream> {
    /// Dial a running `cozy-llama` IPC listener (Unix domain socket on Linux/macOS, Windows Named
    /// Pipe on Windows) — or reuse/lazily spawn a shared per-GPU multi-client `cozy-llama` daemon
    /// (or private companion child when `shared_daemon == false`) — and perform the
    /// `Hello -> Start -> [Load]` handshake.
    pub fn connect(config: &LlmClientConfig) -> Result<Self> {
        if config.cancel_flag.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let is_shared_auto =
            config.endpoint.is_none() && config.auto_spawn && config.shared_daemon;
        let max_attempts = if is_shared_auto { 2 } else { 1 };
        for attempt in 0..max_attempts {
            if config.cancel_flag.is_cancelled() {
                return Err(Error::Cancelled);
            }
            let (stream, managed_child, endpoint_path) =
                if let Some(endpoint) = config.endpoint.as_deref() {
                    let stream = connect_local_stream(endpoint).map_err(|e| {
                        Error::TextEncoder(format!(
                            "failed to connect to cozy-llama IPC endpoint {}: {e}",
                            endpoint.display()
                        ))
                    })?;
                    (stream, None, Some(endpoint.to_path_buf()))
                } else if config.auto_spawn && config.shared_daemon {
                    let (stream, managed, ep) = connect_or_spawn_shared_llama(config)?;
                    (stream, managed, ep)
                } else if config.auto_spawn {
                    let (stream, managed) = spawn_companion_llama(config)?;
                    (stream, Some(managed), None)
                } else {
                    return Err(Error::TextEncoder(format!(
                        "cozy-llama IPC endpoint is not configured (set `{ENV_COZY_LLAMA_SOCKET}`, `--llm-socket`, or `precomputed_safetensors`; silent fallback to random embeddings is refused)"
                    )));
                };
            let mut client = Self::from_stream_with_devices(
                stream,
                config.devices.clone(),
                config.construction.clone(),
                config.max_output_bytes,
                config.spool_root.clone(),
            );
            // Auto-spawned shared daemons and companion children are isolated to a single physical
            // GPU via `CUDA_VISIBLE_DEVICES=<phys_token>`, so inside the child the target GPU is
            // always logical `"cuda:0"` (preventing `libmtmd` GPU-0 leaks and non-zero
            // `CUDA_VISIBLE_DEVICES=1,2` remapping bugs).
            if config.endpoint.is_none()
                && config.auto_spawn
                && resolve_child_cuda_visible_for_devices(&config.devices).is_some()
            {
                client.wire_devices = "cuda:0".to_owned();
            }
            client.managed_child = managed_child;
            client.endpoint_path = endpoint_path;
            client.model_need_fetcher = config.model_need_relay.0.clone();
            client.cancel_flag = config.cancel_flag.0.clone();
            match client.handshake_inner_with_lora(
                config.model_snapshot.as_deref(),
                config.model_store.as_deref(),
                config.model_component.as_deref(),
                config.weights_fingerprint.as_deref(),
                config.lora_snapshot.as_deref(),
                config.lora_store.as_deref(),
                config.lora_component.as_deref(),
            ) {
                Ok(()) => return Ok(client),
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(Error::Io(_)) if config.cancel_flag.is_cancelled() => {
                    return Err(Error::Cancelled);
                }
                Err(Error::Io(_)) if attempt + 1 < max_attempts => {
                    // Race with shared daemon idle-timeout shutdown right after `connect` succeeded:
                    // drop the closed stream and retry once to transparently respawn.
                    tracing::debug!(
                        "shared cozy-llama handshake hit EOF (likely idle shutdown race); retrying once"
                    );
                    drop(client);
                    continue;
                }
                Err(err) => return Err(client.enrich_io_error("handshake", err)),
            }
        }
        unreachable!("max_attempts >= 1")
    }

    /// Non-spawning probe for an already-running shared `cozy-llama` daemon: connects to either
    /// `config.endpoint` or the deterministic per-GPU shared socket path without ever spawning a
    /// new process, and performs `Hello -> Start -> [Load]` only if a daemon is already listening.
    /// Returns `Ok(None)` cleanly when no shared daemon is listening.
    pub fn try_connect_existing_shared_llama(config: &LlmClientConfig) -> Result<Option<Self>> {
        if config.cancel_flag.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let endpoint = match config.endpoint.as_deref() {
            Some(ep) => ep.to_path_buf(),
            None if config.shared_daemon => shared_daemon_socket_path(config),
            None => return Ok(None),
        };
        let Ok(stream) = connect_local_stream(&endpoint) else {
            return Ok(None);
        };
        let mut client = Self::from_stream_with_devices(
            stream,
            config.devices.clone(),
            config.construction.clone(),
            config.max_output_bytes,
            config.spool_root.clone(),
        );
        if config.endpoint.is_none()
            && config.shared_daemon
            && resolve_child_cuda_visible_for_devices(&config.devices).is_some()
        {
            client.wire_devices = "cuda:0".to_owned();
        }
        client.endpoint_path = Some(endpoint);
        client.model_need_fetcher = config.model_need_relay.0.clone();
        client.cancel_flag = config.cancel_flag.0.clone();
        match client.handshake_inner_with_lora(
            config.model_snapshot.as_deref(),
            config.model_store.as_deref(),
            config.model_component.as_deref(),
            config.weights_fingerprint.as_deref(),
            config.lora_snapshot.as_deref(),
            config.lora_store.as_deref(),
            config.lora_component.as_deref(),
        ) {
            Ok(()) => {
                client.cancel_flag = None;
                Ok(Some(client))
            }
            Err(Error::Cancelled) => Err(Error::Cancelled),
            Err(Error::Io(_)) if config.cancel_flag.is_cancelled() => Err(Error::Cancelled),
            Err(Error::Io(_)) => Ok(None),
            Err(err) => Err(client.enrich_io_error("try_connect_existing_shared_llama", err)),
        }
    }

    /// Connect to a shared `cozy-llama` IPC endpoint without loading a model, send synchronous
    /// `Map(Level::Ram)` (`"*"`) to unload resident LLM weights, and return the post-unload
    /// authoritative [`LlmMemorySnapshot`] (if reported by the daemon).
    pub fn unload_endpoint_to_ram_with_snapshot(
        endpoint: &Path,
        devices: &str,
    ) -> Result<Option<LlmMemorySnapshot>> {
        let stream = connect_local_stream(endpoint).map_err(Error::Io)?;
        let mut client = Self::from_stream_with_devices(
            stream,
            devices.to_owned(),
            String::new(),
            DEFAULT_LLM_MAX_OUTPUT_BYTES,
            None,
        );
        client.endpoint_path = Some(endpoint.to_path_buf());
        client.handshake_inner(None, None, None, None)?;
        client.unload_to_ram_with_snapshot()
    }

    /// Connect to a shared `cozy-llama` IPC endpoint without loading a model, send synchronous
    /// `Map(Level::Ram)` (`"*"`) to unload resident LLM weights, and return `Ok(())`.
    /// Used by `LlmSidecarVramDonor` to reclaim VRAM from a detached shared daemon even after
    /// the local idle IPC handle was closed.
    pub fn unload_endpoint_to_ram(endpoint: &Path, devices: &str) -> Result<()> {
        let _ = Self::unload_endpoint_to_ram_with_snapshot(endpoint, devices)?;
        Ok(())
    }

    /// Non-spawning probe for an already-running shared `cozy-llama` daemon listening at
    /// `endpoint`: dials the local socket and performs only a zero-side-effect `Command::Hello`
    /// round-trip (never spawns, never sends `Start` or `Load`), returning `(daemon_pid, snapshot)`
    /// when a live daemon responds with a non-zero PID.
    ///
    /// Applies a bounded socket read/write timeout (`SHARED_DAEMON_PROBE_TIMEOUT`) so a busy or
    /// wedged shared daemon holding its lock during a load/invoke can never stall VRAM relief.
    #[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    pub(crate) fn probe_shared_daemon_endpoint(
        endpoint: &Path,
    ) -> Option<(u32, Option<LlmMemorySnapshot>)> {
        const SHARED_DAEMON_PROBE_TIMEOUT: Duration = Duration::from_millis(500);
        #[cfg(unix)]
        if !endpoint.exists() {
            return None;
        }
        let stream = connect_local_stream(endpoint).ok()?;
        let _ = stream.set_read_timeout(Some(SHARED_DAEMON_PROBE_TIMEOUT));
        let _ = stream.set_write_timeout(Some(SHARED_DAEMON_PROBE_TIMEOUT));
        let mut client = Self::from_stream_with_devices(
            stream,
            String::new(),
            String::new(),
            DEFAULT_LLM_MAX_OUTPUT_BYTES,
            None,
        );
        client.endpoint_path = Some(endpoint.to_path_buf());
        let reply = client.send_and_recv(&Command::Hello).ok()?;
        if !reply.ok || reply.hello.pid == 0 {
            return None;
        }
        let snap = client.last_memory_snapshot().cloned();
        Some((reply.hello.pid, snap))
    }

    /// Execute one hidden-state query reusing an existing persistent `CozyLlamaClient` connection
    /// in `cache` (avoiding closing the socket after every request, and cleanly releasing the
    /// previous construction before loading a replacement whenever the checkpoint/component/lane
    /// changes). Reconnects once cleanly if the cached stream hits EOF/broken pipe.
    pub fn extract_reusing(
        cache: &mut Option<Self>,
        config: &LlmClientConfig,
        query: &LlmHiddenStateQuery,
    ) -> Result<ExtractedHiddenStates> {
        Self::with_reused_client(cache, config, "extract_hidden_states", |c| {
            c.extract_hidden_states_inner(query)
        })
    }
    /// Ensure `cache` holds a live `CozyLlamaClient` matching `config` (reconnecting or reloading
    /// on device/snapshot/component/construction changes) and invoke `op`.
    fn with_reused_client<T>(
        cache: &mut Option<Self>,
        config: &LlmClientConfig,
        context: &str,
        mut op: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<T> {
        if config.cancel_flag.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let device_changed = cache
            .as_ref()
            .is_some_and(|c| !config.devices.is_empty() && c.devices != config.devices);
        if device_changed {
            *cache = None;
        }

        let was_cached = cache.is_some();
        if let Some(client) = cache.as_mut() {
            client.model_need_fetcher = config.model_need_relay.0.clone();
            client.cancel_flag = config.cancel_flag.0.clone();
            let norm_comp = config.model_component.as_deref().filter(|c| !c.is_empty());
            let norm_lora_comp = config.lora_component.as_deref().filter(|c| !c.is_empty());
            let binding_changed = config.model_snapshot.is_some()
                && (client.loaded_snapshot != config.model_snapshot
                    || client.loaded_store != config.model_store
                    || client.loaded_component.as_deref() != norm_comp
                    || client.loaded_lora_snapshot != config.lora_snapshot
                    || client.loaded_lora_store != config.lora_store
                    || client.loaded_lora_component.as_deref() != norm_lora_comp);
            let needs_load = client.construction != config.construction
                || (!client.loaded && config.model_snapshot.is_some())
                || binding_changed;
            if needs_load {
                let old_construction = client.construction.clone();
                let old_loaded = client.loaded;
                let same_weights = client.loaded
                    && client.loaded_weights_fingerprint.is_some()
                    && client.loaded_weights_fingerprint == config.weights_fingerprint
                    && client.loaded_lora_snapshot == config.lora_snapshot
                    && client.loaded_lora_store == config.lora_store
                    && client.loaded_lora_component.as_deref() == norm_lora_comp;
                // When switching to a genuinely different LLM model on a single-model daemon (or
                // a private companion child spawned without `--max-vram-bytes`), demote the
                // previous construction to host RAM via `Command::Map(Level::Ram)` BEFORE loading
                // the replacement so `cozy-llama` frees 100% of GPU VRAM while preserving its
                // `PinnedGgufHostCache` for fast ~2–3 s PCIe reload on PE<->TE swaps (`Command::Release`
                // is reserved for full eviction/shutdown where pinned host weights should be dropped).
                // When weight-tensor fingerprints match (e.g. identical Qwen3-VL-4B weights with
                // different tokenizer/chat-template metadata) OR when multi-TE VRAM-budgeted LRU
                // is active on a shared daemon, skip pre-demote so `cozy-llama` reuses or
                // co-resides warm models cleanly under its own `--max-vram-bytes` LRU!
                let multi_te_lru = config.is_multi_te_lru() && client.is_shared_daemon();
                let mut demoted_old = false;
                let demote_res = if !same_weights
                    && !multi_te_lru
                    && client.loaded
                    && !old_construction.is_empty()
                {
                    let res = client.demote_construction_to_ram(&old_construction);
                    if res.is_ok() {
                        demoted_old = true;
                    }
                    res
                } else {
                    Ok(())
                };
                client.construction = config.construction.clone();
                client.loaded = false;
                match demote_res.and_then(|()| {
                    client.handshake_inner_with_lora(
                        config.model_snapshot.as_deref(),
                        config.model_store.as_deref(),
                        config.model_component.as_deref(),
                        config.weights_fingerprint.as_deref(),
                        config.lora_snapshot.as_deref(),
                        config.lora_store.as_deref(),
                        config.lora_component.as_deref(),
                    )
                }) {
                    Ok(()) => {
                        if same_weights
                            && !multi_te_lru
                            && !old_construction.is_empty()
                            && old_construction != client.construction
                        {
                            let _ = write_frame(
                                &mut client.stream,
                                &Command::Release(Release {
                                    constructions: vec![old_construction],
                                }),
                            );
                        }
                    }
                    Err(Error::Cancelled) => {
                        if client.unsettled {
                            *cache = None;
                        } else {
                            if should_restore_loaded_on_load_cancel(
                                same_weights,
                                multi_te_lru,
                                old_loaded,
                                &old_construction,
                            ) || (!demoted_old && old_loaded && !old_construction.is_empty())
                            {
                                // `old_construction` was intentionally kept warm (pre-demote
                                // skipped) or cancellation fired before `Map(Level::Ram)` was
                                // sent: restore its metadata so `old_construction` is never
                                // leaked or orphaned.
                                client.construction = old_construction;
                                client.loaded = true;
                            } else {
                                client.loaded_snapshot = None;
                                client.loaded_store = None;
                                client.loaded_component = None;
                                client.loaded_lora_snapshot = None;
                                client.loaded_lora_store = None;
                                client.loaded_lora_component = None;
                                client.loaded_weights_fingerprint = None;
                                client.loaded_vram_bytes = 0;
                            }
                            client.cancel_flag = None;
                        }
                        return Err(Error::Cancelled);
                    }
                    Err(Error::Io(_)) => {
                        *cache = None;
                        if config.cancel_flag.is_cancelled() {
                            return Err(Error::Cancelled);
                        }
                        *cache = Some(Self::connect(config)?);
                    }
                    Err(other) => {
                        // If we skipped pre-releasing `old_construction` because weights matched
                        // and the replacement `Load` failed, release `old_construction` when it
                        // differs from the target construction (or clear loaded state cleanly) so
                        // `cozy-llama` never leaks an orphaned construction handle.
                        if same_weights
                            && !multi_te_lru
                            && !old_construction.is_empty()
                            && !client.unsettled
                        {
                            let _ = write_frame(
                                &mut client.stream,
                                &Command::Release(Release {
                                    constructions: vec![old_construction],
                                }),
                            );
                        }
                        if client.unsettled {
                            *cache = None;
                        } else {
                            client.loaded_snapshot = None;
                            client.loaded_store = None;
                            client.loaded_component = None;
                            client.loaded_lora_snapshot = None;
                            client.loaded_lora_store = None;
                            client.loaded_lora_component = None;
                            client.loaded_weights_fingerprint = None;
                            client.loaded_vram_bytes = 0;
                            client.cancel_flag = None;
                        }
                        return Err(other);
                    }
                }
            }
        } else {
            *cache = Some(Self::connect(config)?);
        }

        if was_cached {
            let first_try = op(cache.as_mut().expect("client initialized above"));
            match first_try {
                Ok(val) => {
                    if let Some(c) = cache.as_mut() {
                        c.cancel_flag = None;
                    }
                    Ok(val)
                }
                Err(Error::Cancelled) => {
                    if cache.as_ref().is_some_and(|c| c.unsettled) {
                        *cache = None;
                    } else if let Some(c) = cache.as_mut() {
                        c.cancel_flag = None;
                    }
                    Err(Error::Cancelled)
                }
                Err(Error::Io(_)) => {
                    *cache = None;
                    if config.cancel_flag.is_cancelled() {
                        return Err(Error::Cancelled);
                    }
                    let mut fresh = Self::connect(config)?;
                    match op(&mut fresh) {
                        Ok(val) => {
                            fresh.cancel_flag = None;
                            *cache = Some(fresh);
                            Ok(val)
                        }
                        Err(Error::Cancelled) => {
                            if !fresh.unsettled {
                                fresh.cancel_flag = None;
                                *cache = Some(fresh);
                            }
                            Err(Error::Cancelled)
                        }
                        Err(err) => Err(fresh.enrich_io_error(context, err)),
                    }
                }
                Err(other) => {
                    if let Some(c) = cache.as_mut() {
                        if c.unsettled {
                            *cache = None;
                        } else {
                            c.cancel_flag = None;
                        }
                    }
                    Err(other)
                }
            }
        } else {
            let client = cache.as_mut().expect("client initialized above");
            let res = op(client).map_err(|e| client.enrich_io_error(context, e));
            match &res {
                Ok(_) => {
                    client.cancel_flag = None;
                }
                Err(Error::Cancelled) if !client.unsettled => {
                    // Cooperative cancellation left IPC framing intact and weights warm.
                    client.cancel_flag = None;
                }
                Err(_) => {
                    *cache = None;
                }
            }
            res
        }
    }

    /// Execute one F32 hidden-state query reusing an existing persistent `CozyLlamaClient`
    /// connection in `cache` (used by Fibo 2.0's 15-layer F32 unit-RMSNorm extraction).
    pub fn extract_f32_reusing(
        cache: &mut Option<Self>,
        config: &LlmClientConfig,
        query: &LlmHiddenStateQuery,
    ) -> Result<ExtractedHiddenStatesF32> {
        Self::with_reused_client(cache, config, "extract_hidden_states_f32", |c| {
            c.extract_hidden_states_f32_inner(query)
        })
    }

    /// Execute one `generate` caption query (e.g. `briaai/fibo-vlm` / `briaai/fibo-edit-vlm`)
    /// reusing an existing persistent `CozyLlamaClient` connection in `cache`.
    pub fn generate_caption_reusing(
        cache: &mut Option<Self>,
        config: &LlmClientConfig,
        query: &LlmGenerateQuery,
    ) -> Result<String> {
        Self::with_reused_client(cache, config, "generate_caption", |c| {
            c.generate_caption_inner(query)
        })
    }
}

/// Thread-safe cache slot for the companion `cozy-llama` IPC client so `varena`'s cooperative
/// donor thread can observe and evict an idle sidecar's VRAM under multi-model GPU pressure
/// without ever contending with an in-flight text-encoding RPC.
///
/// Checkouts via [`SharedLlmClientCache::with_checked_out`] are scoped strictly to the individual
/// text-encoding RPC (never held across non-LLM invocations or post-TE DiT denoising), so
/// `LlmSidecarVramDonor` can always reclaim idle `cozy-llama` VRAM during both non-LLM runs
/// (SDXL, BiRefNet, RelayVSR, UpscaleDat2) and DiT denoising.
///
/// For shared per-GPU daemons, remembers `(endpoint_path, daemon_pid)` even after closing the
/// idle IPC connection (e.g. on `Map(Level::Ram)`) so `LlmSidecarVramDonor` remains armed and can
/// reconnect on demand to unload LLM weights when a peer needs VRAM.
/// Maximum acceptable residual VRAM left in a `cozy-llama` process after `Map(Level::Ram)` soft
/// unload before falling back to process termination to release `ggml-cuda`/`varena` pools.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) const SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES: u64 = 1536 * 1024 * 1024;

/// Minimum GPU-wide free-VRAM increase required to trust `unload_to_ram()` for legacy `cozy-llama`
/// binaries (without RPC `LlmMemorySnapshot`) inside containers where NVML per-PID queries return
/// `None` (nested Docker PID namespaces on RunPod/Vast).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) const DOCKER_SOFT_UNLOAD_MIN_FREED_BYTES: u64 = 512 * 1024 * 1024;

/// Returns `true` when `unload_to_ram()` is verified to have returned VRAM to CUDA (either per-PID
/// NVML confirms residual `<= SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES`, or — inside container PID
/// namespaces where per-PID NVML returns `None` — GPU-wide free memory jumped by at least 512 MiB).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn soft_unload_verified_freed(
    after_nvml: Option<u64>,
    free_before: Option<u64>,
    free_after: Option<u64>,
) -> bool {
    match after_nvml {
        Some(after) => after <= SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES,
        None => match (free_before, free_after) {
            (Some(b), Some(a)) => a.saturating_sub(b) >= DOCKER_SOFT_UNLOAD_MIN_FREED_BYTES,
            _ => false,
        },
    }
}

/// Authoritative 1:1 soft-unload verifier:
/// - On bare-metal where per-PID NVML observes `after_nvml > SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES`,
///   immediately returns `false` so un-tracked CUDA/ggml leaks outside `AllocatorBridge` are never
///   masked.
/// - Otherwise prefers `cozy-llama`'s direct RPC [`LlmMemorySnapshot`] (`AllocatorBridge::snapshot()`
///   + `loaded_constructions == 0`), which is 100% accurate inside Docker PID namespaces (where
///   `after_nvml` is `None`), WSL2, Windows, macOS Metal, and Linux — eliminating false-negative
///   SIGKILL loops when `< 512 MiB` is freed.
/// - Falls back to [`soft_unload_verified_freed`] only for legacy `cozy-llama` binaries that omit
///   `Frame.memory`.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn soft_unload_verified_freed_with_rpc(
    rpc_snapshot: Option<&LlmMemorySnapshot>,
    after_nvml: Option<u64>,
    free_before: Option<u64>,
    free_after: Option<u64>,
) -> bool {
    if after_nvml.is_some_and(|after| after > SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES) {
        return false;
    }
    if let Some(verified) =
        rpc_snapshot.and_then(|snap| snap.verified_unloaded(SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES))
    {
        return verified;
    }
    soft_unload_verified_freed(after_nvml, free_before, free_after)
}

/// Resolve `cozy-llama`'s own VRAM footprint using authoritative RPC memory snapshots, per-PID
/// NVML (when available on bare metal, so un-tracked driver leaks are never under-counted), and
/// tracked `Load.facts` bytes while a construction is loaded.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn effective_llm_reclaim_bytes_with_rpc(
    rpc_snapshot: Option<&LlmMemorySnapshot>,
    nvml_pid_bytes: Option<u64>,
    tracked_te_bytes: u64,
) -> u64 {
    let tracked_if_loaded = if rpc_snapshot.is_none_or(|s| s.loaded_constructions > 0) {
        tracked_te_bytes
    } else {
        0
    };
    if let Some(live) = rpc_snapshot.and_then(LlmMemorySnapshot::authoritative_vram_bytes) {
        return live.max(nvml_pid_bytes.unwrap_or(0)).max(tracked_if_loaded);
    }
    effective_llm_reclaim_bytes(nvml_pid_bytes, tracked_te_bytes)
}

/// Compute freed VRAM bytes after reclaiming a detached shared `cozy-llama` daemon.
///
/// Only trusts the pre-termination `after_rpc` snapshot when `!terminated`; if the daemon had to
/// be terminated via `terminate_shared_daemon_pid`, falls back to NVML / free-VRAM delta or
/// `before_shared_bytes` instead of returning `0` from the stale pre-kill RPC snapshot.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn compute_detached_reclaim_freed_bytes(
    terminated: bool,
    before_shared_bytes: u64,
    after_rpc: Option<&LlmMemorySnapshot>,
    before_shared_nvml: Option<u64>,
    final_nvml: Option<u64>,
    free_before: Option<u64>,
    free_final: Option<u64>,
) -> u64 {
    if !terminated
        && let Some(after_live) = after_rpc.and_then(LlmMemorySnapshot::authoritative_vram_bytes)
    {
        return before_shared_bytes.saturating_sub(after_live);
    }
    match (before_shared_nvml, final_nvml) {
        (Some(b), Some(f)) => b.saturating_sub(f),
        _ => match (free_before, free_final) {
            (Some(fb), Some(ff)) => ff.saturating_sub(fb),
            _ => before_shared_bytes,
        },
    }
}

/// Resolve `cozy-llama`'s own VRAM footprint for legacy callers without an RPC snapshot.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn effective_llm_reclaim_bytes(
    nvml_pid_bytes: Option<u64>,
    tracked_te_bytes: u64,
) -> u64 {
    nvml_pid_bytes.unwrap_or(tracked_te_bytes)
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
#[cfg(target_os = "linux")]
fn parse_proc_stat_is_exited_or_zombie(stat: &str) -> bool {
    let Some(after_comm) = stat.rsplit_once(')').map(|(_, rest)| rest) else {
        return true;
    };
    matches!(
        after_comm.trim_start().as_bytes().first(),
        Some(b'Z' | b'X' | b'x') | None
    )
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
#[cfg(target_os = "linux")]
fn proc_pid_exited_or_zombie(proc_dir: &Path) -> bool {
    let Ok(stat) = fs::read_to_string(proc_dir.join("stat")) else {
        return true;
    };
    parse_proc_stat_is_exited_or_zombie(&stat)
}

/// Safely terminate a detached shared `cozy-llama` process by PID (verifying `/proc/{pid}/comm`
/// and `/proc/{pid}/cmdline` on Linux so a recycled PID or sibling GPU daemon can never be killed)
/// and unlink its stale IPC socket only under `SharedDaemonSpawnLock` after confirming no live
/// daemon is listening. On Windows, verifies the target image name via `tasklist` before
/// terminating the process tree via `taskkill /PID <pid> /F /T`.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn terminate_shared_daemon_pid(pid: u32, endpoint: Option<&Path>) -> bool {
    if pid == 0 || pid == std::process::id() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let proc_dir = PathBuf::from(format!("/proc/{pid}"));
        let Ok(comm) = fs::read_to_string(proc_dir.join("comm")) else {
            // Never unlink `endpoint` when `/proc/{pid}/comm` cannot be read: a dead/stale PID
            // must not delete a sibling's live socket.
            return false;
        };
        let comm_trim = comm.trim();
        if !comm_trim.starts_with("cozy-llama") && !comm_trim.starts_with("cozy-llm") {
            return false;
        }
        if let Some(ep) = endpoint {
            let Ok(cmdline_bytes) = fs::read(proc_dir.join("cmdline")) else {
                return false;
            };
            let cmdline = String::from_utf8_lossy(&cmdline_bytes);
            let ep_str = ep.to_string_lossy();
            if ep_str.is_empty() || !cmdline.contains(ep_str.as_ref()) {
                return false;
            }
        }
        let pid_str = pid.to_string();
        let _ = ProcessCommand::new("kill")
            .args(["-TERM", &pid_str])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let deadline = Instant::now() + Duration::from_secs(2);
        while !proc_pid_exited_or_zombie(&proc_dir) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(25));
        }
        if !proc_pid_exited_or_zombie(&proc_dir) {
            let _ = ProcessCommand::new("kill")
                .args(["-KILL", &pid_str])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            let kill_deadline = Instant::now() + Duration::from_millis(500);
            while !proc_pid_exited_or_zombie(&proc_dir) && Instant::now() < kill_deadline {
                std::thread::sleep(Duration::from_millis(25));
            }
        }
        let exited = proc_pid_exited_or_zombie(&proc_dir);
        if exited && let Some(ep) = endpoint {
            let lock_path = ep.with_extension("lock");
            if let Ok(_lock) = SharedDaemonSpawnLock::acquire(&lock_path, Duration::from_secs(2))
                && connect_local_stream(ep).is_err()
            {
                let _ = fs::remove_file(ep);
            }
        }
        exited
    }
    #[cfg(windows)]
    {
        let _ = endpoint;
        // Safe Win32 termination (zero unsafe): verify via `tasklist` that `pid` is actually a
        // `cozy-llama`/`cozy-llm` process (matching Linux `/proc/{pid}/comm`) so a recycled PID
        // can never be killed. Fail closed on any spawn error, non-zero exit, or non-matching row.
        let Ok(out) = ProcessCommand::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .stdin(Stdio::null())
            .output()
        else {
            return false;
        };
        if !out.status.success() {
            return false;
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        if !parse_windows_tasklist_pid_matches_cozy_llama(&stdout, pid) {
            return false;
        }
        ProcessCommand::new("taskkill")
            .args(["/PID", &pid.to_string(), "/F", "/T"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = (pid, endpoint);
        false
    }
}

/// Decide whether idle `cozy-llama` VRAM must be reclaimed immediately after prompt encoding
/// completes (`LlmClientCheckout::drop`):
///
/// Reclaims when `full_required_headroom > 0` AND EITHER:
/// 1. `full_required_headroom + te_vram_bytes > total_vram_bytes - MIN_DRIVER_OVERHEAD_BYTES`
///    (the full DiT peak + safety headroom and resident TE cannot both fit comfortably on this
///    GPU, e.g. MOSS-Image 19.8 GiB + Qwen3.5-9B 9.5 GiB on 24 GiB, even if the DiT was already
///    warm on GPU before TE ran), OR
/// 2. `live_free_bytes + incoming_live_vmm_bytes < full_required_headroom`
///    (even counting whatever VMM weight pages of the incoming DiT remain resident after TE
///    allocation, live free VRAM cannot satisfy `full_required_headroom`).
///
/// Keeps the TE resident whenever BOTH checks pass (e.g. 8 GiB DiT + 4 GiB TE on 24 GiB, or
/// 20 GiB DiT + 9.5 GiB TE on 80 GiB H100).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn should_reclaim_te_after_encode(
    full_required_headroom: u64,
    te_vram_bytes: u64,
    total_vram_bytes: u64,
    live_free_bytes: Option<u64>,
    incoming_live_vmm_bytes: u64,
) -> bool {
    if full_required_headroom == 0 {
        return false;
    }
    if total_vram_bytes > 0 && te_vram_bytes > 0 {
        let usable_vram =
            total_vram_bytes.saturating_sub(crate::server::MIN_DRIVER_OVERHEAD_BYTES);
        if full_required_headroom.saturating_add(te_vram_bytes) > usable_vram {
            return true;
        }
    }
    if let Some(live_free) = live_free_bytes
        && live_free.saturating_add(incoming_live_vmm_bytes) < full_required_headroom
    {
        return true;
    }
    false
}

/// Host callback implemented by `server.rs` (`NodeDaemonState` + `GpuMemoryAuthority`) so
/// [`SharedLlmClientCache`] can trim registered ephemeral pools and demote idle sibling GPU
/// constructions to host RAM before demoting the incoming construction's own VMM weight pages.
pub trait PreLlmVramHost: Send + Sync {
    /// Trim idle registered ephemeral pools (cuDNN/graph/VMM scratch/shared VAE) on `device`.
    fn trim_ephemeral_pools(&self, device: i32) -> u64;
    /// Demote idle GPU-resident sibling models on `device` (excluding the active/protected
    /// construction and any active-leased model) in LRU order until `should_stop()` returns `true`.
    fn demote_idle_siblings_until(&self, device: i32, should_stop: &dyn Fn() -> bool) -> usize;
}

/// Summary of actions taken by [`relieve_vram_for_llm_load_with`] prior to invoking `cozy-llama`.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PreLlmReliefStats {
    pub free_before_bytes: u64,
    pub free_after_bytes: u64,
    pub ephemera_freed_bytes: u64,
    pub siblings_demoted: usize,
    pub incoming_vmm_freed_bytes: u64,
    pub device_idle_freed_bytes: u64,
    pub tiers_executed: u8,
}

/// Minimum live free VRAM (including soon-to-be-released old LLM VRAM) required to run partial
/// GPU offload without forcing unpinned incoming-DiT VMM eviction on low-RAM hosts (`4 GiB`).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) const MIN_PARTIAL_OFFLOAD_FREE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Decide whether Tier 3 (`demote_incoming_vmm`) should evict the active invoke's own warm VMM
/// weight pages prior to a `cozy-llama` load.
///
/// On low-RAM pods (e.g. 30 GiB RAM RTX 5090), evicting `14.1 GiB` of unpinned incoming DiT
/// weights gives ~0 s TE speedup when `>= 16 GiB` VRAM is already free for partial offload while
/// forcing `+14.25 s` of slow TensorFS/disk refills across denoise steps. Tier 3 runs ONLY when:
/// - there are no *unpinned* resident incoming VMM weight pages to lose
///   (`unpinned_incoming_vmm_bytes == 0`, including when all resident pages ALREADY have pinned
///   host-RAM backing on Invoke #2+!), OR
/// - the host has sufficient live pinned host-RAM admission for the unpinned delta + global pinned
///   budget capacity to back the evicted pages via `#4384`'s fast D2H pinned capture
///   (`pinned_backing_available == true`), OR
/// - effective free VRAM after Tier 1/2 is critically too low even for partial offload
///   (`effective_free_bytes < max(MIN_PARTIAL_OFFLOAD_FREE_BYTES, needed_llm_bytes / 4)`).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
#[inline]
pub(crate) fn should_demote_incoming_vmm_for_llm(
    effective_free_bytes: u64,
    needed_llm_bytes: u64,
    unpinned_incoming_vmm_bytes: u64,
    pinned_backing_available: bool,
) -> bool {
    if unpinned_incoming_vmm_bytes == 0 || pinned_backing_available {
        return true;
    }
    let critical_floor = MIN_PARTIAL_OFFLOAD_FREE_BYTES.max(needed_llm_bytes / 4);
    effective_free_bytes < critical_floor
}

/// Execute the ordered 4-tier pre-LLM VRAM relief ladder when live free VRAM (plus any VRAM
/// `cozy-llama` is guaranteed to release when replacing a different loaded construction) is below
/// `needed_llm_bytes`:
/// 1. Trim incoming ephemera + registered ephemeral pools (`0` weight demotion).
/// 2. Demote idle sibling GPU models to host RAM in LRU order (stopping early once sufficient).
/// 3. Demote incoming construction's own VMM weight pages to host RAM (`reclaim_own_vmm_weights`,
///    preserving exact VA reservations, host-RAM backing, and captured CUDA graphs) — gated by
///    `allow_incoming_vmm_eviction(effective_free_after_tier2)` so low-RAM pods never evict
///    unpinned incoming DiT weights when partial offload already has healthy VRAM headroom.
/// 4. Device-wide idle `varena` slab sweep (`reclaim_idle`) if free VRAM is still short (also
///    skipped when Tier 3 is gated off, because `varena::reclaim_idle` sweeps idle unpinned
///    weight regions as well).
///
/// Stops immediately at the first tier where `live_free + will_release_llm_bytes >= needed_llm_bytes`.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn relieve_vram_for_llm_load_gated(
    needed_llm_bytes: u64,
    will_release_llm_bytes: u64,
    query_free: impl Fn() -> Option<u64>,
    mut trim_ephemera: impl FnMut() -> u64,
    mut demote_idle_siblings: impl FnMut(&dyn Fn() -> bool) -> usize,
    allow_incoming_vmm_eviction: impl FnOnce(u64) -> bool,
    mut demote_incoming_vmm: impl FnMut() -> u64,
    mut reclaim_device_idle: impl FnMut() -> u64,
) -> PreLlmReliefStats {
    let mut stats = PreLlmReliefStats::default();
    let Some(free0) = query_free() else {
        return stats;
    };
    stats.free_before_bytes = free0;
    stats.free_after_bytes = free0;
    if needed_llm_bytes == 0 || free0.saturating_add(will_release_llm_bytes) >= needed_llm_bytes {
        return stats;
    }

    let has_enough = |free_now: u64| free_now.saturating_add(will_release_llm_bytes) >= needed_llm_bytes;

    // Tier 1: Ephemera only (scratch slabs, cuDNN scratch, CUDA graph mempool, idle pools).
    stats.tiers_executed = 1;
    stats.ephemera_freed_bytes = trim_ephemera();
    if let Some(f) = query_free() {
        stats.free_after_bytes = f;
        if has_enough(f) {
            return stats;
        }
    }

    // Tier 2: Idle sibling GPU models -> Host RAM (LRU, stopping as soon as headroom is met).
    stats.tiers_executed = 2;
    let should_stop = || query_free().is_some_and(has_enough);
    stats.siblings_demoted = demote_idle_siblings(&should_stop);
    let free_after_t2 = if let Some(f) = query_free() {
        stats.free_after_bytes = f;
        if has_enough(f) {
            return stats;
        }
        f
    } else {
        stats.free_after_bytes
    };

    // Gate Tier 3 (and Tier 4 device-wide idle weight sweep) when evicting unpinned incoming DiT
    // weights would force slow disk refills without helping partial-offload TE latency.
    if !allow_incoming_vmm_eviction(free_after_t2.saturating_add(will_release_llm_bytes)) {
        return stats;
    }

    // Tier 3: Incoming construction's own VMM weight pages -> Host RAM (stable VAs kept intact).
    stats.tiers_executed = 3;
    stats.incoming_vmm_freed_bytes = demote_incoming_vmm();
    if let Some(f) = query_free() {
        stats.free_after_bytes = f;
        if has_enough(f) {
            return stats;
        }
    }

    // Tier 4: Device-wide idle `varena` working slab sweep.
    stats.tiers_executed = 4;
    stats.device_idle_freed_bytes = reclaim_device_idle();
    if let Some(f) = query_free() {
        stats.free_after_bytes = f;
    }
    stats
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn relieve_vram_for_llm_load_with(
    needed_llm_bytes: u64,
    will_release_llm_bytes: u64,
    query_free: impl Fn() -> Option<u64>,
    trim_ephemera: impl FnMut() -> u64,
    demote_idle_siblings: impl FnMut(&dyn Fn() -> bool) -> usize,
    demote_incoming_vmm: impl FnMut() -> u64,
    reclaim_device_idle: impl FnMut() -> u64,
) -> PreLlmReliefStats {
    relieve_vram_for_llm_load_gated(
        needed_llm_bytes,
        will_release_llm_bytes,
        query_free,
        trim_ephemera,
        demote_idle_siblings,
        |_| true,
        demote_incoming_vmm,
        reclaim_device_idle,
    )
}

/// Per-invoke opportunistic TE placement context armed by `server.rs::on_invoke` on `dit_gpu`'s
/// [`SharedLlmClientCache`] and cleared automatically on `PostTeHeadroomGuard::drop`.
#[derive(Clone)]
pub struct TeInvokeRouteContext {
    pub dit_gpu: i32,
    pub active_dit_gpus: Vec<i32>,
    pub dit_required_vram_bytes: u64,
    pub dit_warm_vram_bytes: u64,
    pub request_id: String,
    pub router: Arc<crate::te_placement::TePlacementRouter>,
}

/// Extract a TensorFS checkpoint manifest digest (`sha256:<hex>`) from a snapshot path or
/// inline digest string, if present.
pub(crate) fn extract_checkpoint_digest(path: &Path) -> Option<String> {
    if let Some(s) = path.to_str() {
        let trimmed = s.trim();
        if trimmed.starts_with("sha256:") {
            return Some(trimmed.to_owned());
        }
    }
    path.file_name()
        .and_then(|n| n.to_str())
        .map(str::trim)
        .filter(|name| name.starts_with("sha256:"))
        .map(str::to_owned)
}

/// Metadata for one text encoder known to be resident inside `cozy-llama` (tracks multi-TE LRU
/// `--max-loaded 8` residency so switching back to an earlier still-resident TE does not falsely
/// fail `has_loaded_text_encoder` and wipe all warm TEs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WarmLoadedTeEntry {
    pub(crate) snapshot: PathBuf,
    pub(crate) component: Option<String>,
    pub(crate) weights_fingerprint: Option<String>,
}

impl WarmLoadedTeEntry {
    fn matches(
        &self,
        snapshot: &Path,
        component: &str,
        weights_fingerprint: Option<&str>,
    ) -> bool {
        if let Some(fp) = weights_fingerprint
            && !fp.is_empty()
            && self.weights_fingerprint.as_deref() == Some(fp)
        {
            return true;
        }
        let norm_comp = (!component.is_empty()).then_some(component);
        self.snapshot.as_path() == snapshot && self.component.as_deref() == norm_comp
    }
}

#[derive(Clone)]
pub struct SharedLlmClientCache {
    pub(crate) slot: Arc<Mutex<Option<CozyLlamaClient>>>,
    /// LRU-ordered (oldest at index 0, MRU at back) text encoders known to be resident in the
    /// backing `cozy-llama` daemon (bounded by `multi_te_max_loaded` / `loaded_constructions`).
    pub(crate) warm_resident_tes: Arc<Mutex<Vec<WarmLoadedTeEntry>>>,
    /// Number of active in-flight text-encoding RPCs or background prewarms (>0 blocks donor reclaim).
    pub(crate) in_flight: Arc<AtomicU32>,
    /// Condvar notified whenever `in_flight` transitions back to `0` (used by
    /// `TePlacementRouter::reclaim_gpu` to drain only the in-flight TE RPC without polling).
    pub(crate) idle_condvar: Arc<(Mutex<()>, Condvar)>,
    pub(crate) child_pid: Arc<AtomicU32>,
    pub(crate) shared_daemon: Arc<Mutex<Option<(PathBuf, u32)>>>,
    pub(crate) reclaim_device: Arc<AtomicI32>,
    pub(crate) vram_budget_bytes: Arc<AtomicU64>,
    /// Last reported VRAM bytes of the TE resident inside `cozy-llama` (`0` when unloaded).
    pub(crate) loaded_vram_bytes: Arc<AtomicU64>,
    /// Last reported host RAM bytes (`VmRSS` / `VmHWM`) of `cozy-llama` from RPC snapshot.
    pub(crate) live_host_ram_bytes: Arc<AtomicU64>,
    /// Most recent authoritative [`LlmMemorySnapshot`] received from `cozy-llama` via RPC.
    pub(crate) last_memory_snapshot: Arc<Mutex<Option<LlmMemorySnapshot>>>,
    /// Continuous post-text-encode full un-discounted VRAM headroom target (bytes) set by the
    /// active invoke across ALL GPU sizes (zero `<= 40 GiB` magic cliffs).
    pub(crate) required_post_te_headroom_bytes: Arc<AtomicU64>,
    /// Weak handles to the active invoke's warm [`strassen::engine::Engine`]s so
    /// `LlmClientCheckout::drop` can query live post-TE resident VMM weight bytes after TE
    /// allocation (accounting for any `varena` pages evicted during prompt encoding) AND
    /// [`Self::ensure_vram_for_llm_load`] can trim ephemera / demote VMM weight pages to host RAM
    /// before `cozy-llama` loads a large PE/TE that cannot coexist with the warm DiT.
    pub(crate) incoming_engines: Arc<Mutex<Vec<Weak<strassen::engine::Engine>>>>,
    /// Optional per-invoke host callback for Tier-1 ephemeral pool trimming and Tier-2 idle sibling
    /// demotion before `cozy-llama` loads a model under tight live VRAM.
    pub(crate) pre_llm_vram_host: Arc<Mutex<Option<Arc<dyn PreLlmVramHost>>>>,
    /// Persistent daemon-level fallback [`PreLlmVramHost`] wired onto every per-GPU cache owned by
    /// `NodeDaemonState` (never cleared by `clear_post_te_headroom_context`), so idle peer GPUs
    /// hosting an unleased warm DiT cleanly trim ephemera / demote idle DiTs before loading a TE.
    pub(crate) default_pre_llm_vram_host: Arc<Mutex<Option<Arc<dyn PreLlmVramHost>>>>,
    /// Optional per-invoke intra-node multi-GPU TE placement routing context.
    pub(crate) te_invoke_route: Arc<Mutex<Option<TeInvokeRouteContext>>>,
    /// Optional process-wide pipelined `PreEncodeText` cache (wired by `NodeDaemonState`,
    /// bypassed in 1 atomic load when empty or unset).
    pub(crate) pre_encode_cache: Arc<Mutex<Option<Arc<crate::pre_encode::PreEncodeCache>>>>,
}

/// RAII guard returned by [`SharedLlmClientCache::register_incoming_engine_scoped`] that removes
/// the registered [`strassen::engine::Engine`] from `incoming_engines` on drop when this guard
/// performed the insertion.
pub struct IncomingEngineGuard {
    cache: SharedLlmClientCache,
    engine: Arc<strassen::engine::Engine>,
    inserted: bool,
}

impl Drop for IncomingEngineGuard {
    fn drop(&mut self) {
        if self.inserted {
            self.cache.unregister_incoming_engine(&self.engine);
        }
    }
}

impl Default for SharedLlmClientCache {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedLlmClientCache {
    pub fn new() -> Self {
        Self {
            slot: Arc::new(Mutex::new(None)),
            warm_resident_tes: Arc::new(Mutex::new(Vec::new())),
            in_flight: Arc::new(AtomicU32::new(0)),
            idle_condvar: Arc::new((Mutex::new(()), Condvar::new())),
            child_pid: Arc::new(AtomicU32::new(0)),
            shared_daemon: Arc::new(Mutex::new(None)),
            reclaim_device: Arc::new(AtomicI32::new(-1)),
            vram_budget_bytes: Arc::new(AtomicU64::new(0)),
            loaded_vram_bytes: Arc::new(AtomicU64::new(0)),
            live_host_ram_bytes: Arc::new(AtomicU64::new(0)),
            last_memory_snapshot: Arc::new(Mutex::new(None)),
            required_post_te_headroom_bytes: Arc::new(AtomicU64::new(0)),
            incoming_engines: Arc::new(Mutex::new(Vec::new())),
            pre_llm_vram_host: Arc::new(Mutex::new(None)),
            default_pre_llm_vram_host: Arc::new(Mutex::new(None)),
            te_invoke_route: Arc::new(Mutex::new(None)),
            pre_encode_cache: Arc::new(Mutex::new(None)),
        }
    }

    /// Return the checkpoint digest (`sha256:<hex>`) currently loaded in the cached `cozy-llama`
    /// client, if any, without blocking an in-flight RPC (`try_lock`).
    pub fn loaded_snapshot_digest(&self) -> Option<String> {
        let guard = self.slot.try_lock().ok()?;
        let client = guard.as_ref()?;
        if !client.loaded {
            return None;
        }
        let path = client.loaded_snapshot.as_deref()?;
        extract_checkpoint_digest(path)
    }

    /// Record the GPU ordinal and total VRAM budget for continuous headroom tracking.
    pub fn set_gpu_vram_context(&self, device: i32, total_vram_bytes: u64) {
        self.reclaim_device.store(device, Ordering::Release);
        self.vram_budget_bytes
            .store(total_vram_bytes, Ordering::Release);
    }

    /// Set the continuous free-VRAM headroom target required after text encoding completes
    /// (`0` disables automatic post-TE reclaim). Identical across all GPUs (12 GB – 192 GB).
    pub fn set_required_post_te_headroom_bytes(&self, required_bytes: u64) {
        self.required_post_te_headroom_bytes
            .store(required_bytes, Ordering::Release);
    }

    /// Arm post-text-encode continuous headroom evaluation with the incoming invoke's full
    /// un-discounted headroom target, effective GPU VRAM capacity, and warm `Engine` handles.
    pub fn set_post_te_headroom_context(
        &self,
        full_required_bytes: u64,
        total_vram_bytes: u64,
        incoming_engines: Vec<Arc<strassen::engine::Engine>>,
    ) {
        self.required_post_te_headroom_bytes
            .store(full_required_bytes, Ordering::Release);
        if total_vram_bytes > 0 {
            self.vram_budget_bytes
                .store(total_vram_bytes, Ordering::Release);
        }
        *self
            .incoming_engines
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = incoming_engines
            .iter()
            .map(Arc::downgrade)
            .collect();
    }

    /// Register the active invoke's pre-LLM VRAM host hook (ephemeral pool trimming + idle
    /// sibling GPU->HostRAM demotion). Cleared automatically by [`Self::clear_post_te_headroom_context`].
    pub fn set_pre_llm_vram_host(&self, host: Option<Arc<dyn PreLlmVramHost>>) {
        *self
            .pre_llm_vram_host
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = host;
    }

    /// Register the persistent daemon-level fallback pre-LLM VRAM host hook (used when no
    /// per-invoke override is armed, e.g. when this GPU acts as an idle peer for opportunistic TE
    /// placement). Never cleared by [`Self::clear_post_te_headroom_context`].
    pub fn set_default_pre_llm_vram_host(&self, host: Option<Arc<dyn PreLlmVramHost>>) {
        *self
            .default_pre_llm_vram_host
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = host;
    }

    /// Return the active [`PreLlmVramHost`] (per-invoke override if set, else daemon default).
    #[cfg_attr(
        not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
        allow(dead_code)
    )]
    pub(crate) fn effective_pre_llm_vram_host(&self) -> Option<Arc<dyn PreLlmVramHost>> {
        self.pre_llm_vram_host
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .or_else(|| {
                self.default_pre_llm_vram_host
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
            })
    }

    /// Register an additional live incoming `Engine` (e.g. constructed lazily on a cold invoke
    /// after `relieve_vram_pressure_for_invoke` ran) so `LlmClientCheckout::drop` and
    /// `ensure_vram_for_llm_load` accurately account for its resident VMM + ephemeral VRAM.
    ///
    /// Returns `true` if `engine` was newly inserted, or `false` if it was already registered.
    pub fn register_incoming_engine(&self, engine: Arc<strassen::engine::Engine>) -> bool {
        let mut guard = self
            .incoming_engines
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut already_present = false;
        guard.retain(|weak| {
            let Some(existing) = weak.upgrade() else {
                return false;
            };
            if Arc::ptr_eq(&existing, &engine) {
                already_present = true;
            }
            true
        });
        if !already_present {
            guard.push(Arc::downgrade(&engine));
            return true;
        }
        false
    }

    /// Unregister a previously registered incoming `Engine` by pointer identity and prune dead
    /// weak handles.
    pub fn unregister_incoming_engine(&self, engine: &Arc<strassen::engine::Engine>) {
        let mut guard = self
            .incoming_engines
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.retain(|weak| {
            let Some(existing) = weak.upgrade() else {
                return false;
            };
            !Arc::ptr_eq(&existing, engine)
        });
    }

    /// Register `engine` for the lifetime of the returned RAII [`IncomingEngineGuard`].
    ///
    /// If `engine` was newly inserted by this call, dropping the guard automatically unregisters
    /// it; if an outer scope (such as `PostTeHeadroomGuard`) already registered it, that outer
    /// scope retains cleanup ownership.
    #[must_use = "keep the IncomingEngineGuard alive across cozy-llama calls"]
    pub fn register_incoming_engine_scoped(
        &self,
        engine: Arc<strassen::engine::Engine>,
    ) -> IncomingEngineGuard {
        let inserted = self.register_incoming_engine(Arc::clone(&engine));
        IncomingEngineGuard {
            cache: self.clone(),
            engine,
            inserted,
        }
    }

    #[cfg(test)]
    pub(crate) fn incoming_engine_count(&self) -> usize {
        let mut guard = self
            .incoming_engines
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.retain(|weak| weak.upgrade().is_some());
        guard.len()
    }

    /// Arm or disarm the per-invoke intra-node opportunistic TE placement routing context.
    /// Cleared automatically by [`Self::clear_post_te_headroom_context`].
    pub fn set_te_invoke_route(&self, route: Option<TeInvokeRouteContext>) {
        *self
            .te_invoke_route
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = route;
    }

    /// Attach or detach the daemon-wide pipelined [`crate::pre_encode::PreEncodeCache`].
    /// Never cleared by [`Self::clear_post_te_headroom_context`].
    pub fn set_pre_encode_cache(&self, cache: Option<Arc<crate::pre_encode::PreEncodeCache>>) {
        *self
            .pre_encode_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = cache;
    }

    /// Return the attached [`crate::pre_encode::PreEncodeCache`], if any.
    pub fn pre_encode_cache(&self) -> Option<Arc<crate::pre_encode::PreEncodeCache>> {
        self.pre_encode_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Block cleanly (zero polling) until all currently in-flight checkouts on this cache return.
    pub fn wait_until_idle(&self) {
        if self.in_flight.load(Ordering::Acquire) == 0 {
            return;
        }
        let (lock, cv) = &*self.idle_condvar;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.in_flight.load(Ordering::Acquire) > 0 {
            guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Return `true` when the cached `cozy-llama` client currently holds any loaded model
    /// (without blocking if contended).
    pub(crate) fn has_loaded_client(&self) -> bool {
        self.slot
            .try_lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(CozyLlamaClient::is_loaded))
            .unwrap_or(false)
    }

    /// Return the live OS PID of the managed child OR recorded detached shared `cozy-llama` daemon
    /// (`0` when neither is known).
    #[cfg_attr(
        not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
        allow(dead_code)
    )]
    pub(crate) fn active_or_shared_pid(&self) -> u32 {
        let active = self.child_pid.load(Ordering::Acquire);
        if active != 0 {
            return active;
        }
        self.shared_daemon
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |(_, pid)| *pid)
    }

    /// Update the LRU list of text encoders known to be GPU-resident inside `cozy-llama`.
    pub(crate) fn record_warm_resident_te(
        &self,
        entry: Option<WarmLoadedTeEntry>,
        max_loaded: usize,
        snapshot: Option<&LlmMemorySnapshot>,
    ) {
        let mut tes = self
            .warm_resident_tes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if snapshot.is_some_and(|s| s.loaded_constructions == 0) {
            tes.clear();
            return;
        }
        if let Some(entry) = entry {
            if max_loaded <= 1 {
                tes.clear();
                tes.push(entry);
            } else {
                let comp = entry.component.as_deref().unwrap_or("");
                let fp = entry.weights_fingerprint.as_deref();
                tes.retain(|existing| !existing.matches(&entry.snapshot, comp, fp));
                tes.push(entry);
                let cap = match snapshot.map(|s| s.loaded_constructions).filter(|&n| n > 0) {
                    Some(n) => max_loaded.min(n as usize),
                    None => max_loaded,
                };
                if tes.len() > cap {
                    let overflow = tes.len() - cap;
                    tes.drain(0..overflow);
                }
            }
        } else if max_loaded <= 1 {
            tes.clear();
        }
    }

    /// Return `true` when the cached `cozy-llama` client (or multi-TE LRU `--max-loaded 8`
    /// residency table) currently holds a GPU-loaded text encoder matching `(snapshot, component)`
    /// or `weights_fingerprint` (without blocking if contended).
    pub(crate) fn has_loaded_text_encoder(
        &self,
        snapshot: &Path,
        component: &str,
        weights_fingerprint: Option<&str>,
    ) -> bool {
        if let Ok(guard) = self.slot.try_lock()
            && let Some(client) = guard.as_ref()
            && client.loaded
        {
            if let Some(fp) = weights_fingerprint
                && !fp.is_empty()
                && client.loaded_weights_fingerprint.as_deref() == Some(fp)
            {
                return true;
            }
            let norm_comp = (!component.is_empty()).then_some(component);
            if client.loaded_snapshot.as_deref() == Some(snapshot)
                && client.loaded_component.as_deref() == norm_comp
            {
                return true;
            }
        }
        if self
            .last_memory_snapshot
            .try_lock()
            .ok()
            .and_then(|g| g.as_ref().map(|s| s.loaded_constructions))
            == Some(0)
        {
            return false;
        }
        let Ok(tes) = self.warm_resident_tes.try_lock() else {
            return false;
        };
        tes.iter()
            .any(|e| e.matches(snapshot, component, weights_fingerprint))
    }

    /// Disarm post-text-encode headroom context when the active invoke completes.
    pub fn clear_post_te_headroom_context(&self) {
        self.required_post_te_headroom_bytes
            .store(0, Ordering::Release);
        self.incoming_engines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        *self
            .pre_llm_vram_host
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        *self
            .te_invoke_route
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    fn incoming_live_vmm_bytes(&self, device: i32) -> u64 {
        let mut guard = self
            .incoming_engines
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut total = 0u64;
        guard.retain(|weak| {
            let Some(eng) = weak.upgrade() else {
                return false;
            };
            if eng.device_ordinal() == device {
                total = total
                    .saturating_add(eng.vmm_weight_vram_bytes())
                    .saturating_add(eng.ephemeral_vram_bytes());
            }
            true
        });
        total
    }

    /// Record an authoritative [`LlmMemorySnapshot`] received over RPC from `cozy-llama`.
    pub fn record_memory_snapshot(&self, snapshot: Option<LlmMemorySnapshot>) {
        if let Some(ref snap) = snapshot {
            if let Some(vram) = snap.authoritative_vram_bytes() {
                self.loaded_vram_bytes.store(vram, Ordering::Release);
            }
            let rss = snap.authoritative_host_ram_bytes();
            if rss > 0 {
                self.live_host_ram_bytes.store(rss, Ordering::Release);
            }
            let mut tes = self
                .warm_resident_tes
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if snap.loaded_constructions == 0 {
                tes.clear();
            } else if tes.len() > snap.loaded_constructions as usize {
                let overflow = tes.len() - snap.loaded_constructions as usize;
                tes.drain(0..overflow);
            }
        } else {
            self.warm_resident_tes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        }
        *self
            .last_memory_snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = snapshot;
    }

    /// Most recent authoritative [`LlmMemorySnapshot`] received from `cozy-llama`.
    pub fn last_memory_snapshot(&self) -> Option<LlmMemorySnapshot> {
        self.last_memory_snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Latest authoritative VRAM bytes held by `cozy-llama` (`0` when unloaded or absent).
    pub fn live_vram_bytes(&self) -> u64 {
        if let Some(snap) = self.last_memory_snapshot()
            && let Some(vram) = snap.authoritative_vram_bytes()
        {
            return vram;
        }
        self.loaded_vram_bytes.load(Ordering::Acquire)
    }

    /// Latest authoritative host RAM bytes held by `cozy-llama` (`0` when unknown).
    pub fn live_host_ram_bytes(&self) -> u64 {
        self.live_host_ram_bytes.load(Ordering::Acquire)
    }

    /// Non-spawning probe for an already-running shared `cozy-llama` daemon listening at
    /// `endpoint`. When found, arms [`Self::shared_daemon`] and records any authoritative
    /// [`LlmMemorySnapshot`] piggybacked on `Hello` so a fresh `cozy-runtime` session can
    /// immediately reclaim idle shared daemon VRAM.
    #[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    pub(crate) fn probe_shared_daemon_at_endpoint(
        &self,
        endpoint: &Path,
    ) -> Option<(PathBuf, u32)> {
        if self.in_flight.load(Ordering::Acquire) > 0 {
            return None;
        }
        let (pid, snap) = CozyLlamaClient::probe_shared_daemon_endpoint(endpoint)?;
        if self.in_flight.load(Ordering::Acquire) > 0 {
            return None;
        }
        let target = {
            let mut guard = self
                .shared_daemon
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.as_ref() {
                existing.clone()
            } else {
                let discovered = (endpoint.to_path_buf(), pid);
                *guard = Some(discovered.clone());
                discovered
            }
        };
        if snap.is_some() {
            self.record_memory_snapshot(snap);
        }
        Some(target)
    }

    /// Probe the deterministic on-disk shared `cozy-llama` daemon socket for `device` without
    /// spawning a new process.
    #[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    pub(crate) fn probe_shared_daemon_on_disk(&self, device: i32) -> Option<(PathBuf, u32)> {
        let endpoint = shared_daemon_probe_endpoint_for_device(device)?;
        self.probe_shared_daemon_at_endpoint(&endpoint)
    }

    /// Unload (and if `ggml-cuda`/`varena` still holds `> 1.5 GiB`, terminate) any idle
    /// `cozy-llama` daemon on `device` if `force` is true or its authoritative VRAM exceeds
    /// `threshold_bytes`.
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    pub fn reclaim_idle_if_above(&self, device: i32, threshold_bytes: u64, force: bool) -> u64 {
        if device < 0 || self.in_flight.load(Ordering::Acquire) > 0 {
            return 0;
        }
        let active_pid = self.child_pid.load(Ordering::Acquire);
        let mut shared_target = self
            .shared_daemon
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if active_pid == 0 && shared_target.is_none() {
            shared_target = self.probe_shared_daemon_on_disk(device);
        }
        let pid = if active_pid != 0 {
            active_pid
        } else {
            shared_target.as_ref().map_or(0, |(_, p)| *p)
        };
        if pid == 0 {
            return 0;
        }
        let before_rpc = self.last_memory_snapshot();
        let before_nvml = varena::nvml_process_used_bytes(device, pid);
        let free_before = varena::device_free_bytes(device);
        let tracked_te_bytes = self.loaded_vram_bytes.load(Ordering::Acquire);
        let before_bytes = effective_llm_reclaim_bytes_with_rpc(
            before_rpc.as_ref(),
            before_nvml,
            tracked_te_bytes,
        );
        if !force && before_bytes <= threshold_bytes {
            return 0;
        }

        let taken = {
            let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            if self.in_flight.load(Ordering::Acquire) > 0 {
                return 0;
            }
            let t = guard.take();
            if t.is_some() {
                self.child_pid.store(0, Ordering::Release);
            }
            t
        };

        let endpoint_opt = taken
            .as_ref()
            .and_then(|c| c.endpoint_path().map(Path::to_path_buf))
            .or_else(|| shared_target.as_ref().map(|(ep, _)| ep.clone()));

        if let Some(mut client) = taken {
            let pid = client.daemon_pid().unwrap_or(pid);
            let is_shared = client.is_shared_daemon();
            let was_loaded = client.is_loaded();
            let unload_res = client.unload_to_ram_with_snapshot();
            let (soft_ok, after_rpc) = match unload_res {
                Ok(snap) => {
                    self.record_memory_snapshot(snap.clone());
                    if snap.is_none() {
                        self.loaded_vram_bytes.store(0, Ordering::Release);
                    }
                    (true, snap)
                }
                Err(_) => (false, None),
            };
            let after_nvml = varena::nvml_process_used_bytes(device, pid);
            let free_after = varena::device_free_bytes(device);
            let already_empty_in_container = !was_loaded && after_nvml.is_none();
            if soft_ok
                && is_shared
                && (already_empty_in_container
                    || soft_unload_verified_freed_with_rpc(
                        after_rpc.as_ref(),
                        after_nvml,
                        free_before,
                        free_after,
                    ))
            {
                let mut restore = self.slot.lock().unwrap_or_else(|e| e.into_inner());
                if self.in_flight.load(Ordering::Acquire) == 0 && restore.is_none() {
                    self.child_pid.store(pid, Ordering::Release);
                    self.loaded_vram_bytes
                        .store(client.loaded_vram_bytes(), Ordering::Release);
                    *restore = Some(client);
                } else {
                    drop(restore);
                    drop(client);
                }
                if let Some(after_live) =
                    after_rpc.as_ref().and_then(LlmMemorySnapshot::authoritative_vram_bytes)
                {
                    return before_bytes.saturating_sub(after_live);
                }
                return match (before_nvml, after_nvml) {
                    (Some(b), Some(a)) => b.saturating_sub(a),
                    _ => match (free_before, free_after) {
                        (Some(fb), Some(fa)) => fa.saturating_sub(fb),
                        _ => 0,
                    },
                };
            }
            drop(client);
            if is_shared && self.in_flight.load(Ordering::Acquire) == 0 {
                terminate_shared_daemon_pid(pid, endpoint_opt.as_deref());
                let mut sg = self.shared_daemon.lock().unwrap_or_else(|e| e.into_inner());
                if sg.as_ref().is_some_and(|(_, p)| *p == pid) {
                    *sg = None;
                }
            }
            if !is_shared || self.in_flight.load(Ordering::Acquire) == 0 {
                self.loaded_vram_bytes.store(0, Ordering::Release);
                self.record_memory_snapshot(None);
            }
            let final_nvml = varena::nvml_process_used_bytes(device, pid);
            let free_final = varena::device_free_bytes(device);
            return match (before_nvml, final_nvml) {
                (Some(b), Some(f)) => b.saturating_sub(f),
                _ => match (free_before, free_final) {
                    (Some(fb), Some(ff)) => ff.saturating_sub(fb),
                    _ => before_bytes,
                },
            };
        }

        // Detached shared daemon path.
        let Some((ep, shared_pid)) = shared_target else {
            return 0;
        };
        if self.in_flight.load(Ordering::Acquire) > 0 {
            return 0;
        }
        let before_shared_nvml = if shared_pid == pid {
            before_nvml
        } else {
            varena::nvml_process_used_bytes(device, shared_pid)
        };
        let before_shared_bytes = effective_llm_reclaim_bytes_with_rpc(
            before_rpc.as_ref(),
            before_shared_nvml,
            tracked_te_bytes,
        );
        if !force && before_shared_bytes <= threshold_bytes {
            return 0;
        }
        let dev_spec = format!("cuda:{device}");
        let (soft_ok, after_rpc) =
            Self::unload_detached_shared_daemon_with_snapshot(&self.shared_daemon, &dev_spec);
        if soft_ok {
            self.record_memory_snapshot(after_rpc.clone());
            if after_rpc.is_none() {
                self.loaded_vram_bytes.store(0, Ordering::Release);
            }
        }
        let after_nvml = varena::nvml_process_used_bytes(device, shared_pid);
        let free_after = varena::device_free_bytes(device);
        let already_empty_in_container = tracked_te_bytes == 0 && after_nvml.is_none();
        let mut terminated = false;
        if (!soft_ok
            || (!already_empty_in_container
                && !soft_unload_verified_freed_with_rpc(
                    after_rpc.as_ref(),
                    after_nvml,
                    free_before,
                    free_after,
                )))
            && self.in_flight.load(Ordering::Acquire) == 0
        {
            terminated = terminate_shared_daemon_pid(shared_pid, Some(ep.as_path()));
            self.loaded_vram_bytes.store(0, Ordering::Release);
            self.record_memory_snapshot(None);
            let mut sg = self.shared_daemon.lock().unwrap_or_else(|e| e.into_inner());
            if sg.as_ref().is_some_and(|(_, p)| *p == shared_pid) {
                *sg = None;
            }
        }
        let final_nvml = varena::nvml_process_used_bytes(device, shared_pid);
        let free_final = varena::device_free_bytes(device);
        compute_detached_reclaim_freed_bytes(
            terminated,
            before_shared_bytes,
            after_rpc.as_ref(),
            before_shared_nvml,
            final_nvml,
            free_before,
            free_final,
        )
    }

    pub(crate) fn record_shared_daemon(
        shared_daemon: &Mutex<Option<(PathBuf, u32)>>,
        client: Option<&CozyLlamaClient>,
    ) {
        if let Some(c) = client
            && c.is_shared_daemon()
            && let Some(ep) = c.endpoint_path()
            && let Some(pid) = c.daemon_pid()
        {
            *shared_daemon.lock().unwrap_or_else(|e| e.into_inner()) = Some((ep.to_path_buf(), pid));
        }
    }

    pub fn is_in_flight(&self) -> bool {
        self.in_flight.load(Ordering::Acquire) > 0
    }

    #[cfg(test)]
    pub(crate) fn is_some(&self) -> bool {
        self.slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    #[cfg(test)]
    pub(crate) fn is_none(&self) -> bool {
        !self.is_some()
    }

    pub(crate) fn shared_daemon_target(&self) -> Option<(PathBuf, u32)> {
        self.shared_daemon
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    #[cfg(test)]
    pub(crate) fn set(&self, client: Option<CozyLlamaClient>) {
        Self::record_shared_daemon(&self.shared_daemon, client.as_ref());
        let pid = client
            .as_ref()
            .and_then(CozyLlamaClient::daemon_pid)
            .unwrap_or(0);
        let vram = client
            .as_ref()
            .map_or(0, CozyLlamaClient::loaded_vram_bytes);
        let snap = client
            .as_ref()
            .and_then(CozyLlamaClient::last_memory_snapshot)
            .cloned();
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let old = std::mem::replace(&mut *guard, client);
        self.child_pid.store(pid, Ordering::Release);
        self.loaded_vram_bytes.store(vram, Ordering::Release);
        drop(guard);
        drop(old);
        self.record_memory_snapshot(snap);
    }

    /// Close and return the cached IPC client while keeping any remembered shared-daemon
    /// `(endpoint, pid)` descriptor armed for `LlmSidecarVramDonor` so non-LLM peers can still
    /// reclaim shared daemon VRAM on demand.
    pub fn take(&self) -> Option<CozyLlamaClient> {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let taken = guard.take();
        Self::record_shared_daemon(&self.shared_daemon, taken.as_ref());
        self.child_pid.store(0, Ordering::Release);
        let took_private_child = taken.as_ref().is_some_and(|c| !c.is_shared_daemon());
        drop(guard);
        if took_private_child {
            self.loaded_vram_bytes.store(0, Ordering::Release);
            self.record_memory_snapshot(None);
        }
        taken
    }

    /// Close any cached IPC client AND terminate any remembered shared `cozy-llama` sidecar
    /// daemon when the owning `cozy-runtime` process / `NodeDaemon` itself is shutting down.
    ///
    /// Safe in unit tests: `terminate_shared_daemon_pid` refuses `pid == 0` and
    /// `pid == std::process::id()`, and verifies `/proc/{pid}/comm` + endpoint cmdline match.
    pub fn shutdown_and_terminate(&self) {
        drop(self.take());
        let shared_target = self
            .shared_daemon
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        self.loaded_vram_bytes.store(0, Ordering::Release);
        self.record_memory_snapshot(None);
        #[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
        if let Some((endpoint, pid)) = shared_target {
            let _ = terminate_shared_daemon_pid(pid, Some(endpoint.as_path()));
        }
        #[cfg(not(any(
            test,
            all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
        )))]
        let _ = shared_target;
    }

    /// Reconnect to the remembered detached shared daemon (if any) and synchronously unload its
    /// resident weights via `Map(Level::Ram)`, returning `(unload_ok, post_unload_snapshot)`.
    #[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    pub(crate) fn unload_detached_shared_daemon_with_snapshot(
        shared_daemon: &Mutex<Option<(PathBuf, u32)>>,
        device_spec: &str,
    ) -> (bool, Option<LlmMemorySnapshot>) {
        let target = shared_daemon
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let Some((endpoint, _pid)) = target else {
            return (false, None);
        };
        match CozyLlamaClient::unload_endpoint_to_ram_with_snapshot(&endpoint, device_spec) {
            Ok(snap) => (true, snap),
            Err(_) => {
                // Shared daemon already exited on idle timeout or socket disappeared: disarm.
                let mut guard = shared_daemon.lock().unwrap_or_else(|e| e.into_inner());
                if guard.as_ref().is_some_and(|(ep, _)| ep == &endpoint) {
                    *guard = None;
                }
                (false, None)
            }
        }
    }

    /// Reconnect to the remembered detached shared daemon (if any) and synchronously unload its
    /// resident weights via `Map(Level::Ram)`. Returns `true` if unload succeeded.
    #[cfg(test)]
    pub(crate) fn unload_detached_shared_daemon(
        shared_daemon: &Mutex<Option<(PathBuf, u32)>>,
        device_spec: &str,
    ) -> bool {
        Self::unload_detached_shared_daemon_with_snapshot(shared_daemon, device_spec).0
    }

    /// Run `f` with exclusive RAII checkout of the cached [`CozyLlamaClient`]. Sets `in_flight`
    /// strictly for the duration of `f`, restoring the client and clearing `in_flight` on every
    /// exit path (including errors and panics).
    pub fn with_checked_out<T>(&self, f: impl FnOnce(&mut Option<CozyLlamaClient>) -> T) -> T {
        let mut guard = self.checkout();
        f(guard.as_mut())
    }

    /// Run `f` with exclusive RAII checkout of the cached [`CozyLlamaClient`], first ensuring
    /// sufficient live GPU VRAM for `config` if `cozy-llama` will load a new model onto GPU
    /// (preventing `#4371`'s `initial_available_vram = free.min(cap)` from silently offloading
    /// large prompt expanders / text encoders onto CPU when a warm DiT/VAE still occupies VRAM).
    pub fn with_checked_out_for<T>(
        &self,
        config: &LlmClientConfig,
        f: impl FnOnce(&mut Option<CozyLlamaClient>) -> T,
    ) -> T {
        let mut guard = self.checkout();
        guard.multi_te_max_loaded = if config.is_multi_te_lru() {
            config.shared_daemon_max_loaded.unwrap_or(1).max(1) as usize
        } else {
            1
        };
        self.ensure_vram_for_llm_load(guard.as_mut().as_ref(), config);
        f(guard.as_mut())
    }

    /// Run `f` with exclusive RAII checkout of a [`CozyLlamaClient`], opportunistically routing
    /// heavy TE/PE RPCs onto an idle peer GPU via [`crate::te_placement::TePlacementRouter`] when
    /// armed by `server.rs::on_invoke` on a multi-GPU host.
    ///
    /// Zero-overhead fallback to `self` (`dit_gpu`) on single-GPU hosts, when
    /// `COZY_TE_PLACEMENT=colocated`, when `config.endpoint` is explicitly pinned, when co-locating
    /// does not thrash `dit_gpu`, or when all peer GPUs are busy running DiTs.
    pub fn with_checked_out_routed<T>(
        &self,
        config: &LlmClientConfig,
        f: impl FnOnce(&mut Option<CozyLlamaClient>, &LlmClientConfig) -> T,
    ) -> T {
        let route = self
            .te_invoke_route
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let Some(route) = route else {
            return self.with_checked_out_for(config, |slot| f(slot, config));
        };
        let te_vram = estimate_config_llm_weight_bytes(config)
            .map_or(0, |stored| required_llm_vram_bytes(stored, 0));
        let req = crate::te_placement::TePlacementRequest {
            dit_gpu: route.dit_gpu,
            active_dit_gpus: route.active_dit_gpus.clone(),
            dit_required_vram_bytes: route.dit_required_vram_bytes,
            dit_warm_vram_bytes: route.dit_warm_vram_bytes,
            te_estimated_vram_bytes: te_vram,
            te_model: crate::te_placement::TeModelKey::from_config(config),
            explicit_endpoint: config.endpoint.is_some(),
        };
        let grant = route.router.acquire_for_te_rpc(&req, &route.request_id);
        let decision = grant.decision();
        if !decision.is_offloaded() {
            let residency_policy = route
                .router
                .sidecar_residency_policy(route.dit_gpu, false);
            drop(grant);
            if config.shared_daemon
                && residency_policy.is_multi_te()
                && config.shared_daemon_max_vram_bytes.is_none()
                && config.shared_daemon_max_loaded.is_none()
            {
                let mut local_cfg = config.clone();
                local_cfg.shared_daemon_max_loaded = Some(residency_policy.max_loaded);
                local_cfg.shared_daemon_max_vram_bytes = residency_policy.max_vram_bytes;
                return self.with_checked_out_for(&local_cfg, |slot| f(slot, &local_cfg));
            }
            return self.with_checked_out_for(config, |slot| f(slot, config));
        }
        let te_gpu = decision.te_gpu;
        let Some(peer_cache) = route.router.llm_client_for_gpu(te_gpu) else {
            drop(grant);
            return self.with_checked_out_for(config, |slot| f(slot, config));
        };
        let peer_total_vram = route.router.total_vram_bytes(te_gpu);
        if peer_total_vram > 0 {
            peer_cache.set_gpu_vram_context(te_gpu, peer_total_vram);
        }
        let residency_policy = route.router.sidecar_residency_policy(te_gpu, true);
        let mut routed_cfg = config.clone();
        routed_cfg.devices = format!("cuda:{te_gpu}");
        if routed_cfg.shared_daemon
            && residency_policy.is_multi_te()
            && routed_cfg.shared_daemon_max_vram_bytes.is_none()
            && routed_cfg.shared_daemon_max_loaded.is_none()
        {
            routed_cfg.shared_daemon_max_loaded = Some(residency_policy.max_loaded);
            routed_cfg.shared_daemon_max_vram_bytes = residency_policy.max_vram_bytes;
        }
        tracing::info!(
            dit_gpu = route.dit_gpu,
            te_gpu,
            reason = ?decision.reason,
            construction = %routed_cfg.construction,
            te_vram_mib = te_vram >> 20,
            multi_te_max_loaded = routed_cfg.shared_daemon_max_loaded.unwrap_or(1),
            multi_te_max_vram_mib = routed_cfg.shared_daemon_max_vram_bytes.map_or(0, |b| b >> 20),
            "opportunistic intra-node TE placement: routing cozy-llama RPC to idle peer GPU"
        );
        // Panic-safe RAII recorder: declared AFTER `grant` so it drops BEFORE `grant` on every
        // exit path (normal return, `Err`, or panic/unwind), ensuring `TePlacementRouter` never
        // misses a loaded or spawned `cozy-llama` sidecar on `te_gpu` during reclaim.
        struct RecordPeerTeOnExit<'a> {
            grant: &'a crate::te_placement::TeRpcGrant,
            peer_cache: &'a SharedLlmClientCache,
        }
        impl Drop for RecordPeerTeOnExit<'_> {
            fn drop(&mut self) {
                if self.peer_cache.has_loaded_client()
                    || self.peer_cache.live_vram_bytes() > 0
                    || self.peer_cache.shared_daemon_target().is_some()
                {
                    self.grant.record_post_rpc_state(
                        self.peer_cache.live_vram_bytes(),
                        self.peer_cache.last_memory_snapshot(),
                    );
                }
            }
        }
        let _record_guard = RecordPeerTeOnExit {
            grant: &grant,
            peer_cache: &peer_cache,
        };
        peer_cache.with_checked_out_for(&routed_cfg, |slot| f(slot, &routed_cfg))
    }

    /// Extract BF16 hidden states for `(config, query)`, checking [`crate::pre_encode::PreEncodeCache`]
    /// FIRST for a 0 ms pipelined hit (or awaiting an in-flight single-flight pre-encode) before
    /// falling back to [`Self::with_checked_out_routed`] -> [`CozyLlamaClient::extract_reusing`].
    ///
    /// Single-GPU hosts and non-pipelined runs bypass key hashing in a single atomic load
    /// (`PreEncodeCache::is_empty()`).
    pub fn extract_hidden_states_routed(
        &self,
        config: &LlmClientConfig,
        query: &LlmHiddenStateQuery,
    ) -> Result<ExtractedHiddenStates> {
        if let Some(cache) = self.pre_encode_cache()
            && !cache.is_empty()
        {
            let key = crate::pre_encode::PreEncodeKey::from_llm_query(config, query);
            match cache.take_or_await(key, config.cancel_flag.0.as_deref()) {
                crate::pre_encode::PreEncodeTakeOutcome::Hit(hs) => {
                    if let Some(expected) = query.expected_hidden_dim
                        && hs.hidden_dim != expected
                    {
                        return Err(Error::Config(format!(
                            "pre-encoded hidden_states hidden_dim ({}) != expected ({expected})",
                            hs.hidden_dim
                        )));
                    }
                    tracing::info!(
                        key = %key,
                        seq_len = hs.seq_len,
                        hidden_dim = hs.hidden_dim,
                        bytes = hs.hidden_states_bf16.len(),
                        "PreEncodeCache hit: 0 ms hidden-state reuse; skipping TE RPC"
                    );
                    return Ok(hs);
                }
                crate::pre_encode::PreEncodeTakeOutcome::Cancelled => {
                    return Err(Error::Cancelled);
                }
                crate::pre_encode::PreEncodeTakeOutcome::Miss => {}
            }
        }
        self.with_checked_out_routed(config, |c, cfg| {
            CozyLlamaClient::extract_reusing(c, cfg, query)
        })
    }

    /// Ensure GPU VRAM has room for `config` before `cozy-llama` loads it. No-op when:
    /// - the requested model (or same `weights_fingerprint`) is already loaded in `cozy-llama`,
    /// - `live_free + will_release_old_llm >= required_llm_vram_bytes`, or
    /// - running on CPU / non-CUDA builds.
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    fn ensure_vram_for_llm_load(
        &self,
        cached_client: Option<&CozyLlamaClient>,
        config: &LlmClientConfig,
    ) {
        let (needs_load, will_release_old) = client_needs_gpu_load(cached_client, config);
        if !needs_load {
            return;
        }
        let Some(dev) =
            resolve_pre_llm_cuda_device(&config.devices, self.reclaim_device.load(Ordering::Acquire))
        else {
            return;
        };
        let Some(stored_bytes) = estimate_config_llm_weight_bytes(config) else {
            return;
        };
        let total_vram = self.vram_budget_bytes.load(Ordering::Acquire);
        let needed_llm_bytes = required_llm_vram_bytes(stored_bytes, total_vram);
        if needed_llm_bytes == 0 {
            return;
        }

        let llm_rpc_snap = cached_client
            .and_then(CozyLlamaClient::last_memory_snapshot)
            .cloned()
            .or_else(|| self.last_memory_snapshot());
        let llm_pid = cached_client
            .and_then(CozyLlamaClient::daemon_pid)
            .unwrap_or_else(|| self.active_or_shared_pid());
        let llm_nvml = (llm_pid != 0)
            .then(|| varena::nvml_process_used_bytes(dev, llm_pid))
            .flatten();
        let will_release_llm_bytes = if will_release_old {
            releasable_llm_vram_credit_bytes(true, dev, llm_rpc_snap.as_ref(), llm_nvml)
        } else if config.is_multi_te_lru()
            && cached_client.is_some_and(CozyLlamaClient::is_shared_daemon)
        {
            let resident_credit =
                releasable_llm_vram_credit_bytes(true, dev, llm_rpc_snap.as_ref(), llm_nvml);
            multi_te_expected_lru_eviction_credit(
                resident_credit,
                needed_llm_bytes,
                config.shared_daemon_max_vram_bytes,
            )
        } else {
            0
        };

        let cu_rt = strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device(dev, 0).ok();
        let query_free = || -> Option<u64> {
            if let Some(ref rt) = cu_rt
                && let Ok((free, _)) = rt.driver_arc().mem_info()
            {
                return Some(free as u64);
            }
            varena::device_free_bytes(dev)
        };

        let incoming_engines: Vec<Arc<strassen::engine::Engine>> = {
            let mut guard = self
                .incoming_engines
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut live = Vec::with_capacity(guard.len());
            guard.retain(|weak| {
                if let Some(eng) = weak.upgrade() {
                    if eng.device_ordinal() == dev {
                        live.push(eng);
                    }
                    true
                } else {
                    false
                }
            });
            live
        };
        let vram_host = self.effective_pre_llm_vram_host();

        let total_incoming_vmm_bytes: u64 = incoming_engines
            .iter()
            .fold(0u64, |acc, eng| acc.saturating_add(eng.vmm_weight_vram_bytes()));
        let unpinned_incoming_vmm_bytes: u64 = incoming_engines.iter().fold(0u64, |acc, eng| {
            acc.saturating_add(eng.unpinned_vmm_weight_vram_bytes())
        });
        let pinned_backing_available = unpinned_incoming_vmm_bytes == 0
            || (usize::try_from(unpinned_incoming_vmm_bytes)
                .is_ok_and(strassen::internal::weights::live_host_admission_allows_pin)
                && usize::try_from(total_incoming_vmm_bytes).is_ok_and(|total| {
                    strassen::internal::weights::global_pinned_host_budget().limit_bytes() >= total
                }));

        let stats = relieve_vram_for_llm_load_gated(
            needed_llm_bytes,
            will_release_llm_bytes,
            &query_free,
            || {
                let mut freed = 0u64;
                for eng in &incoming_engines {
                    freed = freed.saturating_add(eng.release_ephemeral_buffers_reporting());
                    let _ = eng.trim_device_graph_mempool();
                    let _ = eng.release_cudnn_scratch();
                }
                strassen::internal::cuda_ffi::release_loaded_cudnn_scratch(dev);
                if let Some(ref rt) = cu_rt {
                    let _ = rt.driver_arc().device_graph_mem_trim(dev);
                }
                if let Some(ref host) = vram_host {
                    freed = freed.saturating_add(host.trim_ephemeral_pools(dev));
                }
                freed
            },
            |should_stop| match vram_host {
                Some(ref host) => host.demote_idle_siblings_until(dev, should_stop),
                None => 0,
            },
            |effective_free| {
                let allow = should_demote_incoming_vmm_for_llm(
                    effective_free,
                    needed_llm_bytes,
                    unpinned_incoming_vmm_bytes,
                    pinned_backing_available,
                );
                if !allow {
                    tracing::info!(
                        device = dev,
                        construction = %config.construction,
                        effective_free_mib = effective_free >> 20,
                        needed_llm_mib = needed_llm_bytes >> 20,
                        total_incoming_vmm_mib = total_incoming_vmm_bytes >> 20,
                        unpinned_incoming_vmm_mib = unpinned_incoming_vmm_bytes >> 20,
                        "skipping Tier-3 unpinned incoming-DiT eviction on low-RAM host (partial-offload headroom sufficient)"
                    );
                }
                allow
            },
            || {
                let mut freed = 0u64;
                for eng in &incoming_engines {
                    freed = freed.saturating_add(eng.reclaim_own_vmm_weights() as u64);
                }
                freed
            },
            || strassen::internal::alloc::reclaim_idle(dev, true).unwrap_or(0) as u64,
        );

        if stats.tiers_executed > 0 {
            tracing::info!(
                device = dev,
                construction = %config.construction,
                stored_llm_mib = stored_bytes >> 20,
                needed_llm_mib = needed_llm_bytes >> 20,
                will_release_llm_mib = will_release_llm_bytes >> 20,
                free_before_mib = stats.free_before_bytes >> 20,
                free_after_mib = stats.free_after_bytes >> 20,
                tiers_executed = stats.tiers_executed,
                ephemera_freed_mib = stats.ephemera_freed_bytes >> 20,
                siblings_demoted = stats.siblings_demoted,
                incoming_vmm_freed_mib = stats.incoming_vmm_freed_bytes >> 20,
                device_idle_freed_mib = stats.device_idle_freed_bytes >> 20,
                "pre-LLM VRAM relief freed GPU headroom before cozy-llama load (preserving full GPU offload)"
            );
        }
    }

    #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    fn ensure_vram_for_llm_load(
        &self,
        _cached_client: Option<&CozyLlamaClient>,
        _config: &LlmClientConfig,
    ) {
    }

    pub(crate) fn checkout(&self) -> LlmClientCheckout {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        let client = self
            .slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        LlmClientCheckout {
            cache: self.clone(),
            client,
            multi_te_max_loaded: 1,
        }
    }

    /// Best-effort non-spawning background prewarm of `config` on an already-running shared
    /// `cozy-llama` daemon.
    ///
    /// Strictly skips (returning `false`) whenever:
    /// - any text-encoding RPC is currently `in_flight`,
    /// - the slot lock is contended,
    /// - the slot already holds a loaded client for a *different* text-encoder construction
    ///   (preventing eviction of an active/loaded TE in `--multi-client` `max_loaded=1` daemons), or
    /// - no shared `cozy-llama` daemon is currently listening.
    ///
    /// Returns `true` if `config` is already loaded or was successfully prewarmed on the existing
    /// shared daemon.
    pub fn try_prewarm_existing_shared(&self, config: &LlmClientConfig) -> bool {
        if self
            .in_flight
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        struct ResetInFlight {
            in_flight: Arc<AtomicU32>,
            idle_condvar: Arc<(Mutex<()>, Condvar)>,
        }
        impl Drop for ResetInFlight {
            fn drop(&mut self) {
                let prev = self.in_flight.fetch_sub(1, Ordering::AcqRel);
                if prev == 1 {
                    let (lock, cv) = &*self.idle_condvar;
                    let _notify_guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    cv.notify_all();
                }
            }
        }
        let _reset = ResetInFlight {
            in_flight: Arc::clone(&self.in_flight),
            idle_condvar: Arc::clone(&self.idle_condvar),
        };

        {
            let Ok(guard) = self.slot.try_lock() else {
                return false;
            };
            if let Some(existing) = guard.as_ref() {
                if existing.matches_loaded_config(config) {
                    return true;
                }
                if existing.is_loaded() {
                    // Never evict an already-loaded different TE construction from a shared
                    // `max_loaded=1` daemon while it may still be active or reused.
                    return false;
                }
            }
        }

        let Ok(Some(client)) = CozyLlamaClient::try_connect_existing_shared_llama(config) else {
            return false;
        };
        Self::record_shared_daemon(&self.shared_daemon, Some(&client));
        let pid = client.daemon_pid().unwrap_or(0);
        let vram = client.loaded_vram_bytes();
        let snap = client.last_memory_snapshot().cloned();
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|c| !c.is_loaded()) {
            let old = std::mem::replace(&mut *guard, Some(client));
            self.child_pid.store(pid, Ordering::Release);
            self.loaded_vram_bytes.store(vram, Ordering::Release);
            drop(guard);
            drop(old);
            if snap.is_some() {
                self.record_memory_snapshot(snap);
            }
            true
        } else {
            drop(guard);
            drop(client);
            false
        }
    }
}

/// RAII checkout of the cached `CozyLlamaClient` during a text-encoding RPC; guarantees the
/// client is returned to the shared slot and `in_flight` decremented on every exit path.
pub(crate) struct LlmClientCheckout {
    cache: SharedLlmClientCache,
    client: Option<CozyLlamaClient>,
    multi_te_max_loaded: usize,
}

impl LlmClientCheckout {
    pub(crate) fn as_mut(&mut self) -> &mut Option<CozyLlamaClient> {
        &mut self.client
    }
}

impl Drop for LlmClientCheckout {
    fn drop(&mut self) {
        let client = self.client.take();
        SharedLlmClientCache::record_shared_daemon(&self.cache.shared_daemon, client.as_ref());
        let pid = client
            .as_ref()
            .and_then(CozyLlamaClient::daemon_pid)
            .unwrap_or(0);
        let vram = client
            .as_ref()
            .map_or(0, CozyLlamaClient::loaded_vram_bytes);
        let snap = client
            .as_ref()
            .and_then(CozyLlamaClient::last_memory_snapshot)
            .cloned();
        let loaded_entry = client.as_ref().and_then(|c| {
            if !c.loaded {
                return None;
            }
            let snapshot = c.loaded_snapshot.clone()?;
            Some(WarmLoadedTeEntry {
                snapshot,
                component: c.loaded_component.clone(),
                weights_fingerprint: c.loaded_weights_fingerprint.clone(),
            })
        });
        let max_loaded = if client
            .as_ref()
            .is_some_and(CozyLlamaClient::is_shared_daemon)
        {
            self.multi_te_max_loaded.max(1)
        } else {
            1
        };
        let mut guard = self.cache.slot.lock().unwrap_or_else(|e| e.into_inner());
        let displaced = std::mem::replace(&mut *guard, client);
        self.cache.child_pid.store(pid, Ordering::Release);
        self.cache.loaded_vram_bytes.store(vram, Ordering::Release);
        let prev_in_flight = self.cache.in_flight.fetch_sub(1, Ordering::AcqRel);
        drop(guard);
        drop(displaced);
        if snap.is_some() {
            self.cache.record_memory_snapshot(snap.clone());
        }
        self.cache
            .record_warm_resident_te(loaded_entry, max_loaded, snap.as_ref());
        if prev_in_flight == 1 {
            let (lock, cv) = &*self.cache.idle_condvar;
            let _notify_guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            cv.notify_all();
        }

        // Continuous VRAM headroom reclaim across EVERY GPU size (12 GB – 192 GB; zero `<= 40 GiB`
        // magic cliffs!): verify whether the incoming DiT's full un-discounted headroom fits
        // comfortably alongside the resident `cozy-llama` TE (accounting for both total GPU
        // capacity and any `varena` pages evicted during prompt encoding).
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        if prev_in_flight == 1 {
            let dev = self.cache.reclaim_device.load(Ordering::Acquire);
            let full_required_headroom = self
                .cache
                .required_post_te_headroom_bytes
                .load(Ordering::Acquire);
            if dev >= 0 && full_required_headroom > 0 {
                let total_vram = self.cache.vram_budget_bytes.load(Ordering::Acquire);
                let live_free = varena::device_free_bytes(dev);
                let incoming_live_vmm = self.cache.incoming_live_vmm_bytes(dev);
                let te_pid = self.cache.active_or_shared_pid();
                let te_nvml = (te_pid != 0)
                    .then(|| varena::nvml_process_used_bytes(dev, te_pid))
                    .flatten();
                let te_vram = effective_llm_reclaim_bytes_with_rpc(
                    self.cache.last_memory_snapshot().as_ref(),
                    te_nvml,
                    self.cache.loaded_vram_bytes.load(Ordering::Acquire),
                );
                if should_reclaim_te_after_encode(
                    full_required_headroom,
                    te_vram,
                    total_vram,
                    live_free,
                    incoming_live_vmm,
                ) {
                    let freed = self.cache.reclaim_idle_if_above(
                        dev,
                        SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES,
                        false,
                    );
                    if freed > 0 {
                        tracing::info!(
                            device = dev,
                            freed_mib = freed / (1024 * 1024),
                            full_required_headroom_mib = full_required_headroom / (1024 * 1024),
                            te_vram_mib = te_vram / (1024 * 1024),
                            incoming_live_vmm_mib = incoming_live_vmm / (1024 * 1024),
                            live_free_mib = live_free.unwrap_or(0) / (1024 * 1024),
                            total_vram_mib = total_vram / (1024 * 1024),
                            "reclaimed idle cozy-llama VRAM after prompt encode under continuous VRAM headroom pressure"
                        );
                    }
                }
            }
        }
        #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
        let _ = prev_in_flight;
    }
}

impl<S: LlmIpcStream> CozyLlamaClient<S> {
    /// Wrap an already-connected byte stream (e.g. `LocalStream` or `platform::ipc::pair()`).
    pub fn from_stream(
        stream: S,
        construction: impl Into<String>,
        max_output_bytes: u64,
        spool_root: Option<PathBuf>,
    ) -> Self {
        Self::from_stream_with_devices(
            stream,
            String::new(),
            construction,
            max_output_bytes,
            spool_root,
        )
    }

    /// Wrap an already-connected byte stream with explicit `Start.devices`/`Load.devices`.
    pub fn from_stream_with_devices(
        stream: S,
        devices: impl Into<String>,
        construction: impl Into<String>,
        max_output_bytes: u64,
        spool_root: Option<PathBuf>,
    ) -> Self {
        let devices = devices.into();
        let wire_devices = devices.clone();
        Self {
            stream,
            managed_child: None,
            endpoint_path: None,
            remote_pid: None,
            devices,
            wire_devices,
            construction: construction.into(),
            max_output_bytes,
            spool_root,
            started: false,
            loaded: false,
            loaded_snapshot: None,
            loaded_store: None,
            loaded_component: None,
            loaded_lora_snapshot: None,
            loaded_lora_store: None,
            loaded_lora_component: None,
            loaded_weights_fingerprint: None,
            loaded_vram_bytes: 0,
            last_memory_snapshot: None,
            model_need_fetcher: None,
            cancel_flag: None,
            unsettled: false,
        }
    }

    /// Attach a cooperative cancellation flag interrupting in-flight `cozy-llama` RPCs.
    pub fn with_cancel_flag(mut self, flag: Option<Arc<AtomicBool>>) -> Self {
        self.cancel_flag = flag;
        self
    }

    /// Update the cooperative cancellation flag on an existing client.
    pub fn set_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.cancel_flag = flag;
    }

    fn is_cancelled(&self) -> bool {
        self.cancel_flag
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    /// Attach an [`tensorfs::store::ObjectFetcher`] used to relay `Request::ModelNeed` frames
    /// sent by `cozy-llama` during `Load` / `Invoke` up to `engine`.
    pub fn with_model_need_fetcher(
        mut self,
        fetcher: Option<Arc<dyn tensorfs::store::ObjectFetcher>>,
    ) -> Self {
        self.model_need_fetcher = fetcher;
        self
    }

    /// Update the `Request::ModelNeed` relay on an existing client.
    pub fn set_model_need_fetcher(
        &mut self,
        fetcher: Option<Arc<dyn tensorfs::store::ObjectFetcher>>,
    ) {
        self.model_need_fetcher = fetcher;
    }

    fn enrich_io_error(&mut self, context: &str, err: Error) -> Error {
        match err {
            Error::Io(io_err) => {
                let diag = self
                    .managed_child
                    .as_mut()
                    .map(ManagedLlamaProcess::crash_diagnostics)
                    .unwrap_or_default();
                Error::TextEncoder(format!(
                    "cozy-llama IPC error during {context}: {io_err}{diag}"
                ))
            }
            other => other,
        }
    }

    /// Perform the `executor-api` `Hello -> Start` (and optional `Load`) handshake.
    pub fn handshake(
        &mut self,
        model_snapshot: Option<&Path>,
        model_store: Option<&Path>,
        model_component: Option<&str>,
    ) -> Result<()> {
        self.handshake_inner(model_snapshot, model_store, model_component, None)
            .map_err(|e| self.enrich_io_error("handshake", e))
    }

    fn handshake_inner(
        &mut self,
        model_snapshot: Option<&Path>,
        model_store: Option<&Path>,
        model_component: Option<&str>,
        weights_fingerprint: Option<&str>,
    ) -> Result<()> {
        self.handshake_inner_with_lora(
            model_snapshot,
            model_store,
            model_component,
            weights_fingerprint,
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn handshake_inner_with_lora(
        &mut self,
        model_snapshot: Option<&Path>,
        model_store: Option<&Path>,
        model_component: Option<&str>,
        weights_fingerprint: Option<&str>,
        lora_snapshot: Option<&Path>,
        lora_store: Option<&Path>,
        lora_component: Option<&str>,
    ) -> Result<()> {
        if self.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if !self.started {
            let hello = self.send_and_recv(&Command::Hello)?;
            if !hello.ok {
                return Err(Error::TextEncoder(format_cozy_llama_refusal(
                    "Hello",
                    &hello.code,
                    &hello.detail,
                    None,
                    None,
                )));
            }
            if hello.hello.pid > 0 {
                self.remote_pid = Some(hello.hello.pid);
            }

            let start = self.send_and_recv(&Command::Start(Start {
                devices: self.wire_devices.clone(),
                application: "cozy-llm".into(),
                package_interface: PathBuf::new(),
                sequence_parallel_degree: 1,
                import_only: false,
                call_interfaces: vec![],
                constructions: vec![],
                memo: None,
                gpu_memory_limit: None,
                shared: false,
                display_limit: vec![],
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            }))?;
            if !start.ok {
                return Err(Error::TextEncoder(format_cozy_llama_refusal(
                    "Start",
                    &start.code,
                    &start.detail,
                    None,
                    None,
                )));
            }
            self.started = true;
        }

        if !self.loaded
            && let Some(snapshot) = model_snapshot
        {
            let components = model_component
                .filter(|c| !c.is_empty())
                .map(|c| vec![c.to_owned()])
                .unwrap_or_default();
            let mut models = vec![Binding {
                model_class: "CozyLlama".into(),
                snapshot: snapshot.to_string_lossy().into_owned(),
                store: model_store
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                components,
                ..Default::default()
            }];
            if let Some(lora_snap) = lora_snapshot {
                let lora_components = lora_component
                    .filter(|c| !c.is_empty())
                    .map(|c| vec![c.to_owned()])
                    .unwrap_or_default();
                models.push(Binding {
                    model_class: "CozyLlamaLora".into(),
                    snapshot: lora_snap.to_string_lossy().into_owned(),
                    store: lora_store
                        .or(model_store)
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    components: lora_components,
                    ..Default::default()
                });
            }
            let load = self.send_and_recv(&Command::Load(Box::new(Load {
                construction: self.construction.clone(),
                tensorfs: None,
                actor: String::new(),
                devices: self.wire_devices.clone(),
                sequence_parallel_degree: 1,
                models,
                attention_pin: String::new(),
            })))?;
            if !load.ok {
                return Err(Error::TextEncoder(format_cozy_llama_refusal(
                    "Load",
                    &load.code,
                    &load.detail,
                    Some(snapshot),
                    model_component,
                )));
            }
            self.loaded = true;
            self.loaded_snapshot = Some(snapshot.to_path_buf());
            self.loaded_store = model_store.map(Path::to_path_buf);
            self.loaded_component = model_component
                .filter(|c| !c.is_empty())
                .map(str::to_owned);
            self.loaded_lora_snapshot = lora_snapshot.map(Path::to_path_buf);
            self.loaded_lora_store = lora_store.map(Path::to_path_buf);
            self.loaded_lora_component = lora_component
                .filter(|c| !c.is_empty())
                .map(str::to_owned);
            self.loaded_weights_fingerprint = weights_fingerprint.map(str::to_owned);
            self.loaded_vram_bytes = load
                .facts
                .as_ref()
                .map(|f| {
                    let alloc = f.allocator_bytes.unwrap_or(0).max(0) as u64;
                    let filled = f.filled_bytes.unwrap_or(0);
                    alloc.max(filled)
                })
                .unwrap_or(0);
        }
        Ok(())
    }

    /// Execute one `encode_hidden_states` round-trip (`PrepareRequest` -> `Invoke`) and decode
    /// the resulting safetensors artifact + canonical metadata from the spool directory.
    pub fn extract_hidden_states(
        &mut self,
        query: &LlmHiddenStateQuery,
    ) -> Result<ExtractedHiddenStates> {
        self.extract_hidden_states_inner(query)
            .map_err(|e| self.enrich_io_error("extract_hidden_states", e))
    }

    fn extract_hidden_states_inner(
        &mut self,
        query: &LlmHiddenStateQuery,
    ) -> Result<ExtractedHiddenStates> {
        if self.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if !self.started {
            self.handshake_inner(None, None, None, None)?;
        }

        let seq = NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
        let request_id = format!("h3-llm-{}-{seq}", std::process::id());

        let prep = self.send_and_recv(&Command::PrepareRequest(PrepareRequest {
            request_id: request_id.clone(),
            construction: self.construction.clone(),
            entrypoint: "encode_hidden_states".into(),
            payload: Json(query.to_prepare_payload()),
            attention_kernel: String::new(),
            bits: 0,
            input_metadata: BTreeMap::new(),
        }))?;
        if !prep.ok {
            if is_cancelled_code(&prep.code) || self.is_cancelled() {
                return Err(Error::Cancelled);
            }
            return Err(Error::TextEncoder(format_cozy_llama_refusal(
                "PrepareRequest",
                &prep.code,
                &prep.detail,
                self.loaded_snapshot.as_deref(),
                self.loaded_component.as_deref(),
            )));
        }

        let spool_dir = create_temp_spool_dir(self.spool_root.as_deref(), &request_id)?;
        let spool_path = spool_dir.path().to_path_buf();

        let invoke_reply = self.send_and_recv(&Command::Invoke(Box::new(Invoke {
            tensorfs: None,
            max_output_bytes: self.max_output_bytes,
            request_id: request_id.clone(),
            construction: self.construction.clone(),
            entrypoint: "encode_hidden_states".into(),
            spool: spool_path.clone(),
            deadline_s: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            bits: 0,
            inputs: BTreeMap::new(),
            trees: BTreeMap::new(),
            sources: BTreeMap::new(),
            unbound: BTreeMap::new(),
            weights: BTreeMap::new(),
            destination: String::new(),
            actor: String::new(),
            operation: String::new(),
            family: String::new(),
            display_limit: vec![],
            scratch: None,
            store: None,
            target_devices: Vec::new(),
        })))?;

        if !invoke_reply.ok {
            let (code, detail) = invoke_reply
                .outcome
                .as_ref()
                .map(|o| (o.code.as_str(), o.message.as_str()))
                .unwrap_or((invoke_reply.code.as_str(), invoke_reply.detail.as_str()));
            if is_cancelled_code(code) || self.is_cancelled() {
                return Err(Error::Cancelled);
            }
            return Err(Error::TextEncoder(format_cozy_llama_refusal(
                "Invoke",
                code,
                detail,
                self.loaded_snapshot.as_deref(),
                self.loaded_component.as_deref(),
            )));
        }
        if let Some(ref outcome) = invoke_reply.outcome
            && outcome.terminal != "succeeded"
        {
            if is_cancelled_code(&outcome.terminal) || is_cancelled_code(&outcome.code) {
                return Err(Error::Cancelled);
            }
            return Err(Error::TextEncoder(format_cozy_llama_refusal(
                "Invoke",
                &outcome.code,
                &format!("terminated with {:?}: {}", outcome.terminal, outcome.message),
                self.loaded_snapshot.as_deref(),
                self.loaded_component.as_deref(),
            )));
        }

        const MAX_CANONICAL_RESULT_BYTES: u64 = 16 * 1024 * 1024;
        let canon_bytes =
            read_file_no_symlink_bounded(&spool_path.join(RESULT_DOCUMENT), MAX_CANONICAL_RESULT_BYTES)
                .map_err(|e| {
                    Error::TextEncoder(format!(
                        "cozy-llama did not write valid {RESULT_DOCUMENT} in spool {}: {e}",
                        spool_path.display()
                    ))
                })?;
        let canon: Value = serde_json::from_slice(&canon_bytes).map_err(|e| {
            Error::TextEncoder(format!(
                "invalid cozy-llama {RESULT_DOCUMENT} JSON: {e}"
            ))
        })?;

        let artifact_filename = canon
            .get("artifact")
            .and_then(|a| a.get("filename"))
            .and_then(Value::as_str)
            .unwrap_or("tensor-hidden_states.safetensors");
        // Guard against empty names or path traversal in artifact filename from an untrusted peer.
        if artifact_filename.is_empty()
            || artifact_filename.contains(['/', '\\', '\0'])
            || artifact_filename == "."
            || artifact_filename == ".."
        {
            return Err(Error::TextEncoder(format!(
                "cozy-llama returned invalid artifact filename {artifact_filename:?}"
            )));
        }

        let tensor_path = spool_path.join(artifact_filename);
        let max_tensor_bytes = if self.max_output_bytes > 0 {
            self.max_output_bytes
        } else {
            DEFAULT_LLM_MAX_OUTPUT_BYTES
        };
        let raw_bytes = read_file_no_symlink_bounded(&tensor_path, max_tensor_bytes).map_err(|e| {
            Error::TextEncoder(format!(
                "failed to read cozy-llama hidden-state artifact {}: {e}",
                tensor_path.display()
            ))
        })?;

        let is_raw_bin = is_raw_bin_artifact(&canon, artifact_filename);
        let mut parsed = if is_raw_bin {
            parse_hidden_states_bin(raw_bytes, &canon, query.expected_hidden_dim)?
        } else {
            parse_hidden_states_safetensors(&raw_bytes, query.expected_hidden_dim)?
        };

        // Merge canonical JSON metadata if absent from safetensors header.
        if parsed.captured_layers.is_empty()
            && let Some(arr) = canon.get("captured_layers").and_then(Value::as_array)
        {
            parsed.captured_layers = arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect();
        }
        if parsed.attention_mask.is_none()
            && let Some(arr) = canon.get("attention_mask").and_then(Value::as_array)
        {
            let mask: Vec<u8> = arr
                .iter()
                .filter_map(Value::as_u64)
                .map(|n| u8::from(n != 0))
                .collect();
            if mask.len() == parsed.seq_len {
                parsed.attention_mask = Some(mask);
            }
        }
        if parsed.image_pad_mask.is_none()
            && let Some(arr) = canon.get("image_pad_mask").and_then(Value::as_array)
        {
            let mask: Vec<bool> = arr.iter().filter_map(Value::as_bool).collect();
            if mask.len() == parsed.seq_len {
                parsed.image_pad_mask = Some(mask);
            }
        }

        Ok(parsed)
    }

    /// Execute one `encode_hidden_states` round-trip and decode raw F32 hidden states
    /// (preserving full float32 precision for Fibo 2.0's per-layer unit-RMSNorm).
    pub fn extract_hidden_states_f32(
        &mut self,
        query: &LlmHiddenStateQuery,
    ) -> Result<ExtractedHiddenStatesF32> {
        self.extract_hidden_states_f32_inner(query)
            .map_err(|e| self.enrich_io_error("extract_hidden_states_f32", e))
    }

    fn extract_hidden_states_f32_inner(
        &mut self,
        query: &LlmHiddenStateQuery,
    ) -> Result<ExtractedHiddenStatesF32> {
        if self.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let (canon, artifact_filename, raw_bytes) = self.invoke_hidden_states_raw(query)?;
        let mut parsed = if is_raw_bin_artifact(&canon, &artifact_filename) {
            parse_hidden_states_bin_f32(&raw_bytes, &canon, query.expected_hidden_dim)?
        } else {
            parse_hidden_states_safetensors_f32(&raw_bytes, query.expected_hidden_dim)?
        };
        if parsed.captured_layers.is_empty()
            && let Some(arr) = canon.get("captured_layers").and_then(Value::as_array)
        {
            parsed.captured_layers = arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect();
        }
        Ok(parsed)
    }

    fn invoke_hidden_states_raw(
        &mut self,
        query: &LlmHiddenStateQuery,
    ) -> Result<(Value, String, Vec<u8>)> {
        if self.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if !self.started {
            self.handshake_inner(None, None, None, None)?;
        }

        let seq = NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
        let request_id = format!("fibo2-llm-{}-{seq}", std::process::id());

        let prep = self.send_and_recv(&Command::PrepareRequest(PrepareRequest {
            request_id: request_id.clone(),
            construction: self.construction.clone(),
            entrypoint: "encode_hidden_states".into(),
            payload: Json(query.to_prepare_payload()),
            attention_kernel: String::new(),
            bits: 0,
            input_metadata: BTreeMap::new(),
        }))?;
        if !prep.ok {
            if is_cancelled_code(&prep.code) || self.is_cancelled() {
                return Err(Error::Cancelled);
            }
            return Err(Error::TextEncoder(format_cozy_llama_refusal(
                "PrepareRequest",
                &prep.code,
                &prep.detail,
                self.loaded_snapshot.as_deref(),
                self.loaded_component.as_deref(),
            )));
        }

        let spool_dir = create_temp_spool_dir(self.spool_root.as_deref(), &request_id)?;
        let spool_path = spool_dir.path().to_path_buf();

        let invoke_reply = self.send_and_recv(&Command::Invoke(Box::new(Invoke {
            tensorfs: None,
            max_output_bytes: self.max_output_bytes,
            request_id: request_id.clone(),
            construction: self.construction.clone(),
            entrypoint: "encode_hidden_states".into(),
            spool: spool_path.clone(),
            deadline_s: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            bits: 0,
            inputs: BTreeMap::new(),
            trees: BTreeMap::new(),
            sources: BTreeMap::new(),
            unbound: BTreeMap::new(),
            weights: BTreeMap::new(),
            destination: String::new(),
            actor: String::new(),
            operation: String::new(),
            family: String::new(),
            display_limit: vec![],
            scratch: None,
            store: None,
            target_devices: Vec::new(),
        })))?;

        if !invoke_reply.ok {
            let (code, detail) = invoke_reply
                .outcome
                .as_ref()
                .map(|o| (o.code.as_str(), o.message.as_str()))
                .unwrap_or((invoke_reply.code.as_str(), invoke_reply.detail.as_str()));
            if is_cancelled_code(code) || self.is_cancelled() {
                return Err(Error::Cancelled);
            }
            return Err(Error::TextEncoder(format_cozy_llama_refusal(
                "Invoke",
                code,
                detail,
                self.loaded_snapshot.as_deref(),
                self.loaded_component.as_deref(),
            )));
        }
        if let Some(ref outcome) = invoke_reply.outcome
            && outcome.terminal != "succeeded"
        {
            if is_cancelled_code(&outcome.terminal) || is_cancelled_code(&outcome.code) {
                return Err(Error::Cancelled);
            }
            return Err(Error::TextEncoder(format_cozy_llama_refusal(
                "Invoke",
                &outcome.code,
                &format!("terminated with {:?}: {}", outcome.terminal, outcome.message),
                self.loaded_snapshot.as_deref(),
                self.loaded_component.as_deref(),
            )));
        }

        const MAX_CANONICAL_RESULT_BYTES: u64 = 16 * 1024 * 1024;
        let canon_bytes =
            read_file_no_symlink_bounded(&spool_path.join(RESULT_DOCUMENT), MAX_CANONICAL_RESULT_BYTES)
                .map_err(|e| {
                    Error::TextEncoder(format!(
                        "cozy-llama did not write valid {RESULT_DOCUMENT} in spool {}: {e}",
                        spool_path.display()
                    ))
                })?;
        let canon: Value = serde_json::from_slice(&canon_bytes).map_err(|e| {
            Error::TextEncoder(format!(
                "invalid cozy-llama {RESULT_DOCUMENT} JSON: {e}"
            ))
        })?;

        let artifact_filename = canon
            .get("artifact")
            .and_then(|a| a.get("filename"))
            .and_then(Value::as_str)
            .unwrap_or("tensor-hidden_states.safetensors")
            .to_owned();
        if artifact_filename.is_empty()
            || artifact_filename.contains(['/', '\\', '\0'])
            || artifact_filename == "."
            || artifact_filename == ".."
        {
            return Err(Error::TextEncoder(format!(
                "cozy-llama returned invalid artifact filename {artifact_filename:?}"
            )));
        }

        let tensor_path = spool_path.join(&artifact_filename);
        let max_tensor_bytes = if self.max_output_bytes > 0 {
            self.max_output_bytes
        } else {
            DEFAULT_LLM_MAX_OUTPUT_BYTES
        };
        let raw_bytes = read_file_no_symlink_bounded(&tensor_path, max_tensor_bytes).map_err(|e| {
            Error::TextEncoder(format!(
                "failed to read cozy-llama hidden-state artifact {}: {e}",
                tensor_path.display()
            ))
        })?;
        Ok((canon, artifact_filename, raw_bytes))
    }

    /// Call `cozy-llama`'s `generate` endpoint (used by `briaai/fibo-vlm` and
    /// `briaai/fibo-edit-vlm` prompt-to-JSON upsamplers) and return the generated caption text.
    pub fn generate_caption(&mut self, query: &LlmGenerateQuery) -> Result<String> {
        self.generate_caption_inner(query)
            .map_err(|e| self.enrich_io_error("generate_caption", e))
    }

    fn generate_caption_inner(&mut self, query: &LlmGenerateQuery) -> Result<String> {
        if self.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if !self.started {
            self.handshake_inner(None, None, None, None)?;
        }

        let seq = NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
        let request_id = format!("fibo2-vlm-{}-{seq}", std::process::id());

        let prep = self.send_and_recv(&Command::PrepareRequest(PrepareRequest {
            request_id: request_id.clone(),
            construction: self.construction.clone(),
            entrypoint: "generate".into(),
            payload: Json(query.to_prepare_payload()),
            attention_kernel: String::new(),
            bits: 0,
            input_metadata: BTreeMap::new(),
        }))?;
        if !prep.ok {
            if is_cancelled_code(&prep.code) || self.is_cancelled() {
                return Err(Error::Cancelled);
            }
            return Err(Error::TextEncoder(format_cozy_llama_refusal(
                "generate PrepareRequest",
                &prep.code,
                &prep.detail,
                self.loaded_snapshot.as_deref(),
                self.loaded_component.as_deref(),
            )));
        }

        let spool_dir = create_temp_spool_dir(self.spool_root.as_deref(), &request_id)?;
        let spool_path = spool_dir.path().to_path_buf();

        let invoke_reply = self.send_and_recv(&Command::Invoke(Box::new(Invoke {
            tensorfs: None,
            max_output_bytes: self.max_output_bytes,
            request_id: request_id.clone(),
            construction: self.construction.clone(),
            entrypoint: "generate".into(),
            spool: spool_path.clone(),
            deadline_s: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            bits: 0,
            inputs: BTreeMap::new(),
            trees: BTreeMap::new(),
            sources: BTreeMap::new(),
            unbound: BTreeMap::new(),
            weights: BTreeMap::new(),
            destination: String::new(),
            actor: String::new(),
            operation: String::new(),
            family: String::new(),
            display_limit: vec![],
            scratch: None,
            store: None,
            target_devices: Vec::new(),
        })))?;

        if !invoke_reply.ok {
            let (code, detail) = invoke_reply
                .outcome
                .as_ref()
                .map(|o| (o.code.as_str(), o.message.as_str()))
                .unwrap_or((invoke_reply.code.as_str(), invoke_reply.detail.as_str()));
            if is_cancelled_code(code) || self.is_cancelled() {
                return Err(Error::Cancelled);
            }
            return Err(Error::TextEncoder(format_cozy_llama_refusal(
                "generate Invoke",
                code,
                detail,
                self.loaded_snapshot.as_deref(),
                self.loaded_component.as_deref(),
            )));
        }
        if let Some(ref outcome) = invoke_reply.outcome
            && outcome.terminal != "succeeded"
        {
            if is_cancelled_code(&outcome.terminal) || is_cancelled_code(&outcome.code) {
                return Err(Error::Cancelled);
            }
            return Err(Error::TextEncoder(format_cozy_llama_refusal(
                "generate Invoke",
                &outcome.code,
                &format!("terminated with {:?}: {}", outcome.terminal, outcome.message),
                self.loaded_snapshot.as_deref(),
                self.loaded_component.as_deref(),
            )));
        }

        const MAX_CANONICAL_RESULT_BYTES: u64 = 16 * 1024 * 1024;
        let canon_bytes =
            read_file_no_symlink_bounded(&spool_path.join(RESULT_DOCUMENT), MAX_CANONICAL_RESULT_BYTES)
                .map_err(|e| {
                    Error::TextEncoder(format!(
                        "cozy-llama generate did not write valid {RESULT_DOCUMENT} in spool {}: {e}",
                        spool_path.display()
                    ))
                })?;
        let canon: Value = serde_json::from_slice(&canon_bytes).map_err(|e| {
            Error::TextEncoder(format!(
                "invalid cozy-llama generate {RESULT_DOCUMENT} JSON: {e}"
            ))
        })?;
        canon
            .get("text")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| {
                Error::TextEncoder("cozy-llama generate result missing string `text` field".into())
            })
    }

    /// Extract MiniMax-H3 Qwen3-VL `l_out-49` multimodal hidden states + `token_tags`.
    pub fn extract_minimax_h3_qwen3_vl(
        &mut self,
        prompt: &str,
        mode: Qwen3VlMode,
        references: Vec<LlmRefMedia>,
        expected_hidden_dim: Option<usize>,
    ) -> Result<ExtractedHiddenStates> {
        let query =
            LlmHiddenStateQuery::minimax_h3_qwen3_vl(prompt, mode, references, expected_hidden_dim);
        self.extract_hidden_states(&query)
    }

    /// Extract FLUX.2 (`[dev]` or `[klein]`) text embeddings padded/truncated to `[512, D]` BF16.
    pub fn extract_flux2_text_embeds(
        &mut self,
        prompt: &str,
        profile: Flux2EncoderProfile,
    ) -> Result<ExtractedHiddenStates> {
        let query = LlmHiddenStateQuery::flux2(prompt, profile);
        let raw = self.extract_hidden_states(&query)?;
        raw.fit_seq_len(profile.target_seq_len())
    }

    fn send_and_recv(&mut self, cmd: &Command) -> Result<Frame> {
        if self.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let active_request_id = match cmd {
            Command::Invoke(inv) => Some(inv.request_id.as_str()),
            Command::PrepareRequest(prep) => Some(prep.request_id.as_str()),
            _ => None,
        };
        if let Err(err) = write_frame(&mut self.stream, cmd) {
            self.unsettled = true;
            if self.is_cancelled() {
                let _ = self.stream.shutdown(std::net::Shutdown::Both);
                return Err(Error::Cancelled);
            }
            return Err(Error::Io(err));
        }

        let cancel_flag = self.cancel_flag.clone();
        let mut cancel_sent_at: Option<Instant> = None;

        loop {
            poll_cancel_action(
                &mut self.stream,
                cancel_flag.as_deref(),
                active_request_id,
                &mut cancel_sent_at,
                &mut self.unsettled,
            )?;

            let raw_opt = match read_frame_poll_cancel(
                &mut self.stream,
                cancel_flag.as_deref(),
                CANCEL_POLL_INTERVAL,
                &mut |stream| {
                    poll_cancel_action(
                        stream,
                        cancel_flag.as_deref(),
                        active_request_id,
                        &mut cancel_sent_at,
                        &mut self.unsettled,
                    )
                },
            ) {
                Ok(frame) => frame,
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(Error::Io(io_err)) => {
                    self.unsettled = true;
                    if cancel_flag.as_deref().is_some_and(|f| f.load(Ordering::Acquire)) {
                        let _ = self.stream.shutdown(std::net::Shutdown::Both);
                        return Err(Error::Cancelled);
                    }
                    return Err(Error::Io(io_err));
                }
                Err(other) => {
                    self.unsettled = true;
                    return Err(other);
                }
            };

            let Some(raw) = raw_opt else {
                self.unsettled = true;
                if cancel_flag.as_deref().is_some_and(|f| f.load(Ordering::Acquire)) {
                    return Err(Error::Cancelled);
                }
                return Err(Error::Io(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "cozy-llama IPC stream closed before reply frame",
                )));
            };
            let val: Value = serde_json::from_slice(&raw)
                .map_err(|e| Error::TextEncoder(format!("failed to decode cozy-llama Frame: {e}")))?;
            if val.get("event").and_then(Value::as_str) == Some("request") {
                let seq = val.get("seq").and_then(Value::as_u64).unwrap_or(0);
                let answer = if cancel_flag.as_deref().is_some_and(|f| f.load(Ordering::Acquire)) {
                    Answer::unavailable(seq)
                } else {
                    self.handle_llama_request(seq, val)
                };
                if let Err(err) = write_frame(&mut self.stream, &answer) {
                    self.unsettled = true;
                    if cancel_flag.as_deref().is_some_and(|f| f.load(Ordering::Acquire)) {
                        let _ = self.stream.shutdown(std::net::Shutdown::Both);
                        return Err(Error::Cancelled);
                    }
                    return Err(Error::Io(err));
                }
                continue;
            }
            let frame: Frame = serde_json::from_value(val)
                .map_err(|e| Error::TextEncoder(format!("failed to decode cozy-llama Frame: {e}")))?;
            // Skip any intermediate progress frames until the terminal reply frame arrives.
            if frame.event.is_some() && frame.reply.is_empty() {
                continue;
            }
            if let Some(snap) = LlmMemorySnapshot::from_frame_memory(frame.memory.as_ref()) {
                self.last_memory_snapshot = Some(snap);
            }
            return Ok(frame);
        }
    }

    fn handle_llama_request(&self, seq: u64, val: Value) -> Answer {
        let Ok(Request::ModelNeed(need)) = Request::decode(val) else {
            return Answer::unavailable(seq);
        };
        let Some(fetcher) = &self.model_need_fetcher else {
            return Answer::unavailable(seq);
        };
        let res = if need.components.is_empty() {
            fetcher.ensure_component(&need.manifest, None, &need.object)
        } else {
            let mut out = Ok(());
            for comp in &need.components {
                if let Err(err) = fetcher.ensure_component(&need.manifest, Some(comp), &need.object) {
                    out = Err(err);
                    break;
                }
            }
            out
        };
        match res {
            Ok(()) => Answer::ok(seq),
            Err(tensorfs::store::Error::Absent(_)) => Answer::unavailable(seq),
            Err(tensorfs::store::Error::Full { .. } | tensorfs::store::Error::Short { .. }) => {
                Answer::refused(seq, "machine_disk_full", "machine disk is full while fetching model")
            }
            Err(err) => Answer::refused(seq, "model_fetch_failed", err.to_string()),
        }
    }
}

fn is_cancelled_code(code: &str) -> bool {
    matches!(code, "canceled" | "cancelled")
}

/// Evaluate cooperative cancellation state while waiting for a `cozy-llama` reply frame:
/// - For request-scoped commands (`Invoke` / `PrepareRequest`), sends `Command::Cancel` once when
///   `cancel_flag` flips `true` and grants a `CANCEL_GRACE` window so a cooperatively cancelled
///   `cozy-llama` keeps the IPC stream and loaded weights warm.
/// - Once `CANCEL_GRACE` expires (or immediately for non-request commands like `Load` that have
///   no `Command::Cancel`), shuts down the IPC stream, marks the client `unsettled`, and returns
///   `Err(Error::Cancelled)`.
fn poll_cancel_action<S: LlmIpcStream>(
    stream: &mut S,
    cancel_flag: Option<&AtomicBool>,
    active_request_id: Option<&str>,
    cancel_sent_at: &mut Option<Instant>,
    unsettled: &mut bool,
) -> Result<()> {
    if !cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
        return Ok(());
    }
    match active_request_id {
        Some(req_id) => {
            if let Some(sent_at) = *cancel_sent_at {
                if sent_at.elapsed() >= CANCEL_GRACE {
                    *unsettled = true;
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                    return Err(Error::Cancelled);
                }
            } else {
                *cancel_sent_at = Some(Instant::now());
                if write_frame(
                    &mut *stream,
                    &Command::Cancel(Cancel {
                        request_id: req_id.to_owned(),
                    }),
                )
                .is_err()
                {
                    *unsettled = true;
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                    return Err(Error::Cancelled);
                }
            }
            Ok(())
        }
        None => {
            *unsettled = true;
            let _ = stream.shutdown(std::net::Shutdown::Both);
            Err(Error::Cancelled)
        }
    }
}

/// Frame-safe cancellation-polling reader for 4-byte big-endian length-prefixed frames:
/// applies `poll_interval` ONLY while waiting for byte 0 (`header[..1]`) so `WouldBlock` /
/// `TimedOut` consumes 0 bytes and never corrupts framing; clears `read_timeout` before reading
/// `header[1..]` and the frame body, and always restores `set_read_timeout(None)` before exit.
fn read_frame_poll_cancel<S: LlmIpcStream>(
    stream: &mut S,
    cancel_flag: Option<&AtomicBool>,
    poll_interval: Duration,
    on_poll_tick: &mut impl FnMut(&mut S) -> Result<()>,
) -> Result<Option<Vec<u8>>> {
    if cancel_flag.is_none() {
        return read_frame(stream).map_err(Error::Io);
    }

    let mut header = [0u8; 4];
    loop {
        on_poll_tick(stream)?;
        stream
            .set_read_timeout(Some(poll_interval))
            .map_err(Error::Io)?;
        let read_res = stream.read(&mut header[..1]);
        let clear_res = stream.set_read_timeout(None);
        match read_res {
            Ok(0) => return Ok(None),
            Ok(_) => {
                clear_res.map_err(Error::Io)?;
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                continue;
            }
            Err(e) => return Err(Error::Io(e)),
        }
    }

    stream.read_exact(&mut header[1..]).map_err(Error::Io)?;
    let length = u32::from_be_bytes(header) as usize;
    if length == 0 || length > MAX_FRAME {
        return Err(Error::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame length {length} outside 1..={MAX_FRAME}"),
        )));
    }
    let mut bytes = Vec::with_capacity(length.min(1 << 20));
    Read::read_to_end(&mut Read::take(stream, length as u64), &mut bytes).map_err(Error::Io)?;
    if bytes.len() < length {
        return Err(Error::Io(io::ErrorKind::UnexpectedEof.into()));
    }
    Ok(Some(bytes))
}

/// Translate `cozy-llama` machine error codes into human-readable explanations while preserving
/// the code and model/component context.
pub(crate) fn format_cozy_llama_refusal(
    stage: &str,
    code: &str,
    detail: &str,
    snapshot: Option<&Path>,
    component: Option<&str>,
) -> String {
    let reason = match code {
        "metadata_plan_failed" => "failed to prepare text encoder metadata/tokenizer",
        "checkpoint_open_failed" => "failed to open text encoder checkpoint",
        "store_open_failed" => "failed to open TensorFS store for text encoder",
        "mmproj_synthesis_failed" => "failed to prepare multimodal vision projector (mmproj)",
        "model_load_failed" => "failed to load text encoder weights",
        "cuda_init_failed" => "failed to initialize CUDA/VRAM allocator for text encoder",
        "llama_hidden_state_failed" => "text encoder hidden-state extraction failed",
        "llama_generate_failed" => "prompt upsampler / LLM text generation failed",
        "llama_backend_unavailable" => "cozy-llama binary was built without llama.cpp support",
        _ => "",
    };
    let mut ctx_parts = Vec::new();
    if let Some(snap) = snapshot {
        let s = snap.to_string_lossy();
        let trimmed = s.strip_prefix("sha256:").unwrap_or(&s);
        let label = if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            format!("checkpoint {}", &trimmed[..12])
        } else {
            format!("model {}", snap.display())
        };
        ctx_parts.push(label);
    }
    if let Some(comp) = component.filter(|c| !c.is_empty()) {
        ctx_parts.push(format!("component {comp:?}"));
    }
    let ctx_suffix = if ctx_parts.is_empty() {
        String::new()
    } else {
        format!(" ({})", ctx_parts.join(", "))
    };
    let code_tag = if code.is_empty() {
        String::new()
    } else {
        format!(" [{code}]")
    };
    if reason.is_empty() {
        format!("cozy-llama {stage} failed{ctx_suffix}{code_tag}: {detail}")
    } else {
        format!("cozy-llama {stage}: {reason}{ctx_suffix}{code_tag}: {detail}")
    }
}

/// Resolve MiniMax-H3 Qwen3-VL `l_out-49` hidden states using the configured source:
/// 1. Explicit `precomputed_override` or `config.precomputed_safetensors` `.safetensors` file.
/// 2. Live `cozy-llama` IPC endpoint (`config.endpoint` / `COZY_LLAMA_SOCKET`), optionally reusing
///    a persistent [`CozyLlamaClient`] in `client_cache`.
/// 3. Refuses silently falling back to fake random embeddings unless `config.allow_synthetic_fallback`
///    is explicitly enabled!
#[allow(clippy::too_many_arguments)]
pub fn resolve_minimax_h3_hidden_states_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    mode: Qwen3VlMode,
    references: Vec<LlmRefMedia>,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        return load_precomputed_hidden_states(path, Some(expected_hidden_dim));
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::minimax_h3_qwen3_vl(
            prompt,
            mode,
            references,
            Some(expected_hidden_dim),
        );
        return match client_cache {
            Some(slot) => slot.extract_hidden_states_routed(&eff, &query),
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states(&query)
            }
        };
    }
    if eff.allow_synthetic_fallback {
        return Ok(synthetic_hidden_states(prompt, 16, expected_hidden_dim, &["l_out-49"]));
    }
    Err(Error::Config(format!(
        "MiniMax-H3 Qwen3-VL hidden states require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Convenience wrapper for [`resolve_minimax_h3_hidden_states_cached`] without a persistent cache.
pub fn resolve_minimax_h3_hidden_states(
    config: &LlmClientConfig,
    precomputed_override: Option<&Path>,
    prompt: &str,
    mode: Qwen3VlMode,
    references: Vec<LlmRefMedia>,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    resolve_minimax_h3_hidden_states_cached(
        config,
        None,
        precomputed_override,
        prompt,
        mode,
        references,
        expected_hidden_dim,
    )
}

/// Resolve FLUX.2 text embeddings (`[512, 15360|12288|7680]` BF16) using the configured source:
/// 1. Explicit `precomputed_override` or `config.precomputed_safetensors`.
/// 2. Live `cozy-llama` IPC endpoint (`config.endpoint` / `COZY_LLAMA_SOCKET`), optionally reusing
///    a persistent [`CozyLlamaClient`] in `client_cache`.
/// 3. Refuses silently falling back to fake random embeddings unless `config.allow_synthetic_fallback`
///    is explicitly enabled!
pub fn resolve_flux2_text_embeds_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    profile: Flux2EncoderProfile,
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        let raw = load_precomputed_hidden_states(path, Some(profile.hidden_dim()))?;
        return raw.fit_seq_len(profile.target_seq_len());
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::flux2(prompt, profile);
        let raw = match client_cache {
            Some(slot) => slot.extract_hidden_states_routed(&eff, &query)?,
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states(&query)?
            }
        };
        return raw.fit_seq_len(profile.target_seq_len());
    }
    if eff.allow_synthetic_fallback {
        let layers: Vec<String> = profile
            .target_layers()
            .iter()
            .map(|l| format!("l_out-{l}"))
            .collect();
        let layer_refs: Vec<&str> = layers.iter().map(String::as_str).collect();
        return Ok(synthetic_hidden_states(
            prompt,
            profile.target_seq_len(),
            profile.hidden_dim(),
            &layer_refs,
        ));
    }
    Err(Error::Config(format!(
        "FLUX.2 ({profile:?}) text embeddings require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Convenience wrapper for [`resolve_flux2_text_embeds_cached`] without a persistent cache.
pub fn resolve_flux2_text_embeds(
    config: &LlmClientConfig,
    precomputed_override: Option<&Path>,
    prompt: &str,
    profile: Flux2EncoderProfile,
) -> Result<ExtractedHiddenStates> {
    resolve_flux2_text_embeds_cached(config, None, precomputed_override, prompt, profile)
}

/// Resolve Qwen-Image 2.1 Qwen3-VL hidden states (`[S, context_in_dim]` BF16) via:
/// 1. Explicit `precomputed_override` or `config.precomputed_safetensors`.
/// 2. Live `cozy-llama` IPC endpoint (`config.endpoint` / `COZY_LLAMA_SOCKET`), optionally reusing
///    a persistent [`CozyLlamaClient`] in `client_cache`.
/// 3. Refuses silent fallback to synthetic embeddings unless `config.allow_synthetic_fallback` is set.
#[allow(clippy::too_many_arguments)]
pub fn resolve_qwen_image_2_hidden_states_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    references: Vec<LlmRefMedia>,
    drop_idx: usize,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        return load_precomputed_hidden_states(path, Some(expected_hidden_dim));
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::qwen_image_2(
            prompt,
            references,
            drop_idx,
            Some(expected_hidden_dim),
        );
        return match client_cache {
            Some(slot) => slot.extract_hidden_states_routed(&eff, &query),
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states(&query)
            }
        };
    }
    if eff.allow_synthetic_fallback {
        return Ok(synthetic_hidden_states(
            prompt,
            16,
            expected_hidden_dim,
            &["result_norm"],
        ));
    }
    Err(Error::Config(format!(
        "Qwen-Image 2.1 Qwen3-VL hidden states require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Convenience wrapper for [`resolve_qwen_image_2_hidden_states_cached`] without a persistent cache.
pub fn resolve_qwen_image_2_hidden_states(
    config: &LlmClientConfig,
    precomputed_override: Option<&Path>,
    prompt: &str,
    references: Vec<LlmRefMedia>,
    drop_idx: usize,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    resolve_qwen_image_2_hidden_states_cached(
        config,
        None,
        precomputed_override,
        prompt,
        references,
        drop_idx,
        expected_hidden_dim,
    )
}

/// Resolve Kandinsky 6.0 Qwen2.5-VL-7B `FinalNorm` (`hidden_states[-1]`, `[S, 3584]` BF16,
/// cropped after `129` prefix tokens) via:
/// 1. Explicit `precomputed_override` or `config.precomputed_safetensors`.
/// 2. Live `cozy-llama` IPC endpoint (`config.endpoint` / `COZY_LLAMA_SOCKET` or auto-spawned
///    shared daemon), reusing a persistent [`CozyLlamaClient`] in `client_cache`.
/// 3. Refuses silent fallback to synthetic embeddings unless `config.allow_synthetic_fallback` is set.
pub fn resolve_kandinsky6_qwen25vl_hidden_states_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        return load_precomputed_hidden_states(path, Some(expected_hidden_dim));
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::kandinsky6_qwen25vl(prompt, Some(expected_hidden_dim));
        return match client_cache {
            Some(slot) => slot.extract_hidden_states_routed(&eff, &query),
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states(&query)
            }
        };
    }
    if eff.allow_synthetic_fallback {
        return Ok(synthetic_hidden_states(
            prompt,
            16,
            expected_hidden_dim,
            &["result_norm"],
        ));
    }
    Err(Error::Config(format!(
        "Kandinsky 6.0 Qwen2.5-VL hidden states require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Resolve LTX-2.5 Gemma-3/4 all-layer packed hidden states (`[S, 49 * caption_dim]` BF16) via:
/// 1. Explicit `precomputed_override` or `config.precomputed_safetensors`.
/// 2. Live `cozy-llama` IPC endpoint (`config.endpoint` / `COZY_LLAMA_SOCKET`), optionally reusing
///    a persistent [`CozyLlamaClient`] in `client_cache`.
/// 3. Refuses silent fallback to synthetic embeddings unless `config.allow_synthetic_fallback` is set.
#[allow(clippy::too_many_arguments)]
pub fn resolve_ltx25_gemma_hidden_states_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    num_transformer_layers: usize,
    max_length: usize,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        return load_precomputed_hidden_states(path, Some(expected_hidden_dim));
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::ltx25_gemma(
            prompt,
            num_transformer_layers,
            max_length,
            Some(expected_hidden_dim),
        );
        return match client_cache {
            Some(slot) => slot.extract_hidden_states_routed(&eff, &query),
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states(&query)
            }
        };
    }
    if eff.allow_synthetic_fallback {
        return Ok(synthetic_hidden_states(
            prompt,
            16,
            expected_hidden_dim,
            &["gemma4_ltx2_normalized"],
        ));
    }
    Err(Error::Config(format!(
        "LTX-2.5 Gemma hidden states require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Resolve Ideogram 4.6 dev Qwen3-VL-8B-Instruct 13-layer raw interleaved hidden states
/// (`l_out-{0,3,6,9,12,15,18,21,24,27,30,33,35}`, `packing = "gemma_interleaved"`, `[S, 53248]`
/// BF16) via `cozy-llama` or precomputed `.safetensors` override (refusing silent fallback!).
#[allow(clippy::too_many_arguments)]
pub fn resolve_ideogram46_hidden_states_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    has_references: bool,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        return load_precomputed_hidden_states(path, Some(expected_hidden_dim));
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::ideogram_4_6(
            prompt,
            has_references,
            Some(expected_hidden_dim),
        );
        return match client_cache {
            Some(slot) => slot.extract_hidden_states_routed(&eff, &query),
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states(&query)
            }
        };
    }
    if eff.allow_synthetic_fallback {
        return Ok(synthetic_hidden_states(
            prompt,
            16,
            expected_hidden_dim,
            &["gemma_interleaved"],
        ));
    }
    Err(Error::Config(format!(
        "Ideogram 4.6 Qwen3-VL-8B hidden states require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Resolve Hy-Nomas `Qwen2.5-VL-7B` `hidden_states[-3]` (`l_out-25`, 3584-dim, pre-final-norm)
/// via `cozy-llama` or precomputed `.safetensors` override (refusing silent fallback!).
#[allow(clippy::too_many_arguments)]
pub fn resolve_hy_nomas_hidden_states_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    turn_index: usize,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        return load_precomputed_hidden_states(path, Some(expected_hidden_dim));
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::hy_nomas(prompt, turn_index, Some(expected_hidden_dim));
        return match client_cache {
            Some(slot) => slot.extract_hidden_states_routed(&eff, &query),
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states(&query)
            }
        };
    }
    if eff.allow_synthetic_fallback {
        return Ok(synthetic_hidden_states(
            prompt,
            16,
            expected_hidden_dim,
            &["l_out-25"],
        ));
    }
    Err(Error::Config(format!(
        "Hy-Nomas Qwen2.5-VL-7B hidden states require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Convenience wrapper for [`resolve_ltx25_gemma_hidden_states_cached`] without a persistent cache.
pub fn resolve_ltx25_gemma_hidden_states(
    config: &LlmClientConfig,
    precomputed_override: Option<&Path>,
    prompt: &str,
    num_transformer_layers: usize,
    max_length: usize,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    resolve_ltx25_gemma_hidden_states_cached(
        config,
        None,
        precomputed_override,
        prompt,
        num_transformer_layers,
        max_length,
        expected_hidden_dim,
    )
}

/// Resolve MiniMax-H3-Image Qwen3-VL layer-50 (`l_out-49`) hidden states via `cozy-llama` or
/// precomputed `.safetensors` override (refusing silent fallback!).
#[allow(clippy::too_many_arguments)]
pub fn resolve_minimax_h3_image_hidden_states_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    references: Vec<LlmRefMedia>,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        return load_precomputed_hidden_states(path, Some(expected_hidden_dim));
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::minimax_h3_image_qwen3_vl(
            prompt,
            references,
            Some(expected_hidden_dim),
        );
        return match client_cache {
            Some(slot) => slot.extract_hidden_states_routed(&eff, &query),
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states(&query)
            }
        };
    }
    if eff.allow_synthetic_fallback {
        return Ok(synthetic_hidden_states(
            prompt,
            16,
            expected_hidden_dim,
            &["l_out-49"],
        ));
    }
    Err(Error::Config(format!(
        "MiniMax-H3-Image Qwen3-VL hidden states require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Convenience wrapper for [`resolve_minimax_h3_image_hidden_states_cached`] without a persistent cache.
pub fn resolve_minimax_h3_image_hidden_states(
    config: &LlmClientConfig,
    precomputed_override: Option<&Path>,
    prompt: &str,
    references: Vec<LlmRefMedia>,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    resolve_minimax_h3_image_hidden_states_cached(
        config,
        None,
        precomputed_override,
        prompt,
        references,
        expected_hidden_dim,
    )
}

/// Resolve `p-h3-image` Qwen3-VL-4B concatenated layers `[12, 18, 24, 30, 35]` hidden states via
/// `cozy-llama` or precomputed `.safetensors` override (refusing silent fallback!).
#[allow(clippy::too_many_arguments)]
pub fn resolve_p_h3_image_hidden_states_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    references: Vec<LlmRefMedia>,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    if references.len() > minimax_h3::PH3_IMAGE_MAX_PICTURES {
        return Err(Error::Config(format!(
            "p-h3-image accepts at most {} multimodal references (got {})",
            minimax_h3::PH3_IMAGE_MAX_PICTURES,
            references.len()
        )));
    }
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        return load_precomputed_hidden_states(path, Some(expected_hidden_dim));
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::p_h3_image_qwen3_vl(
            prompt,
            references,
            Some(expected_hidden_dim),
        );
        return match client_cache {
            Some(slot) => slot.extract_hidden_states_routed(&eff, &query),
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states(&query)
            }
        };
    }
    if eff.allow_synthetic_fallback {
        return Ok(synthetic_hidden_states(
            prompt,
            16,
            expected_hidden_dim,
            &["l_out-12", "l_out-18", "l_out-24", "l_out-30", "result_norm"],
        ));
    }
    Err(Error::Config(format!(
        "p-h3-image Qwen3-VL-4B hidden states require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Convenience wrapper for [`resolve_p_h3_image_hidden_states_cached`] without a persistent cache.
pub fn resolve_p_h3_image_hidden_states(
    config: &LlmClientConfig,
    precomputed_override: Option<&Path>,
    prompt: &str,
    references: Vec<LlmRefMedia>,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    resolve_p_h3_image_hidden_states_cached(
        config,
        None,
        precomputed_override,
        prompt,
        references,
        expected_hidden_dim,
    )
}

/// Resolve `flux-3-klein` Qwen3-VL-4B concatenated layers `[4, 8, 12, 16, 20, 24, 28, 32]` hidden
/// states via `cozy-llama` or precomputed `.safetensors` override (refusing silent fallback!).
pub fn resolve_flux3_klein_hidden_states_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        return load_precomputed_hidden_states(path, Some(expected_hidden_dim));
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::flux3_klein_qwen3_vl(prompt, Some(expected_hidden_dim));
        return match client_cache {
            Some(slot) => slot.extract_hidden_states_routed(&eff, &query),
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states(&query)
            }
        };
    }
    if eff.allow_synthetic_fallback {
        return Ok(synthetic_hidden_states(
            prompt,
            flux_3_klein::FLUX3_PAD_MULTIPLE,
            expected_hidden_dim,
            &["hf-4", "hf-8", "hf-12", "hf-16", "hf-20", "hf-24", "hf-28", "hf-32"],
        ));
    }
    Err(Error::Config(format!(
        "FLUX.3 Klein Qwen3-VL-4B hidden states require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Convenience wrapper for [`resolve_flux3_klein_hidden_states_cached`] without a persistent cache.
pub fn resolve_flux3_klein_hidden_states(
    config: &LlmClientConfig,
    precomputed_override: Option<&Path>,
    prompt: &str,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    resolve_flux3_klein_hidden_states_cached(
        config,
        None,
        precomputed_override,
        prompt,
        expected_hidden_dim,
    )
}

/// Resolve `krea-2` Qwen3-VL-4B 12-layer tapped hidden states via `cozy-llama` or precomputed
/// `.safetensors` override (refusing silent fallback!).
pub fn resolve_krea2_hidden_states_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    resolve_krea2_hidden_states_with_pictures_cached(
        config,
        client_cache,
        precomputed_override,
        prompt,
        Vec::new(),
        false,
        expected_hidden_dim,
    )
}

/// Resolve multimodal `krea-2` Qwen3-VL-4B 12-layer tapped hidden states with optional grounded
/// reference/control RGB images via `cozy-llama` or precomputed `.safetensors` override.
#[allow(clippy::too_many_arguments)]
pub fn resolve_krea2_hidden_states_with_pictures_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    images: Vec<LlmRgbImage>,
    labels: bool,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        return load_precomputed_hidden_states(path, Some(expected_hidden_dim));
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::krea2_qwen3_vl_with_pictures(
            prompt,
            images,
            labels,
            Some(expected_hidden_dim),
        );
        return match client_cache {
            Some(slot) => slot.extract_hidden_states_routed(&eff, &query),
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states(&query)
            }
        };
    }
    if eff.allow_synthetic_fallback {
        return Ok(synthetic_hidden_states(
            prompt,
            16,
            expected_hidden_dim,
            &[
                "l_out-1", "l_out-4", "l_out-7", "l_out-10", "l_out-13", "l_out-16",
                "l_out-19", "l_out-22", "l_out-25", "l_out-28", "l_out-31", "l_out-34",
            ],
        ));
    }
    Err(Error::Config(format!(
        "Krea 2 Qwen3-VL-4B hidden states require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Convenience wrapper for [`resolve_krea2_hidden_states_cached`] without a persistent cache.
pub fn resolve_krea2_hidden_states(
    config: &LlmClientConfig,
    precomputed_override: Option<&Path>,
    prompt: &str,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    resolve_krea2_hidden_states_cached(
        config,
        None,
        precomputed_override,
        prompt,
        expected_hidden_dim,
    )
}

/// Resolve `moss-image` Qwen3.5-9B `FinalNorm` hidden states using an already-checked-out
/// `Option<CozyLlamaClient>` (allowing CFG positive + negative prompt encoding to share one
/// TE residency window without triggering post-TE reclaim between them).
pub fn resolve_moss_image_hidden_states_with_client(
    config: &LlmClientConfig,
    client: &mut Option<CozyLlamaClient>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        return load_precomputed_hidden_states(path, Some(expected_hidden_dim));
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::moss_image_qwen35(prompt, Some(expected_hidden_dim));
        return CozyLlamaClient::extract_reusing(client, &eff, &query);
    }
    if eff.allow_synthetic_fallback {
        return Ok(synthetic_hidden_states(
            prompt,
            16,
            expected_hidden_dim,
            &["result_norm"],
        ));
    }
    Err(Error::Config(format!(
        "MOSS-Image Qwen3.5-9B hidden states require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Resolve `moss-image` Qwen3.5-9B `FinalNorm` hidden states via `cozy-llama` or precomputed
/// `.safetensors` override (refusing silent fallback!).
pub fn resolve_moss_image_hidden_states_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if precomputed_override.is_some() || eff.precomputed_safetensors.is_some() {
        let mut local = None;
        return resolve_moss_image_hidden_states_with_client(
            &eff,
            &mut local,
            precomputed_override,
            prompt,
            expected_hidden_dim,
        );
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::moss_image_qwen35(prompt, Some(expected_hidden_dim));
        return match client_cache {
            Some(slot) => slot.extract_hidden_states_routed(&eff, &query),
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states(&query)
            }
        };
    }
    match client_cache {
        Some(slot) => slot.with_checked_out_routed(&eff, |c, cfg| {
            resolve_moss_image_hidden_states_with_client(
                cfg,
                c,
                precomputed_override,
                prompt,
                expected_hidden_dim,
            )
        }),
        None => {
            let mut local = None;
            resolve_moss_image_hidden_states_with_client(
                &eff,
                &mut local,
                precomputed_override,
                prompt,
                expected_hidden_dim,
            )
        }
    }
}

/// Convenience wrapper for [`resolve_moss_image_hidden_states_cached`] without a persistent cache.
pub fn resolve_moss_image_hidden_states(
    config: &LlmClientConfig,
    precomputed_override: Option<&Path>,
    prompt: &str,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    resolve_moss_image_hidden_states_cached(
        config,
        None,
        precomputed_override,
        prompt,
        expected_hidden_dim,
    )
}

/// Assemble Fibo 2.0's 6 text conditioning bundles (`[6, S, 3 * layer_dim]` BF16) from the 15
/// unique tapped Qwen3-VL-4B decoder layers (`FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES`) in F32:
///
/// 1. For each token and each of the 15 unique layers (`layer_dim` floats), apply float32
///    unit-RMSNorm (`x * rsqrt(mean(x^2) + 1e-6)`) and cast to BF16.
/// 2. Concatenate 3 normalized layers per bundle according to `FIBO2_TEXT_BUNDLES_LAYER_OUT`:
///    `[[8,19,30], [4,15,26], [6,17,28], [8,19,30], [10,21,32], [12,23,34]]`.
pub fn assemble_fibo2_bundles_from_15_layers_f32(
    raw: &ExtractedHiddenStatesF32,
    layer_dim: usize,
) -> Result<fibo_2::Fibo2TextBundles> {
    const NUM_UNIQUE: usize = fibo_2::FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES.len();
    let expected_dim = NUM_UNIQUE
        .checked_mul(layer_dim)
        .ok_or_else(|| Error::Config("fibo2 layer_dim overflow".into()))?;
    if raw.hidden_dim != expected_dim {
        return Err(Error::Config(format!(
            "Fibo 2.0 15-layer hidden_dim ({}) != expected {expected_dim} (15 * {layer_dim})",
            raw.hidden_dim
        )));
    }
    let seq_len = raw.seq_len;
    if raw.data_f32.len() != seq_len * expected_dim {
        return Err(Error::Config(format!(
            "Fibo 2.0 F32 element count ({}) != expected {}",
            raw.data_f32.len(),
            seq_len * expected_dim
        )));
    }

    // 1. Per-layer float32 unit-RMSNorm (`eps = 1e-6`) -> BF16 `[15][seq_len * layer_dim * 2]`.
    let layer_bytes = seq_len * layer_dim * 2;
    let mut norm_layers: Vec<Vec<u8>> = (0..NUM_UNIQUE)
        .map(|_| Vec::with_capacity(layer_bytes))
        .collect();
    let inv_d = 1.0_f32 / (layer_dim as f32);
    for s in 0..seq_len {
        let row_base = s * expected_dim;
        for (u, dst) in norm_layers.iter_mut().enumerate() {
            let src = &raw.data_f32[row_base + u * layer_dim..row_base + (u + 1) * layer_dim];
            let mean_sq: f32 = src.iter().map(|&v| v * v).sum::<f32>() * inv_d;
            let inv_rms = 1.0_f32 / (mean_sq + 1e-6_f32).sqrt();
            for &v in src {
                dst.extend_from_slice(&f32_to_bf16_bits(v * inv_rms).to_le_bytes());
            }
        }
    }

    // Map each bundle's 3 `l_out` indices into indices `0..15` within `FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES`.
    let unique = &fibo_2::FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES;
    let cap_feat_dim = layer_dim * 3;
    let row_layer_bytes = layer_dim * 2;
    let bundles_bf16: [Vec<u8>; 6] = std::array::from_fn(|b_idx| {
        let tri = fibo_2::FIBO2_TEXT_BUNDLES_LAYER_OUT[b_idx];
        let u_idx = [
            unique.iter().position(|&x| x == tri[0]).expect("valid l_out"),
            unique.iter().position(|&x| x == tri[1]).expect("valid l_out"),
            unique.iter().position(|&x| x == tri[2]).expect("valid l_out"),
        ];
        let mut out = Vec::with_capacity(seq_len * cap_feat_dim * 2);
        for s in 0..seq_len {
            let off = s * row_layer_bytes;
            for &ui in &u_idx {
                out.extend_from_slice(&norm_layers[ui][off..off + row_layer_bytes]);
            }
        }
        out
    });

    Ok(fibo_2::Fibo2TextBundles {
        bundles_bf16,
        seq_len,
        cap_feat_dim,
    })
}

/// Returns `true` when `cozy-llama`'s canonical result document describes a zero-serialization raw
/// binary hidden-state tensor (`HiddenStateSpoolFormat::Bin`).
fn is_raw_bin_artifact(canon: &Value, artifact_filename: &str) -> bool {
    canon
        .get("artifact")
        .and_then(|a| a.get("format"))
        .and_then(Value::as_str)
        .is_some_and(|fmt| fmt.eq_ignore_ascii_case("bin") || fmt.eq_ignore_ascii_case("raw"))
        || artifact_filename
            .to_ascii_lowercase()
            .ends_with(".bin")
}

fn parse_bin_shape_and_dtype(
    canon: &Value,
    expected_hidden_dim: Option<usize>,
) -> Result<(usize, usize, String)> {
    let shape_arr = canon
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            Error::Config("cozy-llama raw bin result.json missing `shape` array".into())
        })?;
    let mut dims = Vec::with_capacity(shape_arr.len());
    for v in shape_arr {
        let d = v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| {
                Error::Config(format!("invalid dimension {v:?} in cozy-llama raw bin shape"))
            })?;
        dims.push(d);
    }
    let (seq_len, hidden_dim) = match dims.as_slice() {
        [s, d] => (*s, *d),
        [1, s, d] => (*s, *d),
        other => {
            return Err(Error::Config(format!(
                "raw bin hidden_states shape must be [S, D] or [1, S, D], got {other:?}"
            )));
        }
    };
    if seq_len == 0 || hidden_dim == 0 {
        return Err(Error::Config(format!(
            "raw bin hidden_states tensor must be non-empty, got [{seq_len}, {hidden_dim}]"
        )));
    }
    if let Some(exp_d) = expected_hidden_dim
        && hidden_dim != exp_d
    {
        return Err(Error::Config(format!(
            "hidden_states hidden_dim ({hidden_dim}) != expected ({exp_d})"
        )));
    }
    let dtype = canon
        .get("dtype")
        .and_then(Value::as_str)
        .unwrap_or("bf16")
        .to_ascii_lowercase();
    Ok((seq_len, hidden_dim, dtype))
}

/// Decode zero-serialization raw `.bin` hidden-state tensor bytes returned by `cozy-llama`
/// (`HiddenStateSpoolFormat::Bin`), moving BF16 buffers with zero extra copy.
pub fn parse_hidden_states_bin(
    raw_bytes: Vec<u8>,
    canon: &Value,
    expected_hidden_dim: Option<usize>,
) -> Result<ExtractedHiddenStates> {
    let (seq_len, hidden_dim, dtype) = parse_bin_shape_and_dtype(canon, expected_hidden_dim)?;
    let elems = seq_len
        .checked_mul(hidden_dim)
        .ok_or_else(|| Error::Config("hidden_states element count overflow".into()))?;
    let hidden_states_bf16 = match dtype.as_str() {
        "bf16" => {
            let expected = elems
                .checked_mul(2)
                .ok_or_else(|| Error::Config("BF16 hidden_states byte length overflow".into()))?;
            if raw_bytes.len() != expected {
                return Err(Error::Config(format!(
                    "raw bin BF16 hidden_states byte length {} != expected {expected}",
                    raw_bytes.len()
                )));
            }
            raw_bytes
        }
        "f32" => {
            let expected = elems
                .checked_mul(4)
                .ok_or_else(|| Error::Config("F32 hidden_states byte length overflow".into()))?;
            if raw_bytes.len() != expected {
                return Err(Error::Config(format!(
                    "raw bin F32 hidden_states byte length {} != expected {expected}",
                    raw_bytes.len()
                )));
            }
            let mut bf16 = Vec::with_capacity(elems * 2);
            for &chunk in raw_bytes.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            bf16
        }
        other => {
            return Err(Error::Config(format!(
                "unsupported raw bin hidden_states dtype {other:?} (expected bf16 or f32)"
            )));
        }
    };

    let token_tags = canon
        .get("token_tags")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_u64)
                .map(|n| u8::try_from(n).unwrap_or(1))
                .collect::<Vec<u8>>()
        })
        .filter(|tags| tags.len() == seq_len)
        .unwrap_or_else(|| vec![1u8; seq_len]);

    let attention_mask = canon
        .get("attention_mask")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_u64)
                .map(|n| u8::from(n != 0))
                .collect::<Vec<u8>>()
        })
        .filter(|mask| mask.len() == seq_len);

    let image_pad_mask = canon
        .get("image_pad_mask")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_bool).collect::<Vec<bool>>())
        .filter(|mask| mask.len() == seq_len);

    let captured_layers = canon
        .get("captured_layers")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect::<Vec<String>>()
        })
        .unwrap_or_default();

    Ok(ExtractedHiddenStates {
        hidden_states_bf16,
        seq_len,
        hidden_dim,
        token_tags,
        attention_mask,
        image_pad_mask,
        captured_layers,
    })
}

/// Decode zero-serialization raw `.bin` float32 (or BF16 upcast) hidden-state tensor bytes
/// returned by `cozy-llama` (`HiddenStateSpoolFormat::Bin`).
pub fn parse_hidden_states_bin_f32(
    raw_bytes: &[u8],
    canon: &Value,
    expected_hidden_dim: Option<usize>,
) -> Result<ExtractedHiddenStatesF32> {
    let (seq_len, hidden_dim, dtype) = parse_bin_shape_and_dtype(canon, expected_hidden_dim)?;
    let elems = seq_len
        .checked_mul(hidden_dim)
        .ok_or_else(|| Error::Config("hidden_states element count overflow".into()))?;
    let data_f32 = match dtype.as_str() {
        "f32" => {
            let expected = elems
                .checked_mul(4)
                .ok_or_else(|| Error::Config("F32 hidden_states byte length overflow".into()))?;
            if raw_bytes.len() != expected {
                return Err(Error::Config(format!(
                    "raw bin F32 hidden_states byte length {} != expected {expected}",
                    raw_bytes.len()
                )));
            }
            raw_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&chunk| f32::from_le_bytes(chunk))
                .collect()
        }
        "bf16" => {
            let expected = elems
                .checked_mul(2)
                .ok_or_else(|| Error::Config("BF16 hidden_states byte length overflow".into()))?;
            if raw_bytes.len() != expected {
                return Err(Error::Config(format!(
                    "raw bin BF16 hidden_states byte length {} != expected {expected}",
                    raw_bytes.len()
                )));
            }
            raw_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&chunk| bf16_bits_to_f32(u16::from_le_bytes(chunk)))
                .collect()
        }
        other => {
            return Err(Error::Config(format!(
                "unsupported raw bin hidden_states dtype {other:?} (expected f32 or bf16)"
            )));
        }
    };
    let captured_layers = canon
        .get("captured_layers")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect::<Vec<String>>()
        })
        .unwrap_or_default();
    Ok(ExtractedHiddenStatesF32 {
        data_f32,
        seq_len,
        hidden_dim,
        captured_layers,
    })
}

/// Parse raw float32 hidden states from `cozy-llama`'s safetensors payload (`F32` exact or `BF16`
/// upcasted for precomputed fixtures).
pub fn parse_hidden_states_safetensors_f32(
    bytes: &[u8],
    expected_hidden_dim: Option<usize>,
) -> Result<ExtractedHiddenStatesF32> {
    if bytes.len() < 8 {
        return Err(Error::Config(
            "hidden-states safetensors file is truncated (< 8 bytes)".into(),
        ));
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
    let data_start = 8usize
        .checked_add(header_len)
        .ok_or_else(|| Error::Config("safetensors header length overflow".into()))?;
    if header_len == 0 || data_start > bytes.len() {
        return Err(Error::Config(format!(
            "invalid safetensors header length {header_len} for {} total bytes",
            bytes.len()
        )));
    }
    let header: Value = serde_json::from_slice(&bytes[8..data_start])
        .map_err(|e| Error::Config(format!("invalid safetensors JSON header: {e}")))?;
    let header_obj = header
        .as_object()
        .ok_or_else(|| Error::Config("safetensors header must be a JSON object".into()))?;
    let data = &bytes[data_start..];

    let captured_layers = header_obj
        .get("__metadata__")
        .and_then(|m| m.get("captured_layers"))
        .and_then(Value::as_str)
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    let (hs_dtype, hs_shape, hs_slice) = read_safetensors_entry(header_obj, data, "hidden_states")?;
    let (seq_len, hidden_dim) = match hs_shape.as_slice() {
        [s, d] => (*s, *d),
        [1, s, d] => (*s, *d),
        other => {
            return Err(Error::Config(format!(
                "hidden_states tensor shape must be [S, D] or [1, S, D], got {other:?}"
            )));
        }
    };
    if seq_len == 0 || hidden_dim == 0 {
        return Err(Error::Config(format!(
            "hidden_states tensor must be non-empty, got [{seq_len}, {hidden_dim}]"
        )));
    }
    if let Some(exp_d) = expected_hidden_dim
        && hidden_dim != exp_d
    {
        return Err(Error::Config(format!(
            "hidden_states hidden_dim ({hidden_dim}) != expected ({exp_d})"
        )));
    }
    let elems = seq_len
        .checked_mul(hidden_dim)
        .ok_or_else(|| Error::Config("hidden_states element count overflow".into()))?;
    let data_f32 = match hs_dtype.as_str() {
        "F32" => {
            let expected = elems * 4;
            if hs_slice.len() != expected {
                return Err(Error::Config(format!(
                    "F32 hidden_states byte length {} != expected {expected}",
                    hs_slice.len()
                )));
            }
            hs_slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&chunk| f32::from_le_bytes(chunk))
                .collect()
        }
        "BF16" => {
            let expected = elems * 2;
            if hs_slice.len() != expected {
                return Err(Error::Config(format!(
                    "BF16 hidden_states byte length {} != expected {expected}",
                    hs_slice.len()
                )));
            }
            hs_slice
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&chunk| bf16_bits_to_f32(u16::from_le_bytes(chunk)))
                .collect()
        }
        other => {
            return Err(Error::Config(format!(
                "unsupported hidden_states safetensors dtype {other:?} (expected F32 or BF16)"
            )));
        }
    };

    Ok(ExtractedHiddenStatesF32 {
        data_f32,
        seq_len,
        hidden_dim,
        captured_layers,
    })
}

/// Resolve Fibo 2.0's 6 normalized `[6, S, 3 * layer_dim]` BF16 text bundles via `cozy-llama`
/// (`LlmHiddenStateQuery::fibo2`, 15 unique layers in F32 + unit-RMSNorm) or precomputed
/// `.safetensors` override (refusing silent fallback!).
#[allow(clippy::too_many_arguments)]
pub fn resolve_fibo2_bundles_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    images: Vec<LlmRgbImage>,
    layer_dim: usize,
) -> Result<fibo_2::Fibo2TextBundles> {
    let expected_15_dim = fibo_2::FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES.len() * layer_dim;
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        let bytes = fs::read(path).map_err(|e| {
            Error::Config(format!(
                "failed to read precomputed Fibo 2.0 hidden states {}: {e}",
                path.display()
            ))
        })?;
        let raw = parse_hidden_states_safetensors_f32(&bytes, Some(expected_15_dim))?;
        return assemble_fibo2_bundles_from_15_layers_f32(&raw, layer_dim);
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::fibo2(prompt, images, Some(expected_15_dim));
        let raw = match client_cache {
            Some(slot) => slot.with_checked_out_routed(&eff, |c, cfg| {
                CozyLlamaClient::extract_f32_reusing(c, cfg, &query)
            })?,
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states_f32(&query)?
            }
        };
        return assemble_fibo2_bundles_from_15_layers_f32(&raw, layer_dim);
    }
    if eff.allow_synthetic_fallback {
        let seq_len = 16usize;
        let mut data_f32 = Vec::with_capacity(seq_len * expected_15_dim);
        let seed_bias = (prompt.len() as f32) * 0.01;
        for i in 0..(seq_len * expected_15_dim) {
            data_f32.push((((i as f32) * 0.017 + seed_bias).sin()) * 0.5);
        }
        let raw = ExtractedHiddenStatesF32 {
            data_f32,
            seq_len,
            hidden_dim: expected_15_dim,
            captured_layers: fibo_2::FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES
                .iter()
                .map(|l| format!("l_out-{l}"))
                .collect(),
        };
        return assemble_fibo2_bundles_from_15_layers_f32(&raw, layer_dim);
    }
    Err(Error::Config(format!(
        "Fibo 2.0 Qwen3-VL-4B 15-layer hidden states require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Optionally invoke `minimaxai/minimax-h3-image-pe@0.1.0` via `cozy-llama`'s `generate`
/// endpoint (up to [`minimax_h3::image_h3::H3_IMAGE_PE_ATTEMPTS`] attempts at `seed + attempt`)
/// and parse its `{expanded_caption, [target_]aspect_ratio}` response.
#[allow(clippy::too_many_arguments)]
pub fn resolve_minimax_h3_image_expander_caption(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    chat_prompt: &str,
    ratio_key: &str,
    images: &[LlmRgbImage],
    seed: u64,
) -> Result<Option<minimax_h3::image_h3::H3ImageExpansion>> {
    let eff = config.with_env_defaults();
    if eff.endpoint.is_none() && !eff.auto_spawn {
        return Err(Error::Config(format!(
            "MiniMax-H3-Image prompt expander requires a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`)"
        )));
    }
    for attempt in 0..minimax_h3::image_h3::H3_IMAGE_PE_ATTEMPTS {
        let attempt_seed = seed.wrapping_add(attempt as u64) & ((1u64 << 63) - 1);
        let query = LlmGenerateQuery::minimax_h3_image_expander(
            chat_prompt.to_owned(),
            images.to_vec(),
            attempt_seed,
        );
        let raw_text = match client_cache {
            Some(slot) => slot.with_checked_out_routed(&eff, |c, cfg| {
                CozyLlamaClient::generate_caption_reusing(c, cfg, &query)
            })?,
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.generate_caption(&query)?
            }
        };
        if let Some(found) =
            minimax_h3::image_h3::parse_h3_image_pe_answer(&raw_text, ratio_key, true)
        {
            return Ok(Some(found));
        }
        tracing::warn!(
            attempt = attempt + 1,
            total_attempts = minimax_h3::image_h3::H3_IMAGE_PE_ATTEMPTS,
            raw_chars = raw_text.chars().count(),
            has_close_think = raw_text.contains("</think>"),
            "minimax-h3-image prompt expander attempt produced no parseable caption"
        );
    }
    Ok(None)
}

/// Invoke `Qwen-Image-2.1-PE-T2I` or `Qwen-Image-2.1-PE-I2I` via `cozy-llama`'s `generate`
/// endpoint (matching `QwenLM/Qwen-Image-2.1@ab96caa9` `prompt_rewrite/pe_core.py`) and parse its
/// `{rewritten_prompt, wh_ratio?, ratio_follow?}` JSON answer after `</think>`.
pub fn resolve_qwen_image_2_expander_caption(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    chat_prompt: &str,
    images: &[LlmRgbImage],
    seed: u64,
) -> Result<Option<qwen_image_2::Qwen2PromptRewrite>> {
    let eff = config.with_env_defaults();
    if eff.endpoint.is_none() && !eff.auto_spawn {
        return Err(Error::Config(format!(
            "Qwen-Image 2.1 prompt enhancer requires a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`)"
        )));
    }
    let query =
        LlmGenerateQuery::qwen_image_2_expander(chat_prompt.to_owned(), images.to_vec(), seed);
    let raw_text = match client_cache {
        Some(slot) => slot.with_checked_out_routed(&eff, |c, cfg| {
            CozyLlamaClient::generate_caption_reusing(c, cfg, &query)
        })?,
        None => {
            let mut client = CozyLlamaClient::connect(&eff)?;
            client.generate_caption(&query)?
        }
    };
    if let Some(found) = qwen_image_2::parse_qwen2_pe_answer(&raw_text, images.len(), true) {
        return Ok(Some(found));
    }
    tracing::warn!(
        raw_chars = raw_text.chars().count(),
        has_close_think = raw_text.contains("</think>"),
        "qwen-image-2 prompt enhancer produced no parseable JSON rewrite"
    );
    Ok(None)
}

/// Optionally invoke `briaai/fibo-vlm` or `briaai/fibo-edit-vlm` via `cozy-llama`'s `generate`
/// endpoint and clean the returned structured JSON caption via `fibo_2::clean_upsampler_caption`.
pub fn resolve_fibo2_upsampler_caption(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    prompt: &str,
    edit_image: Option<LlmRgbImage>,
    seed: u64,
) -> Result<String> {
    let is_edit = edit_image.is_some();
    let eff = config.with_env_defaults();
    if eff.endpoint.is_none() && !eff.auto_spawn {
        return Err(Error::Config(format!(
            "Fibo 2.0 prompt upsampler requires a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`)"
        )));
    }
    let query = LlmGenerateQuery::fibo2_upsampler(prompt, edit_image, seed);
    let raw_text = match client_cache {
        Some(slot) => slot.with_checked_out_routed(&eff, |c, cfg| {
            CozyLlamaClient::generate_caption_reusing(c, cfg, &query)
        })?,
        None => {
            let mut client = CozyLlamaClient::connect(&eff)?;
            client.generate_caption(&query)?
        }
    };
    fibo_2::clean_upsampler_caption_with_fallback(&raw_text, is_edit, Some(prompt))
}

/// Invoke Ideogram 4.6 dev's Magic Prompt LoRA (`ideogram-ai/ideogram-4-6-magic-prompt-lora@0.1.0`
/// baked onto `qwen/qwen3-vl-8b-instruct@0.1.1`) via `cozy-llama`'s `generate` endpoint.
///
/// Matches upstream `ideogram-ai/Ideogram-4.6-dev-prompt-enhancer/block.py` and
/// `ideogram-oss/ideogram4.6/src/ideogram4/lora_magic_prompt.py`:
/// - **Text-to-image** (`ref_images.is_empty()`): 2 LLM calls (`text_to_image_brief` ->
///   `text_to_image_caption`), returning the compact schema-ordered JSON caption with
///   `"aspect_ratio"` and `"bbox"` removed.
/// - **Image-to-image / Edit** (`!ref_images.is_empty()`): 1 multimodal VLM call with
///   shrunk reference images (`max_side <= 1024`) and original lowest-terms aspect ratios,
///   returning compact `{"instruction_caption":{...}}` JSON (`target_canvas` removed).
#[allow(clippy::too_many_arguments)]
pub fn resolve_ideogram46_magic_prompt_caption(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    prompt: &str,
    width: u32,
    height: u32,
    ref_images: &[(u32, u32, &[u8])],
    systems: &ideogram_4_6::Ideogram46MagicPromptSystems,
    seed: u64,
) -> Result<String> {
    let eff = config.with_env_defaults();
    if eff.endpoint.is_none() && !eff.auto_spawn {
        return Err(Error::Config(format!(
            "Ideogram 4.6 Magic Prompt requires a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`)"
        )));
    }

    if !ref_images.is_empty() {
        let mut ref_sizes = Vec::with_capacity(ref_images.len());
        let mut llm_imgs = Vec::with_capacity(ref_images.len());
        for &(w, h, rgb) in ref_images {
            ref_sizes.push((w, h));
            let (sw, sh) = ideogram_4_6::shrink_reference_dimensions(w, h);
            let rgb_vec = if sw == w && sh == h {
                rgb.to_vec()
            } else {
                let src_img =
                    strassen_media::image::RgbImage::new(w as usize, h as usize, rgb.to_vec())
                        .map_err(|e| Error::Media(format!("magic prompt reference image: {e}")))?;
                ideogram_4_6::resize_rgb8_bicubic(&src_img, sw as usize, sh as usize).data
            };
            llm_imgs.push(LlmRgbImage::new(sw, sh, rgb_vec)?);
        }
        let chat_prompt = ideogram_4_6::format_magic_prompt_i2i_chat(
            &systems.image_to_image,
            prompt,
            &ref_sizes,
        )?;
        let query = LlmGenerateQuery::ideogram46_magic_prompt(chat_prompt, llm_imgs, seed);
        let raw_edit = match client_cache {
            Some(slot) => slot.with_checked_out_routed(&eff, |c, cfg| {
                CozyLlamaClient::generate_caption_reusing(c, cfg, &query)
            }),
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.generate_caption(&query)
            }
        }?;
        return ideogram_4_6::parse_magic_prompt_instruction_caption(&raw_edit);
    }

    let ar = ideogram_4_6::lowest_terms_aspect_ratio(width, height)?;
    let brief_prompt = ideogram_4_6::format_magic_prompt_t2i_chat(&systems.t2i_brief, &ar, prompt);
    let brief_query = LlmGenerateQuery::ideogram46_magic_prompt(brief_prompt, Vec::new(), seed);

    // Keep a single `cozy-llama` client checkout across both T2I calls (`brief` -> `caption`) so
    // the LoRA-baked Magic Prompt model is never unloaded and reloaded between step 1 and step 2
    // under tight 24/32 GB GPU headroom.
    let run_t2i = |run_call: &mut dyn FnMut(&LlmGenerateQuery) -> Result<String>| -> Result<String> {
        let raw_brief = run_call(&brief_query)?;
        let brief = ideogram_4_6::parse_magic_prompt_brief(&raw_brief)?;

        let caption_prompt =
            ideogram_4_6::format_magic_prompt_t2i_chat(&systems.t2i_caption, &ar, &brief);
        let caption_query =
            LlmGenerateQuery::ideogram46_magic_prompt(caption_prompt, Vec::new(), seed);
        let raw_caption = run_call(&caption_query)?;
        ideogram_4_6::parse_magic_prompt_t2i_caption(&raw_caption)
    };

    match client_cache {
        Some(slot) => slot.with_checked_out_routed(&eff, |c, cfg| {
            let mut call =
                |q: &LlmGenerateQuery| CozyLlamaClient::generate_caption_reusing(c, cfg, q);
            run_t2i(&mut call)
        }),
        None => {
            let mut client = CozyLlamaClient::connect(&eff)?;
            let mut call = |q: &LlmGenerateQuery| client.generate_caption(q);
            run_t2i(&mut call)
        }
    }
}

/// Resolve `anima` Qwen3-0.6B `FinalNorm` hidden states via `cozy-llama` or precomputed
/// `.safetensors` override (refusing silent fallback!).
///
/// Empty prompts (`prompt.is_empty()`) return a `[1, expected_hidden_dim]` zero BF16 tensor
/// with `attention_mask = [0]`, matching Diffusers `AnimaTextEncoderStep._get_qwen_prompt_embeds`.
pub fn resolve_anima_hidden_states_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        return load_precomputed_hidden_states(path, Some(expected_hidden_dim));
    }
    if prompt.is_empty() {
        return Ok(ExtractedHiddenStates {
            hidden_states_bf16: vec![0u8; expected_hidden_dim * 2],
            seq_len: 1,
            hidden_dim: expected_hidden_dim,
            token_tags: vec![1u8],
            attention_mask: Some(vec![0u8]),
            image_pad_mask: None,
            captured_layers: vec!["result_norm".to_owned()],
        });
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let query = LlmHiddenStateQuery::anima_qwen3(prompt, Some(expected_hidden_dim));
        return match client_cache {
            Some(slot) => slot.extract_hidden_states_routed(&eff, &query),
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states(&query)
            }
        };
    }
    if eff.allow_synthetic_fallback {
        return Ok(synthetic_hidden_states(
            prompt,
            8,
            expected_hidden_dim,
            &["result_norm"],
        ));
    }
    Err(Error::Config(format!(
        "Anima Qwen3-0.6B hidden states require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Convenience wrapper for [`resolve_anima_hidden_states_cached`] without a persistent cache.
pub fn resolve_anima_hidden_states(
    config: &LlmClientConfig,
    precomputed_override: Option<&Path>,
    prompt: &str,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    resolve_anima_hidden_states_cached(
        config,
        None,
        precomputed_override,
        prompt,
        expected_hidden_dim,
    )
}

/// Load a precomputed hidden-states `.safetensors` file from disk.
pub fn load_precomputed_hidden_states(
    path: &Path,
    expected_hidden_dim: Option<usize>,
) -> Result<ExtractedHiddenStates> {
    let bytes = fs::read(path).map_err(|e| {
        Error::Config(format!(
            "failed to read precomputed hidden states {}: {e}",
            path.display()
        ))
    })?;
    parse_hidden_states_safetensors(&bytes, expected_hidden_dim)
}

/// Parse a `cozy-llama` hidden-state safetensors payload (`hidden_states`, optional `token_tags`,
/// `attention_mask`, `image_pad_mask`, and `__metadata__`).
///
/// Accepts both `BF16` and `F32` `hidden_states` tensors of shape `[S, D]` or `[1, S, D]` and
/// normalizes them to tightly-packed little-endian BF16 bytes `[S, D]`.
pub fn parse_hidden_states_safetensors(
    bytes: &[u8],
    expected_hidden_dim: Option<usize>,
) -> Result<ExtractedHiddenStates> {
    if bytes.len() < 8 {
        return Err(Error::Config(
            "hidden-states safetensors file is truncated (< 8 bytes)".into(),
        ));
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
    let data_start = 8usize
        .checked_add(header_len)
        .ok_or_else(|| Error::Config("safetensors header length overflow".into()))?;
    if header_len == 0 || data_start > bytes.len() {
        return Err(Error::Config(format!(
            "invalid safetensors header length {header_len} for {} total bytes",
            bytes.len()
        )));
    }

    let header: Value = serde_json::from_slice(&bytes[8..data_start])
        .map_err(|e| Error::Config(format!("invalid safetensors JSON header: {e}")))?;
    let header_obj = header
        .as_object()
        .ok_or_else(|| Error::Config("safetensors header must be a JSON object".into()))?;
    let data = &bytes[data_start..];

    let captured_layers = header_obj
        .get("__metadata__")
        .and_then(|m| m.get("captured_layers"))
        .and_then(Value::as_str)
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    let (hs_dtype, hs_shape, hs_slice) = read_safetensors_entry(header_obj, data, "hidden_states")?;
    let (seq_len, hidden_dim) = match hs_shape.as_slice() {
        [s, d] => (*s, *d),
        [1, s, d] => (*s, *d),
        other => {
            return Err(Error::Config(format!(
                "hidden_states tensor shape must be [S, D] or [1, S, D], got {other:?}"
            )));
        }
    };
    if seq_len == 0 || hidden_dim == 0 {
        return Err(Error::Config(format!(
            "hidden_states tensor must be non-empty, got [{seq_len}, {hidden_dim}]"
        )));
    }
    if let Some(exp_d) = expected_hidden_dim
        && hidden_dim != exp_d
    {
        return Err(Error::Config(format!(
            "hidden_states hidden_dim ({hidden_dim}) != expected ({exp_d})"
        )));
    }

    let elems = seq_len
        .checked_mul(hidden_dim)
        .ok_or_else(|| Error::Config("hidden_states element count overflow".into()))?;
    let hidden_states_bf16 = match hs_dtype.as_str() {
        "BF16" => {
            let expected = elems * 2;
            if hs_slice.len() != expected {
                return Err(Error::Config(format!(
                    "BF16 hidden_states byte length {} != expected {expected}",
                    hs_slice.len()
                )));
            }
            hs_slice.to_vec()
        }
        "F32" => {
            let expected = elems * 4;
            if hs_slice.len() != expected {
                return Err(Error::Config(format!(
                    "F32 hidden_states byte length {} != expected {expected}",
                    hs_slice.len()
                )));
            }
            let mut bf16 = Vec::with_capacity(elems * 2);
            for &chunk in hs_slice.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            bf16
        }
        other => {
            return Err(Error::Config(format!(
                "unsupported hidden_states safetensors dtype {other:?} (expected BF16 or F32)"
            )));
        }
    };

    let token_tags = if header_obj.contains_key("token_tags") {
        let (dtype, shape, slice) = read_safetensors_entry(header_obj, data, "token_tags")?;
        if dtype != "U8" || shape != [seq_len] || slice.len() != seq_len {
            return Err(Error::Config(format!(
                "token_tags must be U8[{seq_len}], got {dtype}{shape:?} ({} B)",
                slice.len()
            )));
        }
        slice.to_vec()
    } else {
        vec![1u8; seq_len]
    };

    let attention_mask = if header_obj.contains_key("attention_mask") {
        let (dtype, shape, slice) = read_safetensors_entry(header_obj, data, "attention_mask")?;
        if dtype != "U8" || shape != [seq_len] || slice.len() != seq_len {
            return Err(Error::Config(format!(
                "attention_mask must be U8[{seq_len}], got {dtype}{shape:?}"
            )));
        }
        Some(slice.to_vec())
    } else {
        None
    };

    let image_pad_mask = if header_obj.contains_key("image_pad_mask") {
        let (dtype, shape, slice) = read_safetensors_entry(header_obj, data, "image_pad_mask")?;
        if dtype != "U8" || shape != [seq_len] || slice.len() != seq_len {
            return Err(Error::Config(format!(
                "image_pad_mask must be U8[{seq_len}], got {dtype}{shape:?}"
            )));
        }
        Some(slice.iter().map(|&b| b != 0).collect())
    } else {
        None
    };

    Ok(ExtractedHiddenStates {
        hidden_states_bf16,
        seq_len,
        hidden_dim,
        token_tags,
        attention_mask,
        image_pad_mask,
        captured_layers,
    })
}

/// Encode [`ExtractedHiddenStates`] into `cozy-llama`'s exact safetensors wire format
/// (`cozy-llama.hidden_states/1`). Useful for tests and precomputed-embedding caches.
pub fn encode_hidden_states_safetensors(hs: &ExtractedHiddenStates) -> Result<Vec<u8>> {
    let expected = hs
        .seq_len
        .checked_mul(hs.hidden_dim)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| Error::Config("hidden_states byte length overflow".into()))?;
    if hs.hidden_states_bf16.len() != expected {
        return Err(Error::Config(format!(
            "hidden_states_bf16 len {} != expected {expected}",
            hs.hidden_states_bf16.len()
        )));
    }
    if hs.token_tags.len() != hs.seq_len {
        return Err(Error::Config(format!(
            "token_tags len {} != seq_len {}",
            hs.token_tags.len(),
            hs.seq_len
        )));
    }

    let mut header = BTreeMap::<String, Value>::new();
    header.insert(
        "__metadata__".into(),
        json!({
            "format": "cozy-llama.hidden_states/1",
            "dtype": "bf16",
            "captured_layers": hs.captured_layers.join(","),
        }),
    );

    let mut cursor = 0usize;
    let hs_end = cursor + hs.hidden_states_bf16.len();
    header.insert(
        "hidden_states".into(),
        json!({
            "dtype": "BF16",
            "shape": [hs.seq_len, hs.hidden_dim],
            "data_offsets": [cursor, hs_end],
        }),
    );
    cursor = hs_end;

    let tags_end = cursor + hs.token_tags.len();
    header.insert(
        "token_tags".into(),
        json!({
            "dtype": "U8",
            "shape": [hs.token_tags.len()],
            "data_offsets": [cursor, tags_end],
        }),
    );
    cursor = tags_end;

    if let Some(ref mask) = hs.attention_mask {
        let end = cursor + mask.len();
        header.insert(
            "attention_mask".into(),
            json!({
                "dtype": "U8",
                "shape": [mask.len()],
                "data_offsets": [cursor, end],
            }),
        );
        cursor = end;
    }

    let imask_u8: Option<Vec<u8>> = hs
        .image_pad_mask
        .as_ref()
        .map(|m| m.iter().map(|&b| u8::from(b)).collect());
    if let Some(ref imask) = imask_u8 {
        let end = cursor + imask.len();
        header.insert(
            "image_pad_mask".into(),
            json!({
                "dtype": "U8",
                "shape": [imask.len()],
                "data_offsets": [cursor, end],
            }),
        );
        cursor = end;
    }

    let header_bytes = serde_json::to_vec(&header)?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + cursor);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&hs.hidden_states_bf16);
    out.extend_from_slice(&hs.token_tags);
    if let Some(ref mask) = hs.attention_mask {
        out.extend_from_slice(mask);
    }
    if let Some(ref imask) = imask_u8 {
        out.extend_from_slice(imask);
    }
    Ok(out)
}

fn read_safetensors_entry<'a>(
    header: &serde_json::Map<String, Value>,
    data: &'a [u8],
    name: &str,
) -> Result<(String, Vec<usize>, &'a [u8])> {
    let entry = header
        .get(name)
        .and_then(Value::as_object)
        .ok_or_else(|| Error::Config(format!("safetensors missing tensor {name:?}")))?;
    let dtype = entry
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Config(format!("safetensors tensor {name:?} missing dtype")))?
        .to_owned();
    let shape: Vec<usize> = entry
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Config(format!("safetensors tensor {name:?} missing shape")))?
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| Error::Config(format!("invalid shape dim in {name:?}")))
        })
        .collect::<Result<_>>()?;
    let offsets = entry
        .get("data_offsets")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Config(format!("safetensors tensor {name:?} missing data_offsets")))?;
    if offsets.len() != 2 {
        return Err(Error::Config(format!(
            "safetensors tensor {name:?} data_offsets must have 2 elements"
        )));
    }
    let start = offsets[0]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| Error::Config(format!("invalid start offset in {name:?}")))?;
    let end = offsets[1]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| Error::Config(format!("invalid end offset in {name:?}")))?;
    if start > end || end > data.len() {
        return Err(Error::Config(format!(
            "safetensors tensor {name:?} offsets [{start}, {end}) out of bounds ({} B)",
            data.len()
        )));
    }
    Ok((dtype, shape, &data[start..end]))
}

/// Deterministic explicit opt-in synthetic hidden states (ONLY called when
/// `LlmClientConfig::allow_synthetic_fallback == true`).
pub fn synthetic_hidden_states(
    prompt: &str,
    seq_len: usize,
    hidden_dim: usize,
    layers: &[&str],
) -> ExtractedHiddenStates {
    let mut state = 0xcbf2_9ce4_8422_2325_u64;
    for &b in prompt.as_bytes() {
        state ^= u64::from(b);
        state = state.wrapping_mul(0x0100_0000_01b3);
    }
    if state == 0 {
        state = 0x9e37_79b9_7f4a_7c15;
    }
    let total = seq_len * hidden_dim;
    let mut bytes = Vec::with_capacity(total * 2);
    for _ in 0..total {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let x = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let u = ((x >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        bytes.extend_from_slice(&f32_to_bf16_bits(u * 0.1).to_le_bytes());
    }
    ExtractedHiddenStates {
        hidden_states_bf16: bytes,
        seq_len,
        hidden_dim,
        token_tags: vec![1u8; seq_len],
        attention_mask: Some(vec![1u8; seq_len]),
        image_pad_mask: None,
        captured_layers: layers.iter().map(|&s| s.to_owned()).collect(),
    }
}

/// Standard RFC 4648 base64 encoder (zero extra crate dependencies).
pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for c in chunks {
        let n = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
    }
    match rem {
        [a] => {
            let n = u32::from(*a) << 16;
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        }
        [a, b] => {
            let n = (u32::from(*a) << 16) | (u32::from(*b) << 8);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// Standard RFC 4648 base64 decoder rejecting malformed padding and non-base64 bytes.
pub fn decode_base64(input: &str) -> std::result::Result<Vec<u8>, String> {
    let cleaned: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if !cleaned.len().is_multiple_of(4) {
        return Err("base64 length must be a multiple of 4".into());
    }
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let chunks = cleaned.as_chunks::<4>().0;
    let total_chunks = chunks.len();
    let mut out = Vec::with_capacity(total_chunks * 3);
    for (idx, chunk) in chunks.iter().enumerate() {
        let is_last = idx + 1 == total_chunks;
        let a = val(chunk[0]).ok_or_else(|| "invalid base64 character".to_owned())?;
        let b = val(chunk[1]).ok_or_else(|| "invalid base64 character".to_owned())?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                return Err("malformed base64 padding".into());
            }
        } else {
            let c = val(chunk[2]).ok_or_else(|| "invalid base64 character".to_owned())?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] == b'=' {
                if !is_last {
                    return Err("malformed base64 padding".into());
                }
            } else {
                let d = val(chunk[3]).ok_or_else(|| "invalid base64 character".to_owned())?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

fn connect_local_stream(endpoint: &Path) -> io::Result<LocalStream> {
    #[cfg(unix)]
    {
        LocalStream::connect(endpoint)
    }
    #[cfg(windows)]
    {
        LocalStream::connect(endpoint).map_err(io::Error::from)
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn home_directory() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }
}

/// Locate the companion `cozy-llama` (or `cozy-llm` alias) binary using explicit inputs for
/// deterministic testing.
///
/// Search order:
/// 1. `explicit_bin` (`LlmClientConfig::companion_bin`),
/// 2. `env_bin` (`COZY_NATIVE_LLM_BIN`),
/// 3. sibling `cozy-llama` -> sibling `cozy-llm` next to `current_exe()`,
/// 4. `~/.cozy/bin/cozy-llama` -> `~/.cozy/bin/cozy-llm`.
#[cfg(test)]
pub(crate) fn discover_companion_llama_binary_with(
    explicit_bin: Option<&Path>,
    env_bin: Option<&Path>,
    exe_dir: Option<&Path>,
    home_dir: Option<&Path>,
    bin_names: &[&str],
) -> Result<PathBuf> {
    discover_companion_llama_binary_with_cozy_home(
        explicit_bin,
        env_bin,
        exe_dir,
        home_dir,
        None,
        bin_names,
    )
}

fn discover_companion_llama_binary_with_cozy_home(
    explicit_bin: Option<&Path>,
    env_bin: Option<&Path>,
    exe_dir: Option<&Path>,
    home_dir: Option<&Path>,
    cozy_home: Option<&Path>,
    bin_names: &[&str],
) -> Result<PathBuf> {
    if let Some(p) = explicit_bin {
        if p.as_os_str().is_empty() || !is_executable_file(p) {
            return Err(Error::TextEncoder(format!(
                "configured companion cozy-llama binary {} does not exist or is not executable; refusing silent fallback to random embeddings",
                p.display()
            )));
        }
        return Ok(p.to_path_buf());
    }

    if let Some(p) = env_bin {
        if p.as_os_str().is_empty() || !is_executable_file(p) {
            return Err(Error::TextEncoder(format!(
                "{ENV_COZY_NATIVE_LLM_BIN} points to {}, which does not exist or is not executable; refusing silent fallback to random embeddings",
                p.display()
            )));
        }
        return Ok(p.to_path_buf());
    }

    let mut searched = Vec::new();
    if let Some(dir) = exe_dir {
        for &name in bin_names {
            let candidate = dir.join(name);
            if is_executable_file(&candidate) {
                return Ok(candidate);
            }
            searched.push(candidate);
        }
    }
    let mut search_roots: Vec<PathBuf> = Vec::new();
    if let Some(root) = cozy_home {
        search_roots.push(root.to_path_buf());
    }
    if let Some(home) = home_dir {
        let default_cozy = home.join(".cozy");
        if !search_roots.contains(&default_cozy) {
            search_roots.push(default_cozy);
        }
    }
    let version_dir = format!("v{}", env!("CARGO_PKG_VERSION"));
    for root in search_roots {
        let sidecars_dir = root.join("sidecars").join(&version_dir);
        let legacy_bin_dir = root.join("bin");
        for bin_dir in [sidecars_dir, legacy_bin_dir] {
            for &name in bin_names {
                let candidate = bin_dir.join(name);
                if is_executable_file(&candidate) {
                    return Ok(candidate);
                }
                searched.push(candidate);
            }
        }
    }

    let searched_list = if searched.is_empty() {
        "<none>".to_owned()
    } else {
        searched
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    Err(Error::TextEncoder(format!(
        "failed to locate companion `cozy-llama` binary for auto-spawn (checked `{ENV_COZY_NATIVE_LLM_BIN}` and [{searched_list}]); set `{ENV_COZY_LLAMA_SOCKET}`, `--llm-socket`, or `{ENV_COZY_NATIVE_LLM_BIN}` — refusing silent fallback to random embeddings"
    )))
}

fn discover_companion_llama_binary(config: &LlmClientConfig) -> Result<PathBuf> {
    let env_bin = std::env::var_os(ENV_COZY_NATIVE_LLM_BIN)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    let home_dir = home_directory();
    let cozy_home = std::env::var_os("COZY_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    discover_companion_llama_binary_with_cozy_home(
        config.companion_bin.as_deref(),
        env_bin.as_deref(),
        exe_dir.as_deref(),
        home_dir.as_deref(),
        cozy_home.as_deref(),
        COMPANION_BIN_NAMES,
    )
}

/// Allocate an exclusively-owned, user-private (`0o700` on Unix) temporary directory and a short
/// IPC socket path (`cozy-llama-<pid>-<seq>.sock`, kept `< 90` bytes on Unix for macOS `SUN_LEN`).
fn create_companion_socket_dir(spool_root: Option<&Path>) -> Result<(PathBuf, PathBuf)> {
    let pid = std::process::id();
    let temp_dir = std::env::temp_dir();

    let mut bases: Vec<PathBuf> = Vec::new();
    if let Some(root) = spool_root
        && !root.as_os_str().is_empty()
    {
        if let Ok(meta) = fs::symlink_metadata(root)
            && meta.file_type().is_symlink()
        {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("refusing symlinked spool_root {}", root.display()),
            )));
        }
        bases.push(root.to_path_buf());
    }
    bases.push(temp_dir);
    #[cfg(unix)]
    {
        let slash_tmp = PathBuf::from("/tmp");
        if !bases.contains(&slash_tmp) {
            bases.push(slash_tmp);
        }
    }

    for _ in 0..32 {
        let seq = NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir_name = format!("cll-{pid}-{seq}");
        let sock_name = format!("cozy-llama-{pid}-{seq}.sock");

        let selected_base = bases.iter().find(|base| {
            #[cfg(unix)]
            {
                use std::os::unix::ffi::OsStrExt;
                let candidate = base.join(&dir_name).join(&sock_name);
                candidate.as_os_str().as_bytes().len() < MAX_UNIX_SOCKET_PATH_BYTES
            }
            #[cfg(not(unix))]
            {
                let _ = base;
                true
            }
        });

        let Some(base) = selected_base else {
            return Err(Error::Config(
                "failed to find a temporary directory producing a Unix socket path < 90 bytes for companion cozy-llama".into(),
            ));
        };

        if let Err(err) = fs::create_dir_all(base) {
            return Err(Error::Io(err));
        }
        let socket_dir = base.join(&dir_name);
        match fs::create_dir(&socket_dir) {
            Ok(()) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(&socket_dir, fs::Permissions::from_mode(0o700));
                }
                let socket_path = socket_dir.join(&sock_name);
                return Ok((socket_dir, socket_path));
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(Error::Io(e)),
        }
    }

    Err(Error::Io(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "failed to exclusively allocate temporary companion cozy-llama socket directory after 32 attempts",
    )))
}

fn read_stderr_excerpt(stderr_path: &Path) -> String {
    use std::io::{Seek as _, SeekFrom};

    const MAX_EXCERPT_BYTES: u64 = 4096;
    let Ok(link_meta) = fs::symlink_metadata(stderr_path) else {
        return String::new();
    };
    if link_meta.file_type().is_symlink() || !link_meta.file_type().is_file() {
        return String::new();
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.custom_flags(0x20000);
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.custom_flags(0x0100);
    }
    let Ok(mut file) = opts.open(stderr_path) else {
        return String::new();
    };
    let Ok(meta) = file.metadata() else {
        return String::new();
    };
    if !meta.is_file() {
        return String::new();
    }
    let truncated = meta.len() > MAX_EXCERPT_BYTES;
    if truncated
        && file
            .seek(SeekFrom::End(-(MAX_EXCERPT_BYTES as i64)))
            .is_err()
    {
        return String::new();
    }
    let mut bytes = Vec::with_capacity(meta.len().min(MAX_EXCERPT_BYTES) as usize);
    if file.take(MAX_EXCERPT_BYTES).read_to_end(&mut bytes).is_err() {
        return String::new();
    }
    let text = String::from_utf8_lossy(&bytes);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        String::new()
    } else if truncated {
        format!("; stderr (tail): ...{trimmed}")
    } else {
        format!("; stderr: {trimmed}")
    }
}

/// Compute the per-physical-GPU tag for a shared `cozy-llama` IPC socket, incorporating
/// `CUDA_VISIBLE_DEVICES` when set so multi-GPU workers (each seeing logical `cuda:0`) never
/// collide on the same socket filename.
pub(crate) fn shared_daemon_device_tag(
    devices: &str,
    cuda_visible_devices: Option<&str>,
) -> String {
    let logical_ord = parse_cuda_ordinal_for_llama(devices);
    let visible = cuda_visible_devices
        .map(str::trim)
        .filter(|v| !v.is_empty() && !v.eq_ignore_ascii_case("none") && *v != "-1");
    if let Some(vis) = visible {
        let entries: Vec<&str> = vis
            .split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .collect();
        let selected = match logical_ord {
            Some(ord) if (ord as usize) < entries.len() => entries[ord as usize],
            _ => vis,
        };
        if selected.len() <= 4 && selected.bytes().all(|b| b.is_ascii_digit()) {
            return format!("gpu{selected}");
        }
        let digest = tensorfs::sha256::hex_digest(selected.as_bytes());
        return format!("gpu-{}", &digest[..12]);
    }
    logical_ord
        .map(|ord| format!("gpu{ord}"))
        .unwrap_or_else(|| "cpu".to_owned())
}

/// Resolve the deterministic on-disk shared `cozy-llama` IPC endpoint for `device` (honoring
/// `COZY_LLAMA_SOCKET` / `COZY_LLM_SOCKET`, `COZY_LLAMA_SHARED`, and `COZY_LLAMA_SHARED_DIR`).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn shared_daemon_probe_endpoint_for_device(device: i32) -> Option<PathBuf> {
    if device < 0 {
        return None;
    }
    let mut env_cfg = LlmClientConfig::from_env();
    if let Some(ep) = env_cfg.endpoint {
        return Some(ep);
    }
    if !env_cfg.shared_daemon {
        return None;
    }
    env_cfg.devices = format!("cuda:{device}");
    Some(shared_daemon_socket_path(&env_cfg))
}

/// Compute the deterministic per-GPU shared `cozy-llama` IPC socket path for `config`.
pub(crate) fn shared_daemon_socket_path(config: &LlmClientConfig) -> PathBuf {
    let cuda_visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    shared_daemon_socket_path_with_visible(config, cuda_visible.as_deref())
}

pub(crate) fn shared_daemon_socket_path_with_visible(
    config: &LlmClientConfig,
    cuda_visible_devices: Option<&str>,
) -> PathBuf {
    let temp_dir = std::env::temp_dir();
    let xdg_runtime_dir = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let user_env = std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .ok();
    shared_daemon_socket_path_with_env(
        config,
        cuda_visible_devices,
        &temp_dir,
        xdg_runtime_dir.as_deref(),
        user_env.as_deref(),
    )
}

fn shared_daemon_socket_path_with_env(
    config: &LlmClientConfig,
    cuda_visible_devices: Option<&str>,
    temp_dir: &Path,
    xdg_runtime_dir: Option<&Path>,
    user_env: Option<&str>,
) -> PathBuf {
    let dev_tag = shared_daemon_device_tag(&config.devices, cuda_visible_devices);
    let file_name = format!("cozy-llama-{dev_tag}.ipc");

    let fits_unix_limit = |candidate: &Path| -> bool {
        #[cfg(unix)]
        {
            candidate.as_os_str().len() <= MAX_UNIX_SOCKET_PATH_BYTES
        }
        #[cfg(not(unix))]
        {
            let _ = candidate;
            true
        }
    };

    if let Some(dir) = config.shared_daemon_dir.as_deref() {
        let candidate = dir.join(&file_name);
        if fits_unix_limit(&candidate) {
            return candidate;
        }
    }
    // Never place the shared per-GPU socket under per-package `companion_root` or per-run
    // `spool_root`: each model package runs in its own `cozy-runtime` process with a distinct
    // `--root`, so using `companion_root`/`spool_root` causes every package (`_/flux-2`,
    // `_/fibo-2`, `_/qwen-image-2`, `_/minimax-h3-image`, etc.) to spawn its own isolated
    // 10–30 GiB `cozy-llama` daemon on the same GPU and OOM even 94 GiB H100 NVLs!
    let user_tag = user_env
        .unwrap_or("cozy")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(16)
        .collect::<String>();
    let dir_name = if user_tag.is_empty() {
        "cozy-llama".to_owned()
    } else {
        format!("cozy-llama-{user_tag}")
    };
    #[cfg(unix)]
    if let Some(xdg) = xdg_runtime_dir {
        let xdg_candidate = xdg.join(&dir_name).join(&file_name);
        if fits_unix_limit(&xdg_candidate) {
            return xdg_candidate;
        }
    }
    #[cfg(not(unix))]
    let _ = xdg_runtime_dir;

    let temp_candidate = temp_dir.join(&dir_name).join(&file_name);
    if fits_unix_limit(&temp_candidate) {
        return temp_candidate;
    }
    #[cfg(unix)]
    {
        // When TMPDIR points into a deep per-job sandbox (e.g.
        // `/var/lib/cozy/engine/gpu/jit/<hash>/<hash>/tmp`), fall back to per-user
        // `/tmp/cozy-llama-{user_tag}` (never userless `/tmp`) so the shared per-GPU socket
        // fits inside `SUN_LEN` while preserving cross-user isolation.
        PathBuf::from("/tmp").join(&dir_name).join(&file_name)
    }
    #[cfg(not(unix))]
    {
        temp_candidate
    }
}

#[cfg(unix)]
fn current_unix_uid() -> io::Result<u32> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt as _;
        if let Ok(meta) = fs::metadata("/proc/self") {
            return Ok(meta.uid());
        }
    }
    let out = ProcessCommand::new("id").arg("-u").output()?;
    if !out.status.success() {
        return Err(io::Error::other("failed to determine current unix uid"));
    }
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<u32>()
        .map_err(|e| io::Error::other(format!("invalid uid from `id -u`: {e}")))
}

#[cfg(unix)]
fn ensure_private_socket_dir(parent: &Path) -> Result<()> {
    use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _, PermissionsExt as _};

    match fs::symlink_metadata(parent) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(Error::TextEncoder(format!(
                    "refusing shared cozy-llama socket directory {}: must be a real directory (not a symlink)",
                    parent.display()
                )));
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            if let Some(grandparent) = parent.parent()
                && !grandparent.as_os_str().is_empty()
            {
                fs::create_dir_all(grandparent).map_err(|e| {
                    Error::TextEncoder(format!(
                        "failed to create parent directory for shared cozy-llama {}: {e}",
                        parent.display()
                    ))
                })?;
            }
            let mut builder = fs::DirBuilder::new();
            builder.mode(0o700);
            match builder.create(parent) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => {
                    return Err(Error::TextEncoder(format!(
                        "failed to create shared cozy-llama directory {}: {e}",
                        parent.display()
                    )));
                }
            }
        }
        Err(err) => {
            return Err(Error::TextEncoder(format!(
                "failed to inspect shared cozy-llama directory {}: {err}",
                parent.display()
            )));
        }
    }

    let meta = fs::symlink_metadata(parent).map_err(|e| {
        Error::TextEncoder(format!(
            "failed to verify shared cozy-llama directory {}: {e}",
            parent.display()
        ))
    })?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(Error::TextEncoder(format!(
            "refusing shared cozy-llama socket directory {}: must be a real directory (not a symlink)",
            parent.display()
        )));
    }
    let current_uid = current_unix_uid().map_err(|e| {
        Error::TextEncoder(format!(
            "failed to determine current uid for shared cozy-llama directory {}: {e}",
            parent.display()
        ))
    })?;
    if meta.uid() != current_uid {
        return Err(Error::TextEncoder(format!(
            "refusing shared cozy-llama socket directory {}: owned by uid {} instead of current uid {}",
            parent.display(),
            meta.uid(),
            current_uid
        )));
    }
    if meta.permissions().mode() & 0o077 != 0 {
        fs::set_permissions(parent, fs::Permissions::from_mode(0o700)).map_err(|e| {
            Error::TextEncoder(format!(
                "failed to tighten permissions on shared cozy-llama directory {}: {e}",
                parent.display()
            ))
        })?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn ensure_private_socket_dir(parent: &Path) -> Result<()> {
    fs::create_dir_all(parent).map_err(|e| {
        Error::TextEncoder(format!(
            "failed to create shared cozy-llama directory {}: {e}",
            parent.display()
        ))
    })
}

#[cfg(any(test, windows))]
fn parse_csv_quoted_field(input: &str) -> Option<(&str, &str)> {
    let rest = input.strip_prefix('"')?;
    let bytes = rest.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                i += 2;
                continue;
            }
            return Some((&rest[..i], &rest[i + 1..]));
        }
        i += 1;
    }
    None
}

#[cfg(any(test, windows))]
fn parse_csv_first_two_fields(line: &str) -> Option<(&str, &str)> {
    let (field1, after1) = parse_csv_quoted_field(line)?;
    let after_comma = after1.strip_prefix(',')?;
    let (field2, after2) = parse_csv_quoted_field(after_comma)?;
    if after2.is_empty() || after2.starts_with(',') {
        Some((field1, field2))
    } else {
        None
    }
}

/// Parse stdout from `tasklist /FI "PID eq <pid>" /FO CSV /NH` to determine whether `pid` is
/// alive.
///
/// Fail-closed: returns `true` (assume alive) on empty, error, or unrecognized output so a
/// stale-lock probe never steals an active lock if `tasklist` behaves unexpectedly. Returns
/// `false` only when `pid == 0`, `tasklist` explicitly reports no matching tasks, or valid CSV
/// process rows were emitted and none matched `pid` exactly.
#[cfg(any(test, windows))]
fn parse_windows_tasklist_pid_alive(stdout: &str, pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let mut saw_csv_row = false;
    let mut saw_no_tasks = false;
    for raw_line in stdout.lines() {
        let line = raw_line.trim().trim_start_matches('\u{feff}');
        if line.is_empty() {
            continue;
        }
        if let Some((_, pid_field)) = parse_csv_first_two_fields(line)
            && let Ok(row_pid) = pid_field.trim().parse::<u32>()
        {
            if row_pid == pid {
                return true;
            }
            saw_csv_row = true;
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("info:") && lower.contains("no tasks") {
            saw_no_tasks = true;
            continue;
        }
        // Unrecognized or error output: fail closed (assume alive).
        return true;
    }
    if saw_csv_row || saw_no_tasks {
        false
    } else {
        // Empty output: fail closed (assume alive).
        true
    }
}

/// Parse stdout from `tasklist /FI "PID eq <pid>" /FO CSV /NH` to verify that `pid` belongs to
/// a `cozy-llama` / `cozy-llm` process before terminating it (matching Linux `/proc/{pid}/comm`
/// verification so a recycled PID can never be killed).
///
/// Fail-closed: returns `false` on `pid == 0`, empty/error/unrecognized output, non-matching PIDs,
/// or any image name not starting with `"cozy-llama"` or `"cozy-llm"` (ASCII case-insensitive).
#[cfg(any(test, all(feature = "cuda", windows)))]
fn parse_windows_tasklist_pid_matches_cozy_llama(stdout: &str, pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    for raw_line in stdout.lines() {
        let line = raw_line.trim().trim_start_matches('\u{feff}');
        if line.is_empty() {
            continue;
        }
        if let Some((image_name, pid_field)) = parse_csv_first_two_fields(line)
            && let Ok(row_pid) = pid_field.trim().parse::<u32>()
            && row_pid == pid
        {
            let lower = image_name.trim().to_ascii_lowercase();
            return lower.starts_with("cozy-llama") || lower.starts_with("cozy-llm");
        }
    }
    false
}

#[cfg(windows)]
fn windows_pid_is_dead(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    // Safe Win32 liveness probe (zero unsafe): `tasklist /FI "PID eq <pid>" /FO CSV /NH` exits 0
    // and prints either a CSV row for the process or "INFO: No tasks are running...". Fail closed
    // (`false`, assume alive) on any spawn error, non-zero exit, or unexpected output.
    let Ok(out) = ProcessCommand::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
        .stdin(Stdio::null())
        .output()
    else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    !parse_windows_tasklist_pid_alive(&stdout, pid)
}

/// Pure-Rust lockfile guard (`O_CREAT | O_EXCL` via `create_new(true)`, zero `unsafe`) serializing
/// shared per-GPU `cozy-llama` daemon startup across sibling `cozy-runtime` processes.
#[derive(Debug)]
struct SharedDaemonSpawnLock {
    path: PathBuf,
}

impl SharedDaemonSpawnLock {
    fn lock_holder_is_dead(lock_path: &Path) -> bool {
        #[cfg(target_os = "linux")]
        {
            if let Ok(text) = fs::read_to_string(lock_path)
                && let Ok(pid) = text.trim().parse::<u32>()
                && pid > 0
            {
                return !Path::new(&format!("/proc/{pid}")).exists();
            }
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            if let Ok(text) = fs::read_to_string(lock_path)
                && let Ok(pid) = text.trim().parse::<i32>()
                && pid > 0
            {
                // Safe POSIX liveness probe (zero unsafe): `LC_ALL=C kill -0 <pid>` reports
                // "No such process" (`ESRCH`) iff the PID does not exist; fail closed on
                // `EPERM` or any unexpected error so active locks are never stolen.
                if let Ok(out) = ProcessCommand::new("kill")
                    .env("LC_ALL", "C")
                    .args(["-0", &pid.to_string()])
                    .output()
                    && !out.status.success()
                {
                    let stderr = String::from_utf8_lossy(&out.stderr).to_ascii_lowercase();
                    return stderr.contains("no such process");
                }
            }
        }
        #[cfg(windows)]
        {
            if let Ok(text) = fs::read_to_string(lock_path)
                && let Ok(pid) = text.trim().parse::<u32>()
                && pid > 0
            {
                return windows_pid_is_dead(pid);
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = lock_path;
        }
        false
    }

    fn acquire(lock_path: &Path, timeout: Duration) -> io::Result<Self> {
        let deadline = Instant::now() + timeout;
        // Strictly shorter than `DEFAULT_AUTO_SPAWN_TIMEOUT` (15s) so a crashed holder never
        // causes waiters to time out before stale recovery runs.
        let stale_after = Duration::from_secs(10);
        loop {
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(lock_path)
            {
                Ok(mut f) => {
                    let _ = writeln!(f, "{}", std::process::id());
                    return Ok(Self {
                        path: lock_path.to_path_buf(),
                    });
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                    let is_stale = Self::lock_holder_is_dead(lock_path)
                        || fs::metadata(lock_path)
                            .and_then(|meta| meta.modified())
                            .is_ok_and(|modified| {
                                modified.elapsed().unwrap_or(Duration::ZERO) >= stale_after
                            });
                    if is_stale {
                        let _ = fs::remove_file(lock_path);
                        continue;
                    }
                    if Instant::now() >= deadline {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            format!(
                                "timed out waiting for shared cozy-llama startup lock {}",
                                lock_path.display()
                            ),
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(err) => return Err(err),
            }
        }
    }
}

impl Drop for SharedDaemonSpawnLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Build CLI arguments for spawning a shared per-GPU `cozy-llama --multi-client` daemon.
///
/// Passes `--max-loaded 1` by default (Phase 1 single-model residency), or `--max-loaded <N>
/// --max-vram-bytes <BYTES>` when multi-TE VRAM-budgeted LRU is configured on a dedicated or
/// large-VRAM (`>= 40 GiB`) TE GPU.
pub(crate) fn shared_daemon_spawn_args(
    socket_path: &Path,
    root_dir: &Path,
    config: &LlmClientConfig,
) -> Vec<std::ffi::OsString> {
    let mut args: Vec<std::ffi::OsString> = vec![
        "--listen".into(),
        socket_path.as_os_str().to_os_string(),
        "--root".into(),
        root_dir.as_os_str().to_os_string(),
        "--multi-client".into(),
    ];
    let max_vram = config.shared_daemon_max_vram_bytes.filter(|&b| b > 0);
    let max_loaded = config
        .shared_daemon_max_loaded
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            if max_vram.is_some() {
                crate::te_placement::MULTI_TE_DEFAULT_MAX_LOADED
            } else {
                1
            }
        });
    args.push("--max-loaded".into());
    args.push(max_loaded.to_string().into());
    if let Some(vram_bytes) = max_vram {
        args.push("--max-vram-bytes".into());
        args.push(vram_bytes.to_string().into());
    }
    args.push("--idle-timeout-secs".into());
    args.push(DEFAULT_SHARED_DAEMON_IDLE_TIMEOUT_SECS.to_string().into());
    args
}

/// Connect to an already-running shared per-GPU `cozy-llama --multi-client` daemon, or atomically
/// spawn one if none is listening yet. Falls back cleanly to a private managed companion child if
/// the discovered binary is an older version without `--multi-client`.
fn connect_or_spawn_shared_llama(
    config: &LlmClientConfig,
) -> Result<(LocalStream, Option<ManagedLlamaProcess>, Option<PathBuf>)> {
    let socket_path = shared_daemon_socket_path(config);
    let parent = socket_path
        .parent()
        .ok_or_else(|| Error::TextEncoder(format!("invalid shared socket path {}", socket_path.display())))?;
    ensure_private_socket_dir(parent)?;

    // Fast path: warm shared daemon already listening on this GPU -> instant connect (<1 ms).
    if let Ok(stream) = connect_local_stream(&socket_path) {
        tracing::info!(
            socket = %socket_path.display(),
            devices = %config.devices,
            "connected to warm shared per-GPU cozy-llama daemon"
        );
        return Ok((stream, None, Some(socket_path)));
    }

    let lock_path = socket_path.with_extension("lock");
    let _lock = SharedDaemonSpawnLock::acquire(&lock_path, DEFAULT_AUTO_SPAWN_TIMEOUT).map_err(
        |e| {
            Error::TextEncoder(format!(
                "failed to acquire shared cozy-llama startup lock {}: {e}",
                lock_path.display()
            ))
        },
    )?;

    // Double-check after acquiring startup lock: a sibling `cozy-runtime` may have just spawned it.
    if let Ok(stream) = connect_local_stream(&socket_path) {
        tracing::info!(
            socket = %socket_path.display(),
            devices = %config.devices,
            "connected to shared per-GPU cozy-llama daemon spawned by peer"
        );
        return Ok((stream, None, Some(socket_path)));
    }

    // Stale socket file from a previously terminated daemon: remove before binding.
    #[cfg(unix)]
    if socket_path.exists() {
        let _ = fs::remove_file(&socket_path);
    }

    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    {
        if let Some(dev) = parse_cuda_ordinal_for_llama(&config.devices) {
            let total_vram = strassen::internal::cuda_ffi::CudaDriver::load()
                .ok()
                .and_then(|drv| {
                    drv.device_get(dev)
                        .ok()
                        .and_then(|d| drv.device_total_mem(d).ok())
                })
                .unwrap_or(0);
            let headroom = companion_llama_spawn_headroom_bytes(config, total_vram);
            let _ = varena::activate(dev, strassen::engine::default_shared_gpu());
            let _ = varena::ensure_free_from_idle_peers(dev, headroom);
        }
    }

    let bin = discover_companion_llama_binary(config)?;
    let root_dir = config
        .companion_root
        .clone()
        .or_else(|| {
            std::env::var_os("COZY_HOME")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| config.spool_root.clone())
        .unwrap_or_else(|| parent.to_path_buf());
    let stderr_path = socket_path.with_extension("stderr.log");
    let stderr_stdio = if fs::symlink_metadata(&stderr_path)
        .is_ok_and(|meta| meta.file_type().is_symlink())
    {
        Stdio::null()
    } else {
        fs::File::create(&stderr_path)
            .map(Stdio::from)
            .unwrap_or_else(|_| Stdio::null())
    };

    let child_cuda_visible = resolve_child_cuda_visible_for_devices(&config.devices);
    let spawn_args = shared_daemon_spawn_args(&socket_path, &root_dir, config);
    tracing::info!(
        bin = %bin.display(),
        socket = %socket_path.display(),
        root = %root_dir.display(),
        devices = %config.devices,
        child_cuda_visible = child_cuda_visible.as_deref().unwrap_or(""),
        max_loaded = config.shared_daemon_max_loaded.unwrap_or(if config.shared_daemon_max_vram_bytes.is_some_and(|b| b > 0) { crate::te_placement::MULTI_TE_DEFAULT_MAX_LOADED } else { 1 }),
        max_vram_mib = config.shared_daemon_max_vram_bytes.map_or(0, |b| b >> 20),
        "spawning shared multi-client per-GPU cozy-llama daemon"
    );

    let mut cmd = ProcessCommand::new(&bin);
    cmd.args(&spawn_args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(stderr_stdio);
    // Isolate the spawned `cozy-llama` daemon to its single target physical GPU so `llama.cpp`,
    // `libmtmd` (which leaves `device = NULL` -> CUDA device 0), `ggml-cuda`, and `varena` can
    // never allocate onto `dit_gpu` or mis-map non-zero-based `CUDA_VISIBLE_DEVICES=1,2`.
    if let Some(ref vis) = child_cuda_visible {
        cmd.env("CUDA_VISIBLE_DEVICES", vis);
    }
    // Isolate the shared daemon in its own OS process group so Engine evicting the spawner
    // `cozy-runtime` process group never SIGKILLs the shared daemon out from under siblings.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        cmd.process_group(0);
    }

    let mut child = cmd.spawn().map_err(|err| {
        Error::TextEncoder(format!(
            "failed to spawn shared cozy-llama daemon ({}): {err}",
            bin.display()
        ))
    })?;
    drop(cmd);

    let deadline = Instant::now() + DEFAULT_AUTO_SPAWN_TIMEOUT;
    let stream = loop {
        if config.cancel_flag.is_cancelled() {
            let _ = std::thread::Builder::new()
                .name("cozy-llama-shared-reaper".into())
                .spawn(move || {
                    let _ = child.wait();
                });
            return Err(Error::Cancelled);
        }
        let last_connect_err = match connect_local_stream(&socket_path) {
            Ok(stream) => break stream,
            Err(err) => err,
        };
        match child.try_wait() {
            Ok(Some(status)) => {
                let stderr_excerpt = read_stderr_excerpt(&stderr_path);
                if stderr_excerpt.contains("multi-client")
                    || stderr_excerpt.contains("unexpected argument")
                {
                    tracing::warn!(
                        bin = %bin.display(),
                        "discovered cozy-llama binary lacks --multi-client; falling back to private companion child"
                    );
                    let (stream, managed) = spawn_companion_llama(config)?;
                    return Ok((stream, Some(managed), None));
                }
                return Err(Error::TextEncoder(format!(
                    "shared cozy-llama daemon ({}) exited early with {status} before opening IPC socket {}{}",
                    bin.display(),
                    socket_path.display(),
                    stderr_excerpt,
                )));
            }
            Ok(None) => {}
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Error::TextEncoder(format!(
                    "failed to poll shared cozy-llama daemon ({}): {err}",
                    bin.display()
                )));
            }
        }
        if Instant::now() >= deadline {
            let stderr_excerpt = read_stderr_excerpt(&stderr_path);
            let _ = child.kill();
            let _ = child.wait();
            return Err(Error::TextEncoder(format!(
                "timed out after {}s waiting for shared cozy-llama daemon ({}) to listen on {} (last connect error: {last_connect_err}){}",
                DEFAULT_AUTO_SPAWN_TIMEOUT.as_secs(),
                bin.display(),
                socket_path.display(),
                stderr_excerpt,
            )));
        }
        std::thread::sleep(Duration::from_millis(25));
    };

    // Reap the detached shared daemon asynchronously whenever it eventually exits on idle timeout
    // so this process never accumulates `<defunct>` zombie children while alive.
    let _ = std::thread::Builder::new()
        .name("cozy-llama-shared-reaper".into())
        .spawn(move || {
            let _ = child.wait();
        });

    Ok((stream, None, Some(socket_path)))
}

fn spawn_companion_llama(config: &LlmClientConfig) -> Result<(LocalStream, ManagedLlamaProcess)> {
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    {
        if let Some(dev) = parse_cuda_ordinal_for_llama(&config.devices) {
            // Ensure this process holds a varena ledger row and ask idle peer executors to release
            // only the VRAM headroom actually needed for this LLM (derived from model weights +
            // KV/scratch, clamped to device usable VRAM) before `llama.cpp` allocates.
            let total_vram = strassen::internal::cuda_ffi::CudaDriver::load()
                .ok()
                .and_then(|drv| {
                    drv.device_get(dev)
                        .ok()
                        .and_then(|d| drv.device_total_mem(d).ok())
                })
                .unwrap_or(0);
            let headroom = companion_llama_spawn_headroom_bytes(config, total_vram);
            let _ = varena::activate(dev, strassen::engine::default_shared_gpu());
            let _ = varena::ensure_free_from_idle_peers(dev, headroom);
        }
    }
    let bin = discover_companion_llama_binary(config)?;
    let child_cuda_visible = resolve_child_cuda_visible_for_devices(&config.devices);
    spawn_companion_llama_with(
        &bin,
        config.companion_root.as_deref(),
        config.spool_root.as_deref(),
        DEFAULT_AUTO_SPAWN_TIMEOUT,
        child_cuda_visible.as_deref(),
    )
}

/// Map a parent logical CUDA ordinal (e.g. `1` from `"cuda:1"`) through the parent's optional
/// `CUDA_VISIBLE_DEVICES` list to the single physical GPU token (ordinal or UUID) to export as
/// `CUDA_VISIBLE_DEVICES` on an isolated per-GPU `cozy-llama` child process.
///
/// - `(None, 1)` -> `Some("1")`
/// - `(Some("0,1"), 1)` -> `Some("1")`
/// - `(Some("1,2"), 1)` -> `Some("2")`
/// - `(Some("GPU-aaa,GPU-bbb"), 1)` -> `Some("GPU-bbb")`
/// - `(Some("1,2"), 2)` -> `None` (out of range)
pub(crate) fn resolve_child_cuda_visible_device(
    parent_visible: Option<&str>,
    logical_ordinal: usize,
) -> Option<String> {
    match parent_visible {
        None => Some(logical_ordinal.to_string()),
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("none")
                || trimmed.eq_ignore_ascii_case("nodevfiles")
            {
                return None;
            }
            let mut visible = Vec::new();
            for token in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if let Ok(ord) = token.parse::<i32>()
                    && ord < 0
                {
                    break;
                }
                visible.push(token);
            }
            visible.get(logical_ordinal).map(|&tok| tok.to_owned())
        }
    }
}

fn resolve_child_cuda_visible_for_devices(devices: &str) -> Option<String> {
    let ord = parse_cuda_ordinal_for_llama(devices)?;
    let parent_visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    resolve_child_cuda_visible_device(parent_visible.as_deref(), ord as usize)
}

fn parse_cuda_ordinal_for_llama(devices: &str) -> Option<i32> {
    for tok in devices.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            continue;
        }
        let num_str = trimmed
            .strip_prefix("cuda:")
            .or_else(|| trimmed.strip_prefix("CUDA:"))
            .unwrap_or(trimmed);
        if let Ok(ord) = num_str.parse::<i32>()
            && ord >= 0
        {
            return Some(ord);
        }
    }
    None
}

fn spawn_companion_llama_with(
    bin: &Path,
    root_override: Option<&Path>,
    spool_root: Option<&Path>,
    startup_timeout: Duration,
    cuda_visible_device: Option<&str>,
) -> Result<(LocalStream, ManagedLlamaProcess)> {
    let (socket_dir, socket_path) = create_companion_socket_dir(spool_root)?;
    let cleanup_guard = ScopedSpoolDir {
        path: socket_dir.clone(),
    };

    let root_dir = root_override
        .map(Path::to_path_buf)
        .or_else(|| {
            std::env::var_os("COZY_HOME")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| spool_root.map(Path::to_path_buf))
        .unwrap_or_else(|| socket_dir.clone());

    let stderr_path = socket_dir.join("stderr.log");
    let stderr_stdio = fs::File::create(&stderr_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());

    tracing::info!(
        bin = %bin.display(),
        socket = %socket_path.display(),
        root = %root_dir.display(),
        "lazily spawning companion cozy-llama process"
    );

    let mut cmd = ProcessCommand::new(bin);
    cmd.arg("--listen")
        .arg(&socket_path)
        .arg("--root")
        .arg(&root_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(stderr_stdio);
    if let Some(vis) = cuda_visible_device {
        cmd.env("CUDA_VISIBLE_DEVICES", vis);
    }

    let child = cmd.spawn().map_err(|err| {
        Error::TextEncoder(format!(
            "failed to spawn companion cozy-llama ({}): {err}",
            bin.display()
        ))
    })?;
    // Release parent's stderr `File` handle immediately so removing `socket_dir` on Windows
    // error paths is never blocked by an open handle inside `cmd`.
    drop(cmd);

    // Transfer ownership of `socket_dir` from `cleanup_guard` into `ManagedLlamaProcess` so any
    // failure during readiness wait or handshake kills + reaps the child and deletes `socket_dir`.
    std::mem::forget(cleanup_guard);
    let mut managed = ManagedLlamaProcess {
        child,
        socket_dir,
        binary: bin.to_path_buf(),
    };

    let deadline = Instant::now() + startup_timeout;
    let stream = loop {
        let last_connect_err = match connect_local_stream(&socket_path) {
            Ok(stream) => break stream,
            Err(err) => err,
        };
        match managed.child.try_wait() {
            Ok(Some(status)) => {
                let stderr_excerpt = read_stderr_excerpt(&stderr_path);
                drop(managed);
                return Err(Error::TextEncoder(format!(
                    "companion cozy-llama ({}) exited early with {status} before opening IPC socket {}{}",
                    bin.display(),
                    socket_path.display(),
                    stderr_excerpt,
                )));
            }
            Ok(None) => {}
            Err(err) => {
                drop(managed);
                return Err(Error::TextEncoder(format!(
                    "failed to poll companion cozy-llama ({}): {err}",
                    bin.display()
                )));
            }
        }
        if Instant::now() >= deadline {
            let stderr_excerpt = read_stderr_excerpt(&stderr_path);
            drop(managed);
            return Err(Error::TextEncoder(format!(
                "timed out after {}s waiting for companion cozy-llama ({}) to listen on {} (last connect error: {last_connect_err}){}",
                startup_timeout.as_secs(),
                bin.display(),
                socket_path.display(),
                stderr_excerpt,
            )));
        }
        std::thread::sleep(Duration::from_millis(25));
    };

    Ok((stream, managed))
}

/// Self-cleaning temporary spool directory for one `cozy-llama` `Invoke` exchange.
struct ScopedSpoolDir {
    path: PathBuf,
}

impl ScopedSpoolDir {
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScopedSpoolDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Read a regular file atomically refusing symlinks (`O_NOFOLLOW` on Linux/macOS + metadata check)
/// and enforcing `file_len <= max_bytes` BEFORE allocating any read buffer.
pub(crate) fn read_file_no_symlink_bounded(path: &Path, max_bytes: u64) -> io::Result<Vec<u8>> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("refusing to read symlinked spool file {}", path.display()),
        ));
    }

    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // `O_NOFOLLOW` on Linux x86_64 (`0x20000`) atomically refuses symlink targets.
        opts.custom_flags(0x20000);
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // `O_NOFOLLOW` on Linux aarch64 (`0x10000`) atomically refuses symlink targets.
        opts.custom_flags(0x10000);
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // `O_NOFOLLOW` on macOS (`0x0100`) atomically refuses symlink targets.
        opts.custom_flags(0x0100);
    }

    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("spool artifact {} is not a regular file", path.display()),
        ));
    }
    if meta.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "spool artifact {} length ({}) exceeds limit ({max_bytes})",
                path.display(),
                meta.len()
            ),
        ));
    }
    let mut buf = Vec::with_capacity(meta.len() as usize);
    let mut limited = file.take(max_bytes.saturating_add(1));
    limited.read_to_end(&mut buf)?;
    if (buf.len() as u64) > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "spool artifact {} grew past limit ({max_bytes})",
                path.display()
            ),
        ));
    }
    Ok(buf)
}

fn create_temp_spool_dir(root: Option<&Path>, request_id: &str) -> Result<ScopedSpoolDir> {
    let base = match root {
        Some(r) => {
            if let Ok(meta) = fs::symlink_metadata(r)
                && meta.file_type().is_symlink()
            {
                return Err(Error::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refusing symlinked spool_root {}", r.display()),
                )));
            }
            fs::create_dir_all(r)?;
            r.to_path_buf()
        }
        None => std::env::temp_dir(),
    };

    let pid = std::process::id();
    for attempt in 0u64..16 {
        let now_nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let seq = NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut h = now_nanos ^ (u64::from(pid) << 32) ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ attempt;
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        let path = base.join(format!("cozy-runtime-llm-{request_id}-{h:016x}"));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(ScopedSpoolDir { path }),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(Error::Io(e)),
        }
    }
    Err(Error::Io(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "failed to exclusively allocate temporary cozy-llama spool directory after 16 attempts",
    )))
}

#[cfg(test)]
pub(crate) mod tests {
    use executor_api::{Hello, Outcome, Output, ResultRef};
    use platform::ipc::LocalListener;
    use platform::process::{Birth, Exact};
    use tensorfs::sha256::hex_digest;

    use super::*;

    /// Spawn a mock `cozy-llama` IPC server speaking the exact `crates/llm/src/server.rs`
    /// `encode_hidden_states` wire protocol over a real cross-platform `LocalListener` socket.
    pub(crate) fn spawn_mock_cozy_llama_server(
        listener: LocalListener,
        hidden_dim: usize,
        seq_len: usize,
        token_tags: Vec<u8>,
        expected_layers: Vec<usize>,
    ) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            let own = Exact::open(&Birth::own().unwrap()).unwrap().unwrap();
            let Some(mut stream) = listener.accept_unless(&own).unwrap() else {
                return;
            };
            let mut last_payload: Option<Value> = None;

            while let Some(raw) = read_frame(&mut stream).unwrap() {
                let cmd = Command::decode(&raw).unwrap();
                let reply = match cmd {
                    Command::Hello => Frame {
                        reply: "hello".into(),
                        ok: true,
                        hello: Hello {
                            runtime_version: "cozy-llm/mock".into(),
                            ..Default::default()
                        },
                        ..Frame::default()
                    },
                    Command::Start(_) => Frame {
                        reply: "start".into(),
                        ok: true,
                        quiescent: true,
                        ..Frame::default()
                    },
                    Command::Load(_) => Frame {
                        reply: "load".into(),
                        ok: true,
                        quiescent: true,
                        ..Frame::default()
                    },
                    Command::PrepareRequest(prep) => {
                        assert_eq!(prep.entrypoint, "encode_hidden_states");
                        assert_eq!(prep.payload.0["mode"], json!("encode_hidden_states"));
                        let got_layers: Vec<usize> = prep.payload.0["layers"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_u64().unwrap() as usize)
                            .collect();
                        assert_eq!(got_layers, expected_layers);
                        last_payload = Some(prep.payload.0);
                        Frame {
                            reply: "prepare_request".into(),
                            ok: true,
                            request_id: prep.request_id,
                            ..Frame::default()
                        }
                    }
                    Command::Invoke(inv) => {
                        let req_payload = last_payload.take().expect("prepare before invoke");
                        let prompt = req_payload["prompt"].as_str().unwrap_or("");
                        let mut captured_layers: Vec<String> = expected_layers
                            .iter()
                            .map(|l| format!("l_out-{l}"))
                            .collect();
                        if req_payload["include_final_norm"].as_bool() == Some(true) {
                            captured_layers.push("result_norm".to_owned());
                        }
                        let mut hs_bytes = Vec::with_capacity(seq_len * hidden_dim * 2);
                        let seed = prompt.bytes().fold(1u64, |a, b| a.wrapping_mul(31).wrapping_add(u64::from(b)));
                        for i in 0..(seq_len * hidden_dim) {
                            let v = (((seed.wrapping_add(i as u64) % 97) as f32) - 48.0) * 0.01;
                            hs_bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                        }
                        let hs = ExtractedHiddenStates {
                            hidden_states_bf16: hs_bytes,
                            seq_len,
                            hidden_dim,
                            token_tags: token_tags.clone(),
                            attention_mask: Some(vec![1u8; seq_len]),
                            image_pad_mask: Some(token_tags.iter().map(|&t| t == 0).collect()),
                            captured_layers: captured_layers.clone(),
                        };
                        let st_bytes = encode_hidden_states_safetensors(&hs).unwrap();
                        fs::create_dir_all(&inv.spool).unwrap();
                        let filename = "tensor-hidden_states.safetensors";
                        fs::write(inv.spool.join(filename), &st_bytes).unwrap();
                        let asset_ref = format!("attempt:{}/tensor/hidden_states.safetensors", inv.request_id);
                        let doc = json!({
                            "mode": "encode_hidden_states",
                            "shape": [seq_len, hidden_dim],
                            "dtype": "bf16",
                            "captured_layers": captured_layers,
                            "token_tags": token_tags,
                            "attention_mask": vec![1u8; seq_len],
                            "image_pad_mask": token_tags.iter().map(|&t| t == 0).collect::<Vec<_>>(),
                            "artifact": {
                                "asset_ref": asset_ref,
                                "filename": filename,
                                "format": "safetensors",
                                "media_type": "application/x-safetensors",
                                "digest": format!("sha256:{}", hex_digest(&st_bytes)),
                                "length": st_bytes.len(),
                            }
                        });
                        let doc_bytes = serde_json::to_vec(&doc).unwrap();
                        fs::write(inv.spool.join(RESULT_DOCUMENT), &doc_bytes).unwrap();
                        Frame {
                            reply: "invoke".into(),
                            ok: true,
                            request_id: inv.request_id,
                            quiescent: true,
                            outcome: Some(Outcome {
                                terminal: "succeeded".into(),
                                origin: String::new(),
                                code: String::new(),
                                message: String::new(),
                                traceback: String::new(),
                            }),
                            result_ref: Some(ResultRef {
                                digest: format!("sha256:{}", hex_digest(&doc_bytes)),
                                length: doc_bytes.len() as u64,
                            }),
                            outputs: vec![Output {
                                output_id: "hidden_states".into(),
                                asset_ref,
                                kind: "tensor".into(),
                                media_type: "application/x-safetensors".into(),
                                size_bytes: Some(st_bytes.len() as u64),
                            }],
                            ..Frame::default()
                        }
                    }
                    _ => Frame {
                        reply: "unknown".into(),
                        ok: true,
                        ..Frame::default()
                    },
                };
                write_frame(&mut stream, &reply).unwrap();
            }
        })
    }

    #[test]
    fn llm_client_ipc_round_trip_minimax_h3_qwen3_vl_layer49_and_token_tags() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("cozy-llama.ipc");
        let listener = LocalListener::bind(&socket).unwrap();

        let tags = vec![1, 1, 0, 0, 0, 1, 1];
        let server = spawn_mock_cozy_llama_server(
            listener,
            H3_QWEN3_VL_HIDDEN_DIM,
            tags.len(),
            tags.clone(),
            vec![H3_QWEN3_VL_LAYER_OUT],
        );

        let cfg = LlmClientConfig {
            endpoint: Some(socket),
            construction: "qwen3-vl".into(),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        let mut client = CozyLlamaClient::connect(&cfg).unwrap();
        let img = LlmRgbImage::new(2, 2, vec![128u8; 12]).unwrap();
        let out = client
            .extract_minimax_h3_qwen3_vl(
                "<Picture 1>: <__media__>A coastal lighthouse in rain.",
                Qwen3VlMode::Ref2va,
                vec![LlmRefMedia::Image(img)],
                Some(H3_QWEN3_VL_HIDDEN_DIM),
            )
            .unwrap();
        drop(client);
        server.join().unwrap();

        assert_eq!(out.seq_len, 7);
        assert_eq!(out.hidden_dim, 5120);
        assert_eq!(out.hidden_states_bf16.len(), 7 * 5120 * 2);
        assert_eq!(out.token_tags, tags);
        assert_eq!(out.captured_layers, vec!["l_out-49"]);
        assert_eq!(out.attention_mask, Some(vec![1; 7]));
        assert_eq!(
            out.image_pad_mask,
            Some(vec![false, false, true, true, true, false, false])
        );
    }

    #[test]
    fn llm_client_ipc_round_trip_flux2_dev_and_klein_and_precomputed_override() {
        let dir = tempfile::tempdir().unwrap();

        // 1. FLUX.2 [dev]: Mistral-Small-3.2 layers [9, 19, 29] -> padded to [512, 15360] BF16.
        let sock_dev = dir.path().join("llama-dev.ipc");
        let listener_dev = LocalListener::bind(&sock_dev).unwrap();
        let server_dev = spawn_mock_cozy_llama_server(
            listener_dev,
            Flux2EncoderProfile::Dev.hidden_dim(),
            12,
            vec![1; 12],
            vec![9, 19, 29],
        );
        let cfg_dev = LlmClientConfig {
            endpoint: Some(sock_dev),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        let hs_dev = resolve_flux2_text_embeds(
            &cfg_dev,
            None,
            "an alpine glacier at dawn",
            Flux2EncoderProfile::Dev,
        )
        .unwrap();
        server_dev.join().unwrap();
        assert_eq!(hs_dev.seq_len, 512);
        assert_eq!(hs_dev.hidden_dim, 15_360);
        assert_eq!(hs_dev.hidden_states_bf16.len(), 512 * 15_360 * 2);
        assert_eq!(hs_dev.captured_layers, vec!["l_out-9", "l_out-19", "l_out-29"]);
        assert_eq!(hs_dev.attention_mask.as_ref().unwrap()[11], 1);
        assert_eq!(hs_dev.attention_mask.as_ref().unwrap()[12], 0);

        // 2. FLUX.2 [klein-4b]: Qwen3 layers [8, 17, 26] -> [512, 7680] BF16.
        let sock_k4 = dir.path().join("llama-k4.ipc");
        let listener_k4 = LocalListener::bind(&sock_k4).unwrap();
        let server_k4 = spawn_mock_cozy_llama_server(
            listener_k4,
            Flux2EncoderProfile::Klein4B.hidden_dim(),
            8,
            vec![1; 8],
            vec![8, 17, 26],
        );
        let cfg_k4 = LlmClientConfig {
            endpoint: Some(sock_k4),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        let hs_k4 = resolve_flux2_text_embeds(
            &cfg_k4,
            None,
            "ceramic teacup",
            Flux2EncoderProfile::Klein4B,
        )
        .unwrap();
        server_k4.join().unwrap();
        assert_eq!(hs_k4.seq_len, 512);
        assert_eq!(hs_k4.hidden_dim, 7_680);

        // 3. Precomputed `.safetensors` override round-trip (deterministic, zero IPC needed).
        let st_path = dir.path().join("precomputed_h3.safetensors");
        let hs_pre = ExtractedHiddenStates {
            hidden_states_bf16: [0x3c, 0x3f].repeat(4 * 16),
            seq_len: 4,
            hidden_dim: 16,
            token_tags: vec![1, 0, 0, 1],
            attention_mask: Some(vec![1, 1, 1, 1]),
            image_pad_mask: None,
            captured_layers: vec!["l_out-49".into()],
        };
        fs::write(&st_path, encode_hidden_states_safetensors(&hs_pre).unwrap()).unwrap();
        let loaded = resolve_minimax_h3_hidden_states(
            &LlmClientConfig::default(),
            Some(&st_path),
            "ignored",
            Qwen3VlMode::T2va,
            vec![],
            16,
        )
        .unwrap();
        assert_eq!(loaded, hs_pre);

        // 4. Missing endpoint + missing precomputed file MUST refuse silently falling back!
        let err = resolve_minimax_h3_hidden_states(
            &LlmClientConfig::default(),
            None,
            "no server configured",
            Qwen3VlMode::T2va,
            vec![],
            H3_QWEN3_VL_HIDDEN_DIM,
        )
        .unwrap_err();
        assert!(err.to_string().contains("refusing silent fallback"));
    }

    #[test]
    fn base64_encode_decode_round_trip() {
        for len in [0usize, 1, 2, 3, 4, 5, 16, 17, 63, 64] {
            let raw: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            let enc = encode_base64(&raw);
            let dec = decode_base64(&enc).unwrap();
            assert_eq!(dec, raw);
        }
    }

    #[test]
    fn llm_client_reuses_persistent_socket_forwards_devices_and_refuses_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("persistent-llama.ipc");
        let listener = LocalListener::bind(&socket).unwrap();

        let captured_start_devices = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let dev_clone = std::sync::Arc::clone(&captured_start_devices);
        let invoke_count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count_clone = std::sync::Arc::clone(&invoke_count);

        let srv = std::thread::spawn(move || {
            let own = Exact::open(&Birth::own().unwrap()).unwrap().unwrap();
            let Some(mut stream) = listener.accept_unless(&own).unwrap() else {
                return;
            };
            while let Some(raw) = read_frame(&mut stream).unwrap() {
                let cmd = Command::decode(&raw).unwrap();
                let reply = match cmd {
                    Command::Hello => Frame {
                        reply: "hello".into(),
                        ok: true,
                        ..Frame::default()
                    },
                    Command::Start(start) => {
                        *dev_clone.lock().unwrap() = start.devices;
                        Frame {
                            reply: "start".into(),
                            ok: true,
                            quiescent: true,
                            ..Frame::default()
                        }
                    }
                    Command::PrepareRequest(prep) => Frame {
                        reply: "prepare_request".into(),
                        ok: true,
                        request_id: prep.request_id,
                        ..Frame::default()
                    },
                    Command::Invoke(inv) => {
                        count_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        let hs = ExtractedHiddenStates {
                            hidden_states_bf16: [0x3c, 0x3f].repeat(4 * 16),
                            seq_len: 4,
                            hidden_dim: 16,
                            token_tags: vec![1, 1, 1, 1],
                            attention_mask: Some(vec![1; 4]),
                            image_pad_mask: None,
                            captured_layers: vec!["l_out-49".into()],
                        };
                        let st = encode_hidden_states_safetensors(&hs).unwrap();
                        fs::write(inv.spool.join("tensor-hidden_states.safetensors"), &st).unwrap();
                        let doc = json!({
                            "mode": "encode_hidden_states",
                            "artifact": { "filename": "tensor-hidden_states.safetensors" }
                        });
                        fs::write(inv.spool.join(RESULT_DOCUMENT), serde_json::to_vec(&doc).unwrap())
                            .unwrap();
                        Frame {
                            reply: "invoke".into(),
                            ok: true,
                            request_id: inv.request_id,
                            quiescent: true,
                            outcome: Some(Outcome {
                                terminal: "succeeded".into(),
                                origin: String::new(),
                                code: String::new(),
                                message: String::new(),
                                traceback: String::new(),
                            }),
                            ..Frame::default()
                        }
                    }
                    _ => Frame {
                        reply: "ok".into(),
                        ok: true,
                        ..Frame::default()
                    },
                };
                write_frame(&mut stream, &reply).unwrap();
            }
        });

        let cfg = LlmClientConfig {
            endpoint: Some(socket),
            devices: "cuda:0".into(),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        let mut cache: Option<CozyLlamaClient> = None;
        let q1 = LlmHiddenStateQuery::minimax_h3_qwen3_vl("prompt one", Qwen3VlMode::T2va, vec![], Some(16));
        let q2 = LlmHiddenStateQuery::minimax_h3_qwen3_vl("prompt two", Qwen3VlMode::T2va, vec![], Some(16));
        assert_eq!(CozyLlamaClient::extract_reusing(&mut cache, &cfg, &q1).unwrap().seq_len, 4);
        assert_eq!(CozyLlamaClient::extract_reusing(&mut cache, &cfg, &q2).unwrap().seq_len, 4);
        assert!(cache.is_some());
        drop(cache);
        srv.join().unwrap();

        assert_eq!(*captured_start_devices.lock().unwrap(), "cuda:0");
        assert_eq!(invoke_count.load(std::sync::atomic::Ordering::SeqCst), 2);

        // Verify `read_file_no_symlink_bounded` rejects oversized files & symlinks.
        let big = dir.path().join("big.bin");
        fs::write(&big, vec![0u8; 64]).unwrap();
        assert!(read_file_no_symlink_bounded(&big, 32).is_err());
        assert_eq!(read_file_no_symlink_bounded(&big, 64).unwrap().len(), 64);

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let link = dir.path().join("link.bin");
            symlink(&big, &link).unwrap();
            assert!(read_file_no_symlink_bounded(&link, 1024).is_err());
        }
    }

    #[test]
    fn llm_client_handshake_sends_binding_component_and_devices() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("component-llama.ipc");
        let listener = LocalListener::bind(&socket).unwrap();

        let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(
            String,
            String,
            String,
            String,
            Vec<String>,
        )>::new()));
        let cap_clone = std::sync::Arc::clone(&captured);
        let captured_start_devices = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let dev_clone = std::sync::Arc::clone(&captured_start_devices);

        let srv = std::thread::spawn(move || {
            let own = Exact::open(&Birth::own().unwrap()).unwrap().unwrap();
            let Some(mut stream) = listener.accept_unless(&own).unwrap() else {
                return;
            };
            while let Some(raw) = read_frame(&mut stream).unwrap() {
                let cmd = Command::decode(&raw).unwrap();
                let reply = match cmd {
                    Command::Hello => Frame {
                        reply: "hello".into(),
                        ok: true,
                        ..Frame::default()
                    },
                    Command::Start(start) => {
                        *dev_clone.lock().unwrap() = start.devices;
                        Frame {
                            reply: "start".into(),
                            ok: true,
                            quiescent: true,
                            ..Frame::default()
                        }
                    }
                    Command::Load(load) => {
                        let b = load.models.first().expect("Load must carry Binding");
                        cap_clone.lock().unwrap().push((
                            load.construction,
                            load.devices,
                            b.snapshot.clone(),
                            b.store.clone(),
                            b.components.clone(),
                        ));
                        Frame {
                            reply: "load".into(),
                            ok: true,
                            quiescent: true,
                            ..Frame::default()
                        }
                    }
                    _ => Frame {
                        reply: "ok".into(),
                        ok: true,
                        ..Frame::default()
                    },
                };
                write_frame(&mut stream, &reply).unwrap();
            }
        });

        let cfg = LlmClientConfig {
            endpoint: Some(socket),
            devices: "cuda:0".into(),
            construction: "h3-text-abcdef012345".into(),
            model_snapshot: Some(PathBuf::from("sha256:abcdef0123456789")),
            model_store: Some(PathBuf::from("/var/lib/tensorfs")),
            model_component: Some("text_encoder".into()),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        let client = CozyLlamaClient::connect(&cfg).unwrap();
        drop(client);
        srv.join().unwrap();

        assert_eq!(*captured_start_devices.lock().unwrap(), "cuda:0");
        let loads = captured.lock().unwrap();
        assert_eq!(loads.len(), 1);
        assert_eq!(loads[0].0, "h3-text-abcdef012345");
        assert_eq!(loads[0].1, "cuda:0");
        assert_eq!(loads[0].2, "sha256:abcdef0123456789");
        assert_eq!(loads[0].3, "/var/lib/tensorfs");
        assert_eq!(loads[0].4, vec!["text_encoder".to_owned()]);
    }

    #[test]
    fn extract_reusing_handles_construction_switch_binding_change_and_device_reconnect() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("reusing-switch.ipc");
        let listener = LocalListener::bind(&socket).unwrap();

        let starts = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let loads = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(
            String,
            String,
            String,
            Vec<String>,
        )>::new()));
        let starts_srv = std::sync::Arc::clone(&starts);
        let loads_srv = std::sync::Arc::clone(&loads);

        // Accept 2 sequential connections: connection 1 handles construction switch + binding
        // change on a fixed construction; connection 2 is dialed when `devices` changes!
        let srv = std::thread::spawn(move || {
            let own = Exact::open(&Birth::own().unwrap()).unwrap().unwrap();
            for _ in 0..2 {
                let Some(mut stream) = listener.accept_unless(&own).unwrap() else {
                    return;
                };
                while let Some(raw) = read_frame(&mut stream).unwrap() {
                    let cmd = Command::decode(&raw).unwrap();
                    let reply = match cmd {
                        Command::Hello => Frame {
                            reply: "hello".into(),
                            ok: true,
                            ..Frame::default()
                        },
                        Command::Start(start) => {
                            starts_srv.lock().unwrap().push(start.devices);
                            Frame {
                                reply: "start".into(),
                                ok: true,
                                quiescent: true,
                                ..Frame::default()
                            }
                        }
                        Command::Load(load) => {
                            let b = load.models.first().expect("binding");
                            loads_srv.lock().unwrap().push((
                                load.construction,
                                load.devices,
                                b.snapshot.clone(),
                                b.components.clone(),
                            ));
                            Frame {
                                reply: "load".into(),
                                ok: true,
                                quiescent: true,
                                ..Frame::default()
                            }
                        }
                        Command::PrepareRequest(prep) => Frame {
                            reply: "prepare_request".into(),
                            ok: true,
                            request_id: prep.request_id,
                            ..Frame::default()
                        },
                        Command::Invoke(inv) => {
                            let hs = ExtractedHiddenStates {
                                hidden_states_bf16: [0x3c, 0x3f].repeat(2 * 16),
                                seq_len: 2,
                                hidden_dim: 16,
                                token_tags: vec![1, 1],
                                attention_mask: Some(vec![1, 1]),
                                image_pad_mask: None,
                                captured_layers: vec!["l_out-49".into()],
                            };
                            let st = encode_hidden_states_safetensors(&hs).unwrap();
                            fs::write(inv.spool.join("tensor-hidden_states.safetensors"), &st)
                                .unwrap();
                            let doc = json!({
                                "mode": "encode_hidden_states",
                                "artifact": { "filename": "tensor-hidden_states.safetensors" }
                            });
                            fs::write(
                                inv.spool.join(RESULT_DOCUMENT),
                                serde_json::to_vec(&doc).unwrap(),
                            )
                            .unwrap();
                            Frame {
                                reply: "invoke".into(),
                                ok: true,
                                request_id: inv.request_id,
                                quiescent: true,
                                outcome: Some(Outcome {
                                    terminal: "succeeded".into(),
                                    origin: String::new(),
                                    code: String::new(),
                                    message: String::new(),
                                    traceback: String::new(),
                                }),
                                ..Frame::default()
                            }
                        }
                        Command::Release(_) => continue,
                        _ => Frame {
                            reply: "ok".into(),
                            ok: true,
                            ..Frame::default()
                        },
                    };
                    write_frame(&mut stream, &reply).unwrap();
                }
            }
        });

        let mut cache: Option<CozyLlamaClient> = None;
        let query = LlmHiddenStateQuery::minimax_h3_qwen3_vl("p", Qwen3VlMode::T2va, vec![], Some(16));

        // 1. Initial connect on cuda:0 with construction c-h3.
        let cfg1 = LlmClientConfig {
            endpoint: Some(socket.clone()),
            devices: "cuda:0".into(),
            construction: "c-h3".into(),
            model_snapshot: Some(PathBuf::from("sha256:1111")),
            model_component: Some("text_encoder".into()),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        assert_eq!(
            CozyLlamaClient::extract_reusing(&mut cache, &cfg1, &query)
                .unwrap()
                .seq_len,
            2
        );

        // 2. Switch construction on same connection -> sends Load without re-Start!
        let cfg2 = LlmClientConfig {
            construction: "c-flux2".into(),
            model_snapshot: Some(PathBuf::from("sha256:2222")),
            ..cfg1.clone()
        };
        assert_eq!(
            CozyLlamaClient::extract_reusing(&mut cache, &cfg2, &query)
                .unwrap()
                .seq_len,
            2
        );

        // 3. Change snapshot/component with FIXED construction name -> reloads cleanly!
        let cfg3 = LlmClientConfig {
            model_snapshot: Some(PathBuf::from("sha256:3333")),
            model_component: Some("text_encoder_2".into()),
            ..cfg2.clone()
        };
        assert_eq!(
            CozyLlamaClient::extract_reusing(&mut cache, &cfg3, &query)
                .unwrap()
                .seq_len,
            2
        );

        // 4. Change `devices` ("cuda:0" -> "cuda:1") -> closes old socket & reconnects with new Start!
        let cfg4 = LlmClientConfig {
            devices: "cuda:1".into(),
            ..cfg3.clone()
        };
        assert_eq!(
            CozyLlamaClient::extract_reusing(&mut cache, &cfg4, &query)
                .unwrap()
                .seq_len,
            2
        );

        drop(cache);
        srv.join().unwrap();

        assert_eq!(*starts.lock().unwrap(), vec!["cuda:0", "cuda:1"]);
        let seen_loads = loads.lock().unwrap();
        assert_eq!(seen_loads.len(), 4);
        assert_eq!(seen_loads[0], ("c-h3".into(), "cuda:0".into(), "sha256:1111".into(), vec!["text_encoder".into()]));
        assert_eq!(seen_loads[1], ("c-flux2".into(), "cuda:0".into(), "sha256:2222".into(), vec!["text_encoder".into()]));
        assert_eq!(seen_loads[2], ("c-flux2".into(), "cuda:0".into(), "sha256:3333".into(), vec!["text_encoder_2".into()]));
        assert_eq!(seen_loads[3], ("c-flux2".into(), "cuda:1".into(), "sha256:3333".into(), vec!["text_encoder_2".into()]));
    }

    fn make_fake_exec(path: &Path, body: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, body).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
        }
    }

    #[test]
    fn companion_llama_binary_discovery_prefers_env_then_cozy_llama_over_cozy_llm_and_refuses_missing()
    {
        let dir = tempfile::tempdir().unwrap();
        let exe_dir = dir.path().join("bin");
        let home_dir = dir.path().join("home");
        let names = &["cozy-llama", "cozy-llm"];

        // 1. Nothing installed -> loud refusal naming COZY_NATIVE_LLM_BIN and every searched path.
        let err = discover_companion_llama_binary_with(
            None,
            None,
            Some(&exe_dir),
            Some(&home_dir),
            names,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(ENV_COZY_NATIVE_LLM_BIN), "msg={msg}");
        assert!(msg.contains("cozy-llama"), "msg={msg}");
        assert!(msg.contains("cozy-llm"), "msg={msg}");
        assert!(msg.contains("refusing silent fallback"), "msg={msg}");

        // 2. ~/.cozy/bin/cozy-llm found when it is the only binary.
        let home_llm = home_dir.join(".cozy").join("bin").join("cozy-llm");
        make_fake_exec(&home_llm, "#!/bin/sh\n");
        assert_eq!(
            discover_companion_llama_binary_with(
                None,
                None,
                Some(&exe_dir),
                Some(&home_dir),
                names,
            )
            .unwrap(),
            home_llm
        );

        // 3. ~/.cozy/bin/cozy-llama takes precedence over ~/.cozy/bin/cozy-llm.
        let home_llama = home_dir.join(".cozy").join("bin").join("cozy-llama");
        make_fake_exec(&home_llama, "#!/bin/sh\n");
        assert_eq!(
            discover_companion_llama_binary_with(
                None,
                None,
                Some(&exe_dir),
                Some(&home_dir),
                names,
            )
            .unwrap(),
            home_llama
        );

        // 4. Sibling cozy-llm next to current_exe() takes precedence over ~/.cozy/bin/cozy-llama.
        let sib_llm = exe_dir.join("cozy-llm");
        make_fake_exec(&sib_llm, "#!/bin/sh\n");
        assert_eq!(
            discover_companion_llama_binary_with(
                None,
                None,
                Some(&exe_dir),
                Some(&home_dir),
                names,
            )
            .unwrap(),
            sib_llm
        );

        // 5. Sibling cozy-llama takes precedence over sibling cozy-llm.
        let sib_llama = exe_dir.join("cozy-llama");
        make_fake_exec(&sib_llama, "#!/bin/sh\n");
        assert_eq!(
            discover_companion_llama_binary_with(
                None,
                None,
                Some(&exe_dir),
                Some(&home_dir),
                names,
            )
            .unwrap(),
            sib_llama
        );

        // 6. COZY_NATIVE_LLM_BIN overrides sibling; invalid COZY_NATIVE_LLM_BIN fails loudly!
        let missing_env = dir.path().join("does-not-exist");
        let env_err = discover_companion_llama_binary_with(
            None,
            Some(&missing_env),
            Some(&exe_dir),
            Some(&home_dir),
            names,
        )
        .unwrap_err();
        assert!(env_err.to_string().contains(ENV_COZY_NATIVE_LLM_BIN));

        let env_bin = dir.path().join("custom-llama");
        make_fake_exec(&env_bin, "#!/bin/sh\n");
        assert_eq!(
            discover_companion_llama_binary_with(
                None,
                Some(&env_bin),
                Some(&exe_dir),
                Some(&home_dir),
                names,
            )
            .unwrap(),
            env_bin
        );

        // 7. Explicit config.companion_bin overrides COZY_NATIVE_LLM_BIN.
        let explicit_bin = dir.path().join("explicit-llama");
        make_fake_exec(&explicit_bin, "#!/bin/sh\n");
        assert_eq!(
            discover_companion_llama_binary_with(
                Some(&explicit_bin),
                Some(&env_bin),
                Some(&exe_dir),
                Some(&home_dir),
                names,
            )
            .unwrap(),
            explicit_bin
        );
    }

    #[test]
    fn companion_socket_dir_keeps_unix_path_short_even_with_long_spool_root() {
        let dir = tempfile::tempdir().unwrap();
        let long_spool = dir
            .path()
            .join("a_very_long_directory_segment_that_would_overflow_macos_sun_len_limit_1234567890");
        fs::create_dir_all(&long_spool).unwrap();

        let (socket_dir, socket_path) = create_companion_socket_dir(Some(&long_spool)).unwrap();
        let _cleanup = ScopedSpoolDir {
            path: socket_dir.clone(),
        };
        assert!(socket_dir.is_dir());
        assert!(
            socket_path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("cozy-llama-")
        );
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            assert!(
                socket_path.as_os_str().as_bytes().len() < MAX_UNIX_SOCKET_PATH_BYTES,
                "socket path too long ({} B): {}",
                socket_path.as_os_str().as_bytes().len(),
                socket_path.display()
            );
        }
    }

    #[test]
    fn auto_spawn_defaults_false_in_default_and_true_in_from_env() {
        assert!(!LlmClientConfig::default().auto_spawn);
        assert!(!LlmClientConfig::default().with_env_defaults().auto_spawn);
        assert!(LlmClientConfig::from_env().auto_spawn);
    }

    #[cfg(unix)]
    #[test]
    fn companion_auto_spawn_fails_fast_on_early_exit_and_cleans_up_on_drop() {
        let dir = tempfile::tempdir().unwrap();

        // 1. Early exit fails fast with exit status & stderr and removes its temp socket dir.
        let fail_script = dir.path().join("mock-fail-llama");
        make_fake_exec(
            &fail_script,
            "#!/bin/sh\necho 'simulated startup error' >&2\nexit 17\n",
        );
        let t0 = Instant::now();
        let err = spawn_companion_llama_with(
            &fail_script,
            Some(dir.path()),
            Some(dir.path()),
            Duration::from_secs(10),
            None,
        )
        .err()
        .expect("early-exiting mock must fail");
        assert!(
            t0.elapsed() < Duration::from_secs(3),
            "early exit should fail fast, took {:?}",
            t0.elapsed()
        );
        let msg = err.to_string();
        assert!(msg.contains("exited early"), "msg={msg}");
        assert!(msg.contains("simulated startup error"), "msg={msg}");

        // 1b. Verbose stderr (> 4 KiB) still surfaces the trailing error excerpt instead of empty.
        let verbose_stderr = dir.path().join("verbose-stderr.log");
        let mut big = "startup-log-line\n".repeat(400);
        big.push_str("FATAL: tail sentinel error after 6KiB");
        fs::write(&verbose_stderr, &big).unwrap();
        let excerpt = read_stderr_excerpt(&verbose_stderr);
        assert!(
            excerpt.contains("FATAL: tail sentinel error after 6KiB"),
            "expected tail excerpt for >4 KiB stderr, got: {excerpt}"
        );
        assert!(excerpt.contains("stderr (tail):"));

        // 2. Auto-spawn config with missing explicit companion binary fails loudly without fallback.
        let missing_cfg = LlmClientConfig {
            auto_spawn: true,
            companion_bin: Some(dir.path().join("nonexistent-cozy-llama")),
            ..LlmClientConfig::default()
        };
        let err = CozyLlamaClient::connect(&missing_cfg)
            .err()
            .expect("missing companion_bin must fail loudly");
        assert!(err.to_string().contains("refusing silent fallback"));

        // 3. ManagedLlamaProcess Drop kills + reaps a long-lived child and deletes its socket dir.
        let sleep_script = dir.path().join("mock-sleep-llama");
        make_fake_exec(&sleep_script, "#!/bin/sh\nexec sleep 60\n");
        let sock_dir = dir.path().join("managed-sock-dir");
        fs::create_dir_all(&sock_dir).unwrap();
        let child = ProcessCommand::new(&sleep_script)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let managed = ManagedLlamaProcess {
            child,
            socket_dir: sock_dir.clone(),
            binary: sleep_script,
        };
        let pid = managed.id();
        assert!(managed.socket_dir().is_dir());
        drop(managed);

        assert!(
            !sock_dir.exists(),
            "ManagedLlamaProcess::drop must delete temporary socket directory"
        );
        // Verify child was killed & reaped (no live process with `pid`).
        #[cfg(target_os = "linux")]
        {
            let proc_stat = PathBuf::from(format!("/proc/{pid}/stat"));
            if let Ok(stat) = fs::read_to_string(&proc_stat) {
                assert!(
                    stat.contains(") Z "),
                    "child pid {pid} should be gone/dead after ManagedLlamaProcess::drop, got: {stat}"
                );
            }
        }
        let _ = pid;
    }

    #[test]
    fn tier2_hidden_state_queries_match_exact_layer_and_prompt_contracts() {
        // 1. p-h3-image Qwen3-VL-4B: 0-based decoder outputs l_out-{12,18,24,30} + post-final-norm
        //    layer 35 (`result_norm`), hf_hidden_state_index=false, concat_layers=true, <=8 refs.
        let ph3 = LlmHiddenStateQuery::p_h3_image_qwen3_vl("lantern", vec![], Some(12_800));
        assert_eq!(ph3.layers, vec![12, 18, 24, 30]);
        assert!(!ph3.hf_hidden_state_index);
        assert!(ph3.include_final_norm);
        assert!(ph3.concat_layers);
        assert!(!ph3.add_special_tokens);
        assert!(ph3.parse_special);
        assert_eq!(ph3.qwen3vl_mode, Some(Qwen3VlMode::T2va));
        assert_eq!(ph3.prompt, "lantern");
        let ph3_wire = ph3.to_prepare_payload();
        assert_eq!(ph3_wire["layers"], json!([12, 18, 24, 30]));
        assert_eq!(ph3_wire["hf_hidden_state_index"], json!(false));
        assert_eq!(ph3_wire["include_final_norm"], json!(true));

        // Edit / upscale `"Edit <Picture 1>. "` prefixing (and non-double-prepending).
        let one_ref = || vec![LlmRefMedia::Image(LlmRgbImage::new(2, 2, vec![0u8; 12]).unwrap())];
        let ph3_edit =
            LlmHiddenStateQuery::p_h3_image_qwen3_vl("make the sky twilight", one_ref(), Some(12_800));
        assert_eq!(ph3_edit.qwen3vl_mode, Some(Qwen3VlMode::Ref2va));
        assert_eq!(ph3_edit.prompt, "Edit <Picture 1>. make the sky twilight");

        let ph3_upscale = LlmHiddenStateQuery::p_h3_image_qwen3_vl(
            minimax_h3::PH3_IMAGE_UPSCALE_PROMPT,
            one_ref(),
            Some(12_800),
        );
        assert_eq!(
            ph3_upscale.prompt,
            format!("Edit <Picture 1>. {}", minimax_h3::PH3_IMAGE_UPSCALE_PROMPT)
        );

        let ph3_already_prefixed = LlmHiddenStateQuery::p_h3_image_qwen3_vl(
            "  Edit <Picture 1>. keep the lantern bright",
            one_ref(),
            Some(12_800),
        );
        assert_eq!(
            ph3_already_prefixed.prompt,
            "  Edit <Picture 1>. keep the lantern bright"
        );

        let ph3_subject_defs = LlmHiddenStateQuery::p_h3_image_qwen3_vl(
            "subject_definitions: lantern",
            one_ref(),
            Some(12_800),
        );
        assert_eq!(ph3_subject_defs.prompt, "subject_definitions: lantern");

        // Refuse > 8 references loudly.
        let too_many_refs: Vec<LlmRefMedia> = (0..9)
            .map(|_| LlmRefMedia::Image(LlmRgbImage::new(2, 2, vec![0u8; 12]).unwrap()))
            .collect();
        assert!(
            resolve_p_h3_image_hidden_states(
                &LlmClientConfig::default(),
                None,
                "too many",
                too_many_refs,
                12_800
            )
            .is_err()
        );

        // 2. flux-3-klein Qwen3-VL-4B: HF layers [4,8,12,16,20,24,28,32], Qwen3-VL chat template,
        //    pad_multiple=80, max_length=4096, parse_special=true, add_special_tokens=false.
        let f3 = LlmHiddenStateQuery::flux3_klein_qwen3_vl("emerald teapot", Some(20_480));
        assert_eq!(f3.layers, vec![4, 8, 12, 16, 20, 24, 28, 32]);
        assert!(f3.hf_hidden_state_index);
        assert!(!f3.include_final_norm);
        assert!(f3.concat_layers);
        assert!(!f3.add_special_tokens);
        assert!(f3.parse_special);
        assert_eq!(f3.pad_multiple, Some(80));
        assert_eq!(f3.max_length, Some(4096));
        assert_eq!(
            f3.prompt,
            "<|im_start|>user\nemerald teapot<|im_end|>\n<|im_start|>assistant\n"
        );
        let f3_empty = LlmHiddenStateQuery::flux3_klein_qwen3_vl("", Some(20_480));
        assert_eq!(
            f3_empty.prompt,
            "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n"
        );

        // 3. krea-2 Qwen3-VL-4B: l_out indices [1,4,7,...,34], hf=false, drop_idx=34, max_length=546.
        let k2 = LlmHiddenStateQuery::krea2_qwen3_vl("alpine lake", Some(30_720));
        assert_eq!(k2.layers, vec![1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34]);
        assert!(!k2.hf_hidden_state_index);
        assert!(k2.concat_layers);
        assert!(!k2.add_special_tokens);
        assert!(k2.parse_special);
        assert_eq!(k2.drop_idx, 34);
        assert_eq!(k2.max_length, Some(546));
        assert!(k2.prompt.starts_with(krea_2::KREA2_PROMPT_PREFIX));
        assert!(k2.prompt.ends_with(krea_2::KREA2_PROMPT_SUFFIX));
        assert!(k2.prompt.contains("alpine lake"));

        let k2_empty_pics =
            LlmHiddenStateQuery::krea2_qwen3_vl_with_pictures("alpine lake", vec![], false, Some(30_720));
        assert_eq!(k2_empty_pics.prompt, k2.prompt);
        assert_eq!(k2_empty_pics.max_length, Some(546));

        let k2_edit_pics = LlmHiddenStateQuery::krea2_qwen3_vl_with_pictures(
            "change sky to sunset",
            vec![
                LlmRgbImage::new(8, 8, vec![128; 8 * 8 * 3]).unwrap(),
                LlmRgbImage::new(8, 8, vec![64; 8 * 8 * 3]).unwrap(),
            ],
            false,
            Some(30_720),
        );
        assert_eq!(k2_edit_pics.images.len(), 2);
        assert_eq!(k2_edit_pics.drop_idx, 34);
        assert_eq!(k2_edit_pics.max_length, None);
        assert_eq!(
            k2_edit_pics.prompt,
            format!(
                "{}<__media__><__media__>change sky to sunset{}",
                krea_2::KREA2_PROMPT_PREFIX,
                krea_2::KREA2_PROMPT_SUFFIX
            )
        );

        let k2_ctrl_pics = LlmHiddenStateQuery::krea2_qwen3_vl_with_pictures(
            "marble statue",
            vec![LlmRgbImage::new(8, 8, vec![32; 8 * 8 * 3]).unwrap()],
            true,
            Some(30_720),
        );
        assert_eq!(k2_ctrl_pics.images.len(), 1);
        assert_eq!(k2_ctrl_pics.max_length, None);
        assert_eq!(
            k2_ctrl_pics.prompt,
            format!(
                "{}Picture 1: <__media__>marble statue{}",
                krea_2::KREA2_PROMPT_PREFIX,
                krea_2::KREA2_PROMPT_SUFFIX
            )
        );

        // 4. moss-image Qwen3.5-9B: FinalNorm (layers=[]), chat template, max_length=4096.
        let moss = LlmHiddenStateQuery::moss_image_qwen35("ceramic vase", Some(4096));
        assert!(moss.layers.is_empty());
        assert!(!moss.hf_hidden_state_index);
        assert!(!moss.add_special_tokens);
        assert!(moss.parse_special);
        assert_eq!(moss.max_length, Some(4096));
        assert_eq!(
            moss.prompt,
            "<|im_start|>user\nceramic vase<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );

        // 5. Zero silent fallback across all 4 resolvers when no endpoint / precomputed file is set.
        let empty = LlmClientConfig::default();
        assert!(resolve_p_h3_image_hidden_states(&empty, None, "p", vec![], 12_800).is_err());
        assert!(resolve_flux3_klein_hidden_states(&empty, None, "p", 20_480).is_err());
        assert!(resolve_krea2_hidden_states(&empty, None, "p", 30_720).is_err());
        assert!(resolve_moss_image_hidden_states(&empty, None, "p", 4096).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn companion_eof_captures_stderr_tail_and_exit_status_as_config_error() {
        let dir = tempfile::tempdir().unwrap();
        let sock_dir = dir.path().join("companion-crash");
        fs::create_dir_all(&sock_dir).unwrap();
        let stderr_path = sock_dir.join("stderr.log");
        fs::write(&stderr_path, "GGML_ABORT: simulated ssm_conv1d rank mismatch\n").unwrap();

        let child = ProcessCommand::new("/bin/sh")
            .args(["-c", "exit 134"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();

        let (client_stream, server_stream) = platform::ipc::pair().unwrap();
        drop(server_stream); // Immediate EOF on read/write.

        let mut client = CozyLlamaClient::from_stream(client_stream, "test", 0, None);
        client.managed_child = Some(ManagedLlamaProcess {
            child,
            socket_dir: sock_dir.clone(),
            binary: PathBuf::from("/bin/sh"),
        });

        let err = client
            .handshake(None, None, None)
            .expect_err("EOF on dead companion must fail");
        match err {
            Error::TextEncoder(msg) => {
                assert!(
                    msg.contains("134"),
                    "expected companion exit status in error, got: {msg}"
                );
                assert!(
                    msg.contains("simulated ssm_conv1d rank mismatch"),
                    "expected stderr.log excerpt in error, got: {msg}"
                );
            }
            other => panic!("expected Error::TextEncoder (never raw Error::Io), got: {other:?}"),
        }
        drop(client);
        assert!(
            !sock_dir.exists(),
            "ManagedLlamaProcess::drop must still clean up socket_dir after capturing diagnostics"
        );
    }

    #[test]
    fn cozy_llama_refusal_formats_plain_english_with_model_and_component_context() {
        let snap = Path::new("sha256:8a9b0c1d2e3f44556677889900aabbccddeeff0011223344556677889900aabb");
        let msg = format_cozy_llama_refusal(
            "Load",
            "metadata_plan_failed",
            "missing HuggingFace tokenizer assets",
            Some(snap),
            Some("text_encoder"),
        );
        assert!(
            msg.contains("failed to prepare text encoder metadata/tokenizer"),
            "{msg}"
        );
        assert!(msg.contains("checkpoint 8a9b0c1d2e3f"), "{msg}");
        assert!(msg.contains("text_encoder"), "{msg}");
        assert!(msg.contains("[metadata_plan_failed]"), "{msg}");
        assert!(
            !Error::TextEncoder(msg.clone())
                .to_string()
                .contains("invalid configuration"),
            "text encoder error must never be labeled invalid configuration"
        );
    }

    #[test]
    fn flux2_dev_query_applies_mistral_system_message_template_and_strips_img_tag() {
        let dev = LlmHiddenStateQuery::flux2("A [IMG]red apple on wood", Flux2EncoderProfile::Dev);
        assert_eq!(
            dev.prompt,
            format!(
                "[SYSTEM_PROMPT]{}[/SYSTEM_PROMPT][INST]A red apple on wood[/INST]",
                LlmHiddenStateQuery::FLUX2_DEV_SYSTEM_MESSAGE
            )
        );
        assert!(dev.add_special_tokens);
        assert!(dev.parse_special);
        assert_eq!(dev.layers, vec![9, 19, 29]);
        assert_eq!(dev.expected_hidden_dim, Some(15_360));

        // Pre-templated prompt is not double-wrapped.
        let already = LlmHiddenStateQuery::flux2(dev.prompt.clone(), Flux2EncoderProfile::Dev);
        assert_eq!(already.prompt, dev.prompt);

        // Klein profiles receive Diffusers' Qwen3 non-thinking chat template (and never Mistral's
        // SYSTEM_MESSAGE wrapper), leaving pre-templated prompts untouched.
        let expected_klein = "<|im_start|>user\npaper lantern<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let k9 = LlmHiddenStateQuery::flux2("paper lantern", Flux2EncoderProfile::Klein9B);
        assert_eq!(k9.prompt, expected_klein);
        let k4 = LlmHiddenStateQuery::flux2("paper lantern", Flux2EncoderProfile::Klein4B);
        assert_eq!(k4.prompt, expected_klein);
        let k9_already = LlmHiddenStateQuery::flux2(k9.prompt.clone(), Flux2EncoderProfile::Klein9B);
        assert_eq!(k9_already.prompt, expected_klein);
    }

    #[test]
    fn ltx25_gemma_uses_raw_interleaved_packing_and_qwen_image_2_always_sets_mode() {
        let ltx = LlmHiddenStateQuery::ltx25_gemma("ocean waves at dawn", 48, 1024, Some(188_160));
        assert_eq!(ltx.gemma4_all_layers, Some(48));
        assert_eq!(ltx.packing.as_deref(), Some("gemma_interleaved"));
        let ltx_wire = ltx.to_prepare_payload();
        assert_eq!(ltx_wire["packing"], json!("gemma_interleaved"));
        assert_eq!(ltx_wire["gemma4_all_layers"], json!(48));

        // Qwen-Image 2.1 T2I (0 references) MUST still set qwen3vl_mode = "qwen_image_2".
        let q2_t2i = LlmHiddenStateQuery::qwen_image_2("ceramic teapot", vec![], 0, Some(4096));
        assert_eq!(q2_t2i.qwen3vl_mode, Some(Qwen3VlMode::QwenImage2));
        let q2_t2i_wire = q2_t2i.to_prepare_payload();
        assert_eq!(q2_t2i_wire["qwen3vl_mode"], json!("qwen_image_2"));
        assert_eq!(q2_t2i_wire["return_image_pad_mask"], json!(true));
        assert!(q2_t2i_wire.get("drop_idx").is_none());

        // Qwen-Image 2.1 Edit (1+ references) ALSO sets qwen3vl_mode = "qwen_image_2".
        let img = LlmRefMedia::Image(LlmRgbImage::new(2, 2, vec![0u8; 12]).unwrap());
        let q2_edit =
            LlmHiddenStateQuery::qwen_image_2("make sky twilight", vec![img], 0, Some(4096));
        assert_eq!(q2_edit.qwen3vl_mode, Some(Qwen3VlMode::QwenImage2));
        let q2_edit_wire = q2_edit.to_prepare_payload();
        assert_eq!(q2_edit_wire["qwen3vl_mode"], json!("qwen_image_2"));
        assert_eq!(
            serde_json::to_string(&Qwen3VlMode::QwenImage2).unwrap(),
            "\"qwen_image_2\""
        );
    }

    #[test]
    fn empty_text_only_prompts_normalize_to_single_space_for_no_special_tokens_builders() {
        // Bug 1 regression: Qwen3-VL / Anima text-only hidden-state extraction runs with
        // `add_special_tokens = false`; an empty prompt with no references must normalize to `" "`
        // so `cozy-llama` tokenizes >= 1 token instead of failing with `prompt tokenized to 0 tokens`.
        let h3_empty =
            LlmHiddenStateQuery::minimax_h3_qwen3_vl("", Qwen3VlMode::Fl2va, vec![], Some(5120));
        assert_eq!(h3_empty.prompt, " ");

        let h3_img_empty =
            LlmHiddenStateQuery::minimax_h3_image_qwen3_vl("", vec![], Some(5120));
        assert_eq!(h3_img_empty.prompt, " ");
        assert_eq!(h3_img_empty.qwen3vl_mode, Some(Qwen3VlMode::T2va));

        let img_h3 = LlmRefMedia::Image(LlmRgbImage::new(2, 2, vec![0u8; 12]).unwrap());
        let h3_img_edit = LlmHiddenStateQuery::minimax_h3_image_qwen3_vl(
            "<Picture 1> standing in a desert",
            vec![img_h3],
            Some(5120),
        );
        assert_eq!(
            h3_img_edit.qwen3vl_mode,
            Some(Qwen3VlMode::MinimaxH3Image)
        );

        let ph3_empty = LlmHiddenStateQuery::p_h3_image_qwen3_vl("", vec![], Some(2560));
        assert_eq!(ph3_empty.prompt, " ");

        let anima_empty = LlmHiddenStateQuery::anima_qwen3("", Some(1024));
        assert_eq!(anima_empty.prompt, " ");

        // Non-empty prompts remain completely untouched.
        let h3_nonempty = LlmHiddenStateQuery::minimax_h3_qwen3_vl(
            "red fox",
            Qwen3VlMode::T2va,
            vec![],
            Some(5120),
        );
        assert_eq!(h3_nonempty.prompt, "red fox");

        // Empty prompt WITH a visual reference keeps `""` (vision tokens provide non-empty sequence).
        let img = LlmRefMedia::Image(LlmRgbImage::new(2, 2, vec![0u8; 12]).unwrap());
        let h3_ref =
            LlmHiddenStateQuery::minimax_h3_qwen3_vl("", Qwen3VlMode::Ref2va, vec![img], Some(5120));
        assert_eq!(h3_ref.prompt, "");
    }

    #[test]
    fn llm_construction_key_is_family_agnostic_and_distinguishes_snapshot_and_component() {
        let sha_a = Path::new("sha256:ABCDEF0123456789abcdef0123456789");
        let sha_b = Path::new("sha256:99999999999988888888888888888888");
        assert_eq!(
            llm_construction_key(sha_a, Some("text_encoder")),
            "llm-abcdef012345-text_encoder"
        );
        assert_eq!(
            llm_construction_key(sha_a, Some("upsampler")),
            "llm-abcdef012345-upsampler"
        );
        assert_eq!(llm_construction_key(sha_a, None), "llm-abcdef012345");
        assert_ne!(
            llm_construction_key(sha_a, Some("text_encoder")),
            llm_construction_key(sha_b, Some("text_encoder"))
        );
    }

    #[test]
    fn extract_reusing_releases_previous_construction_before_loading_replacement_and_supports_unload_to_ram() {
        // Regression for live GPU finding (`ramiris`): switching checkpoints/lanes within the same
        // `cozy-runtime` session (e.g. `flux-2-klein-9b int8` -> `9b bf16` -> `4b bf16`) MUST send
        // `Command::Release` for the old construction BEFORE sending `Command::Load` for the new
        // one so `cozy-llama` never retains 33+ GiB of stale LLMs in VRAM.
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("swap-release.ipc");
        let listener = platform::ipc::LocalListener::bind(&sock).unwrap();

        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let events_srv = std::sync::Arc::clone(&events);
        let srv = std::thread::spawn(move || {
            let own = platform::process::Birth::own()
                .and_then(|b| platform::process::Exact::open(&b))
                .unwrap()
                .unwrap();
            let mut stream = listener.accept_unless(&own).unwrap().unwrap();
            let mut active: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
            let mut prepared_req: Option<String> = None;
            while let Some(raw) = read_frame(&mut stream).unwrap() {
                match Command::decode(&raw).unwrap() {
                    Command::Hello => {
                        write_frame(
                            &mut stream,
                            &json!({"reply": "hello", "ok": true, "pid": std::process::id()}),
                        )
                        .unwrap();
                    }
                    Command::Start(_) => {
                        write_frame(&mut stream, &json!({"reply": "start", "ok": true})).unwrap();
                    }
                    Command::Load(load) => {
                        events_srv
                            .lock()
                            .unwrap()
                            .push(format!("load:{}", load.construction));
                        active.insert(load.construction);
                        write_frame(&mut stream, &json!({"reply": "load", "ok": true})).unwrap();
                    }
                    Command::Release(rel) => {
                        for c in &rel.constructions {
                            events_srv.lock().unwrap().push(format!("release:{c}"));
                            active.remove(c);
                        }
                    }
                    Command::Map(map) => {
                        events_srv.lock().unwrap().push(format!(
                            "map:{}:{:?}",
                            map.construction, map.level
                        ));
                        if map.level == Level::Ram {
                            if map.construction == "*" {
                                active.clear();
                            } else {
                                active.remove(&map.construction);
                            }
                        }
                        write_frame(&mut stream, &json!({"reply": "map", "ok": true})).unwrap();
                    }
                    Command::PrepareRequest(req) => {
                        prepared_req = Some(req.request_id.clone());
                        write_frame(
                            &mut stream,
                            &json!({"reply": "prepare_request", "ok": true, "request_id": req.request_id}),
                        )
                        .unwrap();
                    }
                    Command::Invoke(inv) => {
                        let _ = prepared_req.take();
                        let hs = synthetic_hidden_states("ok", 2, 8, &["l_out-8"]);
                        let bytes = encode_hidden_states_safetensors(&hs).unwrap();
                        let st_path = inv.spool.join("tensor-hidden_states.safetensors");
                        fs::write(&st_path, &bytes).unwrap();
                        let doc = json!({
                            "mode": "encode_hidden_states",
                            "artifact": { "filename": "tensor-hidden_states.safetensors" },
                        });
                        fs::write(
                            inv.spool.join(RESULT_DOCUMENT),
                            serde_json::to_vec(&doc).unwrap(),
                        )
                        .unwrap();
                        write_frame(
                            &mut stream,
                            &json!({
                                "reply": "invoke",
                                "ok": true,
                                "request_id": inv.request_id,
                                "quiescent": true,
                                "outcome": {"terminal": "succeeded"},
                                "result_ref": {"digest": "sha256:00", "length": 1}
                            }),
                        )
                        .unwrap();
                    }
                    _ => {}
                }
            }
        });

        let mut cache: Option<CozyLlamaClient> = None;
        let mut query = LlmHiddenStateQuery::flux2("sunflower", Flux2EncoderProfile::Klein4B);
        query.expected_hidden_dim = Some(8);

        let cfg_1 = LlmClientConfig {
            endpoint: Some(sock.clone()),
            construction: "llm-111111111111-text_encoder".into(),
            model_snapshot: Some(PathBuf::from("sha256:111111111111")),
            model_component: Some("text_encoder".into()),
            ..LlmClientConfig::default()
        };
        let _ = CozyLlamaClient::extract_reusing(&mut cache, &cfg_1, &query).unwrap();
        assert!(cache.as_ref().unwrap().daemon_pid().is_some());

        // Switching to a second checkpoint MUST release `llm-111111111111-text_encoder` BEFORE
        // loading `llm-222222222222-text_encoder`.
        let cfg_2 = LlmClientConfig {
            endpoint: Some(sock.clone()),
            construction: "llm-222222222222-text_encoder".into(),
            model_snapshot: Some(PathBuf::from("sha256:222222222222")),
            model_component: Some("text_encoder".into()),
            ..LlmClientConfig::default()
        };
        let _ = CozyLlamaClient::extract_reusing(&mut cache, &cfg_2, &query).unwrap();

        // Explicit `unload_to_ram()` sends synchronous `Map(Level::Ram)` on `"*"` while keeping
        // the IPC connection warm so a subsequent `extract_reusing` reloads cleanly in-process.
        cache.as_mut().unwrap().unload_to_ram().unwrap();
        let _ = CozyLlamaClient::extract_reusing(&mut cache, &cfg_1, &query).unwrap();

        drop(cache);
        srv.join().unwrap();

        let trace = events.lock().unwrap().clone();
        assert_eq!(
            trace,
            vec![
                "load:llm-111111111111-text_encoder",
                "map:llm-111111111111-text_encoder:Ram",
                "load:llm-222222222222-text_encoder",
                "map:*:Ram",
                "load:llm-111111111111-text_encoder",
            ]
        );
    }

    #[test]
    fn shared_daemon_socket_path_isolates_cuda_visible_devices_and_accepts_bare_ordinals() {
        assert_eq!(parse_cuda_ordinal_for_llama("cuda:0"), Some(0));
        assert_eq!(parse_cuda_ordinal_for_llama("CUDA:2"), Some(2));
        assert_eq!(parse_cuda_ordinal_for_llama("0"), Some(0));
        assert_eq!(parse_cuda_ordinal_for_llama("1,2"), Some(1));
        assert_eq!(parse_cuda_ordinal_for_llama(""), None);

        // Two multi-GPU workers both receive logical `cuda:0` but distinct `CUDA_VISIBLE_DEVICES`.
        assert_eq!(shared_daemon_device_tag("cuda:0", Some("0")), "gpu0");
        assert_eq!(shared_daemon_device_tag("cuda:0", Some("1")), "gpu1");
        assert_eq!(shared_daemon_device_tag("0", Some("3")), "gpu3");
        // Logical ordinal indexes into comma-separated CUDA_VISIBLE_DEVICES.
        assert_eq!(shared_daemon_device_tag("cuda:1", Some("2,5")), "gpu5");
        // UUIDs hash cleanly to short deterministic tags without colliding.
        let u0 = shared_daemon_device_tag("cuda:0", Some("GPU-11111111-aaaa-bbbb-cccc-000000000000"));
        let u1 = shared_daemon_device_tag("cuda:0", Some("GPU-22222222-aaaa-bbbb-cccc-111111111111"));
        assert!(u0.starts_with("gpu-") && u0.len() == 16);
        assert!(u1.starts_with("gpu-") && u1.len() == 16);
        assert_ne!(u0, u1);
        // Without CUDA_VISIBLE_DEVICES, falls back to logical ordinal or cpu.
        assert_eq!(shared_daemon_device_tag("cuda:2", None), "gpu2");
        assert_eq!(shared_daemon_device_tag("", None), "cpu");

        // Dead-PID lockfile recovery succeeds immediately without waiting for stale timeout.
        let dir = tempfile::tempdir().unwrap();
        let lock_path = dir.path().join("test.lock");
        fs::write(&lock_path, "99999999\n").unwrap();
        let acquired = SharedDaemonSpawnLock::acquire(&lock_path, Duration::from_secs(2));
        assert!(acquired.is_ok(), "stale dead-PID lock must be reclaimed: {acquired:?}");
        drop(acquired);
        assert!(!lock_path.exists());
    }

    #[cfg(unix)]
    #[test]
    fn shared_daemon_socket_path_falls_back_to_xdg_and_user_scoped_tmp_when_tmpdir_too_long() {
        let long_tmp = PathBuf::from(
            "/var/lib/cozy/engine/gpu/jit/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/tmp",
        );
        assert!(long_tmp.as_os_str().len() > MAX_UNIX_SOCKET_PATH_BYTES);

        let cfg = LlmClientConfig {
            devices: "cuda:0".into(),
            shared_daemon_dir: None,
            companion_root: None,
            spool_root: Some(long_tmp.clone()),
            ..LlmClientConfig::default()
        };

        // 1. Prefer XDG_RUNTIME_DIR when set and within SUN_LEN budget.
        let xdg_path = shared_daemon_socket_path_with_env(
            &cfg,
            Some("0"),
            &long_tmp,
            Some(Path::new("/run/user/1000")),
            Some("alice"),
        );
        assert!(
            xdg_path.as_os_str().len() <= MAX_UNIX_SOCKET_PATH_BYTES,
            "XDG path exceeds limit: {}",
            xdg_path.display()
        );
        assert_eq!(
            xdg_path,
            PathBuf::from("/run/user/1000/cozy-llama-alice/cozy-llama-gpu0.ipc")
        );
        assert!(xdg_path.to_string_lossy().contains("alice"));
    }

    #[cfg(unix)]
    #[test]
    fn shared_daemon_socket_path_shares_across_distinct_package_roots_and_spools() {
        let pkg_a = LlmClientConfig {
            devices: "cuda:0".into(),
            shared_daemon_dir: None,
            companion_root: Some(PathBuf::from("/var/lib/cozy/env/hub-flux-2")),
            spool_root: Some(PathBuf::from("/var/lib/cozy/runs/run-1")),
            ..LlmClientConfig::default()
        };
        let pkg_b = LlmClientConfig {
            devices: "cuda:0".into(),
            shared_daemon_dir: None,
            companion_root: Some(PathBuf::from("/var/lib/cozy/env/hub-fibo-2")),
            spool_root: Some(PathBuf::from("/var/lib/cozy/runs/run-2")),
            ..LlmClientConfig::default()
        };
        let path_a = shared_daemon_socket_path_with_env(
            &pkg_a,
            Some("1"),
            Path::new("/tmp"),
            None,
            Some("root"),
        );
        let path_b = shared_daemon_socket_path_with_env(
            &pkg_b,
            Some("1"),
            Path::new("/tmp"),
            None,
            Some("root"),
        );
        assert_eq!(path_a, path_b, "sibling packages on the same GPU must share one cozy-llama socket");
        assert_eq!(path_a, PathBuf::from("/tmp/cozy-llama-root/cozy-llama-gpu1.ipc"));
    }

    #[test]
    fn soft_unload_verified_freed_handles_docker_pid_namespace_nvml_none() {
        // Native NVML PID match: honors residual limit directly.
        assert!(soft_unload_verified_freed(Some(300 << 20), None, None));
        assert!(!soft_unload_verified_freed(Some(4 << 30), None, None));
        // Docker nested PID namespace (`after_nvml == None`): must NOT trust soft unload when
        // GPU-wide free VRAM barely moved (e.g. +66 MiB while varena held 16 GiB).
        assert!(!soft_unload_verified_freed(
            None,
            Some(10 << 30),
            Some((10 << 30) + (66 << 20))
        ));
        // Docker nested PID namespace: trusts soft unload when GPU-wide free VRAM jumped >= 512 MiB.
        assert!(soft_unload_verified_freed(
            None,
            Some(10 << 30),
            Some(25 << 30)
        ));
        // Missing telemetry on both channels: fails safe (false -> escalate to terminate).
        assert!(!soft_unload_verified_freed(None, None, None));
    }

    #[test]
    fn effective_llm_reclaim_bytes_does_not_misattribute_dit_vram_in_docker() {
        let gib = 1024u64 * 1024 * 1024;
        // Native NVML per-PID match: always uses exact process VRAM.
        assert_eq!(effective_llm_reclaim_bytes(Some(5 * gib), 9 * gib), 5 * gib);
        // Docker PID namespace (`nvml_pid_bytes == None`): uses the TE's own tracked VRAM
        // (NOT GPU-wide `total - free`), so 5.3–11 GiB TEs stay below the 12 GiB auto-reclaim
        // threshold even when a 10–14 GiB DiT is co-resident in `cozy-runtime`, while a 20 GiB
        // TE still triggers proactive reclaim and an unloaded daemon reports 0 B.
        assert_eq!(effective_llm_reclaim_bytes(None, 5 * gib), 5 * gib);
        assert_eq!(effective_llm_reclaim_bytes(None, 10 * gib), 10 * gib);
        assert_eq!(effective_llm_reclaim_bytes(None, 20 * gib), 20 * gib);
        assert_eq!(effective_llm_reclaim_bytes(None, 0), 0);
    }

    #[test]
    fn generate_query_serializes_optional_n_ctx() {
        let default_q = LlmGenerateQuery::fibo2_upsampler("red barn", None, 42);
        let default_payload = default_q.to_prepare_payload();
        assert!(default_payload.get("n_ctx").is_none());

        let wide_q = default_q.with_n_ctx(12288);
        let wide_payload = wide_q.to_prepare_payload();
        assert_eq!(wide_payload["n_ctx"], json!(12288));
    }

    #[cfg(unix)]
    #[test]
    fn shared_daemon_socket_path_falls_back_to_xdg_and_user_scoped_tmp_when_tmpdir_too_long_part2() {
        let long_tmp = PathBuf::from(
            "/var/lib/cozy/engine/gpu/jit/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/tmp",
        );
        let cfg = LlmClientConfig {
            devices: "cuda:0".into(),
            shared_daemon_dir: None,
            companion_root: None,
            spool_root: Some(long_tmp.clone()),
            ..LlmClientConfig::default()
        };

        // 2. Fall back to user-scoped `/tmp/cozy-llama-{user_tag}` when XDG_RUNTIME_DIR is unset
        //    and TMPDIR exceeds MAX_UNIX_SOCKET_PATH_BYTES (never userless `/tmp/{file}`).
        let tmp_path = shared_daemon_socket_path_with_env(
            &cfg,
            Some("0"),
            &long_tmp,
            None,
            Some("alice"),
        );
        assert!(
            tmp_path.as_os_str().len() <= MAX_UNIX_SOCKET_PATH_BYTES,
            "tmp fallback exceeds limit: {}",
            tmp_path.display()
        );
        assert_eq!(
            tmp_path,
            PathBuf::from("/tmp/cozy-llama-alice/cozy-llama-gpu0.ipc")
        );
        assert_ne!(tmp_path.parent(), Some(Path::new("/tmp")));
        assert!(tmp_path.to_string_lossy().contains("alice"));

        // 3. Oversized XDG_RUNTIME_DIR also falls back to user-scoped `/tmp/cozy-llama-{user_tag}`.
        let oversized_xdg_path = shared_daemon_socket_path_with_env(
            &cfg,
            Some("GPU-11111111-aaaa-bbbb-cccc-000000000000"),
            &long_tmp,
            Some(&long_tmp),
            Some("bob_long_username_truncated"),
        );
        assert!(
            oversized_xdg_path.as_os_str().len() <= MAX_UNIX_SOCKET_PATH_BYTES,
            "oversized XDG fallback exceeds limit: {}",
            oversized_xdg_path.display()
        );
        assert!(oversized_xdg_path.starts_with("/tmp/cozy-llama-bob_long_usernam/"));
        assert_ne!(oversized_xdg_path.parent(), Some(Path::new("/tmp")));

        // 4. Direct `shared_daemon_socket_path_with_visible` with oversized spool_root stays <= limit.
        let visible_path = shared_daemon_socket_path_with_visible(&cfg, Some("0"));
        assert!(
            visible_path.as_os_str().len() <= MAX_UNIX_SOCKET_PATH_BYTES,
            "visible path exceeds limit: {}",
            visible_path.display()
        );
        assert_ne!(visible_path.parent(), Some(Path::new("/tmp")));

        // 5. `ensure_private_socket_dir` creates 0o700 dir and refuses symlinks.
        use std::os::unix::fs::{PermissionsExt as _, symlink};
        let dir = tempfile::tempdir().unwrap();
        let private_dir = dir.path().join("cozy-llama-test");
        ensure_private_socket_dir(&private_dir).unwrap();
        let mode = fs::symlink_metadata(&private_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);

        let link_path = dir.path().join("symlink-dir");
        symlink(&private_dir, &link_path).unwrap();
        assert!(
            ensure_private_socket_dir(&link_path).is_err(),
            "symlink socket parent directory must be refused"
        );
    }

    #[test]
    fn terminate_shared_daemon_pid_guards_invalid_non_llama_and_dead_pids() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("cozy-llama-gpu0.ipc");
        fs::write(&sock, b"live-sibling-socket").unwrap();

        assert!(!terminate_shared_daemon_pid(0, None));
        assert!(!terminate_shared_daemon_pid(0, Some(&sock)));
        assert!(sock.exists(), "pid == 0 must not delete socket");

        // Current test process is not `cozy-llama`: must return false and preserve socket.
        assert!(!terminate_shared_daemon_pid(std::process::id(), Some(&sock)));
        assert!(sock.exists(), "non-cozy-llama PID must not delete socket");

        // Non-existent PID: must return false and NEVER delete an existing socket file.
        assert!(!terminate_shared_daemon_pid(99_999_999, Some(&sock)));
        assert!(
            sock.exists(),
            "dead/non-existent PID must never delete an existing socket file"
        );

        #[cfg(target_os = "linux")]
        {
            assert!(!parse_proc_stat_is_exited_or_zombie("1234 (cozy-llama) S 1 2 3"));
            assert!(parse_proc_stat_is_exited_or_zombie("1234 (cozy-llama) Z 1 2 3"));
            assert!(parse_proc_stat_is_exited_or_zombie(
                "1234 (cozy (with) parens) Z 1 2 3"
            ));
            assert!(!parse_proc_stat_is_exited_or_zombie(
                "1234 (cozy (with) parens) R 1 2 3"
            ));
            assert!(parse_proc_stat_is_exited_or_zombie(""));
        }
    }

    #[test]
    fn parse_windows_tasklist_pid_alive_handles_alive_dead_fail_closed_and_substrings() {
        // Exact alive CSV row (CRLF and UTF-8 BOM).
        assert!(parse_windows_tasklist_pid_alive(
            "\"cozy-llama.exe\",\"1234\",\"Console\",\"1\",\"12,345 K\"\r\n",
            1234
        ));
        assert!(parse_windows_tasklist_pid_alive(
            "\u{feff}\"cozy \"\"quoted\"\" llama.exe\",\"42\",\"Console\",\"1\",\"1,024 K\"\r\n",
            42
        ));

        // Explicit no-tasks output confirms the PID is dead.
        assert!(!parse_windows_tasklist_pid_alive(
            "INFO: No tasks are running which match the specified criteria.\r\n",
            1234
        ));

        // Substring PID non-match: 123 must NOT match 1234 (even when image/memory columns contain 123).
        assert!(!parse_windows_tasklist_pid_alive(
            "\"cozy-llama.exe\",\"1234\",\"Console\",\"1\",\"12,345 K\"\r\n",
            123
        ));
        assert!(!parse_windows_tasklist_pid_alive(
            "\"cozy-llama-123.exe\",\"12345\",\"Console\",\"1\",\"123 K\"\r\n",
            123
        ));

        // Fail-closed (return true / assume alive) on empty, error, header-only, or garbage output.
        assert!(parse_windows_tasklist_pid_alive("", 1234));
        assert!(parse_windows_tasklist_pid_alive("   \r\n\t\n", 1234));
        assert!(parse_windows_tasklist_pid_alive(
            "ERROR: Access is denied.\r\n",
            1234
        ));
        assert!(parse_windows_tasklist_pid_alive(
            "unexpected garbage output",
            1234
        ));
        assert!(parse_windows_tasklist_pid_alive(
            "\"Image Name\",\"PID\",\"Session Name\",\"Session#\",\"Mem Usage\"\r\n",
            1234
        ));
        // Localized non-English "no tasks" output fails closed (assume alive) rather than risking
        // stealing an active lock on an unrecognized string.
        assert!(parse_windows_tasklist_pid_alive(
            "INFORMATION: Es sind keine Aufgaben mit den angegebenen Kriterien vorhanden.\r\n",
            1234
        ));

        // PID 0 is never a valid user lock holder.
        assert!(!parse_windows_tasklist_pid_alive("", 0));
    }

    #[test]
    fn parse_windows_tasklist_pid_matches_cozy_llama_verifies_image_name_and_fails_closed() {
        // Matching cozy-llama / cozy-llm image names (case-insensitive, CRLF & UTF-8 BOM).
        assert!(parse_windows_tasklist_pid_matches_cozy_llama(
            "\"cozy-llama.exe\",\"1234\",\"Console\",\"1\",\"12,345 K\"\r\n",
            1234
        ));
        assert!(parse_windows_tasklist_pid_matches_cozy_llama(
            "\"COZY-LLAMA.EXE\",\"1234\",\"Console\",\"1\",\"12,345 K\"\r\n",
            1234
        ));
        assert!(parse_windows_tasklist_pid_matches_cozy_llama(
            "\u{feff}\"cozy-llm.exe\",\"42\",\"Console\",\"1\",\"4,096 K\"\r\n",
            42
        ));

        // Unrelated processes on a recycled PID must NEVER match.
        assert!(!parse_windows_tasklist_pid_matches_cozy_llama(
            "\"explorer.exe\",\"1234\",\"Console\",\"1\",\"45,000 K\"\r\n",
            1234
        ));
        assert!(!parse_windows_tasklist_pid_matches_cozy_llama(
            "\"chrome.exe\",\"1234\",\"Console\",\"1\",\"90,000 K\"\r\n",
            1234
        ));

        // Substring PID non-match: 123 must NOT match 1234 or 12345.
        assert!(!parse_windows_tasklist_pid_matches_cozy_llama(
            "\"cozy-llama.exe\",\"1234\",\"Console\",\"1\",\"12,345 K\"\r\n",
            123
        ));
        assert!(!parse_windows_tasklist_pid_matches_cozy_llama(
            "\"cozy-llama.exe\",\"12345\",\"Console\",\"1\",\"123 K\"\r\n",
            123
        ));

        // PID 0 never matches, even if present in output.
        assert!(!parse_windows_tasklist_pid_matches_cozy_llama(
            "\"cozy-llama.exe\",\"0\",\"Console\",\"1\",\"12,345 K\"\r\n",
            0
        ));

        // Empty, no-tasks, error, header-only, and garbage outputs all fail closed (false).
        assert!(!parse_windows_tasklist_pid_matches_cozy_llama("", 1234));
        assert!(!parse_windows_tasklist_pid_matches_cozy_llama(
            "   \r\n\t\n",
            1234
        ));
        assert!(!parse_windows_tasklist_pid_matches_cozy_llama(
            "INFO: No tasks are running which match the specified criteria.\r\n",
            1234
        ));
        assert!(!parse_windows_tasklist_pid_matches_cozy_llama(
            "ERROR: Access is denied.\r\n",
            1234
        ));
        assert!(!parse_windows_tasklist_pid_matches_cozy_llama(
            "unexpected garbage output",
            1234
        ));
        assert!(!parse_windows_tasklist_pid_matches_cozy_llama(
            "\"Image Name\",\"PID\",\"Session Name\",\"Session#\",\"Mem Usage\"\r\n",
            1234
        ));
    }

    #[test]
    fn llm_construction_key_for_checkpoint_shares_identical_weights_across_different_tokenizer_assets() {
        use std::collections::BTreeMap;
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let w_shared = store.put_bytes(&[42u8; 64]).unwrap();
        let w_other = store.put_bytes(&[99u8; 64]).unwrap();
        let tok_heretic = store.put_bytes(b"{\"chat_template\":\"heretic\"}").unwrap();
        let tok_fibo = store.put_bytes(b"{\"chat_template\":\"fibo\"}").unwrap();
        let tok_klein = store.put_bytes(b"{\"chat_template\":\"klein\"}").unwrap();

        let make_te_ck = |chunk: tensorfs::format::ObjectRef, tok: tensorfs::format::ObjectRef| {
            let mut assets = BTreeMap::new();
            assets.insert("tokenizer_config.json".into(), tok);
            let comp = Component {
                name: "text_encoder".into(),
                class: ClassRef::new("transformers", "4.50", "Qwen3VLModel"),
                config: Config::default(),
                tensors: vec![Tensor {
                    key: "model.layers.0.self_attn.q_proj.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 8],
                    body: Body::Data(Location { chunk: 0, offset: 0, length: 64 }),
                }],
                assets,
                ..Default::default()
            };
            let hdr = Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap();
            let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            store.checkpoint_by_digest(&href.sha256).unwrap()
        };

        let ck_heretic = make_te_ck(w_shared.clone(), tok_heretic);
        let ck_fibo = make_te_ck(w_shared.clone(), tok_fibo);
        let ck_klein = make_te_ck(w_shared, tok_klein.clone());
        let ck_distinct = make_te_ck(w_other, tok_klein);

        // Header digests are all distinct because tokenizer_config.json differs.
        assert_ne!(ck_heretic.id().sha256, ck_fibo.id().sha256);
        assert_ne!(ck_fibo.id().sha256, ck_klein.id().sha256);

        let (key_h, fp_h) = llm_construction_key_for_checkpoint(
            &ck_heretic,
            Path::new(&ck_heretic.id().sha256),
            Some("text_encoder"),
        );
        let (key_f, fp_f) = llm_construction_key_for_checkpoint(
            &ck_fibo,
            Path::new(&ck_fibo.id().sha256),
            Some("text_encoder"),
        );
        let (key_k, fp_k) = llm_construction_key_for_checkpoint(
            &ck_klein,
            Path::new(&ck_klein.id().sha256),
            Some("text_encoder"),
        );
        let (key_d, fp_d) = llm_construction_key_for_checkpoint(
            &ck_distinct,
            Path::new(&ck_distinct.id().sha256),
            Some("text_encoder"),
        );

        assert!(key_h.starts_with("llm-w-"));
        assert_eq!(fp_h, fp_f);
        assert_eq!(fp_f, fp_k);
        assert_eq!(key_h, key_f);
        assert_eq!(key_f, key_k);
        assert_ne!(fp_h, fp_d);
        assert_ne!(key_h, key_d);

        // Empty-tensor component first, weighted component second -> `component = None` skips
        // the empty-tensor component and still fingerprints the weighted component!
        let proc_empty = Component {
            name: "processor".into(),
            class: ClassRef::new("transformers", "4.50", "Qwen3VLProcessor"),
            ..Default::default()
        };
        let weighted = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("transformers", "4.50", "Qwen3VLModel"),
            tensors: vec![Tensor {
                key: "model.layers.0.self_attn.q_proj.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![4, 8],
                body: Body::Data(Location { chunk: 0, offset: 0, length: 64 }),
            }],
            ..Default::default()
        };
        let hdr_mixed = Header::new(
            vec![store.put_bytes(&[42u8; 64]).unwrap()],
            None,
            vec![proc_empty.clone(), weighted],
            Metadata::new(),
        )
        .unwrap();
        let ck_mixed = store
            .checkpoint_by_digest(&store.put_bytes(&hdr_mixed.to_cbor().unwrap()).unwrap().sha256)
            .unwrap();
        let (key_none_comp, fp_none_comp) = llm_construction_key_for_checkpoint(
            &ck_mixed,
            Path::new(&ck_mixed.id().sha256),
            None,
        );
        assert_eq!(fp_none_comp, fp_h);
        assert!(key_none_comp.starts_with("llm-w-"));

        // Explicitly targeting an empty-tensor component falls back cleanly to snapshot key!
        let (key_empty_comp, fp_empty_comp) = llm_construction_key_for_checkpoint(
            &ck_mixed,
            Path::new(&ck_mixed.id().sha256),
            Some("processor"),
        );
        assert!(fp_empty_comp.is_none());
        assert_eq!(
            key_empty_comp,
            llm_construction_key(Path::new(&ck_mixed.id().sha256), Some("processor"))
        );
    }

    #[test]
    fn extract_reusing_skips_pre_release_when_weights_fingerprint_matches_across_snapshots() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("weight-reuse.ipc");
        let listener = platform::ipc::LocalListener::bind(&sock).unwrap();

        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let events_srv = std::sync::Arc::clone(&events);
        let srv = std::thread::spawn(move || {
            let own = platform::process::Birth::own()
                .and_then(|b| platform::process::Exact::open(&b))
                .unwrap()
                .unwrap();
            let mut stream = listener.accept_unless(&own).unwrap().unwrap();
            let mut prepared_req: Option<String> = None;
            while let Some(raw) = read_frame(&mut stream).unwrap() {
                match Command::decode(&raw).unwrap() {
                    Command::Hello => {
                        write_frame(
                            &mut stream,
                            &json!({"reply": "hello", "ok": true, "pid": std::process::id()}),
                        )
                        .unwrap();
                    }
                    Command::Start(_) => {
                        write_frame(&mut stream, &json!({"reply": "start", "ok": true})).unwrap();
                    }
                    Command::Load(load) => {
                        let snap = load.models.first().map(|m| m.snapshot.as_str()).unwrap_or("");
                        events_srv
                            .lock()
                            .unwrap()
                            .push(format!("load:{}:{snap}", load.construction));
                        write_frame(&mut stream, &json!({"reply": "load", "ok": true, "reused": true}))
                            .unwrap();
                    }
                    Command::Release(rel) => {
                        for c in &rel.constructions {
                            events_srv.lock().unwrap().push(format!("release:{c}"));
                        }
                    }
                    Command::Map(map) => {
                        events_srv.lock().unwrap().push(format!(
                            "map:{}:{:?}",
                            map.construction, map.level
                        ));
                        write_frame(&mut stream, &json!({"reply": "map", "ok": true})).unwrap();
                    }
                    Command::PrepareRequest(prep) => {
                        prepared_req = Some(prep.request_id.clone());
                        write_frame(
                            &mut stream,
                            &json!({"reply": "prepare_request", "ok": true, "request_id": prep.request_id}),
                        )
                        .unwrap();
                    }
                    Command::Invoke(inv) => {
                        let _ = prepared_req.take();
                        let hs = synthetic_hidden_states("ok", 2, 4, &["l_out-49"]);
                        let st = encode_hidden_states_safetensors(&hs).unwrap();
                        fs::write(inv.spool.join("tensor-hidden_states.safetensors"), &st).unwrap();
                        fs::write(
                            inv.spool.join(RESULT_DOCUMENT),
                            serde_json::to_vec(&json!({
                                "artifact": {"filename": "tensor-hidden_states.safetensors"}
                            }))
                            .unwrap(),
                        )
                        .unwrap();
                        write_frame(
                            &mut stream,
                            &json!({
                                "reply": "invoke",
                                "ok": true,
                                "request_id": inv.request_id,
                                "outcome": {"terminal": "succeeded", "code": "", "message": ""}
                            }),
                        )
                        .unwrap();
                    }
                    _ => {}
                }
            }
        });

        let query = LlmHiddenStateQuery::minimax_h3_qwen3_vl("hello", Qwen3VlMode::T2va, vec![], Some(4));
        let shared_fp = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let shared_construction = llm_construction_key_for_weights(shared_fp, Some("text_encoder"));

        let mut cache: Option<CozyLlamaClient> = None;
        let cfg_heretic = LlmClientConfig {
            endpoint: Some(sock.clone()),
            construction: shared_construction.clone(),
            model_snapshot: Some(PathBuf::from("sha256:aaaa")),
            model_component: Some("text_encoder".into()),
            weights_fingerprint: Some(shared_fp.into()),
            ..LlmClientConfig::default()
        };
        let _ = CozyLlamaClient::extract_reusing(&mut cache, &cfg_heretic, &query).unwrap();

        // Switch to a different snapshot (`sha256:bbbb`) that has the SAME weights_fingerprint:
        // MUST NOT emit `Command::Release` before `Command::Load`!
        let cfg_fibo = LlmClientConfig {
            endpoint: Some(sock.clone()),
            construction: shared_construction.clone(),
            model_snapshot: Some(PathBuf::from("sha256:bbbb")),
            model_component: Some("text_encoder".into()),
            weights_fingerprint: Some(shared_fp.into()),
            ..LlmClientConfig::default()
        };
        let _ = CozyLlamaClient::extract_reusing(&mut cache, &cfg_fibo, &query).unwrap();

        // Now switch to genuinely different weights: MUST release first!
        let other_fp = "ffffffffffffffff0000000000000000ffffffffffffffff0000000000000000";
        let other_construction = llm_construction_key_for_weights(other_fp, Some("text_encoder"));
        let cfg_mistral = LlmClientConfig {
            endpoint: Some(sock),
            construction: other_construction.clone(),
            model_snapshot: Some(PathBuf::from("sha256:cccc")),
            model_component: Some("text_encoder".into()),
            weights_fingerprint: Some(other_fp.into()),
            ..LlmClientConfig::default()
        };
        let _ = CozyLlamaClient::extract_reusing(&mut cache, &cfg_mistral, &query).unwrap();

        drop(cache);
        srv.join().unwrap();

        let trace = events.lock().unwrap().clone();
        assert_eq!(
            trace,
            vec![
                format!("load:{shared_construction}:sha256:aaaa"),
                format!("load:{shared_construction}:sha256:bbbb"),
                format!("map:{shared_construction}:Ram"),
                format!("load:{other_construction}:sha256:cccc"),
            ]
        );
    }

    #[test]
    fn cozy_llama_client_relays_model_need_requests_during_load_without_deadlock() {
        use std::sync::atomic::AtomicUsize;

        struct RecordingRelay {
            seen: Mutex<Vec<(String, Option<String>, String)>>,
            calls: AtomicUsize,
        }
        impl tensorfs::store::ObjectFetcher for RecordingRelay {
            fn ensure_component(
                &self,
                checkpoint_id: &str,
                component: Option<&str>,
                object: &str,
            ) -> tensorfs::store::Result<()> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                self.seen.lock().unwrap().push((
                    checkpoint_id.to_owned(),
                    component.map(str::to_owned),
                    object.to_owned(),
                ));
                Ok(())
            }
        }

        let relay = Arc::new(RecordingRelay {
            seen: Mutex::new(Vec::new()),
            calls: AtomicUsize::new(0),
        });

        let (client_stream, mut server_stream) = platform::ipc::pair().unwrap();
        let srv = std::thread::spawn(move || {
            while let Some(raw) = read_frame(&mut server_stream).unwrap() {
                match Command::decode(&raw).unwrap() {
                    Command::Hello => {
                        write_frame(
                            &mut server_stream,
                            &json!({ "reply": "hello", "ok": true, "pid": 42 }),
                        )
                        .unwrap();
                    }
                    Command::Start(_) => {
                        write_frame(&mut server_stream, &json!({ "reply": "start", "ok": true }))
                            .unwrap();
                    }
                    Command::Load(_) => {
                        // Simulate `cozy-llama` hitting `Error::Absent` on `tokenizer/tokenizer.json`
                        // during `Load` and sending `Request::ModelNeed` back to `CozyLlamaClient`!
                        write_frame(
                            &mut server_stream,
                            &json!({
                                "event": "request",
                                "seq": 1,
                                "kind": "model_need",
                                "manifest": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                                "components": ["tokenizer"],
                                "object": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                            }),
                        )
                        .unwrap();
                        let ans_raw = read_frame(&mut server_stream).unwrap().unwrap();
                        let ans: Answer = serde_json::from_slice(&ans_raw).unwrap();
                        assert!(ans.ok, "expected Answer::ok from CozyLlamaClient relay");
                        assert_eq!(ans.seq, 1);

                        write_frame(
                            &mut server_stream,
                            &json!({ "reply": "load", "ok": true, "reused": false }),
                        )
                        .unwrap();
                    }
                    _ => {}
                }
            }
        });

        let mut client = CozyLlamaClient::from_stream_with_devices(
            client_stream,
            "",
            "c-relay",
            DEFAULT_LLM_MAX_OUTPUT_BYTES,
            None,
        )
        .with_model_need_fetcher(Some(
            Arc::clone(&relay) as Arc<dyn tensorfs::store::ObjectFetcher>
        ));
        client
            .handshake_inner(
                Some(Path::new(
                    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                )),
                Some(Path::new("/tmp/store")),
                Some("text_encoder"),
                None,
            )
            .unwrap();
        drop(client);
        srv.join().unwrap();

        assert_eq!(relay.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            relay.seen.lock().unwrap().as_slice(),
            &[(
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_owned(),
                Some("tokenizer".to_owned()),
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_owned(),
            )]
        );
    }

    #[test]
    fn llm_memory_snapshot_rpc_round_trip_and_backward_compat_deserialization() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;

        // 1. Backward-compatible deserialization: absent / empty / partial legacy payloads.
        assert!(LlmMemorySnapshot::from_frame_memory(None).is_none());
        assert!(LlmMemorySnapshot::from_frame_memory(Some(&serde_json::Map::new())).is_none());

        // Legacy payload with ONLY `allocator.live_bytes` (no `vram_live_bytes`, `loaded_constructions`,
        // or `host_rss_bytes`): must deserialize cleanly via `#[serde(default)]`!
        let legacy_map = json!({
            "allocator": {
                "live_bytes": 6 * gib,
                "active_allocations": 7
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let legacy_snap = LlmMemorySnapshot::from_frame_memory(Some(&legacy_map))
            .expect("legacy payload decodes");
        assert_eq!(legacy_snap.authoritative_vram_bytes(), Some(6 * gib));
        assert_eq!(legacy_snap.active_allocations(), 7);
        assert_eq!(legacy_snap.authoritative_host_ram_bytes(), 0);

        // 2. Docker PID-namespace verification (`after_nvml = None`, free delta < 512 MiB):
        // Authoritative RPC snapshot with `vram_live_bytes == 0, loaded_constructions == 0` MUST
        // verify clean unload without triggering a false-negative SIGKILL!
        let unloaded_snap = LlmMemorySnapshot {
            allocator: Some(LlmAllocatorSnapshot {
                live_bytes: 0,
                active_allocations: 0,
                ..Default::default()
            }),
            vram_live_bytes: Some(0),
            resident_weight_bytes: 0,
            loaded_constructions: 0,
            host_rss_bytes: Some(256 * mib),
            device: Some(0),
            ..Default::default()
        };
        assert!(
            soft_unload_verified_freed_with_rpc(
                Some(&unloaded_snap),
                None,
                Some(20 * gib),
                Some(20 * gib + 100 * mib), // < 512 MiB delta would false-negative under NVML heuristic!
            ),
            "authoritative RPC snapshot must prevent Docker PID-namespace false-negative SIGKILL"
        );
        // Conversely, if RPC reports > 1.5 GiB leaked residual VRAM, verification MUST return false.
        let leaked_snap = LlmMemorySnapshot {
            allocator: Some(LlmAllocatorSnapshot {
                live_bytes: 4 * gib,
                active_allocations: 3,
                ..Default::default()
            }),
            vram_live_bytes: Some(4 * gib),
            loaded_constructions: 0,
            ..Default::default()
        };
        assert!(!soft_unload_verified_freed_with_rpc(
            Some(&leaked_snap),
            None,
            Some(10 * gib),
            Some(20 * gib),
        ));

        // 3. Full IPC round-trip over an in-memory bidirectional stream:
        //    Hello -> Start -> Load (8 GiB live) -> query_memory_snapshot() -> Map(Level::Ram) (0 B live).
        let (client_stream, mut server_stream) = platform::ipc::pair().unwrap();
        let srv = std::thread::spawn(move || {
            let mut live_vram = 0u64;
            let mut loaded_count = 0u64;
            while let Ok(Some(raw)) = read_frame(&mut server_stream) {
                let cmd = Command::decode(&raw).unwrap();
                let mem = |vram: u64, loaded: u64| {
                    json!({
                        "allocator": {
                            "budget_bytes": 80 * gib,
                            "live_bytes": vram,
                            "peak_bytes": 8 * gib,
                            "active_allocations": if vram > 0 { 16 } else { 0 },
                        },
                        "vram_live_bytes": vram,
                        "resident_weight_bytes": vram,
                        "loaded_constructions": loaded,
                        "host_rss_bytes": 512 * mib,
                        "device": 0,
                    })
                };
                match cmd {
                    Command::Hello => {
                        write_frame(
                            &mut server_stream,
                            &json!({
                                "reply": "hello",
                                "ok": true,
                                "pid": 4242,
                                "memory": mem(live_vram, loaded_count),
                            }),
                        )
                        .unwrap();
                    }
                    Command::Start(_) => {
                        write_frame(
                            &mut server_stream,
                            &json!({
                                "reply": "start",
                                "ok": true,
                                "memory": mem(live_vram, loaded_count),
                            }),
                        )
                        .unwrap();
                    }
                    Command::Load(_) => {
                        live_vram = 8 * gib;
                        loaded_count = 1;
                        write_frame(
                            &mut server_stream,
                            &json!({
                                "reply": "load",
                                "ok": true,
                                "reused": false,
                                "facts": { "filled_bytes": 8 * gib, "allocator_bytes": 8 * gib },
                                "memory": mem(live_vram, loaded_count),
                            }),
                        )
                        .unwrap();
                    }
                    Command::Map(map) if map.level == Level::Ram => {
                        live_vram = 0;
                        loaded_count = 0;
                        write_frame(
                            &mut server_stream,
                            &json!({
                                "reply": "map",
                                "ok": true,
                                "unloaded": 1,
                                "memory": mem(live_vram, loaded_count),
                            }),
                        )
                        .unwrap();
                    }
                    _ => {}
                }
            }
        });

        let mut client = CozyLlamaClient::from_stream_with_devices(
            client_stream,
            "cuda:0",
            "c-rpc-mem",
            DEFAULT_LLM_MAX_OUTPUT_BYTES,
            None,
        );
        client
            .handshake_inner(
                Some(Path::new("sha256:deadbeef")),
                Some(Path::new("/tmp/store")),
                Some("text_encoder"),
                None,
            )
            .unwrap();
        assert_eq!(client.loaded_vram_bytes(), 8 * gib);
        let after_load = client
            .query_memory_snapshot()
            .unwrap()
            .expect("query_memory_snapshot returns authoritative snapshot");
        assert_eq!(after_load.authoritative_vram_bytes(), Some(8 * gib));
        assert_eq!(after_load.authoritative_host_ram_bytes(), 512 * mib);
        assert_eq!(after_load.loaded_constructions, 1);

        let after_unload = client
            .unload_to_ram_with_snapshot()
            .unwrap()
            .expect("Map(Level::Ram) piggybacks post-unload snapshot");
        assert_eq!(after_unload.authoritative_vram_bytes(), Some(0));
        assert_eq!(after_unload.loaded_constructions, 0);
        assert_eq!(
            after_unload.verified_unloaded(SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES),
            Some(true)
        );
        assert_eq!(
            effective_llm_reclaim_bytes_with_rpc(Some(&after_load), None, 0),
            8 * gib
        );
        assert_eq!(
            effective_llm_reclaim_bytes_with_rpc(Some(&after_unload), None, 8 * gib),
            0
        );
        // Finding #4a: Bare-metal NVML observing a >1.5 GiB leak MUST NOT be masked by RPC `0 B`!
        assert!(
            !soft_unload_verified_freed_with_rpc(
                Some(&after_unload),
                Some(4 * gib),
                Some(20 * gib),
                Some(20 * gib),
            ),
            "bare-metal NVML leak (> 1.5 GiB) must fail soft-unload verification even if RPC reports 0"
        );
        // Finding #4b: `effective_llm_reclaim_bytes_with_rpc` must include bare-metal NVML when larger.
        assert_eq!(
            effective_llm_reclaim_bytes_with_rpc(Some(&after_unload), Some(4 * gib), 0),
            4 * gib
        );
        // Finding #4c: Metal / non-varena GPU builds report `resident_weight_bytes` when loaded.
        let metal_snap = LlmMemorySnapshot {
            allocator: Some(LlmAllocatorSnapshot {
                live_bytes: 0,
                ..Default::default()
            }),
            vram_live_bytes: Some(0),
            resident_weight_bytes: 6 * gib,
            loaded_constructions: 1,
            device: Some(0),
            ..Default::default()
        };
        assert_eq!(metal_snap.authoritative_vram_bytes(), Some(6 * gib));
        // CPU-only (`device: Some(-1)`) does not count `resident_weight_bytes` as GPU VRAM.
        let cpu_snap = LlmMemorySnapshot {
            device: Some(-1),
            ..metal_snap.clone()
        };
        assert_eq!(cpu_snap.authoritative_vram_bytes(), Some(0));

        // Finding #8: Detached shared daemon reclaim returns freed bytes after SIGTERM/SIGKILL
        // instead of falsely returning `0` from the stale pre-kill RPC snapshot!
        assert_eq!(
            compute_detached_reclaim_freed_bytes(
                true,
                8 * gib,
                Some(&after_load), // stale pre-kill snapshot still shows 8 GiB live!
                None,
                None,
                None,
                None,
            ),
            8 * gib
        );
        assert_eq!(
            compute_detached_reclaim_freed_bytes(
                false,
                8 * gib,
                Some(&after_unload),
                None,
                None,
                None,
                None,
            ),
            8 * gib
        );
        assert_eq!(client.loaded_vram_bytes(), 0);

        drop(client);
        srv.join().unwrap();
    }

    #[test]
    fn post_te_headroom_reclaims_moss_24gb_even_when_warm_and_keeps_small_4b_te_resident() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        let total_24g = 24 * gib;
        let total_80g = 80 * gib;

        // 1. MOSS-Image on 24 GiB GPU: DiT 19.8 GiB + 10% safety (~21.78 GiB) + Qwen3.5-9B TE (9.5 GiB)
        //    exceeds usable 23 GiB -> MUST reclaim TE even when DiT was already warm on GPU!
        let moss_full_headroom = (19_800 + 1_980) * mib;
        let te_9b = 9_500 * mib;
        assert!(
            should_reclaim_te_after_encode(
                moss_full_headroom,
                te_9b,
                total_24g,
                Some(2_500 * mib),
                19_800 * mib,
            ),
            "MOSS-Image (19.8 GiB) + Qwen3.5-9B TE (9.5 GiB) on 24 GiB MUST reclaim TE even if warm"
        );
        // Even if TE only offloaded 4 GiB to GPU (partial offload), 21.78 + 4 > 23 GiB -> MUST reclaim!
        assert!(
            should_reclaim_te_after_encode(
                moss_full_headroom,
                4 * gib,
                total_24g,
                Some(5 * gib),
                14 * gib,
            ),
            "MOSS-Image (21.78 GiB headroom) + partial 4 GiB TE on 24 GiB MUST still reclaim TE"
        );

        // 2. Compact 8 GiB DiT (+ 1 GiB safety = 9 GiB) + 4 GiB 4B TE on 24 GiB GPU:
        //    9 GiB + 4 GiB = 13 GiB <= 23 GiB -> MUST stay resident both cold and warm!
        let small_full_headroom = 9 * gib;
        let te_4b = 4 * gib;
        assert!(
            !should_reclaim_te_after_encode(
                small_full_headroom,
                te_4b,
                total_24g,
                Some(18 * gib),
                0,
            ),
            "8 GiB DiT (cold) + 4 GiB TE on 24 GiB must keep TE resident"
        );
        assert!(
            !should_reclaim_te_after_encode(
                small_full_headroom,
                te_4b,
                total_24g,
                Some(10 * gib),
                8 * gib,
            ),
            "8 GiB DiT (warm) + 4 GiB TE on 24 GiB must keep TE resident"
        );
        // If another sibling ate VRAM so live_free (4 GiB) + incoming_live_vmm (0) < 9 GiB -> reclaim!
        assert!(
            should_reclaim_te_after_encode(
                small_full_headroom,
                te_4b,
                total_24g,
                Some(4 * gib),
                0,
            ),
            "insufficient live_free + incoming_live_vmm must trigger TE reclaim"
        );

        // 3. MOSS-Image (21.78 GiB) + Qwen3.5-9B TE (9.5 GiB) on 80 GiB H100 -> stays resident!
        assert!(
            !should_reclaim_te_after_encode(
                moss_full_headroom,
                te_9b,
                total_80g,
                Some(48 * gib),
                19_800 * mib,
            ),
            "MOSS-Image + Qwen3.5-9B TE on 80 GiB H100 must keep TE resident"
        );
    }

    #[test]
    fn required_llm_vram_bytes_scales_continuously_and_caps_at_usable_gpu_capacity() {
        let gib = 1024u64 * 1024 * 1024;
        let total_24g = 24 * gib;
        let total_80g = 80 * gib;
        let total_141g = 141 * gib;

        // 4.5 GiB FP8 4B TE fits alongside an 8 GiB DiT on 24 GiB (15 GiB free >= ~7.0 GiB).
        let te_4b = required_llm_vram_bytes(4_500 * 1024 * 1024, total_24g);
        assert!(te_4b > 6 * gib && te_4b < 8 * gib, "got {} MiB", te_4b >> 20);

        // 9.5 GiB Qwen3.5-9B TE on 24 GiB needs ~13.1 GiB -> exceeds 3 GiB free next to 20 GiB MOSS DiT.
        let te_9b_24g = required_llm_vram_bytes(9_500 * 1024 * 1024, total_24g);
        assert!(te_9b_24g > 12 * gib && te_9b_24g < 15 * gib);

        // 29 GiB minimax-h3-image-pe on 80 GiB H100 needs ~37 GiB -> triggers relief when warm DiT leaves 19 GiB free.
        let pe_27b_80g = required_llm_vram_bytes(29 * gib, total_80g);
        assert!(pe_27b_80g > 35 * gib && pe_27b_80g < 40 * gib);

        // 33 GiB Qwen3-VL-32B on 80 GiB H100 needs ~41.8 GiB, and on 141 GiB H200 fits cleanly in 79 GiB free!
        let te_32b_80g = required_llm_vram_bytes(33 * gib, total_80g);
        assert!(te_32b_80g > 40 * gib && te_32b_80g < 44 * gib);
        assert_eq!(required_llm_vram_bytes(33 * gib, total_141g), te_32b_80g);

        // 33 GiB TE on 24 GiB GPU caps at usable capacity (23 GiB) so relief still fires fully.
        assert_eq!(required_llm_vram_bytes(33 * gib, total_24g), 23 * gib);
        assert_eq!(required_llm_vram_bytes(0, total_80g), 0);
    }

    #[test]
    fn estimate_llm_component_stored_bytes_counts_only_target_component_in_bundled_checkpoint() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, ObjectRef, Tensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let gib = 1024u64 * 1024 * 1024;
        let hdr = Header::new(
            vec![ObjectRef {
                sha256: "ab".repeat(32),
                length: 60 * gib,
            }],
            None,
            vec![
                Component {
                    name: "transformer".into(),
                    class: ClassRef::new("", "", ""),
                    config: Config::default(),
                    tensors: vec![Tensor {
                        key: "blocks.0.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![24 * gib],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: 48 * gib,
                        }),
                    }],
                    assets: BTreeMap::new(),
                    ..Default::default()
                },
                Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("", "", ""),
                    config: Config::default(),
                    tensors: vec![Tensor {
                        key: "model.layers.0.weight".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: vec![12 * gib],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 48 * gib,
                            length: 12 * gib,
                        }),
                    }],
                    assets: BTreeMap::new(),
                    ..Default::default()
                },
            ],
            Metadata::new(),
        )
        .unwrap();
        let rf = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint_by_digest(&rf.sha256).unwrap();

        assert_eq!(
            estimate_llm_component_stored_bytes(&ck, Some("text_encoder")),
            12 * gib,
            "bundled checkpoint must count ONLY text_encoder tensor bytes (12 GiB), not the 48 GiB DiT"
        );

        // Also verify config fallback resolves from `(model_snapshot, model_store, model_component)`.
        let cfg = LlmClientConfig {
            model_snapshot: Some(PathBuf::from(format!("sha256:{}", rf.sha256))),
            model_store: Some(dir.path().to_path_buf()),
            model_component: Some("text_encoder".into()),
            ..Default::default()
        };
        assert_eq!(estimate_config_llm_weight_bytes(&cfg), Some(12 * gib));
    }

    #[test]
    fn pre_llm_vram_relief_ladder_fixes_h100_h3_image_pe_and_preserves_coexistence_on_headroom() {
        let gib = 1024u64 * 1024 * 1024;

        // 1. Live H100 80 GB minimax-h3-image Run 2 regression:
        //    cozy-runtime holds 60.3 GiB (47 GiB DiT+VAE VMM + 13.3 GiB ephemera/slabs), leaving
        //    19.3 GiB free. 27B PE needs ~37 GiB.
        //    Tier 1 trims 10 GiB ephemera -> 29.3 GiB (still < 37 GiB).
        //    Tier 2 has 0 siblings.
        //    Tier 3 demotes 47 GiB incoming DiT+VAE VMM pages -> 76.3 GiB >= 37 GiB! Stops before Tier 4!
        let live_free = AtomicU64::new(19 * gib);
        let stats = relieve_vram_for_llm_load_with(
            37 * gib,
            0,
            || Some(live_free.load(Ordering::Acquire)),
            || {
                live_free.fetch_add(10 * gib, Ordering::AcqRel);
                10 * gib
            },
            |_| 0,
            || {
                live_free.fetch_add(47 * gib, Ordering::AcqRel);
                47 * gib
            },
            || {
                panic!("Tier 4 device-wide reclaim_idle must NOT run when Tier 3 satisfied needed_llm_bytes");
            },
        );
        assert_eq!(stats.tiers_executed, 3);
        assert_eq!(stats.ephemera_freed_bytes, 10 * gib);
        assert_eq!(stats.incoming_vmm_freed_bytes, 47 * gib);
        assert_eq!(stats.free_after_bytes, 76 * gib);

        // 2. Fast-path coexistence (H200 141 GB with 79 GiB free, or 80 GB H100 MOSS + 9B TE):
        //    ZERO tiers executed, ZERO ephemera trimmed, ZERO weights demoted!
        let stats_noop = relieve_vram_for_llm_load_with(
            37 * gib,
            0,
            || Some(79 * gib),
            || panic!("Tier 1 must not run when free >= needed"),
            |_| panic!("Tier 2 must not run when free >= needed"),
            || panic!("Tier 3 must not run when free >= needed"),
            || panic!("Tier 4 must not run when free >= needed"),
        );
        assert_eq!(stats_noop.tiers_executed, 0);

        // 3. Tier 1 alone sufficient (trimming ephemera frees enough VRAM -> 0 weights demoted!).
        let free_t1 = AtomicU64::new(26 * gib);
        let stats_t1 = relieve_vram_for_llm_load_with(
            34 * gib,
            0,
            || Some(free_t1.load(Ordering::Acquire)),
            || {
                free_t1.fetch_add(10 * gib, Ordering::AcqRel);
                10 * gib
            },
            |_| panic!("Tier 2 must not run when Tier 1 satisfied headroom"),
            || panic!("Tier 3 must not run when Tier 1 satisfied headroom"),
            || panic!("Tier 4 must not run when Tier 1 satisfied headroom"),
        );
        assert_eq!(stats_t1.tiers_executed, 1);
        assert_eq!(stats_t1.free_after_bytes, 36 * gib);

        // 4. Tier 2 demotes idle siblings BEFORE touching incoming weights.
        let free_t2 = AtomicU64::new(20 * gib);
        let stats_t2 = relieve_vram_for_llm_load_with(
            34 * gib,
            0,
            || Some(free_t2.load(Ordering::Acquire)),
            || 0,
            |should_stop| {
                assert!(!should_stop());
                free_t2.fetch_add(16 * gib, Ordering::AcqRel);
                assert!(should_stop());
                1
            },
            || panic!("Tier 3 must not demote incoming weights when idle sibling freed enough VRAM"),
            || panic!("Tier 4 must not run"),
        );
        assert_eq!(stats_t2.tiers_executed, 2);
        assert_eq!(stats_t2.siblings_demoted, 1);
        assert_eq!(stats_t2.free_after_bytes, 36 * gib);

        // 5. Tier 4 fallback runs only when Tier 1..3 still leave live_free < needed_llm_bytes.
        let free_t4 = AtomicU64::new(3 * gib);
        let stats_t4 = relieve_vram_for_llm_load_with(
            14 * gib,
            0,
            || Some(free_t4.load(Ordering::Acquire)),
            || 0,
            |_| 0,
            || {
                free_t4.fetch_add(8 * gib, Ordering::AcqRel);
                8 * gib
            },
            || {
                free_t4.fetch_add(6 * gib, Ordering::AcqRel);
                6 * gib
            },
        );
        assert_eq!(stats_t4.tiers_executed, 4);
        assert_eq!(stats_t4.device_idle_freed_bytes, 6 * gib);
        assert_eq!(stats_t4.free_after_bytes, 17 * gib);

        // 6. Credits `will_release_llm_bytes` when switching models inside cozy-llama.
        let stats_switch = relieve_vram_for_llm_load_with(
            35 * gib,
            29 * gib,
            || Some(10 * gib),
            || panic!("10 GiB free + 29 GiB old LLM being released = 39 GiB >= 35 GiB; must be no-op"),
            |_| panic!("must be no-op"),
            || panic!("must be no-op"),
            || panic!("must be no-op"),
        );
        assert_eq!(stats_switch.tiers_executed, 0);
    }

    #[test]
    fn tier3_incoming_vmm_eviction_skips_unpinned_low_ram_pod_but_preserves_h100_fix() {
        let mib = 1024u64 * 1024;
        let gib = 1024 * mib;

        // 1. Low-RAM 30 GiB RTX 5090 pod (`teito`):
        //    `free_before = 16.4 GiB`, `incoming_vmm = 14.1 GiB`, `needed_llm = 29 GiB` (or 56 GiB),
        //    host CANNOT pin 14.1 GiB (`pinned_backing_available == false`).
        //    Must skip Tier 3 & Tier 4 so the incoming DiT stays resident (avoiding +14.25 s disk refill).
        let free_5090 = 16 * gib + 410 * mib;
        let incoming_5090 = 14 * gib + 102 * mib;
        let needed_5090 = 29 * gib;
        assert!(!should_demote_incoming_vmm_for_llm(
            free_5090,
            needed_5090,
            incoming_5090,
            false
        ));
        assert!(!should_demote_incoming_vmm_for_llm(
            free_5090,
            56 * gib,
            incoming_5090,
            false
        ));
        let stats_low_ram = relieve_vram_for_llm_load_gated(
            needed_5090,
            0,
            || Some(free_5090),
            || 0,
            |_| 0,
            |eff| should_demote_incoming_vmm_for_llm(eff, needed_5090, incoming_5090, false),
            || panic!("Tier 3 must NOT evict unpinned incoming DiT on low-RAM 30 GiB 5090 pod"),
            || panic!("Tier 4 reclaim_idle must NOT sweep incoming DiT when Tier 3 is gated off"),
        );
        assert_eq!(stats_low_ram.tiers_executed, 2);
        assert_eq!(stats_low_ram.incoming_vmm_freed_bytes, 0);
        assert_eq!(stats_low_ram.device_idle_freed_bytes, 0);

        // 2. High-RAM 128+ GiB H100 80 GB pod (`sheik`):
        //    `free_before = 18.9 GiB`, `needed_llm = 56 GiB`, `incoming_vmm = 47 GiB`,
        //    host CAN pin incoming VMM (`pinned_backing_available == true`).
        //    Must STILL execute Tier 3 eviction (preserving #4376's 9.75× H100 fix!).
        let free_h100 = AtomicU64::new(18 * gib + 922 * mib);
        let needed_h100 = 56 * gib;
        let incoming_h100 = 47 * gib;
        assert!(should_demote_incoming_vmm_for_llm(
            free_h100.load(Ordering::Acquire),
            needed_h100,
            incoming_h100,
            true
        ));
        let stats_h100 = relieve_vram_for_llm_load_gated(
            needed_h100,
            0,
            || Some(free_h100.load(Ordering::Acquire)),
            || 0,
            |_| 0,
            |eff| should_demote_incoming_vmm_for_llm(eff, needed_h100, incoming_h100, true),
            || {
                free_h100.fetch_add(incoming_h100, Ordering::AcqRel);
                incoming_h100
            },
            || panic!("Tier 4 must not run once Tier 3 satisfied H100 headroom"),
        );
        assert_eq!(stats_h100.tiers_executed, 3);
        assert_eq!(stats_h100.incoming_vmm_freed_bytes, incoming_h100);
        assert!(stats_h100.free_after_bytes >= needed_h100);

        // 3. Critically low free VRAM even on a low-RAM pod (`2.5 GiB < max(4 GiB, 29/4 = 7.25 GiB)`):
        //    Must STILL execute Tier 3 so `cozy-llama` can run partial offload without OOM!
        let free_crit = AtomicU64::new(2 * gib + 512 * mib);
        assert!(should_demote_incoming_vmm_for_llm(
            free_crit.load(Ordering::Acquire),
            needed_5090,
            incoming_5090,
            false
        ));
        let stats_crit = relieve_vram_for_llm_load_gated(
            needed_5090,
            0,
            || Some(free_crit.load(Ordering::Acquire)),
            || 0,
            |_| 0,
            |eff| should_demote_incoming_vmm_for_llm(eff, needed_5090, incoming_5090, false),
            || {
                free_crit.fetch_add(incoming_5090, Ordering::AcqRel);
                incoming_5090
            },
            || 0,
        );
        assert!(stats_crit.tiers_executed >= 3);
        assert_eq!(stats_crit.incoming_vmm_freed_bytes, incoming_5090);

        // 4. Already-pinned incoming DiT on Invoke #2+ (`unpinned_incoming_vmm_bytes == 0`, e.g.
        //    H100 Invoke #2 where 47 GiB DiT ALREADY has pinned host backing so live free host RAM
        //    is smaller than a second 47 GiB allocation): MUST ALWAYS execute Tier 3!
        let free_h100_inv2 = AtomicU64::new(18 * gib + 922 * mib);
        assert!(should_demote_incoming_vmm_for_llm(
            free_h100_inv2.load(Ordering::Acquire),
            needed_h100,
            0,
            false
        ));
        let stats_inv2 = relieve_vram_for_llm_load_gated(
            needed_h100,
            0,
            || Some(free_h100_inv2.load(Ordering::Acquire)),
            || 0,
            |_| 0,
            |eff| should_demote_incoming_vmm_for_llm(eff, needed_h100, 0, false),
            || {
                free_h100_inv2.fetch_add(incoming_h100, Ordering::AcqRel);
                incoming_h100
            },
            || panic!("Tier 4 must not run once already-pinned Tier 3 satisfied headroom"),
        );
        assert_eq!(stats_inv2.tiers_executed, 3);
        assert_eq!(stats_inv2.incoming_vmm_freed_bytes, incoming_h100);
        assert!(stats_inv2.free_after_bytes >= needed_h100);
    }

    #[test]
    fn client_needs_gpu_load_detects_already_loaded_same_weights_and_model_switches() {
        let (a, _b) = platform::ipc::pair().unwrap();
        let mut client = CozyLlamaClient::from_stream_with_devices(
            a,
            "cuda:0",
            "llm-pe",
            DEFAULT_LLM_MAX_OUTPUT_BYTES,
            None,
        );
        client.loaded = true;
        client.loaded_snapshot = Some(PathBuf::from("sha256:1111"));
        client.loaded_component = Some("model".into());
        client.loaded_weights_fingerprint = Some("fp-pe".into());

        let same_cfg = LlmClientConfig {
            devices: "cuda:0".into(),
            construction: "llm-pe".into(),
            model_snapshot: Some(PathBuf::from("sha256:1111")),
            model_component: Some("model".into()),
            weights_fingerprint: Some("fp-pe".into()),
            ..Default::default()
        };
        assert_eq!(client_needs_gpu_load(Some(&client), &same_cfg), (false, false));

        // Different snapshot with identical weights_fingerprint -> 0s weight reuse, no GPU load!
        let reused_fp_cfg = LlmClientConfig {
            construction: "llm-pe-alt-chat".into(),
            model_snapshot: Some(PathBuf::from("sha256:2222")),
            ..same_cfg.clone()
        };
        assert_eq!(
            client_needs_gpu_load(Some(&client), &reused_fp_cfg),
            (false, false)
        );

        // Switching to a different model -> needs GPU load AND will release existing model.
        let diff_cfg = LlmClientConfig {
            construction: "llm-te-32b".into(),
            model_snapshot: Some(PathBuf::from("sha256:3333")),
            weights_fingerprint: Some("fp-te".into()),
            ..same_cfg.clone()
        };
        assert_eq!(client_needs_gpu_load(Some(&client), &diff_cfg), (true, true));

        // On a multi-TE VRAM-budgeted LRU shared daemon, switching models does NOT unconditionally
        // pre-release the existing model (cozy-llama keeps both co-resident up to budget).
        let multi_te_diff_cfg = LlmClientConfig {
            shared_daemon: true,
            shared_daemon_max_loaded: Some(8),
            shared_daemon_max_vram_bytes: Some(68 * 1024 * 1024 * 1024),
            ..diff_cfg.clone()
        };
        assert!(multi_te_diff_cfg.is_multi_te_lru());
        assert_eq!(
            client_needs_gpu_load(Some(&client), &multi_te_diff_cfg),
            (true, false)
        );

        // Explicit `shared_daemon_max_loaded == Some(1)` ALWAYS disables multi-TE LRU even when a
        // VRAM budget is present (matching `cozy-llama --max-loaded 1`).
        let strict_one_cfg = LlmClientConfig {
            shared_daemon: true,
            shared_daemon_max_loaded: Some(1),
            shared_daemon_max_vram_bytes: Some(68 * 1024 * 1024 * 1024),
            ..diff_cfg.clone()
        };
        assert!(!strict_one_cfg.is_multi_te_lru());
        assert_eq!(
            client_needs_gpu_load(Some(&client), &strict_one_cfg),
            (true, true)
        );

        // Deterministic truth-table check for `should_restore_loaded_on_load_cancel`:
        // an unloaded multi-TE client cancelled before `Load` MUST NEVER flip `loaded = true`!
        assert!(!should_restore_loaded_on_load_cancel(
            false, true, false, "llm-pe"
        ));
        assert!(should_restore_loaded_on_load_cancel(
            false, true, true, "llm-pe"
        ));
        assert!(!should_restore_loaded_on_load_cancel(
            false, false, true, "llm-pe"
        ));
        assert!(should_restore_loaded_on_load_cancel(
            true, false, true, "llm-pe"
        ));
        assert!(!should_restore_loaded_on_load_cancel(
            false, true, true, ""
        ));

        // Live socket verification: unloaded client with multi-TE LRU cancelled mid-handshake
        // must never leave `loaded == true` (whether retained or dropped on unsettled stream).
        {
            let (a_cancel, mut b_cancel) = platform::ipc::pair().unwrap();
            let mut cancel_client = CozyLlamaClient::from_stream_with_devices(
                a_cancel,
                "cuda:0",
                "llm-pe",
                DEFAULT_LLM_MAX_OUTPUT_BYTES,
                None,
            );
            cancel_client.loaded = false;
            let cancel_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let cancel_peer = Arc::clone(&cancel_flag);
            let peer_thread = std::thread::spawn(move || {
                let raw = read_frame(&mut b_cancel).expect("read hello").expect("frame");
                let cmd = Command::decode(&raw).expect("decode hello");
                assert!(matches!(cmd, Command::Hello));
                let _ = write_frame(
                    &mut b_cancel,
                    &serde_json::json!({
                        "reply": "hello",
                        "ok": true,
                    }),
                );
                cancel_peer.store(true, std::sync::atomic::Ordering::Release);
                // Keep peer stream open until the client finishes cancelling and drops `slot`.
                let _ = read_frame(&mut b_cancel);
            });
            let cancelled_multi_te_cfg = LlmClientConfig {
                auto_spawn: false,
                cancel_flag: CancelFlag(Some(cancel_flag)),
                ..multi_te_diff_cfg.clone()
            };
            let mut slot = Some(cancel_client);
            let err = CozyLlamaClient::with_reused_client(
                &mut slot,
                &cancelled_multi_te_cfg,
                "cancel_unloaded_multi_te",
                |_| Ok(()),
            );
            assert!(matches!(err, Err(Error::Cancelled)));
            assert!(
                !slot.as_ref().is_some_and(|c| c.loaded),
                "cancelled load on an unloaded multi-TE client must never flip loaded=true"
            );
            drop(slot);
            peer_thread.join().expect("peer thread");
        }

        // Private companion child (`managed_child.is_some()` => `!client.is_shared_daemon()`)
        // MUST still report `will_release_old = true` and send `Command::Release` before loading
        // a replacement even if `multi_te_diff_cfg` carries `shared_daemon_max_vram_bytes`!
        #[cfg(unix)]
        {
            let (a_priv, mut b_priv) = platform::ipc::pair().unwrap();
            let mut priv_client = CozyLlamaClient::from_stream_with_devices(
                a_priv,
                "cuda:0",
                "llm-pe",
                DEFAULT_LLM_MAX_OUTPUT_BYTES,
                None,
            );
            priv_client.loaded = true;
            priv_client.started = true;
            priv_client.loaded_snapshot = Some(PathBuf::from("sha256:1111"));
            priv_client.loaded_component = Some("model".into());
            priv_client.loaded_weights_fingerprint = Some("fp-pe".into());
            let tmp_sock_dir = tempfile::tempdir().expect("tempdir");
            let child = ProcessCommand::new("true")
                .spawn()
                .expect("spawn dummy child");
            priv_client.managed_child = Some(ManagedLlamaProcess {
                child,
                socket_dir: tmp_sock_dir.keep(),
                binary: PathBuf::from("true"),
            });
            assert!(!priv_client.is_shared_daemon());
            assert_eq!(
                client_needs_gpu_load(Some(&priv_client), &multi_te_diff_cfg),
                (true, true),
                "private companion child must never skip pre-release even with multi-TE config"
            );
            let peer = std::thread::spawn(move || {
                let raw = read_frame(&mut b_priv)
                    .expect("read map")
                    .expect("map frame");
                let cmd = Command::decode(&raw).expect("decode map");
                assert!(
                    matches!(cmd, Command::Map(ref m) if m.construction == "llm-pe" && m.level == Level::Ram),
                    "private companion child must send Command::Map(Level::Ram) before Load, got {cmd:?}"
                );
                // Close stream cleanly to terminate `with_reused_client` after verifying Map(Level::Ram).
                drop(b_priv);
            });
            let mut priv_slot = Some(priv_client);
            let _ = CozyLlamaClient::with_reused_client(
                &mut priv_slot,
                &LlmClientConfig {
                    auto_spawn: false,
                    shared_daemon: false,
                    ..multi_te_diff_cfg.clone()
                },
                "private_companion_must_demote",
                |_| Ok(()),
            );
            peer.join()
                .expect("private peer verified Command::Map(Level::Ram)");
        }

        // Unloaded cached client -> needs GPU load, nothing to release.
        client.loaded = false;
        assert_eq!(client_needs_gpu_load(Some(&client), &same_cfg), (true, false));

        // No cached client yet with snapshot -> needs GPU load, nothing to release.
        assert_eq!(client_needs_gpu_load(None, &same_cfg), (true, false));
    }

    #[test]
    fn releasable_llm_vram_credit_ignores_cpu_offloaded_weights_and_clamps_to_nvml() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;

        // Partial CPU offload: 30 GiB model where only 12 GiB is live on GPU (`vram_live_bytes`),
        // 18 GiB offloaded to CPU (`resident_weight_bytes = 30 GiB`). Must credit ~11.5 GiB, NOT 29.5 GiB!
        let partial_snap = LlmMemorySnapshot {
            allocator: Some(LlmAllocatorSnapshot {
                live_bytes: 12 * gib,
                peak_bytes: 12 * gib,
                budget_bytes: None,
                active_allocations: 10,
                total_allocations: 10,
                refused_allocations: 0,
                ..Default::default()
            }),
            vram_live_bytes: Some(12 * gib),
            resident_weight_bytes: 30 * gib,
            loaded_constructions: 1,
            host_rss_bytes: Some(18 * gib),
            peak_host_rss_bytes: Some(18 * gib),
            device: Some(0),
        };
        assert_eq!(
            releasable_llm_vram_credit_bytes(true, 0, Some(&partial_snap), None),
            12 * gib - 512 * mib,
            "credit must use GPU-live allocator bytes, never CPU-offloaded resident_weight_bytes"
        );

        // If a peer unloaded the shared daemon (NVML observes 0 B or 300 MiB residual), clamp to NVML!
        assert_eq!(
            releasable_llm_vram_credit_bytes(true, 0, Some(&partial_snap), Some(0)),
            0,
            "exited/unloaded shared daemon with 0 NVML bytes must contribute 0 credit"
        );
        assert_eq!(
            releasable_llm_vram_credit_bytes(true, 0, Some(&partial_snap), Some(4 * gib)),
            4 * gib - 512 * mib,
            "credit must clamp against live NVML process VRAM"
        );

        // Model loaded on GPU 1 must never credit VRAM toward GPU 0.
        assert_eq!(
            releasable_llm_vram_credit_bytes(true, 1, Some(&partial_snap), Some(12 * gib)),
            0,
            "different-device snapshot must contribute 0 credit"
        );
        // `will_release_old == false` always returns 0.
        assert_eq!(
            releasable_llm_vram_credit_bytes(false, 0, Some(&partial_snap), Some(12 * gib)),
            0
        );

        // Multi-TE LRU expected eviction credit:
        // - Fits within budget (fibo-vlm 5.2 GiB + fibo TE 5.2 GiB <= 40 GiB) -> 0 credit.
        assert_eq!(
            multi_te_expected_lru_eviction_credit(5 * gib, 6 * gib, Some(40 * gib)),
            0
        );
        // - Overflows budget (29 GiB H3-PE + 35 GiB Qwen3-VL-32B TE > 40 GiB) -> credits 24 GiB.
        assert_eq!(
            multi_te_expected_lru_eviction_credit(29 * gib, 35 * gib, Some(40 * gib)),
            24 * gib
        );
        // - Never exceeds resident bytes even if incoming alone > budget.
        assert_eq!(
            multi_te_expected_lru_eviction_credit(10 * gib, 45 * gib, Some(40 * gib)),
            10 * gib
        );
        // - Unbounded (`None` or `Some(0)`) returns 0.
        assert_eq!(multi_te_expected_lru_eviction_credit(29 * gib, 35 * gib, None), 0);
        assert_eq!(
            multi_te_expected_lru_eviction_credit(29 * gib, 35 * gib, Some(0)),
            0
        );

        // Spawn headroom derives dynamically from `config.estimated_weight_bytes` (no 36 GiB cliff!).
        let small_vlm_cfg = LlmClientConfig {
            estimated_weight_bytes: Some(4 * gib),
            ..LlmClientConfig::default()
        };
        let small_headroom = companion_llama_spawn_headroom_bytes(&small_vlm_cfg, 24 * gib);
        assert!(
            small_headroom > 5 * gib && small_headroom < 8 * gib,
            "4 GiB VLM on 24 GiB GPU must not demand 36 GiB, got {} MiB",
            small_headroom >> 20
        );

        let large_te_cfg = LlmClientConfig {
            estimated_weight_bytes: Some(33 * gib),
            ..LlmClientConfig::default()
        };
        assert_eq!(
            companion_llama_spawn_headroom_bytes(&large_te_cfg, 24 * gib),
            23 * gib,
            "33 GiB TE on 24 GiB GPU clamps to usable device VRAM"
        );
        let large_h100 = companion_llama_spawn_headroom_bytes(&large_te_cfg, 80 * gib);
        assert!(large_h100 > 40 * gib && large_h100 < 44 * gib);

        let unknown_cfg = LlmClientConfig::default();
        assert_eq!(
            companion_llama_spawn_headroom_bytes(&unknown_cfg, 24 * gib),
            12 * gib
        );
        assert_eq!(
            companion_llama_spawn_headroom_bytes(&unknown_cfg, 0),
            8 * gib
        );
    }

    #[cfg(unix)]
    #[test]
    fn demote_construction_to_ram_preserves_pinned_cache_and_falls_back_only_on_legacy_refusal() {
        // 1. Standard server accepting `Map(Level::Ram)`: sends ONLY `Map(Level::Ram)`, zero `Release`.
        {
            let (a, mut b) = platform::ipc::pair().unwrap();
            let mut client = CozyLlamaClient::from_stream_with_devices(
                a,
                "cuda:0",
                "h3-pe",
                DEFAULT_LLM_MAX_OUTPUT_BYTES,
                None,
            );
            let peer = std::thread::spawn(move || {
                let raw = read_frame(&mut b).unwrap().unwrap();
                let cmd = Command::decode(&raw).unwrap();
                assert!(matches!(
                    cmd,
                    Command::Map(ref m) if m.construction == "h3-pe" && m.level == Level::Ram
                ));
                write_frame(&mut b, &json!({"reply": "map", "ok": true, "unloaded": 1})).unwrap();
                assert!(
                    read_frame(&mut b).unwrap().is_none(),
                    "must NOT follow ok Map(Level::Ram) with Command::Release"
                );
            });
            client.demote_construction_to_ram("h3-pe").unwrap();
            drop(client);
            peer.join().unwrap();
        }

        // 2. Server replying `construction_not_loaded`: already unloaded -> zero `Release` fallback.
        {
            let (a, mut b) = platform::ipc::pair().unwrap();
            let mut client = CozyLlamaClient::from_stream_with_devices(
                a,
                "cuda:0",
                "h3-pe",
                DEFAULT_LLM_MAX_OUTPUT_BYTES,
                None,
            );
            let peer = std::thread::spawn(move || {
                let _ = read_frame(&mut b).unwrap().unwrap();
                write_frame(
                    &mut b,
                    &json!({"reply": "map", "ok": false, "code": "construction_not_loaded"}),
                )
                .unwrap();
                assert!(
                    read_frame(&mut b).unwrap().is_none(),
                    "construction_not_loaded must NOT trigger Command::Release fallback"
                );
            });
            client.demote_construction_to_ram("h3-pe").unwrap();
            drop(client);
            peer.join().unwrap();
        }

        // 3. Legacy server refusing `Map` with `"unsupported"`: falls back to `Command::Release`.
        {
            let (a, mut b) = platform::ipc::pair().unwrap();
            let mut client = CozyLlamaClient::from_stream_with_devices(
                a,
                "cuda:0",
                "h3-pe",
                DEFAULT_LLM_MAX_OUTPUT_BYTES,
                None,
            );
            let peer = std::thread::spawn(move || {
                let _ = read_frame(&mut b).unwrap().unwrap();
                write_frame(
                    &mut b,
                    &json!({"reply": "map", "ok": false, "code": "unsupported"}),
                )
                .unwrap();
                let fallback_raw = read_frame(&mut b).unwrap().unwrap();
                let fallback = Command::decode(&fallback_raw).unwrap();
                assert!(matches!(
                    fallback,
                    Command::Release(ref r) if r.constructions == vec!["h3-pe"]
                ));
            });
            client.demote_construction_to_ram("h3-pe").unwrap();
            drop(client);
            peer.join().unwrap();
        }
    }

    #[test]
    fn estimate_llm_weights_handles_thin_cozytensors_gguf_assets_missing_component_and_plain_folders() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, ObjectRef, Tensor,
        };
        use tensorfs::store::Store;

        let gib = 1024u64 * 1024 * 1024;
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("store")).unwrap();

        // 1. Bundled checkpoint: `transformer` (48 GiB tensors) + `text_encoder` (10 GiB GGUF asset, 0 tensors).
        let mut te_assets = BTreeMap::new();
        te_assets.insert(
            "model.gguf".into(),
            ObjectRef {
                sha256: "cd".repeat(32),
                length: 10 * gib,
            },
        );
        let hdr = Header::new(
            vec![ObjectRef {
                sha256: "ab".repeat(32),
                length: 48 * gib,
            }],
            None,
            vec![
                Component {
                    name: "transformer".into(),
                    class: ClassRef::new("", "", ""),
                    config: Config::default(),
                    tensors: vec![Tensor {
                        key: "blocks.0.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![24 * gib],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: 48 * gib,
                        }),
                    }],
                    assets: BTreeMap::new(),
                    ..Default::default()
                },
                Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("", "", ""),
                    config: Config::default(),
                    tensors: Vec::new(),
                    assets: te_assets,
                    ..Default::default()
                },
            ],
            Metadata::new(),
        )
        .unwrap();
        let cbor = hdr.to_cbor().unwrap();
        let rf = store.put_bytes(&cbor).unwrap();
        let ck = store.checkpoint_by_digest(&rf.sha256).unwrap();

        assert_eq!(
            estimate_llm_component_stored_bytes(&ck, Some("text_encoder")),
            10 * gib,
            "GGUF-asset component must sum comp.assets lengths (10 GiB), not transformer objects (48 GiB)"
        );
        assert_eq!(
            estimate_llm_component_stored_bytes(&ck, Some("nonexistent_component")),
            0,
            "missing named component must return 0 rather than falling back to transformer"
        );

        // 2. Thin `.cozytensors` file on disk (a few hundred bytes file size -> must read header = 10 GiB!).
        let thin_dir = dir.path().join("thin_model");
        fs::create_dir_all(&thin_dir).unwrap();
        let thin_path = thin_dir.join("model.cozytensors");
        fs::write(&thin_path, &cbor).unwrap();
        assert!(fs::metadata(&thin_path).unwrap().len() < 4096);
        let thin_cfg = LlmClientConfig {
            model_snapshot: Some(thin_path),
            model_component: Some("text_encoder".into()),
            ..Default::default()
        };
        assert_eq!(
            estimate_config_llm_weight_bytes(&thin_cfg),
            Some(10 * gib),
            "thin .cozytensors file must read header tensor/asset bytes, not tiny CBOR file length"
        );

        // 3. Plain folder without `.cozytensors` holding `.safetensors` / `.gguf` shards directly.
        let plain_dir = dir.path().join("plain_folder");
        fs::create_dir_all(&plain_dir).unwrap();
        fs::write(plain_dir.join("model-00001.safetensors"), vec![0u8; 4096]).unwrap();
        fs::write(plain_dir.join("model-00002.safetensors"), vec![0u8; 2048]).unwrap();
        fs::write(plain_dir.join("mmproj.gguf"), vec![0u8; 1024]).unwrap();
        fs::write(plain_dir.join("README.md"), vec![0u8; 500]).unwrap();
        let plain_cfg = LlmClientConfig {
            model_snapshot: Some(plain_dir),
            ..Default::default()
        };
        assert_eq!(
            estimate_config_llm_weight_bytes(&plain_cfg),
            Some(4096 + 2048 + 1024),
            "plain folder fallback must sum .safetensors and .gguf files"
        );
    }

    #[test]
    fn resolve_pre_llm_cuda_device_honors_explicit_cpu_metal_and_target_gpu() {
        assert_eq!(
            resolve_pre_llm_cuda_device("cpu", 0),
            None,
            "explicit `devices=\"cpu\"` must be a no-op even when reclaim_device is 0"
        );
        assert_eq!(resolve_pre_llm_cuda_device("metal:0", 0), None);
        assert_eq!(resolve_pre_llm_cuda_device("cuda:1", 0), Some(1));
        assert_eq!(resolve_pre_llm_cuda_device("", 0), Some(0));
        assert_eq!(resolve_pre_llm_cuda_device("", -1), None);
    }

    #[test]
    fn cancel_flag_interrupts_hanging_invoke_and_load_without_retry() {
        use std::sync::atomic::AtomicUsize;

        #[derive(Clone, Copy)]
        enum MockBehavior {
            HangInvokeIgnoreCancel,
            CancelInvokeCooperatively,
            HangLoad,
        }

        let spawn_mock = |behavior: MockBehavior| {
            let dir = tempfile::tempdir().unwrap();
            let socket_path = dir.path().join("mock-cancel-llama.ipc");
            let listener = platform::ipc::LocalListener::bind(&socket_path).unwrap();
            let connect_count = Arc::new(AtomicUsize::new(0));
            let cancel_count = Arc::new(AtomicUsize::new(0));
            let reached_hang = Arc::new(AtomicBool::new(false));
            let stop_srv = Arc::new(AtomicBool::new(false));

            let cc = Arc::clone(&connect_count);
            let canc = Arc::clone(&cancel_count);
            let rh = Arc::clone(&reached_hang);
            let st = Arc::clone(&stop_srv);
            let handle = std::thread::spawn(move || {
                let own = platform::process::Birth::own()
                    .and_then(|b| platform::process::Exact::open(&b))
                    .unwrap()
                    .unwrap();
                while !st.load(Ordering::Acquire) {
                    let Ok(Some(mut stream)) =
                        listener.accept_unless_timeout(&own, Duration::from_millis(50))
                    else {
                        continue;
                    };
                    cc.fetch_add(1, Ordering::AcqRel);
                    while let Ok(Some(raw)) = read_frame(&mut stream) {
                        let Ok(cmd) = Command::decode(&raw) else {
                            continue;
                        };
                        match cmd {
                            Command::Hello => {
                                let _ = write_frame(
                                    &mut stream,
                                    &json!({ "reply": "hello", "ok": true, "pid": 12345 }),
                                );
                            }
                            Command::Start(_) => {
                                let _ = write_frame(
                                    &mut stream,
                                    &json!({ "reply": "start", "ok": true }),
                                );
                            }
                            Command::Load(_) => {
                                if matches!(behavior, MockBehavior::HangLoad) {
                                    rh.store(true, Ordering::Release);
                                    while !st.load(Ordering::Acquire) {
                                        match read_frame(&mut stream) {
                                            Ok(None) | Err(_) => break,
                                            Ok(Some(_)) => {}
                                        }
                                    }
                                    break;
                                }
                                let _ = write_frame(
                                    &mut stream,
                                    &json!({ "reply": "load", "ok": true, "reused": false }),
                                );
                            }
                            Command::PrepareRequest(_) => {
                                let _ = write_frame(
                                    &mut stream,
                                    &json!({ "reply": "prepare_request", "ok": true }),
                                );
                            }
                            Command::Invoke(inv) => {
                                rh.store(true, Ordering::Release);
                                let req_id = inv.request_id;
                                match behavior {
                                    MockBehavior::HangInvokeIgnoreCancel => {
                                        while let Ok(Some(next_raw)) = read_frame(&mut stream) {
                                            if let Ok(Command::Cancel(c)) =
                                                Command::decode(&next_raw)
                                                && c.request_id == req_id
                                            {
                                                canc.fetch_add(1, Ordering::AcqRel);
                                            }
                                            // Deliberately ignore Cancel and never reply.
                                        }
                                        break;
                                    }
                                    MockBehavior::CancelInvokeCooperatively => {
                                        while let Ok(Some(next_raw)) = read_frame(&mut stream) {
                                            if let Ok(Command::Cancel(c)) =
                                                Command::decode(&next_raw)
                                                && c.request_id == req_id
                                            {
                                                canc.fetch_add(1, Ordering::AcqRel);
                                                let _ = write_frame(
                                                    &mut stream,
                                                    &json!({
                                                        "reply": "invoke",
                                                        "ok": true,
                                                        "request_id": req_id,
                                                        "outcome": {
                                                            "terminal": "canceled",
                                                            "origin": "request",
                                                            "code": "canceled",
                                                            "message": "canceled cooperatively",
                                                            "traceback": ""
                                                        }
                                                    }),
                                                );
                                                break;
                                            }
                                        }
                                    }
                                    MockBehavior::HangLoad => {}
                                }
                            }
                            Command::Cancel(_) => {
                                canc.fetch_add(1, Ordering::AcqRel);
                            }
                            _ => {}
                        }
                    }
                }
            });
            (dir, socket_path, connect_count, cancel_count, reached_hang, stop_srv, handle)
        };

        // 1. Hanging `encode_hidden_states` where server ignores `Cancel`: sends `Cancel` once,
        //    aborts right after `CANCEL_GRACE` (~2s), returns `Error::Cancelled`, drops dirty
        //    client, and NEVER retries/reconnects.
        {
            let (_dir, ep, connects, cancels, reached, stop, srv) =
                spawn_mock(MockBehavior::HangInvokeIgnoreCancel);
            let cancel_flag = Arc::new(AtomicBool::new(false));
            let flipper_flag = Arc::clone(&cancel_flag);
            let flipper_reached = Arc::clone(&reached);
            let flipper = std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(5);
                while !flipper_reached.load(Ordering::Acquire) && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                }
                flipper_flag.store(true, Ordering::Release);
            });

            let cfg = LlmClientConfig {
                endpoint: Some(ep),
                construction: "test-cancel-hs".into(),
                cancel_flag: CancelFlag(Some(Arc::clone(&cancel_flag))),
                ..LlmClientConfig::default()
            };
            let mut cache: Option<CozyLlamaClient> = None;
            let query = LlmHiddenStateQuery::minimax_h3_qwen3_vl(
                "hello",
                Qwen3VlMode::T2va,
                Vec::new(),
                None,
            );
            let t0 = Instant::now();
            let err = CozyLlamaClient::extract_reusing(&mut cache, &cfg, &query)
                .expect_err("hanging encode_hidden_states must abort on cancel");
            let elapsed = t0.elapsed();
            flipper.join().unwrap();
            stop.store(true, Ordering::Release);
            let _ = srv.join();

            assert!(matches!(err, Error::Cancelled), "expected Error::Cancelled, got {err:?}");
            assert!(
                elapsed >= CANCEL_GRACE.saturating_sub(Duration::from_millis(100))
                    && elapsed < Duration::from_secs(4),
                "expected abort right around CANCEL_GRACE (2s), took {elapsed:?}"
            );
            assert_eq!(cancels.load(Ordering::Acquire), 1, "must send Command::Cancel once");
            assert_eq!(connects.load(Ordering::Acquire), 1, "must NOT retry/reconnect on cancel");
            assert!(cache.is_none(), "dirty shut-down client must be dropped from cache");
        }

        // 2. Hanging `generate` where server ignores `Cancel`: sends `Cancel` once, aborts after
        //    `CANCEL_GRACE`, returns `Error::Cancelled`, drops dirty client, does NOT retry.
        {
            let (_dir, ep, connects, cancels, reached, stop, srv) =
                spawn_mock(MockBehavior::HangInvokeIgnoreCancel);
            let cancel_flag = Arc::new(AtomicBool::new(false));
            let flipper_flag = Arc::clone(&cancel_flag);
            let flipper_reached = Arc::clone(&reached);
            let flipper = std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(5);
                while !flipper_reached.load(Ordering::Acquire) && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                }
                flipper_flag.store(true, Ordering::Release);
            });

            let cfg = LlmClientConfig {
                endpoint: Some(ep),
                construction: "test-cancel-gen".into(),
                cancel_flag: CancelFlag(Some(Arc::clone(&cancel_flag))),
                ..LlmClientConfig::default()
            };
            let mut cache: Option<CozyLlamaClient> = None;
            let gen_query = LlmGenerateQuery::fibo2_upsampler("hello", None, 42);
            let t0 = Instant::now();
            let err = CozyLlamaClient::generate_caption_reusing(&mut cache, &cfg, &gen_query)
                .expect_err("hanging generate must abort on cancel");
            let elapsed = t0.elapsed();
            flipper.join().unwrap();
            stop.store(true, Ordering::Release);
            let _ = srv.join();

            assert!(matches!(err, Error::Cancelled), "expected Error::Cancelled, got {err:?}");
            assert!(
                elapsed >= CANCEL_GRACE.saturating_sub(Duration::from_millis(100))
                    && elapsed < Duration::from_secs(4),
                "expected abort right around CANCEL_GRACE (2s), took {elapsed:?}"
            );
            assert_eq!(cancels.load(Ordering::Acquire), 1, "must send Command::Cancel once");
            assert_eq!(connects.load(Ordering::Acquire), 1, "must NOT retry/reconnect on cancel");
            assert!(cache.is_none(), "dirty shut-down client must be dropped from cache");
        }

        // 3. Cooperative `encode_hidden_states` cancellation keeps the warm connection cached
        //    and clears the stale `cancel_flag` from the cached client.
        {
            let (_dir, ep, connects, cancels, reached, stop, srv) =
                spawn_mock(MockBehavior::CancelInvokeCooperatively);
            let cancel_flag = Arc::new(AtomicBool::new(false));
            let flipper_flag = Arc::clone(&cancel_flag);
            let flipper_reached = Arc::clone(&reached);
            let flipper = std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(5);
                while !flipper_reached.load(Ordering::Acquire) && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                }
                flipper_flag.store(true, Ordering::Release);
            });

            let cfg = LlmClientConfig {
                endpoint: Some(ep),
                construction: "test-cancel-coop".into(),
                cancel_flag: CancelFlag(Some(Arc::clone(&cancel_flag))),
                ..LlmClientConfig::default()
            };
            let mut cache: Option<CozyLlamaClient> = None;
            let query = LlmHiddenStateQuery::minimax_h3_qwen3_vl(
                "hello",
                Qwen3VlMode::T2va,
                Vec::new(),
                None,
            );
            let t0 = Instant::now();
            let err = CozyLlamaClient::extract_reusing(&mut cache, &cfg, &query)
                .expect_err("cooperative cancel must return Error::Cancelled");
            let elapsed = t0.elapsed();
            flipper.join().unwrap();

            assert!(matches!(err, Error::Cancelled), "expected Error::Cancelled, got {err:?}");
            assert!(elapsed < Duration::from_secs(1), "cooperative cancel must be fast: {elapsed:?}");
            assert_eq!(cancels.load(Ordering::Acquire), 1);
            assert_eq!(connects.load(Ordering::Acquire), 1);
            assert!(cache.is_some(), "cooperative cancel must preserve warm cached connection");
            assert!(
                cache.as_ref().unwrap().cancel_flag.is_none(),
                "stale cancelled flag must be cleared before returning client to cache"
            );

            drop(cache);
            stop.store(true, Ordering::Release);
            let _ = srv.join();
        }

        // 4. Hanging `Load` aborts promptly on cancel, returns `Error::Cancelled`, drops client,
        //    and does NOT retry.
        {
            let (_dir, ep, connects, _cancels, reached, stop, srv) =
                spawn_mock(MockBehavior::HangLoad);
            let cancel_flag = Arc::new(AtomicBool::new(false));
            let flipper_flag = Arc::clone(&cancel_flag);
            let flipper_reached = Arc::clone(&reached);
            let flipper = std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(5);
                while !flipper_reached.load(Ordering::Acquire) && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                }
                flipper_flag.store(true, Ordering::Release);
            });

            let cfg = LlmClientConfig {
                endpoint: Some(ep),
                construction: "test-cancel-load".into(),
                model_snapshot: Some(PathBuf::from("sha256:deadbeef")),
                cancel_flag: CancelFlag(Some(Arc::clone(&cancel_flag))),
                ..LlmClientConfig::default()
            };
            let mut cache: Option<CozyLlamaClient> = None;
            let query = LlmHiddenStateQuery::minimax_h3_qwen3_vl(
                "hello",
                Qwen3VlMode::T2va,
                Vec::new(),
                None,
            );
            let t0 = Instant::now();
            let err = CozyLlamaClient::extract_reusing(&mut cache, &cfg, &query)
                .expect_err("hanging Load must abort on cancel");
            let elapsed = t0.elapsed();
            flipper.join().unwrap();
            stop.store(true, Ordering::Release);
            let _ = srv.join();

            assert!(matches!(err, Error::Cancelled), "expected Error::Cancelled, got {err:?}");
            assert!(elapsed < Duration::from_secs(2), "Load cancel must abort promptly: {elapsed:?}");
            assert_eq!(connects.load(Ordering::Acquire), 1, "must NOT retry/reconnect on Load cancel");
            assert!(cache.is_none(), "aborted Load client must not remain cached");
        }
    }

    #[test]
    fn probe_shared_daemon_discovers_existing_socket_and_enables_detached_reclaim() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        let dir = tempfile::tempdir().unwrap();

        // 1. Missing socket returns `None` cleanly without spawning or mutating cache.
        let missing = dir.path().join("no-such-cozy-llama.ipc");
        let fresh = SharedLlmClientCache::new();
        assert_eq!(fresh.child_pid.load(Ordering::Acquire), 0);
        assert!(fresh.shared_daemon_target().is_none());
        assert!(fresh.probe_shared_daemon_at_endpoint(&missing).is_none());
        assert!(fresh.shared_daemon_target().is_none());
        assert!(shared_daemon_probe_endpoint_for_device(-1).is_none());

        // 2. Live shared `cozy-llama` daemon listening on disk: fresh cache discovers PID + live
        //    16 GiB RPC snapshot via `Hello` probe, then detached `Map(Level::Ram)` unloads to 0 B.
        let socket_path = dir.path().join("cozy-llama-gpu0.ipc");
        let listener = platform::ipc::LocalListener::bind(&socket_path).unwrap();
        let live_vram = Arc::new(AtomicU64::new(16 * gib));
        let loaded_count = Arc::new(AtomicU64::new(1));
        let srv_vram = Arc::clone(&live_vram);
        let srv_loaded = Arc::clone(&loaded_count);
        let srv = std::thread::spawn(move || {
            // Handle 2 sequential connections: (1) Hello probe, (2) Hello -> Start -> Map(Ram).
            for _ in 0..2 {
                let Ok(mut stream) = listener.accept() else {
                    break;
                };
                while let Ok(Some(raw)) = read_frame(&mut stream) {
                    let cmd = Command::decode(&raw).unwrap();
                    let mem = || {
                        let v = srv_vram.load(Ordering::Acquire);
                        let l = srv_loaded.load(Ordering::Acquire);
                        json!({
                            "allocator": {
                                "budget_bytes": 80 * gib,
                                "live_bytes": v,
                                "peak_bytes": 16 * gib,
                                "active_allocations": if v > 0 { 24 } else { 0 },
                            },
                            "vram_live_bytes": v,
                            "resident_weight_bytes": v,
                            "loaded_constructions": l,
                            "host_rss_bytes": 512 * mib,
                            "device": 0,
                        })
                    };
                    match cmd {
                        Command::Hello => {
                            let _ = write_frame(
                                &mut stream,
                                &json!({
                                    "reply": "hello",
                                    "ok": true,
                                    "pid": 424_242,
                                    "memory": mem(),
                                }),
                            );
                        }
                        Command::Start(_) => {
                            let _ = write_frame(
                                &mut stream,
                                &json!({
                                    "reply": "start",
                                    "ok": true,
                                    "memory": mem(),
                                }),
                            );
                        }
                        Command::Map(map) if map.level == Level::Ram => {
                            srv_vram.store(0, Ordering::Release);
                            srv_loaded.store(0, Ordering::Release);
                            let _ = write_frame(
                                &mut stream,
                                &json!({
                                    "reply": "map",
                                    "ok": true,
                                    "unloaded": 1,
                                    "memory": mem(),
                                }),
                            );
                        }
                        other => panic!("unexpected command during probe/reclaim: {other:?}"),
                    }
                }
            }
        });

        // In-flight guard: never probe while a checkout is active.
        fresh.in_flight.store(1, Ordering::Release);
        assert!(fresh.probe_shared_daemon_at_endpoint(&socket_path).is_none());
        fresh.in_flight.store(0, Ordering::Release);

        // Fresh session discovers `(socket_path, 424_242)` and populates authoritative VRAM.
        let discovered = fresh
            .probe_shared_daemon_at_endpoint(&socket_path)
            .expect("fresh cache must discover warm on-disk shared cozy-llama daemon");
        assert_eq!(discovered, (socket_path.clone(), 424_242));
        assert_eq!(fresh.shared_daemon_target(), Some((socket_path.clone(), 424_242)));
        assert_eq!(fresh.live_vram_bytes(), 16 * gib);
        assert_eq!(
            fresh
                .last_memory_snapshot()
                .and_then(|s| s.authoritative_vram_bytes()),
            Some(16 * gib)
        );

        // Detached reclaim now succeeds against the discovered socket and unloads to 0 B.
        let (soft_ok, after_snap) = SharedLlmClientCache::unload_detached_shared_daemon_with_snapshot(
            &fresh.shared_daemon,
            "cuda:0",
        );
        assert!(soft_ok, "detached Map(Level::Ram) must succeed on probed shared daemon");
        assert_eq!(
            after_snap
                .as_ref()
                .and_then(LlmMemorySnapshot::authoritative_vram_bytes),
            Some(0)
        );
        assert_eq!(live_vram.load(Ordering::Acquire), 0);
        srv.join().unwrap();
    }

    #[test]
    fn probe_shared_daemon_endpoint_times_out_promptly_on_unresponsive_listener() {
        let dir = tempfile::tempdir().unwrap();
        let socket_path = dir.path().join("cozy-llama-wedged.ipc");
        let listener = platform::ipc::LocalListener::bind(&socket_path).unwrap();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let srv = std::thread::spawn(move || {
            let _accepted = listener.accept().ok();
            // Hold the accepted stream open without replying until the probe returns.
            let _ = release_rx.recv();
        });

        let t0 = Instant::now();
        let probed = CozyLlamaClient::probe_shared_daemon_endpoint(&socket_path);
        let elapsed = t0.elapsed();
        let _ = release_tx.send(());
        srv.join().unwrap();

        assert!(
            probed.is_none(),
            "unresponsive listener must fail closed with None"
        );
        assert!(
            elapsed < Duration::from_secs(3),
            "probe must time out promptly via SHARED_DAEMON_PROBE_TIMEOUT, took {elapsed:?}"
        );
    }

    #[test]
    fn multi_te_lru_retains_all_warm_tes_in_has_loaded_text_encoder_and_honors_eviction() {
        let cache = SharedLlmClientCache::new();
        let te_a = WarmLoadedTeEntry {
            snapshot: PathBuf::from("sha256:aaaa"),
            component: Some("text_encoder".into()),
            weights_fingerprint: Some("fp-qwen3-vl-4b".into()),
        };
        let te_b = WarmLoadedTeEntry {
            snapshot: PathBuf::from("sha256:bbbb"),
            component: Some("text_encoder".into()),
            weights_fingerprint: Some("fp-mistral-24b".into()),
        };
        let te_c = WarmLoadedTeEntry {
            snapshot: PathBuf::from("sha256:cccc"),
            component: Some("text_encoder".into()),
            weights_fingerprint: Some("fp-qwen35-9b".into()),
        };

        // Under `--max-loaded 8`, loading TE-A then TE-B keeps BOTH recognizable so switching back
        // to TE-A preserves `cozy-llama` instead of wiping every warm TE.
        let snap_1 = LlmMemorySnapshot {
            loaded_constructions: 1,
            resident_weight_bytes: 4 * 1024 * 1024 * 1024,
            ..Default::default()
        };
        cache.record_warm_resident_te(Some(te_a.clone()), 8, Some(&snap_1));
        cache.record_memory_snapshot(Some(snap_1));

        let snap_2 = LlmMemorySnapshot {
            loaded_constructions: 2,
            resident_weight_bytes: 18 * 1024 * 1024 * 1024,
            ..Default::default()
        };
        cache.record_warm_resident_te(Some(te_b.clone()), 8, Some(&snap_2));
        cache.record_memory_snapshot(Some(snap_2));

        assert!(cache.has_loaded_text_encoder(
            Path::new("sha256:aaaa"),
            "text_encoder",
            Some("fp-qwen3-vl-4b")
        ));
        assert!(cache.has_loaded_text_encoder(
            Path::new("sha256:bbbb"),
            "text_encoder",
            Some("fp-mistral-24b")
        ));
        assert!(!cache.has_loaded_text_encoder(
            Path::new("sha256:cccc"),
            "text_encoder",
            Some("fp-qwen35-9b")
        ));

        // When `cozy-llama` evicts LRU TE-A under its VRAM budget (`loaded_constructions == 2`
        // after loading TE-C), TE-A is trimmed from the front while TE-B and TE-C remain matched.
        let snap_2_evicted = LlmMemorySnapshot {
            loaded_constructions: 2,
            resident_weight_bytes: 20 * 1024 * 1024 * 1024,
            ..Default::default()
        };
        cache.record_warm_resident_te(Some(te_c), 8, Some(&snap_2_evicted));
        cache.record_memory_snapshot(Some(snap_2_evicted));
        assert!(!cache.has_loaded_text_encoder(
            Path::new("sha256:aaaa"),
            "text_encoder",
            Some("fp-qwen3-vl-4b")
        ));
        assert!(cache.has_loaded_text_encoder(
            Path::new("sha256:bbbb"),
            "text_encoder",
            Some("fp-mistral-24b")
        ));
        assert!(cache.has_loaded_text_encoder(
            Path::new("sha256:cccc"),
            "text_encoder",
            Some("fp-qwen35-9b")
        ));

        // Reporting `loaded_constructions == 0` clears all warm TE matches.
        cache.record_memory_snapshot(Some(LlmMemorySnapshot {
            loaded_constructions: 0,
            ..Default::default()
        }));
        assert!(!cache.has_loaded_text_encoder(
            Path::new("sha256:bbbb"),
            "text_encoder",
            Some("fp-mistral-24b")
        ));
        assert!(!cache.has_loaded_text_encoder(
            Path::new("sha256:cccc"),
            "text_encoder",
            Some("fp-qwen35-9b")
        ));

        // `active_or_shared_pid()` falls back to `shared_daemon` when `child_pid == 0`.
        assert_eq!(cache.active_or_shared_pid(), 0);
        *cache.shared_daemon.lock().unwrap() = Some((PathBuf::from("/tmp/shared.ipc"), 77_777));
        assert_eq!(cache.active_or_shared_pid(), 77_777);
        cache.child_pid.store(88_888, Ordering::Release);
        assert_eq!(cache.active_or_shared_pid(), 88_888);
    }
}
