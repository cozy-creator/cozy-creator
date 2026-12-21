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
use strassen::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::{Error, Result};

mod child_lifetime;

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
/// Maximum length (bytes) for an auto-spawned Unix domain socket path (`SUN_LEN` is 104 on macOS).
#[cfg(unix)]
const MAX_UNIX_SOCKET_PATH_BYTES: usize = 90;

#[cfg(windows)]
const COMPANION_BIN_NAMES: &[&str] = &["cozy-llama.exe"];
#[cfg(not(windows))]
const COMPANION_BIN_NAMES: &[&str] = &["cozy-llama"];

/// Canonical MiniMax-H3 Qwen3-VL target layer (`l_out-49`, i.e., `outputs.hidden_states[50]`,
/// pre-final-norm `[1, S, 5120]`).
pub const H3_QWEN3_VL_LAYER_OUT: usize = 49;
/// Exclusive 0-based decoder layer count cap for MiniMax-H3 Qwen3-VL-32B early exit
/// (`l_out-49` requires `max_layer = 50`, pruning the remaining 14 layers `50..63` + final norm + head).
pub const H3_QWEN3_VL_MAX_LAYER: usize = H3_QWEN3_VL_LAYER_OUT + 1;
/// Canonical MiniMax-H3 Qwen3-VL hidden dimension.
pub const H3_QWEN3_VL_HIDDEN_DIM: usize = 5120;

/// Canonical FLUX.2 `[dev]` Mistral-Small-3.2 target layers (`[9, 19, 29]`, concat dim `15360`).
pub const FLUX2_DEV_LAYERS: [usize; 3] = [9, 19, 29];
/// Exclusive 0-based decoder layer count cap for FLUX.2 `[dev]` Mistral-Small-3.2 (`max_layer = 30`,
/// pruning trailing layers `30..39` + final norm + head).
pub const FLUX2_DEV_MAX_LAYER: usize = 30;
/// Canonical FLUX.2 `[klein]` Qwen3 target layers (`[8, 17, 26]`, concat dim `12288` or `7680`).
pub const FLUX2_KLEIN_LAYERS: [usize; 3] = [8, 17, 26];
/// Exclusive 0-based decoder layer count cap for FLUX.2 `[klein]` Qwen3 (`max_layer = 27`,
/// pruning trailing layers `27..35` + final norm + head).
pub const FLUX2_KLEIN_MAX_LAYER: usize = 27;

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
    /// Optional human-readable model ref (`Binding.model`, e.g. `"qwen/qwen3-vl-8b-instruct@0.1.0"`)
    /// used to name the text encoder in progress stages (`"loading text encoder (<short_model>)"`).
    pub model_name: Option<String>,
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
    /// Optional hard GPU VRAM ceiling (bytes) propagated from `Start.gpu_memory_limit`,
    /// `Start.display_limit`, `Invoke.display_limit`, or CLI `--vram-gib` (`GV-82`).
    /// Passed into `cozy-llama` via both `Command::Start.gpu_memory_limit` and spawn-time
    /// `--budget-mb` / `--max-vram-bytes` so `cozy-llama` offloads excess layers to host RAM
    /// instead of exceeding the configured VRAM cap.
    pub gpu_memory_limit: Option<u64>,
    /// Maximum allowed hidden-state spool artifact bytes.
    pub max_output_bytes: u64,
    /// Optional explicit directory under which temporary IPC spool subdirectories are created.
    pub spool_root: Option<PathBuf>,
    /// Optional `Request::ModelNeed` relay forwarding `cozy-llama` fetch-on-miss requests up to
    /// `engine` over `cozy-runtime`'s parent IPC channel.
    pub model_need_relay: ModelNeedRelay,
    /// Optional cooperative cancellation flag interrupting in-flight `cozy-llama` RPCs.
    pub cancel_flag: CancelFlag,
    /// Optional per-invoke stage memoization client (`Tier 0` host-RAM LRU + `Tier 1` Engine IPC
    /// `StageMemoLookup`/`StageMemoStore`), checked BEFORE `ensure_vram_for_llm_load` or waking
    /// `cozy-llama`.
    pub stage_memo: crate::stage_memo::StageMemoHandle,
    /// Optional pre-computed stored weight footprint (bytes) of the target LLM component in
    /// `model_snapshot` (populated directly from an already-opened `Checkpoint` header when
    /// available). Used by [`SharedLlmClientCache::with_checked_out_for`] to ensure sufficient
    /// live GPU VRAM before `cozy-llama` plans `n_gpu_layers`; when `None`, falls back to
    /// inspecting `(model_snapshot, model_store, model_component)` metadata.
    pub estimated_weight_bytes: Option<u64>,
    /// Optional encrypted/private project identifier isolating pre-encode cache keys & entries
    /// (`cl-1416` / RB-3).
    pub project_scope: Option<String>,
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
            model_name: None,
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
            gpu_memory_limit: None,
            max_output_bytes: DEFAULT_LLM_MAX_OUTPUT_BYTES,
            spool_root: None,
            model_need_relay: ModelNeedRelay::default(),
            cancel_flag: CancelFlag::default(),
            stage_memo: crate::stage_memo::StageMemoHandle::default(),
            estimated_weight_bytes: None,
            project_scope: None,
        }
    }
}

impl LlmClientConfig {
    /// Construct live-pod defaults (`auto_spawn = true`, `shared_daemon = true`) without reading
    /// any steering environment variables (`cr-365`). All paths arrive on argv (`--llm-socket`,
    /// `--llm-bin`, `--precomputed-hidden-states`).
    pub fn from_env() -> Self {
        Self {
            auto_spawn: true,
            shared_daemon: true,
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
            model_name: self.model_name.clone().or(env_cfg.model_name),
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
            gpu_memory_limit: self.gpu_memory_limit,
            max_output_bytes: self.max_output_bytes,
            spool_root: self.spool_root.clone(),
            model_need_relay: self.model_need_relay.clone(),
            cancel_flag: self.cancel_flag.clone(),
            stage_memo: self.stage_memo.clone(),
            estimated_weight_bytes: self.estimated_weight_bytes,
            project_scope: self.project_scope.clone(),
        }
    }

    /// Returns `true` when this configuration targets a multi-TE VRAM-aware LRU `cozy-llama`
    /// daemon (where `cozy-llama` keeps warm TEs resident when VRAM headroom allows and evicts
    /// oldest LRU entries automatically via `evict_lru_for_incoming` only when live free VRAM
    /// cannot fit the incoming TE, rather than the client blindly demoting the previous TE on
    /// every model switch).
    ///
    /// Explicit `shared_daemon_max_loaded == Some(1)` always enforces strict single-model
    /// residency (matching `cozy-llama --max-loaded 1`).
    pub const fn is_multi_te_lru(&self) -> bool {
        if matches!(self.shared_daemon_max_loaded, Some(1)) {
            return false;
        }
        self.shared_daemon
            || matches!(self.shared_daemon_max_vram_bytes, Some(b) if b > 0)
            || matches!(self.shared_daemon_max_loaded, Some(n) if n > 1)
    }
}

/// Extract a concise, human-readable model slug from a model ref or path
/// (e.g. `"qwen/qwen3-vl-8b-instruct@0.1.0"` -> `"qwen3-vl-8b-instruct"`).
/// Skips content-addressed hashes, adapter view hashes, and generic names.
fn short_llm_model_name(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_ver = trimmed.split('@').next().unwrap_or(trimmed).trim();
    let without_scheme = without_ver.strip_prefix("hf://").unwrap_or(without_ver);
    let short = without_scheme
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(without_scheme)
        .trim();
    let short = short
        .strip_suffix(".gguf")
        .or_else(|| short.strip_suffix(".safetensors"))
        .or_else(|| short.strip_suffix(".json"))
        .unwrap_or(short)
        .trim();
    if short.is_empty()
        || short.eq_ignore_ascii_case("default")
        || short.eq_ignore_ascii_case("model")
        || short.starts_with("sha256:")
        || (short.starts_with("view-") && short.len() > 16)
        || (short.len() >= 32 && short.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return None;
    }
    Some(short.to_owned())
}

/// Format the stage emitted before a cold/switched text-encoder load so the UI always names which
/// text-encoder model is being loaded when known (`"loading text encoder (<short_model>)"`).
fn loading_text_encoder_stage(config: &LlmClientConfig) -> String {
    let model = config
        .model_name
        .as_deref()
        .and_then(short_llm_model_name)
        .or_else(|| {
            config
                .model_snapshot
                .as_deref()
                .and_then(|p| p.to_str())
                .and_then(short_llm_model_name)
        });
    match model {
        Some(name) => format!("loading text encoder ({name})"),
        None => "loading text encoder".into(),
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
        && let Ok(store) = tensorfs::store::ReadOnlyStore::open(store_root)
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

/// Live free GPU VRAM (`3 GiB`) ensured before multimodal requests lazily attach `cozy-llama`'s
/// deferred `mmproj` (`~1.55 GiB` Qwen3-VL-32B ViT + `1 GiB` safety headroom) so it runs on GPU.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) const MMPROJ_PRE_ENCODE_HEADROOM_BYTES: u64 = 3 * 1024 * 1024 * 1024;

#[inline]
pub(crate) fn query_has_visual_inputs(query: &LlmHiddenStateQuery) -> bool {
    !query.images.is_empty()
        || query.references.iter().any(|r| matches!(r, LlmRefMedia::Image(_) | LlmRefMedia::Video(_)))
}

/// Live free VRAM target before `cozy-llama` load/encode (covering both cold/switched loads and
/// already-loaded `defer_mmproj = true` multimodal requests).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn compute_pre_llm_relief_target_bytes(
    needs_load: bool,
    has_visual_inputs: bool,
    mmproj_loaded: bool,
    stored_weight_bytes: Option<u64>,
    effective_total_vram_bytes: u64,
) -> u64 {
    let clamp_usable = |raw: u64| -> u64 {
        if effective_total_vram_bytes > 0 {
            raw.min(effective_total_vram_bytes.saturating_sub(crate::server::MIN_DRIVER_OVERHEAD_BYTES))
        } else {
            raw
        }
    };
    if needs_load {
        let Some(stored) = stored_weight_bytes.filter(|&b| b > 0) else { return 0; };
        let raw = required_llm_vram_bytes(stored, 0);
        return clamp_usable(if has_visual_inputs { raw.saturating_add(MMPROJ_PRE_ENCODE_HEADROOM_BYTES) } else { raw });
    }
    if has_visual_inputs && !mmproj_loaded { clamp_usable(MMPROJ_PRE_ENCODE_HEADROOM_BYTES) } else { 0 }
}

/// Determine whether executing `config` against `client` will require `cozy-llama` to load weights
/// onto GPU, and whether an existing differently-weighted construction in `cozy-llama` will be
/// released first.
///
/// Mirrors [`CozyLlamaClient::with_reused_client`] so an already-resident model (or a different
/// snapshot sharing identical `weights_fingerprint` and LoRA binding) is never misclassified as
/// needing a reload.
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
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
pub(crate) fn resolve_pre_llm_cuda_device(
    config_devices: &str,
    reclaim_device: i32,
) -> Option<i32> {
    if !config_devices.trim().is_empty() {
        return parse_cuda_device_ordinal(config_devices);
    }
    (reclaim_device >= 0).then_some(reclaim_device)
}

/// Compute the per-`Start` GPU VRAM cap for `cozy-llama` by subtracting the diffusion worker's
/// own live committed VRAM (`worker_committed_bytes`, excluding `cozy-llama`'s own
/// `ExternalVramKind::InProcessLlmGrant` debit so we never double-subtract) from the worker's
/// total VRAM cap (`worker_cap_bytes`).
///
/// - Returns `None` when no positive cap is configured (`None` or `Some(0)`).
/// - When a positive cap is active and `worker_committed_bytes >= cap`, returns `Some(1)`
///   (strictly non-zero 1-byte floor, NEVER `Some(0)`, because `cozy-llama` normalizes `0` to
///   uncapped `None`) so `cozy-llama` offloads 100% of layers to CPU rather than going uncapped.
pub(crate) fn compute_cozy_llama_start_gpu_memory_limit(
    worker_cap_bytes: Option<u64>,
    worker_committed_bytes: u64,
) -> Option<u64> {
    let cap = worker_cap_bytes.filter(|&b| b > 0)?;
    Some(cap.saturating_sub(worker_committed_bytes).max(1))
}

/// Resolve the live per-`Start` `gpu_memory_limit` to send to `cozy-llama` for `config`,
/// deducting the diffusion worker's own committed VRAM on `config.devices`'s CUDA ordinal from
/// `config.gpu_memory_limit` (`GV-82`).
pub(crate) fn effective_cozy_llama_start_gpu_memory_limit(
    config: &LlmClientConfig,
) -> Option<u64> {
    let cap = config.gpu_memory_limit.filter(|&b| b > 0)?;
    let worker_committed = parse_cuda_device_ordinal(&config.devices)
        .map(crate::gpu_residency::worker_committed_vram_bytes_excluding_llm)
        .unwrap_or(0);
    compute_cozy_llama_start_gpu_memory_limit(Some(cap), worker_committed)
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
    let effective_total = match config.gpu_memory_limit.filter(|&b| b > 0) {
        Some(limit) if total_vram_bytes > 0 => total_vram_bytes.min(limit),
        Some(limit) => limit,
        None => total_vram_bytes,
    };
    if let Some(stored_bytes) = estimate_config_llm_weight_bytes(config)
        && stored_bytes > 0
    {
        return required_llm_vram_bytes(stored_bytes, effective_total);
    }
    if effective_total > 0 {
        (effective_total / 2)
            .min(effective_total.saturating_sub(crate::server::MIN_DRIVER_OVERHEAD_BYTES))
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

    /// Exclusive 0-based decoder layer count cap (`max_layer`) for `cozy-llama` early exit:
    /// `30` for `[dev]` Mistral-Small-3.2 (`l_out-{9,19,29}`) and `27` for `[klein]` Qwen3
    /// (`l_out-{8,17,26}`).
    pub const fn max_layer(self) -> usize {
        match self {
            Self::Dev => FLUX2_DEV_MAX_LAYER,
            Self::Klein9B | Self::Klein4B => FLUX2_KLEIN_MAX_LAYER,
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
        strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET as usize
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
    /// When `true`, capture the last transformer block's raw pre-final-RMSNorm output
    /// (`HiddenStateTarget::LastPreNorm` -> `l_out-{n_layer - 1}`, e.g. `l_out-35` for 36-layer
    /// Qwen3-VL-8B, used by Qwen-Image 2.1 matching Diffusers `pipeline_qwenimage21.py:303-316`).
    pub pre_final_norm: bool,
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

/// The text P-H3-Image's encoder reads: for an edit of Picture 1, prefixed `"Edit <Picture 1>. "`
/// unless it already opens with it or with `"subject_definitions:"`.
pub fn ph3_encoded_prompt(prompt: &str, edit: bool) -> String {
    let lead = prompt.trim_start();
    if edit && !lead.starts_with("Edit <Picture 1>.") && !lead.starts_with("subject_definitions:") {
        format!("Edit <Picture 1>. {prompt}")
    } else {
        prompt.to_owned()
    }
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
            pre_final_norm: false,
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
            max_layer: Some(H3_QWEN3_VL_MAX_LAYER),
            images: Vec::new(),
            expected_hidden_dim,
        }
    }

    /// Build an Ideogram 4.6 dev Qwen3-VL-8B-Instruct 13-layer raw interleaved hidden-state
    /// request (`l_out-{0,3,6,9,12,15,18,21,24,27,30,33,35}`, `packing = "gemma_interleaved"`,
    /// `[S, 13 * 4096 = 53248]` BF16, `max_layer = 36` skipping final norm & `lm_head`).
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
            pre_final_norm: false,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: true,
            qwen3vl_mode: None,
            references: Vec::new(),
            pad_multiple: None,
            // Probe 1 token past `IDEOGRAM46_MAX_TEXT_TOKENS` (2048) instead of silently
            // truncating at 2048 so `ideogram_4_6_app` refuses >2048-token prompts loudly while
            // still bounding LLM KV-cache / `n_ctx` usage.
            max_length: Some(ideogram_4_6::IDEOGRAM46_MAX_TEXT_TOKENS + 1),
            drop_idx: 0,
            return_image_pad_mask: false,
            dtype: None,
            max_layer: Some(ideogram_4_6::IDEOGRAM46_QWEN3_VL_MAX_LAYER),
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
            pre_final_norm: false,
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

    /// Build a Qwen-Image 2.1 Qwen3-VL hidden-state request targeting the last decoder block's
    /// raw pre-final-RMSNorm output (`l_out-{n_layer - 1}`, `[S, 4096]` BF16, matching Diffusers
    /// `pipeline_qwenimage21.py:303-316` forward hook neutralizing `text_model.norm`), always using
    /// `Qwen3VlMode::QwenImage2` for both T2I and TI2I edits, with dynamic or explicit `drop_idx`
    /// system-prompt prefix slicing and `image_pad_mask`.
    pub fn qwen_image_2(
        prompt: impl Into<String>,
        references: Vec<LlmRefMedia>,
        drop_idx: usize,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        Self {
            prompt: prompt.into(),
            layers: Vec::new(), // empty + `pre_final_norm = true` -> `HiddenStateTarget::LastPreNorm`
            gemma4_all_layers: None,
            packing: None,
            hf_hidden_state_index: false,
            include_final_norm: false,
            pre_final_norm: true,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: true,
            qwen3vl_mode: Some(Qwen3VlMode::QwenImage2),
            references,
            pad_multiple: None,
            max_length: None,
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
            pre_final_norm: false,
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
            pre_final_norm: false,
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
            max_layer: Some(profile.max_layer()),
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
    /// Only auto-prepends `"Edit <Picture 1>. "` when `is_edit_target` is `true` (an explicit
    /// `<edit:name>` target or `upscale` run) and `references` is non-empty, unless the prompt
    /// (ignoring leading whitespace) already begins with `"Edit <Picture 1>."` or
    /// `"subject_definitions:"`. Plain non-edit `<name>` references (`is_edit_target == false`)
    /// keep the prompt verbatim.
    pub fn p_h3_image_qwen3_vl(
        prompt: impl Into<String>,
        references: Vec<LlmRefMedia>,
        is_edit_target: bool,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        let mode = if references.is_empty() {
            Qwen3VlMode::T2va
        } else {
            Qwen3VlMode::Ref2va
        };
        let mut formatted_prompt =
            ph3_encoded_prompt(&prompt.into(), is_edit_target && !references.is_empty());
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
            pre_final_norm: false,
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
            pre_final_norm: false,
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
            max_layer: Some(flux_3_klein::FLUX3_TEXT_MAX_LAYER),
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
            pre_final_norm: false,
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
            max_layer: Some(krea_2::KREA2_TEXT_MAX_LAYER),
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
            pre_final_norm: false,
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
            max_layer: Some(krea_2::KREA2_TEXT_MAX_LAYER),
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
            pre_final_norm: false,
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
        Self::moss_image_qwen35_with_pictures(prompt, Vec::new(), expected_hidden_dim)
    }

    /// Build a `moss-image` Qwen3.5-9B `FinalNorm` (`layers = []`) hidden-state request with
    /// optional inline control pictures (`Picture {n}: <__media__>` ahead of the prompt inside
    /// the user turn, which `libmtmd` expands to `<|vision_start|>…<|vision_end|>` for ai-toolkit
    /// control LoRAs / ComfyUI `TextEncodeMOSSImageEdit`).
    ///
    /// When `images` is empty, produces the exact text-only MOSS-Image prompt template
    /// `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n`.
    pub fn moss_image_qwen35_with_pictures(
        prompt: impl Into<String>,
        images: Vec<LlmRgbImage>,
        expected_hidden_dim: Option<usize>,
    ) -> Self {
        let mut heads = String::new();
        for idx in 1..=images.len() {
            heads.push_str(&format!("Picture {idx}: <__media__>"));
        }
        let raw_prompt = prompt.into();
        let clean_prompt = if images.is_empty() {
            raw_prompt
        } else {
            raw_prompt.replace("<__media__>", "")
        };
        let formatted = format!(
            "<|im_start|>user\n{heads}{clean_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        Self {
            prompt: formatted,
            layers: Vec::new(),
            gemma4_all_layers: None,
            packing: None,
            hf_hidden_state_index: false,
            include_final_norm: false,
            pre_final_norm: false,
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
            images,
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
            pre_final_norm: false,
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
            pre_final_norm: false,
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

    /// Synthetic captured layer labels used only when `LlmClientConfig::allow_synthetic_fallback`
    /// is explicitly enabled in offline unit tests.
    fn synthetic_captured_layers(&self) -> Vec<String> {
        if self.gemma4_all_layers.is_some() {
            return vec!["gemma4_ltx2_normalized".to_owned()];
        }
        if self.packing.as_deref() == Some("gemma_interleaved") {
            return vec!["gemma_interleaved".to_owned()];
        }
        if self.layers.is_empty() {
            if self.pre_final_norm {
                return vec!["last_pre_norm".to_owned()];
            }
            return vec!["result_norm".to_owned()];
        }
        let prefix = if self.hf_hidden_state_index {
            "hf-"
        } else {
            "l_out-"
        };
        let mut out: Vec<String> = self.layers.iter().map(|l| format!("{prefix}{l}")).collect();
        if self.pre_final_norm {
            out.push("last_pre_norm".to_owned());
        }
        if self.include_final_norm {
            out.push("result_norm".to_owned());
        }
        out
    }

    /// Synthetic token count used only when `LlmClientConfig::allow_synthetic_fallback` is enabled.
    fn synthetic_seq_len(&self) -> usize {
        self.pad_multiple.unwrap_or(16)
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
        if self.pre_final_norm {
            obj.insert("pre_final_norm".into(), json!(true));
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
    device: Option<i32>,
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
        }
        // wait() also returns the cached status after a successful try_wait().
        let pid = self.child.id();
        if let Err(e) = wait_for_cuda_release(pid, self.device, || self.child.wait().map(drop)) {
            tracing::warn!(pid, error = %e, "companion teardown evidence incomplete");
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
    pub resident_vram_bytes: Option<u64>,
    pub resident_weight_bytes: u64,
    pub loaded_constructions: u64,
    pub host_rss_bytes: Option<u64>,
    pub peak_host_rss_bytes: Option<u64>,
    pub device: Option<i32>,
}

impl LlmMemorySnapshot {
    /// Decode an [`LlmMemorySnapshot`] from an optional `executor_api::Frame::memory` JSON map.
    /// Returns `None` when `memory` is absent or carries neither allocator nor residency fields.
    pub fn from_frame_memory(memory: Option<&serde_json::Map<String, Value>>) -> Option<Self> {
        let map = memory?;
        if map.is_empty() {
            return None;
        }
        let parsed: Self = serde_json::from_value(Value::Object(map.clone())).ok()?;
        if parsed.allocator.is_none()
            && parsed.vram_live_bytes.is_none()
            && parsed.resident_vram_bytes.is_none()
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
    /// bridge and residency table.
    ///
    /// Uses positive GPU allocator telemetry (`vram_live_bytes` / `allocator.live_bytes` > 0)
    /// directly for CUDA Varena charges so partial-offload models (`12 GiB` GPU + `18 GiB` CPU =
    /// `30 GiB` total weights) charge `12 GiB` rather than `30 GiB`.
    ///
    /// Falls back to GPU residency estimates (`resident_vram_bytes`, or legacy
    /// `resident_weight_bytes` when `resident_vram_bytes` is absent) ONLY when positive GPU
    /// allocator telemetry is unavailable (e.g. Metal / non-`varena` builds where
    /// `AllocatorBridge::live_bytes` is `0` while GPU weights remain resident, or legacy snapshots
    /// without allocator telemetry).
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
        if let Some(live) = alloc_live
            && live > 0
        {
            return Some(live);
        }
        let gpu_resident_fallback =
            if self.loaded_constructions > 0 && self.device.is_none_or(|d| d >= 0) {
                self.resident_vram_bytes.unwrap_or(self.resident_weight_bytes)
            } else {
                0
            };
        if gpu_resident_fallback > 0 {
            Some(gpu_resident_fallback)
        } else {
            alloc_live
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
    /// Hard GPU VRAM cap (bytes) propagated in `Command::Start.gpu_memory_limit` (`GV-82`).
    gpu_memory_limit: Option<u64>,
    max_output_bytes: u64,
    spool_root: Option<PathBuf>,
    started: bool,
    loaded: bool,
    /// Tracks whether this loaded construction has already served a visual request (initializing
    /// deferred `mmproj` on `cozy-llama`), reset on unload/reload/cap change.
    mmproj_loaded: bool,
    loaded_snapshot: Option<PathBuf>,
    loaded_store: Option<PathBuf>,
    loaded_component: Option<String>,
    loaded_lora_snapshot: Option<PathBuf>,
    loaded_lora_store: Option<PathBuf>,
    loaded_lora_component: Option<String>,
    loaded_weights_fingerprint: Option<String>,
    /// VRAM bytes reported by `cozy-llama` (authoritative GPU allocator telemetry when positive,
    /// falling back to `Load.facts` only when allocator telemetry is unavailable), reset to `0` on
    /// `unload_to_ram()`. Used together with [`Self::last_memory_snapshot`] for 1:1 authoritative
    /// accounting across Docker PID namespaces, WSL2, Windows, macOS, and Linux.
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
    /// available (never inflating positive GPU allocator telemetry with full-model CPU+GPU
    /// `filled_bytes` on partial-offload loads).
    pub fn loaded_vram_bytes(&self) -> u64 {
        if let Some(rpc_vram) = self
            .last_memory_snapshot
            .as_ref()
            .and_then(LlmMemorySnapshot::authoritative_vram_bytes)
        {
            return rpc_vram;
        }
        if self.loaded {
            self.loaded_vram_bytes
        } else {
            0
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
        if self.gpu_memory_limit != effective_cozy_llama_start_gpu_memory_limit(config) {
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
        self.mmproj_loaded = false;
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

    /// Synchronously release `constructions` (or `"*"`) via `Command::Release` + `Command::Hello`,
    /// dropping both GPU weights and `PinnedGgufHostCache` host RAM.
    pub fn release_constructions_with_snapshot(&mut self, constructions: &[String]) -> Result<Option<LlmMemorySnapshot>> {
        if !self.started || constructions.is_empty() { return Ok(self.last_memory_snapshot.clone()); }
        write_frame(&mut self.stream, &Command::Release(Release { constructions: constructions.to_vec() }))
            .map_err(|e| Error::TextEncoder(format!("failed to send cozy-llama Release: {e}")))?;
        let snapshot = self.query_memory_snapshot()?;
        if constructions.iter().any(|c| c == "*" || c == &self.construction) {
            (self.loaded, self.mmproj_loaded, self.loaded_vram_bytes) = (false, false, 0);
            (self.loaded_snapshot, self.loaded_store, self.loaded_component) = (None, None, None);
            (self.loaded_lora_snapshot, self.loaded_lora_store, self.loaded_lora_component) = (None, None, None);
            self.loaded_weights_fingerprint = None;
        }
        Ok(snapshot)
    }

    /// Synchronously demote a single loaded construction from GPU VRAM to host RAM via
    /// `Command::Map(Level::Ram)` before loading a replacement model on a single-slot daemon.
    ///
    /// Unlike `Command::Release` (which permanently drops both GPU weights AND
    /// `PinnedGgufHostCache`), `Map(Level::Ram)` frees 100% of GPU VRAM while preserving
    /// `cozy-llama`'s page-locked host-RAM weight cache so PE<->TE swaps reload over PCIe in
    /// ~2–3 s instead of hitting disk mmap or cold CPU transcoding.
    fn demote_construction_to_ram(&mut self, construction: &str) -> Result<()> {
        let reply = self.send_and_recv(&Command::Map(Map {
            construction: construction.to_owned(),
            level: Level::Ram,
            ..Default::default()
        }))?;
        if !reply.ok && reply.code != "construction_not_loaded" {
            return Err(Error::TextEncoder(format!(
                "cozy-llama Map(Level::Ram) refused for `{construction}`: {} ({})",
                reply.code, reply.detail
            )));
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
            )
            .with_gpu_memory_limit(effective_cozy_llama_start_gpu_memory_limit(config));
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
        )
        .with_gpu_memory_limit(effective_cozy_llama_start_gpu_memory_limit(config));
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

    /// Connect to a shared `cozy-llama` IPC endpoint and release `constructions` (GPU + host RAM).
    pub fn release_endpoint_constructions_with_snapshot(endpoint: &Path, devices: &str, constructions: &[String]) -> Result<Option<LlmMemorySnapshot>> {
        let stream = connect_local_stream(endpoint).map_err(Error::Io)?;
        let mut client = Self::from_stream_with_devices(stream, devices.to_owned(), String::new(), DEFAULT_LLM_MAX_OUTPUT_BYTES, None);
        client.endpoint_path = Some(endpoint.to_path_buf());
        client.handshake_inner(None, None, None, None)?;
        client.release_constructions_with_snapshot(constructions)
    }

    /// Non-spawning probe for an already-running shared `cozy-llama` daemon listening at
    /// `endpoint`: dials the local socket and performs only a zero-side-effect `Command::Hello`
    /// round-trip (never spawns, never sends `Start` or `Load`), returning `(daemon_pid, snapshot)`
    /// when a live daemon responds with a non-zero PID.
    ///
    /// Applies a bounded socket read/write timeout (`SHARED_DAEMON_PROBE_TIMEOUT`) so a busy or
    /// wedged shared daemon holding its lock during a load/invoke can never stall VRAM relief.
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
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
    /// Ensure `cache` holds a live `CozyLlamaClient` with `config`'s model weights loaded (without
    /// issuing any inference/encoding RPC).
    pub fn ensure_loaded_cached(
        cache: &mut Option<Self>,
        config: &LlmClientConfig,
    ) -> Result<()> {
        Self::with_reused_client(cache, config, "load_text_encoder", |_| Ok(()))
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
        let desired_gpu_limit = effective_cozy_llama_start_gpu_memory_limit(config);
        let device_changed = cache
            .as_ref()
            .is_some_and(|c| !config.devices.is_empty() && c.devices != config.devices);
        if device_changed {
            *cache = None;
        }
        if let Some(client) = cache.as_mut()
            && client.gpu_memory_limit != desired_gpu_limit
        {
            client.model_need_fetcher = config.model_need_relay.0.clone();
            client.cancel_flag = config.cancel_flag.0.clone();
            match client.apply_gpu_memory_limit(desired_gpu_limit) {
                Ok(()) => {}
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(Error::Io(_)) => {
                    *cache = None;
                }
                Err(err) => return Err(err),
            }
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
                let old_mmproj_loaded = client.mmproj_loaded;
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
                if !same_weights {
                    client.mmproj_loaded = false;
                }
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
                                client.mmproj_loaded = old_mmproj_loaded;
                            } else {
                                client.mmproj_loaded = false;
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
pub(crate) const SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES: u64 = 1536 * 1024 * 1024;

/// Authoritative 1:1 soft-unload verifier:
/// - On bare-metal where per-PID NVML observes `after_nvml > SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES`,
///   immediately returns `false` so un-tracked CUDA/ggml leaks outside `AllocatorBridge` are never
///   masked.
/// - Otherwise relies strictly on `cozy-llama`'s direct RPC [`LlmMemorySnapshot`]
///   (`AllocatorBridge::snapshot()` + `loaded_constructions == 0`), which is 100% accurate inside
///   Docker PID namespaces (where `after_nvml` is `None`), WSL2, Windows, macOS Metal, and Linux.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(crate) fn soft_unload_verified_freed_with_rpc(
    rpc_snapshot: Option<&LlmMemorySnapshot>,
    after_nvml: Option<u64>,
) -> bool {
    if after_nvml.is_some_and(|after| after > SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES) {
        return false;
    }
    rpc_snapshot
        .and_then(|snap| snap.verified_unloaded(SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES))
        .unwrap_or(false)
}

/// Resolve `cozy-llama`'s own VRAM footprint using authoritative RPC memory snapshots, per-PID
/// NVML (when available on bare metal, so un-tracked driver leaks are never under-counted), and
/// tracked `Load.facts` bytes while a construction is loaded.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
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
    nvml_pid_bytes.unwrap_or(tracked_if_loaded)
}

/// Compute freed VRAM bytes after reclaiming a detached shared `cozy-llama` daemon.
///
/// Only trusts the pre-termination `after_rpc` snapshot when `!terminated`; if the daemon had to
/// be terminated via `terminate_shared_daemon_pid`, falls back to NVML / free-VRAM delta or
/// `before_shared_bytes` instead of returning `0` from the stale pre-kill RPC snapshot.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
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

/// Safely terminate a detached shared `cozy-llama` process by PID via race-free
/// [`platform::process::Exact`] (`pidfd` on Linux, process `HANDLE` on Windows) so a recycled PID
/// or sibling GPU daemon can never be killed, and unlink its stale IPC socket only under
/// `SharedDaemonSpawnLock` after confirming no live daemon is listening (`cr-378` RT-11).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn terminate_shared_daemon_pid(pid: u32, endpoint: Option<&Path>) -> bool {
    if pid == 0 || pid == std::process::id() {
        return false;
    }
    let Ok(birth) = platform::process::Birth::of(pid) else {
        return false;
    };
    let Ok(Some(exact)) = platform::process::Exact::open(&birth) else {
        return false;
    };
    // Acquire BEFORE signalling. Once the socket disappears, an unlocked
    // contender would otherwise start the replacement during process exit.
    let _lock = match endpoint {
        // Reclaim can also run inside startup itself. Never block a reclaim
        // callback on its own startup lock or signal an unowned generation.
        Some(ep) => match SharedDaemonSpawnLock::acquire(&ep.with_extension("lock"), Some(Duration::ZERO)) {
            Ok(lock) => Some(lock),
            Err(_) => return false,
        },
        None => None,
    };
    #[cfg(target_os = "linux")]
    {
        let proc_dir = PathBuf::from(format!("/proc/{pid}"));
        let Ok(comm) = fs::read_to_string(proc_dir.join("comm")) else {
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
            use std::os::unix::ffi::OsStrExt;
            let mut args = cmdline_bytes.split(|b| *b == 0);
            if !args.any(|a| a == b"--listen")
                || args.next() != Some(ep.as_os_str().as_bytes())
            {
                return false;
            }
        }
        // Re-check birth after inspecting `/proc/{pid}` so `exact` is proven to pin the exact
        // `cozy-llama` process we just verified.
        if birth.ended().unwrap_or(true) {
            return false;
        }
        if let Some(ep) = endpoint && record_daemon(ep, &birth).is_err() {
            return false;
        }
        if exact.kill().is_err() {
            return false;
        }
        if exact.wait().is_err() {
            return false;
        }
        if let Some(ep) = endpoint && connect_local_stream(ep).is_err() {
            let _ = fs::remove_file(ep);
        }
        true
    }
    #[cfg(windows)]
    {
        let _ = endpoint;
        let Ok(exe_path) = exact.executable() else {
            return false;
        };
        let Some(file_name) = exe_path.file_name().and_then(|n| n.to_str()) else {
            return false;
        };
        let lower = file_name.to_ascii_lowercase();
        if !lower.starts_with("cozy-llama") && !lower.starts_with("cozy-llm") {
            return false;
        }
        if exact.kill().is_err() {
            return false;
        }
        exact.wait().is_ok()
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = (exact, endpoint);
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
    /// Drop speculative prewarm slabs and idle host-RAM siblings in LRU order until `should_stop()`.
    fn evict_idle_host_ram_siblings_until(&self, _should_stop: &dyn Fn() -> bool) -> usize { 0 }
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

/// Max unpinned incoming-VMM shortfall (`6 GiB`) Tier 3 still evicts on a low-RAM host when
/// doing so closes the gap to full GPU offload (`effective_free + unpinned >= needed`).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) const SMALL_FULL_OFFLOAD_SHORTFALL_MAX_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// Minimum host/cgroup RAM headroom (`2 GiB`, matching `executor_api::admit_llm_offload`'s floor).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) const MIN_LLM_LOAD_HOST_RAM_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Host/cgroup RAM bytes `executor_api::admit_llm_offload` requires for CPU offload (`cpu + max(cpu/4, 2 GiB)`).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
#[inline]
pub(crate) fn required_cpu_offload_host_ram_bytes(effective_free_bytes: u64, needed_llm_bytes: u64) -> u64 {
    let cpu = needed_llm_bytes.saturating_sub(effective_free_bytes);
    if cpu == 0 { 0 } else { cpu.saturating_add((cpu / 4).max(MIN_LLM_LOAD_HOST_RAM_HEADROOM_BYTES)) }
}

/// Host/cgroup RAM headroom required before `cozy-llama` loads (`>= 2 GiB` floor + any CPU offload).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
#[inline]
pub(crate) fn required_host_ram_for_llm_load_bytes(effective_free_bytes: u64, raw_needed_llm_bytes: u64) -> u64 {
    if raw_needed_llm_bytes == 0 { 0 } else {
        required_cpu_offload_host_ram_bytes(effective_free_bytes, raw_needed_llm_bytes)
            .max(MIN_LLM_LOAD_HOST_RAM_HEADROOM_BYTES)
    }
}

/// Whether Tier-3 VMM eviction may D2H-capture into pinned host RAM without starving `cozy-llama`.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
#[inline]
pub(crate) fn should_capture_vmm_to_host_during_pre_llm_relief(
    pinned_backing_available: bool, shortfall_bytes: u64, min_post_relief_host_ram_bytes: u64, available_host_ram_bytes: Option<u64>,
) -> bool {
    pinned_backing_available && available_host_ram_bytes.is_none_or(|a| a >= shortfall_bytes.saturating_add(min_post_relief_host_ram_bytes))
}

/// Request-aware Tier-3 gate: preserves [`should_demote_incoming_vmm_for_llm`] while allowing
/// multimodal queries, modest `<= 6 GiB` shortfalls, and low-host-RAM containers where CPU
/// offload would fail `executor_api::admit_llm_offload`.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
#[inline]
pub(crate) fn should_demote_incoming_vmm_for_llm_request(
    effective_free_bytes: u64,
    needed_llm_bytes: u64,
    unpinned_incoming_vmm_bytes: u64,
    pinned_backing_available: bool,
    has_visual_inputs: bool,
    available_host_ram_bytes: Option<u64>,
) -> bool {
    if should_demote_incoming_vmm_for_llm(
        effective_free_bytes,
        needed_llm_bytes,
        unpinned_incoming_vmm_bytes,
        pinned_backing_available,
    ) || (has_visual_inputs && effective_free_bytes < needed_llm_bytes)
        || (effective_free_bytes < needed_llm_bytes
            && available_host_ram_bytes.is_some_and(|a| required_cpu_offload_host_ram_bytes(effective_free_bytes, needed_llm_bytes) > a))
    {
        return true;
    }
    let shortfall = needed_llm_bytes.saturating_sub(effective_free_bytes);
    shortfall > 0
        && shortfall <= SMALL_FULL_OFFLOAD_SHORTFALL_MAX_BYTES
        && effective_free_bytes.saturating_add(unpinned_incoming_vmm_bytes) >= needed_llm_bytes
}

#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PreLlmHostRamReliefStats {
    pub avail_before_bytes: u64, pub avail_after_bytes: u64,
    pub pinned_slabs_freed_bytes: u64, pub baked_overlay_host_freed_bytes: u64, pub host_siblings_evicted: usize,
}

/// Reclaim clean host-RAM weight caches (pinned slabs -> baked overlay host -> idle HostRam siblings)
/// when live host/cgroup RAM is below `required_host_ram_bytes`, stopping once headroom is met.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn relieve_host_ram_for_llm_load_with(
    required_host_ram_bytes: u64, query_avail: impl Fn() -> Option<u64>,
    mut evict_pinned_slabs: impl FnMut(u64) -> u64, mut release_baked_overlay_host: impl FnMut(u64) -> u64,
    mut evict_host_siblings: impl FnMut(&dyn Fn() -> bool) -> usize,
) -> PreLlmHostRamReliefStats {
    let mut stats = PreLlmHostRamReliefStats::default();
    let Some(avail0) = query_avail() else { return stats; };
    (stats.avail_before_bytes, stats.avail_after_bytes) = (avail0, avail0);
    if required_host_ram_bytes == 0 || avail0 >= required_host_ram_bytes { return stats; }

    stats.pinned_slabs_freed_bytes = evict_pinned_slabs(required_host_ram_bytes.saturating_sub(avail0));
    if let Some(a) = query_avail() { stats.avail_after_bytes = a; if a >= required_host_ram_bytes { return stats; } }
    stats.baked_overlay_host_freed_bytes = release_baked_overlay_host(required_host_ram_bytes.saturating_sub(stats.avail_after_bytes));
    if let Some(a) = query_avail() { stats.avail_after_bytes = a; if a >= required_host_ram_bytes { return stats; } }
    let should_stop = || query_avail().is_some_and(|a| a >= required_host_ram_bytes);
    stats.host_siblings_evicted = evict_host_siblings(&should_stop);
    if let Some(a) = query_avail() { stats.avail_after_bytes = a; if a >= required_host_ram_bytes { return stats; } }
    if stats.host_siblings_evicted > 0 {
        let rem = required_host_ram_bytes.saturating_sub(stats.avail_after_bytes);
        stats.pinned_slabs_freed_bytes = stats.pinned_slabs_freed_bytes.saturating_add(evict_pinned_slabs(rem));
        if let Some(a) = query_avail() { stats.avail_after_bytes = a; }
    }
    stats
}

/// Execute the ordered 4-tier pre-LLM VRAM relief ladder when live free VRAM (plus any VRAM
/// `cozy-llama` is guaranteed to release when replacing a different loaded construction) is below
/// `needed_llm_bytes`:
/// 1. Trim incoming ephemera + registered ephemeral pools (`0` weight demotion).
/// 2. Demote idle sibling GPU models to host RAM in LRU order (stopping early once sufficient).
/// 3. Demote ONLY the exact remaining shortfall of the incoming construction's own VMM weight
///    pages to host RAM (`reclaim_own_vmm_weights_deficit`, preserving exact VA reservations,
///    host-RAM backing, early blocks, and captured CUDA graphs) — gated by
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
    mut demote_incoming_vmm: impl FnMut(u64) -> u64,
    mut reclaim_device_idle: impl FnMut(u64) -> u64,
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
    let effective_free_after_t2 = free_after_t2.saturating_add(will_release_llm_bytes);
    if !allow_incoming_vmm_eviction(effective_free_after_t2) {
        return stats;
    }

    // Tier 3: Deficit-sized eviction of incoming construction's own VMM weight pages -> Host RAM
    // (passing exact remaining shortfall after guaranteed LLM release credits so warm early blocks
    // stay resident instead of wiping all regions).
    stats.tiers_executed = 3;
    let shortfall_bytes = needed_llm_bytes.saturating_sub(effective_free_after_t2);
    stats.incoming_vmm_freed_bytes = demote_incoming_vmm(shortfall_bytes);
    if let Some(f) = query_free() {
        stats.free_after_bytes = f;
        if has_enough(f) {
            return stats;
        }
    }

    // Tier 4: Shortfall-bounded device-wide `varena` reclaim (never `usize::MAX`).
    stats.tiers_executed = 4;
    let remaining_shortfall =
        needed_llm_bytes.saturating_sub(stats.free_after_bytes.saturating_add(will_release_llm_bytes));
    stats.device_idle_freed_bytes = reclaim_device_idle(remaining_shortfall);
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
    demote_incoming_vmm: impl FnMut(u64) -> u64,
    reclaim_device_idle: impl FnMut(u64) -> u64,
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

/// Default multi-TE slot ceiling for a shared `cozy-llama --multi-client` daemon when a VRAM cap is set.
pub(crate) const MULTI_TE_DEFAULT_MAX_LOADED: usize = 8;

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
    /// Persistent fallback [`PreLlmVramHost`] wired onto every per-GPU cache owned by `WorkerState`.
    pub(crate) default_pre_llm_vram_host: Arc<Mutex<Option<Arc<dyn PreLlmVramHost>>>>,
    /// Optional process-wide pipelined `PreEncodeText` cache.
    pub(crate) pre_encode_cache: Arc<Mutex<Option<Arc<crate::pre_encode::PreEncodeCache>>>>,
    /// Scoped pre-invoke flag instructing `LlmSidecarVramDonor` (`varena` Rung 4 `LastResort` hook)
    /// to preserve a warm matching text encoder that `server.rs` explicitly determined fits alongside
    /// the incoming construction.
    pub(crate) preserve_matching_te: Arc<AtomicBool>,
}

/// RAII guard preserving a matching warm text encoder inside `LlmSidecarVramDonor` while held.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
pub(crate) struct PreserveMatchingTeGuard {
    flag: Arc<AtomicBool>,
    prev: bool,
}

impl Drop for PreserveMatchingTeGuard {
    fn drop(&mut self) {
        self.flag.store(self.prev, Ordering::Release);
    }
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
            pre_encode_cache: Arc::new(Mutex::new(None)),
            preserve_matching_te: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Scoped RAII guard controlling whether `LlmSidecarVramDonor` (`varena` Rung 4 `LastResort`
    /// hook) preserves a matching warm text encoder during pre-invoke `ensure_free_vram`.
    #[cfg_attr(
        not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
        allow(dead_code)
    )]
    pub(crate) fn preserve_matching_te_guard(&self, preserve: bool) -> PreserveMatchingTeGuard {
        let prev = self.preserve_matching_te.swap(preserve, Ordering::AcqRel);
        PreserveMatchingTeGuard {
            flag: Arc::clone(&self.preserve_matching_te),
            prev,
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

    /// Attach or detach the worker's pipelined [`crate::pre_encode::PreEncodeCache`].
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

    /// Record an authoritative [`LlmMemorySnapshot`] received over RPC from `cozy-llama`
    /// and immediately reconcile `varena`'s `ExternalVramKind::InProcessLlmGrant` charge.
    pub fn record_memory_snapshot(&self, snapshot: Option<LlmMemorySnapshot>) {
        let residual_vram = if let Some(ref snap) = snapshot {
            let vram = snap.authoritative_vram_bytes().unwrap_or(0);
            self.loaded_vram_bytes.store(vram, Ordering::Release);
            let rss = snap.authoritative_host_ram_bytes();
            if rss > 0 || snap.loaded_constructions == 0 {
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
            vram
        } else {
            self.loaded_vram_bytes.store(0, Ordering::Release);
            self.live_host_ram_bytes.store(0, Ordering::Release);
            self.warm_resident_tes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            0
        };
        #[cfg(feature = "cuda")]
        let snap_dev = snapshot.as_ref().and_then(|s| s.device).filter(|&d| d >= 0);
        *self
            .last_memory_snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = snapshot;
        #[cfg(feature = "cuda")]
        {
            let dev = snap_dev.unwrap_or_else(|| self.reclaim_device.load(Ordering::Acquire));
            if dev >= 0
                && let Some(mgr) = varena::GpuMemoryManager::get(dev)
            {
                let _ = crate::gpu_residency::reconcile_varena_external_llm_charge(
                    &mgr,
                    residual_vram,
                );
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = residual_vram;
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
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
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
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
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
        let _ = self
            .reclaim_device
            .compare_exchange(-1, device, Ordering::AcqRel, Ordering::Acquire);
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
        let already_empty_in_container = tracked_te_bytes == 0 && after_nvml.is_none();
        let mut terminated = false;
        if (!soft_ok
            || (!already_empty_in_container
                && !soft_unload_verified_freed_with_rpc(
                    after_rpc.as_ref(),
                    after_nvml,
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

    /// Release `constructions` (or `"*"`) on any idle cached or detached shared `cozy-llama`
    /// daemon, dropping both GPU weights and `PinnedGgufHostCache` host RAM.
    ///
    /// Residency is zeroed only from the daemon's confirming snapshot, or when a failed private
    /// child is dropped (which ends it). A failed RPC to a shared daemon keeps the last snapshot
    /// and the daemon target, since the daemon still holds its weights, and returns the error.
    pub fn release_idle_constructions(&self, device: i32, constructions: &[String]) -> Result<()> {
        if constructions.is_empty() || self.in_flight.load(Ordering::Acquire) > 0 {
            return Ok(());
        }
        let taken = {
            let mut g = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            if self.in_flight.load(Ordering::Acquire) > 0 {
                return Ok(());
            }
            let t = g.take();
            if t.is_some() {
                self.child_pid.store(0, Ordering::Release);
            }
            t
        };
        if let Some(mut client) = taken {
            let pid = client.daemon_pid().unwrap_or(0);
            match client.release_constructions_with_snapshot(constructions) {
                Ok(snap) => {
                    self.record_memory_snapshot(snap);
                    let drop_outside = {
                        let mut r = self.slot.lock().unwrap_or_else(|e| e.into_inner());
                        if self.in_flight.load(Ordering::Acquire) == 0 && r.is_none() {
                            self.child_pid.store(pid, Ordering::Release);
                            self.loaded_vram_bytes
                                .store(client.loaded_vram_bytes(), Ordering::Release);
                            *r = Some(client);
                            None
                        } else {
                            Some(client)
                        }
                    };
                    drop(drop_outside);
                }
                Err(err) => {
                    let is_private = !client.is_shared_daemon();
                    Self::record_shared_daemon(&self.shared_daemon, Some(&client));
                    drop(client);
                    if is_private {
                        self.record_memory_snapshot(None);
                    }
                    return Err(err);
                }
            }
            return Ok(());
        }
        if device >= 0
            && let Some((ep, _)) = self.shared_daemon_target()
            && self.in_flight.load(Ordering::Acquire) == 0
        {
            let snap = CozyLlamaClient::release_endpoint_constructions_with_snapshot(
                &ep,
                &format!("cuda:{device}"),
                constructions,
            )?;
            self.record_memory_snapshot(snap);
        }
        Ok(())
    }

    pub fn is_in_flight(&self) -> bool {
        self.in_flight.load(Ordering::Acquire) > 0
    }

    pub(crate) fn shared_daemon_target(&self) -> Option<(PathBuf, u32)> {
        self.shared_daemon
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Report live GPU VRAM bytes held by an idle `cozy-llama` child or shared multi-client daemon
    /// that `on_release` / `LlmSidecarVramDonor` can immediately reclaim (`cl-1443`).
    ///
    /// Returns `0` while any text-encoding RPC is in flight or when the last RPC snapshot already
    /// confirmed zero live model weights (and NVML shows `<= SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES`).
    pub fn idle_reclaimable_vram_bytes(&self, probe: impl Fn(u32) -> Option<u64>) -> u64 {
        if self.in_flight.load(Ordering::Acquire) > 0
            || self.preserve_matching_te.load(Ordering::Acquire)
        {
            return 0;
        }
        let direct_pid = self.child_pid.load(Ordering::Acquire);
        let (pid, detached_shared) = if direct_pid != 0 {
            (direct_pid, false)
        } else if let Some((_, spid)) = self.shared_daemon_target() {
            (spid, true)
        } else {
            return 0;
        };
        if pid == 0 {
            return 0;
        }
        let rpc_bytes = self
            .last_memory_snapshot()
            .and_then(|s| s.authoritative_vram_bytes());
        let probed = probe(pid);
        if rpc_bytes == Some(0)
            && probed.is_none_or(|b| b <= SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES)
        {
            return 0;
        }
        match probed {
            // `None` or `Some(0)`: `varena::nvml_process_used_bytes` returns `Some(0)` whenever a
            // container-namespaced PID is absent from host-PID NVML (`varena/src/backend.rs:367`).
            // Verify liveness before falling back to authoritative RPC / tracked weight bytes.
            None | Some(0) => {
                if detached_shared {
                    #[cfg(unix)]
                    {
                        let exists = self
                            .shared_daemon_target()
                            .is_some_and(|(ep, _)| ep.exists());
                        if !exists {
                            return 0;
                        }
                    }
                }
                rpc_bytes.unwrap_or_else(|| self.loaded_vram_bytes.load(Ordering::Acquire))
            }
            Some(bytes) => {
                if bytes <= SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES {
                    // Warm idle CUDA context residual only; soft-unload frees 0 bytes and
                    // `reclaim_idle_if_above(SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES)` will not kill it.
                    0
                } else if let Some(rpc) = rpc_bytes
                    && rpc > 0
                    && bytes.saturating_sub(rpc) <= SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES
                {
                    // `bytes` is just our known RPC weight bytes + warm CUDA context residual;
                    // soft-unload frees `rpc` bytes while leaving the warm context.
                    rpc.min(bytes)
                } else {
                    // Either no RPC snapshot or a sibling reloaded the shared daemon above our
                    // stale RPC snapshot: full bare-metal NVML footprint is reclaimable.
                    bytes
                }
            }
        }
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
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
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
    pub fn with_checked_out_for<T>(&self, config: &LlmClientConfig, f: impl FnOnce(&mut Option<CozyLlamaClient>) -> T) -> T {
        self.with_checked_out_for_visual(config, false, f)
    }

    /// Variant of [`Self::with_checked_out_for`] signaling visual inputs needing GPU `mmproj` headroom.
    pub fn with_checked_out_for_visual<T>(&self, config: &LlmClientConfig, has_visual_inputs: bool, f: impl FnOnce(&mut Option<CozyLlamaClient>) -> T) -> T {
        let mut guard = self.checkout();
        guard.multi_te_max_loaded = if config.is_multi_te_lru() {
            config
                .shared_daemon_max_loaded
                .filter(|&n| n > 0)
                .unwrap_or(MULTI_TE_DEFAULT_MAX_LOADED)
        } else {
            1
        };
        self.ensure_vram_for_llm_load_inner(guard.as_mut().as_ref(), config, has_visual_inputs);
        f(guard.as_mut())
    }

    pub fn with_checked_out_routed<T>(&self, config: &LlmClientConfig, f: impl FnOnce(&mut Option<CozyLlamaClient>, &LlmClientConfig) -> T) -> T {
        self.with_checked_out_for_visual(config, false, |slot| f(slot, config))
    }

    pub fn with_checked_out_routed_visual<T>(&self, config: &LlmClientConfig, has_visual_inputs: bool, f: impl FnOnce(&mut Option<CozyLlamaClient>, &LlmClientConfig) -> T) -> T {
        self.with_checked_out_for_visual(config, has_visual_inputs, |slot| f(slot, config))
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
        self.extract_hidden_states_routed_with_stage(config, query, |_| {})
    }

    /// Extract BF16 hidden states via `PreEncodeCache` or a single routed `with_checked_out_routed`
    /// checkout, emitting `"loading text encoder"` before any cold/switched `Command::Load` and
    /// `"encoding prompt"` before encoding so `LlmClientCheckout::drop` never reclaims the loaded
    /// text encoder before encoding runs.
    pub fn extract_hidden_states_routed_with_stage(
        &self,
        config: &LlmClientConfig,
        query: &LlmHiddenStateQuery,
        mut emit: impl FnMut(&str),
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
                    emit("encoding prompt");
                    return Ok(hs);
                }
                crate::pre_encode::PreEncodeTakeOutcome::Cancelled => {
                    return Err(Error::Cancelled);
                }
                crate::pre_encode::PreEncodeTakeOutcome::Miss => {}
            }
        }
        let memo_pending = if let Some(memo) = config.stage_memo.0.as_ref() {
            let (hit, pending) = memo.lookup_or_claim_bf16(config, query);
            if let Some(hs) = hit {
                crate::stage_memo::check_memo_hidden_dim(&hs, query.expected_hidden_dim)?;
                emit("encoding prompt");
                return Ok(hs);
            }
            Some(pending)
        } else {
            None
        };
        let hs = self.with_checked_out_routed_visual(config, query_has_visual_inputs(query), |c, cfg| {
            if client_needs_gpu_load(c.as_ref(), cfg).0 {
                let stage = loading_text_encoder_stage(cfg);
                emit(&stage);
                CozyLlamaClient::ensure_loaded_cached(c, cfg)?;
            }
            emit("encoding prompt");
            CozyLlamaClient::extract_reusing(c, cfg, query)
        })?;
        if let Some(pending) = memo_pending {
            pending.commit_bf16(&hs);
        }
        Ok(hs)
    }

    /// Ensure GPU VRAM has room for `config` (and for deferred `mmproj` initialization on
    /// multimodal queries) before `cozy-llama` loads or encodes. No-op when:
    /// - the requested model is already loaded and no deferred `mmproj` headroom is required,
    /// - `live_free + will_release_old_llm >= needed_llm_bytes`, or
    /// - running on CPU / non-CUDA builds.
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    fn ensure_vram_for_llm_load_inner(
        &self,
        cached_client: Option<&CozyLlamaClient>,
        config: &LlmClientConfig,
        has_visual_inputs: bool,
    ) {
        let (needs_load, will_release_old) = client_needs_gpu_load(cached_client, config);
        let mmproj_loaded = cached_client.is_some_and(|c| c.mmproj_loaded);
        if !needs_load && !(has_visual_inputs && !mmproj_loaded) {
            return;
        }
        let Some(dev) =
            resolve_pre_llm_cuda_device(&config.devices, self.reclaim_device.load(Ordering::Acquire))
        else {
            return;
        };
        let stored_bytes = needs_load.then(|| estimate_config_llm_weight_bytes(config)).flatten();
        let mut total_vram = self.vram_budget_bytes.load(Ordering::Acquire);
        if total_vram == 0 { total_vram = varena::query_nvml_total_bytes(dev).unwrap_or(0); }
        let effective_vram = match config.gpu_memory_limit.filter(|&b| b > 0) {
            Some(limit) if total_vram > 0 => total_vram.min(limit),
            Some(limit) => limit,
            None => total_vram,
        };
        let raw_needed_llm_bytes = compute_pre_llm_relief_target_bytes(needs_load, has_visual_inputs, mmproj_loaded, stored_bytes, 0);
        let needed_llm_bytes = compute_pre_llm_relief_target_bytes(needs_load, has_visual_inputs, mmproj_loaded, stored_bytes, effective_vram);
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
        let will_release_llm_bytes = if !needs_load {
            0
        } else if will_release_old {
            releasable_llm_vram_credit_bytes(true, dev, llm_rpc_snap.as_ref(), llm_nvml)
        } else if config.is_multi_te_lru()
            && cached_client.is_some_and(CozyLlamaClient::is_shared_daemon)
        {
            let resident_credit =
                releasable_llm_vram_credit_bytes(true, dev, llm_rpc_snap.as_ref(), llm_nvml);
            let lru_vram_ceiling = config
                .shared_daemon_max_vram_bytes
                .filter(|&b| b > 0)
                .or_else(|| (effective_vram > 0).then_some(effective_vram));
            multi_te_expected_lru_eviction_credit(
                resident_credit,
                needed_llm_bytes,
                lru_vram_ceiling,
            )
        } else {
            0
        };

        let cuda_reclaimer = crate::gpu_residency::CudaDeviceVramReclaimer::new(dev);
        let query_free = || cuda_reclaimer.query_free_bytes();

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
        let pinned_backing_available =
            crate::gpu_residency::pinned_host_backing_available_for_vmm(
                total_incoming_vmm_bytes,
                unpinned_incoming_vmm_bytes,
            );

        let query_avail_host_ram = crate::gpu_residency::available_host_ram_bytes;
        let min_post_relief_host_ram =
            required_host_ram_for_llm_load_bytes(needed_llm_bytes, raw_needed_llm_bytes);

        let stats = relieve_vram_for_llm_load_gated(
            needed_llm_bytes,
            will_release_llm_bytes,
            &query_free,
            || {
                cuda_reclaimer
                    .reclaim_cuda_ephemera_for_llm_load(&incoming_engines, vram_host.as_ref())
            },
            |should_stop| match vram_host {
                Some(ref host) => host.demote_idle_siblings_until(dev, should_stop),
                None => 0,
            },
            |effective_free| {
                let avail_host = query_avail_host_ram();
                let req_offload = required_cpu_offload_host_ram_bytes(effective_free, raw_needed_llm_bytes.max(needed_llm_bytes));
                let low_ram_force = effective_free < needed_llm_bytes && avail_host.is_some_and(|a| req_offload > a);
                let allow = should_demote_incoming_vmm_for_llm_request(
                    effective_free,
                    needed_llm_bytes,
                    unpinned_incoming_vmm_bytes,
                    pinned_backing_available,
                    has_visual_inputs,
                    avail_host,
                ) || low_ram_force;
                if !allow {
                    tracing::info!(
                        device = dev,
                        construction = %config.construction,
                        effective_free_mib = effective_free >> 20,
                        needed_llm_mib = needed_llm_bytes >> 20,
                        total_incoming_vmm_mib = total_incoming_vmm_bytes >> 20,
                        unpinned_incoming_vmm_mib = unpinned_incoming_vmm_bytes >> 20,
                        available_host_ram_mib = avail_host.map(|b| b >> 20),
                        required_offload_host_ram_mib = req_offload >> 20,
                        "skipping Tier-3 unpinned incoming-DiT eviction on low-RAM host (partial-offload headroom sufficient)"
                    );
                } else if low_ram_force && !pinned_backing_available {
                    tracing::info!(
                        device = dev, construction = %config.construction, effective_free_mib = effective_free >> 20,
                        needed_llm_mib = needed_llm_bytes >> 20, available_host_ram_mib = avail_host.map(|b| b >> 20),
                        required_offload_host_ram_mib = req_offload >> 20,
                        "forcing Tier-3 incoming-DiT VRAM eviction without host copy: host/cgroup RAM insufficient for LLM CPU offload"
                    );
                }
                allow
            },
            |shortfall| {
                let allow_host_capture = should_capture_vmm_to_host_during_pre_llm_relief(
                    pinned_backing_available, shortfall, min_post_relief_host_ram, query_avail_host_ram(),
                );
                let mut freed = 0u64;
                for eng in &incoming_engines {
                    let eng_freed = eng.reclaim_own_vmm_weights_deficit_with_host_capture(allow_host_capture, |freed_on_eng| {
                        let total_freed_now = freed.saturating_add(freed_on_eng as u64);
                        let rem = if let Some(live_free) = query_free() {
                            needed_llm_bytes
                                .saturating_sub(live_free.saturating_add(will_release_llm_bytes))
                        } else {
                            shortfall.saturating_sub(total_freed_now)
                        };
                        usize::try_from(rem).unwrap_or(usize::MAX)
                    });
                    freed = freed.saturating_add(eng_freed as u64);
                    let satisfied = query_free().map_or_else(
                        || freed >= shortfall,
                        |live_free| {
                            live_free.saturating_add(will_release_llm_bytes) >= needed_llm_bytes
                        },
                    );
                    if satisfied {
                        break;
                    }
                }
                freed
            },
            |shortfall| match cuda_reclaimer.try_reclaim_device_shortfall_bytes(shortfall) {
                Ok(freed) => freed,
                Err(err) => {
                    tracing::warn!(
                        device = dev,
                        shortfall_mib = shortfall >> 20,
                        error = %err,
                        "Tier-4 varena shortfall reclaim failed before cozy-llama load"
                    );
                    0
                }
            },
        );

        let required_post_relief_host_ram = query_free().map_or(MIN_LLM_LOAD_HOST_RAM_HEADROOM_BYTES, |f| {
            required_host_ram_for_llm_load_bytes(f.saturating_add(will_release_llm_bytes), raw_needed_llm_bytes)
        });
        let host_stats = relieve_host_ram_for_llm_load_with(
            required_post_relief_host_ram,
            query_avail_host_ram,
            |s| strassen::internal::weights::evict_pinned_host_slabs_to_fit(usize::try_from(s).unwrap_or(usize::MAX)) as u64,
            |s| incoming_engines.iter().fold(0u64, |acc, eng| {
                let rem = s.saturating_sub(acc);
                if rem == 0 { acc } else { acc.saturating_add(eng.release_baked_overlay_host_cache(usize::try_from(rem).unwrap_or(usize::MAX)) as u64) }
            }),
            |stop| vram_host.as_ref().map_or(0, |h| h.evict_idle_host_ram_siblings_until(stop)),
        );
        if host_stats.pinned_slabs_freed_bytes > 0 || host_stats.baked_overlay_host_freed_bytes > 0 || host_stats.host_siblings_evicted > 0 {
            tracing::info!(
                device = dev, construction = %config.construction,
                required_host_ram_mib = required_post_relief_host_ram >> 20,
                avail_before_mib = host_stats.avail_before_bytes >> 20, avail_after_mib = host_stats.avail_after_bytes >> 20,
                pinned_slabs_freed_mib = host_stats.pinned_slabs_freed_bytes >> 20,
                baked_overlay_host_freed_mib = host_stats.baked_overlay_host_freed_bytes >> 20,
                host_siblings_evicted = host_stats.host_siblings_evicted,
                "pre-LLM host-RAM relief dropped clean host weight caches for cozy-llama headroom"
            );
        }

        if stats.tiers_executed > 0 {
            tracing::info!(
                device = dev,
                construction = %config.construction,
                needs_load,
                has_visual_inputs,
                stored_llm_mib = stored_bytes.unwrap_or(0) >> 20,
                needed_llm_mib = needed_llm_bytes >> 20,
                will_release_llm_mib = will_release_llm_bytes >> 20,
                free_before_mib = stats.free_before_bytes >> 20,
                free_after_mib = stats.free_after_bytes >> 20,
                tiers_executed = stats.tiers_executed,
                ephemera_freed_mib = stats.ephemera_freed_bytes >> 20,
                siblings_demoted = stats.siblings_demoted,
                incoming_vmm_freed_mib = stats.incoming_vmm_freed_bytes >> 20,
                device_idle_freed_mib = stats.device_idle_freed_bytes >> 20,
                "pre-LLM VRAM relief freed GPU headroom before cozy-llama load/encode (preserving full GPU offload)"
            );
        }
    }

    #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    fn ensure_vram_for_llm_load_inner(
        &self,
        _cached_client: Option<&CozyLlamaClient>,
        _config: &LlmClientConfig,
        _has_visual_inputs: bool,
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
            gpu_memory_limit: None,
            max_output_bytes,
            spool_root,
            started: false,
            loaded: false,
            mmproj_loaded: false,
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

    /// Attach an explicit GPU VRAM limit (bytes) forwarded on `Command::Start.gpu_memory_limit`.
    pub fn with_gpu_memory_limit(mut self, gpu_memory_limit: Option<u64>) -> Self {
        self.gpu_memory_limit = gpu_memory_limit.filter(|&b| b > 0);
        self
    }

    /// Update the active `gpu_memory_limit` on an already-started `cozy-llama` connection by
    /// sending a fresh `Command::Start` in place (avoiding sticky process-wide CLI `--budget-mb`
    /// caps and multi-client disconnect races on `6 -> 24 GiB` / `24 -> 6 GiB` transitions).
    pub fn apply_gpu_memory_limit(&mut self, gpu_memory_limit: Option<u64>) -> Result<()> {
        let desired = gpu_memory_limit.filter(|&b| b > 0);
        if self.gpu_memory_limit == desired {
            return Ok(());
        }
        if !self.started {
            self.gpu_memory_limit = desired;
            return Ok(());
        }
        if self.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let start = self.send_and_recv(&Command::Start(Start {
            devices: self.wire_devices.clone(),
            application: "cozy-llm".into(),
            package_interface: PathBuf::new(),
            call_interfaces: vec![],
            constructions: vec![],
            memo: None,
            gpu_memory_limit: desired,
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
        self.gpu_memory_limit = desired;
        // Re-verify residency on next `Load` (`reused: true` if still resident and within cap,
        // or fresh partial/full reload if `Start` evicted oversized weights).
        self.loaded = false;
        self.mmproj_loaded = false;
        Ok(())
    }

    fn is_cancelled(&self) -> bool {
        self.cancel_flag
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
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
                call_interfaces: vec![],
                constructions: vec![],
                memo: None,
                gpu_memory_limit: self.gpu_memory_limit,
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
                models,
                attention_pin: String::new(),
                store_leases: Vec::new(),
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
            if self.loaded_snapshot.as_deref() != Some(snapshot)
                || self.loaded_component.as_deref() != model_component.filter(|c| !c.is_empty())
            {
                self.mmproj_loaded = false;
            }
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
            self.loaded_vram_bytes = self
                .last_memory_snapshot
                .as_ref()
                .and_then(LlmMemorySnapshot::authoritative_vram_bytes)
                .or_else(|| {
                    load.facts.as_ref().map(|f| {
                        let alloc = f.allocator_bytes.unwrap_or(0).max(0) as u64;
                        if alloc > 0 {
                            alloc
                        } else {
                            f.filled_bytes.unwrap_or(0)
                        }
                    })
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
            project_scope: None,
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
            project_scope: None,
            job_id: None,
            attempt_id: None,
            scope_id: None,
            worker_incarnation: 0,
            gpus: Vec::new(),
            group_generation: 0,
            vram_budget: None,
            host_ram_credit_bytes: None,
            nccl_bootstrap: None,
            store_leases: Vec::new(),
            verify_plan: false,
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

        if query_has_visual_inputs(query) {
            self.mmproj_loaded = true;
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
        if query_has_visual_inputs(query) {
            self.mmproj_loaded = true;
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
            project_scope: None,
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
            project_scope: None,
            job_id: None,
            attempt_id: None,
            scope_id: None,
            worker_incarnation: 0,
            gpus: Vec::new(),
            group_generation: 0,
            vram_budget: None,
            host_ram_credit_bytes: None,
            nccl_bootstrap: None,
            store_leases: Vec::new(),
            verify_plan: false,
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
        let res = if !need.objects.is_empty() {
            fetcher.ensure_objects(&need.manifest, &need.objects)
        } else if need.components.is_empty() {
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

enum ExtractBackend<'a> {
    Cached(Option<&'a SharedLlmClientCache>),
    Client(&'a mut Option<CozyLlamaClient>),
}

fn resolve_hidden_states_inner(
    config: &LlmClientConfig,
    backend: ExtractBackend<'_>,
    precomputed_override: Option<&Path>,
    query: &LlmHiddenStateQuery,
    label: &str,
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        return load_precomputed_hidden_states(path, query.expected_hidden_dim);
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        return match backend {
            ExtractBackend::Cached(Some(slot)) => slot.extract_hidden_states_routed(&eff, query),
            ExtractBackend::Cached(None) => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states(query)
            }
            ExtractBackend::Client(client) => CozyLlamaClient::extract_reusing(client, &eff, query),
        };
    }
    if eff.allow_synthetic_fallback {
        let hidden_dim = query.expected_hidden_dim.ok_or_else(|| {
            Error::Config(format!(
                "{label} synthetic fallback requires `expected_hidden_dim` on LlmHiddenStateQuery"
            ))
        })?;
        let layers = query.synthetic_captured_layers();
        let layer_refs: Vec<&str> = layers.iter().map(String::as_str).collect();
        return Ok(synthetic_hidden_states(
            &query.prompt,
            query.synthetic_seq_len(),
            hidden_dim,
            &layer_refs,
        ));
    }
    Err(Error::Config(format!(
        "{label} require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
}

/// Resolve BF16 hidden states for any [`LlmHiddenStateQuery`] using the configured source:
/// 1. Explicit `precomputed_override` or `config.precomputed_safetensors` `.safetensors` file.
/// 2. Live `cozy-llama` IPC endpoint (`config.endpoint` / `COZY_LLAMA_SOCKET` / auto-spawn),
///    optionally reusing a persistent [`CozyLlamaClient`] in `client_cache`.
/// 3. Refuses silently falling back to synthetic embeddings unless `config.allow_synthetic_fallback`
///    is explicitly enabled.
pub fn resolve_hidden_states_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    query: &LlmHiddenStateQuery,
    label: &str,
) -> Result<ExtractedHiddenStates> {
    resolve_hidden_states_cached_with_stage(
        config,
        client_cache,
        precomputed_override,
        query,
        label,
        |_| {},
    )
}

/// Same as [`resolve_hidden_states_cached`], invoking `emit` with `"loading text encoder"` before
/// any cold/switched `cozy-llama` load and `"encoding prompt"` before prompt encoding within the
/// same routed client checkout (preventing premature post-TE reclaim between load and encode).
pub fn resolve_hidden_states_cached_with_stage(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    query: &LlmHiddenStateQuery,
    label: &str,
    mut emit: impl FnMut(&str),
) -> Result<ExtractedHiddenStates> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        emit("encoding prompt");
        return load_precomputed_hidden_states(path, query.expected_hidden_dim);
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        return match client_cache {
            Some(slot) => slot.extract_hidden_states_routed_with_stage(&eff, query, emit),
            None => {
                let memo_pending = if let Some(memo) = eff.stage_memo.0.as_ref() {
                    let (hit, pending) = memo.lookup_or_claim_bf16(&eff, query);
                    if let Some(hs) = hit {
                        crate::stage_memo::check_memo_hidden_dim(&hs, query.expected_hidden_dim)?;
                        emit("encoding prompt");
                        return Ok(hs);
                    }
                    Some(pending)
                } else {
                    None
                };
                if client_needs_gpu_load(None, &eff).0 {
                    let stage = loading_text_encoder_stage(&eff);
                    emit(&stage);
                }
                let mut client = CozyLlamaClient::connect(&eff)?;
                emit("encoding prompt");
                let hs = client.extract_hidden_states(query)?;
                if let Some(pending) = memo_pending {
                    pending.commit_bf16(&hs);
                }
                Ok(hs)
            }
        };
    }
    emit("encoding prompt");
    resolve_hidden_states_inner(
        config,
        ExtractBackend::Cached(client_cache),
        precomputed_override,
        query,
        label,
    )
}

/// Resolve BF16 hidden states using an already-checked-out `Option<CozyLlamaClient>` (allowing
/// callers such as CFG positive + negative prompt encoding to share one TE residency window
/// without triggering post-TE reclaim between calls).
pub fn resolve_hidden_states_with_client(
    config: &LlmClientConfig,
    client: &mut Option<CozyLlamaClient>,
    precomputed_override: Option<&Path>,
    query: &LlmHiddenStateQuery,
    label: &str,
) -> Result<ExtractedHiddenStates> {
    resolve_hidden_states_inner(
        config,
        ExtractBackend::Client(client),
        precomputed_override,
        query,
        label,
    )
}

/// Resolve FLUX.2 text embeddings (`[512, 15360|12288|7680]` BF16) and fit the returned sequence
/// to `profile.target_seq_len()`.
pub fn resolve_flux2_text_embeds_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    profile: Flux2EncoderProfile,
) -> Result<ExtractedHiddenStates> {
    let query = LlmHiddenStateQuery::flux2(prompt, profile);
    let label = format!("FLUX.2 ({profile:?}) text embeddings");
    resolve_hidden_states_cached(config, client_cache, precomputed_override, &query, &label)?
        .fit_seq_len(profile.target_seq_len())
}

/// Resolve `p-h3-image` Qwen3-VL-4B concatenated layers `[12, 18, 24, 30, 35]` hidden states,
/// enforcing the [`minimax_h3::PH3_IMAGE_MAX_PICTURES`] multimodal reference cap.
#[allow(clippy::too_many_arguments)]
pub fn resolve_p_h3_image_hidden_states_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    references: Vec<LlmRefMedia>,
    is_edit_target: bool,
    expected_hidden_dim: usize,
) -> Result<ExtractedHiddenStates> {
    resolve_p_h3_image_hidden_states_cached_with_stage(
        config,
        client_cache,
        precomputed_override,
        prompt,
        references,
        is_edit_target,
        expected_hidden_dim,
        |_| {},
    )
}

/// Same as [`resolve_p_h3_image_hidden_states_cached`], emitting `"loading text encoder"` before
/// any cold/switched `cozy-llama` load and `"encoding prompt"` before prompt encoding.
#[allow(clippy::too_many_arguments)]
pub fn resolve_p_h3_image_hidden_states_cached_with_stage(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    references: Vec<LlmRefMedia>,
    is_edit_target: bool,
    expected_hidden_dim: usize,
    emit: impl FnMut(&str),
) -> Result<ExtractedHiddenStates> {
    if references.len() > minimax_h3::PH3_IMAGE_MAX_PICTURES {
        return Err(Error::Config(format!(
            "p-h3-image accepts at most {} multimodal references (got {})",
            minimax_h3::PH3_IMAGE_MAX_PICTURES,
            references.len()
        )));
    }
    let query = LlmHiddenStateQuery::p_h3_image_qwen3_vl(
        prompt,
        references,
        is_edit_target,
        Some(expected_hidden_dim),
    );
    resolve_hidden_states_cached_with_stage(
        config,
        client_cache,
        precomputed_override,
        &query,
        "p-h3-image Qwen3-VL-4B hidden states",
        emit,
    )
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
    let query = LlmHiddenStateQuery::anima_qwen3(prompt, Some(expected_hidden_dim));
    resolve_hidden_states_cached(
        &eff,
        client_cache,
        None,
        &query,
        "Anima Qwen3-0.6B hidden states",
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

    // Map the 5 unique injection bundles (`b_idx = 1..=5`, where bundle 3 == bundle 0 `[8,19,30]`)
    // directly to their 3 source slots in `FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES`. Normalizing
    // straight into the 5 bundle buffers eliminates the 75 MiB intermediate `norm_layers` copy
    // while preserving the exact FP32 reduction order (`sum(v*v) * inv_d`).
    let unique = &fibo_2::FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES;
    debug_assert_eq!(
        fibo_2::FIBO2_TEXT_BUNDLES_LAYER_OUT[0],
        fibo_2::FIBO2_TEXT_BUNDLES_LAYER_OUT[3],
        "bundle 0 (perceiver) and bundle 3 (layer 22) share [8, 19, 30]"
    );
    let bundle_u_idx: [[usize; 3]; 5] = std::array::from_fn(|k| {
        let tri = fibo_2::FIBO2_TEXT_BUNDLES_LAYER_OUT[k + 1];
        [
            unique.iter().position(|&x| x == tri[0]).expect("valid l_out"),
            unique.iter().position(|&x| x == tri[1]).expect("valid l_out"),
            unique.iter().position(|&x| x == tri[2]).expect("valid l_out"),
        ]
    });

    let cap_feat_dim = layer_dim * 3;
    let bundle_bytes = seq_len * cap_feat_dim * 2;
    let mut unique_bundles: [Vec<u8>; 5] = std::array::from_fn(|_| Vec::with_capacity(bundle_bytes));
    let inv_d = 1.0_f32 / (layer_dim as f32);
    for s in 0..seq_len {
        let row_base = s * expected_dim;
        for (k, dst) in unique_bundles.iter_mut().enumerate() {
            for &ui in &bundle_u_idx[k] {
                let src =
                    &raw.data_f32[row_base + ui * layer_dim..row_base + (ui + 1) * layer_dim];
                let mean_sq: f32 = src.iter().map(|&v| v * v).sum::<f32>() * inv_d;
                let inv_rms = 1.0_f32 / (mean_sq + 1e-6_f32).sqrt();
                for &v in src {
                    dst.extend_from_slice(&f32_to_bf16_bits(v * inv_rms).to_le_bytes());
                }
            }
        }
    }

    let [b1, b2, b3, b4, b5] = unique_bundles;
    let b0 = b3.clone();
    let bundles_bf16 = [b0, b1, b2, b3, b4, b5];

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

/// Resolve raw float32 hidden states via `cozy-llama` IPC (with stage-memo caching) or a
/// precomputed `.safetensors` override (refusing silent fallback unless explicitly configured).
#[allow(clippy::too_many_arguments)]
pub fn resolve_hidden_states_f32_cached(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    query: &LlmHiddenStateQuery,
    label: &str,
) -> Result<ExtractedHiddenStatesF32> {
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        let bytes = fs::read(path).map_err(|e| {
            Error::Config(format!(
                "failed to read precomputed {label} {}: {e}",
                path.display()
            ))
        })?;
        return parse_hidden_states_safetensors_f32(&bytes, query.expected_hidden_dim);
    }
    if eff.endpoint.is_some() || eff.auto_spawn {
        let memo_pending = if let Some(memo) = eff.stage_memo.0.as_ref() {
            let (hit, pending) = memo.lookup_or_claim_f32(&eff, query);
            if let Some(raw) = hit {
                crate::stage_memo::check_memo_hidden_dim_f32(&raw, query.expected_hidden_dim)?;
                return Ok(raw);
            }
            Some(pending)
        } else {
            None
        };
        let raw = match client_cache {
            Some(slot) => slot.with_checked_out_routed_visual(&eff, query_has_visual_inputs(query), |c, cfg| {
                if client_needs_gpu_load(c.as_ref(), cfg).0 {
                    CozyLlamaClient::ensure_loaded_cached(c, cfg)?;
                }
                CozyLlamaClient::extract_f32_reusing(c, cfg, query)
            })?,
            None => {
                let mut client = CozyLlamaClient::connect(&eff)?;
                client.extract_hidden_states_f32(query)?
            }
        };
        if let Some(pending) = memo_pending {
            pending.commit_f32(&raw);
        }
        return Ok(raw);
    }
    if eff.allow_synthetic_fallback {
        let hidden_dim = query.expected_hidden_dim.unwrap_or(15 * 2560);
        let seq_len = 16usize;
        let mut data_f32 = Vec::with_capacity(seq_len * hidden_dim);
        let seed_bias = (query.prompt.len() as f32) * 0.01;
        for i in 0..(seq_len * hidden_dim) {
            data_f32.push((((i as f32) * 0.017 + seed_bias).sin()) * 0.5);
        }
        return Ok(ExtractedHiddenStatesF32 {
            data_f32,
            seq_len,
            hidden_dim,
            captured_layers: query.layers.iter().map(|l| format!("l_out-{l}")).collect(),
        });
    }
    Err(Error::Config(format!(
        "{label} require a live `cozy-llama` IPC endpoint (`{ENV_COZY_LLAMA_SOCKET}` / `--llm-socket`) or a precomputed `.safetensors` file (`--precomputed-hidden-states`); refusing silent fallback to random embeddings"
    )))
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
    resolve_fibo2_bundles_cached_with_stage(
        config,
        client_cache,
        precomputed_override,
        prompt,
        images,
        layer_dim,
        |_| {},
    )
}

/// Same as [`resolve_fibo2_bundles_cached`], invoking `emit` with `"loading text encoder"` before
/// any cold/switched `cozy-llama` load and `"encoding prompt"` before encoding inside one checkout.
#[allow(clippy::too_many_arguments)]
pub fn resolve_fibo2_bundles_cached_with_stage(
    config: &LlmClientConfig,
    client_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    prompt: &str,
    images: Vec<LlmRgbImage>,
    layer_dim: usize,
    mut emit: impl FnMut(&str),
) -> Result<fibo_2::Fibo2TextBundles> {
    let expected_15_dim = fibo_2::FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES.len() * layer_dim;
    let eff = config.with_env_defaults();
    if let Some(path) = precomputed_override.or(eff.precomputed_safetensors.as_deref()) {
        emit("encoding prompt");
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
        let memo_pending = if let Some(memo) = eff.stage_memo.0.as_ref() {
            let (hit, pending) = memo.lookup_or_claim_f32(&eff, &query);
            if let Some(raw) = hit {
                crate::stage_memo::check_memo_hidden_dim_f32(&raw, Some(expected_15_dim))?;
                emit("encoding prompt");
                return assemble_fibo2_bundles_from_15_layers_f32(&raw, layer_dim);
            }
            Some(pending)
        } else {
            None
        };
        let raw = match client_cache {
            Some(slot) => slot.with_checked_out_routed_visual(&eff, query_has_visual_inputs(&query), |c, cfg| {
                if client_needs_gpu_load(c.as_ref(), cfg).0 {
                    let stage = loading_text_encoder_stage(cfg);
                    emit(&stage);
                    CozyLlamaClient::ensure_loaded_cached(c, cfg)?;
                }
                emit("encoding prompt");
                CozyLlamaClient::extract_f32_reusing(c, cfg, &query)
            })?,
            None => {
                if client_needs_gpu_load(None, &eff).0 {
                    let stage = loading_text_encoder_stage(&eff);
                    emit(&stage);
                }
                let mut client = CozyLlamaClient::connect(&eff)?;
                emit("encoding prompt");
                client.extract_hidden_states_f32(&query)?
            }
        };
        if let Some(pending) = memo_pending {
            pending.commit_f32(&raw);
        }
        return assemble_fibo2_bundles_from_15_layers_f32(&raw, layer_dim);
    }
    emit("encoding prompt");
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
        for &name in bin_names {
            let candidate = sidecars_dir.join(name);
            if is_executable_file(&candidate) {
                return Ok(candidate);
            }
            searched.push(candidate);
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
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    // Never read `COZY_NATIVE_LLM_BIN`, `COZY_HOME`, or `~/.cozy/sidecars` from the runtime
    // (`cl-1379`, `cl-1380`): Engine resolves `cozy-llama` once and passes `--llm-bin` on argv,
    // falling back only to a sibling of the current executable.
    discover_companion_llama_binary_with_cozy_home(
        config.companion_bin.as_deref(),
        None,
        exe_dir.as_deref(),
        None,
        None,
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
    let Ok(mut file) = platform::durable::open_nofollow(stderr_path, &opts) else {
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
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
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
    let current_uid = platform::process::effective_uid();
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

/// Pure-Rust lockfile guard (`O_CREAT | O_EXCL` via `create_new(true)`, zero `unsafe`) serializing
/// shared per-GPU `cozy-llama` daemon startup across sibling `cozy-runtime` processes.
#[derive(Debug)]
struct SharedDaemonSpawnLock {
    path: PathBuf,
}

impl SharedDaemonSpawnLock {
    fn lock_holder_is_dead(lock_path: &Path) -> bool {
        let Some(pid) = Self::lock_holder_pid(lock_path) else {
            return false;
        };
        if pid == std::process::id() {
            return false;
        }
        match platform::process::Birth::of(pid) {
            Ok(birth) => matches!(birth.state(), Ok(platform::process::State::Gone)),
            Err(platform::Error::Os { source, .. })
                if source.kind() == io::ErrorKind::PermissionDenied =>
            {
                // Fail closed if we lack permission to inspect another user's process.
                false
            }
            Err(_) => !platform::liveness::pid_is_live(pid),
        }
    }

    fn lock_holder_pid(lock_path: &Path) -> Option<u32> {
        fs::read_to_string(lock_path)
            .ok()?
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|&pid| pid > 0)
    }

    fn acquire(lock_path: &Path, max_wait: Option<Duration>) -> io::Result<Self> {
        let deadline = max_wait.map(|d| Instant::now() + d);
        let mut watcher: Option<(u32, platform::liveness::PidWatcher)> = None;
        let mut last_sample = Instant::now();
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
                    // Cr-364: never declare a spawn lock stale by mtime while its holder PID is
                    // alive (holder may be inside multi-round VRAM reclaim before spawning).
                    if Self::lock_holder_is_dead(lock_path) {
                        let _ = fs::remove_file(lock_path);
                        watcher = None;
                        continue;
                    }
                    if let Some(dl) = deadline
                        && Instant::now() >= dl
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            format!(
                                "timed out waiting for shared cozy-llama startup lock {}",
                                lock_path.display()
                            ),
                        ));
                    }
                    if deadline.is_none()
                        && last_sample.elapsed() >= platform::liveness::SAMPLE_INTERVAL
                    {
                        last_sample = Instant::now();
                        if let Some(pid) = Self::lock_holder_pid(lock_path) {
                            let need_new = watcher.as_ref().is_none_or(|(p, _)| *p != pid);
                            if need_new {
                                watcher = Some((
                                    pid,
                                    platform::liveness::PidWatcher::new(pid, last_sample),
                                ));
                            }
                            if let Some((_, w)) = watcher.as_mut() {
                                let report = w.check(last_sample, 0);
                                if report.is_stalled() {
                                    if report.evidence == Some(platform::liveness::Evidence::Exited) {
                                        let _ = fs::remove_file(lock_path);
                                        watcher = None;
                                        continue;
                                    }
                                    return Err(io::Error::new(
                                        io::ErrorKind::TimedOut,
                                        format!(
                                            "shared cozy-llama startup lock {} holder pid {pid} stalled ({})",
                                            lock_path.display(),
                                            report.summary()
                                        ),
                                    ));
                                }
                            }
                        }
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

fn record_daemon(endpoint: &Path, birth: &platform::process::Birth) -> io::Result<()> {
    let bytes = serde_json::to_vec(birth).map_err(io::Error::other)?;
    platform::durable::swap(&endpoint.with_extension("birth"), &bytes, 0o600)
        .map_err(io::Error::other)
}

fn wait_for_cuda_release(
    pid: u32,
    device: Option<i32>,
    wait: impl FnOnce() -> io::Result<()>,
) -> io::Result<()> {
    child_lifetime::wait_for_release(
        wait,
        || {
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            {
                let gpu = device?;
                // After exit a new live birth with this PID is unrelated.
                if platform::process::Birth::of(pid).is_ok_and(|b| matches!(b.ended(), Ok(false))) {
                    return Some(0);
                }
                varena::nvml_process_used_bytes(gpu, pid)
            }
            #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
            {
                let _ = (pid, device);
                None
            }
        },
        || std::thread::sleep(Duration::from_millis(25)),
    )
}

// Called only under the same per-endpoint lock as startup and termination.
// Keep this record after a kill: a sibling may be the next process to start.
fn wait_for_previous_daemon(endpoint: &Path, device: Option<i32>) -> io::Result<()> {
    let path = endpoint.with_extension("birth");
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };
    let birth: platform::process::Birth =
        serde_json::from_slice(&bytes).map_err(io::Error::other)?;
    if birth.pid == 0 || (birth.pid == std::process::id() && !birth.ended().map_err(io::Error::other)?) {
        return Err(io::Error::other("invalid daemon birth"));
    }
    wait_for_cuda_release(birth.pid, device, || {
        if let Some(exact) = platform::process::Exact::open(&birth).map_err(io::Error::other)? {
            exact.wait().map_err(io::Error::other)?;
        }
        // On Linux, pidfd_open can return EINVAL while a leader is exiting.
        // Absence of a handle alone is not evidence of exit.
        if !birth.ended().map_err(io::Error::other)? {
            return Err(io::Error::other("cozy-llama has not fully exited"));
        }
        Ok(())
    })?;
    fs::remove_file(path)
}

/// Build CLI arguments for spawning a shared per-GPU `cozy-llama --multi-client` daemon.
///
/// Passes `--max-loaded 8` (`MULTI_TE_DEFAULT_MAX_LOADED`) by default so warm text encoders stay
/// resident across unrelated switches whenever live VRAM headroom allows (`cozy-llama`'s
/// `evict_lru_for_incoming` automatically evicts oldest LRU weights whenever live free VRAM is
/// below the incoming model, and explicit DiT VRAM relief hooks still reclaim idle TEs on demand).
/// Explicit `config.shared_daemon_max_loaded` (including `Some(1)`) is always honored verbatim.
///
/// Intentionally does NOT bake a transient per-session `config.gpu_memory_limit` into CLI
/// `--budget-mb` or `--max-vram-bytes`: the daemon enforces per-session `Command::Start.gpu_memory_limit`
/// dynamically so consecutive runs can raise (`6 -> 24 GiB` / uncapped) or lower (`24 -> 6 GiB`)
/// their cap without locking the shared daemon permanently at the first session's limit.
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
    let configured_max_vram = config.shared_daemon_max_vram_bytes.filter(|&b| b > 0);
    let max_loaded = config
        .shared_daemon_max_loaded
        .filter(|&n| n > 0)
        .unwrap_or(MULTI_TE_DEFAULT_MAX_LOADED);
    args.push("--max-loaded".into());
    args.push(max_loaded.to_string().into());
    if let Some(vram_bytes) = configured_max_vram {
        args.push("--max-vram-bytes".into());
        args.push(vram_bytes.to_string().into());
    }
    args.push("--idle-timeout-secs".into());
    args.push(DEFAULT_SHARED_DAEMON_IDLE_TIMEOUT_SECS.to_string().into());
    args
}

/// Build CLI arguments for spawning a private managed companion `cozy-llama` child process.
/// Per-request `gpu_memory_limit` rides `Command::Start.gpu_memory_limit` (before `varena` init
/// or `Command::Load`) rather than a sticky CLI `--budget-mb` flag so consecutive `Start` calls
/// on the same child can raise (`6 -> 24 GiB`) or lower (`24 -> 6 GiB`) their cap cleanly.
pub(crate) fn companion_llama_spawn_args(
    socket_path: &Path,
    root_dir: &Path,
) -> Vec<std::ffi::OsString> {
    vec![
        "--listen".into(),
        socket_path.as_os_str().to_os_string(),
        "--root".into(),
        root_dir.as_os_str().to_os_string(),
    ]
}

// Only cold spawns need this early estimate. A warm daemon may already own
// the weights. The loader rechecks actual GGUF placement on every new load.
fn admit_llm_spawn(config: &LlmClientConfig) -> Result<()> {
    if cfg!(target_os = "linux")
        && let Some(cap) = effective_cozy_llama_start_gpu_memory_limit(config)
        && let Some(weights) = estimate_config_llm_weight_bytes(config)
    {
        let host = varena::ledger::host::budget();
        executor_api::admit_llm_offload(weights, cap, host.room())
            .map_err(|e| Error::TextEncoder(e.to_string()))?;
    }
    Ok(())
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

    let lock_path = socket_path.with_extension("lock");
    let _lock = SharedDaemonSpawnLock::acquire(&lock_path, None).map_err(|e| {
        Error::TextEncoder(format!(
            "failed to acquire shared cozy-llama startup lock {}: {e}",
            lock_path.display()
        ))
    })?;

    // Double-check after acquiring startup lock: a sibling `cozy-runtime` may have just spawned it.
    if let Ok(stream) = connect_local_stream(&socket_path) {
        tracing::info!(
            socket = %socket_path.display(),
            devices = %config.devices,
            "connected to shared per-GPU cozy-llama daemon spawned by peer"
        );
        return Ok((stream, None, Some(socket_path)));
    }

    // A socket can disappear before teardown even if this caller did not
    // request termination (idle exit, crash, kernel OOM kill).
    wait_for_previous_daemon(&socket_path, parse_cuda_device_ordinal(&config.devices))
        .map_err(|e| Error::TextEncoder(format!("previous cozy-llama not retired: {e}")))?;
    // Stale socket file from a previously terminated daemon: remove before binding.
    #[cfg(unix)]
    if socket_path.exists() {
        let _ = fs::remove_file(&socket_path);
    }

    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    {
        if let Some(dev) = parse_cuda_ordinal_for_llama(&config.devices) {
            crate::gpu_residency::ensure_cuda_peer_headroom_for_llm_spawn(dev, |total_vram| {
                companion_llama_spawn_headroom_bytes(config, total_vram)
            });
        }
    }

    admit_llm_spawn(config)?;
    let bin = discover_companion_llama_binary(config)?;
    let root_dir = config
        .companion_root
        .clone()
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
        max_loaded = config
            .shared_daemon_max_loaded
            .filter(|&n| n > 0)
            .unwrap_or(MULTI_TE_DEFAULT_MAX_LOADED),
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

    // Cr-364: wait on socket readiness, child exit, or liveness stall evidence (never kill a
    // cold-disk cozy-llama loading CUDA/ggml libraries at 15 s).
    let mut watcher = platform::liveness::PidWatcher::new(child.id(), Instant::now());
    let mut last_sample = Instant::now();
    let stream = loop {
        if config.cancel_flag.is_cancelled() {
            // Nobody has received this daemon yet. Do not detach an orphan
            // that may bind the socket after another caller acquires the lock.
            let _ = child.kill();
            child.wait().map_err(Error::Io)?;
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
        if last_sample.elapsed() >= platform::liveness::SAMPLE_INTERVAL {
            last_sample = Instant::now();
            let report = watcher.check(last_sample, 0);
            if report.is_stalled()
                && report.evidence != Some(platform::liveness::Evidence::Exited)
            {
                let stderr_excerpt = read_stderr_excerpt(&stderr_path);
                let _ = child.kill();
                let _ = child.wait();
                return Err(Error::TextEncoder(format!(
                    "shared cozy-llama daemon ({}) stalled ({}) before listening on {} (last connect error: {last_connect_err}){}",
                    bin.display(),
                    report.summary(),
                    socket_path.display(),
                    stderr_excerpt,
                )));
            }
        }
        std::thread::sleep(Duration::from_millis(25));
    };

    let recorded = platform::process::Birth::of(child.id()).map_err(io::Error::other)
        .and_then(|birth| record_daemon(&socket_path, &birth));
    if let Err(err) = recorded {
        let _ = child.kill();
        child.wait().map_err(Error::Io)?;
        return Err(Error::TextEncoder(format!("record shared cozy-llama identity: {err}")));
    }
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
            crate::gpu_residency::ensure_cuda_peer_headroom_for_llm_spawn(dev, |total_vram| {
                companion_llama_spawn_headroom_bytes(config, total_vram)
            });
        }
    }
    admit_llm_spawn(config)?;
    let bin = discover_companion_llama_binary(config)?;
    let child_cuda_visible = resolve_child_cuda_visible_for_devices(&config.devices);
    spawn_companion_llama_with(
        &bin,
        config.companion_root.as_deref(),
        config.spool_root.as_deref(),
        None,
        child_cuda_visible.as_deref(),
        config.gpu_memory_limit,
        parse_cuda_device_ordinal(&config.devices),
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
    startup_timeout: Option<Duration>,
    cuda_visible_device: Option<&str>,
    gpu_memory_limit: Option<u64>,
    device: Option<i32>,
) -> Result<(LocalStream, ManagedLlamaProcess)> {
    let (socket_dir, socket_path) = create_companion_socket_dir(spool_root)?;
    let cleanup_guard = ScopedSpoolDir {
        path: socket_dir.clone(),
    };

    let root_dir = root_override
        .map(Path::to_path_buf)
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
        gpu_memory_limit_mib = gpu_memory_limit.map_or(0, |b| b >> 20),
        "lazily spawning companion cozy-llama process"
    );

    let spawn_args = companion_llama_spawn_args(&socket_path, &root_dir);
    let mut cmd = ProcessCommand::new(bin);
    cmd.args(&spawn_args)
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
        device,
        socket_dir,
        binary: bin.to_path_buf(),
    };

    let deadline = startup_timeout.map(|d| Instant::now() + d);
    let mut watcher = platform::liveness::PidWatcher::new(managed.child.id(), Instant::now());
    let mut last_sample = Instant::now();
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
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            let stderr_excerpt = read_stderr_excerpt(&stderr_path);
            drop(managed);
            return Err(Error::TextEncoder(format!(
                "timed out after {}s waiting for companion cozy-llama ({}) to listen on {} (last connect error: {last_connect_err}){}",
                startup_timeout.unwrap_or_default().as_secs(),
                bin.display(),
                socket_path.display(),
                stderr_excerpt,
            )));
        }
        if deadline.is_none() && last_sample.elapsed() >= platform::liveness::SAMPLE_INTERVAL {
            last_sample = Instant::now();
            let report = watcher.check(last_sample, 0);
            if report.is_stalled()
                && report.evidence != Some(platform::liveness::Evidence::Exited)
            {
                let stderr_excerpt = read_stderr_excerpt(&stderr_path);
                drop(managed);
                return Err(Error::TextEncoder(format!(
                    "companion cozy-llama ({}) stalled ({}) before listening on {} (last connect error: {last_connect_err}){}",
                    bin.display(),
                    report.summary(),
                    socket_path.display(),
                    stderr_excerpt,
                )));
            }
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

/// Read a regular file atomically refusing symlinks (`platform::durable::open_nofollow` + metadata check)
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
    let file = platform::durable::open_nofollow(path, &opts).map_err(io::Error::from)?;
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
mod tests {
    use super::*;

    #[test]
    fn base64_encode_decode_round_trip() {
        for len in [0usize, 1, 2, 3, 4, 5, 16, 17, 63, 64] {
            let raw: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            let enc = encode_base64(&raw);
            let dec = decode_base64(&enc).unwrap();
            assert_eq!(dec, raw);
        }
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

        // 2. ~/.cozy/sidecars/v<ver>/cozy-llm found when it is the only binary.
        let sidecars = home_dir
            .join(".cozy")
            .join("sidecars")
            .join(format!("v{}", env!("CARGO_PKG_VERSION")));
        let home_llm = sidecars.join("cozy-llm");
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

        // 3. ~/.cozy/sidecars/v<ver>/cozy-llama takes precedence over cozy-llm.
        let home_llama = sidecars.join("cozy-llama");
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

    #[test]
    fn tier2_hidden_state_queries_match_exact_layer_and_prompt_contracts() {
        // 1. p-h3-image Qwen3-VL-4B: 0-based decoder outputs l_out-{12,18,24,30} + post-final-norm
        //    layer 35 (`result_norm`), hf_hidden_state_index=false, concat_layers=true, <=8 refs.
        let ph3 = LlmHiddenStateQuery::p_h3_image_qwen3_vl("lantern", vec![], false, Some(12_800));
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

        // Edit / upscale `"Edit <Picture 1>. "` prefixing (ONLY when `is_edit_target == true`),
        // non-double-prepending, and verbatim preservation for non-edit `<name>` references.
        let one_ref = || vec![LlmRefMedia::Image(LlmRgbImage::new(2, 2, vec![0u8; 12]).unwrap())];
        let ph3_edit = LlmHiddenStateQuery::p_h3_image_qwen3_vl(
            "make the sky twilight",
            one_ref(),
            true,
            Some(12_800),
        );
        assert_eq!(ph3_edit.qwen3vl_mode, Some(Qwen3VlMode::Ref2va));
        assert_eq!(ph3_edit.prompt, "Edit <Picture 1>. make the sky twilight");

        let ph3_ref_only = LlmHiddenStateQuery::p_h3_image_qwen3_vl(
            "place <Picture 1> on a sunlit cliff",
            one_ref(),
            false,
            Some(12_800),
        );
        assert_eq!(ph3_ref_only.qwen3vl_mode, Some(Qwen3VlMode::Ref2va));
        assert_eq!(
            ph3_ref_only.prompt,
            "place <Picture 1> on a sunlit cliff"
        );

        let ph3_upscale = LlmHiddenStateQuery::p_h3_image_qwen3_vl(
            minimax_h3::PH3_IMAGE_UPSCALE_PROMPT,
            one_ref(),
            true,
            Some(12_800),
        );
        assert_eq!(
            ph3_upscale.prompt,
            format!("Edit <Picture 1>. {}", minimax_h3::PH3_IMAGE_UPSCALE_PROMPT)
        );

        let ph3_already_prefixed = LlmHiddenStateQuery::p_h3_image_qwen3_vl(
            "  Edit <Picture 1>. keep the lantern bright",
            one_ref(),
            true,
            Some(12_800),
        );
        assert_eq!(
            ph3_already_prefixed.prompt,
            "  Edit <Picture 1>. keep the lantern bright"
        );

        let ph3_subject_defs = LlmHiddenStateQuery::p_h3_image_qwen3_vl(
            "subject_definitions: lantern",
            one_ref(),
            true,
            Some(12_800),
        );
        assert_eq!(ph3_subject_defs.prompt, "subject_definitions: lantern");

        // Refuse > 8 references loudly.
        let too_many_refs: Vec<LlmRefMedia> = (0..9)
            .map(|_| LlmRefMedia::Image(LlmRgbImage::new(2, 2, vec![0u8; 12]).unwrap()))
            .collect();
        assert!(
            resolve_p_h3_image_hidden_states_cached(
                &LlmClientConfig::default(),
                None,
                None,
                "too many",
                too_many_refs,
                false,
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
        assert!(moss.images.is_empty());
        assert_eq!(
            moss.prompt,
            "<|im_start|>user\nceramic vase<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        let moss_ctrl = LlmHiddenStateQuery::moss_image_qwen35_with_pictures(
            "ballet dancer <__media__> pose",
            vec![LlmRgbImage::new(8, 8, vec![64; 8 * 8 * 3]).unwrap()],
            Some(4096),
        );
        assert_eq!(moss_ctrl.images.len(), 1);
        assert_eq!(moss_ctrl.max_length, Some(4096));
        assert_eq!(
            moss_ctrl.prompt,
            "<|im_start|>user\nPicture 1: <__media__>ballet dancer  pose<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );

        // 5. Zero silent fallback across all 4 resolvers when no endpoint / precomputed file is set.
        let empty = LlmClientConfig::default();
        assert!(
            resolve_p_h3_image_hidden_states_cached(&empty, None, None, "p", vec![], false, 12_800)
                .is_err()
        );
        assert!(
            resolve_hidden_states_cached(
                &empty,
                None,
                None,
                &LlmHiddenStateQuery::flux3_klein_qwen3_vl("p", Some(20_480)),
                "FLUX.3 Klein Qwen3-VL-4B hidden states",
            )
            .is_err()
        );
        assert!(
            resolve_hidden_states_cached(
                &empty,
                None,
                None,
                &LlmHiddenStateQuery::krea2_qwen3_vl("p", Some(30_720)),
                "Krea 2 Qwen3-VL-4B hidden states",
            )
            .is_err()
        );
        assert!(
            resolve_hidden_states_cached(
                &empty,
                None,
                None,
                &LlmHiddenStateQuery::moss_image_qwen35("p", Some(4096)),
                "MOSS-Image Qwen3.5-9B hidden states",
            )
            .is_err()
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

        // Qwen-Image 2.1 T2I (0 references) MUST set qwen3vl_mode = "qwen_image_2" and
        // request pre-final-RMSNorm (`pre_final_norm = true` -> `l_out-{n_layer-1}`).
        let q2_t2i = LlmHiddenStateQuery::qwen_image_2("ceramic teapot", vec![], 0, Some(4096));
        assert_eq!(q2_t2i.qwen3vl_mode, Some(Qwen3VlMode::QwenImage2));
        assert!(q2_t2i.pre_final_norm);
        assert!(!q2_t2i.include_final_norm);
        let q2_t2i_wire = q2_t2i.to_prepare_payload();
        assert_eq!(q2_t2i_wire["qwen3vl_mode"], json!("qwen_image_2"));
        assert_eq!(q2_t2i_wire["pre_final_norm"], json!(true));
        assert!(q2_t2i_wire.get("include_final_norm").is_none());
        assert_eq!(q2_t2i_wire["return_image_pad_mask"], json!(true));
        assert!(q2_t2i_wire.get("drop_idx").is_none());

        // Qwen-Image 2.1 Edit (1+ references) ALSO sets qwen3vl_mode = "qwen_image_2" + pre_final_norm.
        let img = LlmRefMedia::Image(LlmRgbImage::new(2, 2, vec![0u8; 12]).unwrap());
        let q2_edit =
            LlmHiddenStateQuery::qwen_image_2("make sky twilight", vec![img], 0, Some(4096));
        assert_eq!(q2_edit.qwen3vl_mode, Some(Qwen3VlMode::QwenImage2));
        assert!(q2_edit.pre_final_norm);
        let q2_edit_wire = q2_edit.to_prepare_payload();
        assert_eq!(q2_edit_wire["qwen3vl_mode"], json!("qwen_image_2"));
        assert_eq!(q2_edit_wire["pre_final_norm"], json!(true));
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

        let ph3_empty = LlmHiddenStateQuery::p_h3_image_qwen3_vl("", vec![], false, Some(2560));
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
        let acquired = SharedDaemonSpawnLock::acquire(&lock_path, Some(Duration::from_secs(2)));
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
    #[cfg(target_os = "linux")]
    fn pro47_spawn_lock_excludes_a_second_starter_during_retirement() {
        let dir = tempfile::tempdir().unwrap();
        let endpoint = dir.path().join("cozy-llama-gpu0.ipc");
        let lock = endpoint.with_extension("lock");
        let mut child = ProcessCommand::new("sh").args(["-c", "read -r line || exit 0"])
            .stdin(Stdio::piped()).spawn().unwrap();
        let stdin = child.stdin.take().unwrap();
        let birth = platform::process::Birth::of(child.id()).unwrap();
        let first = SharedDaemonSpawnLock::acquire(&lock, None).unwrap();
        record_daemon(&endpoint, &birth).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let socket = endpoint.clone();
        let waiter = std::thread::spawn(move || {
            tx.send(()).unwrap();
            wait_for_previous_daemon(&socket, None).unwrap();
            drop(first);
        });
        rx.recv().unwrap();
        assert!(SharedDaemonSpawnLock::acquire(&lock, Some(Duration::ZERO)).is_err());
        drop(stdin);
        waiter.join().unwrap();
        child.wait().unwrap();
        assert!(birth.ended().unwrap());
        assert!(!endpoint.with_extension("birth").exists());
        let _replacement = SharedDaemonSpawnLock::acquire(&lock, None).unwrap();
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
    }

    #[test]
    fn llm_construction_key_for_checkpoint_shares_identical_weights_across_different_tokenizer_assets() {
        use std::collections::BTreeMap;
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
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
        let store = Store::shared(dir.path()).unwrap();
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
            |shortfall| {
                assert_eq!(shortfall, 8 * gib);
                live_free.fetch_add(47 * gib, Ordering::AcqRel);
                47 * gib
            },
            |_| {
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
            |_| panic!("Tier 3 must not run when free >= needed"),
            |_| panic!("Tier 4 must not run when free >= needed"),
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
            |_| panic!("Tier 3 must not run when Tier 1 satisfied headroom"),
            |_| panic!("Tier 4 must not run when Tier 1 satisfied headroom"),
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
            |_| panic!("Tier 3 must not demote incoming weights when idle sibling freed enough VRAM"),
            |_| panic!("Tier 4 must not run"),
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
            |shortfall| {
                assert_eq!(shortfall, 11 * gib);
                free_t4.fetch_add(8 * gib, Ordering::AcqRel);
                8 * gib
            },
            |shortfall| {
                assert_eq!(shortfall, 3 * gib);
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
            |_| panic!("must be no-op"),
            |_| panic!("must be no-op"),
        );
        assert_eq!(stats_switch.tiers_executed, 0);
    }

    #[test]
    fn tier3_deficit_eviction_passes_exact_shortfall_and_preserves_remaining_regions() {
        let mib = 1024u64 * 1024;
        let gib = 1024 * mib;

        // 1. Live RTX 5090 P-H3 Image scenario (BM-16/BM-17):
        //    89 resident regions (~24,100 MiB), 7 GiB free VRAM, text encoder needs 12 GiB.
        //    Shortfall is 5 GiB -> Tier 3 receives exact 5 GiB shortfall, evicts only 5 GiB
        //    (leaving ~19 GiB resident), and stops before Tier 4!
        let live_free = AtomicU64::new(7 * gib);
        let resident_dit = AtomicU64::new(24_100 * mib);
        let stats = relieve_vram_for_llm_load_gated(
            12 * gib,
            0,
            || Some(live_free.load(Ordering::Acquire)),
            || 0,
            |_| 0,
            |_| true,
            |shortfall| {
                assert_eq!(shortfall, 5 * gib);
                let evict = shortfall.min(resident_dit.load(Ordering::Acquire));
                resident_dit.fetch_sub(evict, Ordering::AcqRel);
                live_free.fetch_add(evict, Ordering::AcqRel);
                evict
            },
            |_| panic!("Tier 4 must not run when deficit-sized Tier 3 met the 5 GiB shortfall"),
        );
        assert_eq!(stats.tiers_executed, 3);
        assert_eq!(stats.incoming_vmm_freed_bytes, 5 * gib);
        assert_eq!(stats.free_after_bytes, 12 * gib);
        assert_eq!(
            resident_dit.load(Ordering::Acquire),
            24_100 * mib - 5 * gib,
            "~19 GiB of early warm DiT blocks must stay resident in VRAM"
        );

        // 2. Guaranteed `will_release_llm_bytes` credit reduces Tier-3 shortfall directly:
        //    free = 4 GiB, will_release = 3 GiB, needed = 12 GiB -> shortfall = 5 GiB (not 8 GiB).
        let live_free_credit = AtomicU64::new(4 * gib);
        let stats_credit = relieve_vram_for_llm_load_gated(
            12 * gib,
            3 * gib,
            || Some(live_free_credit.load(Ordering::Acquire)),
            || 0,
            |_| 0,
            |_| true,
            |shortfall| {
                assert_eq!(shortfall, 5 * gib);
                live_free_credit.fetch_add(shortfall, Ordering::AcqRel);
                shortfall
            },
            |_| panic!("Tier 4 must not run once deficit + release credit meets needed_llm_bytes"),
        );
        assert_eq!(stats_credit.tiers_executed, 3);
        assert_eq!(stats_credit.incoming_vmm_freed_bytes, 5 * gib);
        assert_eq!(stats_credit.free_after_bytes, 9 * gib);

        // 3. Emergency fallback preserved: if Tier 3 exhausts incoming regions without meeting
        //    shortfall, Tier 4 (`reclaim_device_idle`) still runs.
        let live_free_fb = AtomicU64::new(2 * gib);
        let stats_fb = relieve_vram_for_llm_load_gated(
            12 * gib,
            0,
            || Some(live_free_fb.load(Ordering::Acquire)),
            || 0,
            |_| 0,
            |_| true,
            |shortfall| {
                assert_eq!(shortfall, 10 * gib);
                live_free_fb.fetch_add(4 * gib, Ordering::AcqRel);
                4 * gib
            },
            |shortfall| {
                assert_eq!(shortfall, 6 * gib);
                live_free_fb.fetch_add(8 * gib, Ordering::AcqRel);
                8 * gib
            },
        );
        assert_eq!(stats_fb.tiers_executed, 4);
        assert_eq!(stats_fb.incoming_vmm_freed_bytes, 4 * gib);
        assert_eq!(stats_fb.device_idle_freed_bytes, 8 * gib);
        assert_eq!(stats_fb.free_after_bytes, 14 * gib);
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
            |_| panic!("Tier 3 must NOT evict unpinned incoming DiT on low-RAM 30 GiB 5090 pod"),
            |_| panic!("Tier 4 reclaim_idle must NOT sweep incoming DiT when Tier 3 is gated off"),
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
            |shortfall| {
                let evict = shortfall.min(incoming_h100);
                free_h100.fetch_add(evict, Ordering::AcqRel);
                evict
            },
            |_| panic!("Tier 4 must not run once Tier 3 satisfied H100 headroom"),
        );
        assert_eq!(stats_h100.tiers_executed, 3);
        assert_eq!(
            stats_h100.incoming_vmm_freed_bytes,
            needed_h100 - (18 * gib + 922 * mib)
        );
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
            |shortfall| {
                let evict = shortfall.min(incoming_5090);
                free_crit.fetch_add(evict, Ordering::AcqRel);
                evict
            },
            |shortfall| {
                assert_eq!(
                    shortfall,
                    needed_5090.saturating_sub(free_crit.load(Ordering::Acquire))
                );
                0
            },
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
            |shortfall| {
                let evict = shortfall.min(incoming_h100);
                free_h100_inv2.fetch_add(evict, Ordering::AcqRel);
                evict
            },
            |_| panic!("Tier 4 must not run once already-pinned Tier 3 satisfied headroom"),
        );
        assert_eq!(stats_inv2.tiers_executed, 3);
        assert_eq!(
            stats_inv2.incoming_vmm_freed_bytes,
            needed_h100 - (18 * gib + 922 * mib)
        );
        assert!(stats_inv2.free_after_bytes >= needed_h100);

        // 5. Real-GPU RTX 5090 `orbit/orbit` (`washuu`): 32,607 MiB VRAM, 4,906 MiB warm H3.
        let (rtx5090_vram, warm_h3) = (32_607 * mib, 4_906 * mib);
        let fresh_target = compute_pre_llm_relief_target_bytes(true, true, false, Some(26 * gib), rtx5090_vram);
        assert_eq!(fresh_target, rtx5090_vram - crate::server::MIN_DRIVER_OVERHEAD_BYTES);
        assert!(should_demote_incoming_vmm_for_llm_request(rtx5090_vram - warm_h3, fresh_target, warm_h3, false, true, None));
        assert!(!should_demote_incoming_vmm_for_llm_request(free_5090, needed_5090, incoming_5090, false, false, None));
        assert!(!should_demote_incoming_vmm_for_llm_request(free_5090, needed_5090, incoming_5090, false, false, Some(20 * gib)));
        // Already-loaded `qwen3-vl-32b` (`defer_mmproj=true`): multimodal needs 3 GiB for GPU mmproj.
        assert_eq!(compute_pre_llm_relief_target_bytes(false, true, false, None, rtx5090_vram), MMPROJ_PRE_ENCODE_HEADROOM_BYTES);
        assert_eq!(compute_pre_llm_relief_target_bytes(false, true, true, None, rtx5090_vram), 0);
        assert_eq!(compute_pre_llm_relief_target_bytes(false, false, false, None, rtx5090_vram), 0);
    }

    #[test]
    fn low_cgroup_ram_nagyunn_forces_tier3_without_host_copy_and_reclaims_clean_host_cache() {
        let (mib, gib) = (1024u64 * 1024, 1024u64 * 1024 * 1024);

        // 1. Exact `executor_api::admit_llm_offload` parity (incl. `nagyunn` 16894 + 4224 = 21118 MiB).
        for (total, gpu, avail) in [
            (21_118 * mib, 21_118 * mib, 493 * mib), (16_894 * mib, 0, 493 * mib),
            (16_894 * mib, 0, 21_117 * mib), (16_894 * mib, 0, 21_118 * mib),
            (21 * gib + 102 * mib, 9 * gib + 205 * mib, 493 * mib),
            (21 * gib + 102 * mib, 20 * gib, 2 * gib), (21 * gib + 102 * mib, 20 * gib, 4 * gib),
        ] {
            assert_eq!(required_cpu_offload_host_ram_bytes(gpu, total) > avail, executor_api::admit_llm_offload(total, gpu, avail as i64).is_err());
        }

        // 2. Exact `nagyunn` RTX 5090 warm H3 repro (32 GiB VRAM, 9.2 GiB free, 21.1 GiB LLM,
        //    22.8 GiB resident H3 VMM, 493 MiB free cgroup RAM): Tier 3 MUST fire without D2H copy.
        let (free_vram, avail_ram) = (AtomicU64::new(9 * gib + 205 * mib), AtomicU64::new(493 * mib));
        let (needed_llm, resident_h3_vmm) = (21 * gib + 102 * mib, 22 * gib + 819 * mib);
        let gate = |eff| should_demote_incoming_vmm_for_llm_request(eff, needed_llm, resident_h3_vmm, false, false, Some(avail_ram.load(Ordering::Acquire)));
        assert!(gate(free_vram.load(Ordering::Acquire)));
        let stats = relieve_vram_for_llm_load_gated(
            needed_llm, 0, || Some(free_vram.load(Ordering::Acquire)), || 0, |_| 0, gate,
            |shortfall| {
                assert!(!should_capture_vmm_to_host_during_pre_llm_relief(false, shortfall, required_host_ram_for_llm_load_bytes(needed_llm, needed_llm), Some(avail_ram.load(Ordering::Acquire))));
                let evict = shortfall.min(resident_h3_vmm);
                free_vram.fetch_add(evict, Ordering::AcqRel);
                evict
            },
            |_| panic!("Tier 4 must not run once Tier 3 satisfied the 11.9 GiB shortfall"),
        );
        assert_eq!((stats.tiers_executed, stats.incoming_vmm_freed_bytes), (3, needed_llm - (9 * gib + 205 * mib)));
        assert!(stats.free_after_bytes >= needed_llm);

        // 3. Post-relief host trim drops only ~1.52 GiB of 16.4 GiB pinned cache to reach 2 GiB floor.
        let pinned_cache = AtomicU64::new(16 * gib + 410 * mib);
        let req_full = required_host_ram_for_llm_load_bytes(stats.free_after_bytes, needed_llm);
        assert_eq!(req_full, MIN_LLM_LOAD_HOST_RAM_HEADROOM_BYTES);
        let host_stats = relieve_host_ram_for_llm_load_with(
            req_full, || Some(avail_ram.load(Ordering::Acquire)),
            |s| { let d = s.min(pinned_cache.load(Ordering::Acquire)); pinned_cache.fetch_sub(d, Ordering::AcqRel); avail_ram.fetch_add(d, Ordering::AcqRel); d },
            |_| panic!("baked overlay cache must not drop when pinned slabs met headroom"),
            |_| panic!("idle HostRam siblings must not evict when pinned slabs met headroom"),
        );
        assert_eq!((host_stats.avail_before_bytes, host_stats.avail_after_bytes, host_stats.pinned_slabs_freed_bytes), (493 * mib, 2 * gib, 2 * gib - 493 * mib));
        assert!(pinned_cache.load(Ordering::Acquire) > 14 * gib);

        // 4. Residual CPU offload (40 GiB raw, 30 GiB free -> 12.5 GiB RAM) escalates pinned -> baked -> siblings + sweep.
        let (avail_tight, pinned_after_sib) = (AtomicU64::new(500 * mib), AtomicU64::new(0));
        let req_partial = required_host_ram_for_llm_load_bytes(30 * gib, 40 * gib);
        assert_eq!(req_partial, 12 * gib + 512 * mib);
        let partial = relieve_host_ram_for_llm_load_with(
            req_partial, || Some(avail_tight.load(Ordering::Acquire)),
            |s| {
                let held = pinned_after_sib.load(Ordering::Acquire);
                let f = if held > 0 { let d = s.min(held); pinned_after_sib.fetch_sub(d, Ordering::AcqRel); d } else { 4 * gib };
                avail_tight.fetch_add(f, Ordering::AcqRel);
                f
            },
            |_| { avail_tight.fetch_add(3 * gib, Ordering::AcqRel); 3 * gib },
            |stop| { assert!(!stop()); avail_tight.fetch_add(2 * gib, Ordering::AcqRel); pinned_after_sib.store(4 * gib, Ordering::Release); 1 },
        );
        assert_eq!((partial.baked_overlay_host_freed_bytes, partial.host_siblings_evicted), (3 * gib, 1));
        assert!(partial.avail_after_bytes >= req_partial);

        // 5. High-RAM H100 preserves D2H capture; tight host RAM skips capture.
        assert!(should_capture_vmm_to_host_during_pre_llm_relief(true, 37 * gib, 2 * gib, Some(80 * gib)));
        assert!(!should_capture_vmm_to_host_during_pre_llm_relief(true, 9 * gib, 2 * gib, Some(10 * gib)));
        assert!(should_capture_vmm_to_host_during_pre_llm_relief(true, 37 * gib, 2 * gib, None));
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
            resident_vram_bytes: None,
            resident_weight_bytes: 30 * gib,
            loaded_constructions: 1,
            host_rss_bytes: Some(18 * gib),
            peak_host_rss_bytes: Some(18 * gib),
            device: Some(0),
        };
        assert_eq!(
            partial_snap.authoritative_vram_bytes(),
            Some(12 * gib),
            "authoritative CUDA charge must use positive GPU-live telemetry (12 GiB), never 30 GiB total weights"
        );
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

    #[test]
    fn estimate_llm_weights_handles_thin_cozytensors_gguf_assets_missing_component_and_plain_folders() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, ObjectRef, Tensor,
        };
        use tensorfs::store::Store;

        let gib = 1024u64 * 1024 * 1024;
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path().join("store")).unwrap();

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

    #[test]
    fn early_exit_max_layer_matches_exact_tapped_layers_across_all_7_models() {
        let dummy_img = LlmRgbImage::new(2, 2, vec![128; 12]).unwrap();

        // Helper verifying zero off-by-one against `cozy-llama`'s exclusive 0-based count cap:
        // - When `hf_hidden_state_index == false`, every `l_out-{idx}` must satisfy `idx < cap`
        //   and `max(idx) + 1 == cap`.
        // - When `hf_hidden_state_index == true`, HF index `k >= 1` maps to `l_out-(k - 1)`,
        //   so `max(k) == cap`.
        let assert_exact_cap = |name: &str, q: &LlmHiddenStateQuery, expected_cap: usize| {
            assert_eq!(
                q.max_layer,
                Some(expected_cap),
                "{name}: unexpected max_layer"
            );
            assert!(
                !q.include_final_norm && !q.pre_final_norm,
                "{name}: early-exit query must not request FinalNorm/LastPreNorm"
            );
            let max_layer_out = if q.hf_hidden_state_index {
                q.layers
                    .iter()
                    .copied()
                    .filter(|&k| k > 0)
                    .map(|k| k - 1)
                    .max()
                    .expect("at least one transformer layer tapped")
            } else {
                q.layers
                    .iter()
                    .copied()
                    .max()
                    .expect("at least one transformer layer tapped")
            };
            assert_eq!(
                max_layer_out + 1,
                expected_cap,
                "{name}: off-by-one between highest l_out-{max_layer_out} and max_layer={expected_cap}"
            );
            let wire = q.to_prepare_payload();
            assert_eq!(
                wire["max_layer"],
                json!(expected_cap),
                "{name}: wire PrepareRequest payload must serialize max_layer={expected_cap}"
            );
        };

        // 1. Hy-Nomas Qwen2.5-VL-7B: l_out-25 -> max_layer = 26 (skips layers 26..27).
        assert_exact_cap(
            "hy_nomas",
            &LlmHiddenStateQuery::hy_nomas("camera pans left", 0, Some(3584)),
            26,
        );

        // 2. Fibo 2.0 Qwen3-VL-4B: l_out-[4..34] -> max_layer = 35 (skips layer 35).
        assert_exact_cap(
            "fibo2",
            &LlmHiddenStateQuery::fibo2("studio portrait", vec![], Some(15 * 2560)),
            35,
        );

        // 3. MiniMax-H3 & MiniMax-H3-Image Qwen3-VL-32B: l_out-49 -> max_layer = 50 (skips 50..63).
        assert_exact_cap(
            "minimax_h3",
            &LlmHiddenStateQuery::minimax_h3_qwen3_vl(
                "rain on neon street",
                Qwen3VlMode::T2va,
                vec![],
                Some(H3_QWEN3_VL_HIDDEN_DIM),
            ),
            50,
        );
        assert_exact_cap(
            "minimax_h3_image",
            &LlmHiddenStateQuery::minimax_h3_image_qwen3_vl(
                "editorial photo",
                vec![],
                Some(H3_QWEN3_VL_HIDDEN_DIM),
            ),
            50,
        );

        // 4. FLUX.2 Dev Mistral-Small-3.2 (l_out-[9,19,29] -> max_layer = 30) and
        //    FLUX.2 Klein 4B/9B Qwen3 (l_out-[8,17,26] -> max_layer = 27).
        assert_exact_cap(
            "flux2_dev",
            &LlmHiddenStateQuery::flux2("ceramic bowl", Flux2EncoderProfile::Dev),
            30,
        );
        assert_exact_cap(
            "flux2_klein_4b",
            &LlmHiddenStateQuery::flux2("ceramic bowl", Flux2EncoderProfile::Klein4B),
            27,
        );
        assert_exact_cap(
            "flux2_klein_9b",
            &LlmHiddenStateQuery::flux2("ceramic bowl", Flux2EncoderProfile::Klein9B),
            27,
        );

        // 5. FLUX.3 Klein Qwen3-VL-4B: hf layers [4,8,12,16,20,24,28,32] -> l_out-31 -> max_layer = 32.
        assert_exact_cap(
            "flux3_klein",
            &LlmHiddenStateQuery::flux3_klein_qwen3_vl("emerald teapot", Some(20_480)),
            32,
        );

        // 6. Krea 2 Qwen3-VL-4B (T2I & multimodal): l_out-[1,4,..,34] -> max_layer = 35.
        assert_exact_cap(
            "krea2",
            &LlmHiddenStateQuery::krea2_qwen3_vl("alpine lake", Some(30_720)),
            35,
        );
        assert_exact_cap(
            "krea2_with_pictures",
            &LlmHiddenStateQuery::krea2_qwen3_vl_with_pictures(
                "add snow",
                vec![dummy_img],
                true,
                Some(30_720),
            ),
            35,
        );

        // 7. Ideogram 4.6 Qwen3-VL-8B: l_out-[0,3,..,35] -> max_layer = 36 (skips final norm + lm_head).
        assert_exact_cap(
            "ideogram_4_6_t2i",
            &LlmHiddenStateQuery::ideogram_4_6("misty valley", false, Some(53_248)),
            36,
        );
        assert_exact_cap(
            "ideogram_4_6_i2i",
            &LlmHiddenStateQuery::ideogram_4_6("add snow", true, Some(53_248)),
            36,
        );
    }

    #[test]
    fn loading_text_encoder_stage_names_model_when_known() {
        let named = LlmClientConfig {
            model_name: Some("qwen/qwen3-vl-32b@0.1.0".into()),
            ..LlmClientConfig::default()
        };
        assert_eq!(
            loading_text_encoder_stage(&named),
            "loading text encoder (qwen3-vl-32b)"
        );

        let path_fallback = LlmClientConfig {
            model_snapshot: Some(PathBuf::from("/models/qwen3-vl-8b-instruct.gguf")),
            ..LlmClientConfig::default()
        };
        assert_eq!(
            loading_text_encoder_stage(&path_fallback),
            "loading text encoder (qwen3-vl-8b-instruct)"
        );

        let hash_only = LlmClientConfig {
            model_snapshot: Some(PathBuf::from(
                "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            )),
            ..LlmClientConfig::default()
        };
        assert_eq!(loading_text_encoder_stage(&hash_only), "loading text encoder");
    }

    #[test]
    fn gpu_memory_limit_propagates_to_cozy_llama_spawn_args_and_start_command() {
        let gib = 1024_u64 * 1024 * 1024;
        let six_gib = 6 * gib;
        let twenty_four_gib = 24 * gib;
        let sock = PathBuf::from("/tmp/cozy-llama-gpu0.sock");
        let root = PathBuf::from("/tmp/cozy-root");

        // 1. Shared daemon & companion spawn args MUST NOT bake transient `gpu_memory_limit`
        //    into a sticky process-wide `--budget-mb` or `--max-vram-bytes` flag; per-session
        //    caps ride `Command::Start.gpu_memory_limit` so `6 -> 24 GiB` and `24 -> 6 GiB`
        //    both work cleanly on the same daemon.
        let capped_cfg = LlmClientConfig {
            gpu_memory_limit: Some(six_gib),
            ..LlmClientConfig::default()
        };
        let shared_args: Vec<String> = shared_daemon_spawn_args(&sock, &root, &capped_cfg)
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        // Default shared daemon preserves warm TEs under VRAM-aware LRU (`--max-loaded 8`),
        // while explicit `shared_daemon_max_loaded: Some(1)` still enforces `--max-loaded 1`.
        assert!(
            shared_args
                .windows(2)
                .any(|w| w == ["--max-loaded", &MULTI_TE_DEFAULT_MAX_LOADED.to_string()])
        );
        assert!(!shared_args.iter().any(|a| a == "--budget-mb"));
        assert!(!shared_args.iter().any(|a| a == "--max-vram-bytes"));

        let single_slot_cfg = LlmClientConfig {
            shared_daemon: true,
            shared_daemon_max_loaded: Some(1),
            ..LlmClientConfig::default()
        };
        assert!(!single_slot_cfg.is_multi_te_lru());
        let single_args: Vec<String> = shared_daemon_spawn_args(&sock, &root, &single_slot_cfg)
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert!(single_args.windows(2).any(|w| w == ["--max-loaded", "1"]));
        assert!(LlmClientConfig::from_env().is_multi_te_lru());
        assert!(!LlmClientConfig::default().is_multi_te_lru());

        let multi_te_cfg = LlmClientConfig {
            shared_daemon_max_vram_bytes: Some(twenty_four_gib),
            gpu_memory_limit: Some(six_gib),
            ..LlmClientConfig::default()
        };
        let multi_te_args: Vec<String> = shared_daemon_spawn_args(&sock, &root, &multi_te_cfg)
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert!(
            multi_te_args
                .windows(2)
                .any(|w| w == ["--max-vram-bytes", &twenty_four_gib.to_string()]),
            "explicit multi-TE --max-vram-bytes must not be permanently clamped by a transient 6 GiB session"
        );
        assert!(!multi_te_args.iter().any(|a| a == "--budget-mb"));

        let comp_args: Vec<String> = companion_llama_spawn_args(&sock, &root)
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert!(!comp_args.iter().any(|a| a == "--budget-mb"));
        assert!(!comp_args.iter().any(|a| a == "--max-vram-bytes"));

        // 2. `CozyLlamaClient::handshake` sends `Start.gpu_memory_limit == Some(6 GiB)`, and
        //    consecutive `apply_gpu_memory_limit` calls send `Start` in BOTH directions
        //    (`6 -> 24 GiB`, `24 -> 6 GiB`, `6 -> None`) over the live stream.
        struct MockStartStream {
            sent: Vec<u8>,
            responses: std::collections::VecDeque<Vec<u8>>,
            cur_resp: std::io::Cursor<Vec<u8>>,
        }
        impl MockStartStream {
            fn new(start_replies: usize) -> Self {
                let hello = executor_api::Frame {
                    reply: "hello".into(),
                    ok: true,
                    ..Default::default()
                };
                let mut responses = std::collections::VecDeque::new();
                let mut buf = Vec::new();
                executor_api::write_frame(&mut buf, &hello).unwrap();
                responses.push_back(buf);
                for _ in 0..start_replies {
                    let start = executor_api::Frame {
                        reply: "start".into(),
                        ok: true,
                        ..Default::default()
                    };
                    let mut buf = Vec::new();
                    executor_api::write_frame(&mut buf, &start).unwrap();
                    responses.push_back(buf);
                }
                Self {
                    sent: Vec::new(),
                    responses,
                    cur_resp: std::io::Cursor::new(Vec::new()),
                }
            }
        }
        impl io::Read for MockStartStream {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let n = self.cur_resp.read(buf)?;
                if n > 0 {
                    return Ok(n);
                }
                if let Some(next) = self.responses.pop_front() {
                    self.cur_resp = std::io::Cursor::new(next);
                    return self.cur_resp.read(buf);
                }
                Ok(0)
            }
        }
        impl io::Write for MockStartStream {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.sent.extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        impl LlmIpcStream for MockStartStream {}

        let mock = MockStartStream::new(4);
        let mut client = CozyLlamaClient::from_stream_with_devices(
            mock,
            "cuda:0",
            "test-qwen3vl",
            DEFAULT_LLM_MAX_OUTPUT_BYTES,
            None,
        )
        .with_gpu_memory_limit(Some(six_gib));
        client.handshake(None, None, None).unwrap();
        client.apply_gpu_memory_limit(Some(twenty_four_gib)).unwrap();
        client.apply_gpu_memory_limit(Some(six_gib)).unwrap();
        client.apply_gpu_memory_limit(None).unwrap();

        let mut reader = std::io::Cursor::new(client.stream.sent);
        let raw_hello = executor_api::read_frame(&mut reader).unwrap().unwrap();
        assert!(matches!(Command::decode(&raw_hello).unwrap(), Command::Hello));
        for expected in [Some(six_gib), Some(twenty_four_gib), Some(six_gib), None] {
            let raw_start = executor_api::read_frame(&mut reader).unwrap().unwrap();
            match Command::decode(&raw_start).unwrap() {
                Command::Start(start) => assert_eq!(start.gpu_memory_limit, expected),
                other => panic!("expected Command::Start, got {other:?}"),
            }
        }

        // 3. GV-82 cap share: `Command::Start.gpu_memory_limit` sends `cap - worker_committed`
        //    (e.g. `6 GiB - 3.5 GiB = 2.5 GiB`, floor `Some(1)` at/above cap, `Some(6 GiB)` idle).
        let committed_3_5_gib = 3 * gib + gib / 2;
        let expected_2_5_gib = 2 * gib + gib / 2;
        let share_with_3_5 =
            compute_cozy_llama_start_gpu_memory_limit(Some(six_gib), committed_3_5_gib);
        let share_at_cap = compute_cozy_llama_start_gpu_memory_limit(Some(six_gib), six_gib);
        let share_empty = compute_cozy_llama_start_gpu_memory_limit(Some(six_gib), 0);
        let mut gv82_client = CozyLlamaClient::from_stream_with_devices(
            MockStartStream::new(3),
            "cuda:0",
            "gv82-qwen3vl",
            DEFAULT_LLM_MAX_OUTPUT_BYTES,
            None,
        )
        .with_gpu_memory_limit(share_with_3_5);
        gv82_client.handshake(None, None, None).unwrap();
        gv82_client.apply_gpu_memory_limit(share_at_cap).unwrap();
        gv82_client.apply_gpu_memory_limit(share_empty).unwrap();
        let mut gv82_reader = std::io::Cursor::new(gv82_client.stream.sent);
        let _ = executor_api::read_frame(&mut gv82_reader).unwrap().unwrap();
        for expected in [Some(expected_2_5_gib), Some(1), Some(six_gib)] {
            let raw_start = executor_api::read_frame(&mut gv82_reader).unwrap().unwrap();
            match Command::decode(&raw_start).unwrap() {
                Command::Start(start) => assert_eq!(start.gpu_memory_limit, expected),
                other => panic!("expected Command::Start, got {other:?}"),
            }
        }
    }

    #[test]
    fn cozy_llama_start_gpu_memory_limit_subtracts_worker_committed_vram() {
        let gib = 1024_u64 * 1024 * 1024;
        let six_gib = 6 * gib;
        let committed_3_5_gib = 3 * gib + gib / 2;
        let expected_2_5_gib = 2 * gib + gib / 2;

        // Under a 6 GiB cap with 3.5 GiB committed in the worker, cozy-llama receives 2.5 GiB.
        assert_eq!(
            compute_cozy_llama_start_gpu_memory_limit(Some(six_gib), committed_3_5_gib),
            Some(expected_2_5_gib)
        );
        assert_eq!(
            compute_cozy_llama_start_gpu_memory_limit(Some(six_gib), 0),
            Some(six_gib)
        );
        // When worker committed meets or exceeds cap, floor at Some(1) (never Some(0) / None).
        assert_eq!(
            compute_cozy_llama_start_gpu_memory_limit(Some(six_gib), six_gib),
            Some(1)
        );
        assert_eq!(
            compute_cozy_llama_start_gpu_memory_limit(Some(six_gib), 7 * gib),
            Some(1)
        );
        // Uncapped workers remain uncapped.
        assert_eq!(
            compute_cozy_llama_start_gpu_memory_limit(None, committed_3_5_gib),
            None
        );
        assert_eq!(
            compute_cozy_llama_start_gpu_memory_limit(Some(0), committed_3_5_gib),
            None
        );
    }

    #[test]
    fn partial_offload_snapshot_charges_gpu_live_not_total_weights_and_falls_back_only_without_telemetry()
    {
        let gib: u64 = 1024 * 1024 * 1024;
        let mib: u64 = 1024 * 1024;

        // 1. Partial offload (Codex credit_probe.rs): 12 GiB live GPU + 18 GiB CPU = 30 GiB total.
        //    Positive GPU allocator telemetry MUST win over total `resident_weight_bytes`.
        let partial = LlmMemorySnapshot {
            allocator: Some(LlmAllocatorSnapshot {
                live_bytes: 12 * gib,
                peak_bytes: 12 * gib,
                active_allocations: 10,
                ..Default::default()
            }),
            vram_live_bytes: Some(12 * gib),
            resident_vram_bytes: None,
            resident_weight_bytes: 30 * gib,
            loaded_constructions: 1,
            host_rss_bytes: Some(18 * gib),
            peak_host_rss_bytes: Some(18 * gib),
            device: Some(0),
        };
        assert_eq!(partial.authoritative_vram_bytes(), Some(12 * gib));
        assert_eq!(
            releasable_llm_vram_credit_bytes(true, 0, Some(&partial), None),
            12 * gib - 512 * mib
        );
        let cache = SharedLlmClientCache::new();
        cache.record_memory_snapshot(Some(partial));
        assert_eq!(
            cache.live_vram_bytes(),
            12 * gib,
            "SharedLlmClientCache must record 12 GiB GPU-live VRAM, not 30 GiB total weights"
        );
        assert_eq!(cache.live_host_ram_bytes(), 18 * gib);

        // 2. Wire JSON decode with `resident_vram_bytes` included (as emitted by cozy-llama).
        let raw_mem = json!({
            "allocator": { "live_bytes": 12 * gib, "active_allocations": 10 },
            "vram_live_bytes": 12 * gib,
            "resident_vram_bytes": 12 * gib,
            "resident_weight_bytes": 30 * gib,
            "loaded_constructions": 1,
            "host_rss_bytes": 18 * gib,
            "device": 0,
        });
        let parsed = LlmMemorySnapshot::from_frame_memory(raw_mem.as_object())
            .expect("parse cozy-llama memory snapshot");
        assert_eq!(parsed.resident_vram_bytes, Some(12 * gib));
        assert_eq!(parsed.authoritative_vram_bytes(), Some(12 * gib));

        // 3. Non-varena / Metal split model (`vram_live_bytes == Some(0)`): falls back to
        //    GPU-only `resident_vram_bytes` (12 GiB), never 30 GiB total weights.
        let metal_split = LlmMemorySnapshot {
            vram_live_bytes: Some(0),
            resident_vram_bytes: Some(12 * gib),
            resident_weight_bytes: 30 * gib,
            loaded_constructions: 1,
            device: Some(0),
            ..Default::default()
        };
        assert_eq!(metal_split.authoritative_vram_bytes(), Some(12 * gib));

        // 4. Legacy non-varena / Metal snapshot omitting `resident_vram_bytes`: falls back to
        //    `resident_weight_bytes` ONLY because positive allocator telemetry is unavailable.
        let legacy_metal = LlmMemorySnapshot {
            vram_live_bytes: Some(0),
            resident_vram_bytes: None,
            resident_weight_bytes: 8 * gib,
            loaded_constructions: 1,
            device: Some(0),
            ..Default::default()
        };
        assert_eq!(legacy_metal.authoritative_vram_bytes(), Some(8 * gib));

        // 5. 100% CPU-offloaded split model (`vram_live_bytes == 0`, `resident_vram_bytes == 0`,
        //    30 GiB on CPU) reports 0 B GPU VRAM, NOT 30 GiB!
        let full_cpu_offload = LlmMemorySnapshot {
            vram_live_bytes: Some(0),
            resident_vram_bytes: Some(0),
            resident_weight_bytes: 30 * gib,
            loaded_constructions: 1,
            device: Some(0),
            ..Default::default()
        };
        assert_eq!(full_cpu_offload.authoritative_vram_bytes(), Some(0));

        // 6. Explicit CPU device (`device < 0`) and unloaded (`loaded_constructions == 0`) report 0.
        let cpu_device = LlmMemorySnapshot {
            vram_live_bytes: Some(0),
            resident_vram_bytes: None,
            resident_weight_bytes: 10 * gib,
            loaded_constructions: 1,
            device: Some(-1),
            ..Default::default()
        };
        assert_eq!(cpu_device.authoritative_vram_bytes(), Some(0));

        let unloaded = LlmMemorySnapshot {
            vram_live_bytes: Some(0),
            resident_vram_bytes: Some(0),
            resident_weight_bytes: 0,
            loaded_constructions: 0,
            device: Some(0),
            ..Default::default()
        };
        assert_eq!(unloaded.authoritative_vram_bytes(), Some(0));
        assert_eq!(unloaded.verified_unloaded(512 * mib), Some(true));
    }

    /// A stub shared `cozy-llama` daemon on a real local socket: `Hello` and `Start` succeed and
    /// report `memory`; `Release` drops the connection while `fail` is set, and otherwise
    /// empties the residency (the reply comes from the following `Hello`).
    #[cfg(unix)]
    fn spawn_stub_shared_daemon(endpoint: &Path, memory: Arc<Mutex<Value>>, fail: Arc<AtomicBool>) {
        let listener = platform::ipc::LocalListener::bind(endpoint).expect("bind stub daemon");
        std::thread::spawn(move || {
            while let Ok(mut stream) = listener.accept() {
                while let Ok(Some(raw)) = read_frame(&mut stream) {
                    let reply = match serde_json::from_slice::<Command>(&raw).expect("command") {
                        Command::Hello => json!({
                            "reply": "hello",
                            "ok": true,
                            "pid": std::process::id(),
                            "memory": memory.lock().unwrap().clone(),
                        }),
                        Command::Start(_) => json!({"reply": "start", "ok": true}),
                        Command::Release(_) if fail.load(Ordering::Acquire) => break,
                        Command::Release(_) => {
                            *memory.lock().unwrap() = json!({
                                "loaded_constructions": 0,
                                "vram_live_bytes": 0,
                                "resident_vram_bytes": 0,
                                "device": 0,
                            });
                            continue;
                        }
                        other => panic!("unexpected command {other:?}"),
                    };
                    if write_frame(&mut stream, &reply).is_err() {
                        break;
                    }
                }
            }
        });
    }

    #[cfg(unix)]
    #[test]
    fn failed_release_to_shared_daemon_keeps_residency_until_a_confirmed_snapshot() {
        let gib = 1024 * 1024 * 1024u64;
        let dir = tempfile::tempdir().unwrap();
        let endpoint = dir.path().join("cozy-llama.sock");
        let resident =
            json!({"loaded_constructions": 3, "resident_vram_bytes": 12 * gib, "device": 0});
        let held = LlmMemorySnapshot::from_frame_memory(resident.as_object()).unwrap();
        let memory = Arc::new(Mutex::new(resident));
        let fail = Arc::new(AtomicBool::new(true));
        spawn_stub_shared_daemon(&endpoint, Arc::clone(&memory), Arc::clone(&fail));
        let assert_still_held = |cache: &SharedLlmClientCache| {
            assert_eq!(cache.last_memory_snapshot(), Some(held.clone()));
            assert_eq!(cache.loaded_vram_bytes.load(Ordering::Acquire), 12 * gib);
            assert_eq!(
                cache.shared_daemon_target(),
                Some((endpoint.clone(), std::process::id()))
            );
            assert_eq!(cache.idle_reclaimable_vram_bytes(|_| None), 12 * gib);
        };

        // 1. The cached client's Release fails: the daemon still holds its TEs.
        let cache = SharedLlmClientCache::new();
        let stream = connect_local_stream(&endpoint).unwrap();
        let mut client = CozyLlamaClient::from_stream_with_devices(
            stream,
            "cuda:0",
            "te-a",
            DEFAULT_LLM_MAX_OUTPUT_BYTES,
            None,
        );
        client.endpoint_path = Some(endpoint.clone());
        client.handshake_inner(None, None, None, None).unwrap();
        cache.record_memory_snapshot(client.last_memory_snapshot().cloned());
        *cache.slot.lock().unwrap() = Some(client);
        assert!(
            cache
                .release_idle_constructions(0, &["te-a".to_owned()])
                .is_err()
        );
        assert_still_held(&cache);

        // 2. The detached retry fails too, and keeps the daemon target for the next one.
        assert!(
            cache
                .release_idle_constructions(0, &["*".to_owned()])
                .is_err()
        );
        assert_still_held(&cache);

        // 3. Only the daemon's confirming snapshot zeroes the residency.
        fail.store(false, Ordering::Release);
        cache
            .release_idle_constructions(0, &["*".to_owned()])
            .unwrap();
        assert_eq!(cache.loaded_vram_bytes.load(Ordering::Acquire), 0);
        assert_eq!(cache.idle_reclaimable_vram_bytes(|_| None), 0);
    }
}
