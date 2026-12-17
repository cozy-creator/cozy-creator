//! Drop-in `executor-api` IPC server speaking TensorD's exact 4-byte big-endian length-prefixed
//! JSON wire protocol (`executor_api::{read_frame, write_frame, Frame, Hello, Outcome, ...}`) over
//! cross-platform `platform::ipc` transport (Unix domain sockets on Linux/macOS, overlapped Windows
//! Named Pipes on Windows).
//!
//! Handles every `executor_api::Command` (`Hello`, `Start`, `Load`, `PrepareRequest`, `Cancel`,
//! `Invoke`, `Map`, `Release`, `Preview`, `Fork`) with zero Python or PyTorch runtime overhead,
//! executing real `flux-2` and `sdxl` inference pipelines with live progress frames, PNG spool
//! artifacts, and canonical `result.canonical` + SHA-256 `ResultRef` output.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak, mpsc};
use std::time::{Duration, Instant};

pub use executor_api::{
    CUDA_CONTEXT_POISONED_CODE, MAX_FRAME, frame_cuda_poisoned_reason, is_sticky_cuda_fault,
    read_frame, write_frame,
};
use executor_api::{
    Answer, CheckpointItem, Command, Event, Frame, Hello, Kind, Level, LoadFacts, Metrics, Outcome,
    Output, RESULT_DOCUMENT, ResidencyTier, ResidentModel, ResultRef, SEALED_ENV_NAMES,
};
use platform::ipc::{LocalListener, LocalStream};
use platform::process::{Birth, Exact};
use serde::Serialize;
use serde_json::{Value, json};
use tensorfs::sha256::hex_digest;
use tensorfs::store::{Checkpoint, ObjectFetcher, Store};

use crate::anima_app::AnimaRequestExtras;
use crate::birefnet_app::{
    BiRefNetRequest, run_birefnet_synthetic_pipeline, write_birefnet_spool_outputs,
};
use crate::dispatch::{ResolvedModel, resolve_model};
use crate::face_identity_app::{
    FaceIdentityBindings, FaceIdentityRequest, extract_face_identity_bindings,
    run_face_identity_synthetic_pipeline, write_face_identity_spool_outputs,
};
use crate::fibo2_app::Fibo2RequestExtras;
#[cfg(feature = "cuda")]
use crate::fibo2_app::extract_fibo2_lora_slots;
use crate::ideogram_4_6_app::Ideogram46RequestExtras;
use crate::hy_nomas_app::{
    HyNomasRequest, run_hy_nomas_synthetic_pipeline, write_hy_nomas_spool_outputs,
};
#[cfg(feature = "cuda")]
use crate::ideogram_4_6_app::extract_ideogram46_lora_slots;
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::flux2_app;
use crate::flux2_app::{Flux2RequestExtras, default_flux2_guidance};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::flux2_app::extract_flux2_lora_slots;
use crate::flux3_klein_app::Flux3KleinRequestExtras;
use crate::hidream_o1_app::HiDreamO1RequestExtras;
#[cfg(feature = "cuda")]
use crate::hunyuan_image_3_app::extract_hunyuan_image_3_lora_slots;
use crate::hunyuan_image_3_app::HunyuanImage3RequestExtras;
use crate::kandinsky_6_app::{
    Kandinsky6Request, run_kandinsky6_synthetic_pipeline, write_kandinsky6_spool_outputs,
};
use crate::krea2_app::Krea2RequestExtras;
use crate::llm_client::{
    CancelFlag, Flux2EncoderProfile, LlmClientConfig, LlmHiddenStateQuery, ModelNeedRelay,
    Qwen3VlMode, SharedLlmClientCache, extract_checkpoint_digest,
};
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
use crate::llm_client::{CozyLlamaClient, LlmMemorySnapshot, WarmLoadedTeEntry};
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
use crate::llm_client::{
    SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES, shared_daemon_socket_path,
    soft_unload_verified_freed_with_rpc, terminate_shared_daemon_pid,
};
use crate::ltx25_app::{
    Ltx25Request, run_ltx25_synthetic_pipeline, write_ltx25_spool_outputs,
};
use crate::media_io::ImageFormat;
use crate::minimax_h3_app::{
    MinimaxH3Request, MinimaxH3UpscaleRequest, is_minimax_h3_upscale_entrypoint,
    run_minimax_h3_synthetic_pipeline, run_minimax_h3_upscale_synthetic_pipeline,
    write_minimax_h3_spool_outputs,
};
use crate::minimax_h3_image_app::MinimaxH3ImageRequest;
use crate::model_need::{AnswerDemux, IpcObjectFetcher, SharedWriter, SwappableObjectFetcher};
use crate::moss_image_app::MossImageRequestExtras;
use crate::node_daemon::{DemotableLaneModel, GpuLaneScheduler, NodeDaemonState};
use crate::orbit_app::{
    OrbitRequest, is_orbit_request, run_orbit_synthetic_pipeline, write_orbit_spool_outputs,
};
use crate::p_h3_image_app::PH3ImageRequest;
use crate::pre_encode::PreEncodeRequestGuard;
use crate::quantize::{self, QuantizeRequest};
use crate::qwen_image_2_app::{QwenImage2RequestExtras, format_qwen_image_2_effective_prompt};
use crate::relayvsr_app::{
    RelayVsrRequest, run_relayvsr_synthetic_pipeline, write_relayvsr_spool_outputs,
};
use crate::sdxl_app::SdxlRequestExtras;
use crate::upscale_dat2_app::{
    UpscaleDat2Request, run_upscale_dat2_synthetic_pipeline, write_upscale_dat2_spool_outputs,
};
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
use crate::vram_authority::{
    AdmissionAction, AdmissionPolicy, CudnnAndGraphPool, LlmSidecarResidency, SharedFlux2VaePool,
    VmmScratchPoolHandle,
};
use crate::vram_authority::{GpuMemoryAuthority, LlmMemorySource, ModelResidencyTier};
use crate::warm_cache::{
    ConstructionWarmCache, WarmDemoteOutcome, WarmResidency, component_weights_fingerprint,
};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::warm_cache::{SharedFlux2VaeCache, WarmRunner};
use crate::wasm_host::{
    BuiltinCaller, CompiledWasmPlugin, EventSink, WIT_CONTRACT_VERSION, WasmError, WasmHostEvent,
    WasmInvokeContext, WasmSandboxConfig,
};
use strassen::internal::graph::{
    BlockStreamSchedule, ScheduleVerification, VmmBudget, build_block_stream_schedule,
    verify_schedule,
};
use strassen::internal::kernels::{KernelRegistry, QuantLane, SmArch};
use crate::dispatch::ModelFamily;
use strassen::DenoiseGeometry;
#[cfg(test)]
use strassen::DitArchitecture;
use strassen::internal::tokenizer::{EncodeOptions, EncodedSequence, Tokenizer};
use strassen::internal::weights::{CheckpointResolver, ResolvedModelWeights};
use strassen::{Error, Result};

/// Default consumer-GPU VRAM budget (6 GiB) when TensorD does not supply a cap.
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// Optional in-process hook handling `cozy:package/host.call-builtin` when running outside
/// Engine's `ChildCall` broker (for example in standalone socket mode or contract tests).
pub type BuiltinHandler =
    Arc<dyn Fn(&str, &str) -> std::result::Result<String, String> + Send + Sync>;

/// Configuration for the `cozy-runtime` executor server process.
#[derive(Clone)]
pub struct ServerConfig {
    /// Fallback planning VRAM budget used when no explicit cap is supplied and live CUDA
    /// device memory cannot be queried (e.g. CPU-only builds or `--cpu-smoke` mode).
    pub default_vram_bytes: u64,
    /// Optional explicit hard VRAM cap from `--vram-gib`. When `None`, live CUDA workers leave
    /// `varena` uncapped unless `Start.gpu_memory_limit` or `Start.display_limit` provides a
    /// cap, and query the GPU's actual total VRAM via `cuDeviceTotalMem_v2` for planning budgets.
    pub explicit_vram_cap_bytes: Option<u64>,
    pub target_arch: SmArch,
    /// `true` only when the operator explicitly passed `--arch <SM>` on the CLI. When `false`,
    /// live CUDA workers query `CudaBlockGraphRuntime::query_device_sm_code` and auto-select the
    /// live GPU's SM architecture before locating the Strassen kernel sidecar.
    pub target_arch_explicit: bool,
    pub transport_challenge: String,
    pub root: Option<PathBuf>,
    pub sidecar_path: Option<PathBuf>,
    /// Explicit opt-in deterministic CPU smoke/contract mode for testing the full
    /// `Load -> PrepareRequest -> Invoke -> Progress -> PNG/MP4 + result.canonical + ResultRef`
    /// wire contract without a CUDA GPU. Defaults to `false` so production never fakes GPU runs.
    pub cpu_smoke_mode: bool,
    /// Optional explicit host-RAM cap (bytes) for retaining demoted `Map(Level::Ram)` warm
    /// runners in host memory for fast PCIe/unified-memory reload. When `None`, workers derive a
    /// safe budget dynamically from `varena::ledger::host::budget()` across CUDA, Metal, and CPU
    /// builds (evicting LRU host-RAM runners whenever room is tight, or returning `0` if host
    /// memory telemetry is unreadable).
    pub host_ram_budget_bytes: Option<u64>,
    /// `cozy-llama` IPC client & precomputed hidden-state override configuration (`minimax-h3`,
    /// `flux-2`). Refuses silent fallback to random embeddings unless `allow_synthetic_fallback`
    /// is explicitly set.
    pub llm_client: LlmClientConfig,
    /// Optional CLI-configured `.wasm` plugin path (used if `Start.wasm_module` is omitted).
    pub wasm_module: Option<PathBuf>,
    /// Optional expected SHA-256 for `wasm_module`.
    pub wasm_sha256: Option<String>,
    /// Sandbox resource limits (memory ceiling, fuel budget, epoch cancellation interval) for
    /// `.wasm` plugin invocations.
    pub wasm_sandbox: WasmSandboxConfig,
    /// Optional host callback for `cozy:package/host.call-builtin` (overrides Engine `ChildCall`).
    pub builtin_handler: Option<BuiltinHandler>,
    /// When `true`, disables advertising `Hello::multi_lane` and refuses `Command::OpenLane`
    /// (used for backward-compatibility / legacy single-lane testing).
    pub disable_multi_lane: bool,
    /// When `true`, this process is an isolated custom-GPU-kernel `.wasm` child worker
    /// (`cozy __cozy_wasm_gpu_worker`, `#4591`) with its own dedicated CUDA/Metal context,
    /// zero multi-lane sharing, and fail-closed `wasm_module` requirement.
    pub isolated_custom_gpu_kernel_worker: bool,
}

impl std::fmt::Debug for ServerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServerConfig")
            .field("default_vram_bytes", &self.default_vram_bytes)
            .field("explicit_vram_cap_bytes", &self.explicit_vram_cap_bytes)
            .field("target_arch", &self.target_arch)
            .field("target_arch_explicit", &self.target_arch_explicit)
            .field("root", &self.root)
            .field("sidecar_path", &self.sidecar_path)
            .field("cpu_smoke_mode", &self.cpu_smoke_mode)
            .field("wasm_module", &self.wasm_module)
            .field("wasm_sha256", &self.wasm_sha256)
            .field("wasm_sandbox", &self.wasm_sandbox)
            .field("has_builtin_handler", &self.builtin_handler.is_some())
            .field(
                "isolated_custom_gpu_kernel_worker",
                &self.isolated_custom_gpu_kernel_worker,
            )
            .finish_non_exhaustive()
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            default_vram_bytes: DEFAULT_VRAM_BUDGET_BYTES,
            explicit_vram_cap_bytes: None,
            target_arch: SmArch::Sm120,
            target_arch_explicit: false,
            transport_challenge: String::new(),
            root: None,
            sidecar_path: None,
            cpu_smoke_mode: false,
            host_ram_budget_bytes: None,
            llm_client: LlmClientConfig {
                auto_spawn: true,
                shared_daemon: true,
                ..LlmClientConfig::default()
            },
            wasm_module: None,
            wasm_sha256: None,
            wasm_sandbox: WasmSandboxConfig::default(),
            builtin_handler: None,
            disable_multi_lane: false,
            isolated_custom_gpu_kernel_worker: false,
        }
    }
}

#[derive(Serialize)]
struct StartFields {
    executor: &'static str,
    target_arch: SmArch,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    native_kernels: usize,
    fatbin_budget_mib: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    wasm_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    wasm_wit: Option<&'static str>,
}

#[derive(Serialize)]
struct LoadFields {
    variant: String,
    family: ModelFamily,
    lane: QuantLane,
    slots: usize,
    has_vae: bool,
    has_tokenizer: bool,
    has_text_encoder: bool,
    has_pdd8_turbo: bool,
}

/// Output asset layout derived from `Start.package_interface` (default: `images` list).
#[derive(Debug, Clone, PartialEq, Eq)]
enum OutputSchema {
    Single(String),
    List(String),
}

impl OutputSchema {
    fn output_id(&self, idx: usize) -> String {
        match self {
            Self::Single(field) => field.clone(),
            Self::List(field) => format!("{field}[{idx}]"),
        }
    }
}

struct LoadedSlot {
    #[allow(dead_code)]
    slot_name: String,
    #[allow(dead_code)]
    checkpoint: Arc<Checkpoint>,
    #[allow(dead_code)]
    snapshot_path: Option<PathBuf>,
    #[allow(dead_code)]
    store_path: Option<PathBuf>,
}

struct DitLoadedPlan {
    weights: ResolvedModelWeights,
    default_schedule: BlockStreamSchedule,
    verification: ScheduleVerification,
    default_activation_bytes: u64,
}

struct LoadedConstruction {
    /// Package application name bound to this construction (`Binding::application`), allowing one
    /// unified `cozy-runtime` process per GPU lane to serve multiple distinct apps concurrently.
    application: String,
    /// Parsed `cozy.package.interface/1` document for this construction's package (if supplied on
    /// `Load` or matched via `api::builtins::find_by_application`).
    package_interface: Option<Value>,
    model: ResolvedModel,
    dit_plan: Option<DitLoadedPlan>,
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    primary_checkpoint: Arc<Checkpoint>,
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    vae_checkpoint: Option<Arc<Checkpoint>>,
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    vae_explicit: bool,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    audio_vae_checkpoint: Option<Arc<Checkpoint>>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pdd8_checkpoint: Option<Arc<Checkpoint>>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    regenerate_lora_checkpoint: Option<Arc<Checkpoint>>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    connectors_checkpoint: Option<Arc<Checkpoint>>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    text_connector_checkpoint: Option<Arc<Checkpoint>>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    flash_vsr_checkpoint: Option<Arc<Checkpoint>>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    latent_upsampler_checkpoint: Option<Arc<Checkpoint>>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    vocoder_checkpoint: Option<Arc<Checkpoint>>,
    text_encoder_binding: Option<(PathBuf, Option<PathBuf>, String)>,
    text_encoder_weights_fingerprint: Option<String>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    upsampler_binding: Option<(PathBuf, Option<PathBuf>, String)>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    edit_upsampler_binding: Option<(PathBuf, Option<PathBuf>, String)>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    expander_binding: Option<(PathBuf, Option<PathBuf>, String, Arc<Checkpoint>)>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    magic_prompt_lora_binding: Option<(PathBuf, Option<PathBuf>, String, Arc<Checkpoint>)>,
    tokenizer: Option<Arc<Tokenizer>>,
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    tokenizer_2: Option<Arc<Tokenizer>>,
    #[allow(dead_code)]
    slots: BTreeMap<String, LoadedSlot>,
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    face_identity_bindings: FaceIdentityBindings,
    /// Fallback TensorFS store root (`ServerConfig.root`) used when opening per-invoke
    /// `weights: true` checkpoints delivered in `Invoke.sources` (such as `moss-image`'s
    /// `edit_lora` slot).
    #[allow(dead_code)]
    store_root: Option<PathBuf>,
    warm_level: Option<Level>,
    warm_runner: Arc<ConstructionWarmCache>,
}

/// Cross-lane demotion hook linking a [`LoadedConstruction`]'s [`ConstructionWarmCache`] into
/// [`NodeDaemonState`] so a multi-GPU Ulysses gang job can demote idle sibling GPU models to
/// shared Host RAM without IPC roundtrips or lock inversions.
struct WarmCacheDemoter {
    construction: String,
    #[cfg_attr(any(feature = "cuda", feature = "metal"), allow(dead_code))]
    family: ModelFamily,
    warm_runner: Weak<ConstructionWarmCache>,
    fallback_gpu_id: i32,
    estimated_vram_bytes: u64,
}

impl DemotableLaneModel for WarmCacheDemoter {
    fn construction_name(&self) -> &str {
        &self.construction
    }

    fn gpu_ids(&self) -> Vec<i32> {
        let Some(cache) = self.warm_runner.upgrade() else {
            return vec![self.fallback_gpu_id];
        };
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        {
            let mut devs: Vec<i32> = cache
                .with_runner(WarmRunner::engines)
                .unwrap_or_default()
                .iter()
                .map(|e| e.device_ordinal())
                .collect();
            devs.sort_unstable();
            devs.dedup();
            if !devs.is_empty() {
                return devs;
            }
        }
        if let Some(key) = cache.cached_key() {
            return vec![key.device];
        }
        vec![self.fallback_gpu_id]
    }

    fn is_alive(&self) -> bool {
        self.warm_runner.strong_count() > 0
    }

    fn is_gpu_resident(&self) -> bool {
        self.warm_runner
            .upgrade()
            .and_then(|c| c.residency())
            == Some(WarmResidency::Gpu)
    }

    fn is_host_ram_resident(&self) -> bool {
        self.warm_runner
            .upgrade()
            .and_then(|c| c.residency())
            == Some(WarmResidency::HostRam)
    }

    fn demote_to_host_ram(&self) -> u64 {
        let Some(cache) = self.warm_runner.upgrade() else {
            return 0;
        };
        if cache.residency() != Some(WarmResidency::Gpu) {
            return 0;
        }
        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            if cache
                .demote_to_ram_or_evict(
                    WarmRunner::supports_host_ram_demotion,
                    WarmRunner::release_gpu_ephemera,
                )
                .is_changed()
            {
                return self.estimated_vram_bytes;
            }
            0
        }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            let can_demote = family_supports_host_ram_demotion(self.family);
            if cache
                .demote_to_ram_or_evict(|_| can_demote, |_| {})
                .is_changed()
            {
                self.estimated_vram_bytes
            } else {
                0
            }
        }
    }
}

impl LoadedConstruction {
    fn clear_warm_runner(&self, reclaim_device_idle: bool) {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        if let Some(device) = self.warm_runner.clear() {
            if reclaim_device_idle {
                reclaim_gpu_idle(device);
            }
        }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            let _ = (self.warm_runner.clear(), reclaim_device_idle);
        }
    }

    /// Demote the warm GPU runner to host RAM (`Map(Level::Ram)`): for VMM-backed runners,
    /// releases ephemeral GPU buffers, cached `StepGraph` persistent `DeviceBuf`s, shared VAE
    /// strong refs, and targeted VMM weight pages (`Engine::reclaim_own_vmm_weights`) while
    /// keeping sibling `Level::Gpu` models' resident VRAM pages untouched. For non-VMM runners
    /// (`BiRefNet`, `UpscaleDat2`, `FaceIdentity`), drops the runner outside the lock (`EvictedToCold`)
    /// so non-VMM GPU weights are genuinely freed instead of becoming un-evictable `HostRam` zombies.
    fn demote_warm_runner_to_ram(&self, reclaim_device_idle: bool) -> WarmDemoteOutcome {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            let outcome = self.warm_runner.demote_to_ram_or_evict(
                WarmRunner::supports_host_ram_demotion,
                WarmRunner::release_gpu_ephemera,
            );
            if let Some(device) = outcome.device()
                && reclaim_device_idle
            {
                reclaim_gpu_idle(device);
            }
            outcome
        }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            let _ = reclaim_device_idle;
            let can_demote = family_supports_host_ram_demotion(self.family());
            self.warm_runner
                .demote_to_ram_or_evict(|_| can_demote, |_| {})
        }
    }

    /// Estimated stored weight bytes of this construction's bound `text_encoder` component
    /// (zero disk I/O: summed directly from the already-opened `Checkpoint` header).
    fn text_encoder_estimated_weight_bytes(&self) -> Option<u64> {
        let (snap, _, comp) = self.text_encoder_binding.as_ref()?;
        let snap_str = snap.to_string_lossy();
        let snap_sha = snap_str.strip_prefix("sha256:").unwrap_or(&snap_str);
        let ck = self
            .slots
            .values()
            .find(|s| s.checkpoint.id().sha256.eq_ignore_ascii_case(snap_sha))
            .or_else(|| {
                self.slots
                    .iter()
                    .find(|(k, _)| slot_leaf_name(k) == "text_encoder")
                    .map(|(_, s)| s)
            })
            .map(|s| &s.checkpoint)
            .unwrap_or(&self.primary_checkpoint);
        let bytes = crate::llm_client::estimate_llm_component_stored_bytes(ck, Some(comp));
        (bytes > 0).then_some(bytes)
    }

    /// Estimated host-RAM footprint (bytes) of this construction's packed weights when retained in
    /// `WarmResidency::HostRam`.
    fn estimated_host_ram_bytes(&self) -> u64 {
        let mut total = 0u64;
        if let Some(plan) = &self.dit_plan {
            total = total.saturating_add(plan.weights.total_stored_bytes);
        }
        if total == 0 {
            for slot in self.slots.values() {
                for obj in slot.checkpoint.header().objects() {
                    total = total.saturating_add(obj.length);
                }
            }
        }
        if total == 0 && self.warm_runner.is_occupied() {
            // Ensure even tiny/synthetic checkpoints participate deterministically in budget checks.
            1
        } else {
            total
        }
    }

    /// Returns `true` when `slot_name` is declared with `"weights": true` in this construction's
    /// `package_interface` (`entrypoints[*].models[*]`).
    #[cfg_attr(
        not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
        allow(dead_code)
    )]
    fn is_weights_only_slot(&self, slot_name: &str) -> bool {
        let Some(iface) = self.package_interface.as_ref() else {
            return false;
        };
        let Some(entrypoints) = iface.get("entrypoints").and_then(Value::as_array) else {
            return false;
        };
        let is_qualified = slot_name.contains('.');
        let target_leaf = slot_leaf_name(slot_name);
        if is_qualified {
            return entrypoints.iter().any(|ep| {
                ep.get("models")
                    .and_then(Value::as_array)
                    .is_some_and(|models| {
                        models.iter().any(|m| {
                            m.get("weights").and_then(Value::as_bool) == Some(true)
                                && m.get("path").and_then(Value::as_str) == Some(slot_name)
                        })
                    })
            });
        }
        let mut saw_weights = false;
        let mut saw_non_weights = false;
        for ep in entrypoints {
            let Some(models) = ep.get("models").and_then(Value::as_array) else {
                continue;
            };
            for m in models {
                if m.get("path")
                    .and_then(Value::as_str)
                    .is_some_and(|path| slot_leaf_name(path) == target_leaf)
                {
                    if m.get("weights").and_then(Value::as_bool) == Some(true) {
                        saw_weights = true;
                    } else {
                        saw_non_weights = true;
                    }
                }
            }
        }
        saw_weights && !saw_non_weights
    }

    /// Whether a bound slot represents an out-of-process text encoder or an inactive optional
    /// companion (`weights: true`, LoRA, ControlNet, upsampler, expander, etc.) that must NOT be
    /// summed into the construction's base resident GPU weight footprint.
    #[cfg_attr(
        not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
        allow(dead_code)
    )]
    fn is_excluded_from_base_gpu_weight_bytes(&self, slot_name: &str) -> bool {
        let leaf = slot_leaf_name(slot_name)
            .trim()
            .to_ascii_lowercase()
            .replace('-', "_");
        matches!(
            leaf.as_str(),
            "text_encoder" | "text_encoder_2" | "llm" | "clip" | "lora" | "turbo_lora"
        ) || leaf.ends_with("_lora")
            || is_optional_companion_slot(slot_name)
            || self.is_weights_only_slot(slot_name)
    }

    /// Estimated deduplicated GPU weight footprint (bytes) of this construction across its base
    /// resident GPU checkpoints (excluding out-of-process `text_encoder` slots and inactive
    /// optional LoRA / ControlNet / `weights: true` companion slots).
    #[cfg_attr(
        not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
        allow(dead_code)
    )]
    fn estimated_gpu_weight_bytes(&self) -> u64 {
        let mut seen = BTreeSet::new();
        let mut total = 0u64;
        for (slot_name, slot) in &self.slots {
            if self.is_excluded_from_base_gpu_weight_bytes(slot_name) {
                continue;
            }
            if seen.insert(slot.checkpoint.id().sha256.as_str()) {
                for obj in slot.checkpoint.header().objects() {
                    total = total.saturating_add(obj.length);
                }
            }
        }
        if total == 0
            && let Some(plan) = &self.dit_plan
        {
            total = plan.weights.total_stored_bytes;
        }
        if total == 0 {
            for obj in self.primary_checkpoint.header().objects() {
                total = total.saturating_add(obj.length);
            }
        }
        total
    }

    /// Bundled `"vae"` component weight bytes when `vae_checkpoint` lives inside the same
    /// checkpoint manifest as `primary_checkpoint` (so `seen.insert(primary_sha)` would otherwise
    /// skip it even though `DitLoadedPlan` only accounts for `arch.component_name()`).
    fn bundled_vae_weight_bytes(&self) -> u64 {
        let Some(vae_ck) = self.vae_checkpoint.as_ref() else {
            return 0;
        };
        if vae_ck.id().sha256 != self.primary_checkpoint.id().sha256 {
            return 0;
        }
        vae_ck
            .header()
            .component("vae")
            .map(|comp| {
                comp.tensors
                    .iter()
                    .map(|t| t.dtype.byte_len(&t.shape).unwrap_or(0))
                    .sum::<u64>()
            })
            .unwrap_or(0)
    }

    /// Actual verified peak VRAM demand for this construction (optionally adjusted for an incoming
    /// request's [`DenoiseGeometry`]): starts from `verified_peak_vram()` (computed deterministically
    /// by `verify_schedule` for this GPU's budget, already covering streaming vs full-resident DiT
    /// blocks + T2I activations), adds separate base companion GPU checkpoints (excluding
    /// out-of-process text encoders and inactive optional LoRA / ControlNet / `weights: true`
    /// slots), adds co-resident non-VMM VAE VRAM (including bundled VAE weights and non-VMM
    /// `shared_flux2_vae` runtime activations/workspace), and adds request-geometry overhead when
    /// `geom` carries reference-image tokens (`reference_tokens > 0`) or larger resolution than
    /// `default_geom`. Falls back to deduplicated GPU weight bytes for non-DiT models.
    #[cfg_attr(
        not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
        allow(dead_code)
    )]
    fn effective_verified_peak_vram_for_geometry(&self, geom: Option<&DenoiseGeometry>) -> u64 {
        let verified = self.verified_peak_vram();
        if verified == 0 {
            return self.estimated_gpu_weight_bytes();
        }
        let primary_sha = self.primary_checkpoint.id().sha256.as_str();
        let mut seen = BTreeSet::new();
        seen.insert(primary_sha);
        let mut companion_bytes = 0u64;
        for (slot_name, slot) in &self.slots {
            if self.is_excluded_from_base_gpu_weight_bytes(slot_name) {
                continue;
            }
            if seen.insert(slot.checkpoint.id().sha256.as_str()) {
                for obj in slot.checkpoint.header().objects() {
                    companion_bytes = companion_bytes.saturating_add(obj.length);
                }
            }
        }
        let vae_overhead = non_vmm_vae_vram_overhead_bytes(
            self.family(),
            self.vae_checkpoint.is_some() || self.bundled_vae_weight_bytes() > 0,
            self.bundled_vae_weight_bytes(),
            geom,
        );
        let geom_delta = match (self.dit_plan.as_ref(), geom, self.model.as_dit()) {
            (Some(plan), Some(req_geom), Some(arch)) => request_geometry_peak_delta_bytes(
                plan.default_activation_bytes,
                arch.estimate_activation_bytes(req_geom),
                req_geom,
            ),
            _ => 0,
        };
        verified
            .saturating_add(companion_bytes)
            .saturating_add(vae_overhead)
            .saturating_add(geom_delta)
    }

    #[cfg_attr(
        not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
        allow(dead_code)
    )]
    fn effective_verified_peak_vram(&self) -> u64 {
        self.effective_verified_peak_vram_for_geometry(None)
    }

    fn family(&self) -> ModelFamily {
        self.model.family()
    }

    fn variant_name(&self) -> String {
        self.model.variant_name()
    }

    fn block_count(&self) -> usize {
        self.dit_plan
            .as_ref()
            .map_or(0, |p| p.weights.blocks.len())
    }

    fn verified_peak_vram(&self) -> u64 {
        self.dit_plan
            .as_ref()
            .map_or(0, |p| p.verification.peak_total_vram_bytes)
    }

    fn residency_mode_value(&self) -> Option<Value> {
        self.dit_plan
            .as_ref()
            .and_then(|p| serde_json::to_value(p.default_schedule.mode).ok())
    }
}

impl Drop for LoadedConstruction {
    fn drop(&mut self) {
        self.clear_warm_runner(false);
    }
}

/// Resolve the user-facing MiniMax-H3 variant name for the active `Invoke` trunk so `Ref2va`
/// errors and spool outputs report `"minimax-h3-ref2va"` instead of the construction's default
/// `"minimax-h3-fl2va"` label.
fn minimax_h3_active_variant_name(
    fallback: &str,
    trunk: minimax_h3::MinimaxH3Variant,
) -> String {
    match trunk {
        minimax_h3::MinimaxH3Variant::Fl2va => "minimax-h3-fl2va".to_owned(),
        minimax_h3::MinimaxH3Variant::Ref2va => "minimax-h3-ref2va".to_owned(),
        minimax_h3::MinimaxH3Variant::Custom => fallback.to_owned(),
    }
}

/// Normalized image-generation parameters validated during `PrepareRequest`.
#[derive(Debug, Clone)]
pub(crate) struct GenerationParams {
    pub(crate) prompt: String,
    pub(crate) negative_prompt: String,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) steps: usize,
    pub(crate) guidance_scale: f32,
    pub(crate) seed: u64,
    pub(crate) num_images: u32,
    pub(crate) turbo: bool,
    pub(crate) aspect_ratio: Option<String>,
}

struct PreparedCall {
    construction: String,
    params: GenerationParams,
    geometry: DenoiseGeometry,
    timesteps: Vec<f64>,
    prompt_tokens: Option<EncodedSequence>,
    negative_tokens: Option<EncodedSequence>,
    minimax_h3: Option<MinimaxH3Request>,
    minimax_h3_upscale: Option<MinimaxH3UpscaleRequest>,
    orbit: Option<OrbitRequest>,
    minimax_h3_image: Option<MinimaxH3ImageRequest>,
    p_h3_image: Option<PH3ImageRequest>,
    ltx25: Option<Ltx25Request>,
    kandinsky6: Option<Kandinsky6Request>,
    hy_nomas: Option<HyNomasRequest>,
    qwen_image_2_extras: QwenImage2RequestExtras,
    flux3_klein_extras: Flux3KleinRequestExtras,
    krea2_extras: Krea2RequestExtras,
    moss_image_extras: MossImageRequestExtras,
    fibo2_extras: Fibo2RequestExtras,
    ideogram46_extras: Ideogram46RequestExtras,
    anima_extras: AnimaRequestExtras,
    hidream_o1_extras: HiDreamO1RequestExtras,
    hunyuan_image_3_extras: HunyuanImage3RequestExtras,
    relayvsr: Option<RelayVsrRequest>,
    upscale_dat2: Option<UpscaleDat2Request>,
    birefnet: Option<BiRefNetRequest>,
    face_identity: Option<FaceIdentityRequest>,
    flux2_extras: Flux2RequestExtras,
    sdxl_extras: SdxlRequestExtras,
    precomputed_hidden_states: Option<PathBuf>,
    cancelled: Arc<AtomicBool>,
}

pub(crate) struct GeneratedImage {
    pub(crate) png_bytes: Vec<u8>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) seed: u64,
}

struct ExecutionOutcome {
    images: Vec<GeneratedImage>,
    rewritten_prompt: Option<String>,
    cancelled: bool,
    peak_vram_bytes: u64,
}

/// Resolve effective `(hard_varena_cap_bytes, planning_vram_budget_bytes)` from CLI `--vram-gib`,
/// `Start.gpu_memory_limit`, `Start.display_limit`, live CUDA total device VRAM, and CPU fallback.
///
/// - When no explicit cap is supplied (`cli_cap`, `gpu_memory_limit`, `display_limit` all unset/0),
///   `hard_varena_cap_bytes` is `None` (uncapped `varena::set_limit(dev, None)`) and planning uses
///   `live_device_total_bytes` (falling back to `fallback_budget_bytes` only without a live GPU).
/// - When one or more explicit caps are present, the conservative minimum governs both the hard
///   `varena` ceiling and the planning budget (clamped to `live_device_total_bytes` if known).
pub(crate) fn resolve_vram_policy(
    cli_cap: Option<u64>,
    gpu_memory_limit: Option<u64>,
    display_limit: &[u64],
    live_device_total_bytes: Option<u64>,
    fallback_budget_bytes: u64,
) -> (Option<u64>, u64) {
    let cli_cap = cli_cap.filter(|&n| n > 0);
    let start_cap = gpu_memory_limit.filter(|&n| n > 0);
    let display_cap = display_limit.iter().copied().filter(|&n| n > 0).min();
    let cap = [cli_cap, start_cap, display_cap].into_iter().flatten().min();
    let live_total = live_device_total_bytes.filter(|&n| n > 0);
    let budget = match cap {
        Some(c) => live_total.map_or(c, |total| c.min(total)),
        None => live_total.unwrap_or(fallback_budget_bytes),
    };
    (cap, budget)
}

/// Conservative fallback VRAM estimate when NVML is unavailable in a nested PID namespace.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
const FALLBACK_LLM_SIDECAR_VRAM_BYTES: u64 = 8 * 1024 * 1024 * 1024;

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
struct NodePreLlmVramHost {
    node_state: Arc<NodeDaemonState>,
    protected_construction: String,
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
impl crate::llm_client::PreLlmVramHost for NodePreLlmVramHost {
    fn trim_ephemeral_pools(&self, device: i32) -> u64 {
        self.node_state
            .vram_authority()
            .device(device)
            .map_or(0, |ctx| ctx.trim_all_idle_ephemeral_pools())
    }

    fn demote_idle_siblings_until(&self, device: i32, should_stop: &dyn Fn() -> bool) -> usize {
        let protected = BTreeSet::from([self.protected_construction.clone()]);
        self.node_state
            .demote_idle_models_on_gpu_until(device, &protected, should_stop)
    }
}

#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
fn make_llm_vram_donor(cache: &SharedLlmClientCache, device: i32) -> Arc<LlmSidecarVramDonor> {
    Arc::new(LlmSidecarVramDonor {
        device,
        slot: Arc::clone(&cache.slot),
        warm_resident_tes: Arc::clone(&cache.warm_resident_tes),
        in_flight: Arc::clone(&cache.in_flight),
        child_pid: Arc::clone(&cache.child_pid),
        shared_daemon: Arc::clone(&cache.shared_daemon),
        last_memory_snapshot: Arc::clone(&cache.last_memory_snapshot),
    })
}

#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
struct LlmSidecarVramDonor {
    #[cfg_attr(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))), allow(dead_code))]
    device: i32,
    #[cfg_attr(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))), allow(dead_code))]
    slot: Arc<Mutex<Option<CozyLlamaClient>>>,
    warm_resident_tes: Arc<Mutex<Vec<WarmLoadedTeEntry>>>,
    in_flight: Arc<AtomicU32>,
    child_pid: Arc<AtomicU32>,
    shared_daemon: Arc<Mutex<Option<(PathBuf, u32)>>>,
    last_memory_snapshot: Arc<Mutex<Option<LlmMemorySnapshot>>>,
}

#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
impl LlmSidecarVramDonor {
    fn record_rpc_snapshot(&self, snap: Option<LlmMemorySnapshot>) {
        if snap
            .as_ref()
            .is_none_or(|s| s.loaded_constructions == 0)
        {
            self.warm_resident_tes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        }
        *self
            .last_memory_snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = snap;
    }

    fn rpc_vram_bytes(&self) -> Option<u64> {
        self.last_memory_snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(LlmMemorySnapshot::authoritative_vram_bytes)
    }

    fn active_or_shared_pid(&self) -> (u32, bool) {
        let active_pid = self.child_pid.load(Ordering::Acquire);
        if active_pid != 0 {
            (active_pid, false)
        } else {
            let shared_pid = self
                .shared_daemon
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map_or(0, |(_, pid)| *pid);
            (shared_pid, shared_pid != 0)
        }
    }

    fn should_short_circuit_reclaim_with_probe(
        &self,
        wanted_bytes: u64,
        probe: impl Fn(u32) -> Option<u64>,
    ) -> bool {
        if wanted_bytes == 0 || self.in_flight.load(Ordering::Acquire) > 0 {
            return true;
        }
        if self.rpc_vram_bytes() == Some(0) {
            let (pid, _) = self.active_or_shared_pid();
            if pid != 0 {
                // Only short-circuit when NVML confirms `None` (container PID namespace) or
                // `<= SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES` (1.5 GiB warm CUDA context). If a sibling
                // process reloaded > 1.5 GiB into the shared daemon, fall through to reclaim!
                return probe(pid)
                    .is_none_or(|bytes| bytes <= crate::llm_client::SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES);
            }
            return true;
        }
        false
    }

    fn holdings_with_probe(&self, probe: impl Fn(u32) -> Option<u64>) -> (u64, u64) {
        let (pid, detached_shared) = self.active_or_shared_pid();
        if pid == 0 {
            return (0, 0);
        }
        let rpc_zero = self.rpc_vram_bytes() == Some(0);
        let probed = probe(pid);
        // When our cached RPC snapshot already reports 0 live model VRAM (after `Map(Level::Ram)`),
        // short-circuit to `(0, 0)` ONLY if NVML also shows `None` or `<= 1.5 GiB` warm CUDA
        // context residual; if a sibling process reloaded > 1.5 GiB into the shared daemon,
        // surface NVML's live bytes so varena can reclaim it!
        if rpc_zero
            && probed
                .is_none_or(|bytes| bytes <= crate::llm_client::SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES)
        {
            return (0, 0);
        }
        let held = match probed {
            Some(bytes) => bytes,
            None if detached_shared => {
                // On Unix, check if the detached shared daemon socket is gone (exited on idle
                // timeout). On Windows, Named Pipes have no filesystem entry at `ep`.
                #[cfg(unix)]
                {
                    let exists = self
                        .shared_daemon
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .is_some_and(|(ep, _)| ep.exists());
                    if !exists {
                        *self.shared_daemon.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        self.record_rpc_snapshot(None);
                        return (0, 0);
                    }
                }
                self.rpc_vram_bytes()
                    .unwrap_or(FALLBACK_LLM_SIDECAR_VRAM_BYTES)
            }
            None => self
                .rpc_vram_bytes()
                .unwrap_or(FALLBACK_LLM_SIDECAR_VRAM_BYTES),
        };
        let idle = if self.in_flight.load(Ordering::Acquire) > 0 {
            0
        } else {
            held
        };
        (held, idle)
    }
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
impl varena::ExternalVramDonor for LlmSidecarVramDonor {
    fn holdings(&self) -> (u64, u64) {
        self.holdings_with_probe(|pid| varena::nvml_process_used_bytes(self.device, pid))
    }

    fn reclaim(&self, wanted_bytes: u64) -> u64 {
        if self.should_short_circuit_reclaim_with_probe(wanted_bytes, |pid| {
            varena::nvml_process_used_bytes(self.device, pid)
        }) {
            return 0;
        }
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if self.in_flight.load(Ordering::Acquire) > 0 {
            return 0;
        }
        let taken = guard.take();
        if taken.is_some() {
            self.child_pid.store(0, Ordering::Release);
        }
        drop(guard);

        let Some(mut client) = taken else {
            // No open local socket (e.g. closed by `Map(Level::Ram)` or this is a non-LLM / sibling
            // package process on the same GPU), so probe either our recorded detached shared daemon
            // OR the deterministic machine-wide per-GPU shared socket.
            let recorded = self
                .shared_daemon
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let dev_spec = format!("cuda:{}", self.device);
            let free_before = varena::device_free_bytes(self.device);

            let Some((endpoint, pid)) = recorded else {
                // Cross-process shared daemon fallback: a sibling package (`_/flux-2`,
                // `_/qwen-image-2`, etc.) may have left an idle 10–30 GiB `cozy-llama` on this GPU.
                let probe_cfg = LlmClientConfig {
                    devices: dev_spec.clone(),
                    shared_daemon: true,
                    ..LlmClientConfig::from_env()
                };
                let ep = shared_daemon_socket_path(&probe_cfg);
                #[cfg(unix)]
                if !ep.exists() {
                    return 0;
                }
                let Ok(Some(mut probed)) =
                    CozyLlamaClient::try_connect_existing_shared_llama(&probe_cfg)
                else {
                    return 0;
                };
                let pid = probed.daemon_pid().unwrap_or(0);
                let before_nvml = if pid != 0 {
                    varena::nvml_process_used_bytes(self.device, pid)
                } else {
                    None
                };
                let before_rpc = probed
                    .last_memory_snapshot()
                    .and_then(LlmMemorySnapshot::authoritative_vram_bytes);
                let (unload_ok, after_rpc) = match probed.unload_to_ram_with_snapshot() {
                    Ok(snap) => (true, snap),
                    Err(_) => (false, None),
                };
                let mut after_nvml = if pid != 0 {
                    varena::nvml_process_used_bytes(self.device, pid)
                } else {
                    None
                };
                drop(probed);
                let mut terminated = false;
                if (!unload_ok
                    || !soft_unload_verified_freed_with_rpc(
                        after_rpc.as_ref(),
                        after_nvml,
                    ))
                    && pid != 0
                    && self.in_flight.load(Ordering::Acquire) == 0
                {
                    terminated = terminate_shared_daemon_pid(pid, Some(&ep));
                    after_nvml = varena::nvml_process_used_bytes(self.device, pid);
                }
                let free_final = varena::device_free_bytes(self.device);
                let freed = match (
                    before_rpc,
                    after_rpc
                        .as_ref()
                        .and_then(LlmMemorySnapshot::authoritative_vram_bytes),
                ) {
                    (Some(b), Some(a)) if !terminated => b.saturating_sub(a),
                    _ => match (before_nvml, after_nvml) {
                        (Some(b), Some(a)) => b.saturating_sub(a),
                        _ => match (free_before, free_final) {
                            (Some(fb), Some(ff)) => ff.saturating_sub(fb),
                            _ if unload_ok || terminated => FALLBACK_LLM_SIDECAR_VRAM_BYTES,
                            _ => 0,
                        },
                    },
                };
                tracing::info!(
                    device = self.device,
                    pid,
                    endpoint = %ep.display(),
                    unload_ok,
                    terminated,
                    freed_mib = freed / (1024 * 1024),
                    wanted_mib = wanted_bytes / (1024 * 1024),
                    "reclaimed cross-process shared cozy-llama VRAM on varena reclaim"
                );
                return freed;
            };

            let before_rpc = self.rpc_vram_bytes();
            let before_nvml = varena::nvml_process_used_bytes(self.device, pid);
            let (unload_ok, after_rpc) =
                SharedLlmClientCache::unload_detached_shared_daemon_with_snapshot(
                    &self.shared_daemon,
                    &dev_spec,
                );
            if unload_ok {
                self.record_rpc_snapshot(after_rpc.clone());
            }
            let mut after_nvml = varena::nvml_process_used_bytes(self.device, pid);
            let mut terminated = false;
            if (!unload_ok
                || !soft_unload_verified_freed_with_rpc(
                    after_rpc.as_ref(),
                    after_nvml,
                ))
                && self.in_flight.load(Ordering::Acquire) == 0
            {
                terminated = terminate_shared_daemon_pid(pid, Some(&endpoint));
                self.record_rpc_snapshot(None);
                let mut sg = self
                    .shared_daemon
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if sg.as_ref().is_some_and(|(_, p)| *p == pid) {
                    *sg = None;
                }
                after_nvml = varena::nvml_process_used_bytes(self.device, pid);
            }
            let free_final = varena::device_free_bytes(self.device);
            let after_bytes = after_rpc
                .as_ref()
                .and_then(LlmMemorySnapshot::authoritative_vram_bytes)
                .or(after_nvml)
                .unwrap_or(0);
            let freed = match (
                before_rpc,
                after_rpc
                    .as_ref()
                    .and_then(LlmMemorySnapshot::authoritative_vram_bytes),
            ) {
                (Some(b), Some(a)) if !terminated => b.saturating_sub(a),
                _ => match (before_nvml, after_nvml) {
                    (Some(before_bytes), Some(a)) => before_bytes.saturating_sub(a),
                    _ => match (free_before, free_final) {
                        (Some(fb), Some(ff)) => ff.saturating_sub(fb),
                        _ if unload_ok || terminated => {
                            FALLBACK_LLM_SIDECAR_VRAM_BYTES.saturating_sub(after_bytes)
                        }
                        _ => 0,
                    },
                },
            };
            tracing::info!(
                device = self.device,
                pid,
                endpoint = %endpoint.display(),
                unload_ok,
                terminated,
                freed_mib = freed / (1024 * 1024),
                after_mib = after_bytes / (1024 * 1024),
                wanted_mib = wanted_bytes / (1024 * 1024),
                "reclaimed detached shared cozy-llama VRAM on varena reclaim"
            );
            return freed;
        };

        let pid = client.daemon_pid().unwrap_or(0);
        let is_shared = client.is_shared_daemon();
        let endpoint_opt = client.endpoint_path().map(Path::to_path_buf);
        let before_nvml = if pid != 0 {
            varena::nvml_process_used_bytes(self.device, pid)
        } else {
            None
        };
        let mut before_rpc = client
            .last_memory_snapshot()
            .and_then(LlmMemorySnapshot::authoritative_vram_bytes)
            .or_else(|| self.rpc_vram_bytes());
        if before_rpc == Some(0) {
            if before_nvml.is_none_or(|b| b <= SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES) {
                let mut restore = self.slot.lock().unwrap_or_else(|e| e.into_inner());
                if self.in_flight.load(Ordering::Acquire) == 0 && restore.is_none() {
                    self.child_pid.store(pid, Ordering::Release);
                    *restore = Some(client);
                }
                return 0;
            }
            // A sibling process reloaded > 1.5 GiB into the shared daemon since our cached snapshot;
            // discard the stale 0 B RPC baseline so `freed` accounts from NVML / free-VRAM delta.
            before_rpc = None;
        }
        let free_before = varena::device_free_bytes(self.device);
        let before_bytes = if let Some(rpc_b) = before_rpc {
            rpc_b
        } else if pid != 0 {
            before_nvml.unwrap_or(FALLBACK_LLM_SIDECAR_VRAM_BYTES)
        } else {
            0
        };

        // First attempt a fast synchronous in-process unload (`Map(Level::Ram)` on `"*"`)
        // outside the lock: frees 8–24 GiB of LLM weights while keeping the shared `cozy-llama`
        // daemon + CUDA context warm (~0.3 GiB) so the next text encode avoids a 2–4s cold spawn.
        // Verifies reclaim authoritatively via `cozy-llama`'s RPC `AllocatorBridge::snapshot()`
        // first (100% accurate inside Docker PID namespaces, WSL2, Windows, macOS, and Linux),
        // falling back to NVML / free-delta verification only for legacy binaries.
        let (soft_unload_ok, after_rpc) = match client.unload_to_ram_with_snapshot() {
            Ok(snap) => {
                self.record_rpc_snapshot(snap.clone());
                (true, snap)
            }
            Err(_) => (false, None),
        };
        if soft_unload_ok && is_shared {
            let after_nvml = if pid != 0 {
                varena::nvml_process_used_bytes(self.device, pid)
            } else {
                None
            };
            let free_after = varena::device_free_bytes(self.device);
            if soft_unload_verified_freed_with_rpc(
                after_rpc.as_ref(),
                after_nvml,
            ) {
                let after_bytes = after_rpc
                    .as_ref()
                    .and_then(LlmMemorySnapshot::authoritative_vram_bytes)
                    .or(after_nvml)
                    .unwrap_or(0);
                let freed = match (
                    before_rpc,
                    after_rpc
                        .as_ref()
                        .and_then(LlmMemorySnapshot::authoritative_vram_bytes),
                ) {
                    (Some(b), Some(a)) => b.saturating_sub(a),
                    _ => match (before_nvml, after_nvml) {
                        (Some(b), Some(a)) => b.saturating_sub(a),
                        _ => match (free_before, free_after) {
                            (Some(fb), Some(fa)) => fa.saturating_sub(fb),
                            _ => before_bytes.saturating_sub(after_bytes),
                        },
                    },
                };
                tracing::info!(
                    device = self.device,
                    pid,
                    freed_mib = freed / (1024 * 1024),
                    after_mib = after_bytes / (1024 * 1024),
                    wanted_mib = wanted_bytes / (1024 * 1024),
                    "unloaded idle shared cozy-llama weights in-process on varena VRAM reclaim"
                );
                // Return the warm connected client to the slot unless a new RPC started meanwhile.
                let mut restore = self.slot.lock().unwrap_or_else(|e| e.into_inner());
                if self.in_flight.load(Ordering::Acquire) == 0 && restore.is_none() {
                    self.child_pid.store(pid, Ordering::Release);
                    *restore = Some(client);
                } else {
                    drop(restore);
                    drop(client);
                }
                return freed;
            }
        }

        // Drop outside the lock so waiting threads are not blocked while `ManagedLlamaProcess`
        // waits for child exit and CUDA context teardown.
        drop(client);
        let mut terminated = !is_shared;
        if is_shared && pid != 0 && self.in_flight.load(Ordering::Acquire) == 0 {
            terminated = terminate_shared_daemon_pid(pid, endpoint_opt.as_deref());
            let mut sg = self
                .shared_daemon
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if sg.as_ref().is_some_and(|(_, p)| *p == pid) {
                *sg = None;
            }
        }
        if !is_shared || self.in_flight.load(Ordering::Acquire) == 0 {
            self.record_rpc_snapshot(None);
        }
        let after_nvml = if pid != 0 {
            varena::nvml_process_used_bytes(self.device, pid)
        } else {
            None
        };
        let free_final = varena::device_free_bytes(self.device);
        let after_bytes = after_nvml.unwrap_or(0);
        let freed = match (before_nvml, after_nvml) {
            (Some(before), Some(after)) => before.saturating_sub(after),
            _ => match (free_before, free_final) {
                (Some(fb), Some(ff)) => ff.saturating_sub(fb),
                _ if pid != 0 && (soft_unload_ok || terminated) => {
                    FALLBACK_LLM_SIDECAR_VRAM_BYTES.saturating_sub(after_bytes)
                }
                _ => 0,
            },
        };
        tracing::info!(
            device = self.device,
            pid,
            freed_mib = freed / (1024 * 1024),
            after_mib = after_bytes / (1024 * 1024),
            wanted_mib = wanted_bytes / (1024 * 1024),
            soft_unload_ok,
            is_shared,
            terminated,
            "evicting idle cozy-llama sidecar on varena cooperative VRAM reclaim"
        );
        freed
    }
}

/// RAII wrapper signaling `varena::request_boundary(device, begin/end)` across EVERY GPU device
/// participating in an `Invoke` (single-GPU and multi-GPU Ulysses rank 0..N-1).
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
struct VarenaInvokeBoundaryGuard {
    devices: Vec<i32>,
    work: String,
    completed: bool,
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
impl VarenaInvokeBoundaryGuard {
    fn begin(devices: Vec<i32>, work: String) -> Self {
        let mut deduped = Vec::with_capacity(devices.len());
        for dev in devices {
            if !deduped.contains(&dev) {
                deduped.push(dev);
            }
        }
        for &dev in &deduped {
            varena::request_boundary(dev, true, Some(&work), false);
        }
        Self {
            devices: deduped,
            work,
            completed: false,
        }
    }

    /// Mark this GPU invoke as successfully completed so `varena::cooperative::expect` records
    /// steady-state memory growth instead of staying stuck in cold-start reservation mode.
    fn mark_completed(&mut self) {
        self.completed = true;
    }
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
impl Drop for VarenaInvokeBoundaryGuard {
    fn drop(&mut self) {
        for &dev in self.devices.iter().rev() {
            varena::request_boundary(dev, false, Some(&self.work), self.completed);
        }
    }
}

/// Prepared state for a native `quantize` entrypoint call (`cozy model quantize`).
struct PreparedQuantize {
    construction: String,
    req: QuantizeRequest,
    cancelled: Arc<AtomicBool>,
}

struct PreparedWasmCall {
    construction: String,
    entrypoint: String,
    payload: Value,
    cancelled: Arc<AtomicBool>,
}

/// Metadata for a loaded weightless construction (e.g. `cozy model quantize` recipes) inside a
/// unified multi-package `cozy-runtime` process.
struct WeightlessConstruction {
    #[allow(dead_code)]
    application: String,
    package_interface: Option<Value>,
}

/// Snapshot of runtime settings shared with [`BackgroundPrewarmCoordinator`] so out-of-band
/// `Command::Prewarm` frames arriving while an `Invoke` is stepping can pre-pack weights (and
/// opportunistically pre-upload on a low-priority secondary CUDA copy stream) without blocking
/// the active GPU model.
#[derive(Clone)]
struct PrewarmRuntimeContext {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    devices: String,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    vram_budget_bytes: u64,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    cpu_smoke_mode: bool,
    root: Option<PathBuf>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    llm_client: LlmClientConfig,
}

/// Conservative KV-cache + runtime activation headroom reserved alongside raw TE checkpoint
/// weights before Stage 3 opportunistic text-encoder pre-warming.
#[cfg(any(test, feature = "cuda"))]
const TE_PREWARM_KV_MARGIN_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Pure VRAM headroom gate for Stage 3 opportunistic `cozy-llama` text-encoder pre-warming:
/// requires positive `te_stored_bytes`, raw free VRAM >= `te_stored_bytes + KV margin + margin`,
/// AND explicit `vram_budget_bytes` (when > 0) >= `used_vram + te_stored_bytes + KV margin + margin`.
#[cfg(any(test, feature = "cuda"))]
fn te_prewarm_headroom_allows(
    free_vram_bytes: u64,
    total_vram_bytes: u64,
    vram_budget_bytes: u64,
    te_stored_bytes: u64,
    vram_margin_bytes: u64,
) -> bool {
    if te_stored_bytes == 0 || total_vram_bytes == 0 {
        return false;
    }
    let required = te_stored_bytes
        .saturating_add(TE_PREWARM_KV_MARGIN_BYTES)
        .saturating_add(vram_margin_bytes.max(2 << 30));
    if free_vram_bytes < required {
        return false;
    }
    if vram_budget_bytes > 0 {
        let used = total_vram_bytes.saturating_sub(free_vram_bytes);
        if used.saturating_add(required) > vram_budget_bytes {
            return false;
        }
    }
    true
}

struct PrewarmedConstruction {
    #[allow(dead_code)]
    host: Option<strassen::internal::weights::PrepackedHostWeights>,
    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    gpu: Option<strassen::internal::weights::varena_bind::PreuploadedGpuWeights>,
}

struct PrewarmPending {
    generation: u64,
    prewarm: executor_api::Prewarm,
    ctx: PrewarmRuntimeContext,
    cancel: Arc<AtomicBool>,
}

#[derive(Default)]
struct PrewarmState {
    generation: u64,
    pending: Option<PrewarmPending>,
    active_construction: Option<String>,
    active_level: Option<Level>,
    active_cancel: Option<Arc<AtomicBool>>,
    worker_busy: bool,
    worker_spawned: bool,
    shutdown: bool,
    retained: BTreeMap<String, PrewarmedConstruction>,
    completed_constructions: BTreeSet<String>,
    resolved_constructions: BTreeSet<String>,
    cancel_count: u64,
    worker_spawn_count: u64,
}

/// RAII guard releasing retained prewarm slabs for `construction` when `on_invoke` finishes.
struct PrewarmInvokeReleaseGuard {
    prewarm: Arc<BackgroundPrewarmCoordinator>,
    construction: String,
}

impl Drop for PrewarmInvokeReleaseGuard {
    fn drop(&mut self) {
        self.prewarm.release_retained(&self.construction);
    }
}

/// Out-of-band background pre-pack & secondary-stream H2D pre-upload coordinator (`#4301`).
///
/// Runs all background prewarm work on a single dedicated worker thread with a latest-wins slot
/// so overlapping OS threads are never spawned, concurrent H2D uploads never race, and `on_invoke`
/// can deterministically cancel/drain any in-flight upload before binding weights.
pub(crate) struct BackgroundPrewarmCoordinator {
    ctx: Mutex<PrewarmRuntimeContext>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    llm_client_cache: SharedLlmClientCache,
    state: Mutex<PrewarmState>,
    cv: Condvar,
    worker_handle: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl BackgroundPrewarmCoordinator {
    fn new(ctx: PrewarmRuntimeContext, llm_client_cache: SharedLlmClientCache) -> Self {
        Self {
            ctx: Mutex::new(ctx),
            llm_client_cache,
            state: Mutex::new(PrewarmState::default()),
            cv: Condvar::new(),
            worker_handle: Mutex::new(None),
        }
    }

    fn update_context(&self, ctx: PrewarmRuntimeContext) {
        *self.ctx.lock().unwrap_or_else(|e| e.into_inner()) = ctx;
    }

    /// Cancel any in-flight or pending background prewarm and drop retained prewarm slabs.
    fn cancel_and_clear_retained(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.generation = state.generation.wrapping_add(1);
        state.pending = None;
        if let Some(flag) = state.active_cancel.take() {
            flag.store(true, Ordering::Release);
            state.cancel_count = state.cancel_count.saturating_add(1);
        }
        state.active_construction = None;
        state.active_level = None;
        state.retained.clear();
        state.completed_constructions.clear();
        self.cv.notify_all();
    }

    /// Cancel any in-flight or pending prewarm and wait until the worker thread is idle before
    /// `on_invoke` begins filling `construction`, unless `construction` already completed cleanly
    /// with no in-flight background work.
    fn prepare_for_invoke(&self, construction: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.completed_constructions.contains(construction)
            && !state.worker_busy
            && state.pending.is_none()
        {
            state.retained.retain(|k, _| k == construction);
            return;
        }
        state.generation = state.generation.wrapping_add(1);
        state.pending = None;
        if let Some(flag) = state.active_cancel.take() {
            flag.store(true, Ordering::Release);
            state.cancel_count = state.cancel_count.saturating_add(1);
        }
        state.active_construction = None;
        state.active_level = None;
        state.retained.retain(|k, _| k == construction);
        self.cv.notify_all();
        while state.worker_busy {
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Drop retained prewarm slabs for `construction` (e.g. once `on_invoke` exits).
    fn release_retained(&self, construction: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.retained.remove(construction);
        state.completed_constructions.remove(construction);
    }

    /// Drop retained prewarm slabs to relieve host-RAM pressure, optionally preserving slabs
    /// belonging to `exclude` (e.g. the construction about to be invoked).
    fn clear_retained_except(&self, exclude: Option<&str>) -> usize {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let before = state.retained.len();
        match exclude {
            Some(keep) => {
                state.retained.retain(|k, _| k == keep);
                state.completed_constructions.retain(|k| k == keep);
            }
            None => {
                state.retained.clear();
                state.completed_constructions.clear();
            }
        }
        before.saturating_sub(state.retained.len())
    }

    /// Drop any retained prewarmed slabs and cancel active/pending work for `construction`
    /// (e.g. on `Command::Release` or `Command::Map(Level::Ram)`).
    fn release(&self, construction: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state
            .pending
            .as_ref()
            .is_some_and(|p| p.prewarm.construction == construction)
        {
            state.pending = None;
        }
        if state.active_construction.as_deref() == Some(construction) {
            state.generation = state.generation.wrapping_add(1);
            if let Some(flag) = state.active_cancel.take() {
                flag.store(true, Ordering::Release);
                state.cancel_count = state.cancel_count.saturating_add(1);
            }
            state.active_construction = None;
            state.active_level = None;
        }
        state.retained.remove(construction);
        state.completed_constructions.remove(construction);
        state.resolved_constructions.remove(construction);
        self.cv.notify_all();
    }

    /// Stop the background worker thread and drop every retained prewarmed construction (e.g. on
    /// session teardown).
    /// Non-blocking prewarm shutdown used after a sticky CUDA context fault so we cancel and
    /// disarm future background prewarms without risking a join hang on a poisoned CUDA driver
    /// call before flushing the `cuda_context_poisoned` IPC reply frame.
    fn stop_without_join(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.shutdown = true;
        state.generation = state.generation.wrapping_add(1);
        state.pending = None;
        if let Some(flag) = state.active_cancel.take() {
            flag.store(true, Ordering::Release);
            state.cancel_count = state.cancel_count.saturating_add(1);
        }
        state.active_construction = None;
        state.active_level = None;
        state.completed_constructions.clear();
        state.resolved_constructions.clear();
        self.cv.notify_all();
    }

    fn shutdown(&self) {
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            state.generation = state.generation.wrapping_add(1);
            state.pending = None;
            if let Some(flag) = state.active_cancel.take() {
                flag.store(true, Ordering::Release);
                state.cancel_count = state.cancel_count.saturating_add(1);
            }
            state.active_construction = None;
            state.active_level = None;
            state.retained.clear();
            state.completed_constructions.clear();
            state.resolved_constructions.clear();
            self.cv.notify_all();
        }
        if let Some(handle) = self
            .worker_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = handle.join();
        }
    }

    #[cfg(test)]
    fn is_resolved(&self, construction: &str) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resolved_constructions
            .contains(construction)
    }

    #[cfg(test)]
    fn retained_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retained
            .len()
    }

    #[cfg(test)]
    fn cancel_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cancel_count
    }

    #[cfg(test)]
    fn worker_spawn_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .worker_spawn_count
    }

    #[cfg(test)]
    fn wait_idle(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.worker_busy || state.pending.is_some() {
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Handle an out-of-band `Command::Prewarm` frame.
    ///
    /// Empty `construction` or empty `models` cancels any in-flight background prewarm and clears
    /// stale prewarmed slabs. Otherwise enqueues into the single worker thread's latest-wins slot
    /// for host-RAM pre-packing (and optional secondary-stream low-priority H2D pre-upload +
    /// shared `cozy-llama` TE pre-warm when VRAM headroom permits).
    fn submit(self: &Arc<Self>, prewarm: executor_api::Prewarm) {
        if prewarm.construction.is_empty() || prewarm.models.is_empty() {
            self.cancel_and_clear_retained();
            return;
        }

        let ctx = self.ctx.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut spawn_worker = false;
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.shutdown {
                return;
            }
            let pending_matches = state.pending.as_ref().is_some_and(|p| {
                p.prewarm.construction == prewarm.construction && p.prewarm.level == prewarm.level
            });
            let active_matches = state.pending.is_none()
                && state.active_construction.as_deref() == Some(prewarm.construction.as_str())
                && state.active_level == Some(prewarm.level);
            if pending_matches || active_matches {
                return;
            }
            if prewarm.level == Level::Ram {
                // On Gpu -> Ram downgrade, immediately drop any retained GPU pre-upload slabs so
                // VRAM pressure is relieved even if host slabs remain cached.
                if let Some(entry) = state.retained.get_mut(&prewarm.construction) {
                    #[cfg(feature = "cuda")]
                    {
                        entry.gpu = None;
                    }
                    if entry.host.is_some()
                        && state.completed_constructions.contains(&prewarm.construction)
                        && !state.worker_busy
                    {
                        return;
                    }
                }
            }
            state.generation = state.generation.wrapping_add(1);
            if let Some(prev) = state.active_cancel.take() {
                prev.store(true, Ordering::Release);
                state.cancel_count = state.cancel_count.saturating_add(1);
            }
            let cancel = Arc::new(AtomicBool::new(false));
            state.pending = Some(PrewarmPending {
                generation: state.generation,
                prewarm,
                ctx,
                cancel,
            });
            if !state.worker_spawned {
                state.worker_spawned = true;
                state.worker_spawn_count = state.worker_spawn_count.saturating_add(1);
                spawn_worker = true;
            }
            self.cv.notify_all();
        }

        if spawn_worker {
            let coordinator = Arc::clone(self);
            if let Ok(handle) = std::thread::Builder::new()
                .name("cozy-runtime-prewarm".into())
                .spawn(move || coordinator.worker_loop())
            {
                *self.worker_handle.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
            } else {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                state.worker_spawned = false;
                state.pending = None;
                self.cv.notify_all();
            }
        }
    }

    fn worker_loop(self: Arc<Self>) {
        loop {
            let job = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if state.shutdown {
                        return;
                    }
                    if let Some(job) = state.pending.take() {
                        state.worker_busy = true;
                        state.active_construction = Some(job.prewarm.construction.clone());
                        state.active_level = Some(job.prewarm.level);
                        state.active_cancel = Some(Arc::clone(&job.cancel));
                        break job;
                    }
                    state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            };

            struct WorkerBusyGuard<'a> {
                coord: &'a BackgroundPrewarmCoordinator,
                generation: u64,
            }
            impl Drop for WorkerBusyGuard<'_> {
                fn drop(&mut self) {
                    let mut state = self.coord.state.lock().unwrap_or_else(|e| e.into_inner());
                    state.worker_busy = false;
                    if state.generation == self.generation {
                        state.active_construction = None;
                        state.active_level = None;
                        state.active_cancel = None;
                    }
                    self.coord.cv.notify_all();
                }
            }
            let _busy = WorkerBusyGuard {
                coord: self.as_ref(),
                generation: job.generation,
            };
            self.run_prewarm(job.generation, job.prewarm, job.ctx, job.cancel);
        }
    }

    fn run_prewarm(
        &self,
        generation: u64,
        prewarm: executor_api::Prewarm,
        ctx: PrewarmRuntimeContext,
        cancel: Arc<AtomicBool>,
    ) {
        if cancel.load(Ordering::Acquire) {
            return;
        }
        let bindings: Vec<&executor_api::Binding> = prewarm
            .models
            .iter()
            .filter(|b| !b.snapshot.is_empty() || !b.store.is_empty() || b.view.is_some())
            .collect();
        if bindings.is_empty() {
            return;
        }

        // Open checkpoints and resolve primary DiT model + optional text encoder companion.
        let mut primary: Option<(Arc<Checkpoint>, ResolvedModel)> = None;
        let mut text_encoder_binding: Option<(PathBuf, Option<PathBuf>, String, Arc<Checkpoint>)> =
            None;
        for (idx, binding) in bindings.iter().enumerate() {
            if cancel.load(Ordering::Acquire) {
                return;
            }
            let slot_name = binding_slot_name(binding, idx);
            let Ok(ck) = open_binding_checkpoint(binding, &slot_name, ctx.root.as_deref()) else {
                continue;
            };
            let ck = Arc::new(ck);
            let store_path = (!binding.store.is_empty()).then(|| PathBuf::from(&binding.store));
            let slot_lower = slot_name.to_ascii_lowercase();
            let has_te_comp = ck.header().component("text_encoder").is_some()
                || ck.header().component("text_encoder_2").is_some();
            if has_te_comp
                && (text_encoder_binding.is_none()
                    || slot_lower == "text_encoder"
                    || slot_lower == "llm"
                    || slot_lower.ends_with(".text_encoder"))
            {
                let comp = if ck.header().component("text_encoder").is_some() {
                    "text_encoder"
                } else {
                    "text_encoder_2"
                };
                let snap = PathBuf::from(&binding.snapshot);
                text_encoder_binding =
                    Some((snap, store_path.clone(), comp.to_owned(), Arc::clone(&ck)));
            }
            if primary.is_none()
                && let Ok(resolved) = resolve_model(ck.header())
            {
                primary = Some((ck, resolved));
            }
        }

        if cancel.load(Ordering::Acquire) {
            return;
        }
        let Some((primary_ck, resolved_model)) = primary else {
            return;
        };
        let Some(arch) = resolved_model.as_dit() else {
            return;
        };
        let Ok(resolved_weights) = CheckpointResolver::resolve(primary_ck.header(), arch) else {
            return;
        };
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.generation == generation {
                state.resolved_constructions.insert(prewarm.construction.clone());
            }
        }

        // Stage 1: Background CPU weight pre-packing into the content-addressed host-RAM pool
        // (zero GPU contention; shared chunk SHAs hit cache with 0 disk I/O and 0 extra host RAM).
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut host_prepack = match strassen::internal::weights::prepack_checkpoint_regions_into_host_pool(
            &primary_ck,
            &resolved_weights,
            &cancel,
        ) {
            Ok(p) => Some(p),
            Err(err) => {
                tracing::debug!(
                    construction = %prewarm.construction,
                    "background pre-pack skipped: {err}"
                );
                return;
            }
        };
        if cancel.load(Ordering::Acquire) {
            return;
        }

        // Stage 2 (CUDA): When requested at Level::Gpu and VRAM headroom allows (respecting
        // `vram_budget_bytes` + safety margin), pre-upload weight regions asynchronously on a
        // dedicated low-priority non-blocking CUDA copy stream.
        #[cfg(feature = "cuda")]
        let gpu_preupload = if prewarm.level == Level::Gpu
            && !ctx.cpu_smoke_mode
            && !ctx.devices.trim().is_empty()
            && !cancel.load(Ordering::Acquire)
        {
            let dev_ord = parse_first_cuda_device(&ctx.devices);
            let margin = usize::try_from(prewarm.vram_margin_bytes.max(1 << 30))
                .unwrap_or(1 << 30);
            let budget_allows = ctx.vram_budget_bytes == 0
                || resolved_weights
                    .total_stored_bytes
                    .saturating_add(margin as u64)
                    <= ctx.vram_budget_bytes;
            if !budget_allows {
                None
            } else {
                match (
                    strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device(dev_ord, 0),
                    varena::Device::open(dev_ord),
                ) {
                    (Ok(runtime), Ok(vdev)) => {
                        strassen::internal::weights::varena_bind::preupload_checkpoint_regions_async(
                            &runtime,
                            vdev,
                            &primary_ck,
                            &resolved_weights,
                            &prewarm.construction,
                            margin,
                            &cancel,
                        )
                        .ok()
                    }
                    _ => None,
                }
            }
        } else {
            None
        };
        // Once Stage 2 has copied weights into pinned/GPU slabs, drop the duplicate pageable
        // `Arc<[u8]>` slabs from `host_prepack` immediately so host RAM is not doubled.
        #[cfg(feature = "cuda")]
        if gpu_preupload.is_some() {
            host_prepack = None;
        }

        // Stage 3 (Bonus synergy): When VRAM headroom allows (enforcing both raw free VRAM and
        // `ctx.vram_budget_bytes` against actual TE stored bytes + KV margin), no TE RPC is
        // in-flight, and no different TE construction is already loaded in our cache,
        // opportunistically pre-warm Model B's text encoder on an existing shared `cozy-llama`
        // daemon (never spawning a new process or evicting an active TE).
        #[cfg(feature = "cuda")]
        if prewarm.level == Level::Gpu
            && !ctx.cpu_smoke_mode
            && !ctx.devices.trim().is_empty()
            && ctx.llm_client.shared_daemon
            && !self.llm_client_cache.is_in_flight()
            && !cancel.load(Ordering::Acquire)
            && let Some((ref snap, ref store, ref comp, ref te_ck)) = text_encoder_binding
        {
            let te_stored_bytes: u64 = te_ck.header().objects().map(|o| o.length).sum();
            let te_weights_fp = te_ck
                .header()
                .component(comp)
                .filter(|c| !c.tensors.is_empty())
                .and_then(|_| component_weights_fingerprint(te_ck, comp).ok());
            let te_tuple = (snap.clone(), store.clone(), comp.clone());
            let mut te_cfg = resolve_llm_client_config(
                &ctx.llm_client,
                &ctx.devices,
                resolved_model.family(),
                Some(&te_tuple),
                te_weights_fp.as_deref(),
            );
            te_cfg.cancel_flag = CancelFlag(Some(Arc::clone(&cancel)));
            if te_cfg.model_snapshot.is_some()
                && te_stored_bytes > 0
                && !cancel.load(Ordering::Acquire)
            {
                let dev_ord = parse_first_cuda_device(&ctx.devices);
                let has_headroom =
                    strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device(dev_ord, 0)
                        .ok()
                        .and_then(|rt| rt.driver_arc().mem_info().ok())
                        .is_some_and(|(free, total)| {
                            te_prewarm_headroom_allows(
                                free as u64,
                                total as u64,
                                ctx.vram_budget_bytes,
                                te_stored_bytes,
                                prewarm.vram_margin_bytes,
                            )
                        });
                if has_headroom && !cancel.load(Ordering::Acquire) {
                    let _ = self.llm_client_cache.try_prewarm_existing_shared(&te_cfg);
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (&text_encoder_binding, ctx.vram_budget_bytes);

        if cancel.load(Ordering::Acquire) {
            return;
        }

        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.generation != generation {
            return;
        }
        // Keep at most 1 retained queued prewarm construction so host/GPU memory stays bounded.
        state.retained.clear();
        state.completed_constructions.insert(prewarm.construction.clone());
        state.retained.insert(
            prewarm.construction,
            PrewarmedConstruction {
                host: host_prepack,
                #[cfg(feature = "cuda")]
                gpu: gpu_preupload,
            },
        );
    }
}

/// Resolve the per-construction `(application, package_interface)` from `Load.models` bindings
/// (falling back to built-in package interfaces or session defaults when bindings omit them).
fn resolve_binding_app_and_interface(
    models: &[executor_api::Binding],
    fallback_app: &str,
    fallback_iface: Option<&Value>,
) -> (String, Option<Value>) {
    let application = models
        .iter()
        .find_map(|b| (!b.application.is_empty()).then(|| b.application.clone()))
        .unwrap_or_else(|| fallback_app.to_owned());

    let from_file = models.iter().find_map(|b| {
        (!b.package_interface.is_empty())
            .then(|| fs::read_to_string(&b.package_interface).ok())
            .flatten()
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
    });

    let package_interface = from_file
        .or_else(|| {
            (!application.is_empty())
                .then(|| api::builtins::find_by_application(&application))
                .flatten()
                .map(|b| b.interface_value())
        })
        .or_else(|| fallback_iface.cloned());

    (application, package_interface)
}

/// Stateful `executor-api` session hosted by `cozy-runtime`.
pub struct ExecutorSession {
    config: ServerConfig,
    started: bool,
    devices: String,
    application: String,
    package_interface: Option<Value>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    start_gpu_memory_limit: Option<u64>,
    start_display_limit: Vec<u64>,
    shared_gpu: bool,
    constructions: BTreeMap<String, LoadedConstruction>,
    weightless_constructions: BTreeMap<String, WeightlessConstruction>,
    prepared: BTreeMap<String, PreparedCall>,
    prepared_quantize: BTreeMap<String, PreparedQuantize>,
    wasm_plugin: Option<Arc<CompiledWasmPlugin>>,
    wasm_constructions: BTreeSet<String>,
    wasm_prepared: BTreeMap<String, PreparedWasmCall>,
    request_seq: Arc<AtomicU64>,
    child_call_index: AtomicU64,
    preview_deadlines: BTreeMap<String, Instant>,
    cancelled_ids: Arc<Mutex<BTreeMap<String, Arc<AtomicBool>>>>,
    prewarm: Arc<BackgroundPrewarmCoordinator>,
    llm_client_cache: SharedLlmClientCache,
    #[cfg(any(feature = "cuda", feature = "metal"))]
    shared_flux2_vae: SharedFlux2VaeCache,
    /// Single authoritative per-GPU memory coordinator (`0..N-1`) tracking model weight pools,
    /// registered ephemeral/cache pools (`VmmScratchPool`, `SharedFlux2VaeCache`, cuDNN/graph
    /// mempools), and 1:1 `cozy-llama` RPC memory snapshots.
    vram_authority: Arc<GpuMemoryAuthority>,
    /// Shared process-wide multi-lane node daemon state (single [`GpuMemoryAuthority`],
    /// [`GpuLaneScheduler`], per-GPU `cozy-llama` sidecars, and cross-lane demotion hooks).
    node_state: Arc<NodeDaemonState>,
    /// Unique monotonic lane ID inside `node_state`.
    lane_id: u64,
    /// `true` for standalone / daemon-root sessions that own `node_state` teardown; `false` for
    /// child lanes opened via `Command::OpenLane` or `NodeDaemon::serve_listener`.
    owns_node_state: bool,
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    external_vram_donors: BTreeMap<i32, varena::ExternalVramDonorGuard>,
    answer_rx: Option<mpsc::Receiver<Answer>>,
    active_fetcher: Arc<SwappableObjectFetcher>,
}

impl Drop for ExecutorSession {
    fn drop(&mut self) {
        let cuda_poisoned = self.node_state.is_cuda_poisoned();
        // Unregister this lane's cross-lane demotion hooks and cooperative donors first.
        self.node_state.unregister_lane_models(self.lane_id);
        let session_devs: Vec<i32> = if self.devices.trim().is_empty() {
            Vec::new()
        } else {
            parse_all_cuda_devices(&self.devices)
        };
        let dropped_names: Vec<String> = self.constructions.keys().cloned().collect();
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        {
            self.external_vram_donors.clear();
        }
        if cuda_poisoned {
            self.prewarm.stop_without_join();
        } else {
            self.prewarm.shutdown();
        }
        self.constructions.clear();
        // Remove this lane's dropped constructions from `vram_authority` (matching `on_release`)
        // BEFORE checking `gpu_model_count == 0` below; otherwise a stale GPU residency entry
        // keeps `gpu_model_count >= 1` and silently skips `shared_flux2_vae.clear_device`,
        // `reclaim_gpu_idle`, and idle sidecar reclaim (~532 MiB leaked after Fibo-2 on 24 GB GPUs).
        for name in &dropped_names {
            if session_devs.is_empty() {
                for ctx in self.vram_authority.device_contexts() {
                    if !self.node_state.has_other_lane_model_on_gpu(
                        ctx.gpu_id(),
                        name,
                        self.lane_id,
                    ) {
                        ctx.remove_model(name);
                    }
                }
            } else {
                for &dev in &session_devs {
                    if !self
                        .node_state
                        .has_other_lane_model_on_gpu(dev, name, self.lane_id)
                        && let Some(ctx) = self.vram_authority.device(dev)
                    {
                        ctx.remove_model(name);
                    }
                }
            }
        }
        if self.owns_node_state {
            // Root/standalone session owns sidecar shutdown and shared VAE cache teardown.
            self.llm_client_cache.shutdown_and_terminate();
            self.node_state.shutdown_all_llm_clients();
            if !cuda_poisoned {
                self.node_state.ulysses_runtime().clear_all();
            }
            #[cfg(any(feature = "cuda", feature = "metal"))]
            if !cuda_poisoned {
                for dev in self.shared_flux2_vae.clear() {
                    reclaim_gpu_idle(dev);
                }
            }
        } else {
            // Child lane closing inside a running NodeDaemon: only reclaim this lane's GPUs'
            // shared VAE entries if no sibling lane is active or holds GPU models on that GPU;
            // never kill sibling GPUs' sidecars and never call `reclaim_gpu_idle` on a poisoned
            // CUDA context.
            #[cfg(any(feature = "cuda", feature = "metal"))]
            if !cuda_poisoned && !session_devs.is_empty() {
                for &dev in &session_devs {
                    if self
                        .node_state
                        .is_gpu_quiescent_across_lanes(dev, Some(self.lane_id))
                        && self
                            .vram_authority
                            .device(dev)
                            .is_none_or(|ctx| ctx.snapshot().gpu_model_count == 0)
                    {
                        self.node_state
                            .ulysses_runtime()
                            .demote_follower_device(dev);
                        let _ = self.shared_flux2_vae.clear_device(dev);
                        reclaim_gpu_idle(dev);
                        #[cfg(all(
                            feature = "cuda",
                            any(target_os = "linux", target_os = "windows")
                        ))]
                        {
                            let dev_llm = self.node_state.llm_client_for_gpu(dev);
                            let _ = dev_llm.reclaim_idle_if_above(
                                dev,
                                SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES,
                                false,
                            );
                        }
                    }
                }
            }
        }
    }
}

impl ExecutorSession {
    pub fn new(config: ServerConfig) -> Self {
        let node_state = NodeDaemonState::new(&[]);
        if !config.cpu_smoke_mode {
            node_state.discover_and_register_visible_gpus();
        }
        let lane_id = node_state.allocate_lane_id();
        Self::build(config, node_state, lane_id, None, true)
    }

    /// Create a lane-scoped [`ExecutorSession`] sharing a [`NodeDaemonState`] (single
    /// [`GpuMemoryAuthority`], [`GpuLaneScheduler`], per-GPU `cozy-llama` sidecars, and global
    /// Phase 1 pinned host-RAM pool) across all GPUs `0..N-1` inside one `cozy-runtime` process.
    pub fn new_in_daemon(
        config: ServerConfig,
        node_state: Arc<NodeDaemonState>,
        lane_id: u64,
        initial_devices: Option<String>,
    ) -> Self {
        Self::build(config, node_state, lane_id, initial_devices, false)
    }

    fn build(
        mut config: ServerConfig,
        node_state: Arc<NodeDaemonState>,
        lane_id: u64,
        initial_devices: Option<String>,
        owns_node_state: bool,
    ) -> Self {
        if config.llm_client.companion_root.is_none() {
            config.llm_client.companion_root = config.root.clone();
        }
        if config.cpu_smoke_mode {
            config.llm_client.auto_spawn = false;
            config.llm_client.shared_daemon = false;
        }
        let devices = initial_devices.unwrap_or_default();
        let primary_gpu = if devices.trim().is_empty() {
            0
        } else {
            parse_first_cuda_device(&devices)
        };
        let (vram_cap_bytes, vram_budget_bytes) = resolve_vram_policy(
            config.explicit_vram_cap_bytes,
            None,
            &[],
            None,
            config.default_vram_bytes,
        );
        let active_fetcher = Arc::new(SwappableObjectFetcher::new());
        if config.llm_client.model_need_relay.0.is_none() {
            config.llm_client.model_need_relay =
                ModelNeedRelay(Some(Arc::clone(&active_fetcher) as Arc<dyn ObjectFetcher>));
        }
        let mut prewarm_llm_client = config.llm_client.clone();
        prewarm_llm_client.model_need_relay = ModelNeedRelay(None);
        let prewarm_ctx = PrewarmRuntimeContext {
            devices: devices.clone(),
            vram_budget_bytes,
            cpu_smoke_mode: config.cpu_smoke_mode,
            root: config.root.clone(),
            llm_client: prewarm_llm_client,
        };
        let llm_client_cache = node_state.llm_client_for_gpu(primary_gpu);
        let vram_authority = node_state.vram_authority();
        #[cfg(any(feature = "cuda", feature = "metal"))]
        let shared_flux2_vae = node_state.shared_flux2_vae();
        Self {
            config,
            started: false,
            devices,
            application: String::new(),
            package_interface: None,
            vram_budget_bytes,
            vram_cap_bytes,
            start_gpu_memory_limit: None,
            start_display_limit: Vec::new(),
            shared_gpu: false,
            constructions: BTreeMap::new(),
            weightless_constructions: BTreeMap::new(),
            prepared: BTreeMap::new(),
            prepared_quantize: BTreeMap::new(),
            wasm_plugin: None,
            wasm_constructions: BTreeSet::new(),
            wasm_prepared: BTreeMap::new(),
            request_seq: Arc::new(AtomicU64::new(1)),
            child_call_index: AtomicU64::new(0),
            preview_deadlines: BTreeMap::new(),
            cancelled_ids: Arc::new(Mutex::new(BTreeMap::new())),
            prewarm: Arc::new(BackgroundPrewarmCoordinator::new(
                prewarm_ctx,
                llm_client_cache.clone(),
            )),
            llm_client_cache,
            #[cfg(any(feature = "cuda", feature = "metal"))]
            shared_flux2_vae,
            vram_authority,
            node_state,
            lane_id,
            owns_node_state,
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            external_vram_donors: BTreeMap::new(),
            answer_rx: None,
            active_fetcher,
        }
    }

    /// Access this session's single-authority per-GPU memory coordinator.
    pub fn vram_authority(&self) -> Arc<GpuMemoryAuthority> {
        Arc::clone(&self.vram_authority)
    }

    /// Access this session's shared multi-lane [`NodeDaemonState`].
    pub fn node_state(&self) -> Arc<NodeDaemonState> {
        Arc::clone(&self.node_state)
    }

    /// Access this session's shared in-process [`GpuLaneScheduler`].
    pub fn lane_scheduler(&self) -> Arc<GpuLaneScheduler> {
        self.node_state.scheduler()
    }

    /// Snapshot authoritative post-command residency across every GPU tracked by this session's
    /// [`GpuMemoryAuthority`], this lane's loaded constructions, and any warm `cozy-llama`
    /// sidecars (`#4474`).
    ///
    /// Emitted on `Map` and `Invoke` replies so Engine immediately learns about in-process
    /// VRAM -> Host RAM demotions, Cold/NVMe evictions, multi-GPU Ulysses gang quiesce, and
    /// `cozy-llama` sidecar warm/reclaim transitions.
    pub fn snapshot_resident_models(&self) -> Vec<ResidentModel> {
        let mut entries: BTreeMap<(u32, String), (ResidencyTier, Vec<String>)> = BTreeMap::new();

        // 1. Authoritative node-wide per-GPU model residency from `GpuMemoryAuthority`.
        for ctx in self.vram_authority.device_contexts() {
            let Ok(gpu) = u32::try_from(ctx.gpu_id()) else {
                continue;
            };
            for rec in ctx.models() {
                let tier = match rec.residency {
                    ModelResidencyTier::Gpu => ResidencyTier::Gpu,
                    ModelResidencyTier::HostRam => ResidencyTier::Ram,
                    ModelResidencyTier::Cold => ResidencyTier::Cold,
                };
                entries.insert((gpu, rec.name), (tier, Vec::new()));
            }
        }

        // 2. Overlay this lane's own loaded constructions (ensuring non-CUDA builds and immediate
        //    post-`Map`/post-`Invoke` transitions are reflected accurately without downgrading
        //    sibling lanes on the same GPU).
        let session_devs = parse_all_cuda_devices(&self.devices);
        for (name, c) in &self.constructions {
            let tier = match c.warm_runner.residency() {
                Some(WarmResidency::Gpu) => ResidencyTier::Gpu,
                Some(WarmResidency::HostRam) => ResidencyTier::Ram,
                None if c.warm_level == Some(Level::Gpu) => ResidencyTier::Gpu,
                None if c.warm_level == Some(Level::Ram) => ResidencyTier::Ram,
                None => ResidencyTier::Cold,
            };
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            let engine_devs: Vec<i32> = c
                .warm_runner
                .with_runner(WarmRunner::engines)
                .unwrap_or_default()
                .iter()
                .map(|e| e.device_ordinal())
                .collect();
            #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
            let engine_devs: Vec<i32> = Vec::new();
            let cached_key_dev = c.warm_runner.cached_key().map(|k| k.device);
            let target_devs =
                construction_target_devices(&engine_devs, cached_key_dev, &session_devs);
            for dev in target_devs {
                let Ok(gpu) = u32::try_from(dev) else {
                    continue;
                };
                if tier == ResidencyTier::Cold
                    && self
                        .node_state
                        .has_other_lane_model_on_gpu(dev, name, self.lane_id)
                {
                    continue;
                }
                entries.insert((gpu, name.clone()), (tier, Vec::new()));
            }
        }
        // Keep weightless & WASM constructions represented at `Cold` so Engine knows they remain
        // loaded in this executor (no redundant `Command::Load`) without reporting GPU/Host VRAM.
        for name in self
            .weightless_constructions
            .keys()
            .chain(self.wasm_constructions.iter())
        {
            for &dev in &session_devs {
                let Ok(gpu) = u32::try_from(dev) else {
                    continue;
                };
                entries
                    .entry((gpu, name.clone()))
                    .or_insert((ResidencyTier::Cold, Vec::new()));
            }
        }

        // 3. Report warm / host-cached `cozy-llama` sidecar checkpoints across all known GPUs
        //    (dropping evicted sidecars once `ReclaimIdleLlmSidecar` / `reclaim_gpu` clears VRAM).
        let te_router = self.node_state.te_placement_router();
        let mut all_gpus: BTreeSet<i32> = BTreeSet::new();
        for ctx in self.vram_authority.device_contexts() {
            if ctx.gpu_id() >= 0 {
                all_gpus.insert(ctx.gpu_id());
            }
        }
        for dev in te_router.known_gpus() {
            if dev >= 0 {
                all_gpus.insert(dev);
            }
        }
        for &dev in &session_devs {
            if dev >= 0 {
                all_gpus.insert(dev);
            }
        }
        for dev in all_gpus {
            let Ok(gpu) = u32::try_from(dev) else {
                continue;
            };
            let dev_llm = self.node_state.llm_client_for_gpu(dev);
            let ctx_llm = self.vram_authority.device(dev).map(|ctx| ctx.llm_residency());
            let warm_tes = te_router.warm_tes_on_gpu(dev);
            let mut digests: BTreeSet<String> = BTreeSet::new();
            for te in &warm_tes {
                if let Some(ref snap) = te.snapshot
                    && let Some(digest) = extract_checkpoint_digest(snap)
                {
                    digests.insert(digest);
                }
            }
            if let Some(digest) = dev_llm.loaded_snapshot_digest() {
                digests.insert(digest);
            }
            if digests.is_empty() {
                continue;
            }
            let tier = match ctx_llm {
                Some(ref llm) if llm.vram_bytes > 0 || llm.loaded_constructions > 0 => {
                    Some(ResidencyTier::Gpu)
                }
                Some(ref llm) if llm.source != LlmMemorySource::None => {
                    if llm.host_ram_bytes > 0 {
                        Some(ResidencyTier::Ram)
                    } else {
                        None
                    }
                }
                _ if dev_llm.live_vram_bytes() > 0 => Some(ResidencyTier::Gpu),
                _ if !warm_tes.is_empty() && !te_router.is_gpu_reclaimed(dev) => {
                    Some(ResidencyTier::Gpu)
                }
                _ => None,
            };
            if let Some(tier) = tier {
                for digest in digests {
                    let key = format!("sidecar-llm:{digest}");
                    entries.insert((gpu, key), (tier, vec![digest]));
                }
            }
        }

        entries
            .into_iter()
            .map(|((gpu, construction), (tier, checkpoints))| ResidentModel {
                construction,
                gpu,
                tier,
                checkpoints,
                needs_load: false,
            })
            .collect()
    }

    fn ensure_external_vram_donor_registered(&mut self) {
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        {
            if self.config.cpu_smoke_mode || self.devices.trim().is_empty() {
                return;
            }
            let devs = parse_all_cuda_devices(&self.devices);
            if devs.is_empty() {
                return;
            }
            self.vram_authority
                .set_host_ram_budget_bytes(self.effective_host_ram_budget_bytes());
            let primary = devs[0];
            let primary_phys_vram =
                strassen::internal::cuda_ffi::CudaBlockGraphRuntime::query_device_total_mem(primary)
                    .unwrap_or(0);
            let primary_total_vram = effective_gpu_capacity_bytes(
                primary_phys_vram,
                self.vram_cap_bytes,
                self.vram_budget_bytes,
            );
            self.external_vram_donors.retain(|dev, _| devs.contains(dev));
            for device in devs {
                let phys_vram =
                    strassen::internal::cuda_ffi::CudaBlockGraphRuntime::query_device_total_mem(device)
                        .unwrap_or(primary_phys_vram);
                let dev_total = effective_gpu_capacity_bytes(
                    phys_vram,
                    self.vram_cap_bytes,
                    primary_total_vram,
                );
                // Strictly bind each GPU's donor & VRAM context to THAT GPU's 1:1 `cozy-llama`
                // sidecar cache (never registering GPU 0's sidecar as GPU 1's donor).
                let dev_llm = self.node_state.llm_client_for_gpu(device);
                dev_llm.set_gpu_vram_context(device, dev_total);
                let ctx = self.vram_authority.get_or_create_device(device, dev_total);
                ctx.register_ephemeral_pool(Arc::new(CudnnAndGraphPool::new(device)));
                ctx.register_ephemeral_pool(Arc::new(SharedFlux2VaePool::new(
                    device,
                    self.shared_flux2_vae.clone(),
                )));
                if self.external_vram_donors.contains_key(&device) {
                    continue;
                }
                let donor = make_llm_vram_donor(&dev_llm, device);
                let guard = varena::register_external_vram_donor(device, donor);
                self.external_vram_donors.insert(device, guard);
            }
        }
    }

    /// Synchronize live construction residency, `cozy-llama` RPC memory snapshots, and global
    /// host-RAM budget into [`Self::vram_authority`] across all participating physical GPUs.
    ///
    /// Strictly attributes each construction ONLY to the GPU(s) owning its runner engines (or
    /// `devs[0]` before instantiation) and reads each physical GPU's own 1:1 `cozy-llama` sidecar
    /// cache from `node_state` so syncing a multi-GPU gang never zeroes a sibling GPU's LLM
    /// residency.
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    fn sync_vram_authority_for_devices(&self, devs: &[i32], effective_total_vram: u64) {
        self.vram_authority
            .set_host_ram_budget_bytes(self.effective_host_ram_budget_bytes());
        for &dev in devs {
            let ctx = self
                .vram_authority
                .get_or_create_device(dev, effective_total_vram);
            for (name, c) in &self.constructions {
                let tier = match c.warm_runner.residency() {
                    Some(WarmResidency::Gpu) => ModelResidencyTier::Gpu,
                    Some(WarmResidency::HostRam) => ModelResidencyTier::HostRam,
                    None if c.warm_level == Some(Level::Gpu) => ModelResidencyTier::Gpu,
                    None if c.warm_level == Some(Level::Ram) => ModelResidencyTier::HostRam,
                    None => ModelResidencyTier::Cold,
                };
                let engines = c
                    .warm_runner
                    .with_runner(WarmRunner::engines)
                    .unwrap_or_default();
                let engine_devs: Vec<i32> = engines.iter().map(|e| e.device_ordinal()).collect();
                let cached_key_dev = c.warm_runner.cached_key().map(|k| k.device);
                let target_devs = construction_target_devices(&engine_devs, cached_key_dev, devs);
                if !target_devs.contains(&dev) {
                    if !self
                        .node_state
                        .has_other_lane_model_on_gpu(dev, name, self.lane_id)
                    {
                        ctx.remove_model(name);
                    }
                    continue;
                }
                let mut live_vmm_weight_bytes = 0u64;
                for (idx, eng) in engines.iter().enumerate() {
                    if eng.device_ordinal() == dev {
                        live_vmm_weight_bytes =
                            live_vmm_weight_bytes.saturating_add(eng.vmm_weight_vram_bytes());
                        ctx.register_ephemeral_pool(Arc::new(VmmScratchPoolHandle::new(
                            format!("gpu{dev}:vmm_scratch:{name}:{idx}"),
                            dev,
                            eng,
                        )));
                    }
                }
                let weight_vram_bytes = if live_vmm_weight_bytes > 0 {
                    live_vmm_weight_bytes
                } else {
                    c.estimated_gpu_weight_bytes()
                };
                ctx.set_model_residency(
                    name,
                    tier,
                    weight_vram_bytes,
                    c.effective_verified_peak_vram(),
                    c.estimated_host_ram_bytes(),
                    c.warm_runner.last_used_seq().unwrap_or(0),
                );
            }
            let dev_llm = self.node_state.llm_client_for_gpu(dev);
            let llm_snap = dev_llm.last_memory_snapshot();
            let llm_in_flight = dev_llm.is_in_flight();
            let llm_vram = dev_llm.live_vram_bytes();
            let llm_host = dev_llm.live_host_ram_bytes();
            let reclaim_dev = dev_llm.reclaim_device.load(Ordering::Acquire);
            let llm_target_dev = resolve_llm_target_device(
                llm_snap.as_ref().and_then(|s| s.device),
                reclaim_dev,
                &[dev],
            );
            if llm_target_dev == Some(dev) {
                if let Some(ref snap) = llm_snap {
                    ctx.update_llm_from_rpc_snapshot(snap, llm_in_flight);
                } else {
                    ctx.update_llm_residency(LlmSidecarResidency {
                        vram_bytes: llm_vram,
                        host_ram_bytes: llm_host,
                        active_allocations: 0,
                        loaded_constructions: u64::from(llm_vram > 0),
                        in_flight: llm_in_flight,
                        source: if llm_vram > 0 {
                            LlmMemorySource::LoadFacts
                        } else {
                            LlmMemorySource::None
                        },
                    });
                }
            } else {
                ctx.update_llm_residency(LlmSidecarResidency::default());
            }
        }
    }

    fn set_answer_receiver(&mut self, rx: mpsc::Receiver<Answer>) {
        self.answer_rx = Some(rx);
    }

    fn has_quantize_entrypoint_for(&self, iface: Option<&Value>) -> bool {
        iface.or(self.package_interface.as_ref()).is_some_and(|iface| {
            api::interface::entrypoint(iface, api::interface::RECIPES).is_some()
        })
    }

    fn sync_prewarm_context(&self) {
        let mut prewarm_llm_client = self.config.llm_client.clone();
        // Background prewarm runs outside `engine`'s `DeviceExecutor::exchange`, so it must stay
        // strictly offline and never issue `Request::ModelNeed` frames while engine is idle.
        prewarm_llm_client.model_need_relay = ModelNeedRelay(None);
        self.prewarm.update_context(PrewarmRuntimeContext {
            devices: self.devices.clone(),
            vram_budget_bytes: self.vram_budget_bytes,
            cpu_smoke_mode: self.config.cpu_smoke_mode,
            root: self.config.root.clone(),
            llm_client: prewarm_llm_client,
        });
    }

    pub(crate) fn prewarm_coordinator(&self) -> Arc<BackgroundPrewarmCoordinator> {
        Arc::clone(&self.prewarm)
    }

    fn on_prewarm(&self, prewarm: executor_api::Prewarm) {
        if self.node_state.is_cuda_poisoned() {
            return;
        }
        self.sync_prewarm_context();
        self.prewarm.submit(prewarm);
    }

    fn send_checkpoint_item<W: Write + Send>(
        &mut self,
        writer: &mut W,
        item: &CheckpointItem,
    ) -> std::result::Result<(), String> {
        let seq = self.request_seq.fetch_add(1, Ordering::Relaxed);
        let wire = json!({
            "event": "request",
            "seq": seq,
            "kind": "checkpoint_item",
            "output": item.output,
            "model_id": item.model_id,
            "revision": item.revision,
            "tag": item.tag,
            "variant": item.variant,
        });
        write_frame(writer, &wire)
            .map_err(|e| format!("send checkpoint_item request to engine: {e}"))?;
        if let Some(rx) = &self.answer_rx {
            loop {
                let answer = rx.recv().map_err(|_| {
                    "engine IPC closed while awaiting checkpoint_item answer".to_owned()
                })?;
                if answer.seq != seq {
                    continue;
                }
                if !answer.ok {
                    return Err(format!(
                        "engine refused checkpoint_item ({}): {}",
                        answer.code, answer.detail
                    ));
                }
                break;
            }
        }
        Ok(())
    }

    /// Attach the IPC `Answer` receiver so sandboxed `.wasm` plugins can issue bidirectional
    /// `Request::ChildCall` / `ChildPoll` frames through `cozy:package/host.call-builtin`.
    pub fn attach_answer_channel(&mut self, rx: mpsc::Receiver<Answer>) {
        self.answer_rx = Some(rx);
    }
    /// Effective VRAM budget (in bytes) used for residency/streaming planning.
    pub fn vram_budget_bytes(&self) -> u64 {
        self.vram_budget_bytes
    }

    /// Optional hard VRAM ceiling (in bytes) passed to `varena::set_limit` (`None` = uncapped).
    pub fn vram_cap_bytes(&self) -> Option<u64> {
        self.vram_cap_bytes
    }

    pub fn loaded_construction_count(&self) -> usize {
        self.constructions.len() + self.wasm_constructions.len()
    }

    /// Shared cancellation registry so an IPC reader thread can interrupt an in-flight `Invoke`
    /// at the next denoising step boundary upon receiving out-of-band `Command::Cancel`.
    pub fn cancel_registry(&self) -> Arc<Mutex<BTreeMap<String, Arc<AtomicBool>>>> {
        Arc::clone(&self.cancelled_ids)
    }

    /// Returns `true` once this process's CUDA context has been poisoned by a sticky fatal driver
    /// fault and the worker must exit after flushing its terminal error reply.
    pub fn is_cuda_poisoned(&self) -> bool {
        self.node_state.is_cuda_poisoned()
    }

    /// Mark this worker/daemon process as CUDA-poisoned and clear host-only queued state without
    /// running CUDA/NCCL `Drop` impls (`WarmRunner` / `SharedFlux2VaeCache`) BEFORE flushing the
    /// terminal `cuda_context_poisoned` IPC reply frame (avoiding any `cuStreamSynchronize` /
    /// `ncclCommDestroy` hang on a poisoned context).
    fn poison_cuda_context(&mut self, reason: &str) {
        self.node_state.mark_cuda_poisoned(reason);
        self.prepared.clear();
        self.prepared_quantize.clear();
        self.prewarm.stop_without_join();
        tracing::error!(
            lane_id = self.lane_id,
            reason = %reason,
            "sticky fatal CUDA context fault detected; latched process poison and retiring worker after flushing reply"
        );
    }

    fn poisoned_command_refusal(&self, reply: &str, request_id: String) -> Option<Frame> {
        if !self.node_state.is_cuda_poisoned() {
            return None;
        }
        let reason = self
            .node_state
            .cuda_poisoned_reason()
            .unwrap_or_else(|| "CUDA context poisoned by a prior sticky fatal driver fault".into());
        Some(Frame {
            reply: reply.into(),
            ok: false,
            request_id,
            code: CUDA_CONTEXT_POISONED_CODE.into(),
            detail: reason.clone(),
            terminal: "failed".into(),
            origin: "runtime".into(),
            quiescent: false,
            poisoned: reason,
            ..Frame::default()
        })
    }

    /// Process a single decoded `executor_api::Command` (without streaming progress frames).
    /// Returns `Some(Frame)` for commands that expect a reply, and `None` for out-of-band
    /// commands (`Cancel`, `Preview`, `Release`).
    pub fn handle_command(&mut self, cmd: Command) -> Option<Frame> {
        let mut sink = io::sink();
        self.handle_command_with_writer(cmd, &mut sink)
            .unwrap_or_else(|e| Some(refusal("invoke", "io_error", &e.to_string())))
    }

    /// Process a single decoded `executor_api::Command`, emitting live `Event::Progress` frames
    /// to `writer` during `Invoke`.
    pub fn handle_command_with_writer<W: Write + Send>(
        &mut self,
        cmd: Command,
        writer: &mut W,
    ) -> io::Result<Option<Frame>> {
        match cmd {
            Command::Hello => Ok(Some(self.on_hello())),
            Command::Start(start) => Ok(Some(self.on_start(start))),
            Command::Load(load) => {
                let mut frame = self.on_load(*load);
                if frame.ok {
                    frame.resident_models = Some(self.snapshot_resident_models());
                }
                Ok(Some(frame))
            }
            Command::PrepareRequest(prep) => {
                let req_id = prep.request_id.clone();
                let mut frame = self.on_prepare(prep);
                if frame.request_id.is_empty() && !req_id.is_empty() {
                    frame.request_id = req_id;
                }
                Ok(Some(frame))
            }
            Command::Cancel(cancel) => {
                self.on_cancel(&cancel.request_id);
                Ok(None)
            }
            Command::Preview(preview) => {
                self.on_preview(&preview.request_id, preview.for_ms);
                Ok(None)
            }
            Command::Release(release) => {
                self.on_release(&release.constructions);
                Ok(None)
            }
            Command::Prewarm(prewarm) => {
                self.on_prewarm(*prewarm);
                Ok(None)
            }
            Command::Map(map) => {
                let req_id = map.request_id.clone();
                let mut frame = self.on_map(map);
                if frame.request_id.is_empty() && !req_id.is_empty() {
                    frame.request_id = req_id;
                }
                if frame.ok {
                    frame.resident_models = Some(self.snapshot_resident_models());
                }
                Ok(Some(frame))
            }
            Command::Invoke(invoke) => {
                let req_id = invoke.request_id.clone();
                let mut frame = self.on_invoke(*invoke, writer)?;
                if frame.request_id.is_empty() && !req_id.is_empty() {
                    frame.request_id = req_id;
                }
                frame.resident_models = Some(self.snapshot_resident_models());
                Ok(Some(frame))
            }
            Command::OpenLane(open_lane) => Ok(Some(self.on_open_lane(open_lane))),
            Command::Fork(_) => Ok(Some(refusal(
                "fork",
                "unsupported",
                "cozy-runtime starts natively in <20 ms with zero Python and does not require Zygote fork/1",
            ))),
        }
    }

    fn on_open_lane(&mut self, open_lane: executor_api::OpenLane) -> Frame {
        if let Some(frame) = self.poisoned_command_refusal("open_lane", String::new()) {
            return frame;
        }
        if self.config.disable_multi_lane
            || self.config.isolated_custom_gpu_kernel_worker
            || self.wasm_plugin.is_some()
            || self.config.wasm_module.is_some()
        {
            return refusal(
                "open_lane",
                "unsupported",
                "multi-lane node daemon mode is unavailable for this executor session",
            );
        }
        if open_lane.socket.as_os_str().is_empty() {
            return refusal(
                "open_lane",
                "invalid_request",
                "open_lane requires a non-empty IPC socket path",
            );
        }
        let child_lane_id = self.node_state.allocate_lane_id();
        let lane_cfg = self.config.clone();
        let lane_state = Arc::clone(&self.node_state);
        let socket = open_lane.socket.clone();
        let initial_devices = (!open_lane.devices.trim().is_empty()).then(|| open_lane.devices.clone());
        let label = open_lane.lane_id.clone();
        // Dial Engine's bound lane listener synchronously BEFORE replying `ok: true` so any dial
        // failure surfaces cleanly as a refusal instead of wedging Engine's `accept_unless`.
        let stream = match connect_local_stream(&socket) {
            Ok(stream) => stream,
            Err(err) => {
                tracing::warn!(
                    lane_id = child_lane_id,
                    socket = %socket.display(),
                    error = %err,
                    "multi-lane worker failed to dial Engine lane listener"
                );
                return refusal(
                    "open_lane",
                    "connect_failed",
                    &format!(
                        "failed to connect to Engine lane listener {}: {err}",
                        socket.display()
                    ),
                );
            }
        };
        let spawn = std::thread::Builder::new()
            .name(format!("cozy-runtime-lane-{child_lane_id}"))
            .spawn(move || {
                let session = ExecutorSession::new_in_daemon(
                    lane_cfg,
                    lane_state,
                    child_lane_id,
                    initial_devices,
                );
                if let Err(err) = serve_ipc_stream_with_session(stream, session) {
                    tracing::debug!(
                        lane_id = child_lane_id,
                        error = %err,
                        "multi-lane worker stream ended"
                    );
                }
            });
        match spawn {
            Ok(_) => Frame {
                reply: "open_lane".into(),
                ok: true,
                quiescent: true,
                fields: json!({
                    "lane_id": child_lane_id,
                    "label": label,
                    "devices": open_lane.devices,
                }),
                ..Frame::default()
            },
            Err(err) => refusal(
                "open_lane",
                "spawn_failed",
                &format!("failed to spawn multi-lane worker thread: {err}"),
            ),
        }
    }

    fn on_hello(&self) -> Frame {
        let pid = std::process::id();
        let ppid = platform::process::parent_of(pid).unwrap_or(0);
        let sealed = SEALED_ENV_NAMES
            .iter()
            .map(|&name| (name.to_owned(), std::env::var(name).unwrap_or_default()))
            .collect();
        let multi_lane = u32::from(
            !self.config.disable_multi_lane
                && !self.config.isolated_custom_gpu_kernel_worker
                && self.wasm_plugin.is_none()
                && self.config.wasm_module.is_none(),
        );
        let runtime_version = if self.config.isolated_custom_gpu_kernel_worker {
            format!("cozy-wasm-gpu-worker/{}", env!("CARGO_PKG_VERSION"))
        } else {
            format!("cozy-runtime/{}", env!("CARGO_PKG_VERSION"))
        };
        let parallel_capabilities = if self.config.isolated_custom_gpu_kernel_worker
            || self.wasm_plugin.is_some()
            || self.config.wasm_module.is_some()
        {
            Vec::new()
        } else {
            crate::ulysses_runtime::compiled_parallel_capabilities()
        };
        let dedicated_te_gpus = self.node_state.te_placement_router().dedicated_te_gpus();
        Frame {
            reply: "hello".into(),
            ok: true,
            hello: Hello {
                transport_challenge: self.config.transport_challenge.clone(),
                pid,
                ppid,
                pgid: pid,
                runtime_version,
                tensorfs_version: tensorfs::VERSION.to_owned(),
                sealed,
                previews: 1,
                releases: 1,
                prewarms: 1,
                multi_lane,
                parallel_capabilities,
                dedicated_te_gpus,
            },
            ..Frame::default()
        }
    }

    fn on_start(&mut self, start: executor_api::Start) -> Frame {
        if let Some(frame) = self.poisoned_command_refusal("start", String::new()) {
            return frame;
        }
        self.started = true;
        self.devices = start.devices;
        if !self.devices.trim().is_empty() {
            let primary_dev = parse_first_cuda_device(&self.devices);
            self.llm_client_cache = self.node_state.llm_client_for_gpu(primary_dev);
            if self.config.llm_client.devices.is_empty() {
                self.config.llm_client.devices = format!("cuda:{primary_dev}");
            }
        }
        self.refresh_live_target_arch();
        self.application = start.application;
        // Always reset `package_interface` on `Start` so stale state from an earlier session
        // cannot leak across invocations; fail closed on unreadable/invalid interface files.
        self.package_interface = None;
        if !start.package_interface.as_os_str().is_empty() {
            let raw = match fs::read_to_string(&start.package_interface) {
                Ok(raw) => raw,
                Err(err) => {
                    self.started = false;
                    return refusal(
                        "start",
                        "package_interface_invalid",
                        &format!(
                            "failed to read Start.package_interface {}: {err}",
                            start.package_interface.display()
                        ),
                    );
                }
            };
            let doc = match serde_json::from_str::<Value>(&raw) {
                Ok(doc) => doc,
                Err(err) => {
                    self.started = false;
                    return refusal(
                        "start",
                        "package_interface_invalid",
                        &format!(
                            "failed to parse Start.package_interface {}: {err}",
                            start.package_interface.display()
                        ),
                    );
                }
            };
            self.package_interface = Some(doc);
        } else if let Some(builtin) = api::builtins::find_by_application(&self.application) {
            self.package_interface = Some(builtin.interface_value());
        }
        let wasm_path = start
            .wasm_module
            .or_else(|| self.config.wasm_module.clone());
        let wasm_sha256 = start
            .wasm_sha256
            .or_else(|| self.config.wasm_sha256.clone());
        self.wasm_plugin = None;
        self.wasm_constructions.clear();
        self.wasm_prepared.clear();
        if self.config.isolated_custom_gpu_kernel_worker && wasm_path.is_none() {
            self.started = false;
            return refusal(
                "start",
                "wasm_module_required",
                "cozy __cozy_wasm_gpu_worker requires a .wasm module path in Start.wasm_module",
            );
        }
        let mut described_uses_custom_gpu_kernels = false;
        if let Some(wasm_path) = wasm_path {
            match CompiledWasmPlugin::from_file(
                &wasm_path,
                wasm_sha256.as_deref(),
                self.config.wasm_sandbox.clone(),
            ) {
                Ok(plugin) => {
                    // Always inspect `plugin.describe()` even when `Start.package_interface` was
                    // already provided so a stale or crafted host interface file can never hide
                    // `uses_custom_gpu_kernels: true`.
                    match plugin.describe() {
                        Ok(Some(described)) => match serde_json::from_str::<Value>(&described) {
                            Ok(doc) => {
                                if api::interface::uses_custom_gpu_kernels(&doc) {
                                    described_uses_custom_gpu_kernels = true;
                                }
                                if self.package_interface.is_none() {
                                    self.package_interface = Some(doc);
                                }
                            }
                            Err(err) => {
                                self.started = false;
                                return refusal(
                                    "start",
                                    "wasm_describe_invalid",
                                    &format!("plugin describe() returned invalid JSON: {err}"),
                                );
                            }
                        },
                        Ok(None) => {}
                        Err(err) => {
                            self.started = false;
                            return refusal(
                                "start",
                                err.code(),
                                &format!("plugin describe() failed: {err}"),
                            );
                        }
                    }
                    self.wasm_plugin = Some(Arc::new(plugin));
                }
                Err(err) => {
                    self.started = false;
                    return refusal("start", err.code(), &err.to_string());
                }
            }
        }
        if !self.config.isolated_custom_gpu_kernel_worker
            && (described_uses_custom_gpu_kernels
                || self
                    .package_interface
                    .as_ref()
                    .is_some_and(api::interface::uses_custom_gpu_kernels))
        {
            self.wasm_plugin = None;
            self.started = false;
            return refusal(
                "start",
                "custom_gpu_kernel_isolation_required",
                "package declares uses_custom_gpu_kernels=true and must execute inside an isolated cozy __cozy_wasm_gpu_worker child process",
            );
        }
        self.start_gpu_memory_limit = start.gpu_memory_limit.filter(|&n| n > 0);
        self.start_display_limit = start.display_limit;
        self.shared_gpu = start.shared;
        if !self.config.cpu_smoke_mode {
            strassen::engine::set_default_shared_gpu(self.shared_gpu);
        }
        self.refresh_live_vram_policy();
        self.ensure_external_vram_donor_registered();
        self.sync_prewarm_context();
        let kernels_absent =
            if cfg!(any(feature = "cuda", feature = "metal")) || self.wasm_plugin.is_some() {
                String::new()
            } else {
                "cozy-runtime built without `--features cuda` or `--features metal`; offline planning and IPC contract active"
                    .to_owned()
            };
        let reg = KernelRegistry::native_inventory();
        let stages = serde_json::to_value([("init_registry", 0.1_f64)]).unwrap_or(Value::Null);
        let fields = serde_json::to_value(StartFields {
            executor: if self.config.isolated_custom_gpu_kernel_worker {
                "cozy-wasm-gpu-worker"
            } else if self.wasm_plugin.is_some() {
                "cozy-runtime-wasm"
            } else {
                "cozy-runtime"
            },
            target_arch: self.config.target_arch,
            vram_budget_bytes: self.vram_budget_bytes,
            vram_cap_bytes: self.vram_cap_bytes,
            native_kernels: reg.descriptors().len(),
            fatbin_budget_mib: reg.total_estimated_fatbin_mib(),
            wasm_sha256: self.wasm_plugin.as_ref().map(|p| p.sha256().to_owned()),
            wasm_wit: self.wasm_plugin.as_ref().map(|_| WIT_CONTRACT_VERSION),
        })
        .unwrap_or(Value::Null);
        Frame {
            reply: "start".into(),
            ok: true,
            quiescent: true,
            kernels_absent,
            stages,
            fields,
            ..Frame::default()
        }
    }

    fn on_load(&mut self, load: executor_api::Load) -> Frame {
        if let Some(frame) = self.poisoned_command_refusal("load", String::new()) {
            return frame;
        }
        let t0 = Instant::now();
        if !self.started {
            return refusal("load", "not_started", "executor received load before start");
        }
        if !load.devices.is_empty() && self.devices.is_empty() {
            self.devices = load.devices.clone();
            if self.config.llm_client.devices.is_empty() && !self.devices.trim().is_empty() {
                self.config.llm_client.devices =
                    format!("cuda:{}", parse_first_cuda_device(&self.devices));
            }
            self.refresh_live_target_arch();
            self.refresh_live_vram_policy();
            self.ensure_external_vram_donor_registered();
            self.sync_prewarm_context();
        }
        if !self.config.isolated_custom_gpu_kernel_worker {
            for binding in &load.models {
                if !binding.package_interface.is_empty() {
                    let raw = match fs::read_to_string(&binding.package_interface) {
                        Ok(raw) => raw,
                        Err(err) => {
                            return refusal(
                                "load",
                                "package_interface_invalid",
                                &format!(
                                    "failed to read Binding.package_interface {}: {err}",
                                    binding.package_interface
                                ),
                            );
                        }
                    };
                    let doc = match serde_json::from_str::<Value>(&raw) {
                        Ok(doc) => doc,
                        Err(err) => {
                            return refusal(
                                "load",
                                "package_interface_invalid",
                                &format!(
                                    "failed to parse Binding.package_interface {}: {err}",
                                    binding.package_interface
                                ),
                            );
                        }
                    };
                    if api::interface::uses_custom_gpu_kernels(&doc) {
                        return refusal(
                            "load",
                            "custom_gpu_kernel_isolation_required",
                            "construction declares uses_custom_gpu_kernels=true and must execute inside an isolated cozy __cozy_wasm_gpu_worker child process",
                        );
                    }
                }
            }
        }
        if self.wasm_plugin.is_some() {
            let reused = !self.wasm_constructions.insert(load.construction);
            return Frame {
                reply: "load".into(),
                ok: true,
                reused,
                quiescent: true,
                facts: Some(LoadFacts {
                    prepare_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                    ..Default::default()
                }),
                ..Frame::default()
            };
        }
        if self.constructions.contains_key(&load.construction)
            || self.weightless_constructions.contains_key(&load.construction)
        {
            return Frame {
                reply: "load".into(),
                ok: true,
                reused: true,
                quiescent: true,
                ..Frame::default()
            };
        }

        let (construction_application, construction_interface) = resolve_binding_app_and_interface(
            &load.models,
            &self.application,
            self.package_interface.as_ref(),
        );

        let bindings: Vec<&executor_api::Binding> = load
            .models
            .iter()
            .filter(|b| !b.snapshot.is_empty() || !b.store.is_empty() || b.view.is_some())
            .collect();
        if bindings.is_empty() {
            if self.has_quantize_entrypoint_for(construction_interface.as_ref()) {
                self.weightless_constructions.insert(
                    load.construction,
                    WeightlessConstruction {
                        application: construction_application,
                        package_interface: construction_interface,
                    },
                );
                return Frame {
                    reply: "load".into(),
                    ok: true,
                    reused: false,
                    quiescent: true,
                    ..Frame::default()
                };
            }
            return refusal(
                "load",
                "invalid_binding",
                "load command contains no checkpoint binding",
            );
        }

        let mut slots = BTreeMap::new();
        let mut primary: Option<(Arc<Checkpoint>, ResolvedModel)> = None;
        let mut vae_checkpoint: Option<Arc<Checkpoint>> = None;
        let mut vae_explicit = false;
        let mut audio_vae_checkpoint: Option<Arc<Checkpoint>> = None;
        let mut audio_vae_explicit = false;
        let mut pdd8_checkpoint: Option<Arc<Checkpoint>> = None;
        let mut regenerate_lora_checkpoint: Option<Arc<Checkpoint>> = None;
        let mut connectors_checkpoint: Option<Arc<Checkpoint>> = None;
        let mut connectors_explicit = false;
        let mut text_connector_checkpoint: Option<Arc<Checkpoint>> = None;
        let mut flash_vsr_checkpoint: Option<Arc<Checkpoint>> = None;
        let mut latent_upsampler_checkpoint: Option<Arc<Checkpoint>> = None;
        let mut latent_upsampler_explicit = false;
        let mut vocoder_checkpoint: Option<Arc<Checkpoint>> = None;
        let mut vocoder_explicit = false;
        let mut text_encoder_binding: Option<(PathBuf, Option<PathBuf>, String)> = None;
        let mut text_encoder_weights_fingerprint: Option<String> = None;
        let mut text_encoder_explicit = false;
        let mut upsampler_binding: Option<(PathBuf, Option<PathBuf>, String)> = None;
        let mut edit_upsampler_binding: Option<(PathBuf, Option<PathBuf>, String)> = None;
        let mut expander_binding: Option<(PathBuf, Option<PathBuf>, String, Arc<Checkpoint>)> = None;
        let mut magic_prompt_lora_binding: Option<(
            PathBuf,
            Option<PathBuf>,
            String,
            Arc<Checkpoint>,
        )> = None;
        let mut tokenizer: Option<Arc<Tokenizer>> = None;
        let mut tokenizer_2: Option<Arc<Tokenizer>> = None;
        let mut first_arch_err: Option<Error> = None;

        for (idx, binding) in bindings.iter().enumerate() {
            let slot_name = binding_slot_name(binding, idx);
            let ck = match open_binding_checkpoint(binding, &slot_name, self.config.root.as_deref())
            {
                Ok(ck) => Arc::new(
                    ck.with_fetcher(Arc::clone(&self.active_fetcher) as Arc<dyn ObjectFetcher>),
                ),
                Err(e) => return refusal("load", "checkpoint_open_failed", &e.to_string()),
            };

            let slot_lower = slot_name.to_ascii_lowercase();
            let store_path = (!binding.store.is_empty()).then(|| PathBuf::from(&binding.store));

            let is_explicit_vae_slot = slot_lower == "vae"
                || slot_lower == "video_vae"
                || slot_lower == "vae_decoder"
                || slot_lower == "vae_encoder"
                || slot_lower.ends_with(".vae")
                || slot_lower.ends_with(".vae_decoder")
                || slot_lower.ends_with(".vae_encoder");
            let has_vae_comp = ck.header().component("vae").is_some()
                || ck.header().component("video_vae").is_some()
                || ck.header().component("vae_decoder").is_some()
                || ck.header().component("vae_encoder").is_some()
                || (is_explicit_vae_slot && ck.header().component("model").is_some());
            if has_vae_comp {
                if is_explicit_vae_slot {
                    vae_checkpoint = Some(Arc::clone(&ck));
                    vae_explicit = true;
                } else if !vae_explicit && vae_checkpoint.is_none() {
                    vae_checkpoint = Some(Arc::clone(&ck));
                }
            }

            let is_explicit_audio_vae_slot = slot_lower == "audio_vae"
                || slot_lower == "audio"
                || slot_lower.ends_with(".audio_vae");
            if ck.header().component("audio_vae").is_some() {
                if is_explicit_audio_vae_slot {
                    audio_vae_checkpoint = Some(Arc::clone(&ck));
                    audio_vae_explicit = true;
                } else if !audio_vae_explicit && audio_vae_checkpoint.is_none() {
                    audio_vae_checkpoint = Some(Arc::clone(&ck));
                }
            }

            if pdd8_checkpoint.is_none()
                && (ck.header().component("fl2va_turbo").is_some()
                    || ck.header().component("ref2va_turbo").is_some())
            {
                pdd8_checkpoint = Some(Arc::clone(&ck));
            }
            if regenerate_lora_checkpoint.is_none()
                && ck.header().component("fl2va_regenerate").is_some()
            {
                regenerate_lora_checkpoint = Some(Arc::clone(&ck));
            }

            let is_explicit_connectors_slot = slot_lower == "connectors"
                || slot_lower == "text_connectors"
                || slot_lower.ends_with(".connectors");
            let has_connectors_comp = ck.header().component("connectors").is_some()
                || ck.header().component("text_connectors").is_some()
                || ck
                    .header()
                    .components()
                    .iter()
                    .any(ltx_2_5::looks_like_ltx25_connectors_component);
            if has_connectors_comp {
                if is_explicit_connectors_slot {
                    connectors_checkpoint = Some(Arc::clone(&ck));
                    connectors_explicit = true;
                } else if !connectors_explicit && connectors_checkpoint.is_none() {
                    connectors_checkpoint = Some(Arc::clone(&ck));
                }
            }

            if text_connector_checkpoint.is_none()
                && (ck
                    .header()
                    .component("text_connector")
                    .is_some_and(minimax_h3::looks_like_ph3_text_connector_component)
                    || ck
                        .header()
                        .components()
                        .iter()
                        .any(minimax_h3::looks_like_ph3_text_connector_component))
            {
                text_connector_checkpoint = Some(Arc::clone(&ck));
            }
            if flash_vsr_checkpoint.is_none()
                && (ck
                    .header()
                    .component(relayvsr::FLASH_COMPONENT_NAME)
                    .is_some_and(relayvsr::looks_like_flash_vsr_component)
                    || ck
                        .header()
                        .components()
                        .iter()
                        .any(relayvsr::looks_like_flash_vsr_component))
            {
                flash_vsr_checkpoint = Some(Arc::clone(&ck));
            }

            let is_explicit_latent_upsampler_slot = slot_lower == "latent_upsampler"
                || slot_lower == "latent_upscaler"
                || slot_lower == "upsampler"
                || slot_lower == "upscaler"
                || slot_lower.ends_with(".latent_upsampler")
                || slot_lower.ends_with(".upscaler");
            let has_latent_upsampler_comp = ck.header().component("latent_upsampler").is_some()
                || ck.header().component("upsampler").is_some()
                || ck.header().component("upscaler").is_some()
                || ck
                    .header()
                    .components()
                    .iter()
                    .any(ltx_2_5::looks_like_ltx25_latent_upsampler_component)
                || ck
                    .header()
                    .components()
                    .iter()
                    .any(steppe_h3_video::looks_like_steppe_h3_video_component);
            if has_latent_upsampler_comp {
                if is_explicit_latent_upsampler_slot {
                    latent_upsampler_checkpoint = Some(Arc::clone(&ck));
                    latent_upsampler_explicit = true;
                } else if !latent_upsampler_explicit && latent_upsampler_checkpoint.is_none() {
                    latent_upsampler_checkpoint = Some(Arc::clone(&ck));
                }
            }

            let is_explicit_vocoder_slot =
                slot_lower == "vocoder" || slot_lower.ends_with(".vocoder");
            let has_vocoder_comp = ck.header().component("vocoder").is_some()
                || ck
                    .header()
                    .components()
                    .iter()
                    .any(ltx_2_5::looks_like_ltx25_vocoder_component);
            if has_vocoder_comp {
                if is_explicit_vocoder_slot {
                    vocoder_checkpoint = Some(Arc::clone(&ck));
                    vocoder_explicit = true;
                } else if !vocoder_explicit && vocoder_checkpoint.is_none() {
                    vocoder_checkpoint = Some(Arc::clone(&ck));
                }
            }

            let is_explicit_text_encoder_slot = slot_lower == "text_encoder"
                || slot_lower == "text_encoder_2"
                || slot_lower == "llm"
                || slot_lower == "clip"
                || slot_lower.ends_with(".text_encoder");
            if !binding.snapshot.is_empty() {
                let te_candidate = if ck.header().component("text_encoder").is_some() {
                    Some("text_encoder".to_owned())
                } else if is_explicit_text_encoder_slot {
                    ck.header()
                        .component("model")
                        .or_else(|| ck.header().components().first())
                        .map(|comp| comp.name.clone())
                } else {
                    None
                };
                if let Some(comp_name) = te_candidate {
                    let should_assign = if is_explicit_text_encoder_slot {
                        !text_encoder_explicit
                    } else {
                        !text_encoder_explicit && text_encoder_binding.is_none()
                    };
                    if should_assign {
                        text_encoder_weights_fingerprint = ck
                            .header()
                            .component(&comp_name)
                            .filter(|c| !c.tensors.is_empty())
                            .and_then(|_| component_weights_fingerprint(&ck, &comp_name).ok());
                        text_encoder_binding = Some((
                            PathBuf::from(&binding.snapshot),
                            store_path.clone().or_else(|| self.config.root.clone()),
                            comp_name,
                        ));
                        if is_explicit_text_encoder_slot {
                            text_encoder_explicit = true;
                        }
                    }
                }
            }
            if upsampler_binding.is_none()
                && slot_leaf_name(&slot_name) == "upsampler"
                && !binding.snapshot.is_empty()
                && let Some(comp) = ck
                    .header()
                    .component("model")
                    .or_else(|| ck.header().components().first())
            {
                upsampler_binding = Some((
                    PathBuf::from(&binding.snapshot),
                    store_path.clone().or_else(|| self.config.root.clone()),
                    comp.name.clone(),
                ));
            }
            if edit_upsampler_binding.is_none()
                && slot_leaf_name(&slot_name) == "edit_upsampler"
                && !binding.snapshot.is_empty()
                && let Some(comp) = ck
                    .header()
                    .component("model")
                    .or_else(|| ck.header().components().first())
            {
                edit_upsampler_binding = Some((
                    PathBuf::from(&binding.snapshot),
                    store_path.clone().or_else(|| self.config.root.clone()),
                    comp.name.clone(),
                ));
            }
            if expander_binding.is_none()
                && slot_leaf_name(&slot_name) == "expander"
                && !binding.snapshot.is_empty()
                && let Some(comp) = ck
                    .header()
                    .component("prompt_upsampler")
                    .or_else(|| ck.header().component("model"))
                    .or_else(|| ck.header().components().first())
            {
                expander_binding = Some((
                    PathBuf::from(&binding.snapshot),
                    store_path.clone().or_else(|| self.config.root.clone()),
                    comp.name.clone(),
                    Arc::clone(&ck),
                ));
            }
            if magic_prompt_lora_binding.is_none()
                && slot_leaf_name(&slot_name) == "magic_prompt_lora"
                && !binding.snapshot.is_empty()
                && let Some(comp) = ck
                    .header()
                    .component("model")
                    .or_else(|| ck.header().components().first())
            {
                magic_prompt_lora_binding = Some((
                    PathBuf::from(&binding.snapshot),
                    store_path.clone().or_else(|| self.config.root.clone()),
                    comp.name.clone(),
                    Arc::clone(&ck),
                ));
            }
            if !is_optional_companion_slot(&slot_name) {
                if tokenizer.is_none()
                    && let Some(tok) = load_tokenizer_from_checkpoint(&ck, binding)
                {
                    tokenizer = Some(Arc::new(tok));
                }
                if tokenizer_2.is_none()
                    && let Some(tok2) = load_second_tokenizer_from_checkpoint(&ck, binding)
                {
                    tokenizer_2 = Some(Arc::new(tok2));
                }
            }

            let primary_is_face_identity = matches!(
                primary.as_ref(),
                Some((_, ResolvedModel::FaceIdentity { .. }))
            );
            if !is_explicit_vae_slot && (primary.is_none() || primary_is_face_identity) {
                match resolve_model(ck.header()) {
                    Ok(model) => {
                        if primary.is_none()
                            || !matches!(model, ResolvedModel::FaceIdentity { .. })
                        {
                            primary = Some((Arc::clone(&ck), model));
                        }
                    }
                    Err(e) => {
                        if first_arch_err.is_none() {
                            first_arch_err = Some(e);
                        }
                    }
                }
            }

            slots.insert(
                slot_name.clone(),
                LoadedSlot {
                    slot_name,
                    checkpoint: ck,
                    snapshot_path: (!binding.snapshot.is_empty())
                        .then(|| PathBuf::from(&binding.snapshot)),
                    store_path,
                },
            );
        }

        let Some((primary_checkpoint, mut model)) = primary else {
            let detail = first_arch_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "no supported Tier-1/Tier-2 model found in load bindings".into());
            return refusal("load", "unsupported_architecture", &detail);
        };

        // If a separate `Load.models` binding carries a `p-h3-image` FP32 `text_connector`
        // alongside the shared 638-tensor H3 DiT (and no `audio_vae`), upgrade `MinimaxH3` ->
        // `PH3Image`.
        if model.family() == ModelFamily::MinimaxH3
            && text_connector_checkpoint.is_some()
            && audio_vae_checkpoint.is_none()
            && primary_checkpoint.header().component("audio_vae").is_none()
            && let Some(dit_comp) = primary_checkpoint.header().component("transformer")
        {
            match minimax_h3::PH3ImageModel::from_component(dit_comp) {
                Ok(ph3_model) => {
                    model = ResolvedModel::Dit(Box::new(ph3_model));
                }
                Err(e) => return refusal("load", "unsupported_architecture", &e.to_string()),
            }
        }

        let header = primary_checkpoint.header();
        let (dit_plan, stored_bytes, dominant_lane) = if let Some(arch) = model.as_dit() {
            let weights = match CheckpointResolver::resolve(header, arch) {
                Ok(w) => w,
                Err(e) => return refusal("load", "weight_validation_failed", &e.to_string()),
            };

            let plan_for_geom = |geom: &DenoiseGeometry| -> std::result::Result<
                (BlockStreamSchedule, ScheduleVerification, u64),
                (&'static str, String),
            > {
                let act_bytes = arch.estimate_activation_bytes(geom);
                let budget = VmmBudget::new(
                    self.vram_budget_bytes,
                    weights.pinned.aligned_bytes,
                    act_bytes,
                )
                .map_err(|e| ("insufficient_vram_budget", e.to_string()))?;
                let specs: Vec<_> = weights
                    .blocks
                    .iter()
                    .enumerate()
                    .map(|(idx, b)| {
                        let mut spec = arch.block_graph_spec(idx, geom, b.dominant_lane);
                        spec.region_bytes = b.aligned_bytes;
                        spec
                    })
                    .collect();
                let schedule = build_block_stream_schedule(&specs, &budget)
                    .map_err(|e| ("schedule_failed", e.to_string()))?;
                let verification = verify_schedule(&schedule, &specs, &budget)
                    .map_err(|e| ("schedule_verification_failed", e.to_string()))?;
                Ok((schedule, verification, act_bytes))
            };
            let default_geom = default_denoise_geometry_for_family(model.family());
            let (schedule, verification, act_bytes) = match plan_for_geom(&default_geom) {
                Ok(planned) => planned,
                Err((code, detail)) => {
                    // Ultra-tight explicit VRAM cap (e.g. 4–6 GiB where 4 MP / 2 MP activations
                    // leave insufficient stream window for even one block): fall back to 1 MP
                    // load-time verification for >1 MP image models while runtime
                    // `request_geometry_peak_delta_bytes` still budgets larger invoke resolutions.
                    if let Some(fallback_geom) = fallback_1mp_image_geometry(&default_geom) {
                        match plan_for_geom(&fallback_geom) {
                            Ok(planned) => planned,
                            Err((fb_code, fb_detail)) => return refusal("load", fb_code, &fb_detail),
                        }
                    } else {
                        return refusal("load", code, &detail);
                    }
                }
            };
            let total_bytes = weights.total_stored_bytes;
            let lane = weights.dominant_lane;
            (
                Some(DitLoadedPlan {
                    weights,
                    default_schedule: schedule,
                    verification,
                    default_activation_bytes: act_bytes,
                }),
                total_bytes,
                lane,
            )
        } else {
            let total_bytes = header
                .component(model.component_name())
                .map(|c| {
                    c.tensors
                        .iter()
                        .map(|t| t.dtype.byte_len(&t.shape).unwrap_or(0))
                        .sum::<u64>()
                })
                .unwrap_or(0);
            (None, total_bytes, QuantLane::Bf16)
        };

        let variant = model.variant_name();
        let family = model.family();
        let slot_count = slots.len();
        let has_vae = vae_checkpoint.is_some();
        let has_tokenizer = tokenizer.is_some();
        let has_text_encoder = text_encoder_binding.is_some();
        let has_pdd8_turbo = pdd8_checkpoint.is_some();

        let warm_runner = Arc::new(ConstructionWarmCache::new());
        let fallback_gpu_id = if self.devices.trim().is_empty() {
            0
        } else {
            parse_first_cuda_device(&self.devices)
        };
        self.node_state.register_demotable_model(
            self.lane_id,
            Arc::new(WarmCacheDemoter {
                construction: load.construction.clone(),
                family,
                warm_runner: Arc::downgrade(&warm_runner),
                fallback_gpu_id,
                estimated_vram_bytes: stored_bytes,
            }),
        );
        let face_identity_bindings = extract_face_identity_bindings(
            &primary_checkpoint,
            slots.iter().map(|(k, s)| (k.as_str(), &s.checkpoint)),
        );
        self.constructions.insert(
            load.construction.clone(),
            LoadedConstruction {
                application: construction_application,
                package_interface: construction_interface,
                model,
                dit_plan,
                primary_checkpoint,
                vae_checkpoint,
                vae_explicit,
                audio_vae_checkpoint,
                pdd8_checkpoint,
                regenerate_lora_checkpoint,
                connectors_checkpoint,
                text_connector_checkpoint,
                flash_vsr_checkpoint,
                latent_upsampler_checkpoint,
                vocoder_checkpoint,
                text_encoder_binding,
                text_encoder_weights_fingerprint,
                upsampler_binding,
                edit_upsampler_binding,
                expander_binding,
                magic_prompt_lora_binding,
                tokenizer,
                tokenizer_2,
                slots,
                face_identity_bindings,
                store_root: self.config.root.clone(),
                warm_level: None,
                warm_runner,
            },
        );

        let prepare_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let facts = LoadFacts {
            cuda_init_ms: Some(0.0),
            prepare_ms: Some(prepare_ms),
            stages: vec![("resolve_cozytensors_and_vmm_plan".into(), prepare_ms)],
            warm_ms: Some(0.0),
            filled_bytes: Some(stored_bytes),
            device_free_bytes: Some(self.vram_budget_bytes as i64),
            device_total_bytes: Some(self.vram_budget_bytes as i64),
            ..Default::default()
        };
        let fields = serde_json::to_value(LoadFields {
            variant,
            family,
            lane: dominant_lane,
            slots: slot_count,
            has_vae,
            has_tokenizer,
            has_text_encoder,
            has_pdd8_turbo,
        })
        .unwrap_or(Value::Null);
        Frame {
            reply: "load".into(),
            ok: true,
            reused: false,
            quiescent: true,
            facts: Some(facts),
            fields,
            ..Frame::default()
        }
    }

    fn apply_attention_kernel_pin(payload: &mut Value, pin: &str) {
        let pin = pin.trim();
        if pin.is_empty() {
            return;
        }
        if payload.is_null() {
            *payload = json!({});
        }
        let Some(obj) = payload.as_object_mut() else {
            return;
        };
        if let Some((scope, val)) = pin.split_once('=') {
            let scope = scope.trim();
            let val = val.trim();
            if val.is_empty() {
                return;
            }
            if scope.eq_ignore_ascii_case("profile") {
                if obj.get("profile").is_none_or(Value::is_null) {
                    obj.insert("profile".into(), Value::String(val.to_owned()));
                }
            } else if obj.get("attention_backend").is_none_or(Value::is_null)
                && obj.get("attention_kernel").is_none_or(Value::is_null)
            {
                obj.insert("attention_backend".into(), Value::String(val.to_owned()));
            }
        } else if obj.get("attention_backend").is_none_or(Value::is_null)
            && obj.get("attention_kernel").is_none_or(Value::is_null)
        {
            obj.insert("attention_backend".into(), Value::String(pin.to_owned()));
        }
    }

    fn on_prepare(&mut self, mut prep: executor_api::PrepareRequest) -> Frame {
        if let Some(frame) = self.poisoned_command_refusal("prepare_request", prep.request_id.clone())
        {
            return frame;
        }
        Self::apply_attention_kernel_pin(&mut prep.payload.0, &prep.attention_kernel);
        if self.wasm_plugin.is_some() {
            if !self.wasm_constructions.contains(&prep.construction) {
                return refusal(
                    "prepare_request",
                    "unknown_construction",
                    &format!("construction {:?} is not loaded", prep.construction),
                );
            }
            if !prep.payload.0.is_object() && !prep.payload.0.is_null() {
                return Frame {
                    reply: "prepare_request".into(),
                    ok: false,
                    request_id: prep.request_id,
                    code: "invalid_request".into(),
                    detail: "request payload must be a JSON object".into(),
                    terminal: "refused".into(),
                    origin: "request".into(),
                    ..Frame::default()
                };
            }
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            let request_id = prep.request_id;
            self.wasm_prepared.insert(
                request_id.clone(),
                PreparedWasmCall {
                    construction: prep.construction,
                    entrypoint: prep.entrypoint,
                    payload: if prep.payload.0.is_null() {
                        json!({})
                    } else {
                        prep.payload.0
                    },
                    cancelled,
                },
            );
            return Frame {
                reply: "prepare_request".into(),
                ok: true,
                request_id,
                outcome: Some(Outcome {
                    terminal: "succeeded".into(),
                    origin: String::new(),
                    code: String::new(),
                    message: String::new(),
                    traceback: String::new(),
                }),
                ..Frame::default()
            };
        }
        if prep.entrypoint == api::interface::RECIPES {
            let construction_iface = self
                .constructions
                .get(&prep.construction)
                .and_then(|c| c.package_interface.as_ref())
                .or_else(|| {
                    self.weightless_constructions
                        .get(&prep.construction)
                        .and_then(|c| c.package_interface.as_ref())
                })
                .or(self.package_interface.as_ref());
            if !self.constructions.contains_key(&prep.construction)
                && !self.weightless_constructions.contains_key(&prep.construction)
            {
                return refusal(
                    "prepare_request",
                    "unknown_construction",
                    &format!("construction {:?} is not loaded", prep.construction),
                );
            }
            let req = match QuantizeRequest::from_payload(&prep.payload.0) {
                Ok(r) => r,
                Err(detail) => {
                    return Frame {
                        reply: "prepare_request".into(),
                        ok: false,
                        request_id: prep.request_id,
                        code: "invalid_request".into(),
                        detail,
                        terminal: "refused".into(),
                        origin: "request".into(),
                        ..Frame::default()
                    };
                }
            };
            if let Err(detail) = quantize::validate_request(construction_iface, &req) {
                return Frame {
                    reply: "prepare_request".into(),
                    ok: false,
                    request_id: prep.request_id,
                    code: "invalid_request".into(),
                    detail,
                    terminal: "refused".into(),
                    origin: "request".into(),
                    ..Frame::default()
                };
            }
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            let mut features = BTreeMap::new();
            features.insert("entrypoint".into(), Value::from(api::interface::RECIPES));
            features.insert("lane".into(), Value::from(req.lane.clone()));
            if !req.recipe.is_empty() {
                features.insert("recipe".into(), Value::from(req.recipe.clone()));
            }
            self.prepared_quantize.insert(
                prep.request_id.clone(),
                PreparedQuantize {
                    construction: prep.construction,
                    req,
                    cancelled,
                },
            );
            return Frame {
                reply: "prepare_request".into(),
                ok: true,
                request_id: prep.request_id,
                outcome: Some(Outcome {
                    terminal: "succeeded".into(),
                    origin: String::new(),
                    code: String::new(),
                    message: String::new(),
                    traceback: String::new(),
                }),
                features,
                ..Frame::default()
            };
        }
        let Some(loaded) = self.constructions.get(&prep.construction) else {
            return refusal(
                "prepare_request",
                "unknown_construction",
                &format!("construction {:?} is not loaded", prep.construction),
            );
        };
        let output_schema = Self::resolve_output_schema_for(
            loaded
                .package_interface
                .as_ref()
                .or(self.package_interface.as_ref()),
            &prep.entrypoint,
        );
        let construction_app = if loaded.application.is_empty() {
            self.application.as_str()
        } else {
            loaded.application.as_str()
        };

        let family = loaded.family();
        let variant = loaded.variant_name();
        let block_count = loaded.block_count();
        let residency_mode = loaded.residency_mode_value();

        let make_prepare_err = |request_id: String, detail: String| Frame {
            reply: "prepare_request".into(),
            ok: false,
            request_id,
            code: "invalid_request".into(),
            detail,
            terminal: "refused".into(),
            origin: "request".into(),
            ..Frame::default()
        };
        let make_prepare_ok = |request_id: String, features: BTreeMap<String, Value>| Frame {
            reply: "prepare_request".into(),
            ok: true,
            request_id,
            outcome: Some(Outcome {
                terminal: "succeeded".into(),
                origin: String::new(),
                code: String::new(),
                message: String::new(),
                traceback: String::new(),
            }),
            features,
            ..Frame::default()
        };

        if family == ModelFamily::MinimaxH3
            && is_orbit_request(construction_app, &prep.entrypoint, &prep.payload.0)
        {
            let orbit_req = match OrbitRequest::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(r) => r,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            };
            let geometry = DenoiseGeometry::video(
                orbit_req.width,
                orbit_req.height,
                minimax_h3::ORBIT_GENERATED_FRAMES,
            )
            .with_reference_tokens(1);
            let timesteps = loaded
                .model
                .as_dit()
                .map(|a| a.default_schedule(&geometry, if orbit_req.turbo { 8 } else { 50 }, orbit_req.turbo))
                .unwrap_or_default();
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            let mut features = orbit_req.summary_features();
            features.insert("block_count".into(), Value::from(block_count));
            if let Some(mode) = residency_mode {
                features.insert("residency_mode".into(), mode);
            }
            let params = GenerationParams {
                prompt: orbit_req.instructions.clone(),
                negative_prompt: String::new(),
                width: orbit_req.width,
                height: orbit_req.height,
                steps: if orbit_req.turbo { 8 } else { 50 },
                guidance_scale: 1.0,
                seed: orbit_req.seed,
                num_images: 1,
                turbo: orbit_req.turbo,
                aspect_ratio: orbit_req.aspect_ratio.clone(),
            };
            self.prepared.insert(
                prep.request_id.clone(),
                PreparedCall {
                    construction: prep.construction,
                    params,
                    geometry,
                    timesteps,
                    prompt_tokens: None,
                    negative_tokens: None,
                    minimax_h3: None,
                    minimax_h3_upscale: None,
                    orbit: Some(orbit_req),
                    minimax_h3_image: None,
                    p_h3_image: None,
                    ltx25: None,
                    kandinsky6: None,
                    hy_nomas: None,
                    qwen_image_2_extras: QwenImage2RequestExtras::default(),
                    flux3_klein_extras: Flux3KleinRequestExtras::default(),
                    krea2_extras: Krea2RequestExtras::default(),
                    moss_image_extras: MossImageRequestExtras::default(),
                    fibo2_extras: Fibo2RequestExtras::default(),
                    ideogram46_extras: Ideogram46RequestExtras::default(),
                    anima_extras: AnimaRequestExtras::default(),
                    hidream_o1_extras: HiDreamO1RequestExtras::default(),
                    hunyuan_image_3_extras: HunyuanImage3RequestExtras::default(),
                    relayvsr: None,
                    upscale_dat2: None,
                    birefnet: None,
                    face_identity: None,
                    flux2_extras: Flux2RequestExtras::default(),
                    sdxl_extras: SdxlRequestExtras::default(),
                    precomputed_hidden_states: None,
                    cancelled,
                },
            );
            return make_prepare_ok(prep.request_id, features);
        }

        if family == ModelFamily::MinimaxH3
            && is_minimax_h3_upscale_entrypoint(&prep.entrypoint)
        {
            let up_req =
                match MinimaxH3UpscaleRequest::from_payload(&prep.payload.0, &BTreeMap::new()) {
                    Ok(r) => r,
                    Err(detail) => return make_prepare_err(prep.request_id, detail),
                };
            let (comp_h, comp_w, _kept_h) = up_req.resolution.canonical_16_9();
            let geometry = DenoiseGeometry::video(comp_w, comp_h, minimax_h3::H3_MIN_FRAMES);
            let timesteps = minimax_h3::regenerate::regenerate_sigmas(up_req.strength)
                .unwrap_or_default();
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            let mut features = up_req.summary_features();
            features.insert("block_count".into(), Value::from(block_count));
            if let Some(mode) = residency_mode {
                features.insert("residency_mode".into(), mode);
            }
            let params = GenerationParams {
                prompt: up_req.prompt.clone(),
                negative_prompt: String::new(),
                width: comp_w,
                height: comp_h,
                steps: timesteps.len().max(1),
                guidance_scale: 1.0,
                seed: up_req.effective_seed(),
                num_images: 1,
                turbo: false,
                aspect_ratio: None,
            };
            self.prepared.insert(
                prep.request_id.clone(),
                PreparedCall {
                    construction: prep.construction,
                    params,
                    geometry,
                    timesteps,
                    prompt_tokens: None,
                    negative_tokens: None,
                    minimax_h3: None,
                    minimax_h3_upscale: Some(up_req),
                    orbit: None,
                    minimax_h3_image: None,
                    p_h3_image: None,
                    ltx25: None,
                    kandinsky6: None,
                    hy_nomas: None,
                    qwen_image_2_extras: QwenImage2RequestExtras::default(),
                    flux3_klein_extras: Flux3KleinRequestExtras::default(),
                    krea2_extras: Krea2RequestExtras::default(),
                    moss_image_extras: MossImageRequestExtras::default(),
                    fibo2_extras: Fibo2RequestExtras::default(),
                    ideogram46_extras: Ideogram46RequestExtras::default(),
                    anima_extras: AnimaRequestExtras::default(),
                    hidream_o1_extras: HiDreamO1RequestExtras::default(),
                    hunyuan_image_3_extras: HunyuanImage3RequestExtras::default(),
                    relayvsr: None,
                    upscale_dat2: None,
                    birefnet: None,
                    face_identity: None,
                    flux2_extras: Flux2RequestExtras::default(),
                    sdxl_extras: SdxlRequestExtras::default(),
                    precomputed_hidden_states: None,
                    cancelled,
                },
            );
            return make_prepare_ok(prep.request_id, features);
        }

        if family == ModelFamily::MinimaxH3 {
            let h3_req = match MinimaxH3Request::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(r) => r,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            };
            let geometry =
                DenoiseGeometry::video(h3_req.width, h3_req.height, h3_req.num_frames)
                    .with_reference_tokens(h3_req.references.len() as u32);
            let timesteps = loaded
                .model
                .as_dit()
                .map(|a| a.default_schedule(&geometry, h3_req.steps, h3_req.turbo))
                .unwrap_or_default();
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            let mut features = h3_req.summary_features();
            features.insert("block_count".into(), Value::from(block_count));
            if let Some(mode) = residency_mode {
                features.insert("residency_mode".into(), mode);
            }
            let params = GenerationParams {
                prompt: h3_req.effective_prompt.clone(),
                negative_prompt: String::new(),
                width: h3_req.width,
                height: h3_req.height,
                steps: h3_req.steps,
                guidance_scale: 1.0,
                seed: h3_req.seed,
                num_images: 1,
                turbo: h3_req.turbo,
                aspect_ratio: h3_req.aspect_ratio.clone(),
            };
            self.prepared.insert(
                prep.request_id.clone(),
                PreparedCall {
                    construction: prep.construction,
                    params,
                    geometry,
                    timesteps,
                    prompt_tokens: None,
                    negative_tokens: None,
                    minimax_h3: Some(h3_req),
                    minimax_h3_upscale: None,
                    orbit: None,
                    minimax_h3_image: None,
                    p_h3_image: None,
                    ltx25: None,
                    kandinsky6: None,
                    hy_nomas: None,
                    qwen_image_2_extras: QwenImage2RequestExtras::default(),
                    flux3_klein_extras: Flux3KleinRequestExtras::default(),
                    krea2_extras: Krea2RequestExtras::default(),
                    moss_image_extras: MossImageRequestExtras::default(),
                    fibo2_extras: Fibo2RequestExtras::default(),
                    ideogram46_extras: Ideogram46RequestExtras::default(),
                    anima_extras: AnimaRequestExtras::default(),
                    hidream_o1_extras: HiDreamO1RequestExtras::default(),
                    hunyuan_image_3_extras: HunyuanImage3RequestExtras::default(),
                    relayvsr: None,
                    upscale_dat2: None,
                    birefnet: None,
                    face_identity: None,
                    flux2_extras: Flux2RequestExtras::default(),
                    sdxl_extras: SdxlRequestExtras::default(),
                    precomputed_hidden_states: None,
                    cancelled,
                },
            );
            return make_prepare_ok(prep.request_id, features);
        }

        if family == ModelFamily::MinimaxH3Image {
            let img_req = match MinimaxH3ImageRequest::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(r) => r,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            };
            if matches!(output_schema, OutputSchema::Single(_)) && img_req.num_images > 1 {
                return make_prepare_err(
                    prep.request_id,
                    format!(
                        "entrypoint {:?} declares a single-image output schema and cannot return num_images={}",
                        prep.entrypoint, img_req.num_images
                    ),
                );
            }
            let geometry = DenoiseGeometry::image(img_req.width, img_req.height)
                .with_text_tokens(128)
                .with_reference_tokens(estimate_reference_tokens(
                    img_req.width,
                    img_req.height,
                    img_req.references.len() as u32,
                ));
            let timesteps = loaded
                .model
                .as_dit()
                .map(|a| a.default_schedule(&geometry, minimax_h3::H3_IMAGE_STEPS, true))
                .unwrap_or_else(|| minimax_h3::H3_IMAGE_SIGMAS.to_vec());
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            let mut features = img_req.summary_features();
            features.insert("block_count".into(), Value::from(block_count));
            if let Some(mode) = residency_mode {
                features.insert("residency_mode".into(), mode);
            }
            let params = img_req.to_generation_params();
            self.prepared.insert(
                prep.request_id.clone(),
                PreparedCall {
                    construction: prep.construction,
                    params,
                    geometry,
                    timesteps,
                    prompt_tokens: None,
                    negative_tokens: None,
                    minimax_h3: None,
                    minimax_h3_upscale: None,
                    orbit: None,
                    minimax_h3_image: Some(img_req),
                    p_h3_image: None,
                    ltx25: None,
                    kandinsky6: None,
                    hy_nomas: None,
                    qwen_image_2_extras: QwenImage2RequestExtras::default(),
                    flux3_klein_extras: Flux3KleinRequestExtras::default(),
                    krea2_extras: Krea2RequestExtras::default(),
                    moss_image_extras: MossImageRequestExtras::default(),
                    fibo2_extras: Fibo2RequestExtras::default(),
                    ideogram46_extras: Ideogram46RequestExtras::default(),
                    anima_extras: AnimaRequestExtras::default(),
                    hidream_o1_extras: HiDreamO1RequestExtras::default(),
                    hunyuan_image_3_extras: HunyuanImage3RequestExtras::default(),
                    relayvsr: None,
                    upscale_dat2: None,
                    birefnet: None,
                    face_identity: None,
                    flux2_extras: Flux2RequestExtras::default(),
                    sdxl_extras: SdxlRequestExtras::default(),
                    precomputed_hidden_states: None,
                    cancelled,
                },
            );
            return make_prepare_ok(prep.request_id, features);
        }

        if family == ModelFamily::PH3Image {
            let ph3_req = match PH3ImageRequest::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(r) => r,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            };
            if matches!(output_schema, OutputSchema::Single(_)) && ph3_req.num_images > 1 {
                return make_prepare_err(
                    prep.request_id,
                    format!(
                        "entrypoint {:?} declares a single-image output schema and cannot return num_images={}",
                        prep.entrypoint, ph3_req.num_images
                    ),
                );
            }
            let geometry = DenoiseGeometry::image(ph3_req.width, ph3_req.height)
                .with_text_tokens(128)
                .with_reference_tokens(estimate_reference_tokens(
                    ph3_req.width,
                    ph3_req.height,
                    ph3_req.references.len() as u32,
                ));
            let timesteps = loaded
                .model
                .as_dit()
                .map(|a| a.default_schedule(&geometry, minimax_h3::PH3_IMAGE_STEPS, true))
                .unwrap_or_else(|| minimax_h3::PH3_IMAGE_SIGMAS.to_vec());
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            let mut features = ph3_req.summary_features();
            features.insert("block_count".into(), Value::from(block_count));
            if let Some(mode) = residency_mode {
                features.insert("residency_mode".into(), mode);
            }
            let params = ph3_req.to_generation_params();
            self.prepared.insert(
                prep.request_id.clone(),
                PreparedCall {
                    construction: prep.construction,
                    params,
                    geometry,
                    timesteps,
                    prompt_tokens: None,
                    negative_tokens: None,
                    minimax_h3: None,
                    minimax_h3_upscale: None,
                    orbit: None,
                    minimax_h3_image: None,
                    p_h3_image: Some(ph3_req),
                    ltx25: None,
                    kandinsky6: None,
                    hy_nomas: None,
                    qwen_image_2_extras: QwenImage2RequestExtras::default(),
                    flux3_klein_extras: Flux3KleinRequestExtras::default(),
                    krea2_extras: Krea2RequestExtras::default(),
                    moss_image_extras: MossImageRequestExtras::default(),
                    fibo2_extras: Fibo2RequestExtras::default(),
                    ideogram46_extras: Ideogram46RequestExtras::default(),
                    anima_extras: AnimaRequestExtras::default(),
                    hidream_o1_extras: HiDreamO1RequestExtras::default(),
                    hunyuan_image_3_extras: HunyuanImage3RequestExtras::default(),
                    relayvsr: None,
                    upscale_dat2: None,
                    birefnet: None,
                    face_identity: None,
                    flux2_extras: Flux2RequestExtras::default(),
                    sdxl_extras: SdxlRequestExtras::default(),
                    precomputed_hidden_states: None,
                    cancelled,
                },
            );
            return make_prepare_ok(prep.request_id, features);
        }

        if family == ModelFamily::Ltx25 {
            let ltx_req = match Ltx25Request::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(r) => r,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            };
            let ref_count = u32::from(ltx_req.first_frame.is_some())
                + u32::from(ltx_req.last_frame.is_some())
                + (ltx_req.keyframes.len() as u32)
                + u32::from(ltx_req.video_input.is_some());
            let geometry =
                DenoiseGeometry::video(ltx_req.width, ltx_req.height, ltx_req.num_frames)
                    .with_reference_tokens(ref_count);
            let timesteps = loaded
                .model
                .as_dit()
                .map(|a| a.default_schedule(&geometry, ltx_req.stage1_steps, true))
                .unwrap_or_default();
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            let mut features = ltx_req.summary_features();
            features.insert("block_count".into(), Value::from(block_count));
            if let Some(mode) = residency_mode {
                features.insert("residency_mode".into(), mode);
            }
            let params = GenerationParams {
                prompt: ltx_req.prompt.clone(),
                negative_prompt: String::new(),
                width: ltx_req.width,
                height: ltx_req.height,
                steps: ltx_req.stage1_steps + ltx_req.stage2_steps,
                guidance_scale: 1.0,
                seed: ltx_req.seed,
                num_images: 1,
                turbo: true,
                aspect_ratio: ltx_req.aspect_ratio.clone(),
            };
            self.prepared.insert(
                prep.request_id.clone(),
                PreparedCall {
                    construction: prep.construction,
                    params,
                    geometry,
                    timesteps,
                    prompt_tokens: None,
                    negative_tokens: None,
                    minimax_h3: None,
                    minimax_h3_upscale: None,
                    orbit: None,
                    minimax_h3_image: None,
                    p_h3_image: None,
                    ltx25: Some(ltx_req),
                    kandinsky6: None,
                    hy_nomas: None,
                    qwen_image_2_extras: QwenImage2RequestExtras::default(),
                    flux3_klein_extras: Flux3KleinRequestExtras::default(),
                    krea2_extras: Krea2RequestExtras::default(),
                    moss_image_extras: MossImageRequestExtras::default(),
                    fibo2_extras: Fibo2RequestExtras::default(),
                    ideogram46_extras: Ideogram46RequestExtras::default(),
                    hidream_o1_extras: HiDreamO1RequestExtras::default(),
                    anima_extras: AnimaRequestExtras::default(),
                    hunyuan_image_3_extras: HunyuanImage3RequestExtras::default(),
                    relayvsr: None,
                    upscale_dat2: None,
                    birefnet: None,
                    face_identity: None,
                    flux2_extras: Flux2RequestExtras::default(),
                    sdxl_extras: SdxlRequestExtras::default(),
                    precomputed_hidden_states: None,
                    cancelled,
                },
            );
            return make_prepare_ok(prep.request_id, features);
        }

        if family == ModelFamily::Kandinsky6 {
            let k6_req = match Kandinsky6Request::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(r) => r,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            };
            let geometry = DenoiseGeometry::video(k6_req.width, k6_req.height, k6_req.num_frames)
                .with_reference_tokens(
                    u32::from(k6_req.first_frame.is_some()) + u32::from(k6_req.last_frame.is_some()),
                );
            let steps = k6_req.steps.unwrap_or(if k6_req.upscale {
                kandinsky_6::KANDINSKY6_SR_DEFAULT_STEPS
            } else {
                10
            });
            let timesteps = loaded
                .model
                .as_dit()
                .map(|a| a.default_schedule(&geometry, steps, true))
                .unwrap_or_default();
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            let mut features = k6_req.summary_features();
            features.insert("block_count".into(), Value::from(block_count));
            if let Some(mode) = residency_mode {
                features.insert("residency_mode".into(), mode);
            }
            let params = GenerationParams {
                prompt: k6_req.prompt.clone(),
                negative_prompt: k6_req.negative_prompt.clone(),
                width: k6_req.width,
                height: k6_req.height,
                steps,
                guidance_scale: k6_req.guidance_scale.unwrap_or(1.0),
                seed: k6_req.seed,
                num_images: 1,
                turbo: true,
                aspect_ratio: k6_req.aspect_ratio.clone(),
            };
            self.prepared.insert(
                prep.request_id.clone(),
                PreparedCall {
                    construction: prep.construction,
                    params,
                    geometry,
                    timesteps,
                    prompt_tokens: None,
                    negative_tokens: None,
                    minimax_h3: None,
                    minimax_h3_upscale: None,
                    orbit: None,
                    minimax_h3_image: None,
                    p_h3_image: None,
                    ltx25: None,
                    kandinsky6: Some(k6_req),
                    hy_nomas: None,
                    qwen_image_2_extras: QwenImage2RequestExtras::default(),
                    flux3_klein_extras: Flux3KleinRequestExtras::default(),
                    krea2_extras: Krea2RequestExtras::default(),
                    moss_image_extras: MossImageRequestExtras::default(),
                    fibo2_extras: Fibo2RequestExtras::default(),
                    ideogram46_extras: Ideogram46RequestExtras::default(),
                    anima_extras: AnimaRequestExtras::default(),
                    hidream_o1_extras: HiDreamO1RequestExtras::default(),
                    hunyuan_image_3_extras: HunyuanImage3RequestExtras::default(),
                    relayvsr: None,
                    upscale_dat2: None,
                    birefnet: None,
                    face_identity: None,
                    flux2_extras: Flux2RequestExtras::default(),
                    sdxl_extras: SdxlRequestExtras::default(),
                    precomputed_hidden_states: None,
                    cancelled,
                },
            );
            return make_prepare_ok(prep.request_id, features);
        }

        if family == ModelFamily::HyNomas {
            let hn_req = match HyNomasRequest::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(r) => r,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            };
            let geometry = DenoiseGeometry::video(hn_req.width, hn_req.height, hn_req.num_frames)
                .with_reference_tokens(u32::from(hn_req.first_frame.is_some()));
            let timesteps = loaded
                .model
                .as_dit()
                .map(|a| a.default_schedule(&geometry, hn_req.steps, true))
                .unwrap_or_default();
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            let mut features = hn_req.summary_features();
            features.insert("block_count".into(), Value::from(block_count));
            if let Some(mode) = residency_mode {
                features.insert("residency_mode".into(), mode);
            }
            let params = GenerationParams {
                prompt: hn_req.prompt.clone(),
                negative_prompt: String::new(),
                width: hn_req.width,
                height: hn_req.height,
                steps: hn_req.steps,
                guidance_scale: 1.0,
                seed: hn_req.seed,
                num_images: 1,
                turbo: true,
                aspect_ratio: None,
            };
            self.prepared.insert(
                prep.request_id.clone(),
                PreparedCall {
                    construction: prep.construction,
                    params,
                    geometry,
                    timesteps,
                    prompt_tokens: None,
                    negative_tokens: None,
                    minimax_h3: None,
                    minimax_h3_upscale: None,
                    orbit: None,
                    minimax_h3_image: None,
                    p_h3_image: None,
                    ltx25: None,
                    kandinsky6: None,
                    hy_nomas: Some(hn_req),
                    qwen_image_2_extras: QwenImage2RequestExtras::default(),
                    flux3_klein_extras: Flux3KleinRequestExtras::default(),
                    krea2_extras: Krea2RequestExtras::default(),
                    moss_image_extras: MossImageRequestExtras::default(),
                    fibo2_extras: Fibo2RequestExtras::default(),
                    ideogram46_extras: Ideogram46RequestExtras::default(),
                    anima_extras: AnimaRequestExtras::default(),
                    hidream_o1_extras: HiDreamO1RequestExtras::default(),
                    hunyuan_image_3_extras: HunyuanImage3RequestExtras::default(),
                    relayvsr: None,
                    upscale_dat2: None,
                    birefnet: None,
                    face_identity: None,
                    flux2_extras: Flux2RequestExtras::default(),
                    sdxl_extras: SdxlRequestExtras::default(),
                    precomputed_hidden_states: None,
                    cancelled,
                },
            );
            return make_prepare_ok(prep.request_id, features);
        }

        if family == ModelFamily::RelayVsr {
            let rvsr_req = match RelayVsrRequest::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(r) => r,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            };
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            let mut features = rvsr_req.summary_features();
            features.insert("block_count".into(), Value::from(block_count));
            if let Some(mode) = residency_mode {
                features.insert("residency_mode".into(), mode);
            }
            self.prepared.insert(
                prep.request_id.clone(),
                PreparedCall {
                    construction: prep.construction,
                    params: GenerationParams {
                        prompt: String::new(),
                        negative_prompt: String::new(),
                        width: 0,
                        height: 0,
                        steps: 1,
                        guidance_scale: 1.0,
                        seed: rvsr_req.seed,
                        num_images: 1,
                        turbo: false,
                        aspect_ratio: rvsr_req.aspect_ratio.map(|_| "16:9".to_owned()),
                    },
                    geometry: DenoiseGeometry::image_1024(),
                    timesteps: Vec::new(),
                    prompt_tokens: None,
                    negative_tokens: None,
                    minimax_h3: None,
                    minimax_h3_upscale: None,
                    orbit: None,
                    minimax_h3_image: None,
                    p_h3_image: None,
                    ltx25: None,
                    kandinsky6: None,
                    hy_nomas: None,
                    qwen_image_2_extras: QwenImage2RequestExtras::default(),
                    flux3_klein_extras: Flux3KleinRequestExtras::default(),
                    krea2_extras: Krea2RequestExtras::default(),
                    moss_image_extras: MossImageRequestExtras::default(),
                    fibo2_extras: Fibo2RequestExtras::default(),
                    ideogram46_extras: Ideogram46RequestExtras::default(),
                    anima_extras: AnimaRequestExtras::default(),
                    hidream_o1_extras: HiDreamO1RequestExtras::default(),
                    hunyuan_image_3_extras: HunyuanImage3RequestExtras::default(),
                    relayvsr: Some(rvsr_req),
                    upscale_dat2: None,
                    birefnet: None,
                    face_identity: None,
                    flux2_extras: Flux2RequestExtras::default(),
                    sdxl_extras: SdxlRequestExtras::default(),
                    precomputed_hidden_states: None,
                    cancelled,
                },
            );
            return make_prepare_ok(prep.request_id, features);
        }

        if family == ModelFamily::UpscaleDat2 {
            let dat2_req = match UpscaleDat2Request::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(r) => r,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            };
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            let features = dat2_req.summary_features();
            self.prepared.insert(
                prep.request_id.clone(),
                PreparedCall {
                    construction: prep.construction,
                    params: GenerationParams {
                        prompt: String::new(),
                        negative_prompt: String::new(),
                        width: 0,
                        height: 0,
                        steps: 1,
                        guidance_scale: 1.0,
                        seed: 0,
                        num_images: 1,
                        turbo: false,
                        aspect_ratio: None,
                    },
                    geometry: DenoiseGeometry::image_1024(),
                    timesteps: Vec::new(),
                    prompt_tokens: None,
                    negative_tokens: None,
                    minimax_h3: None,
                    minimax_h3_upscale: None,
                    orbit: None,
                    minimax_h3_image: None,
                    p_h3_image: None,
                    ltx25: None,
                    kandinsky6: None,
                    hy_nomas: None,
                    qwen_image_2_extras: QwenImage2RequestExtras::default(),
                    flux3_klein_extras: Flux3KleinRequestExtras::default(),
                    krea2_extras: Krea2RequestExtras::default(),
                    moss_image_extras: MossImageRequestExtras::default(),
                    fibo2_extras: Fibo2RequestExtras::default(),
                    ideogram46_extras: Ideogram46RequestExtras::default(),
                    anima_extras: AnimaRequestExtras::default(),
                    hidream_o1_extras: HiDreamO1RequestExtras::default(),
                    hunyuan_image_3_extras: HunyuanImage3RequestExtras::default(),
                    relayvsr: None,
                    upscale_dat2: Some(dat2_req),
                    birefnet: None,
                    face_identity: None,
                    flux2_extras: Flux2RequestExtras::default(),
                    sdxl_extras: SdxlRequestExtras::default(),
                    precomputed_hidden_states: None,
                    cancelled,
                },
            );
            return make_prepare_ok(prep.request_id, features);
        }

        if family == ModelFamily::BiRefNet {
            let biref_req = match BiRefNetRequest::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(r) => r,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            };
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            let features = biref_req.summary_features();
            self.prepared.insert(
                prep.request_id.clone(),
                PreparedCall {
                    construction: prep.construction,
                    params: GenerationParams {
                        prompt: String::new(),
                        negative_prompt: String::new(),
                        width: 0,
                        height: 0,
                        steps: 1,
                        guidance_scale: 1.0,
                        seed: 0,
                        num_images: 1,
                        turbo: false,
                        aspect_ratio: None,
                    },
                    geometry: DenoiseGeometry::image_1024(),
                    timesteps: Vec::new(),
                    prompt_tokens: None,
                    negative_tokens: None,
                    minimax_h3: None,
                    minimax_h3_upscale: None,
                    orbit: None,
                    minimax_h3_image: None,
                    p_h3_image: None,
                    ltx25: None,
                    kandinsky6: None,
                    hy_nomas: None,
                    qwen_image_2_extras: QwenImage2RequestExtras::default(),
                    flux3_klein_extras: Flux3KleinRequestExtras::default(),
                    krea2_extras: Krea2RequestExtras::default(),
                    moss_image_extras: MossImageRequestExtras::default(),
                    fibo2_extras: Fibo2RequestExtras::default(),
                    ideogram46_extras: Ideogram46RequestExtras::default(),
                    anima_extras: AnimaRequestExtras::default(),
                    hidream_o1_extras: HiDreamO1RequestExtras::default(),
                    hunyuan_image_3_extras: HunyuanImage3RequestExtras::default(),
                    relayvsr: None,
                    upscale_dat2: None,
                    birefnet: Some(biref_req),
                    face_identity: None,
                    flux2_extras: Flux2RequestExtras::default(),
                    sdxl_extras: SdxlRequestExtras::default(),
                    precomputed_hidden_states: None,
                    cancelled,
                },
            );
            return make_prepare_ok(prep.request_id, features);
        }

        if family == ModelFamily::FaceIdentity {
            let face_req = match FaceIdentityRequest::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(r) => r,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            };
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            let features = face_req.summary_features();
            self.prepared.insert(
                prep.request_id.clone(),
                PreparedCall {
                    construction: prep.construction,
                    params: GenerationParams {
                        prompt: String::new(),
                        negative_prompt: String::new(),
                        width: 0,
                        height: 0,
                        steps: 1,
                        guidance_scale: 1.0,
                        seed: 0,
                        num_images: 1,
                        turbo: false,
                        aspect_ratio: None,
                    },
                    geometry: DenoiseGeometry::image_1024(),
                    timesteps: Vec::new(),
                    prompt_tokens: None,
                    negative_tokens: None,
                    minimax_h3: None,
                    minimax_h3_upscale: None,
                    orbit: None,
                    minimax_h3_image: None,
                    p_h3_image: None,
                    ltx25: None,
                    kandinsky6: None,
                    hy_nomas: None,
                    qwen_image_2_extras: QwenImage2RequestExtras::default(),
                    flux3_klein_extras: Flux3KleinRequestExtras::default(),
                    krea2_extras: Krea2RequestExtras::default(),
                    moss_image_extras: MossImageRequestExtras::default(),
                    fibo2_extras: Fibo2RequestExtras::default(),
                    ideogram46_extras: Ideogram46RequestExtras::default(),
                    anima_extras: AnimaRequestExtras::default(),
                    hidream_o1_extras: HiDreamO1RequestExtras::default(),
                    hunyuan_image_3_extras: HunyuanImage3RequestExtras::default(),
                    relayvsr: None,
                    upscale_dat2: None,
                    birefnet: None,
                    face_identity: Some(face_req),
                    flux2_extras: Flux2RequestExtras::default(),
                    sdxl_extras: SdxlRequestExtras::default(),
                    precomputed_hidden_states: None,
                    cancelled,
                },
            );
            return make_prepare_ok(prep.request_id, features);
        }

        let flux2_extras = if family == ModelFamily::Flux2 {
            match Flux2RequestExtras::from_payload_with_entrypoint(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(ex) => ex,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            }
        } else {
            Flux2RequestExtras::default()
        };
        let sdxl_extras = if family == ModelFamily::Sdxl {
            match SdxlRequestExtras::from_payload_with_entrypoint(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(ex) => ex,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            }
        } else {
            SdxlRequestExtras::default()
        };
        let qwen_image_2_extras = if family == ModelFamily::QwenImage2 {
            match QwenImage2RequestExtras::from_payload_with_entrypoint(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(ex) => ex,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            }
        } else {
            QwenImage2RequestExtras::default()
        };
        let flux3_klein_extras = if family == ModelFamily::Flux3Klein {
            match Flux3KleinRequestExtras::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(ex) => ex,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            }
        } else {
            Flux3KleinRequestExtras::default()
        };
        let krea2_extras = if family == ModelFamily::Krea2 {
            match Krea2RequestExtras::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(ex) => ex,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            }
        } else {
            Krea2RequestExtras::default()
        };
        let moss_image_extras = if family == ModelFamily::MossImage {
            match MossImageRequestExtras::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(ex) => ex,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            }
        } else {
            MossImageRequestExtras::default()
        };
        let fibo2_extras = if family == ModelFamily::Fibo2 {
            match Fibo2RequestExtras::from_payload_with_app(
                &prep.payload.0,
                construction_app,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(ex) => ex,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            }
        } else {
            Fibo2RequestExtras::default()
        };
        let ideogram46_extras = if family == ModelFamily::Ideogram46 {
            match Ideogram46RequestExtras::from_payload(&prep.payload.0, &BTreeMap::new()) {
                Ok(ex) => ex,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            }
        } else {
            Ideogram46RequestExtras::default()
        };
        let anima_extras = if family == ModelFamily::Anima {
            match AnimaRequestExtras::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(ex) => ex,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            }
        } else {
            AnimaRequestExtras::default()
        };
        let hidream_o1_extras = if family == ModelFamily::HiDreamO1 {
            match HiDreamO1RequestExtras::from_payload(
                &prep.payload.0,
                &prep.entrypoint,
                &BTreeMap::new(),
            ) {
                Ok(ex) => ex,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            }
        } else {
            HiDreamO1RequestExtras::default()
        };
        let hunyuan_image_3_extras = if family == ModelFamily::HunyuanImage3 {
            match HunyuanImage3RequestExtras::from_payload(&prep.payload.0, &BTreeMap::new()) {
                Ok(ex) => ex,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            }
        } else {
            HunyuanImage3RequestExtras::default()
        };
        let precomputed_hidden_states = match family {
            ModelFamily::Flux2 => flux2_extras.hidden_states_path.clone(),
            ModelFamily::QwenImage2 => qwen_image_2_extras.hidden_states_path.clone(),
            ModelFamily::Flux3Klein => flux3_klein_extras.hidden_states_path.clone(),
            ModelFamily::Krea2 => krea2_extras.hidden_states_path.clone(),
            ModelFamily::MossImage => moss_image_extras.hidden_states_path.clone(),
            ModelFamily::Fibo2 => fibo2_extras.hidden_states_path.clone(),
            ModelFamily::Ideogram46 => ideogram46_extras.hidden_states_path.clone(),
            ModelFamily::Anima => anima_extras.hidden_states_path.clone(),
            _ => None,
        };

        let mut params =
            match parse_generation_params(&prep.payload.0, &prep.entrypoint, family, &variant) {
                Ok(p) => p,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            };
        if family == ModelFamily::Sdxl
            && prep
                .payload
                .0
                .as_object()
                .is_none_or(|o| o.get("steps").is_none() && o.get("num_inference_steps").is_none())
            && !params.turbo
        {
            params.steps = sdxl_extras.scheduler.default_steps();
        }
        if family == ModelFamily::Fibo2 && fibo2_extras.rmbg3_mode.is_some() {
            let obj = prep.payload.0.as_object();
            params.prompt = crate::fibo2_app::rmbg3_prompt_json();
            params.turbo = true;
            if obj.is_none_or(|o| {
                o.get("steps").is_none_or(Value::is_null)
                    && o.get("num_inference_steps").is_none_or(Value::is_null)
            }) {
                params.steps = crate::fibo2_app::RMBG3_STEPS;
            }
            if obj.is_none_or(|o| {
                o.get("guidance").is_none_or(Value::is_null)
                    && o.get("guidance_scale").is_none_or(Value::is_null)
            }) {
                params.guidance_scale = crate::fibo2_app::RMBG3_GUIDANCE;
            }
            if obj.is_none_or(|o| o.get("seed").is_none_or(Value::is_null)) {
                params.seed = 0;
            }
        }

        if matches!(output_schema, OutputSchema::Single(_)) && params.num_images > 1 {
            return make_prepare_err(
                prep.request_id,
                format!(
                    "entrypoint {:?} declares a single-image output schema and cannot return num_images={}",
                    prep.entrypoint, params.num_images
                ),
            );
        }

        let text_tokens = match family {
            ModelFamily::Sdxl => sdxl::SDXL_DEFAULT_TEXT_TOKENS,
            _ => flux_2::FLUX2_MAX_TEXT_TOKENS,
        };
        let encode_opts = match family {
            ModelFamily::Sdxl => EncodeOptions::clip_77(),
            _ => EncodeOptions::flux2_512(),
        };
        let prompt_tokens = loaded
            .tokenizer
            .as_ref()
            .map(|tok| tok.encode_with_options(&params.prompt, encode_opts));
        let negative_tokens = if params.negative_prompt.is_empty() {
            None
        } else {
            loaded
                .tokenizer
                .as_ref()
                .map(|tok| tok.encode_with_options(&params.negative_prompt, encode_opts))
        };

        let ref_image_count: u32 = match family {
            ModelFamily::Flux2 => flux2_extras.references.len() as u32,
            ModelFamily::Flux3Klein => flux3_klein_extras.references.len() as u32,
            ModelFamily::Fibo2 => fibo2_extras.images.len() as u32,
            ModelFamily::Ideogram46 => ideogram46_extras.references.len() as u32,
            ModelFamily::Krea2 => krea2_extras.reference_images.len() as u32,
            ModelFamily::MossImage => moss_image_extras.references.len() as u32,
            ModelFamily::HiDreamO1 => hidream_o1_extras.pictures.len() as u32,
            ModelFamily::HunyuanImage3 => hunyuan_image_3_extras.pictures.len() as u32,
            ModelFamily::QwenImage2 => qwen_image_2_extras.reference_images.len() as u32,
            _ => 0,
        };
        let geometry = DenoiseGeometry::image(params.width, params.height)
            .with_text_tokens(text_tokens)
            .with_reference_tokens(estimate_reference_tokens(
                params.width,
                params.height,
                ref_image_count,
            ));
        let timesteps = loaded
            .model
            .as_dit()
            .map(|a| a.default_schedule(&geometry, params.steps, params.turbo))
            .unwrap_or_default();
        let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);

        let mut features = BTreeMap::new();
        features.insert("width".into(), Value::from(params.width));
        features.insert("height".into(), Value::from(params.height));
        features.insert("steps".into(), Value::from(params.steps));
        features.insert("guidance_scale".into(), Value::from(params.guidance_scale));
        features.insert("seed".into(), Value::from(params.seed));
        features.insert("num_images".into(), Value::from(params.num_images));
        features.insert("turbo".into(), Value::from(params.turbo));
        features.insert("block_count".into(), Value::from(block_count));
        if let Some(ref ar) = params.aspect_ratio {
            features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
        }
        if let Some(ref seq) = prompt_tokens {
            let real_tokens = seq.attention_mask.iter().filter(|&&m| m != 0).count();
            features.insert("prompt_tokens".into(), Value::from(real_tokens));
            features.insert("prompt_truncated".into(), Value::from(seq.truncated));
        }
        if let Some(mode) = residency_mode {
            features.insert("residency_mode".into(), mode);
        }

        if family == ModelFamily::Flux2 {
            features.insert(
                "output_format".into(),
                Value::from(flux2_extras.output_format.as_str()),
            );
            if !flux2_extras.references.is_empty() {
                features.insert(
                    "reference_count".into(),
                    Value::from(flux2_extras.references.len()),
                );
            }
            if flux2_extras.has_edit_target {
                features.insert("edit_preserve".into(), Value::from(true));
            }
        }
        if family == ModelFamily::Sdxl {
            let resolved_hd = crate::sdxl_app::resolve_sdxl_hidiffusion(
                params.width,
                params.height,
                params.steps,
                params.guidance_scale,
                &params.negative_prompt,
                &sdxl_extras,
            );
            features.insert(
                "output_format".into(),
                Value::from(sdxl_extras.output_format.as_str()),
            );
            features.insert("hidiffusion".into(), Value::from(resolved_hd.applied));
            features.insert(
                "scheduler".into(),
                Value::from(resolved_hd.scheduler.as_str()),
            );
            if resolved_hd.applied {
                features.insert("steps".into(), Value::from(resolved_hd.steps));
                features.insert(
                    "guidance_scale".into(),
                    Value::from(resolved_hd.guidance_scale),
                );
            }
            if sdxl_extras.init_image.is_some() {
                features.insert("img2img".into(), Value::from(true));
                features.insert("strength".into(), Value::from(sdxl_extras.strength));
            }
            if sdxl_extras.has_edit_target {
                features.insert("edit_preserve".into(), Value::from(true));
            }
        }
        if family == ModelFamily::QwenImage2 {
            features.insert(
                "output_format".into(),
                Value::from(qwen_image_2_extras.output_format.as_str()),
            );
            features.insert(
                "reference_count".into(),
                Value::from(qwen_image_2_extras.reference_images.len()),
            );
            if qwen_image_2_extras.init_image.is_some() {
                features.insert("img2img".into(), Value::from(true));
                features.insert("strength".into(), Value::from(qwen_image_2_extras.strength));
            }
            if qwen_image_2_extras.has_edit_target {
                features.insert("edit_preserve".into(), Value::from(true));
            }
            features.insert(
                "prompt_upsampling".into(),
                Value::from(qwen_image_2_extras.prompt_upsampling),
            );
            if qwen_image_2_extras.transparent {
                features.insert("transparent".into(), Value::from(true));
            }
        }
        if family == ModelFamily::Flux3Klein {
            features.insert(
                "output_format".into(),
                Value::from(flux3_klein_extras.output_format.as_str()),
            );
            features.insert(
                "reference_count".into(),
                Value::from(flux3_klein_extras.references.len()),
            );
            if flux3_klein_extras.upscale {
                features.insert("upscale".into(), Value::from(true));
                features.insert("denoise".into(), Value::from(flux3_klein_extras.denoise));
            }
            if flux3_klein_extras.has_edit_target {
                features.insert("edit_preserve".into(), Value::from(true));
            }
            features.insert(
                "prompt_upsampling".into(),
                Value::from(flux3_klein_extras.prompt_upsampling),
            );
        }
        if family == ModelFamily::Krea2 {
            features.insert(
                "output_format".into(),
                Value::from(krea2_extras.output_format.as_str()),
            );
            features.insert(
                "reference_count".into(),
                Value::from(krea2_extras.reference_images.len()),
            );
            if krea2_extras.has_edit_target {
                features.insert("edit_preserve".into(), Value::from(true));
            }
        }
        if family == ModelFamily::MossImage {
            features.insert(
                "output_format".into(),
                Value::from(moss_image_extras.output_format.as_str()),
            );
            features.insert(
                "reference_count".into(),
                Value::from(moss_image_extras.references.len()),
            );
            if !moss_image_extras.regions.is_empty() {
                features.insert("region_count".into(), Value::from(moss_image_extras.regions.len()));
            }
            if moss_image_extras.has_edit_target {
                features.insert("edit_preserve".into(), Value::from(true));
            }
        }
        if family == ModelFamily::Fibo2 {
            features.insert(
                "output_format".into(),
                Value::from(fibo2_extras.output_format.as_str()),
            );
            features.insert(
                "reference_count".into(),
                Value::from(fibo2_extras.images.len()),
            );
            features.insert(
                "prompt_upsampling".into(),
                Value::from(fibo2_extras.prompt_upsampling),
            );
            if fibo2_extras.has_edit_target {
                features.insert("edit_preserve".into(), Value::from(true));
            }
            if let Some(rmbg_mode) = fibo2_extras.rmbg3_mode {
                features.insert("output_mode".into(), Value::from(rmbg_mode.as_str()));
            }
        }
        if family == ModelFamily::Ideogram46 {
            features.insert(
                "output_format".into(),
                Value::from(ideogram46_extras.output_format.as_str()),
            );
            features.insert(
                "reference_count".into(),
                Value::from(ideogram46_extras.references.len()),
            );
            if ideogram46_extras.has_edit_target {
                features.insert("edit_preserve".into(), Value::from(true));
            }
        }
        if family == ModelFamily::Anima {
            features.insert(
                "output_format".into(),
                Value::from(anima_extras.output_format.as_str()),
            );
            features.insert(
                "cfg_interval_start".into(),
                Value::from(anima_extras.cfg_interval_start),
            );
            features.insert(
                "cfg_interval_stop".into(),
                Value::from(anima_extras.cfg_interval_stop),
            );
            if anima_extras.first_block_cache > 0.0 {
                features.insert(
                    "first_block_cache".into(),
                    Value::from(anima_extras.first_block_cache),
                );
            }
            if anima_extras.image.is_some() {
                features.insert("img2img".into(), Value::from(true));
                features.insert("strength".into(), Value::from(anima_extras.strength));
            }
            if anima_extras.mask_image.is_some() || anima_extras.inpaint_control.is_some() {
                features.insert("inpaint".into(), Value::from(true));
            }
            if !anima_extras.loras.is_empty() {
                features.insert("lora_count".into(), Value::from(anima_extras.loras.len()));
            }
        }
        if family == ModelFamily::HiDreamO1 {
            features.insert(
                "output_format".into(),
                Value::from(hidream_o1_extras.output_format.as_str()),
            );
            features.insert(
                "pictures".into(),
                Value::from(hidream_o1_extras.pictures.len()),
            );
            features.insert(
                "guidance_interval".into(),
                Value::from(hidream_o1_extras.guidance_interval),
            );
        }
        if family == ModelFamily::HunyuanImage3 {
            features.insert(
                "output_format".into(),
                Value::from(hunyuan_image_3_extras.output_format.as_str()),
            );
            features.insert(
                "reference_count".into(),
                Value::from(hunyuan_image_3_extras.pictures.len()),
            );
            features.insert(
                "prompt_upsampling".into(),
                Value::from(hunyuan_image_3_extras.prompt_upsampling),
            );
            if let Some(mp) = hunyuan_image_3_extras.megapixels {
                features.insert("megapixels".into(), Value::from(mp));
            }
        }
        self.prepared.insert(
            prep.request_id.clone(),
            PreparedCall {
                construction: prep.construction,
                params,
                geometry,
                timesteps,
                prompt_tokens,
                negative_tokens,
                minimax_h3: None,
                minimax_h3_upscale: None,
                orbit: None,
                minimax_h3_image: None,
                p_h3_image: None,
                ltx25: None,
                kandinsky6: None,
                hy_nomas: None,
                qwen_image_2_extras,
                flux3_klein_extras,
                krea2_extras,
                moss_image_extras,
                fibo2_extras,
                ideogram46_extras,
                anima_extras,
                hidream_o1_extras,
                hunyuan_image_3_extras,
                relayvsr: None,
                upscale_dat2: None,
                birefnet: None,
                face_identity: None,
                flux2_extras,
                sdxl_extras,
                precomputed_hidden_states,
                cancelled,
            },
        );
        make_prepare_ok(prep.request_id, features)
    }

    fn on_invoke_wasm<W: Write + Send>(
        &mut self,
        plugin: Arc<CompiledWasmPlugin>,
        invoke: executor_api::Invoke,
        writer: &mut W,
    ) -> io::Result<Frame> {
        let t0 = Instant::now();
        let was_cancelled = is_cancelled(&self.cancelled_ids, &invoke.request_id);
        let prepared = self.wasm_prepared.remove(&invoke.request_id);
        if was_cancelled {
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
        }

        if !self.wasm_constructions.contains(&invoke.construction) {
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            return Ok(refusal(
                "invoke",
                "unknown_construction",
                &format!("construction {:?} is not loaded", invoke.construction),
            ));
        }

        if let Err(err) = validate_spool_dir(&invoke.spool) {
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            return Ok(refusal("invoke", "invalid_spool", &err.to_string()));
        }

        let cancel_flag = prepared
            .as_ref()
            .map(|p| Arc::clone(&p.cancelled))
            .unwrap_or_else(|| acquire_cancel_flag(&self.cancelled_ids, &invoke.request_id));
        let entrypoint = if !invoke.entrypoint.is_empty() {
            invoke.entrypoint.clone()
        } else {
            prepared
                .as_ref()
                .map(|p| p.entrypoint.clone())
                .unwrap_or_default()
        };
        let payload_val = prepared
            .map(|p| p.payload)
            .unwrap_or_else(|| json!({}));
        let request_json = serde_json::to_string(&payload_val)
            .unwrap_or_else(|_| "{}".to_owned());

        let mut allowed_inputs = BTreeMap::new();
        for (field, input) in &invoke.inputs {
            allowed_inputs.insert(field.clone(), input.local.clone());
            if !input.digest.is_empty() {
                allowed_inputs
                    .entry(input.digest.clone())
                    .or_insert_with(|| input.local.clone());
            }
        }
        let deadline = invoke
            .deadline_s
            .filter(|d| d.is_finite() && *d > 0.0)
            .map(|d| Instant::now() + Duration::from_secs_f64(d));

        enum HostBridgeMsg {
            Event(WasmHostEvent),
            CallBuiltin {
                target: String,
                request_json: String,
                reply_tx: mpsc::SyncSender<std::result::Result<String, String>>,
            },
        }

        struct BridgeSink(mpsc::Sender<HostBridgeMsg>);
        impl EventSink for BridgeSink {
            fn on_event(&mut self, event: WasmHostEvent) {
                let _ = self.0.send(HostBridgeMsg::Event(event));
            }
        }

        struct BridgeBuiltins(mpsc::Sender<HostBridgeMsg>);
        impl BuiltinCaller for BridgeBuiltins {
            fn call_builtin(
                &mut self,
                target: &str,
                request_json: &str,
            ) -> std::result::Result<String, String> {
                let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                self.0
                    .send(HostBridgeMsg::CallBuiltin {
                        target: target.to_owned(),
                        request_json: request_json.to_owned(),
                        reply_tx,
                    })
                    .map_err(|_| "wasm host bridge closed".to_owned())?;
                reply_rx
                    .recv()
                    .map_err(|_| "wasm host builtin callback closed".to_owned())?
            }
        }

        let ctx = WasmInvokeContext {
            request_id: invoke.request_id.clone(),
            entrypoint,
            request_json,
            spool: invoke.spool.clone(),
            max_output_bytes: invoke.max_output_bytes,
            allowed_inputs,
            cancel_flag: Arc::clone(&cancel_flag),
            deadline,
        };

        let request_id = invoke.request_id.clone();
        let builtin_handler = self.config.builtin_handler.clone();
        let mut io_err: Option<io::Error> = None;

        let exec_res = std::thread::scope(|scope| {
            let (tx, rx) = mpsc::channel::<HostBridgeMsg>();
            let sink = Box::new(BridgeSink(tx.clone()));
            let builtins = Box::new(BridgeBuiltins(tx));
            let worker = scope.spawn(move || plugin.invoke(ctx, sink, builtins));

            while let Ok(msg) = rx.recv() {
                match msg {
                    HostBridgeMsg::Event(WasmHostEvent::Progress {
                        stage,
                        fraction,
                        detail,
                    }) => {
                        let frame = Frame {
                            event: Some(Event::Progress),
                            request_id: request_id.clone(),
                            kind: Kind::Progress,
                            stage,
                            stage_fraction: fraction.map(f64::from),
                            name: detail.unwrap_or_default(),
                            ..Frame::default()
                        };
                        if let Err(err) = write_frame(&mut *writer, &frame) {
                            cancel_flag.store(true, Ordering::Release);
                            io_err = Some(err);
                            break;
                        }
                    }
                    HostBridgeMsg::Event(WasmHostEvent::Log { level, msg }) => {
                        let frame = Frame {
                            event: Some(Event::Progress),
                            request_id: request_id.clone(),
                            kind: Kind::Log,
                            name: msg,
                            value: json!(level),
                            ..Frame::default()
                        };
                        if let Err(err) = write_frame(&mut *writer, &frame) {
                            cancel_flag.store(true, Ordering::Release);
                            io_err = Some(err);
                            break;
                        }
                    }
                    HostBridgeMsg::CallBuiltin {
                        target,
                        request_json,
                        reply_tx,
                    } => {
                        if let Some(handler) = &builtin_handler {
                            let res = handler(&target, &request_json);
                            let _ = reply_tx.send(res);
                        } else {
                            match self.call_builtin_via_ipc(
                                &target,
                                &request_json,
                                &cancel_flag,
                                deadline,
                                writer,
                            ) {
                                Ok(resp) => {
                                    let _ = reply_tx.send(Ok(resp));
                                }
                                Err(BuiltinIpcError::Guest(msg)) => {
                                    let _ = reply_tx.send(Err(msg));
                                }
                                Err(BuiltinIpcError::Io(err)) => {
                                    cancel_flag.store(true, Ordering::Release);
                                    let _ = reply_tx.send(Err("IPC channel closed".into()));
                                    io_err = Some(err);
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            worker.join().unwrap_or_else(|_| {
                Err(WasmError::Trap("wasm worker thread panicked".into()))
            })
        });

        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
        if let Some(err) = io_err {
            return Err(err);
        }

        match exec_res {
            Ok(outcome) => {
                let max_result_bytes = crate::wasm_host::MAX_RESULT_JSON_BYTES;
                if outcome.response_json.len() > max_result_bytes {
                    return Ok(Frame {
                        reply: "invoke".into(),
                        ok: true,
                        request_id: invoke.request_id,
                        quiescent: true,
                        outcome: Some(Outcome {
                            terminal: "failed".into(),
                            origin: "author".into(),
                            code: "wasm_output_limit_exceeded".into(),
                            message: format!(
                                "wasm response JSON exceeds {max_result_bytes} byte limit ({} bytes)",
                                outcome.response_json.len()
                            ),
                            traceback: String::new(),
                        }),
                        metrics: Some(Metrics {
                            handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                            ..Default::default()
                        }),
                        ..Frame::default()
                    });
                }
                let doc: Value = match serde_json::from_str::<Value>(&outcome.response_json) {
                    Ok(Value::Object(map)) => Value::Object(map),
                    Ok(other) => json!({ "result": other }),
                    Err(_) => json!({ "text": outcome.response_json }),
                };
                let doc_bytes = serde_json::to_vec(&doc)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
                if doc_bytes.len() > max_result_bytes {
                    return Ok(Frame {
                        reply: "invoke".into(),
                        ok: true,
                        request_id: invoke.request_id,
                        quiescent: true,
                        outcome: Some(Outcome {
                            terminal: "failed".into(),
                            origin: "author".into(),
                            code: "wasm_output_limit_exceeded".into(),
                            message: format!(
                                "serialized wasm result document exceeds {max_result_bytes} byte limit ({} bytes)",
                                doc_bytes.len()
                            ),
                            traceback: String::new(),
                        }),
                        metrics: Some(Metrics {
                            handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                            ..Default::default()
                        }),
                        ..Frame::default()
                    });
                }
                let doc_path = invoke.spool.join(RESULT_DOCUMENT);
                if let Err(err) = write_spool_file_checked(&doc_path, &doc_bytes) {
                    return Ok(Frame {
                        reply: "invoke".into(),
                        ok: true,
                        request_id: invoke.request_id,
                        quiescent: true,
                        outcome: Some(Outcome {
                            terminal: "failed".into(),
                            origin: "runtime".into(),
                            code: "output_write_failed".into(),
                            message: err.to_string(),
                            traceback: String::new(),
                        }),
                        metrics: Some(Metrics {
                            handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                            ..Default::default()
                        }),
                        ..Frame::default()
                    });
                }
                let result_ref = ResultRef {
                    digest: format!("sha256:{}", hex_digest(&doc_bytes)),
                    length: doc_bytes.len() as u64,
                };
                Ok(Frame {
                    reply: "invoke".into(),
                    ok: true,
                    request_id: invoke.request_id,
                    quiescent: true,
                    outcome: Some(Outcome {
                        terminal: "completed".into(),
                        origin: String::new(),
                        code: String::new(),
                        message: String::new(),
                        traceback: String::new(),
                    }),
                    result_ref: Some(result_ref),
                    outputs: outcome.outputs,
                    metrics: Some(Metrics {
                        handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                        ..Default::default()
                    }),
                    ..Frame::default()
                })
            }
            Err(WasmError::Cancelled) => Ok(cancelled_invoke_frame(&invoke.request_id, t0)),
            Err(err) => {
                let origin = match err {
                    WasmError::GuestError(_)
                    | WasmError::FuelExhausted
                    | WasmError::MemoryLimitExceeded(_)
                    | WasmError::OutputLimitExceeded(_)
                    | WasmError::Trap(_) => "author",
                    _ => "runtime",
                };
                Ok(Frame {
                    reply: "invoke".into(),
                    ok: true,
                    request_id: invoke.request_id,
                    quiescent: true,
                    outcome: Some(Outcome {
                        terminal: "failed".into(),
                        origin: origin.into(),
                        code: err.code().into(),
                        message: err.to_string(),
                        traceback: String::new(),
                    }),
                    metrics: Some(Metrics {
                        handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                        ..Default::default()
                    }),
                    ..Frame::default()
                })
            }
        }
    }

    fn call_builtin_via_ipc<W: Write>(
        &mut self,
        target: &str,
        request_json: &str,
        cancel_flag: &AtomicBool,
        deadline: Option<Instant>,
        writer: &mut W,
    ) -> std::result::Result<String, BuiltinIpcError> {
        if cancel_flag.load(Ordering::Acquire)
            || deadline.is_some_and(|dl| Instant::now() >= dl)
        {
            return Err(BuiltinIpcError::Guest("cancelled".into()));
        }
        let (module, export) = resolve_builtin_target(target).map_err(BuiltinIpcError::Guest)?;
        let Some(answer_rx) = self.answer_rx.as_ref() else {
            return Err(BuiltinIpcError::Guest(format!(
                "builtin_unavailable: call-builtin({target:?}) requires an attached Engine IPC channel"
            )));
        };
        let parsed: Value = serde_json::from_str(request_json)
            .map_err(|e| BuiltinIpcError::Guest(format!("call-builtin request must be valid JSON: {e}")))?;
        let serving_payload = match &parsed {
            Value::Object(map) if map.get("payload").is_some_and(Value::is_object) => parsed,
            Value::Object(_) => json!({ "payload": parsed, "models": {} }),
            _ => return Err(BuiltinIpcError::Guest("call-builtin request must be a JSON object".into())),
        };
        let payload_str = serde_json::to_string(&serving_payload)
            .map_err(|e| BuiltinIpcError::Guest(format!("call-builtin payload encode failed: {e}")))?;

        let call_index = self.child_call_index.fetch_add(1, Ordering::Relaxed);
        let seq = self.request_seq.fetch_add(1, Ordering::Relaxed);
        let frame = json!({
            "event": "request",
            "seq": seq,
            "kind": "child_call",
            "call_index": call_index,
            "module": module,
            "export": export,
            "payload": payload_str,
            "progress_label": target,
        });
        write_frame(&mut *writer, &frame).map_err(BuiltinIpcError::Io)?;

        let mut answer = match recv_answer_for_seq(answer_rx, seq, cancel_flag, deadline) {
            Ok(ans) => ans,
            Err(RecvAnswerError::Cancelled) => {
                send_child_cancel(&self.request_seq, call_index, writer)
                    .map_err(BuiltinIpcError::Io)?;
                return Err(BuiltinIpcError::Guest("cancelled".into()));
            }
            Err(RecvAnswerError::Disconnected) => {
                return Err(BuiltinIpcError::Io(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "IPC channel closed while waiting for call-builtin answer",
                )));
            }
        };
        loop {
            if !answer.ok {
                return Err(BuiltinIpcError::Guest(format!(
                    "{}: {}",
                    if answer.code.is_empty() {
                        "child_call_failed"
                    } else {
                        &answer.code
                    },
                    answer.detail
                )));
            }
            match answer.state.as_str() {
                "completed" | "succeeded" => {
                    return Ok(if answer.result.is_empty() {
                        "{}".to_owned()
                    } else {
                        answer.result
                    });
                }
                "failed" | "canceled" | "cancelled" | "refused" => {
                    return Err(BuiltinIpcError::Guest(format!(
                        "builtin {target} {}: {}",
                        answer.state,
                        if answer.detail.is_empty() {
                            &answer.code
                        } else {
                            &answer.detail
                        }
                    )));
                }
                _ => {
                    if cancel_flag.load(Ordering::Acquire)
                        || deadline.is_some_and(|dl| Instant::now() >= dl)
                    {
                        send_child_cancel(&self.request_seq, call_index, writer)
                            .map_err(BuiltinIpcError::Io)?;
                        return Err(BuiltinIpcError::Guest("cancelled".into()));
                    }
                    let sleep_dur = match deadline {
                        Some(dl) => dl
                            .saturating_duration_since(Instant::now())
                            .min(Duration::from_millis(20)),
                        None => Duration::from_millis(20),
                    };
                    if !sleep_dur.is_zero() {
                        std::thread::sleep(sleep_dur);
                    }
                    if cancel_flag.load(Ordering::Acquire)
                        || deadline.is_some_and(|dl| Instant::now() >= dl)
                    {
                        send_child_cancel(&self.request_seq, call_index, writer)
                            .map_err(BuiltinIpcError::Io)?;
                        return Err(BuiltinIpcError::Guest("cancelled".into()));
                    }
                    let pseq = self.request_seq.fetch_add(1, Ordering::Relaxed);
                    write_frame(
                        &mut *writer,
                        &json!({
                            "event": "request",
                            "seq": pseq,
                            "kind": "child_poll",
                            "call_index": call_index,
                        }),
                    )
                    .map_err(BuiltinIpcError::Io)?;
                    answer = match recv_answer_for_seq(answer_rx, pseq, cancel_flag, deadline) {
                        Ok(ans) => ans,
                        Err(RecvAnswerError::Cancelled) => {
                            send_child_cancel(&self.request_seq, call_index, writer)
                                .map_err(BuiltinIpcError::Io)?;
                            return Err(BuiltinIpcError::Guest("cancelled".into()));
                        }
                        Err(RecvAnswerError::Disconnected) => {
                            return Err(BuiltinIpcError::Io(io::Error::new(
                                io::ErrorKind::BrokenPipe,
                                "IPC channel closed while waiting for call-builtin poll answer",
                            )));
                        }
                    };
                }
            }
        }
    }

    fn on_cancel(&mut self, request_id: &str) {
        mark_cancelled(&self.cancelled_ids, request_id);
        self.node_state.pre_encode_cache().cancel_request(request_id);
        self.on_cancel_cleanup(request_id);
    }

    /// Remove any queued preparation/preview state for `request_id` WITHOUT mutating
    /// `self.cancelled_ids` (used by `serve_stream_split` after the reader thread has already
    /// set the live cancel flag, so a Cancel arriving mid-invoke never re-inserts a stale flag
    /// after `on_invoke` has cleared it).
    fn on_cancel_cleanup(&mut self, request_id: &str) {
        self.prepared.remove(request_id);
        self.prepared_quantize.remove(request_id);
        self.wasm_prepared.remove(request_id);
        self.preview_deadlines.remove(request_id);
    }

    fn on_preview(&mut self, request_id: &str, for_ms: u64) {
        self.preview_deadlines.insert(
            request_id.to_owned(),
            Instant::now() + Duration::from_millis(for_ms),
        );
    }

    fn has_active_gpu_construction(&self) -> bool {
        self.constructions.values().any(|c| {
            c.warm_level == Some(Level::Gpu)
                || c.warm_runner.residency() == Some(WarmResidency::Gpu)
        })
    }

    fn effective_host_ram_budget_bytes(&self) -> u64 {
        if let Some(explicit) = self.config.host_ram_budget_bytes {
            return explicit;
        }
        let host = varena::ledger::host::budget();
        if host.total <= 0 || host.room() <= 0 {
            return 0;
        }
        // Keep retained host-RAM warm runners within half of usable host memory and never
        // exceed currently available host headroom (preserving >= 4 GiB OS reserve).
        let half_total = (host.total / 2).max(0) as u64;
        let retained_now = self.retained_host_ram_bytes();
        let room_plus_retained = (host.room() as u64).saturating_add(retained_now);
        half_total.min(room_plus_retained)
    }

    fn retained_host_ram_bytes(&self) -> u64 {
        self.constructions
            .values()
            .filter(|c| c.warm_runner.residency() == Some(WarmResidency::HostRam))
            .map(LoadedConstruction::estimated_host_ram_bytes)
            .fold(0u64, u64::saturating_add)
    }

    /// Enforce the safe host-RAM budget across all `WarmResidency::HostRam` constructions by
    /// dropping speculative retained prewarm slabs first, then evicting least-recently-used
    /// host-RAM runners until total retained bytes fit within budget.
    fn enforce_host_ram_budget(&mut self) -> usize {
        self.enforce_host_ram_budget_excluding(None)
    }

    /// Same as [`Self::enforce_host_ram_budget`], while protecting `exclude` (e.g. the incoming
    /// construction about to be invoked) from both prewarm-slab dropping and host-RAM eviction.
    fn enforce_host_ram_budget_excluding(&mut self, exclude: Option<&str>) -> usize {
        let budget = self.effective_host_ram_budget_bytes();
        let mut host_entries: Vec<(u64, String, u64)> = self
            .constructions
            .iter()
            .filter(|(_, c)| c.warm_runner.residency() == Some(WarmResidency::HostRam))
            .map(|(name, c)| {
                (
                    c.warm_runner.last_used_seq().unwrap_or(0),
                    name.clone(),
                    c.estimated_host_ram_bytes(),
                )
            })
            .collect();
        host_entries.sort_by_key(|(seq, _, _)| *seq);

        let mut retained: u64 = host_entries
            .iter()
            .map(|(_, _, bytes)| *bytes)
            .fold(0u64, u64::saturating_add);
        let mut exclude_owners: Vec<&str> = Vec::new();
        if let Some(ex) = exclude {
            exclude_owners.push(ex);
            if let Some(loaded) = self.constructions.get(ex) {
                exclude_owners.push(loaded.primary_checkpoint.id().sha256.as_str());
                for opt_ck in [
                    &loaded.vae_checkpoint,
                    &loaded.audio_vae_checkpoint,
                    &loaded.pdd8_checkpoint,
                    &loaded.regenerate_lora_checkpoint,
                    &loaded.connectors_checkpoint,
                    &loaded.text_connector_checkpoint,
                    &loaded.flash_vsr_checkpoint,
                    &loaded.latent_upsampler_checkpoint,
                    &loaded.vocoder_checkpoint,
                ]
                .into_iter()
                .flatten()
                {
                    exclude_owners.push(opt_ck.id().sha256.as_str());
                }
                for slot in loaded.slots.values() {
                    exclude_owners.push(slot.checkpoint.id().sha256.as_str());
                }
            }
        }
        if retained > budget || budget == 0 {
            let dropped_prewarms = self.prewarm.clear_retained_except(exclude);
            if dropped_prewarms > 0 {
                tracing::info!(
                    dropped_prewarms,
                    retained_mib = retained / (1024 * 1024),
                    budget_mib = budget / (1024 * 1024),
                    "dropped speculative background prewarm slabs to relieve host-RAM pressure"
                );
            }
            let target_pinned_trim = if budget == 0 {
                usize::MAX
            } else {
                usize::try_from(retained.saturating_sub(budget)).unwrap_or(usize::MAX)
            };
            let freed_pinned = strassen::internal::weights::evict_pinned_host_slabs_to_fit_excluding_any(
                target_pinned_trim,
                &exclude_owners,
            );
            if freed_pinned > 0 {
                // Account for released pinned host-RAM slabs when budget > 0 so freeing pinned
                // weight copies actually preserves warm runners (keeping DirectChunkSource +
                // captured StepGraphs intact) whenever the trim brings `retained <= budget`.
                if budget > 0 {
                    retained = retained.saturating_sub(freed_pinned as u64);
                }
                tracing::info!(
                    freed_pinned_mib = freed_pinned / (1024 * 1024),
                    retained_mib = retained / (1024 * 1024),
                    budget_mib = budget / (1024 * 1024),
                    "evicted LRU demoted pinned host-RAM slabs before evicting warm runners"
                );
            }
        } else {
            let freed_pinned =
                strassen::internal::weights::trim_pinned_host_slabs_to_safety_floor_excluding_any(
                    &exclude_owners,
                );
            if freed_pinned > 0 {
                tracing::info!(
                    freed_pinned_mib = freed_pinned / (1024 * 1024),
                    "trimmed LRU demoted pinned host-RAM slabs to preserve 6 GiB host safety floor"
                );
            }
        }
        let reclaim_device_idle = !self.has_active_gpu_construction();
        let session_devs = parse_all_cuda_devices(&self.devices);
        let mut evicted = 0usize;
        for (_, name, bytes) in host_entries {
            if retained <= budget {
                break;
            }
            if exclude.is_some_and(|keep| keep == name.as_str()) {
                continue;
            }
            if let Some(loaded) = self.constructions.get_mut(&name) {
                tracing::info!(
                    construction = %name,
                    evicted_mib = bytes / (1024 * 1024),
                    retained_mib = retained / (1024 * 1024),
                    budget_mib = budget / (1024 * 1024),
                    "evicting LRU host-RAM warm runner to stay within safe host-RAM budget"
                );
                let cached_key_dev = loaded.warm_runner.cached_key().map(|k| k.device);
                let target_devs =
                    construction_target_devices(&[], cached_key_dev, &session_devs);
                loaded.clear_warm_runner(reclaim_device_idle);
                loaded.warm_level = None;
                let peak = loaded.effective_verified_peak_vram();
                for dev in target_devs {
                    if let Some(ctx) = self.vram_authority.device(dev) {
                        ctx.set_model_residency(
                            &name,
                            ModelResidencyTier::Cold,
                            0,
                            peak,
                            0,
                            0,
                        );
                    }
                }
                retained = retained.saturating_sub(bytes);
                evicted += 1;
            }
        }
        evicted
    }

    fn evict_idle_llm_client_if_quiescent(&mut self) {
        if self.has_active_gpu_construction() || self.llm_client_cache.is_in_flight() {
            return;
        }
        // Only tear down the GPU's `cozy-llama` sidecar when NO sibling lane in `node_state`
        // holds an active execution or GPU-resident construction on this GPU (so an empty Gang
        // lane never kills GPU 0's sidecar out from under Lane 0).
        let primary_dev = parse_all_cuda_devices(&self.devices)
            .into_iter()
            .next()
            .unwrap_or(0);
        if !self
            .node_state
            .is_gpu_quiescent_across_lanes(primary_dev, Some(self.lane_id))
        {
            return;
        }
        if let Some(client) = self.llm_client_cache.take() {
            drop(client);
            self.node_state
                .te_placement_router()
                .clear_warm_tes(primary_dev);
        }
    }

    /// Query live `(free_vram, effective_total_vram)` on `device` to decide whether a single-GPU
    /// invoke can safely preserve a warm opportunistically offloaded peer TE.
    fn query_live_vram_for_te_preserve(&self, device: i32) -> (Option<u64>, u64) {
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        {
            let (live_free, raw_total) = if let Ok(rt) =
                strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device(device, 0)
                && let Ok((free, total)) = rt.driver_arc().mem_info()
            {
                (Some(free as u64), total as u64)
            } else {
                (
                    varena::device_free_bytes(device),
                    self.llm_client_cache
                        .vram_budget_bytes
                        .load(Ordering::Acquire),
                )
            };
            let total = effective_gpu_capacity_bytes(
                raw_total,
                self.vram_cap_bytes,
                self.vram_budget_bytes,
            );
            (live_free, total)
        }
        #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
        {
            let _ = device;
            (None, self.vram_budget_bytes)
        }
    }

    /// Free-VRAM-driven admission & LRU eviction uniformly applied across EVERY GPU size (24 GB,
    /// 32 GB, 80 GB, 141 GB, 192 GB — zero GPU-size magic thresholds) via [`GpuMemoryAuthority`].
    ///
    /// Queries live `cuMemGetInfo_v2` `(free, total)` VRAM on `devs[0]` (falling back to NVML),
    /// computes `required_vram_headroom_bytes`, synchronizes [`Self::vram_authority`], and runs
    /// the deterministic 4-tier reclaim ladder:
    /// 1. Idle registered ephemeral pools (`CudnnAndGraphPool`, `VmmScratchPool`,
    ///    `SharedFlux2VaePool`) on the target GPU,
    /// 2. Idle `cozy-llama` sidecar VRAM (`Map(Level::Ram)` via RPC, respecting active checkouts),
    /// 3. LRU idle sibling weights (`DemoteModelToHostRam` via targeted `reclaim_own_vmm_weights`
    ///    within the Phase 1 global pinned host-RAM budget, or `EvictModelToNvme`),
    /// 4. Typed `InsufficientVram` reporting + sticky-sibling hard-eviction fallback when live
    ///    VRAM remains below headroom.
    ///
    /// Returns `(full_required_headroom, effective_total_vram, incoming_engines)` so `on_invoke`
    /// can arm continuous post-TE headroom reclamation on [`SharedLlmClientCache`] without
    /// discounting for pre-TE residency (since TE allocation can evict `varena` pages during
    /// prompt encoding).
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    fn relieve_vram_pressure_for_invoke(
        &mut self,
        incoming_name: &str,
        devs: &[i32],
        geom: Option<&DenoiseGeometry>,
    ) -> (u64, u64, Vec<Arc<strassen::engine::Engine>>) {
        let Some(&dev) = devs.first() else {
            return (0, 0, Vec::new());
        };
        // Keep one primary-context runtime handle open for the duration of this check so every
        // re-check calls synchronous `cuMemGetInfo_v2` directly (reflecting freed pages immediately).
        let cu_rt = strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device(dev, 0).ok();
        let llm_cache_for_mem = self.llm_client_cache.clone();
        let query_mem = || -> Option<(u64, u64)> {
            if let Some(ref rt) = cu_rt
                && let Ok((free, total)) = rt.driver_arc().mem_info()
            {
                return Some((free as u64, total as u64));
            }
            let free = varena::device_free_bytes(dev)?;
            let total = llm_cache_for_mem
                .vram_budget_bytes
                .load(Ordering::Acquire);
            Some((free, total))
        };
        let Some((live_free, raw_total_vram)) = query_mem() else {
            return (0, 0, Vec::new());
        };
        let total_vram = effective_gpu_capacity_bytes(
            raw_total_vram,
            self.vram_cap_bytes,
            self.vram_budget_bytes,
        );
        self.sync_vram_authority_for_devices(devs, total_vram);
        let Some(incoming) = self.constructions.get(incoming_name) else {
            return (0, total_vram, Vec::new());
        };
        let incoming_family = incoming.family();
        let verified_peak = incoming.effective_verified_peak_vram_for_geometry(geom);
        let weight_bytes = incoming.estimated_gpu_weight_bytes();
        let incoming_already_on_gpu =
            incoming.warm_runner.residency() == Some(WarmResidency::Gpu);
        let incoming_engines = incoming
            .warm_runner
            .with_runner(WarmRunner::engines)
            .unwrap_or_default();
        let incoming_uses_vmm = incoming_engines
            .iter()
            .any(|e| e.device_ordinal() == dev && e.use_vmm_streaming());
        let incoming_resident_weight_bytes = if incoming_already_on_gpu && incoming_uses_vmm {
            incoming_engines
                .iter()
                .filter(|e| e.device_ordinal() == dev)
                .fold(0u64, |acc, e| acc.saturating_add(e.vmm_weight_vram_bytes()))
        } else if incoming_already_on_gpu {
            weight_bytes
        } else {
            0
        };
        let incoming_weights_still_resident =
            incoming_already_on_gpu && (!incoming_uses_vmm || incoming_resident_weight_bytes > 0);
        let initial_required_headroom = required_vram_headroom_for_resident_bytes(
            verified_peak,
            weight_bytes,
            incoming_resident_weight_bytes,
            incoming_already_on_gpu,
            total_vram,
        );
        let full_required_headroom =
            required_vram_headroom_bytes(verified_peak, weight_bytes, false, total_vram);
        let post_te_required_headroom =
            post_te_required_headroom_bytes(verified_peak, weight_bytes, total_vram);
        let preserve_matching_te = incoming.text_encoder_binding.as_ref().is_some_and(
            |(snap, _store, comp)| {
                let dev_llm = self.node_state.llm_client_for_gpu(dev);
                let te_matches = dev_llm.has_loaded_text_encoder(
                    snap,
                    comp,
                    incoming.text_encoder_weights_fingerprint.as_deref(),
                );
                if !te_matches {
                    return false;
                }
                let te_pid = dev_llm.active_or_shared_pid();
                let te_nvml = (te_pid != 0)
                    .then(|| varena::nvml_process_used_bytes(dev, te_pid))
                    .flatten();
                let te_vram = crate::llm_client::effective_llm_reclaim_bytes_with_rpc(
                    dev_llm.last_memory_snapshot().as_ref(),
                    te_nvml,
                    dev_llm.live_vram_bytes(),
                );
                should_preserve_matching_te(
                    te_matches,
                    incoming_weights_still_resident,
                    post_te_required_headroom,
                    te_vram,
                    total_vram,
                )
            },
        );
        if live_free >= initial_required_headroom {
            return (
                effective_post_te_headroom_bytes(0, post_te_required_headroom, false),
                total_vram,
                incoming_engines,
            );
        }

        let protected = BTreeSet::from([incoming_name.to_owned()]);
        let query_free = || query_mem().map(|(free, _)| free);
        let mut demoted_any = false;
        let mut invalidated_incoming = false;
        let mut active_required = initial_required_headroom;
        let mut applied = 0usize;

        // If this fresh `cozy-runtime` session has not yet talked to an already-running shared
        // `cozy-llama` daemon on disk, probe its socket now (only under VRAM pressure) so
        // `GpuMemoryAuthority` Tier 2 can reclaim idle shared LLM VRAM BEFORE Tier 3 demotes warm
        // DiT siblings.
        {
            let dev_llm = self.node_state.llm_client_for_gpu(dev);
            if dev_llm.child_pid.load(Ordering::Acquire) == 0
                && dev_llm.shared_daemon_target().is_none()
                && !dev_llm.is_in_flight()
                && let Some((_, probed_pid)) = dev_llm.probe_shared_daemon_on_disk(dev)
            {
                let gpu_ctx = self.vram_authority.get_or_create_device(dev, total_vram);
                if let Some(snap) = dev_llm.last_memory_snapshot() {
                    gpu_ctx.update_llm_from_rpc_snapshot(&snap, dev_llm.is_in_flight());
                } else if let Some(nvml_bytes) = varena::nvml_process_used_bytes(dev, probed_pid)
                    && nvml_bytes > 0
                {
                    gpu_ctx.update_llm_residency(LlmSidecarResidency {
                        vram_bytes: nvml_bytes,
                        host_ram_bytes: dev_llm.live_host_ram_bytes(),
                        active_allocations: 0,
                        loaded_constructions: 1,
                        in_flight: false,
                        source: crate::vram_authority::LlmMemorySource::NvmlFallback,
                    });
                }
            }
        }

        match self.vram_authority.plan_admission_with_policy(
            dev,
            initial_required_headroom,
            Some(live_free),
            &protected,
            AdmissionPolicy {
                demote_siblings_before_llm: !incoming_weights_still_resident,
                preserve_llm_sidecar: preserve_matching_te,
            },
        ) {
            Ok(plan) => {
                tracing::info!(
                    construction = %incoming_name,
                    family = ?incoming_family,
                    device = dev,
                    free_mib = live_free >> 20,
                    total_vram_mib = total_vram >> 20,
                    required_mib = initial_required_headroom >> 20,
                    full_required_mib = full_required_headroom >> 20,
                    verified_peak_mib = verified_peak >> 20,
                    weight_mib = weight_bytes >> 20,
                    incoming_already_on_gpu,
                    planned_actions = plan.actions.len(),
                    "VRAM pressure detected before invoke; executing GpuMemoryAuthority admission plan"
                );
                let gpu_ctx = self.vram_authority.get_or_create_device(dev, total_vram);
                for action in &plan.actions {
                    if let Some(free) = query_free()
                        && free >= active_required
                    {
                        break;
                    }
                    match action {
                        AdmissionAction::TrimCudnnAndGraphMemPool { .. } => {
                            for &d in devs {
                                strassen::internal::cuda_ffi::release_loaded_cudnn_scratch(d);
                                if let Ok(rt) =
                                    strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device(d, 0)
                                {
                                    let _ = rt.driver_arc().device_graph_mem_trim(d);
                                }
                            }
                        }
                        AdmissionAction::TrimEphemeralPool {
                            pool_name,
                            kind,
                            ..
                        } => {
                            let freed = gpu_ctx.trim_ephemeral_pool(pool_name);
                            if freed > 0 {
                                tracing::info!(
                                    incoming = %incoming_name,
                                    device = dev,
                                    pool = %pool_name,
                                    kind = %kind,
                                    freed_mib = freed >> 20,
                                    free_after_mib = query_free().unwrap_or(0) >> 20,
                                    "GpuMemoryAuthority Tier 1: trimmed registered ephemeral pool"
                                );
                            }
                        }
                        AdmissionAction::ReclaimIdleLlmSidecar { .. } => {
                            if preserve_matching_te {
                                tracing::debug!(
                                    incoming = %incoming_name,
                                    device = dev,
                                    "GpuMemoryAuthority Tier 2: keeping matching cozy-llama TE resident for immediate prompt encode"
                                );
                                continue;
                            }
                            let dev_llm = self.node_state.llm_client_for_gpu(dev);
                            let freed = dev_llm.reclaim_idle_if_above(
                                dev,
                                SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES,
                                false,
                            );
                            let llm_cleared = if let Some(snap) = dev_llm.last_memory_snapshot() {
                                gpu_ctx.update_llm_from_rpc_snapshot(&snap, dev_llm.is_in_flight());
                                snap.loaded_constructions == 0
                            } else {
                                dev_llm.live_vram_bytes() == 0
                            };
                            if freed > 0 || llm_cleared {
                                self.node_state.te_placement_router().clear_warm_tes(dev);
                            }
                            if freed > 0 {
                                tracing::info!(
                                    incoming = %incoming_name,
                                    device = dev,
                                    freed_mib = freed >> 20,
                                    free_after_mib = query_free().unwrap_or(0) >> 20,
                                    "GpuMemoryAuthority Tier 2: reclaimed idle cozy-llama VRAM"
                                );
                            }
                        }
                        AdmissionAction::DemoteModelToHostRam { model, .. } => {
                            if let Some(other) = self.constructions.get_mut(model) {
                                let outcome = other.demote_warm_runner_to_ram(false);
                                match outcome {
                                    WarmDemoteOutcome::DemotedToHostRam(_) => {
                                        other.warm_level = Some(Level::Ram);
                                        demoted_any = true;
                                        gpu_ctx.set_model_residency(
                                            model,
                                            ModelResidencyTier::HostRam,
                                            0,
                                            other.effective_verified_peak_vram(),
                                            other.estimated_host_ram_bytes(),
                                            other.warm_runner.last_used_seq().unwrap_or(0),
                                        );
                                    }
                                    WarmDemoteOutcome::EvictedToCold(_)
                                    | WarmDemoteOutcome::Empty => {
                                        other.warm_level = None;
                                        gpu_ctx.set_model_residency(
                                            model,
                                            ModelResidencyTier::Cold,
                                            0,
                                            other.effective_verified_peak_vram(),
                                            0,
                                            0,
                                        );
                                    }
                                }
                                for &d in devs {
                                    strassen::internal::cuda_ffi::release_loaded_cudnn_scratch(d);
                                }
                                tracing::info!(
                                    evicted_sibling = %model,
                                    incoming = %incoming_name,
                                    device = dev,
                                    outcome = ?outcome,
                                    free_after_mib = query_free().unwrap_or(0) >> 20,
                                    required_mib = active_required >> 20,
                                    "GpuMemoryAuthority Tier 3: demoted/evicted idle LRU sibling off GPU"
                                );
                            } else if let Some(freed) = self
                                .node_state
                                .demote_sibling_model_on_gpu(dev, model, self.lane_id)
                            {
                                demoted_any = true;
                                for &d in devs {
                                    strassen::internal::cuda_ffi::release_loaded_cudnn_scratch(d);
                                }
                                tracing::info!(
                                    evicted_sibling = %model,
                                    incoming = %incoming_name,
                                    device = dev,
                                    freed_mib = freed >> 20,
                                    free_after_mib = query_free().unwrap_or(0) >> 20,
                                    required_mib = active_required >> 20,
                                    "GpuMemoryAuthority Tier 3: demoted cross-lane idle sibling GPU -> HostRam"
                                );
                            }
                        }
                        AdmissionAction::EvictModelToNvme { model, .. } => {
                            if let Some(other) = self.constructions.get_mut(model) {
                                other.clear_warm_runner(false);
                                other.warm_level = None;
                                gpu_ctx.set_model_residency(
                                    model,
                                    ModelResidencyTier::Cold,
                                    0,
                                    other.effective_verified_peak_vram(),
                                    0,
                                    0,
                                );
                                for &d in devs {
                                    let _ = strassen::internal::alloc::reclaim_idle(d, true);
                                }
                                invalidated_incoming = true;
                                active_required = active_required.max(full_required_headroom);
                                tracing::info!(
                                    evicted_sibling = %model,
                                    incoming = %incoming_name,
                                    device = dev,
                                    free_after_mib = query_free().unwrap_or(0) >> 20,
                                    required_mib = active_required >> 20,
                                    "GpuMemoryAuthority Tier 3: evicted idle LRU sibling to NVMe (host-RAM budget saturated)"
                                );
                            } else if let Some(freed) = self
                                .node_state
                                .demote_sibling_model_on_gpu(dev, model, self.lane_id)
                            {
                                demoted_any = true;
                                for &d in devs {
                                    strassen::internal::cuda_ffi::release_loaded_cudnn_scratch(d);
                                }
                                tracing::info!(
                                    evicted_sibling = %model,
                                    incoming = %incoming_name,
                                    device = dev,
                                    freed_mib = freed >> 20,
                                    free_after_mib = query_free().unwrap_or(0) >> 20,
                                    required_mib = active_required >> 20,
                                    "GpuMemoryAuthority Tier 3: demoted cross-lane idle sibling under NVMe pressure"
                                );
                            }
                        }
                    }
                    applied += 1;
                }
            }
            Err(insufficient) => {
                tracing::warn!(
                    construction = %incoming_name,
                    family = ?incoming_family,
                    device = dev,
                    report = %insufficient,
                    "GpuMemoryAuthority Tier 4: projected VRAM insufficient; trimming Tier-1 ephemera before fallback escalation"
                );
                // Always run Tier-1 cuDNN/graph/idle-ephemeral trim even when Tier 4 flags a
                // capacity shortfall so idle scratch/VAE pools yield before fallback sibling eviction.
                for &d in devs {
                    strassen::internal::cuda_ffi::release_loaded_cudnn_scratch(d);
                    if let Ok(rt) = strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device(d, 0) {
                        let _ = rt.driver_arc().device_graph_mem_trim(d);
                    }
                }
                let gpu_ctx = self.vram_authority.get_or_create_device(dev, total_vram);
                let trimmed = gpu_ctx.trim_all_idle_ephemeral_pools();
                if trimmed > 0 {
                    applied += 1;
                }
            }
        }

        // Fallback escalation: if live free VRAM is still below headroom (e.g. sticky non-varena
        // allocations or Tier-4 capacity pressure), run the ordered escalation plan so any
        // remaining idle sibling / shared VAE / LLM VRAM is reclaimed before allocation starts.
        if let Some(free_now) = query_free()
            && free_now < active_required
        {
            let siblings: Vec<SiblingVramCandidate> = self
                .constructions
                .iter()
                .filter(|(name, c)| {
                    name.as_str() != incoming_name
                        && (c.warm_level.is_some() || c.warm_runner.is_occupied())
                })
                .map(|(name, c)| SiblingVramCandidate {
                    name: name.clone(),
                    last_used_seq: c.warm_runner.last_used_seq().unwrap_or(0),
                    residency: c.warm_runner.residency(),
                    warm_level: c.warm_level,
                })
                .collect();
            let dev_llm_for_fallback = self.node_state.llm_client_for_gpu(dev);
            // Demote any idle Ulysses follower DiT cached on `dev` under VRAM pressure before
            // evicting primary sibling constructions or warm TEs.
            self.node_state
                .ulysses_runtime()
                .demote_follower_device(dev);
            // Allow fallback escalation to reclaim an idle LLM after `DemoteSiblingToRam` and
            // before `HardEvictSibling` even if primary admission set `preserve_matching_te`.
            let has_idle_llm = !dev_llm_for_fallback.is_in_flight();
            let has_shared_flux2_vae = self.shared_flux2_vae.count_on_device(dev) > 0;
            let fallback_plan = plan_vram_pressure_evictions(
                free_now,
                active_required,
                &siblings,
                has_idle_llm,
                has_shared_flux2_vae,
                incoming_weights_still_resident && !invalidated_incoming,
            );
            if !fallback_plan.is_empty() {
                applied += execute_vram_pressure_plan(
                    active_required,
                    full_required_headroom,
                    &fallback_plan,
                    &query_free,
                    |action| match action {
                        VramEvictionAction::DemoteSiblingToRam(name) => {
                            if let Some(other) = self.constructions.get_mut(name) {
                                match other.demote_warm_runner_to_ram(false) {
                                    WarmDemoteOutcome::DemotedToHostRam(_) => {
                                        other.warm_level = Some(Level::Ram);
                                        demoted_any = true;
                                    }
                                    WarmDemoteOutcome::EvictedToCold(_)
                                    | WarmDemoteOutcome::Empty => {
                                        other.warm_level = None;
                                    }
                                }
                                for &d in devs {
                                    strassen::internal::cuda_ffi::release_loaded_cudnn_scratch(d);
                                }
                                false
                            } else {
                                false
                            }
                        }
                        VramEvictionAction::ReclaimIdleLlm => {
                            let _ = dev_llm_for_fallback.reclaim_idle_if_above(
                                dev,
                                SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES,
                                false,
                            );
                            if dev_llm_for_fallback.live_vram_bytes() == 0 {
                                self.node_state
                                    .te_placement_router()
                                    .clear_warm_tes(dev);
                            }
                            false
                        }
                        VramEvictionAction::ClearSharedFlux2Vae => {
                            let evicted = self.shared_flux2_vae.clear_device(dev);
                            let ran_device_reclaim =
                                !incoming_already_on_gpu || invalidated_incoming;
                            if ran_device_reclaim && evicted > 0 {
                                reclaim_gpu_idle(dev);
                            }
                            ran_device_reclaim && evicted > 0
                        }
                        VramEvictionAction::HardEvictSibling(name) => {
                            if let Some(other) = self.constructions.get_mut(name) {
                                other.clear_warm_runner(false);
                                other.warm_level = None;
                                for &d in devs {
                                    let _ = strassen::internal::alloc::reclaim_idle(d, true);
                                }
                                invalidated_incoming = true;
                                true
                            } else {
                                false
                            }
                        }
                    },
                );
            }
        }

        if demoted_any {
            self.enforce_host_ram_budget_excluding(Some(incoming_name));
        }
        self.sync_vram_authority_for_devices(devs, total_vram);
        let final_required = effective_post_te_headroom_bytes(
            0,
            post_te_required_headroom,
            invalidated_incoming,
        );
        let refreshed_engines = self
            .constructions
            .get(incoming_name)
            .and_then(|c| c.warm_runner.with_runner(WarmRunner::engines))
            .unwrap_or(incoming_engines);
        if applied > 0 {
            tracing::info!(
                construction = %incoming_name,
                device = dev,
                applied_actions = applied,
                invalidated_incoming,
                free_final_mib = query_free().unwrap_or(0) >> 20,
                required_mib = final_required >> 20,
                "completed pre-invoke VRAM pressure relief"
            );
        }
        (final_required, total_vram, refreshed_engines)
    }

    fn on_release(&mut self, constructions: &[String]) {
        let session_devs: Vec<i32> = if self.devices.trim().is_empty() {
            Vec::new()
        } else {
            parse_all_cuda_devices(&self.devices)
        };
        for name in constructions {
            self.prewarm.release(name);
            if let Some(loaded) = self.constructions.remove(name) {
                self.node_state.unregister_model(self.lane_id, name);
                if session_devs.is_empty() {
                    for ctx in self.vram_authority.device_contexts() {
                        if !self.node_state.has_other_lane_model_on_gpu(
                            ctx.gpu_id(),
                            name,
                            self.lane_id,
                        ) {
                            ctx.remove_model(name);
                        }
                    }
                } else {
                    for &dev in &session_devs {
                        if !self
                            .node_state
                            .has_other_lane_model_on_gpu(dev, name, self.lane_id)
                            && let Some(ctx) = self.vram_authority.device(dev)
                        {
                            ctx.remove_model(name);
                        }
                    }
                }
                let sibling_quiescent = if session_devs.is_empty() {
                    self.owns_node_state
                } else {
                    session_devs.iter().all(|&dev| {
                        self.node_state
                            .is_gpu_quiescent_across_lanes(dev, Some(self.lane_id))
                    })
                };
                let reclaim_device_idle = !self.has_active_gpu_construction() && sibling_quiescent;
                loaded.clear_warm_runner(reclaim_device_idle);
                drop(loaded);
            }
            self.weightless_constructions.remove(name);
            self.wasm_constructions.remove(name);
            self.prepared.retain(|_, p| p.construction != *name);
            self.prepared_quantize.retain(|_, p| p.construction != *name);
            self.wasm_prepared.retain(|_, p| p.construction != *name);
        }
        #[cfg(any(feature = "cuda", feature = "metal"))]
        if self.constructions.is_empty() {
            if self.owns_node_state && session_devs.is_empty() {
                for ctx in self.vram_authority.device_contexts() {
                    let dev = ctx.gpu_id();
                    if self
                        .node_state
                        .is_gpu_quiescent_across_lanes(dev, Some(self.lane_id))
                    {
                        self.node_state
                            .ulysses_runtime()
                            .demote_follower_device(dev);
                    }
                }
                for dev in self.shared_flux2_vae.clear() {
                    if self
                        .node_state
                        .is_gpu_quiescent_across_lanes(dev, Some(self.lane_id))
                    {
                        reclaim_gpu_idle(dev);
                    }
                }
            } else {
                for &dev in &session_devs {
                    if self
                        .node_state
                        .is_gpu_quiescent_across_lanes(dev, Some(self.lane_id))
                    {
                        self.node_state
                            .ulysses_runtime()
                            .demote_follower_device(dev);
                        if self.shared_flux2_vae.clear_device(dev) > 0 {
                            reclaim_gpu_idle(dev);
                        }
                    }
                }
            }
        }
        self.evict_idle_llm_client_if_quiescent();
    }

    fn on_map(&mut self, map: executor_api::Map) -> Frame {
        if let Some(frame) = self.poisoned_command_refusal("map", map.request_id.clone()) {
            return frame;
        }
        if self.weightless_constructions.contains_key(&map.construction)
            || (self.wasm_plugin.is_some() && self.wasm_constructions.contains(&map.construction))
        {
            return Frame {
                reply: "map".into(),
                ok: true,
                prepared: Some(map.payload.is_some()),
                quiescent: true,
                ..Frame::default()
            };
        }
        if !self.constructions.contains_key(&map.construction) {
            return refusal(
                "map",
                "unknown_construction",
                &format!("construction {:?} is not loaded", map.construction),
            );
        }
        let session_devs = parse_all_cuda_devices(&self.devices);
        let any_other_gpu = self.constructions.iter().any(|(name, c)| {
            name != &map.construction
                && (c.warm_level == Some(Level::Gpu)
                    || c.warm_runner.residency() == Some(WarmResidency::Gpu))
        }) || session_devs.iter().any(|&dev| {
            !self
                .node_state
                .is_gpu_quiescent_across_lanes(dev, Some(self.lane_id))
        });
        if map.level == Level::Ram {
            self.prewarm.release(&map.construction);
        }
        let loaded = self
            .constructions
            .get_mut(&map.construction)
            .expect("construction presence checked above");
        let evicted_dev = match map.level {
            Level::Ram => {
                // Owner decision (2026-12-10 & 2026-12-12): demote this construction's GPU scratch
                // AND targeted VMM weight pages (`Engine::reclaim_own_vmm_weights`) immediately
                // while keeping pre-packed host-RAM weight regions alive within the safe host-RAM
                // budget — leaving sibling `Level::Gpu` constructions' resident VRAM pages
                // untouched. Non-VMM runners (`BiRefNet`, `UpscaleDat2`, `FaceIdentity`) drop to
                // `Cold` so non-VMM GPU weights never leak across `Map(Level::Ram)`. Run
                // device-wide `reclaim_idle` only when no sibling construction (in this lane or
                // any sibling daemon lane) remains at `Level::Gpu` or active on this GPU.
                let outcome = loaded.demote_warm_runner_to_ram(!any_other_gpu);
                let supports_host_ram = family_supports_host_ram_demotion(loaded.family());
                loaded.warm_level = match outcome {
                    WarmDemoteOutcome::EvictedToCold(_) => None,
                    WarmDemoteOutcome::DemotedToHostRam(_) => Some(Level::Ram),
                    WarmDemoteOutcome::Empty => {
                        if supports_host_ram && loaded.warm_level.is_some() {
                            Some(Level::Ram)
                        } else {
                            None
                        }
                    }
                };
                match outcome {
                    WarmDemoteOutcome::EvictedToCold(dev) => Some(dev),
                    WarmDemoteOutcome::DemotedToHostRam(_) | WarmDemoteOutcome::Empty => None,
                }
            }
            Level::Gpu => {
                loaded.warm_runner.promote_to_gpu();
                loaded.warm_level = Some(Level::Gpu);
                None
            }
        };
        if map.level == Level::Ram {
            self.enforce_host_ram_budget();
        }
        if let Some(c) = self.constructions.get(&map.construction) {
            let session_devs = parse_all_cuda_devices(&self.devices);
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            let engine_devs: Vec<i32> = c
                .warm_runner
                .with_runner(WarmRunner::engines)
                .unwrap_or_default()
                .iter()
                .map(|e| e.device_ordinal())
                .collect();
            #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
            let engine_devs: Vec<i32> = Vec::new();
            let cached_key_dev = c.warm_runner.cached_key().map(|k| k.device).or(evicted_dev);
            let target_devs =
                construction_target_devices(&engine_devs, cached_key_dev, &session_devs);
            // Derive tier from actual post-`enforce_host_ram_budget()` runner state so a
            // construction evicted to Cold under zero/tight host-RAM budget is never resurrected
            // back to `HostRam` in `vram_authority` (`#4474`).
            let tier = match c.warm_runner.residency() {
                Some(WarmResidency::Gpu) => ModelResidencyTier::Gpu,
                Some(WarmResidency::HostRam) => ModelResidencyTier::HostRam,
                None if c.warm_level == Some(Level::Gpu) => ModelResidencyTier::Gpu,
                None if c.warm_level == Some(Level::Ram) => ModelResidencyTier::HostRam,
                None => ModelResidencyTier::Cold,
            };
            for ctx in self.vram_authority.device_contexts() {
                if target_devs.contains(&ctx.gpu_id()) {
                    ctx.set_model_residency(
                        &map.construction,
                        tier,
                        c.estimated_gpu_weight_bytes(),
                        c.effective_verified_peak_vram(),
                        c.estimated_host_ram_bytes(),
                        c.warm_runner.last_used_seq().unwrap_or(0),
                    );
                }
            }
        }
        if map.level == Level::Ram {
            #[cfg(any(feature = "cuda", feature = "metal"))]
            if !self.has_active_gpu_construction() && !self.node_state.is_cuda_poisoned() {
                let candidate_devs: Vec<i32> =
                    if self.owns_node_state && self.devices.trim().is_empty() {
                        let mut devs: Vec<i32> = self
                            .vram_authority
                            .device_contexts()
                            .into_iter()
                            .map(|ctx| ctx.gpu_id())
                            .collect();
                        for dev in self.shared_flux2_vae.visit_all(|_| {}) {
                            if !devs.contains(&dev) {
                                devs.push(dev);
                            }
                        }
                        devs
                    } else {
                        session_devs.clone()
                    };
                for dev in candidate_devs {
                    if self
                        .node_state
                        .is_gpu_quiescent_across_lanes(dev, Some(self.lane_id))
                        && self
                            .vram_authority
                            .device(dev)
                            .is_none_or(|ctx| ctx.snapshot().gpu_model_count == 0)
                    {
                        let _ = self.shared_flux2_vae.clear_device(dev);
                        reclaim_gpu_idle(dev);
                        #[cfg(all(
                            feature = "cuda",
                            any(target_os = "linux", target_os = "windows")
                        ))]
                        {
                            let dev_llm = self.node_state.llm_client_for_gpu(dev);
                            let _ = dev_llm.reclaim_idle_if_above(
                                dev,
                                SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES,
                                false,
                            );
                        }
                    }
                }
            }
            self.evict_idle_llm_client_if_quiescent();
        }
        let residency = match self
            .constructions
            .get(&map.construction)
            .and_then(|c| c.warm_runner.residency())
        {
            Some(WarmResidency::Gpu) => "gpu",
            Some(WarmResidency::HostRam) => "ram",
            None => "cold",
        };
        Frame {
            reply: "map".into(),
            ok: true,
            prepared: Some(map.payload.is_some()),
            quiescent: true,
            fields: json!({ "residency": residency }),
            ..Frame::default()
        }
    }

    fn on_invoke<W: Write + Send>(
        &mut self,
        invoke: executor_api::Invoke,
        writer: &mut W,
    ) -> io::Result<Frame> {
        if self.node_state.is_cuda_poisoned() {
            let reason = self.node_state.cuda_poisoned_reason().unwrap_or_else(|| {
                "CUDA context poisoned by a prior sticky fatal driver fault".into()
            });
            return Ok(Frame {
                reply: "invoke".into(),
                ok: true,
                request_id: invoke.request_id,
                quiescent: false,
                poisoned: reason.clone(),
                outcome: Some(Outcome {
                    terminal: "failed".into(),
                    origin: "runtime".into(),
                    code: CUDA_CONTEXT_POISONED_CODE.into(),
                    message: reason,
                    traceback: String::new(),
                }),
                ..Frame::default()
            });
        }
        let t0 = Instant::now();
        // Unified fail-closed device validation BEFORE wasm_plugin, quantize, and model dispatch:
        // rejects negative/duplicate `Invoke.target_devices` (`invalid_target_devices`) and any
        // multi-GPU request whose `(family, entrypoint, degree)` is not truthfully backed by a
        // compiled-in Ulysses multi-rank pipeline (`unsupported_multi_gpu`, checking raw
        // `Start.devices` token count before collapsing against `CUDA_VISIBLE_DEVICES`).
        let is_quantize = invoke.entrypoint == api::interface::RECIPES
            || self.prepared_quantize.contains_key(&invoke.request_id);
        let target_family: Option<&str> = if self.wasm_plugin.is_some() || is_quantize {
            None
        } else {
            self.constructions
                .get(&invoke.construction)
                .map(|c| c.family().as_str())
        };
        let target_label = if self.wasm_plugin.is_some() {
            format!("wasm/{}", invoke.entrypoint)
        } else if let Some(fam) = target_family {
            format!("{fam}/{}", invoke.entrypoint)
        } else if is_quantize {
            invoke.entrypoint.clone()
        } else {
            format!("unknown/{}", invoke.entrypoint)
        };
        let cvd = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        let (devices, target_devs) = match resolve_and_validate_invoke_devices(
            &self.devices,
            &invoke.target_devices,
            cvd.as_deref(),
            target_family,
            &invoke.entrypoint,
            &target_label,
        ) {
            Ok(resolved) => resolved,
            Err(err) => {
                self.prepared.remove(&invoke.request_id);
                self.prepared_quantize.remove(&invoke.request_id);
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                let (code, message) = match err {
                    InvokeDeviceError::InvalidTargetDevices(msg) => ("invalid_target_devices", msg),
                    InvokeDeviceError::UnsupportedMultiGpu(msg) => ("unsupported_multi_gpu", msg),
                };
                return Ok(Frame {
                    reply: "invoke".into(),
                    ok: true,
                    request_id: invoke.request_id,
                    quiescent: true,
                    outcome: Some(Outcome {
                        terminal: "refused".into(),
                        origin: "runtime".into(),
                        code: code.into(),
                        message,
                        traceback: String::new(),
                    }),
                    metrics: Some(Metrics {
                        handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                        ..Default::default()
                    }),
                    ..Frame::default()
                });
            }
        };
        if let Some(plugin) = self.wasm_plugin.clone() {
            return self.on_invoke_wasm(plugin, invoke, writer);
        }
        let was_cancelled = is_cancelled(&self.cancelled_ids, &invoke.request_id);
        let prepared = self.prepared.remove(&invoke.request_id);
        let prepared_quantize = self.prepared_quantize.remove(&invoke.request_id);
        if was_cancelled {
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
        }

        if invoke.entrypoint == api::interface::RECIPES || prepared_quantize.is_some() {
            if !self.constructions.contains_key(&invoke.construction)
                && !self.weightless_constructions.contains_key(&invoke.construction)
            {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return Ok(refusal(
                    "invoke",
                    "unknown_construction",
                    &format!("construction {:?} is not loaded", invoke.construction),
                ));
            }
            let construction_iface = self
                .constructions
                .get(&invoke.construction)
                .and_then(|c| c.package_interface.clone())
                .or_else(|| {
                    self.weightless_constructions
                        .get(&invoke.construction)
                        .and_then(|c| c.package_interface.clone())
                })
                .or_else(|| self.package_interface.clone());
            let Some(prep) = prepared_quantize else {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return Ok(refusal(
                    "invoke",
                    "invalid_request",
                    "quantize invoke arrived without a matching prepare_request",
                ));
            };
            let Some(source_ref) = invoke
                .sources
                .get("source")
                .or_else(|| invoke.sources.values().next())
                .map(String::as_str)
                .filter(|s| !s.is_empty())
            else {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return Ok(refusal(
                    "invoke",
                    "invalid_request",
                    "quantize invoke is missing a `source` weights checkpoint",
                ));
            };
            let max_new_bytes = invoke
                .weights
                .get(&prep.req.lane)
                .copied()
                .unwrap_or(u64::MAX);
            let quant_res = quantize::execute(
                &invoke.request_id,
                &prep.req,
                construction_iface.as_ref(),
                source_ref,
                self.config.root.as_deref(),
                invoke.store.as_deref(),
                invoke.tensorfs.as_ref(),
                max_new_bytes,
                Arc::clone(&prep.cancelled),
                writer,
            );
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            let out = match quant_res {
                Ok(out) => out,
                Err(detail) => {
                    return Ok(Frame {
                        reply: "invoke".into(),
                        ok: true,
                        request_id: invoke.request_id,
                        quiescent: true,
                        outcome: Some(Outcome {
                            terminal: "failed".into(),
                            origin: "runtime".into(),
                            code: "quantize_failed".into(),
                            message: detail,
                            traceback: String::new(),
                        }),
                        metrics: Some(Metrics {
                            handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                            ..Default::default()
                        }),
                        ..Frame::default()
                    });
                }
            };
            if out.cancelled {
                return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
            }
            let item = CheckpointItem {
                output: out.lane.clone(),
                model_id: "local/quantized".into(),
                revision: out.tree_id.clone(),
                tag: String::new(),
                variant: String::new(),
            };
            if let Err(detail) = self.send_checkpoint_item(writer, &item) {
                return Ok(Frame {
                    reply: "invoke".into(),
                    ok: true,
                    request_id: invoke.request_id,
                    quiescent: true,
                    outcome: Some(Outcome {
                        terminal: "failed".into(),
                        origin: "runtime".into(),
                        code: "checkpoint_publish_failed".into(),
                        message: detail,
                        traceback: String::new(),
                    }),
                    metrics: Some(Metrics {
                        handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                        ..Default::default()
                    }),
                    ..Frame::default()
                });
            }
            let res = (|| -> io::Result<(ResultRef, Vec<Output>)> {
                fs::create_dir_all(&invoke.spool)?;
                let doc = serde_json::to_vec(&json!(format!("local/quantized@{}", out.tree_id)))
                    .map_err(io::Error::other)?;
                fs::write(invoke.spool.join(RESULT_DOCUMENT), &doc)?;
                let result_ref = ResultRef {
                    digest: format!("sha256:{}", hex_digest(&doc)),
                    length: doc.len() as u64,
                };
                Ok((result_ref, Vec::new()))
            })();
            return Ok(finalize_spool_result(res, &invoke, 0, false, t0));
        }

        if !self.constructions.contains_key(&invoke.construction) {
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            return Ok(refusal(
                "invoke",
                "unknown_construction",
                &format!("construction {:?} is not loaded", invoke.construction),
            ));
        }

        let cancel_flag = prepared
            .as_ref()
            .map(|p| Arc::clone(&p.cancelled))
            .unwrap_or_else(|| acquire_cancel_flag(&self.cancelled_ids, &invoke.request_id));

        // Preempt any speculative `PreEncodeText` currently running on our target GPU(s) so an
        // arriving DiT or Ulysses gang acquires immediately without waiting behind speculative TE.
        if !target_devs.is_empty() {
            let pre_encode_cache = self.node_state.pre_encode_cache();
            for &d in &target_devs {
                pre_encode_cache.cancel_in_flight_on_gpu(d);
            }
        }

        // RAII guard cleaning up any unconsumed pre-encoded tensor or in-flight pre-encode owned
        // by `invoke.request_id` if this invoke exits early due to error, cancellation, or panic.
        let _pre_encode_req_guard = PreEncodeRequestGuard::new(
            self.node_state.pre_encode_cache(),
            invoke.request_id.clone(),
        );

        // Opportunistic pipelined `PreEncodeText` overlap (Disaggregated Serving Phase 2b):
        // When `R_{i+1}` targets a single `dit_gpu` that is currently busy denoising `R_i` (with
        // no pending Ulysses gang), run `R_{i+1}`'s text encoding ahead of time on an idle peer or
        // dedicated TE GPU and stash raw BF16 hidden states in `PreEncodeCache`, so
        // `resolve_*_hidden_states_cached` gets an instant 0 ms hit once `R_{i+1}` enters `dit_gpu`.
        if !self.config.cpu_smoke_mode
            && self.node_state.pre_encode_enabled()
            && target_devs.len() == 1
            && !cancel_flag.load(Ordering::Acquire)
        {
            let dit_gpu = target_devs[0];
            let scheduler = self.node_state.scheduler();
            if scheduler.is_gpu_busy(dit_gpu)
                && !scheduler.has_pending_gang_overlapping(&[dit_gpu])
                && let Some(loaded) = self.constructions.get(&invoke.construction)
            {
                let app = if loaded.application.is_empty() {
                    self.application.as_str()
                } else {
                    loaded.application.as_str()
                };
                if let Some(query) = build_opportunistic_pre_encode_query(
                    loaded,
                    prepared.as_ref(),
                    &invoke.entrypoint,
                    app,
                ) {
                    let mut pre_llm_cfg = resolve_llm_client_config(
                        &self.config.llm_client,
                        &devices,
                        loaded.family(),
                        loaded.text_encoder_binding.as_ref(),
                        loaded.text_encoder_weights_fingerprint.as_deref(),
                    );
                    if pre_llm_cfg.estimated_weight_bytes.is_none()
                        && pre_llm_cfg.model_snapshot.as_ref()
                            == loaded.text_encoder_binding.as_ref().map(|(s, _, _)| s)
                    {
                        pre_llm_cfg.estimated_weight_bytes =
                            loaded.text_encoder_estimated_weight_bytes();
                    }
                    let dit_required_vram = loaded
                        .effective_verified_peak_vram_for_geometry(
                            prepared.as_ref().map(|p| &p.geometry),
                        );
                    let dit_warm_vram =
                        if loaded.warm_runner.residency() == Some(WarmResidency::Gpu) {
                            loaded.estimated_gpu_weight_bytes()
                        } else {
                            0
                        };
                    let _ = crate::pre_encode::spawn_opportunistic_pre_encode(
                        &self.node_state.pre_encode_cache(),
                        &self.node_state.te_placement_router(),
                        dit_gpu,
                        dit_required_vram,
                        dit_warm_vram,
                        &invoke.request_id,
                        &pre_llm_cfg,
                        query,
                        Arc::clone(&cancel_flag),
                    );
                }
            }
        }

        // Acquire the in-process lane/gang execution lease from `NodeDaemonState::scheduler()`.
        // Single-GPU lanes on disjoint GPUs ([0] vs [1]) execute genuinely in parallel; multi-GPU
        // Ulysses gang jobs ([0, 1]) drain active single-GPU lanes cleanly without process teardown.
        let _lane_guard = if !target_devs.is_empty() {
            if self
                .node_state
                .scheduler()
                .has_pending_gang_overlapping(&target_devs)
            {
                // Yield idle GPU-resident models in this lane to Host RAM before waiting behind a
                // queued Ulysses gang so the gang can claim VRAM immediately without stalling.
                for (name, c) in &mut self.constructions {
                    if c.warm_runner.residency() == Some(WarmResidency::Gpu) {
                        let outcome = c.demote_warm_runner_to_ram(false);
                        let (next_level, next_tier, next_host_bytes) = match outcome {
                            WarmDemoteOutcome::DemotedToHostRam(_) => (
                                Some(Level::Ram),
                                ModelResidencyTier::HostRam,
                                c.estimated_host_ram_bytes(),
                            ),
                            WarmDemoteOutcome::EvictedToCold(_) | WarmDemoteOutcome::Empty => {
                                (None, ModelResidencyTier::Cold, 0)
                            }
                        };
                        c.warm_level = next_level;
                        for &d in &target_devs {
                            if let Some(ctx) = self.vram_authority.device(d) {
                                ctx.set_model_residency(
                                    name,
                                    next_tier,
                                    0,
                                    c.effective_verified_peak_vram(),
                                    next_host_bytes,
                                    c.warm_runner.last_used_seq().unwrap_or(0),
                                );
                            }
                        }
                    }
                }
            }
            match self.node_state.scheduler().acquire_with_cancel(
                &target_devs,
                &invoke.request_id,
                Some(&cancel_flag),
            ) {
                Ok(guard) => {
                    // When a single-GPU job lands on a GPU that previously hosted a Ulysses
                    // follower DiT runner, demote that idle follower immediately so the single-GPU
                    // job sees full VRAM headroom.
                    if !self.config.cpu_smoke_mode && target_devs.len() == 1 {
                        self.node_state
                            .ulysses_runtime()
                            .demote_follower_device(target_devs[0]);
                    }
                    Some(guard)
                }
                Err(_) => {
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
                }
            }
        } else {
            None
        };

        // Work-conserving handover: for multi-GPU gangs or invokes whose required VRAM headroom
        // exceeds live free VRAM, reclaim any opportunistically offloaded peer TE cleanly (draining
        // in-flight TE RPCs and unloading `cozy-llama`). For single-GPU invokes that already fit
        // inside live free VRAM (e.g. a 0.5 GB BiRefNet or Upscale-DAT2 alongside a 34 GB warm TE),
        // reserve the GPU and drain in-flight TE RPCs without unloading the warm TE.
        let _te_reclaim_guards: Vec<_> = if !self.config.cpu_smoke_mode && !target_devs.is_empty() {
            let router = self.node_state.te_placement_router();
            let is_gang = target_devs.len() > 1;
            let invoke_geom = prepared.as_ref().map(|p| &p.geometry);
            let incoming_metrics = self.constructions.get(&invoke.construction).map(|c| {
                (
                    c.effective_verified_peak_vram_for_geometry(invoke_geom),
                    c.estimated_gpu_weight_bytes(),
                    c.warm_runner.residency() == Some(WarmResidency::Gpu),
                )
            });
            target_devs
                .iter()
                .filter(|&&d| is_gang || router.has_opportunistic_te_on(d))
                .map(|&d| {
                    let preserve_warm_te = !is_gang
                        && incoming_metrics.is_some_and(
                            |(verified_peak, weight_bytes, already_on_gpu)| {
                                let (live_free, total_vram) =
                                    self.query_live_vram_for_te_preserve(d);
                                can_preserve_opportunistic_te_for_invoke(
                                    is_gang,
                                    verified_peak,
                                    weight_bytes,
                                    already_on_gpu,
                                    live_free,
                                    total_vram,
                                )
                            },
                        );
                    if preserve_warm_te {
                        tracing::info!(
                            construction = %invoke.construction,
                            gpu_ordinal = d,
                            "TePlacementRouter: preserving warm offloaded TE on peer GPU (live free VRAM fits invoke)"
                        );
                        router.reserve_gpu_scoped(d)
                    } else {
                        router.reclaim_gpu_scoped(d).1
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        // Multi-GPU Ulysses gang execution: quiesce idle sibling single-GPU models across all
        // participating GPUs to the single shared Host-RAM pool and acquire an atomic gang VRAM
        // reservation (`GpuMemoryAuthority::reserve_gang`) for the duration of the invoke.
        let _gang_vram_guard = if target_devs.len() > 1 {
            let protected = BTreeSet::from([invoke.construction.clone()]);
            let quiesce = self
                .node_state
                .quiesce_gpus_for_gang(&target_devs, &protected);
            if !quiesce.demoted_models.is_empty()
                || quiesce.trimmed_ephemeral_bytes > 0
                || quiesce.reclaimed_llm_bytes > 0
            {
                tracing::info!(
                    construction = %invoke.construction,
                    gpus = ?target_devs,
                    demoted = ?quiesce.demoted_models,
                    demoted_mib = quiesce.demoted_vram_bytes >> 20,
                    trimmed_ephemeral_mib = quiesce.trimmed_ephemeral_bytes >> 20,
                    reclaimed_llm_mib = quiesce.reclaimed_llm_bytes >> 20,
                    "NodeDaemon: quiesced sibling GPU lanes to shared Host RAM for Ulysses gang"
                );
            }
            let per_gpu_bytes = self
                .constructions
                .get(&invoke.construction)
                .map(|c| {
                    c.effective_verified_peak_vram_for_geometry(
                        prepared.as_ref().map(|p| &p.geometry),
                    )
                })
                .unwrap_or(0);
            if per_gpu_bytes > 0
                && target_devs
                    .iter()
                    .all(|&d| self.vram_authority.device(d).is_some_and(|c| c.total_vram_bytes() > 0))
            {
                self.vram_authority
                    .reserve_gang(&target_devs, per_gpu_bytes, &invoke.request_id, &protected)
                    .ok()
            } else {
                None
            }
        } else {
            None
        };

        let invoke_llm_cache = if let Some(&primary_dev) = target_devs.first() {
            self.node_state.llm_client_for_gpu(primary_dev)
        } else {
            self.llm_client_cache.clone()
        };

        self.ensure_external_vram_donor_registered();
        // Cancel and drain any in-flight background prewarm (including partial GPU H2D uploads)
        // before querying live free VRAM or filling `invoke.construction`, unless prewarm already
        // completed cleanly for `invoke.construction` (in which case retained slabs stay live until
        // this `on_invoke` exits so the warm runner bind gets 0-copy slab hits).
        self.prewarm.prepare_for_invoke(&invoke.construction);
        let _prewarm_release_guard = PrewarmInvokeReleaseGuard {
            prewarm: Arc::clone(&self.prewarm),
            construction: invoke.construction.clone(),
        };
        // Uniformly relieve GPU VRAM pressure across ALL GPU sizes (24 GB, 32 GB, 80 GB, 141 GB,
        // 192 GB) using `GpuMemoryAuthority` and the incoming construction's actual
        // `verified_peak_vram()` + safety headroom vs. live `cuMemGetInfo_v2` free VRAM — with
        // zero GPU-size magic thresholds.
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        struct PostTeHeadroomGuard(SharedLlmClientCache);
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        impl Drop for PostTeHeadroomGuard {
            fn drop(&mut self) {
                self.0.clear_post_te_headroom_context();
            }
        }
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        let (_post_te_headroom_guard, _active_model_leases) =
            if !self.config.cpu_smoke_mode && !target_devs.is_empty() {
                let invoke_geom = prepared.as_ref().map(|p| &p.geometry);
                let (required_headroom, effective_total_vram, incoming_engines) = self
                    .relieve_vram_pressure_for_invoke(
                        &invoke.construction,
                        &target_devs,
                        invoke_geom,
                    );
                invoke_llm_cache.set_post_te_headroom_context(
                    required_headroom,
                    effective_total_vram,
                    incoming_engines,
                );
                invoke_llm_cache.set_pre_llm_vram_host(Some(Arc::new(NodePreLlmVramHost {
                    node_state: Arc::clone(&self.node_state),
                    protected_construction: invoke.construction.clone(),
                })));
                if let Some(&primary_dev) = target_devs.first() {
                    let dit_warm_vram_bytes = self
                        .constructions
                        .get(&invoke.construction)
                        .filter(|c| c.warm_runner.residency() == Some(WarmResidency::Gpu))
                        .map_or(0, LoadedConstruction::estimated_gpu_weight_bytes);
                    invoke_llm_cache.set_te_invoke_route(Some(
                        crate::llm_client::TeInvokeRouteContext {
                            dit_gpu: primary_dev,
                            active_dit_gpus: target_devs.clone(),
                            dit_required_vram_bytes: required_headroom,
                            dit_warm_vram_bytes,
                            request_id: invoke.request_id.clone(),
                            router: self.node_state.te_placement_router(),
                        },
                    ));
                }
                let leases: Vec<_> = target_devs
                    .iter()
                    .map(|&d| {
                        self.vram_authority
                            .get_or_create_device(d, self.vram_budget_bytes)
                            .acquire_model_lease(&invoke.construction)
                    })
                    .collect();
                (Some(PostTeHeadroomGuard(invoke_llm_cache.clone())), leases)
            } else {
                (None, Vec::new())
            };
        let (output_schema, construction_application) = {
            let loaded_ref = self
                .constructions
                .get(&invoke.construction)
                .expect("construction presence checked above");
            let schema = Self::resolve_output_schema_for(
                loaded_ref
                    .package_interface
                    .as_ref()
                    .or(self.package_interface.as_ref()),
                &invoke.entrypoint,
            );
            let app = if loaded_ref.application.is_empty() {
                self.application.clone()
            } else {
                loaded_ref.application.clone()
            };
            (schema, app)
        };
        let vram_budget_bytes = self.vram_budget_bytes;
        let vram_cap_bytes = self.vram_cap_bytes;
        let cpu_smoke_mode = self.config.cpu_smoke_mode;
        let sidecar_override = self.config.sidecar_path.clone();
        let target_arch = self.config.target_arch;
        let target_arch_explicit = self.config.target_arch_explicit;
        let llm_client_cfg = self.config.llm_client.clone();
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        let mut varena_req_guard = (!cpu_smoke_mode && !target_devs.is_empty()).then(|| {
            let work = format!("{}:{}", construction_application, invoke.entrypoint);
            VarenaInvokeBoundaryGuard::begin(target_devs.clone(), work)
        });
        let mut result: io::Result<Frame> = (|| {
        // Never check out `llm_client_cache` across the whole `on_invoke`: non-LLM models
        // (`Sdxl`, `BiRefNet`, `RelayVsr`, `UpscaleDat2`) never touch it, and LLM-backed families
        // scope `with_checked_out` strictly around each text-encoding RPC so `LlmSidecarVramDonor`
        // can always reclaim `cozy-llama` VRAM during non-LLM runs and post-TE DiT denoising.
        let llm_cache = &invoke_llm_cache;

        let loaded = self
            .constructions
            .get_mut(&invoke.construction)
            .expect("construction presence checked above");
        if !cpu_smoke_mode {
            loaded.warm_level = Some(Level::Gpu);
        }

        let family = loaded.family();
        let variant_name = loaded.variant_name();
        let block_count = loaded.block_count();
        let verified_peak_vram = loaded.verified_peak_vram();
        let mut llm_client_cfg = resolve_llm_client_config(
            &llm_client_cfg,
            &devices,
            family,
            loaded.text_encoder_binding.as_ref(),
            loaded.text_encoder_weights_fingerprint.as_deref(),
        );
        if llm_client_cfg.estimated_weight_bytes.is_none()
            && llm_client_cfg.model_snapshot.as_ref()
                == loaded.text_encoder_binding.as_ref().map(|(s, _, _)| s)
        {
            llm_client_cfg.estimated_weight_bytes = loaded.text_encoder_estimated_weight_bytes();
        }
        llm_client_cfg.cancel_flag = CancelFlag(Some(Arc::clone(&cancel_flag)));

        let input_paths = crate::media_io::build_invoke_input_paths(
            &invoke.inputs,
            invoke.store.as_deref().or(self.config.root.as_deref()),
        );

        if family == ModelFamily::MinimaxH3
            && (prepared.as_ref().is_some_and(|p| p.orbit.is_some())
                || is_orbit_request(&construction_application, &invoke.entrypoint, &json!({})))
        {
            let mut orbit_req = match prepared.and_then(|p| p.orbit) {
                Some(r) => r,
                None => match OrbitRequest::from_payload(
                    &json!({}),
                    &invoke.entrypoint,
                    &input_paths,
                ) {
                    Ok(r) => r,
                    Err(detail) => {
                        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                        return Ok(refusal("invoke", "invalid_request", &detail));
                    }
                },
            };
            orbit_req.resolve_inputs(&input_paths);
            let work_base = invoke.scratch.as_deref().unwrap_or(invoke.spool.as_path());
            let work_dir = match create_unique_work_dir(work_base) {
                Ok(dir) => dir,
                Err(err) => {
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    return Ok(refusal(
                        "invoke",
                        "invalid_request",
                        &format!("failed to create isolated orbit work dir: {err}"),
                    ));
                }
            };
            let orbit_res = if cpu_smoke_mode {
                run_orbit_synthetic_pipeline(
                    &invoke.request_id,
                    &orbit_req,
                    &work_dir,
                    Arc::clone(&cancel_flag),
                    writer,
                )
                .map_err(map_strassen_invoke_err)
            } else {
                run_orbit_gpu_dispatch(
                    loaded,
                    &invoke,
                    &devices,
                    &target_devs,
                    self.node_state.ulysses_runtime(),
                    vram_budget_bytes,
                    vram_cap_bytes,
                    target_arch,
                    target_arch_explicit,
                    sidecar_override.as_deref(),
                    &orbit_req,
                    &llm_client_cfg,
                    Some(llm_cache),
                    &work_dir,
                    Arc::clone(&cancel_flag),
                    writer,
                )
            };
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            let _ = fs::remove_dir_all(&work_dir);
            let active_variant_name =
                minimax_h3_active_variant_name(&variant_name, minimax_h3::MinimaxH3Variant::Ref2va);
            let orbit_out = match orbit_res {
                Ok(out) => out,
                Err(err) => {
                    return invoke_error_to_frame(
                        err,
                        invoke.request_id,
                        &active_variant_name,
                        block_count,
                        verified_peak_vram,
                        t0,
                    );
                }
            };
            if orbit_out.cancelled {
                return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
            }
            return Ok(finalize_spool_result(
                write_orbit_spool_outputs(&invoke, &active_variant_name, &orbit_out),
                &invoke,
                orbit_out.peak_vram_bytes.max(verified_peak_vram),
                !cpu_smoke_mode && !devices.is_empty(),
                t0,
            ));
        }

        if family == ModelFamily::MinimaxH3
            && (prepared
                .as_ref()
                .is_some_and(|p| p.minimax_h3_upscale.is_some())
                || is_minimax_h3_upscale_entrypoint(&invoke.entrypoint))
        {
            let mut up_req = match prepared.and_then(|p| p.minimax_h3_upscale) {
                Some(r) => r,
                None => match MinimaxH3UpscaleRequest::from_payload(&json!({}), &input_paths) {
                    Ok(r) => r,
                    Err(detail) => {
                        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                        return Ok(refusal("invoke", "invalid_request", &detail));
                    }
                },
            };
            up_req.resolve_inputs(&input_paths);
            let work_base = invoke.scratch.as_deref().unwrap_or(invoke.spool.as_path());
            let work_dir = match create_unique_work_dir(work_base) {
                Ok(dir) => dir,
                Err(err) => {
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    return Ok(refusal(
                        "invoke",
                        "invalid_request",
                        &format!("failed to create isolated H3 upscale work dir: {err}"),
                    ));
                }
            };
            let up_res = if cpu_smoke_mode {
                let mut smoke_llm = llm_client_cfg.clone();
                if smoke_llm.endpoint.is_none() && smoke_llm.precomputed_safetensors.is_none() {
                    smoke_llm.auto_spawn = false;
                    smoke_llm.allow_synthetic_fallback = true;
                }
                run_minimax_h3_upscale_synthetic_pipeline(
                    &invoke.request_id,
                    &up_req,
                    &smoke_llm,
                    Some(llm_cache),
                    &work_dir,
                    Arc::clone(&cancel_flag),
                    writer,
                )
                .map_err(map_strassen_invoke_err)
            } else {
                run_minimax_h3_upscale_gpu_dispatch(
                    loaded,
                    &invoke,
                    &devices,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    target_arch,
                    target_arch_explicit,
                    sidecar_override.as_deref(),
                    &up_req,
                    &llm_client_cfg,
                    Some(llm_cache),
                    &work_dir,
                    Arc::clone(&cancel_flag),
                    writer,
                )
            };
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            let _ = fs::remove_dir_all(&work_dir);

            let up_out = match up_res {
                Ok(out) => out,
                Err(err) => {
                    return invoke_error_to_frame(
                        err,
                        invoke.request_id,
                        &variant_name,
                        block_count,
                        verified_peak_vram,
                        t0,
                    );
                }
            };

            if up_out.cancelled {
                return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
            }

            return Ok(finalize_spool_result(
                write_minimax_h3_spool_outputs(&invoke, &variant_name, &up_out),
                &invoke,
                up_out.peak_vram_bytes.max(verified_peak_vram),
                !cpu_smoke_mode && !devices.is_empty(),
                t0,
            ));
        }

        if family == ModelFamily::MinimaxH3 {
            let mut h3_req = match prepared.and_then(|p| p.minimax_h3) {
                Some(r) => r,
                None => match MinimaxH3Request::from_payload(
                    &json!({}),
                    &invoke.entrypoint,
                    &input_paths,
                ) {
                    Ok(r) => r,
                    Err(detail) => {
                        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                        return Ok(refusal("invoke", "invalid_request", &detail));
                    }
                },
            };
            h3_req.resolve_inputs(&input_paths);
            let work_base = invoke.scratch.as_deref().unwrap_or(invoke.spool.as_path());
            let work_dir = match create_unique_work_dir(work_base) {
                Ok(dir) => dir,
                Err(err) => {
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    return Ok(refusal(
                        "invoke",
                        "invalid_request",
                        &format!("failed to create isolated H3 work dir: {err}"),
                    ));
                }
            };
            let h3_res = if cpu_smoke_mode {
                let mut smoke_llm = llm_client_cfg.clone();
                if smoke_llm.endpoint.is_none() && smoke_llm.precomputed_safetensors.is_none() {
                    smoke_llm.auto_spawn = false;
                    smoke_llm.allow_synthetic_fallback = true;
                }
                run_minimax_h3_synthetic_pipeline(
                    &invoke.request_id,
                    &h3_req,
                    &smoke_llm,
                    Some(llm_cache),
                    &work_dir,
                    Arc::clone(&cancel_flag),
                    writer,
                )
                .map_err(map_strassen_invoke_err)
            } else {
                run_minimax_h3_gpu_dispatch(
                    loaded,
                    &invoke,
                    self.active_fetcher.clone(),
                    &devices,
                    &target_devs,
                    self.node_state.ulysses_runtime(),
                    vram_budget_bytes,
                    vram_cap_bytes,
                    target_arch,
                    target_arch_explicit,
                    sidecar_override.as_deref(),
                    &h3_req,
                    &llm_client_cfg,
                    Some(llm_cache),
                    &work_dir,
                    Arc::clone(&cancel_flag),
                    writer,
                )
            };
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            let _ = fs::remove_dir_all(&work_dir);

            let active_variant_name =
                minimax_h3_active_variant_name(&variant_name, h3_req.target_trunk());
            let h3_out = match h3_res {
                Ok(out) => out,
                Err(err) => {
                    return invoke_error_to_frame(
                        err,
                        invoke.request_id,
                        &active_variant_name,
                        block_count,
                        verified_peak_vram,
                        t0,
                    );
                }
            };

            if h3_out.cancelled {
                return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
            }

            return Ok(finalize_spool_result(
                write_minimax_h3_spool_outputs(&invoke, &active_variant_name, &h3_out),
                &invoke,
                h3_out.peak_vram_bytes.max(verified_peak_vram),
                !cpu_smoke_mode && !devices.is_empty(),
                t0,
            ));
        }

        if family == ModelFamily::Ltx25 {
            let mut ltx_req = match prepared.and_then(|p| p.ltx25) {
                Some(r) => r,
                None => match Ltx25Request::from_payload(
                    &json!({}),
                    &invoke.entrypoint,
                    &input_paths,
                ) {
                    Ok(r) => r,
                    Err(detail) => {
                        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                        return Ok(refusal("invoke", "invalid_request", &detail));
                    }
                },
            };
            ltx_req.resolve_inputs(&input_paths);
            let work_base = invoke.scratch.as_deref().unwrap_or(invoke.spool.as_path());
            let work_dir = match create_unique_work_dir(work_base) {
                Ok(dir) => dir,
                Err(err) => {
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    return Ok(refusal(
                        "invoke",
                        "invalid_request",
                        &format!("failed to create isolated LTX-2.5 work dir: {err}"),
                    ));
                }
            };
            let ltx_res = if cpu_smoke_mode {
                let mut smoke_llm = llm_client_cfg.clone();
                if smoke_llm.endpoint.is_none() && smoke_llm.precomputed_safetensors.is_none() {
                    smoke_llm.auto_spawn = false;
                    smoke_llm.allow_synthetic_fallback = true;
                }
                run_ltx25_synthetic_pipeline(
                    &invoke.request_id,
                    &ltx_req,
                    &smoke_llm,
                    Some(llm_cache),
                    &work_dir,
                    Arc::clone(&cancel_flag),
                    writer,
                )
                .map_err(map_strassen_invoke_err)
            } else {
                run_ltx25_gpu_dispatch(
                    loaded,
                    &invoke,
                    &devices,
                    &target_devs,
                    self.node_state.ulysses_runtime(),
                    vram_budget_bytes,
                    vram_cap_bytes,
                    target_arch,
                    target_arch_explicit,
                    sidecar_override.as_deref(),
                    &ltx_req,
                    &llm_client_cfg,
                    Some(llm_cache),
                    &work_dir,
                    Arc::clone(&cancel_flag),
                    writer,
                )
            };
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            let _ = fs::remove_dir_all(&work_dir);
            let ltx_out = match ltx_res {
                Ok(out) => out,
                Err(err) => {
                    return invoke_error_to_frame(
                        err,
                        invoke.request_id,
                        &variant_name,
                        block_count,
                        verified_peak_vram,
                        t0,
                    );
                }
            };
            if ltx_out.cancelled {
                return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
            }
            return Ok(finalize_spool_result(
                write_ltx25_spool_outputs(&invoke, &variant_name, &ltx_out),
                &invoke,
                ltx_out.peak_vram_bytes.max(verified_peak_vram),
                !cpu_smoke_mode && !devices.is_empty(),
                t0,
            ));
        }

        if family == ModelFamily::Kandinsky6 {
            let mut k6_req = match prepared.and_then(|p| p.kandinsky6) {
                Some(r) => r,
                None => match Kandinsky6Request::from_payload(
                    &json!({}),
                    &invoke.entrypoint,
                    &input_paths,
                ) {
                    Ok(r) => r,
                    Err(detail) => {
                        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                        return Ok(refusal("invoke", "invalid_request", &detail));
                    }
                },
            };
            k6_req.resolve_inputs(&input_paths);
            let work_base = invoke.scratch.as_deref().unwrap_or(invoke.spool.as_path());
            let work_dir = match create_unique_work_dir(work_base) {
                Ok(dir) => dir,
                Err(err) => {
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    return Ok(refusal(
                        "invoke",
                        "invalid_request",
                        &format!("failed to create isolated Kandinsky 6.0 work dir: {err}"),
                    ));
                }
            };
            let k6_res = if cpu_smoke_mode {
                let mut smoke_llm = llm_client_cfg.clone();
                if smoke_llm.endpoint.is_none() && smoke_llm.precomputed_safetensors.is_none() {
                    smoke_llm.auto_spawn = false;
                    smoke_llm.allow_synthetic_fallback = true;
                }
                run_kandinsky6_synthetic_pipeline(
                    &invoke.request_id,
                    &k6_req,
                    &smoke_llm,
                    Some(llm_cache),
                    &work_dir,
                    Arc::clone(&cancel_flag),
                    writer,
                )
                .map_err(map_strassen_invoke_err)
            } else {
                run_kandinsky6_gpu_dispatch(
                    loaded,
                    &invoke,
                    &devices,
                    &target_devs,
                    self.node_state.ulysses_runtime(),
                    vram_budget_bytes,
                    vram_cap_bytes,
                    target_arch,
                    target_arch_explicit,
                    sidecar_override.as_deref(),
                    &k6_req,
                    &llm_client_cfg,
                    Some(llm_cache),
                    &work_dir,
                    Arc::clone(&cancel_flag),
                    writer,
                )
            };
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            let _ = fs::remove_dir_all(&work_dir);
            let k6_out = match k6_res {
                Ok(out) => out,
                Err(err) => {
                    return invoke_error_to_frame(
                        err,
                        invoke.request_id,
                        &variant_name,
                        block_count,
                        verified_peak_vram,
                        t0,
                    );
                }
            };
            if k6_out.cancelled {
                return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
            }
            return Ok(finalize_spool_result(
                write_kandinsky6_spool_outputs(&invoke, &variant_name, &k6_out),
                &invoke,
                k6_out.peak_vram_bytes.max(verified_peak_vram),
                !cpu_smoke_mode && !devices.is_empty(),
                t0,
            ));
        }

        if family == ModelFamily::HyNomas {
            let mut hn_req = match prepared.and_then(|p| p.hy_nomas) {
                Some(r) => r,
                None => match HyNomasRequest::from_payload(
                    &json!({}),
                    &invoke.entrypoint,
                    &input_paths,
                ) {
                    Ok(r) => r,
                    Err(detail) => {
                        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                        return Ok(refusal("invoke", "invalid_request", &detail));
                    }
                },
            };
            hn_req.resolve_inputs(&input_paths);
            let work_base = invoke.scratch.as_deref().unwrap_or(invoke.spool.as_path());
            let work_dir = match create_unique_work_dir(work_base) {
                Ok(dir) => dir,
                Err(err) => {
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    return Ok(refusal(
                        "invoke",
                        "invalid_request",
                        &format!("failed to create isolated Hy-Nomas work dir: {err}"),
                    ));
                }
            };
            let hn_res = if cpu_smoke_mode {
                let mut smoke_llm = llm_client_cfg.clone();
                if smoke_llm.endpoint.is_none() && smoke_llm.precomputed_safetensors.is_none() {
                    smoke_llm.auto_spawn = false;
                    smoke_llm.allow_synthetic_fallback = true;
                }
                run_hy_nomas_synthetic_pipeline(
                    &invoke.request_id,
                    &hn_req,
                    &smoke_llm,
                    Some(llm_cache),
                    &work_dir,
                    Arc::clone(&cancel_flag),
                    writer,
                )
                .map_err(map_strassen_invoke_err)
            } else {
                run_hy_nomas_gpu_dispatch(
                    loaded,
                    &invoke,
                    &devices,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    target_arch,
                    target_arch_explicit,
                    sidecar_override.as_deref(),
                    &hn_req,
                    &llm_client_cfg,
                    Some(llm_cache),
                    &work_dir,
                    Arc::clone(&cancel_flag),
                    writer,
                )
            };
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            let _ = fs::remove_dir_all(&work_dir);
            let hn_out = match hn_res {
                Ok(out) => out,
                Err(err) => {
                    return invoke_error_to_frame(
                        err,
                        invoke.request_id,
                        &variant_name,
                        block_count,
                        verified_peak_vram,
                        t0,
                    );
                }
            };
            if hn_out.cancelled {
                return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
            }
            return Ok(finalize_spool_result(
                write_hy_nomas_spool_outputs(&invoke, &variant_name, &hn_out),
                &invoke,
                hn_out.peak_vram_bytes.max(verified_peak_vram),
                !cpu_smoke_mode && !devices.is_empty(),
                t0,
            ));
        }

        if family == ModelFamily::UpscaleDat2 {
            let mut dat2_req = match prepared.and_then(|p| p.upscale_dat2) {
                Some(r) => r,
                None => match UpscaleDat2Request::from_payload(
                    &json!({}),
                    &invoke.entrypoint,
                    &input_paths,
                ) {
                    Ok(r) => r,
                    Err(detail) => {
                        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                        return Ok(refusal("invoke", "invalid_request", &detail));
                    }
                },
            };
            dat2_req.resolve_inputs(&input_paths);
            let dat2_res = if cpu_smoke_mode {
                run_upscale_dat2_synthetic_pipeline(
                    &invoke.request_id,
                    &dat2_req,
                    &cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)
            } else {
                run_upscale_dat2_gpu_dispatch(
                    loaded,
                    &invoke,
                    &devices,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    target_arch,
                    target_arch_explicit,
                    sidecar_override.as_deref(),
                    &dat2_req,
                    &cancel_flag,
                    writer,
                )
            };
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            let dat2_out = match dat2_res {
                Ok(out) => out,
                Err(err) => {
                    return invoke_error_to_frame(
                        err,
                        invoke.request_id,
                        &variant_name,
                        block_count,
                        verified_peak_vram,
                        t0,
                    );
                }
            };
            if dat2_out.cancelled {
                return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
            }
            return Ok(finalize_spool_result(
                write_upscale_dat2_spool_outputs(&invoke, &variant_name, &dat2_req, &dat2_out),
                &invoke,
                dat2_out.peak_vram_bytes.max(verified_peak_vram),
                !cpu_smoke_mode && !devices.is_empty(),
                t0,
            ));
        }

        if family == ModelFamily::BiRefNet {
            let mut biref_req = match prepared.and_then(|p| p.birefnet) {
                Some(r) => r,
                None => match BiRefNetRequest::from_payload(
                    &json!({}),
                    &invoke.entrypoint,
                    &input_paths,
                ) {
                    Ok(r) => r,
                    Err(detail) => {
                        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                        return Ok(refusal("invoke", "invalid_request", &detail));
                    }
                },
            };
            biref_req.resolve_inputs(&input_paths);
            let biref_res = if cpu_smoke_mode {
                run_birefnet_synthetic_pipeline(
                    &invoke.request_id,
                    &biref_req,
                    &cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)
            } else {
                run_birefnet_gpu_dispatch(
                    loaded,
                    &invoke,
                    &devices,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    target_arch,
                    target_arch_explicit,
                    sidecar_override.as_deref(),
                    &biref_req,
                    &cancel_flag,
                    writer,
                )
            };
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            let biref_out = match biref_res {
                Ok(out) => out,
                Err(err) => {
                    return invoke_error_to_frame(
                        err,
                        invoke.request_id,
                        &variant_name,
                        block_count,
                        verified_peak_vram,
                        t0,
                    );
                }
            };
            if biref_out.cancelled {
                return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
            }
            return Ok(finalize_spool_result(
                write_birefnet_spool_outputs(&invoke, &variant_name, &biref_req, &biref_out),
                &invoke,
                biref_out.peak_vram_bytes.max(verified_peak_vram),
                !cpu_smoke_mode && !devices.is_empty(),
                t0,
            ));
        }

        if family == ModelFamily::FaceIdentity {
            let mut face_req = match prepared.and_then(|p| p.face_identity) {
                Some(r) => r,
                None => match FaceIdentityRequest::from_payload(
                    &json!({}),
                    &invoke.entrypoint,
                    &input_paths,
                ) {
                    Ok(r) => r,
                    Err(detail) => {
                        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                        return Ok(refusal("invoke", "invalid_request", &detail));
                    }
                },
            };
            face_req.resolve_inputs(&input_paths);
            let face_res = if cpu_smoke_mode {
                run_face_identity_synthetic_pipeline(
                    &invoke.request_id,
                    &face_req,
                    &cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)
            } else {
                run_face_identity_gpu_dispatch(
                    loaded,
                    &invoke,
                    &devices,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    target_arch,
                    target_arch_explicit,
                    sidecar_override.as_deref(),
                    &face_req,
                    &cancel_flag,
                    writer,
                )
            };
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            let face_out = match face_res {
                Ok(out) => out,
                Err(err) => {
                    return invoke_error_to_frame(
                        err,
                        invoke.request_id,
                        &variant_name,
                        block_count,
                        verified_peak_vram,
                        t0,
                    );
                }
            };
            if face_out.cancelled {
                return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
            }
            return Ok(finalize_spool_result(
                write_face_identity_spool_outputs(&invoke, &variant_name, &face_req, &face_out),
                &invoke,
                face_out.peak_vram_bytes.max(verified_peak_vram),
                !cpu_smoke_mode && !devices.is_empty(),
                t0,
            ));
        }

        if family == ModelFamily::RelayVsr {
            let mut rvsr_req = match prepared.and_then(|p| p.relayvsr) {
                Some(r) => r,
                None => match RelayVsrRequest::from_payload(
                    &json!({}),
                    &invoke.entrypoint,
                    &input_paths,
                ) {
                    Ok(r) => r,
                    Err(detail) => {
                        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                        return Ok(refusal("invoke", "invalid_request", &detail));
                    }
                },
            };
            rvsr_req.resolve_inputs(&input_paths);
            let work_dir = invoke.spool.join(format!("relayvsr-work-{}", invoke.request_id));
            if let Err(e) = fs::create_dir_all(&work_dir) {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return Ok(refusal(
                    "invoke",
                    "spool_error",
                    &format!("failed to create relayvsr work dir: {e}"),
                ));
            }
            let rvsr_res = if cpu_smoke_mode {
                run_relayvsr_synthetic_pipeline(
                    &invoke.request_id,
                    &rvsr_req,
                    &work_dir,
                    &cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)
            } else {
                run_relayvsr_gpu_dispatch(
                    loaded,
                    &invoke,
                    &devices,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    target_arch,
                    target_arch_explicit,
                    sidecar_override.as_deref(),
                    &rvsr_req,
                    &work_dir,
                    Arc::clone(&cancel_flag),
                    writer,
                )
            };
            let _ = fs::remove_dir_all(&work_dir);
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            let rvsr_out = match rvsr_res {
                Ok(out) => out,
                Err(err) => {
                    return invoke_error_to_frame(
                        err,
                        invoke.request_id,
                        &variant_name,
                        block_count,
                        verified_peak_vram,
                        t0,
                    );
                }
            };
            if rvsr_out.cancelled {
                return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
            }
            return Ok(finalize_spool_result(
                write_relayvsr_spool_outputs(&invoke, &variant_name, &rvsr_req, &rvsr_out),
                &invoke,
                rvsr_out.peak_vram_bytes.max(verified_peak_vram),
                !cpu_smoke_mode && !devices.is_empty(),
                t0,
            ));
        }

        let (
            mut params,
            timesteps,
            prompt_tokens,
            _negative_tokens,
            _geometry,
            mut flux2_extras,
            mut sdxl_extras,
            mut qwen2_extras,
            mut flux3_klein_extras,
            mut krea2_extras,
            mut moss_image_extras,
            mut fibo2_extras,
            mut ideogram46_extras,
            mut anima_extras,
            mut hidream_o1_extras,
            mut hunyuan_image_3_extras,
            mut h3_image_req,
            mut ph3_image_req,
            precomputed_hidden_states,
        ) = match prepared {
            Some(p) => (
                p.params,
                p.timesteps,
                p.prompt_tokens,
                p.negative_tokens,
                p.geometry,
                p.flux2_extras,
                p.sdxl_extras,
                p.qwen_image_2_extras,
                p.flux3_klein_extras,
                p.krea2_extras,
                p.moss_image_extras,
                p.fibo2_extras,
                p.ideogram46_extras,
                p.anima_extras,
                p.hidream_o1_extras,
                p.hunyuan_image_3_extras,
                p.minimax_h3_image,
                p.p_h3_image,
                p.precomputed_hidden_states,
            ),
            None => {
                if family == ModelFamily::MinimaxH3Image {
                    let img_req = MinimaxH3ImageRequest::from_payload(
                        &json!({}),
                        &invoke.entrypoint,
                        &input_paths,
                    )
                    .expect("empty payload uses valid minimax-h3-image defaults");
                    let p = img_req.to_generation_params();
                    let geom = DenoiseGeometry::image(p.width, p.height).with_text_tokens(128);
                    let ts = loaded
                        .model
                        .as_dit()
                        .map(|a| a.default_schedule(&geom, p.steps, true))
                        .unwrap_or_else(|| minimax_h3::H3_IMAGE_SIGMAS.to_vec());
                    (
                        p,
                        ts,
                        None,
                        None,
                        geom,
                        Flux2RequestExtras::default(),
                        SdxlRequestExtras::default(),
                        QwenImage2RequestExtras::default(),
                        Flux3KleinRequestExtras::default(),
                        Krea2RequestExtras::default(),
                        MossImageRequestExtras::default(),
                        Fibo2RequestExtras::default(),
                        Ideogram46RequestExtras::default(),
                        AnimaRequestExtras::default(),
                        HiDreamO1RequestExtras::default(),
                        HunyuanImage3RequestExtras::default(),
                        Some(img_req),
                        None,
                        None,
                    )
                } else if family == ModelFamily::PH3Image {
                    let ph3_req = match PH3ImageRequest::from_payload(
                        &json!({}),
                        &invoke.entrypoint,
                        &input_paths,
                    ) {
                        Ok(r) => r,
                        Err(detail) => {
                            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                            return Ok(refusal("invoke", "invalid_request", &detail));
                        }
                    };
                    let p = ph3_req.to_generation_params();
                    let geom = DenoiseGeometry::image(p.width, p.height).with_text_tokens(128);
                    let ts = loaded
                        .model
                        .as_dit()
                        .map(|a| a.default_schedule(&geom, p.steps, true))
                        .unwrap_or_else(|| minimax_h3::PH3_IMAGE_SIGMAS.to_vec());
                    (
                        p,
                        ts,
                        None,
                        None,
                        geom,
                        Flux2RequestExtras::default(),
                        SdxlRequestExtras::default(),
                        QwenImage2RequestExtras::default(),
                        Flux3KleinRequestExtras::default(),
                        Krea2RequestExtras::default(),
                        MossImageRequestExtras::default(),
                        Fibo2RequestExtras::default(),
                        Ideogram46RequestExtras::default(),
                        AnimaRequestExtras::default(),
                        HiDreamO1RequestExtras::default(),
                        HunyuanImage3RequestExtras::default(),
                        None,
                        Some(ph3_req),
                        None,
                    )
                } else {
                    let default_params =
                        parse_generation_params(&json!({}), &invoke.entrypoint, family, &variant_name)
                            .expect("empty payload uses valid model defaults");
                    let text_tokens = match family {
                        ModelFamily::Sdxl => sdxl::SDXL_DEFAULT_TEXT_TOKENS,
                        _ => flux_2::FLUX2_MAX_TEXT_TOKENS,
                    };
                    let geom = DenoiseGeometry::image(default_params.width, default_params.height)
                        .with_text_tokens(text_tokens);
                    let ts = loaded
                        .model
                        .as_dit()
                        .map(|a| a.default_schedule(&geom, default_params.steps, default_params.turbo))
                        .unwrap_or_default();
                    (
                        default_params,
                        ts,
                        None,
                        None,
                        geom,
                        Flux2RequestExtras::default(),
                        SdxlRequestExtras::default(),
                        QwenImage2RequestExtras::default(),
                        Flux3KleinRequestExtras::default(),
                        Krea2RequestExtras::default(),
                        MossImageRequestExtras::default(),
                        Fibo2RequestExtras::default(),
                        Ideogram46RequestExtras::default(),
                        AnimaRequestExtras::default(),
                        HiDreamO1RequestExtras::default(),
                        HunyuanImage3RequestExtras::default(),
                        None,
                        None,
                        None,
                    )
                }
            }
        };

        flux2_extras.resolve_inputs(&input_paths);
        sdxl_extras.resolve_inputs(&input_paths);
        qwen2_extras.resolve_inputs(&input_paths);
        flux3_klein_extras.resolve_inputs(&input_paths);
        krea2_extras.resolve_inputs(&input_paths);
        moss_image_extras.resolve_inputs(&input_paths);
        fibo2_extras.resolve_inputs(&input_paths);
        ideogram46_extras.resolve_inputs(&input_paths);
        anima_extras.resolve_inputs(&input_paths);
        hidream_o1_extras.resolve_inputs(&input_paths);
        hunyuan_image_3_extras.resolve_inputs(&input_paths);
        if let Some(ref mut r) = h3_image_req {
            r.resolve_inputs(&input_paths);
        }
        if let Some(ref mut r) = ph3_image_req {
            r.resolve_inputs(&input_paths);
        }

        if matches!(output_schema, OutputSchema::Single(_)) && params.num_images > 1 {
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            return Ok(Frame {
                reply: "invoke".into(),
                ok: true,
                request_id: invoke.request_id,
                quiescent: true,
                outcome: Some(Outcome {
                    terminal: "refused".into(),
                    origin: "request".into(),
                    code: "invalid_request".into(),
                    message: format!(
                        "entrypoint {:?} declares a single-image output schema and cannot return num_images={}",
                        invoke.entrypoint, params.num_images
                    ),
                    traceback: String::new(),
                }),
                metrics: Some(Metrics {
                    handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                    ..Default::default()
                }),
                ..Frame::default()
            });
        }

        if family == ModelFamily::MossImage && moss_image_extras.is_edit() {
            if !moss_image_extras.explicit_steps {
                params.steps = crate::moss_image_app::MossImageRequestExtras::default_edit_steps();
            }
            if !moss_image_extras.explicit_guidance {
                params.guidance_scale =
                    crate::moss_image_app::MossImageRequestExtras::default_edit_guidance();
            }
        }

        let image_format = match family {
            ModelFamily::Flux2 => flux2_extras.output_format,
            ModelFamily::Sdxl => sdxl_extras.output_format,
            ModelFamily::QwenImage2 => qwen2_extras.output_format,
            ModelFamily::Flux3Klein => flux3_klein_extras.output_format,
            ModelFamily::Krea2 => krea2_extras.output_format,
            ModelFamily::MossImage => moss_image_extras.output_format,
            ModelFamily::Fibo2 => fibo2_extras.output_format,
            ModelFamily::Ideogram46 => ideogram46_extras.output_format,
            ModelFamily::Anima => anima_extras.output_format,
            ModelFamily::HiDreamO1 => hidream_o1_extras.output_format,
            ModelFamily::HunyuanImage3 => hunyuan_image_3_extras.output_format,
            ModelFamily::MinimaxH3Image => h3_image_req
                .as_ref()
                .map_or(ImageFormat::Webp, |r| r.output_format),
            ModelFamily::PH3Image => ph3_image_req
                .as_ref()
                .map_or(ImageFormat::Webp, |r| r.output_format),
            _ => ImageFormat::Webp,
        };

        let exec_result = if cpu_smoke_mode {
            run_cpu_smoke_pipeline(
                &invoke.request_id,
                family,
                &variant_name,
                &params,
                &timesteps,
                prompt_tokens.as_ref(),
                image_format,
                &cancel_flag,
                writer,
            )
        } else {
            run_gpu_pipeline(
                loaded,
                #[cfg(any(feature = "cuda", feature = "metal"))]
                &self.shared_flux2_vae,
                &invoke,
                &devices,
                &target_devs,
                self.node_state.ulysses_runtime(),
                vram_budget_bytes,
                vram_cap_bytes,
                target_arch,
                target_arch_explicit,
                sidecar_override.as_deref(),
                &params,
                &flux2_extras,
                &sdxl_extras,
                &qwen2_extras,
                &flux3_klein_extras,
                &krea2_extras,
                &moss_image_extras,
                &fibo2_extras,
                &ideogram46_extras,
                &anima_extras,
                &hidream_o1_extras,
                &hunyuan_image_3_extras,
                h3_image_req.as_ref(),
                ph3_image_req.as_ref(),
                &llm_client_cfg,
                Some(llm_cache),
                precomputed_hidden_states.as_deref(),
                Arc::clone(&cancel_flag),
                writer,
            )
        };

        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);

        let outcome = match exec_result {
            Ok(out) => out,
            Err(err) => {
                return invoke_error_to_frame(
                    err,
                    invoke.request_id,
                    &variant_name,
                    block_count,
                    verified_peak_vram,
                    t0,
                );
            }
        };

        if outcome.cancelled {
            return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
        }
        if let Some(rewritten) = outcome.rewritten_prompt {
            params.prompt = rewritten;
        }

        // Write generated WebP/PNG artifacts into `<spool>/image-{i}` and canonical `result.canonical`
        // matching TensorD's exact `device_executor::read_result` + `bind` + `runs::read::rewrite_assets` contract.
        Ok(finalize_spool_result(
            write_invoke_outputs_with_format(
                &invoke,
                &output_schema,
                &variant_name,
                &params,
                &outcome.images,
                image_format,
            ),
            &invoke,
            outcome.peak_vram_bytes.max(verified_peak_vram),
            !cpu_smoke_mode && !devices.is_empty(),
            t0,
        ))
        })();
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        if let Some(ref mut guard) = varena_req_guard
            && result.as_ref().is_ok_and(|frame| {
                frame.ok
                    && frame
                        .outcome
                        .as_ref()
                        .is_some_and(|o| o.terminal == "succeeded" || o.terminal == "completed")
            })
        {
            guard.mark_completed();
        }
        if let Ok(ref mut frame) = result
            && let Some(reason) = frame_cuda_poisoned_reason(frame)
        {
            frame.quiescent = false;
            if frame.poisoned.is_empty() {
                frame.poisoned = reason.clone();
            }
            if let Some(ref mut outcome) = frame.outcome {
                outcome.code = CUDA_CONTEXT_POISONED_CODE.into();
            }
            self.poison_cuda_context(&reason);
        }
        result
    }

    #[cfg(test)]
    fn resolve_output_schema(&self, entrypoint: &str) -> OutputSchema {
        Self::resolve_output_schema_for(self.package_interface.as_ref(), entrypoint)
    }

    /// Inspect a `cozy.package.interface/1` document to determine whether `entrypoint`'s
    /// declared result field is a single asset (`image`) or list (`images`).
    fn resolve_output_schema_for(doc: Option<&Value>, entrypoint: &str) -> OutputSchema {
        let Some(doc) = doc else {
            return OutputSchema::List("images".into());
        };
        let Some(entries) = doc.get("entrypoints").and_then(Value::as_array) else {
            return OutputSchema::List("images".into());
        };
        let Some(entry) = entries
            .iter()
            .find(|e| e.get("name").and_then(Value::as_str) == Some(entrypoint))
        else {
            return OutputSchema::List("images".into());
        };
        let Some(fields) = entry
            .get("result")
            .and_then(|r| r.get("fields"))
            .and_then(Value::as_array)
        else {
            return OutputSchema::List("images".into());
        };
        for field in fields {
            let Some(name) = field.get("name").and_then(Value::as_str) else {
                continue;
            };
            let Some(ty) = field.get("type") else {
                continue;
            };
            let unwrapped = unwrap_optional_schema(ty);
            if unwrapped.get("asset").is_some() {
                return OutputSchema::Single(name.to_owned());
            }
            if unwrapped
                .get("list")
                .is_some_and(|el| unwrap_optional_schema(el).get("asset").is_some())
            {
                return OutputSchema::List(name.to_owned());
            }
        }
        OutputSchema::List("images".into())
    }

    /// Opportunistically update `self.config.target_arch` from the live CUDA device when
    /// `--arch` was not explicitly passed and we are not in CPU smoke mode. Never fails `Start`
    /// or `Load` on hosts without a GPU; `probe_cuda_runtime_ready` performs the authoritative
    /// live SM query before every GPU invoke.
    fn refresh_live_target_arch(&mut self) {
        #[cfg(feature = "cuda")]
        if !self.config.cpu_smoke_mode
            && !self.config.target_arch_explicit
            && !self.devices.trim().is_empty()
        {
            let device_ordinal = parse_first_cuda_device(&self.devices);
            if let Ok(sm_code) =
                strassen::internal::cuda_ffi::CudaBlockGraphRuntime::query_device_sm_code(device_ordinal)
                && let Ok(live_arch) =
                    resolve_live_sm_arch(sm_code, self.config.target_arch, false)
            {
                self.config.target_arch = live_arch;
            }
        }
    }

    /// Recompute `(self.vram_cap_bytes, self.vram_budget_bytes)` from explicit CLI/Start caps
    /// and (when live CUDA is active) the physical GPU's total memory (`cuDeviceTotalMem_v2`).
    fn refresh_live_vram_policy(&mut self) {
        let live_total = self.query_live_device_total_mem();
        let (cap, budget) = resolve_vram_policy(
            self.config.explicit_vram_cap_bytes,
            self.start_gpu_memory_limit,
            &self.start_display_limit,
            live_total,
            self.config.default_vram_bytes,
        );
        self.vram_cap_bytes = cap;
        self.vram_budget_bytes = budget;
    }

    fn query_live_device_total_mem(&self) -> Option<u64> {
        #[cfg(feature = "cuda")]
        if !self.config.cpu_smoke_mode && !self.devices.trim().is_empty() {
            let device_ordinal = parse_first_cuda_device(&self.devices);
            if let Ok(total) =
                strassen::internal::cuda_ffi::CudaBlockGraphRuntime::query_device_total_mem(device_ordinal)
                && total > 0
            {
                return Some(total);
            }
        }
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if !self.config.cpu_smoke_mode
            && let Ok(pool) = varena::metal::MetalBufferPool::system_default(None)
        {
            let total = pool.recommended_max_working_set_bytes() as u64;
            if total > 0 {
                return Some(total);
            }
        }
        None
    }
}

fn llm_construction_name(
    snapshot: &Path,
    component: Option<&str>,
    weights_fingerprint: Option<&str>,
) -> String {
    if let Some(fp) = weights_fingerprint {
        crate::llm_client::llm_construction_key_for_weights(fp, component)
    } else {
        crate::llm_client::llm_construction_key(snapshot, component)
    }
}

/// Construct the exact [`LlmHiddenStateQuery`] for an arriving invoke BEFORE acquiring `dit_gpu`
/// so pipelined `PreEncodeText` overlap can run on an idle peer/dedicated TE GPU while `R_i`
/// finishes denoising.
///
/// Returns `None` whenever pre-encoding cannot deterministically match the consumer's exact query
/// (e.g. prompt upsamplers enabled, multimodal reference media requiring decode/resize, explicit
/// precomputed `.safetensors` override, or non-LLM model families).
fn build_opportunistic_pre_encode_query(
    loaded: &LoadedConstruction,
    prepared: Option<&PreparedCall>,
    invoke_entrypoint: &str,
    construction_application: &str,
) -> Option<LlmHiddenStateQuery> {
    let prep = prepared?;
    if prep.precomputed_hidden_states.is_some() {
        return None;
    }
    match loaded.family() {
        ModelFamily::Flux2 => {
            let profile = Flux2EncoderProfile::from_variant_name(&loaded.variant_name());
            let effective_prompt = crate::flux2_app::resolve_flux2_effective_prompt(
                &prep.params.prompt,
                &prep.flux2_extras,
            );
            Some(LlmHiddenStateQuery::flux2(&effective_prompt, profile))
        }
        ModelFamily::QwenImage2 => {
            if !prep.qwen_image_2_extras.reference_images.is_empty()
                || prep.qwen_image_2_extras.prompt_upsampling
            {
                return None;
            }
            let effective_prompt = format_qwen_image_2_effective_prompt(
                &prep.params.prompt,
                &prep.qwen_image_2_extras,
            );
            Some(LlmHiddenStateQuery::qwen_image_2(
                &effective_prompt,
                Vec::new(),
                prep.qwen_image_2_extras.drop_idx,
                None,
            ))
        }
        ModelFamily::MinimaxH3Image => {
            let req = prep.minimax_h3_image.as_ref()?;
            if req.hidden_states_path.is_some()
                || req.prompt_upsampling
                || !req.references.is_empty()
            {
                return None;
            }
            Some(LlmHiddenStateQuery::minimax_h3_image_qwen3_vl(
                &req.prompt,
                Vec::new(),
                None,
            ))
        }
        ModelFamily::MinimaxH3 => {
            if prep.orbit.is_some()
                || prep.minimax_h3_upscale.is_some()
                || is_orbit_request(construction_application, invoke_entrypoint, &json!({}))
                || is_minimax_h3_upscale_entrypoint(invoke_entrypoint)
            {
                return None;
            }
            let req = prep.minimax_h3.as_ref()?;
            if req.precomputed_hidden_states.is_some()
                || req.qwen3vl_mode() != Qwen3VlMode::T2va
                || !req.references.is_empty()
            {
                return None;
            }
            Some(LlmHiddenStateQuery::minimax_h3_qwen3_vl(
                &req.effective_prompt,
                Qwen3VlMode::T2va,
                Vec::new(),
                None,
            ))
        }
        ModelFamily::Ideogram46 => {
            if prep.ideogram46_extras.hidden_states_path.is_some()
                || prep.ideogram46_extras.magic_prompt
            {
                return None;
            }
            let has_references = !prep.ideogram46_extras.references.is_empty();
            Some(LlmHiddenStateQuery::ideogram_4_6(
                &prep.params.prompt,
                has_references,
                None,
            ))
        }
        ModelFamily::Flux3Klein => {
            if prep.flux3_klein_extras.hidden_states_path.is_some()
                || prep.flux3_klein_extras.prompt_upsampling
            {
                return None;
            }
            Some(LlmHiddenStateQuery::flux3_klein_qwen3_vl(
                &prep.params.prompt,
                None,
            ))
        }
        ModelFamily::PH3Image => {
            let req = prep.p_h3_image.as_ref()?;
            if req.hidden_states_path.is_some()
                || !req.references.is_empty()
                || req.prompt_upsampling
            {
                return None;
            }
            Some(LlmHiddenStateQuery::p_h3_image_qwen3_vl(
                &req.prompt,
                Vec::new(),
                None,
            ))
        }
        ModelFamily::Krea2 => {
            if prep.krea2_extras.hidden_states_path.is_some()
                || !prep.krea2_extras.reference_images.is_empty()
                || prep.krea2_extras.control_image.is_some()
                || prep.krea2_extras.init_image.is_some()
            {
                return None;
            }
            Some(LlmHiddenStateQuery::krea2_qwen3_vl_with_pictures(
                &prep.params.prompt,
                Vec::new(),
                false,
                None,
            ))
        }
        _ => None,
    }
}

fn resolve_llm_client_config(
    base: &LlmClientConfig,
    devices: &str,
    family: ModelFamily,
    text_encoder_binding: Option<&(PathBuf, Option<PathBuf>, String)>,
    text_encoder_weights_fingerprint: Option<&str>,
) -> LlmClientConfig {
    let mut cfg = base.clone();
    if cfg.devices.is_empty() && !devices.trim().is_empty() {
        cfg.devices = format!("cuda:{}", parse_first_cuda_device(devices));
    }
    if matches!(
        family,
        ModelFamily::MinimaxH3
            | ModelFamily::MinimaxH3Image
            | ModelFamily::PH3Image
            | ModelFamily::Flux2
            | ModelFamily::Flux3Klein
            | ModelFamily::QwenImage2
            | ModelFamily::Krea2
            | ModelFamily::MossImage
            | ModelFamily::Fibo2
            | ModelFamily::Ideogram46
            | ModelFamily::Anima
            | ModelFamily::Ltx25
            | ModelFamily::Kandinsky6
            | ModelFamily::HyNomas
    ) && let Some((snapshot, store, component)) = text_encoder_binding
    {
        let mut effective_fp: Option<&str> = None;
        if cfg.model_snapshot.is_none() {
            cfg.model_snapshot = Some(snapshot.clone());
            if cfg.model_store.is_none() {
                cfg.model_store = store.clone();
            }
            if cfg.model_component.is_none() {
                cfg.model_component = Some(component.clone());
            }
            if cfg.model_component.as_deref() == Some(component.as_str()) {
                effective_fp = text_encoder_weights_fingerprint;
            }
        } else if cfg.model_snapshot.as_ref() == Some(snapshot) {
            if cfg.model_component.is_none() {
                cfg.model_component = Some(component.clone());
            }
            if cfg.model_component.as_deref() == Some(component.as_str()) {
                effective_fp = text_encoder_weights_fingerprint;
            }
        }
        if cfg.weights_fingerprint.is_none() {
            cfg.weights_fingerprint = effective_fp.map(str::to_owned);
        }
        if (cfg.construction.is_empty() || cfg.construction == "default")
            && let Some(ref eff_snap) = cfg.model_snapshot
        {
            cfg.construction = llm_construction_name(
                eff_snap,
                cfg.model_component.as_deref(),
                cfg.weights_fingerprint.as_deref(),
            );
        }
    }
    cfg
}

fn unwrap_optional_schema(schema: &Value) -> &Value {
    let is_null = |v: &Value| v.as_str() == Some("null");
    match schema.get("union").and_then(Value::as_array).map(Vec::as_slice) {
        Some([a, b]) if is_null(a) != is_null(b) => {
            if is_null(a) {
                b
            } else {
                a
            }
        }
        _ => schema,
    }
}

enum InvokeError {
    Io(io::Error),
    Cancelled,
    #[cfg_attr(all(feature = "metal", not(feature = "cuda")), allow(dead_code))]
    CudaUnavailable(String),
    Categorized {
        code: &'static str,
        message: String,
    },
    ExecutionFailed(String),
}

fn map_strassen_invoke_err(err: Error) -> InvokeError {
    // Reserve `InvokeError::Io` strictly for outer IPC socket writer failures so clients always
    // receive an explicit error frame instead of raw EOF when an internal call hits an I/O error.
    match err {
        Error::Cancelled => InvokeError::Cancelled,
        Error::OutOfMemory(_) => InvokeError::Categorized {
            code: "device_out_of_memory",
            message: err.to_string(),
        },
        Error::TextEncoder(_) => InvokeError::Categorized {
            code: "text_encoder_failed",
            message: err.to_string(),
        },
        Error::Media(_) => InvokeError::Categorized {
            code: "media_failed",
            message: err.to_string(),
        },
        Error::Store(tensorfs::store::Error::Absent(_)) => InvokeError::Categorized {
            code: "missing_weights",
            message: err.to_string(),
        },
        Error::Weights(ref msg)
            if msg.contains("not downloaded locally") || msg.contains("missing weight") =>
        {
            InvokeError::Categorized {
                code: "missing_weights",
                message: err.to_string(),
            }
        }
        other => {
            let message = other.to_string();
            if is_sticky_cuda_fault(&message) {
                InvokeError::Categorized {
                    code: CUDA_CONTEXT_POISONED_CODE,
                    message,
                }
            } else {
                InvokeError::ExecutionFailed(message)
            }
        }
    }
}

fn invoke_error_to_frame(
    err: InvokeError,
    request_id: String,
    variant_name: &str,
    block_count: usize,
    verified_peak_vram: u64,
    t0: Instant,
) -> io::Result<Frame> {
    match err {
        InvokeError::Io(io_err) => Err(io_err),
        InvokeError::Cancelled => Ok(cancelled_invoke_frame(&request_id, t0)),
        InvokeError::CudaUnavailable(detail) => Ok(Frame {
            reply: "invoke".into(),
            ok: true,
            request_id,
            quiescent: true,
            outcome: Some(Outcome {
                terminal: "refused".into(),
                origin: "runtime".into(),
                code: "cuda_kernels_unavailable".into(),
                message: detail,
                traceback: String::new(),
            }),
            metrics: Some(Metrics {
                handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                peak_vram_bytes: Some(verified_peak_vram as i64),
                ..Default::default()
            }),
            ..Frame::default()
        }),
        InvokeError::Categorized { code, message } => {
            let formatted = format!("{variant_name} ({block_count} blocks) execution failed: {message}");
            let is_poisoned = code == CUDA_CONTEXT_POISONED_CODE;
            Ok(Frame {
                reply: "invoke".into(),
                ok: true,
                request_id,
                quiescent: !is_poisoned,
                poisoned: if is_poisoned {
                    formatted.clone()
                } else {
                    String::new()
                },
                outcome: Some(Outcome {
                    terminal: "failed".into(),
                    origin: "runtime".into(),
                    code: code.into(),
                    message: formatted,
                    traceback: String::new(),
                }),
                metrics: Some(Metrics {
                    handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                    ..Default::default()
                }),
                ..Frame::default()
            })
        }
        InvokeError::ExecutionFailed(msg) => {
            let is_poisoned = is_sticky_cuda_fault(&msg);
            let code = if is_poisoned {
                CUDA_CONTEXT_POISONED_CODE
            } else {
                "execution_failed"
            };
            let formatted = format!("{variant_name} ({block_count} blocks) execution failed: {msg}");
            Ok(Frame {
                reply: "invoke".into(),
                ok: true,
                request_id,
                quiescent: !is_poisoned,
                poisoned: if is_poisoned {
                    formatted.clone()
                } else {
                    String::new()
                },
                outcome: Some(Outcome {
                    terminal: "failed".into(),
                    origin: "runtime".into(),
                    code: code.into(),
                    message: formatted,
                    traceback: String::new(),
                }),
                metrics: Some(Metrics {
                    handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                    ..Default::default()
                }),
                ..Frame::default()
            })
        }
    }
}

fn finalize_spool_result(
    res: io::Result<(ResultRef, Vec<Output>)>,
    invoke: &executor_api::Invoke,
    peak_vram_bytes: u64,
    used_gpu: bool,
    t0: Instant,
) -> Frame {
    match res {
        Ok((result_ref, outputs)) => Frame {
            reply: "invoke".into(),
            ok: true,
            request_id: invoke.request_id.clone(),
            quiescent: true,
            outcome: Some(Outcome {
                terminal: "succeeded".into(),
                origin: String::new(),
                code: String::new(),
                message: String::new(),
                traceback: String::new(),
            }),
            result_ref: Some(result_ref),
            outputs,
            max_output_bytes: (invoke.max_output_bytes > 0).then_some(invoke.max_output_bytes),
            metrics: Some(Metrics {
                handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                peak_vram_bytes: Some(peak_vram_bytes as i64),
                gpu_count: Some(u32::from(used_gpu)),
                ..Default::default()
            }),
            ..Frame::default()
        },
        Err(err) => Frame {
            reply: "invoke".into(),
            ok: true,
            request_id: invoke.request_id.clone(),
            quiescent: true,
            outcome: Some(Outcome {
                terminal: "failed".into(),
                origin: "runtime".into(),
                code: "output_write_failed".into(),
                message: err.to_string(),
                traceback: String::new(),
            }),
            metrics: Some(Metrics {
                handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                ..Default::default()
            }),
            ..Frame::default()
        },
    }
}

/// Map a live CUDA compute capability (`major * 10 + minor`) to an [`SmArch`].
///
/// When `arch_explicit` is `false` (the default when `--arch` was omitted), the live GPU's SM
/// architecture is ALWAYS selected (80/86/89/90/100/103/120/121 -> [`SmArch`]). When
/// `arch_explicit` is `true`, the explicit `--arch` is honored and a warning is logged if it
/// differs from the live device's compute capability.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn resolve_live_sm_arch(
    live_sm_code: u32,
    configured_arch: SmArch,
    arch_explicit: bool,
) -> std::result::Result<SmArch, String> {
    let detected = SmArch::from_sm_code(live_sm_code);
    if arch_explicit {
        match detected {
            Some(live_arch) if live_arch != configured_arch => {
                tracing::warn!(
                    explicit_arch = ?configured_arch,
                    live_sm_code,
                    live_arch = ?live_arch,
                    "explicit --arch differs from live CUDA device compute capability; honoring explicit --arch"
                );
            }
            None => {
                tracing::warn!(
                    explicit_arch = ?configured_arch,
                    live_sm_code,
                    "live CUDA device sm_{live_sm_code} is not in SmArch enum; honoring explicit --arch"
                );
            }
            Some(_) => {}
        }
        return Ok(configured_arch);
    }
    detected.ok_or_else(|| {
        format!(
            "unsupported live CUDA compute capability sm_{live_sm_code}; supported targets: sm80, sm86, sm89, sm90, sm100, sm103, sm120, sm121 (or pass explicit --arch)"
        )
    })
}

/// Construct a live GPU [`strassen::engine::Engine`] for the compiled backend (`cuda` or `metal`).
#[cfg(any(feature = "cuda", feature = "metal"))]
pub(crate) fn build_gpu_engine(
    device: i32,
    sidecar_path: &Path,
    vram_cap_bytes: Option<u64>,
) -> Result<Arc<strassen::engine::Engine>> {
    let mut cfg = strassen::engine::EngineConfig::new()
        .with_device(device)
        .with_shared_gpu(strassen::engine::default_shared_gpu())
        .with_optional_vram_budget_bytes(vram_cap_bytes);
    if !sidecar_path.as_os_str().is_empty() {
        cfg = cfg.with_sidecar_path(sidecar_path);
    }
    #[cfg(feature = "cuda")]
    {
        strassen::engine::Engine::cuda(cfg)
    }
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        strassen::engine::Engine::metal(cfg)
    }
}

/// Reclaim idle GPU VMM pages on CUDA (no-op on Apple Silicon Metal unified memory).
#[cfg(any(feature = "cuda", feature = "metal"))]
pub(crate) fn reclaim_gpu_idle(device: i32) {
    #[cfg(feature = "cuda")]
    {
        strassen::internal::cuda_ffi::release_loaded_cudnn_scratch(device);
        let _ = strassen::internal::alloc::reclaim_idle(device, true);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = device;
    }
}

/// Base runtime VRAM (allocator pool + 1024×1024 conv2d/GroupNorm feature maps +
/// cuDNN workspace) held by a co-resident `Flux2Vae` engine
/// in `fibo2_app.rs`, `flux2_app.rs`, `flux3_klein_app.rs`, `ideogram_4_6_app.rs`.
const NON_VMM_FLUX2_VAE_RUNTIME_BASE_BYTES: u64 = 1536 * 1024 * 1024;
/// Cap on resolution-scaled non-VMM `Flux2Vae` runtime buffer overhead.
const NON_VMM_FLUX2_VAE_RUNTIME_MAX_BYTES: u64 = 3 * 1024 * 1024 * 1024;
/// Additional non-VMM VAE encoder feature-map / cuDNN workspace retained when encoding reference
/// images on the same non-VMM `Flux2Vae` engine.
const NON_VMM_FLUX2_VAE_REF_ENCODE_BYTES: u64 = 512 * 1024 * 1024;
/// Minimum extra VRAM reserved when an invoke carries reference-image tokens
/// (`reference_tokens > 0`) to account for doubled/multiplied sequence activations, FlashAttention
/// LSE scratch, persistent `StepGraph` fixed-VA staging / `cuGraph` mempool growth, and reference
/// latent / CFG working buffers.
const REF_EDIT_MIN_EXTRA_VRAM_BYTES: u64 = 5 * 1024 * 1024 * 1024;

/// Estimate DiT reference token count contributed by `ref_image_count` reference images at
/// `(width, height)` using the standard 16 px latent patch stride (`(width/16)*(height/16)` per
/// reference image, e.g. 4,096 tokens per 1024×1024 reference image).
fn estimate_reference_tokens(width: u32, height: u32, ref_image_count: u32) -> u32 {
    if ref_image_count == 0 {
        return 0;
    }
    let per_ref_tokens = (width / 16).max(1).saturating_mul((height / 16).max(1));
    ref_image_count.saturating_mul(per_ref_tokens)
}

/// Whether a model family's GPU runner uses VMM weight paging and can cleanly demote GPU weights
/// to warm host RAM (`Map(Level::Ram)`) without stranding non-VMM GPU buffers.
///
/// Utility runners (`BiRefNet`, `UpscaleDat2`, `FaceIdentity`) drop to `Cold` on demotion
/// rather than staging host-RAM demotion snapshots.
fn family_supports_host_ram_demotion(family: ModelFamily) -> bool {
    !matches!(
        family,
        ModelFamily::BiRefNet | ModelFamily::UpscaleDat2 | ModelFamily::FaceIdentity
    )
}

/// For high-resolution image defaults (`frames <= 1` and `width * height > 1024 * 1024`, e.g. 4 MP
/// or 2 MP), return the corresponding 1 MP (`1024x1024`) fallback geometry preserving `text_tokens`
/// so ultra-tight VRAM budgets can still verify a 1 MP streaming schedule. Never fires for video
/// geometries (`frames > 1`) or `<= 1 MP` defaults (e.g. `RelayVsr` 512x512, `Fibo2` 1024x1024).
fn fallback_1mp_image_geometry(geom: &DenoiseGeometry) -> Option<DenoiseGeometry> {
    if geom.frames > 1 {
        return None;
    }
    let pixels = u64::from(geom.width).saturating_mul(u64::from(geom.height));
    if pixels <= 1024 * 1024 {
        return None;
    }
    Some(DenoiseGeometry::image(1024, 1024).with_text_tokens(geom.text_tokens))
}

/// Canonical default `DenoiseGeometry` matching each model family's default output resolution in
/// `parse_generation_params` (used by `on_load` VMM budget / schedule verification and idle
/// `non_vmm_vae_vram_overhead_bytes` accounting).
fn default_denoise_geometry_for_family(family: ModelFamily) -> DenoiseGeometry {
    match family {
        ModelFamily::MinimaxH3 => DenoiseGeometry::video(
            minimax_h3::H3_DEFAULT_WIDTH,
            minimax_h3::H3_DEFAULT_HEIGHT,
            minimax_h3::H3_MIN_FRAMES,
        ),
        ModelFamily::Ltx25 => DenoiseGeometry::video(1280, 704, 121),
        ModelFamily::HyNomas => DenoiseGeometry::video(
            hy_nomas::HY_NOMAS_DEFAULT_WIDTH,
            hy_nomas::HY_NOMAS_DEFAULT_HEIGHT,
            hy_nomas::HY_NOMAS_DEFAULT_FRAMES,
        ),
        ModelFamily::Kandinsky6 => DenoiseGeometry::video(
            kandinsky_6::KANDINSKY6_DEFAULT_WIDTH,
            kandinsky_6::KANDINSKY6_DEFAULT_HEIGHT,
            kandinsky_6::KANDINSKY6_DEFAULT_FRAMES,
        ),
        ModelFamily::MinimaxH3Image | ModelFamily::PH3Image => {
            DenoiseGeometry::image(2048, 2048).with_text_tokens(128)
        }
        ModelFamily::QwenImage2 => DenoiseGeometry::image(2048, 2048).with_text_tokens(512),
        ModelFamily::Flux2
        | ModelFamily::Flux3Klein
        | ModelFamily::Krea2
        | ModelFamily::Ideogram46
        | ModelFamily::Sdxl => DenoiseGeometry::image(2048, 2048),
        ModelFamily::MossImage => DenoiseGeometry::image(1440, 1440),
        ModelFamily::RelayVsr => DenoiseGeometry::image(512, 512).with_text_tokens(0),
        _ => DenoiseGeometry::image_1024(),
    }
}

fn uses_non_vmm_shared_flux2_vae(family: ModelFamily) -> bool {
    matches!(
        family,
        ModelFamily::Fibo2
            | ModelFamily::Flux2
            | ModelFamily::Flux3Klein
            | ModelFamily::Ideogram46
    )
}

/// Co-resident VAE VRAM overhead for a construction (bundled `"vae"` weights when inside
/// the primary checkpoint manifest + `shared_flux2_vae` runtime pool/activations/cuDNN
/// workspace).
fn non_vmm_vae_vram_overhead_bytes(
    family: ModelFamily,
    has_vae: bool,
    bundled_vae_weight_bytes: u64,
    geom: Option<&DenoiseGeometry>,
) -> u64 {
    if !has_vae {
        return 0;
    }
    let mut extra = bundled_vae_weight_bytes;
    if uses_non_vmm_shared_flux2_vae(family) {
        let default_geom = default_denoise_geometry_for_family(family);
        let pixels = geom.map_or_else(
            || {
                u64::from(default_geom.width.max(1))
                    .saturating_mul(u64::from(default_geom.height.max(1)))
            },
            |g| u64::from(g.width.max(1)).saturating_mul(u64::from(g.height.max(1))),
        );
        let area_scale = pixels.div_ceil(1024 * 1024).clamp(1, 3);
        let runtime = NON_VMM_FLUX2_VAE_RUNTIME_BASE_BYTES
            .saturating_mul(area_scale)
            .min(NON_VMM_FLUX2_VAE_RUNTIME_MAX_BYTES);
        extra = extra.saturating_add(runtime);
        if geom.is_some_and(|g| g.reference_tokens > 0) {
            extra = extra.saturating_add(NON_VMM_FLUX2_VAE_REF_ENCODE_BYTES);
        }
    } else if family == ModelFamily::QwenImage2 {
        // `QwenImage21Vae` defaults to 4.0 MP (`2048x2048`) untiled decode (~4 GiB activation /
        // workspace peak), scaling proportionally per megapixel (1 GiB at 1 MP .. 4 GiB at 4 MP).
        let pixels = geom.map_or(2048u64 * 2048, |g| {
            u64::from(g.width.max(1)).saturating_mul(u64::from(g.height.max(1)))
        });
        let area_scale = pixels.div_ceil(1024 * 1024).clamp(1, 4);
        extra = extra.saturating_add((1024u64 * 1024 * 1024).saturating_mul(area_scale));
    }
    extra
}

/// Additional peak VRAM delta above `on_load`'s T2I `default_activation_bytes` when an incoming
/// invoke carries reference-image tokens (`reference_tokens > 0`) or larger resolution/batch.
fn request_geometry_peak_delta_bytes(
    default_act_bytes: u64,
    request_act_bytes: u64,
    geom: &DenoiseGeometry,
) -> u64 {
    let act_delta = request_act_bytes.saturating_sub(default_act_bytes);
    if geom.reference_tokens > 0 {
        act_delta
            .saturating_mul(6)
            .max(REF_EDIT_MIN_EXTRA_VRAM_BYTES)
    } else {
        act_delta.saturating_mul(2)
    }
}

/// Safety headroom reserved above an incoming model's verified peak VRAM for CUDA driver
/// workspaces, cuBLAS/cuDNN scratch, and allocator fragmentation: 10% of peak, clamped to
/// `[2 GiB, 8 GiB]`.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
const VRAM_SAFETY_HEADROOM_MIN_BYTES: u64 = 2 * 1024 * 1024 * 1024;
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
const VRAM_SAFETY_HEADROOM_MAX_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Minimum GPU driver/context overhead subtracted from `total_vram_bytes` when capping demanded
/// free headroom so streaming models on tight GPUs never demand `>= total_vram_bytes`.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
pub(crate) const MIN_DRIVER_OVERHEAD_BYTES: u64 = 1024 * 1024 * 1024;

/// Tiny utility models (`< 2 GiB` peak, e.g. BiRefNet ~512 MiB or Upscale-DAT2 ~100 MiB) use a
/// proportional `[256 MiB, 512 MiB]` safety headroom instead of the `[2 GiB, 8 GiB]` DiT floor so
/// they don't trigger unnecessary eviction of warm sibling DiTs or TEs when VRAM still has room.
const TINY_MODEL_PEAK_THRESHOLD_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const TINY_MODEL_SAFETY_HEADROOM_MIN_BYTES: u64 = 256 * 1024 * 1024;
const TINY_MODEL_SAFETY_HEADROOM_MAX_BYTES: u64 = 512 * 1024 * 1024;

#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
fn vram_safety_headroom_bytes(model_peak_bytes: u64) -> u64 {
    if model_peak_bytes > 0 && model_peak_bytes < TINY_MODEL_PEAK_THRESHOLD_BYTES {
        return (model_peak_bytes / 2).clamp(
            TINY_MODEL_SAFETY_HEADROOM_MIN_BYTES,
            TINY_MODEL_SAFETY_HEADROOM_MAX_BYTES,
        );
    }
    (model_peak_bytes / 10).clamp(
        VRAM_SAFETY_HEADROOM_MIN_BYTES,
        VRAM_SAFETY_HEADROOM_MAX_BYTES,
    )
}

/// Decide whether a single-GPU invoke can safely preserve an opportunistically offloaded peer TE
/// on the target GPU (draining in-flight TE RPCs and holding a reclaim reservation without
/// unloading `cozy-llama`) because live observed free VRAM already satisfies the invoke's required
/// headroom. Multi-GPU gangs and unknown-footprint invokes always eagerly reclaim.
fn can_preserve_opportunistic_te_for_invoke(
    is_gang: bool,
    verified_peak_vram: u64,
    weight_bytes: u64,
    incoming_already_on_gpu: bool,
    live_free_vram: Option<u64>,
    total_vram_bytes: u64,
) -> bool {
    if is_gang {
        return false;
    }
    let Some(live_free) = live_free_vram else {
        return false;
    };
    let model_peak = if verified_peak_vram > 0 {
        verified_peak_vram
    } else {
        weight_bytes
    };
    if model_peak == 0 && !incoming_already_on_gpu {
        return false;
    }
    let required = required_vram_headroom_bytes(
        verified_peak_vram,
        weight_bytes,
        incoming_already_on_gpu,
        total_vram_bytes,
    );
    live_free >= required
}

/// Compute required live free VRAM headroom (bytes) before invoking a construction across ALL GPU
/// sizes (zero GPU-size magic gates or per-family hardcoded tables):
/// - Uses `verified_peak_vram` directly whenever `verified_peak_vram > 0` (preserving streaming
///   schedules on tight GPUs rather than overriding with full checkpoint `weight_bytes`), falling
///   back to `weight_bytes` only for non-DiT models without a verified schedule.
/// - Cold or host-RAM construction: `model_peak + safety_headroom`.
/// - Already resident on GPU: dynamic activation/workspace portion
///   `(model_peak - min(weight_bytes, model_peak)) + safety_headroom`.
/// - Caps the final target at `total_vram_bytes - MIN_DRIVER_OVERHEAD_BYTES` when `total_vram_bytes > 0`.
/// Same as [`required_vram_headroom_bytes`], deducting only the actual live `resident_weight_bytes`
/// currently mapped on GPU when `incoming_already_on_gpu == true` so a VMM model whose weight
/// pages were previously evicted (e.g. by pre-LLM Tier-3 reclaim or `varena` cooperative reclaim)
/// still demands weight-reload headroom before invoke.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
fn required_vram_headroom_for_resident_bytes(
    verified_peak_vram: u64,
    weight_bytes: u64,
    resident_weight_bytes: u64,
    incoming_already_on_gpu: bool,
    total_vram_bytes: u64,
) -> u64 {
    let model_peak = if verified_peak_vram > 0 {
        verified_peak_vram
    } else {
        weight_bytes
    };
    let safety = vram_safety_headroom_bytes(model_peak);
    let raw = if incoming_already_on_gpu {
        let resident_weights = resident_weight_bytes.min(weight_bytes).min(model_peak);
        model_peak
            .saturating_sub(resident_weights)
            .saturating_add(safety)
    } else {
        model_peak.saturating_add(safety)
    };
    if total_vram_bytes > 0 {
        raw.min(total_vram_bytes.saturating_sub(MIN_DRIVER_OVERHEAD_BYTES))
    } else {
        raw
    }
}

#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
fn required_vram_headroom_bytes(
    verified_peak_vram: u64,
    weight_bytes: u64,
    incoming_already_on_gpu: bool,
    total_vram_bytes: u64,
) -> u64 {
    required_vram_headroom_for_resident_bytes(
        verified_peak_vram,
        weight_bytes,
        weight_bytes,
        incoming_already_on_gpu,
        total_vram_bytes,
    )
}

/// Align effective GPU capacity across `GpuDeviceContext` and `required_vram_headroom_bytes` so
/// explicit `--vram-gib` (`vram_cap_bytes`) caps never diverge from physical `cuMemGetInfo_v2`.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
fn effective_gpu_capacity_bytes(
    physical_total_bytes: u64,
    vram_cap_bytes: Option<u64>,
    fallback_budget_bytes: u64,
) -> u64 {
    match vram_cap_bytes.filter(|&cap| cap > 0) {
        Some(cap) if physical_total_bytes > 0 => physical_total_bytes.min(cap),
        Some(cap) => cap,
        None if physical_total_bytes > 0 => physical_total_bytes,
        None => fallback_budget_bytes,
    }
}

/// Lean runtime safety margin reserved for post-TE co-residency evaluation (`5%` of actual
/// DiT+VAE+activation peak, clamped to `[512 MiB, 1 GiB]`).
///
/// Much leaner than cold-admission's `[2 GiB, 8 GiB]` margin because `verified_peak_vram` already
/// covers DiT weights + activations + base companions (VAE/connectors) and `cozy-llama`'s NVML/RPC
/// footprint already covers its own CUDA context, KV cache, and workspace — allowing e.g.
/// `P-H3-Image` (19 GB DiT + 1.1 GB VAE) + `Qwen3-VL-4B` (4.6 GB TE) to remain co-resident on
/// 32 GB RTX 5090 while still reclaiming cleanly on tight 24 GB GPUs.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
const POST_TE_SAFETY_HEADROOM_MIN_BYTES: u64 = 512 * 1024 * 1024;
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
const POST_TE_SAFETY_HEADROOM_MAX_BYTES: u64 = 1024 * 1024 * 1024;

/// Compute the post-text-encode VRAM headroom target (actual DiT+VAE+activation peak + lean
/// `[512 MiB, 1 GiB]` runtime margin, capped at `total_vram_bytes - MIN_DRIVER_OVERHEAD_BYTES`)
/// used by `LlmClientCheckout::drop` -> `should_reclaim_te_after_encode`.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
pub(crate) fn post_te_required_headroom_bytes(
    verified_peak_vram: u64,
    weight_bytes: u64,
    total_vram_bytes: u64,
) -> u64 {
    let model_peak = if verified_peak_vram > 0 {
        verified_peak_vram
    } else {
        weight_bytes
    };
    if model_peak == 0 {
        return 0;
    }
    let safety = (model_peak / 20).clamp(
        POST_TE_SAFETY_HEADROOM_MIN_BYTES,
        POST_TE_SAFETY_HEADROOM_MAX_BYTES,
    );
    let raw = model_peak.saturating_add(safety);
    if total_vram_bytes > 0 {
        raw.min(total_vram_bytes.saturating_sub(MIN_DRIVER_OVERHEAD_BYTES))
    } else {
        raw
    }
}

/// Decide whether pre-invoke VRAM relief should keep an already-loaded matching `cozy-llama`
/// text encoder resident instead of unloading it right before this invoke encodes its prompt:
/// - Always `false` when `cozy-llama` does not hold the incoming construction's matching TE.
/// - Checks `post_te_required_headroom + te_vram_bytes <= total_vram_bytes - MIN_DRIVER_OVERHEAD_BYTES`
///   for both cold and warm GPU-resident invokes so higher-res/ref-edit geometry that exceeds
///   usable capacity never suppresses TE reclamation.
/// - On a cold invoke (`!incoming_already_on_gpu`), also requires authoritative
///   `te_vram_bytes > 0` and `total_vram_bytes > 0` so an unknown (`0 B`) TE footprint never
///   bypasses pre-invoke VRAM relief on tight GPUs.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
pub(crate) fn should_preserve_matching_te(
    te_matches: bool,
    incoming_already_on_gpu: bool,
    post_te_required_headroom: u64,
    te_vram_bytes: u64,
    total_vram_bytes: u64,
) -> bool {
    if !te_matches {
        return false;
    }
    if total_vram_bytes == 0 {
        return incoming_already_on_gpu;
    }
    if !incoming_already_on_gpu && te_vram_bytes == 0 {
        return false;
    }
    let usable = total_vram_bytes.saturating_sub(MIN_DRIVER_OVERHEAD_BYTES);
    post_te_required_headroom.saturating_add(te_vram_bytes) <= usable
}

/// Compute the post-text-encode VRAM headroom armed on `SharedLlmClientCache`:
/// ALWAYS arms the full un-discounted `full_required` headroom (never the pre-TE
/// `incoming_already_on_gpu`-discounted value), because `cozy-llama` TE allocation can evict
/// `varena` weight pages during prompt encoding; `LlmClientCheckout::drop` then checks both
/// `full_required + te_vram > total_vram - MIN_DRIVER_OVERHEAD_BYTES` and
/// `live_free + incoming_live_vmm_bytes < full_required` so compact DiT + 4B TE still stay
/// co-resident while 24 GB MOSS-Image + 9B TE cleanly reclaims `cozy-llama`.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
fn effective_post_te_headroom_bytes(
    initial_required: u64,
    full_required: u64,
    _invalidated_incoming: bool,
) -> u64 {
    full_required.max(initial_required)
}

/// Resolve the exact physical GPU ordinal(s) owning a construction's warm runner:
/// prefers the runner's live `Engine::device_ordinal()` list, then `WarmRunnerKey::device`, and
/// only falls back to `session_devs[0]` before any runner has been instantiated.
fn construction_target_devices(
    engine_devices: &[i32],
    cached_key_device: Option<i32>,
    session_devs: &[i32],
) -> Vec<i32> {
    if !engine_devices.is_empty() {
        let mut deduped = Vec::with_capacity(engine_devices.len());
        for &dev in engine_devices {
            if !deduped.contains(&dev) {
                deduped.push(dev);
            }
        }
        return deduped;
    }
    if let Some(dev) = cached_key_device {
        return vec![dev];
    }
    session_devs.first().copied().into_iter().collect()
}

/// Resolve the single GPU ordinal owning the `cozy-llama` sidecar so multi-GPU sync never
/// duplicates GPU 0's LLM VRAM onto GPU 1..N-1.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
fn resolve_llm_target_device(
    rpc_device: Option<i32>,
    reclaim_device: i32,
    session_devs: &[i32],
) -> Option<i32> {
    rpc_device
        .filter(|&d| d >= 0)
        .or_else(|| (reclaim_device >= 0).then_some(reclaim_device))
        .or_else(|| session_devs.first().copied())
}

/// Snapshot of an idle sibling construction considered during pre-invoke VRAM pressure relief.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
#[derive(Debug, Clone, PartialEq, Eq)]
struct SiblingVramCandidate {
    name: String,
    last_used_seq: u64,
    residency: Option<WarmResidency>,
    warm_level: Option<Level>,
}

/// Ordered escalation actions planned by [`plan_vram_pressure_evictions`].
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
#[derive(Debug, Clone, PartialEq, Eq)]
enum VramEvictionAction {
    /// Soft-demote an idle GPU sibling to host RAM (`demote_warm_runner_to_ram(false)` +
    /// `reclaim_idle`), preserving pre-packed host-RAM weights for fast PCIe reload.
    DemoteSiblingToRam(String),
    /// Reclaim idle `cozy-llama` VRAM above residual limit.
    ReclaimIdleLlm,
    /// Clear the shared `Flux2Vae` cache.
    ClearSharedFlux2Vae,
    /// Hard-evict (drop) an idle GPU sibling runner completely (`clear_warm_runner(false)` +
    /// `reclaim_idle`) when soft demotion did not free sufficient VRAM.
    HardEvictSibling(String),
}

/// Build a deterministic, LRU-ordered VRAM-pressure relief plan when
/// `free_vram_bytes < required_headroom_bytes`.
///
/// Only siblings currently resident on GPU are scheduled for demotion or hard-eviction; pure
/// `WarmResidency::HostRam` siblings hold 0 GPU VRAM and are left untouched for fast PCIe reload.
///
/// Escalation order:
/// - When `incoming_already_on_gpu == true`: non-destructive reclamation (`ReclaimIdleLlm`,
///   `ClearSharedFlux2Vae`) runs FIRST so `incoming`'s own GPU `varena` pages are preserved if
///   possible, followed by LRU GPU-sibling demotion and LRU GPU-sibling hard eviction.
/// - When `incoming_already_on_gpu == false`: LRU GPU-sibling demotion (`GPU -> HostRam`) runs
///   first, followed by `ReclaimIdleLlm`, `ClearSharedFlux2Vae`, and LRU GPU-sibling hard eviction.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
fn plan_vram_pressure_evictions(
    free_vram_bytes: u64,
    required_headroom_bytes: u64,
    siblings: &[SiblingVramCandidate],
    has_idle_llm: bool,
    has_shared_flux2_vae: bool,
    incoming_already_on_gpu: bool,
) -> Vec<VramEvictionAction> {
    if free_vram_bytes >= required_headroom_bytes {
        return Vec::new();
    }

    let mut actions = Vec::new();

    // Only siblings currently occupying GPU VRAM participate in GPU demotion / hard-eviction.
    // Pure `WarmResidency::HostRam` siblings hold 0 GPU VRAM and must not be needlessly dropped.
    let mut gpu_siblings: Vec<&SiblingVramCandidate> = siblings
        .iter()
        .filter(|s| {
            s.residency == Some(WarmResidency::Gpu)
                || (s.residency.is_none() && s.warm_level == Some(Level::Gpu))
        })
        .collect();
    gpu_siblings.sort_by(|a, b| (a.last_used_seq, &a.name).cmp(&(b.last_used_seq, &b.name)));

    if incoming_already_on_gpu {
        if has_idle_llm {
            actions.push(VramEvictionAction::ReclaimIdleLlm);
        }
        if has_shared_flux2_vae {
            actions.push(VramEvictionAction::ClearSharedFlux2Vae);
        }
        for s in &gpu_siblings {
            actions.push(VramEvictionAction::DemoteSiblingToRam(s.name.clone()));
        }
    } else {
        for s in &gpu_siblings {
            actions.push(VramEvictionAction::DemoteSiblingToRam(s.name.clone()));
        }
        if has_idle_llm {
            actions.push(VramEvictionAction::ReclaimIdleLlm);
        }
        if has_shared_flux2_vae {
            actions.push(VramEvictionAction::ClearSharedFlux2Vae);
        }
    }

    // Final stage: hard-evict GPU siblings oldest-used first (using pre-demotion LRU order) if
    // soft demotion left sticky non-varena GPU allocations behind.
    for s in &gpu_siblings {
        actions.push(VramEvictionAction::HardEvictSibling(s.name.clone()));
    }

    actions
}

/// Execute `actions` one at a time, re-querying live free VRAM before each action and stopping as
/// soon as `free >= active_required`.
///
/// `apply` returns `true` whenever the action invoked device-wide `reclaim_idle` (which unmaps all
/// unpinned `varena` pages including a previously-warm `incoming` construction's weights); when
/// `true` is returned, `active_required` immediately upgrades from `initial_required_headroom` to
/// `full_required_headroom` so execution does not stop prematurely.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
fn execute_vram_pressure_plan<FQuery, FApply>(
    initial_required_headroom: u64,
    full_required_headroom: u64,
    actions: &[VramEvictionAction],
    mut query_free: FQuery,
    mut apply: FApply,
) -> usize
where
    FQuery: FnMut() -> Option<u64>,
    FApply: FnMut(&VramEvictionAction) -> bool,
{
    let mut active_required = initial_required_headroom;
    let mut applied = 0usize;
    for action in actions {
        if let Some(free) = query_free()
            && free >= active_required
        {
            break;
        }
        if apply(action) {
            active_required = active_required.max(full_required_headroom);
        }
        applied += 1;
    }
    applied
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn unsupported_on_metal_err(family: ModelFamily) -> InvokeError {
    InvokeError::ExecutionFailed(format!(
        "model family {family:?} is not yet enabled on the Metal backend (supported: sdxl, flux-2)"
    ))
}

/// Prepare Metal execution parameters without requiring NVIDIA `CUDA_VISIBLE_DEVICES` or per-SM
/// CUDA sidecars: resolves `strassen_kernels_apple.metallib` if present (leaving an empty path so
/// `Engine::metal` can fall back cleanly to dev `.metal` source or report its standard diagnostic).
#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn probe_metal_runtime_ready(sidecar_override: Option<&Path>) -> (i32, PathBuf) {
    let metallib_path =
        strassen::internal::metal_ffi::discover_metallib_path(sidecar_override).unwrap_or_default();
    (0, metallib_path)
}

#[cfg(feature = "cuda")]
fn probe_cuda_runtime_ready(
    loaded: &LoadedConstruction,
    devices: &str,
    target_arch: SmArch,
    target_arch_explicit: bool,
    sidecar_override: Option<&Path>,
) -> std::result::Result<(i32, PathBuf), InvokeError> {
    let variant_name = loaded.variant_name();
    let block_count = loaded.block_count();
    let verified_peak = loaded.verified_peak_vram();
    if devices.trim().is_empty() {
        return Err(InvokeError::CudaUnavailable(format!(
            "cozy-runtime GPU invoke for {variant_name} ({block_count} blocks, {verified_peak} B peak VRAM verified) requires a CUDA device (Start.devices was empty)",
        )));
    }
    let device_ordinal = parse_first_cuda_device(devices);
    let live_sm_code = match strassen::internal::cuda_ffi::CudaBlockGraphRuntime::query_device_sm_code(
        device_ordinal,
    ) {
        Ok(code) => code,
        Err(err) => {
            return Err(InvokeError::CudaUnavailable(format!(
                "cozy-runtime GPU invoke for {variant_name} ({block_count} blocks, {verified_peak} B peak VRAM verified) requires live CUDA device {device_ordinal}: {err}",
            )));
        }
    };
    let live_arch = resolve_live_sm_arch(live_sm_code, target_arch, target_arch_explicit)
        .map_err(|detail| {
            InvokeError::CudaUnavailable(format!(
                "cozy-runtime GPU invoke for {variant_name} ({block_count} blocks, {verified_peak} B peak VRAM verified) on CUDA device {device_ordinal}: {detail}",
            ))
        })?;
    let Some(sidecar_path) = discover_sidecar_path(sidecar_override, live_arch) else {
        return Err(InvokeError::CudaUnavailable(format!(
            "cozy-runtime GPU invoke for {variant_name} ({block_count} blocks, {verified_peak} B peak VRAM verified) requires precompiled sidecar `{}` for sm_{} (checked --sidecar, COZY_STRASSEN_SIDECAR, STRASSEN_SIDECAR_PATH, executable dir, /usr/local/lib/cozy/strassen, ~/.cozy/runtime/strassen, COZY_KERNEL_CACHE)",
            live_arch.sidecar_filename(),
            live_arch.sm_code(),
        )));
    };
    Ok((device_ordinal, sidecar_path))
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn run_minimax_h3_gpu_dispatch<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    _invoke: &executor_api::Invoke,
    _fetcher: Arc<dyn ObjectFetcher>,
    _devices: &str,
    _target_devices: &[i32],
    _ulysses_runtime: Arc<crate::ulysses_runtime::UlyssesRuntime>,
    _vram_budget_bytes: u64,
    _vram_cap_bytes: Option<u64>,
    _target_arch: SmArch,
    _target_arch_explicit: bool,
    _sidecar_override: Option<&Path>,
    _req: &MinimaxH3Request,
    _llm_cfg: &LlmClientConfig,
    _llm_cache: Option<&SharedLlmClientCache>,
    _work_dir: &Path,
    _cancel_flag: Arc<AtomicBool>,
    _writer: &mut W,
) -> std::result::Result<crate::minimax_h3_app::MinimaxH3Output, InvokeError> {
    #[cfg(feature = "metal")]
    {
        Err(unsupported_on_metal_err(loaded.family()))
    }
    #[cfg(not(feature = "metal"))]
    Err(InvokeError::CudaUnavailable(format!(
        "cozy-runtime was compiled without `--features cuda`; rebuild with `--features cuda` on a GPU host to execute {} ({} blocks verified)",
        minimax_h3_active_variant_name(&loaded.variant_name(), _req.target_trunk()),
        loaded.block_count(),
    )))
}

/// H3 edit modes are per-invoke Weights parameters, not persistent construction slots.
/// Only the requested parameter may supply the adapter, even on a warm construction.
#[cfg(any(feature = "cuda", test))]
fn resolve_h3_plate_lora(
    invoke: &executor_api::Invoke,
    loaded_slots: &BTreeMap<String, LoadedSlot>,
    store_root: Option<&Path>,
    mode: Option<minimax_h3::plates::PlateMode>,
    has_explicit_plate_lora: bool,
    fetcher: Arc<dyn ObjectFetcher>,
) -> Result<Option<Arc<Checkpoint>>> {
    fn normalize_digest(raw: &str) -> &str {
        let trimmed = raw.trim();
        trimmed.strip_prefix("sha256:").unwrap_or(trimmed)
    }

    let Some(mode) = mode else { return Ok(None) };
    let slot = mode.as_str();
    let full = format!("edit.models.{slot}");
    if let Some((code, reason)) = invoke
        .unbound
        .get(slot)
        .or_else(|| invoke.unbound.get(&full))
    {
        return Err(Error::Weights(format!(
            "H3 edit adapter {slot:?} is unbound ({code}): {reason}"
        )));
    }
    let digest = match (
        invoke.sources.get(slot).map(|s| normalize_digest(s)),
        invoke.sources.get(&full).map(|s| normalize_digest(s)),
    ) {
        (Some(a), Some(b)) if a != b => {
            return Err(Error::Weights(format!(
                "conflicting H3 edit adapter sources for {slot:?}"
            )));
        }
        (Some(d), _) | (_, Some(d)) => d,
        _ if has_explicit_plate_lora => return Ok(None),
        _ => {
            return Err(Error::Weights(format!(
                "missing H3 edit adapter source {slot:?}"
            )));
        }
    };
    if !tensorfs::format::is_digest(digest) {
        return Err(Error::Weights(format!(
            "invalid H3 edit adapter digest for {slot:?}"
        )));
    }
    let mut last_error = "no TensorFS store available".to_owned();
    for path in invoke_source_stores(invoke, loaded_slots, store_root) {
        match Store::open(&path).and_then(|store| store.checkpoint_by_digest(digest)) {
            Ok(ck) => return Ok(Some(Arc::new(ck.with_fetcher(fetcher)))),
            Err(err) => last_error = err.to_string(),
        }
    }
    Err(Error::Weights(format!(
        "could not open H3 edit adapter {slot:?} (sha256:{digest}): {last_error}"
    )))
}

/// Select the active MiniMax-H3 checkpoints for `trunk`: when `Ref2va` is active (including
/// `Orbit`), prefer explicit `ref2va_segment_base_model` / `ref2va_segment_turbo_lora` bindings
/// if present and bound, falling back cleanly to `loaded.primary_checkpoint` / `pdd8_checkpoint`.
/// When `ref2va_segment_base_model` resolves to a distinct checkpoint carrying its own `vae` /
/// `audio_vae`, align implicitly inherited VAE checkpoints to that active checkpoint as well.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn select_minimax_h3_checkpoints(
    loaded: &LoadedConstruction,
    invoke: &executor_api::Invoke,
    trunk: minimax_h3::MinimaxH3Variant,
) -> crate::minimax_h3_app::MinimaxH3Checkpoints {
    let find_slot = |leaf: &str| -> Option<Arc<Checkpoint>> {
        loaded
            .slots
            .iter()
            .find(|(k, _)| slot_leaf_name(k) == leaf && !is_slot_unbound(invoke, k))
            .map(|(_, s)| Arc::clone(&s.checkpoint))
    };
    let (primary, pdd8) = if trunk == minimax_h3::MinimaxH3Variant::Ref2va {
        let ref_base = find_slot("ref2va_segment_base_model")
            .unwrap_or_else(|| Arc::clone(&loaded.primary_checkpoint));
        let ref_pdd8 =
            find_slot("ref2va_segment_turbo_lora").or_else(|| loaded.pdd8_checkpoint.clone());
        (ref_base, ref_pdd8)
    } else {
        (
            Arc::clone(&loaded.primary_checkpoint),
            loaded.pdd8_checkpoint.clone(),
        )
    };
    let distinct_ref_base = trunk == minimax_h3::MinimaxH3Variant::Ref2va
        && primary.id().sha256 != loaded.primary_checkpoint.id().sha256;
    let video_vae = if distinct_ref_base
        && primary.header().component("vae").is_some()
        && loaded
            .vae_checkpoint
            .as_ref()
            .is_some_and(|v| v.id().sha256 == loaded.primary_checkpoint.id().sha256)
    {
        Some(Arc::clone(&primary))
    } else {
        loaded.vae_checkpoint.clone()
    };
    let audio_vae = if distinct_ref_base
        && primary.header().component("audio_vae").is_some()
        && loaded
            .audio_vae_checkpoint
            .as_ref()
            .is_some_and(|a| a.id().sha256 == loaded.primary_checkpoint.id().sha256)
    {
        Some(Arc::clone(&primary))
    } else {
        loaded.audio_vae_checkpoint.clone()
    };
    crate::minimax_h3_app::MinimaxH3Checkpoints {
        primary: Some(primary),
        plate_lora: None,
        video_vae,
        audio_vae,
        pdd8_overlay_bytes: None,
        pdd8_checkpoint: pdd8,
        regenerate_lora: loaded.regenerate_lora_checkpoint.clone(),
        latent_upscaler: loaded.latent_upsampler_checkpoint.clone(),
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_minimax_h3_gpu_dispatch<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    invoke: &executor_api::Invoke,
    fetcher: Arc<dyn ObjectFetcher>,
    devices: &str,
    target_devices: &[i32],
    ulysses_runtime: Arc<crate::ulysses_runtime::UlyssesRuntime>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    target_arch: SmArch,
    target_arch_explicit: bool,
    sidecar_override: Option<&Path>,
    req: &MinimaxH3Request,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> std::result::Result<crate::minimax_h3_app::MinimaxH3Output, InvokeError> {
    let (device_ordinal, sidecar_path) = probe_cuda_runtime_ready(
        loaded,
        devices,
        target_arch,
        target_arch_explicit,
        sidecar_override,
    )?;
    let effective_devices = if target_devices.is_empty() {
        vec![device_ordinal]
    } else {
        target_devices.to_vec()
    };
    let mut checkpoints = select_minimax_h3_checkpoints(loaded, invoke, req.target_trunk());
    let has_explicit_plate_lora = req.plate.is_some_and(|mode| {
        req.loras
            .iter()
            .any(|lora| lora.kind == minimax_h3::plates::H3AdapterKind::Plate(mode))
    });
    checkpoints.plate_lora = resolve_h3_plate_lora(
        invoke,
        &loaded.slots,
        loaded.store_root.as_deref(),
        req.plate,
        has_explicit_plate_lora,
        fetcher,
    )
    .map_err(map_strassen_invoke_err)?;
    crate::minimax_h3_app::run_minimax_h3_gpu_pipeline_cached(
        &invoke.request_id,
        req,
        &checkpoints,
        Some(&loaded.warm_runner),
        device_ordinal,
        &effective_devices,
        Some(ulysses_runtime),
        vram_budget_bytes,
        vram_cap_bytes,
        &sidecar_path,
        &loaded.face_identity_bindings,
        llm_cfg,
        llm_cache,
        None,
        work_dir,
        cancel_flag,
        writer,
    )
    .map_err(map_strassen_invoke_err)
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn run_minimax_h3_upscale_gpu_dispatch<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    _invoke: &executor_api::Invoke,
    _devices: &str,
    _vram_budget_bytes: u64,
    _vram_cap_bytes: Option<u64>,
    _target_arch: SmArch,
    _target_arch_explicit: bool,
    _sidecar_override: Option<&Path>,
    _req: &MinimaxH3UpscaleRequest,
    _llm_cfg: &LlmClientConfig,
    _llm_cache: Option<&SharedLlmClientCache>,
    _work_dir: &Path,
    _cancel_flag: Arc<AtomicBool>,
    _writer: &mut W,
) -> std::result::Result<crate::minimax_h3_app::MinimaxH3Output, InvokeError> {
    #[cfg(feature = "metal")]
    {
        Err(unsupported_on_metal_err(loaded.family()))
    }
    #[cfg(not(feature = "metal"))]
    Err(InvokeError::CudaUnavailable(format!(
        "cozy-runtime was compiled without `--features cuda`; rebuild with `--features cuda` on a GPU host to execute {} upscale ({} blocks verified)",
        loaded.variant_name(),
        loaded.block_count(),
    )))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_minimax_h3_upscale_gpu_dispatch<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    invoke: &executor_api::Invoke,
    devices: &str,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    target_arch: SmArch,
    target_arch_explicit: bool,
    sidecar_override: Option<&Path>,
    req: &MinimaxH3UpscaleRequest,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> std::result::Result<crate::minimax_h3_app::MinimaxH3Output, InvokeError> {
    let (device_ordinal, sidecar_path) = probe_cuda_runtime_ready(
        loaded,
        devices,
        target_arch,
        target_arch_explicit,
        sidecar_override,
    )?;
    let checkpoints = crate::minimax_h3_app::MinimaxH3Checkpoints {
        plate_lora: None,
        primary: Some(Arc::clone(&loaded.primary_checkpoint)),
        video_vae: loaded.vae_checkpoint.clone(),
        audio_vae: loaded.audio_vae_checkpoint.clone(),
        pdd8_overlay_bytes: None,
        pdd8_checkpoint: loaded.pdd8_checkpoint.clone(),
        regenerate_lora: loaded.regenerate_lora_checkpoint.clone(),
        latent_upscaler: loaded.latent_upsampler_checkpoint.clone(),
    };
    crate::minimax_h3_app::run_minimax_h3_upscale_gpu_pipeline_cached(
        &invoke.request_id,
        req,
        &checkpoints,
        device_ordinal,
        vram_budget_bytes,
        vram_cap_bytes,
        &sidecar_path,
        llm_cfg,
        llm_cache,
        work_dir,
        cancel_flag,
        writer,
    )
    .map_err(map_strassen_invoke_err)
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn run_orbit_gpu_dispatch<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    _invoke: &executor_api::Invoke,
    _devices: &str,
    _target_devices: &[i32],
    _ulysses_runtime: Arc<crate::ulysses_runtime::UlyssesRuntime>,
    _vram_budget_bytes: u64,
    _vram_cap_bytes: Option<u64>,
    _target_arch: SmArch,
    _target_arch_explicit: bool,
    _sidecar_override: Option<&Path>,
    _req: &OrbitRequest,
    _llm_cfg: &LlmClientConfig,
    _llm_cache: Option<&SharedLlmClientCache>,
    _work_dir: &Path,
    _cancel_flag: Arc<AtomicBool>,
    _writer: &mut W,
) -> std::result::Result<crate::orbit_app::OrbitOutput, InvokeError> {
    #[cfg(feature = "metal")]
    {
        Err(unsupported_on_metal_err(loaded.family()))
    }
    #[cfg(not(feature = "metal"))]
    Err(InvokeError::CudaUnavailable(format!(
        "cozy-runtime was compiled without `--features cuda`; rebuild with `--features cuda` on a GPU host to execute orbit over {}",
        minimax_h3_active_variant_name(&loaded.variant_name(), minimax_h3::MinimaxH3Variant::Ref2va),
    )))
}

/// Materialize the `orbit.models.lora` (`matlowai/orb360@0.1.1`) `weights: true` checkpoint
/// delivered in `Invoke.sources` (or in `loaded.slots`) into a temporary `.safetensors` file
/// inside `work_dir` when `req.orb360_lora_path` is not explicitly set.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn resolve_orbit_orb360_lora_path(
    loaded: &LoadedConstruction,
    invoke: &executor_api::Invoke,
    work_dir: &Path,
) -> std::result::Result<Option<PathBuf>, InvokeError> {
    let source_slots =
        open_invoke_source_checkpoints(invoke, &loaded.slots, loaded.store_root.as_deref())
            .map_err(map_strassen_invoke_err)?;
    let lora_ck = source_slots
        .iter()
        .find(|(k, _)| matches!(slot_leaf_name(k), "lora" | "orb360" | "orb360_lora"))
        .map(|(_, ck)| Arc::clone(ck))
        .or_else(|| {
            loaded
                .slots
                .iter()
                .find(|(k, _)| {
                    !is_slot_unbound(invoke, k)
                        && matches!(slot_leaf_name(k), "lora" | "orb360" | "orb360_lora")
                })
                .map(|(_, s)| Arc::clone(&s.checkpoint))
        });
    let Some(ck) = lora_ck else {
        return Ok(None);
    };
    let bytes = crate::orbit_app::extract_orb360_lora_safetensors(&ck)
        .map_err(map_strassen_invoke_err)?;
    let out_path = work_dir.join("orb360_lora.safetensors");
    fs::write(&out_path, &bytes).map_err(|e| {
        map_strassen_invoke_err(Error::Io(io::Error::other(format!(
            "failed to write extracted orb360 LoRA safetensors {}: {e}",
            out_path.display()
        ))))
    })?;
    Ok(Some(out_path))
}

/// Resolve and require the `matlowai/orb360` LoRA path for live GPU orbit execution: uses an
/// explicit `req.orb360_lora_path` if set, otherwise extracts `Invoke.sources["lora"]` (or
/// `loaded.slots["lora"]`) into `work_dir/orb360_lora.safetensors`, and explicitly refuses when
/// no `orb360` LoRA is bound so Orbit never silently renders a non-orbit video.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn require_orbit_orb360_lora_path(
    loaded: &LoadedConstruction,
    invoke: &executor_api::Invoke,
    req: &OrbitRequest,
    work_dir: &Path,
) -> std::result::Result<PathBuf, InvokeError> {
    if let Some(ref explicit) = req.orb360_lora_path {
        return Ok(explicit.clone());
    }
    resolve_orbit_orb360_lora_path(loaded, invoke, work_dir)?.ok_or_else(|| {
        map_strassen_invoke_err(Error::Config(
            "orbit GPU execution requires a bound `matlowai/orb360` LoRA (`Invoke.sources[\"lora\"]`, `loaded.slots[\"lora\"]`, or `orb360_lora`); refusing to silently render a non-orbit video"
                .into(),
        ))
    })
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_orbit_gpu_dispatch<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    invoke: &executor_api::Invoke,
    devices: &str,
    target_devices: &[i32],
    ulysses_runtime: Arc<crate::ulysses_runtime::UlyssesRuntime>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    target_arch: SmArch,
    target_arch_explicit: bool,
    sidecar_override: Option<&Path>,
    req: &OrbitRequest,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> std::result::Result<crate::orbit_app::OrbitOutput, InvokeError> {
    let (device_ordinal, sidecar_path) = probe_cuda_runtime_ready(
        loaded,
        devices,
        target_arch,
        target_arch_explicit,
        sidecar_override,
    )?;
    let effective_devices = if target_devices.is_empty() {
        vec![device_ordinal]
    } else {
        target_devices.to_vec()
    };
    let checkpoints =
        select_minimax_h3_checkpoints(loaded, invoke, minimax_h3::MinimaxH3Variant::Ref2va);
    let mut effective_req = req.clone();
    effective_req.orb360_lora_path =
        Some(require_orbit_orb360_lora_path(loaded, invoke, req, work_dir)?);
    crate::orbit_app::run_orbit_real_gpu_pipeline(
        &invoke.request_id,
        &effective_req,
        &checkpoints,
        Some(&loaded.warm_runner),
        device_ordinal,
        &effective_devices,
        Some(ulysses_runtime),
        vram_budget_bytes,
        vram_cap_bytes,
        &sidecar_path,
        llm_cfg,
        llm_cache,
        work_dir,
        cancel_flag,
        writer,
    )
    .map_err(map_strassen_invoke_err)
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn run_ltx25_gpu_dispatch<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    _invoke: &executor_api::Invoke,
    _devices: &str,
    _target_devices: &[i32],
    _ulysses_runtime: Arc<crate::ulysses_runtime::UlyssesRuntime>,
    _vram_budget_bytes: u64,
    _vram_cap_bytes: Option<u64>,
    _target_arch: SmArch,
    _target_arch_explicit: bool,
    _sidecar_override: Option<&Path>,
    _req: &Ltx25Request,
    _llm_cfg: &LlmClientConfig,
    _llm_cache: Option<&SharedLlmClientCache>,
    _work_dir: &Path,
    _cancel_flag: Arc<AtomicBool>,
    _writer: &mut W,
) -> std::result::Result<crate::ltx25_app::Ltx25Output, InvokeError> {
    #[cfg(feature = "metal")]
    {
        Err(unsupported_on_metal_err(loaded.family()))
    }
    #[cfg(not(feature = "metal"))]
    Err(InvokeError::CudaUnavailable(format!(
        "cozy-runtime was compiled without `--features cuda`; rebuild with `--features cuda` on a GPU host to execute {} ({} blocks verified)",
        loaded.variant_name(),
        loaded.block_count(),
    )))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_ltx25_gpu_dispatch<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    invoke: &executor_api::Invoke,
    devices: &str,
    target_devices: &[i32],
    ulysses_runtime: Arc<crate::ulysses_runtime::UlyssesRuntime>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    target_arch: SmArch,
    target_arch_explicit: bool,
    sidecar_override: Option<&Path>,
    req: &Ltx25Request,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> std::result::Result<crate::ltx25_app::Ltx25Output, InvokeError> {
    let (device_ordinal, sidecar_path) = probe_cuda_runtime_ready(
        loaded,
        devices,
        target_arch,
        target_arch_explicit,
        sidecar_override,
    )?;
    let effective_devices = if target_devices.is_empty() {
        vec![device_ordinal]
    } else {
        target_devices.to_vec()
    };
    let lora_slots = crate::lora_slots::extract_transformer_lora_slots(
        &loaded.primary_checkpoint,
        loaded
            .slots
            .iter()
            .filter(|(k, _)| {
                !is_slot_unbound(invoke, k)
                    && !matches!(slot_leaf_name(k), "full" | "model")
            })
            .map(|(k, s)| (k.as_str(), &s.checkpoint)),
    );
    let detailing_lora = loaded
        .slots
        .iter()
        .find(|(k, _)| {
            !is_slot_unbound(invoke, k)
                && matches!(
                    slot_leaf_name(k)
                        .trim()
                        .to_ascii_lowercase()
                        .replace('-', "_")
                        .as_str(),
                    "detailing_lora" | "dfr_lora" | "pixel_spatial_upscaler"
                )
        })
        .map(|(_, s)| Arc::clone(&s.checkpoint));
    let checkpoints = crate::ltx25_app::Ltx25Checkpoints {
        primary: Arc::clone(&loaded.primary_checkpoint),
        connectors: loaded.connectors_checkpoint.clone(),
        latent_upsampler: loaded.latent_upsampler_checkpoint.clone(),
        video_vae: loaded.vae_checkpoint.clone(),
        audio_vae: loaded.audio_vae_checkpoint.clone(),
        vocoder: loaded.vocoder_checkpoint.clone(),
        detailing_lora,
    };
    crate::ltx25_app::run_ltx25_real_gpu_pipeline(
        &invoke.request_id,
        req,
        &checkpoints,
        &lora_slots,
        &loaded.warm_runner,
        &effective_devices,
        Some(ulysses_runtime),
        vram_budget_bytes,
        vram_cap_bytes,
        &sidecar_path,
        &loaded.face_identity_bindings,
        llm_cfg,
        llm_cache,
        work_dir,
        cancel_flag,
        writer,
    )
    .map_err(map_strassen_invoke_err)
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn run_kandinsky6_gpu_dispatch<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    _invoke: &executor_api::Invoke,
    _devices: &str,
    _target_devices: &[i32],
    _ulysses_runtime: Arc<crate::ulysses_runtime::UlyssesRuntime>,
    _vram_budget_bytes: u64,
    _vram_cap_bytes: Option<u64>,
    _target_arch: SmArch,
    _target_arch_explicit: bool,
    _sidecar_override: Option<&Path>,
    _req: &Kandinsky6Request,
    _llm_cfg: &LlmClientConfig,
    _llm_cache: Option<&SharedLlmClientCache>,
    _work_dir: &Path,
    _cancel_flag: Arc<AtomicBool>,
    _writer: &mut W,
) -> std::result::Result<crate::kandinsky_6_app::Kandinsky6Output, InvokeError> {
    #[cfg(feature = "metal")]
    {
        Err(unsupported_on_metal_err(loaded.family()))
    }
    #[cfg(not(feature = "metal"))]
    Err(InvokeError::CudaUnavailable(format!(
        "cozy-runtime was compiled without `--features cuda`; rebuild with `--features cuda` on a GPU host to execute {} ({} blocks verified)",
        loaded.variant_name(),
        loaded.block_count(),
    )))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_kandinsky6_gpu_dispatch<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    invoke: &executor_api::Invoke,
    devices: &str,
    target_devices: &[i32],
    ulysses_runtime: Arc<crate::ulysses_runtime::UlyssesRuntime>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    target_arch: SmArch,
    target_arch_explicit: bool,
    sidecar_override: Option<&Path>,
    req: &Kandinsky6Request,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> std::result::Result<crate::kandinsky_6_app::Kandinsky6Output, InvokeError> {
    let (device_ordinal, sidecar_path) = probe_cuda_runtime_ready(
        loaded,
        devices,
        target_arch,
        target_arch_explicit,
        sidecar_override,
    )?;
    let effective_devices = if target_devices.is_empty() {
        vec![device_ordinal]
    } else {
        target_devices.to_vec()
    };
    let clip_checkpoint = loaded
        .slots
        .values()
        .find(|s| {
            s.checkpoint.header().component("text_encoder_2").is_some()
                || s.checkpoint.header().component("clip").is_some()
        })
        .map(|s| Arc::clone(&s.checkpoint));
    let tokenizer_2_checkpoint = loaded
        .slots
        .values()
        .find(|s| s.checkpoint.header().component("tokenizer_2").is_some())
        .map(|s| Arc::clone(&s.checkpoint));
    let latent_upscaler_checkpoint = loaded.latent_upsampler_checkpoint.clone().or_else(|| {
        loaded
            .slots
            .values()
            .find(|s| {
                s.checkpoint
                    .header()
                    .component(kandinsky_6::KANDINSKY6_SR_LATENT_UPSCALER_COMPONENT)
                    .is_some()
            })
            .map(|s| Arc::clone(&s.checkpoint))
    });
    let lora_slots = crate::lora_slots::extract_transformer_lora_slots(
        &loaded.primary_checkpoint,
        loaded
            .slots
            .iter()
            .filter(|(k, _)| {
                !is_slot_unbound(invoke, k) && !matches!(slot_leaf_name(k), "full" | "model")
            })
            .map(|(k, s)| (k.as_str(), &s.checkpoint)),
    );
    let checkpoints = crate::kandinsky_6_app::Kandinsky6Checkpoints {
        primary: Arc::clone(&loaded.primary_checkpoint),
        video_vae: loaded.vae_checkpoint.clone(),
        audio_vae: loaded.audio_vae_checkpoint.clone(),
        vocoder: loaded.vocoder_checkpoint.clone(),
        clip: clip_checkpoint,
        tokenizer_2: tokenizer_2_checkpoint,
        latent_upscaler: latent_upscaler_checkpoint,
    };
    crate::kandinsky_6_app::run_kandinsky6_real_gpu_pipeline(
        &invoke.request_id,
        req,
        &checkpoints,
        &lora_slots,
        &loaded.warm_runner,
        &effective_devices,
        Some(ulysses_runtime),
        vram_budget_bytes,
        vram_cap_bytes,
        &sidecar_path,
        llm_cfg,
        llm_cache,
        work_dir,
        cancel_flag,
        writer,
    )
    .map_err(map_strassen_invoke_err)
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn run_hy_nomas_gpu_dispatch<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    _invoke: &executor_api::Invoke,
    _devices: &str,
    _vram_budget_bytes: u64,
    _vram_cap_bytes: Option<u64>,
    _target_arch: SmArch,
    _target_arch_explicit: bool,
    _sidecar_override: Option<&Path>,
    _req: &HyNomasRequest,
    _llm_cfg: &LlmClientConfig,
    _llm_cache: Option<&SharedLlmClientCache>,
    _work_dir: &Path,
    _cancel_flag: Arc<AtomicBool>,
    _writer: &mut W,
) -> std::result::Result<crate::hy_nomas_app::HyNomasOutput, InvokeError> {
    #[cfg(feature = "metal")]
    {
        Err(unsupported_on_metal_err(loaded.family()))
    }
    #[cfg(not(feature = "metal"))]
    Err(InvokeError::CudaUnavailable(format!(
        "cozy-runtime was compiled without `--features cuda`; rebuild with `--features cuda` on a GPU host to execute {} ({} blocks verified)",
        loaded.variant_name(),
        loaded.block_count(),
    )))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_hy_nomas_gpu_dispatch<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    invoke: &executor_api::Invoke,
    devices: &str,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    target_arch: SmArch,
    target_arch_explicit: bool,
    sidecar_override: Option<&Path>,
    req: &HyNomasRequest,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> std::result::Result<crate::hy_nomas_app::HyNomasOutput, InvokeError> {
    let (device_ordinal, sidecar_path) = probe_cuda_runtime_ready(
        loaded,
        devices,
        target_arch,
        target_arch_explicit,
        sidecar_override,
    )?;
    let has_pixelumm = |ck: &Checkpoint| {
        ck.header().component("decoder").is_some()
            || ck.header().components().iter().any(|c| {
                c.tensors
                    .iter()
                    .any(|t| t.key == "decoder.cond_proj.weight")
            })
    };
    let decoder_ckpt = loaded
        .slots
        .iter()
        .filter(|(k, _)| !is_slot_unbound(invoke, k))
        .map(|(_, slot)| slot)
        .find(|slot| has_pixelumm(&slot.checkpoint))
        .map(|slot| Arc::clone(&slot.checkpoint))
        .or_else(|| {
            loaded
                .vae_checkpoint
                .as_ref()
                .filter(|c| has_pixelumm(c))
                .cloned()
        })
        .or_else(|| {
            has_pixelumm(&loaded.primary_checkpoint).then(|| Arc::clone(&loaded.primary_checkpoint))
        });
    let lora_slots = crate::lora_slots::extract_transformer_lora_slots(
        &loaded.primary_checkpoint,
        loaded
            .slots
            .iter()
            .filter(|(k, _)| {
                !is_slot_unbound(invoke, k)
                    && !matches!(slot_leaf_name(k), "full" | "model")
            })
            .map(|(k, s)| (k.as_str(), &s.checkpoint)),
    );
    crate::hy_nomas_app::run_hy_nomas_real_gpu_pipeline(
        &invoke.request_id,
        Arc::clone(&loaded.primary_checkpoint),
        loaded.vae_checkpoint.clone(),
        decoder_ckpt,
        &lora_slots,
        &loaded.warm_runner,
        device_ordinal,
        vram_budget_bytes,
        vram_cap_bytes,
        &sidecar_path,
        req,
        llm_cfg,
        llm_cache,
        work_dir,
        cancel_flag,
        writer,
    )
    .map_err(map_strassen_invoke_err)
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn run_upscale_dat2_gpu_dispatch<W: Write>(
    loaded: &LoadedConstruction,
    _invoke: &executor_api::Invoke,
    _devices: &str,
    _vram_budget_bytes: u64,
    _vram_cap_bytes: Option<u64>,
    _target_arch: SmArch,
    _target_arch_explicit: bool,
    _sidecar_override: Option<&Path>,
    _req: &UpscaleDat2Request,
    _cancel_flag: &AtomicBool,
    _writer: &mut W,
) -> std::result::Result<crate::upscale_dat2_app::UpscaleDat2Output, InvokeError> {
    #[cfg(feature = "metal")]
    {
        Err(unsupported_on_metal_err(loaded.family()))
    }
    #[cfg(not(feature = "metal"))]
    Err(InvokeError::CudaUnavailable(format!(
        "cozy-runtime was compiled without `--features cuda`; rebuild with `--features cuda` on a GPU host to execute {}",
        loaded.variant_name(),
    )))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_upscale_dat2_gpu_dispatch<W: Write>(
    loaded: &LoadedConstruction,
    invoke: &executor_api::Invoke,
    devices: &str,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    target_arch: SmArch,
    target_arch_explicit: bool,
    sidecar_override: Option<&Path>,
    req: &UpscaleDat2Request,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> std::result::Result<crate::upscale_dat2_app::UpscaleDat2Output, InvokeError> {
    let (device_ordinal, sidecar_path) = probe_cuda_runtime_ready(
        loaded,
        devices,
        target_arch,
        target_arch_explicit,
        sidecar_override,
    )?;
    let ResolvedModel::UpscaleDat2 {
        component_name,
        config,
        key_prefix,
        ..
    } = &loaded.model
    else {
        return Err(InvokeError::ExecutionFailed(
            "expected ResolvedModel::UpscaleDat2".into(),
        ));
    };
    crate::upscale_dat2_app::run_upscale_dat2_real_gpu_pipeline(
        &invoke.request_id,
        req,
        Arc::clone(&loaded.primary_checkpoint),
        component_name,
        key_prefix,
        config,
        &loaded.warm_runner,
        device_ordinal,
        vram_budget_bytes,
        vram_cap_bytes,
        &sidecar_path,
        cancel_flag,
        writer,
    )
    .map_err(map_strassen_invoke_err)
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn run_relayvsr_gpu_dispatch<W: Write>(
    loaded: &LoadedConstruction,
    _invoke: &executor_api::Invoke,
    _devices: &str,
    _vram_budget_bytes: u64,
    _vram_cap_bytes: Option<u64>,
    _target_arch: SmArch,
    _target_arch_explicit: bool,
    _sidecar_override: Option<&Path>,
    _req: &RelayVsrRequest,
    _work_dir: &Path,
    _cancel_flag: Arc<AtomicBool>,
    _writer: &mut W,
) -> std::result::Result<crate::relayvsr_app::RelayVsrOutput, InvokeError> {
    #[cfg(feature = "metal")]
    {
        Err(unsupported_on_metal_err(loaded.family()))
    }
    #[cfg(not(feature = "metal"))]
    Err(InvokeError::CudaUnavailable(format!(
        "cozy-runtime was compiled without `--features cuda`; rebuild with `--features cuda` on a GPU host to execute {}",
        loaded.variant_name(),
    )))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_relayvsr_gpu_dispatch<W: Write>(
    loaded: &LoadedConstruction,
    invoke: &executor_api::Invoke,
    devices: &str,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    target_arch: SmArch,
    target_arch_explicit: bool,
    sidecar_override: Option<&Path>,
    req: &RelayVsrRequest,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> std::result::Result<crate::relayvsr_app::RelayVsrOutput, InvokeError> {
    let (device_ordinal, sidecar_path) = probe_cuda_runtime_ready(
        loaded,
        devices,
        target_arch,
        target_arch_explicit,
        sidecar_override,
    )?;
    crate::relayvsr_app::run_relayvsr_real_gpu_pipeline(
        &invoke.request_id,
        req,
        Arc::clone(&loaded.primary_checkpoint),
        loaded.flash_vsr_checkpoint.clone(),
        &loaded.warm_runner,
        device_ordinal,
        vram_budget_bytes,
        vram_cap_bytes,
        &sidecar_path,
        work_dir,
        cancel_flag,
        writer,
    )
    .map_err(map_strassen_invoke_err)
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn run_birefnet_gpu_dispatch<W: Write>(
    loaded: &LoadedConstruction,
    _invoke: &executor_api::Invoke,
    _devices: &str,
    _vram_budget_bytes: u64,
    _vram_cap_bytes: Option<u64>,
    _target_arch: SmArch,
    _target_arch_explicit: bool,
    _sidecar_override: Option<&Path>,
    _req: &BiRefNetRequest,
    _cancel_flag: &AtomicBool,
    _writer: &mut W,
) -> std::result::Result<crate::birefnet_app::BiRefNetOutput, InvokeError> {
    #[cfg(feature = "metal")]
    {
        Err(unsupported_on_metal_err(loaded.family()))
    }
    #[cfg(not(feature = "metal"))]
    Err(InvokeError::CudaUnavailable(format!(
        "cozy-runtime was compiled without `--features cuda`; rebuild with `--features cuda` on a GPU host to execute {}",
        loaded.variant_name(),
    )))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_birefnet_gpu_dispatch<W: Write>(
    loaded: &LoadedConstruction,
    invoke: &executor_api::Invoke,
    devices: &str,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    target_arch: SmArch,
    target_arch_explicit: bool,
    sidecar_override: Option<&Path>,
    req: &BiRefNetRequest,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> std::result::Result<crate::birefnet_app::BiRefNetOutput, InvokeError> {
    let (device_ordinal, sidecar_path) = probe_cuda_runtime_ready(
        loaded,
        devices,
        target_arch,
        target_arch_explicit,
        sidecar_override,
    )?;
    let ResolvedModel::BiRefNet {
        component_name,
        config,
        key_prefix,
        ..
    } = &loaded.model
    else {
        return Err(InvokeError::ExecutionFailed(
            "expected ResolvedModel::BiRefNet".into(),
        ));
    };
    crate::birefnet_app::run_birefnet_real_gpu_pipeline(
        &invoke.request_id,
        req,
        Arc::clone(&loaded.primary_checkpoint),
        component_name,
        key_prefix,
        config,
        &loaded.warm_runner,
        device_ordinal,
        vram_budget_bytes,
        vram_cap_bytes,
        &sidecar_path,
        cancel_flag,
        writer,
    )
    .map_err(map_strassen_invoke_err)
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn run_face_identity_gpu_dispatch<W: Write>(
    loaded: &LoadedConstruction,
    _invoke: &executor_api::Invoke,
    _devices: &str,
    _vram_budget_bytes: u64,
    _vram_cap_bytes: Option<u64>,
    _target_arch: SmArch,
    _target_arch_explicit: bool,
    _sidecar_override: Option<&Path>,
    _req: &FaceIdentityRequest,
    _cancel_flag: &AtomicBool,
    _writer: &mut W,
) -> std::result::Result<crate::face_identity_app::FaceIdentityOutput, InvokeError> {
    #[cfg(feature = "metal")]
    {
        Err(unsupported_on_metal_err(loaded.family()))
    }
    #[cfg(not(feature = "metal"))]
    Err(InvokeError::CudaUnavailable(format!(
        "cozy-runtime was compiled without `--features cuda`; rebuild with `--features cuda` on a GPU host to execute {}",
        loaded.variant_name(),
    )))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_face_identity_gpu_dispatch<W: Write>(
    loaded: &LoadedConstruction,
    invoke: &executor_api::Invoke,
    devices: &str,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    target_arch: SmArch,
    target_arch_explicit: bool,
    sidecar_override: Option<&Path>,
    req: &FaceIdentityRequest,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> std::result::Result<crate::face_identity_app::FaceIdentityOutput, InvokeError> {
    let (device_ordinal, sidecar_path) = probe_cuda_runtime_ready(
        loaded,
        devices,
        target_arch,
        target_arch_explicit,
        sidecar_override,
    )?;
    let ResolvedModel::FaceIdentity { .. } = &loaded.model else {
        return Err(InvokeError::ExecutionFailed(
            "expected ResolvedModel::FaceIdentity".into(),
        ));
    };
    crate::face_identity_app::run_face_identity_real_gpu_pipeline(
        &invoke.request_id,
        req,
        &loaded.primary_checkpoint.id().sha256,
        &loaded.face_identity_bindings,
        &loaded.warm_runner,
        device_ordinal,
        vram_budget_bytes,
        vram_cap_bytes,
        &sidecar_path,
        cancel_flag,
        writer,
    )
    .map_err(map_strassen_invoke_err)
}

/// Emit a stage-only `Event::Progress` (`Kind::Progress`) frame with no step count or fraction,
/// used to surface GPU weight loading, prompt encoding, and reference encoding sub-stages cleanly.
pub fn send_stage_frame<W: Write>(
    writer: &mut W,
    request_id: &str,
    stage: &str,
) -> io::Result<()> {
    let frame = Frame {
        event: Some(Event::Progress),
        kind: Kind::Progress,
        request_id: request_id.to_owned(),
        stage: stage.to_owned(),
        step_ms: Some(0.0),
        advance: 0,
        ..Frame::default()
    };
    write_frame(writer, &frame)
}

/// Emit one `Event::Progress` (`Kind::Progress`) frame over IPC and flush immediately.
pub fn send_progress_frame<W: Write>(
    writer: &mut W,
    request_id: &str,
    stage: &str,
    position: u64,
    total: u64,
    step_ms: f64,
    advance: u64,
) -> io::Result<()> {
    let stage_fraction = if total > 0 {
        (position as f64 / total as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let frame = Frame {
        event: Some(Event::Progress),
        kind: Kind::Progress,
        request_id: request_id.to_owned(),
        stage: stage.to_owned(),
        position: Some(position),
        total: Some(total),
        stage_fraction: Some(stage_fraction),
        step_ms: Some(step_ms),
        advance,
        ..Frame::default()
    };
    write_frame(writer, &frame)
}

#[allow(clippy::too_many_arguments)]
fn run_cpu_smoke_pipeline<W: Write>(
    request_id: &str,
    family: ModelFamily,
    variant_name: &str,
    params: &GenerationParams,
    timesteps: &[f64],
    prompt_tokens: Option<&EncodedSequence>,
    output_format: ImageFormat,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> std::result::Result<ExecutionOutcome, InvokeError> {
    let num_images = params.num_images.max(1);
    let steps_per_image = match family {
        ModelFamily::Sdxl => timesteps.len().max(1),
        _ => timesteps.len().saturating_sub(1).max(1),
    };
    let total_denoise_steps = (steps_per_image as u64) * u64::from(num_images);

    let prompt_hash = fnv1a64(params.prompt.as_bytes())
        ^ fnv1a64(params.negative_prompt.as_bytes()).rotate_left(17)
        ^ fnv1a64(variant_name.as_bytes()).rotate_left(31)
        ^ prompt_tokens.map_or(0, |seq| {
            seq.input_ids
                .iter()
                .fold(0u64, |acc, &id| acc.wrapping_mul(131).wrapping_add(u64::from(id)))
        });

    let mut images = Vec::with_capacity(num_images as usize);
    let mut completed_steps = 0u64;

    for img_idx in 0..num_images {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok(ExecutionOutcome {
                images: Vec::new(),
                rewritten_prompt: None,
                cancelled: true,
                peak_vram_bytes: 0,
            });
        }
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let mut acc = img_seed ^ prompt_hash;
        for s in 0..steps_per_image {
            if cancel_flag.load(Ordering::Acquire) {
                return Ok(ExecutionOutcome {
                    images: Vec::new(),
                    rewritten_prompt: None,
                    cancelled: true,
                    peak_vram_bytes: 0,
                });
            }
            let step_t0 = Instant::now();
            let sigma = timesteps.get(s).copied().unwrap_or(0.5);
            acc = mix64(acc ^ sigma.to_bits() ^ (s as u64));
            completed_steps += 1;
            let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
            if cancel_flag.load(Ordering::Acquire) {
                return Ok(ExecutionOutcome {
                    images: Vec::new(),
                    rewritten_prompt: None,
                    cancelled: true,
                    peak_vram_bytes: 0,
                });
            }
            send_progress_frame(
                writer,
                request_id,
                "denoising",
                completed_steps,
                total_denoise_steps,
                step_ms,
                completed_steps,
            )
            .map_err(InvokeError::Io)?;
        }

        if cancel_flag.load(Ordering::Acquire) {
            return Ok(ExecutionOutcome {
                images: Vec::new(),
                rewritten_prompt: None,
                cancelled: true,
                peak_vram_bytes: 0,
            });
        }

        let decode_t0 = Instant::now();
        let rgb = render_deterministic_rgb(params.width, params.height, acc);
        let png_bytes =
            crate::media_io::encode_rgb_with_format(&rgb, params.width, params.height, output_format)
                .map_err(|e| InvokeError::ExecutionFailed(format!("image encode failed: {e}")))?;
        let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
        if cancel_flag.load(Ordering::Acquire) {
            return Ok(ExecutionOutcome {
                images: Vec::new(),
                rewritten_prompt: None,
                cancelled: true,
                peak_vram_bytes: 0,
            });
        }
        send_progress_frame(
            writer,
            request_id,
            "decoding",
            u64::from(img_idx) + 1,
            u64::from(num_images),
            decode_ms,
            total_denoise_steps + u64::from(img_idx) + 1,
        )
        .map_err(InvokeError::Io)?;

        images.push(GeneratedImage {
            png_bytes,
            width: params.width,
            height: params.height,
            seed: img_seed,
        });
    }

    Ok(ExecutionOutcome {
        images,
        rewritten_prompt: None,
        cancelled: false,
        peak_vram_bytes: 0,
    })
}

#[cfg(not(any(feature = "cuda", feature = "metal")))]
#[allow(clippy::too_many_arguments)]
fn run_gpu_pipeline<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    _invoke: &executor_api::Invoke,
    _devices: &str,
    _target_devices: &[i32],
    _ulysses_runtime: Arc<crate::ulysses_runtime::UlyssesRuntime>,
    _vram_budget_bytes: u64,
    _vram_cap_bytes: Option<u64>,
    _target_arch: SmArch,
    _target_arch_explicit: bool,
    _sidecar_override: Option<&Path>,
    _params: &GenerationParams,
    _flux2_extras: &Flux2RequestExtras,
    _sdxl_extras: &SdxlRequestExtras,
    _qwen2_extras: &QwenImage2RequestExtras,
    _flux3_klein_extras: &Flux3KleinRequestExtras,
    _krea2_extras: &Krea2RequestExtras,
    _moss_image_extras: &MossImageRequestExtras,
    _fibo2_extras: &Fibo2RequestExtras,
    _ideogram46_extras: &Ideogram46RequestExtras,
    _anima_extras: &AnimaRequestExtras,
    _hidream_o1_extras: &HiDreamO1RequestExtras,
    _hunyuan_image_3_extras: &HunyuanImage3RequestExtras,
    _h3_image_req: Option<&MinimaxH3ImageRequest>,
    _ph3_image_req: Option<&PH3ImageRequest>,
    _llm_cfg: &LlmClientConfig,
    _llm_cache: Option<&SharedLlmClientCache>,
    _precomputed_override: Option<&Path>,
    _cancel_flag: Arc<AtomicBool>,
    _writer: &mut W,
) -> std::result::Result<ExecutionOutcome, InvokeError> {
    Err(InvokeError::CudaUnavailable(format!(
        "cozy-runtime was compiled without `--features cuda` or `--features metal`; rebuild with `--features cuda` (or `--features metal` on Apple Silicon) to execute {} ({} blocks verified)",
        loaded.variant_name(),
        loaded.block_count(),
    )))
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
#[allow(clippy::too_many_arguments)]
fn run_gpu_pipeline<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    shared_flux2_vae: &SharedFlux2VaeCache,
    invoke: &executor_api::Invoke,
    _devices: &str,
    _target_devices: &[i32],
    _ulysses_runtime: Arc<crate::ulysses_runtime::UlyssesRuntime>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    _target_arch: SmArch,
    _target_arch_explicit: bool,
    sidecar_override: Option<&Path>,
    params: &GenerationParams,
    flux2_extras: &Flux2RequestExtras,
    sdxl_extras: &SdxlRequestExtras,
    _qwen2_extras: &QwenImage2RequestExtras,
    _flux3_klein_extras: &Flux3KleinRequestExtras,
    _krea2_extras: &Krea2RequestExtras,
    _moss_image_extras: &MossImageRequestExtras,
    _fibo2_extras: &Fibo2RequestExtras,
    _ideogram46_extras: &Ideogram46RequestExtras,
    _anima_extras: &AnimaRequestExtras,
    _hidream_o1_extras: &HiDreamO1RequestExtras,
    _hunyuan_image_3_extras: &HunyuanImage3RequestExtras,
    _h3_image_req: Option<&MinimaxH3ImageRequest>,
    _ph3_image_req: Option<&PH3ImageRequest>,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> std::result::Result<ExecutionOutcome, InvokeError> {
    let variant_name = loaded.variant_name();
    match loaded.family() {
        ModelFamily::Flux2 => {
            let (device_ordinal, metallib_path) = probe_metal_runtime_ready(sidecar_override);
            let (active_dit, active_vae) =
                select_active_dit_and_vae(loaded, invoke, params.turbo);
            let lora_slots = extract_flux2_lora_slots(
                &variant_name,
                params.turbo,
                &active_dit,
                loaded
                    .slots
                    .iter()
                    .filter(|(k, _)| !is_slot_unbound(invoke, k))
                    .map(|(k, s)| (k.as_str(), &s.checkpoint)),
            );
            let (images, cancelled, peak_vram_bytes) = flux2_app::run_flux2_real_gpu_pipeline(
                &invoke.request_id,
                &variant_name,
                active_dit,
                active_vae,
                &lora_slots,
                &loaded.warm_runner,
                shared_flux2_vae,
                device_ordinal,
                vram_budget_bytes,
                vram_cap_bytes,
                &metallib_path,
                params,
                flux2_extras,
                &loaded.face_identity_bindings,
                llm_cfg,
                llm_cache,
                precomputed_override,
                &cancel_flag,
                writer,
            )
            .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt: None,
                cancelled,
                peak_vram_bytes,
            })
        }
        ModelFamily::Sdxl => {
            let (device_ordinal, metallib_path) = probe_metal_runtime_ready(sidecar_override);
            let mut all_checkpoints = vec![Arc::clone(&loaded.primary_checkpoint)];
            for (slot_name, slot) in &loaded.slots {
                if !is_slot_unbound(invoke, slot_name) {
                    all_checkpoints.push(Arc::clone(&slot.checkpoint));
                }
            }
            let (images, cancelled, peak_vram_bytes) = crate::sdxl_app::run_sdxl_real_gpu_pipeline(
                &invoke.request_id,
                Arc::clone(&loaded.primary_checkpoint),
                loaded.vae_checkpoint.clone(),
                &all_checkpoints,
                loaded.tokenizer.clone(),
                loaded.tokenizer_2.clone(),
                &loaded.warm_runner,
                device_ordinal,
                vram_budget_bytes,
                vram_cap_bytes,
                &metallib_path,
                params,
                sdxl_extras,
                &loaded.face_identity_bindings,
                false,
                &cancel_flag,
                writer,
            )
            .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt: None,
                cancelled,
                peak_vram_bytes,
            })
        }
        other => Err(unsupported_on_metal_err(other)),
    }
}

/// Resolve the optional `MiniMax-H3-Image-PE` (`expander`) slot only when
/// `prompt_upsampling` is explicitly enabled, so cold `prompt_upsampling = false` runs never read
/// checkpoint prompt assets and fire `Request::ModelNeed` for the 29 GB expander.
#[cfg(any(feature = "cuda", test))]
fn resolve_minimax_h3_image_expander(
    loaded: &LoadedConstruction,
    invoke: &executor_api::Invoke,
    prompt_upsampling: bool,
) -> Option<crate::minimax_h3_image_app::H3ImageExpanderSlot> {
    if !prompt_upsampling {
        return None;
    }
    let active_expander = loaded
        .expander_binding
        .as_ref()
        .filter(|_| {
            !loaded
                .slots
                .keys()
                .any(|k| slot_leaf_name(k) == "expander" && is_slot_unbound(invoke, k))
        })
        .and_then(|(snap, store, comp, ck)| {
            match crate::minimax_h3_image_app::H3ImageExpanderSlot::from_checkpoint(
                snap.clone(),
                store.clone(),
                comp.clone(),
                ck,
            ) {
                Ok(slot) => Some(slot),
                Err(err) => {
                    tracing::warn!(
                        "minimax-h3-image expander asset load failed ({err}); rendering prompt as written"
                    );
                    None
                }
            }
        });
    if active_expander.is_some() {
        return active_expander;
    }
    match open_invoke_source_checkpoints(invoke, &loaded.slots, loaded.store_root.as_deref()) {
        Ok(source_slots) => {
            for (param, ck) in source_slots {
                if slot_leaf_name(&param) != "expander" {
                    continue;
                }
                let Some(manifest) = invoke.sources.get(&param) else {
                    continue;
                };
                let Some(comp) = ck
                    .header()
                    .component("model")
                    .or_else(|| ck.header().components().first())
                else {
                    continue;
                };
                let store = invoke
                    .store
                    .clone()
                    .or_else(|| loaded.slots.values().find_map(|s| s.store_path.clone()))
                    .or_else(|| loaded.store_root.clone());
                match crate::minimax_h3_image_app::H3ImageExpanderSlot::from_checkpoint(
                    PathBuf::from(manifest.trim()),
                    store,
                    comp.name.clone(),
                    &ck,
                ) {
                    Ok(slot) => return Some(slot),
                    Err(err) => {
                        tracing::warn!(
                            "minimax-h3-image on_demand expander asset load failed ({err}); rendering prompt as written"
                        );
                    }
                }
            }
        }
        Err(err) => {
            tracing::warn!(
                "minimax-h3-image on_demand expander open failed ({err}); rendering prompt as written"
            );
        }
    }
    None
}

/// Resolve the optional FLUX.3 Klein official prompt upsampler (`flux-3-image-klein-pup`) slot
/// only when `prompt_upsampling` is explicitly enabled so cold `prompt_upsampling = false` runs
/// never trigger on-demand model downloads.
#[cfg(feature = "cuda")]
fn resolve_flux3_klein_expander(
    loaded: &LoadedConstruction,
    invoke: &executor_api::Invoke,
    prompt_upsampling: bool,
) -> Option<crate::flux3_klein_app::Flux3KleinExpanderSlot> {
    if !prompt_upsampling {
        return None;
    }
    if let Some((snap, store, comp, ck)) = loaded.expander_binding.as_ref().filter(|_| {
        !loaded
            .slots
            .keys()
            .any(|k| slot_leaf_name(k) == "expander" && is_slot_unbound(invoke, k))
    }) {
        let comp_name = ck
            .header()
            .component("model")
            .map(|c| c.name.clone())
            .unwrap_or_else(|| comp.clone());
        match crate::flux3_klein_app::Flux3KleinExpanderSlot::from_checkpoint(
            snap.clone(),
            store.clone(),
            comp_name,
            ck,
        ) {
            Ok(slot) => return Some(slot),
            Err(err) => {
                tracing::warn!(
                    "flux.3-klein expander asset load failed ({err}); rendering prompt as written"
                );
                return None;
            }
        }
    }
    if let Some((snap, store, comp)) = loaded.upsampler_binding.as_ref().filter(|_| {
        !loaded
            .slots
            .keys()
            .any(|k| slot_leaf_name(k) == "upsampler" && is_slot_unbound(invoke, k))
    }) {
        return Some(crate::flux3_klein_app::Flux3KleinExpanderSlot {
            snapshot: snap.clone(),
            store: store.clone(),
            component: comp.clone(),
            estimated_weight_bytes: 0,
            system_prompts: flux_3_klein::Flux3PupSystemPrompts::canonical(),
        });
    }
    match open_invoke_source_checkpoints(invoke, &loaded.slots, loaded.store_root.as_deref()) {
        Ok(source_slots) => {
            for (param, ck) in source_slots {
                let leaf = slot_leaf_name(&param);
                if leaf != "expander" && leaf != "upsampler" {
                    continue;
                }
                let Some(manifest) = invoke.sources.get(&param) else {
                    continue;
                };
                let Some(comp) = ck
                    .header()
                    .component("model")
                    .or_else(|| ck.header().components().first())
                else {
                    continue;
                };
                let store = invoke
                    .store
                    .clone()
                    .or_else(|| loaded.slots.values().find_map(|s| s.store_path.clone()))
                    .or_else(|| loaded.store_root.clone());
                match crate::flux3_klein_app::Flux3KleinExpanderSlot::from_checkpoint(
                    PathBuf::from(manifest.trim()),
                    store,
                    comp.name.clone(),
                    &ck,
                ) {
                    Ok(slot) => return Some(slot),
                    Err(err) => {
                        tracing::warn!(
                            "flux.3-klein on_demand expander asset load failed ({err}); rendering prompt as written"
                        );
                    }
                }
            }
        }
        Err(err) => {
            tracing::warn!(
                "flux.3-klein on_demand expander open failed ({err}); rendering prompt as written"
            );
        }
    }
    None
}

/// Resolve the optional P-Image-OSS (`p-h3-image`) official Qwen3.5-9B `prompt_upsampler` slot
/// only when `prompt_upsampling` is explicitly enabled. Supports both a dedicated `on_demand`
/// `expander` slot and the bundled `prompt_upsampler` component inside the primary checkpoint.
#[cfg(feature = "cuda")]
fn resolve_p_h3_image_expander(
    loaded: &LoadedConstruction,
    invoke: &executor_api::Invoke,
    prompt_upsampling: bool,
) -> Option<crate::p_h3_image_app::PH3ImageExpanderSlot> {
    if !prompt_upsampling {
        return None;
    }
    if let Some((snap, store, comp, ck)) = loaded.expander_binding.as_ref().filter(|_| {
        !loaded
            .slots
            .keys()
            .any(|k| slot_leaf_name(k) == "expander" && is_slot_unbound(invoke, k))
    }) {
        let comp_name = ck
            .header()
            .component("prompt_upsampler")
            .or_else(|| ck.header().component("model"))
            .map(|c| c.name.clone())
            .unwrap_or_else(|| comp.clone());
        return Some(crate::p_h3_image_app::PH3ImageExpanderSlot::from_checkpoint(
            snap.clone(),
            store.clone(),
            comp_name,
            ck,
        ));
    }
    match open_invoke_source_checkpoints(invoke, &loaded.slots, loaded.store_root.as_deref()) {
        Ok(source_slots) => {
            for (param, ck) in source_slots {
                if slot_leaf_name(&param) != "expander" {
                    continue;
                }
                let Some(manifest) = invoke.sources.get(&param) else {
                    continue;
                };
                let Some(comp) = ck
                    .header()
                    .component("prompt_upsampler")
                    .or_else(|| ck.header().component("model"))
                    .or_else(|| ck.header().components().first())
                else {
                    continue;
                };
                let store = invoke
                    .store
                    .clone()
                    .or_else(|| loaded.slots.values().find_map(|s| s.store_path.clone()))
                    .or_else(|| loaded.store_root.clone());
                return Some(crate::p_h3_image_app::PH3ImageExpanderSlot::from_checkpoint(
                    PathBuf::from(manifest.trim()),
                    store,
                    comp.name.clone(),
                    &ck,
                ));
            }
        }
        Err(err) => {
            tracing::warn!(
                "p-h3-image on_demand expander open failed ({err}); falling back to primary checkpoint component if present"
            );
        }
    }
    if loaded
        .primary_checkpoint
        .header()
        .component("prompt_upsampler")
        .is_some()
        && let Some((snap, store)) = loaded
            .slots
            .values()
            .find(|s| {
                s.snapshot_path.is_some()
                    && (Arc::ptr_eq(&s.checkpoint, &loaded.primary_checkpoint)
                        || s.checkpoint.id().sha256 == loaded.primary_checkpoint.id().sha256)
            })
            .and_then(|s| {
                s.snapshot_path.clone().map(|snap| {
                    (
                        snap,
                        s.store_path.clone().or_else(|| loaded.store_root.clone()),
                    )
                })
            })
    {
        return Some(crate::p_h3_image_app::PH3ImageExpanderSlot::from_checkpoint(
            snap,
            store,
            "prompt_upsampler".to_owned(),
            &loaded.primary_checkpoint,
        ));
    }
    None
}

/// Resolve the optional Ideogram 4.6 `magic_prompt_lora` slot only when `magic_prompt` is
/// explicitly enabled, so cold `magic_prompt = false` runs never read `system_prompts.json` and
/// fire `Request::ModelNeed` for an unused LoRA checkpoint.
#[cfg(any(feature = "cuda", test))]
fn resolve_ideogram46_magic_prompt(
    loaded: &LoadedConstruction,
    invoke: &executor_api::Invoke,
    magic_prompt: bool,
) -> Option<crate::ideogram_4_6_app::Ideogram46MagicPromptSlot> {
    if !magic_prompt {
        return None;
    }
    let active_magic_prompt = loaded
        .magic_prompt_lora_binding
        .as_ref()
        .filter(|_| {
            !loaded
                .slots
                .keys()
                .any(|k| slot_leaf_name(k) == "magic_prompt_lora" && is_slot_unbound(invoke, k))
        })
        .map(|(snap, store, comp, ck)| {
            crate::ideogram_4_6_app::Ideogram46MagicPromptSlot::from_checkpoint(
                snap.clone(),
                store.clone(),
                comp.clone(),
                ck,
            )
        });
    if active_magic_prompt.is_some() {
        return active_magic_prompt;
    }
    match open_invoke_source_checkpoints(invoke, &loaded.slots, loaded.store_root.as_deref()) {
        Ok(source_slots) => {
            for (param, ck) in source_slots {
                if slot_leaf_name(&param) != "magic_prompt_lora" {
                    continue;
                }
                let Some(manifest) = invoke.sources.get(&param) else {
                    continue;
                };
                let Some(comp) = ck
                    .header()
                    .component("model")
                    .or_else(|| ck.header().components().first())
                else {
                    continue;
                };
                let store = invoke
                    .store
                    .clone()
                    .or_else(|| loaded.slots.values().find_map(|s| s.store_path.clone()))
                    .or_else(|| loaded.store_root.clone());
                return Some(
                    crate::ideogram_4_6_app::Ideogram46MagicPromptSlot::from_checkpoint(
                        PathBuf::from(manifest.trim()),
                        store,
                        comp.name.clone(),
                        &ck,
                    ),
                );
            }
        }
        Err(err) => {
            tracing::warn!(
                "ideogram-4-6 on_demand magic_prompt_lora open failed ({err}); rendering prompt as written"
            );
        }
    }
    None
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_gpu_pipeline<W: Write + Send>(
    loaded: &mut LoadedConstruction,
    shared_flux2_vae: &SharedFlux2VaeCache,
    invoke: &executor_api::Invoke,
    devices: &str,
    target_devices: &[i32],
    ulysses_runtime: Arc<crate::ulysses_runtime::UlyssesRuntime>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    target_arch: SmArch,
    target_arch_explicit: bool,
    sidecar_override: Option<&Path>,
    params: &GenerationParams,
    flux2_extras: &Flux2RequestExtras,
    sdxl_extras: &SdxlRequestExtras,
    qwen2_extras: &QwenImage2RequestExtras,
    flux3_klein_extras: &Flux3KleinRequestExtras,
    krea2_extras: &Krea2RequestExtras,
    moss_image_extras: &MossImageRequestExtras,
    fibo2_extras: &Fibo2RequestExtras,
    ideogram46_extras: &Ideogram46RequestExtras,
    anima_extras: &AnimaRequestExtras,
    hidream_o1_extras: &HiDreamO1RequestExtras,
    hunyuan_image_3_extras: &HunyuanImage3RequestExtras,
    h3_image_req: Option<&MinimaxH3ImageRequest>,
    ph3_image_req: Option<&PH3ImageRequest>,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> std::result::Result<ExecutionOutcome, InvokeError> {
    let variant_name = loaded.variant_name();
    let (device_ordinal, sidecar_path) = probe_cuda_runtime_ready(
        loaded,
        devices,
        target_arch,
        target_arch_explicit,
        sidecar_override,
    )?;

    match loaded.family() {
        ModelFamily::Flux2 => {
            let (active_dit, active_vae) =
                select_active_dit_and_vae(loaded, invoke, params.turbo);
            let lora_slots = extract_flux2_lora_slots(
                &variant_name,
                params.turbo,
                &active_dit,
                loaded
                    .slots
                    .iter()
                    .filter(|(k, _)| !is_slot_unbound(invoke, k))
                    .map(|(k, s)| (k.as_str(), &s.checkpoint)),
            );
            let (images, cancelled, peak_vram_bytes) = flux2_app::run_flux2_real_gpu_pipeline(
                &invoke.request_id,
                &variant_name,
                active_dit,
                active_vae,
                &lora_slots,
                &loaded.warm_runner,
                shared_flux2_vae,
                device_ordinal,
                vram_budget_bytes,
                vram_cap_bytes,
                &sidecar_path,
                params,
                flux2_extras,
                &loaded.face_identity_bindings,
                llm_cfg,
                llm_cache,
                precomputed_override,
                &cancel_flag,
                writer,
            )
            .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt: None,
                cancelled,
                peak_vram_bytes,
            })
        }
        ModelFamily::Sdxl => {
            let mut all_checkpoints = vec![Arc::clone(&loaded.primary_checkpoint)];
            for (slot_name, slot) in &loaded.slots {
                if !is_slot_unbound(invoke, slot_name) {
                    all_checkpoints.push(Arc::clone(&slot.checkpoint));
                }
            }
            let (images, cancelled, peak_vram_bytes) = crate::sdxl_app::run_sdxl_real_gpu_pipeline(
                &invoke.request_id,
                Arc::clone(&loaded.primary_checkpoint),
                loaded.vae_checkpoint.clone(),
                &all_checkpoints,
                loaded.tokenizer.clone(),
                loaded.tokenizer_2.clone(),
                &loaded.warm_runner,
                device_ordinal,
                vram_budget_bytes,
                vram_cap_bytes,
                &sidecar_path,
                params,
                sdxl_extras,
                &loaded.face_identity_bindings,
                false,
                &cancel_flag,
                writer,
            )
            .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt: None,
                cancelled,
                peak_vram_bytes,
            })
        }
        ModelFamily::QwenImage2 => {
            let (active_dit, active_vae) =
                select_active_dit_and_vae(loaded, invoke, params.turbo);
            let adapter_slots = crate::qwen_image_2_app::extract_qwen_image_2_adapter_slots(
                &active_dit,
                loaded
                    .slots
                    .iter()
                    .filter(|(k, _)| {
                        !is_slot_unbound(invoke, k)
                            && (params.turbo || slot_leaf_name(k) != "turbo_lora")
                    })
                    .map(|(k, s)| (k.as_str(), &s.checkpoint)),
            );
            let mut expander_slots = crate::qwen_image_2_app::QwenImage2ExpanderSlots::default();
            if qwen2_extras.prompt_upsampling && !qwen2_extras.upscale {
                let wanted_leaf = if qwen2_extras.reference_images.is_empty() {
                    "expander_t2i"
                } else {
                    "expander_i2i"
                };
                let mut resolved_expander: Option<crate::qwen_image_2_app::QwenImage2ExpanderSlot> =
                    loaded
                        .slots
                        .iter()
                        .find(|(k, _)| {
                            slot_leaf_name(k) == wanted_leaf && !is_slot_unbound(invoke, k)
                        })
                        .and_then(|(_, s)| {
                            let comp = s
                                .checkpoint
                                .header()
                                .component("model")
                                .or_else(|| s.checkpoint.header().components().first())?;
                            let snap =
                                PathBuf::from(format!("sha256:{}", s.checkpoint.id().sha256));
                            let store = s.store_path.clone().or_else(|| loaded.store_root.clone());
                            match crate::qwen_image_2_app::QwenImage2ExpanderSlot::from_checkpoint(
                                snap,
                                store,
                                comp.name.clone(),
                                &s.checkpoint,
                            ) {
                                Ok(slot) => Some(slot),
                                Err(err) => {
                                    tracing::warn!(
                                        slot = wanted_leaf,
                                        "qwen-image-2 expander asset load failed ({err}); rendering prompt as written"
                                    );
                                    None
                                }
                            }
                        });
                if resolved_expander.is_none() {
                    match open_invoke_source_checkpoints(
                        invoke,
                        &loaded.slots,
                        loaded.store_root.as_deref(),
                    ) {
                        Ok(source_slots) => {
                            for (param, ck) in source_slots {
                                if slot_leaf_name(&param) != wanted_leaf {
                                    continue;
                                }
                                let Some(manifest) = invoke.sources.get(&param) else {
                                    continue;
                                };
                                let Some(comp) = ck
                                    .header()
                                    .component("model")
                                    .or_else(|| ck.header().components().first())
                                else {
                                    continue;
                                };
                                let store = invoke
                                    .store
                                    .clone()
                                    .or_else(|| {
                                        loaded
                                            .slots
                                            .values()
                                            .find_map(|s| s.store_path.clone())
                                    })
                                    .or_else(|| loaded.store_root.clone());
                                match crate::qwen_image_2_app::QwenImage2ExpanderSlot::from_checkpoint(
                                    PathBuf::from(manifest.trim()),
                                    store,
                                    comp.name.clone(),
                                    &ck,
                                ) {
                                    Ok(slot) => {
                                        resolved_expander = Some(slot);
                                        break;
                                    }
                                    Err(err) => {
                                        tracing::warn!(
                                            slot = wanted_leaf,
                                            "qwen-image-2 on_demand expander asset load failed ({err}); rendering prompt as written"
                                        );
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            tracing::warn!(
                                slot = wanted_leaf,
                                "qwen-image-2 on_demand expander open failed ({err}); rendering prompt as written"
                            );
                        }
                    }
                }
                if wanted_leaf == "expander_i2i" {
                    expander_slots.i2i = resolved_expander;
                } else {
                    expander_slots.t2i = resolved_expander;
                }
            }
            let (images, rewritten_prompt, cancelled, peak_vram_bytes) =
                crate::qwen_image_2_app::run_qwen_image_2_real_gpu_pipeline(
                    &invoke.request_id,
                    active_dit,
                    active_vae,
                    &adapter_slots,
                    &loaded.warm_runner,
                    device_ordinal,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    &sidecar_path,
                    params,
                    qwen2_extras,
                    &loaded.face_identity_bindings,
                    llm_cfg,
                    &expander_slots,
                    llm_cache,
                    cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt,
                cancelled,
                peak_vram_bytes,
            })
        }
        ModelFamily::MinimaxH3Image => {
            let owned_req;
            let req_ref = match h3_image_req {
                Some(r) => r,
                None => {
                    owned_req = MinimaxH3ImageRequest::from_payload(
                        &json!({}),
                        &invoke.entrypoint,
                        &BTreeMap::new(),
                    )
                    .map_err(InvokeError::ExecutionFailed)?;
                    &owned_req
                }
            };
            let lora_slots = crate::lora_slots::extract_transformer_lora_slots(
                &loaded.primary_checkpoint,
                loaded
                    .slots
                    .iter()
                    .filter(|(k, _)| {
                        !is_slot_unbound(invoke, k)
                            && !matches!(slot_leaf_name(k), "full" | "model")
                    })
                    .map(|(k, s)| (k.as_str(), &s.checkpoint)),
            );
            let active_expander =
                resolve_minimax_h3_image_expander(loaded, invoke, req_ref.prompt_upsampling);
            let effective_devices = if target_devices.is_empty() {
                vec![device_ordinal]
            } else {
                target_devices.to_vec()
            };
            let (images, rewritten_prompt, cancelled, peak_vram_bytes) =
                crate::minimax_h3_image_app::run_minimax_h3_image_real_gpu_pipeline(
                    &invoke.request_id,
                    req_ref,
                    Arc::clone(&loaded.primary_checkpoint),
                    loaded.vae_checkpoint.clone(),
                    &lora_slots,
                    &loaded.warm_runner,
                    device_ordinal,
                    &effective_devices,
                    Some(ulysses_runtime),
                    vram_budget_bytes,
                    vram_cap_bytes,
                    &sidecar_path,
                    &loaded.face_identity_bindings,
                    llm_cfg,
                    active_expander.as_ref(),
                    llm_cache,
                    cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt,
                cancelled,
                peak_vram_bytes,
            })
        }
        ModelFamily::PH3Image => {
            let owned_req;
            let req_ref = match ph3_image_req {
                Some(r) => r,
                None => {
                    owned_req = PH3ImageRequest::from_payload(
                        &json!({}),
                        &invoke.entrypoint,
                        &BTreeMap::new(),
                    )
                    .map_err(InvokeError::ExecutionFailed)?;
                    &owned_req
                }
            };
            let lora_slots = crate::lora_slots::extract_transformer_lora_slots(
                &loaded.primary_checkpoint,
                loaded
                    .slots
                    .iter()
                    .filter(|(k, _)| {
                        !is_slot_unbound(invoke, k)
                            && !matches!(slot_leaf_name(k), "full" | "model")
                    })
                    .map(|(k, s)| (k.as_str(), &s.checkpoint)),
            );
            let active_expander =
                resolve_p_h3_image_expander(loaded, invoke, req_ref.prompt_upsampling);
            let (images, rewritten_prompt, cancelled, peak_vram_bytes) =
                crate::p_h3_image_app::run_p_h3_image_real_gpu_pipeline(
                    &invoke.request_id,
                    req_ref,
                    Arc::clone(&loaded.primary_checkpoint),
                    loaded.text_connector_checkpoint.clone(),
                    loaded.vae_checkpoint.clone(),
                    &lora_slots,
                    &loaded.warm_runner,
                    device_ordinal,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    &sidecar_path,
                    &loaded.face_identity_bindings,
                    llm_cfg,
                    active_expander.as_ref(),
                    llm_cache,
                    cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt,
                cancelled,
                peak_vram_bytes,
            })
        }
        ModelFamily::Flux3Klein => {
            let (active_dit, active_vae) =
                select_active_dit_and_vae(loaded, invoke, params.turbo);
            let lora_slots = crate::lora_slots::extract_transformer_lora_slots(
                &active_dit,
                loaded
                    .slots
                    .iter()
                    .filter(|(k, _)| {
                        !is_slot_unbound(invoke, k)
                            && !matches!(slot_leaf_name(k), "full" | "model")
                    })
                    .map(|(k, s)| (k.as_str(), &s.checkpoint)),
            );
            let active_expander = resolve_flux3_klein_expander(
                loaded,
                invoke,
                flux3_klein_extras.prompt_upsampling,
            );
            let (images, rewritten_prompt, cancelled, peak_vram_bytes) =
                crate::flux3_klein_app::run_flux3_klein_real_gpu_pipeline(
                    &invoke.request_id,
                    active_dit,
                    active_vae,
                    &lora_slots,
                    &loaded.warm_runner,
                    shared_flux2_vae,
                    device_ordinal,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    &sidecar_path,
                    params,
                    flux3_klein_extras,
                    &loaded.face_identity_bindings,
                    llm_cfg,
                    active_expander.as_ref(),
                    llm_cache,
                    cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt,
                cancelled,
                peak_vram_bytes,
            })
        }
        ModelFamily::Krea2 => {
            let (active_dit, active_vae) =
                select_active_dit_and_vae(loaded, invoke, params.turbo);
            let adapter_slots = crate::krea2_app::extract_krea2_adapter_slots(
                &active_dit,
                loaded
                    .slots
                    .iter()
                    .filter(|(k, _)| !is_slot_unbound(invoke, k))
                    .map(|(k, s)| (k.as_str(), &s.checkpoint)),
                krea2_extras,
            );
            let (images, cancelled, peak_vram_bytes) =
                crate::krea2_app::run_krea2_real_gpu_pipeline(
                    &invoke.request_id,
                    active_dit,
                    active_vae,
                    &adapter_slots,
                    &loaded.warm_runner,
                    device_ordinal,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    &sidecar_path,
                    params,
                    krea2_extras,
                    &loaded.face_identity_bindings,
                    llm_cfg,
                    llm_cache,
                    cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt: None,
                cancelled,
                peak_vram_bytes,
            })
        }
        ModelFamily::MossImage => {
            // `moss-image/generate` & `moss-image/image` declare `edit_lora` (and control LoRAs)
            // as `weights: true` (`Weights`) slots, so Engine delivers them per-invoke in
            // `Invoke.sources` rather than `Load.models`. Open any bound `invoke.sources`
            // checkpoints and chain them alongside `loaded.slots` so `chinoll/moss-image-edit`
            // is actually applied in edit mode.
            let source_slots = open_invoke_source_checkpoints(
                invoke,
                &loaded.slots,
                loaded.store_root.as_deref(),
            )
            .map_err(map_strassen_invoke_err)?;
            let lora_slots = crate::moss_image_app::extract_moss_image_lora_slots(
                &loaded.primary_checkpoint,
                moss_image_extras.is_edit(),
                loaded
                    .slots
                    .iter()
                    .filter(|(k, _)| !is_slot_unbound(invoke, k))
                    .map(|(k, s)| (k.as_str(), &s.checkpoint))
                    .chain(source_slots.iter().map(|(k, ck)| (k.as_str(), ck))),
            );
            let (images, rewritten_prompt, cancelled, peak_vram_bytes) =
                crate::moss_image_app::run_moss_image_real_gpu_pipeline(
                    &invoke.request_id,
                    Arc::clone(&loaded.primary_checkpoint),
                    loaded.vae_checkpoint.clone(),
                    &lora_slots,
                    &loaded.warm_runner,
                    device_ordinal,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    &sidecar_path,
                    params,
                    moss_image_extras,
                    &loaded.face_identity_bindings,
                    llm_cfg,
                    llm_cache,
                    cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt,
                cancelled,
                peak_vram_bytes,
            })
        }
        ModelFamily::HunyuanImage3 => {
            // Canvas box `image` binds both `image.models.full` (`!request.turbo`) and
            // `image.models.model` (`request.turbo`) as on-demand checkpoints; pick the active
            // bound checkpoint cleanly without opening unbound sibling slots, and extract any
            // bound PEFT LoRA slots targeting `qkv_proj` / `o_proj`.
            let (active_dit, _active_vae) =
                select_active_dit_and_vae(loaded, invoke, params.turbo);
            let lora_slots = extract_hunyuan_image_3_lora_slots(
                &active_dit,
                loaded
                    .slots
                    .iter()
                    .filter(|(k, _)| {
                        !is_slot_unbound(invoke, k)
                            && !matches!(slot_leaf_name(k), "full" | "model")
                    })
                    .map(|(k, v)| (k.as_str(), &v.checkpoint)),
            );
            let (images, rewritten_prompt, cancelled, peak_vram_bytes) =
                crate::hunyuan_image_3_app::run_hunyuan_image_3_real_gpu_pipeline(
                    &invoke.request_id,
                    active_dit,
                    &lora_slots,
                    &loaded.warm_runner,
                    device_ordinal,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    &sidecar_path,
                    params,
                    hunyuan_image_3_extras,
                    &loaded.face_identity_bindings,
                    cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt,
                cancelled,
                peak_vram_bytes,
            })
        }
        ModelFamily::Fibo2 => {
            // Canvas box `image` binds both `image.models.full` (`!request.turbo`) and
            // `image.models.model` (`request.turbo`) as on-demand DiT slots; pick the bound
            // active checkpoint and never open unbound sibling slots.
            let (active_dit, active_vae) =
                select_active_dit_and_vae(loaded, invoke, params.turbo);
            let lora_slots = extract_fibo2_lora_slots(
                &active_dit,
                loaded
                    .slots
                    .iter()
                    .filter(|(k, _)| {
                        !is_slot_unbound(invoke, k)
                            && !matches!(slot_leaf_name(k), "full" | "model")
                    })
                    .map(|(k, v)| (k.as_str(), &v.checkpoint)),
            );
            let active_upsampler = loaded.upsampler_binding.as_ref().filter(|_| {
                !loaded
                    .slots
                    .keys()
                    .any(|k| slot_leaf_name(k) == "upsampler" && is_slot_unbound(invoke, k))
            });
            let active_edit_upsampler = loaded.edit_upsampler_binding.as_ref().filter(|_| {
                !loaded
                    .slots
                    .keys()
                    .any(|k| slot_leaf_name(k) == "edit_upsampler" && is_slot_unbound(invoke, k))
            });
            let (images, rewritten_prompt, cancelled, peak_vram_bytes) =
                crate::fibo2_app::run_fibo2_real_gpu_pipeline(
                    &invoke.request_id,
                    active_dit,
                    active_vae,
                    &lora_slots,
                    &loaded.warm_runner,
                    shared_flux2_vae,
                    device_ordinal,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    &sidecar_path,
                    params,
                    fibo2_extras,
                    &loaded.face_identity_bindings,
                    llm_cfg,
                    active_upsampler,
                    active_edit_upsampler,
                    llm_cache,
                    cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt,
                cancelled,
                peak_vram_bytes,
            })
        }
        ModelFamily::Ideogram46 => {
            let (active_dit, active_vae) =
                select_active_dit_and_vae(loaded, invoke, params.turbo);
            let lora_slots = extract_ideogram46_lora_slots(
                &active_dit,
                loaded
                    .slots
                    .iter()
                    .filter(|(k, _)| {
                        !is_slot_unbound(invoke, k)
                            && !matches!(slot_leaf_name(k), "full" | "model")
                    })
                    .map(|(k, v)| (k.as_str(), &v.checkpoint)),
            );
            let active_magic_prompt =
                resolve_ideogram46_magic_prompt(loaded, invoke, ideogram46_extras.magic_prompt);
            let (images, rewritten_prompt, cancelled, peak_vram_bytes) =
                crate::ideogram_4_6_app::run_ideogram46_real_gpu_pipeline(
                    &invoke.request_id,
                    active_dit,
                    active_vae,
                    &lora_slots,
                    &loaded.warm_runner,
                    shared_flux2_vae,
                    device_ordinal,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    &sidecar_path,
                    params,
                    ideogram46_extras,
                    &loaded.face_identity_bindings,
                    llm_cfg,
                    active_magic_prompt.as_ref(),
                    llm_cache,
                    cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt,
                cancelled,
                peak_vram_bytes,
            })
        }
        ModelFamily::Anima => {
            let conditioner_checkpoint = loaded
                .slots
                .values()
                .find(|s| {
                    s.checkpoint
                        .header()
                        .component(anima::ANIMA_CONDITIONER_COMPONENT)
                        .is_some()
                })
                .map(|s| Arc::clone(&s.checkpoint));
            let lora_sources = crate::anima_app::extract_anima_lora_sources(
                &loaded.primary_checkpoint,
                loaded
                    .slots
                    .iter()
                    .map(|(k, s)| (k.as_str(), &s.checkpoint)),
                &anima_extras.loras,
            )
            .map_err(map_strassen_invoke_err)?;
            let (images, cancelled, peak_vram_bytes) =
                crate::anima_app::run_anima_real_gpu_pipeline(
                    &invoke.request_id,
                    Arc::clone(&loaded.primary_checkpoint),
                    loaded.vae_checkpoint.clone(),
                    conditioner_checkpoint,
                    loaded.tokenizer_2.as_ref(),
                    &lora_sources,
                    &loaded.warm_runner,
                    device_ordinal,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    &sidecar_path,
                    params,
                    anima_extras,
                    &loaded.face_identity_bindings,
                    llm_cfg,
                    llm_cache,
                    cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt: None,
                cancelled,
                peak_vram_bytes,
            })
        }
        ModelFamily::HiDreamO1 => {
            let (images, cancelled, peak_vram_bytes) =
                crate::hidream_o1_app::run_hidream_o1_real_gpu_pipeline(
                    &invoke.request_id,
                    Arc::clone(&loaded.primary_checkpoint),
                    loaded.tokenizer.as_ref(),
                    &loaded.warm_runner,
                    device_ordinal,
                    vram_budget_bytes,
                    vram_cap_bytes,
                    &sidecar_path,
                    params,
                    hidream_o1_extras,
                    &loaded.face_identity_bindings,
                    cancel_flag,
                    writer,
                )
                .map_err(map_strassen_invoke_err)?;
            Ok(ExecutionOutcome {
                images,
                rewritten_prompt: None,
                cancelled,
                peak_vram_bytes,
            })
        }
        other => Err(InvokeError::CudaUnavailable(format!(
            "live GPU invoke runner for {other:?} ({variant_name}) is not wired yet"
        ))),
    }
}

/// Resolve the logical CUDA device ordinal (for `cuDeviceGet`) given `Start.devices` and an
/// optional `CUDA_VISIBLE_DEVICES` mask.
///
/// When `launch_identity` isolates a multi-GPU worker for physical GPU 1 via
/// `CUDA_VISIBLE_DEVICES=1` while passing `Start.devices = "1"` (or `"cuda:1"`), GPU 1 is logical
/// ordinal `0` inside the child process. Passing raw `1` to `cuDeviceGet` would fail with
/// `CUDA_ERROR_INVALID_DEVICE (101)`.
fn resolve_cuda_device_ordinal(devices: &str, cuda_visible_devices: Option<&str>) -> i32 {
    let token = devices
        .split(',')
        .map(str::trim)
        .find(|s| !s.is_empty())
        .map(|s| s.strip_prefix("cuda:").unwrap_or(s))
        .unwrap_or("");
    if token.is_empty() {
        return 0;
    }

    if let Some(cvd) = cuda_visible_devices {
        let visible: Vec<&str> = cvd
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if !visible.is_empty() {
            if let Some(pos) = visible.iter().position(|&v| v == token) {
                return pos as i32;
            }
            if let Ok(idx) = token.parse::<i32>()
                && idx >= 0
                && (idx as usize) < visible.len()
            {
                return idx;
            }
            return 0;
        }
    }

    token.parse::<i32>().ok().filter(|&d| d >= 0).unwrap_or(0)
}

fn parse_first_cuda_device(devices: &str) -> i32 {
    let cvd = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    resolve_cuda_device_ordinal(devices, cvd.as_deref())
}

fn parse_all_cuda_devices(devices: &str) -> Vec<i32> {
    let cvd = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let mut ordinals = Vec::new();
    for token in devices.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let ord = resolve_cuda_device_ordinal(token, cvd.as_deref());
        if !ordinals.contains(&ord) {
            ordinals.push(ord);
        }
    }
    if ordinals.is_empty() {
        ordinals.push(parse_first_cuda_device(devices));
    }
    ordinals
}

#[derive(Debug, PartialEq, Eq)]
enum InvokeDeviceError {
    InvalidTargetDevices(String),
    UnsupportedMultiGpu(String),
}

/// Resolve and validate the executor-visible logical CUDA ordinals for an `Invoke`.
///
/// Enforces fail-closed invariants across every invoke path (`wasm_plugin`, `quantize`, and
/// native model dispatch):
/// - Rejects negative or duplicate ordinals in `Invoke.target_devices` (`InvalidTargetDevices`).
/// - Rejects any `> 1` device request (`UnsupportedMultiGpu`) unless `(target_family,
///   target_entrypoint, degree)` is truthfully supported by compiled-in Ulysses multi-rank
///   execution (`crate::ulysses_runtime::supports_multi_gpu_target`).
/// - Checks raw token count AND distinct resolved logical ordinals on `Start.devices` so `"0,1"`
///   or `"GPU-aaaa,GPU-bbbb"` under single-GPU `CUDA_VISIBLE_DEVICES` never silently collapses to
///   `[0]`.
fn resolve_and_validate_invoke_devices(
    session_devices: &str,
    invoke_target_devices: &[i32],
    cuda_visible_devices: Option<&str>,
    target_family: Option<&str>,
    target_entrypoint: &str,
    target_label: &str,
) -> std::result::Result<(String, Vec<i32>), InvokeDeviceError> {
    let supported_degrees: Vec<u32> = target_family
        .and_then(|fam| crate::ulysses_runtime::lookup_parallel_capability(fam, target_entrypoint))
        .map(|cap| cap.supported_degrees)
        .unwrap_or_else(|| vec![1]);
    let supports_multi_gpu = |degree: usize| -> bool {
        target_family.is_some_and(|fam| {
            crate::ulysses_runtime::supports_multi_gpu_target(fam, target_entrypoint, degree)
        })
    };
    let visible: Vec<&str> = cuda_visible_devices
        .map(|cvd| cvd.split(',').map(str::trim).filter(|s| !s.is_empty()).collect())
        .unwrap_or_default();
    let format_spec_for = |devs: &[i32]| -> String {
        devs.iter()
            .map(|&d| {
                visible
                    .get(d as usize)
                    .map(|&tok| tok.to_owned())
                    .unwrap_or_else(|| d.to_string())
            })
            .collect::<Vec<_>>()
            .join(",")
    };

    if !invoke_target_devices.is_empty() {
        if invoke_target_devices.iter().any(|&d| d < 0) {
            return Err(InvokeDeviceError::InvalidTargetDevices(format!(
                "Invoke.target_devices contains negative GPU ordinal(s): {invoke_target_devices:?}"
            )));
        }
        let mut devs = invoke_target_devices.to_vec();
        devs.sort_unstable();
        if devs.windows(2).any(|w| w[0] == w[1]) {
            return Err(InvokeDeviceError::InvalidTargetDevices(format!(
                "Invoke.target_devices contains duplicate GPU ordinal(s): {invoke_target_devices:?}"
            )));
        }
        if devs.len() > 1 && !supports_multi_gpu(devs.len()) {
            return Err(InvokeDeviceError::UnsupportedMultiGpu(format!(
                "multi-GPU execution on devices {devs:?} is not supported for {target_label}: supported degrees are {supported_degrees:?}"
            )));
        }
        // Format `spec` using the matching `CUDA_VISIBLE_DEVICES` token for each logical ordinal
        // so downstream `resolve_cuda_device_ordinal(&spec, cvd)` never double-remaps under
        // partitioned or reordered masks (e.g. `CVD="1,2"` + logical `[1]` -> `"2"` -> `1`).
        let spec = format_spec_for(&devs);
        return Ok((spec, devs));
    }

    let raw_tokens: Vec<&str> = session_devices
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if raw_tokens.is_empty() {
        return Ok((String::new(), Vec::new()));
    }
    if raw_tokens.len() > 1 {
        if !supports_multi_gpu(raw_tokens.len()) {
            return Err(InvokeDeviceError::UnsupportedMultiGpu(format!(
                "multi-GPU execution on Start.devices {session_devices:?} is not supported for {target_label}: supported degrees are {supported_degrees:?}"
            )));
        }
        let mut devs = Vec::with_capacity(raw_tokens.len());
        for tok in &raw_tokens {
            let ord = resolve_cuda_device_ordinal(tok, cuda_visible_devices);
            if !devs.contains(&ord) {
                devs.push(ord);
            }
        }
        devs.sort_unstable();
        if devs.len() != raw_tokens.len() {
            return Err(InvokeDeviceError::UnsupportedMultiGpu(format!(
                "Start.devices {session_devices:?} requires {} distinct visible GPUs for {target_label}, but CUDA_VISIBLE_DEVICES resolved only {devs:?}",
                raw_tokens.len()
            )));
        }
        let spec = format_spec_for(&devs);
        return Ok((spec, devs));
    }
    let ord = resolve_cuda_device_ordinal(raw_tokens[0], cuda_visible_devices);
    Ok((session_devices.to_owned(), vec![ord]))
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn resolve_override_sidecar(path: &Path, arch: SmArch) -> Option<PathBuf> {
    if path.as_os_str().is_empty() {
        return None;
    }
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    if path.is_dir() {
        let candidate = path.join(arch.sidecar_filename());
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Deterministic sidecar discovery with explicit inputs (for unit tests without mutating env vars):
/// 1. `override_path` (`--sidecar`, file or directory),
/// 2. `cozy_env_override` (`COZY_STRASSEN_SIDECAR`, file or directory),
/// 3. `strassen::kernels::catalog::sidecar_search_candidates_with` (`STRASSEN_SIDECAR_PATH` as file
///    or directory, `<exe_dir>`, `<exe_dir>/../lib/cozy/strassen/`, `/usr/local/lib/cozy/strassen/`,
///    `~/.cozy/runtime/strassen/`, `crates/strassen/kernels/`),
/// 4. `kernel_cache_dir` (`COZY_KERNEL_CACHE`),
/// 5. `cwd_dir`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn discover_sidecar_path_with(
    override_path: Option<&Path>,
    cozy_env_override: Option<&Path>,
    strassen_env_override: Option<&Path>,
    exe_dir: Option<&Path>,
    home_dir: Option<&Path>,
    kernel_cache_dir: Option<&Path>,
    cwd_dir: Option<&Path>,
    arch: SmArch,
) -> Option<PathBuf> {
    if let Some(found) = override_path.and_then(|p| resolve_override_sidecar(p, arch)) {
        return Some(found);
    }
    if let Some(found) = cozy_env_override.and_then(|p| resolve_override_sidecar(p, arch)) {
        return Some(found);
    }
    if let Some(found) = strassen::internal::kernels::catalog::sidecar_search_candidates_with(
        arch,
        cfg!(target_os = "windows"),
        strassen_env_override,
        exe_dir,
        home_dir,
    )
    .into_iter()
    .find(|p| p.is_file())
    {
        return Some(found);
    }
    let filename = arch.sidecar_filename();
    if let Some(cache) = kernel_cache_dir {
        let candidate = cache.join(&filename);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    if let Some(cwd) = cwd_dir {
        let candidate = cwd.join(&filename);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn discover_sidecar_path(override_path: Option<&Path>, arch: SmArch) -> Option<PathBuf> {
    if let Some(found) = override_path.and_then(|p| resolve_override_sidecar(p, arch)) {
        return Some(found);
    }
    if let Some(env_p) = std::env::var_os("COZY_STRASSEN_SIDECAR")
        && let Some(found) = resolve_override_sidecar(Path::new(&env_p), arch)
    {
        return Some(found);
    }
    if let Some(found) = strassen::internal::kernels::catalog::discover_sidecar_path(arch) {
        return Some(found);
    }
    let filename = arch.sidecar_filename();
    if let Some(cache) = std::env::var_os("COZY_KERNEL_CACHE") {
        let candidate = PathBuf::from(cache).join(&filename);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let cwd_candidate = PathBuf::from(&filename);
    cwd_candidate.is_file().then_some(cwd_candidate)
}

/// Create an exclusively-owned, non-predictable working directory under a validated base dir.
fn create_unique_work_dir(base: &Path) -> io::Result<PathBuf> {
    validate_spool_dir(base)?;
    static WORK_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    for _ in 0..32 {
        let seq = WORK_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let nonce = mix64(nanos ^ (u64::from(std::process::id()) << 16) ^ seq);
        let dir = base.join(format!(".h3-work-{nonce:016x}"));
        match fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!("failed to allocate unique H3 work dir under {:?}", base),
    ))
}

/// Crate-internal wrapper for spool directory validation (reused by `minimax_h3_app`).
pub(crate) fn validate_spool_dir_pub(spool: &Path) -> io::Result<()> {
    validate_spool_dir(spool)
}

/// Crate-internal wrapper for symlink-checked spool writes (reused by `minimax_h3_app`).
pub(crate) fn write_spool_file_checked_pub(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_spool_file_checked(path, bytes)
}

/// Validate `invoke.spool` before creating or writing any artifact: reject empty paths,
/// `..` parent traversals, and symlinks (matching TensorD's `O_NOFOLLOW` spool custody).
fn validate_spool_dir(spool: &Path) -> io::Result<()> {
    if spool.as_os_str().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invoke.spool path must not be empty",
        ));
    }
    if spool.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "invoke.spool {:?} must not contain parent-directory traversal (`..`)",
                spool
            ),
        ));
    }
    match fs::symlink_metadata(spool) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invoke.spool {:?} must not be a symlink", spool),
                ));
            }
            if !meta.file_type().is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invoke.spool {:?} exists and is not a directory", spool),
                ));
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            fs::create_dir_all(spool)?;
        }
        Err(e) => return Err(e),
    }
    Ok(())
}

/// Atomically replace `dest` with sibling temp file `tmp_path` on Unix; on Windows, retry
/// transient sharing/AV holds via `platform::durable::rename_over` and remove a pre-existing
/// non-symlink destination if overwrite is refused.
fn replace_spool_file(tmp_path: &Path, dest: &Path) -> io::Result<()> {
    #[cfg(not(windows))]
    {
        fs::rename(tmp_path, dest)
    }
    #[cfg(windows)]
    {
        match platform::durable::rename_over(tmp_path, dest) {
            Ok(()) => Ok(()),
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::AlreadyExists | io::ErrorKind::PermissionDenied
                ) =>
            {
                match fs::symlink_metadata(dest) {
                    Ok(meta) if meta.file_type().is_symlink() => Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("refusing to write through symlinked spool file {:?}", dest),
                    )),
                    Ok(_) => {
                        match fs::remove_file(dest) {
                            Ok(()) => {}
                            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                            Err(_) => return Err(err),
                        }
                        platform::durable::rename_over(tmp_path, dest)
                    }
                    Err(_) => Err(err),
                }
            }
            Err(err) => Err(err),
        }
    }
}

/// Refuse to overwrite a pre-existing symlink inside the spool directory and write atomically
/// via an exclusively-created (`create_new` + `O_NOFOLLOW`) sibling temp file + `fs::rename`.
fn write_spool_file_checked(path: &Path, bytes: &[u8]) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("refusing to write through symlinked spool file {:?}", path),
            ));
        }
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }

    let parent = path.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("spool file {:?} has no parent directory", path),
        )
    })?;
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    for _ in 0..32 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let nonce = mix64(nanos ^ (u64::from(std::process::id()) << 16) ^ seq);
        let tmp_path = parent.join(format!(".{file_name}.{nonce:016x}.tmp"));
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.custom_flags(0x20000); // O_NOFOLLOW on Linux x86_64
        }
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.custom_flags(0x10000); // O_NOFOLLOW on Linux aarch64
        }
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.custom_flags(0x0100); // O_NOFOLLOW on macOS
        }
        match opts.open(&tmp_path) {
            Ok(mut file) => {
                if let Err(err) = file.write_all(bytes).and_then(|()| file.flush()) {
                    drop(file);
                    let _ = fs::remove_file(&tmp_path);
                    return Err(err);
                }
                drop(file);
                if let Err(err) = replace_spool_file(&tmp_path, path) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(err);
                }
                return Ok(());
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }

    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!(
            "failed to allocate unique atomic temp file for spool artifact {:?}",
            path
        ),
    ))
}

/// Write PNG/WebP artifact files into `<spool>/image-{i}` and the canonical `result.canonical`
/// document, returning `(ResultRef, Vec<Output>)` matching TensorD's exact wire & custody rules.
fn write_invoke_outputs_with_format(
    invoke: &executor_api::Invoke,
    schema: &OutputSchema,
    variant_name: &str,
    params: &GenerationParams,
    images: &[GeneratedImage],
    format: ImageFormat,
) -> io::Result<(ResultRef, Vec<Output>)> {
    validate_spool_dir(&invoke.spool)?;
    let media_type = format.media_type();

    let mut total_bytes = 0u64;
    let mut outputs = Vec::with_capacity(images.len());
    let mut asset_objects = Vec::with_capacity(images.len());

    for (idx, img) in images.iter().enumerate() {
        let size_bytes = img.png_bytes.len() as u64;
        total_bytes = total_bytes.saturating_add(size_bytes);
        if invoke.max_output_bytes > 0 && total_bytes > invoke.max_output_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "encoded output bytes ({total_bytes}) exceed max_output_bytes ({})",
                    invoke.max_output_bytes
                ),
            ));
        }

        // Exact TensorD spool naming convention (`crates/tensord/src/device_executor.rs::spool_name`):
        // `attempt:<request_id>/image/<idx>` -> `<spool>/image-<idx>`.
        let asset_ref = format!("attempt:{}/image/{idx}", invoke.request_id);
        let spool_file = invoke.spool.join(format!("image-{idx}"));
        write_spool_file_checked(&spool_file, &img.png_bytes)?;

        let png_digest = format!("sha256:{}", hex_digest(&img.png_bytes));
        outputs.push(Output {
            output_id: schema.output_id(idx),
            asset_ref: asset_ref.clone(),
            kind: "image".into(),
            media_type: media_type.into(),
            size_bytes: Some(size_bytes),
        });
        asset_objects.push(json!({
            "asset_ref": asset_ref,
            "kind": "image",
            "media_type": media_type,
            "width": img.width,
            "height": img.height,
            "digest": png_digest,
            "length": size_bytes,
            "seed": img.seed,
        }));
    }

    let mut doc = serde_json::Map::new();
    match schema {
        OutputSchema::Single(field) => {
            if let Some(first) = asset_objects.into_iter().next() {
                doc.insert(field.clone(), first);
            }
        }
        OutputSchema::List(field) => {
            doc.insert(field.clone(), Value::Array(asset_objects));
        }
    }
    let out_width = images.first().map_or(params.width, |i| i.width);
    let out_height = images.first().map_or(params.height, |i| i.height);
    doc.insert("model".into(), json!(variant_name));
    doc.insert("prompt".into(), json!(params.prompt));
    doc.insert("width".into(), json!(out_width));
    doc.insert("height".into(), json!(out_height));
    doc.insert("steps".into(), json!(params.steps));
    doc.insert("guidance_scale".into(), json!(params.guidance_scale));
    doc.insert("seed".into(), json!(params.seed));

    let doc_bytes = serde_json::to_vec(&Value::Object(doc))
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let doc_path = invoke.spool.join(RESULT_DOCUMENT);
    write_spool_file_checked(&doc_path, &doc_bytes)?;

    let result_ref = ResultRef {
        digest: format!("sha256:{}", hex_digest(&doc_bytes)),
        length: doc_bytes.len() as u64,
    };
    Ok((result_ref, outputs))
}

fn parse_generation_params(
    payload: &Value,
    entrypoint: &str,
    family: ModelFamily,
    variant: &str,
) -> std::result::Result<GenerationParams, String> {
    let empty_obj = serde_json::Map::new();
    let obj = match payload {
        Value::Object(map) => map,
        Value::Null => &empty_obj,
        _ => return Err("request payload must be a JSON object".into()),
    };

    let ep_upscale = entrypoint.to_ascii_lowercase().contains("upscale");
    let mut prompt = if let Some(v) = obj.get("prompt").filter(|v| !v.is_null()) {
        crate::media_io::extract_prompt_value_text(v, "prompt")?
    } else if let Some(v) = obj.get("instructions").filter(|v| !v.is_null()) {
        crate::media_io::extract_prompt_value_text(v, "instructions")?
    } else {
        String::new()
    };
    let mut negative_prompt = match obj.get("negative_prompt") {
        None | Some(Value::Null) if family == ModelFamily::Anima => {
            anima::ANIMA_CARD_NEGATIVE.to_owned()
        }
        None | Some(Value::Null) => String::new(),
        Some(v) => crate::media_io::extract_prompt_value_text(v, "negative_prompt")?,
    };
    if family == ModelFamily::Sdxl && ep_upscale {
        if prompt.trim().is_empty() {
            prompt = crate::sdxl_app::SDXL_UPSCALE_PROMPT.to_owned();
        }
        if negative_prompt.trim().is_empty() {
            negative_prompt = crate::sdxl_app::SDXL_UPSCALE_NEGATIVE.to_owned();
        }
    }
    let default_turbo = (entrypoint == "image"
        && matches!(
            family,
            ModelFamily::Fibo2
                | ModelFamily::Krea2
                | ModelFamily::Flux3Klein
                | ModelFamily::QwenImage2
                | ModelFamily::Flux2
                | ModelFamily::HunyuanImage3
        ))
        || (ep_upscale
            && matches!(
                family,
                ModelFamily::Flux2 | ModelFamily::QwenImage2 | ModelFamily::Flux3Klein
            ));
    let explicit_turbo = obj.get("turbo").and_then(Value::as_bool);
    let explicit_turbo_false = explicit_turbo == Some(false);
    let turbo = entrypoint.contains("turbo") || explicit_turbo.unwrap_or(default_turbo);

    let aspect_ratio = match obj.get("aspect_ratio") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
        Some(Value::String(_)) => None,
        Some(_) => return Err("`aspect_ratio` must be a string like \"16:9\"".into()),
    };
    let explicit_megapixels = match obj.get("megapixels").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let mp = v
                .as_f64()
                .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
                .ok_or_else(|| "`megapixels` must be a positive number".to_owned())?;
            if !mp.is_finite() || mp <= 0.0 {
                return Err("`megapixels` must be finite and positive".into());
            }
            Some(mp)
        }
    };
    let (ar_w, ar_h) = if family == ModelFamily::Fibo2
        && let Some(mp) = explicit_megapixels
    {
        let aspect = match aspect_ratio.as_deref() {
            Some(ar) => {
                let (w, h) = strassen_media::aspect::parse_aspect_pair(ar)
                    .map_err(|e| e.to_string())?;
                w / h
            }
            None => 1.0,
        };
        let clamped_mp = mp.clamp(fibo_2::FIBO2_MIN_MEGAPIXELS, fibo_2::FIBO2_MAX_MEGAPIXELS);
        let area = (clamped_mp * 1_048_576.0).round() as u32;
        fibo_2::BriaFibo2ImageProcessor::default().get_image_size(aspect, area)
    } else if family == ModelFamily::Anima {
        crate::anima_app::resolve_anima_size(aspect_ratio.as_deref(), explicit_megapixels)?
    } else if family == ModelFamily::HiDreamO1 {
        crate::hidream_o1_app::resolve_hidream_o1_size(
            aspect_ratio.as_deref(),
            explicit_megapixels,
        )?
    } else if family == ModelFamily::Flux2 {
        let target_mp = explicit_megapixels.unwrap_or(4.0);
        let (rw, rh) = parse_exact_aspect_u32(aspect_ratio.as_deref())?;
        let (w, h, _warns) =
            flux_2::fit_canvas_size(rw, rh, target_mp).map_err(|e| e.to_string())?;
        (w, h)
    } else if family == ModelFamily::Flux3Klein {
        let target_mp = explicit_megapixels.unwrap_or(4.0);
        let (rw, rh) = parse_exact_aspect_u32(aspect_ratio.as_deref())?;
        crate::flux3_klein_app::resolve_flux3_klein_size(rw, rh, target_mp)?
    } else if family == ModelFamily::QwenImage2 {
        let target_mp = explicit_megapixels.unwrap_or(4.0);
        let (rw, rh) = parse_exact_aspect_u32(aspect_ratio.as_deref())?;
        crate::qwen_image_2_app::resolve_qwen_image_2_size(rw, rh, target_mp)?
    } else if family == ModelFamily::Krea2 {
        let target_mp = explicit_megapixels.unwrap_or(if turbo || variant.contains("turbo") {
            crate::krea2_app::KREA2_TURBO_DEFAULT_MEGAPIXELS
        } else {
            crate::krea2_app::KREA2_RAW_DEFAULT_MEGAPIXELS
        });
        let (rw, rh) = parse_exact_aspect_u32(aspect_ratio.as_deref())?;
        crate::krea2_app::resolve_krea2_size(rw, rh, target_mp)?
    } else if family == ModelFamily::MossImage {
        let target_mp = explicit_megapixels.unwrap_or(if ep_upscale {
            4.0
        } else {
            moss_image::MOSS_EDIT_DEFAULT_MEGAPIXELS
        });
        let (rw, rh) = parse_exact_aspect_u32(aspect_ratio.as_deref())?;
        crate::moss_image_app::resolve_moss_size(rw, rh, target_mp)?
    } else if family == ModelFamily::Ideogram46 {
        let target_mp = explicit_megapixels
            .unwrap_or(crate::ideogram_4_6_app::IDEOGRAM46_DEFAULT_MEGAPIXELS);
        let (rw, rh) = parse_exact_aspect_u32(aspect_ratio.as_deref())?;
        crate::ideogram_4_6_app::resolve_ideogram_4_6_size(rw, rh, target_mp)?
    } else if family == ModelFamily::Sdxl {
        // Owner decision (2026-12-13): default SDXL (`generate`/`image`) to 4 MP (`2048×2048` at
        // 1:1 via auto-HiDiffusion > 1.5 MP) while keeping `upscale` at 8 MP.
        let target_mp = explicit_megapixels.unwrap_or(if ep_upscale { 8.0 } else { 4.0 });
        let (rw, rh) = parse_exact_aspect_u32(aspect_ratio.as_deref())?;
        crate::sdxl_app::resolve_sdxl_size(rw, rh, target_mp)?
    } else if family == ModelFamily::HunyuanImage3 {
        crate::hunyuan_image_3_app::resolve_hunyuan_image_3_size(
            aspect_ratio.as_deref(),
            explicit_megapixels,
        )?
    } else {
        match aspect_ratio.as_deref() {
            Some(ar) => resolve_aspect_ratio(ar)?,
            None => (1024, 1024),
        }
    };

    let width = match obj.get("width") {
        None | Some(Value::Null) => ar_w,
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "`width` must be a positive integer".to_owned())?,
    };
    let height = match obj.get("height") {
        None | Some(Value::Null) => ar_h,
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "`height` must be a positive integer".to_owned())?,
    };
    let alignment = match family {
        ModelFamily::Sdxl => sdxl::SDXL_LATENT_SCALE * 4,
        ModelFamily::QwenImage2 => qwen_image_2::QWEN2_SIZE_MULTIPLE,
        ModelFamily::PH3Image => minimax_h3::PH3_IMAGE_GRID,
        ModelFamily::Flux3Klein => flux_3_klein::FLUX3_PATCH_PX,
        ModelFamily::Krea2 => krea_2::KREA2_PIXEL_STRIDE,
        ModelFamily::MossImage => moss_image::MOSS_PATCH_PX,
        ModelFamily::Fibo2 => fibo_2::FIBO2_PIXEL_STRIDE,
        ModelFamily::Ideogram46 => ideogram_4_6::IDEOGRAM46_PIXEL_STRIDE,
        ModelFamily::Anima => anima::ANIMA_PATCH_PX,
        ModelFamily::HiDreamO1 => hidream_o1::HIDREAM_O1_PATCH as u32,
        ModelFamily::HunyuanImage3 => 16,
        _ => flux_2::FLUX2_PATCH_PX,
    };
    let max_side = match family {
        ModelFamily::Fibo2 => fibo_2::FIBO2_MAX_SIDE,
        ModelFamily::Ideogram46 => ideogram_4_6::IDEOGRAM46_MAX_IMAGE_SIDE,
        _ => 4096,
    };
    if !(64..=max_side).contains(&width) || !(64..=max_side).contains(&height) {
        return Err(format!(
            "`width` ({width}) and `height` ({height}) must be within 64..={max_side}"
        ));
    }
    if !width.is_multiple_of(alignment) || !height.is_multiple_of(alignment) {
        return Err(format!(
            "`width` ({width}) and `height` ({height}) must be multiples of {alignment}"
        ));
    }

    let default_steps = if turbo {
        match family {
            ModelFamily::QwenImage2 => QwenImage2RequestExtras::default_steps(true),
            ModelFamily::Flux3Klein => Flux3KleinRequestExtras::default_steps(variant, true),
            ModelFamily::Krea2 => Krea2RequestExtras::default_steps(variant, true),
            ModelFamily::MossImage => MossImageRequestExtras::default_steps(),
            ModelFamily::Fibo2 => Fibo2RequestExtras::default_steps(variant, true),
            ModelFamily::Ideogram46 => Ideogram46RequestExtras::default_steps(),
            ModelFamily::Anima => AnimaRequestExtras::default_steps(),
            ModelFamily::HiDreamO1 => HiDreamO1RequestExtras::default_steps(true),
            ModelFamily::HunyuanImage3 => HunyuanImage3RequestExtras::default_steps(true),
            ModelFamily::PH3Image => minimax_h3::PH3_IMAGE_STEPS,
            ModelFamily::Flux2 if variant.contains("klein") => 4,
            ModelFamily::Flux2 => 8,
            _ if variant.contains("klein") => 4,
            _ => 8,
        }
    } else {
        match family {
            ModelFamily::Sdxl => sdxl::scheduler::SDXL_DPMPP_DEFAULT_STEPS,
            ModelFamily::QwenImage2 => QwenImage2RequestExtras::default_steps(false),
            ModelFamily::Flux3Klein => Flux3KleinRequestExtras::default_steps(variant, false),
            ModelFamily::Krea2 => Krea2RequestExtras::default_steps(variant, false),
            ModelFamily::MossImage => MossImageRequestExtras::default_steps(),
            ModelFamily::Fibo2 => Fibo2RequestExtras::default_steps(variant, false),
            ModelFamily::Ideogram46 => Ideogram46RequestExtras::default_steps(),
            ModelFamily::Anima => AnimaRequestExtras::default_steps(),
            ModelFamily::HiDreamO1 => HiDreamO1RequestExtras::default_steps(false),
            ModelFamily::HunyuanImage3 => HunyuanImage3RequestExtras::default_steps(false),
            ModelFamily::PH3Image => minimax_h3::PH3_IMAGE_STEPS,
            // Owner decision (2026-12-13): match `packages/flux-2/flux_2/__init__.py:66-68`:
            // `Flux2Model::variant_name()` emits `"flux-2-klein-9b"` / `"flux-2-klein-4b"` (never
            // containing `"distilled"`). Treat Klein (`!variant.contains("base")`) as 4 steps when
            // `turbo` is not explicitly forced `false`, and Klein Base / FLUX.2 [dev] full as 50 steps.
            ModelFamily::Flux2
                if variant.contains("klein")
                    && !variant.contains("base")
                    && !explicit_turbo_false =>
            {
                4
            }
            ModelFamily::Flux2 => 50,
            _ => 28,
        }
    };
    let steps_raw = obj
        .get("num_inference_steps")
        .or_else(|| obj.get("steps"));
    let steps = match steps_raw {
        None | Some(Value::Null) => default_steps,
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| "`num_inference_steps`/`steps` must be a positive integer".to_owned())?;
            if n == 0 || n > 200 {
                return Err("`num_inference_steps`/`steps` must be in 1..=200".into());
            }
            n as usize
        }
    };

    let default_guidance = match family {
        ModelFamily::Sdxl => sdxl::scheduler::SDXL_DEFAULT_GUIDANCE,
        ModelFamily::Flux2 => default_flux2_guidance(variant, turbo),
        ModelFamily::Flux3Klein => Flux3KleinRequestExtras::default_guidance(variant, turbo),
        ModelFamily::Krea2 => Krea2RequestExtras::default_guidance(variant, turbo),
        ModelFamily::MossImage => MossImageRequestExtras::default_guidance(),
        ModelFamily::Fibo2 => Fibo2RequestExtras::default_guidance(variant, turbo),
        ModelFamily::Ideogram46 => Ideogram46RequestExtras::default_guidance(),
        ModelFamily::Anima => AnimaRequestExtras::default_guidance(),
        ModelFamily::HiDreamO1 => HiDreamO1RequestExtras::default_guidance(turbo),
        ModelFamily::HunyuanImage3 => HunyuanImage3RequestExtras::default_guidance(),
        ModelFamily::QwenImage2 if turbo => 1.0,
        ModelFamily::PH3Image => 1.0,
        _ => 4.0,
    };
    let guidance_raw = obj.get("guidance_scale").or_else(|| obj.get("guidance"));
    let guidance_scale = match guidance_raw {
        None | Some(Value::Null) => default_guidance,
        Some(v) => {
            let g = v
                .as_f64()
                .ok_or_else(|| "`guidance_scale` must be a number".to_owned())? as f32;
            if !g.is_finite() || g < 0.0 || g > 50.0 {
                return Err("`guidance_scale` must be finite and in 0.0..=50.0".into());
            }
            g
        }
    };

    let seed = match obj.get("seed") {
        None | Some(Value::Null) => 42u64,
        Some(v) => v
            .as_u64()
            .or_else(|| v.as_i64().filter(|&n| n >= 0).map(|n| n as u64))
            .ok_or_else(|| "`seed` must be a non-negative integer".to_owned())?,
    };

    let num_images_raw = obj.get("num_images").or_else(|| obj.get("batch_size"));
    let num_images = match num_images_raw {
        None | Some(Value::Null) => 1u32,
        Some(v) => {
            let n = v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "`num_images` must be a positive integer".to_owned())?;
            if n == 0 || n > 16 {
                return Err("`num_images` must be in 1..=16".into());
            }
            n
        }
    };

    Ok(GenerationParams {
        prompt,
        negative_prompt,
        width,
        height,
        steps,
        guidance_scale,
        seed,
        num_images,
        turbo,
        aspect_ratio,
    })
}

fn resolve_aspect_ratio(raw: &str) -> std::result::Result<(u32, u32), String> {
    strassen_media::aspect::resolve_standard_aspect_ratio(raw).map_err(|e| e.to_string())
}

/// Parse an optional `W:H` aspect-ratio string directly via `strassen_media::aspect::parse_aspect_pair`
/// into an exact `(rw, rh)` integer ratio pair without passing through the 1 MP preset table
/// (eliminating 1.6%–3.7% double-snapping aspect distortion at 2 MP / 4 MP / 8 MP targets).
fn parse_exact_aspect_u32(aspect_ratio: Option<&str>) -> std::result::Result<(u32, u32), String> {
    let Some(ar) = aspect_ratio else {
        return Ok((1, 1));
    };
    let (aw, ah) = strassen_media::aspect::parse_aspect_pair(ar).map_err(|e| e.to_string())?;
    let max_comp = aw.max(ah);
    let scale = if aw.fract() == 0.0 && ah.fract() == 0.0 && max_comp <= 1_000_000.0 {
        1.0
    } else {
        1_000_000.0 / max_comp
    };
    let rw = ((aw * scale).round() as u32).max(1);
    let rh = ((ah * scale).round() as u32).max(1);
    Ok((rw, rh))
}

fn render_deterministic_rgb(width: u32, height: u32, seed: u64) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut rgb = vec![0u8; w * h * 3];
    let r_base = (seed & 0xff) as u32;
    let g_base = ((seed >> 8) & 0xff) as u32;
    let b_base = ((seed >> 16) & 0xff) as u32;
    let w_denom = (w.saturating_sub(1)).max(1);
    let h_denom = (h.saturating_sub(1)).max(1);
    for y in 0..h {
        let gy = (y * 255 / h_denom) as u32;
        for x in 0..w {
            let gx = (x * 255 / w_denom) as u32;
            let off = (y * w + x) * 3;
            rgb[off] = ((r_base + gx) % 256) as u8;
            rgb[off + 1] = ((g_base + gy) % 256) as u8;
            rgb[off + 2] = ((b_base + ((gx + gy) / 2)) % 256) as u8;
        }
    }
    rgb
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn cancelled_invoke_frame(request_id: &str, t0: Instant) -> Frame {
    Frame {
        reply: "invoke".into(),
        ok: true,
        request_id: request_id.to_owned(),
        quiescent: true,
        outcome: Some(Outcome {
            terminal: "canceled".into(),
            origin: "request".into(),
            code: "canceled".into(),
            message: "canceled cleanly".into(),
            traceback: String::new(),
        }),
        metrics: Some(Metrics {
            handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
            ..Default::default()
        }),
        ..Frame::default()
    }
}

fn mark_cancelled(registry: &Mutex<BTreeMap<String, Arc<AtomicBool>>>, request_id: &str) {
    let mut map = registry.lock().unwrap_or_else(|e| e.into_inner());
    map.entry(request_id.to_owned())
        .and_modify(|f| f.store(true, Ordering::Release))
        .or_insert_with(|| Arc::new(AtomicBool::new(true)));
}

fn cancel_all_active(registry: &Mutex<BTreeMap<String, Arc<AtomicBool>>>) {
    let map = registry.lock().unwrap_or_else(|e| e.into_inner());
    for flag in map.values() {
        flag.store(true, Ordering::Release);
    }
}

fn acquire_cancel_flag(
    registry: &Mutex<BTreeMap<String, Arc<AtomicBool>>>,
    request_id: &str,
) -> Arc<AtomicBool> {
    let mut map = registry.lock().unwrap_or_else(|e| e.into_inner());
    map.entry(request_id.to_owned())
        .or_insert_with(|| Arc::new(AtomicBool::new(false)))
        .clone()
}

fn is_cancelled(registry: &Mutex<BTreeMap<String, Arc<AtomicBool>>>, request_id: &str) -> bool {
    let map = registry.lock().unwrap_or_else(|e| e.into_inner());
    map.get(request_id)
        .is_some_and(|flag| flag.load(Ordering::Acquire))
}

fn clear_cancel_flag(registry: &Mutex<BTreeMap<String, Arc<AtomicBool>>>, request_id: &str) {
    let mut map = registry.lock().unwrap_or_else(|e| e.into_inner());
    map.remove(request_id);
}

enum BuiltinIpcError {
    Guest(String),
    Io(io::Error),
}

enum RecvAnswerError {
    Cancelled,
    Disconnected,
}

fn send_child_cancel<W: Write>(
    request_seq: &AtomicU64,
    call_index: u64,
    writer: &mut W,
) -> std::result::Result<(), io::Error> {
    let cseq = request_seq.fetch_add(1, Ordering::Relaxed);
    write_frame(
        &mut *writer,
        &json!({
            "event": "request",
            "seq": cseq,
            "kind": "child_cancel",
            "call_index": call_index,
        }),
    )
}

/// Resolve a `call-builtin` target strictly against `api::builtins::all()`.
///
/// Accepts `<package>/<function>`, `<org>/<package>/<function>`, or `<module>:<export>`,
/// rejecting any non-builtin or internal callable so a `.wasm` guest can never escape the
/// built-in Strassen/LLM catalog or invoke arbitrary/self targets.
pub fn resolve_builtin_target(target: &str) -> std::result::Result<(String, String), String> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err("call-builtin target must not be empty".into());
    }
    if let Some((module, export)) = trimmed.split_once(':') {
        if module.is_empty() || export.is_empty() {
            return Err(format!(
                "invalid call-builtin target {target:?}; expected `<module>:<export>`"
            ));
        }
        for builtin in api::builtins::all() {
            let doc = builtin.interface_value();
            for entry in api::interface::entrypoints(&doc) {
                if api::interface::internal(entry) {
                    continue;
                }
                if api::interface::callable(entry) == Some((module, export)) {
                    return Ok((module.to_owned(), export.to_owned()));
                }
            }
        }
        return Err(format!(
            "builtin_not_found: {target:?} does not match any public built-in Strassen/LLM callable"
        ));
    }
    let parts: Vec<&str> = trimmed.split('/').filter(|p| !p.is_empty()).collect();
    let (pkg, func) = match parts.as_slice() {
        [pkg, func] => (format!("_/{pkg}"), *func),
        [org, pkg, func] => (format!("{org}/{pkg}"), *func),
        _ => {
            return Err(format!(
                "invalid call-builtin target {target:?}; expected `<package>/<function>` or `<org>/<package>/<function>`"
            ));
        }
    };
    let Some(builtin) = api::builtins::find(&pkg) else {
        return Err(format!(
            "builtin_not_found: {target:?} does not match any installed built-in Strassen/LLM package"
        ));
    };
    let doc = builtin.interface_value();
    for entry in api::interface::entrypoints(&doc) {
        if api::interface::internal(entry) {
            continue;
        }
        if api::interface::name(entry) == Some(func)
            && let Some((module, export)) = api::interface::callable(entry)
        {
            return Ok((module.to_owned(), export.to_owned()));
        }
    }
    Err(format!(
        "builtin_entrypoint_not_found: {target:?} does not match any public entrypoint of {pkg}"
    ))
}

fn recv_answer_for_seq(
    rx: &mpsc::Receiver<Answer>,
    expected_seq: u64,
    cancel_flag: &AtomicBool,
    deadline: Option<Instant>,
) -> std::result::Result<Answer, RecvAnswerError> {
    loop {
        if cancel_flag.load(Ordering::Acquire)
            || deadline.is_some_and(|dl| Instant::now() >= dl)
        {
            return Err(RecvAnswerError::Cancelled);
        }
        let timeout = match deadline {
            Some(dl) => dl
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(25)),
            None => Duration::from_millis(25),
        };
        match rx.recv_timeout(timeout) {
            Ok(ans) if ans.seq == expected_seq => return Ok(ans),
            Ok(_) => continue,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(RecvAnswerError::Disconnected);
            }
        }
    }
}

/// Run the blocking `executor-api` frame loop over a connected byte stream until clean EOF.
pub fn serve_stream<R: Read, W: Write + Send>(
    reader: &mut R,
    writer: &mut W,
    session: &mut ExecutorSession,
) -> Result<()> {
    while let Some(raw) = read_frame(&mut *reader)? {
        let reply = match Command::decode(&raw) {
            Ok(cmd) => session.handle_command_with_writer(cmd, writer)?,
            Err(err) => Some(refusal("unknown", "decode_error", &err)),
        };
        if let Some(frame) = reply {
            write_frame(&mut *writer, &frame)?;
            let _ = writer.flush();
        }
        if session.is_cuda_poisoned() {
            break;
        }
    }
    Ok(())
}

/// Shared split-stream IPC reader/writer loop powering both [`serve_stream_split`] and
/// [`serve_stream_split_owned`]. Keeps `Command::Cancel` and `Command::Prewarm` out-of-band
/// and wakes `lane_scheduler` on cancel/EOF/IO-error so blocked lanes unwind immediately.
fn serve_stream_split_impl<R: Read + Send + 'static, W: Write + Send>(
    mut reader: R,
    writer: &mut W,
    session: &mut ExecutorSession,
    demux: Arc<AnswerDemux>,
) -> Result<()> {
    enum ReaderMsg {
        Command(Command),
        CancelCleanup(String),
        DecodeError(String),
        Eof,
        IoError(io::Error),
    }

    let (tx, rx) = mpsc::channel::<ReaderMsg>();
    let cancel_reg = session.cancel_registry();
    let prewarm_coord = session.prewarm_coordinator();
    let lane_scheduler = session.lane_scheduler();
    let reader_node_state = session.node_state();
    let reader_demux = Arc::clone(&demux);
    let reader_handle = std::thread::Builder::new()
        .name("cozy-runtime-ipc-reader".into())
        .spawn(move || {
            loop {
                match read_frame(&mut reader) {
                    Ok(None) => {
                        cancel_all_active(&cancel_reg);
                        lane_scheduler.notify_all();
                        reader_demux.close();
                        let _ = tx.send(ReaderMsg::Eof);
                        break;
                    }
                    Ok(Some(raw)) => {
                        if let Ok(val) = serde_json::from_slice::<Value>(&raw)
                            && val.get("event").and_then(Value::as_str) == Some("answer")
                            && let Ok(answer) = serde_json::from_value::<Answer>(val)
                        {
                            reader_demux.deliver(answer);
                            continue;
                        }
                        match Command::decode(&raw) {
                            Ok(Command::Cancel(cancel)) => {
                                mark_cancelled(&cancel_reg, &cancel.request_id);
                                reader_node_state
                                    .pre_encode_cache()
                                    .cancel_request(&cancel.request_id);
                                lane_scheduler.notify_all();
                                // Send cleanup-only message so the main thread drops any queued
                                // preparation without re-inserting a stale flag after `on_invoke`
                                // has already observed cancellation and cleared the registry entry.
                                if tx.send(ReaderMsg::CancelCleanup(cancel.request_id)).is_err() {
                                    break;
                                }
                            }
                            Ok(Command::Prewarm(prewarm)) => {
                                // Execute out-of-band immediately while active Model A is denoising
                                // so background CPU weight pre-packing + secondary-stream H2D
                                // overlap without waiting for `on_invoke` to return — unless poisoned!
                                if !reader_node_state.is_cuda_poisoned() {
                                    prewarm_coord.submit(*prewarm);
                                }
                            }
                            Ok(cmd) => {
                                if tx.send(ReaderMsg::Command(cmd)).is_err() {
                                    break;
                                }
                            }
                            Err(err) => {
                                if tx.send(ReaderMsg::DecodeError(err)).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                    Err(err) => {
                        cancel_all_active(&cancel_reg);
                        lane_scheduler.notify_all();
                        reader_demux.close();
                        let _ = tx.send(ReaderMsg::IoError(err));
                        break;
                    }
                }
            }
            reader_demux.close();
        })?;

    let mut result = Ok(());
    while let Ok(msg) = rx.recv() {
        match msg {
            ReaderMsg::Command(cmd) => match session.handle_command_with_writer(cmd, writer) {
                Ok(Some(frame)) => {
                    if let Err(err) = write_frame(&mut *writer, &frame) {
                        result = Err(Error::Io(err));
                        break;
                    }
                    let _ = writer.flush();
                    if session.is_cuda_poisoned() {
                        break;
                    }
                }
                Ok(None) => {}
                Err(err) => {
                    result = Err(Error::Io(err));
                    break;
                }
            },
            ReaderMsg::CancelCleanup(request_id) => {
                session.on_cancel_cleanup(&request_id);
            }
            ReaderMsg::DecodeError(err) => {
                if let Err(io_err) =
                    write_frame(&mut *writer, &refusal("unknown", "decode_error", &err))
                {
                    result = Err(Error::Io(io_err));
                    break;
                }
            }
            ReaderMsg::Eof => break,
            ReaderMsg::IoError(err) => {
                result = Err(Error::Io(err));
                break;
            }
        }
    }
    demux.close();
    drop(rx);
    if result.is_ok() && !session.is_cuda_poisoned() {
        let _ = reader_handle.join();
    }
    result
}

/// Run the `executor-api` frame loop with a dedicated IPC reader thread so out-of-band
/// `Command::Cancel` frames interrupt an active `Invoke` immediately at the next step boundary.
pub fn serve_stream_split<R: Read + Send + 'static, W: Write + Send>(
    reader: R,
    writer: &mut W,
    session: &mut ExecutorSession,
) -> Result<()> {
    let (answer_tx, answer_rx) = mpsc::channel::<Answer>();
    session.set_answer_receiver(answer_rx);
    let demux = Arc::new(AnswerDemux::new(Some(answer_tx)));
    serve_stream_split_impl(reader, writer, session, demux)
}

/// Run the `executor-api` frame loop with an owned writer and dedicated IPC reader thread,
/// enabling full-duplex `Request::ModelNeed` read-through fetch-on-miss on every loaded
/// `Checkpoint` (and relayed from companion `cozy-llama`) while keeping `Command::Cancel` and
/// `Command::Prewarm` responsive out-of-band.
pub fn serve_stream_split_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
    reader: R,
    writer: W,
    session: &mut ExecutorSession,
) -> Result<()> {
    let mut shared_writer = SharedWriter::new(writer);
    let (answer_tx, answer_rx) = mpsc::channel::<Answer>();
    session.set_answer_receiver(answer_rx);
    let demux = Arc::new(AnswerDemux::new(Some(answer_tx)));
    let ipc_fetcher: Arc<dyn ObjectFetcher> = Arc::new(IpcObjectFetcher::new(
        shared_writer.frame_sink(),
        Arc::clone(&demux),
        Arc::clone(&session.request_seq),
    ));
    let _fetcher_guard = session.active_fetcher.scoped(ipc_fetcher);
    serve_stream_split_impl(reader, &mut shared_writer, session, demux)
}

/// Serve `executor-api` commands over an already-connected cross-platform `platform::ipc::LocalStream`
/// (Unix domain socket on Linux/macOS, overlapped Named Pipe on Windows).
pub fn serve_ipc_stream(stream: LocalStream, config: ServerConfig) -> Result<()> {
    let session = ExecutorSession::new(config);
    serve_ipc_stream_with_session(stream, session)
}

/// Serve `executor-api` commands over `stream` using a caller-constructed [`ExecutorSession`]
/// (used by [`crate::node_daemon::NodeDaemon`] and `Command::OpenLane` to share one
/// [`NodeDaemonState`] across all concurrent GPU lanes).
pub fn serve_ipc_stream_with_session(
    stream: LocalStream,
    mut session: ExecutorSession,
) -> Result<()> {
    let reader = stream.try_clone()?;
    let shutdown_handle = stream.try_clone().ok();
    let res = serve_stream_split_owned(reader, stream, &mut session);
    if (res.is_err() || session.is_cuda_poisoned())
        && let Some(handle) = shutdown_handle
    {
        let _ = handle.shutdown(std::net::Shutdown::Both);
    }
    res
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

/// Connect to Calcifer/TensorD's listening IPC endpoint (Unix socket on Linux/macOS, Windows Named
/// Pipe via `platform::ipc` on Windows) and serve `executor-api` commands until clean EOF.
pub fn serve_connect(endpoint: &Path, config: ServerConfig) -> Result<()> {
    let stream = connect_local_stream(endpoint)?;
    serve_ipc_stream(stream, config)
}

/// Accept one connection from a bound cross-platform `platform::ipc::LocalListener` and serve
/// `executor-api` commands until clean EOF.
pub fn serve_listen_once(listener: &LocalListener, config: ServerConfig) -> Result<()> {
    let own = Birth::own()
        .and_then(|birth| Exact::open(&birth))
        .map_err(io::Error::from)?
        .ok_or_else(|| io::Error::other("failed to open current process handle for IPC accept"))?;
    let Some(stream) = listener.accept_unless(&own).map_err(io::Error::from)? else {
        return Ok(());
    };
    serve_ipc_stream(stream, config)
}

/// Bind a cross-platform `platform::ipc::LocalListener` at `endpoint` (Unix domain socket on
/// Linux/macOS, Windows Named Pipe on Windows), accept one client connection, and serve
/// `executor-api` commands until clean EOF (standalone server mode for testing).
pub fn serve_listen(endpoint: &Path, config: ServerConfig) -> Result<()> {
    let listener = LocalListener::bind(endpoint).map_err(io::Error::from)?;
    #[cfg(unix)]
    struct SocketCleanup<'a>(&'a Path);
    #[cfg(unix)]
    impl Drop for SocketCleanup<'_> {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(self.0);
        }
    }
    #[cfg(unix)]
    let _cleanup = SocketCleanup(endpoint);

    serve_listen_once(&listener, config)
}

/// Returns `true` when a `Load.models` slot name identifies an optional companion adapter,
/// control, reference encoder, upsampler, or edit-only model (e.g. `ip_adapter`, `control_pose`,
/// `depth`, `inpainting`, `lineart`, `image_encoder`, `upsampler`, `edit_model`, `edit_turbo_lora`)
/// that must NOT be eagerly opened or auto-attached as an ambient LoRA during plain generation.
pub(crate) fn is_optional_companion_slot(slot_name: &str) -> bool {
    let leaf = slot_name
        .rsplit('.')
        .next()
        .unwrap_or(slot_name)
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_");
    matches!(
        leaf.as_str(),
        "ip_adapter"
            | "ipadapter"
            | "image_encoder"
            | "controlnet"
            | "depth"
            | "pose"
            | "lineart"
            | "sketch"
            | "canny"
            | "scribble"
            | "inpaint"
            | "inpainting"
            | "identity"
            | "faceid"
            | "faces"
            | "face_identity"
            | "face_detector"
            | "face_embedder"
            | "face_swapper"
            | "face_adapter"
            | "face_lora"
            | "buffalo"
            | "vae_encoder"
            | "edit"
            | "upsampler"
            | "edit_upsampler"
            | "upscaler"
            | "latent_upscaler"
            | "latent_upsampler"
            | "expander"
            | "expander_t2i"
            | "expander_i2i"
            | "drafter"
            | "edit_model"
            | "edit_turbo_lora"
            | "magic_prompt_lora"
            | "detailing_lora"
            | "dfr_lora"
            | "pixel_spatial_upscaler"
            | "temporal_upsampler"
            | "refiner"
    ) || leaf.starts_with("ip_adapter")
        || leaf.starts_with("control_")
        || leaf.ends_with("_control")
        || leaf.contains("controlnet")
        || leaf.starts_with("lllite_")
        || leaf.starts_with("edit_")
        || leaf.ends_with("_edit")
        || leaf.contains("faceid")
}

fn slot_leaf_name(slot: &str) -> &str {
    slot.rsplit('.').next().unwrap_or(slot)
}

#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
fn is_slot_unbound(invoke: &executor_api::Invoke, slot_name: &str) -> bool {
    invoke.unbound.contains_key(slot_name)
        || invoke.unbound.contains_key(slot_leaf_name(slot_name))
}

#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
fn select_active_dit_and_vae(
    loaded: &LoadedConstruction,
    invoke: &executor_api::Invoke,
    turbo: bool,
) -> (Arc<Checkpoint>, Option<Arc<Checkpoint>>) {
    let find_bound = |leaf: &str| -> Option<Arc<Checkpoint>> {
        loaded
            .slots
            .iter()
            .find(|(k, _)| slot_leaf_name(k) == leaf && !is_slot_unbound(invoke, k))
            .map(|(_, s)| Arc::clone(&s.checkpoint))
    };
    let bound_model = find_bound("model");
    let bound_full = find_bound("full");
    let active_dit = if turbo {
        bound_model
            .or(bound_full)
            .unwrap_or_else(|| Arc::clone(&loaded.primary_checkpoint))
    } else {
        bound_full
            .or(bound_model)
            .unwrap_or_else(|| Arc::clone(&loaded.primary_checkpoint))
    };

    let active_vae = if loaded.vae_explicit {
        let explicit_bound = loaded
            .slots
            .iter()
            .find(|(k, _)| {
                let leaf = slot_leaf_name(k).to_ascii_lowercase();
                matches!(leaf.as_str(), "vae" | "video_vae" | "vae_decoder")
                    && !is_slot_unbound(invoke, k)
            })
            .map(|(_, s)| Arc::clone(&s.checkpoint));
        explicit_bound
            .or_else(|| {
                (active_dit.header().component("vae").is_some()).then(|| Arc::clone(&active_dit))
            })
            .or_else(|| loaded.vae_checkpoint.clone())
    } else if active_dit.header().component("vae").is_some() {
        Some(Arc::clone(&active_dit))
    } else {
        loaded.vae_checkpoint.clone()
    };

    (active_dit, active_vae)
}

fn binding_slot_name(binding: &executor_api::Binding, idx: usize) -> String {
    if !binding.model_binding_path.is_empty() {
        binding.model_binding_path.clone()
    } else if !binding.model_parameter_name.is_empty() {
        binding.model_parameter_name.clone()
    } else if !binding.model.is_empty() {
        binding.model.clone()
    } else {
        format!("slot-{idx}")
    }
}

#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
fn invoke_source_stores(
    invoke: &executor_api::Invoke,
    loaded_slots: &BTreeMap<String, LoadedSlot>,
    store_root: Option<&Path>,
) -> Vec<PathBuf> {
    let mut candidate_stores: Vec<PathBuf> = Vec::new();
    let mut push_store = |p: &Path| {
        if !p.as_os_str().is_empty()
            && p.is_dir()
            && p.join("format").is_file()
            && !candidate_stores.iter().any(|existing| existing == p)
        {
            candidate_stores.push(p.to_path_buf());
        }
    };
    for slot in loaded_slots.values() {
        if let Some(ref store) = slot.store_path {
            push_store(store);
        }
    }
    if let Some(ref inv_store) = invoke.store {
        push_store(inv_store);
    }
    if let Some(root) = store_root {
        push_store(root);
    }
    candidate_stores
}

/// Open any bound per-invoke `weights: true` (`Weights[M]`) checkpoints delivered in
/// `Invoke.sources` (such as `moss-image`'s `edit_lora = chinoll/moss-image-edit@0.1.0`),
/// skipping slots already present in `loaded_slots` or marked unbound in `invoke.unbound`.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
fn open_invoke_source_checkpoints(
    invoke: &executor_api::Invoke,
    loaded_slots: &BTreeMap<String, LoadedSlot>,
    store_root: Option<&Path>,
) -> Result<Vec<(String, Arc<Checkpoint>)>> {
    if invoke.sources.is_empty() {
        return Ok(Vec::new());
    }
    let candidate_stores = invoke_source_stores(invoke, loaded_slots, store_root);
    let mut opened = Vec::new();
    for (param, manifest) in &invoke.sources {
        let trimmed = manifest.trim();
        if trimmed.is_empty()
            || is_slot_unbound(invoke, param)
            || loaded_slots.contains_key(param)
            || loaded_slots
                .keys()
                .any(|k| slot_leaf_name(k) == slot_leaf_name(param) && !is_slot_unbound(invoke, k))
        {
            continue;
        }
        // Direct local folder/file checkpoint path (used in tests and offline runs).
        if Path::new(trimmed).exists() {
            let ck = Checkpoint::folder(Path::new(trimmed), None).map_err(|e| {
                Error::Weights(format!(
                    "invoke source slot {param:?}: failed to open local checkpoint {trimmed:?}: {e}"
                ))
            })?;
            opened.push((param.clone(), Arc::new(ck)));
            continue;
        }
        if candidate_stores.is_empty() {
            return Err(Error::Weights(format!(
                "invoke source slot {param:?} ({trimmed:?}): no TensorFS store path available to open checkpoint"
            )));
        }
        let mut last_err: Option<Error> = None;
        let mut found: Option<Checkpoint> = None;
        for store_path in &candidate_stores {
            let binding = executor_api::Binding {
                store: store_path.to_string_lossy().into_owned(),
                snapshot: trimmed.to_owned(),
                model: param.clone(),
                model_parameter_name: param.clone(),
                ..executor_api::Binding::default()
            };
            match open_binding_checkpoint(&binding, param, store_root) {
                Ok(ck) => {
                    found = Some(ck);
                    break;
                }
                Err(e) => {
                    last_err = Some(e);
                }
            }
        }
        match found {
            Some(ck) => opened.push((param.clone(), Arc::new(ck))),
            None => {
                return Err(last_err.unwrap_or_else(|| {
                    Error::Weights(format!(
                        "invoke source slot {param:?} ({trimmed:?}): failed to open checkpoint"
                    ))
                }));
            }
        }
    }
    Ok(opened)
}

fn load_tokenizer_from_checkpoint(
    checkpoint: &Checkpoint,
    binding: &executor_api::Binding,
) -> Option<Tokenizer> {
    // 1. Check embedded `tokenizer.json` asset in any component of the TensorFS checkpoint.
    for comp in checkpoint.components() {
        for (asset_name, obj_ref) in &comp.assets {
            if asset_name == "tokenizer.json" || asset_name.ends_with("/tokenizer.json") {
                // Never fire a multi-GB `ModelNeed` download for an unfetched weight-bearing
                // component (e.g. an on-demand `full`/`model` variant or cold `text_encoder`
                // whose `tokenizer.json` lives inside `"model"`) during `on_load`; dedicated
                // tensorless tokenizer components (`comp.tensors.is_empty()`) still heal via
                // `ModelNeed`, and already-local assets still load without network I/O.
                if !comp.tensors.is_empty() && !checkpoint.holds(obj_ref).unwrap_or(false) {
                    continue;
                }
                match checkpoint.asset(&comp.name, asset_name) {
                    Ok(bytes) => {
                        if let Ok(tok) = Tokenizer::from_json_bytes(&bytes) {
                            return Some(tok);
                        }
                    }
                    Err(err) => {
                        let detail = strassen::internal::weights::describe_checkpoint_asset_error(
                            checkpoint,
                            &comp.name,
                            asset_name,
                            err,
                        );
                        tracing::warn!(
                            component = %comp.name,
                            asset = %asset_name,
                            "{detail}"
                        );
                    }
                }
            }
        }
    }
    // 2. Check sibling `tokenizer.json` or `tokenizer/tokenizer.json` next to a folder checkpoint.
    let snap_path = Path::new(&binding.snapshot);
    let base_dir = if snap_path.is_dir() {
        Some(snap_path)
    } else {
        snap_path.parent()
    };
    if let Some(dir) = base_dir {
        for rel in ["tokenizer.json", "tokenizer/tokenizer.json"] {
            let candidate = dir.join(rel);
            if candidate.is_file()
                && let Ok(tok) = Tokenizer::from_file(&candidate)
            {
                return Some(tok);
            }
        }
    }
    None
}

fn load_second_tokenizer_from_checkpoint(
    checkpoint: &Checkpoint,
    binding: &executor_api::Binding,
) -> Option<Tokenizer> {
    for comp_name in ["tokenizer_2", "t5_tokenizer"] {
        if let Some(comp) = checkpoint.header().component(comp_name) {
            for (asset_name, obj_ref) in &comp.assets {
                if asset_name == "tokenizer.json" || asset_name.ends_with("/tokenizer.json") {
                    if !comp.tensors.is_empty() && !checkpoint.holds(obj_ref).unwrap_or(false) {
                        continue;
                    }
                    match checkpoint.asset(&comp.name, asset_name) {
                        Ok(bytes) => {
                            if let Ok(tok) = Tokenizer::from_json_bytes(&bytes) {
                                return Some(tok);
                            }
                        }
                        Err(err) => {
                            let detail = strassen::internal::weights::describe_checkpoint_asset_error(
                                checkpoint,
                                &comp.name,
                                asset_name,
                                err,
                            );
                            tracing::warn!(
                                component = %comp.name,
                                asset = %asset_name,
                                "{detail}"
                            );
                        }
                    }
                }
            }
        }
    }
    let snap_path = Path::new(&binding.snapshot);
    let base_dir = if snap_path.is_dir() {
        Some(snap_path)
    } else {
        snap_path.parent()
    };
    if let Some(dir) = base_dir {
        for rel in ["tokenizer_2/tokenizer.json", "t5_tokenizer/tokenizer.json"] {
            let candidate = dir.join(rel);
            if candidate.is_file()
                && let Ok(tok) = Tokenizer::from_file(&candidate)
            {
                return Some(tok);
            }
        }
    }
    None
}

fn open_binding_checkpoint(
    binding: &executor_api::Binding,
    slot_name: &str,
    fallback_root: Option<&Path>,
) -> Result<Checkpoint> {
    let model_suffix = if !binding.model.is_empty() && binding.model != slot_name {
        format!(" (model {:?})", binding.model)
    } else {
        String::new()
    };
    let slot_ctx = format!("slot {slot_name:?}{model_suffix}");

    if let Some(view) = &binding.view {
        let store_path = if !binding.store.is_empty() {
            PathBuf::from(&binding.store)
        } else if let Some(root) = fallback_root {
            root.to_path_buf()
        } else {
            return Err(Error::Weights(format!(
                "{slot_ctx}: inline view binding requires a TensorFS store path"
            )));
        };
        let store = Store::open(&store_path).map_err(|e| {
            Error::Weights(format!(
                "{slot_ctx}: failed to open TensorFS store {:?}: {e}",
                store_path.display()
            ))
        })?;
        let header_bytes = decode_base64(&view.header)
            .map_err(|e| Error::Weights(format!("{slot_ctx}: decode view header base64: {e}")))?;
        let own = view
            .own
            .iter()
            .map(|b64| {
                decode_base64(b64)
                    .map_err(|e| Error::Weights(format!("{slot_ctx}: decode view own base64: {e}")))
            })
            .collect::<Result<Vec<_>>>()?;
        return store.view(&header_bytes, &own).map_err(|e| match e {
            tensorfs::store::Error::Absent(sha) => Error::Weights(format!(
                "{slot_ctx}: checkpoint view object is not downloaded locally in store {:?} \
                 (TensorFS object {sha} is absent — check that this model slot was fetched)",
                store_path.display()
            )),
            other => Error::Weights(format!(
                "{slot_ctx}: failed to open inline checkpoint view in store {:?}: {other}",
                store_path.display()
            )),
        });
    }

    let snap_path = Path::new(&binding.snapshot);
    if !binding.snapshot.is_empty() && snap_path.exists() {
        return Checkpoint::folder(snap_path, None).map_err(|e| {
            Error::Weights(format!(
                "{slot_ctx}: failed to open checkpoint folder {:?}: {e}",
                snap_path.display()
            ))
        });
    }
    let store_path = Path::new(&binding.store);
    if !binding.store.is_empty() && store_path.is_file() {
        return Checkpoint::folder(store_path, None).map_err(|e| {
            Error::Weights(format!(
                "{slot_ctx}: failed to open checkpoint file {:?}: {e}",
                store_path.display()
            ))
        });
    }
    if !binding.store.is_empty() && !binding.snapshot.is_empty() {
        let store = Store::open(store_path).map_err(|e| {
            Error::Weights(format!(
                "{slot_ctx}: failed to open TensorFS store {:?}: {e}",
                store_path.display()
            ))
        })?;
        let digest = binding
            .snapshot
            .strip_prefix("sha256:")
            .unwrap_or(&binding.snapshot);
        if !tensorfs::format::is_digest(digest) {
            return Err(Error::Weights(format!(
                "{slot_ctx}: invalid snapshot sha256 digest {:?}",
                binding.snapshot
            )));
        }
        return store.checkpoint_by_digest(digest).map_err(|e| match e {
            tensorfs::store::Error::Absent(sha) => Error::Weights(format!(
                "{slot_ctx}: checkpoint header {} is not downloaded locally in store {:?} \
                 (TensorFS object {sha} is absent — check that this model slot was fetched)",
                &digest[..digest.len().min(12)],
                store_path.display()
            )),
            other => Error::Weights(format!(
                "{slot_ctx}: failed to open checkpoint {} from store {:?}: {other}",
                &digest[..digest.len().min(12)],
                store_path.display()
            )),
        });
    }
    Err(Error::Weights(format!(
        "{slot_ctx}: cannot locate checkpoint for store={:?} snapshot={:?}",
        binding.store, binding.snapshot
    )))
}

fn decode_base64(input: &str) -> std::result::Result<Vec<u8>, String> {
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

fn refusal(reply: &str, code: &str, detail: &str) -> Frame {
    Frame {
        reply: reply.into(),
        ok: false,
        code: code.into(),
        detail: detail.into(),
        terminal: "refused".into(),
        origin: "runtime".into(),
        ..Frame::default()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::Cursor;

    use executor_api::{
        Binding, Cancel, Command, Event, Frame, Invoke, Json, Kind, Load, Map, PrepareRequest,
        Preview, Release, Start,
    };
    use serde_json::json;
    use tensorfs::format::{
        Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, ObjectRef, Tensor,
    };

    use super::*;
    use flux_2::Flux2Model;
    use sdxl::SdxlModel;

    fn align_chunk(offset: u64) -> u64 {
        let align = tensorfs::format::layout::ALIGN;
        (offset + align - 1) & !(align - 1)
    }

    fn build_synthetic_flux2_header_cbor() -> Vec<u8> {
        let model = Flux2Model::dev();
        let mut cursor = 0u64;
        let mut tensors = Vec::new();
        for exp in model.expected_tensors() {
            cursor = align_chunk(cursor);
            let dtype = Dtype::BF16;
            let len = dtype.byte_len(&exp.shape).unwrap();
            tensors.push(Tensor {
                key: exp.key,
                dtype,
                shape: exp.shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: cursor,
                    length: len,
                }),
            });
            cursor += len;
        }
        cursor = align_chunk(cursor);
        let chunk = ObjectRef {
            sha256: "0".repeat(64),
            length: cursor,
        };
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap();
        header.to_cbor().unwrap()
    }

    fn build_synthetic_sdxl_header_cbor() -> Vec<u8> {
        let model = SdxlModel::base_1_0();
        let mut cursor = 0u64;
        let mut tensors = Vec::new();
        for exp in model.expected_tensors() {
            cursor = align_chunk(cursor);
            let dtype = Dtype::BF16;
            let len = dtype.byte_len(&exp.shape).unwrap();
            tensors.push(Tensor {
                key: exp.key,
                dtype,
                shape: exp.shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: cursor,
                    length: len,
                }),
            });
            cursor += len;
        }
        cursor = align_chunk(cursor);
        let chunk = ObjectRef {
            sha256: "1".repeat(64),
            length: cursor,
        };
        let comp = Component {
            name: "unet".into(),
            class: ClassRef::new("diffusers", "0.36.0", "UNet2DConditionModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap();
        header.to_cbor().unwrap()
    }

    fn write_sample_tokenizer_json(dir: &Path) {
        let doc = json!({
            "version": "1.0",
            "added_tokens": [
                { "id": 0, "content": "<pad>", "special": true },
                { "id": 1, "content": "<s>", "special": true },
                { "id": 2, "content": "</s>", "special": true }
            ],
            "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false },
            "model": {
                "type": "BPE",
                "vocab": {
                    "<pad>": 0, "<s>": 1, "</s>": 2,
                    "a": 10, "Ġ": 11, "c": 12, "a": 10, "t": 13,
                    "Ġc": 20, "Ġca": 21, "Ġcat": 22
                },
                "merges": ["Ġ c", "Ġc a", "Ġca t"]
            }
        });
        fs::write(dir.join("tokenizer.json"), doc.to_string()).unwrap();
    }

    fn sample_start_command() -> Command {
        Command::Start(Start {
            devices: "cuda:0".into(),
            application: "flux-2".into(),
            package_interface: Default::default(),
            import_only: false,
            call_interfaces: vec![],
            constructions: vec![],
            memo: None,
            gpu_memory_limit: Some(6 * 1024 * 1024 * 1024),
            shared: false,
            display_limit: vec![],
            display_pace: None,
            dev: false,
                wasm_module: None,
                wasm_sha256: None,
        })
    }

    fn sample_load_command(header_path: &Path) -> Command {
        Command::Load(Box::new(Load {
            construction: "c1".into(),
            tensorfs: None,
            actor: String::new(),
            devices: "cuda:0".into(),
            models: vec![Binding {
                model_class: "Flux2Transformer2DModel".into(),
                snapshot: header_path.to_string_lossy().into_owned(),
                ..Default::default()
            }],
            attention_pin: String::new(),
        }))
    }

    fn sample_invoke_command(request_id: &str, spool: &Path) -> Command {
        Command::Invoke(Box::new(Invoke {
            tensorfs: None,
            max_output_bytes: 16 << 20,
            request_id: request_id.into(),
            construction: "c1".into(),
            entrypoint: "generate_turbo".into(),
            spool: spool.to_path_buf(),
            deadline_s: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            bits: 8,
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
        }))
    }

    fn round_trip_commands(commands: Vec<Command>, cfg: ServerConfig) -> Vec<Frame> {
        let mut inbound = Vec::new();
        for cmd in &commands {
            write_frame(&mut inbound, cmd).unwrap();
        }
        let mut reader = Cursor::new(inbound);
        let mut outbound = Vec::new();
        let mut session = ExecutorSession::new(cfg);
        serve_stream(&mut reader, &mut outbound, &mut session).unwrap();

        let mut out_reader = Cursor::new(outbound);
        let mut frames = Vec::new();
        while let Some(raw) = read_frame(&mut out_reader).unwrap() {
            let frame: Frame = serde_json::from_slice(&raw).unwrap();
            frames.push(frame);
        }
        frames
    }

    fn drive_ipc_handshake_and_shutdown(
        mut client: LocalStream,
        header_path: &Path,
        spool: &Path,
        expected_challenge: &str,
    ) {
        let mut client_reader = client.try_clone().unwrap();

        let mut send_and_recv = |cmd: &Command| -> Frame {
            write_frame(&mut client, cmd).unwrap();
            let raw = read_frame(&mut client_reader)
                .unwrap()
                .expect("expected reply frame from cozy-runtime");
            serde_json::from_slice(&raw).unwrap()
        };

        // 1. Hello
        let hello = send_and_recv(&Command::Hello);
        assert_eq!(hello.reply, "hello");
        assert!(hello.ok);
        assert_eq!(hello.hello.transport_challenge, expected_challenge);
        assert_eq!(hello.hello.pid, std::process::id());
        assert_eq!(hello.hello.pgid, std::process::id());
        assert_eq!(hello.hello.previews, 1);
        assert_eq!(hello.hello.releases, 1);
        assert_eq!(hello.hello.tensorfs_version, tensorfs::VERSION);
        for &name in SEALED_ENV_NAMES {
            assert!(
                hello.hello.sealed.contains_key(name),
                "hello.sealed missing {name}"
            );
        }

        // 2. Start
        let start = send_and_recv(&sample_start_command());
        assert_eq!(start.reply, "start");
        assert!(start.ok);
        assert!(start.quiescent);

        // 3. Load
        let load = send_and_recv(&sample_load_command(header_path));
        assert_eq!(load.reply, "load");
        assert!(load.ok);
        assert!(load.quiescent);
        assert!(load.facts.is_some());

        // 4. Invoke (typed Outcome + Metrics)
        let invoke = send_and_recv(&sample_invoke_command("req-ipc-1", spool));
        assert_eq!(invoke.reply, "invoke");
        assert!(invoke.ok);
        assert_eq!(invoke.request_id, "req-ipc-1");
        let outcome = invoke.outcome.expect("invoke must return typed Outcome");
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        {
            assert_eq!(outcome.terminal, "failed");
            assert_eq!(outcome.origin, "runtime");
            assert_eq!(outcome.code, "execution_failed");
            assert!(
                outcome.message.contains("vae"),
                "expected missing-vae diagnostic on Metal synthetic FLUX.2 fixture, got: {}",
                outcome.message
            );
        }
        #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
        {
            assert_eq!(outcome.terminal, "refused");
            assert_eq!(outcome.origin, "runtime");
            assert_eq!(outcome.code, "cuda_kernels_unavailable");
        }
        assert!(invoke.metrics.is_some());

        // 5. Release (OOB) + clean EOF shutdown
        write_frame(
            &mut client,
            &Command::Release(Release {
                constructions: vec!["c1".into()],
            }),
        )
        .unwrap();
        let _ = client.shutdown(std::net::Shutdown::Both);
        drop(client_reader);
        drop(client);
    }

    fn verify_png_dimensions(png: &[u8], expected_w: u32, expected_h: u32) {
        assert!(png.len() > 33, "PNG too small: {} B", png.len());
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10], "PNG magic");
        assert_eq!(&png[12..16], b"IHDR");
        let w = u32::from_be_bytes(png[16..20].try_into().unwrap());
        let h = u32::from_be_bytes(png[20..24].try_into().unwrap());
        assert_eq!((w, h), (expected_w, expected_h));
    }

    fn verify_webp_dimensions(webp: &[u8], expected_w: u32, expected_h: u32) {
        let hdr = strassen_media::image::decode_webp_lossless_header(webp)
            .expect("valid lossless WebP header");
        assert_eq!((hdr.width, hdr.height), (expected_w, expected_h));
    }

    #[test]
    fn executor_api_full_lifecycle_round_trip_with_real_cozytensors_header() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("model.cozytensors");
        std::fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        // Also exercise offline `inspect_checkpoint_plan` on the real on-disk `.cozytensors` file!
        let report = crate::dispatch::inspect_checkpoint(
            &header_path,
            6 * 1024 * 1024 * 1024,
            DenoiseGeometry::image_1024(),
            50,
            false,
            SmArch::Sm120,
        )
        .unwrap();
        assert_eq!(report.total_tensors, 331);
        assert_eq!(report.block_count, 56);
        assert!(report.verification.zero_budget_overflow);
        assert!(report.verification.zero_use_before_ready);
        assert_eq!(report.selected_attention_kernel, "attn.sage3_fp4");

        // Now drive the exact `executor-api` IPC wire protocol end-to-end.
        let commands = vec![
            Command::Hello,
            sample_start_command(),
            sample_load_command(&header_path),
            Command::Map(Map {
                construction: "c1".into(),
                level: Level::Gpu,
                ..Default::default()
            }),
            Command::PrepareRequest(PrepareRequest {
                request_id: "req-1".into(),
                construction: "c1".into(),
                entrypoint: "generate_turbo".into(),
                payload: Json(json!({ "width": 1024, "height": 1024, "steps": 8 })),
                attention_kernel: String::new(),
                bits: 8,
                input_metadata: BTreeMap::new(),
            }),
            Command::Preview(Preview {
                request_id: "req-1".into(),
                for_ms: 5000,
            }),
            Command::Cancel(Cancel {
                request_id: "req-1".into(),
            }),
            sample_invoke_command("req-1", dir.path()),
            Command::Release(Release {
                constructions: vec!["c1".into()],
            }),
        ];

        let replies = round_trip_commands(commands, ServerConfig::default());
        // Hello, Start, Load, Map, PrepareRequest, Invoke reply (Cancel, Preview, Release are OOB).
        assert_eq!(replies.len(), 6);
        assert_eq!(replies[0].reply, "hello");
        assert!(replies[0].ok);
        assert_eq!(replies[0].hello.previews, 1);
        assert_eq!(replies[0].hello.releases, 1);

        assert_eq!(replies[1].reply, "start");
        assert!(replies[1].ok);

        assert_eq!(replies[2].reply, "load");
        assert!(replies[2].ok);
        assert!(replies[2].facts.is_some());

        assert_eq!(replies[3].reply, "map");
        assert!(replies[3].ok);

        assert_eq!(replies[4].reply, "prepare_request");
        assert!(replies[4].ok);
        assert_eq!(replies[4].features.get("steps"), Some(&json!(8)));

        assert_eq!(replies[5].reply, "invoke");
        assert!(replies[5].ok);
        assert_eq!(
            replies[5].outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("canceled")
        );
        assert_eq!(
            replies[5].outcome.as_ref().map(|o| o.code.as_str()),
            Some("canceled")
        );
    }

    #[test]
    fn cross_platform_ipc_connect_mode_round_trip_hello_start_load_invoke_shutdown() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("model.cozytensors");
        std::fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        // Engine/Calcifer binds LocalListener; cozy-runtime dials via `serve_connect`.
        let endpoint = dir.path().join("engine.ipc");
        let listener = LocalListener::bind(&endpoint).unwrap();
        let cfg = ServerConfig {
            transport_challenge: "xs235-connect-nonce".into(),
            ..ServerConfig::default()
        };
        let ep_clone = endpoint.clone();
        let worker = std::thread::spawn(move || serve_connect(&ep_clone, cfg));

        let own = Exact::open(&Birth::own().unwrap()).unwrap().unwrap();
        let peer = listener.accept_unless(&own).unwrap().unwrap();
        drive_ipc_handshake_and_shutdown(peer, &header_path, dir.path(), "xs235-connect-nonce");

        worker.join().unwrap().unwrap();
    }

    #[test]
    fn cross_platform_ipc_listen_mode_round_trip_hello_start_load_invoke_shutdown() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("model.cozytensors");
        std::fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        // Standalone `--socket` server binds LocalListener; test client dials via `LocalStream::connect`.
        let endpoint = dir.path().join("standalone.ipc");
        let listener = LocalListener::bind(&endpoint).unwrap();
        let cfg = ServerConfig {
            transport_challenge: "xs235-listen-nonce".into(),
            ..ServerConfig::default()
        };
        let worker = std::thread::spawn(move || serve_listen_once(&listener, cfg));

        let client = connect_local_stream(&endpoint).unwrap();
        drive_ipc_handshake_and_shutdown(client, &header_path, dir.path(), "xs235-listen-nonce");

        worker.join().unwrap().unwrap();
    }

    #[test]
    fn e2e_flux2_cpu_smoke_emits_progress_valid_png_and_canonical_result_ref() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();
        write_sample_tokenizer_json(dir.path());

        let spool = dir.path().join("spool-flux2");
        let cfg = ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        };
        let commands = vec![
            Command::Hello,
            sample_start_command(),
            sample_load_command(&header_path),
            // Second Load of same construction hits warm cache (`reused: true`).
            sample_load_command(&header_path),
            Command::PrepareRequest(PrepareRequest {
                request_id: "req-flux2-e2e".into(),
                construction: "c1".into(),
                entrypoint: "generate".into(),
                payload: Json(json!({
                    "prompt": "a cat",
                    "negative_prompt": "blurry",
                    "width": 128,
                    "height": 96,
                    "num_inference_steps": 4,
                    "guidance_scale": 3.5,
                    "seed": 777,
                    "num_images": 2
                })),
                attention_kernel: String::new(),
                bits: 8,
                input_metadata: BTreeMap::new(),
            }),
            Command::Invoke(Box::new(Invoke {
                entrypoint: "generate".into(),
                ..match sample_invoke_command("req-flux2-e2e", &spool) {
                    Command::Invoke(inv) => *inv,
                    _ => unreachable!(),
                }
            })),
        ];

        let frames = round_trip_commands(commands, cfg);
        // Hello + Start + Load + Load(reused) + PrepareRequest + (8 denoise + 2 decode progress) + Invoke reply
        let load1 = &frames[2];
        assert!(load1.ok);
        assert!(!load1.reused);
        assert_eq!(load1.fields["has_tokenizer"], json!(true));
        let load2 = &frames[3];
        assert!(load2.ok);
        assert!(load2.reused);

        let prep = &frames[4];
        assert!(prep.ok);
        assert_eq!(prep.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        assert_eq!(prep.features.get("steps"), Some(&json!(4)));
        assert_eq!(prep.features.get("num_images"), Some(&json!(2)));
        assert_eq!(prep.features.get("prompt_tokens"), Some(&json!(4))); // <s>, a, Ġcat, </s>

        let progress_frames: Vec<&Frame> = frames
            .iter()
            .filter(|f| f.event == Some(Event::Progress))
            .collect();
        assert_eq!(progress_frames.len(), 10);
        let denoise_frames: Vec<&&Frame> = progress_frames
            .iter()
            .filter(|f| f.stage == "denoising")
            .collect();
        let decode_frames: Vec<&&Frame> = progress_frames
            .iter()
            .filter(|f| f.stage == "decoding")
            .collect();
        assert_eq!(denoise_frames.len(), 8);
        assert_eq!(decode_frames.len(), 2);
        assert_eq!(denoise_frames[0].kind, Kind::Progress);
        assert_eq!(denoise_frames[0].position, Some(1));
        assert_eq!(denoise_frames[7].position, Some(8));
        assert_eq!(denoise_frames[7].total, Some(8));
        assert_eq!(decode_frames[1].position, Some(2));
        assert_eq!(decode_frames[1].total, Some(2));

        let reply = frames.last().unwrap();
        assert_eq!(reply.reply, "invoke");
        assert!(reply.ok);
        assert!(reply.quiescent);
        assert!(reply.poisoned.is_empty());
        assert_eq!(
            reply.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded")
        );

        // Verify exact TensorD `device_executor::read_result` contract on `result.canonical`.
        let rref = reply.result_ref.as_ref().expect("result_ref must be set");
        let doc_bytes = fs::read(spool.join(RESULT_DOCUMENT)).unwrap();
        assert_eq!(doc_bytes.len() as u64, rref.length);
        assert_eq!(format!("sha256:{}", hex_digest(&doc_bytes)), rref.digest);

        let doc: Value = serde_json::from_slice(&doc_bytes).unwrap();
        let imgs = doc["images"].as_array().expect("images list");
        assert_eq!(imgs.len(), 2);
        assert_eq!(reply.outputs.len(), 2);

        for (i, out) in reply.outputs.iter().enumerate() {
            assert_eq!(out.output_id, format!("images[{i}]"));
            assert_eq!(out.asset_ref, format!("attempt:req-flux2-e2e/image/{i}"));
            assert_eq!(out.kind, "image");
            assert_eq!(out.media_type, "image/webp");
            let webp = fs::read(spool.join(format!("image-{i}"))).unwrap();
            assert_eq!(out.size_bytes, Some(webp.len() as u64));
            verify_webp_dimensions(&webp, 128, 96);
            assert_eq!(imgs[i]["asset_ref"], json!(out.asset_ref));
            assert_eq!(
                imgs[i]["digest"],
                json!(format!("sha256:{}", hex_digest(&webp)))
            );
        }
    }

    #[test]
    fn e2e_sdxl_cpu_smoke_respects_package_interface_single_image_and_aspect_ratio() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("sdxl.cozytensors");
        fs::write(&header_path, build_synthetic_sdxl_header_cbor()).unwrap();

        let iface_path = dir.path().join("package-interface.json");
        fs::write(
            &iface_path,
            json!({
                "format": "cozy.package.interface/1",
                "entrypoints": [{
                    "name": "generate",
                    "result": {
                        "fields": [
                            { "name": "image", "type": { "asset": "image" } }
                        ]
                    }
                }]
            })
            .to_string(),
        )
        .unwrap();

        let spool = dir.path().join("spool-sdxl");
        let cfg = ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        };
        let commands = vec![
            Command::Hello,
            Command::Start(Start {
                devices: "cuda:0".into(),
                application: "sdxl".into(),
                package_interface: iface_path,
                import_only: false,
                call_interfaces: vec![],
                constructions: vec![],
                memo: None,
                gpu_memory_limit: Some(8 * 1024 * 1024 * 1024),
                shared: false,
                display_limit: vec![],
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            }),
            Command::Load(Box::new(Load {
                construction: "sdxl-1".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    model_class: "UNet2DConditionModel".into(),
                    model_binding_path: "generate.models.unet".into(),
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
            })),
            // Invalid width rejected cleanly in PrepareRequest!
            Command::PrepareRequest(PrepareRequest {
                request_id: "req-bad".into(),
                construction: "sdxl-1".into(),
                entrypoint: "generate".into(),
                payload: Json(json!({ "width": 100, "height": 100 })),
                attention_kernel: String::new(),
                bits: 0,
                input_metadata: BTreeMap::new(),
            }),
            Command::PrepareRequest(PrepareRequest {
                request_id: "req-sdxl-1".into(),
                construction: "sdxl-1".into(),
                entrypoint: "generate".into(),
                payload: Json(json!({
                    "prompt": "alpine sunrise over misty peaks",
                    "aspect_ratio": "16:9",
                    "megapixels": 1,
                    "steps": 3,
                    "guidance_scale": 7.5,
                    "seed": 1234
                })),
                attention_kernel: String::new(),
                bits: 0,
                input_metadata: BTreeMap::new(),
            }),
            Command::Invoke(Box::new(Invoke {
                tensorfs: None,
                max_output_bytes: 16 << 20,
                request_id: "req-sdxl-1".into(),
                construction: "sdxl-1".into(),
                entrypoint: "generate".into(),
                spool: spool.clone(),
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
            })),
        ];

        let frames = round_trip_commands(commands, cfg);
        // Hello(0), Start(1), Load(2), BadPrepare(3), GoodPrepare(4), 3 denoise + 1 decode(5..9), Invoke(9)
        assert_eq!(frames[3].reply, "prepare_request");
        assert!(!frames[3].ok);
        assert_eq!(frames[3].code, "invalid_request");

        assert_eq!(frames[4].reply, "prepare_request");
        assert!(frames[4].ok);
        assert_eq!(frames[4].features.get("width"), Some(&json!(1344)));
        assert_eq!(frames[4].features.get("height"), Some(&json!(768)));
        assert_eq!(frames[4].features.get("output_format"), Some(&json!("webp")));

        let reply = frames.last().unwrap();
        assert_eq!(reply.reply, "invoke");
        assert!(reply.ok);
        assert_eq!(reply.outputs.len(), 1);
        assert_eq!(reply.outputs[0].output_id, "image");
        assert_eq!(reply.outputs[0].asset_ref, "attempt:req-sdxl-1/image/0");
        assert_eq!(reply.outputs[0].media_type, "image/webp");

        let rref = reply.result_ref.as_ref().unwrap();
        let doc_bytes = fs::read(spool.join(RESULT_DOCUMENT)).unwrap();
        assert_eq!(format!("sha256:{}", hex_digest(&doc_bytes)), rref.digest);
        let doc: Value = serde_json::from_slice(&doc_bytes).unwrap();
        assert_eq!(doc["image"]["asset_ref"], json!("attempt:req-sdxl-1/image/0"));
        let webp = fs::read(spool.join("image-0")).unwrap();
        verify_webp_dimensions(&webp, 1344, 768);
    }

    #[test]
    fn e2e_sdxl_cpu_smoke_honors_explicit_png_output_format() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("sdxl.cozytensors");
        fs::write(&header_path, build_synthetic_sdxl_header_cbor()).unwrap();

        let iface_path = dir.path().join("package-interface.json");
        fs::write(
            &iface_path,
            json!({
                "format": "cozy.package.interface/1",
                "entrypoints": [{
                    "name": "generate",
                    "result": {
                        "fields": [
                            { "name": "image", "type": { "asset": "image" } }
                        ]
                    }
                }]
            })
            .to_string(),
        )
        .unwrap();

        let spool = dir.path().join("spool-sdxl-png");
        let cfg = ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        };
        let commands = vec![
            Command::Hello,
            Command::Start(Start {
                devices: "cuda:0".into(),
                application: "sdxl".into(),
                package_interface: iface_path,
                import_only: false,
                call_interfaces: vec![],
                constructions: vec![],
                memo: None,
                gpu_memory_limit: Some(8 * 1024 * 1024 * 1024),
                shared: false,
                display_limit: vec![],
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            }),
            Command::Load(Box::new(Load {
                construction: "sdxl-png".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    model_class: "UNet2DConditionModel".into(),
                    model_binding_path: "generate.models.unet".into(),
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
            })),
            Command::PrepareRequest(PrepareRequest {
                request_id: "req-sdxl-png".into(),
                construction: "sdxl-png".into(),
                entrypoint: "generate".into(),
                payload: Json(json!({
                    "prompt": "explicit png test",
                    "width": 128,
                    "height": 128,
                    "steps": 2,
                    "seed": 42,
                    "output_format": "png"
                })),
                attention_kernel: String::new(),
                bits: 0,
                input_metadata: BTreeMap::new(),
            }),
            Command::Invoke(Box::new(Invoke {
                tensorfs: None,
                max_output_bytes: 16 << 20,
                request_id: "req-sdxl-png".into(),
                construction: "sdxl-png".into(),
                entrypoint: "generate".into(),
                spool: spool.clone(),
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
            })),
        ];

        let frames = round_trip_commands(commands, cfg);
        assert_eq!(frames[3].reply, "prepare_request");
        assert!(frames[3].ok);
        assert_eq!(frames[3].features.get("output_format"), Some(&json!("png")));

        let reply = frames.last().unwrap();
        assert_eq!(reply.reply, "invoke");
        assert!(reply.ok);
        assert_eq!(reply.outputs.len(), 1);
        assert_eq!(reply.outputs[0].media_type, "image/png");
        let png = fs::read(spool.join("image-0")).unwrap();
        verify_png_dimensions(&png, 128, 128);
    }

    #[test]
    fn mid_stream_cancel_does_not_leak_flag_and_retry_with_same_request_id_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        let (mut client, server_stream) = platform::ipc::pair().unwrap();
        let cfg = ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        };
        let worker = std::thread::spawn(move || serve_ipc_stream(server_stream, cfg));

        let mut client_reader = client.try_clone().unwrap();
        let mut recv_frame = || -> Frame {
            let raw = read_frame(&mut client_reader)
                .unwrap()
                .expect("expected frame");
            serde_json::from_slice(&raw).unwrap()
        };

        // Hello + Start + Load
        write_frame(&mut client, &Command::Hello).unwrap();
        assert!(recv_frame().ok);
        write_frame(&mut client, &sample_start_command()).unwrap();
        assert!(recv_frame().ok);
        write_frame(&mut client, &sample_load_command(&header_path)).unwrap();
        assert!(recv_frame().ok);

        // Prepare a 200-step request and cancel it mid-stream over split IPC!
        write_frame(
            &mut client,
            &Command::PrepareRequest(PrepareRequest {
                request_id: "req-retry-id".into(),
                construction: "c1".into(),
                entrypoint: "generate".into(),
                payload: Json(json!({ "width": 64, "height": 64, "steps": 200 })),
                attention_kernel: String::new(),
                bits: 8,
                input_metadata: BTreeMap::new(),
            }),
        )
        .unwrap();
        assert!(recv_frame().ok);

        let spool1 = dir.path().join("spool-canceled");
        write_frame(
            &mut client,
            &Command::Invoke(Box::new(Invoke {
                entrypoint: "generate".into(),
                ..match sample_invoke_command("req-retry-id", &spool1) {
                    Command::Invoke(inv) => *inv,
                    _ => unreachable!(),
                }
            })),
        )
        .unwrap();

        let mut sent_cancel = false;
        let cancel_reply = loop {
            let f = recv_frame();
            if f.event == Some(Event::Progress) {
                if !sent_cancel {
                    write_frame(
                        &mut client,
                        &Command::Cancel(Cancel {
                            request_id: "req-retry-id".into(),
                        }),
                    )
                    .unwrap();
                    sent_cancel = true;
                }
            } else {
                break f;
            }
        };
        assert_eq!(cancel_reply.reply, "invoke");
        assert!(cancel_reply.ok);
        assert!(cancel_reply.quiescent);
        assert_eq!(
            cancel_reply.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("canceled")
        );

        // Immediately retry the EXACT SAME request_id: must NOT see a stale cancel flag!
        write_frame(
            &mut client,
            &Command::PrepareRequest(PrepareRequest {
                request_id: "req-retry-id".into(),
                construction: "c1".into(),
                entrypoint: "generate".into(),
                payload: Json(json!({ "width": 64, "height": 64, "steps": 2 })),
                attention_kernel: String::new(),
                bits: 8,
                input_metadata: BTreeMap::new(),
            }),
        )
        .unwrap();
        assert!(recv_frame().ok);

        let spool2 = dir.path().join("spool-retried");
        write_frame(
            &mut client,
            &Command::Invoke(Box::new(Invoke {
                entrypoint: "generate".into(),
                ..match sample_invoke_command("req-retry-id", &spool2) {
                    Command::Invoke(inv) => *inv,
                    _ => unreachable!(),
                }
            })),
        )
        .unwrap();

        let retry_reply = loop {
            let f = recv_frame();
            if f.event != Some(Event::Progress) {
                break f;
            }
        };
        assert_eq!(retry_reply.reply, "invoke");
        assert!(retry_reply.ok);
        assert_eq!(
            retry_reply.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded")
        );
        assert!(retry_reply.result_ref.is_some());

        let _ = client.shutdown(std::net::Shutdown::Both);
        drop(client_reader);
        drop(client);
        worker.join().unwrap().unwrap();
    }

    #[test]
    fn single_image_schema_refuses_num_images_gt_1_and_zero_max_output_bytes_maps_to_none() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        let iface_path = dir.path().join("iface.json");
        fs::write(
            &iface_path,
            json!({
                "format": "cozy.package.interface/1",
                "entrypoints": [{
                    "name": "generate",
                    "result": {
                        "fields": [{ "name": "image", "type": { "asset": "image" } }]
                    }
                }]
            })
            .to_string(),
        )
        .unwrap();

        let spool = dir.path().join("spool-zero-cap");
        let cfg = ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        };
        let commands = vec![
            Command::Hello,
            Command::Start(Start {
                devices: "cuda:0".into(),
                application: "flux-2".into(),
                package_interface: iface_path,
                import_only: false,
                call_interfaces: vec![],
                constructions: vec![],
                memo: None,
                gpu_memory_limit: Some(6 * 1024 * 1024 * 1024),
                shared: false,
                display_limit: vec![],
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            }),
            sample_load_command(&header_path),
            // num_images=2 on OutputSchema::Single("image") must be refused!
            Command::PrepareRequest(PrepareRequest {
                request_id: "req-single-bad".into(),
                construction: "c1".into(),
                entrypoint: "generate".into(),
                payload: Json(json!({ "width": 64, "height": 64, "steps": 2, "num_images": 2 })),
                attention_kernel: String::new(),
                bits: 8,
                input_metadata: BTreeMap::new(),
            }),
            // num_images=1 with max_output_bytes == 0 must succeed with Frame.max_output_bytes == None!
            Command::PrepareRequest(PrepareRequest {
                request_id: "req-single-ok".into(),
                construction: "c1".into(),
                entrypoint: "generate".into(),
                payload: Json(json!({ "width": 64, "height": 64, "steps": 2, "num_images": 1 })),
                attention_kernel: String::new(),
                bits: 8,
                input_metadata: BTreeMap::new(),
            }),
            Command::Invoke(Box::new(Invoke {
                entrypoint: "generate".into(),
                max_output_bytes: 0,
                ..match sample_invoke_command("req-single-ok", &spool) {
                    Command::Invoke(inv) => *inv,
                    _ => unreachable!(),
                }
            })),
        ];

        let frames = round_trip_commands(commands, cfg);
        assert_eq!(frames[3].reply, "prepare_request");
        assert!(!frames[3].ok);
        assert_eq!(frames[3].code, "invalid_request");

        let invoke_reply = frames.last().unwrap();
        assert_eq!(invoke_reply.reply, "invoke");
        assert!(invoke_reply.ok);
        assert_eq!(
            invoke_reply.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded")
        );
        assert_eq!(invoke_reply.max_output_bytes, None);
    }

    #[test]
    fn spool_validation_digest_validation_and_base64_padding_reject_malformed_inputs() {
        let dir = tempfile::tempdir().unwrap();

        // 1. Empty spool and `..` parent traversal rejected.
        assert!(validate_spool_dir(Path::new("")).is_err());
        assert!(validate_spool_dir(&dir.path().join("../escape")).is_err());

        // 2. Symlinked spool directory and symlinked output file rejected on Unix.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let real_dir = dir.path().join("real");
            fs::create_dir_all(&real_dir).unwrap();
            let link_dir = dir.path().join("link-spool");
            symlink(&real_dir, &link_dir).unwrap();
            assert!(validate_spool_dir(&link_dir).is_err());

            let target = dir.path().join("target.bin");
            fs::write(&target, b"victim").unwrap();
            let link_file = real_dir.join("image-0");
            symlink(&target, &link_file).unwrap();
            assert!(write_spool_file_checked(&link_file, b"new").is_err());
            assert_eq!(fs::read(&target).unwrap(), b"victim");
        }

        // 3. Invalid non-hex / short snapshot digest rejected in `open_binding_checkpoint`.
        let store = Store::open(dir.path().join("store")).unwrap();
        let bad_binding = Binding {
            store: store.root().to_string_lossy().into_owned(),
            snapshot: "sha256:../etc/passwd".into(),
            ..Default::default()
        };
        assert!(open_binding_checkpoint(&bad_binding, "model", None).is_err());
        let short_binding = Binding {
            store: store.root().to_string_lossy().into_owned(),
            snapshot: "sha256:abcd".into(),
            ..Default::default()
        };
        assert!(open_binding_checkpoint(&short_binding, "model", None).is_err());

        // 4. Malformed mid-stream base64 padding rejected cleanly.
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello");
        assert!(decode_base64("AA=A").is_err());
        assert!(decode_base64("AA==AAAA").is_err());
        assert!(decode_base64("AAA=AAAA").is_err());
    }

    fn build_synthetic_minimax_h3_header_cbor() -> Vec<u8> {
        let model = minimax_h3::MinimaxH3Model::ref2va();
        let mut cursor = 0u64;
        let mut tensors = Vec::new();
        for exp in model.expected_tensors() {
            cursor = align_chunk(cursor);
            let dtype = Dtype::BF16;
            let len = dtype.byte_len(&exp.shape).unwrap();
            tensors.push(Tensor {
                key: exp.key,
                dtype,
                shape: exp.shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: cursor,
                    length: len,
                }),
            });
            cursor += len;
        }
        cursor = align_chunk(cursor);
        let chunk = ObjectRef {
            sha256: "2".repeat(64),
            length: cursor,
        };
        let comp = Component {
            name: model.component_name().into(),
            class: ClassRef::new("diffusers", "0.36.0", "MiniMaxH3Transformer3DModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap();
        header.to_cbor().unwrap()
    }

    #[test]
    fn e2e_minimax_h3_ipc_invoke_with_mock_cozy_llama_emits_progress_mp4_and_av_context_spool() {
        if !strassen_media::mux::ffmpeg_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("minimax-h3.cozytensors");
        fs::write(&header_path, build_synthetic_minimax_h3_header_cbor()).unwrap();

        let llm_socket = dir.path().join("cozy-llama-h3.ipc");
        let llm_listener = LocalListener::bind(&llm_socket).unwrap();
        let tiny_dim = crate::minimax_h3_app::tiny_synthetic_h3_config().text_dim as usize;
        let llm_server = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            llm_listener,
            tiny_dim,
            6,
            vec![1, 0, 0, 1, 1, 1],
            vec![crate::llm_client::H3_QWEN3_VL_LAYER_OUT],
        );

        let spool = dir.path().join("spool-h3");
        let img_b64 = crate::llm_client::encode_base64(&vec![150u8; 32 * 32 * 3]);
        let cfg = ServerConfig {
            cpu_smoke_mode: true,
            default_vram_bytes: 24 * 1024 * 1024 * 1024,
            llm_client: LlmClientConfig {
                endpoint: Some(llm_socket),
                construction: "qwen3-vl".into(),
                spool_root: Some(dir.path().to_path_buf()),
                ..LlmClientConfig::default()
            },
            ..ServerConfig::default()
        };

        let commands = vec![
            Command::Hello,
            Command::Start(Start {
                devices: "cuda:0".into(),
                application: "minimax-h3".into(),
                package_interface: Default::default(),
                import_only: false,
                call_interfaces: vec![],
                constructions: vec![],
                memo: None,
                gpu_memory_limit: Some(24 * 1024 * 1024 * 1024),
                shared: false,
                display_limit: vec![],
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            }),
            Command::Load(Box::new(Load {
                construction: "h3-1".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    model_class: "MiniMaxH3Transformer3DModel".into(),
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
            })),
            // Audio-only Ref2VA must be refused cleanly in PrepareRequest!
            Command::PrepareRequest(PrepareRequest {
                request_id: "req-h3-audio-only".into(),
                construction: "h3-1".into(),
                entrypoint: "generate".into(),
                payload: Json(json!({
                    "prompt": "audio only should fail",
                    "audio_references": ["/tmp/voice.wav"]
                })),
                attention_kernel: String::new(),
                bits: 8,
                input_metadata: BTreeMap::new(),
            }),
            // Valid Ref2VA request with inline image ref + AVContext v3 export!
            Command::PrepareRequest(PrepareRequest {
                request_id: "req-h3-e2e".into(),
                construction: "h3-1".into(),
                entrypoint: "generate".into(),
                payload: Json(json!({
                    "prompt": "a lantern floats above <Picture 1>",
                    "images": [{ "width": 32, "height": 32, "rgb_base64": img_b64 }],
                    "width": 64,
                    "height": 64,
                    "num_frames": 124,
                    "steps": 2,
                    "seed": 42,
                    "carry_frames": 22,
                    "carry_audio": true,
                    "export_av_context": true
                })),
                attention_kernel: String::new(),
                bits: 8,
                input_metadata: BTreeMap::new(),
            }),
            Command::Invoke(Box::new(Invoke {
                construction: "h3-1".into(),
                entrypoint: "generate".into(),
                ..match sample_invoke_command("req-h3-e2e", &spool) {
                    Command::Invoke(inv) => *inv,
                    _ => unreachable!(),
                }
            })),
        ];

        let frames = round_trip_commands(commands, cfg);
        let reply = frames.last().unwrap();
        assert_eq!(
            reply.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded"),
            "invoke failed before mock llm completed: {:?}",
            reply.outcome
        );
        llm_server.join().unwrap();

        // 0=Hello, 1=Start, 2=Load, 3=AudioOnlyRefusal, 4=GoodPrepare, 5..=Progress + Invoke
        assert!(frames[2].ok);
        assert_eq!(frames[2].fields["family"], json!("minimax-h3"));

        assert_eq!(frames[3].reply, "prepare_request");
        assert!(!frames[3].ok);
        assert_eq!(frames[3].code, "invalid_request");
        assert!(frames[3].detail.contains("audio-only"));

        assert_eq!(frames[4].reply, "prepare_request");
        assert!(frames[4].ok);
        assert_eq!(frames[4].features.get("qwen3vl_mode"), Some(&json!("ref2va")));
        assert_eq!(frames[4].features.get("trunk"), Some(&json!("transformer_ref")));

        let progress: Vec<&Frame> = frames
            .iter()
            .filter(|f| f.event == Some(Event::Progress))
            .collect();
        assert!(progress.iter().any(|f| f.stage == "denoising"));
        assert!(progress.iter().any(|f| f.stage == "decoding"));

        let reply = frames.last().unwrap();
        assert_eq!(reply.reply, "invoke");
        assert!(reply.ok);
        assert!(reply.quiescent);
        assert_eq!(
            reply.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded")
        );

        let rref = reply.result_ref.as_ref().expect("result_ref");
        let doc_bytes = fs::read(spool.join(RESULT_DOCUMENT)).unwrap();
        assert_eq!(doc_bytes.len() as u64, rref.length);
        assert_eq!(format!("sha256:{}", hex_digest(&doc_bytes)), rref.digest);

        let doc: Value = serde_json::from_slice(&doc_bytes).unwrap();
        assert_eq!(doc["video"]["asset_ref"], json!("attempt:req-h3-e2e/video/0"));
        assert_eq!(doc["video"]["media_type"], json!("video/mp4"));
        assert_eq!(doc["av_context"]["version"], json!(3));

        assert_eq!(reply.outputs.len(), 2);
        assert_eq!(reply.outputs[0].output_id, "video");
        assert_eq!(reply.outputs[0].media_type, "video/mp4");
        assert_eq!(reply.outputs[1].output_id, "av_context");
        assert_eq!(reply.outputs[1].media_type, "application/x-safetensors");

        // Probe spooled MP4 + decode spooled AVContext v3!
        let probe = strassen_media::mux::Mp4Reader::probe(&spool.join("video-0")).unwrap();
        assert_eq!((probe.width, probe.height), (64, 64));
        assert!(probe.has_audio);

        let av_bytes = fs::read(spool.join("tensor-av_context.safetensors")).unwrap();
        let av_ctx = minimax_h3::continuation::AVContext::decode_safetensors(&av_bytes).unwrap();
        assert_eq!(av_ctx.carry().frames, 22);
    }

    fn build_synthetic_minimax_h3_with_text_encoder_header_cbor() -> Vec<u8> {
        let model = minimax_h3::MinimaxH3Model::ref2va();
        let mut cursor = 0u64;
        let mut tensors = Vec::new();
        for exp in model.expected_tensors() {
            cursor = align_chunk(cursor);
            let dtype = Dtype::BF16;
            let len = dtype.byte_len(&exp.shape).unwrap();
            tensors.push(Tensor {
                key: exp.key,
                dtype,
                shape: exp.shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: cursor,
                    length: len,
                }),
            });
            cursor += len;
        }
        cursor = align_chunk(cursor);
        let te_len = Dtype::BF16.byte_len(&[4, 4]).unwrap();
        let te_tensor = Tensor {
            key: "model.embed_tokens.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![4, 4],
            body: Body::Data(Location {
                chunk: 0,
                offset: cursor,
                length: te_len,
            }),
        };
        cursor += te_len;
        cursor = align_chunk(cursor);
        let chunk = ObjectRef {
            sha256: "3".repeat(64),
            length: cursor,
        };
        let dit_comp = Component {
            name: model.component_name().into(),
            class: ClassRef::new("diffusers", "0.36.0", "MiniMaxH3Transformer3DModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let te_comp = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("transformers", "4.51.0", "Qwen3VLForConditionalGeneration"),
            config: Config::new(),
            tensors: vec![te_tensor],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header =
            Header::new(vec![chunk], None, vec![dit_comp, te_comp], Metadata::new()).unwrap();
        header.to_cbor().unwrap()
    }

    fn build_synthetic_pdd8_turbo_header_cbor() -> Vec<u8> {
        let chunk = ObjectRef {
            sha256: "4".repeat(64),
            length: align_chunk(64),
        };
        let make_comp = |name: &str| Component {
            name: name.to_owned(),
            class: ClassRef::new("cozy", "1.0.0", "MiniMaxH3TurboOverlay"),
            config: Config::new(),
            tensors: vec![Tensor {
                key: "proj_out.bias".into(),
                dtype: Dtype::F32,
                shape: vec![8, 2],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 64,
                }),
            }],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(
            vec![chunk],
            None,
            vec![make_comp("fl2va_turbo"), make_comp("ref2va_turbo")],
            Metadata::new(),
        )
        .unwrap();
        header.to_cbor().unwrap()
    }

    fn build_synthetic_text_encoder_only_header_cbor() -> Vec<u8> {
        let chunk = ObjectRef {
            sha256: "5".repeat(64),
            length: align_chunk(32),
        };
        let comp = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("transformers", "4.51.0", "Mistral3ForConditionalGeneration"),
            config: Config::new(),
            tensors: vec![Tensor {
                key: "model.embed_tokens.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![4, 4],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 32,
                }),
            }],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap();
        header.to_cbor().unwrap()
    }

    #[test]
    fn on_load_discovers_unified_text_encoder_companion_pdd8_and_forwards_to_cozy_llama() {
        let dir = tempfile::tempdir().unwrap();
        let h3_path = dir.path().join("minimax-h3-unified.cozytensors");
        fs::write(&h3_path, build_synthetic_minimax_h3_with_text_encoder_header_cbor()).unwrap();
        let turbo_path = dir.path().join("minimax-h3-turbo-lora.cozytensors");
        fs::write(&turbo_path, build_synthetic_pdd8_turbo_header_cbor()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
            default_vram_bytes: 24 * 1024 * 1024 * 1024,
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(session.handle_command(Command::Hello).unwrap().ok);
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "cuda:0".into(),
                    application: "minimax-h3".into(),
                    package_interface: Default::default(),
                    import_only: false,
                    call_interfaces: vec![],
                    constructions: vec![],
                    memo: None,
                    gpu_memory_limit: Some(24 * 1024 * 1024 * 1024),
                    shared: false,
                    display_limit: vec![],
                    display_pace: None,
                    dev: false,
                wasm_module: None,
                wasm_sha256: None,
                }))
                .unwrap()
                .ok
        );

        let load_reply = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "h3-unified".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![
                    Binding {
                        model_class: "MiniMaxH3Transformer3DModel".into(),
                        model_parameter_name: "base_model".into(),
                        snapshot: h3_path.to_string_lossy().into_owned(),
                        ..Default::default()
                    },
                    Binding {
                        model_class: "MiniMaxH3TurboOverlay".into(),
                        model_parameter_name: "turbo_lora".into(),
                        snapshot: turbo_path.to_string_lossy().into_owned(),
                        ..Default::default()
                    },
                ],
                attention_pin: String::new(),
            })))
            .unwrap();
        assert!(load_reply.ok, "Load failed: {:?}", load_reply.detail);
        assert_eq!(load_reply.fields["has_text_encoder"], json!(true));
        assert_eq!(load_reply.fields["has_pdd8_turbo"], json!(true));

        let loaded = session.constructions.get("h3-unified").unwrap();
        assert_eq!(
            loaded.text_encoder_binding,
            Some((h3_path.clone(), None, "text_encoder".into()))
        );
        let pdd8_ck = loaded
            .pdd8_checkpoint
            .as_ref()
            .expect("companion PDD-8 Turbo checkpoint must be captured");
        assert!(pdd8_ck.header().component("fl2va_turbo").is_some());
        assert!(pdd8_ck.header().component("ref2va_turbo").is_some());

        let resolved = resolve_llm_client_config(
            &LlmClientConfig::default(),
            "cuda:0",
            ModelFamily::MinimaxH3,
            loaded.text_encoder_binding.as_ref(),
            loaded.text_encoder_weights_fingerprint.as_deref(),
        );
        assert_eq!(resolved.devices, "cuda:0");
        assert_eq!(resolved.model_snapshot.as_deref(), Some(h3_path.as_path()));
        assert_eq!(resolved.model_component.as_deref(), Some("text_encoder"));
        // Owner decision (2026-12-10, #4297): `cozy-llama` constructions are keyed by
        // `component_weights_fingerprint` (DiT-family-agnostic `llm-w-<fp16>-<component>`) so
        // sibling checkpoints sharing identical weights with different tokenizer/chat-template
        // metadata share one resident GPU model in the shared daemon.
        assert!(resolved.construction.starts_with("llm-w-"));
        assert!(resolved.construction.ends_with("-text_encoder"));

        // Companion `text_encoder` binding on FLUX.2 with TensorFS store + sha256 snapshot digest.
        let store = Store::open(dir.path().join("tfs-store")).unwrap();
        let flux_obj = store.put_bytes(&build_synthetic_flux2_header_cbor()).unwrap();
        let te_obj = store
            .put_bytes(&build_synthetic_text_encoder_only_header_cbor())
            .unwrap();
        let load_flux = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "flux2-split".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![
                    Binding {
                        model_class: "Flux2Transformer2DModel".into(),
                        model_parameter_name: "transformer".into(),
                        store: store.root().to_string_lossy().into_owned(),
                        snapshot: format!("sha256:{}", flux_obj.sha256),
                        ..Default::default()
                    },
                    Binding {
                        model_class: "Mistral3ForConditionalGeneration".into(),
                        model_parameter_name: "text_encoder".into(),
                        store: store.root().to_string_lossy().into_owned(),
                        snapshot: format!("sha256:{}", te_obj.sha256),
                        ..Default::default()
                    },
                ],
                attention_pin: String::new(),
            })))
            .unwrap();
        assert!(load_flux.ok, "FLUX.2 Load failed: {:?}", load_flux.detail);
        assert_eq!(load_flux.fields["has_text_encoder"], json!(true));
        assert_eq!(load_flux.fields["has_pdd8_turbo"], json!(false));

        let loaded_flux = session.constructions.get("flux2-split").unwrap();
        let resolved_flux = resolve_llm_client_config(
            &LlmClientConfig::default(),
            "cuda:0",
            ModelFamily::Flux2,
            loaded_flux.text_encoder_binding.as_ref(),
            loaded_flux.text_encoder_weights_fingerprint.as_deref(),
        );
        assert_eq!(resolved_flux.devices, "cuda:0");
        assert_eq!(
            resolved_flux.model_snapshot.as_deref(),
            Some(Path::new(&format!("sha256:{}", te_obj.sha256)))
        );
        assert_eq!(resolved_flux.model_store.as_deref(), Some(store.root()));
        assert_eq!(
            resolved_flux.model_component.as_deref(),
            Some("text_encoder")
        );
        let expected_te_fp = loaded_flux
            .text_encoder_weights_fingerprint
            .as_deref()
            .expect("text_encoder weights fingerprint computed on Load");
        assert_eq!(
            resolved_flux.construction,
            crate::llm_client::llm_construction_key_for_weights(expected_te_fp, Some("text_encoder"))
        );
        assert_eq!(
            resolved_flux.weights_fingerprint.as_deref(),
            Some(expected_te_fp)
        );

        // E2E check: invoking MiniMax-H3 forwards `components: ["text_encoder"]` + `devices: "cuda:0"`
        // + shared `(snapshot, component)` `llm-*` construction to `cozy-llama`!
        if !strassen_media::mux::ffmpeg_available() {
            return;
        }
        let llm_socket = dir.path().join("cozy-llama-wiring.ipc");
        let llm_listener = LocalListener::bind(&llm_socket).unwrap();
        let tiny_dim = crate::minimax_h3_app::tiny_synthetic_h3_config().text_dim as usize;
        let seen_load = Arc::new(Mutex::new(None::<(String, String, String, Vec<String>)>));
        let seen_load_clone = Arc::clone(&seen_load);

        let llm_srv = std::thread::spawn(move || {
            let own = Exact::open(&Birth::own().unwrap()).unwrap().unwrap();
            let Some(mut stream) = llm_listener.accept_unless(&own).unwrap() else {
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
                    Command::Start(_) => Frame {
                        reply: "start".into(),
                        ok: true,
                        quiescent: true,
                        ..Frame::default()
                    },
                    Command::Load(load) => {
                        let b = load.models.first().expect("binding");
                        *seen_load_clone.lock().unwrap() = Some((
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
                        let hs = crate::llm_client::ExtractedHiddenStates {
                            hidden_states_bf16: [0x3c, 0x3f].repeat(4 * tiny_dim),
                            seq_len: 4,
                            hidden_dim: tiny_dim,
                            token_tags: vec![1, 1, 1, 1],
                            attention_mask: Some(vec![1; 4]),
                            image_pad_mask: None,
                            captured_layers: vec!["l_out-49".into()],
                        };
                        let st = crate::llm_client::encode_hidden_states_safetensors(&hs).unwrap();
                        fs::write(inv.spool.join("tensor-hidden_states.safetensors"), &st).unwrap();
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
                    _ => Frame {
                        reply: "ok".into(),
                        ok: true,
                        ..Frame::default()
                    },
                };
                write_frame(&mut stream, &reply).unwrap();
            }
        });

        let spool = dir.path().join("spool-h3-wiring");
        let commands = vec![
            Command::Hello,
            Command::Start(Start {
                devices: "cuda:0".into(),
                application: "minimax-h3".into(),
                package_interface: Default::default(),
                import_only: false,
                call_interfaces: vec![],
                constructions: vec![],
                memo: None,
                gpu_memory_limit: Some(24 * 1024 * 1024 * 1024),
                shared: false,
                display_limit: vec![],
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            }),
            Command::Load(Box::new(Load {
                construction: "h3-unified".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    model_class: "MiniMaxH3Transformer3DModel".into(),
                    snapshot: h3_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
            })),
            Command::PrepareRequest(PrepareRequest {
                request_id: "req-h3-wiring".into(),
                construction: "h3-unified".into(),
                entrypoint: "generate".into(),
                payload: Json(json!({
                    "prompt": "sunlight over pine trees",
                    "width": 64,
                    "height": 64,
                    "num_frames": 22,
                    "steps": 2,
                    "seed": 42,
                    "export_av_context": false
                })),
                attention_kernel: String::new(),
                bits: 8,
                input_metadata: BTreeMap::new(),
            }),
            Command::Invoke(Box::new(Invoke {
                construction: "h3-unified".into(),
                entrypoint: "generate".into(),
                ..match sample_invoke_command("req-h3-wiring", &spool) {
                    Command::Invoke(inv) => *inv,
                    _ => unreachable!(),
                }
            })),
        ];

        let cfg = ServerConfig {
            cpu_smoke_mode: true,
            default_vram_bytes: 24 * 1024 * 1024 * 1024,
            llm_client: LlmClientConfig {
                endpoint: Some(llm_socket),
                spool_root: Some(dir.path().to_path_buf()),
                ..LlmClientConfig::default()
            },
            ..ServerConfig::default()
        };
        let frames = round_trip_commands(commands, cfg);
        let reply = frames.last().unwrap();
        assert_eq!(
            reply.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded"),
            "invoke failed: {:?}",
            reply.outcome
        );
        llm_srv.join().unwrap();

        let (construction, devices, snap, components) = seen_load
            .lock()
            .unwrap()
            .clone()
            .expect("cozy-llama must receive Command::Load");
        assert!(
            construction.starts_with("llm-") && construction.ends_with("-text_encoder"),
            "got {construction}"
        );
        assert_eq!(devices, "cuda:0");
        assert_eq!(snap, h3_path.to_string_lossy());
        assert_eq!(components, vec!["text_encoder".to_owned()]);
    }

    #[test]
    fn on_load_falls_back_to_server_config_root_when_text_encoder_binding_store_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        let store_root = dir.path().join("executor-root");
        fs::create_dir_all(&store_root).unwrap();
        let h3_path = dir.path().join("minimax-h3-unified.cozytensors");
        fs::write(&h3_path, build_synthetic_minimax_h3_with_text_encoder_header_cbor()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
            default_vram_bytes: 24 * 1024 * 1024 * 1024,
            root: Some(store_root.clone()),
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(session.handle_command(Command::Hello).unwrap().ok);
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "cuda:0".into(),
                    application: "minimax-h3".into(),
                    package_interface: Default::default(),
                    import_only: false,
                    call_interfaces: vec![],
                    constructions: vec![],
                    memo: None,
                    gpu_memory_limit: Some(24 * 1024 * 1024 * 1024),
                    shared: false,
                    display_limit: vec![],
                    display_pace: None,
                    dev: false,
                wasm_module: None,
                wasm_sha256: None,
                }))
                .unwrap()
                .ok
        );

        let load_reply = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "h3-root-fallback".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    model_class: "MiniMaxH3Transformer3DModel".into(),
                    snapshot: h3_path.to_string_lossy().into_owned(),
                    store: String::new(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
            })))
            .unwrap();
        assert!(load_reply.ok, "Load failed: {:?}", load_reply.detail);

        let loaded = session.constructions.get("h3-root-fallback").unwrap();
        assert_eq!(
            loaded.text_encoder_binding,
            Some((h3_path.clone(), Some(store_root.clone()), "text_encoder".into()))
        );
        let resolved = resolve_llm_client_config(
            &LlmClientConfig::default(),
            "cuda:0",
            ModelFamily::MinimaxH3,
            loaded.text_encoder_binding.as_ref(),
            loaded.text_encoder_weights_fingerprint.as_deref(),
        );
        assert_eq!(resolved.model_store.as_deref(), Some(store_root.as_path()));
        assert_eq!(resolved.model_component.as_deref(), Some("text_encoder"));
    }

    fn build_header_cbor_for_dit(arch: &dyn strassen::internal::models::DitArchitecture) -> Vec<u8> {
        let mut cursor = 0u64;
        let align = tensorfs::format::layout::ALIGN;
        let mut tensors = Vec::new();
        for exp in arch.expected_tensors() {
            cursor = (cursor + align - 1) & !(align - 1);
            let len = tensorfs::format::Dtype::BF16.byte_len(&exp.shape).unwrap();
            tensors.push(tensorfs::format::Tensor {
                key: exp.key,
                dtype: tensorfs::format::Dtype::BF16,
                shape: exp.shape,
                body: tensorfs::format::Body::Data(tensorfs::format::Location {
                    chunk: 0,
                    offset: cursor,
                    length: len,
                }),
            });
            cursor += len;
        }
        cursor = (cursor + align - 1) & !(align - 1);
        let chunk = ObjectRef {
            sha256: "d".repeat(64),
            length: cursor,
        };
        let comp = tensorfs::format::Component {
            name: arch.component_name().into(),
            class: tensorfs::format::ClassRef::new("diffusers", "0.36.0", arch.class_names()[0]),
            config: tensorfs::format::Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header =
            tensorfs::format::Header::new(vec![chunk], None, vec![comp], tensorfs::format::Metadata::new())
                .unwrap();
        header.to_cbor().unwrap()
    }

    fn build_header_cbor_for_manifest(
        comp_name: &str,
        class_name: &str,
        manifest: &strassen::weights::WeightManifest,
    ) -> Vec<u8> {
        let mut cursor = 0u64;
        let align = tensorfs::format::layout::ALIGN;
        let mut tensors = Vec::new();
        for w in &manifest.weights {
            cursor = (cursor + align - 1) & !(align - 1);
            let shape: Vec<u64> = w.shape.as_slice().iter().map(|&d| d as u64).collect();
            let len = tensorfs::format::Dtype::F32.byte_len(&shape).unwrap();
            tensors.push(tensorfs::format::Tensor {
                key: w.key.clone(),
                dtype: tensorfs::format::Dtype::F32,
                shape,
                body: tensorfs::format::Body::Data(tensorfs::format::Location {
                    chunk: 0,
                    offset: cursor,
                    length: len,
                }),
            });
            cursor += len;
        }
        cursor = (cursor + align - 1) & !(align - 1);
        let chunk = ObjectRef {
            sha256: "e".repeat(64),
            length: cursor,
        };
        let comp = tensorfs::format::Component {
            name: comp_name.into(),
            class: tensorfs::format::ClassRef::new("cozy", "0.29.0", class_name),
            config: tensorfs::format::Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header =
            tensorfs::format::Header::new(vec![chunk], None, vec![comp], tensorfs::format::Metadata::new())
                .unwrap();
        header.to_cbor().unwrap()
    }

    fn make_test_prepare(
        request_id: &str,
        construction: &str,
        entrypoint: &str,
        payload: Value,
    ) -> Command {
        Command::PrepareRequest(PrepareRequest {
            request_id: request_id.into(),
            construction: construction.into(),
            entrypoint: entrypoint.into(),
            payload: Json(payload),
            attention_kernel: String::new(),
            bits: 8,
            input_metadata: BTreeMap::new(),
        })
    }

    fn make_test_invoke(
        request_id: &str,
        construction: &str,
        entrypoint: &str,
        spool: PathBuf,
    ) -> Command {
        Command::Invoke(Box::new(Invoke {
            tensorfs: None,
            max_output_bytes: 16 << 20,
            request_id: request_id.into(),
            construction: construction.into(),
            entrypoint: entrypoint.into(),
            spool,
            deadline_s: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            bits: 8,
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
        }))
    }

    #[test]
    fn executor_session_dispatches_all_six_newly_wired_tier1_models_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = ExecutorSession::new(ServerConfig {
            default_vram_bytes: 24 * 1024 * 1024 * 1024,
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(session.handle_command(Command::Hello).unwrap().ok);
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "cuda:0".into(),
                    application: "cozy-tier1".into(),
                    package_interface: Default::default(),
                    import_only: false,
                    call_interfaces: vec![],
                    constructions: vec![],
                    memo: None,
                    gpu_memory_limit: Some(24 * 1024 * 1024 * 1024),
                    shared: false,
                    display_limit: vec![],
                    display_pace: None,
                    dev: false,
                wasm_module: None,
                wasm_sha256: None,
                }))
                .unwrap()
                .ok
        );

        let load_and_assert = |session: &mut ExecutorSession,
                               construction: &str,
                               path: &Path,
                               expected_family: &str| {
            let reply = session
                .handle_command(Command::Load(Box::new(Load {
                    construction: construction.into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: "cuda:0".into(),
                    models: vec![Binding {
                        model_class: String::new(),
                        snapshot: path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    }],
                    attention_pin: String::new(),
                })))
                .unwrap();
            assert!(reply.ok, "Load {construction} failed: {:?}", reply.detail);
            assert_eq!(
                reply.fields.get("family").and_then(Value::as_str),
                Some(expected_family),
                "unexpected family for {construction}: {:?}",
                reply.fields
            );
        };

        // 1. Qwen-Image 2.1
        let qwen_path = dir.path().join("qwen-image-2.cozytensors");
        fs::write(
            &qwen_path,
            build_header_cbor_for_dit(&qwen_image_2::QwenImage2Model::base_21()),
        )
        .unwrap();
        load_and_assert(&mut session, "c-qwen2", &qwen_path, "qwen-image-2");
        let q_prep = session
            .handle_command(make_test_prepare(
                "req-qwen2",
                "c-qwen2",
                "generate",
                json!({
                    "prompt": "paper crane",
                    "width": 64,
                    "height": 64,
                    "steps": 2,
                    "seed": 7
                }),
            ))
            .unwrap();
        assert!(q_prep.ok, "qwen2 prepare failed: {:?}", q_prep.detail);
        let q_spool = dir.path().join("spool-qwen2");
        let q_inv = session
            .handle_command(make_test_invoke(
                "req-qwen2",
                "c-qwen2",
                "generate",
                q_spool.clone(),
            ))
            .unwrap();
        assert_eq!(
            q_inv.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded"),
            "qwen2 invoke failed: {:?}",
            q_inv.outcome
        );
        assert!(q_spool.join("image-0").is_file());

        // 2. MiniMax-H3-Image
        let h3i_path = dir.path().join("minimax-h3-image.cozytensors");
        fs::write(
            &h3i_path,
            build_header_cbor_for_dit(&minimax_h3::MinimaxH3ImageModel::canonical()),
        )
        .unwrap();
        load_and_assert(&mut session, "c-h3i", &h3i_path, "minimax-h3-image");
        let h3i_prep = session
            .handle_command(make_test_prepare(
                "req-h3i",
                "c-h3i",
                "generate",
                json!({
                    "prompt": "crystal lighthouse",
                    "width": 512,
                    "height": 512,
                    "seed": 9
                }),
            ))
            .unwrap();
        assert!(h3i_prep.ok, "h3i prepare failed: {:?}", h3i_prep.detail);
        let h3i_spool = dir.path().join("spool-h3i");
        let h3i_inv = session
            .handle_command(make_test_invoke(
                "req-h3i",
                "c-h3i",
                "generate",
                h3i_spool.clone(),
            ))
            .unwrap();
        assert_eq!(
            h3i_inv.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded"),
            "h3i invoke failed: {:?}",
            h3i_inv.outcome
        );
        assert!(h3i_spool.join("image-0").is_file());

        // 3. Upscale-DAT2 (non-DiT)
        let dat2_wl = strassen::weights::WeightLoader::manifest();
        let _ = upscale_dat2::Dat2Model::from_loader(&dat2_wl, upscale_dat2::Dat2Config::tiny_test())
            .unwrap();
        let dat2_path = dir.path().join("upscale-dat2.cozytensors");
        fs::write(
            &dat2_path,
            build_header_cbor_for_manifest("model", "DAT", &dat2_wl.finish_manifest()),
        )
        .unwrap();
        load_and_assert(&mut session, "c-dat2", &dat2_path, "upscale-dat2");
        let tiny_rgba = [90u8, 140, 200, 180].repeat(4 * 4);
        let dat2_prep = session
            .handle_command(make_test_prepare(
                "req-dat2",
                "c-dat2",
                "upscale",
                json!({
                    "image": {
                        "width": 4,
                        "height": 4,
                        "rgba_base64": crate::llm_client::encode_base64(&tiny_rgba)
                    },
                    "resolution": "1080p"
                }),
            ))
            .unwrap();
        assert!(dat2_prep.ok, "dat2 prepare failed: {:?}", dat2_prep.detail);
        let dat2_spool = dir.path().join("spool-dat2");
        let dat2_inv = session
            .handle_command(make_test_invoke(
                "req-dat2",
                "c-dat2",
                "upscale",
                dat2_spool.clone(),
            ))
            .unwrap();
        assert_eq!(
            dat2_inv.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded"),
            "dat2 invoke failed: {:?}",
            dat2_inv.outcome
        );
        assert!(dat2_spool.join("image-0").is_file());

        // 4. BiRefNet (non-DiT)
        let biref_manifest = birefnet::BiRefNetConfig::tiny_test()
            .canonical_manifest()
            .unwrap();
        let biref_path = dir.path().join("birefnet.cozytensors");
        fs::write(
            &biref_path,
            build_header_cbor_for_manifest("model", "BiRefNet", &biref_manifest),
        )
        .unwrap();
        load_and_assert(&mut session, "c-biref", &biref_path, "bi-ref-net");
        let tiny_rgb = [100u8, 150, 200].repeat(8 * 8);
        let biref_prep = session
            .handle_command(make_test_prepare(
                "req-biref",
                "c-biref",
                "remove_background",
                json!({
                    "image": {
                        "width": 8,
                        "height": 8,
                        "rgb_base64": crate::llm_client::encode_base64(&tiny_rgb)
                    },
                    "output_mode": "rgba"
                }),
            ))
            .unwrap();
        assert!(biref_prep.ok, "biref prepare failed: {:?}", biref_prep.detail);
        let biref_spool = dir.path().join("spool-biref");
        let biref_inv = session
            .handle_command(make_test_invoke(
                "req-biref",
                "c-biref",
                "remove_background",
                biref_spool.clone(),
            ))
            .unwrap();
        assert_eq!(
            biref_inv.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded"),
            "biref invoke failed: {:?}",
            biref_inv.outcome
        );
        assert!(biref_spool.join("image-0").is_file());

        // 5. LTX-2.5 & 6. Orbit (MP4 muxing runs when ffmpeg is present)
        let ltx_path = dir.path().join("ltx-2-5.cozytensors");
        fs::write(
            &ltx_path,
            build_header_cbor_for_dit(&ltx_2_5::Ltx25Model::ltx25_22b()),
        )
        .unwrap();
        load_and_assert(&mut session, "c-ltx25", &ltx_path, "ltx25");
        let ltx_prep = session
            .handle_command(make_test_prepare(
                "req-ltx25",
                "c-ltx25",
                "generate",
                json!({
                    "prompt": "train passing snowy pines",
                    "width": 128,
                    "height": 64,
                    "num_frames": 9
                }),
            ))
            .unwrap();
        assert!(ltx_prep.ok, "ltx25 prepare failed: {:?}", ltx_prep.detail);

        let k6_path = dir.path().join("kandinsky-6.cozytensors");
        fs::write(
            &k6_path,
            build_header_cbor_for_dit(
                &kandinsky_6::Kandinsky6Model::new(kandinsky_6::Kandinsky6Config::lite_distill())
                    .unwrap(),
            ),
        )
        .unwrap();
        load_and_assert(&mut session, "c-k6", &k6_path, "kandinsky-6");
        let k6_prep = session
            .handle_command(make_test_prepare(
                "req-k6",
                "c-k6",
                "generate",
                json!({
                    "prompt": "ocean waves crashing on rocky shore with seagulls",
                    "width": 128,
                    "height": 64,
                    "num_frames": 9,
                    "steps": 4
                }),
            ))
            .unwrap();
        assert!(k6_prep.ok, "kandinsky-6 prepare failed: {:?}", k6_prep.detail);

        let h3_path = dir.path().join("minimax-h3.cozytensors");
        fs::write(
            &h3_path,
            build_header_cbor_for_dit(&minimax_h3::MinimaxH3Model::fl2va()),
        )
        .unwrap();
        load_and_assert(&mut session, "c-orbit", &h3_path, "minimax-h3");
        let white_subject = vec![248u8; 32 * 32 * 3];
        let orbit_prep = session
            .handle_command(make_test_prepare(
                "req-orbit",
                "c-orbit",
                "orbit",
                json!({
                    "subject": {
                        "width": 32,
                        "height": 32,
                        "rgb_base64": crate::llm_client::encode_base64(&white_subject)
                    },
                    "subject_mention": "vase",
                    "width": 64,
                    "height": 64,
                    "loop_mode": "pinned"
                }),
            ))
            .unwrap();
        assert!(orbit_prep.ok, "orbit prepare failed: {:?}", orbit_prep.detail);
        assert_eq!(
            orbit_prep.features.get("mode").and_then(Value::as_str),
            Some("orbit")
        );

        if ltx_2_5::ffmpeg_available() {
            let ltx_spool = dir.path().join("spool-ltx25");
            let ltx_inv = session
                .handle_command(make_test_invoke(
                    "req-ltx25",
                    "c-ltx25",
                    "generate",
                    ltx_spool.clone(),
                ))
                .unwrap();
            assert_eq!(
                ltx_inv.outcome.as_ref().map(|o| o.terminal.as_str()),
                Some("succeeded"),
                "ltx25 invoke failed: {:?}",
                ltx_inv.outcome
            );
            assert!(ltx_spool.join("video-0").is_file());

            let k6_spool = dir.path().join("spool-k6");
            let k6_inv = session
                .handle_command(make_test_invoke(
                    "req-k6",
                    "c-k6",
                    "generate",
                    k6_spool.clone(),
                ))
                .unwrap();
            assert_eq!(
                k6_inv.outcome.as_ref().map(|o| o.terminal.as_str()),
                Some("succeeded"),
                "kandinsky-6 invoke failed: {:?}",
                k6_inv.outcome
            );
            assert!(k6_spool.join("video-0").is_file());

            let orbit_spool = dir.path().join("spool-orbit");
            let orbit_inv = session
                .handle_command(make_test_invoke(
                    "req-orbit",
                    "c-orbit",
                    "orbit",
                    orbit_spool.clone(),
                ))
                .unwrap();
            assert_eq!(
                orbit_inv.outcome.as_ref().map(|o| o.terminal.as_str()),
                Some("succeeded"),
                "orbit invoke failed: {:?}",
                orbit_inv.outcome
            );
            assert!(orbit_spool.join("video-0").is_file());
            let doc: Value =
                serde_json::from_slice(&fs::read(orbit_spool.join(RESULT_DOCUMENT)).unwrap())
                    .unwrap();
            assert_eq!(
                doc.get("orbit"),
                Some(&json!({"degrees": 360, "direction": "cw", "loops": true}))
            );
        }
    }

    #[test]
    fn resolve_live_sm_arch_auto_detects_all_supported_gpus_and_honors_explicit_override() {
        // When `--arch` is NOT explicitly passed (`arch_explicit == false`), live GPU SM ALWAYS
        // overrides the offline `Sm120` default across every supported NVIDIA GPU generation.
        for (sm_code, expected) in [
            (80, SmArch::Sm80),
            (86, SmArch::Sm86),
            (89, SmArch::Sm89),
            (90, SmArch::Sm90),
            (100, SmArch::Sm100),
            (103, SmArch::Sm103),
            (120, SmArch::Sm120),
            (121, SmArch::Sm121),
        ] {
            assert_eq!(
                resolve_live_sm_arch(sm_code, SmArch::Sm120, false).unwrap(),
                expected,
                "expected auto-detected {expected:?} for sm_{sm_code}"
            );
        }

        // Unsupported live SM fails clearly when `--arch` wasn't explicitly specified.
        let err = resolve_live_sm_arch(75, SmArch::Sm120, false).unwrap_err();
        assert!(err.contains("sm_75"), "err={err}");

        // Explicit `--arch` is honored even when live SM differs (logs warning).
        assert_eq!(
            resolve_live_sm_arch(90, SmArch::Sm89, true).unwrap(),
            SmArch::Sm89
        );
        assert_eq!(
            resolve_live_sm_arch(75, SmArch::Sm80, true).unwrap(),
            SmArch::Sm80
        );
    }

    #[test]
    fn discover_sidecar_path_honors_strassen_sidecar_path_dir_and_file_and_precedence() {
        let dir = tempfile::tempdir().unwrap();
        let strassen_dir = dir.path().join("lib").join("cozy").join("strassen");
        fs::create_dir_all(&strassen_dir).unwrap();

        // Populate per-SM sidecars in STRASSEN_SIDECAR_PATH directory (like `/usr/local/lib/cozy/strassen`).
        for arch in [
            SmArch::Sm80,
            SmArch::Sm86,
            SmArch::Sm89,
            SmArch::Sm90,
            SmArch::Sm100,
            SmArch::Sm120,
        ] {
            let so_path = strassen_dir.join(arch.sidecar_filename());
            fs::write(&so_path, b"fake-sidecar").unwrap();
            let found = discover_sidecar_path_with(
                None,
                None,
                Some(&strassen_dir),
                None,
                None,
                None,
                None,
                arch,
            );
            assert_eq!(found, Some(so_path), "STRASSEN_SIDECAR_PATH dir lookup for {arch:?}");
        }

        // STRASSEN_SIDECAR_PATH pointing directly to a file is also honored.
        let direct_file = dir.path().join("custom_sm90.so");
        fs::write(&direct_file, b"direct-file").unwrap();
        assert_eq!(
            discover_sidecar_path_with(
                None,
                None,
                Some(&direct_file),
                None,
                None,
                None,
                None,
                SmArch::Sm90,
            ),
            Some(direct_file.clone())
        );

        // Precedence: explicit `--sidecar` > `COZY_STRASSEN_SIDECAR` > `STRASSEN_SIDECAR_PATH` >
        // `<exe_dir>` > `<exe_dir>/../lib/cozy/strassen` > `COZY_KERNEL_CACHE`.
        let cozy_env_file = dir.path().join("cozy_env_sm89.so");
        fs::write(&cozy_env_file, b"cozy-env").unwrap();
        assert_eq!(
            discover_sidecar_path_with(
                None,
                Some(&cozy_env_file),
                Some(&strassen_dir),
                None,
                None,
                None,
                None,
                SmArch::Sm89,
            ),
            Some(cozy_env_file.clone())
        );

        let cli_override = dir.path().join("cli_override_sm89.so");
        fs::write(&cli_override, b"cli-override").unwrap();
        assert_eq!(
            discover_sidecar_path_with(
                Some(&cli_override),
                Some(&cozy_env_file),
                Some(&strassen_dir),
                None,
                None,
                None,
                None,
                SmArch::Sm89,
            ),
            Some(cli_override)
        );

        // Adjacent `<exe_dir>/../lib/cozy/strassen/` works even when all env vars are unset.
        let exe_dir = dir.path().join("bin");
        fs::create_dir_all(&exe_dir).unwrap();
        assert_eq!(
            discover_sidecar_path_with(
                None,
                None,
                None,
                Some(&exe_dir),
                None,
                None,
                None,
                SmArch::Sm90,
            ),
            Some(strassen_dir.join(SmArch::Sm90.sidecar_filename()))
        );

        // `COZY_KERNEL_CACHE` fallback works when no higher-priority sidecar exists on host.
        let cache_dir = dir.path().join("kernel-cache");
        fs::create_dir_all(&cache_dir).unwrap();
        let sm103_cache = cache_dir.join(SmArch::Sm103.sidecar_filename());
        fs::write(&sm103_cache, b"cache-sm103").unwrap();
        let sys_sm103 = PathBuf::from("/usr/local/lib/cozy/strassen")
            .join(SmArch::Sm103.sidecar_filename());
        if !sys_sm103.is_file() {
            assert_eq!(
                discover_sidecar_path_with(
                    None,
                    None,
                    None,
                    Some(&exe_dir),
                    Some(dir.path()),
                    Some(&cache_dir),
                    None,
                    SmArch::Sm103,
                ),
                Some(sm103_cache)
            );
        }
    }

    #[test]
    fn server_config_default_enables_live_sm_auto_detect_and_lazy_llama_spawn() {
        let cfg = ServerConfig::default();
        assert!(!cfg.target_arch_explicit);
        assert!(cfg.llm_client.auto_spawn);
        assert!(!cfg.llm_client.allow_synthetic_fallback);
    }

    fn build_synthetic_dit_header_cbor(arch: &dyn DitArchitecture) -> Vec<u8> {
        let mut cursor = 0u64;
        let mut tensors = Vec::new();
        for exp in arch.expected_tensors() {
            cursor = align_chunk(cursor);
            let dtype = Dtype::BF16;
            let len = dtype.byte_len(&exp.shape).unwrap();
            tensors.push(Tensor {
                key: exp.key,
                dtype,
                shape: exp.shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: cursor,
                    length: len,
                }),
            });
            cursor += len;
        }
        cursor = align_chunk(cursor);
        let chunk = ObjectRef {
            sha256: "d".repeat(64),
            length: cursor,
        };
        let comp = Component {
            name: arch.component_name().into(),
            class: ClassRef::new("diffusers", "0.36.0", arch.class_names()[0]),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap();
        header.to_cbor().unwrap()
    }

    fn build_synthetic_ph3_text_connector_cbor() -> Vec<u8> {
        let manifest =
            minimax_h3::TextConnector::manifest(&minimax_h3::TextConnectorConfig::canonical())
                .unwrap();
        let mut cursor = 0u64;
        let mut tensors = Vec::new();
        for w in &manifest.weights {
            cursor = align_chunk(cursor);
            let shape: Vec<u64> = w.shape.as_slice().iter().map(|&d| d as u64).collect();
            let len = Dtype::F32.byte_len(&shape).unwrap();
            tensors.push(Tensor {
                key: w.key.clone(),
                dtype: Dtype::F32,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: cursor,
                    length: len,
                }),
            });
            cursor += len;
        }
        cursor = align_chunk(cursor);
        let chunk = ObjectRef {
            sha256: "e".repeat(64),
            length: cursor,
        };
        let comp = Component {
            name: "text_connector".into(),
            class: ClassRef::new("cozy", "0.29.0", "PH3ImageTextConnector"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap();
        header.to_cbor().unwrap()
    }

    #[test]
    fn tier2_llm_client_config_and_separate_ph3_text_connector_upgrade_and_lifecycle() {
        // 1. Verify `llm_construction_name` & `resolve_llm_client_config` for all 4 LLM-backed
        //    Tier-2 families and confirm `RelayVsr` does NOT bind `cozy-llama`.
        // Owner decision (2026-12-10): all LLM-backed families sharing the same
        // `(snapshot_sha, component)` text encoder MUST resolve to the exact same
        // DiT-family-agnostic construction key (`llm-<sha12>-<component>`) so they reuse one
        // resident model in the shared per-GPU `cozy-llama` daemon.
        let snap = PathBuf::from("sha256:abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789");
        let binding = (snap.clone(), Some(PathBuf::from("/store")), "text_encoder".to_owned());
        for fam in [
            ModelFamily::PH3Image,
            ModelFamily::Flux3Klein,
            ModelFamily::Krea2,
            ModelFamily::MossImage,
            ModelFamily::Fibo2,
            ModelFamily::Ideogram46,
            ModelFamily::HyNomas,
            ModelFamily::Anima,
        ] {
            let cfg = resolve_llm_client_config(
                &LlmClientConfig::default(),
                "cuda:0",
                fam,
                Some(&binding),
                None,
            );
            assert_eq!(cfg.model_snapshot.as_ref(), Some(&snap));
            assert_eq!(cfg.construction, "llm-abcdef012345-text_encoder");
            assert_eq!(cfg.devices, "cuda:0");
            // With an explicit weights fingerprint, every family resolves to the same `llm-w-` key!
            let fp = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
            let cfg_w = resolve_llm_client_config(
                &LlmClientConfig::default(),
                "cuda:0",
                fam,
                Some(&binding),
                Some(fp),
            );
            assert_eq!(cfg_w.construction, "llm-w-0123456789abcdef-text_encoder");
            assert_eq!(cfg_w.weights_fingerprint.as_deref(), Some(fp));

            // If base overrides `model_component` to a DIFFERENT component, MUST NOT attach
            // `text_encoder_weights_fingerprint`!
            let mut override_base = LlmClientConfig::default();
            override_base.model_component = Some("upsampler".into());
            let cfg_diff_comp = resolve_llm_client_config(
                &override_base,
                "cuda:0",
                fam,
                Some(&binding),
                Some(fp),
            );
            assert!(cfg_diff_comp.weights_fingerprint.is_none());
            assert_eq!(cfg_diff_comp.construction, "llm-abcdef012345-upsampler");
        }
        let rvsr_cfg = resolve_llm_client_config(
            &LlmClientConfig::default(),
            "cuda:0",
            ModelFamily::RelayVsr,
            Some(&binding),
            None,
        );
        assert!(rvsr_cfg.model_snapshot.is_none());

        // 2. Separate `Load.models` binding carrying `text_connector` alongside H3 transformer
        //    upgrades `MinimaxH3` -> `PH3Image` and runs PrepareRequest + Invoke (`cpu_smoke_mode`).
        let dir = tempfile::tempdir().unwrap();
        let dit_dir = dir.path().join("h3_dit");
        let conn_dir = dir.path().join("ph3_conn");
        fs::create_dir_all(&dit_dir).unwrap();
        fs::create_dir_all(&conn_dir).unwrap();
        fs::write(
            dit_dir.join("model.cozytensors"),
            build_synthetic_dit_header_cbor(&minimax_h3::MinimaxH3Model::fl2va()),
        )
        .unwrap();
        fs::write(
            conn_dir.join("model.cozytensors"),
            build_synthetic_ph3_text_connector_cbor(),
        )
        .unwrap();

        let ph3_spool = dir.path().join("ph3_spool");
        fs::create_dir_all(&ph3_spool).unwrap();
        let load_ph3 = Command::Load(Box::new(Load {
            construction: "ph3".into(),
            tensorfs: None,
            actor: String::new(),
            devices: "cuda:0".into(),
            models: vec![
                Binding {
                    snapshot: dit_dir.display().to_string(),
                    ..Default::default()
                },
                Binding {
                    snapshot: conn_dir.display().to_string(),
                    ..Default::default()
                },
            ],
            attention_pin: String::new(),
        }));
        let ph3_invoke = match sample_invoke_command("req-ph3-smoke", &ph3_spool) {
            Command::Invoke(mut inv) => {
                inv.construction = "ph3".into();
                inv.entrypoint = "generate".into();
                Command::Invoke(inv)
            }
            _ => unreachable!(),
        };
        let frames = round_trip_commands(
            vec![
                Command::Hello,
                sample_start_command(),
                load_ph3,
                Command::PrepareRequest(PrepareRequest {
                    request_id: "req-ph3-smoke".into(),
                    construction: "ph3".into(),
                    entrypoint: "generate".into(),
                    payload: Json(json!({
                        "prompt": "cobalt glass teapot",
                        "width": 256,
                        "height": 256
                    })),
                    attention_kernel: String::new(),
                    bits: 8,
                    input_metadata: BTreeMap::new(),
                }),
                ph3_invoke,
            ],
            ServerConfig {
                cpu_smoke_mode: true,
                default_vram_bytes: 64 * 1024 * 1024 * 1024,
                ..ServerConfig::default()
            },
        );
        let load_frame = frames.iter().find(|f| f.reply == "load").unwrap();
        assert!(load_frame.ok, "load_frame={load_frame:?}");
        assert_eq!(load_frame.fields["family"], json!("p-h3-image"));
        let inv_frame = frames.iter().find(|f| f.reply == "invoke").unwrap();
        assert!(inv_frame.ok, "inv_frame={inv_frame:?}");
        assert!(ph3_spool.join("image-0").is_file());

        // 3. Tier-2 image families (`flux-3-klein`, `krea-2`, `moss-image`) Load -> Prepare -> Invoke.
        let tier2_models: Vec<(&str, Box<dyn DitArchitecture>, &str)> = vec![
            (
                "flux3",
                Box::new(flux_3_klein::Flux3KleinModel::distilled()),
                "flux3-klein",
            ),
            ("krea2", Box::new(krea_2::Krea2Model::turbo()), "krea2"),
            (
                "moss",
                Box::new(moss_image::MossImageModel::production()),
                "moss-image",
            ),
            (
                "fibo2",
                Box::new(fibo_2::Fibo2Model::dev()),
                "fibo-2",
            ),
            (
                "ideogram46",
                Box::new(ideogram_4_6::Ideogram46Model::dev()),
                "ideogram-4-6",
            ),
        ];
        for (name, arch, expected_family_json) in tier2_models {
            let ck_dir = dir.path().join(format!("ck_{name}"));
            let spool = dir.path().join(format!("spool_{name}"));
            fs::create_dir_all(&ck_dir).unwrap();
            fs::create_dir_all(&spool).unwrap();
            fs::write(
                ck_dir.join("model.cozytensors"),
                build_synthetic_dit_header_cbor(arch.as_ref()),
            )
            .unwrap();
            let req_id = format!("req-{name}");
            let inv_cmd = match sample_invoke_command(&req_id, &spool) {
                Command::Invoke(mut inv) => {
                    inv.construction = name.into();
                    inv.entrypoint = "generate".into();
                    Command::Invoke(inv)
                }
                _ => unreachable!(),
            };
            let frames = round_trip_commands(
                vec![
                    Command::Hello,
                    sample_start_command(),
                    Command::Load(Box::new(Load {
                        construction: name.into(),
                        tensorfs: None,
                        actor: String::new(),
                        devices: "cuda:0".into(),
                        models: vec![Binding {
                            snapshot: ck_dir.display().to_string(),
                            ..Default::default()
                        }],
                        attention_pin: String::new(),
                    })),
                    Command::PrepareRequest(PrepareRequest {
                        request_id: req_id,
                        construction: name.into(),
                        entrypoint: "generate".into(),
                        payload: Json(json!({
                            "prompt": "ceramic lantern",
                            "width": 64,
                            "height": 64,
                            "steps": 2
                        })),
                        attention_kernel: String::new(),
                        bits: 8,
                        input_metadata: BTreeMap::new(),
                    }),
                    inv_cmd,
                ],
                ServerConfig {
                    cpu_smoke_mode: true,
                    default_vram_bytes: 64 * 1024 * 1024 * 1024,
                    ..ServerConfig::default()
                },
            );
            let load_f = frames.iter().find(|f| f.reply == "load").unwrap();
            assert!(load_f.ok, "{name} load failed: {load_f:?}");
            assert_eq!(load_f.fields["family"], json!(expected_family_json));
            let inv_f = frames.iter().find(|f| f.reply == "invoke").unwrap();
            assert!(inv_f.ok, "{name} invoke failed: {inv_f:?}");
            assert!(spool.join("image-0").is_file());
        }

        // 4. `relayvsr` Load -> PrepareRequest (and Invoke -> video-0 if ffmpeg available).
        let rvsr_dir = dir.path().join("ck_relayvsr");
        let rvsr_spool = dir.path().join("spool_relayvsr");
        fs::create_dir_all(&rvsr_dir).unwrap();
        fs::create_dir_all(&rvsr_spool).unwrap();
        let rvsr_arch = relayvsr::RelayVsrModel::canonical();
        fs::write(
            rvsr_dir.join("model.cozytensors"),
            build_synthetic_dit_header_cbor(&rvsr_arch),
        )
        .unwrap();
        let frame_rgb = vec![100u8; 8 * 8 * 3];
        let mut rvsr_cmds = vec![
            Command::Hello,
            sample_start_command(),
            Command::Load(Box::new(Load {
                construction: "rvsr".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    snapshot: rvsr_dir.display().to_string(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
            })),
            Command::PrepareRequest(PrepareRequest {
                request_id: "req-rvsr-smoke".into(),
                construction: "rvsr".into(),
                entrypoint: "upscale".into(),
                payload: Json(json!({
                    "video": {
                        "width": 8,
                        "height": 8,
                        "fps": 24.0,
                        "frames_rgb_base64": [
                            crate::llm_client::encode_base64(&frame_rgb),
                            crate::llm_client::encode_base64(&frame_rgb),
                        ]
                    },
                    "resolution": "1080p",
                    "window_size": 4
                })),
                attention_kernel: String::new(),
                bits: 8,
                input_metadata: BTreeMap::new(),
            }),
        ];
        let run_rvsr_invoke = strassen_media::mux::ffmpeg_available();
        if run_rvsr_invoke {
            let rvsr_inv = match sample_invoke_command("req-rvsr-smoke", &rvsr_spool) {
                Command::Invoke(mut inv) => {
                    inv.construction = "rvsr".into();
                    inv.entrypoint = "upscale".into();
                    Command::Invoke(inv)
                }
                _ => unreachable!(),
            };
            rvsr_cmds.push(rvsr_inv);
        }
        let rvsr_frames = round_trip_commands(
            rvsr_cmds,
            ServerConfig {
                cpu_smoke_mode: true,
                default_vram_bytes: 64 * 1024 * 1024 * 1024,
                ..ServerConfig::default()
            },
        );
        let rvsr_load = rvsr_frames.iter().find(|f| f.reply == "load").unwrap();
        assert!(rvsr_load.ok, "relayvsr load failed: {rvsr_load:?}");
        assert_eq!(rvsr_load.fields["family"], json!("relay-vsr"));
        let rvsr_prep = rvsr_frames
            .iter()
            .find(|f| f.reply == "prepare_request")
            .unwrap();
        assert!(rvsr_prep.ok, "relayvsr prepare failed: {rvsr_prep:?}");
        if run_rvsr_invoke {
            let rvsr_inv = rvsr_frames.iter().find(|f| f.reply == "invoke").unwrap();
            assert!(rvsr_inv.ok, "relayvsr invoke failed: {rvsr_inv:?}");
            assert!(rvsr_spool.join("video-0").is_file());
        }
    }

    #[test]
    fn flux2_dev_turbo_guidance_defaults_to_2_5_and_honors_explicit_override() {
        // Turbo via payload flag -> guidance defaults to 2.5.
        let p_turbo = parse_generation_params(
            &json!({ "prompt": "a greenhouse", "turbo": true }),
            "generate",
            ModelFamily::Flux2,
            "flux-2-dev",
        )
        .unwrap();
        assert!(p_turbo.turbo);
        assert_eq!(p_turbo.steps, 8);
        assert!((p_turbo.guidance_scale - 2.5).abs() < 1e-6);

        // Turbo via entrypoint name -> guidance defaults to 2.5.
        let p_ep = parse_generation_params(
            &json!({ "prompt": "a greenhouse" }),
            "generate_turbo",
            ModelFamily::Flux2,
            "flux-2-dev",
        )
        .unwrap();
        assert!(p_ep.turbo);
        assert!((p_ep.guidance_scale - 2.5).abs() < 1e-6);

        // Explicit `guidance_scale` overrides Turbo default.
        let p_override = parse_generation_params(
            &json!({ "prompt": "a greenhouse", "turbo": true, "guidance_scale": 3.75 }),
            "generate_turbo",
            ModelFamily::Flux2,
            "flux-2-dev",
        )
        .unwrap();
        assert!((p_override.guidance_scale - 3.75).abs() < 1e-6);

        // Non-turbo FLUX.2 [dev] keeps default 4.0.
        let p_base = parse_generation_params(
            &json!({ "prompt": "a greenhouse" }),
            "generate",
            ModelFamily::Flux2,
            "flux-2-dev",
        )
        .unwrap();
        assert!(!p_base.turbo);
        assert!((p_base.guidance_scale - 4.0).abs() < 1e-6);

        // `flux-2/image` schema defaults `turbo=true` -> Klein gets 4 steps, Dev gets 8 steps.
        let p_klein_img = parse_generation_params(
            &json!({ "instructions": { "text": "a cabin", "references": [] } }),
            "image",
            ModelFamily::Flux2,
            "flux-2-klein-9b",
        )
        .unwrap();
        assert!(p_klein_img.turbo);
        assert_eq!(p_klein_img.steps, 4);
        assert!((p_klein_img.guidance_scale - 1.0).abs() < 1e-6);

        let p_klein_img_off = parse_generation_params(
            &json!({ "instructions": { "text": "a cabin", "references": [] }, "turbo": false }),
            "image",
            ModelFamily::Flux2,
            "flux-2-klein-9b",
        )
        .unwrap();
        assert!(!p_klein_img_off.turbo);
        // Owner decision (2026-12-13): FLUX.2 non-turbo full/base schedule defaults to 50 steps
        // (matching `packages/flux-2/flux_2/__init__.py:68`).
        assert_eq!(p_klein_img_off.steps, 50);
    }

    #[test]
    fn legacy_python_packages_parity_steps_turbo_and_megapixels_across_apps() {
        // 1. FLUX.2: dev full=50, dev turbo=8, klein distilled=4, klein base=50, default 4 MP (owner decision 2026-12-13), megapixels 1|2|4.
        let f2_dev = parse_generation_params(&json!({}), "generate", ModelFamily::Flux2, "flux-2-dev").unwrap();
        assert!(!f2_dev.turbo);
        assert_eq!(f2_dev.steps, 50);
        assert_eq!((f2_dev.width, f2_dev.height), (2048, 2048));

        let f2_dev_1mp = parse_generation_params(
            &json!({"megapixels": 1}),
            "generate",
            ModelFamily::Flux2,
            "flux-2-dev",
        )
        .unwrap();
        assert_eq!((f2_dev_1mp.width, f2_dev_1mp.height), (1024, 1024));

        let f2_dev_2mp = parse_generation_params(
            &json!({"megapixels": 2}),
            "generate",
            ModelFamily::Flux2,
            "flux-2-dev",
        )
        .unwrap();
        assert_eq!((f2_dev_2mp.width, f2_dev_2mp.height), (1456, 1456));

        let f2_up_dev = parse_generation_params(&json!({}), "upscale", ModelFamily::Flux2, "flux-2-dev").unwrap();
        assert!(f2_up_dev.turbo);
        assert_eq!(f2_up_dev.steps, 8);
        assert_eq!((f2_up_dev.width, f2_up_dev.height), (2048, 2048));

        let f2_up_klein = parse_generation_params(&json!({}), "upscale", ModelFamily::Flux2, "flux-2-klein-4b").unwrap();
        assert!(f2_up_klein.turbo);
        assert_eq!(f2_up_klein.steps, 4);
        assert_eq!((f2_up_klein.width, f2_up_klein.height), (2048, 2048));

        // Real `Flux2Model::variant_name()` values (`flux-2-klein-4b` / `flux-2-klein-9b`) default
        // to 4 steps on `generate`, while `*-base` or explicit `turbo: false` runs 50 steps.
        for klein_variant in ["flux-2-klein-4b", "flux-2-klein-9b"] {
            let f2_klein_gen = parse_generation_params(
                &json!({}),
                "generate",
                ModelFamily::Flux2,
                klein_variant,
            )
            .unwrap();
            assert_eq!(f2_klein_gen.steps, 4, "{klein_variant} generate must default to 4 steps");
            assert_eq!((f2_klein_gen.width, f2_klein_gen.height), (2048, 2048));
        }
        let f2_klein_base = parse_generation_params(
            &json!({}),
            "generate",
            ModelFamily::Flux2,
            "flux-2-klein-9b-base",
        )
        .unwrap();
        assert_eq!(f2_klein_base.steps, 50);
        let f2_klein_turbo_false = parse_generation_params(
            &json!({"turbo": false}),
            "generate",
            ModelFamily::Flux2,
            "flux-2-klein-9b",
        )
        .unwrap();
        assert_eq!(f2_klein_turbo_false.steps, 50);

        // 2. FLUX.3 Klein: defaults to 4 MP on generate/generate_turbo/upscale (owner decision 2026-12-13), honors megapixels 1|2|4.
        let f3_default = parse_generation_params(
            &json!({}),
            "generate_turbo",
            ModelFamily::Flux3Klein,
            "flux-3-klein-4b",
        )
        .unwrap();
        assert_eq!((f3_default.width, f3_default.height), (2048, 2048));
        let f3_1mp = parse_generation_params(
            &json!({"megapixels": 1}),
            "generate_turbo",
            ModelFamily::Flux3Klein,
            "flux-3-klein-4b",
        )
        .unwrap();
        assert_eq!((f3_1mp.width, f3_1mp.height), (1024, 1024));
        let f3_2mp = parse_generation_params(
            &json!({"megapixels": 2}),
            "generate_turbo",
            ModelFamily::Flux3Klein,
            "flux-3-klein-4b",
        )
        .unwrap();
        assert_eq!((f3_2mp.width, f3_2mp.height), (1440, 1440));
        let f3_up = parse_generation_params(
            &json!({}),
            "upscale",
            ModelFamily::Flux3Klein,
            "flux-3-klein-4b",
        )
        .unwrap();
        assert_eq!((f3_up.width, f3_up.height), (2048, 2048));

        // 3. Qwen-Image 2.1: default 4 MP on generate/image/upscale (owner decision 2026-12-13); turbo=true (4 steps) on upscale; explicit megapixels/width/height override.
        let q2_gen = parse_generation_params(&json!({}), "generate", ModelFamily::QwenImage2, "qwen-image-2.1").unwrap();
        assert_eq!((q2_gen.width, q2_gen.height), (2048, 2048));
        assert!(!q2_gen.turbo);
        assert_eq!(q2_gen.steps, 40);

        let q2_2mp = parse_generation_params(
            &json!({"megapixels": 2}),
            "generate",
            ModelFamily::QwenImage2,
            "qwen-image-2.1",
        )
        .unwrap();
        assert_eq!((q2_2mp.width, q2_2mp.height), (1440, 1440));

        let q2_explicit = parse_generation_params(
            &json!({"width": 512, "height": 512}),
            "generate",
            ModelFamily::QwenImage2,
            "qwen-image-2.1",
        )
        .unwrap();
        assert_eq!((q2_explicit.width, q2_explicit.height), (512, 512));

        let q2_up = parse_generation_params(&json!({}), "upscale", ModelFamily::QwenImage2, "qwen-image-2.1").unwrap();
        assert!(q2_up.turbo);
        assert_eq!(q2_up.steps, 4);
        assert_eq!((q2_up.width, q2_up.height), (2048, 2048));

        // 4. Krea 2: Raw and Turbo both default to 4 MP (2048x2048, owner decision 2026-12-13); explicit megapixels/width overrides.
        let k2_raw = parse_generation_params(&json!({}), "generate", ModelFamily::Krea2, "krea-2").unwrap();
        assert!(!k2_raw.turbo);
        assert_eq!((k2_raw.width, k2_raw.height), (2048, 2048));

        let k2_turbo = parse_generation_params(&json!({}), "generate_turbo", ModelFamily::Krea2, "krea-2").unwrap();
        assert!(k2_turbo.turbo);
        assert_eq!((k2_turbo.width, k2_turbo.height), (2048, 2048));

        let k2_turbo_1mp = parse_generation_params(
            &json!({"megapixels": 1}),
            "generate_turbo",
            ModelFamily::Krea2,
            "krea-2",
        )
        .unwrap();
        assert_eq!((k2_turbo_1mp.width, k2_turbo_1mp.height), (1024, 1024));

        // 5. MOSS-Image: defaults to 2 MP on generate/image (owner decision 2026-12-13) and 4 MP on upscale; honors explicit megapixels.
        let moss_default = parse_generation_params(&json!({}), "generate", ModelFamily::MossImage, "moss-image").unwrap();
        assert_eq!((moss_default.width, moss_default.height), (1456, 1456));
        let moss_1mp = parse_generation_params(&json!({"megapixels": 1}), "generate", ModelFamily::MossImage, "moss-image").unwrap();
        assert_eq!((moss_1mp.width, moss_1mp.height), (1024, 1024));
        let moss_2mp = parse_generation_params(&json!({"megapixels": 2}), "generate", ModelFamily::MossImage, "moss-image").unwrap();
        assert_eq!((moss_2mp.width, moss_2mp.height), (1456, 1456));
        let moss_up = parse_generation_params(&json!({}), "upscale", ModelFamily::MossImage, "moss-image").unwrap();
        assert_eq!((moss_up.width, moss_up.height), (2048, 2048));

        // 6. Ideogram 4.6: defaults to 4 MP (2048x2048, owner decision 2026-12-13) and honors explicit megapixels & aspect_ratio.
        let id46_default = parse_generation_params(
            &json!({}),
            "generate",
            ModelFamily::Ideogram46,
            "ideogram-4-6-dev",
        )
        .unwrap();
        assert_eq!((id46_default.width, id46_default.height), (2048, 2048));
        let id46_16_9 = parse_generation_params(
            &json!({"aspect_ratio": "16:9"}),
            "image",
            ModelFamily::Ideogram46,
            "ideogram-4-6-dev",
        )
        .unwrap();
        assert_eq!((id46_16_9.width, id46_16_9.height), (2736, 1536));
        let id46_1mp = parse_generation_params(
            &json!({"megapixels": 1}),
            "generate",
            ModelFamily::Ideogram46,
            "ideogram-4-6-dev",
        )
        .unwrap();
        assert_eq!((id46_1mp.width, id46_1mp.height), (1024, 1024));

        // 7. SDXL: honors megapixels 1|2|4|8|16, defaults generate/image to 4 MP (2048×2048 at
        //    1:1 and 2752×1536 at exact 16:9 via auto-HiDiffusion), upscale defaults to 8 MP +
        //    production upscale prompts, 30 steps default across generate / image / upscale.
        let sdxl_gen = parse_generation_params(&json!({}), "generate", ModelFamily::Sdxl, "sdxl").unwrap();
        assert_eq!(sdxl_gen.steps, 30);
        assert!((sdxl_gen.guidance_scale - 7.0).abs() < 1e-6);
        assert_eq!((sdxl_gen.width, sdxl_gen.height), (2048, 2048));

        let sdxl_16_9 = parse_generation_params(
            &json!({"aspect_ratio": "16:9"}),
            "generate",
            ModelFamily::Sdxl,
            "sdxl",
        )
        .unwrap();
        assert_eq!((sdxl_16_9.width, sdxl_16_9.height), (2752, 1536));

        // 8. Zero double-snapping: exact 2:3 and 3:4 aspect ratios at 4 MP on QwenImage2 / Flux3Klein.
        let q2_2_3 = parse_generation_params(
            &json!({"aspect_ratio": "2:3"}),
            "generate",
            ModelFamily::QwenImage2,
            "qwen-image-2",
        )
        .unwrap();
        assert_eq!((q2_2_3.width, q2_2_3.height), (1664, 2496));
        let q2_3_4 = parse_generation_params(
            &json!({"aspect_ratio": "3:4"}),
            "generate",
            ModelFamily::QwenImage2,
            "qwen-image-2",
        )
        .unwrap();
        assert_eq!((q2_3_4.width, q2_3_4.height), (1760, 2368));
        let f3_2_3 = parse_generation_params(
            &json!({"aspect_ratio": "2:3"}),
            "generate",
            ModelFamily::Flux3Klein,
            "flux-3-klein",
        )
        .unwrap();
        assert_eq!((f3_2_3.width, f3_2_3.height), (1664, 2496));

        let sdxl_img = parse_generation_params(&json!({}), "image", ModelFamily::Sdxl, "sdxl").unwrap();
        assert_eq!(sdxl_img.steps, 30);
        assert!((sdxl_img.guidance_scale - 7.0).abs() < 1e-6);
        assert_eq!((sdxl_img.width, sdxl_img.height), (2048, 2048));

        let sdxl_1mp = parse_generation_params(&json!({"megapixels": 1}), "generate", ModelFamily::Sdxl, "sdxl").unwrap();
        assert_eq!((sdxl_1mp.width, sdxl_1mp.height), (1024, 1024));

        let sdxl_up = parse_generation_params(&json!({}), "upscale", ModelFamily::Sdxl, "sdxl").unwrap();
        assert_eq!(sdxl_up.steps, 30);
        assert!((sdxl_up.guidance_scale - 7.0).abs() < 1e-6);
        assert_eq!((sdxl_up.width, sdxl_up.height), (2880, 2880));
        assert_eq!(sdxl_up.prompt, crate::sdxl_app::SDXL_UPSCALE_PROMPT);
        assert_eq!(sdxl_up.negative_prompt, crate::sdxl_app::SDXL_UPSCALE_NEGATIVE);

        let sdxl_16mp = parse_generation_params(&json!({"megapixels": 16}), "generate", ModelFamily::Sdxl, "sdxl").unwrap();
        assert_eq!((sdxl_16mp.width, sdxl_16mp.height), (4096, 4096));
    }

    #[test]
    fn fibo2_megapixels_and_max_side_8192_resolution() {
        let p_mp = parse_generation_params(
            &json!({ "prompt": "a neon café", "megapixels": 0.25 }),
            "generate",
            ModelFamily::Fibo2,
            "fibo-2",
        )
        .unwrap();
        assert_eq!((p_mp.width, p_mp.height), (512, 512));

        let p_wide = parse_generation_params(
            &json!({ "prompt": "a neon café", "megapixels": 0.25, "aspect_ratio": "16:9" }),
            "generate",
            ModelFamily::Fibo2,
            "fibo-2",
        )
        .unwrap();
        assert!(p_wide.width > p_wide.height);
        assert_eq!(p_wide.width % 16, 0);
        assert_eq!(p_wide.height % 16, 0);

        let p_max = parse_generation_params(
            &json!({ "prompt": "a mural", "width": 8192, "height": 1024 }),
            "generate",
            ModelFamily::Fibo2,
            "fibo-2",
        )
        .unwrap();
        assert_eq!((p_max.width, p_max.height), (8192, 1024));

        // `fibo-2/image` honors `megapixels` (1, 2, 4) and clamps out-of-range values to 0.25..=4.0.
        let p_img_1 = parse_generation_params(
            &json!({ "instructions": "a portrait", "megapixels": 1 }),
            "image",
            ModelFamily::Fibo2,
            "fibo-2",
        )
        .unwrap();
        assert_eq!((p_img_1.width, p_img_1.height), (1024, 1024));

        let p_img_2 = parse_generation_params(
            &json!({ "instructions": "a portrait", "megapixels": 2 }),
            "image",
            ModelFamily::Fibo2,
            "fibo-2",
        )
        .unwrap();
        assert_eq!((p_img_2.width, p_img_2.height), (1456, 1456));

        let p_img_4 = parse_generation_params(
            &json!({ "instructions": "a portrait", "megapixels": 4 }),
            "image",
            ModelFamily::Fibo2,
            "fibo-2",
        )
        .unwrap();
        assert_eq!((p_img_4.width, p_img_4.height), (2048, 2048));

        let p_clamped_hi = parse_generation_params(
            &json!({ "prompt": "a mural", "megapixels": 9.0 }),
            "generate",
            ModelFamily::Fibo2,
            "fibo-2",
        )
        .unwrap();
        assert_eq!((p_clamped_hi.width, p_clamped_hi.height), (2048, 2048));

        let p_clamped_lo = parse_generation_params(
            &json!({ "prompt": "a thumbnail", "megapixels": 0.05 }),
            "generate",
            ModelFamily::Fibo2,
            "fibo-2",
        )
        .unwrap();
        assert_eq!((p_clamped_lo.width, p_clamped_lo.height), (512, 512));
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn warm_runner_cache_clears_on_map_to_ram_and_release_unload() {
        use crate::warm_cache::WarmRunnerKey;

        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(session.handle_command(sample_start_command()).unwrap().ok);
        assert!(
            session
                .handle_command(sample_load_command(&header_path))
                .unwrap()
                .ok
        );
        assert_eq!(session.loaded_construction_count(), 1);

        let key = WarmRunnerKey::new(
            ModelFamily::Flux2,
            0,
            6 * 1024 * 1024 * 1024,
            "prim-sha",
            "vae-sha",
            strassen::adapter::QuantPolicy::auto(),
        );
        session
            .constructions
            .get("c1")
            .unwrap()
            .warm_runner
            .insert(key.clone(), ());
        assert!(
            session
                .constructions
                .get("c1")
                .unwrap()
                .warm_runner
                .is_occupied()
        );

        // Mapping to GPU preserves both the warm runner cache and any cached `cozy-llama` client.
        let sock_dir = tempfile::tempdir().unwrap();
        let sock1 = sock_dir.path().join("llama-1.ipc");
        let listener1 = platform::ipc::LocalListener::bind(&sock1).unwrap();
        let srv1 = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener1,
            8,
            2,
            vec![1; 2],
            vec![0],
        );
        let client1 = crate::llm_client::CozyLlamaClient::connect(&LlmClientConfig {
            endpoint: Some(sock1),
            auto_spawn: false,
            ..LlmClientConfig::default()
        })
        .unwrap();
        session.llm_client_cache.set(Some(client1));

        let map_gpu = session
            .handle_command(Command::Map(Map {
                construction: "c1".into(),
                level: Level::Gpu,
                ..Default::default()
            }))
            .unwrap();
        assert!(map_gpu.ok);
        assert!(
            session
                .constructions
                .get("c1")
                .unwrap()
                .warm_runner
                .is_occupied(),
            "Map(Level::Gpu) must preserve warm runner residency"
        );
        assert!(
            session.llm_client_cache.is_some(),
            "Map(Level::Gpu) must preserve cached cozy-llama client"
        );

        // Owner decision (2026-12-10): demoting to host RAM (`Map(Level::Ram)`) reclaims GPU pages
        // while keeping the warm runner resident in `WarmResidency::HostRam` (within the safe
        // host-RAM budget) for fast PCIe reload, AND still evicts the cached `cozy-llama` sidecar
        // once zero GPU constructions remain.
        let map_ram = session
            .handle_command(Command::Map(Map {
                construction: "c1".into(),
                level: Level::Ram,
                ..Default::default()
            }))
            .unwrap();
        assert!(map_ram.ok);
        assert_eq!(map_ram.fields.get("residency"), Some(&json!("ram")));
        assert_eq!(
            session
                .constructions
                .get("c1")
                .unwrap()
                .warm_runner
                .residency(),
            Some(WarmResidency::HostRam),
            "Map(Level::Ram) must retain warm runner in host RAM when within budget"
        );
        assert!(
            session.llm_client_cache.is_none(),
            "Map(Level::Ram) must still evict cached cozy-llama client when no GPU constructions remain"
        );
        srv1.join().unwrap();

        // Promoting back to GPU (`Map(Level::Gpu)`) transitions residency from HostRam -> Gpu
        // without rebuilding the cached runner.
        let map_gpu_again = session
            .handle_command(Command::Map(Map {
                construction: "c1".into(),
                level: Level::Gpu,
                ..Default::default()
            }))
            .unwrap();
        assert!(map_gpu_again.ok);
        assert_eq!(map_gpu_again.fields.get("residency"), Some(&json!("gpu")));
        assert_eq!(
            session
                .constructions
                .get("c1")
                .unwrap()
                .warm_runner
                .residency(),
            Some(WarmResidency::Gpu),
            "Map(Level::Gpu) must promote HostRam runner back to Gpu residency"
        );

        // Re-attach a client and issue Command::Release (unload): construction is removed & cleared
        // completely (both GPU and host RAM), and the cached `cozy-llama` sidecar is dropped.
        let sock2 = sock_dir.path().join("llama-2.ipc");
        let listener2 = platform::ipc::LocalListener::bind(&sock2).unwrap();
        let srv2 = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener2,
            8,
            2,
            vec![1; 2],
            vec![0],
        );
        let client2 = crate::llm_client::CozyLlamaClient::connect(&LlmClientConfig {
            endpoint: Some(sock2),
            auto_spawn: false,
            ..LlmClientConfig::default()
        })
        .unwrap();
        session.llm_client_cache.set(Some(client2));
        session
            .constructions
            .get("c1")
            .unwrap()
            .warm_runner
            .insert(key, ());
        assert!(
            session
                .constructions
                .get("c1")
                .unwrap()
                .warm_runner
                .is_occupied()
        );
        assert!(
            session
                .handle_command(Command::Release(Release {
                    constructions: vec!["c1".into()],
                }))
                .is_none()
        );
        assert_eq!(session.loaded_construction_count(), 0);
        assert!(!session.constructions.contains_key("c1"));
        assert!(
            session.llm_client_cache.is_none(),
            "Release must evict cached cozy-llama client when no GPU constructions remain"
        );
        srv2.join().unwrap();
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn map_ram_enforces_host_ram_budget_with_lru_eviction() {
        use crate::warm_cache::WarmRunnerKey;

        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        let load_cmd = |name: &str| {
            Command::Load(Box::new(Load {
                construction: name.into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    model_class: "Flux2Transformer2DModel".into(),
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
            }))
        };

        // First measure one construction's estimated host-RAM bytes.
        let mut probe = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(probe.handle_command(sample_start_command()).unwrap().ok);
        assert!(probe.handle_command(load_cmd("c1")).unwrap().ok);
        let one_size = probe
            .constructions
            .get("c1")
            .unwrap()
            .estimated_host_ram_bytes()
            .max(1);

        // Configure host-RAM budget to fit exactly ONE construction, not two.
        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            host_ram_budget_bytes: Some(one_size),
            ..ServerConfig::default()
        });
        assert!(session.handle_command(sample_start_command()).unwrap().ok);
        assert!(session.handle_command(load_cmd("c1")).unwrap().ok);
        assert!(session.handle_command(load_cmd("c2")).unwrap().ok);

        let key = WarmRunnerKey::new(
            ModelFamily::Flux2,
            0,
            6 * 1024 * 1024 * 1024,
            "prim-sha",
            "vae-sha",
            strassen::adapter::QuantPolicy::auto(),
        );
        session
            .constructions
            .get("c1")
            .unwrap()
            .warm_runner
            .insert(key.clone(), ());
        session
            .constructions
            .get("c2")
            .unwrap()
            .warm_runner
            .insert(key.clone(), ());

        // Demoting `c1` first fits inside the 1-model host-RAM budget.
        let ram1 = session
            .handle_command(Command::Map(Map {
                construction: "c1".into(),
                level: Level::Ram,
                ..Default::default()
            }))
            .unwrap();
        assert!(ram1.ok);
        assert_eq!(ram1.fields.get("residency"), Some(&json!("ram")));
        assert_eq!(
            session
                .constructions
                .get("c1")
                .unwrap()
                .warm_runner
                .residency(),
            Some(WarmResidency::HostRam)
        );

        // Demoting `c2` exceeds the 1-model budget -> LRU (`c1`) is evicted, `c2` stays in HostRam!
        let ram2 = session
            .handle_command(Command::Map(Map {
                construction: "c2".into(),
                level: Level::Ram,
                ..Default::default()
            }))
            .unwrap();
        assert!(ram2.ok);
        assert_eq!(ram2.fields.get("residency"), Some(&json!("ram")));
        assert_eq!(
            session
                .constructions
                .get("c1")
                .unwrap()
                .warm_runner
                .residency(),
            None,
            "oldest HostRam construction (c1) must be evicted first when host-RAM budget is exceeded"
        );
        assert_eq!(
            session
                .constructions
                .get("c2")
                .unwrap()
                .warm_runner
                .residency(),
            Some(WarmResidency::HostRam),
            "most recently demoted construction (c2) must stay warm in HostRam"
        );

        // With `host_ram_budget_bytes = Some(0)`, `Map(Level::Ram)` evicts immediately.
        let mut zero_budget = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            host_ram_budget_bytes: Some(0),
            ..ServerConfig::default()
        });
        assert!(zero_budget.handle_command(sample_start_command()).unwrap().ok);
        assert!(zero_budget.handle_command(load_cmd("c1")).unwrap().ok);
        zero_budget
            .constructions
            .get("c1")
            .unwrap()
            .warm_runner
            .insert(key, ());
        let ram0 = zero_budget
            .handle_command(Command::Map(Map {
                construction: "c1".into(),
                level: Level::Ram,
                ..Default::default()
            }))
            .unwrap();
        assert!(ram0.ok);
        assert_eq!(ram0.fields.get("residency"), Some(&json!("cold")));
        assert!(!zero_budget.constructions.get("c1").unwrap().warm_runner.is_occupied());
    }

    #[test]
    fn llm_client_cache_evicts_only_when_no_gpu_construction_remains_and_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        let load_cmd = |name: &str| {
            Command::Load(Box::new(Load {
                construction: name.into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    model_class: "Flux2Transformer2DModel".into(),
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
            }))
        };
        let connect_mock = |tag: &str| {
            let sock = dir.path().join(format!("cozy-llama-{tag}.ipc"));
            let listener = platform::ipc::LocalListener::bind(&sock).unwrap();
            let srv = crate::llm_client::tests::spawn_mock_cozy_llama_server(
                listener,
                8,
                2,
                vec![1; 2],
                vec![0],
            );
            let client = crate::llm_client::CozyLlamaClient::connect(&LlmClientConfig {
                endpoint: Some(sock),
                auto_spawn: false,
                ..LlmClientConfig::default()
            })
            .unwrap();
            (client, srv)
        };

        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(session.handle_command(sample_start_command()).unwrap().ok);
        assert!(session.handle_command(load_cmd("c1")).unwrap().ok);
        assert!(session.handle_command(load_cmd("c2")).unwrap().ok);

        // Map both constructions to GPU and attach a live cached `cozy-llama` client.
        for name in ["c1", "c2"] {
            assert!(
                session
                    .handle_command(Command::Map(Map {
                        construction: name.into(),
                        level: Level::Gpu,
                        ..Default::default()
                    }))
                    .unwrap()
                    .ok
            );
        }
        let (client1, srv1) = connect_mock("shared-gpu");
        session.llm_client_cache.set(Some(client1));

        // Demoting `c2` to RAM while `c1` stays mapped on GPU must preserve `llm_client_cache`.
        assert!(
            session
                .handle_command(Command::Map(Map {
                    construction: "c2".into(),
                    level: Level::Ram,
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );
        assert!(
            session.llm_client_cache.is_some(),
            "Map(Level::Ram) on c2 must preserve llm_client_cache while c1 remains on GPU"
        );

        // Releasing `c2` while `c1` stays mapped on GPU must still preserve `llm_client_cache`.
        assert!(
            session
                .handle_command(Command::Release(Release {
                    constructions: vec!["c2".into()],
                }))
                .is_none()
        );
        assert!(
            session.llm_client_cache.is_some(),
            "Release(c2) must preserve llm_client_cache while c1 remains on GPU"
        );

        // Demoting the last GPU construction (`c1`) to RAM must evict `llm_client_cache`
        // immediately and send EOF to the sidecar server.
        assert!(
            session
                .handle_command(Command::Map(Map {
                    construction: "c1".into(),
                    level: Level::Ram,
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );
        assert!(
            session.llm_client_cache.is_none(),
            "Map(Level::Ram) on the last GPU construction must evict llm_client_cache"
        );
        srv1.join().unwrap();

        // Re-map `c1` to GPU, attach a fresh client, and release `c1`: sidecar must close on EOF.
        assert!(
            session
                .handle_command(Command::Map(Map {
                    construction: "c1".into(),
                    level: Level::Gpu,
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );
        let (client2, srv2) = connect_mock("release-last");
        session.llm_client_cache.set(Some(client2));
        assert!(
            session
                .handle_command(Command::Release(Release {
                    constructions: vec!["c1".into()],
                }))
                .is_none()
        );
        assert!(
            session.llm_client_cache.is_none(),
            "Release on the last GPU construction must evict llm_client_cache"
        );
        srv2.join().unwrap();

        // Dropping `ExecutorSession` while a GPU construction and sidecar are active must also
        // close the sidecar cleanly (no leaked VRAM or zombie process on disconnect/shutdown).
        assert!(session.handle_command(load_cmd("c3")).unwrap().ok);
        assert!(
            session
                .handle_command(Command::Map(Map {
                    construction: "c3".into(),
                    level: Level::Gpu,
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );
        let (client3, srv3) = connect_mock("session-drop");
        session.llm_client_cache.set(Some(client3));
        drop(session);
        srv3.join().unwrap();
    }

    #[test]
    fn minimax_h3_upscale_prepare_request_and_entrypoint_dispatch() {
        let dir = tempfile::tempdir().unwrap();
        let ck_path = dir.path().join("h3-fl2va.cozytensors");
        let cbor = build_header_cbor_for_dit(&minimax_h3::MinimaxH3Model::fl2va());
        fs::write(&ck_path, &cbor).unwrap();

        // Companion `lbh-123-ai/h3-latent-upscaler` checkpoint with `"upscaler"` component.
        let upscaler_ck_path = dir.path().join("h3-latent-upscaler.cozytensors");
        let up_align = tensorfs::format::layout::ALIGN;
        let up_len = tensorfs::format::Dtype::BF16
            .byte_len(&[16, 16, 3, 3, 3])
            .unwrap();
        let up_chunk_len = (up_len + up_align - 1) & !(up_align - 1);
        let upscaler_hdr = tensorfs::format::Header::new(
            vec![ObjectRef {
                sha256: "e".repeat(64),
                length: up_chunk_len,
            }],
            None,
            vec![tensorfs::format::Component {
                name: "upscaler".into(),
                class: tensorfs::format::ClassRef::new("cozy", "0.1.2", "LatentResizer3D"),
                config: tensorfs::format::Config::new(),
                tensors: vec![tensorfs::format::Tensor {
                    key: "conv_in.weight".into(),
                    dtype: tensorfs::format::Dtype::BF16,
                    shape: vec![16, 16, 3, 3, 3],
                    body: tensorfs::format::Body::Data(tensorfs::format::Location {
                        chunk: 0,
                        offset: 0,
                        length: up_len,
                    }),
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            tensorfs::format::Metadata::new(),
        )
        .unwrap();
        fs::write(&upscaler_ck_path, upscaler_hdr.to_cbor().unwrap()).unwrap();

        let cfg = ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        };
        let mut session = ExecutorSession::new(cfg);
        assert!(session.handle_command(Command::Hello).unwrap().ok);
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "cuda:0".into(),
                    application: "cozy-h3-upscale".into(),
                    package_interface: Default::default(),
                    import_only: false,
                    call_interfaces: vec![],
                    constructions: vec![],
                    memo: None,
                    gpu_memory_limit: Some(24 * 1024 * 1024 * 1024),
                    shared: false,
                    display_limit: vec![],
                    display_pace: None,
                    dev: false,
                wasm_module: None,
                wasm_sha256: None,
                }))
                .unwrap()
                .ok
        );
        let load = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "c-h3-up".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![
                    Binding {
                        model_class: String::new(),
                        snapshot: ck_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                    Binding {
                        model_class: String::new(),
                        snapshot: upscaler_ck_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                ],
                attention_pin: String::new(),
            })))
            .unwrap();
        assert!(load.ok, "load failed: {load:?}");
        let loaded = session
            .constructions
            .get("c-h3-up")
            .expect("loaded c-h3-up construction");
        assert!(
            loaded.latent_upsampler_checkpoint.is_some(),
            "companion `upscaler` checkpoint must be discovered into latent_upsampler_checkpoint"
        );

        // 1. PrepareRequest with entrypoint="upscale" parses resolution/strength and plans steps!
        let prep = session
            .handle_command(make_test_prepare(
                "req-h3-up-1",
                "c-h3-up",
                "upscale",
                json!({
                    "video": "asset://input-take",
                    "prompt": "<Hero> in neon rain",
                    "to": "1080p",
                    "strength": 0.7
                }),
            ))
            .unwrap();
        assert!(prep.ok, "prepare upscale failed: {prep:?}");
        let prepared = session
            .prepared
            .get("req-h3-up-1")
            .expect("prepared upscale entry");
        let up_req = prepared
            .minimax_h3_upscale
            .as_ref()
            .expect("minimax_h3_upscale populated");
        assert_eq!(
            up_req.resolution,
            minimax_h3::regenerate::RegenerateResolution::R1080p
        );
        assert_eq!(up_req.strength, 0.7);
        assert_eq!(up_req.prompt, "Hero in neon rain");
        assert_eq!(prepared.timesteps.len(), 2);

        // 2. PrepareRequest with entrypoint="upscale" rejects missing `video` loudly.
        let bad_prep = session
            .handle_command(make_test_prepare(
                "req-h3-up-bad",
                "c-h3-up",
                "upscale",
                json!({ "to": "1440p" }),
            ))
            .unwrap();
        assert!(!bad_prep.ok, "missing video must fail PrepareRequest");
    }

    #[test]
    fn resolve_cuda_device_ordinal_maps_visible_devices_to_logical_ordinal() {
        // Isolated GPU 1 (`CUDA_VISIBLE_DEVICES=1`) -> logical ordinal 0!
        assert_eq!(resolve_cuda_device_ordinal("1", Some("1")), 0);
        assert_eq!(resolve_cuda_device_ordinal("cuda:1", Some("1")), 0);
        // Multi-GPU subset (`CUDA_VISIBLE_DEVICES=2,3`): physical GPU 3 -> logical ordinal 1.
        assert_eq!(resolve_cuda_device_ordinal("3", Some("2,3")), 1);
        assert_eq!(resolve_cuda_device_ordinal("cuda:3", Some("2,3")), 1);
        assert_eq!(resolve_cuda_device_ordinal("2", Some("2,3")), 0);
        // Already-logical ordinal inside multi-GPU mask.
        assert_eq!(resolve_cuda_device_ordinal("0", Some("2,3")), 0);
        assert_eq!(resolve_cuda_device_ordinal("cuda:1", Some("2,3")), 1);
        // Unmasked (`CUDA_VISIBLE_DEVICES` unset or empty) preserves physical ordinal.
        assert_eq!(resolve_cuda_device_ordinal("1", None), 1);
        assert_eq!(resolve_cuda_device_ordinal("cuda:1", None), 1);
        assert_eq!(resolve_cuda_device_ordinal("1", Some("")), 1);
        // GPU UUID matching.
        assert_eq!(resolve_cuda_device_ordinal("GPU-abc", Some("GPU-abc")), 0);
        assert_eq!(
            resolve_cuda_device_ordinal("GPU-def", Some("GPU-abc, GPU-def")),
            1
        );
        // Single isolated GPU fallback when unmapped token is passed.
        assert_eq!(resolve_cuda_device_ordinal("7", Some("1")), 0);
        assert_eq!(resolve_cuda_device_ordinal("", Some("1")), 0);
    }

    #[test]
    fn on_load_prefers_explicit_companion_vae_over_implicit_primary_model_vae() {
        use tensorfs::format::{ClassRef, Component, Config, Header, Metadata};

        let dir = tempfile::tempdir().unwrap();

        // 1. Primary `"model"` checkpoint declares BOTH `"transformer"` (Qwen-Image-2.1) AND an
        //    unfetched `"vae"` component (with a distinct sentinel config value).
        let primary_path = dir.path().join("qwen_model.cbor");
        let base_cbor = build_header_cbor_for_dit(&qwen_image_2::QwenImage2Model::base_21());
        let base_hdr = Header::from_cbor(&base_cbor).unwrap();
        let mut primary_vae_cfg = Config::new();
        primary_vae_cfg.insert("source".into(), json!("primary_model_vae"));
        let mut primary_comps = base_hdr.components().to_vec();
        primary_comps.push(Component {
            name: "vae".into(),
            class: ClassRef::new("cozy", "0.1.0", "AutoencoderKLQwenImage"),
            config: primary_vae_cfg,
            tensors: vec![],
            assets: BTreeMap::new(),
            config_file: None,
        });
        let primary_hdr = Header::new(
            base_hdr.chunks.to_vec(),
            None,
            primary_comps,
            Metadata::new(),
        )
        .unwrap();
        fs::write(&primary_path, primary_hdr.to_cbor().unwrap()).unwrap();

        // 2. Explicit `"vae"` companion binding (`texture-fix-vae`) declares `"vae"` with its own
        //    distinct config marker.
        let vae_path = dir.path().join("explicit_vae.cbor");
        let mut explicit_vae_cfg = Config::new();
        explicit_vae_cfg.insert("source".into(), json!("explicit_companion_vae"));
        let vae_hdr = Header::new(
            vec![],
            None,
            vec![Component {
                name: "vae".into(),
                class: ClassRef::new("cozy", "0.1.0", "AutoencoderKLQwenImage"),
                config: explicit_vae_cfg,
                tensors: vec![],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        fs::write(&vae_path, vae_hdr.to_cbor().unwrap()).unwrap();

        let cfg = ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        };
        let mut session = ExecutorSession::new(cfg);
        assert!(session.handle_command(Command::Hello).unwrap().ok);
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "cuda:0".into(),
                    application: "cozy-qwen-image-2".into(),
                    package_interface: Default::default(),
                    import_only: false,
                    call_interfaces: vec![],
                    constructions: vec![],
                    memo: None,
                    gpu_memory_limit: Some(24 * 1024 * 1024 * 1024),
                    shared: false,
                    display_limit: vec![],
                    display_pace: None,
                    dev: false,
                wasm_module: None,
                wasm_sha256: None,
                }))
                .unwrap()
                .ok
        );

        // Bind `"model"` FIRST and explicit `"vae"` SECOND (exact order hit on live 2x H200).
        let load = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "c-qwen-vae-priority".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![
                    Binding {
                        model_parameter_name: "model".into(),
                        model_class: String::new(),
                        snapshot: primary_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                    Binding {
                        model_parameter_name: "vae".into(),
                        model_class: String::new(),
                        snapshot: vae_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                ],
                attention_pin: String::new(),
            })))
            .unwrap();
        assert!(load.ok, "load failed: {load:?}");

        let loaded = session
            .constructions
            .get("c-qwen-vae-priority")
            .expect("loaded construction");
        let chosen_vae = loaded
            .vae_checkpoint
            .as_ref()
            .expect("vae_checkpoint must be populated");
        let vae_comp = chosen_vae
            .header()
            .component("vae")
            .expect("chosen vae checkpoint must contain vae component");
        assert_eq!(
            vae_comp.config.get("source"),
            Some(&json!("explicit_companion_vae")),
            "explicit `vae` slot must override implicit `vae` component on primary `model` checkpoint"
        );
    }

    #[test]
    fn face_identity_companion_slots_do_not_hijack_primary_image_model() {
        let dir = tempfile::tempdir().unwrap();

        let yunet_manifest = face_detailer::YuNetConfig::yunet_n()
            .canonical_manifest()
            .unwrap();
        let yunet_path = dir.path().join("face-detector.cozytensors");
        fs::write(
            &yunet_path,
            build_header_cbor_for_manifest(
                face_detailer::YUNET_COMPONENT_NAME,
                "YuNet",
                &yunet_manifest,
            ),
        )
        .unwrap();

        let arc_manifest = face_swap::ArcFaceConfig::tiny()
            .canonical_manifest()
            .unwrap();
        let arc_path = dir.path().join("face-embedder.cozytensors");
        fs::write(
            &arc_path,
            build_header_cbor_for_manifest(
                face_swap::ARCFACE_COMPONENT_NAME,
                "ArcFaceResNet",
                &arc_manifest,
            ),
        )
        .unwrap();

        let flux_path = dir.path().join("flux2-klein-4b.cozytensors");
        fs::write(
            &flux_path,
            build_header_cbor_for_dit(&flux_2::Flux2Model::klein_4b()),
        )
        .unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(session.handle_command(Command::Hello).unwrap().ok);
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "cuda:0".into(),
                    application: "flux_2:app".into(),
                    package_interface: Default::default(),
                    import_only: false,
                    call_interfaces: vec![],
                    constructions: vec![],
                    memo: None,
                    gpu_memory_limit: Some(24 * 1024 * 1024 * 1024),
                    shared: false,
                    display_limit: vec![],
                    display_pace: None,
                    dev: false,
                    wasm_module: None,
                    wasm_sha256: None,
                }))
                .unwrap()
                .ok
        );

        // 1. Companion `face_detector` sorts alphabetically BEFORE `model`; primary MUST still
        //    resolve to the image model (`ModelFamily::Flux2`) while retaining face bindings.
        let load_img = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "c-flux2-with-face".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![
                    Binding {
                        model_parameter_name: "face_detector".into(),
                        model_class: String::new(),
                        snapshot: yunet_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                    Binding {
                        model_parameter_name: "model".into(),
                        model_class: String::new(),
                        snapshot: flux_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                ],
                attention_pin: String::new(),
            })))
            .unwrap();
        assert!(load_img.ok, "image+face load failed: {load_img:?}");
        let loaded_img = session
            .constructions
            .get("c-flux2-with-face")
            .expect("loaded image construction");
        assert_eq!(
            loaded_img.family(),
            ModelFamily::Flux2,
            "companion face_detector slot must never hijack primary image model resolution"
        );
        assert!(
            loaded_img.face_identity_bindings.has_detector(),
            "companion face_detector checkpoint must still populate face_identity_bindings"
        );

        // 2. Standalone face-identity construction (only face bindings) resolves to `FaceIdentity`.
        let load_face = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "c-face-standalone".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![
                    Binding {
                        model_parameter_name: "face_detector".into(),
                        model_class: String::new(),
                        snapshot: yunet_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                    Binding {
                        model_parameter_name: "face_embedder".into(),
                        model_class: String::new(),
                        snapshot: arc_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                ],
                attention_pin: String::new(),
            })))
            .unwrap();
        assert!(load_face.ok, "standalone face load failed: {load_face:?}");
        let loaded_face = session
            .constructions
            .get("c-face-standalone")
            .expect("loaded face construction");
        assert_eq!(loaded_face.family(), ModelFamily::FaceIdentity);
        assert!(loaded_face.face_identity_bindings.face_detector.is_some());
        assert!(loaded_face.face_identity_bindings.face_embedder.is_some());
    }

    #[test]
    fn embedded_builtin_manifests_match_every_strassen_model_family_one_to_one() {
        // Exhaustively cover every `ModelFamily` supported by `cozy-runtime` so adding a new
        // native family without embedding its `cozy.package.interface/1` manifest fails to compile.
        let families = [
            ModelFamily::Flux2,
            ModelFamily::Flux3Klein,
            ModelFamily::MinimaxH3,
            ModelFamily::MinimaxH3Image,
            ModelFamily::PH3Image,
            ModelFamily::QwenImage2,
            ModelFamily::Ltx25,
            ModelFamily::Kandinsky6,
            ModelFamily::HyNomas,
            ModelFamily::Sdxl,
            ModelFamily::Krea2,
            ModelFamily::MossImage,
            ModelFamily::Fibo2,
            ModelFamily::Ideogram46,
            ModelFamily::RelayVsr,
            ModelFamily::BiRefNet,
            ModelFamily::FaceIdentity,
            ModelFamily::UpscaleDat2,
            ModelFamily::Anima,
            ModelFamily::HiDreamO1,
            ModelFamily::HunyuanImage3,
        ];
        for family in families {
            let expected_slug = match family {
                ModelFamily::Flux2 => "flux2",
                ModelFamily::Flux3Klein => "flux3-klein",
                ModelFamily::MinimaxH3 => "minimax-h3",
                ModelFamily::MinimaxH3Image => "minimax-h3-image",
                ModelFamily::PH3Image => "p-h3-image",
                ModelFamily::QwenImage2 => "qwen-image-2",
                ModelFamily::Ltx25 => "ltx25",
                ModelFamily::Kandinsky6 => "kandinsky-6",
                ModelFamily::HyNomas => "hy-nomas",
                ModelFamily::Sdxl => "sdxl",
                ModelFamily::Krea2 => "krea2",
                ModelFamily::MossImage => "moss-image",
                ModelFamily::Fibo2 => "fibo-2",
                ModelFamily::Ideogram46 => "ideogram-4-6",
                ModelFamily::RelayVsr => "relay-vsr",
                ModelFamily::BiRefNet => "bi-ref-net",
                ModelFamily::FaceIdentity => "face-identity",
                ModelFamily::UpscaleDat2 => "upscale-dat2",
                ModelFamily::Anima => "anima",
                ModelFamily::HiDreamO1 => "hidream-o1",
                ModelFamily::HunyuanImage3 => "hunyuan-image-3",
            };
            let matches: Vec<_> = api::builtins::all()
                .iter()
                .filter(|b| b.model_family == Some(expected_slug))
                .collect();
            assert!(
                !matches.is_empty(),
                "missing embedded built-in manifest for ModelFamily::{family:?} ({expected_slug})"
            );
            for builtin in matches {
                assert!(
                    !builtin.tools().is_empty(),
                    "built-in {} must declare at least one tool",
                    builtin.package
                );
            }
        }
        // `orbit` shares `ModelFamily::MinimaxH3` and `rmbg-3` shares `ModelFamily::Fibo2`.
        assert!(api::builtins::find_by_application("orbit:app").is_some());
        assert!(api::builtins::find_by_application("rmbg_3:app").is_some());
    }

    #[test]
    fn on_start_falls_back_to_embedded_builtin_manifest_offline() {
        let mut session = ExecutorSession::new(ServerConfig::default());
        let reply = session
            .handle_command(Command::Start(Start {
                devices: "cuda:0".into(),
                application: "flux_2:app".into(),
                package_interface: PathBuf::new(),
                import_only: false,
                call_interfaces: vec![],
                constructions: vec![],
                memo: None,
                gpu_memory_limit: Some(6 * 1024 * 1024 * 1024),
                shared: false,
                display_limit: vec![],
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            }))
            .expect("start reply");
        assert!(reply.ok);
        assert!(
            session.package_interface.is_some(),
            "built-in application must fall back to embedded manifest offline"
        );
        assert_eq!(
            session.resolve_output_schema("image"),
            OutputSchema::Single("image".into())
        );
    }

    #[test]
    fn calcifer_structured_prompt_accepted_universally_across_all_model_families() {
        let calcifer_payload = json!({
            "prompt": {
                "references": [],
                "text": "A red fox standing in fresh powder snow"
            },
            "aspect_ratio": "1:1",
            "steps": 8,
            "seed": 42
        });
        for (family, ep, variant) in [
            (ModelFamily::Sdxl, "generate", "sdxl-base-1.0"),
            (ModelFamily::Krea2, "generate_turbo", "krea-2-turbo"),
            (ModelFamily::QwenImage2, "generate_turbo", "qwen-image-2.1"),
            (ModelFamily::Flux2, "generate", "flux-2-dev"),
            (ModelFamily::Flux3Klein, "generate", "flux-3-klein-4b"),
            (ModelFamily::MossImage, "generate", "moss-image"),
            (ModelFamily::Fibo2, "generate_turbo", "fibo-2-dev"),
            (ModelFamily::Ideogram46, "generate", "ideogram-4-6-dev"),
            (ModelFamily::Anima, "generate", "anima-base-28l-2048d"),
            (ModelFamily::HiDreamO1, "generate", "hidream-o1"),
            (ModelFamily::HiDreamO1, "generate_turbo", "hidream-o1-dev"),
            (ModelFamily::HunyuanImage3, "generate_turbo", "hunyuan-image-3-instruct-distil"),
        ] {
            let params = parse_generation_params(&calcifer_payload, ep, family, variant)
                .unwrap_or_else(|e| panic!("family {family:?} rejected Calcifer structured prompt: {e}"));
            assert_eq!(params.prompt, "A red fox standing in fresh powder snow");
        }

        // Qwen-Image-2 `image` entrypoint sends structured `instructions`.
        let qwen_instr = json!({
            "instructions": { "references": [], "text": "Japanese pottery studio" },
            "seed": 42
        });
        let qp = parse_generation_params(&qwen_instr, "image", ModelFamily::QwenImage2, "qwen-image-2.1")
            .expect("QwenImage2 must accept structured `instructions`");
        assert_eq!(qp.prompt, "Japanese pottery studio");

        // Video & H3-Image families also accept Calcifer structured prompts.
        let empty = BTreeMap::new();
        let ltx = Ltx25Request::from_payload(&calcifer_payload, "generate", &empty)
            .expect("LTX-2.5 must accept Calcifer structured prompt");
        assert_eq!(ltx.prompt, "A red fox standing in fresh powder snow");

        let h3 = MinimaxH3Request::from_payload(&calcifer_payload, "generate", &empty)
            .expect("MiniMax-H3 must accept Calcifer structured prompt");
        assert_eq!(h3.prompt, "A red fox standing in fresh powder snow");

        let h3_img = MinimaxH3ImageRequest::from_payload(&calcifer_payload, "generate", &empty)
            .expect("MiniMax-H3-Image must accept Calcifer structured prompt");
        assert_eq!(h3_img.prompt, "A red fox standing in fresh powder snow");

        let ph3 = PH3ImageRequest::from_payload(&calcifer_payload, "generate", &empty)
            .expect("P-H3-Image must accept Calcifer structured prompt");
        assert_eq!(ph3.prompt, "A red fox standing in fresh powder snow");

        // Real Pass 7 `_/minimax-h3/upscale` payload + `Invoke.inputs` digest resolution.
        let video_sha = format!("sha256:{}", "7".repeat(64));
        let upscale_payload = json!({
            "prompt": { "references": [], "text": "A barista pouring latte art" },
            "strength": 0.7,
            "to": "1080p",
            "video": {
                "description": "",
                "file": video_sha,
                "latents": null,
                "own": false,
                "type": "video"
            }
        });
        let mut up_req = MinimaxH3UpscaleRequest::from_payload(&upscale_payload, &empty)
            .expect("MiniMax-H3 upscale must parse real Calcifer payload");
        let mut invoke_inputs = BTreeMap::new();
        invoke_inputs.insert(
            "video.file".into(),
            executor_api::InputFile {
                local: PathBuf::from("/spool/inputs/000-video.file"),
                media_type: "video/mp4".into(),
                digest: video_sha,
                length: 7305582,
                order: 0,
            },
        );
        let input_paths = crate::media_io::build_invoke_input_paths(&invoke_inputs, None);
        up_req.resolve_inputs(&input_paths);
        assert_eq!(up_req.prompt, "A barista pouring latte art");
        assert_eq!(
            up_req.video,
            crate::minimax_h3_app::MediaSource::Path(PathBuf::from("/spool/inputs/000-video.file"))
        );

        // Truly invalid non-string / non-object prompts are still refused.
        let bad = json!({ "prompt": 42 });
        assert!(parse_generation_params(&bad, "generate", ModelFamily::Sdxl, "sdxl").is_err());
        assert!(Ltx25Request::from_payload(&bad, "generate", &empty).is_err());
        assert!(MinimaxH3Request::from_payload(&bad, "generate", &empty).is_err());
        assert!(MinimaxH3ImageRequest::from_payload(&bad, "generate", &empty).is_err());
        assert!(PH3ImageRequest::from_payload(&bad, "generate", &empty).is_err());
    }

    #[test]
    fn vram_policy_uncapped_uses_live_gpu_total_and_honors_explicit_caps() {
        let gib = 1024_u64 * 1024 * 1024;
        let h200_total = 141 * gib;

        // 1. Uncapped GPU (no --vram-gib, Start.gpu_memory_limit=None, display_limit=[]):
        //    must leave varena uncapped (None) and report real live GPU total (141 GiB), NOT 6 GiB!
        assert_eq!(
            resolve_vram_policy(None, None, &[], Some(h200_total), DEFAULT_VRAM_BUDGET_BYTES),
            (None, h200_total),
        );

        // 2. Uncapped CPU-only / no-CUDA fallback: leaves cap None, uses fallback budget (6 GiB).
        assert_eq!(
            resolve_vram_policy(None, None, &[], None, DEFAULT_VRAM_BUDGET_BYTES),
            (None, DEFAULT_VRAM_BUDGET_BYTES),
        );

        // 3. Explicit Start.gpu_memory_limit=Some(16 GiB) applies the requested cap.
        assert_eq!(
            resolve_vram_policy(None, Some(16 * gib), &[], Some(h200_total), DEFAULT_VRAM_BUDGET_BYTES),
            (Some(16 * gib), 16 * gib),
        );

        // 4. Desktop display_limit applies min positive entry without bogus 6 GiB clamping!
        assert_eq!(
            resolve_vram_policy(
                None,
                None,
                &[20 * gib, 18 * gib, 0],
                Some(24 * gib),
                DEFAULT_VRAM_BUDGET_BYTES,
            ),
            (Some(18 * gib), 18 * gib),
        );

        // 5. Explicit CLI --vram-gib applies cap even when Start.gpu_memory_limit is None.
        assert_eq!(
            resolve_vram_policy(Some(12 * gib), None, &[], Some(80 * gib), 12 * gib),
            (Some(12 * gib), 12 * gib),
        );

        // 6. Both CLI --vram-gib and Start.gpu_memory_limit/display_limit present -> conservative min.
        assert_eq!(
            resolve_vram_policy(
                Some(24 * gib),
                Some(16 * gib),
                &[20 * gib],
                Some(80 * gib),
                24 * gib,
            ),
            (Some(16 * gib), 16 * gib),
        );

        // 7. Explicit CLI cap exceeding physical card total clamps planning budget to live total.
        assert_eq!(
            resolve_vram_policy(Some(96 * gib), None, &[], Some(24 * gib), 96 * gib),
            (Some(96 * gib), 24 * gib),
        );
    }

    #[test]
    fn executor_session_start_tracks_uncapped_vs_explicit_vram_limits() {
        let gib = 1024_u64 * 1024 * 1024;

        // (a) Uncapped Start { gpu_memory_limit: None, display_limit: [] } leaves vram_cap_bytes=None.
        let mut uncapped = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        let start_uncapped = uncapped
            .handle_command(Command::Start(executor_api::Start {
                devices: "0".into(),
                application: "qwen_image_2:app".into(),
                package_interface: PathBuf::new(),
                import_only: false,
                call_interfaces: Vec::new(),
                constructions: Vec::new(),
                memo: None,
                gpu_memory_limit: None,
                shared: false,
                display_limit: Vec::new(),
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            }))
            .expect("start reply");
        assert!(start_uncapped.ok);
        assert_eq!(uncapped.vram_cap_bytes(), None);
        assert!(start_uncapped.fields["vram_cap_bytes"].is_null());

        // (b) Explicit Start.gpu_memory_limit=Some(16 GiB) applies exact cap and budget.
        let mut capped_start = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        let reply = capped_start
            .handle_command(Command::Start(executor_api::Start {
                devices: "0".into(),
                application: "qwen_image_2:app".into(),
                package_interface: PathBuf::new(),
                import_only: false,
                call_interfaces: Vec::new(),
                constructions: Vec::new(),
                memo: None,
                gpu_memory_limit: Some(16 * gib),
                shared: false,
                display_limit: Vec::new(),
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            }))
            .expect("start reply");
        assert!(reply.ok);
        assert_eq!(capped_start.vram_cap_bytes(), Some(16 * gib));
        assert_eq!(capped_start.vram_budget_bytes(), 16 * gib);
        assert_eq!(reply.fields["vram_cap_bytes"], json!(16 * gib));
        assert_eq!(reply.fields["vram_budget_bytes"], json!(16 * gib));

        // (c) Desktop display_limit=[20 GiB] on uncapped CLI applies 20 GiB (NOT clamped to 6 GiB!).
        let mut display_capped = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        let reply = display_capped
            .handle_command(Command::Start(executor_api::Start {
                devices: "0".into(),
                application: "sdxl:app".into(),
                package_interface: PathBuf::new(),
                import_only: false,
                call_interfaces: Vec::new(),
                constructions: Vec::new(),
                memo: None,
                gpu_memory_limit: None,
                shared: false,
                display_limit: vec![20 * gib],
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            }))
            .expect("start reply");
        assert!(reply.ok);
        assert_eq!(display_capped.vram_cap_bytes(), Some(20 * gib));
        assert_eq!(display_capped.vram_budget_bytes(), 20 * gib);

        // (d) Explicit CLI --vram-gib=12 applies cap when Start.gpu_memory_limit is None, and
        //     yields to a stricter Start.gpu_memory_limit=Some(8 GiB) when both are set.
        let mut cli_capped = ExecutorSession::new(ServerConfig {
            default_vram_bytes: 12 * gib,
            explicit_vram_cap_bytes: Some(12 * gib),
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        let reply = cli_capped
            .handle_command(Command::Start(executor_api::Start {
                devices: "0".into(),
                application: "fibo_2:app".into(),
                package_interface: PathBuf::new(),
                import_only: false,
                call_interfaces: Vec::new(),
                constructions: Vec::new(),
                memo: None,
                gpu_memory_limit: None,
                shared: false,
                display_limit: Vec::new(),
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            }))
            .expect("start reply");
        assert!(reply.ok);
        assert_eq!(cli_capped.vram_cap_bytes(), Some(12 * gib));
        assert_eq!(cli_capped.vram_budget_bytes(), 12 * gib);

        let reply2 = cli_capped
            .handle_command(Command::Start(executor_api::Start {
                devices: "0".into(),
                application: "fibo_2:app".into(),
                package_interface: PathBuf::new(),
                import_only: false,
                call_interfaces: Vec::new(),
                constructions: Vec::new(),
                memo: None,
                gpu_memory_limit: Some(8 * gib),
                shared: false,
                display_limit: Vec::new(),
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            }))
            .expect("start reply");
        assert!(reply2.ok);
        assert_eq!(cli_capped.vram_cap_bytes(), Some(8 * gib));
        assert_eq!(cli_capped.vram_budget_bytes(), 8 * gib);
    }

    #[test]
    fn canvas_image_entrypoint_defaults_turbo_true_and_selects_bound_dit_and_vae() {
        // 1. All 5 Canvas UI `image` entrypoints with `turbo` default = true in builtin JSONs
        //    must default `params.turbo = true` when omitted, and honor explicit `turbo = false`.
        for (family, variant) in [
            (ModelFamily::Fibo2, "fibo-2-dev"),
            (ModelFamily::Krea2, "krea-2"),
            (ModelFamily::Flux3Klein, "flux-3-klein-base"),
            (ModelFamily::QwenImage2, "qwen-image-2.1"),
            (ModelFamily::Flux2, "flux-2-dev"),
        ] {
            let p_default = parse_generation_params(&json!({}), "image", family, variant).unwrap();
            assert!(
                p_default.turbo,
                "{family:?} `image` entrypoint must default turbo=true"
            );
            let p_false =
                parse_generation_params(&json!({"turbo": false}), "image", family, variant)
                    .unwrap();
            assert!(
                !p_false.turbo,
                "{family:?} `image` entrypoint must honor explicit turbo=false"
            );
        }

        // 2. When `Load.models` binds both `image.models.full` (first alphabetically!) and
        //    `image.models.model`, `select_active_dit_and_vae` must pick the bound slot matching
        //    `turbo` AND its embedded `vae` (never touching an unbound sibling slot).
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("store")).unwrap();
        let make_ckpt = |tag: &[u8], with_vae: bool| -> Arc<Checkpoint> {
            use tensorfs::format::{
                Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata,
                Tensor as TfsTensor,
            };
            let obj = store.put_bytes(tag).unwrap();
            let mut comps = vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("test", "1", "DiT"),
                config: Config::default(),
                tensors: vec![TfsTensor {
                    key: "w".into(),
                    dtype: Dtype::BF16,
                    shape: vec![1],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 2,
                    }),
                }],
                assets: BTreeMap::new(),
                ..Default::default()
            }];
            if with_vae {
                comps.push(Component {
                    name: "vae".into(),
                    class: ClassRef::new("test", "1", "VAE"),
                    config: Config::default(),
                    tensors: vec![],
                    assets: BTreeMap::new(),
                    ..Default::default()
                });
            }
            let header = Header::new(vec![obj], None, comps, Metadata::new()).unwrap();
            let href = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&href.sha256).unwrap())
        };

        let full_ck = make_ckpt(b"full-weights-bytes", true);
        let model_ck = make_ckpt(b"turbo-model-bytes!", true);
        let explicit_vae_ck = make_ckpt(b"explicit-vae-bytes", true);

        let mut slots = BTreeMap::new();
        slots.insert(
            "image.models.full".into(),
            LoadedSlot {
                slot_name: "image.models.full".into(),
                checkpoint: Arc::clone(&full_ck),
                snapshot_path: None,
                store_path: None,
            },
        );
        slots.insert(
            "image.models.model".into(),
            LoadedSlot {
                slot_name: "image.models.model".into(),
                checkpoint: Arc::clone(&model_ck),
                snapshot_path: None,
                store_path: None,
            },
        );

        let mut loaded = LoadedConstruction {
            application: String::new(),
            package_interface: None,
            model: ResolvedModel::Dit(Box::new(fibo_2::Fibo2Model::dev())),
            dit_plan: None,
            primary_checkpoint: Arc::clone(&full_ck),
            vae_checkpoint: Some(Arc::clone(&full_ck)),
            vae_explicit: false,
            audio_vae_checkpoint: None,
            pdd8_checkpoint: None,
            regenerate_lora_checkpoint: None,
            connectors_checkpoint: None,
            text_connector_checkpoint: None,
            flash_vsr_checkpoint: None,
            latent_upsampler_checkpoint: None,
            vocoder_checkpoint: None,
            text_encoder_binding: None,
            text_encoder_weights_fingerprint: None,
            upsampler_binding: None,
            edit_upsampler_binding: None,
            expander_binding: None,
            magic_prompt_lora_binding: None,
            tokenizer: None,
            tokenizer_2: None,
            slots,
            store_root: None,
            warm_level: None,
            warm_runner: Arc::new(ConstructionWarmCache::new()),
            face_identity_bindings: Default::default(),
        };

        let mut invoke_turbo = executor_api::Invoke {
            tensorfs: None,
            max_output_bytes: 0,
            request_id: "req-turbo".into(),
            construction: "c1".into(),
            entrypoint: "image".into(),
            spool: dir.path().to_path_buf(),
            deadline_s: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            bits: 0,
            inputs: BTreeMap::new(),
            trees: BTreeMap::new(),
            sources: BTreeMap::new(),
            unbound: BTreeMap::from([(
                "image.models.full".into(),
                ("unbound".into(), "not needed for turbo".into()),
            )]),
            weights: BTreeMap::new(),
            destination: String::new(),
            actor: String::new(),
            operation: String::new(),
            family: String::new(),
            display_limit: Vec::new(),
            scratch: None,
            store: None,
            target_devices: Vec::new(),
        };
        let (dit_t, vae_t) = select_active_dit_and_vae(&loaded, &invoke_turbo, true);
        assert_eq!(dit_t.id().sha256, model_ck.id().sha256);
        assert_eq!(vae_t.unwrap().id().sha256, model_ck.id().sha256);

        // Switching to `turbo = false` with `image.models.model` unbound picks `image.models.full`.
        invoke_turbo.unbound.clear();
        invoke_turbo.unbound.insert(
            "image.models.model".into(),
            ("unbound".into(), "not needed for full".into()),
        );
        let (dit_f, vae_f) = select_active_dit_and_vae(&loaded, &invoke_turbo, false);
        assert_eq!(dit_f.id().sha256, full_ck.id().sha256);
        assert_eq!(vae_f.unwrap().id().sha256, full_ck.id().sha256);

        // When an explicit `image.models.vae` slot is bound (like Krea 2 / Qwen-Image 2.1), keep it.
        loaded.vae_explicit = true;
        loaded.vae_checkpoint = Some(Arc::clone(&explicit_vae_ck));
        loaded.slots.insert(
            "image.models.vae".into(),
            LoadedSlot {
                slot_name: "image.models.vae".into(),
                checkpoint: Arc::clone(&explicit_vae_ck),
                snapshot_path: None,
                store_path: None,
            },
        );
        let (_, vae_exp) = select_active_dit_and_vae(&loaded, &invoke_turbo, false);
        assert_eq!(vae_exp.unwrap().id().sha256, explicit_vae_ck.id().sha256);
    }

    #[test]
    fn open_binding_checkpoint_missing_header_reports_slot_model_and_object_hash() {
        let dir = tempfile::tempdir().unwrap();
        let _store = Store::open(dir.path()).unwrap();
        let missing_sha = "3764057e9d42925dcc58097f7e564fadc5fbb1c7123ad92d097a4e310092b93a";
        let binding = executor_api::Binding {
            model: "briaai/fibo-2-dev".into(),
            model_parameter_name: "full".into(),
            store: dir.path().to_string_lossy().into_owned(),
            snapshot: format!("sha256:{missing_sha}"),
            ..Default::default()
        };
        let err = open_binding_checkpoint(&binding, "full", None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("slot \"full\""), "{err}");
        assert!(err.contains("briaai/fibo-2-dev"), "{err}");
        assert!(err.contains(missing_sha), "{err}");
        assert!(err.contains("not downloaded locally"), "{err}");
        assert!(!err.contains("invalid configuration"), "{err}");
    }

    #[test]
    fn invoke_error_categorizes_oom_text_encoder_media_and_missing_weights() {
        let t0 = Instant::now();

        let oom_frame = invoke_error_to_frame(
            map_strassen_invoke_err(Error::OutOfMemory("cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY (CUresult 2)".into())),
            "req-1".into(),
            "fibo-2-dev",
            46,
            0,
            t0,
        )
        .unwrap();
        let oom_out = oom_frame.outcome.unwrap();
        assert_eq!(oom_out.code, "device_out_of_memory");
        assert!(oom_out.message.contains("GPU out of memory"), "{}", oom_out.message);
        assert!(!oom_out.message.contains("invalid configuration"), "{}", oom_out.message);

        let te_frame = invoke_error_to_frame(
            map_strassen_invoke_err(Error::TextEncoder("cozy-llama Load: failed to prepare text encoder metadata/tokenizer".into())),
            "req-2".into(),
            "fibo-2-dev",
            46,
            0,
            t0,
        )
        .unwrap();
        assert_eq!(te_frame.outcome.unwrap().code, "text_encoder_failed");

        let media_frame = invoke_error_to_frame(
            map_strassen_invoke_err(Error::Media("input RGB image file not found: /tmp/missing.png".into())),
            "req-3".into(),
            "fibo-2-dev",
            46,
            0,
            t0,
        )
        .unwrap();
        assert_eq!(media_frame.outcome.unwrap().code, "media_failed");

        let miss_frame = invoke_error_to_frame(
            map_strassen_invoke_err(Error::Weights("missing weight chunk for component \"transformer\" (not downloaded locally)".into())),
            "req-4".into(),
            "fibo-2-dev",
            46,
            0,
            t0,
        )
        .unwrap();
        assert_eq!(miss_frame.outcome.unwrap().code, "missing_weights");
    }

    #[test]
    fn sticky_cuda_fault_maps_to_cuda_context_poisoned_and_preserves_non_sticky_oom() {
        let t0 = Instant::now();

        // 1. Sticky CUDA driver fault via `map_strassen_invoke_err` -> `cuda_context_poisoned` +
        //    `quiescent == false` + non-empty `poisoned` + verbatim detail preserved!
        let illegal_detail =
            "cuStreamSynchronize failed: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700) — GPU illegal memory access";
        let frame = invoke_error_to_frame(
            map_strassen_invoke_err(Error::Kernel(illegal_detail.into())),
            "req-cuda-700".into(),
            "flux-2-dev",
            56,
            0,
            t0,
        )
        .unwrap();
        assert!(!frame.quiescent, "sticky CUDA fault must clear quiescent");
        assert!(
            frame.poisoned.contains(illegal_detail),
            "poisoned field must preserve verbatim detail: {}",
            frame.poisoned
        );
        let outcome = frame.outcome.expect("outcome present");
        assert_eq!(outcome.code, CUDA_CONTEXT_POISONED_CODE);
        assert!(
            outcome.message.contains(illegal_detail),
            "outcome.message must preserve verbatim detail: {}",
            outcome.message
        );

        // 2. Direct `InvokeError::ExecutionFailed` carrying an Xid / CUDA_ERROR_LAUNCH_FAILED also
        //    classifies as `cuda_context_poisoned`.
        let xid_frame = invoke_error_to_frame(
            InvokeError::ExecutionFailed("NVRM: Xid (PCI:0000:01:00): 31, pid=4242".into()),
            "req-xid-31".into(),
            "minimax-h3",
            32,
            0,
            t0,
        )
        .unwrap();
        assert!(!xid_frame.quiescent);
        assert!(!xid_frame.poisoned.is_empty());
        let xid_out = xid_frame.outcome.expect("xid outcome");
        assert_eq!(xid_out.code, CUDA_CONTEXT_POISONED_CODE);
        assert!(xid_out.message.contains("Xid (PCI:0000:01:00): 31"));

        // 3. OOM (`CUDA_ERROR_OUT_OF_MEMORY`) is NOT a sticky context fault -> stays quiescent!
        let oom_frame = invoke_error_to_frame(
            map_strassen_invoke_err(Error::OutOfMemory(
                "cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY (CUresult 2)".into(),
            )),
            "req-oom".into(),
            "flux-2-dev",
            56,
            0,
            t0,
        )
        .unwrap();
        assert!(oom_frame.quiescent, "OOM must remain quiescent (non-sticky)");
        assert!(oom_frame.poisoned.is_empty());
        assert_eq!(oom_frame.outcome.unwrap().code, "device_out_of_memory");

        // 4. Separate `cozy-llama` sidecar error does NOT poison cozy-runtime's CUDA context.
        let te_frame = invoke_error_to_frame(
            map_strassen_invoke_err(Error::TextEncoder(
                "cozy-llama sidecar failed: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)".into(),
            )),
            "req-te".into(),
            "flux-2-dev",
            56,
            0,
            t0,
        )
        .unwrap();
        assert!(te_frame.quiescent);
        assert!(te_frame.poisoned.is_empty());
        assert_eq!(te_frame.outcome.unwrap().code, "text_encoder_failed");

        // 5. Innocent non-CUDA errors with digits / "oxide" do NOT trigger poisoning.
        let plain_frame = invoke_error_to_frame(
            InvokeError::ExecutionFailed("iron oxide width=700 seed=999".into()),
            "req-plain".into(),
            "flux-2-dev",
            56,
            0,
            t0,
        )
        .unwrap();
        assert!(plain_frame.quiescent);
        assert!(plain_frame.poisoned.is_empty());
        assert_eq!(plain_frame.outcome.unwrap().code, "execution_failed");
    }

    #[test]
    fn poisoned_session_refuses_further_commands_and_exits_serve_stream_after_flushing() {
        let mut session = ExecutorSession::new(ServerConfig::default());
        assert!(!session.is_cuda_poisoned());
        let reason = "cuLaunchKernel failed: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)";
        session.poison_cuda_context(reason);
        assert!(session.is_cuda_poisoned());

        // Sibling lane sharing the same `NodeDaemonState` also observes the process-wide poison!
        let mut sibling = ExecutorSession::new_in_daemon(
            ServerConfig::default(),
            session.node_state(),
            2,
            Some("cuda:1".into()),
        );
        assert!(sibling.is_cuda_poisoned());
        let open_lane_reply = sibling
            .handle_command(Command::OpenLane(executor_api::OpenLane {
                lane_id: "lane-1".into(),
                devices: "1".into(),
                socket: PathBuf::from("/tmp/nonexistent.sock"),
            }))
            .expect("open_lane reply");
        assert!(!open_lane_reply.ok);
        assert!(!open_lane_reply.quiescent);
        assert_eq!(open_lane_reply.code, CUDA_CONTEXT_POISONED_CODE);
        assert!(open_lane_reply.poisoned.contains(reason));

        // `Start` and `Load` must also refuse immediately on a poisoned session.
        let start_reply = sibling
            .handle_command(Command::Start(executor_api::Start {
                devices: "1".into(),
                ..executor_api::Start::default()
            }))
            .expect("start reply");
        assert!(!start_reply.ok);
        assert!(!start_reply.quiescent);
        assert_eq!(start_reply.code, CUDA_CONTEXT_POISONED_CODE);

        let load_reply = sibling
            .handle_command(Command::Load(Box::new(executor_api::Load {
                construction: "c0".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "1".into(),
                models: Vec::new(),
                attention_pin: String::new(),
            })))
            .expect("load reply");
        assert!(!load_reply.ok);
        assert!(!load_reply.quiescent);
        assert_eq!(load_reply.code, CUDA_CONTEXT_POISONED_CODE);

        // Feed TWO commands (`PrepareRequest` then `Hello`) into `serve_stream`: the poisoned
        // session must flush the `cuda_context_poisoned` refusal for the first command and exit
        // immediately WITHOUT processing the second command!
        let mut input_wire = Vec::new();
        write_frame(
            &mut input_wire,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-after-poison",
                "construction": "c0",
                "entrypoint": "image",
                "payload": {}
            }),
        )
        .unwrap();
        write_frame(&mut input_wire, &json!({ "cmd": "hello" })).unwrap();

        let mut reader = io::Cursor::new(input_wire);
        let mut output_wire = Vec::new();
        serve_stream(&mut reader, &mut output_wire, &mut session).expect("serve_stream clean exit");

        let mut out_cursor = io::Cursor::new(output_wire);
        let first_raw = read_frame(&mut out_cursor)
            .unwrap()
            .expect("first refusal frame flushed");
        let first: Frame = serde_json::from_slice(&first_raw).unwrap();
        assert_eq!(first.reply, "prepare_request");
        assert_eq!(first.request_id, "req-after-poison");
        assert!(!first.ok);
        assert!(!first.quiescent);
        assert_eq!(first.code, CUDA_CONTEXT_POISONED_CODE);
        assert!(first.poisoned.contains(reason));
        assert!(
            read_frame(&mut out_cursor).unwrap().is_none(),
            "poisoned worker must exit immediately after flushing reply without serving subsequent commands"
        );
    }

    #[test]
    fn shared_llm_donor_remains_armed_across_map_ram_and_unloads_detached_daemon_on_reclaim() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        let sock = dir.path().join("shared-donor-reclaim.ipc");
        let listener = platform::ipc::LocalListener::bind(&sock).unwrap();
        let map_ram_seen = Arc::new(AtomicBool::new(false));
        let map_ram_srv = Arc::clone(&map_ram_seen);

        // Multi-connection mock shared `cozy-llama` server: serves initial client, then accepts
        // the on-demand donor reconnect after `Map(Level::Ram)` dropped the first socket.
        let srv = std::thread::spawn(move || {
            let own = platform::process::Birth::own()
                .and_then(|b| platform::process::Exact::open(&b))
                .unwrap()
                .unwrap();
            for _ in 0..2 {
                let mut stream = listener.accept_unless(&own).unwrap().unwrap();
                while let Some(raw) = executor_api::read_frame(&mut stream).unwrap() {
                    match Command::decode(&raw).unwrap() {
                        Command::Hello => {
                            executor_api::write_frame(
                                &mut stream,
                                &json!({"reply": "hello", "ok": true, "pid": std::process::id()}),
                            )
                            .unwrap();
                        }
                        Command::Start(_) => {
                            executor_api::write_frame(
                                &mut stream,
                                &json!({"reply": "start", "ok": true}),
                            )
                            .unwrap();
                        }
                        Command::Map(map) => {
                            if map.level == Level::Ram && map.construction == "*" {
                                map_ram_srv.store(true, Ordering::Release);
                            }
                            executor_api::write_frame(
                                &mut stream,
                                &json!({"reply": "map", "ok": true, "unloaded": 1}),
                            )
                            .unwrap();
                        }
                        _ => {}
                    }
                }
            }
        });

        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(session.handle_command(sample_start_command()).unwrap().ok);
        assert!(
            session
                .handle_command(sample_load_command(&header_path))
                .unwrap()
                .ok
        );
        assert!(
            session
                .handle_command(Command::Map(Map {
                    construction: "c1".into(),
                    level: Level::Gpu,
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );

        let client = crate::llm_client::CozyLlamaClient::connect(&LlmClientConfig {
            endpoint: Some(sock.clone()),
            auto_spawn: false,
            ..LlmClientConfig::default()
        })
        .unwrap();
        assert!(client.is_shared_daemon());
        assert_eq!(client.endpoint_path(), Some(sock.as_path()));
        session.llm_client_cache.set(Some(client));

        // Demote to host RAM: closes idle IPC socket, yet MUST keep shared-daemon descriptor armed!
        assert!(
            session
                .handle_command(Command::Map(Map {
                    construction: "c1".into(),
                    level: Level::Ram,
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );
        assert!(session.llm_client_cache.is_none());
        let (ep, pid) = session
            .llm_client_cache
            .shared_daemon_target()
            .expect("shared-daemon donor descriptor must stay armed across Map(Level::Ram)");
        assert_eq!(ep, sock);
        assert_eq!(pid, std::process::id());

        // Cooperative VRAM reclaim for a non-LLM peer (e.g. SDXL/BiRefNet) reconnects on demand
        // and sends synchronous `Map(Level::Ram, "*")` to unload the shared daemon's LLM weights.
        assert!(SharedLlmClientCache::unload_detached_shared_daemon(
            &session.llm_client_cache.shared_daemon,
            "cuda:0",
        ));
        assert!(
            map_ram_seen.load(Ordering::Acquire),
            "detached shared daemon must receive Map(Level::Ram, \"*\") on VRAM reclaim"
        );
        srv.join().unwrap();
    }

    #[test]
    fn unified_session_loads_and_invokes_multiple_distinct_apps_and_families_concurrently() {
        let dir = tempfile::tempdir().expect("tempdir");
        let flux_header = dir.path().join("flux2.cozytensors");
        fs::write(&flux_header, build_synthetic_flux2_header_cbor()).unwrap();
        let sdxl_header = dir.path().join("sdxl.cozytensors");
        fs::write(&sdxl_header, build_synthetic_sdxl_header_cbor()).unwrap();

        // Distinct per-app package interface files with different result schemas (`image` vs `images`).
        let flux_iface = dir.path().join("iface-flux2.json");
        fs::write(
            &flux_iface,
            serde_json::to_vec(&json!({
                "entrypoints": [{
                    "name": "generate",
                    "result": { "fields": [{ "name": "image", "type": { "asset": "image/png" } }] }
                }]
            }))
            .unwrap(),
        )
        .unwrap();
        let sdxl_iface = dir.path().join("iface-sdxl.json");
        fs::write(
            &sdxl_iface,
            serde_json::to_vec(&json!({
                "entrypoints": [{
                    "name": "generate",
                    "result": { "fields": [{ "name": "images", "type": { "list": { "asset": "image/png" } } }] }
                }]
            }))
            .unwrap(),
        )
        .unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        let hello = session.handle_command(Command::Hello).unwrap();
        assert_eq!(hello.hello.prewarms, 1);

        // Start unified session initially with flux-2's application.
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "0".into(),
                    application: "flux-2".into(),
                    package_interface: flux_iface.clone(),
                    import_only: false,
                    call_interfaces: Vec::new(),
                    constructions: Vec::new(),
                    memo: None,
                    gpu_memory_limit: None,
                    shared: false,
                    display_limit: Vec::new(),
                    display_pace: None,
                    dev: false,
                    wasm_module: None,
                    wasm_sha256: None,
                }))
                .unwrap()
                .ok
        );

        // Load two distinct ModelFamily / application constructions into the SAME ExecutorSession!
        let load_flux = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "c-flux2".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "0".into(),
                models: vec![Binding {
                    application: "flux-2".into(),
                    package_interface: flux_iface.display().to_string(),
                    model_parameter_name: "model".into(),
                    snapshot: flux_header.display().to_string(),
                    ..Binding::default()
                }],
                attention_pin: String::new(),
            })))
            .unwrap();
        assert!(load_flux.ok, "{load_flux:?}");

        let load_sdxl = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "c-sdxl".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "0".into(),
                models: vec![Binding {
                    application: "sdxl".into(),
                    package_interface: sdxl_iface.display().to_string(),
                    model_parameter_name: "model".into(),
                    snapshot: sdxl_header.display().to_string(),
                    ..Binding::default()
                }],
                attention_pin: String::new(),
            })))
            .unwrap();
        assert!(load_sdxl.ok, "{load_sdxl:?}");
        assert_eq!(session.loaded_construction_count(), 2);

        // Verify per-construction application & package_interface stayed isolated inside 1 process!
        assert_eq!(session.constructions["c-flux2"].application, "flux-2");
        assert_eq!(session.constructions["c-sdxl"].application, "sdxl");
        assert_eq!(
            ExecutorSession::resolve_output_schema_for(
                session.constructions["c-flux2"].package_interface.as_ref(),
                "generate"
            ),
            OutputSchema::Single("image".into())
        );
        assert_eq!(
            ExecutorSession::resolve_output_schema_for(
                session.constructions["c-sdxl"].package_interface.as_ref(),
                "generate"
            ),
            OutputSchema::List("images".into())
        );

        // Prepare & Invoke BOTH families inside the same unified process.
        for (req_id, construction, expected_output_id) in [
            ("req-flux", "c-flux2", "image"),
            ("req-sdxl", "c-sdxl", "images[0]"),
        ] {
            let prep = session
                .handle_command(Command::PrepareRequest(PrepareRequest {
                    request_id: req_id.into(),
                    construction: construction.into(),
                    entrypoint: "generate".into(),
                    payload: executor_api::Json(json!({
                        "prompt": "test unified runtime",
                        "width": 64,
                        "height": 64,
                        "steps": 1,
                        "seed": 7,
                    })),
                    attention_kernel: String::new(),
                    bits: 16,
                    input_metadata: BTreeMap::new(),
                }))
                .unwrap();
            assert!(prep.ok, "{construction} prepare failed: {prep:?}");

            let spool = dir.path().join(format!("spool-{req_id}"));
            let inv = session
                .handle_command(Command::Invoke(Box::new(Invoke {
                    tensorfs: None,
                    max_output_bytes: 64 * 1024 * 1024,
                    request_id: req_id.into(),
                    construction: construction.into(),
                    entrypoint: "generate".into(),
                    spool,
                    deadline_s: None,
                    attention_kernel: String::new(),
                    attention_capture: String::new(),
                    bits: 16,
                    inputs: BTreeMap::new(),
                    trees: BTreeMap::new(),
                    sources: BTreeMap::new(),
                    unbound: BTreeMap::new(),
                    weights: BTreeMap::new(),
                    destination: String::new(),
                    actor: String::new(),
                    operation: String::new(),
                    family: String::new(),
                    display_limit: Vec::new(),
                    scratch: None,
                    store: None,
                    target_devices: Vec::new(),
                })))
                .unwrap();
            assert!(inv.ok, "{construction} invoke failed: {inv:?}");
            assert_eq!(inv.outcome.as_ref().unwrap().terminal, "succeeded");
            assert_eq!(
                inv.outputs.first().map(|o| o.output_id.as_str()),
                Some(expected_output_id),
                "{construction} must resolve its own per-construction output schema"
            );
        }

        // In `cpu_smoke_mode: true`, `Invoke` leaves `warm_level == None`; calling `Map(Level::Ram)`
        // on a cold construction must keep `warm_level == None` rather than falsely marking a
        // never-loaded construction as warm in host RAM (`#4630`).
        assert!(
            session
                .handle_command(Command::Map(Map {
                    construction: "c-flux2".into(),
                    level: Level::Ram,
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );
        assert_eq!(session.constructions["c-flux2"].warm_level, None);

        // Warm both constructions to Gpu, then demote c-flux2 to Ram while keeping c-sdxl at Gpu,
        // and Release c-flux2 cleanly.
        for name in ["c-flux2", "c-sdxl"] {
            assert!(
                session
                    .handle_command(Command::Map(Map {
                        construction: name.into(),
                        level: Level::Gpu,
                        ..Default::default()
                    }))
                    .unwrap()
                    .ok
            );
        }
        assert!(
            session
                .handle_command(Command::Map(Map {
                    construction: "c-flux2".into(),
                    level: Level::Ram,
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );
        assert_eq!(
            session.constructions["c-flux2"].warm_level,
            Some(Level::Ram)
        );
        assert_eq!(session.constructions["c-sdxl"].warm_level, Some(Level::Gpu));

        assert!(
            session
                .handle_command(Command::Release(Release {
                    constructions: vec!["c-flux2".into()],
                }))
                .is_none()
        );
        assert_eq!(session.loaded_construction_count(), 1);
        assert!(session.constructions.contains_key("c-sdxl"));
    }

    #[test]
    fn out_of_band_prewarm_resolves_model_and_cancels_cleanly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let flux_header = dir.path().join("prewarm-flux2.cozytensors");
        fs::write(&flux_header, build_synthetic_flux2_header_cbor()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "0".into(),
                    application: "flux-2".into(),
                    package_interface: PathBuf::new(),
                    import_only: false,
                    call_interfaces: Vec::new(),
                    constructions: Vec::new(),
                    memo: None,
                    gpu_memory_limit: None,
                    shared: false,
                    display_limit: Vec::new(),
                    display_pace: None,
                    dev: false,
                    wasm_module: None,
                    wasm_sha256: None,
                }))
                .unwrap()
                .ok
        );

        let coord = session.prewarm_coordinator();
        assert!(
            session
                .handle_command(Command::Prewarm(Box::new(executor_api::Prewarm {
                    construction: "c-next-model".into(),
                    models: vec![Binding {
                        application: "flux-2".into(),
                        model_parameter_name: "model".into(),
                        snapshot: flux_header.display().to_string(),
                        ..Binding::default()
                    }],
                    level: Level::Ram,
                    vram_margin_bytes: 2 * 1024 * 1024 * 1024,
                })))
                .is_none()
        );

        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.is_resolved("c-next-model") && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            coord.is_resolved("c-next-model"),
            "background prewarm must resolve Model B asynchronously off the active thread"
        );

        // Sending empty Prewarm cancels cleanly, clears retained slabs, and Release frees state.
        assert!(
            session
                .handle_command(Command::Prewarm(Box::new(executor_api::Prewarm::default())))
                .is_none()
        );
        coord.wait_idle();
        assert_eq!(
            coord.retained_count(),
            0,
            "explicit empty Prewarm cancel must immediately drop retained prewarm slabs"
        );
        assert_eq!(
            coord.worker_spawn_count(),
            1,
            "BackgroundPrewarmCoordinator must serialize work onto one dedicated worker thread"
        );
        assert!(
            session
                .handle_command(Command::Release(Release {
                    constructions: vec!["c-next-model".into()],
                }))
                .is_none()
        );
        assert_eq!(coord.retained_count(), 0);
        assert!(!coord.is_resolved("c-next-model"));
        let _ = coord.cancel_count();
    }

    #[test]
    fn llm_sidecar_vram_donor_reports_reclaimable_during_non_llm_invoke_and_after_te_finishes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sock = dir.path().join("shared-llama-donor.sock");
        let listener = LocalListener::bind(&sock).expect("bind mock shared cozy-llama");
        let srv = std::thread::spawn(move || {
            let own = platform::process::Birth::own()
                .and_then(|b| platform::process::Exact::open(&b))
                .unwrap()
                .unwrap();
            let mut stream = listener.accept_unless(&own).unwrap().unwrap();
            while let Some(raw) = executor_api::read_frame(&mut stream).unwrap() {
                match Command::decode(&raw).unwrap() {
                    Command::Hello => {
                        write_frame(
                            &mut stream,
                            &json!({
                                "reply": "hello",
                                "ok": true,
                                "pid": std::process::id(),
                            }),
                        )
                        .unwrap();
                    }
                    Command::Start(_) => {
                        write_frame(&mut stream, &json!({ "reply": "start", "ok": true }))
                            .unwrap();
                    }
                    _ => {
                        write_frame(&mut stream, &json!({ "reply": "ok", "ok": true })).unwrap();
                    }
                }
            }
        });

        let sdxl_header = dir.path().join("donor-sdxl.cozytensors");
        fs::write(&sdxl_header, build_synthetic_sdxl_header_cbor()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "0".into(),
                    application: "sdxl".into(),
                    package_interface: PathBuf::new(),
                    import_only: false,
                    call_interfaces: Vec::new(),
                    constructions: Vec::new(),
                    memo: None,
                    gpu_memory_limit: None,
                    shared: false,
                    display_limit: Vec::new(),
                    display_pace: None,
                    dev: false,
                    wasm_module: None,
                    wasm_sha256: None,
                }))
                .unwrap()
                .ok
        );
        assert!(
            session
                .handle_command(Command::Load(Box::new(Load {
                    construction: "c-sdxl".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: "0".into(),
                    models: vec![Binding {
                        application: "sdxl".into(),
                        model_parameter_name: "model".into(),
                        snapshot: sdxl_header.display().to_string(),
                        ..Binding::default()
                    }],
                    attention_pin: String::new(),
                })))
                .unwrap()
                .ok
        );

        // Populate `llm_client_cache` with a live shared `cozy-llama` client (as left warm by an
        // earlier LLM-backed model in the same unified `cozy-runtime` process).
        let client = CozyLlamaClient::connect(&LlmClientConfig {
            endpoint: Some(sock.clone()),
            auto_spawn: false,
            ..LlmClientConfig::default()
        })
        .unwrap();
        session.llm_client_cache.set(Some(client));

        let donor = make_llm_vram_donor(&session.llm_client_cache, 0);
        const SIMULATED_LLM_VRAM: u64 = 12 * 1024 * 1024 * 1024;

        // 1. During an active TE checkout (`with_checked_out`), donor MUST report 0 idle bytes.
        session.llm_client_cache.with_checked_out(|_| {
            assert_eq!(
                donor.holdings_with_probe(|_| Some(SIMULATED_LLM_VRAM)),
                (SIMULATED_LLM_VRAM, 0),
                "in-flight text encoding must protect cozy-llama VRAM from reclaim"
            );
        });
        // 2. Immediately after the TE RPC returns (before DiT denoising / weight loading!),
        //    donor MUST report full reclaimable VRAM (`idle == held`).
        assert_eq!(
            donor.holdings_with_probe(|_| Some(SIMULATED_LLM_VRAM)),
            (SIMULATED_LLM_VRAM, SIMULATED_LLM_VRAM),
            "post-TE phase must immediately expose cozy-llama VRAM as reclaimable"
        );

        // 3. During a non-LLM `on_invoke` (SDXL), a concurrent observer writer checks
        //    `donor.holdings_with_probe(...)` on every progress frame: `in_flight` must NEVER be
        //    set and donor MUST continuously report full reclaimable VRAM!
        struct DonorObservingWriter {
            donor: Arc<LlmSidecarVramDonor>,
            saw_write: bool,
            min_idle_seen: u64,
        }
        impl Write for DonorObservingWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                let (held, idle) = self
                    .donor
                    .holdings_with_probe(|_| Some(SIMULATED_LLM_VRAM));
                assert_eq!(
                    (held, idle),
                    (SIMULATED_LLM_VRAM, SIMULATED_LLM_VRAM),
                    "non-LLM on_invoke must NOT block LlmSidecarVramDonor reclaim"
                );
                self.saw_write = true;
                self.min_idle_seen = self.min_idle_seen.min(idle);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut observer = DonorObservingWriter {
            donor: Arc::clone(&donor),
            saw_write: false,
            min_idle_seen: u64::MAX,
        };
        let spool = dir.path().join("spool-sdxl-donor");
        let inv = session
            .handle_command_with_writer(
                Command::Invoke(Box::new(Invoke {
                    tensorfs: None,
                    max_output_bytes: 64 * 1024 * 1024,
                    request_id: "req-sdxl-donor".into(),
                    construction: "c-sdxl".into(),
                    entrypoint: "generate".into(),
                    spool,
                    deadline_s: None,
                    attention_kernel: String::new(),
                    attention_capture: String::new(),
                    bits: 16,
                    inputs: BTreeMap::new(),
                    trees: BTreeMap::new(),
                    sources: BTreeMap::new(),
                    unbound: BTreeMap::new(),
                    weights: BTreeMap::new(),
                    destination: String::new(),
                    actor: String::new(),
                    operation: String::new(),
                    family: String::new(),
                    display_limit: Vec::new(),
                    scratch: None,
                    store: None,
                    target_devices: Vec::new(),
                })),
                &mut observer,
            )
            .unwrap()
            .unwrap();
        assert!(inv.ok, "{inv:?}");
        assert!(observer.saw_write, "SDXL invoke must emit progress frames");
        assert_eq!(observer.min_idle_seen, SIMULATED_LLM_VRAM);

        drop(session);
        srv.join().unwrap();
    }

    #[test]
    fn te_prewarm_headroom_enforces_vram_budget_and_actual_te_size_and_never_evicts_loaded_te() {
        let gib = 1u64 << 30;
        // 12 GiB TE + 2 GiB KV + 2 GiB margin = 16 GiB required.
        // Plenty of raw free VRAM (32 GiB of 80 GiB) and uncapped budget -> allowed.
        assert!(te_prewarm_headroom_allows(32 * gib, 80 * gib, 0, 12 * gib, 2 * gib));
        // Actual TE size (24 GiB + 4 GiB = 28 GiB) exceeds raw free VRAM (20 GiB) -> refused!
        assert!(!te_prewarm_headroom_allows(20 * gib, 80 * gib, 0, 24 * gib, 2 * gib));
        // Raw free VRAM fits (32 GiB >= 16 GiB), BUT explicit `vram_budget_bytes` (56 GiB) is
        // exceeded because `used = 48 GiB`, `48 + 16 = 64 > 56` -> refused!
        assert!(!te_prewarm_headroom_allows(32 * gib, 80 * gib, 56 * gib, 12 * gib, 2 * gib));
        // Explicit budget allows (`used = 30 GiB`, `30 + 16 = 46 <= 56`) -> allowed!
        assert!(te_prewarm_headroom_allows(50 * gib, 80 * gib, 56 * gib, 12 * gib, 2 * gib));
        // Zero TE size or zero total VRAM -> refused!
        assert!(!te_prewarm_headroom_allows(50 * gib, 80 * gib, 0, 0, 2 * gib));

        // Non-spawning probe returns false cleanly when no shared daemon is listening.
        let dir = tempfile::tempdir().expect("tempdir");
        let missing_sock = dir.path().join("nonexistent-llama.sock");
        let cache = SharedLlmClientCache::new();
        let cfg = LlmClientConfig {
            endpoint: Some(missing_sock),
            auto_spawn: true,
            shared_daemon: true,
            ..LlmClientConfig::default()
        };
        assert!(!cache.try_prewarm_existing_shared(&cfg));

        // When `in_flight` is active, Stage 3 MUST skip without touching the socket!
        let sock = dir.path().join("busy-llama.sock");
        let listener = LocalListener::bind(&sock).expect("bind");
        let accept_count = Arc::new(AtomicU32::new(0));
        let accept_count_srv = Arc::clone(&accept_count);
        let srv = std::thread::spawn(move || {
            let own = platform::process::Birth::own()
                .and_then(|b| platform::process::Exact::open(&b))
                .unwrap()
                .unwrap();
            if let Ok(Some(mut stream)) = listener.accept_unless(&own) {
                accept_count_srv.fetch_add(1, Ordering::AcqRel);
                while let Ok(Some(raw)) = executor_api::read_frame(&mut stream) {
                    let reply = match Command::decode(&raw).unwrap() {
                        Command::Hello => json!({ "reply": "hello", "ok": true, "pid": std::process::id() }),
                        Command::Start(_) => json!({ "reply": "start", "ok": true }),
                        Command::Load(_) => json!({ "reply": "load", "ok": true }),
                        _ => json!({ "reply": "ok", "ok": true }),
                    };
                    if write_frame(&mut stream, &reply).is_err() {
                        break;
                    }
                }
            }
        });

        let live_cfg = LlmClientConfig {
            endpoint: Some(sock.clone()),
            auto_spawn: false,
            shared_daemon: true,
            construction: "te-model-b".into(),
            ..LlmClientConfig::default()
        };
        cache.with_checked_out(|_| {
            assert!(
                !cache.try_prewarm_existing_shared(&live_cfg),
                "Stage 3 TE prewarm must skip while any TE RPC is in_flight"
            );
        });
        assert_eq!(accept_count.load(Ordering::Acquire), 0);

        // When idle and no different loaded TE is cached, non-spawning prewarm connects cleanly!
        assert!(cache.try_prewarm_existing_shared(&live_cfg));
        assert_eq!(accept_count.load(Ordering::Acquire), 1);
        assert!(cache.is_some());

        drop(cache.take());
        srv.join().unwrap();
    }

    #[test]
    fn prewarm_clears_retained_on_map_ram_host_budget_and_invoke_exit() {
        let dir = tempfile::tempdir().expect("tempdir");
        let flux_header = dir.path().join("prewarm-retain-flux2.cozytensors");
        fs::write(&flux_header, build_synthetic_flux2_header_cbor()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            host_ram_budget_bytes: Some(0),
            ..ServerConfig::default()
        });
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "0".into(),
                    application: "flux-2".into(),
                    package_interface: PathBuf::new(),
                    import_only: false,
                    call_interfaces: Vec::new(),
                    constructions: Vec::new(),
                    memo: None,
                    gpu_memory_limit: None,
                    shared: false,
                    display_limit: Vec::new(),
                    display_pace: None,
                    dev: false,
                    wasm_module: None,
                    wasm_sha256: None,
                }))
                .unwrap()
                .ok
        );
        assert!(
            session
                .handle_command(Command::Load(Box::new(Load {
                    construction: "c-flux".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: "0".into(),
                    models: vec![Binding {
                        application: "flux-2".into(),
                        model_parameter_name: "model".into(),
                        snapshot: flux_header.display().to_string(),
                        ..Binding::default()
                    }],
                    attention_pin: String::new(),
                })))
                .unwrap()
                .ok
        );

        let coord = session.prewarm_coordinator();
        let insert_dummy_retained = |name: &str| {
            let mut state = coord.state.lock().unwrap();
            state.retained.insert(
                name.to_owned(),
                PrewarmedConstruction {
                    host: None,
                    #[cfg(feature = "cuda")]
                    gpu: None,
                },
            );
            state.completed_constructions.insert(name.to_owned());
        };

        // 1. `Map(Level::Ram)` must clear retained prewarm slabs for that construction.
        insert_dummy_retained("c-flux");
        assert_eq!(coord.retained_count(), 1);
        assert!(
            session
                .handle_command(Command::Map(Map {
                    construction: "c-flux".into(),
                    level: Level::Ram,
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );
        assert_eq!(coord.retained_count(), 0);

        // 2. `enforce_host_ram_budget()` under pressure (budget=0) must drop retained prewarm slabs.
        insert_dummy_retained("c-other");
        assert_eq!(coord.retained_count(), 1);
        let _ = session.enforce_host_ram_budget();
        assert_eq!(coord.retained_count(), 0);

        // 3. `on_invoke` must release `&invoke.construction` from `state.retained` on exit.
        insert_dummy_retained("c-flux");
        assert_eq!(coord.retained_count(), 1);
        let spool = dir.path().join("spool-prewarm-release");
        let inv = session
            .handle_command(Command::Invoke(Box::new(Invoke {
                tensorfs: None,
                max_output_bytes: 64 * 1024 * 1024,
                request_id: "req-prewarm-release".into(),
                construction: "c-flux".into(),
                entrypoint: "generate".into(),
                spool,
                deadline_s: None,
                attention_kernel: String::new(),
                attention_capture: String::new(),
                bits: 16,
                inputs: BTreeMap::new(),
                trees: BTreeMap::new(),
                sources: BTreeMap::new(),
                unbound: BTreeMap::new(),
                weights: BTreeMap::new(),
                destination: String::new(),
                actor: String::new(),
                operation: String::new(),
                family: String::new(),
                display_limit: Vec::new(),
                scratch: None,
                store: None,
                target_devices: Vec::new(),
            })))
            .unwrap();
        assert!(inv.ok, "{inv:?}");
        assert_eq!(
            coord.retained_count(),
            0,
            "on_invoke must release retained prewarm slabs for invoke.construction on exit"
        );
    }

    #[test]
    fn apply_attention_kernel_pin_routes_profile_and_backend_without_clobbering() {
        let mut p1 = json!({"prompt": "fox"});
        ExecutorSession::apply_attention_kernel_pin(&mut p1, "profile=fast");
        assert_eq!(p1["profile"], "fast");
        assert!(p1.get("attention_backend").is_none());

        // Explicit payload field takes precedence over CLI pin.
        let mut p2 = json!({"profile": "quality"});
        ExecutorSession::apply_attention_kernel_pin(&mut p2, "profile=aggressive");
        assert_eq!(p2["profile"], "quality");

        // Bare backend pin and scoped backend pin set `attention_backend`.
        let mut p3 = Value::Null;
        ExecutorSession::apply_attention_kernel_pin(&mut p3, "sol");
        assert_eq!(p3["attention_backend"], "sol");

        let mut p4 = json!({});
        ExecutorSession::apply_attention_kernel_pin(&mut p4, "transformer=int8");
        assert_eq!(p4["attention_backend"], "int8");
    }

    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    #[test]
    fn metal_dispatch_discovers_metallib_and_reports_unsupported_families_honestly() {
        let dir = tempfile::tempdir().unwrap();
        let metallib = dir
            .path()
            .join(strassen::internal::metal_ffi::DEFAULT_METALLIB_FILENAME);
        fs::write(&metallib, b"MTLBtest").unwrap();

        let (dev_file, path_file) = probe_metal_runtime_ready(Some(&metallib));
        assert_eq!(dev_file, 0);
        assert_eq!(path_file, metallib);

        let (dev_dir, path_dir) = probe_metal_runtime_ready(Some(dir.path()));
        assert_eq!(dev_dir, 0);
        assert_eq!(path_dir, metallib);

        match unsupported_on_metal_err(ModelFamily::QwenImage2) {
            InvokeError::ExecutionFailed(msg) => {
                assert!(msg.contains("QwenImage2"), "got: {msg}");
                assert!(
                    msg.contains("is not yet enabled on the Metal backend (supported: sdxl, flux-2)"),
                    "got: {msg}"
                );
            }
            _ => panic!("expected ExecutionFailed"),
        }
    }

    #[test]
    fn refusal_replies_always_echo_request_id_for_prepare_map_and_invoke() {
        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });

        let prep_reply = session
            .handle_command(make_test_prepare(
                "req-prep-42",
                "missing-construction",
                "image",
                json!({}),
            ))
            .expect("prepare_request reply");
        assert_eq!(prep_reply.reply, "prepare_request");
        assert!(!prep_reply.ok);
        assert_eq!(prep_reply.code, "unknown_construction");
        assert_eq!(prep_reply.request_id, "req-prep-42");

        let map_reply = session
            .handle_command(Command::Map(executor_api::Map {
                construction: "missing-construction".into(),
                level: executor_api::Level::Gpu,
                request_id: "req-map-42".into(),
                ..executor_api::Map::default()
            }))
            .expect("map reply");
        assert_eq!(map_reply.reply, "map");
        assert!(!map_reply.ok);
        assert_eq!(map_reply.code, "unknown_construction");
        assert_eq!(map_reply.request_id, "req-map-42");

        let invoke_reply = session
            .handle_command(make_test_invoke(
                "req-inv-42",
                "missing-construction",
                "image",
                PathBuf::from("/tmp"),
            ))
            .expect("invoke reply");
        assert_eq!(invoke_reply.reply, "invoke");
        assert!(!invoke_reply.ok);
        assert_eq!(invoke_reply.code, "unknown_construction");
        assert_eq!(invoke_reply.request_id, "req-inv-42");
    }

    #[test]
    fn vram_pressure_eviction_demotes_lru_siblings_uniformly_from_verified_peak() {
        let gib = 1024u64 * 1024 * 1024;
        // 80 GB H100 scenario: 4 idle siblings hold ~52 GiB leaving 28 GiB free,
        // and incoming `minimax-h3-image` has verified peak 30 GiB (24 GiB weights + 6 GiB
        // activations/VAE) -> safety headroom = 10% (3 GiB) -> required = 33 GiB.
        let required = required_vram_headroom_bytes(30 * gib, 24 * gib, false, 80 * gib);
        assert_eq!(required, 33 * gib);

        // 24 GB RTX 4090 scenario uses the exact same formula (zero GPU-size magic gates):
        // small model (7 GiB verified peak) gets 2 GiB min safety headroom -> 9 GiB required.
        assert_eq!(
            required_vram_headroom_bytes(7 * gib, 6 * gib, false, 24 * gib),
            9 * gib
        );
        // Huge 120 GiB model on 192 GiB B200 gets capped 8 GiB safety headroom -> 128 GiB required.
        assert_eq!(
            required_vram_headroom_bytes(120 * gib, 110 * gib, false, 192 * gib),
            128 * gib
        );

        let siblings = vec![
            SiblingVramCandidate {
                name: "krea2".into(),
                last_used_seq: 40,
                residency: Some(WarmResidency::Gpu),
                warm_level: Some(Level::Gpu),
            },
            SiblingVramCandidate {
                name: "sdxl".into(),
                last_used_seq: 10,
                residency: Some(WarmResidency::Gpu),
                warm_level: Some(Level::Gpu),
            },
            SiblingVramCandidate {
                name: "qwen2".into(),
                last_used_seq: 30,
                residency: Some(WarmResidency::Gpu),
                warm_level: Some(Level::Gpu),
            },
            SiblingVramCandidate {
                name: "flux2".into(),
                last_used_seq: 20,
                residency: Some(WarmResidency::Gpu),
                warm_level: Some(Level::Gpu),
            },
        ];

        let plan = plan_vram_pressure_evictions(28 * gib, required, &siblings, true, true, false);
        // Stage 1 must demote strictly oldest-used-first: sdxl (10) -> flux2 (20) -> qwen2 (30) -> krea2 (40).
        assert_eq!(
            &plan[..4],
            &[
                VramEvictionAction::DemoteSiblingToRam("sdxl".into()),
                VramEvictionAction::DemoteSiblingToRam("flux2".into()),
                VramEvictionAction::DemoteSiblingToRam("qwen2".into()),
                VramEvictionAction::DemoteSiblingToRam("krea2".into()),
            ]
        );

        // Execute with live free VRAM re-check: demoting `sdxl` frees 7 GiB (28 -> 35 GiB >= 33 GiB),
        // so execution stops immediately after 1 demotion and keeps flux2/qwen2/krea2 hot on GPU!
        let simulated_free = std::cell::Cell::new(28 * gib);
        let mut executed = Vec::new();
        let count = execute_vram_pressure_plan(
            required,
            required,
            &plan,
            || Some(simulated_free.get()),
            |action| {
                executed.push(action.clone());
                if matches!(action, VramEvictionAction::DemoteSiblingToRam(n) if n == "sdxl") {
                    simulated_free.set(simulated_free.get() + 7 * gib);
                    return true;
                }
                false
            },
        );
        assert_eq!(count, 1);
        assert_eq!(
            executed,
            vec![VramEvictionAction::DemoteSiblingToRam("sdxl".into())]
        );
    }

    #[test]
    fn vram_pressure_eviction_escalates_to_llm_shared_vae_and_hard_evict_in_lru_order() {
        let gib = 1024u64 * 1024 * 1024;
        // Video model with 40 GiB verified peak (30 GiB weights + 10 GiB activations) -> +4 GiB safety = 44 GiB.
        let required = required_vram_headroom_bytes(40 * gib, 30 * gib, false, 80 * gib);
        assert_eq!(required, 44 * gib);

        let siblings = vec![
            SiblingVramCandidate {
                name: "newer-gpu".into(),
                last_used_seq: 25,
                residency: Some(WarmResidency::Gpu),
                warm_level: Some(Level::Gpu),
            },
            SiblingVramCandidate {
                name: "oldest-ram".into(),
                last_used_seq: 5,
                residency: Some(WarmResidency::HostRam),
                warm_level: Some(Level::Ram),
            },
            SiblingVramCandidate {
                name: "older-gpu".into(),
                last_used_seq: 15,
                residency: Some(WarmResidency::Gpu),
                warm_level: Some(Level::Gpu),
            },
        ];

        // Pure HostRam sibling (`oldest-ram`) holds 0 GPU VRAM and must NOT appear in the GPU plan!
        let plan = plan_vram_pressure_evictions(12 * gib, required, &siblings, true, true, false);
        assert_eq!(
            plan,
            vec![
                VramEvictionAction::DemoteSiblingToRam("older-gpu".into()),
                VramEvictionAction::DemoteSiblingToRam("newer-gpu".into()),
                VramEvictionAction::ReclaimIdleLlm,
                VramEvictionAction::ClearSharedFlux2Vae,
                VramEvictionAction::HardEvictSibling("older-gpu".into()),
                VramEvictionAction::HardEvictSibling("newer-gpu".into()),
            ]
        );

        // Simulate demotions freeing nothing (sticky non-varena buffers), LLM freeing 16 GiB,
        // shared VAE freeing 1 GiB, and hard-evicting `older-gpu` freeing 16 GiB
        // (total 12 + 16 + 1 + 16 = 45 GiB >= 44 GiB -> stops before touching `newer-gpu`!).
        let free = std::cell::Cell::new(12 * gib);
        let mut applied = Vec::new();
        let count = execute_vram_pressure_plan(
            required,
            required,
            &plan,
            || Some(free.get()),
            |action| {
                applied.push(action.clone());
                match action {
                    VramEvictionAction::ReclaimIdleLlm => {
                        free.set(free.get() + 16 * gib);
                        false
                    }
                    VramEvictionAction::ClearSharedFlux2Vae => {
                        free.set(free.get() + 1 * gib);
                        true
                    }
                    VramEvictionAction::HardEvictSibling(n) if n == "older-gpu" => {
                        free.set(free.get() + 16 * gib);
                        true
                    }
                    VramEvictionAction::DemoteSiblingToRam(_) => true,
                    _ => false,
                }
            },
        );
        assert_eq!(count, 5);
        assert_eq!(
            applied.last(),
            Some(&VramEvictionAction::HardEvictSibling("older-gpu".into()))
        );
    }

    #[test]
    fn vram_pressure_eviction_noop_when_headroom_met_and_upgrades_when_reclaim_invalidates_warm_incoming() {
        let gib = 1024u64 * 1024 * 1024;
        // Warm `incoming` on an 80 GiB GPU: 24 GiB `varena` weights, 28 GiB verified peak ->
        // dynamic activations (4 GiB) + safety (2.8 GiB) = 6.8 GiB initial required;
        // full required if `reclaim_idle` unmaps `incoming`'s weights = 28 + 2.8 = 30.8 GiB.
        let verified_peak = 28 * gib;
        let weight_bytes = 24 * gib;
        let initial_req =
            required_vram_headroom_bytes(verified_peak, weight_bytes, true, 80 * gib);
        let full_req =
            required_vram_headroom_bytes(verified_peak, weight_bytes, false, 80 * gib);
        assert_eq!(initial_req, 4 * gib + verified_peak / 10);
        assert_eq!(full_req, verified_peak + verified_peak / 10);

        let siblings = vec![SiblingVramCandidate {
            name: "sticky".into(),
            last_used_seq: 1,
            residency: Some(WarmResidency::Gpu),
            warm_level: Some(Level::Gpu),
        }];
        // Plenty of free VRAM -> noop.
        assert!(
            plan_vram_pressure_evictions(12 * gib, initial_req, &siblings, true, true, true)
                .is_empty()
        );

        // Tight free VRAM (4 GiB < 6.8 GiB) with `incoming` already on GPU:
        // Non-destructive `ReclaimIdleLlm` + `ClearSharedFlux2Vae` MUST run BEFORE device-wide
        // `DemoteSiblingToRam("sticky")`.
        let plan =
            plan_vram_pressure_evictions(4 * gib, initial_req, &siblings, true, false, true);
        assert_eq!(
            plan,
            vec![
                VramEvictionAction::ReclaimIdleLlm,
                VramEvictionAction::DemoteSiblingToRam("sticky".into()),
                VramEvictionAction::HardEvictSibling("sticky".into()),
            ]
        );

        // Trace:
        // - Start at 4 GiB free (incoming 24 GiB varena + sticky 30 GiB non-varena + LLM 2 GiB).
        // - Step 1 (`ReclaimIdleLlm`): frees 2 GiB -> 6 GiB (< 6.8 GiB), returns `false` (incoming still resident).
        // - Step 2 (`DemoteSiblingToRam("sticky")`): device-wide `reclaim_idle` unmaps incoming's OWN
        //   24 GiB varena pages (sticky keeps its 30 GiB!) -> free jumps to 30 GiB, returns `true`!
        // - Target headroom MUST immediately upgrade from 6.8 GiB to 30.8 GiB so Step 3
        //   (`HardEvictSibling("sticky")`) runs instead of stopping prematurely at 30 GiB!
        let free = std::cell::Cell::new(4 * gib);
        let mut executed = Vec::new();
        let count = execute_vram_pressure_plan(
            initial_req,
            full_req,
            &plan,
            || Some(free.get()),
            |action| {
                executed.push(action.clone());
                match action {
                    VramEvictionAction::ReclaimIdleLlm => {
                        free.set(free.get() + 2 * gib);
                        false
                    }
                    VramEvictionAction::DemoteSiblingToRam(_) => {
                        // Device-wide `reclaim_idle` evicted incoming's 24 GiB varena pages; sticky kept 30 GiB.
                        free.set(free.get() + 24 * gib);
                        true
                    }
                    VramEvictionAction::HardEvictSibling(_) => {
                        free.set(free.get() + 30 * gib);
                        true
                    }
                    VramEvictionAction::ClearSharedFlux2Vae => false,
                }
            },
        );
        assert_eq!(count, 3);
        assert_eq!(
            executed,
            vec![
                VramEvictionAction::ReclaimIdleLlm,
                VramEvictionAction::DemoteSiblingToRam("sticky".into()),
                VramEvictionAction::HardEvictSibling("sticky".into()),
            ]
        );
    }

    #[test]
    fn minimax_h3_active_variant_name_reports_ref2va_trunk_on_invoke_errors() {
        use minimax_h3::MinimaxH3Variant;

        assert_eq!(
            minimax_h3_active_variant_name("minimax-h3-fl2va", MinimaxH3Variant::Ref2va),
            "minimax-h3-ref2va"
        );
        assert_eq!(
            minimax_h3_active_variant_name("minimax-h3-ref2va", MinimaxH3Variant::Fl2va),
            "minimax-h3-fl2va"
        );
        assert_eq!(
            minimax_h3_active_variant_name("minimax-h3-custom-30l-h40", MinimaxH3Variant::Custom),
            "minimax-h3-custom-30l-h40"
        );

        let active = minimax_h3_active_variant_name("minimax-h3-fl2va", MinimaxH3Variant::Ref2va);
        let frame = invoke_error_to_frame(
            InvokeError::ExecutionFailed("missing transformer_ref chunk".into()),
            "req-ref2va".into(),
            &active,
            30,
            0,
            Instant::now(),
        )
        .unwrap();
        let outcome = frame.outcome.expect("outcome frame");
        assert!(
            outcome.message.contains("minimax-h3-ref2va")
                && !outcome.message.contains("minimax-h3-fl2va"),
            "Ref2va invoke error must report active trunk, got: {}",
            outcome.message
        );
    }

    #[test]
    fn vram_pressure_eviction_respects_streaming_verified_peak_caps_to_total_vram_and_spares_host_ram_siblings() {
        let gib = 1024u64 * 1024 * 1024;
        // 30 GiB streaming model whose `verify_schedule` peak on a 24 GiB GPU is 18 GiB:
        // Must use 18 GiB (NOT override with 30 GiB!) -> 18 + 2 = 20 GiB required.
        let streaming_req = required_vram_headroom_bytes(18 * gib, 30 * gib, false, 24 * gib);
        assert_eq!(streaming_req, 20 * gib);

        // When already resident on GPU in streaming mode (`weight_bytes > model_peak`),
        // `resident_weights = min(30, 18) = 18` -> dynamic + safety = 2 GiB (never underflows or explodes).
        let streaming_warm_req = required_vram_headroom_bytes(18 * gib, 30 * gib, true, 24 * gib);
        assert_eq!(streaming_warm_req, 2 * gib);

        // 22 GiB streaming peak on 24 GiB GPU: raw = 22 + 2.2 = 24.2 GiB -> capped at 24 - 1 = 23 GiB!
        let capped_req = required_vram_headroom_bytes(22 * gib, 30 * gib, false, 24 * gib);
        assert_eq!(capped_req, 23 * gib);

        // Pure HostRam siblings hold 0 GPU VRAM and must NOT be hard-evicted when GPU VRAM is tight.
        let siblings = vec![
            SiblingVramCandidate {
                name: "warm-in-ram-a".into(),
                last_used_seq: 1,
                residency: Some(WarmResidency::HostRam),
                warm_level: Some(Level::Ram),
            },
            SiblingVramCandidate {
                name: "warm-in-ram-b".into(),
                last_used_seq: 2,
                residency: Some(WarmResidency::HostRam),
                warm_level: Some(Level::Ram),
            },
            SiblingVramCandidate {
                name: "gpu-sibling".into(),
                last_used_seq: 3,
                residency: Some(WarmResidency::Gpu),
                warm_level: Some(Level::Gpu),
            },
        ];
        let plan =
            plan_vram_pressure_evictions(10 * gib, streaming_req, &siblings, false, false, false);
        assert_eq!(
            plan,
            vec![
                VramEvictionAction::DemoteSiblingToRam("gpu-sibling".into()),
                VramEvictionAction::HardEvictSibling("gpu-sibling".into()),
            ]
        );
    }

    #[test]
    fn phase2_review_regressions_capacity_alignment_post_te_upgrade_and_multi_gpu_attribution() {
        let gib = 1024u64 * 1024 * 1024;

        // Post-TE headroom ALWAYS arms the full un-discounted `full_required` (even when
        // `invalidated_incoming == false`) because TE allocation can evict `varena` pages during
        // prompt encoding; `should_reclaim_te_after_encode` handles live `incoming_live_vmm_bytes`
        // + capacity coexistence checks.
        assert_eq!(
            effective_post_te_headroom_bytes(6 * gib, 30 * gib, false),
            30 * gib
        );
        assert_eq!(
            effective_post_te_headroom_bytes(6 * gib, 30 * gib, true),
            30 * gib
        );

        // Finding #6: multi-GPU construction & LLM attribution never smear GPU 0 onto GPU 1.
        assert_eq!(construction_target_devices(&[0, 0], Some(1), &[0, 1]), vec![0]);
        assert_eq!(construction_target_devices(&[0, 1], Some(0), &[0, 1]), vec![0, 1]);
        assert_eq!(construction_target_devices(&[], Some(1), &[0, 1]), vec![1]);
        assert_eq!(construction_target_devices(&[], None, &[0, 1]), vec![0]);
        assert_eq!(resolve_llm_target_device(Some(1), 0, &[0, 1]), Some(1));
        assert_eq!(resolve_llm_target_device(None, 0, &[0, 1]), Some(0));
        assert_eq!(resolve_llm_target_device(Some(-1), -1, &[0, 1]), Some(0));

        // Finding #7: `--vram-gib` cap aligns `GpuDeviceContext` capacity with `required_vram_headroom_bytes`.
        let capped = effective_gpu_capacity_bytes(80 * gib, Some(24 * gib), 24 * gib);
        assert_eq!(capped, 24 * gib);
        let req = required_vram_headroom_bytes(26 * gib, 20 * gib, false, capped);
        assert_eq!(req, 23 * gib, "required headroom must cap to effective 24 GiB - 1 GiB driver overhead");
        let uncapped = effective_gpu_capacity_bytes(80 * gib, None, 24 * gib);
        assert_eq!(uncapped, 80 * gib);
    }

    #[test]
    fn tiny_invoke_uses_lean_vram_headroom_and_preserves_warm_offloaded_te() {
        let mib = 1024u64 * 1024;
        let gib = 1024 * mib;

        // 512 MiB BiRefNet needs 512 MiB + 256 MiB safety = 768 MiB (not 2.5 GiB!).
        let birefnet_req = required_vram_headroom_bytes(512 * mib, 450 * mib, false, 80 * gib);
        assert_eq!(birefnet_req, 768 * mib);

        // 1.5 GiB small model gets capped 512 MiB safety -> 2.0 GiB required.
        let small_req = required_vram_headroom_bytes(1536 * mib, 1200 * mib, false, 80 * gib);
        assert_eq!(small_req, 2 * gib);

        // Single-GPU BiRefNet on 80 GiB GPU holding 34 GiB warm TE (45 GiB free) preserves warm TE!
        assert!(can_preserve_opportunistic_te_for_invoke(
            false,
            512 * mib,
            450 * mib,
            false,
            Some(45 * gib),
            80 * gib,
        ));

        // Single-GPU 50 GiB DiT with only 45 GiB free must eagerly reclaim the 34 GiB warm TE.
        assert!(!can_preserve_opportunistic_te_for_invoke(
            false,
            50 * gib,
            42 * gib,
            false,
            Some(45 * gib),
            80 * gib,
        ));

        // Multi-GPU gang ALWAYS eagerly reclaims regardless of free VRAM.
        assert!(!can_preserve_opportunistic_te_for_invoke(
            true,
            512 * mib,
            450 * mib,
            false,
            Some(45 * gib),
            80 * gib,
        ));

        // Unknown live free VRAM or unknown cold model footprint conservatively reclaims.
        assert!(!can_preserve_opportunistic_te_for_invoke(
            false,
            512 * mib,
            450 * mib,
            false,
            None,
            80 * gib,
        ));
        assert!(!can_preserve_opportunistic_te_for_invoke(
            false,
            0,
            0,
            false,
            Some(45 * gib),
            80 * gib,
        ));
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn enforce_host_ram_budget_excluding_protects_incoming_runner_and_prewarm_slabs() {
        use crate::warm_cache::WarmRunnerKey;

        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2-exclude.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        let load_cmd = |name: &str| {
            Command::Load(Box::new(Load {
                construction: name.into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    model_class: "Flux2Transformer2DModel".into(),
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
            }))
        };

        let mut probe = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(probe.handle_command(sample_start_command()).unwrap().ok);
        assert!(probe.handle_command(load_cmd("incoming")).unwrap().ok);
        let one_size = probe
            .constructions
            .get("incoming")
            .unwrap()
            .estimated_host_ram_bytes()
            .max(1);

        // Host-RAM budget fits only 1 model; both `incoming` (older seq) and `sibling` (newer seq)
        // are in HostRam.
        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            host_ram_budget_bytes: Some(one_size),
            ..ServerConfig::default()
        });
        assert!(session.handle_command(sample_start_command()).unwrap().ok);
        assert!(session.handle_command(load_cmd("incoming")).unwrap().ok);
        assert!(session.handle_command(load_cmd("sibling")).unwrap().ok);

        let key = WarmRunnerKey::new(
            ModelFamily::Flux2,
            0,
            24 * 1024 * 1024 * 1024,
            "prim-sha",
            "vae-sha",
            strassen::adapter::QuantPolicy::auto(),
        );
        session
            .constructions
            .get("incoming")
            .unwrap()
            .warm_runner
            .insert(key.clone(), ());
        session
            .constructions
            .get("incoming")
            .unwrap()
            .demote_warm_runner_to_ram(false);
        // Demote `sibling` AFTER `incoming` so `incoming` has a strictly older `last_used_seq`!
        session
            .constructions
            .get("sibling")
            .unwrap()
            .warm_runner
            .insert(key, ());
        session
            .constructions
            .get("sibling")
            .unwrap()
            .demote_warm_runner_to_ram(false);

        let coord = session.prewarm_coordinator();
        {
            let mut state = coord.state.lock().unwrap();
            for name in ["incoming", "other"] {
                state.retained.insert(
                    name.to_owned(),
                    PrewarmedConstruction {
                        host: None,
                    },
                );
                state.completed_constructions.insert(name.to_owned());
            }
        }
        assert_eq!(coord.retained_count(), 2);

        let evicted = session.enforce_host_ram_budget_excluding(Some("incoming"));
        assert_eq!(evicted, 1);
        assert_eq!(
            session
                .constructions
                .get("incoming")
                .unwrap()
                .warm_runner
                .residency(),
            Some(WarmResidency::HostRam),
            "excluded incoming construction must NOT be evicted even with an older last_used_seq"
        );
        assert_eq!(
            session
                .constructions
                .get("sibling")
                .unwrap()
                .warm_runner
                .residency(),
            None,
            "non-excluded sibling must be evicted to satisfy host-RAM budget"
        );
        assert_eq!(
            coord.retained_count(),
            1,
            "incoming's retained prewarm slab must survive while other slabs are dropped"
        );
        assert!(
            coord
                .state
                .lock()
                .unwrap()
                .retained
                .contains_key("incoming")
        );
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn enforce_host_ram_budget_subtracts_freed_pinned_and_preserves_warm_runners() {
        use crate::warm_cache::WarmRunnerKey;

        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2-pinned-trim.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        let load_cmd = |name: &str| {
            Command::Load(Box::new(Load {
                construction: name.into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    model_class: "Flux2Transformer2DModel".into(),
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
            }))
        };

        let mut probe = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(probe.handle_command(sample_start_command()).unwrap().ok);
        assert!(probe.handle_command(load_cmd("incoming")).unwrap().ok);
        let one_size = probe
            .constructions
            .get("incoming")
            .unwrap()
            .estimated_host_ram_bytes()
            .max(1);

        // Budget fits 1 model; both `incoming` and `sibling` are in HostRam (`retained == 2 * one_size`).
        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            host_ram_budget_bytes: Some(one_size),
            ..ServerConfig::default()
        });
        assert!(session.handle_command(sample_start_command()).unwrap().ok);
        assert!(session.handle_command(load_cmd("incoming")).unwrap().ok);
        assert!(session.handle_command(load_cmd("sibling")).unwrap().ok);

        let key = WarmRunnerKey::new(
            ModelFamily::Flux2,
            0,
            24 * 1024 * 1024 * 1024,
            "prim-sha",
            "vae-sha",
            strassen::adapter::QuantPolicy::auto(),
        );
        for name in ["incoming", "sibling"] {
            let loaded = session.constructions.get(name).unwrap();
            loaded.warm_runner.insert(key.clone(), ());
            loaded.demote_warm_runner_to_ram(false);
        }

        // Register two pinned slabs in the global registry:
        // - `incoming`'s checkpoint-SHA-tagged slab (MUST stay protected!)
        // - a sibling checkpoint's slab sized `one_size` (evicting it brings
        //   `retained - freed_pinned <= budget`, preserving BOTH warm runners!)
        let incoming_sha = session
            .constructions
            .get("incoming")
            .unwrap()
            .primary_checkpoint
            .id()
            .sha256
            .clone();
        let slab_bytes = usize::try_from(one_size).unwrap();
        let local_budget = strassen::internal::weights::GlobalPinnedHostBudget::with_limit(slab_bytes * 4);
        let slot_incoming = Arc::new(strassen::internal::weights::EvictablePinnedSlot::new(
            strassen::internal::weights::direct_pinned_owner_tag(&incoming_sha, "transformer", "denoise"),
            slab_bytes,
        ));
        let slot_other = Arc::new(strassen::internal::weights::EvictablePinnedSlot::new(
            strassen::internal::weights::direct_pinned_owner_tag(
                "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
                "transformer",
                "denoise",
            ),
            slab_bytes,
        ));
        strassen::internal::weights::global_pinned_slab_registry().register(
            Arc::downgrade(&slot_incoming)
                as std::sync::Weak<dyn strassen::internal::weights::EvictablePinnedEntry>,
        );
        strassen::internal::weights::global_pinned_slab_registry().register(
            Arc::downgrade(&slot_other)
                as std::sync::Weak<dyn strassen::internal::weights::EvictablePinnedEntry>,
        );
        slot_incoming.set(Arc::new(local_budget.try_reserve(slab_bytes).unwrap()));
        slot_other.set(Arc::new(local_budget.try_reserve(slab_bytes).unwrap()));

        let evicted = session.enforce_host_ram_budget_excluding(Some("incoming"));
        assert_eq!(
            evicted, 0,
            "evicting pinned slab must bring retained <= budget without evicting warm runners"
        );
        assert!(
            slot_incoming.is_present(),
            "incoming construction's checkpoint-SHA-tagged pinned slab must remain protected"
        );
        assert!(
            !slot_other.is_present(),
            "non-excluded pinned slab must be evicted first to relieve host-RAM pressure"
        );
        assert_eq!(
            session
                .constructions
                .get("sibling")
                .unwrap()
                .warm_runner
                .residency(),
            Some(WarmResidency::HostRam),
            "sibling warm runner must be preserved once pinned slab trim satisfies budget"
        );
    }

    #[test]
    fn start_shared_plumbs_into_session_shared_gpu() {
        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(!session.shared_gpu);

        let shared_reply = session.on_start(executor_api::Start {
            devices: "cuda:0,cuda:1".into(),
            application: "flux_2:app".into(),
            package_interface: PathBuf::new(),
            import_only: false,
            call_interfaces: vec![],
            constructions: vec![],
            memo: None,
            gpu_memory_limit: None,
            shared: true,
            display_limit: Vec::new(),
            display_pace: None,
            dev: false,
            wasm_module: None,
            wasm_sha256: None,
        });
        assert!(shared_reply.ok);
        assert!(session.shared_gpu);

        let exclusive_reply = session.on_start(executor_api::Start {
            devices: "cuda:0".into(),
            application: "flux_2:app".into(),
            package_interface: PathBuf::new(),
            import_only: false,
            call_interfaces: vec![],
            constructions: vec![],
            memo: None,
            gpu_memory_limit: None,
            shared: false,
            display_limit: Vec::new(),
            display_pace: None,
            dev: false,
            wasm_module: None,
            wasm_sha256: None,
        });
        assert!(exclusive_reply.ok);
        assert!(!session.shared_gpu);
    }

    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn varena_invoke_boundary_guard_dedups_multi_gpu_devices_and_marks_completed() {
        let mut guard = VarenaInvokeBoundaryGuard::begin(vec![0, 1, 0, 2, 1], "flux2:generate".into());
        assert_eq!(guard.devices, vec![0, 1, 2]);
        assert!(!guard.completed);
        guard.mark_completed();
        assert!(guard.completed);
        drop(guard);
    }

    #[test]
    fn select_minimax_h3_checkpoints_prefers_ref2va_override_slots_on_ref2va_trunk() {
        use minimax_h3::MinimaxH3Variant;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata,
            Tensor as TfsTensor,
        };

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("store")).unwrap();
        let make_ckpt = |tag: &[u8], comp_names: &[&str]| -> Arc<Checkpoint> {
            let obj = store.put_bytes(tag).unwrap();
            let comps = comp_names
                .iter()
                .map(|name| Component {
                    name: (*name).to_owned(),
                    class: ClassRef::new("test", "1", "Comp"),
                    config: Config::default(),
                    tensors: vec![TfsTensor {
                        key: "w".into(),
                        dtype: Dtype::BF16,
                        shape: vec![1],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: 2,
                        }),
                    }],
                    assets: BTreeMap::new(),
                    ..Default::default()
                })
                .collect();
            let header = Header::new(vec![obj], None, comps, Metadata::new()).unwrap();
            let href = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&href.sha256).unwrap())
        };

        let fl_base = make_ckpt(b"fl2va-base-ckpt!!", &["transformer", "vae", "audio_vae"]);
        let ref_base = make_ckpt(b"ref2va-base-ckpt!", &["transformer_ref", "vae", "audio_vae"]);
        let fl_turbo = make_ckpt(b"fl2va-turbo-lora!", &["fl2va_turbo"]);
        let ref_turbo = make_ckpt(b"ref2va-turbo-lora", &["ref2va_turbo"]);

        let mut slots = BTreeMap::new();
        for (name, ck) in [
            ("generate.models.base_model", &fl_base),
            ("generate.models.turbo_lora", &fl_turbo),
            ("generate.models.ref2va_segment_base_model", &ref_base),
            ("generate.models.ref2va_segment_turbo_lora", &ref_turbo),
        ] {
            slots.insert(
                name.to_owned(),
                LoadedSlot {
                    slot_name: name.to_owned(),
                    checkpoint: Arc::clone(ck),
                    snapshot_path: None,
                    store_path: None,
                },
            );
        }

        let loaded = LoadedConstruction {
            application: "h3:app".into(),
            package_interface: None,
            model: ResolvedModel::Dit(Box::new(minimax_h3::MinimaxH3Model::fl2va())),
            dit_plan: None,
            primary_checkpoint: Arc::clone(&fl_base),
            vae_checkpoint: Some(Arc::clone(&fl_base)),
            vae_explicit: false,
            audio_vae_checkpoint: Some(Arc::clone(&fl_base)),
            pdd8_checkpoint: Some(Arc::clone(&fl_turbo)),
            regenerate_lora_checkpoint: None,
            connectors_checkpoint: None,
            text_connector_checkpoint: None,
            flash_vsr_checkpoint: None,
            latent_upsampler_checkpoint: None,
            vocoder_checkpoint: None,
            text_encoder_binding: None,
            text_encoder_weights_fingerprint: None,
            upsampler_binding: None,
            edit_upsampler_binding: None,
            expander_binding: None,
            magic_prompt_lora_binding: None,
            tokenizer: None,
            tokenizer_2: None,
            slots,
            store_root: None,
            warm_level: None,
            warm_runner: Arc::new(ConstructionWarmCache::new()),
            face_identity_bindings: Default::default(),
        };

        let mut invoke = executor_api::Invoke {
            tensorfs: None,
            max_output_bytes: 0,
            request_id: "req-h3".into(),
            construction: "c-h3".into(),
            entrypoint: "generate".into(),
            spool: dir.path().to_path_buf(),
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
            display_limit: Vec::new(),
            scratch: None,
            store: None,
            target_devices: Vec::new(),
        };

        // 1. `Ref2va` selects `ref2va_segment_base_model` + `ref2va_segment_turbo_lora` and aligns
        //    implicit video/audio VAE checkpoints to the active ref2va base checkpoint.
        let ref_cks = select_minimax_h3_checkpoints(&loaded, &invoke, MinimaxH3Variant::Ref2va);
        assert_eq!(ref_cks.primary.as_ref().unwrap().id().sha256, ref_base.id().sha256);
        assert_eq!(ref_cks.video_vae.as_ref().unwrap().id().sha256, ref_base.id().sha256);
        assert_eq!(ref_cks.audio_vae.as_ref().unwrap().id().sha256, ref_base.id().sha256);
        assert_eq!(ref_cks.pdd8_checkpoint.as_ref().unwrap().id().sha256, ref_turbo.id().sha256);

        // 2. `Fl2va` continues to use `primary_checkpoint` + `pdd8_checkpoint`.
        let fl_cks = select_minimax_h3_checkpoints(&loaded, &invoke, MinimaxH3Variant::Fl2va);
        assert_eq!(fl_cks.primary.as_ref().unwrap().id().sha256, fl_base.id().sha256);
        assert_eq!(fl_cks.pdd8_checkpoint.as_ref().unwrap().id().sha256, fl_turbo.id().sha256);

        // 3. When `ref2va_segment_*` slots are unbound, `Ref2va` falls back cleanly to primary.
        invoke.unbound.insert(
            "ref2va_segment_base_model".into(),
            ("unbound".into(), "unbound".into()),
        );
        invoke.unbound.insert(
            "ref2va_segment_turbo_lora".into(),
            ("unbound".into(), "unbound".into()),
        );
        let fallback_cks =
            select_minimax_h3_checkpoints(&loaded, &invoke, MinimaxH3Variant::Ref2va);
        assert_eq!(fallback_cks.primary.as_ref().unwrap().id().sha256, fl_base.id().sha256);
        assert_eq!(fallback_cks.pdd8_checkpoint.as_ref().unwrap().id().sha256, fl_turbo.id().sha256);
    }

    #[test]
    fn e2e_serve_stream_split_owned_heals_absent_tokenizer_and_chunk_via_model_need() {
        use std::sync::atomic::AtomicUsize;
        use executor_api::Request;
        use tensorfs::format::{Body, ClassRef, Component, Dtype, Header, Location, ObjectRef, Tensor};

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        // Build a synthetic SDXL header whose `tokenizer/tokenizer.json` AND `unet` chunk are NOT
        // downloaded locally yet when `Command::Load` arrives.
        let base_hdr = Header::from_cbor(&build_synthetic_sdxl_header_cbor()).unwrap();
        let unet_chunk_bytes = vec![0x5Au8; 4096];
        let unet_chunk_ref = ObjectRef::of(&unet_chunk_bytes);
        let tok_json_bytes = serde_json::to_vec(&json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": { "<unk>": 0, "hello": 1, "world": 2 },
                "unk_token": "<unk>"
            }
        }))
        .unwrap();
        let tok_ref = ObjectRef::of(&tok_json_bytes);
        let mut tok_assets = BTreeMap::new();
        tok_assets.insert("tokenizer.json".into(), tok_ref.clone());

        let mut chunks = base_hdr.chunks.clone();
        let ref_chunk_idx = chunks.len() as u64;
        chunks.push(unet_chunk_ref.clone());

        let mut comps = base_hdr.components().to_vec();
        comps.push(Component {
            name: "transformer_ref".into(),
            class: ClassRef::new("diffusers", "0", "TransformerRef"),
            tensors: vec![Tensor {
                key: "block.0.weight".into(),
                dtype: Dtype::U8,
                shape: vec![4096],
                body: Body::Data(Location {
                    chunk: ref_chunk_idx,
                    offset: 0,
                    length: 4096,
                }),
            }],
            ..Default::default()
        });
        comps.push(Component {
            name: "tokenizer".into(),
            class: ClassRef::new("transformers", "5", "CLIPTokenizer"),
            tensors: vec![],
            assets: tok_assets,
            ..Default::default()
        });

        let header = Header::new(
            chunks,
            base_hdr.pipeline().cloned(),
            comps,
            BTreeMap::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();

        let (mut engine_stream, runtime_stream) = platform::ipc::pair().unwrap();
        let runtime_reader = runtime_stream.try_clone().unwrap();
        let loaded_tok_ok = Arc::new(AtomicBool::new(false));
        let loaded_chunk_ok = Arc::new(AtomicBool::new(false));
        let loaded_tok_ok_srv = Arc::clone(&loaded_tok_ok);
        let loaded_chunk_ok_srv = Arc::clone(&loaded_chunk_ok);

        let worker = std::thread::spawn(move || {
            let mut session = ExecutorSession::new(ServerConfig {
                cpu_smoke_mode: true,
                ..ServerConfig::default()
            });
            // Verify `serve_stream_split_owned` wires `ReadThrough` onto loaded checkpoints
            // during `Load` and keeps it active across the session.
            serve_stream_split_owned(runtime_reader, runtime_stream, &mut session).unwrap();
            let loaded = session
                .constructions
                .get("c-readthrough")
                .expect("construction loaded");
            loaded_tok_ok_srv.store(loaded.tokenizer.is_some(), Ordering::SeqCst);
            // Also verify `StrictOffline` restored after `serve_stream_split_owned` exits!
            assert!(
                loaded
                    .primary_checkpoint
                    .read("transformer_ref", "block.0.weight")
                    .unwrap_err()
                    .to_string()
                    .contains("absent")
            );
            loaded_chunk_ok_srv.store(true, Ordering::SeqCst);
        });

        // 1. Hello + Start
        write_frame(&mut engine_stream, &Command::Hello).unwrap();
        let _ = read_frame(&mut engine_stream).unwrap().unwrap();
        write_frame(
            &mut engine_stream,
            &Command::Start(Start {
                devices: String::new(),
                application: "sdxl".into(),
                package_interface: PathBuf::new(),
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
            }),
        )
        .unwrap();
        let _ = read_frame(&mut engine_stream).unwrap().unwrap();

        // 2. Load: `cozy-runtime::on_load` reads `tokenizer/tokenizer.json`, which is absent ->
        //    emits `Request::ModelNeed { manifest, components: ["tokenizer"], object }`!
        write_frame(
            &mut engine_stream,
            &Command::Load(Box::new(Load {
                tensorfs: None,
                actor: String::new(),
                construction: "c-readthrough".into(),
                devices: String::new(),
                models: vec![Binding {
                    store: dir.path().to_string_lossy().into_owned(),
                    snapshot: header_ref.id(),
                    model: "sdxl".into(),
                    ..Binding::default()
                }],
                attention_pin: String::new(),
            })),
        )
        .unwrap();

        let need_count = AtomicUsize::new(0);
        let load_reply = loop {
            let raw = read_frame(&mut engine_stream).unwrap().unwrap();
            let val: Value = serde_json::from_slice(&raw).unwrap();
            if val.get("event").and_then(Value::as_str) == Some("request") {
                let seq = val["seq"].as_u64().unwrap();
                let Request::ModelNeed(need) = Request::decode(val).unwrap() else {
                    panic!("expected Request::ModelNeed during Load");
                };
                assert_eq!(need.manifest, header_ref.sha256);
                assert_eq!(need.components, vec!["tokenizer".to_owned()]);
                assert_eq!(need.object, tok_ref.sha256);
                need_count.fetch_add(1, Ordering::SeqCst);
                store.put_bytes(&tok_json_bytes).unwrap();
                write_frame(&mut engine_stream, &Answer::ok(seq)).unwrap();
                continue;
            }
            break val;
        };

        assert_eq!(load_reply["reply"], "load");
        assert_eq!(load_reply["ok"], true);
        assert_eq!(
            need_count.load(Ordering::SeqCst),
            1,
            "Load must issue exactly 1 ModelNeed for missing tokenizer component"
        );

        drop(engine_stream);
        worker.join().unwrap();
        assert!(
            loaded_tok_ok.load(Ordering::SeqCst),
            "Tokenizer must be loaded transparently after ModelNeed read-through fetch"
        );
        assert!(loaded_chunk_ok.load(Ordering::SeqCst));
    }

    #[test]
    fn h3_plate_slot_requires_the_exact_bound_source_and_skips_unselected_headers() {
        use minimax_h3::plates::PlateMode;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let header = store
            .put_bytes(&build_synthetic_minimax_h3_header_cbor())
            .unwrap();
        let digest = format!("sha256:{}", header.sha256);
        let Command::Invoke(mut invoke) = make_test_invoke("edit-1", "h3", "edit", dir.path().into())
        else {
            unreachable!()
        };
        let resolve = |invoke: &Invoke, mode| {
            resolve_h3_plate_lora(
                invoke,
                &BTreeMap::new(),
                Some(dir.path()),
                mode,
                false,
                Arc::new(SwappableObjectFetcher::new()),
            )
        };
        let mode = Some(PlateMode::MotionTransfer);
        invoke
            .sources
            .insert("style_transfer".into(), digest.clone());
        assert!(resolve(&invoke, None).unwrap().is_none());
        let err = resolve(&invoke, mode)
            .err()
            .expect("missing mode must fail");
        assert!(err.to_string().contains("motion_transfer"));

        invoke
            .sources
            .insert("motion_transfer".into(), digest.clone());
        invoke
            .sources
            .insert("style_transfer".into(), "bad-other-header".into());
        let ck = resolve(&invoke, mode).unwrap().unwrap();
        assert_eq!(ck.id().sha256, header.sha256);
        invoke.unbound.insert(
            "motion_transfer".into(),
            ("blocked".into(), "missing grant".into()),
        );
        let err = resolve(&invoke, mode)
            .err()
            .expect("unbound mode must fail");
        assert!(err.to_string().contains("missing grant"));

        invoke.unbound.clear();
        invoke
            .sources
            .insert("edit.models.motion_transfer".into(), "0".repeat(64));
        assert!(resolve(&invoke, mode).is_err(), "conflicting bindings");
        invoke.sources.remove("motion_transfer");
        assert!(resolve(&invoke, mode).is_err(), "missing checkpoint");
        invoke
            .sources
            .insert("edit.models.motion_transfer".into(), digest);
        assert_eq!(
            resolve(&invoke, mode).unwrap().unwrap().id().sha256,
            header.sha256
        );
    }

    #[test]
    fn h3_plate_slot_normalizes_prefixed_and_whitespace_digests_and_allows_legacy_explicit_plate() {
        use minimax_h3::plates::PlateMode;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let header = store
            .put_bytes(&build_synthetic_minimax_h3_header_cbor())
            .unwrap();
        let prefixed = format!("sha256:{}", header.sha256);
        let padded = format!(" {} ", header.sha256);
        let Command::Invoke(mut invoke) = make_test_invoke("edit-2", "h3", "edit", dir.path().into())
        else {
            unreachable!()
        };
        let mode = Some(PlateMode::MotionTransfer);

        // Equivalent short & full bindings using `"sha256:<hex>"` vs `" <hex> "` must not conflict.
        invoke
            .sources
            .insert("motion_transfer".into(), prefixed);
        invoke
            .sources
            .insert("edit.models.motion_transfer".into(), padded);
        let ck = resolve_h3_plate_lora(
            &invoke,
            &BTreeMap::new(),
            Some(dir.path()),
            mode,
            false,
            Arc::new(SwappableObjectFetcher::new()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(ck.id().sha256, header.sha256);

        // Distinct digests still conflict even after normalization.
        invoke
            .sources
            .insert("edit.models.motion_transfer".into(), format!(" {} ", "0".repeat(64)));
        assert!(
            resolve_h3_plate_lora(
                &invoke,
                &BTreeMap::new(),
                Some(dir.path()),
                mode,
                false,
                Arc::new(SwappableObjectFetcher::new()),
            )
            .is_err()
        );

        // Legacy `generate` + `edit_mode` with an explicit local `req.loras` plate adapter
        // succeeds with `Ok(None)` when no TensorFS source slot is bound, but still refuses unbound.
        invoke.sources.clear();
        assert!(
            resolve_h3_plate_lora(
                &invoke,
                &BTreeMap::new(),
                Some(dir.path()),
                mode,
                true,
                Arc::new(SwappableObjectFetcher::new()),
            )
            .unwrap()
            .is_none()
        );
        invoke.unbound.insert(
            "motion_transfer".into(),
            ("blocked".into(), "missing grant".into()),
        );
        assert!(
            resolve_h3_plate_lora(
                &invoke,
                &BTreeMap::new(),
                Some(dir.path()),
                mode,
                true,
                Arc::new(SwappableObjectFetcher::new()),
            )
            .is_err()
        );
    }

    #[test]
    fn open_invoke_source_checkpoints_loads_moss_edit_lora_from_tensorfs_store() {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor};

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let mut chunk = Vec::new();
        let mut push_f32 = |vals: &[f32]| -> (u64, u64) {
            let rem = chunk.len() % 4096;
            if rem != 0 {
                chunk.resize(chunk.len() + (4096 - rem), 0);
            }
            let off = chunk.len() as u64;
            for &v in vals {
                chunk.extend_from_slice(&v.to_le_bytes());
            }
            (off, (vals.len() * 4) as u64)
        };
        let (base_off, base_len) = push_f32(&[0.0f32; 16]);
        let (a_off, a_len) = push_f32(&[1.0f32, 0.5, 0.25, -0.5, 0.0, 1.0, -0.25, 0.75]);
        let (b_off, b_len) = push_f32(&[0.5f32, -0.25, 1.0, 0.25, -0.5, 0.5, 0.25, 1.0]);
        let obj = store.put_bytes(&chunk).unwrap();

        let make_ck = |comp: Component| -> Arc<Checkpoint> {
            let hdr = Header::new(vec![obj.clone()], None, vec![comp], Metadata::new()).unwrap();
            let rf = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&rf.sha256).unwrap())
        };

        // Build a synthetic primary MOSS-Image checkpoint in `Load.models` (no `edit_lora` slot).
        let primary_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("moss.dit", "1", "MOSSImageTransformer"),
            config: Config::default(),
            tensors: vec![Tensor {
                key: "layers.0.proj.q.weight".into(),
                dtype: Dtype::F32,
                shape: vec![4, 4],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: base_off,
                    length: base_len,
                }),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        });

        // Build a `chinoll/moss-image-edit@0.1.0`-shaped standalone LoRA checkpoint stored ONLY
        // in TensorFS and delivered via `Invoke.sources["edit_lora"] = "sha256:<hex>"`.
        let mut lora_cfg = Config::new();
        lora_cfg.insert("format".into(), serde_json::json!("moss-edit-lora"));
        lora_cfg.insert(
            "modules".into(),
            serde_json::json!({
                "layers.0.proj.q": {"rank": 2, "alpha": 2.0}
            }),
        );
        let edit_ck = make_ck(Component {
            name: "model".into(),
            class: ClassRef::new("", "", ""),
            config: lora_cfg,
            tensors: vec![
                Tensor {
                    key: "layers.0.proj.q.lora_A.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![2, 4],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: a_off,
                        length: a_len,
                    }),
                },
                Tensor {
                    key: "layers.0.proj.q.lora_B.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![4, 2],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: b_off,
                        length: b_len,
                    }),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        });
        let edit_manifest = format!("sha256:{}", edit_ck.id().sha256);

        let mut loaded_slots = BTreeMap::new();
        loaded_slots.insert(
            "generate.models.model".into(),
            LoadedSlot {
                slot_name: "generate.models.model".into(),
                checkpoint: Arc::clone(&primary_ck),
                snapshot_path: None,
                store_path: Some(dir.path().to_path_buf()),
            },
        );

        // 1. Live `moss-image/generate` edit call delivers `edit_lora` exclusively in `Invoke.sources`.
        let invoke = executor_api::Invoke {
            tensorfs: None,
            max_output_bytes: 0,
            request_id: "req-13".into(),
            construction: "moss-c1".into(),
            entrypoint: "generate".into(),
            spool: dir.path().to_path_buf(),
            deadline_s: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            bits: 0,
            inputs: BTreeMap::new(),
            trees: BTreeMap::new(),
            sources: BTreeMap::from([("edit_lora".into(), edit_manifest.clone())]),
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
        };

        let source_slots = open_invoke_source_checkpoints(&invoke, &loaded_slots, None)
            .expect("open edit_lora from Invoke.sources");
        assert_eq!(source_slots.len(), 1);
        assert_eq!(source_slots[0].0, "edit_lora");
        assert_eq!(source_slots[0].1.id().sha256, edit_ck.id().sha256);

        // Feed into `extract_moss_image_lora_slots` + `load_moss_image_lora_set`:
        // edit mode MUST select `edit_lora` and load its LoRA layer delta; T2I MUST exclude it.
        let edit_loras = crate::moss_image_app::extract_moss_image_lora_slots(
            &primary_ck,
            true,
            loaded_slots
                .iter()
                .filter(|(k, _)| !is_slot_unbound(&invoke, k))
                .map(|(k, s)| (k.as_str(), &s.checkpoint))
                .chain(source_slots.iter().map(|(k, ck)| (k.as_str(), ck))),
        );
        assert_eq!(edit_loras.len(), 1);
        assert_eq!(edit_loras[0].0, "edit_lora");
        let lora_set = crate::moss_image_app::load_moss_image_lora_set(&edit_loras)
            .expect("load chinoll-style model-component edit_lora");
        assert_eq!(lora_set.len(), 1);
        assert_eq!(lora_set.deltas_for("layers.0.proj.q").len(), 1);

        let t2i_loras = crate::moss_image_app::extract_moss_image_lora_slots(
            &primary_ck,
            false,
            loaded_slots
                .iter()
                .filter(|(k, _)| !is_slot_unbound(&invoke, k))
                .map(|(k, s)| (k.as_str(), &s.checkpoint))
                .chain(source_slots.iter().map(|(k, ck)| (k.as_str(), ck))),
        );
        assert!(t2i_loras.is_empty(), "T2I must exclude edit_lora");

        // 2. Unbound `edit_lora` must be skipped cleanly without opening.
        let mut unbound_invoke = invoke.clone();
        unbound_invoke
            .unbound
            .insert("edit_lora".into(), ("unbound".into(), "not needed for t2i".into()));
        let skipped = open_invoke_source_checkpoints(&unbound_invoke, &loaded_slots, None)
            .expect("unbound source skipped");
        assert!(skipped.is_empty());

        // 3. Fallback to `store_root` works when `loaded_slots` has no `store_path`.
        loaded_slots.get_mut("generate.models.model").unwrap().store_path = None;
        let via_root =
            open_invoke_source_checkpoints(&invoke, &loaded_slots, Some(dir.path()))
                .expect("fallback to store_root");
        assert_eq!(via_root.len(), 1);
        assert_eq!(via_root[0].1.id().sha256, edit_ck.id().sha256);

        // 4. A file-backed `loaded_slot.store_path` MUST be skipped (never triggering
        //    `open_binding_checkpoint`'s `store_path.is_file()` shortcut) and fall through
        //    to `invoke.store`.
        let file_dir = tempfile::tempdir().unwrap();
        let single_file_path = file_dir.path().join("model.cozytensors");
        std::fs::write(&single_file_path, b"not-a-tensorfs-store").unwrap();
        loaded_slots.get_mut("generate.models.model").unwrap().store_path = Some(single_file_path);
        let mut invoke_with_store = invoke.clone();
        invoke_with_store.store = Some(dir.path().to_path_buf());
        let via_invoke_store =
            open_invoke_source_checkpoints(&invoke_with_store, &loaded_slots, None)
                .expect("file-backed slot store_path skipped in favor of invoke.store");
        assert_eq!(via_invoke_store.len(), 1);
        assert_eq!(via_invoke_store[0].1.id().sha256, edit_ck.id().sha256);

        // 5. A non-store `store_root` directory (lacking a `format` file) MUST be skipped without
        //    mutating it (no `format` file created inside) and fall through to `invoke.store`.
        loaded_slots.get_mut("generate.models.model").unwrap().store_path = None;
        let non_store_root = tempfile::tempdir().unwrap();
        let via_invoke_over_root = open_invoke_source_checkpoints(
            &invoke_with_store,
            &loaded_slots,
            Some(non_store_root.path()),
        )
        .expect("non-store store_root skipped in favor of invoke.store");
        assert_eq!(via_invoke_over_root.len(), 1);
        assert_eq!(via_invoke_over_root[0].1.id().sha256, edit_ck.id().sha256);
        assert!(
            !non_store_root.path().join("format").exists(),
            "non-store store_root must never be mutated by Store::open"
        );
    }

    #[test]
    fn estimated_gpu_weight_bytes_excludes_optional_companions_and_weights_only_slots() {
        use tensorfs::format::{ClassRef, Component, Config, Header, Metadata, ObjectRef};

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let make_sized_ck = |tag_byte: u8, obj_len: u64| -> Arc<Checkpoint> {
            let obj = ObjectRef {
                sha256: format!("{:02x}", tag_byte).repeat(32),
                length: obj_len,
            };
            let comp = Component {
                name: "model".into(),
                class: ClassRef::new("", "", ""),
                config: Config::default(),
                tensors: Vec::new(),
                assets: BTreeMap::new(),
                ..Default::default()
            };
            let hdr = Header::new(vec![obj], None, vec![comp], Metadata::new()).unwrap();
            let rf = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&rf.sha256).unwrap())
        };

        let gib = 1024u64 * 1024 * 1024;
        let base_dit = make_sized_ck(0x01, 19 * gib);
        let vae_ck = make_sized_ck(0x02, 300 * 1024 * 1024);
        let te_ck = make_sized_ck(0x03, 9 * gib);
        let edit_lora = make_sized_ck(0x04, 2 * gib);
        let pose_ck = make_sized_ck(0x05, 2 * gib);
        let depth_ck = make_sized_ck(0x06, 2 * gib);
        let canny_ck = make_sized_ck(0x07, 2 * gib);
        let lineart_ck = make_sized_ck(0x08, 2 * gib);
        let sketch_ck = make_sized_ck(0x09, 2 * gib);
        let custom_weights_slot = make_sized_ck(0x0a, 4 * gib);

        let pkg_iface = serde_json::json!({
            "entrypoints": [{
                "name": "generate",
                "models": [
                    { "path": "generate.models.model" },
                    { "path": "generate.models.vae" },
                    { "path": "generate.models.text_encoder" },
                    { "path": "generate.models.edit_lora", "weights": true },
                    { "path": "generate.models.custom_adapter", "weights": true }
                ]
            }]
        });

        let mut slots = BTreeMap::new();
        for (name, ck) in [
            ("generate.models.model", Arc::clone(&base_dit)),
            ("generate.models.vae", Arc::clone(&vae_ck)),
            ("generate.models.text_encoder", te_ck),
            ("generate.models.edit_lora", edit_lora),
            ("generate.models.pose", pose_ck),
            ("generate.models.depth", depth_ck),
            ("generate.models.canny", canny_ck),
            ("generate.models.lineart", lineart_ck),
            ("generate.models.sketch", sketch_ck),
            ("generate.models.custom_adapter", custom_weights_slot),
        ] {
            slots.insert(
                name.to_owned(),
                LoadedSlot {
                    slot_name: name.to_owned(),
                    checkpoint: ck,
                    snapshot_path: None,
                    store_path: None,
                },
            );
        }

        let flux2_rf = store.put_bytes(&build_synthetic_flux2_header_cbor()).unwrap();
        let flux2_ck = store.checkpoint_by_digest(&flux2_rf.sha256).unwrap();
        let model = resolve_model(flux2_ck.header()).unwrap();

        let loaded = LoadedConstruction {
            application: "moss_image:app".into(),
            package_interface: Some(pkg_iface),
            model,
            dit_plan: None,
            primary_checkpoint: base_dit,
            vae_checkpoint: Some(vae_ck),
            vae_explicit: true,
            audio_vae_checkpoint: None,
            pdd8_checkpoint: None,
            regenerate_lora_checkpoint: None,
            connectors_checkpoint: None,
            text_connector_checkpoint: None,
            flash_vsr_checkpoint: None,
            latent_upsampler_checkpoint: None,
            vocoder_checkpoint: None,
            text_encoder_binding: None,
            text_encoder_weights_fingerprint: None,
            upsampler_binding: None,
            edit_upsampler_binding: None,
            expander_binding: None,
            magic_prompt_lora_binding: None,
            tokenizer: None,
            tokenizer_2: None,
            slots,
            store_root: None,
            warm_level: None,
            warm_runner: Arc::new(ConstructionWarmCache::new()),
            face_identity_bindings: Default::default(),
        };

        let expected = 19 * gib + 300 * 1024 * 1024;
        assert_eq!(
            loaded.estimated_gpu_weight_bytes(),
            expected,
            "estimated_gpu_weight_bytes must count base model + vae and exclude text_encoder, optional companions, and weights:true slots"
        );
        assert_eq!(
            loaded.effective_verified_peak_vram(),
            expected,
            "effective_verified_peak_vram must likewise exclude inactive optional companion slots"
        );

        // Regression test: `minimax-h3-image`-style package interface declaring `prepare.models.vae`
        // with `weights: true` MUST NOT falsely exclude required `generate.models.vae`!
        let mut h3_img_loaded = loaded;
        h3_img_loaded.slots.remove("generate.models.custom_adapter");
        let prepare_vae_ck = make_sized_ck(0x0b, 3 * gib);
        h3_img_loaded.slots.insert(
            "prepare.models.vae".to_owned(),
            LoadedSlot {
                slot_name: "prepare.models.vae".to_owned(),
                checkpoint: prepare_vae_ck,
                snapshot_path: None,
                store_path: None,
            },
        );
        h3_img_loaded.package_interface = Some(serde_json::json!({
            "entrypoints": [
                {
                    "name": "generate",
                    "models": [
                        { "path": "generate.models.model" },
                        { "path": "generate.models.vae" },
                        { "path": "generate.models.text_encoder" }
                    ]
                },
                {
                    "name": "prepare",
                    "models": [
                        { "path": "prepare.models.source", "weights": true },
                        { "path": "prepare.models.vae", "weights": true }
                    ]
                }
            ]
        }));
        assert!(
            !h3_img_loaded.is_weights_only_slot("generate.models.vae"),
            "qualified `generate.models.vae` must NOT match `prepare.models.vae` weights:true"
        );
        assert!(
            h3_img_loaded.is_weights_only_slot("prepare.models.vae"),
            "qualified `prepare.models.vae` must match its own weights:true declaration"
        );
        assert!(
            !h3_img_loaded.is_weights_only_slot("vae"),
            "bare leaf `vae` must NOT be excluded when a non-weights `generate.models.vae` exists"
        );
        assert!(
            h3_img_loaded.is_weights_only_slot("source"),
            "bare leaf `source` with only weights:true declarations must be excluded"
        );
        assert_eq!(
            h3_img_loaded.estimated_gpu_weight_bytes(),
            expected,
            "generate.models.vae must still be counted in estimated_gpu_weight_bytes alongside prepare.models.vae"
        );
    }

    #[test]
    fn require_orbit_orb360_lora_path_refuses_when_unbound_and_extracts_from_invoke_sources() {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Tensor};

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let flux2_rf = store.put_bytes(&build_synthetic_flux2_header_cbor()).unwrap();
        let base_ck = Arc::new(store.checkpoint_by_digest(&flux2_rf.sha256).unwrap());
        let model = resolve_model(base_ck.header()).unwrap();

        let loaded = LoadedConstruction {
            application: "orbit:app".into(),
            package_interface: None,
            model,
            dit_plan: None,
            primary_checkpoint: base_ck,
            vae_checkpoint: None,
            vae_explicit: false,
            audio_vae_checkpoint: None,
            pdd8_checkpoint: None,
            regenerate_lora_checkpoint: None,
            connectors_checkpoint: None,
            text_connector_checkpoint: None,
            flash_vsr_checkpoint: None,
            latent_upsampler_checkpoint: None,
            vocoder_checkpoint: None,
            text_encoder_binding: None,
            text_encoder_weights_fingerprint: None,
            upsampler_binding: None,
            edit_upsampler_binding: None,
            expander_binding: None,
            magic_prompt_lora_binding: None,
            tokenizer: None,
            tokenizer_2: None,
            slots: BTreeMap::new(),
            store_root: Some(dir.path().to_path_buf()),
            warm_level: None,
            warm_runner: Arc::new(ConstructionWarmCache::new()),
            face_identity_bindings: Default::default(),
        };

        let white_rgb = vec![240u8; 8 * 8 * 3];
        let req = OrbitRequest::from_payload(
            &json!({
                "subject": {
                    "width": 8,
                    "height": 8,
                    "rgb_base64": crate::llm_client::encode_base64(&white_rgb),
                }
            }),
            "orbit",
            &BTreeMap::new(),
        )
        .unwrap();

        let make_invoke = |sources: BTreeMap<String, String>| executor_api::Invoke {
            tensorfs: None,
            max_output_bytes: 0,
            request_id: "req-orbit-lora-test".into(),
            construction: "c-orbit".into(),
            entrypoint: "orbit".into(),
            spool: dir.path().to_path_buf(),
            deadline_s: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            bits: 0,
            inputs: BTreeMap::new(),
            trees: BTreeMap::new(),
            sources,
            unbound: BTreeMap::new(),
            weights: BTreeMap::new(),
            destination: String::new(),
            actor: String::new(),
            operation: String::new(),
            family: String::new(),
            display_limit: Vec::new(),
            scratch: None,
            store: Some(dir.path().to_path_buf()),
            target_devices: Vec::new(),
        };

        // 1. Missing `orb360` LoRA MUST fail loudly (P1-3).
        let work_dir = dir.path().join("work");
        fs::create_dir_all(&work_dir).unwrap();
        let err = match require_orbit_orb360_lora_path(
            &loaded,
            &make_invoke(BTreeMap::new()),
            &req,
            &work_dir,
        ) {
            Ok(p) => panic!("expected explicit refusal when orb360 LoRA is missing, got {p:?}"),
            Err(InvokeError::ExecutionFailed(msg)) => msg,
            Err(InvokeError::Categorized { message, .. }) => message,
            Err(InvokeError::CudaUnavailable(msg)) => msg,
            Err(InvokeError::Cancelled) => "cancelled".to_owned(),
            Err(InvokeError::Io(e)) => e.to_string(),
        };
        assert!(
            err.contains("orb360"),
            "missing orb360 LoRA must refuse explicitly, got: {err}"
        );

        // 2. Bound `Invoke.sources["lora"]` extracts safetensors into `work_dir`.
        let raw_a = vec![0u8; 4 * 2 * 4];
        let ref_a = store.put_bytes(&raw_a).unwrap();
        let lora_hdr = Header::new(
            vec![ref_a],
            None,
            vec![Component {
                name: "lora".into(),
                class: ClassRef::new("cozy", "0", "lora"),
                config: Config::new(),
                tensors: vec![Tensor {
                    key: "orb360.blocks.0.attn.to_q.lora_A.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![4, 2],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: raw_a.len() as u64,
                    }),
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let lora_ref = store.put_bytes(&lora_hdr.to_cbor().unwrap()).unwrap();
        let mut sources = BTreeMap::new();
        sources.insert("lora".into(), format!("sha256:{}", lora_ref.sha256));
        let extracted =
            match require_orbit_orb360_lora_path(&loaded, &make_invoke(sources), &req, &work_dir) {
                Ok(p) => p,
                Err(InvokeError::ExecutionFailed(msg)) => {
                    panic!("bound orb360 lora failed: {msg}")
                }
                Err(InvokeError::Categorized { code, message }) => {
                    panic!("bound orb360 lora failed ({code}): {message}")
                }
                Err(InvokeError::CudaUnavailable(msg)) => {
                    panic!("bound orb360 lora failed: {msg}")
                }
                Err(InvokeError::Cancelled) => panic!("bound orb360 lora cancelled"),
                Err(InvokeError::Io(e)) => panic!("bound orb360 lora io error: {e}"),
            };
        assert!(extracted.is_file());
    }

    #[test]
    fn llm_sidecar_vram_donor_short_circuits_holdings_and_reclaim_at_zero_rpc_vram() {
        use crate::llm_client::LlmMemorySnapshot;

        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;

        let cache = SharedLlmClientCache::new();
        cache.child_pid.store(4242, Ordering::Release);
        let donor = make_llm_vram_donor(&cache, 0);

        // 1. Unknown RPC snapshot (None): falls through to NVML probe and allows reclaim.
        assert_eq!(donor.holdings_with_probe(|_| Some(300 * MIB)), (300 * MIB, 300 * MIB));
        assert!(!donor.should_short_circuit_reclaim_with_probe(GIB, |_| Some(300 * MIB)));

        // 2. Authoritative RPC snapshot reports 0 live VRAM (after Map(Level::Ram)):
        //    When NVML confirms None or <= 1.5 GiB residual (warm ~300 MiB CUDA context),
        //    MUST short-circuit BOTH `holdings_with_probe` and `reclaim` (0 wasted IPCs!).
        donor.record_rpc_snapshot(Some(LlmMemorySnapshot {
            vram_live_bytes: Some(0),
            loaded_constructions: 0,
            resident_weight_bytes: 0,
            ..LlmMemorySnapshot::default()
        }));
        assert_eq!(donor.rpc_vram_bytes(), Some(0));
        assert_eq!(donor.holdings_with_probe(|_| Some(300 * MIB)), (0, 0));
        assert_eq!(donor.holdings_with_probe(|_| None), (0, 0));
        assert!(
            donor.should_short_circuit_reclaim_with_probe(4 * GIB, |_| Some(300 * MIB)),
            "reclaim must short-circuit when rpc_vram_bytes == Some(0) and NVML <= 1.5 GiB"
        );
        assert!(
            donor.should_short_circuit_reclaim_with_probe(4 * GIB, |_| None),
            "reclaim must short-circuit when rpc_vram_bytes == Some(0) and NVML is unavailable"
        );

        // 3. Cross-process sibling reload: cached RPC snapshot is still Some(0), but NVML shows
        //    16 GiB (> 1.5 GiB SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES) loaded by a sibling process!
        //    MUST NOT short-circuit — must expose holdings and fall through to reclaim!
        assert_eq!(donor.holdings_with_probe(|_| Some(16 * GIB)), (16 * GIB, 16 * GIB));
        assert!(
            !donor.should_short_circuit_reclaim_with_probe(4 * GIB, |_| Some(16 * GIB)),
            "reclaim must fall through when NVML detects > 1.5 GiB cross-process sibling reload"
        );

        // 4. Once weights reload onto GPU locally, authoritative RPC snapshot is > 0 -> donor resumes normally.
        donor.record_rpc_snapshot(Some(LlmMemorySnapshot {
            vram_live_bytes: Some(12 * GIB),
            loaded_constructions: 1,
            resident_weight_bytes: 12 * GIB,
            ..LlmMemorySnapshot::default()
        }));
        assert_eq!(donor.rpc_vram_bytes(), Some(12 * GIB));
        assert_eq!(donor.holdings_with_probe(|_| Some(12 * GIB)), (12 * GIB, 12 * GIB));
        assert!(!donor.should_short_circuit_reclaim_with_probe(4 * GIB, |_| Some(12 * GIB)));
    }

    #[test]
    fn serve_stream_split_owned_eof_flips_active_cancel_flags_and_unwinds() {
        let (mut client, server) = platform::ipc::pair().expect("ipc pair");
        let server_reader = server.try_clone().expect("clone server reader");

        let mut session = ExecutorSession::new(ServerConfig::default());
        let cancel_reg = session.cancel_registry();
        let active_flag = acquire_cancel_flag(&cancel_reg, "req-hung-eof");
        assert!(!active_flag.load(Ordering::Acquire));

        let worker_flag = Arc::clone(&active_flag);
        let worker = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(3);
            while !worker_flag.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            worker_flag.load(Ordering::Acquire)
        });

        let srv_thread = std::thread::spawn(move || {
            serve_stream_split_owned(server_reader, server, &mut session)
        });

        // Confirm the reader loop is actively serving before inducing EOF.
        write_frame(&mut client, &Command::Hello).expect("send Hello");
        let raw = read_frame(&mut client).expect("read Hello").expect("frame");
        let frame: Frame = serde_json::from_slice(&raw).expect("decode Hello");
        assert!(frame.ok);

        // Simulate Engine's `line.shutdown()` / abrupt disconnect.
        let _ = client.shutdown(std::net::Shutdown::Both);
        drop(client);

        let observed_cancel = worker.join().expect("worker join");
        assert!(
            observed_cancel,
            "EOF on serve_stream_split_owned must immediately flip active cancel_reg entries"
        );
        srv_thread
            .join()
            .expect("server thread join")
            .expect("clean EOF exit");

        // Also verify `Error::Cancelled` maps cleanly to a `canceled` terminal invoke frame.
        let frame = invoke_error_to_frame(
            map_strassen_invoke_err(Error::Cancelled),
            "req-cancelled-map".into(),
            "test-variant",
            4,
            0,
            Instant::now(),
        )
        .expect("cancelled frame");
        assert!(frame.ok);
        let outcome = frame.outcome.expect("outcome");
        assert_eq!(outcome.terminal, "canceled");
        assert_eq!(outcome.code, "canceled");
    }

    #[test]
    fn map_reply_reports_gpu_ram_and_cross_gpu_vram_authority_residency() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2-residency.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(session.handle_command(sample_start_command()).unwrap().ok);
        let load = |name: &str| {
            Command::Load(Box::new(Load {
                construction: name.into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    model_class: "Flux2Transformer2DModel".into(),
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
            }))
        };
        assert!(session.handle_command(load("model-a")).unwrap().ok);
        assert!(session.handle_command(load("model-b")).unwrap().ok);

        // Register a sibling GPU 1 model demoted by gang quiesce in `vram_authority`.
        let gpu1 = session
            .vram_authority()
            .get_or_create_device(1, 80 * 1024 * 1024 * 1024);
        gpu1.set_model_residency(
            "model-gpu1",
            ModelResidencyTier::HostRam,
            0,
            40 * 1024 * 1024 * 1024,
            30 * 1024 * 1024 * 1024,
            1,
        );
        gpu1.set_model_residency(
            "model-evicted",
            ModelResidencyTier::Cold,
            0,
            40 * 1024 * 1024 * 1024,
            0,
            0,
        );

        let gpu_reply = session
            .handle_command(Command::Map(Map {
                construction: "model-a".into(),
                level: Level::Gpu,
                ..Default::default()
            }))
            .unwrap();
        assert!(gpu_reply.ok);
        let snap = gpu_reply.resident_models.expect("resident_models on Map");
        assert!(snap.iter().any(|r| {
            r.construction == "model-a" && r.gpu == 0 && r.tier == ResidencyTier::Gpu
        }));
        assert!(snap.iter().any(|r| {
            r.construction == "model-b" && r.gpu == 0 && r.tier == ResidencyTier::Cold
        }));
        assert!(snap.iter().any(|r| {
            r.construction == "model-gpu1" && r.gpu == 1 && r.tier == ResidencyTier::Ram
        }));
        assert!(snap.iter().any(|r| {
            r.construction == "model-evicted" && r.gpu == 1 && r.tier == ResidencyTier::Cold
        }));

        // Demote `model-a` to Host RAM and confirm `Map(Ram)` reports `ResidencyTier::Ram`.
        let ram_reply = session
            .handle_command(Command::Map(Map {
                construction: "model-a".into(),
                level: Level::Ram,
                ..Default::default()
            }))
            .unwrap();
        assert!(ram_reply.ok);
        let snap = ram_reply.resident_models.expect("resident_models on Map(Ram)");
        assert!(snap.iter().any(|r| {
            r.construction == "model-a" && r.gpu == 0 && r.tier == ResidencyTier::Ram
        }));
        assert!(!snap.iter().any(|r| {
            r.construction == "model-a" && r.gpu == 0 && r.tier == ResidencyTier::Gpu
        }));
    }

    #[test]
    fn snapshot_resident_models_tracks_cozy_llama_sidecar_warm_host_and_evicted_states() {
        use crate::te_placement::TeModelKey;
        use crate::vram_authority::LlmSidecarResidency;

        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(session.handle_command(sample_start_command()).unwrap().ok);

        let digest = "sha256:qwen4sidecar0000000000000000000000000000000000000000000000000000";
        let gpu1 = session
            .vram_authority()
            .get_or_create_device(1, 80 * 1024 * 1024 * 1024);
        let router = session.node_state().te_placement_router();
        router.register_gpu_ordinals(&[0, 1]);
        router.record_warm_te(
            1,
            TeModelKey {
                snapshot: Some(PathBuf::from(digest)),
                component: Some("text_encoder".into()),
                weights_fingerprint: None,
                construction: "qwen4-te".into(),
            },
            34 * 1024 * 1024 * 1024,
        );
        gpu1.update_llm_residency(LlmSidecarResidency {
            vram_bytes: 34 * 1024 * 1024 * 1024,
            host_ram_bytes: 34 * 1024 * 1024 * 1024,
            active_allocations: 1,
            loaded_constructions: 1,
            in_flight: false,
            source: LlmMemorySource::RpcSnapshot,
        });

        let warm_snap = session.snapshot_resident_models();
        let entry = warm_snap
            .iter()
            .find(|r| r.gpu == 1 && r.checkpoints == vec![digest.to_owned()])
            .expect("warm sidecar checkpoint reported on GPU 1");
        assert_eq!(entry.tier, ResidencyTier::Gpu);

        // After `ReclaimIdleLlmSidecar` demotes sidecar VRAM -> Host RAM (`vram_bytes = 0`, `host_ram_bytes > 0`):
        gpu1.update_llm_residency(LlmSidecarResidency {
            vram_bytes: 0,
            host_ram_bytes: 34 * 1024 * 1024 * 1024,
            active_allocations: 0,
            loaded_constructions: 0,
            in_flight: false,
            source: LlmMemorySource::RpcSnapshot,
        });
        let ram_snap = session.snapshot_resident_models();
        let entry = ram_snap
            .iter()
            .find(|r| r.gpu == 1 && r.checkpoints == vec![digest.to_owned()])
            .expect("demoted sidecar checkpoint downgraded to Ram");
        assert_eq!(entry.tier, ResidencyTier::Ram);

        // After full eviction / `clear_warm_tes`: completely absent from snapshot.
        router.clear_warm_tes(1);
        let evicted_snap = session.snapshot_resident_models();
        assert!(
            !evicted_snap
                .iter()
                .any(|r| r.checkpoints.iter().any(|c| c == digest)),
            "evicted sidecar checkpoint must vanish from resident_models"
        );
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn on_map_ram_does_not_resurrect_host_ram_when_budget_evicts_to_cold() {
        use crate::warm_cache::WarmRunnerKey;

        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2-zero-budget.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            host_ram_budget_bytes: Some(0),
            ..ServerConfig::default()
        });
        assert!(session.handle_command(sample_start_command()).unwrap().ok);
        assert!(
            session
                .handle_command(Command::Load(Box::new(Load {
                    construction: "model-evict".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: "cuda:0".into(),
                    models: vec![Binding {
                        model_class: "Flux2Transformer2DModel".into(),
                        snapshot: header_path.to_string_lossy().into_owned(),
                        ..Default::default()
                    }],
                    attention_pin: String::new(),
                })))
                .unwrap()
                .ok
        );

        let gpu0 = session
            .vram_authority()
            .get_or_create_device(0, 80 * 1024 * 1024 * 1024);
        let key = WarmRunnerKey::new(
            ModelFamily::Flux2,
            0,
            24 * 1024 * 1024 * 1024,
            "prim-evict",
            "vae-evict",
            strassen::adapter::QuantPolicy::auto(),
        );
        session
            .constructions
            .get("model-evict")
            .unwrap()
            .warm_runner
            .insert(key, ());
        gpu0.set_model_residency(
            "model-evict",
            ModelResidencyTier::Gpu,
            24 * 1024 * 1024 * 1024,
            30 * 1024 * 1024 * 1024,
            24 * 1024 * 1024 * 1024,
            1,
        );

        // `Map(Level::Ram)` demotes to HostRam, then `enforce_host_ram_budget()` (budget = 0)
        // immediately evicts the warm runner to Cold; `vram_authority` and `resident_models` MUST
        // both report Cold (never resurrecting `HostRam`).
        let reply = session
            .handle_command(Command::Map(Map {
                construction: "model-evict".into(),
                level: Level::Ram,
                ..Default::default()
            }))
            .unwrap();
        assert!(reply.ok);
        assert_eq!(
            gpu0.model("model-evict").map(|m| m.residency),
            Some(ModelResidencyTier::Cold),
            "vram_authority must stay Cold after zero-budget Map(Ram) eviction"
        );
        let snap = reply.resident_models.expect("resident_models on Map(Ram)");
        assert!(
            snap.iter().any(|r| {
                r.construction == "model-evict" && r.gpu == 0 && r.tier == ResidencyTier::Cold
            }),
            "resident_models must report Cold after zero-budget eviction, got {snap:?}"
        );
    }

    #[test]
    fn child_lane_drop_clears_vram_authority_for_quiescent_gpu_reclaim() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("fibo2-drop.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();
        let node_state = NodeDaemonState::new(&[0]);
        let mut cfg = ServerConfig::default();
        cfg.cpu_smoke_mode = true;
        let lane_a_id = node_state.allocate_lane_id();
        let lane_b_id = node_state.allocate_lane_id();

        let mut lane_a = ExecutorSession::new_in_daemon(
            cfg.clone(),
            Arc::clone(&node_state),
            lane_a_id,
            Some("cuda:0".into()),
        );
        let mut lane_b = ExecutorSession::new_in_daemon(
            cfg,
            Arc::clone(&node_state),
            lane_b_id,
            Some("cuda:0".into()),
        );
        assert!(lane_a.handle_command(sample_start_command()).unwrap().ok);
        assert!(lane_b.handle_command(sample_start_command()).unwrap().ok);

        assert!(
            lane_a
                .handle_command(Command::Load(Box::new(Load {
                    tensorfs: None,
                    actor: String::new(),
                    construction: "fibo-2-c".into(),
                    devices: "cuda:0".into(),
                    models: vec![Binding {
                        model_class: "Flux2Transformer2DModel".into(),
                        snapshot: header_path.to_string_lossy().into_owned(),
                        ..Default::default()
                    }],
                    attention_pin: String::new(),
                })))
                .unwrap()
                .ok
        );
        assert!(
            lane_b
                .handle_command(Command::Load(Box::new(Load {
                    tensorfs: None,
                    actor: String::new(),
                    construction: "qwen-img-c".into(),
                    devices: "cuda:0".into(),
                    models: vec![Binding {
                        model_class: "Flux2Transformer2DModel".into(),
                        snapshot: header_path.to_string_lossy().into_owned(),
                        ..Default::default()
                    }],
                    attention_pin: String::new(),
                })))
                .unwrap()
                .ok
        );

        let gpu0 = node_state
            .vram_authority()
            .get_or_create_device(0, 24 * 1024 * 1024 * 1024);
        gpu0.set_model_residency(
            "fibo-2-c",
            ModelResidencyTier::Gpu,
            10 * 1024 * 1024 * 1024,
            15 * 1024 * 1024 * 1024,
            10 * 1024 * 1024 * 1024,
            1,
        );
        gpu0.set_model_residency(
            "qwen-img-c",
            ModelResidencyTier::Gpu,
            10 * 1024 * 1024 * 1024,
            15 * 1024 * 1024 * 1024,
            10 * 1024 * 1024 * 1024,
            2,
        );
        assert_eq!(gpu0.snapshot().gpu_model_count, 2);

        // Dropping lane_a removes ONLY its own construction from `vram_authority`; sibling lane_b
        // stays registered (`gpu_model_count == 1`).
        drop(lane_a);
        assert!(gpu0.model("fibo-2-c").is_none());
        assert_eq!(gpu0.snapshot().gpu_model_count, 1);
        assert_eq!(
            gpu0.model("qwen-img-c").map(|m| m.residency),
            Some(ModelResidencyTier::Gpu)
        );

        // Dropping the last active lane drops `gpu_model_count` to 0 so `shared_flux2_vae` +
        // `reclaim_gpu_idle` + idle sidecar reclaim run instead of being skipped!
        drop(lane_b);
        assert!(gpu0.model("qwen-img-c").is_none());
        assert_eq!(gpu0.snapshot().gpu_model_count, 0);
        assert!(node_state.is_gpu_quiescent_across_lanes(0, None));
    }

    #[test]
    fn on_map_ram_updates_vram_authority_to_zero_gpu_models_and_shutdown_disarms_shared_daemon() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("fibo2-map-ram.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();
        let node_state = NodeDaemonState::new(&[0]);
        let mut cfg = ServerConfig::default();
        cfg.cpu_smoke_mode = true;
        let lane_id = node_state.allocate_lane_id();

        let mut lane = ExecutorSession::new_in_daemon(
            cfg,
            Arc::clone(&node_state),
            lane_id,
            Some("cuda:0".into()),
        );
        assert!(lane.handle_command(sample_start_command()).unwrap().ok);
        assert!(
            lane.handle_command(Command::Load(Box::new(Load {
                tensorfs: None,
                actor: String::new(),
                construction: "fibo-2-ram".into(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    model_class: "Flux2Transformer2DModel".into(),
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
            })))
            .unwrap()
            .ok
        );

        let gpu0 = node_state
            .vram_authority()
            .get_or_create_device(0, 24 * 1024 * 1024 * 1024);
        gpu0.set_model_residency(
            "fibo-2-ram",
            ModelResidencyTier::Gpu,
            10 * 1024 * 1024 * 1024,
            15 * 1024 * 1024 * 1024,
            10 * 1024 * 1024 * 1024,
            1,
        );
        assert_eq!(gpu0.snapshot().gpu_model_count, 1);

        let reply = lane
            .handle_command(Command::Map(Map {
                construction: "fibo-2-ram".into(),
                level: Level::Ram,
                ..Default::default()
            }))
            .unwrap();
        assert!(reply.ok);
        assert_eq!(
            gpu0.snapshot().gpu_model_count,
            0,
            "Map(Level::Ram) must bring vram_authority gpu_model_count to 0 so VAE/sidecar/GPU reclaim run"
        );

        // On daemon shutdown, `shutdown_all_llm_clients` disarms every GPU's shared sidecar cache.
        let dev0_llm = node_state.llm_client_for_gpu(0);
        *dev0_llm.shared_daemon.lock().unwrap() = Some((
            dir.path().join("cozy-llama-gpu0.ipc"),
            std::process::id(),
        ));
        assert!(dev0_llm.shared_daemon_target().is_some());
        node_state.shutdown_all_llm_clients();
        assert!(
            dev0_llm.shared_daemon_target().is_none(),
            "shutdown_all_llm_clients must disarm and tear down remembered shared sidecars"
        );
    }

    #[test]
    fn fibo2_rewritten_prompt_propagates_to_result_document() {
        let dir = tempfile::tempdir().unwrap();
        let spool = dir.path().join("spool");
        fs::create_dir_all(&spool).unwrap();
        let invoke = match sample_invoke_command("req-fibo2-prompt", &spool) {
            Command::Invoke(inv) => *inv,
            _ => unreachable!(),
        };
        let mut params = GenerationParams {
            prompt: "a neon sign saying OPEN".into(),
            negative_prompt: String::new(),
            width: 64,
            height: 64,
            steps: 8,
            guidance_scale: 5.0,
            seed: 42,
            num_images: 1,
            turbo: true,
            aspect_ratio: None,
        };
        let expanded = r#"{"short_description":"A red neon sign reading OPEN"}"#.to_owned();
        let outcome = ExecutionOutcome {
            images: vec![GeneratedImage {
                png_bytes: vec![0u8; 16],
                width: 64,
                height: 64,
                seed: 42,
            }],
            rewritten_prompt: Some(expanded.clone()),
            cancelled: false,
            peak_vram_bytes: 0,
        };
        if let Some(rewritten) = outcome.rewritten_prompt {
            params.prompt = rewritten;
        }
        write_invoke_outputs_with_format(
            &invoke,
            &OutputSchema::Single("image".into()),
            "fibo-2-edit-turbo",
            &params,
            &outcome.images,
            ImageFormat::Webp,
        )
        .unwrap();
        let doc: Value =
            serde_json::from_slice(&fs::read(spool.join(RESULT_DOCUMENT)).unwrap()).unwrap();
        assert_eq!(doc["prompt"], json!(expanded));
    }

    #[test]
    fn e2e_on_load_skips_optional_companion_slot_tokenizers_and_absent_weight_bearing_components() {
        use std::sync::atomic::AtomicUsize;

        use executor_api::Request;
        use tensorfs::format::{
            Body, ClassRef, Component, Dtype, Header, Location, ObjectRef, Tensor,
        };

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let store_str = dir.path().to_string_lossy().into_owned();

        let make_wordlevel_tok = |word: &str| -> Vec<u8> {
            let mut vocab = serde_json::Map::new();
            vocab.insert("<unk>".into(), json!(0));
            vocab.insert(word.into(), json!(1));
            serde_json::to_vec(&json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": { "type": "Whitespace" },
                "post_processor": null,
                "decoder": null,
                "model": {
                    "type": "WordLevel",
                    "vocab": vocab,
                    "unk_token": "<unk>"
                }
            }))
            .unwrap()
        };

        // Helper: build an unfetched companion checkpoint whose `"model"` component holds weights
        // AND an absent `tokenizer.json` asset (mirroring `minimax-h3-image-pe`, `fibo-edit-vlm`,
        // `clip-vit-h-14-laion2b-s32b-b79k`, `qwen-image-2.1-pe-i2i-abliterated`, etc.).
        let make_absent_weighted_header = |tag: u8, word: &str| -> ObjectRef {
            let tok_bytes = make_wordlevel_tok(word);
            let tok_ref = ObjectRef::of(&tok_bytes);
            let weight_bytes = vec![tag; 256];
            let weight_ref = ObjectRef::of(&weight_bytes);
            let mut assets = BTreeMap::new();
            assets.insert("tokenizer.json".into(), tok_ref);
            let comp = Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "5", "OptionalCompanion"),
                tensors: vec![Tensor {
                    key: "model.embed_tokens.weight".into(),
                    dtype: Dtype::U8,
                    shape: vec![256],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 256,
                    }),
                }],
                assets,
                ..Default::default()
            };
            let hdr = Header::new(vec![weight_ref], None, vec![comp], BTreeMap::new()).unwrap();
            store.put_bytes(&hdr.to_cbor().unwrap()).unwrap()
        };

        // Optional companion slots listed BEFORE the primary slot (matching alphabetical
        // `Load.models` order), including one with a tensorless `tokenizer` component to verify
        // `!is_optional_companion_slot(&slot_name)` skips optional companions unconditionally.
        let edit_upsampler_hdr = make_absent_weighted_header(0x11, "opt_edit_upsampler");
        let expander_hdr = make_absent_weighted_header(0x12, "opt_expander");
        let expander_i2i_hdr = make_absent_weighted_header(0x13, "opt_expander_i2i");
        let image_encoder_hdr = make_absent_weighted_header(0x14, "opt_image_encoder");
        let magic_prompt_hdr = make_absent_weighted_header(0x15, "opt_magic_prompt");
        let expander_t2i_tok_ref = ObjectRef::of(&make_wordlevel_tok("opt_expander_t2i"));
        let mut expander_t2i_assets = BTreeMap::new();
        expander_t2i_assets.insert("tokenizer.json".into(), expander_t2i_tok_ref);
        let expander_t2i_hdr = store
            .put_bytes(
                &Header::new(
                    vec![],
                    None,
                    vec![Component {
                        name: "tokenizer".into(),
                        class: ClassRef::new("transformers", "5", "PreTrainedTokenizerFast"),
                        tensors: vec![],
                        assets: expander_t2i_assets,
                        ..Default::default()
                    }],
                    BTreeMap::new(),
                )
                .unwrap()
                .to_cbor()
                .unwrap(),
            )
            .unwrap();

        // Required non-optional `text_encoder` whose `tokenizer.json` lives inside its absent
        // weight-bearing `"model"` component: must NOT trigger a multi-GB `ModelNeed` during Load.
        let cold_te_hdr = make_absent_weighted_header(0x16, "cold_text_encoder");

        // Required primary SDXL checkpoint with a dedicated tensorless `"tokenizer"` component
        // whose `tokenizer.json` is absent: MUST heal via exactly 1 `ModelNeed`.
        let base_hdr = Header::from_cbor(&build_synthetic_sdxl_header_cbor()).unwrap();
        let primary_tok_bytes = make_wordlevel_tok("primary_tok");
        let primary_tok_ref = ObjectRef::of(&primary_tok_bytes);
        let mut primary_tok_assets = BTreeMap::new();
        primary_tok_assets.insert("tokenizer.json".into(), primary_tok_ref.clone());
        let mut primary_comps = base_hdr.components().to_vec();
        primary_comps.push(Component {
            name: "tokenizer".into(),
            class: ClassRef::new("transformers", "5", "CLIPTokenizer"),
            tensors: vec![],
            assets: primary_tok_assets,
            ..Default::default()
        });
        let primary_hdr = store
            .put_bytes(
                &Header::new(
                    base_hdr.chunks.clone(),
                    base_hdr.pipeline().cloned(),
                    primary_comps,
                    BTreeMap::new(),
                )
                .unwrap()
                .to_cbor()
                .unwrap(),
            )
            .unwrap();

        let (mut engine_stream, runtime_stream) = platform::ipc::pair().unwrap();
        let runtime_reader = runtime_stream.try_clone().unwrap();
        let primary_tok_loaded = Arc::new(AtomicBool::new(false));
        let primary_tok_loaded_srv = Arc::clone(&primary_tok_loaded);

        let worker = std::thread::spawn(move || {
            let mut session = ExecutorSession::new(ServerConfig {
                cpu_smoke_mode: true,
                ..ServerConfig::default()
            });
            serve_stream_split_owned(runtime_reader, runtime_stream, &mut session).unwrap();
            let loaded = session
                .constructions
                .get("c-opt-skip")
                .expect("construction loaded");
            let tok = loaded
                .tokenizer
                .as_ref()
                .expect("required primary tokenizer must be loaded");
            assert!(
                tok.token_to_id("primary_tok").is_some(),
                "loaded tokenizer must come from the required primary slot"
            );
            assert!(
                tok.token_to_id("opt_expander").is_none(),
                "optional companion tokenizer must not be selected"
            );
            primary_tok_loaded_srv.store(true, Ordering::SeqCst);
        });

        write_frame(&mut engine_stream, &Command::Hello).unwrap();
        let _ = read_frame(&mut engine_stream).unwrap().unwrap();
        write_frame(
            &mut engine_stream,
            &Command::Start(Start {
                devices: String::new(),
                application: "sdxl".into(),
                package_interface: PathBuf::new(),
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
            }),
        )
        .unwrap();
        let _ = read_frame(&mut engine_stream).unwrap().unwrap();

        let make_binding = |path: &str, hdr: &ObjectRef| Binding {
            store: store_str.clone(),
            snapshot: hdr.id(),
            model_binding_path: path.into(),
            model_parameter_name: slot_leaf_name(path).into(),
            model: slot_leaf_name(path).into(),
            ..Binding::default()
        };

        write_frame(
            &mut engine_stream,
            &Command::Load(Box::new(Load {
                tensorfs: None,
                actor: String::new(),
                construction: "c-opt-skip".into(),
                devices: String::new(),
                models: vec![
                    make_binding("generate.models.edit_upsampler", &edit_upsampler_hdr),
                    make_binding("generate.models.expander", &expander_hdr),
                    make_binding("generate.models.expander_i2i", &expander_i2i_hdr),
                    make_binding("generate.models.expander_t2i", &expander_t2i_hdr),
                    make_binding("generate.models.image_encoder", &image_encoder_hdr),
                    make_binding("generate.models.magic_prompt_lora", &magic_prompt_hdr),
                    make_binding("generate.models.text_encoder", &cold_te_hdr),
                    make_binding("generate.models.model", &primary_hdr),
                ],
                attention_pin: String::new(),
            })),
        )
        .unwrap();

        let need_count = AtomicUsize::new(0);
        let load_reply = loop {
            let raw = read_frame(&mut engine_stream).unwrap().unwrap();
            let val: Value = serde_json::from_slice(&raw).unwrap();
            if val.get("event").and_then(Value::as_str) == Some("request") {
                let seq = val["seq"].as_u64().unwrap();
                let Request::ModelNeed(need) = Request::decode(val).unwrap() else {
                    panic!("expected Request::ModelNeed during Load");
                };
                assert_eq!(
                    need.manifest, primary_hdr.sha256,
                    "on_load must NEVER emit ModelNeed for optional companion slots or absent weight-bearing components (got components={:?})",
                    need.components
                );
                assert_eq!(need.components, vec!["tokenizer".to_owned()]);
                assert_eq!(need.object, primary_tok_ref.sha256);
                need_count.fetch_add(1, Ordering::SeqCst);
                store.put_bytes(&primary_tok_bytes).unwrap();
                write_frame(&mut engine_stream, &Answer::ok(seq)).unwrap();
                continue;
            }
            break val;
        };

        assert_eq!(load_reply["reply"], "load");
        assert_eq!(load_reply["ok"], true);
        assert_eq!(
            need_count.load(Ordering::SeqCst),
            1,
            "on_load must emit ModelNeed ONLY for the required tensorless tokenizer component"
        );

        drop(engine_stream);
        worker.join().unwrap();
        assert!(primary_tok_loaded.load(Ordering::SeqCst));
    }

    #[test]
    fn load_tokenizer_from_checkpoint_reads_local_weight_bearing_asset_and_skips_absent() {
        use std::sync::atomic::AtomicUsize;

        use tensorfs::format::{
            Body, ClassRef, Component, Dtype, Header, Location, ObjectRef, Tensor,
        };

        struct CountingFetcher {
            calls: AtomicUsize,
        }

        impl ObjectFetcher for CountingFetcher {
            fn ensure_component(
                &self,
                _checkpoint_id: &str,
                _component: Option<&str>,
                _object: &str,
            ) -> tensorfs::store::Result<()> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let tok_bytes = serde_json::to_vec(&json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": { "<unk>": 0, "weight_local": 1 },
                "unk_token": "<unk>"
            }
        }))
        .unwrap();
        let tok_ref = ObjectRef::of(&tok_bytes);
        let weight_ref = ObjectRef::of(&[0x33u8; 128]);
        let mut assets = BTreeMap::new();
        assets.insert("tokenizer.json".into(), tok_ref);
        let comp = Component {
            name: "model".into(),
            class: ClassRef::new("transformers", "5", "Qwen3VLModel"),
            tensors: vec![Tensor {
                key: "model.embed_tokens.weight".into(),
                dtype: Dtype::U8,
                shape: vec![128],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 128,
                }),
            }],
            assets,
            ..Default::default()
        };
        let hdr = Header::new(vec![weight_ref], None, vec![comp], BTreeMap::new()).unwrap();
        let hdr_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();

        let fetcher = Arc::new(CountingFetcher {
            calls: AtomicUsize::new(0),
        });
        let ck = store
            .checkpoint_by_digest(&hdr_ref.sha256)
            .unwrap()
            .with_fetcher(Arc::clone(&fetcher) as Arc<dyn ObjectFetcher>);

        // 1. Absent in store: must skip without triggering `ObjectFetcher::ensure_component`.
        assert!(load_tokenizer_from_checkpoint(&ck, &Binding::default()).is_none());
        assert_eq!(fetcher.calls.load(Ordering::SeqCst), 0);

        // 2. Once locally present in store: must load cleanly with zero network fetches.
        store.put_bytes(&tok_bytes).unwrap();
        let tok = load_tokenizer_from_checkpoint(&ck, &Binding::default())
            .expect("locally cached weight-bearing tokenizer.json must load");
        assert!(tok.token_to_id("weight_local").is_some());
        assert_eq!(fetcher.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn resolve_optional_prompt_slots_skip_checkpoint_assets_when_feature_disabled() {
        use std::sync::atomic::AtomicUsize;

        use minimax_h3::image_h3::{
            H3_IMAGE_PE_EDIT_TASK_ASSET, H3_IMAGE_PE_T2I_SYSTEM_ASSET, H3_IMAGE_PE_T2I_TASK_ASSET,
        };
        use tensorfs::format::{
            Body, ClassRef, Component, Dtype, Header, Location, ObjectRef, Tensor,
        };

        struct HealingCountingFetcher {
            store_path: PathBuf,
            blobs: BTreeMap<String, Vec<u8>>,
            calls: AtomicUsize,
        }

        impl ObjectFetcher for HealingCountingFetcher {
            fn ensure_component(
                &self,
                _checkpoint_id: &str,
                _component: Option<&str>,
                object: &str,
            ) -> tensorfs::store::Result<()> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                if let Some(bytes) = self.blobs.get(object) {
                    let store = Store::open(self.store_path.as_path())?;
                    let _ = store.put_bytes(bytes)?;
                }
                Ok(())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let spool = dir.path().join("spool");
        fs::create_dir_all(&spool).unwrap();
        let store = Store::open(store_dir.as_path()).unwrap();

        let make_weighted_asset_ck = |assets_in: Vec<(&str, Vec<u8>)>| -> (
            ObjectRef,
            Arc<Checkpoint>,
            Arc<HealingCountingFetcher>,
        ) {
            let mut assets = BTreeMap::new();
            let mut blobs = BTreeMap::new();
            for (name, bytes) in assets_in {
                let obj = ObjectRef::of(&bytes);
                blobs.insert(obj.sha256.clone(), bytes);
                assets.insert(name.to_owned(), obj);
            }
            let weight_ref = ObjectRef::of(&[0x77u8; 64]);
            let comp = Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "5", "PromptExpander"),
                tensors: vec![Tensor {
                    key: "model.weight".into(),
                    dtype: Dtype::U8,
                    shape: vec![64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 64,
                    }),
                }],
                assets,
                ..Default::default()
            };
            let hdr = Header::new(vec![weight_ref], None, vec![comp], BTreeMap::new()).unwrap();
            let hdr_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            let fetcher = Arc::new(HealingCountingFetcher {
                store_path: store_dir.clone(),
                blobs,
                calls: AtomicUsize::new(0),
            });
            let ck = Arc::new(
                store
                    .checkpoint_by_digest(&hdr_ref.sha256)
                    .unwrap()
                    .with_fetcher(Arc::clone(&fetcher) as Arc<dyn ObjectFetcher>),
            );
            (hdr_ref, ck, fetcher)
        };

        let (expander_ref, expander_ck, expander_fetcher) = make_weighted_asset_ck(vec![
            (
                H3_IMAGE_PE_T2I_SYSTEM_ASSET,
                b"You are a helpful prompt expander.".to_vec(),
            ),
            (H3_IMAGE_PE_T2I_TASK_ASSET, b"Expand: {}".to_vec()),
            (H3_IMAGE_PE_EDIT_TASK_ASSET, b"Edit: {}".to_vec()),
        ]);

        let sys_prompts_json = serde_json::to_vec(&json!({
            "text_to_image_brief": { "text": "custom brief" },
            "text_to_image_caption": { "text": "custom caption" },
            "image_to_image": { "text": "custom i2i" },
        }))
        .unwrap();
        let (magic_ref, magic_ck, magic_fetcher) =
            make_weighted_asset_ck(vec![("system_prompts.json", sys_prompts_json)]);

        let flux2_rf = store
            .put_bytes(&build_synthetic_flux2_header_cbor())
            .unwrap();
        let flux2_ck = Arc::new(store.checkpoint_by_digest(&flux2_rf.sha256).unwrap());
        let model = resolve_model(flux2_ck.header()).unwrap();

        let loaded = LoadedConstruction {
            application: "minimax_h3_image:app".into(),
            package_interface: None,
            model,
            dit_plan: None,
            primary_checkpoint: flux2_ck,
            vae_checkpoint: None,
            vae_explicit: false,
            audio_vae_checkpoint: None,
            pdd8_checkpoint: None,
            regenerate_lora_checkpoint: None,
            connectors_checkpoint: None,
            text_connector_checkpoint: None,
            flash_vsr_checkpoint: None,
            latent_upsampler_checkpoint: None,
            vocoder_checkpoint: None,
            text_encoder_binding: None,
            text_encoder_weights_fingerprint: None,
            upsampler_binding: None,
            edit_upsampler_binding: None,
            expander_binding: Some((
                PathBuf::from(expander_ref.id()),
                Some(store_dir.clone()),
                "model".into(),
                expander_ck,
            )),
            magic_prompt_lora_binding: Some((
                PathBuf::from(magic_ref.id()),
                Some(store_dir.clone()),
                "model".into(),
                magic_ck,
            )),
            tokenizer: None,
            tokenizer_2: None,
            slots: BTreeMap::new(),
            store_root: Some(store_dir),
            warm_level: None,
            warm_runner: Arc::new(ConstructionWarmCache::new()),
            face_identity_bindings: Default::default(),
        };

        let invoke = match sample_invoke_command("req-opt-slots", &spool) {
            Command::Invoke(inv) => *inv,
            _ => unreachable!(),
        };

        // Disabled feature flags MUST return None with ZERO checkpoint asset fetches.
        assert!(resolve_minimax_h3_image_expander(&loaded, &invoke, false).is_none());
        assert_eq!(
            expander_fetcher.calls.load(Ordering::SeqCst),
            0,
            "prompt_upsampling=false must never fetch expander checkpoint assets"
        );
        assert!(resolve_ideogram46_magic_prompt(&loaded, &invoke, false).is_none());
        assert_eq!(
            magic_fetcher.calls.load(Ordering::SeqCst),
            0,
            "magic_prompt=false must never fetch magic_prompt_lora checkpoint assets"
        );

        // Enabled feature flags MUST lazily load the assets via read-through fetch.
        let exp = resolve_minimax_h3_image_expander(&loaded, &invoke, true)
            .expect("prompt_upsampling=true must load expander slot");
        assert_eq!(exp.t2i_system, "You are a helpful prompt expander.");
        assert!(expander_fetcher.calls.load(Ordering::SeqCst) > 0);

        let mp = resolve_ideogram46_magic_prompt(&loaded, &invoke, true)
            .expect("magic_prompt=true must load magic_prompt_lora slot");
        assert_eq!(mp.systems.t2i_brief, "custom brief");
        assert!(magic_fetcher.calls.load(Ordering::SeqCst) > 0);
    }

    #[test]
    fn estimate_reference_tokens_uses_16px_latent_stride_per_reference_image() {
        assert_eq!(estimate_reference_tokens(1024, 1024, 0), 0);
        assert_eq!(estimate_reference_tokens(1024, 1024, 1), 4096);
        assert_eq!(estimate_reference_tokens(1024, 1024, 2), 8192);
        assert_eq!(estimate_reference_tokens(2048, 2048, 1), 16384);
    }

    #[test]
    fn fibo2_ref_edit_and_non_vmm_vae_headroom_evict_relayvsr_on_32gb_rtx5090() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        let fibo = fibo_2::Fibo2Model::edit_turbo();

        let t2i_geom = DenoiseGeometry::image_1024();
        let ref_geom = DenoiseGeometry::image_1024()
            .with_reference_tokens(estimate_reference_tokens(1024, 1024, 1));
        assert_eq!(ref_geom.reference_tokens, 4096);

        let t2i_act = fibo.estimate_activation_bytes(&t2i_geom);
        let ref_act = fibo.estimate_activation_bytes(&ref_geom);
        assert!(
            ref_act > t2i_act,
            "doubled ref-edit token sequence must increase activation estimate ({ref_act} vs {t2i_act})"
        );

        // Non-VMM shared Flux2Vae overhead accounts for bundled VAE weights + non-VMM runtime
        // pool/activations (+ ref-image VAE encode workspace when references are present).
        let bundled_vae_bytes = 168 * mib;
        let t2i_vae = non_vmm_vae_vram_overhead_bytes(
            ModelFamily::Fibo2,
            true,
            bundled_vae_bytes,
            Some(&t2i_geom),
        );
        let ref_vae = non_vmm_vae_vram_overhead_bytes(
            ModelFamily::Fibo2,
            true,
            bundled_vae_bytes,
            Some(&ref_geom),
        );
        assert_eq!(t2i_vae, bundled_vae_bytes + 1536 * mib);
        assert_eq!(ref_vae, bundled_vae_bytes + 2 * gib);
        assert_eq!(
            non_vmm_vae_vram_overhead_bytes(ModelFamily::Fibo2, false, bundled_vae_bytes, Some(&ref_geom)),
            0
        );
        // Non-shared-Flux2Vae models (e.g. P-H3-Image) only add bundled VAE weights, preserving
        // T2I co-residency with Qwen3-VL-4B on 32 GB GPUs.
        assert_eq!(
            non_vmm_vae_vram_overhead_bytes(
                ModelFamily::PH3Image,
                true,
                bundled_vae_bytes,
                Some(&t2i_geom),
            ),
            bundled_vae_bytes
        );

        // Simulate 32 GB RTX 5090 with idle RelayVSR (~6 GiB) leaving ~25.0 GiB live free VRAM:
        // Fibo-2 BF16 transformer (~15.4 GiB weights, ~15.9 GiB T2I verified_peak).
        let rtx5090_total = 32 * gib;
        let fibo_weight_bytes = 15 * gib + 410 * mib;
        let fibo_t2i_verified = 15 * gib + 920 * mib;
        let live_free_with_relayvsr = 25 * gib;

        let t2i_delta = request_geometry_peak_delta_bytes(t2i_act, t2i_act, &t2i_geom);
        let ref_delta = request_geometry_peak_delta_bytes(t2i_act, ref_act, &ref_geom);
        assert_eq!(t2i_delta, 0);
        assert!(ref_delta >= REF_EDIT_MIN_EXTRA_VRAM_BYTES);

        let t2i_effective_peak = fibo_t2i_verified + t2i_vae + t2i_delta;
        let ref_effective_peak = fibo_t2i_verified + ref_vae + ref_delta;

        let t2i_required =
            required_vram_headroom_bytes(t2i_effective_peak, fibo_weight_bytes, false, rtx5090_total);
        let ref_required =
            required_vram_headroom_bytes(ref_effective_peak, fibo_weight_bytes, false, rtx5090_total);
        assert!(
            ref_required > live_free_with_relayvsr,
            "Fibo-2 Ref Edit cold headroom ({ref_required}) must exceed live free VRAM with idle RelayVSR ({live_free_with_relayvsr}) so RelayVSR is evicted before step 1"
        );
        assert!(
            t2i_required < ref_required,
            "T2I headroom ({t2i_required}) should stay leaner than Ref Edit ({ref_required})"
        );

        // Even when Fibo-2 was already warm on GPU alongside idle RelayVSR (~9.5 GiB free),
        // switching to Ref Edit must demand > 9.5 GiB headroom so RelayVSR is evicted before denoise.
        let ref_warm_required =
            required_vram_headroom_bytes(ref_effective_peak, fibo_weight_bytes, true, rtx5090_total);
        let live_free_warm_fibo_plus_relayvsr = 9 * gib + 512 * mib;
        assert!(
            ref_warm_required > live_free_warm_fibo_plus_relayvsr,
            "warm Fibo-2 Ref Edit headroom ({ref_warm_required}) must exceed free VRAM alongside RelayVSR ({live_free_warm_fibo_plus_relayvsr})"
        );

        // High-res T2I (2048x2048) also scales activation + non-VMM VAE headroom above 1024x1024.
        let hires_geom = DenoiseGeometry::image_1024()
            .with_width(2048)
            .with_height(2048);
        let hires_act = fibo.estimate_activation_bytes(&hires_geom);
        let hires_delta = request_geometry_peak_delta_bytes(t2i_act, hires_act, &hires_geom);
        let hires_vae = non_vmm_vae_vram_overhead_bytes(
            ModelFamily::Fibo2,
            true,
            bundled_vae_bytes,
            Some(&hires_geom),
        );
        assert!(hires_delta > 0);
        assert!(hires_vae > t2i_vae);

        // `QwenImage2` accounts for `QwenImage21Vae` decode peak (~4 GiB at 4 MP default / 2048x2048,
        // ~1 GiB at 1024x1024) in `non_vmm_vae_vram_overhead_bytes`.
        let qwen_default_vae =
            non_vmm_vae_vram_overhead_bytes(ModelFamily::QwenImage2, true, 256 * mib, None);
        let qwen_1mp_vae = non_vmm_vae_vram_overhead_bytes(
            ModelFamily::QwenImage2,
            true,
            256 * mib,
            Some(&t2i_geom),
        );
        let qwen_4mp_vae = non_vmm_vae_vram_overhead_bytes(
            ModelFamily::QwenImage2,
            true,
            256 * mib,
            Some(&hires_geom),
        );
        assert_eq!(qwen_default_vae, 256 * mib + 4 * gib);
        assert_eq!(qwen_4mp_vae, 256 * mib + 4 * gib);
        assert_eq!(qwen_1mp_vae, 256 * mib + gib);
    }

    #[test]
    fn should_preserve_matching_te_and_fallback_llm_reclaim_ordering() {
        let gib = 1024u64 * 1024 * 1024;
        let total_h100 = 80 * gib; // 79 GiB usable

        // Warm GPU-resident incoming (`incoming_already_on_gpu = true`) preserves TE when within
        // usable capacity, even if `te_vram == 0`...
        assert!(should_preserve_matching_te(true, true, 60 * gib, 0, total_h100));
        assert!(should_preserve_matching_te(
            true,
            true,
            60 * gib,
            16 * gib,
            total_h100
        ));
        // ...but MUST NOT preserve TE when higher-res / ref-edit pushes `post_te + te_vram > usable`.
        assert!(!should_preserve_matching_te(
            true,
            true,
            66 * gib,
            16 * gib,
            total_h100
        ));

        // In fallback escalation (`has_idle_llm = !in_flight`), a cold switch whose sibling
        // demotion wasn't enough MUST reclaim idle LLM AFTER `DemoteSiblingToRam` and BEFORE
        // `HardEvictSibling` instead of hard-evicting siblings while pinning an idle LLM.
        let siblings = vec![SiblingVramCandidate {
            name: "moss-image".into(),
            last_used_seq: 10,
            residency: Some(WarmResidency::Gpu),
            warm_level: Some(Level::Gpu),
        }];
        let cold_fallback =
            plan_vram_pressure_evictions(8 * gib, 62 * gib, &siblings, true, false, false);
        assert_eq!(
            cold_fallback,
            vec![
                VramEvictionAction::DemoteSiblingToRam("moss-image".into()),
                VramEvictionAction::ReclaimIdleLlm,
                VramEvictionAction::HardEvictSibling("moss-image".into()),
            ]
        );
        // Warm fallback escalation (`incoming_already_on_gpu = true`) reclaims idle LLM first.
        let warm_fallback =
            plan_vram_pressure_evictions(8 * gib, 62 * gib, &siblings, true, false, true);
        assert_eq!(
            warm_fallback,
            vec![
                VramEvictionAction::ReclaimIdleLlm,
                VramEvictionAction::DemoteSiblingToRam("moss-image".into()),
                VramEvictionAction::HardEvictSibling("moss-image".into()),
            ]
        );
    }

    #[test]
    fn isolated_wasm_gpu_worker_hello_and_fail_closed_custom_kernel_guards() {
        let dir = tempfile::tempdir().expect("tempdir");
        let custom_iface = dir.path().join("custom-interface.json");
        fs::write(
            &custom_iface,
            serde_json::to_vec(&serde_json::json!({
                "format": "cozy.package.interface/1",
                "application": "acme:custom_kernel_pkg",
                "uses_custom_gpu_kernels": true,
                "entrypoints": [],
            }))
            .expect("serialize interface"),
        )
        .expect("write interface");

        // 1. Isolated worker advertises `cozy-wasm-gpu-worker/...`, `multi_lane == 0`, refuses
        //    `OpenLane`, and requires `wasm_module` in `Start`.
        let mut isolated = ExecutorSession::new(ServerConfig {
            isolated_custom_gpu_kernel_worker: true,
            disable_multi_lane: true,
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        let hello = isolated.on_hello();
        assert!(hello.ok);
        assert_eq!(hello.hello.multi_lane, 0);
        assert!(
            hello
                .hello
                .runtime_version
                .starts_with("cozy-wasm-gpu-worker/")
        );
        let open_lane = isolated.on_open_lane(executor_api::OpenLane {
            socket: dir.path().join("lane.sock"),
            lane_id: "lane-0".into(),
            devices: "cuda:0".into(),
        });
        assert!(!open_lane.ok);
        assert_eq!(open_lane.code, "unsupported");
        let start_no_wasm = isolated.on_start(executor_api::Start {
            devices: "cuda:0".into(),
            application: "acme:custom_kernel_pkg".into(),
            package_interface: custom_iface.clone(),
            ..executor_api::Start::default()
        });
        assert!(!start_no_wasm.ok);
        assert_eq!(start_no_wasm.code, "wasm_module_required");

        // 2. Shared non-isolated `cozy-runtime` refuses packages declaring
        //    `uses_custom_gpu_kernels: true` fail-closed.
        let mut shared = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        let refused = shared.on_start(executor_api::Start {
            devices: "cuda:0".into(),
            application: "acme:custom_kernel_pkg".into(),
            package_interface: custom_iface.clone(),
            ..executor_api::Start::default()
        });
        assert!(!refused.ok);
        assert_eq!(refused.code, "custom_gpu_kernel_isolation_required");

        // 3. Shared non-isolated `cozy-runtime` fails closed on unreadable/invalid
        //    `Start.package_interface` and refuses custom-GPU-kernel `Binding.package_interface`
        //    in `on_load`.
        let bad_iface = shared.on_start(executor_api::Start {
            devices: "cuda:0".into(),
            application: "acme:bad_iface".into(),
            package_interface: dir.path().join("does-not-exist.json"),
            ..executor_api::Start::default()
        });
        assert!(!bad_iface.ok);
        assert_eq!(bad_iface.code, "package_interface_invalid");

        let ok_start = shared.on_start(executor_api::Start {
            devices: "cuda:0".into(),
            application: "acme:pure".into(),
            ..executor_api::Start::default()
        });
        assert!(ok_start.ok);
        let load_refused = shared.on_load(executor_api::Load {
            construction: "c-custom".into(),
            tensorfs: None,
            actor: String::new(),
            devices: "cuda:0".into(),
            models: vec![executor_api::Binding {
                application: "acme:custom_kernel_pkg".into(),
                package_interface: custom_iface.display().to_string(),
                model_class: "CustomDit".into(),
                model_binding_path: "run.models.m".into(),
                model_parameter_name: "m".into(),
                components: vec![],
                store: String::new(),
                snapshot: String::new(),
                release: String::new(),
                package: "acme/custom".into(),
                model: String::new(),
                view: None,
                homes: Default::default(),
            }],
            attention_pin: String::new(),
        });
        assert!(!load_refused.ok);
        assert_eq!(load_refused.code, "custom_gpu_kernel_isolation_required");
    }

    #[test]
    fn default_denoise_geometry_and_non_vmm_vae_overhead_budget_4mp_and_2mp_defaults() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;

        for fam in [
            ModelFamily::PH3Image,
            ModelFamily::MinimaxH3Image,
            ModelFamily::QwenImage2,
            ModelFamily::Flux2,
            ModelFamily::Flux3Klein,
            ModelFamily::Krea2,
            ModelFamily::Ideogram46,
            ModelFamily::Sdxl,
        ] {
            let g = default_denoise_geometry_for_family(fam);
            assert_eq!(
                (g.width, g.height),
                (2048, 2048),
                "{fam:?} must default to 4 MP (2048x2048) on load"
            );
        }
        let moss_g = default_denoise_geometry_for_family(ModelFamily::MossImage);
        assert_eq!((moss_g.width, moss_g.height), (1440, 1440));
        let fibo_g = default_denoise_geometry_for_family(ModelFamily::Fibo2);
        assert_eq!((fibo_g.width, fibo_g.height), (1024, 1024));

        // When `geom == None` (idle authority accounting), 4 MP shared-Flux2Vae families budget
        // 3 GiB non-VMM VAE runtime overhead while 1 MP Fibo2 keeps 1536 MiB.
        assert_eq!(
            non_vmm_vae_vram_overhead_bytes(ModelFamily::Ideogram46, true, 168 * mib, None),
            168 * mib + 3 * gib
        );
        assert_eq!(
            non_vmm_vae_vram_overhead_bytes(ModelFamily::Flux2, true, 168 * mib, None),
            168 * mib + 3 * gib
        );
        assert_eq!(
            non_vmm_vae_vram_overhead_bytes(ModelFamily::Flux3Klein, true, 168 * mib, None),
            168 * mib + 3 * gib
        );
        assert_eq!(
            non_vmm_vae_vram_overhead_bytes(ModelFamily::Fibo2, true, 168 * mib, None),
            168 * mib + 1536 * mib
        );
    }

    #[test]
    fn required_vram_headroom_accounts_for_evicted_vmm_pages_on_warm_gpu_runner() {
        let gib = 1024u64 * 1024 * 1024;
        let total_5090 = 32 * gib;
        let peak = 24 * gib;
        let weights = 20 * gib;

        // Fully resident VMM weights (20 GiB on GPU) only demand activation + safety headroom.
        let full_resident =
            required_vram_headroom_for_resident_bytes(peak, weights, weights, true, total_5090);
        // Evicted VMM weights (0 B currently mapped on GPU despite `WarmResidency::Gpu`) MUST
        // demand the full cold peak + safety headroom so siblings/TEs are cleared before reload.
        let evicted_vmm =
            required_vram_headroom_for_resident_bytes(peak, weights, 0, true, total_5090);
        let cold = required_vram_headroom_bytes(peak, weights, false, total_5090);
        assert_eq!(evicted_vmm, cold);
        assert!(evicted_vmm > full_resident + 15 * gib);

        // Partial VMM residency (8 GiB mapped out of 20 GiB) demands the unmapped 12 GiB + acts.
        let partial =
            required_vram_headroom_for_resident_bytes(peak, weights, 8 * gib, true, total_5090);
        assert!(partial > full_resident);
        assert!(partial < evicted_vmm);
    }

    #[test]
    fn non_vmm_utility_families_cannot_demote_to_host_ram_and_evict_to_cold() {
        for fam in [
            ModelFamily::BiRefNet,
            ModelFamily::UpscaleDat2,
            ModelFamily::FaceIdentity,
        ] {
            assert!(
                !family_supports_host_ram_demotion(fam),
                "non-VMM utility family {fam:?} must evict to Cold instead of stranding HostRam"
            );
        }
        for fam in [
            ModelFamily::Flux2,
            ModelFamily::Fibo2,
            ModelFamily::Krea2,
            ModelFamily::Ideogram46,
            ModelFamily::Flux3Klein,
        ] {
            assert!(family_supports_host_ram_demotion(fam));
        }

        // Verify WarmCacheDemoter drops non-VMM utility runners to Cold (is_host_ram_resident == false)
        // and updates NodeDaemonState's `vram_authority` to `ModelResidencyTier::Cold`.
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            use crate::warm_cache::WarmRunnerKey;

            let authority = Arc::new(GpuMemoryAuthority::new());
            let node = NodeDaemonState::with_authority(Arc::clone(&authority), &[0]);
            let gpu0 = authority.get_or_create_device(0, 32 * 1024 * 1024 * 1024);
            let warm_runner = Arc::new(ConstructionWarmCache::new());
            let key = WarmRunnerKey::new(
                ModelFamily::BiRefNet,
                0,
                32 * 1024 * 1024 * 1024,
                "birefnet-sha",
                "",
                strassen::adapter::QuantPolicy::force_bf16(),
            );
            warm_runner.insert(key, ());
            gpu0.set_model_residency(
                "birefnet",
                ModelResidencyTier::Gpu,
                512 * 1024 * 1024,
                768 * 1024 * 1024,
                512 * 1024 * 1024,
                1,
            );
            node.register_demotable_model(
                1,
                Arc::new(WarmCacheDemoter {
                    construction: "birefnet".into(),
                    family: ModelFamily::BiRefNet,
                    warm_runner: Arc::downgrade(&warm_runner),
                    fallback_gpu_id: 0,
                    estimated_vram_bytes: 512 * 1024 * 1024,
                }),
            );

            let freed = node.demote_sibling_model_on_gpu(0, "birefnet", 2);
            assert_eq!(freed, Some(512 * 1024 * 1024));
            assert_eq!(warm_runner.residency(), None);
            let rec = gpu0.model("birefnet").expect("tracked in authority");
            assert_eq!(rec.residency, ModelResidencyTier::Cold);
            assert_eq!(rec.weight_vram_bytes, 0);
            assert_eq!(rec.host_ram_bytes, 0);
        }
    }

    #[test]
    fn on_load_1mp_fallback_handles_schedule_window_shortfall_and_skips_video_and_sub_1mp() {
        // 1. `fallback_1mp_image_geometry` fires ONLY for >1 MP single-frame image defaults,
        //    preserving `text_tokens`, and returns `None` for video or <=1 MP defaults.
        let ph3_fb = fallback_1mp_image_geometry(&default_denoise_geometry_for_family(
            ModelFamily::PH3Image,
        ))
        .expect("4 MP PH3Image must offer 1 MP fallback");
        assert_eq!((ph3_fb.width, ph3_fb.height, ph3_fb.text_tokens), (1024, 1024, 128));
        assert!(fallback_1mp_image_geometry(&default_denoise_geometry_for_family(
            ModelFamily::MossImage
        ))
        .is_some());
        assert!(fallback_1mp_image_geometry(&default_denoise_geometry_for_family(
            ModelFamily::Fibo2
        ))
        .is_none());
        assert!(fallback_1mp_image_geometry(&default_denoise_geometry_for_family(
            ModelFamily::RelayVsr
        ))
        .is_none());
        for video_fam in [
            ModelFamily::MinimaxH3,
            ModelFamily::Ltx25,
            ModelFamily::HyNomas,
            ModelFamily::Kandinsky6,
        ] {
            assert!(
                fallback_1mp_image_geometry(&default_denoise_geometry_for_family(video_fam))
                    .is_none(),
                "video family {video_fam:?} must never fall back to 1 MP image geometry"
            );
        }

        // 2. When `pinned + act_4mp < budget < pinned + act_4mp + max_block_bytes`,
        //    `VmmBudget::new` succeeds at 4 MP but `build_block_stream_schedule` fails; `on_load`
        //    must retry the full budget+schedule+verify pipeline at 1 MP and succeed!
        let flux_model = Flux2Model::dev();
        let weights = CheckpointResolver::synthetic_bf16(&flux_model).unwrap();
        let geom_4mp = default_denoise_geometry_for_family(ModelFamily::Flux2);
        let geom_1mp = fallback_1mp_image_geometry(&geom_4mp).unwrap();
        let act_4mp = DitArchitecture::estimate_activation_bytes(&flux_model, &geom_4mp);
        let act_1mp = DitArchitecture::estimate_activation_bytes(&flux_model, &geom_1mp);
        let max_block = weights.blocks.iter().map(|b| b.aligned_bytes).max().unwrap();
        let tight_budget = weights.pinned.aligned_bytes + act_4mp + (max_block / 2);
        assert!(VmmBudget::new(tight_budget, weights.pinned.aligned_bytes, act_4mp).is_ok());
        assert!(tight_budget < weights.pinned.aligned_bytes + act_4mp + max_block);
        assert!(tight_budget > weights.pinned.aligned_bytes + act_1mp + max_block);

        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2-tight-fallback.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();
        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "cuda:0".into(),
                    application: "flux-2".into(),
                    gpu_memory_limit: Some(tight_budget),
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );
        let load_reply = session
            .handle_command(sample_load_command(&header_path))
            .unwrap();
        assert!(
            load_reply.ok,
            "on_load must fall back to 1 MP when 4 MP stream_window < max_block: {:?}",
            load_reply.detail
        );
        let loaded = session.constructions.get("c1").unwrap();
        assert_eq!(
            loaded.dit_plan.as_ref().unwrap().default_activation_bytes,
            act_1mp
        );
    }

    #[test]
    fn llm_donor_record_rpc_snapshot_none_clears_warm_resident_tes() {
        let cache = SharedLlmClientCache::new();
        let te = WarmLoadedTeEntry {
            snapshot: PathBuf::from("sha256:deadbeef"),
            component: Some("text_encoder".into()),
            weights_fingerprint: Some("fp-te-a".into()),
        };
        let snap = LlmMemorySnapshot {
            loaded_constructions: 1,
            resident_weight_bytes: 4 * 1024 * 1024 * 1024,
            ..Default::default()
        };
        cache.record_warm_resident_te(Some(te), 8, Some(&snap));
        cache.record_memory_snapshot(Some(snap));
        assert!(cache.has_loaded_text_encoder(
            Path::new("sha256:deadbeef"),
            "text_encoder",
            Some("fp-te-a")
        ));

        let donor = make_llm_vram_donor(&cache, 0);
        donor.record_rpc_snapshot(None);
        assert!(cache.last_memory_snapshot().is_none());
        assert!(
            !cache.has_loaded_text_encoder(
                Path::new("sha256:deadbeef"),
                "text_encoder",
                Some("fp-te-a")
            ),
            "donor teardown/crash reset (None) must clear warm_resident_tes"
        );
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn on_map_ram_on_non_vmm_multi_gpu_evicts_exact_device_and_stays_cold_when_idempotent() {
        use crate::warm_cache::WarmRunnerKey;

        let dir = tempfile::tempdir().unwrap();
        let biref_manifest = birefnet::BiRefNetConfig::tiny_test()
            .canonical_manifest()
            .unwrap();
        let biref_path = dir.path().join("birefnet-multigpu.cozytensors");
        fs::write(
            &biref_path,
            build_header_cbor_for_manifest("model", "BiRefNet", &biref_manifest),
        )
        .unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "cuda:0,cuda:1".into(),
                    application: "bi-ref-net".into(),
                    gpu_memory_limit: Some(24 * 1024 * 1024 * 1024),
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );
        assert!(
            session
                .handle_command(Command::Load(Box::new(Load {
                    construction: "biref-gpu1".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: "cuda:0,cuda:1".into(),
                    models: vec![Binding {
                        model_class: "BiRefNet".into(),
                        snapshot: biref_path.to_string_lossy().into_owned(),
                        ..Default::default()
                    }],
                    attention_pin: String::new(),
                })))
                .unwrap()
                .ok
        );

        let gpu0 = session
            .vram_authority()
            .get_or_create_device(0, 24 * 1024 * 1024 * 1024);
        let gpu1 = session
            .vram_authority()
            .get_or_create_device(1, 24 * 1024 * 1024 * 1024);
        let key_gpu1 = WarmRunnerKey::new(
            ModelFamily::BiRefNet,
            1,
            24 * 1024 * 1024 * 1024,
            "biref-sha",
            "",
            strassen::adapter::QuantPolicy::force_bf16(),
        );
        session
            .constructions
            .get("biref-gpu1")
            .unwrap()
            .warm_runner
            .insert(key_gpu1, ());
        gpu1.set_model_residency(
            "biref-gpu1",
            ModelResidencyTier::Gpu,
            512 * 1024 * 1024,
            768 * 1024 * 1024,
            512 * 1024 * 1024,
            1,
        );

        // First Map(Level::Ram): must evict GPU 1's non-VMM runner to Cold on GPU 1 specifically
        // (not just session_devs[0] == GPU 0)!
        let reply1 = session
            .handle_command(Command::Map(Map {
                construction: "biref-gpu1".into(),
                level: Level::Ram,
                ..Default::default()
            }))
            .unwrap();
        assert!(reply1.ok);
        assert_eq!(reply1.fields.get("residency"), Some(&json!("cold")));
        assert_eq!(
            session.constructions["biref-gpu1"].warm_level,
            None,
            "evicted non-VMM runner must clear warm_level to None"
        );
        let rec1 = gpu1
            .model("biref-gpu1")
            .expect("GPU 1 record must be updated via evicted_dev");
        assert_eq!(rec1.residency, ModelResidencyTier::Cold);
        assert_eq!(rec1.weight_vram_bytes, 0);
        assert_eq!(rec1.host_ram_bytes, 0);
        assert!(gpu0.model("biref-gpu1").is_none());

        // Second idempotent Map(Level::Ram) on already-Cold non-VMM construction must NOT
        // resurrect `warm_level = Some(Level::Ram)` or `ModelResidencyTier::HostRam`.
        let reply2 = session
            .handle_command(Command::Map(Map {
                construction: "biref-gpu1".into(),
                level: Level::Ram,
                ..Default::default()
            }))
            .unwrap();
        assert!(reply2.ok);
        assert_eq!(reply2.fields.get("residency"), Some(&json!("cold")));
        assert_eq!(session.constructions["biref-gpu1"].warm_level, None);
        assert_eq!(
            gpu1.model("biref-gpu1").map(|r| r.residency),
            Some(ModelResidencyTier::Cold)
        );
    }

    #[test]
    fn hello_advertises_truthful_compiled_parallel_capabilities() {
        let mut session = ExecutorSession::new(ServerConfig {
            cpu_smoke_mode: true,
            ..ServerConfig::default()
        });
        let hello = session.handle_command(Command::Hello).expect("hello reply");
        assert!(hello.ok);
        #[cfg(feature = "cuda")]
        {
            let families: Vec<&str> = hello
                .hello
                .parallel_capabilities
                .iter()
                .map(|c| c.family.as_str())
                .collect();
            assert_eq!(
                families,
                vec!["minimax-h3", "minimax-h3-image", "ltx25", "kandinsky-6"]
            );
            let h3 = hello
                .hello
                .parallel_capabilities
                .iter()
                .find(|c| c.family == "minimax-h3")
                .unwrap();
            assert!(!h3.entrypoints.iter().any(|ep| ep == "latent_upscale"));
        }
        #[cfg(not(feature = "cuda"))]
        assert!(
            hello.hello.parallel_capabilities.is_empty(),
            "non-CUDA runtime builds must advertise empty parallel_capabilities (fail closed)"
        );
    }

    #[test]
    fn invoke_multi_gpu_target_devices_fails_closed_with_unsupported_multi_gpu() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2.header.cbor");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();
        let spool = dir.path().join("spool");

        let mut invoke = match sample_invoke_command("req-multi-gpu", &spool) {
            Command::Invoke(inv) => *inv,
            _ => unreachable!(),
        };
        invoke.target_devices = vec![0, 1];

        let frames = round_trip_commands(
            vec![
                sample_start_command(),
                sample_load_command(&header_path),
                Command::PrepareRequest(PrepareRequest {
                    request_id: "req-multi-gpu".into(),
                    construction: "c1".into(),
                    entrypoint: "generate_turbo".into(),
                    payload: Json(json!({ "width": 512, "height": 512, "steps": 4 })),
                    attention_kernel: String::new(),
                    bits: 8,
                    input_metadata: BTreeMap::new(),
                }),
                Command::Invoke(Box::new(invoke)),
            ],
            ServerConfig {
                cpu_smoke_mode: true,
                ..ServerConfig::default()
            },
        );
        let reply = frames.last().expect("invoke reply");
        assert_eq!(reply.reply, "invoke");
        assert!(reply.ok, "typed refusal must keep daemon healthy");
        assert!(reply.quiescent, "typed refusal must stay quiescent");
        assert_eq!(reply.request_id, "req-multi-gpu");
        let outcome = reply.outcome.as_ref().expect("typed Outcome");
        assert_eq!(outcome.terminal, "refused");
        assert_eq!(outcome.origin, "runtime");
        assert_eq!(outcome.code, "unsupported_multi_gpu");
        assert!(
            outcome.message.contains("[0, 1]") && outcome.message.contains("flux2/generate_turbo"),
            "refusal must name devices and family/entrypoint, got: {}",
            outcome.message
        );
        assert!(
            !spool.join(RESULT_DOCUMENT).exists(),
            "fail-closed refusal must never execute single-GPU fallback on GPU 0"
        );
    }

    #[test]
    fn invoke_multi_gpu_start_devices_fallback_fails_closed_with_unsupported_multi_gpu() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2.header.cbor");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();
        let spool = dir.path().join("spool-fallback");

        let mut start = match sample_start_command() {
            Command::Start(s) => s,
            _ => unreachable!(),
        };
        start.devices = "0,1".into();

        let frames = round_trip_commands(
            vec![
                Command::Start(start),
                sample_load_command(&header_path),
                Command::PrepareRequest(PrepareRequest {
                    request_id: "req-multi-start".into(),
                    construction: "c1".into(),
                    entrypoint: "generate_turbo".into(),
                    payload: Json(json!({ "width": 512, "height": 512, "steps": 4 })),
                    attention_kernel: String::new(),
                    bits: 8,
                    input_metadata: BTreeMap::new(),
                }),
                sample_invoke_command("req-multi-start", &spool),
            ],
            ServerConfig {
                cpu_smoke_mode: true,
                ..ServerConfig::default()
            },
        );
        let reply = frames.last().expect("invoke reply");
        assert!(reply.ok && reply.quiescent);
        let outcome = reply.outcome.as_ref().expect("typed Outcome");
        assert_eq!(outcome.terminal, "refused");
        assert_eq!(outcome.code, "unsupported_multi_gpu");
        assert!(
            !spool.join(RESULT_DOCUMENT).exists(),
            "multi-GPU Start.devices fallback must fail closed rather than collapsing to GPU 0"
        );
    }

    #[test]
    fn invoke_invalid_target_devices_negative_or_duplicate_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2.header.cbor");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        for (req_id, bad_devs) in [
            ("req-neg-dev", vec![-1]),
            ("req-dup-dev", vec![0, 0]),
        ] {
            let spool = dir.path().join(req_id);
            let mut invoke = match sample_invoke_command(req_id, &spool) {
                Command::Invoke(inv) => *inv,
                _ => unreachable!(),
            };
            invoke.target_devices = bad_devs;
            let frames = round_trip_commands(
                vec![
                    sample_start_command(),
                    sample_load_command(&header_path),
                    Command::Invoke(Box::new(invoke)),
                ],
                ServerConfig {
                    cpu_smoke_mode: true,
                    ..ServerConfig::default()
                },
            );
            let reply = frames.last().expect("invoke reply");
            assert!(reply.ok && reply.quiescent);
            let outcome = reply.outcome.as_ref().expect("typed Outcome");
            assert_eq!(outcome.terminal, "refused");
            assert_eq!(outcome.code, "invalid_target_devices");
        }
    }

    #[test]
    fn resolve_and_validate_invoke_devices_blocks_multi_token_start_devices_under_single_cvd() {
        // Regression test: `Start.devices = "0,1"` under single-GPU `CUDA_VISIBLE_DEVICES="0"`
        // MUST fail closed with `UnsupportedMultiGpu` rather than collapsing `[0, 0] -> [0]`!
        let err = resolve_and_validate_invoke_devices(
            "0,1",
            &[],
            Some("0"),
            Some("flux2"),
            "generate",
            "flux2/generate",
        )
        .unwrap_err();
        assert!(matches!(err, InvokeDeviceError::UnsupportedMultiGpu(_)));

        let uuid_err = resolve_and_validate_invoke_devices(
            "GPU-aaaa,GPU-bbbb",
            &[],
            Some("GPU-aaaa"),
            Some("minimax-h3"),
            "generate",
            "minimax-h3/generate",
        )
        .unwrap_err();
        assert!(matches!(uuid_err, InvokeDeviceError::UnsupportedMultiGpu(_)));

        // Non-Ulysses entrypoints on Ulysses families (`minimax-h3/latent_upscale`,
        // `kandinsky-6/upscale`) MUST always fail closed even under `--features cuda`!
        for (fam, ep) in [("minimax-h3", "latent_upscale"), ("kandinsky-6", "upscale")] {
            let label = format!("{fam}/{ep}");
            let res = resolve_and_validate_invoke_devices(
                "0,1",
                &[0, 1],
                Some("0,1"),
                Some(fam),
                ep,
                &label,
            );
            assert!(
                matches!(res, Err(InvokeDeviceError::UnsupportedMultiGpu(_))),
                "{label} must fail closed on multi-GPU"
            );
        }

        // The 4 wired flagship Ulysses families admit multi-GPU under `--features cuda` and fail
        // closed under `--no-default-features`!
        for (fam, ep) in [
            ("minimax-h3", "generate"),
            ("minimax-h3-image", "generate"),
            ("ltx25", "generate"),
            ("kandinsky-6", "generate"),
        ] {
            let label = format!("{fam}/{ep}");
            let res = resolve_and_validate_invoke_devices(
                "0,1",
                &[0, 1],
                Some("0,1"),
                Some(fam),
                ep,
                &label,
            );
            #[cfg(feature = "cuda")]
            assert_eq!(res.unwrap(), ("0,1".to_owned(), vec![0, 1]));
            #[cfg(not(feature = "cuda"))]
            assert!(matches!(res, Err(InvokeDeviceError::UnsupportedMultiGpu(_))));
        }

        // Single-device `Start.devices` and logical `Invoke.target_devices` under partitioned,
        // reordered, or UUID `CUDA_VISIBLE_DEVICES` masks must round-trip without double-remapping.
        assert_eq!(
            resolve_and_validate_invoke_devices(
                "1",
                &[],
                Some("1"),
                Some("flux2"),
                "generate",
                "flux2/generate",
            )
            .unwrap(),
            ("1".to_owned(), vec![0])
        );
        for (cvd, logical, expected_spec) in [
            (Some("1"), 0, "1"),
            (Some("1,2"), 1, "2"),
            (Some("1,0"), 0, "1"),
            (Some("GPU-aaaa,GPU-bbbb"), 1, "GPU-bbbb"),
            (None, 1, "1"),
        ] {
            let (devices, target_devs) = resolve_and_validate_invoke_devices(
                "",
                &[logical],
                cvd,
                Some("flux2"),
                "generate",
                "flux2/generate",
            )
            .unwrap();
            assert_eq!(devices, expected_spec);
            assert_eq!(target_devs, vec![logical]);
            assert_eq!(
                resolve_cuda_device_ordinal(&devices, cvd),
                target_devs[0],
                "downstream resolve_cuda_device_ordinal must preserve logical ordinal {logical} under CVD={cvd:?}"
            );
        }
        assert_eq!(
            resolve_and_validate_invoke_devices("", &[], None, None, "quantize", "quantize")
                .unwrap(),
            (String::new(), Vec::new())
        );

        // Negative and duplicate `Invoke.target_devices` fail closed with `InvalidTargetDevices`.
        assert!(matches!(
            resolve_and_validate_invoke_devices("0", &[-1], None, None, "run", "wasm/run"),
            Err(InvokeDeviceError::InvalidTargetDevices(_))
        ));
        assert!(matches!(
            resolve_and_validate_invoke_devices("0", &[0, 0], None, None, "run", "wasm/run"),
            Err(InvokeDeviceError::InvalidTargetDevices(_))
        ));
        assert!(matches!(
            resolve_and_validate_invoke_devices("0", &[0, 1], None, None, "run", "wasm/run"),
            Err(InvokeDeviceError::UnsupportedMultiGpu(_))
        ));
    }

    #[test]
    fn invoke_quantize_with_multi_gpu_or_invalid_target_devices_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let spool = dir.path().join("spool-quant");

        for (req_id, bad_devs, expected_code) in [
            ("req-quant-multi", vec![0, 1], "unsupported_multi_gpu"),
            ("req-quant-neg", vec![-1], "invalid_target_devices"),
            ("req-quant-dup", vec![1, 1], "invalid_target_devices"),
        ] {
            let mut invoke = match sample_invoke_command(req_id, &spool) {
                Command::Invoke(inv) => *inv,
                _ => unreachable!(),
            };
            invoke.entrypoint = api::interface::RECIPES.into();
            invoke.target_devices = bad_devs;
            let frames = round_trip_commands(
                vec![sample_start_command(), Command::Invoke(Box::new(invoke))],
                ServerConfig {
                    cpu_smoke_mode: true,
                    ..ServerConfig::default()
                },
            );
            let reply = frames.last().expect("invoke reply");
            assert!(reply.ok && reply.quiescent);
            let outcome = reply.outcome.as_ref().expect("typed Outcome");
            assert_eq!(outcome.terminal, "refused");
            assert_eq!(outcome.code, expected_code);
        }
    }
}
