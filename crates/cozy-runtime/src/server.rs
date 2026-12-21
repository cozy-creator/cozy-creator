//! Drop-in `executor-api` IPC server speaking TensorD's exact 4-byte big-endian length-prefixed
//! JSON wire protocol (`executor_api::{read_frame, write_frame, Frame, Hello, Outcome, ...}`) over
//! cross-platform `platform::ipc` transport (Unix domain sockets on Linux/macOS, overlapped Windows
//! Named Pipes on Windows).
//!
//! Handles every `executor_api::Command` (`Hello`, `Start`, `Load`, `PrepareRequest`, `Cancel`,
//! `Invoke`, `Map`, `Release`, `Preview`, `Fork`) with zero Python or PyTorch runtime overhead,
//! executing real `flux-2` and `sdxl` inference pipelines with live progress frames, PNG spool
//! artifacts, and canonical `result.canonical` + SHA-256 `ResultRef` output.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
#[cfg(feature = "cuda")]
use std::sync::Weak;
use std::time::{Duration, Instant};

pub use executor_api::{
    CUDA_CONTEXT_POISONED_CODE, MAX_FRAME, frame_cuda_poisoned_reason, is_sticky_cuda_fault,
    read_frame, write_frame,
};
use executor_api::{
    Answer, CheckpointItem, Command, Event, Frame, Hello, Kind, Level, LoadFacts, Metrics, Outcome,
    Output, RESULT_DOCUMENT, Residency, ResidencyTier, ResidentModel, ResultRef, StagePhase,
    SubstepProgress, SEALED_ENV_NAMES,
};
use platform::ipc::{LocalListener, LocalStream};
use platform::process::{Birth, Exact};
use serde::Serialize;
use serde_json::{Value, json};
use tensorfs::sha256::hex_digest;
use tensorfs::store::{Checkpoint, ObjectFetcher, ReadOnlyStore};

use face_swap::{FaceIdentityBindings, extract_face_identity_bindings};
use crate::host_binding::{
    AppBinding, AppOutputs, LoadCtx, PrepareMeta, ResolvePreparedError, RunCtx, RunPolicies,
};
use crate::llm_client::{
    CancelFlag, LlmClientConfig, ModelNeedRelay, SharedLlmClientCache,
};
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
use crate::llm_client::{CozyLlamaClient, LlmMemorySnapshot, PreLlmVramHost, WarmLoadedTeEntry};
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
use crate::llm_client::{
    SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES, shared_daemon_socket_path,
    soft_unload_verified_freed_with_rpc, terminate_shared_daemon_pid,
};
use crate::media_io::ImageFormat;
use crate::plugin_host::{ResolvedCheckpoint, resolve_checkpoint};
use crate::model_need::{
    AnswerDemux, FrameSink, IpcObjectFetcher, SharedWriter, SwappableObjectFetcher,
};
use crate::worker_state::WorkerState;
use crate::pre_encode::PreEncodeRequestGuard;
use crate::quantize::{self, QuantizeRequest};
use crate::gpu_residency::{
    DeviceAdmissionError, GangVramReservation, GpuDeviceResidency, LlmMemorySource,
    LlmSidecarResidency, ModelResidencyTier, NodeGpuResidency as GpuMemoryAuthority,
    RegimeWeightProfile, query_physical_gpu_uuid,
};
use crate::warm_cache::{
    ConstructionWarmCache, WarmDemoteOutcome, WarmResidency, component_weights_fingerprint,
};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::warm_cache::{SharedFlux2VaeCache, WarmRunner};
use cozy_wasm_host::{
    CancelSignal, CompiledPlugin, EventSink, HostError, LlmRequest, LlmResponse,
    MAX_RESULT_JSON_BYTES, PluginHostBackend, PluginInvokeContext, WIT_PLUGIN_CONTRACT_VERSION,
    WasmError, WasmHostEvent, WasmSandboxConfig,
};
use strassen::internal::graph::{
    BlockStreamSchedule, ScheduleVerification, VmmBudget, build_block_stream_schedule,
    verify_schedule,
};
use strassen::internal::kernels::{KernelRegistry, QuantLane, SmArch};
use strassen::DenoiseGeometry;
use strassen::internal::tokenizer::Tokenizer;
use strassen::internal::weights::{CheckpointResolver, ResolvedModelWeights};
#[cfg(any(test, feature = "cuda"))]
use strassen::plan::CudaFallbackWorkspaceResolver;
#[cfg(feature = "cuda")]
use strassen::plan::CudaWorkspaceResolver;
#[cfg(any(test, all(feature = "metal", not(feature = "cuda"))))]
use strassen::plan::MetalWorkspaceResolver;
#[cfg(test)]
use strassen::plan::TapeOp;
use strassen::plan::{
    AdmissionError, AdmissionReservation, DevicePrepPlan, DryRunTape, OfflineUnknownResolver,
    PlanUnknown, WorkspaceResolver,
};
use strassen::{Error, Result};

/// Default consumer-GPU VRAM budget (6 GiB) when TensorD does not supply a cap.
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// Optional in-process hook handling `cozy:plugin/host@0.2.0.call` when running outside
/// Engine's `ChildCall` broker (for example in standalone socket mode or contract tests).
pub type BuiltinHandler =
    Arc<dyn Fn(&str, &str) -> std::result::Result<String, String> + Send + Sync>;

/// Pre-LLM VRAM host wired onto [`SharedLlmClientCache`] during GPU invokes (Tier 1/2 relief).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
struct ServerPreLlmVramHost {
    siblings: Vec<(String, Arc<ConstructionWarmCache>)>,
    vram_authority: Arc<GpuMemoryAuthority>,
    prewarm: Option<Arc<BackgroundPrewarmCoordinator>>,
    #[cfg(any(feature = "cuda", feature = "metal"))]
    shared_flux2_vae: SharedFlux2VaeCache,
}

#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
impl PreLlmVramHost for ServerPreLlmVramHost {
    fn trim_ephemeral_pools(&self, device: i32) -> u64 {
        #[cfg(feature = "cuda")]
        { crate::gpu_residency::trim_gpu_fast(device) }
        #[cfg(not(feature = "cuda"))]
        { let _ = device; 0 }
    }

    fn demote_idle_siblings_until(&self, device: i32, should_stop: &dyn Fn() -> bool) -> usize {
        if should_stop() { return 0; }
        let dev_ctx = self.vram_authority.device(device);
        let mut candidates: Vec<(u64, &Arc<ConstructionWarmCache>)> = self
            .siblings
            .iter()
            .filter_map(|(name, cache)| {
                let on_dev = cache.cached_key().is_some_and(|k| k.device == device);
                let leased = cache.is_leased() || dev_ctx.as_ref().is_some_and(|ctx| ctx.has_active_lease(name));
                (on_dev && !leased && cache.residency() == Some(WarmResidency::Gpu))
                    .then(|| (cache.last_used_seq().unwrap_or(0), cache))
            })
            .collect();
        candidates.sort_by_key(|(seq, _)| *seq);

        let mut demoted = 0usize;
        for (_seq, cache) in candidates {
            if should_stop() { return demoted; }
            #[cfg(any(feature = "cuda", feature = "metal"))]
            let outcome = cache.demote_to_ram_or_evict(WarmRunner::supports_host_ram_demotion, WarmRunner::demote);
            #[cfg(not(any(feature = "cuda", feature = "metal")))]
            let outcome = cache.demote_to_ram_or_evict(|_| true, |_| {});
            if outcome.is_changed() {
                demoted += 1;
                #[cfg(feature = "cuda")]
                let _ = crate::gpu_residency::trim_gpu_fast(device);
            }
        }
        #[cfg(any(feature = "cuda", feature = "metal"))]
        if !should_stop() && self.shared_flux2_vae.count_on_device(device) > 0 {
            for entry in self.shared_flux2_vae.take_device(device) {
                let _ = entry.engine.release_ephemeral_buffers_reporting();
                let _ = entry.engine.reclaim_own_vmm_weights();
                drop(entry);
                demoted += 1;
            }
            #[cfg(feature = "cuda")]
            let _ = crate::gpu_residency::trim_gpu_fast(device);
        }
        demoted
    }

    fn evict_idle_host_ram_siblings_until(&self, should_stop: &dyn Fn() -> bool) -> usize {
        if should_stop() { return 0; }
        let mut evicted = self.prewarm.as_ref().map_or(0, |p| p.clear_retained_except(None));
        if should_stop() { return evicted; }
        let mut candidates: Vec<(u64, &Arc<ConstructionWarmCache>)> = self.siblings.iter().filter_map(|(name, cache)| {
            let dev = cache.cached_key()?.device;
            let leased = cache.is_leased() || self.vram_authority.device(dev).is_some_and(|c| c.has_active_lease(name));
            (!leased && cache.residency() == Some(WarmResidency::HostRam))
                .then(|| (cache.last_used_seq().unwrap_or(0), cache))
        }).collect();
        candidates.sort_by_key(|(seq, _)| *seq);
        for (_seq, cache) in candidates {
            if should_stop() { break; }
            if cache.demote_to_ram_or_evict(|_| false, |_| {}).is_changed() { evicted += 1; }
        }
        evicted
    }
}

#[derive(Default)]
struct LoadPrewarmEngineCell(#[cfg(feature = "cuda")] std::cell::OnceCell<Option<Arc<strassen::engine::Engine>>>);

/// Configuration for the `cozy-runtime` executor server process.
#[derive(Clone)]
pub struct ServerConfig {
    /// Fallback planning VRAM budget used when no explicit cap is supplied and live CUDA
    /// device memory cannot be queried (e.g. CPU-only builds).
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
    pub kernel_cache: Option<PathBuf>,
    pub sidecar_path: Option<PathBuf>,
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
    /// Optional host callback for `cozy:plugin/host@0.2.0.call` (overrides Engine `ChildCall`).
    pub builtin_handler: Option<BuiltinHandler>,
    /// When `true`, this process is an isolated custom-GPU-kernel `.wasm` child worker
    /// (`cozy __cozy_wasm_gpu_worker`, `#4591`) with its own dedicated CUDA/Metal context,
    /// zero multi-lane sharing, and fail-closed `wasm_module` requirement.
    pub isolated_custom_gpu_kernel_worker: bool,
    /// Enable strict live `StepVerifier` mode (`--verify-plan`) for every invoke served by this
    /// session (may also be requested per-invoke via `Invoke::verify_plan`).
    pub verify_plan: bool,
}

impl std::fmt::Debug for ServerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServerConfig")
            .field("default_vram_bytes", &self.default_vram_bytes)
            .field("explicit_vram_cap_bytes", &self.explicit_vram_cap_bytes)
            .field("target_arch", &self.target_arch)
            .field("target_arch_explicit", &self.target_arch_explicit)
            .field("root", &self.root)
            .field("kernel_cache", &self.kernel_cache)
            .field("sidecar_path", &self.sidecar_path)
            .field("wasm_module", &self.wasm_module)
            .field("wasm_sha256", &self.wasm_sha256)
            .field("wasm_sandbox", &self.wasm_sandbox)
            .field("has_builtin_handler", &self.builtin_handler.is_some())
            .field(
                "isolated_custom_gpu_kernel_worker",
                &self.isolated_custom_gpu_kernel_worker,
            )
            .field("verify_plan", &self.verify_plan)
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
            kernel_cache: None,
            sidecar_path: None,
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
            isolated_custom_gpu_kernel_worker: false,
            verify_plan: false,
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
    family: &'static str,
    lane: QuantLane,
    regime: &'static str,
    slots: usize,
    has_vae: bool,
    has_tokenizer: bool,
    has_text_encoder: bool,
    has_pdd8_turbo: bool,
}

/// Output asset layout derived from `Start.package_interface` (default: `images` list).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputSchema {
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
    default_tiled_activation_bytes: u64,
}

struct LoadedConstruction {
    /// Package application name bound to this construction (`Binding::application`), allowing one
    /// unified `cozy-runtime` process per GPU lane to serve multiple distinct apps concurrently.
    application: String,
    /// Parsed `cozy.package.interface/1` document for this construction's package (if supplied on
    /// `Load` or matched via `api::builtins::find_by_application`).
    package_interface: Option<Value>,
    model: ResolvedCheckpoint,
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
    text_encoder_model_name: Option<String>,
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
    warm_runner: Arc<ConstructionWarmCache>,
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
                WarmRunner::demote,
            );
            if outcome.is_changed()
                && let Some(device) = outcome.device()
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
        let entrypoints: Vec<&Value> = api::interface::entrypoints(iface).collect();
        if entrypoints.is_empty() {
            return false;
        }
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

    /// Separate base companion GPU checkpoints (excluding primary checkpoint, out-of-process text
    /// encoders, and inactive optional LoRA / ControlNet / `weights: true` slots), plus any
    /// bundled `"vae"` component living inside the primary checkpoint manifest.
    fn base_companion_gpu_weight_bytes(&self) -> u64 {
        let primary_sha = self.primary_checkpoint.id().sha256.as_str();
        let mut seen = BTreeSet::new();
        seen.insert(primary_sha);
        let mut companion_bytes = self.bundled_vae_weight_bytes();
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
        companion_bytes
    }

    /// Companion GPU checkpoints that remain resident DURING DiT denoising, excluding
    /// post-denoise decoders/upsamplers (`vae`, `audio_vae`, `vocoder`, `latent_upsampler`, etc.)
    /// that execute only after DiT plans deactivate/reclaim (`d1-tape-verifier.md` N5).
    fn denoise_companion_gpu_weight_bytes(&self) -> u64 {
        let primary_sha = self.primary_checkpoint.id().sha256.as_str();
        let mut seen = BTreeSet::new();
        seen.insert(primary_sha);
        let mut companion_bytes = 0u64;
        for (slot_name, slot) in &self.slots {
            if self.is_excluded_from_base_gpu_weight_bytes(slot_name)
                || is_post_denoise_companion_slot(slot_name)
            {
                continue;
            }
            if seen.insert(slot.checkpoint.id().sha256.as_str()) {
                for obj in slot.checkpoint.header().objects() {
                    companion_bytes = companion_bytes.saturating_add(obj.length);
                }
            }
        }
        companion_bytes
    }

    fn dry_run_weight_slots_excluding(&self, unbound: &BTreeMap<String, (String, String)>) -> strassen_model::WeightSlots {
        build_dry_run_weight_slots(
            &self.primary_checkpoint, self.model.component_name(), self.vae_checkpoint.as_ref(),
            self.audio_vae_checkpoint.as_ref(), self.pdd8_checkpoint.as_ref(), self.regenerate_lora_checkpoint.as_ref(),
            self.connectors_checkpoint.as_ref(), self.text_connector_checkpoint.as_ref(), self.flash_vsr_checkpoint.as_ref(),
            self.latent_upsampler_checkpoint.as_ref(), self.vocoder_checkpoint.as_ref(), &self.slots, Some(unbound),
        )
    }

    /// Verified load-time peak VRAM demand for idle residency reporting (`verify_schedule` peak
    /// plus base companion GPU checkpoints, falling back to `estimated_gpu_weight_bytes()` for
    /// non-DiT models).
    #[cfg_attr(
        not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
        allow(dead_code)
    )]
    fn default_peak_vram_bytes(&self) -> u64 {
        let verified = self.verified_peak_vram();
        if verified == 0 {
            return self.estimated_gpu_weight_bytes();
        }
        verified.saturating_add(self.base_companion_gpu_weight_bytes())
    }

    fn family(&self) -> &'static str {
        self.model.family()
    }

    fn variant_name(&self) -> String {
        self.model.variant_name().to_owned()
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

    /// Explicit [`RegimeWeightProfile`] for `varena::select_regime` (zero subtraction).
    fn regime_weight_profile(&self) -> RegimeWeightProfile {
        let weight_bytes = self.estimated_gpu_weight_bytes();
        let Some(plan) = self.dit_plan.as_ref() else {
            return RegimeWeightProfile {
                total_weight_bytes: weight_bytes,
                pinned_weight_bytes: weight_bytes,
                max_block_bytes: 0,
                tiled_activation_bytes: 0,
            };
        };
        let max_block = plan
            .weights
            .blocks
            .iter()
            .map(|b| b.aligned_bytes)
            .max()
            .unwrap_or(0);
        RegimeWeightProfile {
            total_weight_bytes: plan.weights.total_stored_bytes.max(weight_bytes),
            pinned_weight_bytes: plan.weights.pinned.aligned_bytes,
            max_block_bytes: max_block,
            tiled_activation_bytes: plan.default_tiled_activation_bytes,
        }
    }
}

impl Drop for LoadedConstruction {
    fn drop(&mut self) {
        self.clear_warm_runner(false);
    }
}

struct PreparedPluginEntry {
    construction: String,
    call: crate::plugin_host::PreparedPluginCall,
    geometry: Option<DenoiseGeometry>,
    adjustments: Vec<Value>,
    variant_name: Option<String>,
    cancelled: Arc<AtomicBool>,
}

#[derive(Debug, Clone)]
pub struct GeneratedImage {
    pub(crate) png_bytes: Vec<u8>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) seed: u64,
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

#[cfg(test)]
fn make_llm_vram_donor(cache: &SharedLlmClientCache, device: i32) -> Arc<LlmSidecarVramDonor> {
    Arc::new(LlmSidecarVramDonor::new(cache, device, None))
}

#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
struct LlmSidecarVramDonor {
    #[cfg_attr(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))), allow(dead_code))]
    device: i32,
    #[cfg_attr(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))), allow(dead_code))]
    slot: Arc<Mutex<Option<CozyLlamaClient>>>,
    warm_resident_tes: Arc<Mutex<Vec<WarmLoadedTeEntry>>>,
    in_flight: Arc<AtomicU32>,
    preserve_matching_te: Arc<AtomicBool>,
    child_pid: Arc<AtomicU32>,
    loaded_vram_bytes: Arc<AtomicU64>,
    shared_daemon: Arc<Mutex<Option<(PathBuf, u32)>>>,
    last_memory_snapshot: Arc<Mutex<Option<LlmMemorySnapshot>>>,
    device_residency: Option<Arc<crate::gpu_residency::GpuDeviceResidency>>,
    #[cfg(feature = "cuda")]
    varena_mgr: Option<Weak<varena::GpuMemoryManager>>,
}

#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
impl LlmSidecarVramDonor {
    fn new(
        cache: &SharedLlmClientCache,
        device: i32,
        device_residency: Option<Arc<crate::gpu_residency::GpuDeviceResidency>>,
    ) -> Self {
        Self {
            device,
            slot: Arc::clone(&cache.slot),
            warm_resident_tes: Arc::clone(&cache.warm_resident_tes),
            in_flight: Arc::clone(&cache.in_flight),
            preserve_matching_te: Arc::clone(&cache.preserve_matching_te),
            child_pid: Arc::clone(&cache.child_pid),
            loaded_vram_bytes: Arc::clone(&cache.loaded_vram_bytes),
            shared_daemon: Arc::clone(&cache.shared_daemon),
            last_memory_snapshot: Arc::clone(&cache.last_memory_snapshot),
            device_residency,
            #[cfg(feature = "cuda")]
            varena_mgr: None,
        }
    }

    #[cfg(feature = "cuda")]
    fn with_varena_mgr(mut self, mgr: Weak<varena::GpuMemoryManager>) -> Self {
        self.varena_mgr = Some(mgr);
        self
    }

    #[cfg(feature = "cuda")]
    fn reconcile_external_vram(&self, residual_vram: u64) -> u64 {
        let mgr = self
            .varena_mgr
            .as_ref()
            .and_then(Weak::upgrade)
            .or_else(|| varena::GpuMemoryManager::get(self.device));
        if let Some(mgr) = mgr {
            crate::gpu_residency::reconcile_varena_external_llm_charge(&mgr, residual_vram)
        } else {
            0
        }
    }

    fn record_rpc_snapshot(&self, snap: Option<LlmMemorySnapshot>) {
        let residual_vram = snap
            .as_ref()
            .and_then(LlmMemorySnapshot::authoritative_vram_bytes)
            .unwrap_or(0);
        if snap
            .as_ref()
            .is_none_or(|s| s.loaded_constructions == 0)
        {
            self.warm_resident_tes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        }
        self.loaded_vram_bytes
            .store(residual_vram, Ordering::Release);
        *self
            .last_memory_snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = snap.clone();
        // Immediately reconcile `GpuDeviceResidency` and `varena`'s single-authority
        // `ExternalVramKind::InProcessLlmGrant` charge so `varena::reserve_vram_with_reclaim_on_stream`'s
        // immediate post-reclaim retry observes the freed headroom rather than stale accounting.
        if let Some(ref ctx) = self.device_residency {
            let in_flight = self.in_flight.load(Ordering::Acquire) > 0;
            if let Some(ref s) = snap {
                ctx.update_llm_from_rpc_snapshot(s, in_flight);
            } else {
                ctx.update_llm_residency(LlmSidecarResidency::default());
            }
        }
        #[cfg(feature = "cuda")]
        let _ = self.reconcile_external_vram(residual_vram);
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
        if wanted_bytes == 0
            || self.in_flight.load(Ordering::Acquire) > 0
            || self.preserve_matching_te.load(Ordering::Acquire)
        {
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
        let idle = if self.in_flight.load(Ordering::Acquire) > 0
            || self.preserve_matching_te.load(Ordering::Acquire)
        {
            0
        } else {
            held
        };
        (held, idle)
    }
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
impl varena::ReclaimHook for LlmSidecarVramDonor {
    fn name(&self) -> &str {
        "cozy-llama-sidecar"
    }

    fn priority(&self) -> varena::HookPriority {
        varena::HookPriority::LastResort
    }

    fn reclaimable_bytes(&self) -> usize {
        let (_, idle) = self.holdings_with_probe(|pid| varena::nvml_process_used_bytes(self.device, pid));
        usize::try_from(idle).unwrap_or(usize::MAX)
    }

    fn reclaim(&self, target_bytes: usize) -> usize {
        let wanted_bytes = target_bytes as u64;
        if self.should_short_circuit_reclaim_with_probe(wanted_bytes, |pid| {
            varena::nvml_process_used_bytes(self.device, pid)
        }) {
            if wanted_bytes > 0
                && self.in_flight.load(Ordering::Acquire) == 0
                && !self.preserve_matching_te.load(Ordering::Acquire)
                && self.rpc_vram_bytes() == Some(0)
            {
                let released = self.reconcile_external_vram(0);
                if released > 0 {
                    return usize::try_from(released).unwrap_or(usize::MAX);
                }
            }
            return 0;
        }
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if self.in_flight.load(Ordering::Acquire) > 0
            || self.preserve_matching_te.load(Ordering::Acquire)
        {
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
                if terminated {
                    self.record_rpc_snapshot(None);
                } else if unload_ok {
                    self.record_rpc_snapshot(after_rpc.clone());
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
                return usize::try_from(freed).unwrap_or(usize::MAX);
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
            return usize::try_from(freed).unwrap_or(usize::MAX);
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
                drop(restore);
                let released = self.reconcile_external_vram(0);
                return usize::try_from(released).unwrap_or(usize::MAX);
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
                return usize::try_from(freed).unwrap_or(usize::MAX);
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
            "evicting idle cozy-llama sidecar on varena Rung-4 ReclaimHook"
        );
        usize::try_from(freed).unwrap_or(usize::MAX)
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

/// Per-session prepared request state shared with [`WorkerState`]'s `ForgetProject` hook so
/// a `Command::ForgetProject` arriving on the daemon control stream immediately evicts queued
/// or idle prepared requests belonging to that project across every live lane (`cl-1416` / RB-3).
#[derive(Default)]
struct PreparedState {
    apps: BTreeMap<String, PreparedPluginEntry>,
    quantize: BTreeMap<String, PreparedQuantize>,
    wasm: BTreeMap<String, PreparedWasmCall>,
    project_scopes: BTreeMap<String, String>,
}

impl PreparedState {
    fn clear_all(&mut self) {
        self.apps.clear();
        self.quantize.clear();
        self.wasm.clear();
        self.project_scopes.clear();
    }

    fn remove_request(&mut self, request_id: &str) {
        self.apps.remove(request_id);
        self.quantize.remove(request_id);
        self.wasm.remove(request_id);
        self.project_scopes.remove(request_id);
    }

    fn retain_excluding_construction(&mut self, name: &str) {
        self.apps.retain(|_, p| p.construction != name);
        self.quantize.retain(|_, p| p.construction != name);
        self.wasm.retain(|_, p| p.construction != name);
        self.project_scopes.retain(|req_id, _| {
            self.apps.contains_key(req_id)
                || self.quantize.contains_key(req_id)
                || self.wasm.contains_key(req_id)
        });
    }

    fn forget_project(&mut self, project: &str) -> usize {
        let doomed_reqs: Vec<String> = self
            .project_scopes
            .iter()
            .filter_map(|(req_id, scope)| (scope == project).then_some(req_id.clone()))
            .collect();
        for req_id in &doomed_reqs {
            self.remove_request(req_id);
        }
        doomed_reqs.len()
    }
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
    root: Option<PathBuf>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    llm_client: LlmClientConfig,
}

/// Conservative KV-cache + runtime activation headroom reserved alongside raw TE checkpoint
/// weights before Stage 3 opportunistic text-encoder pre-warming.
#[cfg(feature = "cuda")]
const TE_PREWARM_KV_MARGIN_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Pure VRAM headroom gate for Stage 3 opportunistic `cozy-llama` text-encoder pre-warming:
/// requires positive `te_stored_bytes`, raw free VRAM >= `te_stored_bytes + KV margin + margin`,
/// AND explicit `vram_budget_bytes` (when > 0) >= `used_vram + te_stored_bytes + KV margin + margin`.
#[cfg(feature = "cuda")]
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

#[derive(Default)]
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

/// Grace window protecting a prewarmed construction's retained slabs against an out-of-band
/// queue-empty `Command::Prewarm(default)` cancel racing ahead of `Command::PrepareRequest` /
/// `Command::Invoke` on the IPC reader thread (Codex §8).
const PREWARM_HANDOVER_GRACE: std::time::Duration = std::time::Duration::from_secs(10);

#[derive(Default)]
struct PrewarmState {
    generation: u64,
    pending: Option<PrewarmPending>,
    active_construction: Option<String>,
    active_level: Option<Level>,
    active_cancel: Option<Arc<AtomicBool>>,
    active_job_generation: u64,
    worker_busy: bool,
    worker_spawned: bool,
    shutdown: bool,
    retained: BTreeMap<String, PrewarmedConstruction>,
    completed_constructions: BTreeSet<String>,
    resolved_constructions: BTreeSet<String>,
    /// Requests with an in-flight `PrepareRequest`/`Invoke` handover observed on the IPC reader
    /// thread (`request_id -> (construction, deadline)`), protecting matching retained slabs from
    /// racing out-of-band queue-empty cancels without letting a cancelled `PrepareRequest` pin
    /// retained slabs for the grace window.
    handover_grace: BTreeMap<String, (String, Instant)>,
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

    /// Record that the IPC reader thread observed a `PrepareRequest` or `Invoke` for
    /// `(request_id, construction)` so an out-of-band queue-empty `Command::Prewarm` cancel racing
    /// on the wire does not wipe matching retained slabs before `on_invoke` claims them (Codex §8).
    fn note_handover(&self, request_id: &str, construction: &str) {
        if construction.is_empty() {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        state.handover_grace.retain(|_, (_, deadline)| *deadline > now);
        let key = if request_id.is_empty() {
            format!("construction:{construction}")
        } else {
            request_id.to_owned()
        };
        state.handover_grace.insert(
            key,
            (construction.to_owned(), now + PREWARM_HANDOVER_GRACE),
        );
    }

    /// Clear any active handover grace associated with `request_id` (e.g. when `Command::Cancel`
    /// arrives or `on_cancel_cleanup` / failed `PrepareRequest` drops a prepared request).
    fn clear_handover_for_request(&self, request_id: &str) {
        if request_id.is_empty() {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.handover_grace.remove(request_id);
    }

    /// Cancel any in-flight or pending background prewarm and drop retained prewarm slabs for all
    /// constructions not currently protected by an active IPC invoke handover.
    fn cancel_and_clear_retained(&self) {
        self.cancel_and_clear_retained_inner(false);
    }

    /// Explicit VRAM-pressure cancellation: cancel any in-flight or pending background prewarm,
    /// clear all active handover grace entries, and immediately drop every retained prewarm slab.
    fn force_cancel_and_clear_retained(&self) {
        self.cancel_and_clear_retained_inner(true);
    }

    fn cancel_and_clear_retained_inner(&self, force: bool) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.generation = state.generation.wrapping_add(1);
        state.pending = None;
        if let Some(flag) = state.active_cancel.take() {
            flag.store(true, Ordering::Release);
            state.cancel_count = state.cancel_count.saturating_add(1);
        }
        state.active_construction = None;
        state.active_level = None;
        if force {
            state.handover_grace.clear();
            state.retained.clear();
            state.completed_constructions.clear();
        } else {
            let now = Instant::now();
            state.handover_grace.retain(|_, (_, deadline)| *deadline > now);
            if state.handover_grace.is_empty() {
                state.retained.clear();
                state.completed_constructions.clear();
            } else {
                let protected: BTreeSet<String> = state
                    .handover_grace
                    .values()
                    .map(|(construction, _)| construction.clone())
                    .collect();
                state.retained.retain(|k, _| protected.contains(k));
                state
                    .completed_constructions
                    .retain(|k| protected.contains(k));
            }
        }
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
        state.handover_grace.retain(|_, (c, _)| c != construction);
    }

    /// Drop retained prewarm slabs to relieve host-RAM or VRAM pressure, optionally preserving
    /// slabs belonging to `exclude` (e.g. the construction about to be invoked).
    fn clear_retained_except(&self, exclude: Option<&str>) -> usize {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let before = state.retained.len();
        match exclude {
            Some(keep) => {
                state.retained.retain(|k, _| k == keep);
                state.completed_constructions.retain(|k| k == keep);
                state.handover_grace.retain(|_, (c, _)| c == keep);
            }
            None => {
                state.retained.clear();
                state.completed_constructions.clear();
                state.handover_grace.clear();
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
        state.handover_grace.retain(|_, (c, _)| c != construction);
        self.cv.notify_all();
    }

    /// Wait for an already-cancelled in-flight background prewarm job to unwind before reclaiming
    /// GPU and pinned host weight slabs (`cl-1443`). Returns immediately when idle or when an
    /// active, uncancelled prewarm belongs to another queued construction.
    fn drain_cancelled(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.worker_busy || state.active_construction.is_some() {
            return;
        }
        let cancelled_gen = state.active_job_generation;
        while state.worker_busy && state.active_job_generation == cancelled_gen && !state.shutdown {
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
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
        state.handover_grace.clear();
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
            state.handover_grace.clear();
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
            // Queue-empty cancel (`Prewarm::default()`) preserves active IPC invoke handover grace
            // (Codex §8). Targeted construction cancel (`!construction.is_empty()`) or explicit
            // VRAM-pressure cancel (`vram_margin_bytes > 0`) clears handover grace immediately.
            if !prewarm.construction.is_empty() {
                self.release(&prewarm.construction);
            } else if prewarm.vram_margin_bytes > 0 {
                self.force_cancel_and_clear_retained();
            } else {
                self.cancel_and_clear_retained();
            }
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
                        state.active_job_generation = job.generation;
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

        let Ok(declared) = crate::plugin_host::DeclaredTransformer::selections(&bindings, "") else {
            return;
        };
        // Open checkpoints and resolve primary DiT model + optional text encoder companion.
        let mut primary: Option<(Arc<Checkpoint>, ResolvedCheckpoint)> = None;
        let mut text_encoder_binding: Option<(PathBuf, Option<PathBuf>, String, Arc<Checkpoint>)> =
            None;
        for (idx, binding) in bindings.iter().enumerate() {
            if cancel.load(Ordering::Acquire) {
                return;
            }
            let slot_name = binding_slot_name(binding, idx);
            let Ok(ck) = open_binding_checkpoint(binding, &slot_name, ctx.root.as_deref()) else {
                if declared.contains_key(&idx) {
                    return;
                }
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
            if let Some(selection) = declared.get(&idx) {
                match selection.bind(ck.header(), &binding.components, primary.is_some()) {
                    Ok(Some(model)) => primary = Some((ck, model)),
                    Ok(None) => {}
                    Err(_) => return,
                }
            } else if declared.is_empty() && primary.is_none() && let Ok(resolved) = resolve_checkpoint(ck.header()) {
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
        // (only non-Direct `Packed` regions, admission-checked against `varena::ledger::host::admission`;
        // Direct-eligible regions bind straight from TensorFS chunk files and skip Stage 1 completely
        // since Engine's `stage` already warms the OS page cache; `RS-1`).
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut host_prepack = match strassen::internal::weights::prepack_checkpoint_regions_into_host_pool(
            &primary_ck,
            &resolved_weights,
            &cancel,
        ) {
            Ok(p) if !p.slabs.is_empty() => Some(p),
            Ok(_) => None,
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
                    strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device_scoped(
                        dev_ord, 0,
                    ),
                    varena::GpuMemoryManager::open(dev_ord),
                ) {
                    (Ok(runtime), Ok(vdev)) => {
                        strassen::internal::weights::varena_bind::preupload_checkpoint_regions_async(
                            &runtime,
                            &vdev,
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
                    strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device_scoped(
                        dev_ord, 0,
                    )
                        .ok()
                        .and_then(|rt| rt.mem_info().ok())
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

/// Why weights can't load under their package (`cr-425`): its `family` names a registered plugin
/// and the checkpoint resolves to another. Families compare through the registry, so companion
/// packages (Orbit on `minimax-h3`, RMBG 3 on `fibo-2`) bind their host's weights; a package
/// without a registered family keeps detection.
fn foreign_weights_detail(
    registry: &crate::plugin_host::PluginRegistry,
    interface: Option<&Value>,
    weights: &ResolvedCheckpoint,
) -> Option<String> {
    let declared = interface?.get("family")?.as_str()?;
    let plugin = registry.resolve(declared)?.plugin_spec().id;
    if registry
        .resolve(weights.family())
        .is_some_and(|p| p.plugin_spec().id == plugin)
    {
        return None;
    }
    Some(format!(
        "This package runs `{declared}` models, but its checkpoint is a `{}` model ({}). Choose a `{declared}` checkpoint.",
        weights.family(),
        weights.variant_name()
    ))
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
    prepared: Arc<Mutex<PreparedState>>,
    requested_attention_pins: BTreeMap<String, String>,
    plugin_host: crate::plugin_host::PluginHost,
    wasm_plugin: Option<Arc<CompiledPlugin>>,
    wasm_constructions: BTreeSet<String>,
    request_seq: Arc<AtomicU64>,
    child_call_index: AtomicU64,
    preview_deadlines: BTreeMap<String, Instant>,
    cancelled_ids: Arc<Mutex<BTreeMap<String, Arc<AtomicBool>>>>,
    yield_registry: Arc<ActiveYieldRegistry>,
    prewarm: Arc<BackgroundPrewarmCoordinator>,
    llm_client_cache: SharedLlmClientCache,
    #[cfg(any(feature = "cuda", feature = "metal"))]
    shared_flux2_vae: SharedFlux2VaeCache,
    /// Single authoritative per-GPU memory coordinator tracking model weight pools,
    /// registered ephemeral/cache pools (`VmmScratchPool`, `SharedFlux2VaeCache`, cuDNN/graph
    /// mempools), and 1:1 `cozy-llama` RPC memory snapshots.
    vram_authority: Arc<GpuMemoryAuthority>,
    /// Option B per-GPU pure-executor worker state (`cl-1443`, `cl-1444`, `cl-1445`).
    worker_state: Arc<WorkerState>,
    /// Process-resident CUDA sidecar handle loaded for this session (`#5031`, `cl-1446`),
    /// pinning the verified DSO in-process so `Hello` reports the exact loaded SHA-256 and
    /// schema hash rather than re-hashing an on-disk file that may be replaced after `dlopen`.
    #[cfg(feature = "cuda")]
    loaded_sidecar: Mutex<Option<Arc<strassen::internal::kernels::abi::KernelSidecarBundle>>>,
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    reclaim_hooks: BTreeMap<i32, Vec<varena::HookGuard>>,
    answer_rx: Option<mpsc::Receiver<Answer>>,
    active_fetcher: Arc<SwappableObjectFetcher>,
    stage_memo_settings: Option<executor_api::MemoSettings>,
    stage_memo_ipc: Option<Arc<crate::stage_memo::StageMemoIpcTransport>>,
    /// Test-only hooks (simulated VRAM, workspace resolver, parallel caps, admission snapshot).
    #[cfg(test)]
    test_hooks: tests::ExecutorTestHooks,
}

impl Drop for ExecutorSession {
    fn drop(&mut self) {
        let cuda_poisoned = self.is_cuda_poisoned();
        let any_poisoned = self.worker_state.is_cuda_poisoned();
        let session_devs: Vec<i32> = if self.devices.trim().is_empty() {
            Vec::new()
        } else {
            parse_all_cuda_devices(&self.devices)
        };
        let dropped_names: Vec<String> = self.constructions.keys().cloned().collect();
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        {
            self.reclaim_hooks.clear();
        }
        if cuda_poisoned {
            self.prewarm.stop_without_join();
        } else {
            self.prewarm.shutdown();
        }
        self.constructions.clear();
        for name in &dropped_names {
            if session_devs.is_empty() {
                for ctx in self.vram_authority.device_contexts() {
                    ctx.remove_model(name);
                }
            } else {
                for &dev in &session_devs {
                    if let Some(ctx) = self.vram_authority.device(dev) {
                        ctx.remove_model(name);
                    }
                }
            }
        }
        self.llm_client_cache.shutdown_and_terminate();
        self.worker_state.shutdown_all_llm_clients();
        if !any_poisoned {
            let _ = self.worker_state.abort_all_nccl_comms("session_shutdown");
        }
        #[cfg(any(feature = "cuda", feature = "metal"))]
        if !any_poisoned {
            for dev in self.shared_flux2_vae.clear() {
                reclaim_gpu_idle(dev);
            }
        }
    }
}

impl ExecutorSession {
    pub fn new(config: ServerConfig) -> Self {
        let worker_state = WorkerState::new(&[]);
        worker_state.discover_and_register_visible_gpus();
        Self::with_worker_state(config, worker_state, None)
    }

    pub fn with_worker_state(
        mut config: ServerConfig,
        worker_state: Arc<WorkerState>,
        initial_devices: Option<String>,
    ) -> Self {
        if config.llm_client.companion_root.is_none() {
            config.llm_client.companion_root = config.root.clone();
        }
        if let Some(ref cache_root) = config.kernel_cache {
            strassen::engine::set_default_cudnn_cache_dir(Some(cache_root.join("cudnn_plans")));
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
        prewarm_llm_client.gpu_memory_limit = effective_llm_gpu_memory_limit(
            prewarm_llm_client.gpu_memory_limit,
            config.explicit_vram_cap_bytes,
        );
        prewarm_llm_client.model_need_relay = ModelNeedRelay(None);
        prewarm_llm_client.stage_memo = crate::stage_memo::StageMemoHandle(None);
        let prewarm_ctx = PrewarmRuntimeContext {
            devices: devices.clone(),
            vram_budget_bytes,
            root: config.root.clone(),
            llm_client: prewarm_llm_client,
        };
        let llm_client_cache = worker_state.llm_client_for_gpu(primary_gpu);
        let vram_authority = worker_state.vram_authority();
        #[cfg(any(feature = "cuda", feature = "metal"))]
        let shared_flux2_vae = worker_state.shared_flux2_vae();
        let prepared = Arc::new(Mutex::new(PreparedState::default()));
        let prepared_for_forget = Arc::clone(&prepared);
        worker_state.register_forget_hook(Arc::new(move |project: &str| {
            prepared_for_forget
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .forget_project(project)
        }));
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
            prepared,
            requested_attention_pins: BTreeMap::new(),
            plugin_host: crate::plugin_host::PluginHost::default_builtin(),
            wasm_plugin: None,
            wasm_constructions: BTreeSet::new(),
            request_seq: Arc::new(AtomicU64::new(1)),
            child_call_index: AtomicU64::new(0),
            preview_deadlines: BTreeMap::new(),
            cancelled_ids: Arc::new(Mutex::new(BTreeMap::new())),
            yield_registry: Arc::new(ActiveYieldRegistry::default()),
            prewarm: Arc::new(BackgroundPrewarmCoordinator::new(
                prewarm_ctx,
                llm_client_cache.clone(),
            )),
            llm_client_cache,
            #[cfg(any(feature = "cuda", feature = "metal"))]
            shared_flux2_vae,
            vram_authority,
            worker_state,
            #[cfg(feature = "cuda")]
            loaded_sidecar: Mutex::new(None),
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            reclaim_hooks: BTreeMap::new(),
            answer_rx: None,
            active_fetcher,
            stage_memo_settings: None,
            stage_memo_ipc: None,
            #[cfg(test)]
            test_hooks: tests::ExecutorTestHooks::default(),
        }
    }

    /// Access this session's single-authority per-GPU memory coordinator.
    pub fn vram_authority(&self) -> Arc<GpuMemoryAuthority> {
        Arc::clone(&self.vram_authority)
    }

    /// Access this session's unified [`crate::plugin_host::PluginHost`] (`cr-402` S6).
    pub fn plugin_host(&self) -> &crate::plugin_host::PluginHost {
        &self.plugin_host
    }

    /// Mutably access this session's unified [`crate::plugin_host::PluginHost`] (for registering
    /// or overriding plugins during tests and wave cutovers).
    pub fn plugin_host_mut(&mut self) -> &mut crate::plugin_host::PluginHost {
        &mut self.plugin_host
    }

    /// Access this session's Option B pure-executor [`WorkerState`].
    pub fn worker_state(&self) -> Arc<WorkerState> {
        Arc::clone(&self.worker_state)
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
                None => ResidencyTier::Cold,
            };
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            let engine_devs: Vec<i32> = c
                .warm_runner
                .resident_engines()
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

        // 3. Report warm / host-cached `cozy-llama` sidecar checkpoints on this worker's GPU(s).
        let mut all_gpus: BTreeSet<i32> = BTreeSet::new();
        for ctx in self.vram_authority.device_contexts() {
            if ctx.gpu_id() >= 0 {
                all_gpus.insert(ctx.gpu_id());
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
            let dev_llm = self.worker_state.llm_client_for_gpu(dev);
            let ctx_llm = self.vram_authority.device(dev).map(|ctx| ctx.llm_residency());
            let mut digests: BTreeSet<String> = BTreeSet::new();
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
            if self.devices.trim().is_empty() {
                return;
            }
            let devs = parse_all_cuda_devices(&self.devices);
            if devs.is_empty() {
                return;
            }
            self.vram_authority
                .set_host_ram_budget_bytes(self.effective_host_ram_budget_bytes());
            self.reclaim_hooks.retain(|dev, _| devs.contains(dev));
            let single_dev = devs.len() == 1;
            for device in devs {
                // Query THIS GPU's own physical VRAM (never falling back to GPU 0's capacity on
                // mixed-GPU hosts) and keep software caps separate via `set_software_vram_cap`.
                let phys_vram =
                    strassen::internal::cuda_ffi::CudaBlockGraphRuntime::query_device_total_mem(device)
                        .unwrap_or(0);
                let ctx = self.vram_authority.get_or_create_device(device, phys_vram);
                record_device_uuid_on_ctx(&ctx, device, &self.worker_state, single_dev);
                ctx.set_software_vram_cap(self.vram_cap_bytes);
                let dev_total = effective_gpu_capacity_bytes(
                    ctx.total_vram_bytes(),
                    self.vram_cap_bytes,
                    self.vram_budget_bytes,
                );
                // Strictly bind each GPU's donor & VRAM context to THAT GPU's 1:1 `cozy-llama`
                // sidecar cache (never registering GPU 0's sidecar as GPU 1's donor).
                let dev_llm = self.worker_state.llm_client_for_gpu(device);
                dev_llm.set_gpu_vram_context(device, dev_total);
                if self.reclaim_hooks.contains_key(&device) {
                    continue;
                }
                if let Ok(mgr) = varena::GpuMemoryManager::open(device) {
                    mgr.set_vram_cap(self.vram_cap_bytes.and_then(|c| usize::try_from(c).ok()));
                    strassen::internal::cuda_ffi::ensure_cudnn_reclaim_hook_registered(&mgr);
                    let vae_guard = crate::gpu_residency::register_shared_vae_reclaim_hook(
                        &mgr,
                        self.shared_flux2_vae.clone(),
                    );
                    let llm_guard = mgr.register_hook(Arc::new(
                        LlmSidecarVramDonor::new(&dev_llm, device, Some(Arc::clone(&ctx)))
                            .with_varena_mgr(Arc::downgrade(&mgr)),
                    ));
                    self.reclaim_hooks
                        .insert(device, vec![vae_guard, llm_guard]);
                }
            }
        }
    }

    /// Synchronize live construction residency, `cozy-llama` RPC memory snapshots, and global
    /// host-RAM budget into [`Self::vram_authority`] across all participating physical GPUs.
    ///
    /// Strictly attributes each construction ONLY to the GPU(s) owning its runner engines (or
    /// `devs[0]` before instantiation), preserves each GPU's immutable physical VRAM capacity
    /// independently, and reads each physical GPU's own 1:1 `cozy-llama` sidecar cache from
    /// `node_state` so syncing a multi-GPU gang never zeroes a sibling GPU's LLM residency.
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    fn sync_vram_authority_for_devices(&self, devs: &[i32]) {
        self.vram_authority
            .set_host_ram_budget_bytes(self.effective_host_ram_budget_bytes());
        let single_dev = devs.len() == 1;
        for &dev in devs {
            let phys_vram = self
                .vram_authority
                .device(dev)
                .map_or(0, |c| c.total_vram_bytes());
            let phys_vram = if phys_vram > 0 {
                phys_vram
            } else {
                self.query_device_physical_total_mem(dev).unwrap_or(0)
            };
            let ctx = self.vram_authority.get_or_create_device(dev, phys_vram);
            record_device_uuid_on_ctx(&ctx, dev, &self.worker_state, single_dev);
            ctx.set_software_vram_cap(self.vram_cap_bytes);
            let mut seen_engines: std::collections::HashSet<usize> = std::collections::HashSet::new();
            for (name, c) in &self.constructions {
                let engines = c.warm_runner.resident_engines();
                let engine_devs: Vec<i32> = engines.iter().map(|e| e.device_ordinal()).collect();
                let cached_key_dev = c.warm_runner.cached_key().map(|k| k.device);
                let target_devs = construction_target_devices(&engine_devs, cached_key_dev, devs);
                if !target_devs.contains(&dev) {
                    ctx.remove_model(name);
                    continue;
                }
                let mut live_vmm_weight_bytes = 0u64;
                let mut any_vmm_on_dev = false;
                let mut any_mapped_vmm_on_dev = false;
                for eng in &engines {
                    if eng.device_ordinal() == dev {
                        let eng_vmm_bytes = eng.vmm_weight_vram_bytes();
                        if eng.use_vmm_streaming() {
                            any_vmm_on_dev = true;
                            if eng_vmm_bytes > 0 {
                                any_mapped_vmm_on_dev = true;
                            }
                        }
                        // Deduplicate shared `Arc<Engine>` instances (e.g. shared FLUX.2 VAE)
                        // so shared weights are never double-counted when summing VRAM (`cr-358`).
                        if seen_engines.insert(Arc::as_ptr(eng) as usize) {
                            live_vmm_weight_bytes =
                                live_vmm_weight_bytes.saturating_add(eng_vmm_bytes);
                        }
                    }
                }
                let tier = match c.warm_runner.residency() {
                    Some(WarmResidency::Gpu) => {
                        if any_vmm_on_dev && !any_mapped_vmm_on_dev {
                            ModelResidencyTier::HostRam
                        } else {
                            ModelResidencyTier::Gpu
                        }
                    }
                    Some(WarmResidency::HostRam) => ModelResidencyTier::HostRam,
                    None => ModelResidencyTier::Cold,
                };
                let weight_vram_bytes = match tier {
                    ModelResidencyTier::Gpu => {
                        if live_vmm_weight_bytes > 0 {
                            live_vmm_weight_bytes
                        } else {
                            c.estimated_gpu_weight_bytes()
                        }
                    }
                    ModelResidencyTier::HostRam | ModelResidencyTier::Cold => 0,
                };
                ctx.set_model_residency(
                    name,
                    tier,
                    weight_vram_bytes,
                    c.default_peak_vram_bytes(),
                    c.estimated_host_ram_bytes(),
                    c.warm_runner.last_used_seq().unwrap_or(0),
                );
            }
            let dev_llm = self.worker_state.llm_client_for_gpu(dev);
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

    fn set_stage_memo_ipc(
        &mut self,
        ipc: Option<Arc<crate::stage_memo::StageMemoIpcTransport>>,
    ) {
        self.stage_memo_ipc = ipc;
    }

    fn has_quantize_entrypoint_for(&self, iface: Option<&Value>) -> bool {
        iface.or(self.package_interface.as_ref()).is_some_and(|iface| {
            api::interface::entrypoint(iface, api::interface::RECIPES).is_some()
        })
    }

    /// Build the effective `LlmClientConfig` for this session with the active VRAM cap
    /// (`Start.gpu_memory_limit` / `Start.display_limit` / `Invoke.display_limit` / `--vram-gib`)
    /// propagated into `gpu_memory_limit` (`GV-82`).
    fn effective_llm_client_config(&self) -> LlmClientConfig {
        let mut cfg = self.config.llm_client.clone();
        cfg.gpu_memory_limit =
            effective_llm_gpu_memory_limit(cfg.gpu_memory_limit, self.vram_cap_bytes);
        cfg
    }

    fn sync_prewarm_context(&self) {
        let mut prewarm_llm_client = self.effective_llm_client_config();
        // Background prewarm runs outside `engine`'s `DeviceExecutor::exchange`, so it must stay
        // strictly offline and never issue `Request::ModelNeed` frames while engine is idle.
        prewarm_llm_client.model_need_relay = ModelNeedRelay(None);
        prewarm_llm_client.stage_memo = crate::stage_memo::StageMemoHandle(None);
        self.prewarm.update_context(PrewarmRuntimeContext {
            devices: self.devices.clone(),
            vram_budget_bytes: self.vram_budget_bytes,
            root: self.config.root.clone(),
            llm_client: prewarm_llm_client,
        });
    }

    pub(crate) fn prewarm_coordinator(&self) -> Arc<BackgroundPrewarmCoordinator> {
        Arc::clone(&self.prewarm)
    }

    fn on_prewarm(&self, prewarm: executor_api::Prewarm) {
        if self.is_cuda_poisoned() {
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

    fn session_devices(&self) -> Vec<i32> {
        if self.devices.trim().is_empty() {
            Vec::new()
        } else {
            parse_all_cuda_devices(&self.devices)
        }
    }

    /// Shared Tier 2 step-boundary yield registry (`xs-262`) allowing the IPC reader thread to
    /// handle out-of-band `Command::Yield` / `Command::Resume` without blocking `on_invoke`.
    pub(crate) fn yield_registry(&self) -> Arc<ActiveYieldRegistry> {
        Arc::clone(&self.yield_registry)
    }

    /// Returns `true` once any CUDA device bound to this session (or the whole process for an
    /// unattributed/standalone fault) has been poisoned by a sticky fatal driver fault
    /// (`cl-1415` / RB-1). Healthy sibling GPU lanes in the same daemon return `false` so they
    /// can finish draining their active invokes cleanly.
    pub fn is_cuda_poisoned(&self) -> bool {
        let devs = self.session_devices();
        if devs.is_empty() {
            self.worker_state.is_process_cuda_poisoned()
        } else {
            self.worker_state.any_device_cuda_poisoned(&devs)
        }
    }

    /// Mark the faulting device(s) (and any overlapping NCCL cliques) as CUDA-poisoned and clear
    /// host-only queued state without running CUDA/NCCL `Drop` impls BEFORE flushing the terminal
    /// `cuda_context_poisoned` IPC reply frame (`cl-1415` / RB-1).
    fn poison_cuda_context_for(&mut self, devices: &[i32], reason: &str) {
        self.worker_state.mark_devices_cuda_poisoned(devices, reason);
        self.prepared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear_all();
        self.prewarm.stop_without_join();
        tracing::error!(
            devices = ?devices,
            reason = %reason,
            "sticky fatal CUDA context fault detected; latched per-device poison and retiring worker after flushing reply"
        );
    }

    /// Convenience wrapper poisoning this session's bound devices (or process-wide when unbound).
    #[cfg_attr(not(test), allow(dead_code))]
    fn poison_cuda_context(&mut self, reason: &str) {
        let devs = self.session_devices();
        self.poison_cuda_context_for(&devs, reason);
    }

    fn poisoned_command_refusal_for(
        &self,
        reply: &str,
        request_id: String,
        devices: &[i32],
    ) -> Option<Frame> {
        let poisoned = if devices.is_empty() {
            self.is_cuda_poisoned()
        } else {
            self.worker_state.any_device_cuda_poisoned(devices)
        };
        if !poisoned {
            return None;
        }
        let reason = self
            .worker_state
            .cuda_poisoned_reason_for(devices)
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

    fn poisoned_command_refusal(&self, reply: &str, request_id: String) -> Option<Frame> {
        let devs = self.session_devices();
        self.poisoned_command_refusal_for(reply, request_id, &devs)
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
                    self.emit_residency_report(writer)?;
                }
                Ok(Some(frame))
            }
            Command::PrepareRequest(prep) => {
                let req_id = prep.request_id.clone();
                let mut frame = self.on_prepare(prep);
                if !frame.ok {
                    self.prewarm.clear_handover_for_request(&req_id);
                }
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
                    self.emit_residency_report(writer)?;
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
                self.emit_residency_report(writer)?;
                Ok(Some(frame))
            }
            Command::ForgetProject(forget) => Ok(Some(self.on_forget_project(&forget.project))),
            Command::MintNcclUniqueId(cmd) => Ok(Some(self.on_mint_nccl_unique_id(cmd))),
            Command::InitNcclComm(cmd) => Ok(Some(self.on_init_nccl_comm(cmd))),
            Command::AbortNcclComm(cmd) => Ok(Some(self.on_abort_nccl_comm(cmd))),
            Command::SuspendGang(cmd) => {
                let buf = Arc::new(BufferedFrameSink::default());
                self.yield_registry.suspend_gang(cmd, Arc::clone(&self.worker_state), Some(buf.clone()));
                buf.flush_to(writer)?;
                Ok(None)
            }
            Command::YieldLenderVram(cmd) => {
                let buf = Arc::new(BufferedFrameSink::default());
                self.yield_registry.yield_lender_vram(cmd, Arc::clone(&self.worker_state), Some(buf.clone()));
                if !buf.flush_to(writer)? { self.emit_residency_report(writer)?; }
                Ok(None)
            }
            Command::RestoreLender(cmd) => {
                let buf = Arc::new(BufferedFrameSink::default());
                self.yield_registry.restore_lender(cmd, Arc::clone(&self.worker_state), Some(buf.clone()));
                if !buf.flush_to(writer)? { self.emit_residency_report(writer)?; }
                Ok(None)
            }
            Command::ResumeGang(cmd) => {
                let buf = Arc::new(BufferedFrameSink::default());
                self.yield_registry.resume_gang(cmd, Arc::clone(&self.worker_state), Some(buf.clone()));
                buf.flush_to(writer)?;
                Ok(None)
            }
            Command::AttachSharedWeightSlab(cmd) => Ok(Some(self.on_attach_shared_weight_slab(cmd))),
            Command::DetachSharedWeightSlab(cmd) => Ok(Some(self.on_detach_shared_weight_slab(cmd))),
        }
    }

    fn on_attach_shared_weight_slab(&mut self, cmd: executor_api::AttachSharedWeightSlab) -> Frame {
        let inc = self.worker_state.worker_incarnation();
        if cmd.worker_incarnation != 0 && cmd.worker_incarnation != inc { return refusal("attach_shared_weight_slab", "stale_worker_incarnation", &format!("expected {inc}, got {}", cmd.worker_incarnation)); }
        if self.worker_state.shared_slabs().get_slab(&cmd.slab_id).is_some() { return Frame { reply: "attach_shared_weight_slab".into(), ok: true, quiescent: true, slab_id: cmd.slab_id, ..Frame::default() }; }
        refusal("attach_shared_weight_slab", "slab_fd_unavailable", "requires LocalStream fd")
    }
    fn on_detach_shared_weight_slab(&mut self, cmd: executor_api::DetachSharedWeightSlab) -> Frame {
        let inc = self.worker_state.worker_incarnation();
        if cmd.worker_incarnation != 0 && cmd.worker_incarnation != inc { return refusal("detach_shared_weight_slab", "stale_worker_incarnation", &format!("expected {inc}, got {}", cmd.worker_incarnation)); }
        let _ = self.worker_state.shared_slabs().detach_slab(&cmd.slab_id);
        Frame { reply: "detach_shared_weight_slab".into(), ok: true, quiescent: true, slab_id: cmd.slab_id, ..Frame::default() }
    }

    fn emit_residency_report<W: Write + Send>(&self, writer: &mut W) -> io::Result<()> {
        let primary_dev = first_device_ordinal(&self.devices).unwrap_or(0);
        let frame = build_residency_report_frame(
            &self.worker_state,
            primary_dev,
            self.snapshot_resident_models(),
            true,
        );
        write_frame(writer, &frame)
    }

    fn nccl_init_failed_frame(
        &self,
        reply: &str,
        code: &str,
        comm_id: u64,
        comm_generation: u64,
        gang_gpus: Vec<executor_api::PhysicalGpuId>,
        detail: String,
    ) -> Frame {
        let gpu = self.worker_state.gpu_uuid();
        let inc = self.worker_state.worker_incarnation();
        Frame {
            event: Some(Event::NcclInitFailed),
            reply: reply.into(),
            ok: false,
            quiescent: true,
            code: code.into(),
            detail,
            terminal: "failed".into(),
            origin: "runtime".into(),
            comm_id,
            comm_generation,
            gang_gpus,
            hello: executor_api::Hello {
                gpu_uuid: gpu.0,
                worker_incarnation: inc,
                ..executor_api::Hello::default()
            },
            ..Frame::default()
        }
    }

    fn on_mint_nccl_unique_id(&mut self, cmd: executor_api::MintNcclUniqueId) -> Frame {
        let gpu = self.worker_state.gpu_uuid();
        let inc = self.worker_state.worker_incarnation();
        if cmd.worker_incarnation != 0 && cmd.worker_incarnation != inc {
            return refusal(
                "mint_nccl_unique_id",
                "stale_worker_incarnation",
                &format!(
                    "expected incarnation {inc}, got {}",
                    cmd.worker_incarnation
                ),
            );
        }
        let comm_id = cmd.effective_comm_id();
        match self.worker_state.mint_nccl_unique_id(comm_id) {
            Ok(unique_id_b64) => Frame {
                event: Some(Event::NcclUniqueIdMinted),
                reply: "mint_nccl_unique_id".into(),
                ok: true,
                quiescent: true,
                comm_id,
                gang_gpus: cmd.gang_gpus,
                comm_generation: cmd.comm_generation,
                nccl_unique_id_b64: unique_id_b64,
                hello: executor_api::Hello {
                    gpu_uuid: gpu.0,
                    worker_incarnation: inc,
                    ..executor_api::Hello::default()
                },
                ..Frame::default()
            },
            Err(err) => self.nccl_init_failed_frame(
                "mint_nccl_unique_id",
                "nccl_unique_id_failed",
                comm_id,
                cmd.comm_generation,
                cmd.gang_gpus,
                err,
            ),
        }
    }

    /// Check whether this worker's CUDA context is latched poisoned or fails a live primary-context
    /// `cuCtxSynchronize` health check after an NCCL failure/abort or aborted invoke (`cr-422`).
    fn check_cuda_context_health(&self, devices: &[i32], probe_device0_if_empty: bool) -> Option<String> {
        if let Some(reason) = self.worker_state.cuda_poisoned_reason_for(devices) {
            return Some(reason);
        }
        if self.is_cuda_poisoned() {
            return Some("CUDA context poisoned".into());
        }
        #[cfg(feature = "cuda")]
        {
            let probe_devs: Vec<i32> = if !devices.is_empty() { devices.to_vec() } else if probe_device0_if_empty { vec![0] } else { Vec::new() };
            for dev in probe_devs {
                if let Err(err) = strassen::internal::cuda_ffi::PrimaryCtxLease::retain_checked(dev, "context health check")
                    && (err.is_device_fault() || is_sticky_cuda_fault(&err.to_string()))
                {
                    return Some(err.to_string());
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = probe_device0_if_empty;
        None
    }

    fn nccl_init_poisoned_frame(&mut self, devs: &[i32], comm_id: u64, comm_generation: u64, gang_gpus: Vec<executor_api::PhysicalGpuId>, detail: String, reason: String) -> Frame {
        self.poison_cuda_context_for(devs, &reason);
        let mut frame = self.nccl_init_failed_frame("init_nccl_comm", CUDA_CONTEXT_POISONED_CODE, comm_id, comm_generation, gang_gpus, detail);
        frame.quiescent = false;
        frame.poisoned = reason;
        frame
    }

    fn on_init_nccl_comm(&mut self, cmd: executor_api::InitNcclComm) -> Frame {
        let gpu = self.worker_state.gpu_uuid();
        let inc = self.worker_state.worker_incarnation();
        if cmd.worker_incarnation != 0 && cmd.worker_incarnation != inc {
            return refusal(
                "init_nccl_comm",
                "stale_worker_incarnation",
                &format!(
                    "expected incarnation {inc}, got {}",
                    cmd.worker_incarnation
                ),
            );
        }
        let comm_id = cmd.effective_comm_id();
        let devs = self.session_devices();
        if let Some(reason) = self.check_cuda_context_health(&devs, false) {
            return self.nccl_init_poisoned_frame(&devs, comm_id, cmd.comm_generation, cmd.gang_gpus, reason.clone(), reason);
        }
        match self.worker_state.init_nccl_comm_with_ranks(
            comm_id,
            cmd.comm_generation,
            cmd.gang_gpus.clone(),
            cmd.rank as usize,
            cmd.world_size as usize,
            cmd.ordered_physical_ranks,
            &cmd.unique_id_b64,
        ) {
            Ok(nccl_comm_bytes) => Frame {
                event: Some(Event::NcclCommReady),
                reply: "init_nccl_comm".into(),
                ok: true,
                quiescent: true,
                comm_id,
                gang_gpus: cmd.gang_gpus,
                comm_generation: cmd.comm_generation,
                nccl_comm_bytes,
                hello: executor_api::Hello {
                    gpu_uuid: gpu.0,
                    worker_incarnation: inc,
                    ..executor_api::Hello::default()
                },
                ..Frame::default()
            },
            Err(err) => {
                if let Some(reason) = is_nccl_cuda_error_message(&err).then(|| err.clone()).or_else(|| self.check_cuda_context_health(&devs, true)) {
                    return self.nccl_init_poisoned_frame(&devs, comm_id, cmd.comm_generation, cmd.gang_gpus, err, reason);
                }
                self.nccl_init_failed_frame(
                    "init_nccl_comm",
                    "nccl_init_failed",
                    comm_id,
                    cmd.comm_generation,
                    cmd.gang_gpus,
                    err,
                )
            }
        }
    }

    fn on_abort_nccl_comm(&mut self, cmd: executor_api::AbortNcclComm) -> Frame {
        let gpu = self.worker_state.gpu_uuid();
        let inc = self.worker_state.worker_incarnation();
        let comm_id = cmd.effective_comm_id();
        let _ = self
            .worker_state
            .abort_nccl_comm_by_id(comm_id, cmd.comm_generation, &cmd.reason);
        let devs = self.session_devices();
        let poisoned = self.check_cuda_context_health(&devs, true);
        if let Some(ref reason) = poisoned { self.poison_cuda_context_for(&devs, reason); }
        Frame {
            event: Some(Event::NcclCommAborted),
            reply: "abort_nccl_comm".into(),
            ok: true,
            quiescent: poisoned.is_none(),
            poisoned: poisoned.unwrap_or_default(),
            comm_id,
            gang_gpus: cmd.gang_gpus,
            comm_generation: cmd.comm_generation,
            hello: executor_api::Hello {
                gpu_uuid: gpu.0,
                worker_incarnation: inc,
                ..executor_api::Hello::default()
            },
            ..Frame::default()
        }
    }

    fn on_forget_project(&mut self, project: &str) -> Frame {
        let (stage_memo_dropped, pre_encode_dropped, prepared_dropped) =
            self.worker_state.forget_project(project);
        tracing::info!(
            project = %project,
            stage_memo_dropped,
            pre_encode_dropped,
            prepared_dropped,
            "evicted project-scoped worker caches and preparations on ForgetProject"
        );
        Frame {
            reply: "forget_project".into(),
            ok: true,
            quiescent: true,
            fields: json!({
                "project": project,
                "stage_memo_dropped": stage_memo_dropped,
                "pre_encode_dropped": pre_encode_dropped,
                "prepared_dropped": prepared_dropped,
            }),
            ..Frame::default()
        }
    }

    fn on_hello(&self) -> Frame {
        let pid = std::process::id();
        let ppid = platform::process::parent_of(pid).unwrap_or(0);
        let sealed = SEALED_ENV_NAMES
            .iter()
            .map(|&name| (name.to_owned(), std::env::var(name).unwrap_or_default()))
            .collect();
        let option_b_worker = u32::from(
            !self.config.isolated_custom_gpu_kernel_worker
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
        let previews = u32::from(self.supports_live_previews());
        let (sidecar_sha256, sidecar_schema_hash) = self.resolve_hello_sidecar_identity();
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
                previews,
                releases: 1,
                prewarms: 1,
                option_b_worker,
                gpu_uuid: self.worker_state.gpu_uuid().0,
                worker_incarnation: self.worker_state.worker_incarnation(),
                nccl_version: self.worker_state.nccl_version_int(),
                parallel_capabilities,
                step_yield: 1,
                sidecar_schema_hash,
                sidecar_sha256,
                active_leases: self.worker_state.active_leases(),
            },
            ..Frame::default()
        }
    }

    /// Resolve `(sidecar_sha256, sidecar_schema_hash)` for `Hello` strictly from the live
    /// in-process loaded sidecar handle under `--features cuda` (preferring the most recently
    /// loaded handle matching this session's configured path so `Engine::cuda` reloads after an
    /// atomic on-disk swap are reflected accurately, and NEVER returning an unverified disk-only
    /// digest as a loaded sidecar after a load failure). On non-CUDA builds (e.g. macOS
    /// `.metallib`), falls back to explicit disk-only digest inspection (`SidecarIdentitySource::DiskProbe`)
    /// with `sidecar_schema_hash: None`. NEVER fabricates compile-time `SIDECAR_SCHEMA_HASH`
    /// (`#5031`, `#5159`, `cl-1446`).
    fn resolve_hello_sidecar_identity(&self) -> (Option<String>, Option<String>) {
        if let Some(loaded) = strassen::internal::kernels::loaded_sidecar_identity()
            && loaded.is_loaded_handle()
            && loaded_sidecar_identity_matches_configured_path(
                &loaded.path,
                self.config.sidecar_path.as_deref(),
                self.config.isolated_custom_gpu_kernel_worker,
            )
        {
            return (
                Some(loaded.sha256),
                loaded.schema_hash.map(|h| format!("0x{h:016x}")),
            );
        }
        #[cfg(feature = "cuda")]
        if let Some(bundle) = self
            .loaded_sidecar
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            return (
                Some(bundle.sha256().to_owned()),
                Some(format!("0x{:016x}", bundle.schema_hash())),
            );
        }
        let live_arch = if self.config.target_arch_explicit {
            Some(self.config.target_arch)
        } else {
            #[cfg(feature = "cuda")]
            {
                let dev = if self.devices.trim().is_empty() {
                    0
                } else {
                    parse_first_cuda_device(&self.devices)
                };
                strassen::internal::cuda_ffi::CudaBlockGraphRuntime::query_device_sm_code(dev)
                    .ok()
                    .and_then(SmArch::from_sm_code)
            }
            #[cfg(not(feature = "cuda"))]
            {
                None
            }
        };
        let resolved: Option<(PathBuf, Option<SmArch>)> =
            if let Some(cfg) = self
                .config
                .sidecar_path
                .as_deref()
                .filter(|p| !p.as_os_str().is_empty())
            {
                if cfg.is_file() {
                    let arch = strassen::internal::kernels::expected_arch_from_sidecar_filename(cfg)
                        .or(live_arch);
                    Some((cfg.to_path_buf(), arch))
                } else if !cfg.is_dir() {
                    None
                } else if cfg!(target_os = "macos") {
                    let m = cfg.join("strassen_kernels_apple.metallib");
                    m.is_file().then_some((m, None))
                } else {
                    live_arch
                        .and_then(|a| {
                            let c = cfg.join(a.sidecar_filename());
                            c.is_file().then_some((c, Some(a)))
                        })
                        .or_else(|| {
                            let mut found: Vec<_> = fs::read_dir(cfg)
                                .ok()?
                                .flatten()
                                .filter_map(|e| {
                                    let p = e.path();
                                    let a = p.is_file().then(|| {
                                        strassen::internal::kernels::expected_arch_from_sidecar_filename(&p)
                                    })??;
                                    (p.file_name()?.to_str()? == a.sidecar_filename())
                                        .then_some((p, Some(a)))
                                })
                                .collect();
                            (found.len() == 1).then(|| found.pop().unwrap())
                        })
                }
            } else {
                #[cfg(feature = "cuda")]
                {
                    if !self.config.isolated_custom_gpu_kernel_worker
                        && let Some(arch) = live_arch
                    {
                        discover_sidecar_path(None, arch).map(|p| (p, Some(arch)))
                    } else {
                        None
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    None
                }
            };
        let Some((path, arch)) = resolved else {
            return (None, None);
        };
        #[cfg(feature = "cuda")]
        {
            match strassen::internal::kernels::abi::KernelSidecarBundle::load_for_arch(&path, arch) {
                Ok(bundle) => {
                    let sha256 = bundle.sha256().to_owned();
                    let schema_hash = Some(format!("0x{:016x}", bundle.schema_hash()));
                    *self
                        .loaded_sidecar
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(bundle));
                    (Some(sha256), schema_hash)
                }
                Err(err) => {
                    // Never report an unverified on-disk SHA-256 as a loaded CUDA sidecar after
                    // `dlopen`/pin/ABI verification failed (`#5159`, `cl-1446`).
                    let disk_only_sha256 =
                        strassen::internal::kernels::probe_sidecar_identity(&path, arch)
                            .ok()
                            .map(|info| info.sha256);
                    tracing::warn!(
                        path = %path.display(),
                        disk_only_sha256 = disk_only_sha256.as_deref().unwrap_or("<unreadable>"),
                        error = %err,
                        "CUDA sidecar load failed during Hello; refusing to report disk-only digest as loaded sidecar"
                    );
                    (None, None)
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            strassen::internal::kernels::probe_sidecar_identity(&path, arch)
                .map(|info| {
                    debug_assert_eq!(
                        info.source,
                        strassen::internal::kernels::SidecarIdentitySource::DiskProbe
                    );
                    (Some(info.sha256), None)
                })
                .unwrap_or((None, None))
        }
    }

    /// Returns `true` only when the active runtime/module actually emits live preview frames
    /// (cr-356: never advertise `previews: 1` when nothing sends frames).
    fn supports_live_previews(&self) -> bool {
        false
    }

    fn on_start(&mut self, start: executor_api::Start) -> Frame {
        let requested_devs = if start.devices.trim().is_empty() {
            self.session_devices()
        } else {
            parse_all_cuda_devices(&start.devices)
        };
        if let Some(frame) =
            self.poisoned_command_refusal_for("start", String::new(), &requested_devs)
        {
            return frame;
        }
        self.started = true;
        self.devices = start.devices;
        if !self.devices.trim().is_empty() {
            let primary_dev = parse_first_cuda_device(&self.devices);
            self.llm_client_cache = self.worker_state.llm_client_for_gpu(primary_dev);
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
        self.prepared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .wasm
            .clear();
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
            match CompiledPlugin::from_file(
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
        self.stage_memo_settings = start.memo;
        self.worker_state.stage_memo_cache().configure(start.memo);
        self.shared_gpu = start.shared;
        strassen::engine::set_default_shared_gpu(self.shared_gpu);
        #[cfg(feature = "cuda")]
        for dev in parse_all_cuda_devices(&self.devices) {
            if let Some(mgr) = varena::GpuMemoryManager::get(dev) {
                mgr.set_shared(self.shared_gpu);
            }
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
            wasm_wit: self.wasm_plugin.as_ref().map(|_| WIT_PLUGIN_CONTRACT_VERSION),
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
        let construction = load.construction.clone();
        let store_leases = load.store_leases.clone();
        let frame = self.on_load_inner(load);
        if frame.ok {
            self.worker_state
                .record_construction_leases(&construction, &store_leases);
        }
        frame
    }

    fn on_load_inner(&mut self, load: executor_api::Load) -> Frame {
        let requested_devs = if load.devices.trim().is_empty() {
            self.session_devices()
        } else {
            parse_all_cuda_devices(&load.devices)
        };
        if let Some(frame) =
            self.poisoned_command_refusal_for("load", String::new(), &requested_devs)
        {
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

        // Load-time manifest field validation (`cr-362` / `cr-402` S6 / `cr-410` Wave 5).
        if let Some(ref doc) = construction_interface
            && let Some(fam) = doc.get("family").and_then(Value::as_str)
            && self.plugin_host.registry().contains(fam)
            && let Err(detail) = self
                .plugin_host
                .registry()
                .validate_package_interface(fam, doc)
        {
            return refusal("load", "manifest_field_unsupported", &detail);
        }

        let bindings: Vec<&executor_api::Binding> = load
            .models
            .iter()
            .filter(|b| !b.snapshot.is_empty() || !b.store.is_empty() || b.view.is_some())
            .collect();
        let declared = match crate::plugin_host::DeclaredTransformer::selections(&bindings, &construction_application) {
            Ok(declared) => declared,
            Err(e) => return refusal("load", "weight_validation_failed", &e.to_string()),
        };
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
        let mut primary: Option<(Arc<Checkpoint>, ResolvedCheckpoint)> = None;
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
        let mut text_encoder_model_name: Option<String> = None;
        let mut text_encoder_explicit = false;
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
                        text_encoder_model_name = if !binding.model.trim().is_empty() {
                            Some(binding.model.clone())
                        } else if !binding.package.trim().is_empty() {
                            Some(binding.package.clone())
                        } else {
                            None
                        };
                        if is_explicit_text_encoder_slot {
                            text_encoder_explicit = true;
                        }
                    }
                }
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

            let is_llm_app = is_llm_application(&construction_application);
            let is_explicit_te_for_non_llm = !is_llm_app
                && (slot_lower == "text_encoder"
                    || slot_lower == "text_encoder_2"
                    || slot_lower == "clip"
                    || slot_lower.ends_with(".text_encoder")
                    || (slot_lower == "llm" && !construction_application.trim().is_empty()));
            let primary_is_face_identity = primary
                .as_ref()
                .is_some_and(|(_, m)| m.family() == "face-identity");
            let primary_is_llm = primary
                .as_ref()
                .is_some_and(|(_, m)| m.family() == "llm");
            if let Some(selection) = declared.get(&idx) {
                match selection.bind(ck.header(), &binding.components, primary.is_some()) {
                    Ok(Some(model)) => primary = Some((Arc::clone(&ck), model)),
                    Ok(None) => {}
                    Err(e) => return refusal("load", "weight_validation_failed", &e.to_string()),
                }
            } else if declared.is_empty()
                && !is_explicit_vae_slot
                && !is_explicit_te_for_non_llm
                && (primary.is_none() || primary_is_face_identity || primary_is_llm)
            {
                match resolve_checkpoint(ck.header()) {
                    Ok(model) => {
                        let should_replace = match primary.as_ref().map(|(_, m)| m.family()) {
                            None => true,
                            Some("llm") => model.family() != "llm",
                            Some("face-identity") => {
                                model.family() != "face-identity" && model.family() != "llm"
                            }
                            Some(_) => false,
                        };
                        if should_replace {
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
                .unwrap_or_else(|| "No supported model architecture was found in this run's model checkpoints.".into());
            return refusal("load", "unsupported_architecture", &detail);
        };
        if model.family() == "llm" {
            text_encoder_binding = None;
            text_encoder_weights_fingerprint = None;
            text_encoder_model_name = None;
        }

        // If a separate `Load.models` binding carries a `p-h3-image` FP32 `text_connector`
        // alongside the shared 638-tensor H3 DiT (and no `audio_vae`), upgrade `minimax-h3` ->
        // `p-h3-image`.
        if model.family() == "minimax-h3"
            && text_connector_checkpoint.is_some()
            && audio_vae_checkpoint.is_none()
            && primary_checkpoint.header().component("audio_vae").is_none()
            && let Some(dit_comp) = primary_checkpoint.header().component("transformer")
        {
            match minimax_h3::PH3ImageModel::from_component(dit_comp) {
                Ok(ph3_model) => {
                    model = ResolvedCheckpoint::from_dit(Box::new(ph3_model));
                }
                Err(e) => return refusal("load", "unsupported_architecture", &e.to_string()),
            }
        }
        if let Some(detail) = foreign_weights_detail(
            self.plugin_host.registry(),
            construction_interface.as_ref(),
            &model,
        ) {
            return refusal("load", "weight_validation_failed", &detail);
        }

        let load_tel = strassen::telemetry::enter_scope();
        let load_primary_dev = first_device_ordinal(&load.devices).or_else(|| first_device_ordinal(&self.devices)).unwrap_or(0);
        let load_cuda_eng = LoadPrewarmEngineCell::default();
        let header = primary_checkpoint.header();
        let (dit_plan, stored_bytes, dominant_lane) = if let Some(arch) = model.as_dit() {
            let weights = match CheckpointResolver::resolve(header, arch) {
                Ok(w) => w,
                Err(e) => return refusal("load", "weight_validation_failed", &e.to_string()),
            };

            let dry_run_slots = build_dry_run_weight_slots(
                &primary_checkpoint,
                arch.component_name(),
                vae_checkpoint.as_ref(),
                audio_vae_checkpoint.as_ref(),
                pdd8_checkpoint.as_ref(),
                regenerate_lora_checkpoint.as_ref(),
                connectors_checkpoint.as_ref(),
                text_connector_checkpoint.as_ref(),
                flash_vsr_checkpoint.as_ref(),
                latent_upsampler_checkpoint.as_ref(),
                vocoder_checkpoint.as_ref(),
                &slots,
                None,
            );
            let family = model.family();
            let load_dry_run_opts = strassen_model::plugin::DryRunOptions::default().with_vram_budget_bytes(self.vram_budget_bytes);
            let dry_run_act_for_geom = |geom: &DenoiseGeometry| -> std::result::Result<u64, (&'static str, String)> {
                let tape = self.build_dry_run_tape_for_slots(family, geom, &dry_run_slots, 1, 0, None, &load_dry_run_opts)
                    .map_err(|detail| ("dry_run_plan_failed", detail))?;
                let resolver = self.resolve_load_workspace_resolver(load_primary_dev, &tape, &load_cuda_eng);
                Ok(DevicePrepPlan::prepare(&tape, resolver.as_ref(), 1).working_activation_bytes())
            };
            let plan_for_geom = |geom: &DenoiseGeometry| -> std::result::Result<
                (BlockStreamSchedule, ScheduleVerification, u64),
                (&'static str, String),
            > {
                let act_bytes = dry_run_act_for_geom(geom)?;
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
            let (schedule, verification, act_bytes, planned_geom) =
                match plan_for_geom(&default_geom) {
                    Ok((s, v, a)) => (s, v, a, default_geom),
                    Err((code, detail)) => {
                        // Ultra-tight explicit VRAM cap (e.g. 4–6 GiB where 4 MP / 2 MP activations
                        // leave insufficient stream window for even one block): fall back to 1 MP
                        // load-time verification for >1 MP image models while live invoke dry-run
                        // tapes still budget exact per-request geometry.
                        if let Some(fallback_geom) = fallback_1mp_image_geometry(&default_geom) {
                            match plan_for_geom(&fallback_geom) {
                                Ok((s, v, a)) => (s, v, a, fallback_geom),
                                Err((fb_code, fb_detail)) => {
                                    return refusal("load", fb_code, &fb_detail);
                                }
                            }
                        } else {
                            return refusal("load", code, &detail);
                        }
                    }
                };
            let default_tiled_activation_bytes =
                if let Some(fb_geom) = fallback_1mp_image_geometry(&planned_geom) {
                    dry_run_act_for_geom(&fb_geom)
                        .unwrap_or(act_bytes / 4)
                        .min(act_bytes)
                } else {
                    act_bytes / 4
                };
            let total_bytes = weights.total_stored_bytes;
            let lane = weights.dominant_lane;
            (
                Some(DitLoadedPlan {
                    weights,
                    default_schedule: schedule,
                    verification,
                    default_activation_bytes: act_bytes,
                    default_tiled_activation_bytes,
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

        let variant = model.variant_name().to_owned();
        let family = model.family();
        // A declared family was validated on entry and holds the weights to its plugin above.
        if let Some(ref doc) = construction_interface
            && doc.get("family").and_then(Value::as_str).is_none()
            && self.plugin_host.registry().contains(family)
            && let Err(detail) = self
                .plugin_host
                .registry()
                .validate_package_interface(family, doc)
        {
            return refusal("load", "manifest_field_unsupported", &detail);
        }
        let slot_count = slots.len();
        let has_vae = vae_checkpoint.is_some();
        let has_tokenizer = tokenizer.is_some();
        let has_text_encoder = text_encoder_binding.is_some();
        let has_pdd8_turbo = pdd8_checkpoint.is_some();

        let warm_runner = Arc::new(ConstructionWarmCache::new());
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
                text_encoder_model_name,
                tokenizer,
                tokenizer_2,
                slots,
                face_identity_bindings,
                store_root: self.config.root.clone(),
                warm_runner,
            },
        );
        // Live `varena::select_regime` invocation on EVERY model load (`var-043`, Codex #11).
        let loaded_ref = &self.constructions[&load.construction];
        let load_profile = loaded_ref.regime_weight_profile();
        let load_peak_act = loaded_ref
            .dit_plan
            .as_ref()
            .map_or(0, |p| p.default_activation_bytes);
        let load_usable = first_device_ordinal(&self.devices)
            .and_then(|dev| self.vram_authority.device(dev))
            .map(|ctx| ctx.snapshot().usable_capacity_bytes)
            .filter(|&u| u > 0)
            .unwrap_or_else(|| self.vram_budget_bytes.saturating_sub(crate::gpu_residency::DEFAULT_DRIVER_OVERHEAD_BYTES));
        let load_regime = varena::select_regime(load_profile.to_regime_input(load_usable, load_peak_act));
        tracing::info!(construction = %load.construction, family, regime = execution_regime_name(load_regime.regime), fits = load_regime.fits, "varena::select_regime evaluated load");

        // Pre-warm cuDNN plans for non-DiT models whose default dry-run tape carries vendor ops (`P1.6`).
        if loaded_ref.dit_plan.is_none() && self.plugin_host.registry().contains(family)
            && let Ok(tape) = self.build_dry_run_tape_for_slots(family, &default_denoise_geometry_for_family(family), &loaded_ref.dry_run_weight_slots_excluding(&BTreeMap::new()), 1, 0, None, &strassen_model::plugin::DryRunOptions::default().with_vram_budget_bytes(self.vram_budget_bytes))
        {
            let _ = DevicePrepPlan::prepare(&tape, self.resolve_load_workspace_resolver(load_primary_dev, &tape, &load_cuda_eng).as_ref(), 1);
        }
        let load_dispatch = load_tel.snapshot();
        let (cudnn_warm_ms, prepare_ms) = (load_dispatch.cudnn_compile_ms(), t0.elapsed().as_secs_f64() * 1000.0);
        let mut stages = vec![("resolve_cozytensors_and_vmm_plan".into(), prepare_ms)];
        if load_dispatch.cudnn_compiles + load_dispatch.cudnn_disk_hits + load_dispatch.cudnn_cache_hits > 0 {
            stages.push(("prewarm_cudnn_plans".into(), cudnn_warm_ms));
            tracing::info!(construction = %load.construction, family, cudnn_compile_ms = format_args!("{cudnn_warm_ms:.2}"), compiles = load_dispatch.cudnn_compiles, disk_hits = load_dispatch.cudnn_disk_hits, cache_hits = load_dispatch.cudnn_cache_hits, "pre-warmed cuDNN plans at model load");
        }
        let facts = LoadFacts {
            cuda_init_ms: Some(0.0),
            prepare_ms: Some(prepare_ms),
            stages,
            warm_ms: Some(cudnn_warm_ms),
            filled_bytes: Some(stored_bytes),
            device_free_bytes: Some(self.vram_budget_bytes as i64),
            device_total_bytes: Some(self.vram_budget_bytes as i64),
            ..Default::default()
        };
        let fields = serde_json::to_value(LoadFields {
            variant,
            family,
            lane: dominant_lane,
            regime: execution_regime_name(load_regime.regime),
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

    pub(crate) fn apply_attention_kernel_pin(payload: &mut Value, pin: &str) {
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
        if let Some(scope) = prep.project_scope.as_deref().filter(|s| !s.is_empty()) {
            self.worker_state.record_project_scope(scope);
            if !prep.request_id.is_empty() {
                self.prepared
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .project_scopes
                    .insert(prep.request_id.clone(), scope.to_owned());
            }
        }
        Self::apply_attention_kernel_pin(&mut prep.payload.0, &prep.attention_kernel);
        let pin_trimmed = prep.attention_kernel.trim();
        if !pin_trimmed.is_empty() && !prep.request_id.is_empty() {
            self.requested_attention_pins
                .insert(prep.request_id.clone(), pin_trimmed.to_owned());
        }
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
            self.prepared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .wasm
                .insert(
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
            self.prepared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .quantize
                .insert(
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

        // Strassen v1 `ModelPlugin` registry dispatch (`cr-406`, `cr-410` Wave 5); companion
        // workflows such as `_/orbit` are owned by their family plugin (`MinimaxH3Plugin`).
        if self.plugin_host.registry().contains(family) {
            let meta = PrepareMeta {
                application: construction_app,
                variant_name: &variant,
                block_count,
                residency_mode,
                output_schema: Some(&output_schema),
                encode_only: qwen_lm::is_encode_only_gemma4_unified(&loaded.primary_checkpoint),
            };
            let prep_call = match self.plugin_host.prepare_request(
                family,
                &prep.entrypoint,
                &prep.payload.0,
                &meta,
            ) {
                Ok(c) => c,
                Err(detail) => {
                    if detail.contains("encode_only_checkpoint") {
                        return Frame {
                            request_id: prep.request_id,
                            ..refusal("prepare_request", "encode_only_checkpoint", &detail)
                        };
                    }
                    return make_prepare_err(prep.request_id, detail);
                }
            };
            let features = prep_call.features.clone();
            let geometry = prep_call.geometry;
            let adjustments = prep_call.adjustments.clone();
            let variant_name = prep_call.invocation.variant_override.clone();
            let cancelled = acquire_cancel_flag(&self.cancelled_ids, &prep.request_id);
            self.prepared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .apps
                .insert(
                    prep.request_id.clone(),
                    PreparedPluginEntry {
                        construction: prep.construction,
                        call: prep_call,
                        geometry,
                        adjustments,
                        variant_name,
                        cancelled,
                    },
                );
            return make_prepare_ok(prep.request_id, features);
        }

        make_prepare_err(
            prep.request_id,
            format!("family `{family}` ({variant}) is not registered in PluginRegistry"),
        )
    }

    fn on_invoke_wasm<W: Write + Send>(
        &mut self,
        plugin: Arc<CompiledPlugin>,
        invoke: executor_api::Invoke,
        writer: &mut W,
    ) -> io::Result<Frame> {
        let t0 = Instant::now();
        let was_cancelled = is_cancelled(&self.cancelled_ids, &invoke.request_id);
        let prepared = self
            .prepared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .wasm
            .remove(&invoke.request_id);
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

        // RAII guard removing `invoke.request_id` from the cancel registry on drop (including
        // early returns or panics, `cl-1385`) and wiring the cancel flag into on-demand
        // `model_need` fetches (`cr-358`).
        let _cancel_flag_guard = CancelFlagGuard::new(
            Arc::clone(&self.cancelled_ids),
            invoke.request_id.clone(),
        );
        let _model_need_cancel_guard = self.active_fetcher.scoped_cancel(Arc::clone(&cancel_flag));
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

        let allowed_inputs = crate::media_io::StagedInputs::from_invoke(&invoke.inputs);
        let deadline = invoke
            .deadline_s
            .filter(|d| d.is_finite() && *d > 0.0)
            .map(|d| Instant::now() + Duration::from_secs_f64(d));

        const WASM_HOST_BRIDGE_CAPACITY: usize = 16;

        enum HostBridgeMsg {
            Event(WasmHostEvent),
            CallBuiltin {
                target: String,
                request_json: String,
                reply_tx: mpsc::SyncSender<std::result::Result<String, String>>,
            },
        }

        struct BridgeSink {
            tx: mpsc::SyncSender<HostBridgeMsg>,
            cancel_flag: Arc<AtomicBool>,
        }
        impl EventSink for BridgeSink {
            fn on_event(&mut self, event: WasmHostEvent) {
                if self.cancel_flag.load(Ordering::Acquire) {
                    return;
                }
                let _ = self.tx.send(HostBridgeMsg::Event(event));
            }
        }

        struct BridgeBackend {
            tx: mpsc::SyncSender<HostBridgeMsg>,
            cancel_flag: Arc<AtomicBool>,
        }
        impl BridgeBackend {
            fn call_raw(
                &mut self,
                target: &str,
                request_json: &str,
            ) -> std::result::Result<String, HostError> {
                if self.cancel_flag.load(Ordering::Acquire) {
                    return Err(HostError::cancelled());
                }
                let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                self.tx
                    .send(HostBridgeMsg::CallBuiltin {
                        target: target.to_owned(),
                        request_json: request_json.to_owned(),
                        reply_tx,
                    })
                    .map_err(|_| HostError::internal("wasm host bridge closed"))?;
                reply_rx
                    .recv()
                    .map_err(|_| HostError::internal("wasm host builtin callback closed"))?
                    .map_err(|msg| HostError::new("call_failed", msg, false))
            }
        }
        impl PluginHostBackend for BridgeBackend {
            fn call(
                &mut self,
                function: &str,
                request_json: &str,
            ) -> std::result::Result<String, HostError> {
                self.call_raw(function, request_json)
            }

            fn llm_ask(&mut self, req: LlmRequest) -> std::result::Result<LlmResponse, HostError> {
                let target = match req.model.as_deref().map(str::trim).filter(|m| !m.is_empty()) {
                    Some(m) if m.contains('/') => m.to_owned(),
                    Some(m) => format!("{m}/ask"),
                    None => "_/qwen3.6/ask".to_owned(),
                };
                let mut payload = serde_json::Map::new();
                payload.insert(
                    "prompt".into(),
                    json!({
                        "text": req.prompt,
                        "references": req.images,
                    }),
                );
                if let Some(system) = req.system {
                    payload.insert("system".into(), Value::String(system));
                }
                if let Some(max_tokens) = req.max_tokens {
                    payload.insert("max_tokens".into(), json!(max_tokens));
                }
                if let Some(temperature) = req.temperature {
                    payload.insert("temperature".into(), json!(temperature));
                }
                if let Some(schema) = req.json_schema {
                    payload.insert("json_schema".into(), Value::String(schema));
                }
                let raw = self.call_raw(&target, &Value::Object(payload).to_string())?;
                let parsed = serde_json::from_str::<Value>(&raw).ok();
                let text = parsed
                    .as_ref()
                    .and_then(|v| {
                        v.get("result")
                            .and_then(|r| r.get("text"))
                            .or_else(|| v.get("text"))
                            .and_then(Value::as_str)
                    })
                    .map(str::to_owned)
                    .unwrap_or(raw);
                let finish_reason = parsed
                    .as_ref()
                    .and_then(|v| {
                        v.get("result")
                            .and_then(|r| r.get("finish_reason"))
                            .or_else(|| v.get("finish_reason"))
                            .and_then(Value::as_str)
                    })
                    .map(str::to_owned);
                Ok(LlmResponse {
                    text,
                    model: target,
                    finish_reason,
                })
            }
        }

        let now = Instant::now();
        let previews_enabled = self.supports_live_previews()
            && self
                .preview_deadlines
                .get(&invoke.request_id)
                .is_some_and(|dl| *dl > now);

        let ctx = PluginInvokeContext {
            request_id: invoke.request_id.clone(),
            entrypoint,
            request_json,
            spool: invoke.spool.clone(),
            max_output_bytes: invoke.max_output_bytes,
            allowed_inputs,
            cancel: CancelSignal::from_flag(Arc::clone(&cancel_flag)),
            deadline,
            previews_enabled,
        };

        let request_id = invoke.request_id.clone();
        let builtin_handler = self.config.builtin_handler.clone();
        let mut io_err: Option<io::Error> = None;

        let exec_res = std::thread::scope(|scope| {
            let (tx, rx) = mpsc::sync_channel::<HostBridgeMsg>(WASM_HOST_BRIDGE_CAPACITY);
            let sink = Box::new(BridgeSink {
                tx: tx.clone(),
                cancel_flag: Arc::clone(&cancel_flag),
            });
            let backend = Box::new(BridgeBackend {
                tx,
                cancel_flag: Arc::clone(&cancel_flag),
            });
            let worker = scope.spawn(move || plugin.invoke(ctx, sink, backend));

            while let Ok(msg) = rx.recv() {
                if cancel_flag.load(Ordering::Acquire) {
                    if let HostBridgeMsg::CallBuiltin { reply_tx, .. } = msg {
                        let _ = reply_tx.send(Err("cancelled".into()));
                    }
                    break;
                }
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
                    HostBridgeMsg::Event(WasmHostEvent::Preview { mime, bytes }) => {
                        if !previews_enabled {
                            continue;
                        }
                        let frame = Frame {
                            event: Some(Event::Progress),
                            request_id: request_id.clone(),
                            kind: Kind::Preview,
                            preview: Some(executor_api::PreviewFrame {
                                position: 0,
                                total: 0,
                                media_type: mime,
                                width: 0,
                                height: 0,
                                frames: 1,
                                data: bytes,
                            }),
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

            // Drop the receiver before joining `worker` so a guest blocked in
            // `SyncSender::send` after an early break (I/O error or cancel) wakes
            // immediately with `SendError` instead of deadlocking `worker.join()`.
            drop(rx);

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
                let max_result_bytes = MAX_RESULT_JSON_BYTES;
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
                    WasmError::GuestError { .. }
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
        self.worker_state.pre_encode_cache().cancel_request(request_id);
        self.on_cancel_cleanup(request_id);
    }

    /// Remove any queued preparation/preview state for `request_id` WITHOUT mutating
    /// `self.cancelled_ids` (used by `serve_stream_split` after the reader thread has already
    /// set the live cancel flag, so a Cancel arriving mid-invoke never re-inserts a stale flag
    /// after `on_invoke` has cleared it).
    fn on_cancel_cleanup(&mut self, request_id: &str) {
        let (cancelled_construction, still_prepared) = {
            let mut prep = self.prepared.lock().unwrap_or_else(|e| e.into_inner());
            let mut cancelled_construction = None;
            if let Some(app) = prep.apps.remove(request_id) {
                cancelled_construction = Some(app.construction);
            }
            if let Some(q) = prep.quantize.remove(request_id) {
                cancelled_construction.get_or_insert(q.construction);
            }
            if let Some(w) = prep.wasm.remove(request_id) {
                cancelled_construction.get_or_insert(w.construction);
            }
            prep.project_scopes.remove(request_id);
            let still_prepared = cancelled_construction.as_deref().is_some_and(|construction| {
                prep.apps.values().any(|p| p.construction == construction)
                    || prep.quantize.values().any(|p| p.construction == construction)
                    || prep.wasm.values().any(|p| p.construction == construction)
            });
            (cancelled_construction, still_prepared)
        };
        self.requested_attention_pins.remove(request_id);
        self.preview_deadlines.remove(request_id);
        self.prewarm.clear_handover_for_request(request_id);
        if let Some(construction) = cancelled_construction
            && !still_prepared
        {
            self.prewarm
                .clear_handover_for_request(&format!("construction:{construction}"));
        }
    }

    fn on_preview(&mut self, request_id: &str, for_ms: u64) {
        let now = Instant::now();
        self.preview_deadlines.retain(|_, dl| *dl > now);
        if for_ms == 0 {
            self.preview_deadlines.remove(request_id);
        } else {
            self.preview_deadlines.insert(
                request_id.to_owned(),
                now + Duration::from_millis(for_ms),
            );
        }
    }

    fn has_active_gpu_construction(&self) -> bool {
        self.constructions
            .values()
            .any(|c| c.warm_runner.residency() == Some(WarmResidency::Gpu))
    }

    fn effective_host_ram_budget_bytes(&self) -> u64 {
        let host = varena::ledger::host::budget();
        compute_effective_host_ram_budget_bytes(
            self.config.host_ram_budget_bytes,
            self.worker_state.host_ram_credit_bytes(),
            host.total,
            host.room(),
            self.retained_host_ram_bytes(),
        )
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
            if let Some(loaded) = self.constructions.get(ex) {
                collect_construction_pinned_owners(ex, loaded, &mut exclude_owners);
            } else {
                exclude_owners.push(ex);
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
                let peak = loaded.default_peak_vram_bytes();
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
        if let Some(client) = self.llm_client_cache.take() {
            drop(client);
        }
    }

    /// Immediately release GPU and host-RAM residency when an `Invoke` settles as `failed` or
    /// `canceled` (`P1.2`), keeping the lightweight `LoadedConstruction` header loaded (`Cold`)
    /// so Engine's `loaded` set stays in sync with zero lingering VRAM, pinned slabs, or idle TE.
    fn release_residency_on_failed_or_cancelled_settle(&mut self, construction: &str, active_devices: &[i32]) {
        self.prewarm.release(construction);
        let Some(loaded) = self.constructions.get(construction) else { return; };
        let te_key = |c: &LoadedConstruction| c.text_encoder_binding.as_ref().map(|(s, _, comp)| {
            llm_construction_name(s, Some(comp.as_str()), c.text_encoder_weights_fingerprint.as_deref())
        });
        let (mut target_ref, mut sibling_ref) = (Vec::new(), Vec::new());
        collect_construction_pinned_owners(construction, loaded, &mut target_ref);
        let target_owners: Vec<String> = target_ref.into_iter().map(str::to_owned).collect();
        let (te_construction, mut te_shared) = (te_key(loaded), false);
        for (other_name, other) in &self.constructions {
            if other_name == construction || !other.warm_runner.is_occupied() { continue; }
            collect_construction_pinned_owners(other_name, other, &mut sibling_ref);
            te_shared |= te_construction.is_some() && te_key(other) == te_construction;
        }
        let sibling_owners: Vec<String> = sibling_ref.into_iter().map(str::to_owned).collect();
        let unshared_te = te_construction.filter(|_| !te_shared);

        let session_devs = parse_all_cuda_devices(&self.devices);
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        let engine_devs: Vec<i32> = loaded.warm_runner.resident_engines().iter().map(|e| e.device_ordinal()).collect();
        #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
        let engine_devs: Vec<i32> = Vec::new();
        let mut target_devs = construction_target_devices(&engine_devs, loaded.warm_runner.cached_key().map(|k| k.device), &session_devs);
        for d in active_devices.iter().copied().chain(
            self.vram_authority.device_contexts().into_iter().filter(|c| c.model(construction).is_some()).map(|c| c.gpu_id()),
        ) { if !target_devs.contains(&d) { target_devs.push(d); } }
        let peak = loaded.default_peak_vram_bytes();
        // Drop runner first so VMM WeightRegions unmap & SharedPinnedSlot Arcs become sole owners.
        let evicted_runner_dev = loaded.warm_runner.clear();
        if let Some(dev) = evicted_runner_dev && !target_devs.contains(&dev) { target_devs.push(dev); }

        let poisoned = self.is_cuda_poisoned();
        if !poisoned {
            self.prewarm.drain_cancelled();
        }
        // Clear `shared_flux2_vae` and retire GPU idle/async fences BEFORE evicting pinned host
        // slabs so `SharedPinnedSlot::evict_pinned()` observes `is_sole_owner() == true`.
        for &dev in &target_devs {
            let other_gpu = self.constructions.iter().any(|(n, c)| {
                n != construction && c.warm_runner.residency() == Some(WarmResidency::Gpu)
                    && c.warm_runner.cached_key().is_none_or(|k| k.device == dev)
            });
            #[cfg(any(feature = "cuda", feature = "metal"))]
            if !poisoned {
                if !other_gpu { let _ = self.shared_flux2_vae.clear_device(dev); reclaim_gpu_idle(dev); }
                else { let _ = crate::gpu_residency::reclaim_after_eviction(dev); }
            }
            let dev_llm = self.worker_state.llm_client_for_gpu(dev);
            if !poisoned {
                if !other_gpu {
                    dev_llm.release_idle_constructions(dev, &["*".to_owned()]);
                    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
                    { let _ = dev_llm.reclaim_idle_if_above(dev, SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES, false); }
                } else if let Some(ref te) = unshared_te {
                    dev_llm.release_idle_constructions(dev, std::slice::from_ref(te));
                }
            }
            if let Some(ctx) = self.vram_authority.device(dev) {
                ctx.set_model_residency(construction, ModelResidencyTier::Cold, 0, peak, 0, 0);
                if let Some(snap) = dev_llm.last_memory_snapshot() { ctx.update_llm_from_rpc_snapshot(&snap, dev_llm.is_in_flight()); }
                else { ctx.update_llm_residency(LlmSidecarResidency::default()); }
            }
        }
        let freed_pinned =
            reclaim_pinned_host_slabs_for_release(&target_owners, &sibling_owners, poisoned);
        if !poisoned && !self.has_active_gpu_construction() { self.evict_idle_llm_client_if_quiescent(); }
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        if !target_devs.is_empty() { self.sync_vram_authority_for_devices(&target_devs); }
        if evicted_runner_dev.is_some() || freed_pinned > 0 {
            tracing::info!(construction = %construction, devices = ?target_devs, evicted_runner = evicted_runner_dev.is_some(), freed_pinned_host_mib = freed_pinned >> 20, "released GPU and host residency on failed/cancelled invoke settle");
        }
    }

    /// Single-authority pre-invoke VRAM relief: delegates Strassen weight/scratch reclamation to
    /// `varena::GpuMemoryManager::ensure_free_vram` (exact aligned shortfall, Rungs 1–4, zero
    /// manual sibling loops), falling back to external/non-varena caches (`cozy-llama`, idle
    /// Ulysses follower cache, `shared_flux2_vae`) ONLY if live free VRAM remains short.
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    fn relieve_vram_pressure_for_invoke(
        &mut self,
        incoming_name: &str,
        devs: &[i32],
        plan: &DevicePrepPlan,
        regime: varena::ExecutionRegime,
    ) -> varena::Result<(u64, u64, Vec<Arc<strassen::engine::Engine>>)> {
        let Some(&dev) = devs.first() else {
            return Ok((0, 0, Vec::new()));
        };
        let cu_rt =
            strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device_scoped(dev, 0).ok();
        let vram_authority_for_mem = Arc::clone(&self.vram_authority);
        let vram_cap_for_mem = self.vram_cap_bytes;
        let query_mem = || -> Option<(u64, u64)> {
            if let Some(ref rt) = cu_rt
                && let Ok((free, total)) = rt.mem_info()
            {
                return Some((free as u64, total as u64));
            }
            let free = varena::device_free_bytes(dev)?;
            let total = vram_authority_for_mem
                .device(dev)
                .map_or(0, |c| c.total_vram_bytes());
            Some((free, total))
        };
        let query_free = || -> Option<u64> {
            let (raw_free, raw_total) = query_mem()?;
            let fallback_used = vram_authority_for_mem
                .device(dev)
                .map_or(0, |c| c.snapshot().accounted_used_vram_bytes);
            Some(crate::gpu_residency::effective_free_vram_bytes(
                raw_free,
                raw_total,
                vram_cap_for_mem,
                fallback_used,
            ))
        };
        // Fail closed when device VRAM capacity cannot be queried (never silently admit on unknown/0).
        let Some((raw_live_free, raw_total_vram)) = query_mem().filter(|&(_, total)| total > 0)
        else {
            return Err(varena::Error::Invalid("unknown device VRAM capacity"));
        };
        let total_vram = effective_gpu_capacity_bytes(
            raw_total_vram,
            self.vram_cap_bytes,
            self.vram_budget_bytes,
        );
        let dev_ctx = self.vram_authority.get_or_create_device(dev, raw_total_vram);
        record_device_uuid_on_ctx(&dev_ctx, dev, &self.worker_state, devs.len() == 1);
        dev_ctx.set_software_vram_cap(self.vram_cap_bytes);
        self.sync_vram_authority_for_devices(devs);
        let live_free = crate::gpu_residency::effective_free_vram_bytes(
            raw_live_free,
            raw_total_vram,
            self.vram_cap_bytes,
            dev_ctx.snapshot().accounted_used_vram_bytes,
        );
        let Some(incoming) = self.constructions.get(incoming_name) else {
            return Ok((0, total_vram, Vec::new()));
        };
        let profile = incoming.regime_weight_profile();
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
        let active_required = plan_required_free_vram_bytes(
            plan,
            profile,
            regime,
            incoming_resident_weight_bytes,
            incoming_already_on_gpu,
            total_vram,
        );
        let cold_plan_peak =
            plan_required_free_vram_bytes(plan, profile, regime, 0, false, total_vram);
        let post_te_required_headroom =
            post_te_required_headroom_bytes(cold_plan_peak, weight_bytes, total_vram);
        tracing::debug!(
            construction = %incoming_name,
            device = dev,
            regime = execution_regime_name(regime),
            active_required_mib = active_required >> 20,
            cold_plan_peak_mib = cold_plan_peak >> 20,
            "DevicePrepPlan-derived pre-invoke VRAM relief target"
        );
        let preserve_matching_te = incoming.text_encoder_binding.as_ref().is_some_and(
            |(snap, _store, comp)| {
                let dev_llm = self.worker_state.llm_client_for_gpu(dev);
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
        let final_required = effective_post_te_headroom_bytes(0, post_te_required_headroom, false);
        let mut all_incoming_region_ids: Vec<u64> = Vec::new();
        let mut incoming_owner_ids_by_dev: Vec<(i32, u64)> = Vec::new();
        for &d in devs {
            let mut dev_regions: Vec<u64> = Vec::new();
            for eng in &incoming_engines {
                if eng.device_ordinal() == d {
                    for rid in eng.varena_weight_region_ids() {
                        if !dev_regions.contains(&rid) {
                            dev_regions.push(rid);
                        }
                        if !all_incoming_region_ids.contains(&rid) {
                            all_incoming_region_ids.push(rid);
                        }
                    }
                    if let Some(oid) = eng.varena_owner_id()
                        && !incoming_owner_ids_by_dev.contains(&(d, oid))
                    {
                        incoming_owner_ids_by_dev.push((d, oid));
                    }
                }
            }
            if let Some(mgr) = varena::GpuMemoryManager::get(d) {
                mgr.set_upcoming_region_order(&dev_regions);
            }
        }
        let worker_state = Arc::clone(&self.worker_state);
        let shared_flux2_vae = self.shared_flux2_vae.clone();
        let relieved = run_pre_invoke_vram_relief(
            live_free,
            active_required,
            incoming_weights_still_resident,
            preserve_matching_te,
            &query_free,
            |req| {
                let _region_protect = varena::protect_reclaim_regions(&all_incoming_region_ids);
                let _owner_protects: Vec<varena::ReclaimProtectGuard> = incoming_owner_ids_by_dev
                    .iter()
                    .filter_map(|&(d, oid)| {
                        varena::GpuMemoryManager::get(d).map(|mgr| {
                            mgr.protect_reclaim(varena::ReclaimProtect::NONE.with_hook_owner(oid))
                        })
                    })
                    .collect();
                let _te_preserve_guards: Vec<_> = devs
                    .iter()
                    .map(|&d| {
                        worker_state
                            .llm_client_for_gpu(d)
                            .preserve_matching_te_guard(preserve_matching_te)
                    })
                    .collect();
                crate::gpu_residency::try_ensure_free_vram_across_devices_with(
                    devs,
                    req,
                    crate::gpu_residency::try_ensure_free_vram,
                )
            },
            || {
                let dev_llm = worker_state.llm_client_for_gpu(dev);
                if dev_llm.is_in_flight() {
                    return;
                }
                if dev_llm.child_pid.load(Ordering::Acquire) == 0
                    && dev_llm.shared_daemon_target().is_none()
                {
                    let _ = dev_llm.probe_shared_daemon_on_disk(dev);
                }
                let _ = dev_llm.reclaim_idle_if_above(dev, SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES, false);
                if let Some(snap) = dev_llm.last_memory_snapshot() {
                    dev_ctx.update_llm_from_rpc_snapshot(&snap, dev_llm.is_in_flight());
                } else {
                    dev_ctx.update_llm_residency(LlmSidecarResidency::default());
                }
            },
            || {},
            || {
                if shared_flux2_vae.count_on_device(dev) > 0 {
                    for entry in shared_flux2_vae.take_device(dev) {
                        let _ = entry.engine.release_ephemeral_buffers_reporting();
                        let _ = entry.engine.reclaim_own_vmm_weights();
                        drop(entry);
                    }
                    let _ = crate::gpu_residency::trim_gpu_fast(dev);
                }
            },
        )?;
        if relieved {
            self.enforce_host_ram_budget_excluding(Some(incoming_name));
            self.sync_vram_authority_for_devices(devs);
            tracing::info!(
                construction = %incoming_name,
                device = dev,
                free_final_mib = query_free().unwrap_or(0) >> 20,
                required_mib = final_required >> 20,
                "completed pre-invoke VRAM pressure relief"
            );
        }
        Ok((final_required, total_vram, incoming_engines))
    }

    fn on_release(&mut self, constructions: &[String]) {
        let session_devs: Vec<i32> = if self.devices.trim().is_empty() {
            Vec::new()
        } else {
            parse_all_cuda_devices(&self.devices)
        };
        let te_key = |c: &LoadedConstruction| {
            c.text_encoder_binding.as_ref().map(|(s, _, comp)| {
                llm_construction_name(
                    s,
                    Some(comp.as_str()),
                    c.text_encoder_weights_fingerprint.as_deref(),
                )
            })
        };
        let mut removed_tes: Vec<String> = Vec::new();
        let mut removed_owners: Vec<String> = Vec::new();
        for name in constructions {
            self.worker_state.release_construction_leases(name);
            self.prewarm.release(name);
            if let Some(loaded) = self.constructions.remove(name) {
                let mut owner_refs = Vec::new();
                collect_construction_pinned_owners(name, &loaded, &mut owner_refs);
                for o in owner_refs {
                    if !removed_owners.iter().any(|existing| existing == o) {
                        removed_owners.push(o.to_owned());
                    }
                }
                if let Some(te) = te_key(&loaded)
                    && !removed_tes.contains(&te)
                {
                    removed_tes.push(te);
                }
                if session_devs.is_empty() {
                    for ctx in self.vram_authority.device_contexts() {
                        ctx.remove_model(name);
                    }
                } else {
                    for &dev in &session_devs {
                        if let Some(ctx) = self.vram_authority.device(dev) {
                            ctx.remove_model(name);
                        }
                    }
                }
                let reclaim_device_idle = !self.has_active_gpu_construction();
                loaded.clear_warm_runner(reclaim_device_idle);
                drop(loaded);
            }
            self.weightless_constructions.remove(name);
            self.wasm_constructions.remove(name);
            self.prepared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain_excluding_construction(name);
        }
        let poisoned = self.is_cuda_poisoned();
        let has_active_gpu = self.has_active_gpu_construction();
        // Wait for any cancelled prewarm job to drop its local slab Arcs, then drop shared
        // `Flux2Vae` and retire GPU idle/async fences BEFORE evicting pinned host slabs so
        // `SharedPinnedSlot::evict_pinned()` sees `is_sole_owner() == true` (`cl-1443`).
        if !poisoned {
            self.prewarm.drain_cancelled();
        }
        #[cfg(any(feature = "cuda", feature = "metal"))]
        if !poisoned && !has_active_gpu {
            if session_devs.is_empty() {
                for dev in self.shared_flux2_vae.clear() {
                    reclaim_gpu_idle(dev);
                }
            } else {
                for &dev in &session_devs {
                    let _ = self.shared_flux2_vae.clear_device(dev);
                    reclaim_gpu_idle(dev);
                }
            }
        }
        // Release pinned host-RAM weight slabs (`cuMemHostAlloc` / `SharedPinnedHostWeightCache`)
        // owned by the released constructions (`cl-1443`): dropping only the warm runner leaves
        // `GLOBAL_SHARED_PINNED_HOST_WEIGHT_CACHE` holding 20–30 GiB of `/dev/zero (deleted)`
        // shmem across `Command::Release`, starving subsequent standalone `cozy-llama` processes
        // on 64 GiB pods.
        let mut sibling_owners: Vec<String> = Vec::new();
        for (other_name, other) in &self.constructions {
            if !other.warm_runner.is_occupied() {
                continue;
            }
            let mut refs = Vec::new();
            collect_construction_pinned_owners(other_name, other, &mut refs);
            for o in refs {
                if !sibling_owners.iter().any(|existing| existing == o) {
                    sibling_owners.push(o.to_owned());
                }
            }
        }
        let freed_pinned_host =
            reclaim_pinned_host_slabs_for_release(&removed_owners, &sibling_owners, poisoned);
        if freed_pinned_host > 0 {
            tracing::info!(
                constructions = ?constructions,
                freed_pinned_host_mib = freed_pinned_host >> 20,
                remaining_occupied = !sibling_owners.is_empty(),
                "released pinned host weight slabs on Command::Release"
            );
        }
        let target_devs: Vec<i32> = if session_devs.is_empty() {
            vec![first_device_ordinal(&self.devices).unwrap_or(0)]
        } else {
            session_devs.clone()
        };
        // Unload idle shared `cozy-llama` TE residency synchronously before `Hello` confirms
        // `Release` (`cl-1443`): dropping only the client handle leaves `--multi-client` daemons
        // holding 8–16 GiB of TE VRAM for `--idle-timeout-secs 600` behind incoming standalone LLMs.
        if !poisoned {
            let active_gpu_tes: Vec<String> = self
                .constructions
                .values()
                .filter(|other| other.warm_runner.residency() == Some(WarmResidency::Gpu))
                .filter_map(te_key)
                .collect();
            match plan_on_release_llm_cleanup(has_active_gpu, &removed_tes, &active_gpu_tes) {
                OnReleaseLlmAction::FullUnloadAll => {
                    for &dev in &target_devs {
                        let dev_llm = self.worker_state.llm_client_for_gpu(dev);
                        dev_llm.release_idle_constructions(dev, &["*".to_owned()]);
                        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
                        {
                            let _ = dev_llm.reclaim_idle_if_above(
                                dev,
                                SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES,
                                false,
                            );
                        }
                        if let Some(ctx) = self.vram_authority.device(dev) {
                            if let Some(snap) = dev_llm.last_memory_snapshot() {
                                ctx.update_llm_from_rpc_snapshot(&snap, dev_llm.is_in_flight());
                            } else {
                                ctx.update_llm_residency(LlmSidecarResidency::default());
                            }
                        }
                    }
                }
                OnReleaseLlmAction::UnloadUnshared(unshared_tes) => {
                    for &dev in &target_devs {
                        let dev_llm = self.worker_state.llm_client_for_gpu(dev);
                        dev_llm.release_idle_constructions(dev, &unshared_tes);
                        if let Some(ctx) = self.vram_authority.device(dev) {
                            if let Some(snap) = dev_llm.last_memory_snapshot() {
                                ctx.update_llm_from_rpc_snapshot(&snap, dev_llm.is_in_flight());
                            } else {
                                ctx.update_llm_residency(LlmSidecarResidency::default());
                            }
                        }
                    }
                }
                OnReleaseLlmAction::None => {}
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
            name != &map.construction && c.warm_runner.residency() == Some(WarmResidency::Gpu)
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
                match outcome {
                    WarmDemoteOutcome::EvictedToCold(dev) => Some(dev),
                    WarmDemoteOutcome::DemotedToHostRam(_)
                    | WarmDemoteOutcome::Leased(_)
                    | WarmDemoteOutcome::Empty => None,
                }
            }
            Level::Gpu => {
                // RT-4 (`cr-378`): never flip residency to `Gpu` unless weights are actually
                // mapped in VRAM; `on_map` reports `residency` from live mapped VMM state below.
                None
            }
        };
        if map.level == Level::Ram {
            self.enforce_host_ram_budget();
        }
        if let Some(c) = self.constructions.get(&map.construction) {
            let session_devs = parse_all_cuda_devices(&self.devices);
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            let engines = c.warm_runner.resident_engines();
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            let engine_devs: Vec<i32> = engines.iter().map(|e| e.device_ordinal()).collect();
            #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
            let engine_devs: Vec<i32> = Vec::new();
            let cached_key_dev = c.warm_runner.cached_key().map(|k| k.device).or(evicted_dev);
            let target_devs =
                construction_target_devices(&engine_devs, cached_key_dev, &session_devs);
            // Derive tier strictly from actual mapped GPU residency (`cr-378` RT-4),
            // never from phantom `warm_level` or `promote_to_gpu` flags.
            let tier = match c.warm_runner.residency() {
                Some(WarmResidency::Gpu) => ModelResidencyTier::Gpu,
                Some(WarmResidency::HostRam) => ModelResidencyTier::HostRam,
                None => ModelResidencyTier::Cold,
            };
            for ctx in self.vram_authority.device_contexts() {
                if target_devs.contains(&ctx.gpu_id()) {
                    let weight_vram_bytes = match tier {
                        ModelResidencyTier::Gpu => {
                            #[cfg(all(
                                feature = "cuda",
                                any(target_os = "linux", target_os = "windows")
                            ))]
                            {
                                let mapped: u64 = engines
                                    .iter()
                                    .filter(|e| e.device_ordinal() == ctx.gpu_id())
                                    .map(|e| e.vmm_weight_vram_bytes())
                                    .sum();
                                if mapped > 0 {
                                    mapped
                                } else {
                                    c.estimated_gpu_weight_bytes()
                                }
                            }
                            #[cfg(not(all(
                                feature = "cuda",
                                any(target_os = "linux", target_os = "windows")
                            )))]
                            {
                                c.estimated_gpu_weight_bytes()
                            }
                        }
                        ModelResidencyTier::HostRam | ModelResidencyTier::Cold => 0,
                    };
                    ctx.set_model_residency(
                        &map.construction,
                        tier,
                        weight_vram_bytes,
                        c.default_peak_vram_bytes(),
                        c.estimated_host_ram_bytes(),
                        c.warm_runner.last_used_seq().unwrap_or(0),
                    );
                }
            }
        }
        if map.level == Level::Ram {
            #[cfg(any(feature = "cuda", feature = "metal"))]
            if !self.has_active_gpu_construction() && !self.is_cuda_poisoned() {
                let candidate_devs: Vec<i32> = if self.devices.trim().is_empty() {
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
                            let dev_llm = self.worker_state.llm_client_for_gpu(dev);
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
        let request_id = invoke.request_id.clone();
        let construction = invoke.construction.clone();
        let entrypoint = invoke.entrypoint.clone();
        let active_comm_key = resolve_invoke_comm_key(&invoke);
        let prepared_pin = self
            .requested_attention_pins
            .remove(&request_id)
            .unwrap_or_default();
        let requested_pin = if !invoke.attention_kernel.trim().is_empty() {
            invoke.attention_kernel.trim().to_owned()
        } else {
            prepared_pin
        };
        let active_devices: Vec<i32> = if !invoke.target_devices.is_empty() {
            let mut devs = invoke.target_devices.clone();
            devs.sort_unstable();
            devs.dedup();
            devs
        } else {
            first_device_ordinal(&self.devices).into_iter().collect()
        };
        let active_warm_runner = self
            .constructions
            .get(&construction)
            .map(|c| Arc::clone(&c.warm_runner));
        let local_device = active_devices.first().copied().unwrap_or(0);
        let _yield_guard = ActiveYieldGuard::register(
            Arc::clone(&self.yield_registry),
            &request_id,
            active_comm_key,
            active_warm_runner,
            local_device,
        );
        let _invoke_lease_guard = self
            .worker_state
            .acquire_invoke_leases(&request_id, &invoke.store_leases);
        let telemetry_scope = strassen::telemetry::enter_scope();
        #[cfg(feature = "cuda")]
        let varena_before = snapshot_varena_device_stats(&self.devices);
        let t_obs = Instant::now();

        let mut res = self.on_invoke_inner(invoke, writer);
        self.preview_deadlines.remove(&request_id);
        drop(_yield_guard);
        if let Ok(ref frame) = res
            && invoke_settled_failed_or_cancelled(frame)
        {
            self.release_residency_on_failed_or_cancelled_settle(&construction, &active_devices);
        }

        if let Ok(ref mut frame) = res {
            let dispatch_delta = telemetry_scope.snapshot();
            #[cfg(feature = "cuda")]
            let varena_after = snapshot_varena_device_stats(&self.devices);
            #[cfg(not(feature = "cuda"))]
            let varena_before: Vec<(i32, VarenaStatSnap)> = Vec::new();
            #[cfg(not(feature = "cuda"))]
            let varena_after: Vec<(i32, VarenaStatSnap)> = Vec::new();
            let primary_gpu = active_devices
                .first()
                .copied()
                .or_else(|| first_device_ordinal(&self.devices));
            let family_label = self
                .constructions
                .get(&construction)
                .map(|c| c.family())
                .unwrap_or("strassen");
            let nccl_version = if active_comm_key != 0 {
                self.worker_state.nccl_version_for(active_comm_key)
            } else {
                None
            };
            attach_invoke_telemetry(
                frame,
                &request_id,
                family_label,
                &entrypoint,
                &requested_pin,
                primary_gpu,
                &active_devices,
                nccl_version,
                self.config.target_arch,
                &dispatch_delta,
                &varena_before,
                &varena_after,
                t_obs.elapsed().as_secs_f64() * 1000.0,
            );
        }
        res
    }

    fn on_invoke_inner<W: Write + Send>(
        &mut self,
        invoke: executor_api::Invoke,
        writer: &mut W,
    ) -> io::Result<Frame> {
        if self.is_cuda_poisoned() {
            let devs = self.session_devices();
            let reason = self
                .worker_state
                .cuda_poisoned_reason_for(&devs)
                .unwrap_or_else(|| {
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
            || self
                .prepared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .quantize
                .contains_key(&invoke.request_id);
        let target_family: Option<&str> = if self.wasm_plugin.is_some() || is_quantize {
            None
        } else {
            self.constructions
                .get(&invoke.construction)
                .map(|c| c.family())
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
                self.prepared
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove_request(&invoke.request_id);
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
        let invoke_project_scope = invoke
            .project_scope
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                self.prepared
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .project_scopes
                    .remove(&invoke.request_id)
            });
        if let Some(ref scope) = invoke_project_scope {
            self.worker_state.record_project_scope(scope);
        }
        if !target_devs.is_empty() && self.worker_state.any_device_cuda_poisoned(&target_devs) {
            self.prepared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove_request(&invoke.request_id);
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            let reason = self
                .worker_state
                .cuda_poisoned_reason_for(&target_devs)
                .unwrap_or_else(|| {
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
        self.apply_invoke_display_limit(&invoke.display_limit, &target_devs);
        if let Some(plugin) = self.wasm_plugin.clone() {
            return self.on_invoke_wasm(plugin, invoke, writer);
        }
        let was_cancelled = is_cancelled(&self.cancelled_ids, &invoke.request_id);
        let (prepared_app, prepared_quantize) = {
            let mut prepared = self.prepared.lock().unwrap_or_else(|e| e.into_inner());
            let app = prepared.apps.remove(&invoke.request_id);
            let quantize = prepared.quantize.remove(&invoke.request_id);
            prepared.project_scopes.remove(&invoke.request_id);
            (app, quantize)
        };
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

        // RT-6 (`cr-378`): every `ModelPlugin` `Invoke` must match a prior `PrepareRequest` for
        // the same `request_id` and `construction`; never synthesize an empty `{}` request.
        let mut prepared_app = match prepared_app {
            Some(p) if p.construction == invoke.construction => p,
            Some(p) => {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return Ok(refusal(
                    "invoke",
                    "invalid_request",
                    &format!(
                        "invoke construction {:?} does not match prepare_request construction {:?}",
                        invoke.construction, p.construction
                    ),
                ));
            }
            None => {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return Ok(refusal(
                    "invoke",
                    "invalid_request",
                    "invoke without prepare_request",
                ));
            }
        };

        let cancel_flag = Arc::clone(&prepared_app.cancelled);

        // RAII guard removing `invoke.request_id` from the cancel registry on drop (including
        // early returns or panics, `cl-1385`) and wiring the cancel flag into on-demand
        // `model_need` fetches (`cr-358`).
        let _cancel_flag_guard = CancelFlagGuard::new(
            Arc::clone(&self.cancelled_ids),
            invoke.request_id.clone(),
        );
        let _model_need_cancel_guard = self.active_fetcher.scoped_cancel(Arc::clone(&cancel_flag));

        // Resolve staged inputs BEFORE VRAM pressure planning so family-specific geometry
        // estimators (e.g. Ideogram 4.6's snapped 32px-per-token reference geometry) can probe
        // actual reference dimensions instead of falling back to output-dimension upper bounds.
        if self.constructions.contains_key(&invoke.construction) {
            let plugin_id = prepared_app.call.plugin_id;
            if let Err(err) = self.plugin_host.resolve_prepared_inputs(
                plugin_id,
                &mut prepared_app.call,
                &invoke.inputs,
            ) {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return match err {
                    ResolvePreparedError::NotStaged(staged_err) => {
                        Ok(input_not_staged_invoke_frame(invoke.request_id, &staged_err, t0))
                    }
                    ResolvePreparedError::TypeMismatch(detail) => {
                        Ok(refusal("invoke", "invalid_request", &detail))
                    }
                };
            }
            if let Some(geom) = prepared_app.call.geometry {
                prepared_app.geometry = Some(geom);
            }
        }

        // Option B per-GPU pure-executor fencing & host-RAM credit application (`cl-1443`, D2):
        if invoke.worker_incarnation > 0 {
            let current_inc = self.worker_state.worker_incarnation();
            if current_inc > 1 && invoke.worker_incarnation < current_inc {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return Ok(refusal(
                    "invoke",
                    "stale_worker_incarnation",
                    &format!(
                        "stale worker_incarnation {} (worker is at incarnation {current_inc})",
                        invoke.worker_incarnation
                    ),
                ));
            }
            self.worker_state
                .set_worker_incarnation(invoke.worker_incarnation);
        }
        if let Some(credit_bytes) = invoke.host_ram_credit_bytes {
            self.worker_state.set_host_ram_credit_bytes(credit_bytes);
            self.vram_authority
                .set_host_ram_budget_bytes(self.effective_host_ram_budget_bytes());
            // Explicit zero credit trims ALL retained host-RAM runners (including incoming)
            // so a warm worker cannot keep a prior non-zero host ceiling under zero grant (`S2`).
            let exclude = (credit_bytes > 0).then_some(invoke.construction.as_str());
            self.enforce_host_ram_budget_excluding(exclude);
        }
        if let Some(ref boot) = invoke.nccl_bootstrap {
            let comm_id = boot.effective_comm_id();
            if !self.worker_state.has_nccl_comm(comm_id) {
                if let Err(err) = self.worker_state.init_nccl_comm_with_ranks(
                    comm_id,
                    boot.comm_generation,
                    boot.gang_gpus.clone(),
                    boot.rank as usize,
                    boot.world_size as usize,
                    boot.ordered_physical_ranks.clone(),
                    &boot.unique_id_b64,
                ) {
                    let fail_evt = self.nccl_init_failed_frame(
                        "init_nccl_comm",
                        "nccl_init_failed",
                        comm_id,
                        boot.comm_generation,
                        boot.gang_gpus.clone(),
                        err.clone(),
                    );
                    let _ = write_frame(writer, &fail_evt);
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    return Ok(refusal("invoke", "nccl_init_failed", &err));
                }
            }
        }
        let active_comm_key = resolve_invoke_comm_key(&invoke);
        let active_comm_gen = invoke
            .nccl_bootstrap
            .as_ref()
            .map_or(invoke.group_generation, |b| b.comm_generation);
        let active_pg: Option<Arc<strassen::engine::ProcessGroup>> = if active_comm_key != 0 {
            let Some(pg) = self.worker_state.process_group_for(active_comm_key) else {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return Ok(typed_invoke_refusal(
                    invoke.request_id,
                    "nccl_comm_missing",
                    format!(
                        "Option B multi-GPU invoke references missing or poisoned NCCL comm key {active_comm_key}"
                    ),
                    t0,
                ));
            };
            if pg.world_size() > 1 {
                let fam = self
                    .constructions
                    .get(&invoke.construction)
                    .map(|c| c.family())
                    .unwrap_or("");
                if !self.supports_multi_gpu_target(fam, &invoke.entrypoint, pg.world_size()) {
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    return Ok(typed_invoke_refusal(
                        invoke.request_id,
                        "unsupported_multi_gpu",
                        format!(
                            "multi-GPU Ulysses degree {} is unsupported for {fam}/{}",
                            pg.world_size(),
                            invoke.entrypoint
                        ),
                        t0,
                    ));
                }
            }
            Some(pg)
        } else if target_devs.len() > 1 {
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            return Ok(typed_invoke_refusal(
                invoke.request_id,
                "nccl_bootstrap_required",
                format!(
                    "multi-GPU invoke on devices {target_devs:?} requires Option B nccl_bootstrap or group_generation"
                ),
                t0,
            ));
        } else {
            None
        };

        // Preempt any speculative `PreEncodeText` currently running on our target GPU(s) so an
        // arriving DiT or Ulysses gang executes immediately without waiting behind speculative TE.
        if !target_devs.is_empty() {
            let pre_encode_cache = self.worker_state.pre_encode_cache();
            for &d in &target_devs {
                pre_encode_cache.cancel_in_flight_on_gpu(d);
            }
        }

        // RAII guard cleaning up any unconsumed pre-encoded tensor or in-flight pre-encode owned
        // by `invoke.request_id` if this invoke exits early due to error, cancellation, or panic.
        let _pre_encode_req_guard = PreEncodeRequestGuard::new(
            self.worker_state.pre_encode_cache(),
            invoke.request_id.clone(),
        );

        // Ensure every participating GPU has its own immutable physical capacity, hardware UUID,
        // and software cap registered before Stage-2 admission and VRAM reservation (`cr-415`).
        self.ensure_external_vram_donor_registered();
        for &dev in &target_devs {
            let phys_vram = self.query_device_physical_total_mem(dev).unwrap_or(0);
            let ctx = self.vram_authority.get_or_create_device(dev, phys_vram);
            record_device_uuid_on_ctx(&ctx, dev, &self.worker_state, target_devs.len() == 1);
            ctx.set_software_vram_cap(self.vram_cap_bytes);
        }

        // Cancel and drain any in-flight background prewarm (including partial GPU H2D uploads)
        // before admission, live free VRAM queries, or filling `invoke.construction`, keeping
        // completed slabs live until this `on_invoke` exits (including on early admission refusal).
        self.prewarm.prepare_for_invoke(&invoke.construction);
        let _prewarm_release_guard = PrewarmInvokeReleaseGuard {
            prewarm: Arc::clone(&self.prewarm),
            construction: invoke.construction.clone(),
        };

        // Unified live Stage-2 admission (`DevicePrepPlan::prepare` -> `check_admission` ->
        // `varena::select_regime`) across BOTH single-GPU and multi-GPU invokes (`cr-415`,
        // `var-043`): refuses unknown/`0` capacity on any rank, refuses `0` usable capacity on
        // any rank (including followers), trims+retries once ONLY on `DeviceBusy`, and fails
        // immediately with zero retries on `ImpossibleRequest` or `UnresolvedUnknowns`.
        let (logical_world_size, logical_rank) = active_pg.as_ref().map_or((target_devs.len().max(1), 0), |pg| (pg.world_size().max(1), pg.rank()));
        let quant_policy = strassen::adapter::QuantPolicy::auto();
        let (effective_profile, effective_attention_backend) = (prepared_app.call.profile, prepared_app.call.attention_backend);
        let mut effective_vram_budget = target_devs.iter().filter_map(|&d| self.vram_authority.device(d))
            .map(|ctx| ctx.snapshot().effective_capacity_bytes).filter(|&b| b > 0).min().unwrap_or(self.vram_budget_bytes);
        let has_active_loras = self.invoke_has_active_loras(&invoke.construction, &prepared_app.call.invocation, &invoke.sources, &invoke.unbound);
        let dry_run_options = strassen_model::plugin::DryRunOptions::default()
            .with_vram_budget_bytes(effective_vram_budget).with_quant_policy(quant_policy.clone())
            .with_profile(effective_profile).with_attention_backend(effective_attention_backend).with_has_active_loras(has_active_loras);

        let construction_meta = |this: &Self| {
            this.constructions.get(&invoke.construction)
                .map(|c| (c.variant_name(), c.block_count(), c.default_peak_vram_bytes()))
                .unwrap_or_else(|| (invoke.construction.clone(), 0, 0))
        };
        let mut admitted_planned_sdpa: Option<Arc<strassen::plan::PlannedSdpaBindings>> = None;
        let admitted_plan_and_guard = if !target_devs.is_empty() {
            let (mut tape, mut profile) = match self.build_invoke_admission_tape(
                &invoke.construction, logical_world_size, logical_rank, prepared_app.geometry.as_ref(),
                Some(&prepared_app.call.invocation), &dry_run_options, &invoke.unbound,
            ) {
                Ok(pair) => pair,
                Err(detail) => {
                    tracing::error!(construction = %invoke.construction, request_id = %invoke.request_id, error = %detail, "Stage-1 dry-run tape construction failed");
                    let (variant_name, block_count, peak) = construction_meta(self);
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    return invoke_error_to_frame(InvokeError::ExecutionFailed(detail), invoke.request_id, &variant_name, block_count, peak, t0);
                }
            };
            let mut admit_res = self.prepare_and_admit_dry_run_tape_for_rank(&tape, profile, &target_devs, logical_world_size, logical_rank, &invoke.construction, &invoke.request_id);
            // Walk a bounded tighter-budget re-dry-run ladder on `ImpossibleRequest` so models
            // supporting lower-memory striped/chunked plans can fit before refusing OOM (N5).
            let initial_impossible_peak = match &admit_res {
                Err((err, _, local)) if matches!(err.kind, AdmissionError::ImpossibleRequest { .. }) => {
                    Some(local.max_rank_peak_bytes())
                }
                _ => None,
            };
            if let Some(mut prev_peak) = initial_impossible_peak {
                let usable_cap = target_devs.iter().filter_map(|&d| self.vram_authority.device(d))
                    .map(|ctx| ctx.snapshot().usable_capacity_bytes).filter(|&b| b > 0).min().unwrap_or(0);
                let mut prev_budget = effective_vram_budget;
                for cand in [usable_cap, usable_cap.min(DEFAULT_VRAM_BUDGET_BYTES), usable_cap / 2] {
                    if cand == 0 || cand >= prev_budget { continue; }
                    prev_budget = cand;
                    let step_opts = dry_run_options.clone().with_vram_budget_bytes(cand);
                    let Ok((step_tape, step_profile)) = self.build_invoke_admission_tape(
                        &invoke.construction, logical_world_size, logical_rank, prepared_app.geometry.as_ref(),
                        Some(&prepared_app.call.invocation), &step_opts, &invoke.unbound,
                    ) else { continue; };
                    match self.prepare_and_admit_dry_run_tape_for_rank(&step_tape, step_profile, &target_devs, logical_world_size, logical_rank, &invoke.construction, &invoke.request_id) {
                        Ok(ok) => {
                            effective_vram_budget = cand;
                            tape = step_tape;
                            profile = step_profile;
                            admit_res = Ok(ok);
                            break;
                        }
                        Err((step_err, step_full, step_local)) => {
                            let step_peak = step_local.max_rank_peak_bytes();
                            if step_peak < prev_peak {
                                prev_peak = step_peak;
                                tape = step_tape;
                                profile = step_profile;
                                admit_res = Err((step_err, step_full, step_local));
                            } else if !matches!(step_err.kind, AdmissionError::ImpossibleRequest { .. }) {
                                admit_res = Err((step_err, step_full, step_local));
                                break;
                            }
                        }
                    }
                }
            }
            let _ = profile;
            match admit_res {
                Ok((plan, reservation, guard, regimes, full_plan)) => {
                    strassen::telemetry::record_planned_kernel_counts(&plan.planned_kernel_counts);
                    let bindings = plan.sdpa_bindings();
                    if !bindings.is_empty() { admitted_planned_sdpa = Some(Arc::new(bindings)); }
                    #[cfg(test)]
                    {
                        self.test_hooks.last_invoke_admission = Some(tests::InvokeAdmissionSnapshot {
                            request_id: invoke.request_id.clone(), local_devices: target_devs.clone(),
                            logical_world_size, logical_rank, vram_budget_bytes: effective_vram_budget, has_active_loras,
                            tape, full_plan, local_plan: plan.clone(), reservation: Some(reservation), regimes: regimes.clone(),
                        });
                    }
                    #[cfg(not(test))]
                    let _ = (reservation, full_plan);
                    let primary_regime = regimes.first().map_or(varena::ExecutionRegime::SingleBlock, |r| r.regime);
                    tracing::debug!(construction = %invoke.construction, request_id = %invoke.request_id, logical_world_size, logical_rank, regimes = ?regimes.iter().map(|r| execution_regime_name(r.regime)).collect::<Vec<_>>(), "Stage-2 DevicePrepPlan admission granted");
                    Some((plan, primary_regime, guard))
                }
                Err((err, full_plan, local_plan)) => {
                    let unresolved_summary = match &err.kind {
                        AdmissionError::UnresolvedUnknowns { unknowns } => {
                            Some(summarize_plan_unknowns(unknowns, Some(&tape)))
                        }
                        _ => None,
                    };
                    #[cfg(test)]
                    {
                        self.test_hooks.last_invoke_admission = Some(tests::InvokeAdmissionSnapshot {
                            request_id: invoke.request_id.clone(), local_devices: target_devs.clone(),
                            logical_world_size, logical_rank, vram_budget_bytes: effective_vram_budget, has_active_loras,
                            tape, full_plan, local_plan, reservation: None, regimes: Vec::new(),
                        });
                    }
                    #[cfg(not(test))]
                    let _ = (full_plan, local_plan);
                    let (variant_name, block_count, peak) = construction_meta(self);
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    let detail = format_admission_error_detail(&err, unresolved_summary.as_deref());
                    if let AdmissionError::UnresolvedUnknowns { unknowns } = &err.kind {
                        let summary = unresolved_summary.as_deref().unwrap_or_default();
                        tracing::error!(
                            construction = %invoke.construction,
                            request_id = %invoke.request_id,
                            code = err.error_code(),
                            unresolved_count = unknowns.len(),
                            unresolved_summary = %summary,
                            error = %detail,
                            "DevicePrepPlan admission refused invoke"
                        );
                        #[cfg(not(any(feature = "cuda", feature = "metal")))]
                        return invoke_error_to_frame(
                            InvokeError::CudaUnavailable(format!(
                                "cannot resolve vendor workspace plans without a compiled CUDA/Metal backend: {detail}"
                            )),
                            invoke.request_id,
                            &variant_name,
                            block_count,
                            peak,
                            t0,
                        );
                    } else {
                        tracing::error!(
                            construction = %invoke.construction,
                            request_id = %invoke.request_id,
                            code = err.error_code(),
                            error = %detail,
                            "DevicePrepPlan admission refused invoke"
                        );
                    }
                    return invoke_admission_error_to_frame_with_summary(
                        err,
                        unresolved_summary.as_deref(),
                        invoke.request_id,
                        &variant_name,
                        block_count,
                        peak,
                        t0,
                    );
                }
            }
        } else {
            None
        };
        #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
        let _gang_vram_guard = admitted_plan_and_guard;

        let invoke_llm_cache = if let Some(&primary_dev) = target_devs.first() {
            self.worker_state.llm_client_for_gpu(primary_dev)
        } else {
            self.llm_client_cache.clone()
        };
        let _stage_step_clock_guard = StageStepClockGuard(invoke.request_id.clone());
        // Uniformly relieve GPU VRAM pressure across ALL GPU sizes (24 GB, 32 GB, 80 GB, 141 GB,
        // 192 GB) using `GpuMemoryAuthority` and the Stage-2 `DevicePrepPlan` + selected
        // `varena::ExecutionRegime` vs. live `cuMemGetInfo_v2` free VRAM — zero magic thresholds.
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        struct PostTeHeadroomGuard {
            llm: SharedLlmClientCache,
            devices: Vec<i32>,
        }
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        impl Drop for PostTeHeadroomGuard {
            fn drop(&mut self) {
                self.llm.clear_post_te_headroom_context();
                for &d in &self.devices {
                    if let Some(mgr) = varena::GpuMemoryManager::get(d) {
                        mgr.clear_upcoming_region_order();
                    }
                }
            }
        }
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        let (_gang_vram_guard, _post_te_headroom_guard, _active_model_leases) =
            if let Some((admitted_plan, admitted_regime, gang_guard)) = admitted_plan_and_guard {
                let (required_headroom, effective_total_vram, incoming_engines) = match self
                    .relieve_vram_pressure_for_invoke(
                        &invoke.construction,
                        &target_devs,
                        &admitted_plan,
                        admitted_regime,
                    ) {
                    Ok(triple) => triple,
                    Err(err) => {
                        for &d in &target_devs {
                            if let Some(mgr) = varena::GpuMemoryManager::get(d) {
                                mgr.clear_upcoming_region_order();
                            }
                        }
                        tracing::error!(
                            construction = %invoke.construction,
                            request_id = %invoke.request_id,
                            devices = ?target_devs,
                            error = %err,
                            "pre-invoke varena ensure_free_vram failed"
                        );
                        let (variant_name, block_count) = self
                            .constructions
                            .get(&invoke.construction)
                            .map(|c| (c.variant_name(), c.block_count()))
                            .unwrap_or_else(|| (invoke.construction.clone(), 0));
                        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                        let mut frame = invoke_error_to_frame(
                            map_varena_reclaim_invoke_err(err),
                            invoke.request_id,
                            &variant_name,
                            block_count,
                            admitted_plan.max_rank_peak_bytes(),
                            t0,
                        )?;
                        if let Some(reason) = frame_cuda_poisoned_reason(&frame) {
                            frame.quiescent = false;
                            if frame.poisoned.is_empty() {
                                frame.poisoned = reason.clone();
                            }
                            if let Some(ref mut outcome) = frame.outcome {
                                outcome.code = CUDA_CONTEXT_POISONED_CODE.into();
                            }
                            self.poison_cuda_context_for(&target_devs, &reason);
                        }
                        return Ok(frame);
                    }
                };
                invoke_llm_cache.set_post_te_headroom_context(
                    required_headroom,
                    effective_total_vram,
                    incoming_engines,
                );
                let sibling_caches: Vec<(String, Arc<ConstructionWarmCache>)> = self
                    .constructions
                    .iter()
                    .filter(|(name, _)| name.as_str() != invoke.construction.as_str())
                    .map(|(name, loaded)| (name.clone(), Arc::clone(&loaded.warm_runner)))
                    .collect();
                invoke_llm_cache.set_pre_llm_vram_host(Some(Arc::new(ServerPreLlmVramHost {
                    siblings: sibling_caches,
                    vram_authority: Arc::clone(&self.vram_authority),
                    prewarm: Some(Arc::clone(&self.prewarm)),
                    shared_flux2_vae: self.shared_flux2_vae.clone(),
                })));
                let leases: Vec<_> = target_devs
                    .iter()
                    .map(|&d| {
                        let phys_vram = self.query_device_physical_total_mem(d).unwrap_or(0);
                        let ctx = self.vram_authority.get_or_create_device(d, phys_vram);
                        ctx.set_software_vram_cap(self.vram_cap_bytes);
                        ctx.acquire_model_lease(&invoke.construction)
                    })
                    .collect();
                (
                    Some(gang_guard),
                    Some(PostTeHeadroomGuard {
                        llm: invoke_llm_cache.clone(),
                        devices: target_devs.clone(),
                    }),
                    leases,
                )
            } else {
                (None, None, Vec::new())
            };
        let output_schema = {
            let loaded_ref = self
                .constructions
                .get(&invoke.construction)
                .expect("construction presence checked above");
            Self::resolve_output_schema_for(
                loaded_ref
                    .package_interface
                    .as_ref()
                    .or(self.package_interface.as_ref()),
                &invoke.entrypoint,
            )
        };
        let vram_cap_bytes = self.vram_cap_bytes;
        let sidecar_override = self.config.sidecar_path.clone();
        let target_arch = self.config.target_arch;
        let target_arch_explicit = self.config.target_arch_explicit;
        let llm_client_cfg = self.effective_llm_client_config();
        let step_verification_mode = if self.config.verify_plan || invoke.verify_plan {
            strassen::plan::StepVerificationMode::Strict
        } else {
            strassen::plan::StepVerificationMode::ObserveOnly
        };
        let step_verification_scope = strassen::plan::enter_step_verification_scope();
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
        if llm_client_cfg.model_name.is_none()
            && llm_client_cfg.model_snapshot.as_ref()
                == loaded.text_encoder_binding.as_ref().map(|(s, _, _)| s)
        {
            llm_client_cfg.model_name = loaded.text_encoder_model_name.clone();
        }
        llm_client_cfg.cancel_flag = CancelFlag(Some(Arc::clone(&cancel_flag)));
        llm_client_cfg.project_scope = invoke_project_scope.clone();
        let stage_memo_numerics = crate::stage_memo::llm_numerics_tag(
            &llm_client_cfg.devices,
            &format!("{:?}", self.config.target_arch),
        );
        llm_client_cfg.stage_memo = crate::stage_memo::StageMemoHandle(Some(Arc::new(
            crate::stage_memo::StageMemoClient::for_invoke(
                self.worker_state.stage_memo_cache(),
                self.stage_memo_ipc.clone(),
                Some(invoke.spool.clone()),
                self.stage_memo_settings,
                stage_memo_numerics,
                Some(Arc::clone(&cancel_flag)),
            )
            .with_project_scope(invoke_project_scope.clone()),
        )));

        // Unified Strassen v1 `PluginHost` invoke dispatch (`cr-406`, `cr-410` Wave 5):
        // shares one host-owned lease, cancel/error policy, and spool custody path.
        let (plugin_call, mut adjustments, active_variant_override) = (
            prepared_app.call,
            prepared_app.adjustments,
            prepared_app.variant_name,
        );
        let effective_variant_name =
            active_variant_override.unwrap_or_else(|| variant_name.clone());
        let (device_ordinal, sidecar_path) = match probe_plugin_device(
            loaded,
            &devices,
            target_arch,
            target_arch_explicit,
            sidecar_override.as_deref(),
        ) {
            Ok(pair) => pair,
            Err(err) => {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return invoke_error_to_frame(
                    err,
                    invoke.request_id,
                    &effective_variant_name,
                    block_count,
                    verified_peak_vram,
                    t0,
                );
            }
        };
        let unbound_slots: BTreeSet<String> = invoke.unbound.keys().cloned().collect();
        let slots_view: Vec<(&str, Arc<Checkpoint>)> = loaded
            .slots
            .iter()
            .map(|(k, s)| (k.as_str(), Arc::clone(&s.checkpoint)))
            .collect();
        let slot_store_paths: BTreeMap<&str, Option<&Path>> = loaded
            .slots
            .iter()
            .map(|(k, s)| (k.as_str(), s.store_path.as_deref()))
            .collect();
        let binding = AppBinding {
            family,
            variant_name: &variant_name,
            primary_checkpoint: Arc::clone(&loaded.primary_checkpoint),
            vae_checkpoint: loaded.vae_checkpoint.clone(),
            vae_explicit: loaded.vae_explicit,
            audio_vae_checkpoint: loaded.audio_vae_checkpoint.clone(),
            vocoder_checkpoint: loaded.vocoder_checkpoint.clone(),
            connectors_checkpoint: loaded.connectors_checkpoint.clone(),
            latent_upsampler_checkpoint: loaded.latent_upsampler_checkpoint.clone(),
            pdd8_checkpoint: loaded.pdd8_checkpoint.clone(),
            regenerate_lora_checkpoint: loaded.regenerate_lora_checkpoint.clone(),
            flash_vsr_checkpoint: loaded.flash_vsr_checkpoint.clone(),
            text_connector_checkpoint: loaded.text_connector_checkpoint.clone(),
            slots: slots_view,
            slot_store_paths,
            unbound_slots,
            invoke_unbound: &invoke.unbound,
            tokenizer: loaded.tokenizer.clone(),
            tokenizer_2: loaded.tokenizer_2.clone(),
            store_root: loaded.store_root.as_deref(),
            invoke_sources: &invoke.sources,
            invoke_store: invoke.store.as_deref(),
            object_fetcher: Some(Arc::clone(&self.active_fetcher) as Arc<dyn ObjectFetcher>),
        };
        let load_ctx = LoadCtx {
            device: device_ordinal,
            vram_budget_bytes: effective_vram_budget,
            vram_cap_bytes,
            sidecar_path: &sidecar_path,
            quant_policy: quant_policy.clone(),
        };
        let policies = RunPolicies {
            device: device_ordinal,
            vram_budget_bytes: effective_vram_budget,
            vram_cap_bytes,
            sidecar_path: sidecar_path.clone(),
            profile: effective_profile,
            attention_backend: effective_attention_backend,
            quant_policy,
            step_verification_mode,
            planned_sdpa: admitted_planned_sdpa,
        };
        let work_base = invoke.scratch.as_deref().unwrap_or(invoke.spool.as_path());
        struct NcclInvokeGuard {
            worker_state: Arc<WorkerState>,
            comm_key: u64,
            comm_generation: u64,
            pg: Arc<strassen::engine::ProcessGroup>,
            succeeded: bool,
        }
        impl Drop for NcclInvokeGuard {
            fn drop(&mut self) {
                if !self.succeeded {
                    let _ = self.worker_state.abort_nccl_comm_by_id(
                        self.comm_key,
                        self.comm_generation,
                        "invoke_error_or_cancel",
                    );
                }
                self.pg.clear_workspaces();
            }
        }
        let mut nccl_guard = active_pg.as_ref().map(|pg| NcclInvokeGuard {
            worker_state: Arc::clone(&self.worker_state),
            comm_key: active_comm_key,
            comm_generation: active_comm_gen,
            pg: Arc::clone(pg),
            succeeded: false,
        });
        let mut run_ctx = RunCtx::new(
            &invoke.request_id,
            Arc::clone(&cancel_flag),
            writer,
            policies,
        )
        .with_target_devices(&target_devs)
        .with_scratch_base(work_base)
        .with_llm(&llm_client_cfg, Some(llm_cache), None);
        if let Some(ref pg) = active_pg {
            run_ctx = run_ctx.with_process_group(Arc::clone(pg));
        }
        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            run_ctx = run_ctx.with_shared_flux2_vae(&self.shared_flux2_vae);
        }
        let plugin_id = plugin_call.plugin_id;
        let app_res = self
            .plugin_host
            .execute_prepared(
                plugin_id,
                &binding,
                &loaded.warm_runner,
                plugin_call,
                &load_ctx,
                &mut run_ctx,
            )
            .map_err(map_strassen_invoke_err);
        adjustments.extend(run_ctx.take_warnings());
        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
        let app_out = match app_res {
            Ok(out) => out,
            Err(err) => {
                drop(nccl_guard);
                return invoke_error_to_frame(
                    err,
                    invoke.request_id,
                    &effective_variant_name,
                    block_count,
                    verified_peak_vram,
                    t0,
                );
            }
        };
        if app_out.is_cancelled() {
            drop(nccl_guard);
            return Ok(cancelled_invoke_frame(&invoke.request_id, t0));
        }
        if let Some(ref mut g) = nccl_guard {
            g.succeeded = true;
        }
        drop(nccl_guard);
        if let AppOutputs::FollowerCompleted { peak_vram_bytes } = app_out {
            let peak_vram = peak_vram_bytes.max(verified_peak_vram);
            return Ok(attach_frame_adjustments(
                Frame {
                    reply: "invoke".into(),
                    ok: true,
                    request_id: invoke.request_id,
                    quiescent: true,
                    outcome: Some(Outcome {
                        terminal: "succeeded".into(),
                        origin: String::new(),
                        code: String::new(),
                        message: String::new(),
                        traceback: String::new(),
                    }),
                    metrics: Some(Metrics {
                        handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                        peak_vram_bytes: Some(peak_vram as i64),
                        gpu_count: Some(u32::from(!devices.is_empty())),
                        ..Default::default()
                    }),
                    ..Frame::default()
                },
                &adjustments,
            ));
        }
        let peak_vram = app_out.peak_vram_bytes().max(verified_peak_vram);
        Ok(attach_frame_adjustments(
            finalize_spool_result(
                write_plugin_spool_outputs(
                    &invoke,
                    &output_schema,
                    &effective_variant_name,
                    &app_out,
                ),
                &invoke,
                peak_vram,
                !devices.is_empty(),
                t0,
            ),
            &adjustments,
        ))
        })();
        let plan_verification_counts = step_verification_scope.snapshot();
        drop(step_verification_scope);
        if let Ok(ref mut frame) = result {
            let metrics = frame.metrics.get_or_insert_with(Metrics::default);
            metrics.plan_verification_mismatches = Some(plan_verification_counts.mismatches);
            metrics.plan_verification_checked_steps = Some(plan_verification_counts.checked_steps);
            metrics.plan_verification_mode = Some(step_verification_mode.as_str().to_owned());
        }
        if let Ok(ref mut frame) = result
            && let Some(reason) = frame_cuda_poisoned_reason(frame).or_else(|| {
                (!frame.ok || !frame.quiescent || frame.outcome.as_ref().is_none_or(|o| o.terminal != "succeeded"))
                    .then(|| self.check_cuda_context_health(&target_devs, false))
                    .flatten()
            })
        {
            frame.quiescent = false;
            if frame.poisoned.is_empty() {
                frame.poisoned = reason.clone();
            }
            if let Some(ref mut outcome) = frame.outcome {
                outcome.code = CUDA_CONTEXT_POISONED_CODE.into();
            }
            self.poison_cuda_context_for(&target_devs, &reason);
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
        let Some(entry) = api::interface::entrypoint(doc, entrypoint) else {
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
        if !self.config.target_arch_explicit && !self.devices.trim().is_empty() {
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

    /// Recompute `(self.vram_cap_bytes, self.vram_budget_bytes)` from explicit CLI/Start caps,
    /// `display_limit`, and (when live CUDA is active) the physical GPU's total memory
    /// (`cuDeviceTotalMem_v2`).
    fn refresh_live_vram_policy_with_display_limit(&mut self, display_limit: &[u64]) {
        let live_total = self.query_live_device_total_mem();
        let (cap, budget) = resolve_vram_policy(
            self.config.explicit_vram_cap_bytes,
            self.start_gpu_memory_limit,
            display_limit,
            live_total,
            self.config.default_vram_bytes,
        );
        self.vram_cap_bytes = cap;
        self.vram_budget_bytes = budget;
    }

    fn refresh_live_vram_policy(&mut self) {
        let start_limit = self.start_display_limit.clone();
        self.refresh_live_vram_policy_with_display_limit(&start_limit);
    }

    /// Apply `Invoke.display_limit` on every `Invoke` (`cr-378` RT-3): recomputes VRAM policy
    /// and pushes updated limits into `GpuMemoryAuthority` and `varena` without including
    /// `vram_budget_bytes` in `WarmRunnerKey`.
    fn apply_invoke_display_limit(&mut self, invoke_display_limit: &[u64], target_devs: &[i32]) {
        let prev_cap = self.vram_cap_bytes;
        let prev_budget = self.vram_budget_bytes;
        if invoke_display_limit.is_empty() {
            self.refresh_live_vram_policy();
        } else {
            self.refresh_live_vram_policy_with_display_limit(invoke_display_limit);
        }
        let changed = self.vram_cap_bytes != prev_cap || self.vram_budget_bytes != prev_budget;
        if !changed && invoke_display_limit.is_empty() {
            return;
        }
        let effective_devs: Vec<i32> = if target_devs.is_empty() {
            parse_all_cuda_devices(&self.devices)
        } else {
            target_devs.to_vec()
        };
        let single_dev = effective_devs.len() == 1;
        for &dev in &effective_devs {
            // Preserve each GPU's immutable physical capacity; push only the software cap (`Codex §1`).
            let phys_vram = self.query_device_physical_total_mem(dev).unwrap_or(0);
            let ctx = self.vram_authority.get_or_create_device(dev, phys_vram);
            record_device_uuid_on_ctx(&ctx, dev, &self.worker_state, single_dev);
            ctx.set_software_vram_cap(self.vram_cap_bytes);
            #[cfg(feature = "cuda")]
            if changed
                && let Some(mgr) = varena::GpuMemoryManager::get(dev)
            {
                mgr.set_vram_cap(self.vram_cap_bytes.map(|b| b as usize));
            }
        }
        if changed {
            self.sync_prewarm_context();
        }
    }

    #[cfg(test)]
    fn with_simulated_device_total_mem(mut self, total_bytes: Option<u64>) -> Self {
        self.test_hooks.device_total_mem = Some(total_bytes);
        self
    }

    fn supports_multi_gpu_target(&self, family: &str, entrypoint: &str, degree: usize) -> bool {
        if degree <= 1 {
            return true;
        }
        #[cfg(test)]
        if let Some(ref caps) = self.test_hooks.parallel_capabilities {
            return u32::try_from(degree).ok().is_some_and(|deg| {
                crate::ulysses_runtime::lookup_parallel_capability_in(caps, family, entrypoint)
                    .is_some_and(|cap| cap.supported_degrees.contains(&deg))
            });
        }
        crate::ulysses_runtime::supports_multi_gpu_target(family, entrypoint, degree)
    }

    #[cfg(test)]
    fn with_test_parallel_capabilities(
        mut self,
        caps: Vec<executor_api::ParallelCapability>,
    ) -> Self {
        self.test_hooks.parallel_capabilities = Some(caps);
        self
    }

    #[cfg(test)]
    fn with_test_workspace_resolver(
        mut self,
        resolver: Arc<dyn WorkspaceResolver + Send + Sync>,
    ) -> Self {
        self.test_hooks.workspace_resolver = Some(resolver);
        self
    }

    #[cfg(test)]
    fn last_invoke_admission(&self) -> Option<&tests::InvokeAdmissionSnapshot> {
        self.test_hooks.last_invoke_admission.as_ref()
    }

    fn query_device_physical_total_mem(&self, device_ordinal: i32) -> Option<u64> {
        #[cfg(test)]
        if let Some(override_mem) = self.test_hooks.device_total_mem {
            let _ = device_ordinal;
            return override_mem;
        }
        #[cfg(feature = "cuda")]
        {
            if let Ok(total) =
                strassen::internal::cuda_ffi::CudaBlockGraphRuntime::query_device_total_mem(device_ordinal)
                && total > 0
            {
                return Some(total);
            }
        }
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        {
            let _ = device_ordinal;
            if let Ok(pool) = varena::metal::MetalBufferPool::system_default(None) {
                let total = pool.recommended_max_working_set_bytes() as u64;
                if total > 0 {
                    return Some(total);
                }
            }
        }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            let _ = device_ordinal;
        }
        None
    }

    fn query_live_device_total_mem(&self) -> Option<u64> {
        #[cfg(test)]
        if let Some(override_mem) = self.test_hooks.device_total_mem {
            return override_mem;
        }
        #[cfg(feature = "cuda")]
        if !self.devices.trim().is_empty() {
            let device_ordinal = parse_first_cuda_device(&self.devices);
            return self.query_device_physical_total_mem(device_ordinal);
        }
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        return self.query_device_physical_total_mem(0);
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn build_dry_run_tape_for_slots(
        &self, family: &str, geom: &DenoiseGeometry, weights: &strassen_model::WeightSlots,
        world_size: usize, rank: usize, prepared: Option<&strassen_model::PreparedInvocation>,
        options: &strassen_model::plugin::DryRunOptions,
    ) -> std::result::Result<DryRunTape, String> {
        let plugin = self.plugin_host.registry().resolve(family)
            .ok_or_else(|| format!("no built-in ModelPlugin registered for family `{family}`"))?;
        plugin.build_dry_run_tape_with_options(self.config.target_arch, world_size.max(1), rank, geom, weights, prepared, options)
            .map_err(|e| format!("dry-run tape failed for `{family}`: {e}"))
    }

    fn invoke_has_active_loras(
        &self, construction: &str, invocation: &strassen_model::PreparedInvocation,
        invoke_sources: &BTreeMap<String, String>, invoke_unbound: &BTreeMap<String, (String, String)>,
    ) -> bool {
        if invocation.lora_activations.values().any(|&s| s.abs() > 1e-6) { return true; }
        let is_unbound = |n: &str| invoke_unbound.keys().any(|u| u == n || slot_leaf_name(u) == slot_leaf_name(n));
        if invoke_sources.keys().any(|k| !is_unbound(k) && !matches!(slot_leaf_name(k), "primary" | "model" | "transformer" | "unet" | "vae" | "audio_vae" | "text_encoder" | "source")) {
            return true;
        }
        let Some(loaded) = self.constructions.get(construction) else { return false };
        let owns = self.plugin_host.registry().resolve(loaded.family()).is_some_and(|p| p.manages_own_adapters());
        loaded.slots.iter().any(|(k, s)| {
            !is_unbound(k) && crate::lora_slots::checkpoint_is_lora_only(&s.checkpoint)
                && (!owns || !matches!(slot_leaf_name(k), "pdd8" | "turbo_lora" | "regenerate_lora" | "orb360"))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_invoke_admission_tape(
        &self, construction: &str, logical_world_size: usize, logical_rank: usize,
        geom: Option<&DenoiseGeometry>, prepared: Option<&strassen_model::PreparedInvocation>,
        options: &strassen_model::plugin::DryRunOptions, unbound: &BTreeMap<String, (String, String)>,
    ) -> std::result::Result<(DryRunTape, RegimeWeightProfile), String> {
        let loaded = self.constructions.get(construction).ok_or_else(|| format!("unknown construction `{construction}`"))?;
        let eff_geom = geom.copied().unwrap_or_else(|| default_denoise_geometry_for_family(loaded.family()));
        let weights = loaded.dry_run_weight_slots_excluding(unbound);
        let mut tape = self.build_dry_run_tape_for_slots(loaded.family(), &eff_geom, &weights, logical_world_size.max(1), logical_rank, prepared, options)?;
        let profile = loaded.regime_weight_profile();
        // Deduplicate pinned-module transfers already recorded onto `tape.transfers` by
        // `PinnedModule::with_pinned` so pinned weights are budgeted ONCE in `tape.persistent_bytes`
        // and post-denoise companions (`vae`, `audio_vae`, `vocoder`, `latent_upsampler`) are NOT
        // counted as simultaneously resident during DiT denoising (`d1-tape-verifier.md` N5).
        let mut stripped_pinned_by_label: BTreeMap<String, u64> = BTreeMap::new();
        if let Some(ref dit_plan) = loaded.dit_plan {
            let block_names: BTreeSet<&str> = dit_plan.weights.blocks.iter().map(|b| b.name.as_str()).collect();
            let is_block_transfer = |lbl: &str| {
                lbl.starts_with("vmm.")
                    || block_names.contains(lbl)
                    || block_names.iter().any(|b| lbl.starts_with(b) && lbl.as_bytes().get(b.len()) == Some(&b'.'))
            };
            tape.transfers.retain(|tr| {
                if is_block_transfer(&tr.label) {
                    true
                } else {
                    stripped_pinned_by_label
                        .entry(tr.label.clone())
                        .and_modify(|e| *e = (*e).max(tr.bytes))
                        .or_insert(tr.bytes);
                    false
                }
            });
        } else if !tape.transfers.is_empty() && profile.max_block_bytes == 0 {
            for tr in tape.transfers.drain(..) {
                stripped_pinned_by_label
                    .entry(tr.label)
                    .and_modify(|e| *e = (*e).max(tr.bytes))
                    .or_insert(tr.bytes);
            }
        }
        let stripped_pinned_sum: u64 = stripped_pinned_by_label.values().copied().fold(0u64, u64::saturating_add);
        let base_non_streamed = if loaded.dit_plan.is_some() {
            profile.pinned_weight_bytes.saturating_add(loaded.denoise_companion_gpu_weight_bytes())
        } else {
            profile.pinned_weight_bytes
        };
        let non_streamed = base_non_streamed.max(stripped_pinned_sum);
        tape.persistent_bytes = tape.persistent_bytes.saturating_add(non_streamed);
        if tape.transfers.is_empty() && profile.max_block_bytes > 0 {
            tape.record_transfer("vmm.active_block_window", profile.max_block_bytes, 0, tape.ops.len().saturating_sub(1));
        }
        Ok((tape, profile))
    }

    #[cfg(feature = "cuda")]
    fn pin_loaded_sidecar_from_engine(&self, eng: &strassen::engine::Engine) {
        if let Some(b) = eng.sidecar_bundle() { let mut s = self.loaded_sidecar.lock().unwrap_or_else(|e| e.into_inner()); if s.is_none() { *s = Some(b); } }
    }

    /// Stage-2 load-time [`WorkspaceResolver`] pre-warming catalog default cuDNN plans (`P1.6`).
    fn resolve_load_workspace_resolver(&self, primary_dev: i32, tape: &DryRunTape, engine_cell: &LoadPrewarmEngineCell) -> Box<dyn WorkspaceResolver> {
        #[cfg(test)]
        if let Some(r) = self.test_hooks.boxed_workspace_resolver() { return r; }
        #[cfg(feature = "cuda")]
        {
            if CudaFallbackWorkspaceResolver::covers_tape_without_cudnn(tape) { return Box::new(CudaFallbackWorkspaceResolver); }
            if tape.ops.iter().any(|op| op.vendor_plan_tag.is_some())
                && let Some(eng) = engine_cell.0.get_or_init(|| {
                    if let Some(e) = self.constructions.values().find_map(|c| c.warm_runner.with_runner(WarmRunner::engines).into_iter().flatten().find(|e| e.is_cuda() && e.device_ordinal() == primary_dev)) { return Some(e); }
                    if self.devices.trim().is_empty() { return None; }
                    let sm = strassen::internal::cuda_ffi::CudaBlockGraphRuntime::query_device_sm_code(primary_dev).ok()?;
                    let sidecar = discover_sidecar_path(self.config.sidecar_path.as_deref(), resolve_live_sm_arch(sm, self.config.target_arch, self.config.target_arch_explicit).ok()?)?;
                    let eng = strassen::engine::Engine::cuda(strassen::engine::EngineConfig::new().with_device(primary_dev).with_sidecar_path(&sidecar).with_optional_vram_budget_bytes(self.vram_cap_bytes)).ok()?;
                    self.pin_loaded_sidecar_from_engine(&eng);
                    Some(eng)
                })
            { return Box::new(CudaWorkspaceResolver::new(eng)); }
        }
        #[cfg(not(feature = "cuda"))] let _ = (primary_dev, tape, engine_cell);
        #[cfg(all(feature = "metal", not(feature = "cuda")))] { Box::new(MetalWorkspaceResolver) }
        #[cfg(not(all(feature = "metal", not(feature = "cuda"))))] { Box::new(OfflineUnknownResolver) }
    }

    fn resolve_workspace_resolver_for_tape(
        &self, construction: &str, primary_dev: i32, tape: &DryRunTape,
    ) -> std::result::Result<Box<dyn WorkspaceResolver>, CudaWorkspaceResolverError> {
        #[cfg(test)]
        if let Some(r) = self.test_hooks.boxed_workspace_resolver() { return Ok(r); }
        #[cfg(feature = "cuda")]
        {
            let find_eng = |c: &LoadedConstruction| c.warm_runner.with_runner(WarmRunner::engines).into_iter().flatten().find(|e| e.is_cuda() && e.device_ordinal() == primary_dev);
            let warm = self.constructions.get(construction).and_then(find_eng).or_else(|| self.constructions.values().find_map(find_eng))
                .map(|eng| Box::new(CudaWorkspaceResolver::new(&eng)) as Box<dyn WorkspaceResolver>);
            let loaded = self.constructions.get(construction);
            return resolve_cuda_workspace_resolver_with(
                construction, primary_dev, tape, warm, loaded.is_some(),
                || probe_plugin_device(loaded.expect("checked"), &format!("cuda:{primary_dev}"), self.config.target_arch, self.config.target_arch_explicit, self.config.sidecar_path.as_deref()).map_err(|e| e.to_string()),
                |dev, sc| strassen::engine::Engine::cuda(strassen::engine::EngineConfig::new().with_device(dev).with_sidecar_path(sc).with_optional_vram_budget_bytes(self.vram_cap_bytes))
                    .map(|eng| { self.pin_loaded_sidecar_from_engine(&eng); Box::new(CudaWorkspaceResolver::new(&eng)) as Box<dyn WorkspaceResolver> }).map_err(|e| e.to_string()),
            );
        }
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        { let _ = (construction, primary_dev, tape); Ok(Box::new(MetalWorkspaceResolver)) }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        { let _ = (construction, primary_dev, tape); Ok(Box::new(OfflineUnknownResolver)) }
    }

    fn admit_plan_with_busy_retry(
        &mut self,
        plan: &DevicePrepPlan,
        target_devs: &[i32],
        construction: &str,
        request_id: &str,
        protected: &BTreeSet<String>,
    ) -> std::result::Result<(AdmissionReservation, GangVramReservation), DeviceAdmissionError> {
        match self.vram_authority.admit_and_reserve_plan(target_devs, plan, request_id, protected, &[]) {
            Ok(admitted) => Ok(admitted),
            Err(first_err) if first_err.is_retryable() => {
                tracing::warn!(construction = %construction, request_id = %request_id, error = %first_err, "DevicePrepPlan DeviceBusy; trimming idle pools and retrying once");
                let _ = self.prewarm.clear_retained_except(Some(construction));
                for &d in target_devs {
                    let _ = crate::gpu_residency::trim_gpu_fast(d);
                    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
                    let _ = crate::gpu_residency::try_reclaim_device_shortfall(d, first_err.shortfall_bytes());
                }
                self.vram_authority.admit_and_reserve_plan(target_devs, plan, request_id, protected, &[])
            }
            Err(non_retryable) => Err(non_retryable),
        }
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn prepare_and_admit_dry_run_tape_for_rank(
        &mut self, tape: &DryRunTape, profile: RegimeWeightProfile, target_devs: &[i32],
        logical_world_size: usize, logical_rank: usize, construction: &str, request_id: &str,
    ) -> std::result::Result<(DevicePrepPlan, AdmissionReservation, GangVramReservation, Vec<varena::RegimeDecision>, DevicePrepPlan), (DeviceAdmissionError, DevicePrepPlan, DevicePrepPlan)> {
        let eff_world = logical_world_size.max(target_devs.len()).max(1);
        let resolver = match self.resolve_workspace_resolver_for_tape(construction, target_devs.first().copied().unwrap_or(0), tape) {
            Ok(r) => r,
            Err(init_err) => {
                struct InitErrResolver(String);
                impl WorkspaceResolver for InitErrResolver {
                    fn resolve_workspace(&self, _: &strassen::plan::WorkspaceQuery) -> strassen::plan::WorkspaceResolution { strassen::plan::WorkspaceResolution::Unknown { reason: self.0.clone() } }
                }
                let mut full_plan = DevicePrepPlan::prepare(tape, &InitErrResolver(init_err.to_string()), eff_world);
                for u in &mut full_plan.unknowns { u.category = "cuda_resolver_init".to_owned(); }
                return Err((DeviceAdmissionError { kind: AdmissionError::UnresolvedUnknowns { unknowns: full_plan.unknowns.clone() }, gpu_id: target_devs.first().copied(), gpu_uuid: None }, full_plan.clone(), full_plan));
            }
        };
        let full_plan = DevicePrepPlan::prepare(tape, resolver.as_ref(), eff_world);
        if full_plan.is_quarantined() {
            tracing::warn!(
                construction = %construction,
                request_id = %request_id,
                plan_key = format_args!("{:#018x}", full_plan.op_sequence_fingerprint),
                "re-deriving Stage-2 DevicePrepPlan for previously quarantined plan key"
            );
        }
        let plan = if target_devs.len() == 1 && eff_world > 1 {
            let rank_total = full_plan.per_rank_total_bytes.get(logical_rank).copied().unwrap_or_else(|| full_plan.max_rank_peak_bytes());
            DevicePrepPlan { per_rank_total_bytes: vec![rank_total], ..full_plan.clone() }
        } else {
            full_plan.clone()
        };
        let protected = BTreeSet::from([construction.to_owned()]);
        match self.admit_plan_with_busy_retry(&plan, target_devs, construction, request_id, &protected) {
            Ok((reservation, gang_guard)) => {
                let regimes = target_devs.iter().enumerate().map(|(r, &dev)| {
                    self.vram_authority.get_or_create_device(dev, 0).select_regime(profile.to_regime_input(0, crate::gpu_residency::plan_rank_activation_bytes(&plan, profile, r)))
                }).collect();
                Ok((plan, reservation, gang_guard, regimes, full_plan))
            }
            // Never admit with an under-reserved `TiledFallback` guess (`GEMINI-NEXT-2.md` §3.2):
            // return `ImpossibleRequest` honestly so `on_invoke_inner`'s genuine tighter-budget
            // re-dry-run ladder can build and reserve a real lower-memory plan (or refuse OOM).
            Err(err) => Err((err, full_plan, plan)),
        }
    }

    #[cfg(test)]
    fn prepare_and_admit_dry_run_tape(
        &mut self, tape: &DryRunTape, profile: RegimeWeightProfile, target_devs: &[i32], construction: &str, request_id: &str,
    ) -> std::result::Result<(DevicePrepPlan, AdmissionReservation, GangVramReservation, Vec<varena::RegimeDecision>), DeviceAdmissionError> {
        self.prepare_and_admit_dry_run_tape_for_rank(tape, profile, target_devs, target_devs.len().max(1), 0, construction, request_id)
            .map(|(p, r, g, reg, _)| (p, r, g, reg)).map_err(|(e, _, _)| e)
    }
}

fn collect_construction_pinned_owners<'a>(name: &'a str, loaded: &'a LoadedConstruction, out: &mut Vec<&'a str>) {
    out.push(name);
    out.push(loaded.primary_checkpoint.id().sha256.as_str());
    for opt_ck in [
        &loaded.vae_checkpoint, &loaded.audio_vae_checkpoint, &loaded.pdd8_checkpoint,
        &loaded.regenerate_lora_checkpoint, &loaded.connectors_checkpoint, &loaded.text_connector_checkpoint,
        &loaded.flash_vsr_checkpoint, &loaded.latent_upsampler_checkpoint, &loaded.vocoder_checkpoint,
    ].into_iter().flatten() {
        out.push(opt_ck.id().sha256.as_str());
    }
    for slot in loaded.slots.values() {
        out.push(slot.checkpoint.id().sha256.as_str());
    }
}

/// Evict pinned host-RAM weight slabs owned by released constructions while sparing any remaining
/// occupied sibling construction (`cl-1443`). When zero occupied constructions remain (and the
/// CUDA context is not poisoned), also clears `GLOBAL_SHARED_PINNED_HOST_WEIGHT_CACHE` so no
/// `cuMemHostAlloc` mappings linger across `Command::Release` behind incoming standalone LLMs.
fn reclaim_pinned_host_slabs_for_release(
    removed_owners: &[String],
    sibling_owners: &[String],
    poisoned: bool,
) -> usize {
    if poisoned {
        return 0;
    }
    if sibling_owners.is_empty() {
        let freed =
            strassen::internal::weights::evict_pinned_host_slabs_to_fit_excluding_any(usize::MAX, &[]);
        #[cfg(feature = "cuda")]
        let freed = freed.saturating_add(
            strassen::internal::weights::varena_bind::clear_shared_pinned_host_weight_cache(),
        );
        freed
    } else if removed_owners.is_empty() {
        0
    } else {
        let target_refs: Vec<&str> = removed_owners.iter().map(String::as_str).collect();
        let sibling_refs: Vec<&str> = sibling_owners.iter().map(String::as_str).collect();
        strassen::internal::weights::evict_pinned_host_slabs_for_owners_excluding(
            &target_refs,
            &sibling_refs,
        )
    }
}

fn invoke_settled_failed_or_cancelled(frame: &Frame) -> bool {
    !frame.poisoned.is_empty()
        || frame.outcome.as_ref().is_some_and(|o| matches!(o.terminal.as_str(), "failed" | "canceled"))
}

#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
enum CudaWorkspaceResolverError {
    #[error("no CUDA engine: construction `{construction}` is not loaded to probe cuda:{device}")] MissingConstruction { construction: String, device: i32 },
    #[error("CUDA device probe failed for `{construction}` on cuda:{device}: {detail}")] ProbeFailed { construction: String, device: i32, detail: String },
    #[error("CUDA engine initialization failed for `{construction}` on cuda:{device}: {detail}")] EngineInitFailed { construction: String, device: i32, detail: String },
}
#[cfg(any(feature = "cuda", test))]
fn resolve_cuda_workspace_resolver_with(construction: &str, primary_dev: i32, tape: &DryRunTape, warm_resolver: Option<Box<dyn WorkspaceResolver>>, has_loaded: bool, probe_dev: impl FnOnce() -> std::result::Result<(i32, PathBuf), String>, init_engine: impl FnOnce(i32, &Path) -> std::result::Result<Box<dyn WorkspaceResolver>, String>) -> std::result::Result<Box<dyn WorkspaceResolver>, CudaWorkspaceResolverError> {
    if let Some(resolver) = warm_resolver { return Ok(resolver); }
    if !tape.ops.iter().any(|op| op.vendor_plan_tag.is_some()) || CudaFallbackWorkspaceResolver::covers_tape_without_cudnn(tape) { return Ok(Box::new(CudaFallbackWorkspaceResolver)); }
    if !has_loaded { return Err(CudaWorkspaceResolverError::MissingConstruction { construction: construction.to_owned(), device: primary_dev }); }
    let (dev, sidecar) = probe_dev().map_err(|detail| CudaWorkspaceResolverError::ProbeFailed { construction: construction.to_owned(), device: primary_dev, detail })?;
    init_engine(dev, &sidecar).map_err(|detail| CudaWorkspaceResolverError::EngineInitFailed { construction: construction.to_owned(), device: dev, detail })
}

fn execution_regime_name(regime: varena::ExecutionRegime) -> &'static str {
    match regime {
        varena::ExecutionRegime::FullResident => "full_resident",
        varena::ExecutionRegime::DoubleBuffered => "double_buffered",
        varena::ExecutionRegime::SingleBlock => "single_block",
        varena::ExecutionRegime::TiledFallback => "tiled_fallback",
    }
}

fn record_device_uuid_on_ctx(ctx: &GpuDeviceResidency, dev: i32, worker_state: &WorkerState, single_dev: bool) {
    if let Some(uuid) = query_physical_gpu_uuid(dev) {
        ctx.set_gpu_uuid(uuid);
    } else if single_dev {
        let u = worker_state.gpu_uuid().0;
        if u.starts_with("GPU-") || u.starts_with("MIG-") { ctx.set_gpu_uuid(u); }
    }
}

/// Maximum number of distinct unresolved `PlanUnknown` causes included in admission logs/frames.
const MAX_PLAN_UNKNOWN_SUMMARY_CAUSES: usize = 3;

/// Group distinct `(category, op_name, descriptor, kernel, workspace, reason)` entries from
/// [`AdmissionError::UnresolvedUnknowns`] with occurrence counts and earliest `op_index` (top 3
/// distinct causes; strictly plan metadata: op index, op name, descriptor tag, attempted kernel,
/// workspace or `unknown`, shapes/dtypes — zero user prompts or filesystem paths).
fn summarize_plan_unknowns(unknowns: &[PlanUnknown], tape: Option<&DryRunTape>) -> String {
    if unknowns.is_empty() {
        return String::new();
    }
    struct Group<'a> {
        category: &'a str,
        op_name: Option<&'a str>,
        descriptor: Option<&'a str>,
        kernel: Option<&'a str>,
        workspace_bytes: Option<u64>,
        reason: &'a str,
        count: usize,
        first_op_index: Option<usize>,
        first_seen: usize,
    }
    let mut index_by_key: HashMap<(&str, Option<&str>, Option<&str>, Option<&str>, Option<u64>, &str), usize> = HashMap::new();
    let mut groups: Vec<Group<'_>> = Vec::new();
    for (seen_idx, unk) in unknowns.iter().enumerate() {
        let tape_op = tape.and_then(|t| unk.op_index.and_then(|idx| t.ops.get(idx)));
        let op_name = unk
            .op_name
            .as_deref()
            .or_else(|| tape_op.map(|o| o.op_name.as_str()))
            .filter(|s| !s.is_empty());
        let descriptor = unk
            .descriptor
            .as_deref()
            .or_else(|| tape_op.and_then(|o| o.vendor_plan_tag.as_deref()))
            .filter(|s| !s.is_empty());
        let kernel = unk.kernel.as_deref().filter(|s| !s.is_empty());
        let workspace_bytes = unk.workspace_bytes;
        let key = (unk.category.as_str(), op_name, descriptor, kernel, workspace_bytes, unk.reason.as_str());
        if let Some(&gi) = index_by_key.get(&key) {
            let g = &mut groups[gi];
            g.count += 1;
            if g.first_op_index.is_none() {
                g.first_op_index = unk.op_index;
            }
        } else {
            let gi = groups.len();
            index_by_key.insert(key, gi);
            groups.push(Group {
                category: unk.category.as_str(),
                op_name,
                descriptor,
                kernel,
                workspace_bytes,
                reason: unk.reason.as_str(),
                count: 1,
                first_op_index: unk.op_index,
                first_seen: seen_idx,
            });
        }
    }
    groups.sort_by_key(|g| (std::cmp::Reverse(g.count), g.first_seen));
    let mut parts = Vec::with_capacity(groups.len().min(MAX_PLAN_UNKNOWN_SUMMARY_CAUSES));
    for g in groups.iter().take(MAX_PLAN_UNKNOWN_SUMMARY_CAUSES) {
        let mut meta = vec![g.category.to_owned()];
        if let Some(op_idx) = g.first_op_index {
            meta.push(format!("op_index={op_idx}"));
        }
        if let Some(op_name) = g.op_name {
            meta.push(format!("op={op_name}"));
        }
        if let Some(desc) = g.descriptor {
            meta.push(format!("descriptor={desc}"));
        }
        meta.push(format!("kernel={}", g.kernel.unwrap_or("none")));
        meta.push(match g.workspace_bytes {
            Some(ws) => format!("workspace={ws}B"),
            None => "workspace=unknown".to_owned(),
        });
        parts.push(format!("{}x [{}] {}", g.count, meta.join(" "), g.reason));
    }
    let remaining = groups.len().saturating_sub(MAX_PLAN_UNKNOWN_SUMMARY_CAUSES);
    let mut summary = parts.join("; ");
    if remaining > 0 {
        summary.push_str(&format!("; ... (+{remaining} more distinct cause(s))"));
    }
    summary
}

fn format_admission_error_detail(
    err: &DeviceAdmissionError,
    precomputed_summary: Option<&str>,
) -> String {
    match &err.kind {
        AdmissionError::UnresolvedUnknowns { unknowns } if !unknowns.is_empty() => {
            let summary = precomputed_summary
                .map(std::borrow::Cow::Borrowed)
                .unwrap_or_else(|| {
                    std::borrow::Cow::Owned(summarize_plan_unknowns(unknowns, None))
                });
            format!("{err}: {summary}")
        }
        _ => err.to_string(),
    }
}

#[cfg(test)]
fn invoke_admission_error_to_frame(
    err: DeviceAdmissionError,
    request_id: String,
    variant_name: &str,
    block_count: usize,
    verified_peak: u64,
    t0: Instant,
) -> io::Result<Frame> {
    invoke_admission_error_to_frame_with_summary(
        err,
        None,
        request_id,
        variant_name,
        block_count,
        verified_peak,
        t0,
    )
}

fn invoke_admission_error_to_frame_with_summary(
    err: DeviceAdmissionError,
    unresolved_summary: Option<&str>,
    request_id: String,
    variant_name: &str,
    block_count: usize,
    verified_peak: u64,
    t0: Instant,
) -> io::Result<Frame> {
    if matches!(err.kind, AdmissionError::ImpossibleRequest { .. }) {
        return invoke_error_to_frame(map_strassen_invoke_err(Error::OutOfMemory(err.to_string())), request_id, variant_name, block_count, verified_peak, t0);
    }
    let message = format_admission_error_detail(&err, unresolved_summary);
    let fields = match &err.kind {
        AdmissionError::DeviceBusy { required_bytes, usable_bytes, total_bytes, .. } => json!({
            "retryable": true,
            "required_vram_bytes": required_bytes,
            "usable_vram_bytes": usable_bytes,
            "total_vram_bytes": total_bytes,
        }),
        AdmissionError::UnresolvedUnknowns { unknowns } => {
            let summary = unresolved_summary
                .map(str::to_owned)
                .unwrap_or_else(|| summarize_plan_unknowns(unknowns, None));
            json!({
                "unresolved_count": unknowns.len(),
                "unresolved_summary": summary,
            })
        }
        _ => Value::Null,
    };
    Ok(Frame {
        reply: "invoke".into(),
        ok: true,
        request_id,
        quiescent: true,
        outcome: Some(Outcome { terminal: "refused".into(), origin: "runtime".into(), code: err.error_code().into(), message, traceback: String::new() }),
        metrics: Some(Metrics { handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0), peak_vram_bytes: Some(verified_peak as i64), ..Default::default() }),
        fields,
        ..Frame::default()
    })
}

/// Base per-rank Ulysses NCCL communicator + All-to-All staging workspace (`512 MiB`, `UL-6`).
#[cfg(test)]
const ULYSSES_COMM_WORKSPACE_BASE_BYTES: u64 = 512 * 1024 * 1024;

/// Per-rank Ulysses communication workspace overhead (`UL-6`): NCCL communicator base buffers
/// plus proportional Q/K/V/O All-to-All staging workspace that does NOT divide away linearly by P.
#[cfg(test)]
fn ulysses_comm_workspace_bytes(sharded_activations_bytes: u64, ranks: usize) -> u64 {
    if ranks <= 1 {
        0
    } else {
        ULYSSES_COMM_WORKSPACE_BASE_BYTES.saturating_add(sharded_activations_bytes / 4)
    }
}

/// Upper bound on rank-0 tiled VAE decode non-evictable floor (`2 GiB`). During Ulysses denoising,
/// DiT activations shard by `1/P`, and DiT activations + VMM weights are released before tiled VAE
/// decode runs on rank 0, so rank 0 does NOT need 100% of unsharded single-GPU DiT activations.
#[cfg(test)]
const MAX_PRIMARY_TILED_DECODE_FLOOR_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Evaluate Ulysses gang admission for one rank strictly via [`varena::select_regime`] using
/// explicit model weight/block/activation facts (no subtraction-based weight-floor fallback!).
///
/// Returns `(regime_decision, non_evictable_floor_bytes)` where `non_evictable_floor_bytes` is
/// the minimum atomic floor (`pinned_weight + max_block + minimum_rank_activation_and_comm`)
/// that must fit on this rank even under VMM block streaming.
#[cfg(test)]
fn gang_rank_regime_admission(
    usable_vram_bytes: u64,
    total_weight_bytes: u64,
    pinned_weight_bytes: u64,
    max_block_bytes: u64,
    unsharded_activation_bytes: u64,
    ranks: usize,
    is_primary_rank: bool,
) -> (varena::RegimeDecision, u64) {
    let ranks_u64 = (ranks.max(1)) as u64;
    let sharded_activations = unsharded_activation_bytes.div_ceil(ranks_u64);
    let comm_workspace = ulysses_comm_workspace_bytes(sharded_activations, ranks);
    let follower_act_floor = sharded_activations.saturating_add(comm_workspace);
    let rank_act_floor = if is_primary_rank {
        let tiled_decode_floor =
            (unsharded_activation_bytes / 2).min(MAX_PRIMARY_TILED_DECODE_FLOOR_BYTES);
        let primary_decode_floor = tiled_decode_floor.saturating_add(if ranks > 1 {
            ULYSSES_COMM_WORKSPACE_BASE_BYTES
        } else {
            0
        });
        follower_act_floor.max(primary_decode_floor)
    } else {
        follower_act_floor
    };
    let input = varena::RegimeInput {
        usable_vram_bytes: usize::try_from(usable_vram_bytes).unwrap_or(usize::MAX),
        total_weight_bytes: usize::try_from(total_weight_bytes).unwrap_or(usize::MAX),
        pinned_weight_bytes: usize::try_from(pinned_weight_bytes).unwrap_or(usize::MAX),
        max_block_bytes: usize::try_from(max_block_bytes).unwrap_or(usize::MAX),
        peak_activation_bytes: usize::try_from(rank_act_floor).unwrap_or(usize::MAX),
        tiled_activation_bytes: usize::try_from(rank_act_floor).unwrap_or(usize::MAX),
    };
    let decision = varena::select_regime(input);
    let atomic_floor = pinned_weight_bytes
        .saturating_add(max_block_bytes)
        .saturating_add(rank_act_floor);
    (decision, atomic_floor)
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

fn effective_llm_gpu_memory_limit(
    base: Option<u64>,
    vram_cap_bytes: Option<u64>,
) -> Option<u64> {
    match (base.filter(|&n| n > 0), vram_cap_bytes.filter(|&n| n > 0)) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

fn resolve_llm_client_config(
    base: &LlmClientConfig,
    devices: &str,
    family: &str,
    text_encoder_binding: Option<&(PathBuf, Option<PathBuf>, String)>,
    text_encoder_weights_fingerprint: Option<&str>,
) -> LlmClientConfig {
    let mut cfg = base.clone();
    if cfg.devices.is_empty() && !devices.trim().is_empty() {
        cfg.devices = format!("cuda:{}", parse_first_cuda_device(devices));
    }
    if matches!(
        family,
        "minimax-h3"
            | "minimax-h3-image"
            | "p-h3-image"
            | "flux2"
            | "flux3-klein"
            | "qwen-image-2"
            | "krea2"
            | "moss-image"
            | "fibo-2"
            | "ideogram-4-6"
            | "anima"
            | "ltx25"
            | "kandinsky-6"
            | "hy-nomas"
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

impl std::fmt::Display for InvokeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self { Self::Io(e) => write!(f, "I/O error: {e}"), Self::Cancelled => f.write_str("cancelled"), Self::CudaUnavailable(m) | Self::ExecutionFailed(m) => f.write_str(m), Self::Categorized { code, message } => write!(f, "{code}: {message}") }
    }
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
        Error::Config(ref msg)
            if msg.contains(&format!("{}:", executor_api::INPUT_NOT_STAGED_CODE)) =>
        {
            InvokeError::Categorized {
                code: executor_api::INPUT_NOT_STAGED_CODE,
                message: msg.clone(),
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

#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
fn map_varena_reclaim_invoke_err(err: varena::Error) -> InvokeError {
    let message = format!("pre-invoke VRAM reclaim failed: {err}");
    match err {
        varena::Error::Poisoned(_) => InvokeError::Categorized {
            code: CUDA_CONTEXT_POISONED_CODE,
            message,
        },
        other if other.is_oom() => InvokeError::Categorized {
            code: "device_out_of_memory",
            message,
        },
        _ => map_strassen_invoke_err(Error::Kernel(message)),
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
            if code == executor_api::INPUT_NOT_STAGED_CODE {
                return Ok(Frame {
                    reply: "invoke".into(),
                    ok: true,
                    request_id,
                    quiescent: true,
                    outcome: Some(Outcome {
                        terminal: "refused".into(),
                        origin: "request".into(),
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

fn attach_frame_adjustments(mut frame: Frame, adjustments: &[Value]) -> Frame {
    if !adjustments.is_empty() {
        frame.adjustments = Value::Array(adjustments.to_vec());
    }
    frame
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

#[derive(Debug, Clone, Copy, Default)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct VarenaStatSnap {
    fills: u64,
    filled_bytes: u64,
    hits: u64,
    evictions: u64,
    reclaimed_bytes: u64,
    resident_bytes: usize,
    reserved_bytes: usize,
    event_waits: u64,
    context_joins: u64,
}

fn first_device_ordinal(devices: &str) -> Option<i32> {
    devices
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .find_map(|tok| tok.strip_prefix("cuda:").unwrap_or(tok).parse::<i32>().ok())
}

#[cfg(feature = "cuda")]
fn snapshot_varena_device_stats(devices: &str) -> Vec<(i32, VarenaStatSnap)> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for tok in devices.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let Ok(dev) = tok.strip_prefix("cuda:").unwrap_or(tok).parse::<i32>() else {
            continue;
        };
        if !seen.insert(dev) {
            continue;
        }
        if let Some(st) = varena::device_stats(dev) {
            out.push((
                dev,
                VarenaStatSnap {
                    fills: st.fills,
                    filled_bytes: st.filled_bytes,
                    hits: st.hits,
                    evictions: st.evictions,
                    reclaimed_bytes: st.reclaimed_bytes,
                    resident_bytes: st.resident_bytes,
                    reserved_bytes: st.reserved_bytes,
                    event_waits: 0,
                    context_joins: 0,
                },
            ));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn attach_invoke_telemetry(
    frame: &mut Frame,
    request_id: &str,
    family: &str,
    entrypoint: &str,
    requested_pin: &str,
    primary_gpu: Option<i32>,
    active_devices: &[i32],
    nccl_version: Option<i32>,
    arch: SmArch,
    delta: &strassen::telemetry::DispatchSnapshot,
    varena_before: &[(i32, VarenaStatSnap)],
    varena_after: &[(i32, VarenaStatSnap)],
    elapsed_ms: f64,
) {
    let attn_counts = delta.attention_counts();
    let gemm_counts = delta.gemm_counts();
    if !requested_pin.is_empty() && delta.pin_was_applied(requested_pin) {
        frame.attention_applied = true;
    }

    let mut obs: Vec<Value> = Vec::new();
    for (k, &calls) in &delta.planned_kernel_counts {
        obs.push(match strassen::plan::SdpaKernelChoice::parse(k) {
            Some(c) => json!({ "name": "attention.planned", "value": c.telemetry_key(), "fields": { "component": family, "planned": k, "telemetry_key": c.telemetry_key(), "calls": calls } }),
            None => json!({ "name": "kernel.planned", "value": k, "fields": { "component": family, "planned": k, "calls": calls } }),
        });
    }
    if !delta.planned_kernel_counts.is_empty() { frame.metrics.get_or_insert_with(Metrics::default).planned_kernel_counts = delta.planned_kernel_counts.clone(); }
    for &(name, calls) in &attn_counts {
        obs.push(json!({
            "name": "attention.selected",
            "value": name,
            "fields": {
                "component": family,
                "served": name,
                "calls": calls,
            }
        }));
    }
    if delta.attn_cudnn9_fallback_fa2 > 0 {
        obs.push(json!({
            "name": "attention.fallback",
            "value": "flash-attention",
            "fields": {
                "component": family,
                "wanted": "cudnn",
                "served": "flash-attention",
                "reason": "cudnn_declined_shape",
                "calls": delta.attn_cudnn9_fallback_fa2,
            }
        }));
    }
    if delta.attn_policy_fallbacks > 0 {
        obs.push(json!({
            "name": "attention.fallback",
            "value": "dense",
            "fields": {
                "component": family,
                "reason": "backend_unavailable",
                "calls": delta.attn_policy_fallbacks,
            }
        }));
    }
    if delta.attn_exact_layer_overrides > 0 {
        obs.push(json!({
            "name": "attention.exact_layer",
            "value": delta.attn_exact_layer_overrides,
            "fields": { "component": family }
        }));
    }
    if delta.attn_prefix_exact_calls > 0 {
        obs.push(json!({
            "name": "attention.prefix_exact",
            "value": delta.attn_prefix_exact_calls,
            "fields": { "component": family }
        }));
    }
    for &(name, calls) in &gemm_counts {
        obs.push(json!({
            "name": "gemm.selected",
            "value": name,
            "fields": {
                "component": family,
                "format": name,
                "served": name,
                "calls": calls,
            }
        }));
    }

    let total_graphs = delta.graph_warmups
        + delta.graph_captures
        + delta.graph_replays
        + delta.graph_eager_runs;
    if total_graphs > 0 || delta.graph_invalidations > 0 || delta.graph_capture_fallbacks > 0 {
        obs.push(json!({
            "name": "kernel.step_graph",
            "value": format!(
                "warmups={} captures={} replays={} eager={} inv={} fallbacks={}",
                delta.graph_warmups,
                delta.graph_captures,
                delta.graph_replays,
                delta.graph_eager_runs,
                delta.graph_invalidations,
                delta.graph_capture_fallbacks,
            ),
            "fields": {
                "component": family,
                "warmups": delta.graph_warmups,
                "captures": delta.graph_captures,
                "replays": delta.graph_replays,
                "eager": delta.graph_eager_runs,
                "invalidations": delta.graph_invalidations,
                "capture_fallbacks": delta.graph_capture_fallbacks,
            }
        }));
    }

    let mut varena_summary = String::new();
    let mut residency_notes = serde_json::Map::new();
    for &(dev, after) in varena_after {
        let before = varena_before
            .iter()
            .find(|(d, _)| *d == dev)
            .map(|(_, s)| *s)
            .unwrap_or_default();
        let d_fills = after.fills.saturating_sub(before.fills);
        let d_filled_bytes = after.filled_bytes.saturating_sub(before.filled_bytes);
        let d_hits = after.hits.saturating_sub(before.hits);
        let d_evictions = after.evictions.saturating_sub(before.evictions);
        let d_reclaimed = after.reclaimed_bytes.saturating_sub(before.reclaimed_bytes);
        let d_waits = after.event_waits.saturating_sub(before.event_waits);
        let d_joins = after.context_joins.saturating_sub(before.context_joins);
        let text = format!(
            "gpu={dev} fills={d_fills} filled_mib={:.1} hits={d_hits} evictions={d_evictions} reclaimed_mib={:.1} resident_mib={:.1} reserved_mib={:.1} waits={d_waits} joins={d_joins}",
            d_filled_bytes as f64 / (1024.0 * 1024.0),
            d_reclaimed as f64 / (1024.0 * 1024.0),
            after.resident_bytes as f64 / (1024.0 * 1024.0),
            after.reserved_bytes as f64 / (1024.0 * 1024.0),
        );
        if !varena_summary.is_empty() {
            varena_summary.push_str("; ");
        }
        varena_summary.push_str(&text);
        obs.push(json!({
            "name": "kernel.varena",
            "value": text,
            "fields": {
                "component": family,
                "gpu": dev,
                "fills": d_fills,
                "filled_bytes": d_filled_bytes,
                "hits": d_hits,
                "evictions": d_evictions,
                "reclaimed_bytes": d_reclaimed,
                "resident_bytes": after.resident_bytes,
                "reserved_bytes": after.reserved_bytes,
                "event_waits": d_waits,
                "context_joins": d_joins,
            }
        }));
        residency_notes.insert(
            format!("varena_gpu_{dev}"),
            json!({
                "fills": d_fills,
                "filled_bytes": d_filled_bytes,
                "hits": d_hits,
                "evictions": d_evictions,
                "reclaimed_bytes": d_reclaimed,
                "resident_bytes": after.resident_bytes,
                "reserved_bytes": after.reserved_bytes,
                "event_waits": d_waits,
                "context_joins": d_joins,
            }),
        );
    }

    let cudnn_compile_ms = delta.cudnn_compile_ms();
    if delta.cudnn_compiles + delta.cudnn_cache_hits + delta.cudnn_disk_hits > 0 {
        obs.push(json!({ "name": "kernel.cudnn_cache", "value": format!("compile_ms={cudnn_compile_ms:.2} compiles={} cache_hits={} disk_hits={}", delta.cudnn_compiles, delta.cudnn_cache_hits, delta.cudnn_disk_hits), "fields": { "component": family, "compile_ms": cudnn_compile_ms, "compiles": delta.cudnn_compiles, "cache_hits": delta.cudnn_cache_hits, "disk_hits": delta.cudnn_disk_hits } }));
    }

    if !obs.is_empty() {
        frame.observations = Value::Array(obs);
    }

    let participating_gpus: Vec<i32> = if !active_devices.is_empty() {
        active_devices.to_vec()
    } else {
        primary_gpu.into_iter().collect()
    };
    let degree = participating_gpus.len().max(1);
    if !attn_counts.is_empty() || !requested_pin.is_empty() || degree > 1 || delta.cudnn_compile_us > 0 {
        let first_cudnn_idx = attn_counts.iter().position(|&(name, _)| name.starts_with("cudnn"));
        let mut kernels: Vec<Value> = attn_counts
            .iter()
            .enumerate()
            .map(|(idx, &(name, calls))| {
                json!({
                    "kernel": name,
                    "state": "served",
                    "served": true,
                    "compile_ms": if first_cudnn_idx == Some(idx) { cudnn_compile_ms } else { 0.0 },
                    "detail": format!("{calls} calls"),
                })
            })
            .collect();
        if delta.attn_cudnn9_fallback_fa2 > 0 {
            kernels.push(json!({
                "kernel": "cudnn->flash-attention-fallback",
                "state": "fallback",
                "served": false,
                "compile_ms": 0.0,
                "detail": format!("{} calls", delta.attn_cudnn9_fallback_fa2),
            }));
        }
        let mut gpus_json: Vec<Value> = if participating_gpus.is_empty() {
            vec![json!({
                "gpu": primary_gpu.unwrap_or(0),
                "uuid": cached_gpu_uuid(primary_gpu.unwrap_or(0)),
                "arch": format!("sm_{}", arch.sm_code()),
                "attention": {
                    "requested": requested_pin,
                    "kernels": kernels,
                }
            })]
        } else {
            participating_gpus
                .iter()
                .enumerate()
                .map(|(rank, &dev)| {
                    let mut entry = serde_json::Map::new();
                    entry.insert("gpu".into(), json!(dev));
                    entry.insert("rank".into(), json!(rank));
                    entry.insert("uuid".into(), json!(cached_gpu_uuid(dev)));
                    entry.insert("arch".into(), json!(format!("sm_{}", arch.sm_code())));
                    if rank == 0 && (!kernels.is_empty() || !requested_pin.is_empty()) {
                        entry.insert(
                            "attention".into(),
                            json!({
                                "requested": requested_pin,
                                "kernels": kernels,
                            }),
                        );
                    }
                    Value::Object(entry)
                })
                .collect()
        };
        if first_cudnn_idx.is_none() && delta.cudnn_compile_us > 0
            && let Some(Value::Object(m)) = gpus_json.first_mut()
        {
            m.insert("kernels".into(), json!([{ "kernel": "cudnn", "source": if delta.cudnn_compiles > 0 { "compiled" } else { "store" }, "compile_ms": cudnn_compile_ms }]));
        }
        let mut exec_obj = serde_json::Map::new();
        exec_obj.insert("degree".into(), json!(degree));
        exec_obj.insert("gpus".into(), Value::Array(gpus_json));
        if degree > 1 {
            let mut transport = serde_json::Map::new();
            transport.insert("route".into(), json!("nccl"));
            if let Some(ver) = nccl_version {
                let major = ver / 10_000;
                let minor = (ver % 10_000) / 100;
                let patch = ver % 100;
                transport.insert(
                    "nccl_version".into(),
                    json!(format!("{major}.{minor}.{patch}")),
                );
            }
            exec_obj.insert("transport".into(), Value::Object(transport));
        }
        if delta.ulysses_exchanges > 0 {
            exec_obj.insert(
                "ulysses".into(),
                json!({
                    "exchanges": delta.ulysses_exchanges,
                    "exchange_ms": (delta.ulysses_exchange_us as f64) / 1000.0,
                }),
            );
        }
        frame.execution = Value::Object(exec_obj);
    }

    if total_graphs > 0 || !residency_notes.is_empty() {
        let mut graphs = BTreeMap::new();
        if total_graphs > 0 {
            let mut m = serde_json::Map::new();
            m.insert("warmups".into(), json!(delta.graph_warmups));
            m.insert("captures".into(), json!(delta.graph_captures));
            m.insert("replays".into(), json!(delta.graph_replays));
            m.insert("eager_runs".into(), json!(delta.graph_eager_runs));
            m.insert("invalidations".into(), json!(delta.graph_invalidations));
            m.insert("capture_fallbacks".into(), json!(delta.graph_capture_fallbacks));
            graphs.insert(family.to_owned(), m);
        }
        frame.residency = Some(Residency {
            notes: residency_notes,
            graphs,
            other: serde_json::Map::new(),
        });
    }

    if !attn_counts.is_empty() || !gemm_counts.is_empty() || !varena_summary.is_empty() {
        let attn_str = attn_counts
            .iter()
            .map(|(k, c)| format!("{k}:{c}"))
            .collect::<Vec<_>>()
            .join(",");
        let gemm_str = gemm_counts
            .iter()
            .map(|(k, c)| format!("{k}:{c}"))
            .collect::<Vec<_>>()
            .join(",");
        tracing::info!(
            request_id,
            family,
            entrypoint,
            elapsed_ms = format_args!("{elapsed_ms:.1}"),
            requested_pin,
            attention_applied = frame.attention_applied,
            attn = %attn_str,
            cudnn_compile_ms = format_args!("{cudnn_compile_ms:.2}"),
            cudnn_fallbacks = delta.attn_cudnn9_fallback_fa2,
            exact_overrides = delta.attn_exact_layer_overrides,
            prefix_exact = delta.attn_prefix_exact_calls,
            gemm = %gemm_str,
            graph_warmups = delta.graph_warmups,
            graph_captures = delta.graph_captures,
            graph_replays = delta.graph_replays,
            graph_eager = delta.graph_eager_runs,
            graph_inv = delta.graph_invalidations,
            graph_fb = delta.graph_capture_fallbacks,
            varena = %varena_summary,
            "invoke dispatch telemetry"
        );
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

/// Reclaim idle GPU VMM pages on CUDA (no-op on Apple Silicon Metal unified memory).
#[cfg(any(feature = "cuda", feature = "metal"))]
pub(crate) fn reclaim_gpu_idle(device: i32) {
    #[cfg(feature = "cuda")]
    {
        let _ = crate::gpu_residency::reclaim_device_vram(device);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = device;
    }
}

#[allow(clippy::too_many_arguments)]
fn build_dry_run_weight_slots(
    primary_checkpoint: &Arc<Checkpoint>,
    component_name: &str,
    vae_checkpoint: Option<&Arc<Checkpoint>>,
    audio_vae_checkpoint: Option<&Arc<Checkpoint>>,
    pdd8_checkpoint: Option<&Arc<Checkpoint>>,
    regenerate_lora_checkpoint: Option<&Arc<Checkpoint>>,
    connectors_checkpoint: Option<&Arc<Checkpoint>>,
    text_connector_checkpoint: Option<&Arc<Checkpoint>>,
    flash_vsr_checkpoint: Option<&Arc<Checkpoint>>,
    latent_upsampler_checkpoint: Option<&Arc<Checkpoint>>,
    vocoder_checkpoint: Option<&Arc<Checkpoint>>,
    slots: &BTreeMap<String, LoadedSlot>,
    unbound: Option<&BTreeMap<String, (String, String)>>,
) -> strassen_model::WeightSlots {
    let is_unbound = |n: &str| unbound.is_some_and(|u| u.keys().any(|k| k == n || slot_leaf_name(k) == slot_leaf_name(n)));
    let mut ws = strassen_model::WeightSlots::new();
    let comp_opt = Some(component_name.to_owned());
    for key in ["primary", "model", component_name] {
        ws.insert_checkpoint(key, Arc::clone(primary_checkpoint), comp_opt.clone());
    }
    let companions = [
        ("vae", Some("vae"), vae_checkpoint),
        ("audio_vae", Some("audio_vae"), audio_vae_checkpoint),
        ("pdd8", None, pdd8_checkpoint.filter(|_| !is_unbound("turbo_lora"))),
        ("turbo_lora", None, pdd8_checkpoint.filter(|_| !is_unbound("pdd8"))),
        ("regenerate_lora", None, regenerate_lora_checkpoint),
        ("connectors", Some("connectors"), connectors_checkpoint),
        ("text_connector", Some("text_connector"), text_connector_checkpoint),
        ("flash", Some("flash"), flash_vsr_checkpoint),
        ("latent_upsampler", Some("latent_upsampler"), latent_upsampler_checkpoint),
        ("vocoder", Some("vocoder"), vocoder_checkpoint),
    ];
    for (name, comp, ck) in companions {
        if !is_unbound(name) && let Some(ck) = ck {
            ws.insert_checkpoint(name, Arc::clone(ck), comp.map(str::to_owned));
        }
    }
    for (slot_name, slot) in slots {
        if is_unbound(slot_name) { continue; }
        for key in [slot_name.as_str(), slot_leaf_name(slot_name)] {
            if !matches!(key, "primary" | "model" | "transformer" | "unet" | "vae" | "flash")
                && ws.checkpoint(key).is_none()
            {
                ws.insert_checkpoint(key, Arc::clone(&slot.checkpoint), None);
            }
        }
    }
    ws
}

/// Estimate DiT reference token count contributed by `ref_image_count` reference images at
/// `(width, height)` using the standard 16 px latent patch stride (`(width/16)*(height/16)` per
/// reference image, e.g. 4,096 tokens per 1024×1024 reference image).
pub(crate) fn estimate_reference_tokens(width: u32, height: u32, ref_image_count: u32) -> u32 {
    if ref_image_count == 0 {
        return 0;
    }
    let per_ref_tokens = (width / 16).max(1).saturating_mul((height / 16).max(1));
    ref_image_count.saturating_mul(per_ref_tokens)
}

/// Estimate Ideogram 4.6 reference token count across `references` using Ideogram's actual
/// `snap_reference_size` + 32 px reference token stride (`IDEOGRAM46_REF_PIXEL_STRIDE`, 4×4
/// latent patches).
///
/// Probes each staged/inline reference's header dimensions (`probe_dimensions()`) when available
/// so a 1024×1024 reference on a 2048×2048 edit reports `1,024` tokens instead of the generic
/// 16px-stride `16,384`-token overestimate (a 16× overestimate that wildly over-evicts warm
/// models). Unresolved references prior to `Invoke` staging fall back to snapping
/// `(output_width, output_height)` at 32 px stride. Total is clamped to
/// `IDEOGRAM46_MAX_REFERENCE_TOKENS`.
pub(crate) fn estimate_ideogram46_reference_tokens(
    output_width: u32,
    output_height: u32,
    references: &[crate::media_io::ImageInputSource],
) -> u32 {
    if references.is_empty() {
        return 0;
    }
    let mut total = 0u32;
    for src in references {
        let (w, h) = src
            .probe_dimensions()
            .unwrap_or((output_width, output_height));
        total = total.saturating_add(ideogram_4_6::snapped_reference_tokens(w, h));
    }
    total.min(ideogram_4_6::IDEOGRAM46_MAX_REFERENCE_TOKENS as u32)
}

/// Whether a model family's GPU runner uses VMM weight paging and can cleanly demote GPU weights
/// to warm host RAM (`Map(Level::Ram)`) without stranding non-VMM GPU buffers.
///
/// Utility runners (`BiRefNet`, `UpscaleDat2`, `FaceIdentity`) drop to `Cold` on demotion
/// rather than staging host-RAM demotion snapshots.
#[cfg_attr(any(feature = "cuda", feature = "metal"), allow(dead_code))]
fn family_supports_host_ram_demotion(family: &str) -> bool {
    !matches!(family, "bi-ref-net" | "upscale-dat2" | "face-identity")
}

/// For high-resolution image defaults (`frames <= 1` and `width * height > 1024 * 1024`, e.g. 4 MP
/// or 2 MP), return the corresponding 1 MP (`1024x1024`) fallback geometry preserving `text_tokens`
/// so ultra-tight VRAM budgets can still verify a 1 MP streaming schedule. Never fires for video
/// geometries (`frames > 1`) or `<= 1 MP` defaults (e.g. `relay-vsr` 512x512, `bi-ref-net` 1024x1024).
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

/// Canonical default `DenoiseGeometry` for each model family slug (used by `on_load` VMM budget /
/// schedule verification and fallback invoke geometry).
fn default_denoise_geometry_for_family(family: &str) -> DenoiseGeometry {
    match family {
        "minimax-h3" => DenoiseGeometry::video(
            minimax_h3::H3_DEFAULT_WIDTH,
            minimax_h3::H3_DEFAULT_HEIGHT,
            minimax_h3::H3_MIN_FRAMES,
        ),
        "ltx25" => DenoiseGeometry::video(1280, 704, 121),
        "hy-nomas" => DenoiseGeometry::video(
            hy_nomas::HY_NOMAS_DEFAULT_WIDTH,
            hy_nomas::HY_NOMAS_DEFAULT_HEIGHT,
            hy_nomas::HY_NOMAS_DEFAULT_FRAMES,
        ),
        "kandinsky-6" => DenoiseGeometry::video(
            kandinsky_6::KANDINSKY6_DEFAULT_WIDTH,
            kandinsky_6::KANDINSKY6_DEFAULT_HEIGHT,
            kandinsky_6::KANDINSKY6_DEFAULT_FRAMES,
        ),
        "minimax-h3-image" | "p-h3-image" => {
            DenoiseGeometry::image(2048, 2048).with_text_tokens(128)
        }
        "qwen-image-2" => DenoiseGeometry::image(2048, 2048).with_text_tokens(512),
        // Owner decision (2026-12-18): all image generation/edit models default to 4 MP (2048x2048).
        "flux2"
        | "flux3-klein"
        | "krea2"
        | "ideogram-4-6"
        | "sdxl"
        | "moss-image"
        | "fibo-2"
        | "anima"
        | "hidream-o1"
        | "hunyuan-image-3" => DenoiseGeometry::image(2048, 2048),
        "relay-vsr" => DenoiseGeometry::image(512, 512).with_text_tokens(0),
        _ => DenoiseGeometry::image_1024(),
    }
}

/// Minimum GPU driver/context overhead subtracted from `total_vram_bytes` when capping demanded
/// free headroom so streaming models on tight GPUs never demand `>= total_vram_bytes`.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
pub(crate) const MIN_DRIVER_OVERHEAD_BYTES: u64 = 1024 * 1024 * 1024;

/// Compute exact live free VRAM headroom (bytes) required before invoking a construction
/// purely from its Stage-2 [`DevicePrepPlan`], selected [`varena::ExecutionRegime`], and
/// live currently-mapped `resident_weight_bytes` (zero magic safety constants or GPU-size gates).
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
fn plan_required_free_vram_bytes(
    plan: &DevicePrepPlan,
    profile: RegimeWeightProfile,
    regime: varena::ExecutionRegime,
    resident_weight_bytes: u64,
    incoming_already_on_gpu: bool,
    total_vram_bytes: u64,
) -> u64 {
    let rank0_floor = plan
        .per_rank_total_bytes
        .first()
        .copied()
        .unwrap_or_else(|| plan.max_rank_peak_bytes());
    let dynamic_peak = crate::gpu_residency::plan_rank_activation_bytes(plan, profile, 0);
    let (weight_target, regime_peak) = match regime {
        varena::ExecutionRegime::FullResident => {
            let w = profile.total_weight_bytes;
            (w, w.saturating_add(dynamic_peak).max(rank0_floor))
        }
        varena::ExecutionRegime::DoubleBuffered => {
            let w = profile.pinned_weight_bytes.saturating_add(profile.max_block_bytes.saturating_mul(2));
            (w, w.saturating_add(dynamic_peak).max(rank0_floor))
        }
        varena::ExecutionRegime::SingleBlock => {
            let w = profile.pinned_weight_bytes.saturating_add(profile.max_block_bytes);
            (w, w.saturating_add(dynamic_peak).max(rank0_floor))
        }
        varena::ExecutionRegime::TiledFallback => {
            let w = profile.pinned_weight_bytes.saturating_add(profile.max_block_bytes);
            let tiled = if profile.tiled_activation_bytes > 0 {
                profile.tiled_activation_bytes.min(dynamic_peak)
            } else {
                dynamic_peak
            };
            (w, w.saturating_add(tiled).max(rank0_floor))
        }
    };
    let raw = if incoming_already_on_gpu {
        let resident = resident_weight_bytes.min(weight_target).min(regime_peak);
        regime_peak.saturating_sub(resident)
    } else {
        regime_peak
    };
    if total_vram_bytes > 0 {
        raw.min(total_vram_bytes.saturating_sub(MIN_DRIVER_OVERHEAD_BYTES))
    } else {
        raw
    }
}

/// Align effective GPU capacity across `GpuDeviceContext` and `plan_required_free_vram_bytes` so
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

/// Host-RAM warm-runner budget: uses `Engine::NodeScheduler`'s dynamic `credit` (clamped to
/// the physical host ceiling and live headroom) whenever `Some(...)` — including explicit
/// `Some(0)` — and falls back to the legacy default only when `credit` is `None`.
fn compute_effective_host_ram_budget_bytes(
    explicit: Option<u64>,
    credit: Option<u64>,
    host_total: i64,
    host_room: i64,
    retained_now: u64,
) -> u64 {
    if let Some(explicit) = explicit {
        return match credit {
            Some(credit) => explicit.min(credit),
            None => explicit,
        };
    }
    if matches!(credit, Some(0)) {
        return 0;
    }
    if host_total <= 0 || host_room <= 0 {
        return 0;
    }
    let room_plus_retained = (host_room as u64).saturating_add(retained_now);
    let cap = match credit {
        Some(credit) => {
            let phys_cap = varena::compute_host_cache_limit_bytes(u64::try_from(host_total).ok(), None) as u64;
            credit.min(phys_cap)
        }
        None => (host_total / 2).max(0) as u64,
    };
    cap.min(room_plus_retained)
}

/// Single-authority pre-invoke VRAM relief: ask `varena` for exact shortfall first (zero manual
/// sibling loops), then fall back to external/non-varena holders only if still short.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
fn run_pre_invoke_vram_relief(
    initial_free: u64,
    required_free: u64,
    incoming_weights_still_resident: bool,
    preserve_matching_te: bool,
    mut query_free: impl FnMut() -> Option<u64>,
    mut varena_ensure_free: impl FnMut(u64) -> varena::Result<u64>,
    mut reclaim_idle_llm: impl FnMut(),
    mut demote_ulysses_follower: impl FnMut(),
    mut clear_shared_flux2_vae: impl FnMut(),
) -> varena::Result<bool> {
    if initial_free >= required_free {
        return Ok(false);
    }
    let varena_freed = varena_ensure_free(required_free)?;
    let mut still_short = || query_free().is_some_and(|f| f < required_free);
    if !still_short() {
        return Ok(varena_freed > 0);
    }
    let mut llm_reclaimed = false;
    if incoming_weights_still_resident && !preserve_matching_te {
        reclaim_idle_llm();
        llm_reclaimed = true;
    }
    if still_short() {
        demote_ulysses_follower();
    }
    if still_short() {
        clear_shared_flux2_vae();
    }
    if !llm_reclaimed && still_short() {
        reclaim_idle_llm();
    }
    Ok(true)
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

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn unsupported_on_metal_err(family: &str) -> InvokeError {
    InvokeError::ExecutionFailed(format!(
        "model family `{family}` is not yet enabled on the Metal backend (supported: sdxl, flux-2)"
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

/// H3 edit modes are per-invoke Weights parameters, not persistent construction slots.
/// Only the requested parameter may supply the adapter, even on a warm construction.
#[cfg(test)]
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
        match ReadOnlyStore::open(&path).and_then(|store| store.checkpoint_by_digest(digest)) {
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
#[cfg(test)]
fn select_minimax_h3_checkpoints(
    loaded: &LoadedConstruction,
    invoke: &executor_api::Invoke,
    trunk: minimax_h3::MinimaxH3Variant,
) -> minimax_h3::plugin_video_exec::MinimaxH3Checkpoints {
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
    minimax_h3::plugin_video_exec::MinimaxH3Checkpoints {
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

#[derive(Debug, Clone)]
struct StageStepClock {
    stage: String,
    step_started_at: Instant,
    heartbeat_emitted: bool,
    substep_done: u64,
}

const MAX_STAGE_STEP_CLOCK_ENTRIES: usize = 64;

fn stage_step_clocks() -> &'static Mutex<HashMap<String, StageStepClock>> {
    static CLOCKS: OnceLock<Mutex<HashMap<String, StageStepClock>>> = OnceLock::new();
    CLOCKS.get_or_init(|| Mutex::new(HashMap::new()))
}

struct StageStepClockGuard(String);

impl Drop for StageStepClockGuard {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            stage_step_clocks()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.0);
        }
    }
}

fn record_stage_transition(request_id: &str, stage: &str, allow_same_stage_heartbeat: bool) -> Option<u64> {
    if request_id.is_empty() {
        return None;
    }
    let mut map = stage_step_clocks()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if allow_same_stage_heartbeat
        && let Some(entry) = map.get_mut(request_id)
        && entry.stage == stage
    {
        entry.heartbeat_emitted = true;
        entry.substep_done = entry.substep_done.saturating_add(1);
        return Some(entry.substep_done);
    }
    if map.len() >= MAX_STAGE_STEP_CLOCK_ENTRIES && !map.contains_key(request_id) {
        if let Some(oldest_key) = map
            .iter()
            .min_by_key(|(_, v)| v.step_started_at)
            .map(|(k, _)| k.clone())
        {
            map.remove(&oldest_key);
        }
    }
    map.insert(
        request_id.to_owned(),
        StageStepClock {
            stage: stage.to_owned(),
            step_started_at: Instant::now(),
            heartbeat_emitted: false,
            substep_done: 0,
        },
    );
    None
}

fn resolve_step_ms_for_progress(request_id: &str, stage: &str, reported_step_ms: f64) -> f64 {
    if request_id.is_empty() {
        return reported_step_ms;
    }
    let mut map = stage_step_clocks()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(entry) = map.get_mut(request_id) else {
        return reported_step_ms;
    };
    if entry.stage != stage {
        return reported_step_ms;
    }
    let now = Instant::now();
    let effective = if entry.heartbeat_emitted {
        now.saturating_duration_since(entry.step_started_at)
            .as_secs_f64()
            * 1000.0
    } else {
        reported_step_ms
    };
    entry.step_started_at = now;
    entry.heartbeat_emitted = false;
    entry.substep_done = 0;
    effective
}

/// Emit a stage-only `Event::Progress` (`Kind::Progress`) frame with an explicit typed
/// [`StagePhase`] (`cl-1443` — zero substring matching).
pub fn send_stage_frame_with_phase<W: Write + ?Sized>(
    writer: &mut W,
    request_id: &str,
    stage: &str,
    phase: StagePhase,
) -> io::Result<()> {
    let _ = record_stage_transition(request_id, stage, false);
    let frame = Frame {
        event: Some(Event::Progress),
        kind: Kind::Progress,
        request_id: request_id.to_owned(),
        stage: stage.to_owned(),
        phase: Some(phase),
        step_ms: Some(0.0),
        advance: 0,
        ..Frame::default()
    };
    write_frame(writer, &frame)
}

/// Emit a stage-only `Event::Progress` (`Kind::Progress`) frame with no step count or fraction,
/// used to surface GPU weight loading, prompt encoding, and reference encoding sub-stages cleanly.
/// Callers in peak-VRAM decode phases MUST call [`send_stage_frame_with_phase`] with
/// [`StagePhase::PeakDecode`] (zero `"vae"`/`"decod"` substring guessing, `cl-1443`).
///
/// Repeated calls with the identical `(request_id, stage)` during slow streaming steps (e.g.
/// 6 GiB 50-block MiniMax-H3 `forward_striped`, `GV-82`) emit a pure empty-stage `SubstepProgress`
/// liveness heartbeat so `busy_without_progress` resets without altering `completed/total` steps
/// or truncating per-step `step_ms` / `step_steady_ms` ETA math.
pub fn send_stage_frame<W: Write + ?Sized>(
    writer: &mut W,
    request_id: &str,
    stage: &str,
) -> io::Result<()> {
    if let Some(substep_done) = record_stage_transition(request_id, stage, true) {
        let frame = Frame {
            event: Some(Event::Progress),
            kind: Kind::Progress,
            request_id: request_id.to_owned(),
            stage: String::new(),
            phase: (stage == "denoising").then_some(StagePhase::Denoise),
            substep: Some(SubstepProgress {
                kind: if stage == "denoising" {
                    "block"
                } else {
                    "heartbeat"
                }
                .to_owned(),
                done: substep_done,
                total: 0,
                pages_streamed: 0,
            }),
            step_ms: Some(0.0),
            advance: 0,
            ..Frame::default()
        };
        return write_frame(writer, &frame);
    }
    let frame = Frame {
        event: Some(Event::Progress),
        kind: Kind::Progress,
        request_id: request_id.to_owned(),
        stage: stage.to_owned(),
        phase: None,
        step_ms: Some(0.0),
        advance: 0,
        ..Frame::default()
    };
    write_frame(writer, &frame)
}

/// Emit one `Event::Progress` (`Kind::Progress`) frame over IPC and flush immediately.
pub fn send_progress_frame<W: Write + ?Sized>(
    writer: &mut W,
    request_id: &str,
    stage: &str,
    position: u64,
    total: u64,
    step_ms: f64,
    advance: u64,
) -> io::Result<()> {
    let effective_step_ms = resolve_step_ms_for_progress(request_id, stage, step_ms);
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
        phase: Some(StagePhase::Denoise),
        position: Some(position),
        total: Some(total),
        stage_fraction: Some(stage_fraction),
        step_ms: Some(effective_step_ms),
        advance,
        ..Frame::default()
    };
    write_frame(writer, &frame)
}

/// Emit one streaming text-delta `Event::Progress` (`Kind::Text`) frame over IPC (`cr-401`).
pub fn send_text_delta<W: Write + ?Sized>(
    writer: &mut W,
    request_id: &str,
    output: &str,
    index: u32,
    delta: &str,
) -> io::Result<()> {
    if delta.is_empty() {
        return Ok(());
    }
    let frame = Frame {
        event: Some(Event::Progress),
        kind: Kind::Text,
        request_id: request_id.to_owned(),
        text: Some(executor_api::TextFrame {
            output: output.to_owned(),
            index,
            delta: delta.to_owned(),
        }),
        ..Frame::default()
    };
    write_frame(writer, &frame)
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
///    `~/.cozy/sidecars/v<version>/`, `~/.cozy/runtime/strassen/`),
/// 4. `kernel_cache_dir` (`COZY_KERNEL_CACHE`).
///
/// Never falls back to CWD-relative paths (`ST-10`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn discover_sidecar_path_with(
    override_path: Option<&Path>,
    cozy_env_override: Option<&Path>,
    strassen_env_override: Option<&Path>,
    exe_dir: Option<&Path>,
    home_dir: Option<&Path>,
    kernel_cache_dir: Option<&Path>,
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
    None
}

/// Check whether an in-process loaded sidecar path matches this session's configured
/// `--sidecar` file/directory without querying the filesystem (so unlinking or replacing the
/// on-disk file after `dlopen` still matches the loaded handle, `#5031`).
fn loaded_sidecar_identity_matches_configured_path(
    loaded_path: &Path,
    configured: Option<&Path>,
    isolated_custom_gpu_kernel_worker: bool,
) -> bool {
    match configured.filter(|p| !p.as_os_str().is_empty()) {
        None => !isolated_custom_gpu_kernel_worker,
        Some(p) => loaded_path == p || loaded_path.starts_with(p),
    }
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn discover_sidecar_path(override_path: Option<&Path>, arch: SmArch) -> Option<PathBuf> {
    if let Some(found) = override_path.and_then(|p| resolve_override_sidecar(p, arch)) {
        return Some(found);
    }
    strassen::internal::kernels::catalog::discover_sidecar_path(arch)
}

/// Crate-internal wrapper creating an isolated per-invoke working directory (reused by `RunCtx`).
pub(crate) fn create_unique_work_dir_pub(base: &Path) -> io::Result<PathBuf> {
    create_unique_work_dir(base)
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
        match platform::durable::open_nofollow(&tmp_path, &opts).map_err(io::Error::from) {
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
#[allow(clippy::too_many_arguments)]
fn write_invoke_outputs_with_format(
    invoke: &executor_api::Invoke,
    schema: &OutputSchema,
    variant_name: &str,
    prompt: &str,
    width: u32,
    height: u32,
    seed: u64,
    images: &[GeneratedImage],
    format: ImageFormat,
    references: &[crate::media_io::BoundReference],
    extra_doc_fields: &BTreeMap<String, Value>,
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
    let out_width = images.first().map_or(width, |i| i.width);
    let out_height = images.first().map_or(height, |i| i.height);
    doc.insert("model".into(), json!(variant_name));
    doc.insert("prompt".into(), json!(prompt));
    doc.insert("width".into(), json!(out_width));
    doc.insert("height".into(), json!(out_height));
    doc.insert("seed".into(), json!(seed));
    if !references.is_empty() {
        let bound: Vec<Value> = references
            .iter()
            .map(|r| json!({"digest": r.digest, "role": r.role.as_str()}))
            .collect();
        doc.insert("references".into(), Value::Array(bound));
    }
    for (k, v) in extra_doc_fields {
        doc.insert(k.clone(), v.clone());
    }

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

/// Probe the target GPU device and sidecar/metallib path for a unified [`ModelPlugin`] invoke.
#[allow(unused_variables)]
fn probe_plugin_device(
    loaded: &LoadedConstruction,
    devices: &str,
    target_arch: SmArch,
    target_arch_explicit: bool,
    sidecar_override: Option<&Path>,
) -> std::result::Result<(i32, PathBuf), InvokeError> {
    #[cfg(feature = "cuda")]
    {
        probe_cuda_runtime_ready(
            loaded,
            devices,
            target_arch,
            target_arch_explicit,
            sidecar_override,
        )
    }
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        if matches!(loaded.family(), "flux2" | "sdxl" | "llm") {
            Ok(probe_metal_runtime_ready(sidecar_override))
        } else {
            Err(unsupported_on_metal_err(loaded.family()))
        }
    }
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    {
        Err(InvokeError::CudaUnavailable(format!(
            "cozy-runtime was compiled without `--features cuda`; rebuild with `--features cuda` on a GPU host to execute {}",
            loaded.variant_name(),
        )))
    }
}

/// Unified host spool writer for [`AppOutputs`] returned by Strassen v1 [`ModelPlugin`]s.
fn write_plugin_spool_outputs(
    invoke: &executor_api::Invoke,
    schema: &OutputSchema,
    variant_name: &str,
    out: &AppOutputs,
) -> io::Result<(ResultRef, Vec<Output>)> {
    match out {
        AppOutputs::SingleImage {
            bytes,
            media_type,
            width,
            height,
            has_alpha,
            extra_doc_fields,
            ..
        } => {
            validate_spool_dir(&invoke.spool)?;
            let size_bytes = bytes.len() as u64;
            if invoke.max_output_bytes > 0 && size_bytes > invoke.max_output_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "output bytes ({size_bytes}) exceed max_output_bytes ({})",
                        invoke.max_output_bytes
                    ),
                ));
            }
            let asset_ref = format!("attempt:{}/image/0", invoke.request_id);
            write_spool_file_checked(&invoke.spool.join("image-0"), bytes)?;
            let digest = format!("sha256:{}", hex_digest(bytes));
            let outputs = vec![Output {
                output_id: "image".into(),
                asset_ref: asset_ref.clone(),
                kind: "image".into(),
                media_type: (*media_type).into(),
                size_bytes: Some(size_bytes),
            }];
            let mut doc = serde_json::Map::new();
            doc.insert(
                "image".into(),
                json!({
                    "asset_ref": asset_ref,
                    "kind": "image",
                    "media_type": media_type,
                    "width": width,
                    "height": height,
                    "has_alpha": has_alpha,
                    "digest": digest,
                    "length": size_bytes,
                }),
            );
            doc.insert("model".into(), json!(variant_name));
            doc.insert("width".into(), json!(width));
            doc.insert("height".into(), json!(height));
            doc.insert("has_alpha".into(), json!(has_alpha));
            for (k, v) in extra_doc_fields {
                doc.insert(k.clone(), v.clone());
            }
            let doc_bytes = serde_json::to_vec(&Value::Object(doc))
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            write_spool_file_checked(&invoke.spool.join(RESULT_DOCUMENT), &doc_bytes)?;
            let result_ref = ResultRef {
                digest: format!("sha256:{}", hex_digest(&doc_bytes)),
                length: doc_bytes.len() as u64,
            };
            Ok((result_ref, outputs))
        }
        AppOutputs::ImageCollection {
            images,
            media_type,
            extra_doc_fields,
            ..
        } => {
            validate_spool_dir(&invoke.spool)?;
            let mut total_bytes = 0u64;
            let mut outputs = Vec::with_capacity(images.len());
            let mut asset_objects = Vec::with_capacity(images.len());
            for (idx, item) in images.iter().enumerate() {
                let size_bytes = item.bytes.len() as u64;
                total_bytes = total_bytes.saturating_add(size_bytes);
                if invoke.max_output_bytes > 0 && total_bytes > invoke.max_output_bytes {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "Output image bytes ({total_bytes}) exceed the maximum allowed size ({} bytes).",
                            invoke.max_output_bytes
                        ),
                    ));
                }
                let asset_ref = format!("attempt:{}/image/{idx}", invoke.request_id);
                write_spool_file_checked(&invoke.spool.join(format!("image-{idx}")), &item.bytes)?;
                let digest = format!("sha256:{}", hex_digest(&item.bytes));
                outputs.push(Output {
                    output_id: format!("images[{idx}]"),
                    asset_ref: asset_ref.clone(),
                    kind: "image".into(),
                    media_type: (*media_type).into(),
                    size_bytes: Some(size_bytes),
                });
                let mut item_doc = serde_json::Map::new();
                item_doc.insert("asset_ref".into(), json!(asset_ref));
                item_doc.insert("kind".into(), json!("image"));
                item_doc.insert("media_type".into(), json!(media_type));
                item_doc.insert("width".into(), json!(item.width));
                item_doc.insert("height".into(), json!(item.height));
                item_doc.insert("digest".into(), json!(digest));
                item_doc.insert("length".into(), json!(size_bytes));
                for (k, v) in &item.extra_fields {
                    item_doc.insert(k.clone(), v.clone());
                }
                asset_objects.push(Value::Object(item_doc));
            }
            let mut doc = serde_json::Map::new();
            doc.insert("images".into(), Value::Array(asset_objects));
            doc.insert("model".into(), json!(variant_name));
            for (k, v) in extra_doc_fields {
                doc.insert(k.clone(), v.clone());
            }
            let doc_bytes = serde_json::to_vec(&Value::Object(doc))
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            write_spool_file_checked(&invoke.spool.join(RESULT_DOCUMENT), &doc_bytes)?;
            let result_ref = ResultRef {
                digest: format!("sha256:{}", hex_digest(&doc_bytes)),
                length: doc_bytes.len() as u64,
            };
            Ok((result_ref, outputs))
        }
        AppOutputs::GeneratedImages {
            images,
            format,
            prompt,
            width,
            height,
            seed,
            references,
            extra_doc_fields,
            ..
        } => {
            write_invoke_outputs_with_format(
                invoke,
                schema,
                variant_name,
                prompt,
                *width,
                *height,
                *seed,
                images,
                *format,
                references,
                extra_doc_fields,
            )
        }
        AppOutputs::Video {
            bytes,
            media_type,
            width,
            height,
            model_override,
            video_fields,
            sidecars,
            extra_doc_fields,
            ..
        } => {
            validate_spool_dir(&invoke.spool)?;
            let video_size_bytes = bytes.len() as u64;
            let total_bytes = sidecars
                .iter()
                .fold(video_size_bytes, |acc, s| acc.saturating_add(s.bytes.len() as u64));
            if invoke.max_output_bytes > 0 && total_bytes > invoke.max_output_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "output bytes ({total_bytes}) exceed max_output_bytes ({})",
                        invoke.max_output_bytes
                    ),
                ));
            }
            let asset_ref = format!("attempt:{}/video/0", invoke.request_id);
            write_spool_file_checked(&invoke.spool.join("video-0"), bytes)?;
            let digest = format!("sha256:{}", hex_digest(bytes));
            let mut outputs = Vec::with_capacity(1 + sidecars.len());
            outputs.push(Output {
                output_id: "video".into(),
                asset_ref: asset_ref.clone(),
                kind: "video".into(),
                media_type: (*media_type).into(),
                size_bytes: Some(video_size_bytes),
            });
            let mut video_obj = serde_json::Map::new();
            video_obj.insert("asset_ref".into(), json!(asset_ref));
            video_obj.insert("kind".into(), json!("video"));
            video_obj.insert("media_type".into(), json!(media_type));
            video_obj.insert("width".into(), json!(width));
            video_obj.insert("height".into(), json!(height));
            video_obj.insert("digest".into(), json!(digest));
            video_obj.insert("length".into(), json!(video_size_bytes));
            for (k, v) in video_fields {
                video_obj.insert(k.clone(), v.clone());
            }
            let mut doc = serde_json::Map::new();
            doc.insert("video".into(), Value::Object(video_obj));
            for sidecar in sidecars {
                let sc_size = sidecar.bytes.len() as u64;
                let sc_ref = format!(
                    "attempt:{}/{}/{}",
                    invoke.request_id, sidecar.kind, sidecar.ref_name
                );
                write_spool_file_checked(
                    &invoke.spool.join(&sidecar.spool_filename),
                    &sidecar.bytes,
                )?;
                let sc_digest = format!("sha256:{}", hex_digest(&sidecar.bytes));
                outputs.push(Output {
                    output_id: sidecar.output_id.clone(),
                    asset_ref: sc_ref.clone(),
                    kind: sidecar.kind.clone(),
                    media_type: sidecar.media_type.clone(),
                    size_bytes: Some(sc_size),
                });
                let mut sc_doc = serde_json::Map::new();
                sc_doc.insert("asset_ref".into(), json!(sc_ref));
                sc_doc.insert("kind".into(), json!(sidecar.kind));
                sc_doc.insert("media_type".into(), json!(sidecar.media_type));
                sc_doc.insert("digest".into(), json!(sc_digest));
                sc_doc.insert("length".into(), json!(sc_size));
                for (k, v) in &sidecar.extra_fields {
                    sc_doc.insert(k.clone(), v.clone());
                }
                doc.insert(sidecar.output_id.clone(), Value::Object(sc_doc));
            }
            doc.insert(
                "model".into(),
                json!(model_override.as_deref().unwrap_or(variant_name)),
            );
            for (k, v) in extra_doc_fields {
                doc.insert(k.clone(), v.clone());
            }
            let doc_bytes = serde_json::to_vec(&Value::Object(doc))
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            write_spool_file_checked(&invoke.spool.join(RESULT_DOCUMENT), &doc_bytes)?;
            let result_ref = ResultRef {
                digest: format!("sha256:{}", hex_digest(&doc_bytes)),
                length: doc_bytes.len() as u64,
            };
            Ok((result_ref, outputs))
        }
        AppOutputs::Text { text, extra_doc_fields, .. } => {
            write_text_spool_doc(&invoke.spool, "text", json!(text), extra_doc_fields)
        }
        AppOutputs::TextBatch { texts, extra_doc_fields, .. } => {
            write_text_spool_doc(&invoke.spool, "texts", json!(texts), extra_doc_fields)
        }
        AppOutputs::Cancelled { .. } => Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "cannot spool cancelled plugin output",
        )),
        AppOutputs::FollowerCompleted { .. } => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "cannot spool Option B follower rank output",
        )),
    }
}

fn resolve_invoke_comm_key(invoke: &executor_api::Invoke) -> u64 {
    invoke
        .nccl_bootstrap
        .as_ref()
        .map(executor_api::NcclBootstrap::effective_comm_id)
        .filter(|&k| k != 0)
        .or_else(|| (invoke.group_generation != 0).then_some(invoke.group_generation))
        .unwrap_or(0)
}

fn typed_invoke_refusal(request_id: String, code: &str, message: String, t0: Instant) -> Frame {
    Frame {
        reply: "invoke".into(),
        ok: true,
        request_id,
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
    }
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
    let map = registry.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(f) = map.get(request_id) {
        f.store(true, Ordering::Release);
    }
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

/// RAII lease removing `request_id` from the cancel registry when the invoke finishes, returns
/// early, or unwinds (`cr-358`, `cl-1385`).
struct CancelFlagGuard {
    registry: Arc<Mutex<BTreeMap<String, Arc<AtomicBool>>>>,
    request_id: String,
}

impl CancelFlagGuard {
    fn new(registry: Arc<Mutex<BTreeMap<String, Arc<AtomicBool>>>>, request_id: String) -> Self {
        Self {
            registry,
            request_id,
        }
    }
}

impl Drop for CancelFlagGuard {
    fn drop(&mut self) {
        clear_cancel_flag(&self.registry, &self.request_id);
    }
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

/// Cached per-GPU UUID lookup delegating to `gpu_residency::query_physical_gpu_uuid` (queried
/// lazily via `cuDeviceGetUuid` without touching primary CUDA contexts; falls back to `gpu-{dev}`
/// on non-CUDA builds, `cr-396` UL-13).
fn cached_gpu_uuid(dev: i32) -> String {
    query_physical_gpu_uuid(dev).unwrap_or_else(|| format!("gpu-{dev}"))
}

fn write_text_spool_doc(
    spool: &Path,
    key: &str,
    val: Value,
    extra_doc_fields: &BTreeMap<String, Value>,
) -> io::Result<(ResultRef, Vec<Output>)> {
    validate_spool_dir(spool)?;
    let mut doc = serde_json::Map::new();
    doc.insert(key.into(), val);
    for (k, v) in extra_doc_fields {
        if k != "response_kind" { doc.insert(k.clone(), v.clone()); }
    }
    let doc_bytes = serde_json::to_vec(&Value::Object(doc))
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    write_spool_file_checked(&spool.join(RESULT_DOCUMENT), &doc_bytes)?;
    Ok((ResultRef { digest: format!("sha256:{}", hex_digest(&doc_bytes)), length: doc_bytes.len() as u64 }, Vec::new()))
}

fn is_llm_application(app: &str) -> bool {
    let t = app.trim();
    if t.is_empty() { return false; }
    if let Some(b) = api::builtins::find_by_application(t) { return b.runtime == api::builtins::BuiltinRuntime::Llm; }
    let lc = t.to_ascii_lowercase();
    lc == "llm:app" || ["qwen3:", "qwen3_5:", "qwen3_6:", "qwen4:", "gemma4:"].iter().any(|p| lc.starts_with(p))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum OnReleaseLlmAction {
    FullUnloadAll,
    UnloadUnshared(Vec<String>),
    None,
}

/// Decide how `ExecutorSession::on_release` should unload idle `cozy-llama` TE residency
/// (`cl-1443`):
/// - When no GPU-resident constructions remain (even if `HostRam`/`Cold` siblings stay in
///   `self.constructions`), or when no remaining GPU construction uses a text encoder at all
///   (e.g., `ltx-2.5` released while `birefnet` stays on GPU), unload `"*"` + run residual check.
/// - Otherwise unload only the removed TE keys not shared by any remaining **GPU-resident**
///   construction.
fn plan_on_release_llm_cleanup(
    has_active_gpu_construction: bool,
    removed_tes: &[String],
    active_gpu_tes: &[String],
) -> OnReleaseLlmAction {
    if !has_active_gpu_construction {
        return OnReleaseLlmAction::FullUnloadAll;
    }
    if removed_tes.is_empty() {
        return OnReleaseLlmAction::None;
    }
    if active_gpu_tes.is_empty() {
        return OnReleaseLlmAction::FullUnloadAll;
    }
    let unshared: Vec<String> = removed_tes
        .iter()
        .filter(|te| !active_gpu_tes.iter().any(|active| active == *te))
        .cloned()
        .collect();
    if unshared.is_empty() {
        OnReleaseLlmAction::None
    } else {
        OnReleaseLlmAction::UnloadUnshared(unshared)
    }
}

/// Compute disjoint `(varena_reclaimable_bytes, varena_pinned_bytes)` reported to
/// `Engine::NodeScheduler` (`cl-1443`).
///
/// - When `quiescent == true` (between invokes), `Command::Release` drops both streamed and
///   pinned model weights plus the idle `cozy-llama` TE sidecar, so all of `weight_resident_bytes`
///   plus `idle_llm_sidecar_bytes` are reported as reclaimable and `varena_pinned_bytes` is `0`
///   (keeping the two buckets strictly disjoint for `vram_shortfall_on_gpu` under `--vram-cap`).
/// - Mid-invoke (`quiescent == false`, including Tier-2 yield/restore), `idle_llm_sidecar_bytes`
///   is NEVER added because standalone borrowers cannot trigger `Command::Release` on an active
///   permanent worker, and `pinned_bytes` remains excluded from reclaimable VRAM.
#[cfg(any(test, feature = "cuda"))]
fn compute_reported_reclaimable_and_pinned_vram(
    weight_resident_bytes: u64,
    pinned_bytes: u64,
    idle_llm_sidecar_bytes: u64,
    quiescent: bool,
) -> (u64, u64) {
    if quiescent {
        (weight_resident_bytes.saturating_add(idle_llm_sidecar_bytes), 0)
    } else {
        (weight_resident_bytes.saturating_sub(pinned_bytes), pinned_bytes)
    }
}

fn build_residency_report_frame(
    worker_state: &WorkerState,
    primary_dev: i32,
    resident_models: Vec<ResidentModel>,
    quiescent: bool,
) -> Frame {
    #[cfg(feature = "cuda")]
    let (nvml_free_bytes, varena_reclaimable_bytes, varena_pinned_bytes) = {
        let stats = varena::device_stats(primary_dev);
        let free = varena::query_nvml_free_bytes(primary_dev)
            .or_else(|| stats.as_ref().map(|st| st.free_bytes as u64))
            .unwrap_or(0);
        let (weight_res, pin) = stats.map_or((0, 0), |st| {
            (st.weight_resident_bytes as u64, st.pinned_bytes as u64)
        });
        let llm_idle = if quiescent {
            worker_state
                .llm_client_for_gpu(primary_dev)
                .idle_reclaimable_vram_bytes(|pid| varena::nvml_process_used_bytes(primary_dev, pid))
        } else {
            0
        };
        let (rec, rep_pin) =
            compute_reported_reclaimable_and_pinned_vram(weight_res, pin, llm_idle, quiescent);
        (free, rec, rep_pin)
    };
    #[cfg(not(feature = "cuda"))]
    let (nvml_free_bytes, varena_reclaimable_bytes, varena_pinned_bytes) = {
        let _ = quiescent;
        (0u64, 0u64, 0u64)
    };
    let (gpu, inc) = (worker_state.gpu_uuid(), worker_state.worker_incarnation());
    Frame {
        event: Some(Event::ResidencyReport),
        gpu_residency: vec![executor_api::GpuResidency {
            gpu: gpu.clone(), local_ordinal: u32::try_from(primary_dev).unwrap_or(0), worker_incarnation: inc,
            nvml_free_bytes, varena_reclaimable_bytes, varena_pinned_bytes,
            nccl_comm_bytes: worker_state.total_nccl_comm_bytes(),
            host_ram_used_bytes: varena::global_pinned_host_budget().used_bytes() as u64,
            resident_models,
        }],
        hello: Hello { gpu_uuid: gpu.0, worker_incarnation: inc, ..Hello::default() },
        ..Frame::default()
    }
}

#[derive(Default)]
struct BufferedFrameSink { frames: Mutex<Vec<Value>> }
impl FrameSink for BufferedFrameSink {
    fn send_frame(&self, value: &Value) -> io::Result<()> {
        self.frames.lock().unwrap_or_else(|e| e.into_inner()).push(value.clone());
        Ok(())
    }
}
impl BufferedFrameSink {
    fn flush_to<W: Write + ?Sized>(&self, writer: &mut W) -> io::Result<bool> {
        let frames = std::mem::take(&mut *self.frames.lock().unwrap_or_else(|e| e.into_inner()));
        let mut saw_residency = false;
        for val in frames {
            saw_residency |= val.get("event").and_then(Value::as_str) == Some("residency_report");
            write_frame(&mut *writer, &val)?;
        }
        Ok(saw_residency)
    }
}

#[derive(Clone)]
struct ActiveYieldEntry {
    gate: Arc<strassen::yield_gate::StepYieldGate>,
    active_comm_key: u64,
    warm_runner: Option<Arc<ConstructionWarmCache>>,
    local_device: i32,
}

fn drain_rank_streams_for_suspend(
    worker_state: &WorkerState,
    active_comm_key: u64,
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(unused_variables))]
    warm_runner: Option<&Arc<ConstructionWarmCache>>,
) -> std::result::Result<(), String> {
    if active_comm_key != 0 {
        let Some(pg) = worker_state.process_group_for(active_comm_key) else {
            return Err(format!("nccl_comm_missing: comm_key={active_comm_key}"));
        };
        if pg.is_poisoned() { return Err(format!("nccl_comm_poisoned: comm_key={active_comm_key}")); }
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    if let Some(cache) = warm_runner {
        for engine in cache.resident_engines() {
            engine.make_current().map_err(|e| format!("bind_context_failed: {e}"))?;
            engine.sync_compute().map_err(|e| format!("sync_compute_failed: {e}"))?;
            engine.sync_copy().map_err(|e| format!("sync_copy_failed: {e}"))?;
        }
    }
    Ok(())
}

/// Out-of-band Option B 8-step cross-process gang preemption coordinator shared between the IPC
/// reader thread and active `on_invoke` calls (`cl-1445`, Owner decision D2 2026-12-18).
#[derive(Default)]
pub(crate) struct ActiveYieldRegistry {
    entries: Mutex<BTreeMap<String, ActiveYieldEntry>>,
}

thread_local! {
    /// Thread-local active [`StepYieldGate`] bound by [`ActiveYieldGuard`] during `on_invoke`.
    static LANE_ACTIVE_YIELD_GATE: std::cell::RefCell<
        Option<(String, Arc<strassen::yield_gate::StepYieldGate>)>,
    > = const { std::cell::RefCell::new(None) };
}

/// Look up the active [`strassen::yield_gate::StepYieldGate`] for the current in-flight
/// `request_id` (`cl-1445`).
pub(crate) fn active_yield_gate(
    request_id: &str,
) -> Option<Arc<strassen::yield_gate::StepYieldGate>> {
    if request_id.is_empty() {
        return None;
    }
    LANE_ACTIVE_YIELD_GATE.with(|slot| {
        slot.borrow()
            .as_ref()
            .filter(|(id, _)| id == request_id)
            .map(|(_, gate)| Arc::clone(gate))
    })
}

impl ActiveYieldRegistry {
    fn register(&self, request_id: &str, active_comm_key: u64, warm_runner: Option<Arc<ConstructionWarmCache>>, local_device: i32) -> Arc<strassen::yield_gate::StepYieldGate> {
        let gate = strassen::yield_gate::StepYieldGate::new_arc();
        let mut map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(
            request_id.to_owned(),
            ActiveYieldEntry { gate: Arc::clone(&gate), active_comm_key, warm_runner, local_device },
        );
        gate
    }

    fn unregister(&self, request_id: &str) {
        let removed = self
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(request_id);
        if let Some(entry) = removed {
            entry.gate.cancel();
        }
    }

    fn entry_for(&self, request_id: &str) -> Option<ActiveYieldEntry> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).get(request_id).cloned()
    }

    fn gate_for(&self, request_id: &str) -> Option<Arc<strassen::yield_gate::StepYieldGate>> {
        self.entry_for(request_id).map(|e| e.gate)
    }

    fn emit_frame(sink: Option<&Arc<dyn FrameSink>>, frame: &Frame) {
        let Some(sink) = sink else {
            return;
        };
        if let Ok(val) = serde_json::to_value(frame) {
            let _ = sink.send_frame(&val);
        }
    }

    fn worker_hello(worker_state: &WorkerState) -> executor_api::Hello {
        executor_api::Hello {
            gpu_uuid: worker_state.gpu_uuid().0,
            worker_incarnation: worker_state.worker_incarnation(),
            ..executor_api::Hello::default()
        }
    }
    fn emit_not_yieldable(sink: &Arc<dyn FrameSink>, request_id: String, stamp: executor_api::GangControlStamp, lending_gpu: executor_api::PhysicalGpuId, reason: impl Into<String>, eta_ms: u64, ws: &WorkerState) {
        Self::emit_frame(Some(sink), &Frame {
            event: Some(Event::AckNotYieldable), request_id, stamp: Some(stamp), lending_gpu: Some(lending_gpu),
            not_yieldable_reason: reason.into(), eta_ms: Some(eta_ms), hello: Self::worker_hello(ws), ..Frame::default()
        });
    }
    fn emit_restored(sink: &Arc<dyn FrameSink>, request_id: String, stamp: executor_api::GangControlStamp, lending_gpu: executor_api::PhysicalGpuId, ok: bool, detail: impl Into<String>, ws: &WorkerState) {
        Self::emit_frame(Some(sink), &Frame {
            event: Some(Event::LenderRestored), request_id, stamp: Some(stamp), lending_gpu: Some(lending_gpu),
            restore_ok: Some(ok), registration_valid: Some(ok), detail: detail.into(), hello: Self::worker_hello(ws), ..Frame::default()
        });
    }
    fn emit_residency_to_sink(ws: &WorkerState, local_device: i32, sink: &Arc<dyn FrameSink>) {
        let mut models = Vec::new();
        for ctx in ws.vram_authority().device_contexts() {
            let Ok(gpu) = u32::try_from(ctx.gpu_id()) else { continue };
            for rec in ctx.models() {
                let tier = match rec.residency { ModelResidencyTier::Gpu => ResidencyTier::Gpu, ModelResidencyTier::HostRam => ResidencyTier::Ram, ModelResidencyTier::Cold => ResidencyTier::Cold };
                models.push(ResidentModel { construction: rec.name, gpu, tier, ..ResidentModel::default() });
            }
        }
        Self::emit_frame(Some(sink), &build_residency_report_frame(ws, local_device, models, false));
    }

    /// Step 1/2 (`cl-1445`): stop this rank at its next step boundary, drain active CUDA/NCCL
    /// streams so `collectives_drained: true` is truthful, and emit `GangStepStopped` or `AckNotYieldable`.
    pub(crate) fn suspend_gang(&self, cmd: executor_api::SuspendGang, ws: Arc<WorkerState>, sink: Option<Arc<dyn FrameSink>>) {
        let Some(sink) = sink else { return };
        if cmd.stamp.worker_incarnation > 0 && cmd.stamp.worker_incarnation != ws.worker_incarnation() {
            Self::emit_not_yieldable(&sink, cmd.request_id, cmd.stamp, cmd.lending_gpu, "stale_worker_incarnation", 0, &ws);
            return;
        }
        let Some(entry) = self.entry_for(&cmd.request_id) else {
            Self::emit_not_yieldable(&sink, cmd.request_id, cmd.stamp, cmd.lending_gpu, "no_active_yield_gate", 0, &ws);
            return;
        };
        let (s2, ws2, req2, st2, gpu2) = (Arc::clone(&sink), Arc::clone(&ws), cmd.request_id.clone(), cmd.stamp.clone(), cmd.lending_gpu.clone());
        if let Err(err) = std::thread::Builder::new().name("cozy-suspend-gang".into()).spawn(move || {
            match entry.gate.request_cross_process_suspend(cmd.stamp.pause_epoch, cmd.is_lender) {
                strassen::yield_gate::CrossProcessStopOutcome::Stopped { step_idx } => {
                    if let Err(reason) = drain_rank_streams_for_suspend(&ws, entry.active_comm_key, entry.warm_runner.as_ref()) {
                        entry.gate.cancel();
                        Self::emit_not_yieldable(&sink, cmd.request_id, cmd.stamp, cmd.lending_gpu, reason, 0, &ws);
                        return;
                    }
                    Self::emit_frame(Some(&sink), &Frame {
                        event: Some(Event::GangStepStopped), request_id: cmd.request_id, stamp: Some(cmd.stamp),
                        lending_gpu: Some(cmd.lending_gpu), step_idx: Some(step_idx as u64), collectives_drained: true,
                        hello: Self::worker_hello(&ws), ..Frame::default()
                    });
                }
                strassen::yield_gate::CrossProcessStopOutcome::NotYieldable { reason, eta_ms } =>
                    Self::emit_not_yieldable(&sink, cmd.request_id, cmd.stamp, cmd.lending_gpu, reason, eta_ms, &ws),
                strassen::yield_gate::CrossProcessStopOutcome::Completed | strassen::yield_gate::CrossProcessStopOutcome::Cancelled =>
                    Self::emit_not_yieldable(&sink, cmd.request_id, cmd.stamp, cmd.lending_gpu, "completed_or_cancelled", 0, &ws),
            }
        }) { Self::emit_not_yieldable(&s2, req2, st2, gpu2, format!("spawn_failed: {err}"), 1_000, &ws2); }
    }

    /// Step 3 (`cl-1445`): unmap lender VMM weights and emit `AckYielded` + fresh `ResidencyReport`
    /// (or `AckNotYieldable` on every non-yielded path so every control command gets a reply).
    pub(crate) fn yield_lender_vram(&self, cmd: executor_api::YieldLenderVram, ws: Arc<WorkerState>, sink: Option<Arc<dyn FrameSink>>) {
        let Some(sink) = sink else { return };
        if cmd.stamp.worker_incarnation > 0 && cmd.stamp.worker_incarnation != ws.worker_incarnation() {
            Self::emit_not_yieldable(&sink, cmd.request_id, cmd.stamp, cmd.lending_gpu, "stale_worker_incarnation", 0, &ws);
            return;
        }
        let Some(entry) = self.entry_for(&cmd.request_id) else {
            Self::emit_not_yieldable(&sink, cmd.request_id, cmd.stamp, cmd.lending_gpu, "no_active_yield_gate", 0, &ws);
            return;
        };
        let (s2, ws2, req2, st2, gpu2) = (Arc::clone(&sink), Arc::clone(&ws), cmd.request_id.clone(), cmd.stamp.clone(), cmd.lending_gpu.clone());
        if let Err(err) = std::thread::Builder::new().name("cozy-yield-lender".into()).spawn(move || {
            match entry.gate.trigger_cross_process_lender_yield(cmd.stamp.pause_epoch) {
                strassen::yield_gate::CrossProcessYieldOutcome::Yielded { step_idx, freed_vram_bytes } => {
                    #[cfg(feature = "cuda")]
                    let live_free = varena::query_nvml_free_bytes(entry.local_device).or_else(|| varena::device_stats(entry.local_device).map(|s| s.free_bytes as u64));
                    #[cfg(not(feature = "cuda"))]
                    let live_free: Option<u64> = None;
                    let post_reclaim_free_bytes = live_free.unwrap_or_else(|| {
                        ws.vram_authority().device(entry.local_device).or_else(|| ws.vram_authority().device(0))
                            .map_or(0, |ctx| ctx.snapshot().accounted_free_vram_bytes)
                    });
                    Self::emit_frame(Some(&sink), &Frame {
                        event: Some(Event::AckYielded), request_id: cmd.request_id, stamp: Some(cmd.stamp),
                        lending_gpu: Some(cmd.lending_gpu), step_idx: Some(step_idx as u64),
                        freed_vram_bytes: Some(freed_vram_bytes), post_reclaim_free_bytes: Some(post_reclaim_free_bytes),
                        hello: Self::worker_hello(&ws), ..Frame::default()
                    });
                    Self::emit_residency_to_sink(&ws, entry.local_device, &sink);
                }
                strassen::yield_gate::CrossProcessYieldOutcome::Failed { error } =>
                    Self::emit_not_yieldable(&sink, cmd.request_id, cmd.stamp, cmd.lending_gpu, error, 1_000, &ws),
                strassen::yield_gate::CrossProcessYieldOutcome::Cancelled =>
                    Self::emit_not_yieldable(&sink, cmd.request_id, cmd.stamp, cmd.lending_gpu, "cancelled", 0, &ws),
            }
        }) { Self::emit_not_yieldable(&s2, req2, st2, gpu2, format!("spawn_failed: {err}"), 1_000, &ws2); }
    }

    /// Step 6 (`cl-1445`): remap lender VMM weights and emit `LenderRestored` + fresh `ResidencyReport`.
    pub(crate) fn restore_lender(&self, cmd: executor_api::RestoreLender, ws: Arc<WorkerState>, sink: Option<Arc<dyn FrameSink>>) {
        let Some(sink) = sink else { return };
        if cmd.stamp.worker_incarnation > 0 && cmd.stamp.worker_incarnation != ws.worker_incarnation() {
            Self::emit_restored(&sink, cmd.request_id, cmd.stamp, cmd.lending_gpu, false, "stale_worker_incarnation", &ws);
            return;
        }
        if let Some(credit_bytes) = cmd.host_ram_credit_bytes {
            ws.set_host_ram_credit_bytes(credit_bytes);
            if credit_bytes == 0 { let _ = strassen::internal::weights::evict_pinned_host_slabs_to_fit_excluding_any(usize::MAX, &[]); }
        }
        let Some(entry) = self.entry_for(&cmd.request_id) else {
            Self::emit_restored(&sink, cmd.request_id, cmd.stamp, cmd.lending_gpu, false, "no_active_yield_gate", &ws);
            return;
        };
        let (s2, ws2, req2, st2, gpu2) = (Arc::clone(&sink), Arc::clone(&ws), cmd.request_id.clone(), cmd.stamp.clone(), cmd.lending_gpu.clone());
        if let Err(err) = std::thread::Builder::new().name("cozy-restore-lender".into()).spawn(move || {
            let (ok, detail) = match entry.gate.trigger_cross_process_lender_restore(cmd.stamp.pause_epoch) {
                strassen::yield_gate::CrossProcessRestoreOutcome::Restored => (true, String::new()),
                strassen::yield_gate::CrossProcessRestoreOutcome::Failed { error } => (false, error),
                strassen::yield_gate::CrossProcessRestoreOutcome::Cancelled => (false, "cancelled".into()),
            };
            Self::emit_restored(&sink, cmd.request_id, cmd.stamp, cmd.lending_gpu, ok, detail, &ws);
            Self::emit_residency_to_sink(&ws, entry.local_device, &sink);
        }) { Self::emit_restored(&s2, req2, st2, gpu2, false, format!("spawn_failed: {err}"), &ws2); }
    }

    /// Step 7 (`cl-1445`): commit `ResumeGang` for `pause_epoch`, wake the worker at
    /// `step_idx + 1`, and emit `Event::GangResumed`.
    pub(crate) fn resume_gang(
        &self,
        cmd: executor_api::ResumeGang,
        worker_state: Arc<WorkerState>,
        sink: Option<Arc<dyn FrameSink>>,
    ) {
        if cmd.stamp.worker_incarnation > 0
            && cmd.stamp.worker_incarnation != worker_state.worker_incarnation()
        {
            return;
        }
        if let Some(gate) = self.gate_for(&cmd.request_id) {
            if gate.commit_cross_process_resume(cmd.stamp.pause_epoch) {
                Self::emit_frame(
                    sink.as_ref(),
                    &Frame {
                        event: Some(Event::GangResumed),
                        request_id: cmd.request_id,
                        stamp: Some(cmd.stamp),
                        step_idx: Some(cmd.step_idx),
                        hello: Self::worker_hello(&worker_state),
                        ..Frame::default()
                    },
                );
            }
        }
    }

    pub(crate) fn cancel(&self, request_id: &str) {
        if let Some(gate) = self.gate_for(request_id) {
            gate.cancel();
        }
    }

    pub(crate) fn cancel_all(&self) {
        let drained: Vec<ActiveYieldEntry> = {
            let mut map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *map).into_values().collect()
        };
        for entry in drained {
            entry.gate.cancel();
        }
    }
}

struct ActiveYieldGuard {
    registry: Arc<ActiveYieldRegistry>,
    request_id: String,
    previous_tls: Option<(String, Arc<strassen::yield_gate::StepYieldGate>)>,
}
impl ActiveYieldGuard {
    fn register(registry: Arc<ActiveYieldRegistry>, request_id: &str, active_comm_key: u64, warm_runner: Option<Arc<ConstructionWarmCache>>, local_device: i32) -> Self {
        let previous_tls = if !request_id.is_empty() {
            let gate = registry.register(request_id, active_comm_key, warm_runner, local_device);
            LANE_ACTIVE_YIELD_GATE.with(|slot| slot.replace(Some((request_id.to_owned(), gate))))
        } else { None };
        Self { registry, request_id: request_id.to_owned(), previous_tls }
    }
}

impl Drop for ActiveYieldGuard {
    fn drop(&mut self) {
        if !self.request_id.is_empty() {
            let prev = self.previous_tls.take();
            LANE_ACTIVE_YIELD_GATE.with(|slot| {
                slot.replace(prev);
            });
            self.registry.unregister(&self.request_id);
        }
    }
}

/// Returns `true` when an `InitNcclComm` failure string indicates a CUDA driver error or
/// poisoned CUDA context requiring worker retirement & respawn (`cr-422`).
fn is_nccl_cuda_error_message(msg: &str) -> bool {
    if is_sticky_cuda_fault(msg) {
        return true;
    }
    let lower = msg.to_ascii_lowercase();
    lower.contains("unhandled cuda error")
        || lower.contains("cuda_context_poisoned")
        || lower.contains("cuda_error_")
        || lower.contains("ncclunhandledcudaerror")
}

/// Shared split-stream IPC reader/writer loop powering both [`serve_stream_split`] and
/// [`serve_stream_split_owned`]. Keeps `Command::Cancel`, `Command::Prewarm`,
/// `Command::AbortNcclComm`, and the 8-step Option B gang preemption commands (`SuspendGang`,
/// `YieldLenderVram`, `RestoreLender`, `ResumeGang`) out-of-band so active invokes never block
/// control frames (`cl-1444`, `cl-1445`).
fn serve_stream_split_impl<R: Read + Send + 'static, W: Write + Send>(
    mut reader: R,
    writer: &mut W,
    session: &mut ExecutorSession,
    demux: Arc<AnswerDemux>,
    yield_sink: Option<Arc<dyn FrameSink>>,
    recv_slab: Option<fn(&R) -> std::result::Result<platform::shm::SharedSlabRo, String>>,
) -> Result<()> {
    enum ReaderMsg {
        Command(Command),
        Reply(Frame),
        CancelCleanup(String),
        DecodeError(String),
        Eof,
        IoError(io::Error),
    }

    let (tx, rx) = mpsc::channel::<ReaderMsg>();
    let cancel_reg = session.cancel_registry();
    let yield_reg = session.yield_registry();
    let prewarm_coord = session.prewarm_coordinator();
    let reader_worker_state = session.worker_state();
    let reader_demux = Arc::clone(&demux);
    let reader_handle = std::thread::Builder::new()
        .name("cozy-runtime-ipc-reader".into())
        .spawn(move || {
            loop {
                match read_frame(&mut reader) {
                    Ok(None) => {
                        cancel_all_active(&cancel_reg);
                        yield_reg.cancel_all();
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
                                prewarm_coord.clear_handover_for_request(&cancel.request_id);
                                yield_reg.cancel(&cancel.request_id);
                                reader_worker_state
                                    .pre_encode_cache()
                                    .cancel_request(&cancel.request_id);
                                if tx.send(ReaderMsg::CancelCleanup(cancel.request_id)).is_err() {
                                    break;
                                }
                            }
                            Ok(Command::Prewarm(prewarm)) => {
                                if !reader_worker_state.is_process_cuda_poisoned() {
                                    prewarm_coord.submit(*prewarm);
                                }
                            }
                            Ok(Command::AbortNcclComm(abort)) => {
                                if abort.worker_incarnation == 0
                                    || abort.worker_incarnation
                                        == reader_worker_state.worker_incarnation()
                                {
                                    let comm_id = abort.effective_comm_id();
                                    let _ = reader_worker_state
                                        .abort_nccl_comm_by_id(comm_id, abort.comm_generation, &abort.reason);
                                    let poison_reason = reader_worker_state
                                        .cuda_poisoned_reason_for(&[0])
                                        .or_else(|| {
                                            reader_worker_state
                                                .is_cuda_poisoned()
                                                .then(|| "CUDA context poisoned".into())
                                        });
                                    if let Some(ref sink) = yield_sink {
                                        let frame = Frame {
                                            event: Some(Event::NcclCommAborted),
                                            comm_id,
                                            comm_generation: abort.comm_generation,
                                            gang_gpus: abort.gang_gpus,
                                            quiescent: poison_reason.is_none(),
                                            poisoned: poison_reason.unwrap_or_default(),
                                            hello: executor_api::Hello {
                                                gpu_uuid: reader_worker_state.gpu_uuid().0,
                                                worker_incarnation: reader_worker_state
                                                    .worker_incarnation(),
                                                ..executor_api::Hello::default()
                                            },
                                            ..Frame::default()
                                        };
                                        if let Ok(val) = serde_json::to_value(&frame) {
                                            let _ = sink.send_frame(&val);
                                        }
                                    }
                                }
                            }
                            Ok(Command::AttachSharedWeightSlab(cmd)) if recv_slab.is_some() => {
                                let inc = reader_worker_state.worker_incarnation();
                                let frame = match (recv_slab.unwrap())(&reader) {
                                    Ok(_) if cmd.worker_incarnation != 0 && cmd.worker_incarnation != inc =>
                                        refusal("attach_shared_weight_slab", "stale_worker_incarnation", &format!("expected {inc}, got {}", cmd.worker_incarnation)),
                                    Ok(slab) if cmd.byte_len != 0 && slab.len() as u64 != cmd.byte_len =>
                                        refusal("attach_shared_weight_slab", "slab_length_mismatch", &format!("{} != {}", slab.len(), cmd.byte_len)),
                                    Ok(slab) => {
                                        reader_worker_state.shared_slabs().attach_slab(cmd.slab_id.clone(), cmd.digest, slab);
                                        Frame { reply: "attach_shared_weight_slab".into(), ok: true, quiescent: true, slab_id: cmd.slab_id, ..Frame::default() }
                                    }
                                    Err(err) => refusal("attach_shared_weight_slab", "slab_recv_failed", &err),
                                };
                                if tx.send(ReaderMsg::Reply(frame)).is_err() { break; }
                            }
                            Ok(Command::SuspendGang(cmd)) => {
                                yield_reg.suspend_gang(
                                    cmd,
                                    Arc::clone(&reader_worker_state),
                                    yield_sink.clone(),
                                );
                            }
                            Ok(Command::YieldLenderVram(cmd)) => {
                                yield_reg.yield_lender_vram(
                                    cmd,
                                    Arc::clone(&reader_worker_state),
                                    yield_sink.clone(),
                                );
                            }
                            Ok(Command::RestoreLender(cmd)) => {
                                yield_reg.restore_lender(
                                    cmd,
                                    Arc::clone(&reader_worker_state),
                                    yield_sink.clone(),
                                );
                            }
                            Ok(Command::ResumeGang(cmd)) => {
                                yield_reg.resume_gang(
                                    cmd,
                                    Arc::clone(&reader_worker_state),
                                    yield_sink.clone(),
                                );
                            }
                            Ok(cmd) => {
                                match &cmd {
                                    Command::PrepareRequest(prep) => {
                                        let _ = acquire_cancel_flag(&cancel_reg, &prep.request_id);
                                        prewarm_coord
                                            .note_handover(&prep.request_id, &prep.construction);
                                    }
                                    Command::Invoke(inv) => {
                                        let _ = acquire_cancel_flag(&cancel_reg, &inv.request_id);
                                        prewarm_coord
                                            .note_handover(&inv.request_id, &inv.construction);
                                    }
                                    _ => {}
                                }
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
                        yield_reg.cancel_all();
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
            ReaderMsg::Reply(frame) => {
                if let Err(err) = write_frame(&mut *writer, &frame) { result = Err(Error::Io(err)); break; }
                let _ = writer.flush();
            }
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
    serve_stream_split_impl(reader, writer, session, demux, None, None)
}

/// Run the `executor-api` frame loop with an owned writer and dedicated IPC reader thread,
/// enabling full-duplex `Request::ModelNeed` read-through fetch-on-miss on every loaded
/// `Checkpoint` (and relayed from companion `cozy-llama`) while keeping `Command::Cancel` and
/// `Command::Prewarm` responsive out-of-band.
pub fn serve_stream_split_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
    reader: R, writer: W, session: &mut ExecutorSession,
) -> Result<()> { serve_stream_split_owned_with_slabs(reader, writer, session, None) }

fn serve_stream_split_owned_with_slabs<R: Read + Send + 'static, W: Write + Send + 'static>(
    reader: R, writer: W, session: &mut ExecutorSession,
    recv_slab: Option<fn(&R) -> std::result::Result<platform::shm::SharedSlabRo, String>>,
) -> Result<()> {
    let mut shared_writer = SharedWriter::new(writer);
    let (answer_tx, answer_rx) = mpsc::channel::<Answer>();
    session.set_answer_receiver(answer_rx);
    let demux = Arc::new(AnswerDemux::new(Some(answer_tx)));
    let ipc_fetcher: Arc<dyn ObjectFetcher> = Arc::new(IpcObjectFetcher::with_cancel_slot(
        shared_writer.frame_sink(),
        Arc::clone(&demux),
        Arc::clone(&session.request_seq),
        session.active_fetcher.cancel_slot(),
    ));
    let stage_memo_ipc = Arc::new(crate::stage_memo::StageMemoIpcTransport::new(
        shared_writer.frame_sink(),
        Arc::clone(&demux),
        Arc::clone(&session.request_seq),
    ));
    session.set_stage_memo_ipc(Some(stage_memo_ipc));
    let _fetcher_guard = session.active_fetcher.scoped(ipc_fetcher);
    let yield_sink = shared_writer.frame_sink();
    let res = serve_stream_split_impl(reader, &mut shared_writer, session, demux, Some(yield_sink), recv_slab);
    session.set_stage_memo_ipc(None);
    res
}

/// Serve `executor-api` commands over an already-connected cross-platform `platform::ipc::LocalStream`
/// (Unix domain socket on Linux/macOS, overlapped Named Pipe on Windows).
pub fn serve_ipc_stream(stream: LocalStream, config: ServerConfig) -> Result<()> {
    let session = ExecutorSession::new(config);
    serve_ipc_stream_with_session(stream, session)
}

/// Serve `executor-api` commands over `stream` using a caller-constructed [`ExecutorSession`]
/// bound to an Option B [`WorkerState`].
pub fn serve_ipc_stream_with_session(
    stream: LocalStream,
    mut session: ExecutorSession,
) -> Result<()> {
    let reader = stream.try_clone()?;
    let shutdown_handle = stream.try_clone().ok();
    let res = serve_stream_split_owned_with_slabs(reader, stream, &mut session, Some(|s: &LocalStream| platform::shm::recv_slab_fd(s).map_err(|e| e.to_string())));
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

/// Returns `true` when a companion slot is a post-denoise decoder/upsampler (e.g. `vae`,
/// `audio_vae`, `vocoder`, `latent_upsampler`) that is NOT simultaneously resident during DiT
/// denoising (`d1-tape-verifier.md` N5).
fn is_post_denoise_companion_slot(slot_name: &str) -> bool {
    let leaf = slot_leaf_name(slot_name)
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_");
    matches!(
        leaf.as_str(),
        "vae"
            | "video_vae"
            | "vae_decoder"
            | "audio_vae"
            | "audio_decoder"
            | "vocoder"
            | "latent_upsampler"
            | "latent_upscaler"
            | "upsampler"
            | "upscaler"
    )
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

#[cfg(test)]
fn is_slot_unbound(invoke: &executor_api::Invoke, slot_name: &str) -> bool {
    invoke.unbound.contains_key(slot_name)
        || invoke.unbound.contains_key(slot_leaf_name(slot_name))
}

#[cfg(test)]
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

#[cfg(test)]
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

/// Open per-invoke `weights: true` checkpoints from an [`AppBinding`] (shared by migrated
/// `ModelPlugin` prompt expanders such as `flux3-klein` and `qwen-image-2`).
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn open_invoke_source_checkpoints_from_binding(
    bind: &AppBinding<'_>,
) -> Result<Vec<(String, Arc<Checkpoint>)>> {
    if bind.invoke_sources.is_empty() {
        return Ok(Vec::new());
    }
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
    for p in bind.slot_store_paths.values().copied().flatten() {
        push_store(p);
    }
    if let Some(inv_store) = bind.invoke_store {
        push_store(inv_store);
    }
    if let Some(root) = bind.store_root {
        push_store(root);
    }
    let mut opened = Vec::new();
    for (param, manifest) in bind.invoke_sources {
        let trimmed = manifest.trim();
        if trimmed.is_empty()
            || bind.is_slot_unbound(param)
            || bind.is_slot_leaf_unbound(slot_leaf_name(param))
            || bind.slots.iter().any(|(k, _)| *k == param.as_str())
            || bind
                .active_slots()
                .any(|(k, _)| slot_leaf_name(k) == slot_leaf_name(param))
        {
            continue;
        }
        if Path::new(trimmed).exists() {
            let mut ck = Checkpoint::folder(Path::new(trimmed), None).map_err(|e| {
                Error::Weights(format!(
                    "invoke source slot {param:?}: failed to open local checkpoint {trimmed:?}: {e}"
                ))
            })?;
            if let Some(f) = bind.object_fetcher.as_ref() {
                ck = ck.with_fetcher(Arc::clone(f));
            }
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
            match open_binding_checkpoint(&binding, param, bind.store_root) {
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
            Some(mut ck) => {
                if let Some(f) = bind.object_fetcher.as_ref() {
                    ck = ck.with_fetcher(Arc::clone(f));
                }
                opened.push((param.clone(), Arc::new(ck)));
            }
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

/// Open any bound per-invoke `weights: true` (`Weights[M]`) checkpoints delivered in
/// `Invoke.sources` (such as `moss-image`'s `edit_lora = chinoll/moss-image-edit@0.1.0`),
/// skipping slots already present in `loaded_slots` or marked unbound in `invoke.unbound`.
#[cfg(test)]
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
        let store = ReadOnlyStore::open(&store_path).map_err(|e| {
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
        let store = ReadOnlyStore::open(store_path).map_err(|e| {
            Error::Weights(format!(
                "{slot_ctx}: failed to open TensorFS store {:?}: {e}",
                store_path.display()
            ))
        })?;
        let raw_id = binding
            .tree
            .as_deref()
            .filter(|t| !t.is_empty())
            .unwrap_or(&binding.snapshot);
        let digest = raw_id.strip_prefix("sha256:").unwrap_or(raw_id);
        if !tensorfs::format::is_digest(digest) {
            return Err(Error::Weights(format!(
                "{slot_ctx}: invalid snapshot sha256 digest {raw_id:?}"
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

fn input_not_staged_invoke_frame(
    request_id: String,
    err: &crate::media_io::StagedInputError,
    t0: Instant,
) -> Frame {
    Frame {
        reply: "invoke".into(),
        ok: true,
        request_id,
        quiescent: true,
        outcome: Some(Outcome {
            terminal: "refused".into(),
            origin: "request".into(),
            code: executor_api::INPUT_NOT_STAGED_CODE.into(),
            message: err.to_string(),
            traceback: String::new(),
        }),
        metrics: Some(Metrics {
            handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
            ..Default::default()
        }),
        ..Frame::default()
    }
}

fn refusal(reply: &str, code: &str, detail: &str) -> Frame {
    Frame {
        reply: reply.into(),
        ok: false,
        quiescent: true,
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
        Binding, Cancel, Command, Frame, Invoke, Json, Load, Map, PrepareRequest, Preview, Release,
        Start,
    };
    use serde_json::json;
    use tensorfs::format::{
        Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, ObjectRef, Tensor,
    };
    use tensorfs::store::Store;

    use super::*;
    use flux_2::Flux2Model;

    fn align_chunk(offset: u64) -> u64 {
        let align = tensorfs::format::ALIGN;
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

    #[test]
    fn declared_checkpoint_binding_refuses_cross_family_weights() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.cozytensors");
        fs::write(&path, build_synthetic_flux2_header_cbor()).unwrap();
        for (application, component, expected_ok) in [
            ("flux_2:app", "transformer", true),
            ("flux_3_klein:app", "transformer", false),
            ("flux_2:app", "vae", false),
            ("flux_3_klein:app", "vae", false),
        ] {
            let mut session = ExecutorSession::new(ServerConfig::default());
            let Command::Start(mut start) = sample_start_command() else { unreachable!() };
            start.application = application.into();
            assert!(session.handle_command(Command::Start(start)).unwrap().ok);
            let Command::Load(mut load) = sample_load_command(&path) else { unreachable!() };
            let binding = &mut load.models[0];
            binding.application = application.into();
            binding.model_parameter_name = "model".into();
            binding.model_binding_path = "generate.models.model".into();
            binding.components = vec![component.into()];
            let reply = session.handle_command(Command::Load(load)).unwrap();
            assert_eq!(reply.ok, expected_ok, "declared {application} {component}, supplied Flux 2 weights");
            assert_eq!(session.constructions.contains_key("c1"), expected_ok);
        }
        // Hunyuan Image 3's Canvas image tool binds only `image.models.full` when turbo is off.
        // Before the fix it fell through to detection, which loaded these FLUX.2 weights.
        let mut session = ExecutorSession::new(ServerConfig::default());
        let Command::Start(mut start) = sample_start_command() else { unreachable!() };
        start.application = "hunyuan_image_3:app".into();
        assert!(session.handle_command(Command::Start(start)).unwrap().ok);
        let Command::Load(mut load) = sample_load_command(&path) else { unreachable!() };
        let binding = &mut load.models[0];
        binding.application = "hunyuan_image_3:app".into();
        binding.model_parameter_name = "full".into();
        binding.model_binding_path = "image.models.full".into();
        binding.components = vec!["model".into()];
        let reply = session.handle_command(Command::Load(load)).unwrap();
        assert!(!reply.ok, "Hunyuan Image 3 `full` accepted FLUX.2 weights");
        assert!(reply.detail.contains("requires component model"), "{}", reply.detail);
        assert!(!session.constructions.contains_key("c1"));
    }

    fn load_declared_fixture(application: &str, specs: &[(&str, &str, &Path)]) -> Frame {
        let mut session = ExecutorSession::new(ServerConfig::default());
        let Command::Start(mut start) = sample_start_command() else { unreachable!() };
        start.application = application.into();
        assert!(session.handle_command(Command::Start(start)).unwrap().ok);
        let Command::Load(mut load) = sample_load_command(specs[0].2) else { unreachable!() };
        load.models = specs.iter().map(|&(path, component, snapshot)| Binding {
            application: application.into(),
            model_parameter_name: path.rsplit('.').next().unwrap().into(),
            model_binding_path: path.into(),
            components: vec![component.into()],
            snapshot: snapshot.to_string_lossy().into_owned(),
            ..Default::default()
        }).collect();
        let reply = session.handle_command(Command::Load(load)).unwrap();
        assert_eq!(reply.ok, session.constructions.contains_key("c1"));
        reply
    }

    #[test]
    fn declared_checkpoint_binding_skips_applied_adapter_before_krea_network() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("krea.cozytensors");
        let edit = dir.path().join("edit.cozytensors");
        fs::write(&model, build_header_cbor_for_dit(&krea_2::Krea2Model::raw())).unwrap();
        // A companion can have a transformer component without being a Krea DiT.
        fs::write(&edit, build_synthetic_flux2_header_cbor()).unwrap();
        let reply = load_declared_fixture("krea_2:app", &[
            ("generate.models.edit", "transformer", &edit),
            ("generate.models.model", "transformer", &model),
        ]);
        assert!(reply.ok, "{}", reply.detail);
    }

    #[test]
    fn declared_checkpoint_binding_never_inspects_a_lone_adapter() {
        let dir = tempfile::tempdir().unwrap();
        let edit = dir.path().join("edit.cozytensors");
        fs::write(&edit, build_synthetic_flux2_header_cbor()).unwrap();
        let reply = load_declared_fixture("krea_2:app", &[
            ("image.models.edit", "transformer", &edit),
        ]);
        assert_eq!(reply.code, "weight_validation_failed", "{}", reply.detail);
    }

    #[test]
    fn declared_checkpoint_binding_prewarm_never_detects_a_companion_as_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("flux.cozytensors");
        fs::write(&path, build_synthetic_flux2_header_cbor()).unwrap();
        for (app, binding_path, resolved) in [
            ("flux_2:app", "generate.models.model", true),
            ("krea_2:app", "image.models.vae", false),
        ] {
            let session = ExecutorSession::new(ServerConfig::default());
            let coord = session.prewarm_coordinator();
            let ctx = coord.ctx.lock().unwrap().clone();
            let prewarm = executor_api::Prewarm {
                construction: "probe".into(),
                models: vec![Binding {
                    application: app.into(),
                    model_binding_path: binding_path.into(),
                    snapshot: path.to_string_lossy().into_owned(),
                    ..Binding::default()
                }],
                level: executor_api::Level::Ram,
                ..Default::default()
            };
            coord.run_prewarm(0, prewarm, ctx, Arc::new(AtomicBool::new(false)));
            assert_eq!(coord.is_resolved("probe"), resolved, "{binding_path}");
        }
    }

    #[test]
    fn declared_checkpoint_binding_checks_promoted_moss_models() {
        let dir = tempfile::tempdir().unwrap();
        let foreign = dir.path().join("flux.cozytensors");
        fs::write(&foreign, build_synthetic_flux2_header_cbor()).unwrap();
        for path in ["generate.models.model", "image.models.model"] {
            let reply = load_declared_fixture("moss_image:app", &[(path, "transformer", &foreign)]);
            assert_eq!(reply.code, "weight_validation_failed", "{path}: {}", reply.detail);
        }
    }

    #[test]
    fn declared_checkpoint_binding_checks_both_populated_klein_variants() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base.cozytensors");
        let turbo = dir.path().join("turbo.cozytensors");
        let foreign = dir.path().join("flux.cozytensors");
        fs::write(&base, build_header_cbor_for_dit(&flux_3_klein::Flux3KleinModel::base())).unwrap();
        fs::write(&turbo, build_header_cbor_for_dit(&flux_3_klein::Flux3KleinModel::distilled())).unwrap();
        fs::write(&foreign, build_synthetic_flux2_header_cbor()).unwrap();
        for (name, first, second) in [("full", &base, &turbo), ("model", &turbo, &base)] {
            let paths = if name == "full" { ["image.models.full", "image.models.model"] }
                else { ["image.models.model", "image.models.full"] };
            let load = |other: &Path| load_declared_fixture("flux_3_klein:app", &[
                (paths[0], "transformer", first), (paths[1], "transformer", other),
            ]);
            let positive = load(second);
            assert!(positive.ok, "{}", positive.detail);
            let invalid = load(&foreign);
            assert_eq!(invalid.code, "weight_validation_failed", "{name}: {}", invalid.detail);
        }
    }

    fn sample_start_command() -> Command {
        Command::Start(Start {
            devices: "cuda:0".into(),
            application: "flux-2".into(),
            package_interface: Default::default(),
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
                snapshot: header_path.to_string_lossy().into_owned(),
                ..Default::default()
            }],
            attention_pin: String::new(),
            store_leases: Vec::new(),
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

    #[test]
    fn executor_api_full_lifecycle_round_trip_with_real_cozytensors_header() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("model.cozytensors");
        std::fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        // Also exercise offline `inspect_checkpoint` on the real on-disk `.cozytensors` file!
        let report = crate::plugin_host::inspect_checkpoint(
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
        assert_eq!(report.selected_attention_kernel, "attention_cudnn");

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
                project_scope: None,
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

        let all_frames = round_trip_commands(commands, ServerConfig::default());
        // Load, Map, and Invoke each emit an authoritative Event::ResidencyReport before replying.
        assert_eq!(
            all_frames.iter().filter(|f| f.event == Some(Event::ResidencyReport)).count(),
            3
        );
        let replies: Vec<Frame> = all_frames.into_iter().filter(|f| f.event.is_none()).collect();
        // Hello, Start, Load, Map, PrepareRequest, Invoke reply (Cancel, Preview, Release are OOB).
        assert_eq!(replies.len(), 6);
        assert_eq!(replies[0].reply, "hello");
        assert!(replies[0].ok);
        // cr-356: hello advertises previews only when frames are actually emitted.
        assert_eq!(replies[0].hello.previews, 0);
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
            ..ServerConfig::default()
        };
        let commands = vec![
            Command::Hello,
            Command::Start(Start {
                devices: "cuda:0".into(),
                application: "flux-2".into(),
                package_interface: iface_path,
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
                project_scope: None,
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
                project_scope: None,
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

        let frames: Vec<Frame> = round_trip_commands(commands, cfg)
            .into_iter()
            .filter(|f| f.event.is_none())
            .collect();
        assert_eq!(frames[3].reply, "prepare_request");
        assert!(!frames[3].ok);
        assert_eq!(frames[3].code, "invalid_request");
        assert_eq!(frames[4].reply, "prepare_request");
        assert!(frames[4].ok, "num_images=1 must pass single-image schema");

        let invoke_reply = frames.last().unwrap();
        assert_eq!(invoke_reply.reply, "invoke");
        assert!(invoke_reply.ok);
        assert_eq!(invoke_reply.max_output_bytes, None);
        // Without a compiled CUDA/Metal backend, invoke reaches GPU dispatch and refuses loudly
        // with `cuda_kernels_unavailable` (not `invalid_request`).
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        assert_eq!(
            invoke_reply.outcome.as_ref().map(|o| o.code.as_str()),
            Some("cuda_kernels_unavailable")
        );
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
        let store = Store::shared(dir.path().join("store")).unwrap();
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
            ..ServerConfig::default()
        });
        assert!(session.handle_command(Command::Hello).unwrap().ok);
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "cuda:0".into(),
                    application: "minimax-h3".into(),
                    package_interface: Default::default(),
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
                    snapshot: h3_path.to_string_lossy().into_owned(),
                    store: String::new(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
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
            "minimax-h3",
            loaded.text_encoder_binding.as_ref(),
            loaded.text_encoder_weights_fingerprint.as_deref(),
        );
        assert_eq!(resolved.model_store.as_deref(), Some(store_root.as_path()));
        assert_eq!(resolved.model_component.as_deref(), Some("text_encoder"));
    }

    fn build_header_cbor_for_dit(arch: &dyn strassen::internal::models::DitArchitecture) -> Vec<u8> {
        let mut cursor = 0u64;
        let align = tensorfs::format::ALIGN;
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
            class: tensorfs::format::ClassRef::new("diffusers", "0.36.0", arch.family()),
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

    /// cr-425: Load holds a package's weights to the plugin its `family` names. Both refusals
    /// loaded before, when the manifest check was skipped whenever the detected family differed.
    #[test]
    fn load_refuses_weights_detected_as_another_builtin_family() {
        let dir = tempfile::tempdir().unwrap();
        let flux2 = dir.path().join("flux2.cozytensors");
        let qwen = dir.path().join("qwen-image-2.cozytensors");
        let h3 = dir.path().join("minimax-h3.cozytensors");
        fs::write(&flux2, build_synthetic_flux2_header_cbor()).unwrap();
        fs::write(
            &qwen,
            build_header_cbor_for_dit(&qwen_image_2::QwenImage2Model::base_21()),
        )
        .unwrap();
        fs::write(
            &h3,
            build_header_cbor_for_dit(&minimax_h3::MinimaxH3Model::fl2va()),
        )
        .unwrap();
        for (application, weights, accepted) in [
            ("qwen_image_2:app", &flux2, false),
            // Without its text connector, P-H3 Image's trunk stays `minimax-h3`.
            ("p_h3_image:app", &h3, false),
            ("qwen_image_2:app", &qwen, true),
            // Orbit names `minimax-h3`, whose plugin serves it.
            ("orbit:app", &h3, true),
        ] {
            let mut session = ExecutorSession::new(ServerConfig::default());
            let Command::Start(mut start) = sample_start_command() else {
                unreachable!()
            };
            start.application = application.into();
            start.gpu_memory_limit = Some(24 << 30);
            assert!(session.handle_command(Command::Start(start)).unwrap().ok);
            let reply = session
                .handle_command(Command::Load(Box::new(Load {
                    construction: "c1".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: "cuda:0".into(),
                    models: vec![Binding {
                        application: application.into(),
                        snapshot: weights.to_string_lossy().into_owned(),
                        ..Default::default()
                    }],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
                })))
                .unwrap();
            let case = format!("{application} with {}", weights.display());
            assert_eq!(
                reply.ok, accepted,
                "{case}: {} {}",
                reply.code, reply.detail
            );
            assert_eq!(session.constructions.contains_key("c1"), accepted, "{case}");
            if !accepted {
                assert_eq!(reply.code, "weight_validation_failed", "{case}");
            }
        }
    }

    /// cr-425: each built-in accepts the family its default checkpoints resolve to and refuses every
    /// other. Orbit's calls run the shared H3 trunk, RMBG 3 is a Fibo 2 transformer, both Kandinsky
    /// 6 models resolve `kandinsky-6`, and P-H3 Image's checkpoint carries the text connector that
    /// upgrades its trunk.
    #[test]
    fn every_builtin_accepts_only_its_own_detected_family() {
        const DETECTED: &[(&str, &str)] = &[
            ("anima:app", "anima"),
            ("birefnet:app", "bi-ref-net"),
            ("face_identity:app", "face-identity"),
            ("fibo_2:app", "fibo-2"),
            ("flux_2:app", "flux2"),
            ("flux_3_klein:app", "flux3-klein"),
            ("hidream_o1:app", "hidream-o1"),
            ("hunyuan_image_3:app", "hunyuan-image-3"),
            ("hy_nomas:app", "hy-nomas"),
            ("ideogram_4_6:app", "ideogram-4-6"),
            ("kandinsky_6:app", "kandinsky-6"),
            ("krea_2:app", "krea2"),
            ("ltx_2_5:app", "ltx25"),
            ("h3:app", "minimax-h3"),
            ("minimax_h3_image:app", "minimax-h3-image"),
            ("moss_image:app", "moss-image"),
            ("orbit:app", "minimax-h3"),
            ("p_h3_image:app", "p-h3-image"),
            ("qwen_image_2:app", "qwen-image-2"),
            ("relayvsr:app", "relay-vsr"),
            ("rmbg_3:app", "fibo-2"),
            ("sdxl:app", "sdxl"),
            ("upscale_models:app", "upscale-dat2"),
            ("qwen3:app", "llm"),
            ("qwen3_5:app", "llm"),
            ("qwen3_6:app", "llm"),
            ("qwen4:app", "llm"),
        ];
        let registry = crate::plugin_host::PluginRegistry::default_builtin();
        for builtin in api::builtins::all() {
            assert!(
                DETECTED.iter().any(|&(app, _)| app == builtin.application),
                "{} needs the family its default checkpoints resolve to",
                builtin.application
            );
        }
        for &(application, own) in DETECTED {
            let doc = api::builtins::find_by_application(application)
                .expect(application)
                .interface_value();
            for &(_, family) in DETECTED {
                let weights = ResolvedCheckpoint::non_dit(family, family, "model");
                let refused = foreign_weights_detail(&registry, Some(&doc), &weights).is_some();
                assert_eq!(
                    refused,
                    family != own,
                    "{application} with {family} weights"
                );
            }
        }
        // Unidentified imports keep detection.
        let flux2 = ResolvedCheckpoint::non_dit("flux2", "flux2", "model");
        for doc in [
            json!({"format": "cozy.package/1"}),
            json!({"family": "acme-net"}),
        ] {
            assert!(foreign_weights_detail(&registry, Some(&doc), &flux2).is_none());
        }
    }

    fn build_header_cbor_for_manifest(
        comp_name: &str,
        class_name: &str,
        manifest: &strassen::weights::WeightManifest,
    ) -> Vec<u8> {
        let mut cursor = 0u64;
        let align = tensorfs::format::ALIGN;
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
            project_scope: None,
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
        }))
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

    fn prepare_plugin_for_test(
        family: &str,
        entrypoint: &str,
        variant_name: &str,
        payload: &Value,
    ) -> std::result::Result<crate::plugin_host::PreparedPluginCall, String> {
        let host = crate::plugin_host::PluginHost::default_builtin();
        let meta = PrepareMeta {
            application: "",
            variant_name,
            block_count: 1,
            residency_mode: None,
            output_schema: None,
            encode_only: false,
        };
        host.prepare_request(family, entrypoint, payload, &meta)
    }

    #[test]
    fn flux2_dev_turbo_guidance_defaults_to_2_5_and_honors_explicit_override() {
        // Owner decision (2026-12-16) / cm-003: FLUX.2 [dev] runs Turbo by default (8 steps,
        // guidance 2.5); explicit `turbo: false` runs the authors' 28-step trade-off at guidance
        // 4.0 (never 50); Klein 9B/4B always run 4 distilled steps at guidance 1.0 (even when
        // `turbo: false` is passed, with one warning/adjustment).
        let p_turbo = prepare_plugin_for_test(
            "flux2",
            "generate",
            "flux-2-dev",
            &json!({ "prompt": "a greenhouse", "turbo": true }),
        )
        .unwrap();
        assert_eq!(p_turbo.features["turbo"], json!(true));
        assert_eq!(p_turbo.features["steps"], json!(8));
        assert!((p_turbo.features["guidance_scale"].as_f64().unwrap() - 2.5).abs() < 1e-5);

        // FLUX.2 [dev] defaults to Turbo on `generate` and `generate_turbo` as well.
        let p_dev_default = prepare_plugin_for_test(
            "flux2",
            "generate",
            "flux-2-dev",
            &json!({ "prompt": "a greenhouse" }),
        )
        .unwrap();
        assert_eq!(p_dev_default.features["turbo"], json!(true));
        assert_eq!(p_dev_default.features["steps"], json!(8));
        assert!((p_dev_default.features["guidance_scale"].as_f64().unwrap() - 2.5).abs() < 1e-5);

        let p_ep = prepare_plugin_for_test(
            "flux2",
            "generate_turbo",
            "flux-2-dev",
            &json!({ "prompt": "a greenhouse" }),
        )
        .unwrap();
        assert_eq!(p_ep.features["turbo"], json!(true));
        assert_eq!(p_ep.features["steps"], json!(8));
        assert!((p_ep.features["guidance_scale"].as_f64().unwrap() - 2.5).abs() < 1e-5);

        // Explicit `guidance` overrides Turbo default.
        let p_override = prepare_plugin_for_test(
            "flux2",
            "generate_turbo",
            "flux-2-dev",
            &json!({ "prompt": "a greenhouse", "turbo": true, "guidance": 3.75 }),
        )
        .unwrap();
        assert!((p_override.features["guidance_scale"].as_f64().unwrap() - 3.75).abs() < 1e-5);

        // Non-turbo FLUX.2 [dev] (`turbo: false`) runs 28 steps (never 50) at guidance 4.0.
        let p_base = prepare_plugin_for_test(
            "flux2",
            "generate",
            "flux-2-dev",
            &json!({ "prompt": "a greenhouse", "turbo": false }),
        )
        .unwrap();
        assert_eq!(p_base.features["turbo"], json!(false));
        assert_eq!(p_base.features["steps"], json!(28));
        assert!((p_base.features["guidance_scale"].as_f64().unwrap() - 4.0).abs() < 1e-5);

        // Klein 9B always runs 4 distilled steps at guidance 1.0 even if `turbo: false` is sent.
        let p_klein_img = prepare_plugin_for_test(
            "flux2",
            "image",
            "flux-2-klein-9b",
            &json!({ "prompt": { "text": "a cabin", "references": [] } }),
        )
        .unwrap();
        assert_eq!(p_klein_img.features["turbo"], json!(false));
        assert_eq!(p_klein_img.features["steps"], json!(4));
        assert!((p_klein_img.features["guidance_scale"].as_f64().unwrap() - 1.0).abs() < 1e-5);
        assert!(p_klein_img.adjustments.is_empty());

        let p_klein_img_off = prepare_plugin_for_test(
            "flux2",
            "image",
            "flux-2-klein-9b",
            &json!({ "prompt": { "text": "a cabin", "references": [] }, "turbo": false }),
        )
        .unwrap();
        assert_eq!(p_klein_img_off.features["turbo"], json!(false));
        assert_eq!(p_klein_img_off.features["steps"], json!(4));
        assert!((p_klein_img_off.features["guidance_scale"].as_f64().unwrap() - 1.0).abs() < 1e-5);
        assert_eq!(p_klein_img_off.adjustments.len(), 1);
        assert_eq!(p_klein_img_off.adjustments[0]["field"], "turbo");
        assert_eq!(p_klein_img_off.adjustments[0]["kind"], "ignored");
    }

    #[test]
    fn cr366_explicit_image_sizes_snap_and_clamp_with_adjustment_warning() {
        // 1. Unaligned width/height on FLUX.2 (16px grid) snaps to nearest multiple with 1 adjustment.
        let p_f2 = prepare_plugin_for_test(
            "flux2",
            "generate",
            "flux-2-klein-9b",
            &json!({"prompt": "test", "width": 1000, "height": 1000}),
        )
        .unwrap();
        assert_eq!((p_f2.features["width"].as_u64(), p_f2.features["height"].as_u64()), (Some(1008), Some(1008)));
        assert_eq!(p_f2.adjustments.len(), 1);
        assert_eq!(p_f2.adjustments[0]["field"], "size");
        assert_eq!(p_f2.adjustments[0]["kind"], "adjusted");

        // 2. Oversized or undersized explicit sides clamp safely within [64, max_side] without refusing.
        let p_clamp = prepare_plugin_for_test(
            "qwen-image-2",
            "generate",
            "qwen-image-2.1",
            &json!({"prompt": "test", "width": u32::MAX, "height": 12}),
        )
        .unwrap();
        assert_eq!((p_clamp.features["width"].as_u64(), p_clamp.features["height"].as_u64()), (Some(4096), Some(64)));
        assert_eq!(p_clamp.adjustments.len(), 1);
        // Huge u64 values above u32::MAX are clamped without overflow by `SizeRule::snap_explicit_size`.
        let (clamped_u64_w, clamped_u64_h, clamped_warn) =
            strassen_media::SizeRule::new(32, 64, 4096)
                .snap_explicit_size(9_999_999_999_u64, 12);
        assert_eq!((clamped_u64_w, clamped_u64_h), (4096, 64));
        assert!(clamped_warn.is_some());

        // 3. Already-aligned sizes within bounds emit zero adjustments.
        let p_exact = prepare_plugin_for_test(
            "sdxl",
            "generate",
            "sdxl",
            &json!({"prompt": "test", "width": 1024, "height": 1024}),
        )
        .unwrap();
        assert_eq!((p_exact.features["width"].as_u64(), p_exact.features["height"].as_u64()), (Some(1024), Some(1024)));
        assert!(p_exact.adjustments.is_empty());

        // 4. Zero / non-integer values are still rejected loudly.
        assert!(
            prepare_plugin_for_test("flux2", "generate", "flux-2-klein-9b", &json!({"prompt": "test", "width": 0}))
                .is_err()
        );
        assert!(
            prepare_plugin_for_test("flux2", "generate", "flux-2-klein-9b", &json!({"prompt": "test", "height": -5}))
                .is_err()
        );
    }

    #[test]
    fn legacy_python_packages_parity_steps_turbo_and_megapixels_across_apps() {
        let wh = |p: &crate::plugin_host::PreparedPluginCall| -> (u64, u64) {
            (
                p.features["width"].as_u64().unwrap(),
                p.features["height"].as_u64().unwrap(),
            )
        };
        // Owner decision (2026-12-18): Default all image generation/edit models to 4 MP (2048×2048 at 1:1).
        // 1. FLUX.2: default 4 MP (2048×2048 at 1:1; 1/2/4 MP selectable, upscale 4 MP).
        let f2_dev = prepare_plugin_for_test("flux2", "generate", "flux-2-dev", &json!({"prompt": "test"})).unwrap();
        assert_eq!(f2_dev.features["turbo"], json!(true));
        assert_eq!(f2_dev.features["steps"], json!(8));
        assert_eq!(wh(&f2_dev), (2048, 2048));

        let f2_dev_base = prepare_plugin_for_test("flux2", "generate", "flux-2-dev", &json!({"prompt": "test", "turbo": false})).unwrap();
        assert_eq!(f2_dev_base.features["turbo"], json!(false));
        assert_eq!(f2_dev_base.features["steps"], json!(28));
        assert_eq!(wh(&f2_dev_base), (2048, 2048));

        let f2_dev_1mp = prepare_plugin_for_test("flux2", "generate", "flux-2-dev", &json!({"prompt": "test", "megapixels": 1})).unwrap();
        assert_eq!(wh(&f2_dev_1mp), (1024, 1024));

        let f2_dev_4mp = prepare_plugin_for_test("flux2", "generate", "flux-2-dev", &json!({"prompt": "test", "megapixels": 4})).unwrap();
        assert_eq!(wh(&f2_dev_4mp), (2048, 2048));

        let f2_up_dev = prepare_plugin_for_test("flux2", "upscale", "flux-2-dev", &json!({"image": {"asset": "img-0"}})).unwrap();
        assert_eq!(f2_up_dev.features["turbo"], json!(true));
        assert_eq!(f2_up_dev.features["steps"], json!(8));
        assert_eq!(wh(&f2_up_dev), (2048, 2048));

        let f2_up_klein = prepare_plugin_for_test("flux2", "upscale", "flux-2-klein-4b", &json!({"image": {"asset": "img-0"}})).unwrap();
        assert_eq!(f2_up_klein.features["turbo"], json!(false));
        assert_eq!(f2_up_klein.features["steps"], json!(4));
        assert_eq!(wh(&f2_up_klein), (2048, 2048));

        for klein_variant in ["flux-2-klein-4b", "flux-2-klein-9b"] {
            let f2_klein_gen = prepare_plugin_for_test("flux2", "generate", klein_variant, &json!({"prompt": "test"})).unwrap();
            assert_eq!(f2_klein_gen.features["steps"], json!(4), "{klein_variant} generate must default to 4 steps");
            assert_eq!(wh(&f2_klein_gen), (2048, 2048));
        }
        let f2_klein_turbo_false = prepare_plugin_for_test("flux2", "generate", "flux-2-klein-9b", &json!({"prompt": "test", "turbo": false})).unwrap();
        assert_eq!(f2_klein_turbo_false.features["steps"], json!(4));
        assert_eq!(f2_klein_turbo_false.adjustments.len(), 1);

        // 2. FLUX.3 Klein: defaults to 4 MP on generate/generate_turbo/image, 4 MP on upscale; honors megapixels 1|2|4.
        let f3_default = prepare_plugin_for_test("flux3-klein", "generate_turbo", "flux-3-klein-4b", &json!({"prompt": "test"})).unwrap();
        assert_eq!(wh(&f3_default), (2048, 2048));
        let f3_1mp = prepare_plugin_for_test("flux3-klein", "generate_turbo", "flux-3-klein-4b", &json!({"prompt": "test", "megapixels": 1})).unwrap();
        assert_eq!(wh(&f3_1mp), (1024, 1024));
        let f3_4mp = prepare_plugin_for_test("flux3-klein", "generate_turbo", "flux-3-klein-4b", &json!({"prompt": "test", "megapixels": 4})).unwrap();
        assert_eq!(wh(&f3_4mp), (2048, 2048));
        let f3_up = prepare_plugin_for_test("flux3-klein", "upscale", "flux-3-klein-4b", &json!({"image": {"asset": "img-0"}})).unwrap();
        assert_eq!(wh(&f3_up), (2048, 2048));

        // 3. Qwen-Image 2.1: default 4 MP on generate/image, 4 MP on upscale; turbo=true (4 steps) on upscale.
        let q2_gen = prepare_plugin_for_test("qwen-image-2", "generate", "qwen-image-2.1", &json!({"prompt": "test"})).unwrap();
        assert_eq!(wh(&q2_gen), (2048, 2048));
        assert_eq!(q2_gen.features["turbo"], json!(false));
        assert_eq!(q2_gen.features["steps"], json!(40));

        let q2_4mp = prepare_plugin_for_test("qwen-image-2", "generate", "qwen-image-2.1", &json!({"prompt": "test", "megapixels": 4})).unwrap();
        assert_eq!(wh(&q2_4mp), (2048, 2048));

        let q2_explicit = prepare_plugin_for_test("qwen-image-2", "generate", "qwen-image-2.1", &json!({"prompt": "test", "width": 512, "height": 512})).unwrap();
        assert_eq!(wh(&q2_explicit), (512, 512));

        let q2_up = prepare_plugin_for_test("qwen-image-2", "upscale", "qwen-image-2.1", &json!({"image": {"asset": "img-0"}})).unwrap();
        assert_eq!(q2_up.features["turbo"], json!(true));
        assert_eq!(q2_up.features["steps"], json!(4));
        assert_eq!(wh(&q2_up), (2048, 2048));

        // 4. Krea 2: Raw and Turbo both default to 4 MP (2048x2048).
        let k2_raw = prepare_plugin_for_test("krea2", "generate", "krea-2", &json!({"prompt": "test"})).unwrap();
        assert_eq!(k2_raw.features["turbo"], json!(false));
        assert_eq!(wh(&k2_raw), (2048, 2048));

        let k2_turbo = prepare_plugin_for_test("krea2", "generate_turbo", "krea-2", &json!({"prompt": "test"})).unwrap();
        assert_eq!(k2_turbo.features["turbo"], json!(true));
        assert_eq!(wh(&k2_turbo), (2048, 2048));

        let k2_turbo_1mp = prepare_plugin_for_test("krea2", "generate_turbo", "krea-2", &json!({"prompt": "test", "megapixels": 1})).unwrap();
        assert_eq!(wh(&k2_turbo_1mp), (1024, 1024));

        // 5. MOSS-Image: defaults to 4 MP on generate and upscale; honors explicit megapixels.
        let moss_default = prepare_plugin_for_test("moss-image", "generate", "moss-image", &json!({"prompt": "test"})).unwrap();
        assert_eq!(wh(&moss_default), (2048, 2048));
        let moss_1mp = prepare_plugin_for_test("moss-image", "generate", "moss-image", &json!({"prompt": "test", "megapixels": 1})).unwrap();
        assert_eq!(wh(&moss_1mp), (1024, 1024));
        let moss_2mp = prepare_plugin_for_test("moss-image", "generate", "moss-image", &json!({"prompt": "test", "megapixels": 2})).unwrap();
        assert_eq!(wh(&moss_2mp), (1456, 1456));
        let moss_up = prepare_plugin_for_test("moss-image", "upscale", "moss-image", &json!({"image": {"asset": "img-0"}})).unwrap();
        assert_eq!(wh(&moss_up), (2048, 2048));

        // 6. Ideogram 4.6: defaults to 4 MP and honors explicit megapixels & aspect_ratio.
        let id46_default = prepare_plugin_for_test("ideogram-4-6", "generate", "ideogram-4-6-dev", &json!({"prompt": "test"})).unwrap();
        assert_eq!(wh(&id46_default), (2048, 2048));
        let id46_16_9_4mp = prepare_plugin_for_test("ideogram-4-6", "image", "ideogram-4-6-dev", &json!({"prompt": "test", "aspect_ratio": "16:9", "megapixels": 4})).unwrap();
        assert_eq!(wh(&id46_16_9_4mp), (2736, 1536));
        let id46_1mp = prepare_plugin_for_test("ideogram-4-6", "generate", "ideogram-4-6-dev", &json!({"prompt": "test", "megapixels": 1})).unwrap();
        assert_eq!(wh(&id46_1mp), (1024, 1024));

        // 7. SDXL: honors megapixels 1|2|4|8|16, defaults generate/image to 4 MP, upscale to 8 MP.
        let sdxl_gen = prepare_plugin_for_test("sdxl", "generate", "sdxl", &json!({"prompt": "test"})).unwrap();
        assert_eq!(sdxl_gen.features["steps"], json!(30));
        assert_eq!(wh(&sdxl_gen), (2048, 2048));

        let sdxl_16_9_4mp = prepare_plugin_for_test("sdxl", "generate", "sdxl", &json!({"prompt": "test", "aspect_ratio": "16:9", "megapixels": 4})).unwrap();
        assert_eq!(wh(&sdxl_16_9_4mp), (2752, 1536));

        // 8. Zero double-snapping: exact 2:3 and 3:4 aspect ratios at 4 MP on QwenImage2 / Flux3Klein.
        let q2_2_3 = prepare_plugin_for_test("qwen-image-2", "generate", "qwen-image-2", &json!({"prompt": "test", "aspect_ratio": "2:3", "megapixels": 4})).unwrap();
        assert_eq!(wh(&q2_2_3), (1664, 2496));
        let q2_3_4 = prepare_plugin_for_test("qwen-image-2", "generate", "qwen-image-2", &json!({"prompt": "test", "aspect_ratio": "3:4", "megapixels": 4})).unwrap();
        assert_eq!(wh(&q2_3_4), (1760, 2368));
        let f3_2_3 = prepare_plugin_for_test("flux3-klein", "generate", "flux-3-klein", &json!({"prompt": "test", "aspect_ratio": "2:3", "megapixels": 4})).unwrap();
        assert_eq!(wh(&f3_2_3), (1664, 2496));

        let sdxl_img = prepare_plugin_for_test("sdxl", "image", "sdxl", &json!({"prompt": "test"})).unwrap();
        assert_eq!(sdxl_img.features["steps"], json!(30));
        assert_eq!(wh(&sdxl_img), (2048, 2048));

        let sdxl_1mp = prepare_plugin_for_test("sdxl", "generate", "sdxl", &json!({"prompt": "test", "megapixels": 1})).unwrap();
        assert_eq!(wh(&sdxl_1mp), (1024, 1024));

        let sdxl_up = prepare_plugin_for_test("sdxl", "upscale", "sdxl", &json!({"image": {"asset": "img-0"}})).unwrap();
        assert_eq!(sdxl_up.features["steps"], json!(30));
        assert_eq!(wh(&sdxl_up), (2880, 2880));

        let sdxl_16mp = prepare_plugin_for_test("sdxl", "generate", "sdxl", &json!({"prompt": "test", "megapixels": 16})).unwrap();
        assert_eq!(wh(&sdxl_16mp), (4096, 4096));

        // 9. Owner decision (2026-12-18): Fibo 2.0, Anima, HiDream-O1, and HunyuanImage 3.0 also
        //    default to 4 MP (2048×2048 at 1:1) when `megapixels` is omitted.
        for (fam, variant) in [
            ("fibo-2", "fibo-2"),
            ("anima", "anima"),
            ("hidream-o1", "hidream-o1"),
            ("hunyuan-image-3", "hunyuan-image-3"),
        ] {
            let p = prepare_plugin_for_test(fam, "generate", variant, &json!({"prompt": "test"})).unwrap();
            assert_eq!(wh(&p), (2048, 2048), "{fam} must default to 4 MP (2048x2048)");
        }
    }

    #[test]
    fn fibo2_megapixels_and_max_side_8192_resolution() {
        let wh = |p: &crate::plugin_host::PreparedPluginCall| -> (u64, u64) {
            (
                p.features["width"].as_u64().unwrap(),
                p.features["height"].as_u64().unwrap(),
            )
        };
        let p_mp = prepare_plugin_for_test("fibo-2", "generate", "fibo-2", &json!({ "prompt": "a neon café", "megapixels": 0.25 })).unwrap();
        assert_eq!(wh(&p_mp), (512, 512));

        let p_wide = prepare_plugin_for_test("fibo-2", "generate", "fibo-2", &json!({ "prompt": "a neon café", "megapixels": 0.25, "aspect_ratio": "16:9" })).unwrap();
        let (ww, whh) = wh(&p_wide);
        assert!(ww > whh);
        assert_eq!(ww % 16, 0);
        assert_eq!(whh % 16, 0);

        let p_max = prepare_plugin_for_test("fibo-2", "generate", "fibo-2", &json!({ "prompt": "a mural", "width": 8192, "height": 1024 })).unwrap();
        assert_eq!(wh(&p_max), (8192, 1024));

        let p_img_1 = prepare_plugin_for_test("fibo-2", "image", "fibo-2", &json!({ "prompt": "a portrait", "megapixels": 1 })).unwrap();
        assert_eq!(wh(&p_img_1), (1024, 1024));

        let p_img_2 = prepare_plugin_for_test("fibo-2", "image", "fibo-2", &json!({ "prompt": "a portrait", "megapixels": 2 })).unwrap();
        assert_eq!(wh(&p_img_2), (1456, 1456));

        let p_img_4 = prepare_plugin_for_test("fibo-2", "image", "fibo-2", &json!({ "prompt": "a portrait", "megapixels": 4 })).unwrap();
        assert_eq!(wh(&p_img_4), (2048, 2048));

        let p_clamped_hi = prepare_plugin_for_test("fibo-2", "generate", "fibo-2", &json!({ "prompt": "a mural", "megapixels": 9.0 })).unwrap();
        assert_eq!(wh(&p_clamped_hi), (2048, 2048));

        let p_clamped_lo = prepare_plugin_for_test("fibo-2", "generate", "fibo-2", &json!({ "prompt": "a thumbnail", "megapixels": 0.05 })).unwrap();
        assert_eq!(wh(&p_clamped_lo), (512, 512));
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
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            }))
        };

        // First measure one construction's estimated host-RAM bytes.
        let mut probe = ExecutorSession::new(ServerConfig {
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
            host_ram_budget_bytes: Some(one_size),
            ..ServerConfig::default()
        });
        assert!(session.handle_command(sample_start_command()).unwrap().ok);
        assert!(session.handle_command(load_cmd("c1")).unwrap().ok);
        assert!(session.handle_command(load_cmd("c2")).unwrap().ok);

        let key = WarmRunnerKey::new(
            "flux2",
            0,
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
    fn minimax_h3_upscale_prepare_request_and_entrypoint_dispatch() {
        let dir = tempfile::tempdir().unwrap();
        let ck_path = dir.path().join("h3-fl2va.cozytensors");
        let cbor = build_header_cbor_for_dit(&minimax_h3::MinimaxH3Model::fl2va());
        fs::write(&ck_path, &cbor).unwrap();

        // Companion `lbh-123-ai/h3-latent-upscaler` checkpoint with `"upscaler"` component.
        let upscaler_ck_path = dir.path().join("h3-latent-upscaler.cozytensors");
        let up_align = tensorfs::format::ALIGN;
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
                        snapshot: ck_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                    Binding {
                        snapshot: upscaler_ck_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                ],
                attention_pin: String::new(),
                store_leases: Vec::new(),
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
        let prepared_guard = session.prepared.lock().unwrap();
        let prepared = prepared_guard
            .apps
            .get("req-h3-up-1")
            .expect("prepared upscale entry");
        let up_req = match prepared
            .call
            .invocation
            .request
            .downcast_ref::<minimax_h3::MinimaxH3PreparedRequest>()
            .expect("MinimaxH3PreparedRequest populated")
        {
            minimax_h3::MinimaxH3PreparedRequest::Upscale(req) => req,
            other => panic!("expected MinimaxH3PreparedRequest::Upscale, got {other:?}"),
        };
        assert_eq!(
            up_req.resolution,
            minimax_h3::regenerate::RegenerateResolution::R1080p
        );
        assert_eq!(up_req.strength, 0.7);
        assert_eq!(up_req.prompt, "<Hero> in neon rain");
        assert_eq!(
            minimax_h3::regenerate::regenerate_sigmas(up_req.strength)
                .unwrap()
                .len(),
            2
        );
        drop(prepared_guard);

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
                        snapshot: primary_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                    Binding {
                        model_parameter_name: "vae".into(),
                        snapshot: vae_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                ],
                attention_pin: String::new(),
                store_leases: Vec::new(),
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
            ..ServerConfig::default()
        });
        assert!(session.handle_command(Command::Hello).unwrap().ok);
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "cuda:0".into(),
                    application: "flux_2:app".into(),
                    package_interface: Default::default(),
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
        //    resolve to the image model (`"flux2"`) while retaining face bindings.
        let load_img = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "c-flux2-with-face".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![
                    Binding {
                        model_parameter_name: "face_detector".into(),
                        snapshot: yunet_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                    Binding {
                        model_parameter_name: "model".into(),
                        snapshot: flux_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                ],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            })))
            .unwrap();
        assert!(load_img.ok, "image+face load failed: {load_img:?}");
        let loaded_img = session
            .constructions
            .get("c-flux2-with-face")
            .expect("loaded image construction");
        assert_eq!(
            loaded_img.family(),
            "flux2",
            "companion face_detector slot must never hijack primary image model resolution"
        );
        assert!(
            loaded_img.face_identity_bindings.has_detector(),
            "companion face_detector checkpoint must still populate face_identity_bindings"
        );

        // 2. Standalone face-identity construction (only face bindings) resolves to `FaceIdentity`.
        //    Without an application it inherits the session's `flux_2:app`, whose family refuses
        //    face weights (cr-425); under `face_identity:app` it loads.
        let face_load = |construction: &str, application: &str| {
            Command::Load(Box::new(Load {
                construction: construction.into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![
                    Binding {
                        application: application.into(),
                        model_parameter_name: "face_detector".into(),
                        snapshot: yunet_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                    Binding {
                        application: application.into(),
                        model_parameter_name: "face_embedder".into(),
                        snapshot: arc_path.to_string_lossy().into_owned(),
                        store: String::new(),
                        ..Default::default()
                    },
                ],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            }))
        };
        let inherited = session
            .handle_command(face_load("c-face-under-flux2", ""))
            .unwrap();
        assert!(!inherited.ok, "face weights loaded under flux_2:app");
        assert_eq!(
            inherited.code, "weight_validation_failed",
            "{}",
            inherited.detail
        );
        assert!(!session.constructions.contains_key("c-face-under-flux2"));
        let load_face = session
            .handle_command(face_load("c-face-standalone", "face_identity:app"))
            .unwrap();
        assert!(load_face.ok, "standalone face load failed: {load_face:?}");
        let loaded_face = session
            .constructions
            .get("c-face-standalone")
            .expect("loaded face construction");
        assert_eq!(loaded_face.family(), "face-identity");
        assert!(loaded_face.face_identity_bindings.face_detector.is_some());
        assert!(loaded_face.face_identity_bindings.face_embedder.is_some());
    }

    #[test]
    fn on_start_falls_back_to_embedded_builtin_manifest_offline() {
        let mut session = ExecutorSession::new(ServerConfig::default());
        let reply = session
            .handle_command(Command::Start(Start {
                devices: "cuda:0".into(),
                application: "flux_2:app".into(),
                package_interface: PathBuf::new(),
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
    fn on_load_refuses_manifest_declaring_field_missing_from_model_app_request_before_download() {
        let dir = tempfile::tempdir().unwrap();
        let bad_manifest_path = dir.path().join("bad-flux2.json");
        let bad_manifest = json!({
            "format": "cozy.package/1",
            "application": "flux_2:app",
            "family": "flux2",
            "functions": [{
                "name": "generate",
                "request": {
                    "fields": [
                        {"name": "prompt"},
                        {"name": "advertised_but_dropped_knob"}
                    ]
                }
            }]
        });
        std::fs::write(&bad_manifest_path, serde_json::to_vec(&bad_manifest).unwrap()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig::default());
        let start_reply = session
            .handle_command(Command::Start(executor_api::Start {
                application: "flux_2:app".into(),
                devices: String::new(),
                package_interface: PathBuf::new(),
                call_interfaces: Default::default(),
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
        assert!(start_reply.ok);

        // Pass a nonexistent snapshot path: Load must refuse on manifest field mismatch *before*
        // touching or opening any checkpoint!
        let load_reply = session
            .handle_command(Command::Load(Box::new(executor_api::Load {
                construction: "flux2-bad".into(),
                tensorfs: None,
                actor: String::new(),
                devices: String::new(),
                models: vec![executor_api::Binding {
                    model_parameter_name: "model".into(),
                    application: "flux_2:app".into(),
                    package_interface: bad_manifest_path.display().to_string(),
                    store: dir.path().join("nonexistent-store").display().to_string(),
                    snapshot: dir.path().join("nonexistent-snapshot").display().to_string(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            })))
            .expect("load reply");
        assert!(!load_reply.ok);
        assert_eq!(load_reply.code, "manifest_field_unsupported");
        assert!(
            load_reply.detail.contains("advertised_but_dropped_knob")
                && !load_reply.detail.contains('\n'),
            "expected one-line refusal before download, got: {}",
            load_reply.detail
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
            ("sdxl", "generate", "sdxl-base-1.0"),
            ("krea2", "generate_turbo", "krea-2-turbo"),
            ("qwen-image-2", "generate_turbo", "qwen-image-2.1"),
            ("flux2", "generate", "flux-2-dev"),
            ("flux3-klein", "generate", "flux-3-klein-4b"),
            ("moss-image", "generate", "moss-image"),
            ("fibo-2", "generate_turbo", "fibo-2-dev"),
            ("ideogram-4-6", "generate", "ideogram-4-6-dev"),
            ("anima", "generate", "anima-base-28l-2048d"),
            ("hidream-o1", "generate", "hidream-o1"),
            ("hidream-o1", "generate_turbo", "hidream-o1-dev"),
            ("hunyuan-image-3", "generate_turbo", "hunyuan-image-3-instruct-distil"),
        ] {
            let prep = prepare_plugin_for_test(family, ep, variant, &calcifer_payload)
                .unwrap_or_else(|e| panic!("family `{family}` rejected Calcifer structured prompt: {e}"));
            if let Some(q) = prep.pre_encode_query.as_ref() {
                assert!(
                    q.prompt.contains("A red fox standing in fresh powder snow"),
                    "family `{family}` pre_encode_query prompt mismatch: {:?}",
                    q.prompt
                );
            }
        }

        // Qwen-Image-2 `image` entrypoint sends structured `prompt`.
        let qwen_prompt = json!({
            "prompt": { "references": [], "text": "Japanese pottery studio" },
            "seed": 42
        });
        let qp = prepare_plugin_for_test("qwen-image-2", "image", "qwen-image-2.1", &qwen_prompt)
            .expect("QwenImage2 must accept structured `prompt`");
        assert!(
            qp.pre_encode_query
                .as_ref()
                .is_some_and(|q| q.prompt.contains("Japanese pottery studio"))
        );

        // Video & H3-Image families also accept Calcifer structured prompts.
        // LTX-2.5 uses fixed distilled schedules and explicitly refuses `steps` (#4845).
        let plugin_host = crate::plugin_host::PluginHost::default_builtin();
        let ltx_meta = PrepareMeta {
            application: "ltx_2_5:app",
            variant_name: "ltx-2.5",
            block_count: 48,
            residency_mode: None,
            output_schema: None,
            encode_only: false,
        };
        assert!(
            plugin_host
                .prepare_request("ltx25", "generate", &calcifer_payload, &ltx_meta)
                .is_err(),
            "LTX-2.5 must refuse explicit `steps`"
        );
        let ltx_payload = json!({
            "prompt": {
                "references": [],
                "text": "A red fox standing in fresh powder snow"
            },
            "aspect_ratio": "1:1",
            "seed": 42
        });
        let ltx = plugin_host
            .prepare_request("ltx25", "generate", &ltx_payload, &ltx_meta)
            .expect("LTX-2.5 must accept Calcifer structured prompt");
        assert_eq!(
            ltx.pre_encode_query.as_ref().map(|q| q.prompt.as_str()),
            Some("A red fox standing in fresh powder snow")
        );

        let plugin_host = crate::plugin_host::PluginHost::default_builtin();
        let h3_empty_staged = cozy_plugin_spec::StagedInputs::new();
        let h3 = minimax_h3::MinimaxH3Request::from_payload(
            &calcifer_payload,
            "generate",
            &h3_empty_staged,
        )
        .expect("MiniMax-H3 must accept Calcifer structured prompt");
        assert_eq!(h3.prompt, "A red fox standing in fresh powder snow");

        let h3_img_meta = PrepareMeta {
            application: "minimax_h3_image:app",
            variant_name: "minimax-h3-image",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
            encode_only: false,
        };
        let h3_img_call = plugin_host
            .prepare_request(
                "minimax-h3-image",
                "generate",
                &json!({
                    "prompt": {
                        "references": [],
                        "text": "A red fox standing in fresh powder snow"
                    },
                    "aspect_ratio": "1:1",
                    "seed": 42
                }),
                &h3_img_meta,
            )
            .expect("MiniMax-H3-Image must accept Calcifer structured prompt");
        let h3_img = h3_img_call
            .invocation
            .request
            .downcast_ref::<minimax_h3::NormalizedMinimaxH3ImageRequest>()
            .unwrap();
        assert_eq!(h3_img.prompt, "A red fox standing in fresh powder snow");

        let ph3_meta = PrepareMeta {
            application: "p_h3_image:app",
            variant_name: "p-h3-image",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
            encode_only: false,
        };
        let ph3_call = plugin_host
            .prepare_request(
                "p-h3-image",
                "generate",
                &json!({
                    "prompt": {
                        "references": [],
                        "text": "A red fox standing in fresh powder snow"
                    },
                    "aspect_ratio": "1:1",
                    "seed": 42
                }),
                &ph3_meta,
            )
            .expect("P-H3-Image must accept Calcifer structured prompt");
        let ph3 = ph3_call
            .invocation
            .request
            .downcast_ref::<minimax_h3::NormalizedPH3ImageRequest>()
            .unwrap();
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
        let mut up_req =
            minimax_h3::MinimaxH3UpscaleRequest::from_payload(&upscale_payload, &h3_empty_staged)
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
        let staged_inputs = crate::plugin_host::staged_inputs_from_invoke(&invoke_inputs);
        up_req.resolve_staged(&staged_inputs).unwrap();
        assert_eq!(up_req.prompt, "A barista pouring latte art");
        assert_eq!(
            up_req.video,
            minimax_h3::MediaSource::Staged(PathBuf::from("/spool/inputs/000-video.file"))
        );

        // Truly invalid non-string / non-object prompts are still refused.
        let bad = json!({ "prompt": 42 });
        assert!(prepare_plugin_for_test("sdxl", "generate", "sdxl", &bad).is_err());
        assert!(
            plugin_host
                .prepare_request("ltx25", "generate", &bad, &ltx_meta)
                .is_err()
        );
        assert!(minimax_h3::MinimaxH3Request::from_payload(&bad, "generate", &h3_empty_staged).is_err());
        assert!(plugin_host.prepare_request("minimax-h3-image", "generate", &bad, &h3_img_meta).is_err());
        assert!(plugin_host.prepare_request("p-h3-image", "generate", &bad, &ph3_meta).is_err());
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
            ..ServerConfig::default()
        });
        let start_uncapped = uncapped
            .handle_command(Command::Start(executor_api::Start {
                devices: "0".into(),
                application: "qwen_image_2:app".into(),
                package_interface: PathBuf::new(),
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
            ..ServerConfig::default()
        });
        let reply = capped_start
            .handle_command(Command::Start(executor_api::Start {
                devices: "0".into(),
                application: "qwen_image_2:app".into(),
                package_interface: PathBuf::new(),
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
            ..ServerConfig::default()
        });
        let reply = display_capped
            .handle_command(Command::Start(executor_api::Start {
                devices: "0".into(),
                application: "sdxl:app".into(),
                package_interface: PathBuf::new(),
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
            ..ServerConfig::default()
        });
        let reply = cli_capped
            .handle_command(Command::Start(executor_api::Start {
                devices: "0".into(),
                application: "fibo_2:app".into(),
                package_interface: PathBuf::new(),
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

        // (e) When live physical device VRAM is smaller than the requested Start cap (e.g. a
        //     small Metal unified-memory VM), budget clamps to the live physical capacity while
        //     preserving the requested software cap.
        let mut small_device = ExecutorSession::new(ServerConfig::default())
            .with_simulated_device_total_mem(Some(5 * gib));
        let reply3 = small_device
            .handle_command(Command::Start(executor_api::Start {
                devices: "0".into(),
                application: "qwen_image_2:app".into(),
                package_interface: PathBuf::new(),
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
        assert!(reply3.ok);
        assert_eq!(small_device.vram_cap_bytes(), Some(16 * gib));
        assert_eq!(small_device.vram_budget_bytes(), 5 * gib);
    }

    #[test]
    fn canvas_image_entrypoint_defaults_turbo_true_and_selects_bound_dit_and_vae() {
        // 1. All 5 Canvas UI `image` entrypoints with `turbo` default = true in builtin JSONs
        //    must default `params.turbo = true` when omitted, and honor explicit `turbo = false`.
        for (family, variant) in [
            ("fibo-2", "fibo-2-dev"),
            ("krea2", "krea-2"),
            ("flux3-klein", "flux-3-klein-base"),
            ("qwen-image-2", "qwen-image-2.1"),
            ("flux2", "flux-2-dev"),
        ] {
            let p_default = prepare_plugin_for_test(family, "image", variant, &json!({"prompt": "test"})).unwrap();
            assert_eq!(
                p_default.features["turbo"],
                json!(true),
                "`{family}` `image` entrypoint must default turbo=true"
            );
            let p_false =
                prepare_plugin_for_test(family, "image", variant, &json!({"prompt": "test", "turbo": false}))
                    .unwrap();
            assert_eq!(
                p_false.features["turbo"],
                json!(false),
                "`{family}` `image` entrypoint must honor explicit turbo=false"
            );
        }

        // 2. When `Load.models` binds both `image.models.full` (first alphabetically!) and
        //    `image.models.model`, `select_active_dit_and_vae` must pick the bound slot matching
        //    `turbo` AND its embedded `vae` (never touching an unbound sibling slot).
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path().join("store")).unwrap();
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
            model: ResolvedCheckpoint::from_dit(Box::new(fibo_2::Fibo2Model::dev())),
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
            text_encoder_model_name: None,
            tokenizer: None,
            tokenizer_2: None,
            slots,
            store_root: None,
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
        let _store = Store::shared(dir.path()).unwrap();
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

        // Sibling session sharing the same `WorkerState` also observes the process-wide poison!
        let mut sibling = ExecutorSession::with_worker_state(
            ServerConfig::default(),
            session.worker_state(),
            Some("cuda:1".into()),
        );
        assert!(sibling.is_cuda_poisoned());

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
                store_leases: Vec::new(),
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
    fn out_of_band_prewarm_resolves_model_and_cancels_cleanly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let flux_header = dir.path().join("prewarm-flux2.cozytensors");
        fs::write(&flux_header, build_synthetic_flux2_header_cbor()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
            ..ServerConfig::default()
        });
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "0".into(),
                    application: "flux-2".into(),
                    package_interface: PathBuf::new(),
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
    fn prewarm_clears_retained_on_map_ram_host_budget_and_invoke_exit() {
        let dir = tempfile::tempdir().expect("tempdir");
        let flux_header = dir.path().join("prewarm-retain-flux2.cozytensors");
        fs::write(&flux_header, build_synthetic_flux2_header_cbor()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
            host_ram_budget_bytes: Some(0),
            ..ServerConfig::default()
        });
        assert!(
            session
                .handle_command(Command::Start(Start {
                    devices: "0".into(),
                    application: "flux-2".into(),
                    package_interface: PathBuf::new(),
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
                    store_leases: Vec::new(),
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
        let prep = session
            .handle_command(make_test_prepare(
                "req-prewarm-release",
                "c-flux",
                "generate",
                json!({"prompt": "test"}),
            ))
            .unwrap();
        assert!(prep.ok, "{prep:?}");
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
        ExecutorSession::apply_attention_kernel_pin(&mut p3, "block-sparse-int8-mma");
        assert_eq!(p3["attention_backend"], "block-sparse-int8-mma");

        let mut p4 = json!({});
        ExecutorSession::apply_attention_kernel_pin(&mut p4, "transformer=int8-mma");
        assert_eq!(p4["attention_backend"], "int8-mma");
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

        match unsupported_on_metal_err("qwen-image-2") {
            InvokeError::ExecutionFailed(msg) => {
                assert!(msg.contains("qwen-image-2"), "got: {msg}");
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

    fn unit_plan(pinned_bytes: u64, act_bytes: u64) -> DevicePrepPlan {
        let mut tape = DryRunTape::new("unit-relief");
        tape.set_persistent_bytes(pinned_bytes);
        if act_bytes > 0 {
            tape.record_op(TapeOp::new("unit_act", Vec::new(), vec![vec![(act_bytes / 2) as usize]], strassen::tensor::DType::Bf16));
        }
        DevicePrepPlan::prepare(&tape, &OfflineUnknownResolver, 1)
    }

    #[test]
    fn vram_pressure_eviction_demotes_lru_siblings_uniformly_from_verified_peak() {
        let (gib, mib) = (1024u64 * 1024 * 1024, 1024u64 * 1024);
        let prof = |total, pinned, blk, tiled| RegimeWeightProfile {
            total_weight_bytes: total,
            pinned_weight_bytes: pinned,
            max_block_bytes: blk,
            tiled_activation_bytes: tiled,
        };
        // 80 GB H100, 24 GB RTX 4090, and 192 GB B200 all derive directly from DevicePrepPlan (zero magic cliffs).
        assert_eq!(plan_required_free_vram_bytes(&unit_plan(2 * gib, 6 * gib), prof(24 * gib, 2 * gib, 512 * mib, 2 * gib), varena::ExecutionRegime::FullResident, 0, false, 80 * gib), 30 * gib);
        assert_eq!(plan_required_free_vram_bytes(&unit_plan(512 * mib, gib), prof(6 * gib, 512 * mib, 256 * mib, 512 * mib), varena::ExecutionRegime::FullResident, 0, false, 24 * gib), 7 * gib);
        assert_eq!(plan_required_free_vram_bytes(&unit_plan(4 * gib, 10 * gib), prof(110 * gib, 4 * gib, 2 * gib, 4 * gib), varena::ExecutionRegime::FullResident, 0, false, 192 * gib), 120 * gib);
    }

    #[test]
    fn minimax_h3_active_variant_name_reports_ref2va_trunk_on_invoke_errors() {
        use minimax_h3::MinimaxH3Variant;
        use minimax_h3::checkpoints::minimax_h3_active_variant_name;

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
        let profile = RegimeWeightProfile { total_weight_bytes: 30 * gib, pinned_weight_bytes: 2 * gib, max_block_bytes: gib, tiled_activation_bytes: 2 * gib };
        let plan = unit_plan(2 * gib, 4 * gib);
        // 30 GiB streaming model in DoubleBuffered regime on 24 GiB GPU: pinned (2) + 2*block (2) + act (4) = 8 GiB.
        assert_eq!(plan_required_free_vram_bytes(&plan, profile, varena::ExecutionRegime::DoubleBuffered, 0, false, 24 * gib), 8 * gib);
        // Warm DoubleBuffered caps resident weights at weight_target (4 GiB) -> exact 4 GiB activation headroom.
        assert_eq!(plan_required_free_vram_bytes(&plan, profile, varena::ExecutionRegime::DoubleBuffered, 30 * gib, true, 24 * gib), 4 * gib);
        // Regime peak exceeding usable VRAM caps cleanly at `total - 1 GiB`.
        assert_eq!(plan_required_free_vram_bytes(&unit_plan(2 * gib, 20 * gib), profile, varena::ExecutionRegime::DoubleBuffered, 0, false, 24 * gib), 23 * gib);
    }

    #[test]
    fn phase2_review_regressions_capacity_alignment_post_te_upgrade_and_multi_gpu_attribution() {
        let gib = 1024u64 * 1024 * 1024;
        assert_eq!(effective_post_te_headroom_bytes(6 * gib, 30 * gib, false), 30 * gib);
        assert_eq!(effective_post_te_headroom_bytes(6 * gib, 30 * gib, true), 30 * gib);
        // Finding #6: multi-GPU construction & LLM attribution never smear GPU 0 onto GPU 1.
        assert_eq!(construction_target_devices(&[0, 0], Some(1), &[0, 1]), vec![0]);
        assert_eq!(construction_target_devices(&[0, 1], Some(0), &[0, 1]), vec![0, 1]);
        assert_eq!(construction_target_devices(&[], Some(1), &[0, 1]), vec![1]);
        assert_eq!(construction_target_devices(&[], None, &[0, 1]), vec![0]);
        assert_eq!(resolve_llm_target_device(Some(1), 0, &[0, 1]), Some(1));
        assert_eq!(resolve_llm_target_device(None, 0, &[0, 1]), Some(0));
        assert_eq!(resolve_llm_target_device(Some(-1), -1, &[0, 1]), Some(0));
        // Finding #7: `--vram-gib` cap aligns `GpuDeviceContext` capacity with `plan_required_free_vram_bytes`.
        let capped = effective_gpu_capacity_bytes(80 * gib, Some(24 * gib), 24 * gib);
        assert_eq!(capped, 24 * gib);
        let prof = RegimeWeightProfile { total_weight_bytes: 20 * gib, pinned_weight_bytes: gib, max_block_bytes: 512 * 1024 * 1024, tiled_activation_bytes: 2 * gib };
        assert_eq!(plan_required_free_vram_bytes(&unit_plan(0, 6 * gib), prof, varena::ExecutionRegime::FullResident, 0, false, capped), 23 * gib);
        assert_eq!(effective_gpu_capacity_bytes(80 * gib, None, 24 * gib), 80 * gib);
    }

    #[test]
    fn tiny_invoke_uses_lean_vram_headroom_and_preserves_warm_offloaded_te() {
        let (mib, gib) = (1024u64 * 1024, 1024u64 * 1024 * 1024);
        let util_prof = |w| RegimeWeightProfile { total_weight_bytes: w, pinned_weight_bytes: w, max_block_bytes: 0, tiled_activation_bytes: 0 };
        // Tiny utility models demand exact DevicePrepPlan bytes (no 2 GiB safety floor!).
        assert_eq!(plan_required_free_vram_bytes(&unit_plan(450 * mib, 62 * mib), util_prof(450 * mib), varena::ExecutionRegime::FullResident, 0, false, 80 * gib), 512 * mib);
        assert_eq!(plan_required_free_vram_bytes(&unit_plan(1200 * mib, 336 * mib), util_prof(1200 * mib), varena::ExecutionRegime::FullResident, 0, false, 80 * gib), 1536 * mib);
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn enforce_host_ram_budget_excluding_protects_incoming_runner_and_prewarm_slabs() {
        use crate::warm_cache::WarmRunnerKey;

        let _budget_guard = crate::worker_state::lock_global_pinned_host_budget_for_test();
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
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            }))
        };

        let mut probe = ExecutorSession::new(ServerConfig {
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
            host_ram_budget_bytes: Some(one_size),
            ..ServerConfig::default()
        });
        assert!(session.handle_command(sample_start_command()).unwrap().ok);
        assert!(session.handle_command(load_cmd("incoming")).unwrap().ok);
        assert!(session.handle_command(load_cmd("sibling")).unwrap().ok);

        let key = WarmRunnerKey::new(
            "flux2",
            0,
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

        let _budget_guard = crate::worker_state::lock_global_pinned_host_budget_for_test();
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
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            }))
        };

        let mut probe = ExecutorSession::new(ServerConfig {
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
            host_ram_budget_bytes: Some(one_size),
            ..ServerConfig::default()
        });
        assert!(session.handle_command(sample_start_command()).unwrap().ok);
        assert!(session.handle_command(load_cmd("incoming")).unwrap().ok);
        assert!(session.handle_command(load_cmd("sibling")).unwrap().ok);

        let key = WarmRunnerKey::new(
            "flux2",
            0,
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
    fn pre_invoke_vram_relief_runs_varena_shortfall_first_without_sibling_loops() {
        let gib = 1024u64 * 1024 * 1024;
        let run = |init: u64, warm: bool, preserve_te: bool, satisfy_at: &str| {
            let steps = std::cell::RefCell::new(Vec::<&'static str>::new());
            let free = std::cell::RefCell::new(init);
            let record = |tag: &'static str| {
                steps.borrow_mut().push(tag);
                if tag == satisfy_at {
                    *free.borrow_mut() = 12 * gib;
                }
            };
            let relieved = run_pre_invoke_vram_relief(
                init,
                12 * gib,
                warm,
                preserve_te,
                || Some(*free.borrow()),
                |req| {
                    assert_eq!(req, 12 * gib);
                    record("varena");
                    Ok(if satisfy_at == "varena" { 8 * gib } else { 0 })
                },
                || record("llm"),
                || record("ulysses"),
                || record("vae"),
            )
            .expect("successful pre-invoke relief must return Ok");
            (relieved, steps.into_inner())
        };
        assert_eq!(run(12 * gib, false, true, "none"), (false, vec![]));
        assert_eq!(run(4 * gib, false, true, "varena"), (true, vec!["varena"]));
        assert_eq!(run(4 * gib, true, true, "ulysses"), (true, vec!["varena", "ulysses"]));
        assert_eq!(
            run(4 * gib, true, true, "none"),
            (true, vec!["varena", "ulysses", "vae", "llm"])
        );
        assert_eq!(run(4 * gib, true, false, "llm"), (true, vec!["varena", "llm"]));

        // S3 follow-up: reclaim errors MUST propagate cleanly as Err instead of collapsing into Ok(0).
        let err = run_pre_invoke_vram_relief(
            4 * gib,
            12 * gib,
            true,
            true,
            || Some(4 * gib),
            |_| Err(varena::Error::Poisoned("sticky fault".into())),
            || panic!("fallback must not run after fatal varena error"),
            || panic!("fallback must not run after fatal varena error"),
            || panic!("fallback must not run after fatal varena error"),
        )
        .expect_err("varena error must propagate out of pre-invoke relief");
        assert!(matches!(err, varena::Error::Poisoned(_)));
        assert!(matches!(
            map_varena_reclaim_invoke_err(err),
            InvokeError::Categorized {
                code: CUDA_CONTEXT_POISONED_CODE,
                ..
            }
        ));
    }

    #[test]
    fn compute_effective_host_ram_budget_bytes_respects_scheduler_credit_ceiling() {
        let gib = 1024u64 * 1024 * 1024;
        let (total, room) = ((128 * gib) as i64, (100 * gib) as i64);
        let phys_cap = varena::compute_host_cache_limit_bytes(Some(128 * gib), None) as u64;
        // Absent legacy credit (`None`) uses default 50% / explicit cap.
        assert_eq!(compute_effective_host_ram_budget_bytes(None, None, total, room, 0), 64 * gib);
        assert_eq!(compute_effective_host_ram_budget_bytes(Some(32 * gib), None, total, room, 0), 32 * gib);
        // Explicit zero credit (`Some(0)`) enforces a 0-byte ceiling even with explicit config!
        assert_eq!(compute_effective_host_ram_budget_bytes(None, Some(0), total, room, 0), 0);
        assert_eq!(compute_effective_host_ram_budget_bytes(Some(32 * gib), Some(0), total, room, 0), 0);
        // Positive credit clamps against physical cap and explicit cap.
        assert_eq!(compute_effective_host_ram_budget_bytes(None, Some(16 * gib), total, room, 0), 16 * gib);
        assert_eq!(compute_effective_host_ram_budget_bytes(None, Some(80 * gib), total, room, 0), 80 * gib);
        assert_eq!(compute_effective_host_ram_budget_bytes(None, Some(200 * gib), total, room, 0), phys_cap);
        assert_eq!(compute_effective_host_ram_budget_bytes(Some(32 * gib), Some(16 * gib), total, room, 0), 16 * gib);
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn invoke_host_ram_credit_caps_pinned_budget_and_enforces_warm_runner_ceiling() {
        use crate::warm_cache::WarmRunnerKey;

        let _budget_guard = crate::worker_state::lock_global_pinned_host_budget_for_test();
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2-credit.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();
        let load_named = |name: &str| match sample_load_command(&header_path) {
            Command::Load(mut load) => {
                load.construction = name.into();
                Command::Load(load)
            }
            _ => unreachable!(),
        };

        let mut session = ExecutorSession::new(ServerConfig::default());
        assert!(session.handle_command(sample_start_command()).unwrap().ok);
        assert!(session.handle_command(load_named("incoming")).unwrap().ok);
        assert!(session.handle_command(load_named("sibling")).unwrap().ok);
        let one_size = session.constructions["incoming"].estimated_host_ram_bytes().max(1);
        session.config.host_ram_budget_bytes = Some(one_size * 4);

        let key = WarmRunnerKey::new("flux2", 0, "p", "v", strassen::adapter::QuantPolicy::auto());
        for name in ["incoming", "sibling"] {
            session.constructions[name].warm_runner.insert(key.clone(), ());
            session.constructions[name].demote_warm_runner_to_ram(false);
        }
        assert_eq!(session.enforce_host_ram_budget_excluding(Some("incoming")), 0);

        let mib = 1024 * 1024;
        let phys_cap =
            varena::compute_host_cache_limit_bytes(varena::detect_total_host_ram_bytes(), None);
        let credit = (16 * mib) as u64;
        let expected_pinned = WorkerState::clamp_host_ram_credit_bytes(credit, phys_cap);
        varena::global_pinned_host_budget().set_limit_bytes(128 * mib);
        assert!(
            session
                .handle_command(make_test_prepare(
                    "req-credit",
                    "incoming",
                    "generate_turbo",
                    json!({"prompt": "cat"}),
                ))
                .unwrap()
                .ok
        );
        let invoke_cmd = match sample_invoke_command("req-credit", &dir.path().join("spool")) {
            Command::Invoke(mut inv) => {
                inv.construction = "incoming".into();
                inv.host_ram_credit_bytes = Some(credit);
                Command::Invoke(inv)
            }
            _ => unreachable!(),
        };
        assert!(session.handle_command(invoke_cmd).unwrap().ok);
        assert_eq!(session.worker_state.host_ram_credit_bytes(), Some(credit));
        assert_eq!(varena::global_pinned_host_budget().limit_bytes(), expected_pinned);
        assert!(varena::global_pinned_host_budget().try_reserve(expected_pinned + 1).is_none());
        assert_eq!(session.constructions["incoming"].warm_runner.residency(), Some(WarmResidency::HostRam));
        assert_eq!(session.constructions["sibling"].warm_runner.residency(), None);

        // Re-insert sibling and confirm `enforce_host_ram_budget_excluding` honors `one_size` credit.
        session.constructions["sibling"].warm_runner.insert(key.clone(), ());
        session.constructions["sibling"].demote_warm_runner_to_ram(false);
        session.worker_state.set_host_ram_credit_bytes(one_size);
        assert_eq!(session.enforce_host_ram_budget_excluding(Some("incoming")), 1);
        assert_eq!(session.constructions["sibling"].warm_runner.residency(), None);

        // Warm worker reuse with explicit `Some(0)` credit MUST drop its previous ceiling to 0
        // and evict ALL warm host-RAM runners immediately (`S2`).
        session.constructions["sibling"].warm_runner.insert(key.clone(), ());
        session.constructions["sibling"].demote_warm_runner_to_ram(false);
        session.worker_state.set_host_ram_credit_bytes(credit);
        assert_eq!(varena::global_pinned_host_budget().limit_bytes(), expected_pinned);
        assert!(
            session
                .handle_command(make_test_prepare(
                    "req-credit-zero",
                    "incoming",
                    "generate_turbo",
                    json!({"prompt": "cat"}),
                ))
                .unwrap()
                .ok
        );
        let zero_invoke_cmd = match sample_invoke_command("req-credit-zero", &dir.path().join("spool")) {
            Command::Invoke(mut inv) => {
                inv.construction = "incoming".into();
                inv.host_ram_credit_bytes = Some(0);
                Command::Invoke(inv)
            }
            _ => unreachable!(),
        };
        assert!(session.handle_command(zero_invoke_cmd).unwrap().ok);
        assert_eq!(session.worker_state.host_ram_credit_bytes(), Some(0));
        assert_eq!(varena::global_pinned_host_budget().limit_bytes(), 0);
        assert_eq!(session.vram_authority.host_ram_budget_bytes(), 0);
        assert!(varena::global_pinned_host_budget().try_reserve(1).is_none());
        assert_eq!(session.constructions["incoming"].warm_runner.residency(), None);
        assert_eq!(session.constructions["sibling"].warm_runner.residency(), None);

        // Absent legacy credit (`None`) leaves the current ceiling untouched (no-override default).
        session.worker_state.set_host_ram_credit_bytes(credit);
        session.constructions["incoming"].warm_runner.insert(key, ());
        session.constructions["incoming"].demote_warm_runner_to_ram(false);
        assert!(
            session
                .handle_command(make_test_prepare(
                    "req-credit-legacy",
                    "incoming",
                    "generate_turbo",
                    json!({"prompt": "cat"}),
                ))
                .unwrap()
                .ok
        );
        let legacy_invoke_cmd = match sample_invoke_command("req-credit-legacy", &dir.path().join("spool")) {
            Command::Invoke(mut inv) => {
                inv.construction = "incoming".into();
                inv.host_ram_credit_bytes = None;
                Command::Invoke(inv)
            }
            _ => unreachable!(),
        };
        assert!(session.handle_command(legacy_invoke_cmd).unwrap().ok);
        assert_eq!(session.worker_state.host_ram_credit_bytes(), Some(credit));
        assert_eq!(varena::global_pinned_host_budget().limit_bytes(), expected_pinned);
        assert_eq!(
            session.constructions["incoming"].warm_runner.residency(),
            Some(WarmResidency::HostRam)
        );
    }

    #[test]
    fn start_shared_plumbs_into_session_shared_gpu() {
        let mut session = ExecutorSession::new(ServerConfig {
            ..ServerConfig::default()
        });
        assert!(!session.shared_gpu);

        let shared_reply = session.on_start(executor_api::Start {
            devices: "cuda:0,cuda:1".into(),
            application: "flux_2:app".into(),
            package_interface: PathBuf::new(),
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

    #[test]
    fn select_minimax_h3_checkpoints_prefers_ref2va_override_slots_on_ref2va_trunk() {
        use minimax_h3::MinimaxH3Variant;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata,
            Tensor as TfsTensor,
        };

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path().join("store")).unwrap();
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
            model: ResolvedCheckpoint::from_dit(Box::new(minimax_h3::MinimaxH3Model::fl2va())),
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
            text_encoder_model_name: None,
            tokenizer: None,
            tokenizer_2: None,
            slots,
            store_root: None,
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
    fn h3_plate_slot_requires_the_exact_bound_source_and_skips_unselected_headers() {
        use minimax_h3::plates::PlateMode;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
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
        let store = Store::shared(dir.path()).unwrap();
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
        let store = Store::shared(dir.path()).unwrap();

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
        };

        let source_slots = open_invoke_source_checkpoints(&invoke, &loaded_slots, None)
            .expect("open edit_lora from Invoke.sources");
        assert_eq!(source_slots.len(), 1);
        assert_eq!(source_slots[0].0, "edit_lora");
        assert_eq!(source_slots[0].1.id().sha256, edit_ck.id().sha256);

        // Feed into `extract_plugin_lora_slots` + `load_transformer_lora_set`:
        // edit mode (`edit_lora: 1.0`) MUST select `edit_lora` and load its LoRA layer delta;
        // T2I (no activations) MUST exclude it.
        let mut edit_activations = BTreeMap::new();
        edit_activations.insert("edit_lora".to_owned(), 1.0_f32);
        let edit_loras = crate::lora_slots::extract_plugin_lora_slots(
            &primary_ck,
            loaded_slots
                .iter()
                .filter(|(k, _)| !is_slot_unbound(&invoke, k))
                .map(|(k, s)| (k.as_str(), &s.checkpoint))
                .chain(source_slots.iter().map(|(k, ck)| (k.as_str(), ck))),
            &edit_activations,
        );
        assert_eq!(edit_loras.len(), 1);
        assert_eq!(edit_loras[0].0, "edit_lora");
        let lora_set = crate::lora_slots::load_transformer_lora_set("MOSS-Image", &edit_loras)
            .expect("load chinoll-style model-component edit_lora");
        assert_eq!(lora_set.len(), 1);
        assert_eq!(lora_set.deltas_for("layers.0.proj.q").len(), 1);

        let t2i_loras = crate::lora_slots::extract_plugin_lora_slots(
            &primary_ck,
            loaded_slots
                .iter()
                .filter(|(k, _)| !is_slot_unbound(&invoke, k))
                .map(|(k, s)| (k.as_str(), &s.checkpoint))
                .chain(source_slots.iter().map(|(k, ck)| (k.as_str(), ck))),
            &BTreeMap::new(),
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
            "non-store store_root must never be mutated by Store::shared"
        );
    }

    #[test]
    fn estimated_gpu_weight_bytes_excludes_optional_companions_and_weights_only_slots() {
        use tensorfs::format::{ClassRef, Component, Config, Header, Metadata, ObjectRef};

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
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
        let model = resolve_checkpoint(flux2_ck.header()).unwrap();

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
            text_encoder_model_name: None,
            tokenizer: None,
            tokenizer_2: None,
            slots,
            store_root: None,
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
            loaded.default_peak_vram_bytes(),
            expected,
            "default_peak_vram_bytes must likewise exclude inactive optional companion slots"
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
    fn resolve_orbit_orb360_lora_from_weights_refuses_when_unbound_and_extracts_safetensors() {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Tensor};

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        // 1. Missing `orb360` LoRA MUST fail loudly (P1-3).
        let empty_weights = strassen_model::WeightSlots::new();
        let err = minimax_h3::plugin_video_exec::resolve_orbit_orb360_lora_from_weights(
            &empty_weights,
        )
        .expect_err("expected explicit refusal when orb360 LoRA is missing")
        .to_string();
        assert!(
            err.to_ascii_lowercase().contains("orb360"),
            "missing orb360 LoRA must refuse explicitly, got: {err}"
        );

        // 2. Bound `invoke_source.lora` resolves through `MinimaxH3Plugin`'s Orbit exec helper
        //    and extracts valid safetensors bytes!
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
        let lora_ck = Arc::new(store.checkpoint_by_digest(&lora_ref.sha256).unwrap());
        let mut weights = strassen_model::WeightSlots::new();
        weights.insert_checkpoint("invoke_source.lora", lora_ck, None);
        let resolved_ck =
            minimax_h3::plugin_video_exec::resolve_orbit_orb360_lora_from_weights(&weights)
                .expect("bound invoke_source.lora must resolve");
        let extracted_bytes =
            minimax_h3::checkpoints::extract_orb360_lora_safetensors(&resolved_ck)
                .expect("extract orb360 safetensors");
        assert!(extracted_bytes.len() > raw_a.len());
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
    fn map_reply_reports_gpu_ram_and_cross_gpu_vram_authority_residency() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2-residency.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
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
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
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
        // True-residency contract (`cr-358`): an uninvoked cold construction with no loaded
        // `warm_runner` reports `Cold` even after `Map(Level::Gpu)` instead of phantom `Gpu`.
        assert!(snap.iter().any(|r| {
            r.construction == "model-a" && r.gpu == 0 && r.tier == ResidencyTier::Cold
        }));
        assert!(!snap.iter().any(|r| {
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

        // `Map(Ram)` on an uninvoked cold construction also stays `Cold` (never phantom `Ram`).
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
            r.construction == "model-a" && r.gpu == 0 && r.tier == ResidencyTier::Cold
        }));
        assert!(!snap.iter().any(|r| {
            r.construction == "model-a" && r.gpu == 0 && r.tier == ResidencyTier::Gpu
        }));
        assert!(!snap.iter().any(|r| {
            r.construction == "model-a" && r.gpu == 0 && r.tier == ResidencyTier::Ram
        }));
    }

    #[test]
    fn late_cancel_after_request_ended_does_not_leak_registry_entry() {
        let registry: Mutex<BTreeMap<String, Arc<AtomicBool>>> = Mutex::new(BTreeMap::new());
        let flag = acquire_cancel_flag(&registry, "req-active");
        assert!(!flag.load(Ordering::Acquire));
        mark_cancelled(&registry, "req-active");
        assert!(flag.load(Ordering::Acquire));
        clear_cancel_flag(&registry, "req-active");
        assert!(registry.lock().unwrap().is_empty());

        // Late Cancel arriving after `req-active` ended (or for an unknown id) adds nothing.
        mark_cancelled(&registry, "req-active");
        mark_cancelled(&registry, "req-unknown");
        assert!(registry.lock().unwrap().is_empty());
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn on_map_ram_does_not_resurrect_host_ram_when_budget_evicts_to_cold() {
        use crate::warm_cache::WarmRunnerKey;

        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2-zero-budget.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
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
                        snapshot: header_path.to_string_lossy().into_owned(),
                        ..Default::default()
                    }],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
                })))
                .unwrap()
                .ok
        );

        let gpu0 = session
            .vram_authority()
            .get_or_create_device(0, 80 * 1024 * 1024 * 1024);
        let key = WarmRunnerKey::new(
            "flux2",
            0,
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
        let worker_state = WorkerState::new(&[0]);
        let cfg = ServerConfig::default();

        let mut lane_a = ExecutorSession::with_worker_state(
            cfg.clone(),
            Arc::clone(&worker_state),
            Some("cuda:0".into()),
        );
        let mut lane_b = ExecutorSession::with_worker_state(
            cfg,
            Arc::clone(&worker_state),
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
                        snapshot: header_path.to_string_lossy().into_owned(),
                        ..Default::default()
                    }],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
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
                        snapshot: header_path.to_string_lossy().into_owned(),
                        ..Default::default()
                    }],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
                })))
                .unwrap()
                .ok
        );

        let gpu0 = worker_state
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

        drop(lane_a);
        assert!(gpu0.model("fibo-2-c").is_none());
        assert_eq!(gpu0.snapshot().gpu_model_count, 1);
        assert_eq!(
            gpu0.model("qwen-img-c").map(|m| m.residency),
            Some(ModelResidencyTier::Gpu)
        );

        drop(lane_b);
        assert!(gpu0.model("qwen-img-c").is_none());
        assert_eq!(gpu0.snapshot().gpu_model_count, 0);
    }

    #[test]
    fn on_map_ram_updates_vram_authority_to_zero_gpu_models_and_shutdown_disarms_shared_daemon() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("fibo2-map-ram.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();
        let worker_state = WorkerState::new(&[0]);
        let cfg = ServerConfig::default();

        let mut lane = ExecutorSession::with_worker_state(
            cfg,
            Arc::clone(&worker_state),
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
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            })))
            .unwrap()
            .ok
        );

        let gpu0 = worker_state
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

        let dev0_llm = worker_state.llm_client_for_gpu(0);
        *dev0_llm.shared_daemon.lock().unwrap() = Some((
            dir.path().join("cozy-llama-gpu0.ipc"),
            std::process::id(),
        ));
        assert!(dev0_llm.shared_daemon_target().is_some());
        worker_state.shutdown_all_llm_clients();
        assert!(
            dev0_llm.shared_daemon_target().is_none(),
            "shutdown_all_llm_clients must disarm and tear down remembered shared sidecars"
        );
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
            fn ensure_objects(
                &self,
                _checkpoint_id: &str,
                _objects: &[String],
            ) -> tensorfs::store::Result<()> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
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
    fn estimate_reference_tokens_uses_16px_latent_stride_per_reference_image() {
        assert_eq!(estimate_reference_tokens(1024, 1024, 0), 0);
        assert_eq!(estimate_reference_tokens(1024, 1024, 1), 4096);
        assert_eq!(estimate_reference_tokens(1024, 1024, 2), 8192);
        assert_eq!(estimate_reference_tokens(2048, 2048, 1), 16384);
    }

    #[test]
    fn estimate_ideogram46_reference_tokens_uses_snapped_32px_stride_not_16x_overestimate() {
        use crate::media_io::ImageInputSource;

        assert_eq!(estimate_ideogram46_reference_tokens(2048, 2048, &[]), 0);

        // 2048² output with one 1024² source reference: exact 1,024 tokens (vs 16,384 under the
        // generic 16px-stride output-dims estimate — a 16× overestimate!).
        let ref_1024 = ImageInputSource::InlineRgb {
            width: 1024,
            height: 1024,
            rgb: Vec::new(),
        };
        assert_eq!(
            estimate_ideogram46_reference_tokens(2048, 2048, std::slice::from_ref(&ref_1024)),
            1024
        );
        // Non-multiple-of-32 source (1000x1000) snaps to 992x992 -> 31*31 = 961 tokens.
        let ref_1000 = ImageInputSource::InlineRgb {
            width: 1000,
            height: 1000,
            rgb: Vec::new(),
        };
        assert_eq!(
            estimate_ideogram46_reference_tokens(2048, 2048, &[ref_1024, ref_1000]),
            1024 + 961
        );
        // Unresolved Ref prior to staging still uses 32px stride on output dims (4,096 vs 16,384).
        let unresolved = ImageInputSource::Ref {
            field: "references[0]".into(),
            value: "sha256:deadbeef".into(),
        };
        assert_eq!(
            estimate_ideogram46_reference_tokens(2048, 2048, &[unresolved]),
            4096
        );
        // Multiple huge references clamp cleanly to IDEOGRAM46_MAX_REFERENCE_TOKENS (20,480).
        let huge = ImageInputSource::InlineRgb {
            width: 8192,
            height: 8192,
            rgb: Vec::new(),
        };
        assert_eq!(
            estimate_ideogram46_reference_tokens(2048, 2048, &[huge.clone(), huge]),
            ideogram_4_6::IDEOGRAM46_MAX_REFERENCE_TOKENS as u32
        );
    }

    #[test]
    fn fibo2_ref_edit_and_hires_dry_run_tapes_scale_device_prep_plan_headroom() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        let plugin = fibo_2::Fibo2Plugin::new();
        let empty_slots = strassen_model::WeightSlots::new();

        let t2i_geom = DenoiseGeometry::image_1024();
        let ref_geom = DenoiseGeometry::image_1024()
            .with_reference_tokens(estimate_reference_tokens(1024, 1024, 1));
        let hires_geom = DenoiseGeometry::image(2048, 2048);
        assert_eq!(ref_geom.reference_tokens, 4096);

        let build_plan = |geom: &DenoiseGeometry| {
            let mut tape = <fibo_2::Fibo2Plugin as strassen_model::ModelPlugin>::build_dry_run_tape(
                &plugin,
                SmArch::Sm89,
                1,
                0,
                geom,
                &empty_slots,
            )
            .expect("fibo-2 dry-run tape");
            // Simulate non-streamed base pinned weights + bundled VAE (168 MiB) without
            // overwriting model-recorded `tape.persistent_bytes`.
            tape.persistent_bytes = tape.persistent_bytes.saturating_add(168 * mib);
            DevicePrepPlan::prepare(&tape, &OfflineUnknownResolver, 1)
        };

        let t2i_plan = build_plan(&t2i_geom);
        let ref_plan = build_plan(&ref_geom);
        let hires_plan = build_plan(&hires_geom);

        assert!(
            ref_plan.working_activation_bytes() > t2i_plan.working_activation_bytes(),
            "doubled ref-edit token sequence must increase DevicePrepPlan working activations ({} vs {})",
            ref_plan.working_activation_bytes(),
            t2i_plan.working_activation_bytes()
        );
        assert!(
            hires_plan.working_activation_bytes() > t2i_plan.working_activation_bytes(),
            "4 MP geometry must increase DevicePrepPlan working activations ({} vs {})",
            hires_plan.working_activation_bytes(),
            t2i_plan.working_activation_bytes()
        );

        let rtx5090_total = 32 * gib;
        let fibo_profile = RegimeWeightProfile {
            total_weight_bytes: 15 * gib + 410 * mib,
            pinned_weight_bytes: 256 * mib,
            max_block_bytes: 512 * mib,
            tiled_activation_bytes: t2i_plan.working_activation_bytes(),
        };

        let t2i_required = plan_required_free_vram_bytes(
            &t2i_plan,
            fibo_profile,
            varena::ExecutionRegime::FullResident,
            0,
            false,
            rtx5090_total,
        );
        let ref_required = plan_required_free_vram_bytes(
            &ref_plan,
            fibo_profile,
            varena::ExecutionRegime::FullResident,
            0,
            false,
            rtx5090_total,
        );
        let hires_required = plan_required_free_vram_bytes(
            &hires_plan,
            fibo_profile,
            varena::ExecutionRegime::FullResident,
            0,
            false,
            rtx5090_total,
        );
        assert!(
            ref_required > t2i_required,
            "Ref Edit cold DevicePrepPlan headroom ({ref_required}) must exceed T2I ({t2i_required})"
        );
        assert!(
            hires_required > t2i_required,
            "4 MP cold DevicePrepPlan headroom ({hires_required}) must exceed 1 MP T2I ({t2i_required})"
        );

        let t2i_warm = plan_required_free_vram_bytes(
            &t2i_plan,
            fibo_profile,
            varena::ExecutionRegime::FullResident,
            fibo_profile.total_weight_bytes,
            true,
            rtx5090_total,
        );
        let ref_warm = plan_required_free_vram_bytes(
            &ref_plan,
            fibo_profile,
            varena::ExecutionRegime::FullResident,
            fibo_profile.total_weight_bytes,
            true,
            rtx5090_total,
        );
        assert!(
            ref_warm > t2i_warm,
            "warm Fibo-2 Ref Edit headroom ({ref_warm}) must exceed warm T2I ({t2i_warm})"
        );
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

        // 1. Isolated worker advertises `cozy-wasm-gpu-worker/...`, `option_b_worker == 0`,
        //    and requires `wasm_module` in `Start`.
        let mut isolated = ExecutorSession::new(ServerConfig {
            isolated_custom_gpu_kernel_worker: true,
            ..ServerConfig::default()
        });
        let hello = isolated.on_hello();
        assert!(hello.ok);
        assert_eq!(hello.hello.option_b_worker, 0);
        assert_eq!(
            hello.hello.sidecar_schema_hash, None,
            "Hello must not fabricate compile-time SIDECAR_SCHEMA_HASH when no sidecar is configured or loaded"
        );
        assert_eq!(hello.hello.sidecar_sha256, None);
        assert!(
            hello
                .hello
                .runtime_version
                .starts_with("cozy-wasm-gpu-worker/")
        );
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
                model_binding_path: "run.models.m".into(),
                model_parameter_name: "m".into(),
                components: vec![],
                store: String::new(),
                snapshot: String::new(),
                tree: None,
                release: String::new(),
                package: "acme/custom".into(),
                model: String::new(),
                view: None,
                homes: Default::default(),
            }],
            attention_pin: String::new(),
            store_leases: Vec::new(),
        });
        assert!(!load_refused.ok);
        assert_eq!(load_refused.code, "custom_gpu_kernel_isolation_required");
    }

    #[test]
    fn hello_reports_real_on_disk_sidecar_sha256_and_tracks_modifications() {
        let dir = tempfile::tempdir().expect("tempdir");
        let name = if cfg!(target_os = "macos") {
            "strassen_kernels_apple.metallib".to_owned()
        } else {
            SmArch::Sm120.sidecar_filename()
        };
        let file = dir.path().join(name);
        fs::write(&file, b"authentic-sidecar-bytes-v1").expect("write v1");
        let session = ExecutorSession::new(ServerConfig {
            sidecar_path: Some(dir.path().to_path_buf()),
            ..ServerConfig::default()
        });
        let h1 = session.on_hello();
        assert!(h1.ok && h1.hello.sidecar_schema_hash.is_none());
        #[cfg(feature = "cuda")]
        {
            // Under `--features cuda`, ASCII bytes fail `dlopen`/ABI verification; `Hello` MUST NOT
            // report an unloaded/failed on-disk file's digest as a loaded sidecar (`#5159`).
            assert_eq!(h1.hello.sidecar_sha256, None);
        }
        #[cfg(not(feature = "cuda"))]
        {
            let sha_v1 = strassen::internal::kernels::pins::sha256_file(&file).expect("sha v1");
            assert_eq!(h1.hello.sidecar_sha256.as_deref(), Some(sha_v1.as_str()));
            fs::write(&file, b"tampered-or-stale-sidecar-bytes-v2").expect("write v2");
            let sha_v2 = strassen::internal::kernels::pins::sha256_file(&file).expect("sha v2");
            assert_ne!(sha_v1, sha_v2);
            let h2 = session.on_hello();
            assert_eq!(h2.hello.sidecar_sha256.as_deref(), Some(sha_v2.as_str()));
            assert_eq!(h2.hello.sidecar_schema_hash, None);
        }
    }

    #[test]
    fn summarize_plan_unknowns_groups_distinct_causes_and_surfaces_in_admission_frame() {
        assert_eq!(summarize_plan_unknowns(&[], None), "");
        let mut tape = DryRunTape::new("diag-test");
        let sdpa_tag = "sdpa:b=1,sq=4096,sk=4096,hq=24,hkv=24,d=128,causal=0,dtype=bf16";
        let conv_tag = "conv2d:n=1,ci=128,hi=128,wi=128,co=128,kh=3,kw=3";
        let mk = |op: usize, kernel: Option<&str>, ws: Option<u64>, r: &str| PlanUnknown {
            op_index: Some(op),
            category: "vendor_workspace".into(),
            reason: r.into(),
            op_name: None,
            descriptor: None,
            kernel: kernel.map(str::to_owned),
            workspace_bytes: ws,
        };
        let mut unknowns = Vec::new();
        for _ in 0..40 {
            let idx = tape.ops.len();
            tape.record_op(TapeOp::new("sdpa", vec![vec![1, 24, 4096, 128]], vec![vec![1, 24, 4096, 128]], strassen::tensor::DType::Bf16).with_vendor_plan(sdpa_tag));
            unknowns.push(mk(idx, Some("cudnn_sdpa"), None, "cuDNN declined shape"));
        }
        for _ in 0..20 {
            let idx = tape.ops.len();
            tape.record_op(TapeOp::new("conv2d", vec![vec![1, 128, 128, 128]], vec![vec![1, 128, 128, 128]], strassen::tensor::DType::Bf16).with_vendor_plan(conv_tag));
            unknowns.push(mk(idx, Some("cudnn_conv2d"), Some(4096), "cuDNN conv declined"));
        }
        for (op_name, tag, kernel, r) in [
            ("conv3d", "conv3d:n=1", Some("cudnn_conv3d"), "cause-c"),
            ("conv3d", "conv3d:n=1", Some("cudnn_conv3d"), "cause-c"),
            ("sdpa_causal", "sdpa:causal=1", Some("cudnn_sdpa_causal"), "cause-d"),
            ("conv2d_f16", "conv2d:dtype=f16", None, "cause-e"),
        ] {
            let idx = tape.ops.len();
            tape.record_op(TapeOp::new(op_name, vec![vec![1]], vec![vec![1]], strassen::tensor::DType::Bf16).with_vendor_plan(tag));
            unknowns.push(mk(idx, kernel, None, r));
        }

        let summary = summarize_plan_unknowns(&unknowns, Some(&tape));
        assert_eq!(
            summary,
            format!(
                "40x [vendor_workspace op_index=0 op=sdpa descriptor={sdpa_tag} kernel=cudnn_sdpa workspace=unknown] cuDNN declined shape; \
                 20x [vendor_workspace op_index=40 op=conv2d descriptor={conv_tag} kernel=cudnn_conv2d workspace=4096B] cuDNN conv declined; \
                 2x [vendor_workspace op_index=60 op=conv3d descriptor=conv3d:n=1 kernel=cudnn_conv3d workspace=unknown] cause-c; \
                 ... (+2 more distinct cause(s))"
            )
        );

        let err = DeviceAdmissionError {
            kind: AdmissionError::UnresolvedUnknowns { unknowns },
            gpu_id: Some(0),
            gpu_uuid: None,
        };
        let frame = invoke_admission_error_to_frame_with_summary(
            err,
            Some(&summary),
            "req-unk-diag".into(),
            "qwen-image-2",
            60,
            0,
            Instant::now(),
        )
        .unwrap();
        let outcome = frame.outcome.as_ref().expect("outcome");
        assert_eq!(outcome.code, "unresolved_plan_unknowns");
        assert!(
            outcome.message.contains("64 unresolved unknown(s)")
                && outcome.message.contains("op_index=0 op=sdpa")
                && outcome.message.contains(sdpa_tag)
                && outcome.message.contains("kernel=cudnn_sdpa workspace=unknown")
                && outcome.message.contains("20x [vendor_workspace op_index=40 op=conv2d")
                && outcome.message.contains("kernel=cudnn_conv2d workspace=4096B")
        );
        assert_eq!(frame.fields["unresolved_count"], json!(64));
        assert_eq!(frame.fields["unresolved_summary"], json!(summary));
    }

    #[test]
    fn cuda_resolver_returns_typed_error_and_telemetry_records_planned_kernels() {
        let mut tape = DryRunTape::new("sdpa-needs-cuda");
        tape.record_op(TapeOp::new("sdpa", vec![], vec![vec![1, 64, 8, 128]], strassen::tensor::DType::Bf16).with_vendor_plan("sdpa:b=1,sq=64,sk=64,hq=8,hkv=8,d=128,causal=0,dtype=bf16"));
        assert!(matches!(resolve_cuda_workspace_resolver_with("c1", 0, &tape, None, false, || unreachable!(), |_, _| unreachable!()), Err(CudaWorkspaceResolverError::MissingConstruction { .. })) && matches!(resolve_cuda_workspace_resolver_with("c1", 0, &tape, None, true, || Err("no sidecar".into()), |_, _| unreachable!()), Err(CudaWorkspaceResolverError::ProbeFailed { ref detail, .. }) if detail == "no sidecar") && matches!(resolve_cuda_workspace_resolver_with("c1", 0, &tape, None, true, || Ok((0, PathBuf::from("sm120.so"))), |_, _| Err("cuCtxCreate OOM".into())), Err(CudaWorkspaceResolverError::EngineInitFailed { ref detail, .. }) if detail == "cuCtxCreate OOM") && resolve_cuda_workspace_resolver_with("c1", 0, &DryRunTape::new("empty"), None, false, || unreachable!(), |_, _| unreachable!()).is_ok());
        let (scope, planned, mut frame) = (strassen::telemetry::enter_scope(), BTreeMap::from([("flash_attention_d128_causal".into(), 32usize), ("cudnn_conv2d".into(), 2usize)]), Frame::default());
        strassen::telemetry::record_planned_kernel_counts(&planned);
        let snap = scope.snapshot();
        attach_invoke_telemetry(&mut frame, "req-b1", "qwen", "generate", "", Some(0), &[0], None, SmArch::Sm120, &snap, &[], &[], 12.0);
        let obs = frame.observations.as_array().expect("observations");
        assert!(snap.planned_kernel_counts == planned && frame.metrics.as_ref().unwrap().planned_kernel_counts == planned && obs.iter().any(|o| o["name"] == "attention.planned" && o["value"] == "flash-attention-d128-causal" && o["fields"]["calls"] == 32) && obs.iter().any(|o| o["name"] == "kernel.planned" && o["value"] == "cudnn_conv2d" && o["fields"]["calls"] == 2));
    }

    #[test]
    fn loaded_sidecar_identity_path_matching_survives_unlinked_file_and_isolates_custom_workers() {
        let dir = Path::new("/tmp/cozy-sidecars");
        let file = dir.join("libstrassen_kernels_sm89.so");
        let sibling_dir = Path::new("/tmp/cozy-sidecars-v2");
        assert!(loaded_sidecar_identity_matches_configured_path(&file, Some(&file), false));
        assert!(loaded_sidecar_identity_matches_configured_path(&file, Some(dir), false));
        assert!(!loaded_sidecar_identity_matches_configured_path(&file, Some(sibling_dir), false));
        assert!(loaded_sidecar_identity_matches_configured_path(&file, None, false));
        assert!(!loaded_sidecar_identity_matches_configured_path(&file, None, true));
        assert!(loaded_sidecar_identity_matches_configured_path(&file, Some(&file), true));
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[test]
    fn hello_reports_loaded_sidecar_digest_even_after_on_disk_file_is_replaced() {
        use strassen::internal::kernels::abi::{
            KERNEL_TABLE_SLOT_COUNT, RawKernelTable, SIDECAR_ABI_VERSION, SIDECAR_SCHEMA_HASH,
            SIDECAR_TARGET_OS_LINUX,
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let so_path = dir.path().join(SmArch::Sm89.sidecar_filename());
        let struct_size = std::mem::size_of::<RawKernelTable>();
        let compile_mock = |out: &Path, build_tag: u32, schema_hash: u64| {
            let src = dir.path().join(format!("mock_sm89_{build_tag}.c"));
            let code = format!(
                r#"
#include <stdint.h>
static int dummy_fn(void) {{ return {build_tag}; }}
typedef struct {{
    uint32_t abi_version;
    uint32_t struct_size;
    uint64_t schema_hash;
    uint32_t built_sm;
    uint32_t built_os;
    void* slots[{KERNEL_TABLE_SLOT_COUNT}];
}} FakeKernelTable;

static FakeKernelTable kTable;
__attribute__((constructor)) static void init_table(void) {{
    kTable.abi_version = {SIDECAR_ABI_VERSION}u;
    kTable.struct_size = {struct_size}u;
    kTable.schema_hash = 0x{schema_hash:016x}ULL;
    kTable.built_sm = 89u;
    kTable.built_os = {SIDECAR_TARGET_OS_LINUX}u;
    for (unsigned i = 0; i < {KERNEL_TABLE_SLOT_COUNT}u; ++i) {{
        kTable.slots[i] = (void*)&dummy_fn;
    }}
}}
const FakeKernelTable* kernel_table(void) {{ return &kTable; }}
"#
            );
            fs::write(&src, code).expect("write mock C source");
            let status = std::process::Command::new("cc")
                .args(["-shared", "-fPIC", "-o"])
                .arg(out)
                .arg(&src)
                .status()
                .expect("invoke cc");
            assert!(status.success(), "cc failed compiling mock sidecar");
        };
        compile_mock(&so_path, 1, SIDECAR_SCHEMA_HASH);

        let sha_loaded =
            strassen::internal::kernels::pins::sha256_file(&so_path).expect("hash loaded so");
        let expected_schema = format!("0x{SIDECAR_SCHEMA_HASH:016x}");
        let session = ExecutorSession::new(ServerConfig {
            sidecar_path: Some(so_path.clone()),
            target_arch: SmArch::Sm89,
            target_arch_explicit: true,
            ..ServerConfig::default()
        });
        let h1 = session.on_hello();
        assert!(h1.ok);
        assert_eq!(h1.hello.sidecar_sha256.as_deref(), Some(sha_loaded.as_str()));
        assert_eq!(
            h1.hello.sidecar_schema_hash.as_deref(),
            Some(expected_schema.as_str())
        );

        // Atomically replace the on-disk file AFTER dlopen (never truncating the mapped inode
        // in place, which triggers SIGBUS on Linux); Hello must keep reporting the loaded handle.
        let staged_corrupt = dir.path().join("staged_corrupt.so");
        fs::write(&staged_corrupt, b"replaced-after-dlopen").expect("stage corrupt sidecar");
        fs::rename(&staged_corrupt, &so_path).expect("atomically replace sidecar on disk");
        let sha_disk =
            strassen::internal::kernels::pins::sha256_file(&so_path).expect("hash replaced file");
        assert_ne!(sha_loaded, sha_disk);

        let h2 = session.on_hello();
        assert!(h2.ok);
        assert_eq!(
            h2.hello.sidecar_sha256.as_deref(),
            Some(sha_loaded.as_str()),
            "Hello must report the in-process loaded sidecar digest, not re-hash the replaced file on disk"
        );
        assert_eq!(
            h2.hello.sidecar_schema_hash.as_deref(),
            Some(expected_schema.as_str())
        );

        // Atomic replacement on disk + fresh Engine/runtime sidecar load (`v2`): Hello must report
        // the handle actually loaded for dispatch (`v2`), not the stale Hello-stage `v1` handle.
        let staged_v2 = dir.path().join("staged_v2.so");
        compile_mock(&staged_v2, 2, SIDECAR_SCHEMA_HASH);
        fs::rename(&staged_v2, &so_path).expect("atomic replace with v2");
        let sha_v2 = strassen::internal::kernels::pins::sha256_file(&so_path).expect("hash v2");
        assert_ne!(sha_loaded, sha_v2);
        let _engine_bundle = strassen::internal::kernels::abi::KernelSidecarBundle::load_for_arch(
            &so_path,
            Some(SmArch::Sm89),
        )
        .expect("engine reload of v2 must succeed");
        let h3 = session.on_hello();
        assert!(h3.ok);
        assert_eq!(
            h3.hello.sidecar_sha256.as_deref(),
            Some(sha_v2.as_str()),
            "Hello must track the live sidecar handle reloaded by Engine for dispatch"
        );
        assert_eq!(
            h3.hello.sidecar_schema_hash.as_deref(),
            Some(expected_schema.as_str())
        );

        // Separate session pointing at an invalid-schema sidecar: load fails and Hello MUST NOT
        // return a disk-only digest or fake verified schema hash.
        let bad_dir = tempfile::tempdir().expect("bad tempdir");
        let bad_so = bad_dir.path().join(SmArch::Sm89.sidecar_filename());
        compile_mock(&bad_so, 3, SIDECAR_SCHEMA_HASH ^ 1);
        let bad_session = ExecutorSession::new(ServerConfig {
            sidecar_path: Some(bad_so),
            target_arch: SmArch::Sm89,
            target_arch_explicit: true,
            ..ServerConfig::default()
        });
        let h_bad = bad_session.on_hello();
        assert!(h_bad.ok);
        assert_eq!(h_bad.hello.sidecar_sha256, None);
        assert_eq!(h_bad.hello.sidecar_schema_hash, None);
    }

    #[test]
    fn default_denoise_geometry_budgets_4mp_image_defaults_via_dry_run_tapes() {
        // Owner decision (2026-12-18): all image generation/edit families default to 4 MP (2048x2048).
        for fam in [
            "p-h3-image",
            "minimax-h3-image",
            "qwen-image-2",
            "flux2",
            "flux3-klein",
            "krea2",
            "ideogram-4-6",
            "sdxl",
            "moss-image",
            "fibo-2",
            "anima",
            "hidream-o1",
            "hunyuan-image-3",
        ] {
            let g = default_denoise_geometry_for_family(fam);
            assert_eq!(
                (g.width, g.height),
                (2048, 2048),
                "{fam} must default to 4 MP (2048x2048) on load"
            );
        }

        // Real `Engine::dry_run` tapes naturally capture the 4 MP vs 1 MP peak difference with
        // zero per-family magic VAE tables.
        let host = crate::plugin_host::PluginHost::default_builtin();
        let empty = strassen_model::WeightSlots::new();
        let geom_1mp = DenoiseGeometry::image_1024();
        for fam in ["fibo-2", "flux2"] {
            let plugin = host.resolve(fam).expect("registered plugin");
            let g4 = default_denoise_geometry_for_family(fam);
            let t4 = plugin.build_dry_run_tape(SmArch::Sm89, 1, 0, &g4, &empty).unwrap();
            let t1 = plugin.build_dry_run_tape(SmArch::Sm89, 1, 0, &geom_1mp, &empty).unwrap();
            let p4 = DevicePrepPlan::prepare(&t4, &OfflineUnknownResolver, 1);
            let p1 = DevicePrepPlan::prepare(&t1, &OfflineUnknownResolver, 1);
            assert!(p4.working_activation_bytes() > p1.working_activation_bytes());
        }
    }

    #[test]
    fn required_vram_headroom_accounts_for_evicted_vmm_pages_on_warm_gpu_runner() {
        let gib = 1024u64 * 1024 * 1024;
        let (total_5090, weights) = (32 * gib, 20 * gib);
        let plan = unit_plan(gib, 4 * gib);
        let profile = RegimeWeightProfile { total_weight_bytes: weights, pinned_weight_bytes: gib, max_block_bytes: 512 * 1024 * 1024, tiled_activation_bytes: 2 * gib };
        let full_resident = plan_required_free_vram_bytes(&plan, profile, varena::ExecutionRegime::FullResident, weights, true, total_5090);
        let evicted_vmm = plan_required_free_vram_bytes(&plan, profile, varena::ExecutionRegime::FullResident, 0, true, total_5090);
        let cold = plan_required_free_vram_bytes(&plan, profile, varena::ExecutionRegime::FullResident, 0, false, total_5090);
        let partial = plan_required_free_vram_bytes(&plan, profile, varena::ExecutionRegime::FullResident, 8 * gib, true, total_5090);
        assert_eq!((full_resident, evicted_vmm, cold, partial), (4 * gib, 24 * gib, 24 * gib, 16 * gib));
    }

    #[test]
    fn non_vmm_utility_families_cannot_demote_to_host_ram_and_evict_to_cold() {
        for fam in ["bi-ref-net", "upscale-dat2", "face-identity"] {
            assert!(
                !family_supports_host_ram_demotion(fam),
                "non-VMM utility family `{fam}` must evict to Cold instead of stranding HostRam"
            );
        }
        for fam in ["flux2", "fibo-2", "krea2", "ideogram-4-6", "flux3-klein"] {
            assert!(family_supports_host_ram_demotion(fam));
        }
    }

    #[test]
    fn on_load_1mp_fallback_handles_schedule_window_shortfall_and_skips_video_and_sub_1mp() {
        // 1. `fallback_1mp_image_geometry` fires ONLY for >1 MP single-frame image defaults,
        //    preserving `text_tokens`, and returns `None` for video or <=1 MP defaults.
        let ph3_fb = fallback_1mp_image_geometry(&default_denoise_geometry_for_family("p-h3-image"))
            .expect("4 MP p-h3-image must offer 1 MP fallback");
        assert_eq!((ph3_fb.width, ph3_fb.height, ph3_fb.text_tokens), (1024, 1024, 128));
        assert!(fallback_1mp_image_geometry(&default_denoise_geometry_for_family("moss-image")).is_some());
        // Owner decision (2026-12-18): Fibo 2.0 defaults to 4 MP, so it offers 1 MP fallback;
        // <= 1 MP utilities (`bi-ref-net`, `relay-vsr`) return `None`.
        assert!(fallback_1mp_image_geometry(&default_denoise_geometry_for_family("fibo-2")).is_some());
        assert!(fallback_1mp_image_geometry(&default_denoise_geometry_for_family("bi-ref-net")).is_none());
        assert!(fallback_1mp_image_geometry(&default_denoise_geometry_for_family("relay-vsr")).is_none());
        for video_fam in ["minimax-h3", "ltx25", "hy-nomas", "kandinsky-6"] {
            assert!(
                fallback_1mp_image_geometry(&default_denoise_geometry_for_family(video_fam)).is_none(),
                "video family `{video_fam}` must never fall back to 1 MP image geometry"
            );
        }

        // 2. When `pinned + act_4mp < budget < pinned + act_4mp + max_block_bytes`,
        //    `VmmBudget::new` succeeds at 4 MP but `build_block_stream_schedule` fails; `on_load`
        //    must retry the full budget+schedule+verify pipeline at 1 MP and succeed!
        let flux_model = Flux2Model::dev();
        let weights = CheckpointResolver::synthetic_bf16(&flux_model).unwrap();
        let geom_4mp = default_denoise_geometry_for_family("flux2");
        let geom_1mp = fallback_1mp_image_geometry(&geom_4mp).unwrap();
        let mut dry_slots = strassen_model::WeightSlots::new();
        dry_slots.insert_resource("transformer_config", Arc::new(flux_model.config.clone()));
        let flux_plugin = flux_2::Flux2Plugin::new();
        let act_4mp = DevicePrepPlan::prepare(
            &<flux_2::Flux2Plugin as strassen_model::ModelPlugin>::build_dry_run_tape(
                &flux_plugin,
                SmArch::Sm120,
                1,
                0,
                &geom_4mp,
                &dry_slots,
            )
            .expect("flux2 4 MP dry-run tape"),
            &OfflineUnknownResolver,
            1,
        )
        .working_activation_bytes();
        let act_1mp = DevicePrepPlan::prepare(
            &<flux_2::Flux2Plugin as strassen_model::ModelPlugin>::build_dry_run_tape(
                &flux_plugin,
                SmArch::Sm120,
                1,
                0,
                &geom_1mp,
                &dry_slots,
            )
            .expect("flux2 1 MP dry-run tape"),
            &OfflineUnknownResolver,
            1,
        )
        .working_activation_bytes();
        let max_block = weights.blocks.iter().map(|b| b.aligned_bytes).max().unwrap();
        let tight_budget = weights.pinned.aligned_bytes + act_4mp + (max_block / 2);
        assert!(VmmBudget::new(tight_budget, weights.pinned.aligned_bytes, act_4mp).is_ok());
        assert!(tight_budget < weights.pinned.aligned_bytes + act_4mp + max_block);
        assert!(tight_budget > weights.pinned.aligned_bytes + act_1mp + max_block);

        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2-tight-fallback.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();
        let mut session = ExecutorSession::new(ServerConfig {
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
                        snapshot: biref_path.to_string_lossy().into_owned(),
                        ..Default::default()
                    }],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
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
            "bi-ref-net",
            1,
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
            session.constructions["biref-gpu1"].warm_runner.residency(),
            None,
            "evicted non-VMM runner must clear warm_runner residency to None"
        );
        let rec1 = gpu1
            .model("biref-gpu1")
            .expect("GPU 1 record must be updated via evicted_dev");
        assert_eq!(rec1.residency, ModelResidencyTier::Cold);
        assert_eq!(rec1.weight_vram_bytes, 0);
        assert_eq!(rec1.host_ram_bytes, 0);
        assert!(gpu0.model("biref-gpu1").is_none());

        // Second idempotent Map(Level::Ram) on already-Cold non-VMM construction must NOT
        // resurrect `ModelResidencyTier::HostRam`.
        let reply2 = session
            .handle_command(Command::Map(Map {
                construction: "biref-gpu1".into(),
                level: Level::Ram,
                ..Default::default()
            }))
            .unwrap();
        assert!(reply2.ok);
        assert_eq!(reply2.fields.get("residency"), Some(&json!("cold")));
        assert_eq!(session.constructions["biref-gpu1"].warm_runner.residency(), None);
        assert_eq!(
            gpu1.model("biref-gpu1").map(|r| r.residency),
            Some(ModelResidencyTier::Cold)
        );
    }

    #[test]
    fn hello_advertises_truthful_compiled_parallel_capabilities() {
        let mut session = ExecutorSession::new(ServerConfig {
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
                    project_scope: None,
                }),
                Command::Invoke(Box::new(invoke)),
            ],
            ServerConfig {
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
                    project_scope: None,
                }),
                sample_invoke_command("req-multi-start", &spool),
            ],
            ServerConfig {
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

    #[test]
    fn cr_359_invoke_refuses_raw_worker_paths_with_input_not_staged_and_allows_staged_inputs() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        // Write a real valid PNG on disk OUTSIDE `Invoke.inputs`.
        let real_png = dir.path().join("secret_worker_image.png");
        let rgb = vec![128u8; 16 * 16 * 3];
        fs::write(&real_png, strassen_media::image::encode_png_rgb(&rgb, 16, 16).unwrap()).unwrap();

        // 1. Passing a real worker path OR `/etc/passwd` in `image` without staging MUST fail
        //    with `outcome.terminal == "refused"` and `outcome.code == "input_not_staged"`.
        for (req_id, raw_ref) in [
            ("req-raw-png", real_png.to_string_lossy().into_owned()),
            ("req-etc-passwd", "/etc/passwd".to_owned()),
        ] {
            let spool = dir.path().join(format!("spool-{req_id}"));
            let frames = round_trip_commands(
                vec![
                    sample_start_command(),
                    sample_load_command(&header_path),
                    Command::PrepareRequest(PrepareRequest {
                        request_id: req_id.into(),
                        construction: "c1".into(),
                        entrypoint: "generate".into(),
                        payload: Json(json!({
                            "prompt": "restyle",
                            "image": raw_ref,
                            "width": 64,
                            "height": 64,
                            "steps": 1,
                        })),
                        attention_kernel: String::new(),
                        bits: 8,
                        input_metadata: BTreeMap::new(),
                        project_scope: None,
                    }),
                    Command::Invoke(Box::new(Invoke {
                        entrypoint: "generate".into(),
                        ..match sample_invoke_command(req_id, &spool) {
                            Command::Invoke(inv) => *inv,
                            _ => unreachable!(),
                        }
                    })),
                ],
                ServerConfig {
                    ..ServerConfig::default()
                },
            );
            let reply = frames.last().expect("invoke reply");
            assert!(reply.ok && reply.quiescent, "reply: {reply:?}");
            let outcome = reply.outcome.as_ref().expect("typed outcome");
            assert_eq!(outcome.terminal, "refused");
            assert_eq!(outcome.origin, "request");
            assert_eq!(outcome.code, executor_api::INPUT_NOT_STAGED_CODE);
        }

        // 2. Staging the exact same PNG in `Invoke.inputs` under its digest succeeds cleanly!
        let digest = format!("sha256:{}", "a".repeat(64));
        let spool_ok = dir.path().join("spool-staged-ok");
        let mut staged_inputs = BTreeMap::new();
        staged_inputs.insert(
            "image".to_owned(),
            executor_api::InputFile {
                local: real_png,
                media_type: "image/png".into(),
                digest: digest.clone(),
                length: 0,
                order: 0,
            },
        );
        let frames_ok = round_trip_commands(
            vec![
                sample_start_command(),
                sample_load_command(&header_path),
                Command::PrepareRequest(PrepareRequest {
                    request_id: "req-staged-ok".into(),
                    construction: "c1".into(),
                    entrypoint: "generate".into(),
                    payload: Json(json!({
                        "prompt": "restyle",
                        "image": digest,
                        "width": 64,
                        "height": 64,
                        "steps": 1,
                    })),
                    attention_kernel: String::new(),
                    bits: 8,
                    input_metadata: BTreeMap::new(),
                    project_scope: None,
                }),
                Command::Invoke(Box::new(Invoke {
                    entrypoint: "generate".into(),
                    inputs: staged_inputs,
                    ..match sample_invoke_command("req-staged-ok", &spool_ok) {
                        Command::Invoke(inv) => *inv,
                        _ => unreachable!(),
                    }
                })),
            ],
            ServerConfig {
                ..ServerConfig::default()
            },
        );
        let reply_ok = frames_ok.last().expect("invoke ok reply");
        assert!(reply_ok.ok && reply_ok.quiescent, "reply_ok: {reply_ok:?}");
        let outcome_ok = reply_ok.outcome.as_ref().expect("typed outcome");
        assert_ne!(
            outcome_ok.code,
            executor_api::INPUT_NOT_STAGED_CODE,
            "staged input must pass input staging validation: {outcome_ok:?}"
        );
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        assert_eq!(
            outcome_ok.code, "cuda_kernels_unavailable",
            "expected staged invoke to reach GPU dispatch: {outcome_ok:?}"
        );
    }

    #[test]
    fn preview_deadlines_cleans_up_on_invoke_exit_and_hello_reports_zero_previews() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = ExecutorSession::new(ServerConfig::default());
        let hello = state.on_hello();
        assert_eq!(hello.hello.previews, 0, "must not advertise previews when nothing emits frames");

        state.on_preview("req-live", 60_000);
        state.on_preview("req-expired", 0);
        assert!(state.preview_deadlines.contains_key("req-live"));
        assert!(!state.preview_deadlines.contains_key("req-expired"));

        let mut sink = Vec::<u8>::new();
        let invoke = match sample_invoke_command("req-live", dir.path()) {
            Command::Invoke(inv) => *inv,
            _ => unreachable!(),
        };
        let _ = state.on_invoke(invoke, &mut sink).unwrap();
        assert!(
            !state.preview_deadlines.contains_key("req-live"),
            "preview_deadlines must remove request_id on every on_invoke exit"
        );
    }

    #[test]
    fn gang_rank_regime_admission_fits_valid_multi_gpu_cards_and_refuses_impossible_floors() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        // Replaces legacy `gang_non_evictable_floor_bytes` subtraction helper with explicit
        // `varena::select_regime` admission across 6/16/24/48 GiB P=2, P=8, and impossible floors.
        for (usable, total_w, unsharded_act, ranks, expect_fits) in [
            (5 * GIB, 8 * GIB, 6 * GIB, 2, true),
            (15 * GIB, 24 * GIB, 18 * GIB, 2, true),
            (23 * GIB, 32 * GIB, 30 * GIB, 2, true),
            (47 * GIB, 70 * GIB, 50 * GIB, 2, true),
            (15 * GIB, 20 * GIB, 38 * GIB, 2, false),
        ] {
            let (d0, f0) = gang_rank_regime_admission(usable, total_w, 0, 0, unsharded_act, ranks, true);
            let (d1, f1) = gang_rank_regime_admission(usable, total_w, 0, 0, unsharded_act, ranks, false);
            assert_eq!(f0, f1);
            assert_eq!(d0.fits, expect_fits, "rank 0 fit mismatch for usable={usable}");
            assert_eq!(d1.fits, expect_fits, "rank 1 fit mismatch for usable={usable}");
        }
        let (_d0, r0_p8) = gang_rank_regime_admission(15 * GIB, 20 * GIB, 0, 0, 4 * GIB, 8, true);
        let (_d1, r1_p8) = gang_rank_regime_admission(15 * GIB, 20 * GIB, 0, 0, 4 * GIB, 8, false);
        assert_eq!(r1_p8, 512 * MIB + 512 * MIB + 128 * MIB);
        assert_eq!(r0_p8, 2 * GIB + 512 * MIB);
        assert!(r0_p8 > r1_p8);
    }

    #[test]
    fn live_runtime_admission_refuses_unknown_zero_capacity_and_selects_regimes_across_budgets() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        let dir = tempfile::tempdir().unwrap();
        let flux_header = dir.path().join("flux2-admission.cozytensors");
        fs::write(&flux_header, build_synthetic_flux2_header_cbor()).unwrap();

        // 1. Live `on_invoke` refuses unknown capacity (`unknown_device_capacity`) — never silent bypass.
        let mut unk_sess = ExecutorSession::new(ServerConfig::default()).with_simulated_device_total_mem(None);
        let Command::Start(mut start_unk) = sample_start_command() else { unreachable!() };
        start_unk.gpu_memory_limit = None;
        assert!(unk_sess.handle_command(Command::Start(start_unk)).unwrap().ok);
        assert!(unk_sess.handle_command(sample_load_command(&flux_header)).unwrap().ok);
        assert!(unk_sess.handle_command(make_test_prepare("req-unk", "c1", "generate_turbo", json!({"prompt": "cat", "width": 64, "height": 64, "steps": 1}))).unwrap().ok);
        let inv_unk = unk_sess.handle_command(sample_invoke_command("req-unk", &dir.path().join("spool-unk"))).unwrap();
        assert!(inv_unk.ok && inv_unk.quiescent);
        assert_eq!(inv_unk.outcome.as_ref().map(|o| o.code.as_str()), Some("unknown_device_capacity"));

        // 2. Live `prepare_and_admit_dry_run_tape`: follower unknown / 0 usable / unresolved unknowns / 6/16/32 GiB regimes.
        let mut tape = DryRunTape::new("unit-live");
        tape.set_persistent_bytes(2 * GIB);
        let profile = RegimeWeightProfile { total_weight_bytes: 12 * GIB, pinned_weight_bytes: 2 * GIB, max_block_bytes: 512 * MIB, tiled_activation_bytes: 256 * MIB };
        let mut sess = ExecutorSession::new(ServerConfig::default());
        sess.vram_authority.get_or_create_device(10, 16 * GIB);
        sess.vram_authority.get_or_create_device(11, 0);
        let err_unk = sess.prepare_and_admit_dry_run_tape(&tape, profile, &[10, 11], "c1", "r-unk").err().unwrap();
        assert!(matches!(err_unk.kind, AdmissionError::UnknownDeviceCapacity { rank: 1 }) && !err_unk.is_retryable());

        sess.vram_authority.get_or_create_device(12, 16 * GIB);
        let follower = sess.vram_authority.get_or_create_device(13, 16 * GIB);
        let _exhaust = follower.try_reserve_floor(follower.snapshot().usable_capacity_bytes, &BTreeSet::new()).unwrap();
        let err_zero = sess.prepare_and_admit_dry_run_tape(&tape, profile, &[12, 13], "c1", "r-zero").err().unwrap();
        assert!(matches!(err_zero.kind, AdmissionError::ZeroUsableCapacity { rank: 1, .. }) && !err_zero.is_retryable());

        let mut tag_tape = DryRunTape::new("unit-vendor");
        tag_tape.record_op(TapeOp::new("sdpa", vec![vec![1, 8, 64, 64]], vec![vec![1, 8, 64, 64]], strassen::tensor::DType::Bf16)
            .with_vendor_plan("sdpa:b=1,sq=64,sk=64,hq=8,hkv=8,d=64,causal=0,dtype=bf16"));
        let err_unres = sess.prepare_and_admit_dry_run_tape(&tag_tape, profile, &[10], "c1", "r-unres").err().unwrap();
        assert!(matches!(err_unres.kind, AdmissionError::UnresolvedUnknowns { .. }));

        let regimes: Vec<_> = [(20, 6 * GIB), (21, 16 * GIB), (22, 32 * GIB)]
            .into_iter()
            .map(|(id, cap)| {
                sess.vram_authority.get_or_create_device(id, cap);
                sess.prepare_and_admit_dry_run_tape(&tape, profile, &[id], "c1", "r-reg").unwrap().3[0].regime
            })
            .collect();
        assert_eq!(regimes, vec![varena::ExecutionRegime::DoubleBuffered, varena::ExecutionRegime::FullResident, varena::ExecutionRegime::FullResident]);

        // 3. `on_load` emits live `varena::select_regime` decision in `LoadFields.regime`.
        let mut load_sess = ExecutorSession::new(ServerConfig::default()).with_simulated_device_total_mem(Some(6 * GIB));
        assert!(load_sess.handle_command(sample_start_command()).unwrap().ok);
        let load_reply = load_sess.handle_command(sample_load_command(&flux_header)).unwrap();
        assert!(load_reply.ok);
        assert!(matches!(load_reply.fields.get("regime").and_then(Value::as_str), Some("full_resident" | "double_buffered" | "single_block" | "tiled_fallback")));
    }

    #[test]
    fn gang_rank_regime_admission_uses_varena_select_regime_without_subtraction_fallback() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        // 24 GiB usable GPU running a 12 GiB model with 1 GiB pinned, 400 MiB max block, 2 GiB
        // unsharded activations on P=2 -> FullResident fits!
        let (dec_full, floor_full) = gang_rank_regime_admission(
            24 * GIB,
            12 * GIB,
            1 * GIB,
            400 * MIB,
            2 * GIB,
            2,
            true,
        );
        assert_eq!(dec_full.regime, varena::ExecutionRegime::FullResident);
        assert!(dec_full.fits);
        assert!(floor_full < 4 * GIB);

        // 6 GiB usable GPU running the same 12 GiB model on P=2 -> DoubleBuffered fits!
        let (dec_stream, floor_stream) = gang_rank_regime_admission(
            5 * GIB,
            12 * GIB,
            1 * GIB,
            400 * MIB,
            2 * GIB,
            2,
            false,
        );
        assert_eq!(dec_stream.regime, varena::ExecutionRegime::DoubleBuffered);
        assert!(dec_stream.fits);
        assert!(floor_stream <= 5 * GIB);

        // Unknown / 0 usable VRAM -> TiledFallback with fits == false!
        let (dec_zero, _) = gang_rank_regime_admission(
            0,
            12 * GIB,
            1 * GIB,
            400 * MIB,
            2 * GIB,
            2,
            true,
        );
        assert_eq!(dec_zero.regime, varena::ExecutionRegime::TiledFallback);
        assert!(!dec_zero.fits);
    }

    #[test]
    fn prewarm_handover_grace_clears_on_cancelled_prepare_and_vram_pressure_cancel() {
        let dir = tempfile::tempdir().expect("tempdir");
        let flux_header = dir.path().join("prewarm-cancel-flux2.cozytensors");
        fs::write(&flux_header, build_synthetic_flux2_header_cbor()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig::default());
        assert!(session.handle_command(sample_start_command()).unwrap().ok);
        assert!(session.handle_command(sample_load_command(&flux_header)).unwrap().ok);

        let coord = session.prewarm_coordinator();
        // Seed retained prewarm slabs for construction "c1".
        {
            let mut st = coord.state.lock().unwrap_or_else(|e| e.into_inner());
            st.retained
                .insert("c1".into(), PrewarmedConstruction::default());
            st.completed_constructions.insert("c1".into());
        }

        // 1. PrepareRequest arms handover grace; racing queue-empty Prewarm::default() preserves slabs.
        let prep_cmd = Command::PrepareRequest(PrepareRequest {
            request_id: "req-prep-cancel".into(),
            construction: "c1".into(),
            entrypoint: "generate".into(),
            payload: Json(json!({
                "prompt": "a cozy cabin",
                "width": 64,
                "height": 64,
                "steps": 1,
            })),
            attention_kernel: String::new(),
            bits: 8,
            input_metadata: BTreeMap::new(),
            project_scope: None,
        });
        coord.note_handover("req-prep-cancel", "c1");
        assert!(session.handle_command(prep_cmd).unwrap().ok);
        assert!(
            session
                .prepared
                .lock()
                .unwrap()
                .apps
                .contains_key("req-prep-cancel")
        );

        coord.submit(executor_api::Prewarm::default());
        assert_eq!(
            coord.retained_count(),
            1,
            "active PrepareRequest handover must protect matching retained slabs from queue-empty cancel"
        );

        // 2. Cancelling the prepared request via on_cancel_cleanup clears handover grace immediately
        //    so retained slabs are NOT pinned for 10s.
        session.on_cancel_cleanup("req-prep-cancel");
        assert!(
            !session
                .prepared
                .lock()
                .unwrap()
                .apps
                .contains_key("req-prep-cancel")
        );
        coord.submit(executor_api::Prewarm::default());
        assert_eq!(
            coord.retained_count(),
            0,
            "cancelled PrepareRequest must not pin retained prewarm slabs for 10s"
        );

        // 3. Explicit VRAM-pressure cancel (non-zero vram_margin_bytes on empty cancel) clears
        //    handover grace and drops retained slabs even while a handover is active.
        {
            let mut st = coord.state.lock().unwrap_or_else(|e| e.into_inner());
            st.retained
                .insert("c1".into(), PrewarmedConstruction::default());
            st.completed_constructions.insert("c1".into());
        }
        coord.note_handover("req-active", "c1");
        coord.submit(executor_api::Prewarm {
            construction: String::new(),
            models: Vec::new(),
            level: Level::Ram,
            vram_margin_bytes: 2 * 1024 * 1024 * 1024,
        });
        assert_eq!(
            coord.retained_count(),
            0,
            "explicit VRAM-pressure cancellation must clear handover grace and drop retained slabs"
        );
    }

    #[test]
    fn forget_project_on_control_session_evicts_sibling_lane_prepared_requests() {
        let worker_state = WorkerState::new(&[0, 1]);
        let mut control = ExecutorSession::with_worker_state(
            ServerConfig::default(),
            Arc::clone(&worker_state),
            None,
        );
        let child_lane = ExecutorSession::with_worker_state(
            ServerConfig::default(),
            Arc::clone(&worker_state),
            Some("cuda:0".into()),
        );
        // Simulate two prepared requests queued on a session sharing `WorkerState`: one for
        // `proj-secret` and one for `proj-keep`.
        {
            let call_secret =
                prepare_plugin_for_test("flux2", "generate", "flux-2-dev", &json!({"prompt": "secret"}))
                    .unwrap();
            let call_keep =
                prepare_plugin_for_test("flux2", "generate", "flux-2-dev", &json!({"prompt": "keep"}))
                    .unwrap();
            let mut prep = child_lane.prepared.lock().unwrap();
            prep.project_scopes
                .insert("req-secret".into(), "proj-secret".into());
            prep.apps.insert(
                "req-secret".into(),
                PreparedPluginEntry {
                    construction: "flux2".into(),
                    call: call_secret,
                    geometry: None,
                    adjustments: Vec::new(),
                    variant_name: None,
                    cancelled: Arc::new(AtomicBool::new(false)),
                },
            );
            prep.project_scopes
                .insert("req-keep".into(), "proj-keep".into());
            prep.apps.insert(
                "req-keep".into(),
                PreparedPluginEntry {
                    construction: "flux2".into(),
                    call: call_keep,
                    geometry: None,
                    adjustments: Vec::new(),
                    variant_name: None,
                    cancelled: Arc::new(AtomicBool::new(false)),
                },
            );
        }
        worker_state.record_project_scope("proj-secret");
        worker_state.record_project_scope("proj-keep");

        // Sending ForgetProject on the daemon CONTROL session must evict the child lane's
        // `proj-secret` prepared state while preserving `proj-keep`.
        let reply = control.on_forget_project("proj-secret");
        assert!(reply.ok && reply.quiescent);
        assert_eq!(reply.fields["prepared_dropped"], 1);

        let prep = child_lane.prepared.lock().unwrap();
        assert!(
            !prep.apps.contains_key("req-secret"),
            "proj-secret prepared_apps entry on child lane must be evicted"
        );
        assert!(!prep.project_scopes.contains_key("req-secret"));
        assert!(
            prep.apps.contains_key("req-keep"),
            "unrelated project's prepared_apps entry must remain intact"
        );
        assert_eq!(
            prep.project_scopes.get("req-keep").map(String::as_str),
            Some("proj-keep")
        );
    }

    #[test]
    fn open_invoke_source_checkpoints_from_binding_attaches_object_fetcher_for_missing_chunks() {
        use std::sync::atomic::AtomicUsize;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, ObjectRef,
            Tensor as TfsTensor,
        };
        use tensorfs::store::ResidencyPolicy;

        struct MaterializingFetcher {
            store_dir: PathBuf,
            payload: Vec<u8>,
            calls: AtomicUsize,
        }

        impl ObjectFetcher for MaterializingFetcher {
            fn ensure_component(
                &self,
                _checkpoint_id: &str,
                _component: Option<&str>,
                _object: &str,
            ) -> tensorfs::store::Result<()> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let store = Store::shared(&self.store_dir)?;
                store.put_bytes(&self.payload)?;
                Ok(())
            }

            fn ensure_objects(
                &self,
                _checkpoint_id: &str,
                _objects: &[String],
            ) -> tensorfs::store::Result<()> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let store = Store::shared(&self.store_dir)?;
                store.put_bytes(&self.payload)?;
                Ok(())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let store = Store::shared(&store_dir).unwrap();

        // Build a primary checkpoint (already materialized).
        let primary_obj = store.put_bytes(b"primary-stub").unwrap();
        let primary_hdr = Header::new(
            vec![primary_obj],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("test", "1", "Primary"),
                config: Config::default(),
                tensors: vec![],
                assets: BTreeMap::new(),
                ..Default::default()
            }],
            Metadata::new(),
        )
        .unwrap();
        let primary_ref = store.put_bytes(&primary_hdr.to_cbor().unwrap()).unwrap();
        let primary_ck = Arc::new(store.checkpoint_by_digest(&primary_ref.sha256).unwrap());

        // Build an Invoke.sources checkpoint whose header is in the store, but whose tensor chunk
        // is NOT yet materialized on disk (reproducing GV-18 `missing_weights` when Engine streams
        // downloads concurrently with execution).
        let missing_chunk_bytes = vec![0x5Au8; 64];
        let missing_chunk_ref = ObjectRef::of(&missing_chunk_bytes);
        let source_hdr = Header::new(
            vec![missing_chunk_ref],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("test", "1", "InvokeSourceAdapter"),
                config: Config::default(),
                tensors: vec![TfsTensor {
                    key: "lora.weight".into(),
                    dtype: Dtype::U8,
                    shape: vec![64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 64,
                    }),
                }],
                assets: BTreeMap::new(),
                ..Default::default()
            }],
            Metadata::new(),
        )
        .unwrap();
        let source_hdr_bytes = source_hdr.to_cbor().unwrap();
        let source_ref = store.put_bytes(&source_hdr_bytes).unwrap();

        // Also stage a local-folder `.cozytensors` header file to verify the local-folder branch.
        let local_ck_path = dir.path().join("local_adapter.cozytensors");
        fs::write(&local_ck_path, &source_hdr_bytes).unwrap();

        let fetcher = Arc::new(MaterializingFetcher {
            store_dir: store_dir.clone(),
            payload: missing_chunk_bytes.clone(),
            calls: AtomicUsize::new(0),
        });
        let empty_unbound = BTreeMap::new();
        let mut invoke_sources = BTreeMap::new();
        invoke_sources.insert(
            "generate.models.style_lora".to_owned(),
            format!("sha256:{}", source_ref.sha256),
        );
        invoke_sources.insert(
            "generate.models.local_lora".to_owned(),
            local_ck_path.to_string_lossy().into_owned(),
        );

        let bind_with_fetcher = AppBinding {
            family: "minimax-h3",
            variant_name: "minimax-h3-fl2va",
            primary_checkpoint: Arc::clone(&primary_ck),
            vae_checkpoint: None,
            vae_explicit: false,
            text_connector_checkpoint: None,
            audio_vae_checkpoint: None,
            vocoder_checkpoint: None,
            connectors_checkpoint: None,
            latent_upsampler_checkpoint: None,
            pdd8_checkpoint: None,
            regenerate_lora_checkpoint: None,
            flash_vsr_checkpoint: None,
            slots: Vec::new(),
            slot_store_paths: BTreeMap::new(),
            unbound_slots: BTreeSet::new(),
            invoke_unbound: &empty_unbound,
            tokenizer: None,
            tokenizer_2: None,
            store_root: Some(store_dir.as_path()),
            invoke_sources: &invoke_sources,
            invoke_store: Some(store_dir.as_path()),
            object_fetcher: Some(Arc::clone(&fetcher) as Arc<dyn ObjectFetcher>),
        };

        let opened = open_invoke_source_checkpoints_from_binding(&bind_with_fetcher)
            .expect("open_invoke_source_checkpoints_from_binding must succeed");
        assert_eq!(opened.len(), 2);

        // 1. Local-folder checkpoint MUST have ReadThrough fetcher attached.
        let local_ck = opened
            .iter()
            .find(|(k, _)| k == "generate.models.local_lora")
            .map(|(_, ck)| Arc::clone(ck))
            .expect("local_lora checkpoint opened");
        assert!(
            matches!(local_ck.residency_policy(), ResidencyPolicy::ReadThrough(_)),
            "local-folder Invoke.sources checkpoint must carry attached ObjectFetcher"
        );

        // 2. Store-opened checkpoint MUST have ReadThrough fetcher attached and fetch the missing
        //    chunk on demand via `ObjectFetcher` (preventing GV-18 `missing_weights`).
        let store_ck = opened
            .iter()
            .find(|(k, _)| k == "generate.models.style_lora")
            .map(|(_, ck)| Arc::clone(ck))
            .expect("style_lora checkpoint opened");
        assert!(
            matches!(store_ck.residency_policy(), ResidencyPolicy::ReadThrough(_)),
            "store-opened Invoke.sources checkpoint must carry attached ObjectFetcher"
        );
        assert_eq!(fetcher.calls.load(Ordering::SeqCst), 0);
        let read_bytes = store_ck
            .read("transformer", "lora.weight")
            .expect("reading missing chunk must invoke attached ObjectFetcher and materialize bytes");
        assert_eq!(read_bytes, missing_chunk_bytes);
        assert!(
            fetcher.calls.load(Ordering::SeqCst) >= 1,
            "ObjectFetcher must be invoked on missing chunk read"
        );

        // 3. Sanity check: without `object_fetcher`, a checkpoint with a missing chunk stays
        //    StrictOffline and fails with Absent.
        let unmaterialized_bytes = vec![0xA5u8; 64];
        let unmaterialized_ref = ObjectRef::of(&unmaterialized_bytes);
        let absent_hdr = Header::new(
            vec![unmaterialized_ref],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("test", "1", "AbsentAdapter"),
                config: Config::default(),
                tensors: vec![TfsTensor {
                    key: "lora.weight".into(),
                    dtype: Dtype::U8,
                    shape: vec![64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 64,
                    }),
                }],
                assets: BTreeMap::new(),
                ..Default::default()
            }],
            Metadata::new(),
        )
        .unwrap();
        let absent_ref = store.put_bytes(&absent_hdr.to_cbor().unwrap()).unwrap();
        let absent_sources = BTreeMap::from([(
            "generate.models.absent_lora".to_owned(),
            format!("sha256:{}", absent_ref.sha256),
        )]);
        let bind_no_fetcher = AppBinding {
            invoke_sources: &absent_sources,
            object_fetcher: None,
            ..bind_with_fetcher
        };
        let opened_offline = open_invoke_source_checkpoints_from_binding(&bind_no_fetcher).unwrap();
        assert_eq!(opened_offline.len(), 1);
        assert!(matches!(
            opened_offline[0].1.residency_policy(),
            ResidencyPolicy::StrictOffline
        ));
        assert!(opened_offline[0].1.read("transformer", "lora.weight").is_err());
    }

    #[test]
    fn start_gpu_memory_limit_propagates_to_effective_llm_client_config() {
        let gib = 1024_u64 * 1024 * 1024;
        let six_gib = 6 * gib;
        let four_gib = 4 * gib;
        let mut session = ExecutorSession::new(ServerConfig::default())
            .with_simulated_device_total_mem(Some(16 * gib));

        assert_eq!(session.effective_llm_client_config().gpu_memory_limit, None);

        let reply = session
            .handle_command(Command::Start(executor_api::Start {
                devices: "cuda:0".into(),
                application: "minimax-h3".into(),
                package_interface: PathBuf::new(),
                call_interfaces: vec![],
                constructions: vec![],
                memo: None,
                gpu_memory_limit: Some(six_gib),
                shared: false,
                display_limit: vec![],
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            }))
            .unwrap();
        assert!(reply.ok, "Start refused: {}", reply.detail);
        assert_eq!(
            session.effective_llm_client_config().gpu_memory_limit,
            Some(six_gib)
        );
        let resolved = resolve_llm_client_config(
            &session.effective_llm_client_config(),
            "cuda:0",
            "minimax-h3",
            None,
            None,
        );
        assert_eq!(resolved.gpu_memory_limit, Some(six_gib));

        // Tighter per-invoke `display_limit` clamps the effective LLM VRAM limit further.
        session.apply_invoke_display_limit(&[four_gib], &[0]);
        assert_eq!(
            session.effective_llm_client_config().gpu_memory_limit,
            Some(four_gib)
        );
        // Clearing per-invoke `display_limit` restores `Start.gpu_memory_limit`.
        session.apply_invoke_display_limit(&[], &[0]);
        assert_eq!(
            session.effective_llm_client_config().gpu_memory_limit,
            Some(six_gib)
        );
    }

    #[test]
    fn repeated_denoising_stage_emits_substep_heartbeat_without_truncating_step_ms() {
        let req_id = "req-h3-striped-heartbeat-test";
        let _guard = StageStepClockGuard(req_id.to_owned());
        let mut wire = Vec::<u8>::new();

        // 1. Initial transition into `"denoising"` emits a normal stage frame.
        send_stage_frame(&mut wire, req_id, "denoising").unwrap();
        std::thread::sleep(Duration::from_millis(25));

        // 2. Repeated `"denoising"` calls (emitted per striped DiT block) emit pure
        //    empty-stage `SubstepProgress` heartbeats with `advance == 0` and no `position`.
        send_stage_frame(&mut wire, req_id, "denoising").unwrap();
        send_stage_frame(&mut wire, req_id, "denoising").unwrap();

        // 3. Final step completion reports a tiny post-heartbeat delta (`0.1 ms`), which
        //    `send_progress_frame` restores to the full step wall-clock (`>= 20 ms`).
        send_progress_frame(&mut wire, req_id, "denoising", 1, 4, 0.1, 1).unwrap();

        let mut cursor = std::io::Cursor::new(wire);
        let f_stage: Frame =
            serde_json::from_slice(&read_frame(&mut cursor).unwrap().unwrap()).unwrap();
        let f_hb1: Frame =
            serde_json::from_slice(&read_frame(&mut cursor).unwrap().unwrap()).unwrap();
        let f_hb2: Frame =
            serde_json::from_slice(&read_frame(&mut cursor).unwrap().unwrap()).unwrap();
        let f_step: Frame =
            serde_json::from_slice(&read_frame(&mut cursor).unwrap().unwrap()).unwrap();
        assert!(read_frame(&mut cursor).unwrap().is_none());

        assert_eq!(f_stage.event, Some(Event::Progress));
        assert_eq!(f_stage.stage, "denoising");
        assert!(f_stage.substep.is_none());

        for (idx, hb) in [(1u64, f_hb1), (2u64, f_hb2)] {
            assert_eq!(hb.event, Some(Event::Progress));
            assert_eq!(hb.kind, Kind::Progress);
            assert!(hb.stage.is_empty(), "heartbeat must keep stage empty so calls.rs preserves step UI");
            assert_eq!(hb.advance, 0);
            assert_eq!(hb.position, None);
            assert_eq!(hb.total, None);
            assert_eq!(hb.phase, Some(StagePhase::Denoise));
            let sub = hb.substep.expect("heartbeat must include SubstepProgress");
            assert_eq!(sub.kind, "block");
            assert_eq!(sub.done, idx);
        }

        assert_eq!(f_step.event, Some(Event::Progress));
        assert_eq!(f_step.stage, "denoising");
        assert_eq!(f_step.position, Some(1));
        assert_eq!(f_step.total, Some(4));
        assert_eq!(f_step.advance, 1);
        assert!(
            f_step.step_ms.unwrap_or(0.0) >= 20.0,
            "step_ms must reflect full step duration across heartbeats, got {:?}",
            f_step.step_ms
        );
    }

    #[test]
    fn llm_donor_reclaim_reconciles_residency_and_live_vram_immediately() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let authority = GpuMemoryAuthority::new();
        let ctx = authority.get_or_create_device(0, 16 * GIB);
        ctx.set_software_vram_cap(Some(6 * GIB));

        let cache = SharedLlmClientCache::new();
        let te = WarmLoadedTeEntry {
            snapshot: PathBuf::from("sha256:te-reclaim"),
            component: Some("text_encoder".into()),
            weights_fingerprint: Some("fp-reclaim".into()),
        };
        let loaded_snap = LlmMemorySnapshot {
            device: Some(0),
            vram_live_bytes: Some(4 * GIB),
            loaded_constructions: 1,
            resident_weight_bytes: 4 * GIB,
            ..Default::default()
        };
        cache.record_warm_resident_te(Some(te.clone()), 4, Some(&loaded_snap));
        cache.record_memory_snapshot(Some(loaded_snap.clone()));
        ctx.update_llm_from_rpc_snapshot(&loaded_snap, false);
        assert_eq!(cache.live_vram_bytes(), 4 * GIB);
        assert_eq!(ctx.llm_residency().vram_bytes, 4 * GIB);
        assert_eq!(ctx.snapshot().llm_sidecar_vram_bytes, 4 * GIB);

        let donor = Arc::new(LlmSidecarVramDonor::new(&cache, 0, Some(Arc::clone(&ctx))));

        // 1. Soft TE unload to host RAM (`Map(Level::Ram)`): immediately zeroes live VRAM,
        //    `GpuDeviceResidency`, and `warm_resident_tes`.
        donor.record_rpc_snapshot(Some(LlmMemorySnapshot {
            device: Some(0),
            vram_live_bytes: Some(0),
            loaded_constructions: 0,
            resident_weight_bytes: 0,
            ..Default::default()
        }));
        assert_eq!(cache.live_vram_bytes(), 0);
        assert_eq!(ctx.llm_residency().vram_bytes, 0);
        assert_eq!(ctx.snapshot().llm_sidecar_vram_bytes, 0);
        assert!(!cache.has_loaded_text_encoder(
            Path::new("sha256:te-reclaim"),
            "text_encoder",
            Some("fp-reclaim")
        ));

        // 2. Hard teardown/kill (`None`): also clears live VRAM and `GpuDeviceResidency`.
        cache.record_warm_resident_te(Some(te), 4, Some(&loaded_snap));
        cache.record_memory_snapshot(Some(loaded_snap.clone()));
        ctx.update_llm_from_rpc_snapshot(&loaded_snap, false);
        assert_eq!(ctx.llm_residency().vram_bytes, 4 * GIB);

        donor.record_rpc_snapshot(None);
        assert_eq!(cache.live_vram_bytes(), 0);
        assert_eq!(ctx.llm_residency().vram_bytes, 0);
        assert_eq!(ctx.snapshot().llm_sidecar_vram_bytes, 0);
    }

    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn llm_donor_reclaim_clears_varena_external_charge_for_retry_allocation() {
        use std::sync::atomic::AtomicUsize;

        struct CpuTestVmmBackend {
            total: usize,
            used: AtomicUsize,
            next_va: AtomicU64,
            next_handle: AtomicU64,
            handles: Mutex<HashMap<u64, usize>>,
        }

        impl CpuTestVmmBackend {
            fn new(total: usize) -> Self {
                Self {
                    total,
                    used: AtomicUsize::new(0),
                    next_va: AtomicU64::new(0x1000_0000_0000),
                    next_handle: AtomicU64::new(1),
                    handles: Mutex::new(HashMap::new()),
                }
            }
        }

        impl varena::VmmBackend for CpuTestVmmBackend {
            fn device_ordinal(&self) -> i32 {
                0
            }
            fn granularity(&self) -> usize {
                varena::SLAB_GRANULARITY
            }
            fn nvml_free_at_open(&self) -> usize {
                self.total
            }
            fn measured_ctx_overhead(&self) -> usize {
                0
            }
            fn reserve_va(&self, bytes: usize) -> varena::Result<u64> {
                Ok(self.next_va.fetch_add(bytes as u64, Ordering::AcqRel))
            }
            fn free_va(&self, _va: u64, _bytes: usize) -> varena::Result<()> {
                Ok(())
            }
            fn create_physical(&self, bytes: usize) -> varena::Result<u64> {
                let prev = self.used.fetch_add(bytes, Ordering::AcqRel);
                if prev + bytes > self.total {
                    self.used.fetch_sub(bytes, Ordering::AcqRel);
                    return Err(varena::Error::Exhausted {
                        requested_bytes: bytes,
                        available_bytes: self.total.saturating_sub(prev),
                    });
                }
                let h = self.next_handle.fetch_add(1, Ordering::AcqRel);
                self.handles.lock().unwrap().insert(h, bytes);
                Ok(h)
            }
            fn map(&self, _va: u64, _bytes: usize, _handle: u64) -> varena::Result<()> {
                Ok(())
            }
            fn unmap(&self, _va: u64, _bytes: usize) -> varena::Result<()> {
                Ok(())
            }
            fn release_physical(&self, handle: u64) -> varena::Result<()> {
                if let Some(bytes) = self.handles.lock().unwrap().remove(&handle) {
                    self.used.fetch_sub(bytes, Ordering::AcqRel);
                }
                Ok(())
            }
            fn record_event(&self, _stream: u64) -> varena::Result<u64> {
                Ok(1)
            }
            fn query_event(&self, _event: u64) -> varena::Result<bool> {
                Ok(true)
            }
            fn sync_event(&self, _event: u64) -> varena::Result<()> {
                Ok(())
            }
            fn destroy_event(&self, _event: u64) -> varena::Result<()> {
                Ok(())
            }
            fn stream_wait_event(&self, _stream: u64, _event: u64) -> varena::Result<()> {
                Ok(())
            }
            fn stream_is_capturing(&self, _stream: u64) -> varena::Result<bool> {
                Ok(false)
            }
            fn ctx_synchronize(&self) -> varena::Result<()> {
                Ok(())
            }
            fn copy_dtoh_sync(
                &self,
                _dst: &mut [u8],
                _src_va: u64,
                _stream: u64,
            ) -> varena::Result<()> {
                Ok(())
            }
            fn copy_htod_sync(
                &self,
                _dst_va: u64,
                _src: &[u8],
                _stream: u64,
            ) -> varena::Result<()> {
                Ok(())
            }
            fn memset_async(
                &self,
                _dst_va: u64,
                _value: u8,
                _bytes: usize,
                _stream: u64,
            ) -> varena::Result<()> {
                Ok(())
            }
            fn mem_info(&self) -> varena::Result<(usize, usize)> {
                let used = self.used.load(Ordering::Acquire);
                Ok((self.total.saturating_sub(used), self.total))
            }
            fn nvml_free_bytes(&self) -> Option<u64> {
                let used = self.used.load(Ordering::Acquire);
                Some(self.total.saturating_sub(used) as u64)
            }
            fn nvml_process_used_bytes(&self, _pid: u32) -> Option<u64> {
                None
            }
            fn device_graph_mem_trim(&self) -> varena::Result<()> {
                Ok(())
            }
        }

        const GIB: usize = 1024 * 1024 * 1024;
        const GIB_U64: u64 = GIB as u64;

        // 1. Simulate a 6 GiB VRAM cap with 4 GiB charged to `InProcessLlmGrant` (`cozy-llama` TE).
        //    Allocating 3 GiB triggers `reserve_vram_with_reclaim_on_stream` -> Rung-4 reclaim hook ->
        //    `donor.record_rpc_snapshot(Some(zero_snap))` MUST immediately clear `InProcessLlmGrant`
        //    so `try_reserve_vram_no_reclaim_on_stream` succeeds on the immediate retry!
        let backend = Arc::new(CpuTestVmmBackend::new(16 * GIB));
        let mgr = varena::GpuMemoryManager::with_backend_and_reserve(backend, 0);
        mgr.set_vram_cap(Some(6 * GIB));

        let authority = GpuMemoryAuthority::new();
        let ctx = authority.get_or_create_device(0, 16 * GIB_U64);
        ctx.set_software_vram_cap(Some(6 * GIB_U64));
        let cache = SharedLlmClientCache::new();
        let loaded_snap = LlmMemorySnapshot {
            device: Some(0),
            vram_live_bytes: Some(4 * GIB_U64),
            loaded_constructions: 1,
            resident_weight_bytes: 4 * GIB_U64,
            ..Default::default()
        };
        cache.record_memory_snapshot(Some(loaded_snap.clone()));
        ctx.update_llm_from_rpc_snapshot(&loaded_snap, false);
        mgr.debit_external_vram(varena::ExternalVramKind::InProcessLlmGrant, 0, 4 * GIB_U64);
        assert_eq!(
            mgr.external_vram_bytes_by_kind(varena::ExternalVramKind::InProcessLlmGrant),
            4 * GIB_U64
        );
        assert_eq!(mgr.free_bytes(), 2 * GIB);

        let donor = Arc::new(
            LlmSidecarVramDonor::new(&cache, 0, Some(Arc::clone(&ctx)))
                .with_varena_mgr(Arc::downgrade(&mgr)),
        );
        let donor_for_hook = Arc::clone(&donor);
        let _hook_guard = mgr.register_hook(Arc::new(varena::FnReclaimHook::new(
            "test-cozy-llama-te-reclaim",
            varena::HookPriority::LastResort,
            move |_target| {
                donor_for_hook.record_rpc_snapshot(Some(LlmMemorySnapshot {
                    device: Some(0),
                    vram_live_bytes: Some(0),
                    loaded_constructions: 0,
                    resident_weight_bytes: 0,
                    ..Default::default()
                }));
                4 * GIB
            },
        )));

        let ptr = mgr
            .alloc_persistent(3 * GIB, 0)
            .expect("post-reclaim retry must succeed once external LLM grant charge is cleared");
        assert_ne!(ptr, 0);
        assert_eq!(
            mgr.external_vram_bytes_by_kind(varena::ExternalVramKind::InProcessLlmGrant),
            0,
            "external InProcessLlmGrant charge must drop to 0 immediately after TE reclaim"
        );
        assert_eq!(ctx.llm_residency().vram_bytes, 0);
        assert_eq!(cache.live_vram_bytes(), 0);

        // 2. Also verify hard-teardown `record_rpc_snapshot(None)` clears `InProcessLlmGrant`,
        //    and verify the real `LlmSidecarVramDonor` `ReclaimHook::reclaim` clears any stale
        //    external grant charge when `rpc_vram_bytes == Some(0)`.
        let mgr2 =
            varena::GpuMemoryManager::with_backend_and_reserve(Arc::new(CpuTestVmmBackend::new(16 * GIB)), 0);
        mgr2.set_vram_cap(Some(6 * GIB));
        mgr2.debit_external_vram(varena::ExternalVramKind::InProcessLlmGrant, 0, 4 * GIB_U64);
        let donor2 = Arc::new(
            LlmSidecarVramDonor::new(&cache, 0, Some(Arc::clone(&ctx)))
                .with_varena_mgr(Arc::downgrade(&mgr2)),
        );
        let _donor2_guard = mgr2.register_hook(Arc::clone(&donor2) as Arc<dyn varena::ReclaimHook>);
        let ptr2 = mgr2
            .alloc_persistent(3 * GIB, 0)
            .expect("real LlmSidecarVramDonor must clear stale external grant when rpc_vram_bytes == Some(0)");
        assert_ne!(ptr2, 0);
        assert_eq!(
            mgr2.external_vram_bytes_by_kind(varena::ExternalVramKind::InProcessLlmGrant),
            0
        );

        mgr2.debit_external_vram(varena::ExternalVramKind::InProcessLlmGrant, 0, 2 * GIB_U64);
        donor2.record_rpc_snapshot(None);
        assert_eq!(
            mgr2.external_vram_bytes_by_kind(varena::ExternalVramKind::InProcessLlmGrant),
            0
        );

        // 3. `preserve_matching_te_guard(true)` MUST short-circuit `LlmSidecarVramDonor` so
        //    `varena` Rung 4 does not unload a matching TE that `server.rs` intends to keep,
        //    and dropping the guard restores normal reclaimability.
        cache.child_pid.store(4242, Ordering::Release);
        cache.record_memory_snapshot(Some(LlmMemorySnapshot {
            device: Some(0),
            vram_live_bytes: Some(4 * GIB_U64),
            loaded_constructions: 1,
            resident_weight_bytes: 4 * GIB_U64,
            ..Default::default()
        }));
        assert!(!donor2.should_short_circuit_reclaim_with_probe(2 * GIB_U64, |_| Some(4 * GIB_U64)));
        assert_eq!(donor2.holdings_with_probe(|_| Some(4 * GIB_U64)), (4 * GIB_U64, 4 * GIB_U64));
        {
            let _preserve = cache.preserve_matching_te_guard(true);
            assert!(
                donor2.should_short_circuit_reclaim_with_probe(2 * GIB_U64, |_| Some(4 * GIB_U64)),
                "preserve_matching_te guard must prevent Rung 4 from evicting matching TE"
            );
            assert_eq!(
                donor2.holdings_with_probe(|_| Some(4 * GIB_U64)),
                (4 * GIB_U64, 0),
                "preserved matching TE must report 0 reclaimable idle bytes"
            );
            assert_eq!(
                <LlmSidecarVramDonor as varena::ReclaimHook>::reclaim(donor2.as_ref(), 2 * GIB),
                0
            );
        }
        assert!(
            !donor2.should_short_circuit_reclaim_with_probe(2 * GIB_U64, |_| Some(4 * GIB_U64)),
            "dropping preserve_matching_te guard must restore normal donor reclaimability"
        );
    }

    #[test]
    fn residency_report_includes_idle_llm_sidecar_and_quiescent_pinned_vram() {
        const GIB_U64: u64 = 1024 * 1024 * 1024;
        let sock_file = tempfile::NamedTempFile::new().unwrap();
        let sock_path = sock_file.path().to_path_buf();
        let cache = SharedLlmClientCache::new();
        *cache.shared_daemon.lock().unwrap() = Some((sock_path.clone(), 42_424));

        // 1. Bare-metal NVML probe returns 14 GiB idle TE; quiescent report folds pinned weights
        //    + idle TE into reclaimable and sets reported pinned = 0 (disjoint for `--vram-cap`).
        let llm_idle = cache.idle_reclaimable_vram_bytes(|pid| (pid == 42_424).then_some(14 * GIB_U64));
        assert_eq!(llm_idle, 14 * GIB_U64);
        let (rec_quiescent, pin_quiescent) =
            compute_reported_reclaimable_and_pinned_vram(2 * GIB_U64, 512 << 20, llm_idle, true);
        assert_eq!((rec_quiescent, pin_quiescent), (16 * GIB_U64, 0));
        let avail_for_scheduler = (15 * GIB_U64 + rec_quiescent).min(32 * GIB_U64);
        assert!(
            avail_for_scheduler >= 22 * GIB_U64,
            "quiescent GPU with idle 14 GiB TE must report >= 22 GiB available to NodeScheduler (got {avail_for_scheduler})"
        );

        // 2. Mid-invoke (`quiescent == false`): MUST exclude `idle_llm_sidecar_bytes` and keep
        //    pinned bytes separate so Tier-2 borrowing and Tier-1 co-residency never overcount.
        let (rec_active, pin_active) =
            compute_reported_reclaimable_and_pinned_vram(2 * GIB_U64, 512 << 20, llm_idle, false);
        assert_eq!((rec_active, pin_active), (2 * GIB_U64 - (512 << 20), 512 << 20));

        // 3. Docker PID namespace: NVML `probe(pid)` returns `Some(0)` while authoritative RPC
        //    snapshot reports 14.6 GiB loaded in the live shared daemon.
        let docker_te_bytes = 14 * GIB_U64 + (600 << 20);
        cache.record_memory_snapshot(Some(crate::llm_client::LlmMemorySnapshot {
            vram_live_bytes: Some(docker_te_bytes),
            resident_vram_bytes: Some(docker_te_bytes),
            ..Default::default()
        }));
        assert_eq!(
            cache.idle_reclaimable_vram_bytes(|_| Some(0)),
            docker_te_bytes,
            "Docker PID-namespace Some(0) from NVML must fall back to authoritative RPC bytes"
        );
        // Bare-metal NVML showing weights + 600 MiB warm context only reports RPC weight bytes.
        assert_eq!(
            cache.idle_reclaimable_vram_bytes(|_| Some(docker_te_bytes + (600 << 20))),
            docker_te_bytes
        );

        // 4. Warm CUDA context residual (`<= 1.5 GiB`) without loaded weights reports 0.
        cache.record_memory_snapshot(None);
        cache.loaded_vram_bytes.store(0, Ordering::Release);
        assert_eq!(cache.idle_reclaimable_vram_bytes(|_| Some(512 << 20)), 0);

        // 5. While `in_flight > 0` or `preserve_matching_te == true`, report 0 reclaimable bytes.
        cache.loaded_vram_bytes.store(14 * GIB_U64, Ordering::Release);
        cache.in_flight.store(1, Ordering::Release);
        assert_eq!(cache.idle_reclaimable_vram_bytes(|_| Some(14 * GIB_U64)), 0);
        cache.in_flight.store(0, Ordering::Release);
        {
            let _guard = cache.preserve_matching_te_guard(true);
            assert_eq!(cache.idle_reclaimable_vram_bytes(|_| Some(14 * GIB_U64)), 0);
        }
        assert_eq!(cache.idle_reclaimable_vram_bytes(|_| Some(14 * GIB_U64)), 14 * GIB_U64);

        // 6. Missing Unix socket for detached shared daemon returns 0 when NVML returns None/Some(0).
        drop(sock_file);
        #[cfg(unix)]
        {
            assert_eq!(cache.idle_reclaimable_vram_bytes(|_| Some(0)), 0);
            assert_eq!(cache.idle_reclaimable_vram_bytes(|_| None), 0);
        }

        // 7. After synchronous unload confirms 0 VRAM (and NVML <= 1.5 GiB context), report 0,
        //    but if a sibling reloads 14 GiB into the shared daemon (`probed > 1.5 GiB` while our
        //    stale RPC snapshot is 0), bare-metal NVML must still report the 14 GiB as reclaimable.
        cache.record_memory_snapshot(Some(crate::llm_client::LlmMemorySnapshot {
            vram_live_bytes: Some(0),
            resident_vram_bytes: Some(0),
            ..Default::default()
        }));
        assert_eq!(cache.idle_reclaimable_vram_bytes(|_| Some(512 << 20)), 0);
        assert_eq!(cache.idle_reclaimable_vram_bytes(|_| Some(14 * GIB_U64)), 14 * GIB_U64);
    }

    #[test]
    fn on_release_llm_cleanup_plan_respects_gpu_residency_and_non_te_siblings() {
        let te_a = vec!["te-gemma4".to_owned()];
        // No GPU constructions remain (even if HostRam/Cold siblings remain in `constructions`).
        assert_eq!(
            plan_on_release_llm_cleanup(false, &te_a, &[]),
            OnReleaseLlmAction::FullUnloadAll
        );
        // Remaining GPU construction uses no TE (e.g. `ltx-2.5` released while `birefnet` stays on GPU).
        assert_eq!(
            plan_on_release_llm_cleanup(true, &te_a, &[]),
            OnReleaseLlmAction::FullUnloadAll
        );
        // Remaining GPU construction uses a different TE (while HostRam sibling sharing `te-gemma4` is ignored).
        assert_eq!(
            plan_on_release_llm_cleanup(true, &te_a, &["te-qwen3".to_owned()]),
            OnReleaseLlmAction::UnloadUnshared(vec!["te-gemma4".to_owned()])
        );
        // Remaining GPU construction shares the exact same TE -> keep it warm.
        assert_eq!(
            plan_on_release_llm_cleanup(true, &te_a, &["te-gemma4".to_owned()]),
            OnReleaseLlmAction::None
        );
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn server_pre_llm_vram_host_demotes_idle_siblings_lru_and_skips_active_leases() {
        let authority = Arc::new(GpuMemoryAuthority::new());
        let dev0 = authority.get_or_create_device(0, 32 * 1024 * 1024 * 1024);
        let key = |fam: &'static str, dev: i32| {
            crate::warm_cache::WarmRunnerKey::new(fam, dev, "sha", "vae", strassen::adapter::QuantPolicy::auto())
        };
        let (older_h3, newer_img, active_leased, other_gpu) = (
            Arc::new(ConstructionWarmCache::new()),
            Arc::new(ConstructionWarmCache::new()),
            Arc::new(ConstructionWarmCache::new()),
            Arc::new(ConstructionWarmCache::new()),
        );
        older_h3.insert(key("minimax-h3", 0), ());
        newer_img.insert(key("minimax-h3-image", 0), ());
        active_leased.insert(key("ltx25", 0), ());
        other_gpu.insert(key("flux2", 1), ());

        let _lease = dev0.acquire_model_lease("ltx-active");
        let host = ServerPreLlmVramHost {
            siblings: vec![
                ("ltx-active".into(), Arc::clone(&active_leased)),
                ("h3-image".into(), Arc::clone(&newer_img)),
                ("minimax-h3".into(), Arc::clone(&older_h3)),
                ("flux-gpu1".into(), Arc::clone(&other_gpu)),
            ],
            vram_authority: Arc::clone(&authority),
            prewarm: None,
        };
        // Stop once oldest LRU (`minimax-h3`) is demoted; never touch active lease or GPU 1.
        assert_eq!(
            host.demote_idle_siblings_until(0, &|| older_h3.residency() == Some(WarmResidency::HostRam)),
            1
        );
        assert_eq!(older_h3.residency(), Some(WarmResidency::HostRam));
        assert_eq!(newer_img.residency(), Some(WarmResidency::Gpu));
        assert_eq!(host.demote_idle_siblings_until(0, &|| false), 1);
        assert_eq!(newer_img.residency(), Some(WarmResidency::HostRam));
        assert_eq!(active_leased.residency(), Some(WarmResidency::Gpu));
        assert_eq!(other_gpu.residency(), Some(WarmResidency::Gpu));
        // Under low host/cgroup RAM, evict idle HostRam siblings in LRU order, skipping GPU/leased slots.
        assert_eq!(host.evict_idle_host_ram_siblings_until(&|| older_h3.residency().is_none()), 1);
        assert_eq!((older_h3.residency(), newer_img.residency()), (None, Some(WarmResidency::HostRam)));
        assert_eq!(host.evict_idle_host_ram_siblings_until(&|| false), 1);
        assert_eq!((newer_img.residency(), active_leased.residency(), other_gpu.residency()), (None, Some(WarmResidency::Gpu), Some(WarmResidency::Gpu)));
    }

    #[test]
    fn store_leases_tracked_and_echoed_in_hello_active_leases() {
        let dir = tempfile::tempdir().unwrap();
        let store_root = dir.path().join("ro-store");
        fs::create_dir_all(&store_root).unwrap();
        fs::write(store_root.join("format"), "{\"format\":\"tensorfs.store/1\"}").unwrap();
        let hdr = build_synthetic_flux2_header_cbor();
        let hdr_ref = ObjectRef::of(&hdr);
        let blob = store_root.join("blobs").join(&hdr_ref.sha256[..2]).join(&hdr_ref.sha256[2..4]).join(&hdr_ref.sha256);
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        fs::write(&blob, &hdr).unwrap();

        let mut session = ExecutorSession::new(ServerConfig::default());
        assert!(session.on_hello().hello.active_leases.is_empty());
        assert!(session.handle_command(sample_start_command()).unwrap().ok);
        let mk_load = |c: &str, snap: String, leases: &[&str]| Load {
            construction: c.into(), tensorfs: None, actor: String::new(), devices: "cuda:0".into(),
            models: vec![Binding {
                store: store_root.to_string_lossy().into_owned(),
                snapshot: snap,
                ..Binding::default()
            }],
            attention_pin: String::new(), store_leases: leases.iter().map(|s| (*s).into()).collect(),
        };
        assert!(!session.on_load(mk_load("c-bad", "0".repeat(64), &["must-not-stick"])).ok);
        assert!(session.on_hello().hello.active_leases.is_empty());

        let loaded = session.on_load(mk_load("c-ro", hdr_ref.id(), &["lease-b", "lease-a", "lease-a"]));
        assert!(loaded.ok, "RO load failed: {loaded:?}");
        assert!(!store_root.join("holds").exists(), "RO worker load must never create holds/");
        assert_eq!(session.on_hello().hello.active_leases, vec!["lease-a", "lease-b"]);
        {
            let _inv = session.worker_state.acquire_invoke_leases("req-1", &["lease-inv".into()]);
            assert_eq!(session.on_hello().hello.active_leases, vec!["lease-a", "lease-b", "lease-inv"]);
        }
        assert_eq!(session.on_hello().hello.active_leases, vec!["lease-a", "lease-b"]);
        session.on_release(&["c-ro".into()]);
        assert!(session.on_hello().hello.active_leases.is_empty());
    }

    #[test]
    fn zero_live_rw_store_shared_calls_in_cozy_runtime_src() {
        fn walk_rs(dir: &Path, out: &mut Vec<PathBuf>) {
            for e in fs::read_dir(dir).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() { walk_rs(&p, out); } else if p.extension().is_some_and(|x| x == "rs") { out.push(p); }
            }
        }
        let mut files = Vec::new();
        walk_rs(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
        assert!(!files.is_empty());
        let mut violations = Vec::new();
        for file in files {
            let text = fs::read_to_string(&file).unwrap().replace("\r\n", "\n");
            let prod = text.split("\n#[cfg(test)]\nmod tests").next().unwrap_or(&text);
            for (idx, raw) in prod.lines().enumerate() {
                let mut rest = raw.split("//").next().unwrap_or("");
                while let Some(pos) = rest.find("Store::shared(") {
                    let prev = pos.checked_sub(1).and_then(|i| rest[..=i].chars().next_back());
                    if !matches!(prev, Some(c) if c.is_ascii_alphanumeric() || c == '_') {
                        violations.push(format!("{}:{}: {}", file.display(), idx + 1, raw.trim()));
                        break;
                    }
                    rest = &rest[pos + "Store::shared(".len()..];
                }
            }
        }
        assert!(violations.is_empty(), "Live RW Store::shared( outside #[cfg(test)]:\n{}", violations.join("\n"));
    }

    #[test]
    fn option_b_nccl_init_failed_and_missing_comm_and_residency_report_events() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();
        let gang = vec![
            executor_api::PhysicalGpuId::new("GPU-a"),
            executor_api::PhysicalGpuId::new("GPU-b"),
        ];

        // 1. MintNcclUniqueId & InitNcclComm errors emit Event::NcclInitFailed with comm identity + hello.
        let mut session = ExecutorSession::new(ServerConfig::default());
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let mint_err = session
                .handle_command(Command::MintNcclUniqueId(executor_api::MintNcclUniqueId {
                    comm_id: 17,
                    gang_gpus: gang.clone(),
                    comm_generation: 3,
                    worker_incarnation: 0,
                }))
                .expect("mint reply");
            assert_eq!(mint_err.event, Some(Event::NcclInitFailed));
            assert!(!mint_err.ok && mint_err.comm_id == 17 && mint_err.comm_generation == 3);
            assert_eq!(mint_err.gang_gpus, gang);
            assert!(!mint_err.hello.gpu_uuid.is_empty() && mint_err.hello.worker_incarnation >= 1);
        }
        let init_err = session
            .handle_command(Command::InitNcclComm(executor_api::InitNcclComm {
                comm_id: 19,
                gang_gpus: gang.clone(),
                comm_generation: 4,
                rank: 1,
                world_size: 2,
                ordered_physical_ranks: vec![0, 1],
                unique_id_b64: "not-valid-base64!!!".into(),
                worker_incarnation: 0,
            }))
            .expect("init reply");
        assert_eq!(init_err.event, Some(Event::NcclInitFailed));
        assert!(!init_err.ok && init_err.comm_id == 19 && init_err.comm_generation == 4);
        assert_eq!(init_err.gang_gpus, gang);
        assert!(!init_err.hello.gpu_uuid.is_empty());

        // 1b. cr-422: CUDA error classifier & poisoned session fail closed on InitNcclComm/AbortNcclComm.
        assert!(is_nccl_cuda_error_message("ncclCommInitRank(rank=0, world=2) failed: ncclResult 1: unhandled cuda error"));
        assert!(is_nccl_cuda_error_message("cuda_context_poisoned: prior fault") && is_nccl_cuda_error_message("CUDA_ERROR_ILLEGAL_ADDRESS"));
        assert!(!is_nccl_cuda_error_message("exceeded 2-communicator per-GPU limit") && !is_nccl_cuda_error_message("invalid base64 ncclUniqueId"));
        let mut poisoned_sess = ExecutorSession::new(ServerConfig::default());
        poisoned_sess.poison_cuda_context("sticky fault prior to nccl init");
        let p_init = poisoned_sess.handle_command(Command::InitNcclComm(executor_api::InitNcclComm {
            comm_id: 21, gang_gpus: gang.clone(), comm_generation: 5, rank: 0, world_size: 2, ordered_physical_ranks: vec![0, 1], unique_id_b64: "A".repeat(172), worker_incarnation: 0,
        })).expect("poisoned init reply");
        assert!(p_init.event == Some(Event::NcclInitFailed) && !p_init.ok && !p_init.quiescent && p_init.code == CUDA_CONTEXT_POISONED_CODE && p_init.poisoned.contains("sticky fault"));
        let p_abort = poisoned_sess.handle_command(Command::AbortNcclComm(executor_api::AbortNcclComm {
            comm_id: 21, gang_gpus: gang.clone(), comm_generation: 5, worker_incarnation: 0, reason: "peer failed".into(),
        })).expect("poisoned abort reply");
        assert!(p_abort.event == Some(Event::NcclCommAborted) && !p_abort.quiescent && p_abort.poisoned.contains("sticky fault"));

        // 2. Invoke referencing unknown group_generation fails closed with nccl_comm_missing and emits Event::ResidencyReport.
        let spool = dir.path().join("spool-missing-comm");
        let mut inv = match sample_invoke_command("req-missing-comm", &spool) {
            Command::Invoke(i) => *i,
            _ => unreachable!(),
        };
        inv.group_generation = 777;
        let frames = round_trip_commands(
            vec![
                sample_start_command(),
                sample_load_command(&header_path),
                Command::PrepareRequest(PrepareRequest {
                    request_id: "req-missing-comm".into(),
                    construction: "c1".into(),
                    entrypoint: "generate_turbo".into(),
                    payload: Json(json!({ "width": 512, "height": 512, "steps": 4 })),
                    attention_kernel: String::new(),
                    bits: 8,
                    input_metadata: BTreeMap::new(),
                    project_scope: None,
                }),
                Command::Invoke(Box::new(inv)),
            ],
            ServerConfig::default(),
        );
        let reports: Vec<&Frame> = frames
            .iter()
            .filter(|f| f.event == Some(Event::ResidencyReport))
            .collect();
        assert_eq!(reports.len(), 2, "Load + Invoke must emit Event::ResidencyReport");
        assert_eq!(reports[0].gpu_residency.len(), 1);
        let reply = frames.last().expect("invoke reply");
        assert_eq!(reply.reply, "invoke");
        assert_eq!(
            reply.outcome.as_ref().map(|o| o.code.as_str()),
            Some("nccl_comm_missing")
        );
    }

    #[test]
    fn native_llm_on_load_priority_guard_encode_only_refusal_and_text_batch_spool() {
        let dir = tempfile::tempdir().unwrap();
        let make_llm_ckpt = |name: &str, model_type: &str| -> PathBuf {
            let mut cfg = Config::new();
            cfg.insert("model_type".into(), json!(model_type));
            let comp = Component {
                name: "model".into(), class: ClassRef::new("transformers", "5.0.0", "Qwen3ForCausalLM"), config: cfg,
                tensors: vec![Tensor { key: "model.embed_tokens.weight".into(), dtype: Dtype::BF16, shape: vec![2, 4], body: Body::Data(Location { chunk: 0, offset: 0, length: 16 }) }],
                assets: BTreeMap::new(), config_file: None,
            };
            let p = dir.path().join(name);
            fs::write(&p, Header::new(vec![ObjectRef { sha256: "1".repeat(64), length: align_chunk(16) }], None, vec![comp], Metadata::new()).unwrap().to_cbor().unwrap()).unwrap();
            p
        };
        let (qwen, gemma4, flux2) = (make_llm_ckpt("qwen3.cozytensors", "qwen3"), make_llm_ckpt("gemma4.cozytensors", "gemma4_unified"), dir.path().join("flux2.cozytensors"));
        fs::write(&flux2, build_synthetic_flux2_header_cbor()).unwrap();
        let mk_load = |c: &str, models: Vec<Binding>| Command::Load(Box::new(Load { construction: c.into(), tensorfs: None, actor: String::new(), devices: "cuda:0".into(), models, attention_pin: String::new(), store_leases: Vec::new() }));
        let bind = |slot: &str, app: &str, p: &Path| Binding { model_binding_path: slot.into(), application: app.into(), snapshot: p.to_string_lossy().into_owned(), ..Default::default() };

        let mut s = ExecutorSession::new(ServerConfig::default());
        assert!(s.handle_command(sample_start_command()).unwrap().ok);
        // 1. `[text_encoder (Qwen3), transformer (FLUX.2)]` & untyped `[model (Qwen3), transformer (FLUX.2)]` pick `flux2`, NOT `llm`!
        assert!(s.handle_command(mk_load("flux-te", vec![bind("text_encoder", "flux_2:app", &qwen), bind("transformer", "flux_2:app", &flux2)])).unwrap().ok);
        assert_eq!(s.constructions["flux-te"].family(), "flux2");
        assert!(s.constructions["flux-te"].text_encoder_binding.is_some());
        assert!(s.handle_command(mk_load("flux-untyped", vec![bind("model", "", &qwen), bind("transformer", "", &flux2)])).unwrap().ok);
        assert_eq!(s.constructions["flux-untyped"].family(), "flux2");
        // 2. Standalone LLM clears `text_encoder_binding` (zero redundant `cozy-llama` sidecar).
        assert!(s.handle_command(mk_load("llm-only", vec![bind("model", "qwen4:app", &qwen)])).unwrap().ok);
        assert_eq!(s.constructions["llm-only"].family(), "llm");
        assert!(s.constructions["llm-only"].text_encoder_binding.is_none());
        // 3. `on_prepare` refuses synthetic `gemma4_unified` with `code == "encode_only_checkpoint"`.
        assert!(s.handle_command(mk_load("gemma4-enc", vec![bind("model", "qwen4:app", &gemma4)])).unwrap().ok);
        let prep = s.handle_command(Command::PrepareRequest(PrepareRequest {
            request_id: "req-g4".into(), construction: "gemma4-enc".into(), entrypoint: "ask".into(),
            payload: Json(json!({"prompt": "hi"})), attention_kernel: String::new(), bits: 8, input_metadata: BTreeMap::new(), project_scope: None,
        })).unwrap();
        assert!(!prep.ok && prep.code == "encode_only_checkpoint");
        // 4. Spool write: `TextBatch` -> `{"texts": [...]}` (zero `"text"` / `"response_kind"`); `Text` -> `{"text": "..."}` (zero `"response_kind"`).
        let (sp_b, sp_s) = (dir.path().join("sp-b"), dir.path().join("sp-s"));
        fs::create_dir_all(&sp_b).unwrap(); fs::create_dir_all(&sp_s).unwrap();
        let inv_b = match sample_invoke_command("r-b", &sp_b) { Command::Invoke(i) => *i, _ => unreachable!() };
        let inv_s = match sample_invoke_command("r-s", &sp_s) { Command::Invoke(i) => *i, _ => unreachable!() };
        let mut ex = BTreeMap::from([("response_kind".into(), json!("ask_texts")), ("finish_reason".into(), json!("stop"))]);
        write_plugin_spool_outputs(&inv_b, &OutputSchema::List("texts".into()), "qwen4", &AppOutputs::TextBatch { texts: vec!["a".into(), "b".into()], extra_doc_fields: ex.clone(), peak_vram_bytes: 10 }).unwrap();
        let doc_b: Value = serde_json::from_slice(&fs::read(sp_b.join(RESULT_DOCUMENT)).unwrap()).unwrap();
        assert_eq!((&doc_b["texts"], &doc_b["finish_reason"], doc_b.get("text"), doc_b.get("response_kind")), (&json!(["a", "b"]), &json!("stop"), None, None));
        ex.insert("response_kind".into(), json!("single_text"));
        write_plugin_spool_outputs(&inv_s, &OutputSchema::Single("text".into()), "qwen4", &AppOutputs::Text { text: "solo".into(), extra_doc_fields: ex, peak_vram_bytes: 10 }).unwrap();
        let doc_s: Value = serde_json::from_slice(&fs::read(sp_s.join(RESULT_DOCUMENT)).unwrap()).unwrap();
        assert_eq!((&doc_s["text"], &doc_s["finish_reason"], doc_s.get("response_kind")), (&json!("solo"), &json!("stop"), None));
    }

    /// xs-282: an image result says the request fields its model took, by their names, and no fixed Diffusers field.
    #[test]
    fn generated_images_result_echoes_the_models_own_request_fields() {
        let dir = tempfile::tempdir().unwrap();
        let spool = dir.path().join("sp-img");
        fs::create_dir_all(&spool).unwrap();
        let invoke = match sample_invoke_command("r-img", &spool) { Command::Invoke(i) => *i, _ => unreachable!() };
        let mut meta = strassen_model::RunArtifactMeta::default();
        meta.echo_input("steps", 8usize);
        meta.echo_input("guidance", 4.0f32);
        let out = AppOutputs::GeneratedImages {
            images: vec![GeneratedImage { png_bytes: vec![1, 2, 3], width: 64, height: 64, seed: 7 }],
            format: ImageFormat::Png,
            prompt: "a fox".into(),
            width: 64,
            height: 64,
            seed: 7,
            references: Vec::new(),
            extra_doc_fields: meta.extra_doc_fields,
            peak_vram_bytes: 0,
        };
        write_plugin_spool_outputs(&invoke, &OutputSchema::Single("image".into()), "flux-2", &out).unwrap();
        let doc: Value = serde_json::from_slice(&fs::read(spool.join(RESULT_DOCUMENT)).unwrap()).unwrap();
        assert_eq!((&doc["steps"], &doc["guidance"], &doc["seed"]), (&json!(8), &json!(4.0), &json!(7)));
        assert_eq!(doc.get("guidance_scale"), None);
    }

    #[test]
    fn worker_preemption_polish_replies_drains_and_emits_residency_reports() {
        struct ChannelSink(mpsc::Sender<Frame>);
        impl FrameSink for ChannelSink {
            fn send_frame(&self, v: &Value) -> io::Result<()> { let _ = self.0.send(serde_json::from_value(v.clone()).unwrap()); Ok(()) }
        }
        let (tx, rx) = mpsc::channel();
        let sink: Arc<dyn FrameSink> = Arc::new(ChannelSink(tx));
        let (reg, ws) = (ActiveYieldRegistry::default(), WorkerState::new(&[0]));
        let gpu = ws.gpu_uuid();
        let st = |ep| executor_api::GangControlStamp { pause_epoch: ep, worker_incarnation: ws.worker_incarnation(), ..Default::default() };

        // 1. Missing gate & cancelled/un-stopped gate BOTH emit `AckNotYieldable` (never silent!).
        reg.yield_lender_vram(executor_api::YieldLenderVram { request_id: "missing".into(), stamp: st(1), lending_gpu: gpu.clone(), step_idx: 0 }, Arc::clone(&ws), Some(Arc::clone(&sink)));
        let f = rx.recv().unwrap();
        assert_eq!((f.event, f.not_yieldable_reason.as_str()), (Some(Event::AckNotYieldable), "no_active_yield_gate"));
        let _u = reg.register("req-u", 0, None, 0);
        reg.yield_lender_vram(executor_api::YieldLenderVram { request_id: "req-u".into(), stamp: st(1), lending_gpu: gpu.clone(), step_idx: 0 }, Arc::clone(&ws), Some(Arc::clone(&sink)));
        let f = rx.recv().unwrap();
        assert_eq!((f.event, f.not_yieldable_reason.as_str()), (Some(Event::AckNotYieldable), "cancelled"));
        reg.unregister("req-u");

        // 2. Missing active NCCL comm refuses `collectives_drained: true` with `AckNotYieldable`.
        let bad = reg.register("req-bad", 999, None, 0);
        let bg = Arc::clone(&bad);
        let bw = std::thread::spawn(move || { let _lg = bg.enter_loop(); while !bg.is_yield_requested() { std::thread::yield_now(); } let _ = bg.maybe_yield_at_step_boundary(1, None, || Ok(0), || Ok(())); });
        reg.suspend_gang(executor_api::SuspendGang { request_id: "req-bad".into(), stamp: st(2), lending_gpu: gpu.clone(), is_lender: true, reason: String::new() }, Arc::clone(&ws), Some(Arc::clone(&sink)));
        let f = rx.recv().unwrap();
        assert!(f.event == Some(Event::AckNotYieldable) && f.not_yieldable_reason.contains("nccl_comm_missing"));
        bw.join().unwrap(); reg.unregister("req-bad");

        // 3. Valid comm -> `GangStepStopped`, `YieldLenderVram` -> `AckYielded` + `ResidencyReport`, `RestoreLender` -> `LenderRestored` + `ResidencyReport`.
        ws.nccl_comm_table().insert_stub_for_test(42, 42, vec![gpu.clone()], 0, 1, vec![0], 0);
        let gate = reg.register("req-ok", 42, None, 0);
        let g = Arc::clone(&gate);
        let w = std::thread::spawn(move || { let _lg = g.enter_loop(); while !g.is_yield_requested() { std::thread::yield_now(); } g.maybe_yield_at_step_boundary(2, None, || Ok(4096), || Ok(())).unwrap(); });
        reg.suspend_gang(executor_api::SuspendGang { request_id: "req-ok".into(), stamp: st(3), lending_gpu: gpu.clone(), is_lender: true, reason: String::new() }, Arc::clone(&ws), Some(Arc::clone(&sink)));
        let stopped = rx.recv().unwrap();
        assert!(stopped.event == Some(Event::GangStepStopped) && stopped.collectives_drained && stopped.step_idx == Some(2));
        reg.yield_lender_vram(executor_api::YieldLenderVram { request_id: "req-ok".into(), stamp: st(3), lending_gpu: gpu.clone(), step_idx: 2 }, Arc::clone(&ws), Some(Arc::clone(&sink)));
        let y = rx.recv().unwrap();
        assert_eq!((y.event, y.freed_vram_bytes, rx.recv().unwrap().event), (Some(Event::AckYielded), Some(4096), Some(Event::ResidencyReport)));
        reg.restore_lender(executor_api::RestoreLender { request_id: "req-ok".into(), stamp: st(3), lending_gpu: gpu.clone(), host_ram_credit_bytes: None }, Arc::clone(&ws), Some(Arc::clone(&sink)));
        let r = rx.recv().unwrap();
        assert_eq!((r.event, r.restore_ok, rx.recv().unwrap().event), (Some(Event::LenderRestored), Some(true), Some(Event::ResidencyReport)));
        reg.resume_gang(executor_api::ResumeGang { request_id: "req-ok".into(), stamp: st(3), step_idx: 2 }, Arc::clone(&ws), Some(Arc::clone(&sink)));
        assert_eq!(rx.recv().unwrap().event, Some(Event::GangResumed));
        w.join().unwrap(); reg.unregister("req-ok");
    }

    #[derive(Debug, Clone)]
    pub(super) struct InvokeAdmissionSnapshot {
        pub(super) request_id: String,
        pub(super) local_devices: Vec<i32>,
        pub(super) logical_world_size: usize,
        pub(super) logical_rank: usize,
        pub(super) vram_budget_bytes: u64,
        pub(super) has_active_loras: bool,
        pub(super) tape: DryRunTape,
        pub(super) full_plan: DevicePrepPlan,
        pub(super) local_plan: DevicePrepPlan,
        pub(super) reservation: Option<AdmissionReservation>,
        pub(super) regimes: Vec<varena::RegimeDecision>,
    }

    pub(super) struct ExecutorTestHooks {
        pub(super) device_total_mem: Option<Option<u64>>,
        pub(super) workspace_resolver: Option<Arc<dyn WorkspaceResolver + Send + Sync>>,
        pub(super) parallel_capabilities: Option<Vec<executor_api::ParallelCapability>>,
        pub(super) last_invoke_admission: Option<InvokeAdmissionSnapshot>,
    }

    impl Default for ExecutorTestHooks {
        fn default() -> Self {
            Self {
                device_total_mem: Some(None),
                workspace_resolver: None,
                parallel_capabilities: None,
                last_invoke_admission: None,
            }
        }
    }

    impl ExecutorTestHooks {
        pub(super) fn boxed_workspace_resolver(&self) -> Option<Box<dyn WorkspaceResolver>> {
            struct ArcResolver(Arc<dyn WorkspaceResolver + Send + Sync>);
            impl WorkspaceResolver for ArcResolver {
                fn resolve_workspace(&self, q: &strassen::plan::WorkspaceQuery) -> strassen::plan::WorkspaceResolution { self.0.resolve_workspace(q) }
                fn resolve_workspace_detail(&self, q: &strassen::plan::WorkspaceQuery) -> strassen::plan::WorkspaceResolutionDetail { self.0.resolve_workspace_detail(q) }
            }
            self.workspace_resolver.as_ref().map(|r| -> Box<dyn WorkspaceResolver> { Box::new(ArcResolver(Arc::clone(r))) })
        }
    }

    #[test]
    fn option_b_multi_rank_and_h3_policy_admission_through_production_server_path() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        struct SdpaResolver(u64);
        impl WorkspaceResolver for SdpaResolver {
            fn resolve_workspace(&self, q: &strassen::plan::WorkspaceQuery) -> strassen::plan::WorkspaceResolution {
                if q.vendor_plan_tag.starts_with("sdpa:") { strassen::plan::WorkspaceResolution::Resolved(self.0) }
                else { strassen::plan::WorkspaceResolution::Unknown { reason: q.vendor_plan_tag.clone() } }
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let h3_hdr = dir.path().join("h3-a2-admit.cozytensors");
        fs::write(&h3_hdr, build_synthetic_minimax_h3_header_cbor()).unwrap();
        let sdpa_ws: Arc<dyn WorkspaceResolver + Send + Sync> = Arc::new(SdpaResolver(48 * MIB));

        let make_worker = |total_vram: u64, cap: Option<u64>, comm: Option<(u64, usize, usize)>| {
            let mut s = ExecutorSession::new(ServerConfig::default())
                .with_simulated_device_total_mem(Some(total_vram))
                .with_test_workspace_resolver(Arc::clone(&sdpa_ws))
                .with_test_parallel_capabilities(crate::ulysses_runtime::parallel_capabilities_for(true));
            let Command::Start(mut start) = sample_start_command() else { unreachable!() };
            start.application = "minimax-h3".into();
            start.gpu_memory_limit = cap;
            assert!(s.handle_command(Command::Start(start)).unwrap().ok);
            let Command::Load(load) = sample_load_command(&h3_hdr) else { unreachable!() };
            let load_rep = s.handle_command(Command::Load(load)).unwrap();
            assert!(load_rep.ok, "load failed: {load_rep:?}");
            if let Some((comm_gen, rank, world)) = comm {
                let gpus: Vec<executor_api::PhysicalGpuId> = (0..world).map(|i| executor_api::PhysicalGpuId(format!("GPU-{i}"))).collect();
                s.worker_state.nccl_comm_table().insert_stub_for_test(comm_gen, comm_gen, gpus, rank, world, (0..world as u32).collect(), 0);
            }
            s
        };
        let drive = |sess: &mut ExecutorSession, req_id: &str, payload: Value, inputs: BTreeMap<String, executor_api::InputFile>, gpus: Vec<u32>, group_gen: u64| {
            let prep_rep = sess.handle_command(make_test_prepare(req_id, "c1", "generate", payload)).unwrap();
            assert!(prep_rep.ok, "prepare failed: {prep_rep:?}");
            let Command::Invoke(mut inv) = sample_invoke_command(req_id, &dir.path().join(req_id)) else { unreachable!() };
            inv.entrypoint = "generate".into();
            inv.inputs = inputs;
            inv.target_devices = vec![0];
            inv.gpus = gpus;
            inv.group_generation = group_gen;
            let reply = sess.handle_command(Command::Invoke(inv)).unwrap();
            let snap = sess.last_invoke_admission().cloned().unwrap_or_else(|| panic!("no admission snapshot; reply={reply:?}"));
            (reply, snap)
        };

        // 1. World-1 vs 2-rank asymmetric Option B (`target_devices = [0]` on both ranks) + 4-rank.
        let payload_5s = json!({"prompt": "cinematic harbor", "duration_s": 5, "turbo": false});
        let mut w1 = make_worker(80 * GIB, None, None);
        let (_, s_w1) = drive(&mut w1, "a2-w1", payload_5s.clone(), BTreeMap::new(), vec![0], 0);
        assert_eq!((s_w1.logical_world_size, s_w1.logical_rank), (1, 0));
        assert!(s_w1.tape.collective_bytes_per_rank.iter().all(|&b| b == 0));
        let res_w1 = s_w1.reservation.as_ref().expect("w1 admitted").reserved_bytes_per_rank[0];

        let mut w2_r0 = make_worker(80 * GIB, None, Some((77, 0, 2)));
        let mut w2_r1 = make_worker(80 * GIB, None, Some((77, 1, 2)));
        let (_, s2_0) = drive(&mut w2_r0, "a2-w2-r0", payload_5s.clone(), BTreeMap::new(), vec![0, 1], 77);
        let (_, s2_1) = drive(&mut w2_r1, "a2-w2-r1", payload_5s.clone(), BTreeMap::new(), vec![0, 1], 77);
        assert_eq!((s2_0.local_devices.as_slice(), s2_0.logical_world_size, s2_0.logical_rank), (&[0][..], 2, 0));
        assert_eq!((s2_1.local_devices.as_slice(), s2_1.logical_world_size, s2_1.logical_rank), (&[0][..], 2, 1));
        assert_ne!(s2_0.tape.op_sequence_fingerprint(), s2_1.tape.op_sequence_fingerprint());
        assert_eq!(s2_0.tape.collective_bytes_per_rank.len(), 2);
        assert_eq!(s2_0.tape.collective_bytes_per_rank, s2_1.tape.collective_bytes_per_rank);
        assert!(s2_0.tape.collective_bytes_per_rank[0] > 0 && s2_1.tape.collective_bytes_per_rank[1] > 0);
        let (r2_0, r2_1) = (s2_0.reservation.as_ref().unwrap(), s2_1.reservation.as_ref().unwrap());
        assert_eq!((r2_0.reserved_bytes_per_rank.len(), r2_1.reserved_bytes_per_rank.len()), (1, 1));
        assert_eq!(r2_0.reserved_bytes_per_rank[0], s2_0.full_plan.per_rank_total_bytes[0]);
        assert_eq!(r2_1.reserved_bytes_per_rank[0], s2_1.full_plan.per_rank_total_bytes[1]);
        assert!(s2_0.local_plan.activation_peak_bytes < s_w1.local_plan.activation_peak_bytes);
        assert!(s2_1.local_plan.activation_peak_bytes < s_w1.local_plan.activation_peak_bytes);

        let mut snaps4 = Vec::new();
        for r in 0..4usize {
            let mut wk = make_worker(80 * GIB, None, Some((88, r, 4)));
            let (_, snap) = drive(&mut wk, &format!("a2-w4-r{r}"), payload_5s.clone(), BTreeMap::new(), vec![0, 1, 2, 3], 88);
            assert_eq!((snap.local_devices.as_slice(), snap.logical_world_size, snap.logical_rank), (&[0][..], 4, r));
            assert_eq!(snap.tape.collective_bytes_per_rank.len(), 4);
            assert!(snap.tape.collective_bytes_per_rank[r] > 0);
            let res = snap.reservation.as_ref().expect("4-rank admitted");
            assert_eq!(res.reserved_bytes_per_rank, vec![snap.full_plan.per_rank_total_bytes[r]]);
            assert!(res.reserved_bytes_per_rank[0] < res_w1, "rank {r} local reservation ({}) must be < world-1 ({res_w1})", res.reserved_bytes_per_rank[0]);
            snaps4.push(snap);
        }
        assert_ne!(snaps4[0].tape.op_sequence_fingerprint(), snaps4[3].tape.op_sequence_fingerprint());

        // Real admission boundary proof on a 32 GiB GPU whose free headroom sits strictly between
        // rank-3's local shard (`r3_bytes`) and world-1's full sequence (`res_w1`): world-1 is
        // refused (`device_busy`), while rank-3 of world-4 with `target_devices = [0]` is admitted!
        let r3_bytes = snaps4[3].reservation.as_ref().unwrap().reserved_bytes_per_rank[0];
        assert!(r3_bytes + 512 * MIB < res_w1);
        let occupy_to_leave = |sess: &ExecutorSession, leave_bytes: u64| {
            let dev = sess.vram_authority.get_or_create_device(0, 32 * GIB);
            let avail = dev.snapshot().usable_capacity_bytes;
            dev.try_reserve_floor(avail.saturating_sub(leave_bytes), &BTreeSet::new()).unwrap()
        };
        let mut tight_w1 = make_worker(32 * GIB, None, None);
        let _hold_w1 = occupy_to_leave(&tight_w1, r3_bytes + 256 * MIB);
        let (rep_w1, snap_tw1) = drive(&mut tight_w1, "a2-tight-w1", payload_5s.clone(), BTreeMap::new(), vec![0], 0);
        assert_eq!(rep_w1.outcome.as_ref().map(|o| o.code.as_str()), Some("device_busy"));
        assert!(snap_tw1.reservation.is_none());
        let mut tight_r3 = make_worker(32 * GIB, None, Some((88, 3, 4)));
        let _hold_r3 = occupy_to_leave(&tight_r3, r3_bytes + 256 * MIB);
        let (rep_r3, snap_tr3) = drive(&mut tight_r3, "a2-tight-r3", payload_5s.clone(), BTreeMap::new(), vec![0, 1, 2, 3], 88);
        assert_ne!(rep_r3.outcome.as_ref().map(|o| o.code.as_str()), Some("device_busy"));
        assert_eq!(snap_tr3.reservation.as_ref().unwrap().reserved_bytes_per_rank, vec![r3_bytes]);

        // 2. Production H3 admission threads effective VRAM budget (6 GiB striped vs 32 GiB full),
        //    keyframes/references, and active Turbo/LoRA schedule.
        let p15 = json!({"prompt": "long sequence", "duration_s": 15, "turbo": true});
        let mut w_6g = make_worker(32 * GIB, Some(6 * GIB), None);
        let mut w_32g = make_worker(32 * GIB, None, None);
        let (_, s_6g) = drive(&mut w_6g, "a2-h3-6g", p15.clone(), BTreeMap::new(), vec![0], 0);
        let (_, s_32g) = drive(&mut w_32g, "a2-h3-32g", p15, BTreeMap::new(), vec![0], 0);
        assert_eq!((s_6g.request_id.as_str(), s_6g.vram_budget_bytes, s_32g.vram_budget_bytes), ("a2-h3-6g", 6 * GIB, 32 * GIB));
        assert!(s_6g.local_plan.activation_peak_bytes < s_32g.local_plan.activation_peak_bytes);
        assert!(s_6g.reservation.is_some() && s_32g.reservation.is_some());
        assert!(!s_6g.regimes.is_empty() && !s_32g.regimes.is_empty() && !s_6g.has_active_loras);

        // Staged keyframe image on production `on_invoke` expands H3 admission tape vs no-keyframe.
        let kf_path = dir.path().join("kf.png");
        fs::write(&kf_path, [0u8; 16]).unwrap();
        let mut kf_inputs = BTreeMap::new();
        kf_inputs.insert("first_frame".into(), executor_api::InputFile { local: kf_path, media_type: "image/png".into(), digest: String::new(), length: 16, order: 0 });
        let (_, s_kf) = drive(&mut w1, "a2-h3-kf", json!({"prompt": "cinematic harbor", "duration_s": 5, "turbo": false, "first_frame": "first_frame"}), kf_inputs, vec![0], 0);
        assert!(s_kf.tape.persistent_bytes > s_w1.tape.persistent_bytes);
        assert_ne!(s_kf.tape.op_sequence_fingerprint(), s_w1.tape.op_sequence_fingerprint());
    }

    #[test]
    fn dat2_face_swap_and_metal_tapes_resolve_zero_unknowns_and_admit() {
        use strassen_model::ModelPlugin as _;
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        // 1. Real DAT2 DryRunTape (F32 + depthwise `g != 1` convs): 0 unknowns & admitted on BOTH
        //    CUDA fallback resolver and MetalWorkspaceResolver (N3 + N7).
        let dat2_plugin = upscale_dat2::UpscaleDat2Plugin::new();
        let mut dat2_slots = strassen_model::WeightSlots::new();
        dat2_slots.insert_resource("dat2_config", Arc::new(upscale_dat2::Dat2Config::tiny_test()));
        let dat2_tape = dat2_plugin
            .build_dry_run_tape(SmArch::Sm89, 1, 0, &DenoiseGeometry::image(64, 64), &dat2_slots)
            .expect("upscale-dat2 dry_run_tape");
        assert!(dat2_tape.ops.iter().any(|o| o.vendor_plan_tag.as_deref().is_some_and(|t| t.contains("dtype=f32") && !t.contains(",g=1,"))));
        assert!(dat2_tape.ops.iter().any(|o| o.vendor_plan_tag.as_deref().is_some_and(|t| t.contains("dtype=f32") && t.contains(",g=1,"))));
        assert!(CudaFallbackWorkspaceResolver::covers_tape_without_cudnn(&dat2_tape));

        // 2. Real face-swap DryRunTape (YuNet + ArcFace + AdaInSwapper F32 + depthwise convs).
        let swap_tape = face_swap::build_face_identity_dry_run_tape(
            128, 128, face_swap::FaceIdentityEntrypoint::SwapFace,
        );
        assert!(swap_tape.ops.iter().any(|o| o.vendor_plan_tag.as_deref().is_some_and(|t| t.starts_with("conv2d:") && t.contains("dtype=f32"))));
        assert!(CudaFallbackWorkspaceResolver::covers_tape_without_cudnn(&swap_tape));

        let profile = RegimeWeightProfile { total_weight_bytes: 256 * MIB, pinned_weight_bytes: 256 * MIB, max_block_bytes: 0, tiled_activation_bytes: 0 };
        for (name, tape) in [("dat2", &dat2_tape), ("face-swap", &swap_tape)] {
            for (rname, res) in [
                ("cuda-fallback", Arc::new(CudaFallbackWorkspaceResolver) as Arc<dyn WorkspaceResolver + Send + Sync>),
                ("metal", Arc::new(MetalWorkspaceResolver) as Arc<dyn WorkspaceResolver + Send + Sync>),
            ] {
                let mut sess = ExecutorSession::new(ServerConfig::default()).with_test_workspace_resolver(res);
                sess.vram_authority.get_or_create_device(0, 6 * GIB);
                let (plan, reservation, _guard, _) = sess
                    .prepare_and_admit_dry_run_tape(tape, profile, &[0], name, &format!("req-{name}-{rname}"))
                    .unwrap_or_else(|e| panic!("{name} failed admission on {rname}: {e}"));
                assert!(plan.unknowns.is_empty(), "{name} on {rname} had unknowns: {:?}", plan.unknowns);
                assert!(reservation.reserved_bytes_per_rank[0] > 0);
            }
        }

        // 3. MetalWorkspaceResolver admits DiT tapes with sdpa: + conv2d: + conv3d: (N7).
        let mut metal_dit = DryRunTape::new("metal-dit");
        metal_dit.record_op(TapeOp::new("sdpa", vec![], vec![vec![1, 64, 8, 128]], strassen::tensor::DType::Bf16)
            .with_vendor_plan("sdpa:b=1,sq=64,sk=64,hq=8,hkv=8,d=128,causal=0,dtype=bf16"));
        metal_dit.record_op(TapeOp::new("conv2d", vec![], vec![vec![1, 32, 32, 32]], strassen::tensor::DType::Bf16)
            .with_vendor_plan("conv2d:n=1,ci=16,hi=32,wi=32,co=32,kh=3,kw=3,sh=1,sw=1,ph=1,pw=1,dh=1,dw=1,g=1,layout=nhwc,dtype=bf16"));
        let mut msess = ExecutorSession::new(ServerConfig::default())
            .with_test_workspace_resolver(Arc::new(MetalWorkspaceResolver));
        msess.vram_authority.get_or_create_device(0, 16 * GIB);
        let (mplan, _, _, _) = msess
            .prepare_and_admit_dry_run_tape(&metal_dit, profile, &[0], "dit", "req-metal-dit")
            .expect("MetalWorkspaceResolver must admit DiT sdpa/conv2d tape");
        assert!(mplan.unknowns.is_empty());
    }

    #[test]
    fn admission_deduplicates_pinned_transfers_excludes_post_denoise_vae_and_walks_regime_ladder() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        // 1. Post-denoise companion slots (`vae`, `audio_vae`, `vocoder`, `latent_upsampler`)
        //    are excluded from DiT denoise admission while active companions (`connectors`) stay.
        assert!(is_post_denoise_companion_slot("vae"));
        assert!(is_post_denoise_companion_slot("model.audio_vae"));
        assert!(is_post_denoise_companion_slot("vocoder"));
        assert!(is_post_denoise_companion_slot("latent_upsampler"));
        assert!(!is_post_denoise_companion_slot("connectors"));
        assert!(!is_post_denoise_companion_slot("flash"));

        // 2. Pinned-module transfers recorded on `DryRunTape` are NOT double-counted in
        //    `build_invoke_admission_tape` (H3's `pinned_shared` stays in `persistent_bytes`
        //    ONCE while `tape.transfers` retains only streamed block transfers).
        let dir = tempfile::tempdir().unwrap();
        let h3_hdr = dir.path().join("h3-n5.cozytensors");
        fs::write(&h3_hdr, build_synthetic_minimax_h3_header_cbor()).unwrap();
        let mut sess = ExecutorSession::new(ServerConfig::default())
            .with_simulated_device_total_mem(Some(32 * GIB));
        let Command::Start(mut start) = sample_start_command() else { unreachable!() };
        start.application = "minimax-h3".into();
        assert!(sess.handle_command(Command::Start(start)).unwrap().ok);
        let Command::Load(load) = sample_load_command(&h3_hdr) else { unreachable!() };
        assert!(sess.handle_command(Command::Load(load)).unwrap().ok);
        let (h3_tape, h3_prof) = sess.build_invoke_admission_tape(
            "c1", 1, 0, Some(&DenoiseGeometry::video(768, 768, 17)), None,
            &strassen_model::plugin::DryRunOptions::default().with_vram_budget_bytes(32 * GIB),
            &BTreeMap::new(),
        ).expect("h3 admission tape");
        assert!(
            h3_tape.transfers.iter().all(|tr| tr.label != "pinned_shared"),
            "pinned_shared transfer must be deduplicated out of tape.transfers (counted once in persistent_bytes)"
        );
        let h3_plan = DevicePrepPlan::prepare(&h3_tape, &OfflineUnknownResolver, 1);
        if h3_prof.max_block_bytes > 0 {
            assert!(
                h3_plan.transfer_peak_bytes <= strassen::plan::round_up_vmm_page(h3_prof.max_block_bytes),
                "transfer_peak_bytes ({}) must not include double-counted pinned_shared (max_block={})",
                h3_plan.transfer_peak_bytes, h3_prof.max_block_bytes
            );
        }

        // 3. No under-reserving TiledFallback regime step-down (`GEMINI-NEXT-2.md` §3.2): when an
        //    untiled tape exceeds 6 GiB usable capacity, `prepare_and_admit_dry_run_tape` MUST
        //    refuse with `ImpossibleRequest` instead of fabricating a smaller `TiledFallback`
        //    reservation (letting `on_invoke_inner`'s genuine tighter-budget re-dry ladder run).
        let mut big_tape = DryRunTape::new("no-under-reserving-tiled-fallback");
        big_tape.set_persistent_bytes(1 * GIB);
        big_tape.record_op(TapeOp::new("attn", vec![], vec![vec![1, 1024, 1024, 3072]], strassen::tensor::DType::Bf16));
        big_tape.record_transfer("blocks.0", 512 * MIB, 0, 0);
        let tiled_profile = RegimeWeightProfile {
            total_weight_bytes: 12 * GIB,
            pinned_weight_bytes: 1 * GIB,
            max_block_bytes: 512 * MIB,
            tiled_activation_bytes: 1 * GIB,
        };
        let mut ladder_sess = ExecutorSession::new(ServerConfig::default());
        ladder_sess.vram_authority.get_or_create_device(40, 6 * GIB);
        let err_tiled = ladder_sess
            .prepare_and_admit_dry_run_tape(&big_tape, tiled_profile, &[40], "c1", "req-no-fake-tiled")
            .err()
            .expect("must NOT under-reserve via TiledFallback guess when untiled tape exceeds usable VRAM");
        assert!(matches!(err_tiled.kind, AdmissionError::ImpossibleRequest { .. }));

        let impossible_profile = RegimeWeightProfile {
            total_weight_bytes: 20 * GIB,
            pinned_weight_bytes: 4 * GIB,
            max_block_bytes: 2 * GIB,
            tiled_activation_bytes: 2 * GIB,
        };
        let err = ladder_sess
            .prepare_and_admit_dry_run_tape(&big_tape, impossible_profile, &[40], "c1", "req-oom")
            .err()
            .expect("truly impossible job must still be refused");
        assert!(matches!(err.kind, AdmissionError::ImpossibleRequest { .. }));

        // 4. `DeviceBusy` refusal frame carries structured retryable VRAM fields for NodeScheduler queueing (§3.5).
        let busy_frame = invoke_admission_error_to_frame(
            DeviceAdmissionError {
                kind: AdmissionError::DeviceBusy {
                    rank: 0,
                    required_bytes: 20 * GIB,
                    usable_bytes: 12 * GIB,
                    total_bytes: 32 * GIB,
                },
                gpu_id: Some(0),
                gpu_uuid: None,
            },
            "req-busy-meta".into(),
            "h3",
            50,
            20 * GIB,
            Instant::now(),
        )
        .unwrap();
        assert!(busy_frame.ok && busy_frame.quiescent);
        assert_eq!(busy_frame.outcome.as_ref().map(|o| o.code.as_str()), Some("device_busy"));
        assert_eq!(busy_frame.fields.get("retryable").and_then(Value::as_bool), Some(true));
        assert_eq!(busy_frame.fields.get("required_vram_bytes").and_then(Value::as_u64), Some(20 * GIB));
        assert_eq!(busy_frame.fields.get("usable_vram_bytes").and_then(Value::as_u64), Some(12 * GIB));
        assert_eq!(busy_frame.fields.get("total_vram_bytes").and_then(Value::as_u64), Some(32 * GIB));
    }

    #[test]
    fn p1_6_load_prewarms_default_shapes_plumbs_kernel_cache_and_reports_real_compile_ms() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct CountingWarmResolver(Arc<AtomicUsize>);
        impl WorkspaceResolver for CountingWarmResolver {
            fn resolve_workspace(&self, _q: &strassen::plan::WorkspaceQuery) -> strassen::plan::WorkspaceResolution {
                self.0.fetch_add(1, Ordering::Relaxed); strassen::telemetry::record_cudnn_compile(4_200, 1, 0, 0); strassen::plan::WorkspaceResolution::Resolved(0)
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let (cache_root, hdr, queries) = (dir.path().join("kernel-cache"), dir.path().join("flux2-prewarm.cozytensors"), Arc::new(AtomicUsize::new(0)));
        fs::write(&hdr, build_synthetic_flux2_header_cbor()).unwrap();
        let mut session = ExecutorSession::new(ServerConfig { kernel_cache: Some(cache_root.clone()), ..ServerConfig::default() })
            .with_test_workspace_resolver(Arc::new(CountingWarmResolver(Arc::clone(&queries))));
        assert_eq!(strassen::engine::default_cudnn_cache_dir(), Some(cache_root.join("cudnn_plans")));
        let Command::Start(mut start) = sample_start_command() else { unreachable!() };
        start.gpu_memory_limit = Some(24 * 1024 * 1024 * 1024);
        assert!(session.handle_command(Command::Start(start)).unwrap().ok);
        let load = session.handle_command(sample_load_command(&hdr)).unwrap();
        let facts = load.facts.expect("load facts");
        assert!(load.ok && queries.load(Ordering::Relaxed) > 0 && facts.warm_ms.unwrap_or(0.0) > 0.0 && facts.stages.iter().any(|(n, ms)| n == "prewarm_cudnn_plans" && *ms > 0.0));
        let (mut cold_f, mut warm_f, mut conv_f) = (Frame::default(), Frame::default(), Frame::default());
        attach_invoke_telemetry(&mut cold_f, "req-c", "flux2", "generate", "", Some(0), &[0], None, SmArch::Sm120, &strassen::telemetry::DispatchSnapshot { attn_cudnn9: 24, cudnn_compile_us: 15_750, cudnn_compiles: 1, ..Default::default() }, &[], &[], 120.0);
        attach_invoke_telemetry(&mut warm_f, "req-w", "flux2", "generate", "", Some(0), &[0], None, SmArch::Sm120, &strassen::telemetry::DispatchSnapshot { attn_cudnn9: 24, cudnn_cache_hits: 24, ..Default::default() }, &[], &[], 80.0);
        attach_invoke_telemetry(&mut conv_f, "req-v", "flux2", "generate", "", Some(0), &[0], None, SmArch::Sm120, &strassen::telemetry::DispatchSnapshot { cudnn_compile_us: 8_500, cudnn_compiles: 1, ..Default::default() }, &[], &[], 40.0);
        assert!((cold_f.execution["gpus"][0]["attention"]["kernels"][0]["compile_ms"].as_f64().unwrap() - 15.75).abs() < 1e-6 && cold_f.observations.as_array().unwrap().iter().any(|o| o["name"] == "kernel.cudnn_cache"));
        assert_eq!(warm_f.execution["gpus"][0]["attention"]["kernels"][0]["compile_ms"].as_f64(), Some(0.0));
        assert!((conv_f.execution["gpus"][0]["kernels"][0]["compile_ms"].as_f64().unwrap() - 8.5).abs() < 1e-6);
        strassen::engine::set_default_cudnn_cache_dir(None);
    }

    #[test]
    fn invoke_settled_failed_or_cancelled_classifies_terminal_outcomes() {
        let mk = |t: &str| Frame {
            reply: "invoke".into(), ok: true, quiescent: true,
            outcome: Some(Outcome { terminal: t.into(), origin: String::new(), code: String::new(), message: String::new(), traceback: String::new() }),
            ..Frame::default()
        };
        assert!(invoke_settled_failed_or_cancelled(&mk("failed")) && invoke_settled_failed_or_cancelled(&mk("canceled")));
        assert!(invoke_settled_failed_or_cancelled(&Frame { poisoned: "sticky cuda fault".into(), ..Frame::default() }));
        assert!(!invoke_settled_failed_or_cancelled(&mk("succeeded")) && !invoke_settled_failed_or_cancelled(&mk("completed")) && !invoke_settled_failed_or_cancelled(&mk("refused")));
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn failed_and_cancelled_invoke_release_gpu_and_host_residency_at_settle_and_admit_next_run() {
        use crate::warm_cache::WarmRunnerKey;
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        struct FixedWsResolver(u64);
        impl WorkspaceResolver for FixedWsResolver {
            fn resolve_workspace(&self, _: &strassen::plan::WorkspaceQuery) -> strassen::plan::WorkspaceResolution { strassen::plan::WorkspaceResolution::Resolved(self.0) }
        }
        let _budget_guard = crate::worker_state::lock_global_pinned_host_budget_for_test();
        let dir = tempfile::tempdir().unwrap();
        let (hdr_a, hdr_b) = (dir.path().join("a.cozytensors"), dir.path().join("b.cozytensors"));
        fs::write(&hdr_a, build_synthetic_minimax_h3_header_cbor()).unwrap();
        fs::write(&hdr_b, build_synthetic_flux2_header_cbor()).unwrap();
        let mut session = ExecutorSession::new(ServerConfig::default())
            .with_simulated_device_total_mem(Some(24 * GIB))
            .with_test_workspace_resolver(Arc::new(FixedWsResolver(256 * MIB)));
        let Command::Start(mut start) = sample_start_command() else { unreachable!() };
        (start.application, start.gpu_memory_limit) = ("minimax-h3".into(), None);
        assert!(session.handle_command(Command::Start(start)).unwrap().ok);
        for (name, path) in [("model-a", &hdr_a), ("model-b", &hdr_b)] {
            let Command::Load(mut load) = sample_load_command(path) else { unreachable!() };
            load.construction = name.into();
            assert!(session.handle_command(Command::Load(load)).unwrap().ok);
        }
        let (sha_a, sha_b) = (session.constructions["model-a"].primary_checkpoint.id().sha256.clone(), session.constructions["model-b"].primary_checkpoint.id().sha256.clone());
        assert_ne!(sha_a, sha_b);
        let key_a = WarmRunnerKey::new("minimax-h3", 0, "sha-a", "", strassen::adapter::QuantPolicy::auto());
        session.constructions["model-a"].warm_runner.insert(key_a.clone(), ());
        let gpu0 = session.vram_authority.get_or_create_device(0, 24 * GIB);
        gpu0.set_model_residency("model-a", ModelResidencyTier::Gpu, 21 * GIB, 21 * GIB, 16 * GIB, 1);
        assert!(gpu0.snapshot().accounted_free_vram_bytes < 4 * GIB);
        let slab_bytes = 8 * (MIB as usize);
        let host_budget = strassen::internal::weights::GlobalPinnedHostBudget::with_limit(slab_bytes);
        let reg_slab = |sha: &str, b: &Arc<strassen::internal::weights::GlobalPinnedHostBudget>| {
            let s = Arc::new(strassen::internal::weights::EvictablePinnedSlot::new(strassen::internal::weights::direct_pinned_owner_tag(sha, "transformer", "denoise"), slab_bytes));
            strassen::internal::weights::global_pinned_slab_registry().register(Arc::downgrade(&s) as std::sync::Weak<dyn strassen::internal::weights::EvictablePinnedEntry>);
            s.set(Arc::new(b.try_reserve(slab_bytes).expect("fill host budget")));
            s
        };
        let slot_a = reg_slab(&sha_a, &host_budget);
        assert!(host_budget.try_reserve(slab_bytes).is_none());

        // 1. Failed run releases warm runner, GPU authority, pinned host slabs & emits Cold report at settle.
        assert!(session.handle_command(make_test_prepare("req-a-fail", "model-a", "generate", json!({"prompt": "storm", "duration_s": 5, "turbo": false}))).unwrap().ok);
        let Command::Invoke(mut inv_fail) = sample_invoke_command("req-a-fail", &dir.path().join("s1")) else { unreachable!() };
        (inv_fail.construction, inv_fail.entrypoint, inv_fail.target_devices, inv_fail.display_limit) = ("model-a".into(), "generate".into(), vec![0], vec![512 * MIB]);
        let mut wire = Vec::new();
        let reply = session.handle_command_with_writer(Command::Invoke(inv_fail), &mut wire).unwrap().unwrap();
        assert_eq!(reply.outcome.as_ref().map(|o| o.terminal.as_str()), Some("failed"));
        assert!(session.constructions["model-a"].warm_runner.residency().is_none() && !slot_a.is_present() && host_budget.used_bytes() == 0);
        assert_eq!((gpu0.snapshot().gpu_model_count, gpu0.snapshot().model_weight_vram_bytes, gpu0.snapshot().host_ram_models_bytes), (0, 0, 0));
        assert!(reply.resident_models.as_deref().unwrap_or(&[]).iter().any(|r| r.construction == "model-a" && r.tier == ResidencyTier::Cold));
        let (mut rdr, mut saw_cold) = (Cursor::new(wire), false);
        while let Some(raw) = read_frame(&mut rdr).unwrap() {
            let f: Frame = serde_json::from_slice(&raw).unwrap();
            if f.event == Some(Event::ResidencyReport) { saw_cold |= f.gpu_residency[0].resident_models.iter().any(|r| r.construction == "model-a" && r.tier == ResidencyTier::Cold); }
        }
        assert!(saw_cold);

        // Second run immediately claims freed host RAM + 20 GiB GPU VRAM and succeeds admission.
        let _run_b_host = host_budget.try_reserve(slab_bytes).expect("second run must claim freed host RAM");
        session.apply_invoke_display_limit(&[], &[0]);
        assert!(gpu0.snapshot().accounted_free_vram_bytes >= 20 * GIB);
        let _admitted = session.vram_authority.admit_and_reserve_plan(&[0], &unit_plan(4 * GIB, 16 * GIB), "req-b", &BTreeSet::from(["model-b".to_owned()]), &[]).expect("second run must succeed");
        drop((_admitted, _run_b_host));

        // 2. Cancelled run (`hunyuan_cancel`) releases its own residency while sparing healthy siblings.
        session.constructions["model-a"].warm_runner.insert(key_a, ());
        session.constructions["model-b"].warm_runner.insert(WarmRunnerKey::new("flux2", 0, "sha-b", "", strassen::adapter::QuantPolicy::auto()), ());
        gpu0.set_model_residency("model-a", ModelResidencyTier::Gpu, 10 * GIB, 10 * GIB, 8 * GIB, 2);
        gpu0.set_model_residency("model-b", ModelResidencyTier::Gpu, 8 * GIB, 8 * GIB, 6 * GIB, 3);
        let host_budget2 = strassen::internal::weights::GlobalPinnedHostBudget::with_limit(slab_bytes * 2);
        slot_a.set(Arc::new(host_budget2.try_reserve(slab_bytes).unwrap()));
        let slot_b = reg_slab(&sha_b, &host_budget2);
        assert!(session.handle_command(make_test_prepare("req-a-cancel", "model-a", "generate", json!({"prompt": "cancel", "duration_s": 5, "turbo": false}))).unwrap().ok);
        assert!(session.handle_command(Command::Cancel(Cancel { request_id: "req-a-cancel".into() })).is_none());
        let Command::Invoke(mut inv_cancel) = sample_invoke_command("req-a-cancel", &dir.path().join("s2")) else { unreachable!() };
        (inv_cancel.construction, inv_cancel.entrypoint, inv_cancel.target_devices) = ("model-a".into(), "generate".into(), vec![0]);
        let cancel_reply = session.handle_command(Command::Invoke(inv_cancel)).unwrap();
        assert_eq!(cancel_reply.outcome.as_ref().map(|o| o.terminal.as_str()), Some("canceled"));
        assert_eq!((session.constructions["model-a"].warm_runner.residency(), session.constructions["model-b"].warm_runner.residency()), (None, Some(WarmResidency::Gpu)));
        assert!(!slot_a.is_present() && slot_b.is_present() && gpu0.snapshot().gpu_model_count == 1 && gpu0.snapshot().model_weight_vram_bytes == 8 * GIB);
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn on_release_evicts_pinned_host_slabs_for_released_constructions() {
        use crate::warm_cache::WarmRunnerKey;
        const MIB: usize = 1024 * 1024;
        let _budget_guard = crate::worker_state::lock_global_pinned_host_budget_for_test();
        let dir = tempfile::tempdir().unwrap();
        let (hdr_a, hdr_b) = (dir.path().join("rel-a.cozytensors"), dir.path().join("rel-b.cozytensors"));
        fs::write(&hdr_a, build_synthetic_minimax_h3_header_cbor()).unwrap();
        fs::write(&hdr_b, build_synthetic_flux2_header_cbor()).unwrap();
        let mut session = ExecutorSession::new(ServerConfig::default());
        let Command::Start(mut start) = sample_start_command() else { unreachable!() };
        start.application = "minimax-h3".into();
        assert!(session.handle_command(Command::Start(start)).unwrap().ok);
        for (name, path) in [("model-a", &hdr_a), ("model-b", &hdr_b)] {
            let Command::Load(mut load) = sample_load_command(path) else { unreachable!() };
            load.construction = name.into();
            assert!(session.handle_command(Command::Load(load)).unwrap().ok);
        }
        let (sha_a, sha_b) = (
            session.constructions["model-a"].primary_checkpoint.id().sha256.clone(),
            session.constructions["model-b"].primary_checkpoint.id().sha256.clone(),
        );
        assert_ne!(sha_a, sha_b);
        session.constructions["model-a"].warm_runner.insert(
            WarmRunnerKey::new("minimax-h3", 0, "sha-a", "", strassen::adapter::QuantPolicy::auto()),
            (),
        );
        session.constructions["model-b"].warm_runner.insert(
            WarmRunnerKey::new("flux2", 0, "sha-b", "", strassen::adapter::QuantPolicy::auto()),
            (),
        );

        let slab_bytes = 8 * MIB;
        let host_budget = strassen::internal::weights::GlobalPinnedHostBudget::with_limit(slab_bytes * 3);
        let reg_slab = |sha: &str| {
            let s = Arc::new(strassen::internal::weights::EvictablePinnedSlot::new(
                strassen::internal::weights::direct_pinned_owner_tag(sha, "transformer", "denoise"),
                slab_bytes,
            ));
            strassen::internal::weights::global_pinned_slab_registry().register(
                Arc::downgrade(&s) as std::sync::Weak<dyn strassen::internal::weights::EvictablePinnedEntry>,
            );
            s.set(Arc::new(host_budget.try_reserve(slab_bytes).expect("fill host budget")));
            s
        };
        let slot_a = reg_slab(&sha_a);
        let slot_b = reg_slab(&sha_b);
        let slot_orphan = reg_slab("orphaned-unmatched-sha");
        assert_eq!(host_budget.used_bytes(), slab_bytes * 3);

        // Demote model-b to `WarmResidency::HostRam` to prove HostRam siblings are spared while
        // `Cold` siblings do not block full sweep.
        assert!(session.constructions["model-b"].warm_runner.demote_to_ram().is_some());
        assert_eq!(session.constructions["model-b"].warm_runner.residency(), Some(WarmResidency::HostRam));

        // 1. Partial `Command::Release(["model-a"])` evicts model-a's pinned host slabs while
        //    sparing the occupied `HostRam` sibling model-b (and untouched orphan until full sweep).
        let _ = session.handle_command(Command::Release(executor_api::Release {
            constructions: vec!["model-a".into()],
        }));
        assert!(!slot_a.is_present(), "Command::Release must evict released construction's pinned host slabs");
        assert!(slot_b.is_present(), "Command::Release must spare remaining HostRam sibling's pinned host slabs");
        assert!(slot_orphan.is_present());
        assert_eq!(host_budget.used_bytes(), slab_bytes * 2);

        // 2. Load a Cold (unoccupied) sibling model-c, then release model-b: Cold sibling must NOT
        //    block the full sweep, so both model-b AND the orphaned slab are reclaimed to 0.
        let Command::Load(mut load_c) = sample_load_command(&hdr_a) else { unreachable!() };
        load_c.construction = "model-c".into();
        assert!(session.handle_command(Command::Load(load_c)).unwrap().ok);
        assert!(session.constructions["model-c"].warm_runner.residency().is_none());

        let _ = session.handle_command(Command::Release(executor_api::Release {
            constructions: vec!["model-b".into()],
        }));
        assert!(!slot_b.is_present(), "releasing last occupied construction must evict its pinned host slabs");
        assert!(!slot_orphan.is_present(), "Cold sibling must not block full sweep of orphaned pinned host slabs");
        assert_eq!(host_budget.used_bytes(), 0, "host budget must drop to 0 once zero occupied constructions remain");
    }

    #[test]
    fn reclaim_pinned_host_slabs_for_release_skips_when_poisoned() {
        const MIB: usize = 1024 * 1024;
        let _budget_guard = crate::worker_state::lock_global_pinned_host_budget_for_test();
        let host_budget = strassen::internal::weights::GlobalPinnedHostBudget::with_limit(4 * MIB);
        let slot = Arc::new(strassen::internal::weights::EvictablePinnedSlot::new(
            strassen::internal::weights::direct_pinned_owner_tag("poison-sha", "transformer", "denoise"),
            4 * MIB,
        ));
        strassen::internal::weights::global_pinned_slab_registry().register(
            Arc::downgrade(&slot) as std::sync::Weak<dyn strassen::internal::weights::EvictablePinnedEntry>,
        );
        slot.set(Arc::new(host_budget.try_reserve(4 * MIB).unwrap()));
        assert_eq!(
            reclaim_pinned_host_slabs_for_release(&["poison-sha".into()], &[], true),
            0,
            "poisoned worker must skip pinned host slab free"
        );
        assert!(slot.is_present() && host_budget.used_bytes() == 4 * MIB);
        // Non-poisoned release frees the slot cleanly (and cleans up the global registry).
        assert_eq!(
            reclaim_pinned_host_slabs_for_release(&["poison-sha".into()], &[], false),
            4 * MIB
        );
        assert!(!slot.is_present() && host_budget.used_bytes() == 0);
    }
}
