//! Drop-in `executor-api` IPC server speaking TensorD's exact 4-byte big-endian length-prefixed
//! JSON wire protocol (`executor_api::{read_frame, write_frame, Frame, Hello, Outcome, ...}`) over
//! cross-platform `platform::ipc` transport (Unix domain sockets on Linux/macOS, overlapped Windows
//! Named Pipes on Windows).
//!
//! Handles every `executor_api::Command` (`Hello`, `Start`, `Load`, `PrepareRequest`, `Cancel`,
//! `Invoke`, `Map`, `Release`, `Preview`, `Fork`) with zero Python or PyTorch runtime overhead,
//! executing real `flux-2` and `sdxl` inference pipelines with live progress frames, PNG spool
//! artifacts, and canonical `result.canonical` + SHA-256 `ResultRef` output.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

pub use executor_api::{
    CUDA_CONTEXT_POISONED_CODE, MAX_FRAME, frame_cuda_poisoned_reason, is_sticky_cuda_fault,
    read_frame, write_frame,
};
use executor_api::{
    Answer, CheckpointItem, Command, Event, Frame, Hello, Kind, Level, LoadFacts,
    Metrics, Outcome, Output, PausedCheckpoint, RESULT_DOCUMENT, Residency, ResidencyTier,
    ResidentModel, ResultRef, StagePhase, SubstepProgress, SEALED_ENV_NAMES,
};
use platform::ipc::{LocalListener, LocalStream};
use platform::process::{Birth, Exact};
use platform::shm::{SharedSlab, SharedSlabRo};
use serde::Serialize;
use serde_json::{Value, json};
use tensorfs::sha256::hex_digest;
use tensorfs::store::{Checkpoint, ObjectFetcher, ReadOnlyStore};

use cozy_plugin_spec::{
    AcceleratorBackend, ConcurrencyMode, EntrypointCapabilities, ImageFormat, LlmUnavailable,
    ModelSpec, RuntimeKind,
};
use crate::host_binding::{
    AppBinding, AppOutputs, BoundSlot, LoadCtx, PrepareMeta, ResolvePreparedError, RunCtx,
    RunPolicies, SlotRole, checkpoint_has_any_vae_component, checkpoint_has_bundled_vae,
    is_explicit_vae_slot_name,
};
use crate::plugin_host::{
    NativeTeEligibility, NativeTeUnavailableReason, PluginRegistry, ResolvedCheckpoint, TeBinding,
    evaluate_te_binding_load, resolve_checkpoint_for_binding,
};
#[cfg(test)]
use crate::plugin_host::resolve_checkpoint;
use crate::model_need::{
    AnswerDemux, DeliveredAnswer, FrameSink, FrameSinkWriter, IpcObjectFetcher, SendSlab, SharedWriter,
    SwappableObjectFetcher,
};
use crate::worker_state::WorkerState;
use crate::quantize::{self, QuantizeRequest};
use crate::gpu_residency::{
    GpuDeviceResidency, LiveAdmissionRefusal, LiveAdmissionSpec, ModelResidencyTier,
    NodeGpuResidency as GpuMemoryAuthority,
    AttentionCopies, RegimeWeightProfile, estimate_invoke_activation_working_set, query_physical_gpu_uuid,
};
use crate::warm_cache::{
    ConstructionWarmCache, WarmDemoteOutcome, WarmResidency, component_weights_fingerprint,
};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::warm_cache::WarmRunner;
use cozy_wasm_host::{
    ArtifactDescriptor, CallOutput, CallSpec, CancelSignal, CompiledPackage, EventSink,
    GrantedBytes, GrantedInput, HostError, MAX_RESULT_JSON_BYTES, PackageHostBackend,
    PackageInvokeContext, WIT_PACKAGE_CONTRACT_VERSION, WasmError, WasmHostEvent,
    WasmSandboxConfig, validate_mime, validate_output_name,
};
use strassen::internal::kernels::{KernelRegistry, QuantLane, SmArch};
use strassen::DenoiseGeometry;
use strassen::internal::tokenizer::Tokenizer;
use strassen::internal::weights::ResolvedModelWeights;
use strassen::{Error, Memory, OutOfMemory, Result, ShortAt, Shortage};
use strassen_model::LazyResource;
use tensorfs_tools::format::layout::GROUP_STAGE_LM_HEAD;

/// Default consumer-GPU VRAM budget (6 GiB) when TensorD does not supply a cap.
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// Optional in-process hook handling `cozy:package/host@0.3.0.call` when running outside
/// Engine's `ChildCall` broker (for example in standalone socket mode or contract tests).
pub type BuiltinHandler =
    Arc<dyn Fn(&str, &str) -> std::result::Result<String, String> + Send + Sync>;

/// Configuration for the `gpu-worker` executor server process.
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
    /// Optional TensorFS store directory (`--tensorfs-store`), matching Engine's checkpoint store.
    pub tensorfs_store: Option<PathBuf>,
    pub kernel_cache: Option<PathBuf>,
    pub sidecar_path: Option<PathBuf>,
    /// Optional explicit host-RAM cap (bytes) for retaining demoted `Map(Level::Ram)` warm
    /// runners in host memory for fast PCIe/unified-memory reload. When `None`, workers derive a
    /// safe budget dynamically from `varena::ledger::host::budget()` across CUDA, Metal, and CPU
    /// builds (evicting LRU host-RAM runners whenever room is tight, or returning `0` if host
    /// memory telemetry is unreadable).
    pub host_ram_budget_bytes: Option<u64>,
    /// Optional CLI-configured `.wasm` plugin path (used if `Start.wasm_module` is omitted).
    pub wasm_module: Option<PathBuf>,
    /// Optional expected SHA-256 for `wasm_module`.
    pub wasm_sha256: Option<String>,
    /// Sandbox resource limits (memory ceiling, fuel budget, epoch cancellation interval) for
    /// `.wasm` plugin invocations.
    pub wasm_sandbox: WasmSandboxConfig,
    /// Optional host callback for `cozy:package/host@0.3.0.call` (overrides Engine `ChildCall`).
    pub builtin_handler: Option<BuiltinHandler>,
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
            .field("tensorfs_store", &self.tensorfs_store)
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
            tensorfs_store: None,
            kernel_cache: None,
            sidecar_path: None,
            host_ram_budget_bytes: None,
            wasm_module: None,
            wasm_sha256: None,
            wasm_sandbox: WasmSandboxConfig::default(),
            builtin_handler: None,
            isolated_custom_gpu_kernel_worker: false,
        }
    }
}

impl ServerConfig {
    /// Configured TensorFS store root (`--tensorfs-store`), falling back to `--root` when set.
    pub fn store_root(&self) -> Option<&Path> {
        self.tensorfs_store.as_deref().or(self.root.as_deref())
    }
}

/// Resolve `(source_store, output_store)` for `quantize::execute`.
///
/// Engine passes `--tensorfs-store` at worker launch (e.g. `/var/lib/tensorfs`) and may also
/// specify a per-invoke `Invoke.store`. Falling back to `None` writes quantized blobs to
/// `$HOME/.cache/tensorfs`, where Engine's `checkpoint_item` publish cannot find them.
fn quantize_store_paths<'a>(
    config: &'a ServerConfig,
    invoke_store: Option<&'a Path>,
) -> (Option<&'a Path>, Option<&'a Path>) {
    let source_store = config
        .tensorfs_store
        .as_deref()
        .or(invoke_store)
        .or(config.root.as_deref());
    let output_store = invoke_store
        .or(config.tensorfs_store.as_deref())
        .or(config.root.as_deref());
    (source_store, output_store)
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
    #[serde(skip_serializing_if = "Option::is_none")]
    wasm_cache_hit: Option<bool>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    evicted_wasm_constructions: Vec<String>,
}

const MAX_CACHED_WASM_MODULES: usize = 64;
const MAX_CACHED_WASM_CONSTRUCTIONS: usize = 64;

#[derive(Clone)]
struct CachedWasmPackage {
    package: Arc<CompiledPackage>,
    described_interface: Option<Value>,
    described_uses_custom_gpu_kernels: bool,
    last_used_seq: u64,
}

#[derive(Serialize)]
struct LoadFields {
    variant: String,
    family: &'static str,
    lane: QuantLane,
    regime: &'static str,
    slots: usize,
    has_vae: bool,
    has_text_encoder: bool,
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
    checkpoint: Arc<Checkpoint>,
    role: SlotRole,
    component: Option<String>,
    #[allow(dead_code)]
    snapshot_path: Option<PathBuf>,
    store_path: Option<PathBuf>,
    tokenizers: BTreeMap<String, Arc<LazyResource<Tokenizer>>>,
}

/// Owned snapshot of a [`LoadedSlot`] passed into [`run_prepared_plugin_invoke`] (for both
/// synchronous `Exclusive` and spawned `Multiplexed` invokes).
struct OwnedBoundSlot {
    name: String,
    checkpoint: Arc<Checkpoint>,
    role: SlotRole,
    component: Option<String>,
    store_path: Option<PathBuf>,
    tokenizers: BTreeMap<String, Arc<LazyResource<Tokenizer>>>,
}

impl OwnedBoundSlot {
    fn as_bound(&self) -> BoundSlot<'_> {
        BoundSlot {
            name: self.name.as_str(),
            checkpoint: Arc::clone(&self.checkpoint),
            role: self.role,
            component: self.component.as_deref(),
            store_path: self.store_path.as_deref(),
            tokenizers: (!self.tokenizers.is_empty()).then_some(&self.tokenizers),
        }
    }
}

/// Compute exact `(total_stored_bytes, pinned_bytes, block_bytes)` directly from a `cozytensors/2`
/// header's pack-time [`tensorfs::format::GroupMeta`] table (`tfs-324` Phase 3).
///
/// Subtracts CPU-resident tensors (e.g., Qwen4 PLE embedding tables) from `PinnedShared` so GPU
/// VRAM admission never over-counts host-only tables.
fn extract_v2_header_group_layout(
    header: &tensorfs::format::Header,
    component: &str,
) -> Option<(u64, u64, Vec<u64>)> {
    let groups = header.component_groups(component)?;
    if groups.is_empty() {
        return None;
    }
    let (cpu_pinned_bytes, cpu_total_bytes): (u64, u64) = header
        .component(component)
        .map(|comp| {
            let mut cpu_pinned = 0u64;
            let mut cpu_total = 0u64;
            for t in &comp.tensors {
                if !tensorfs::precision::is_cpu_resident_tensor(&t.key) {
                    continue;
                }
                let loc_bytes: u64 = t.locations().into_iter().map(|(_, at)| at.length).sum();
                let bytes = match &t.body {
                    tensorfs::format::Body::Data(_) => {
                        loc_bytes.max(t.dtype.byte_len(&t.shape).unwrap_or(0))
                    }
                    tensorfs::format::Body::Encoded { .. } => loc_bytes,
                };
                cpu_total = cpu_total.saturating_add(bytes);
                let in_pinned = header
                    .tensor_group_id(component, &t.key)
                    .and_then(|gid| groups.get(&gid))
                    .is_some_and(|meta| meta.kind == tensorfs::format::GroupKind::PinnedShared);
                if in_pinned {
                    cpu_pinned = cpu_pinned.saturating_add(bytes);
                }
            }
            (cpu_pinned, cpu_total)
        })
        .unwrap_or((0, 0));
    let mut pinned: u64 = 0;
    let mut total: u64 = 0;
    let mut by_block: BTreeMap<u32, u64> = BTreeMap::new();
    for (&group_id, meta) in groups {
        total = total.saturating_add(meta.aligned_bytes);
        match meta.kind {
            tensorfs::format::GroupKind::PinnedShared => {
                pinned = pinned.saturating_add(meta.aligned_bytes);
            }
            tensorfs::format::GroupKind::StreamedBlock { index } => {
                let entry = by_block.entry(index).or_insert(0);
                *entry = entry.saturating_add(meta.aligned_bytes);
            }
            // Read in the same pass as the blocks, so a plan holds it beside them.
            tensorfs::format::GroupKind::StageOnly if group_id == GROUP_STAGE_LM_HEAD => {
                pinned = pinned.saturating_add(meta.aligned_bytes);
            }
            // A vision tower, a draft head, H3's refiner: read in passes of their own. AdaLN: tables read on the host, or
            // a projection of some 30 MiB.
            tensorfs::format::GroupKind::StageOnly => {}
        }
    }
    if cpu_pinned_bytes > 0 {
        pinned = pinned.saturating_sub(cpu_pinned_bytes.min(pinned));
    }
    if cpu_total_bytes > 0 {
        total = total.saturating_sub(cpu_total_bytes.min(total));
    }
    let blocks: Vec<u64> = by_block.into_values().collect();
    if blocks.is_empty() {
        Some((total, total, Vec::new()))
    } else {
        Some((total, pinned, blocks))
    }
}

/// A construction's LLM text encoder, and why no native encoder can serve it on this build, when none can.
#[derive(Clone, Debug)]
struct LlmTe {
    binding: TeBinding,
    #[cfg_attr(
        not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))),
        allow(dead_code)
    )]
    unservable: Option<String>,
}

struct LoadedConstruction {
    /// Package application name bound to this construction (`Binding::application`), allowing one
    /// unified `gpu-worker` process per GPU lane to serve multiple distinct apps concurrently.
    application: String,
    /// Parsed `cozy.package/1` document for this construction's package (if supplied on `Load` or
    /// matched via `describe::interface_for_application`).
    package_interface: Option<Value>,
    /// Resolved static catalog [`ModelSpec`] for declarative [`EntrypointCapabilities`] lookup.
    spec: Option<&'static ModelSpec>,
    /// Package-level [`EntrypointCapabilities`] baseline (derived from `spec` / manifest).
    capabilities: EntrypointCapabilities,
    model: ResolvedCheckpoint,
    /// Execution regime selected directly from a `cozytensors/2` header's pack-time
    /// `component_groups` (`tfs-324` Phase 3).
    execution_regime: Option<varena::ExecutionRegime>,
    /// Physical per-group weight layout `(total_stored_bytes, pinned_bytes, block_bytes)` parsed
    /// directly from `cozytensors/2` `component_groups` (`extract_v2_header_group_layout`),
    /// guaranteeing 100% total weight coverage for VRAM regime selection and live admission.
    weight_layout: Option<(u64, u64, Vec<u64>)>,
    primary_checkpoint: Arc<Checkpoint>,
    /// The LLM text encoder this model's prompts need (`None` when the model does not use an LLM TE).
    llm_te: Option<LlmTe>,
    /// All bound checkpoint slots tagged with [`SlotRole`], explicit component, store path, and
    /// discovered tokenizers (`cl-1499`).
    slots: BTreeMap<String, LoadedSlot>,
    /// Fallback TensorFS store root (`ServerConfig.root`) used when opening per-invoke
    /// `weights: true` checkpoints delivered in `Invoke.sources` (such as `moss-image`'s
    /// `edit_lora` slot).
    store_root: Option<PathBuf>,
    warm_runner: Arc<ConstructionWarmCache>,
}

impl LoadedConstruction {
    /// Resolve declarative [`EntrypointCapabilities`] for `entrypoint` (consulting manifest
    /// function `"capabilities"` first, then static [`ModelSpec`], then package baseline).
    fn capabilities_for(&self, entrypoint: &str) -> EntrypointCapabilities {
        if let Some(ref doc) = self.package_interface
            && let Some(entry) = api::interface::entrypoint(doc, entrypoint)
            && let Some(caps) = api::interface::function_capabilities(entry)
        {
            return caps;
        }
        if let Some(spec) = self.spec {
            return spec.entrypoint_capabilities(entrypoint);
        }
        self.capabilities
    }

    /// Resolve the active VAE checkpoint from bound `slots` (explicit VAE slot -> bundled VAE on
    /// primary -> any slot carrying a VAE component).
    fn resolved_vae_checkpoint(&self) -> Option<Arc<Checkpoint>> {
        let explicit = self
            .slots
            .iter()
            .find(|(k, _)| is_explicit_vae_slot_name(k))
            .map(|(_, s)| Arc::clone(&s.checkpoint));
        let bundled = checkpoint_has_bundled_vae(&self.primary_checkpoint)
            .then(|| Arc::clone(&self.primary_checkpoint));
        let fallback = self
            .slots
            .values()
            .find(|s| checkpoint_has_any_vae_component(&s.checkpoint))
            .map(|s| Arc::clone(&s.checkpoint));
        explicit.or(bundled).or(fallback)
    }

    /// Return the primary `"tokenizer"` discovered across bound slots in deterministic role
    /// priority order (`SlotRole::Primary` -> `SlotRole::TextEncoder` -> others), if any.
    #[cfg(test)]
    fn primary_tokenizer(&self) -> Option<Arc<Tokenizer>> {
        self.slots
            .values()
            .filter_map(|s| {
                let tok = s.tokenizers.get("tokenizer")?.get()?;
                Some((s.role.tokenizer_priority(), s.slot_name.as_str(), tok))
            })
            .min_by_key(|(prio, name, _)| (*prio, *name))
            .map(|(_, _, tok)| tok)
    }

    fn snapshot_bound_slots(&self) -> Vec<OwnedBoundSlot> {
        self.slots
            .iter()
            .map(|(k, s)| OwnedBoundSlot {
                name: k.clone(),
                checkpoint: Arc::clone(&s.checkpoint),
                role: s.role,
                component: s.component.clone(),
                store_path: s.store_path.clone(),
                tokenizers: s.tokenizers.clone(),
            })
            .collect()
    }

    fn clear_warm_runner(&self, reclaim_device_idle: bool) {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        if let Some(device) = self.warm_runner.clear() {
            if reclaim_device_idle {
                reclaim_gpu_idle(device);
            } else {
                let _ = crate::gpu_residency::reclaim_after_eviction(device);
            }
        }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            let _ = (self.warm_runner.clear(), reclaim_device_idle);
        }
    }

    /// Demote the warm GPU runner to host RAM (`Map(Level::Ram)`): for CUDA runners, releases its
    /// weights, ephemeral GPU buffers, captured CUDA graph `DeviceBuf`s and shared VAE strong refs
    /// while keeping sibling `Level::Gpu` models' resident VRAM pages untouched. For non-VMM runners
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
            let can_demote = self.capabilities.supports_host_ram_demotion;
            self.warm_runner
                .demote_to_ram_or_evict(|_| can_demote, |_| {})
        }
    }

    /// Estimated host-RAM footprint (bytes) of this construction's packed weights when retained in
    /// `WarmResidency::HostRam`.
    fn estimated_host_ram_bytes(&self) -> u64 {
        let mut total = 0u64;
        if let Some((layout_total, _, _)) = &self.weight_layout {
            total = total.saturating_add(*layout_total);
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
        is_weights_only_slot_in_interface(self.package_interface.as_ref(), slot_name)
    }

    /// Whether a bound slot is base-resident (`slot.role.is_base_resident()` AND not declared
    /// `weights: true` in `self.package_interface`).
    #[inline]
    fn slot_is_base_resident(&self, slot_name: &str, slot: &LoadedSlot) -> bool {
        slot.role.is_base_resident() && !self.is_weights_only_slot(slot_name)
    }

    /// Estimated deduplicated GPU weight footprint (bytes) of this construction across its base
    /// resident GPU checkpoints (`SlotRole::is_base_resident()`, excluding `TextEncoder`,
    /// hot-swap `Adapter`, and `OnDemand` slots).
    #[cfg_attr(
        not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
        allow(dead_code)
    )]
    fn estimated_gpu_weight_bytes(&self) -> u64 {
        let mut seen = BTreeSet::new();
        let mut total = 0u64;
        for (slot_name, slot) in &self.slots {
            if !self.slot_is_base_resident(slot_name, slot) {
                continue;
            }
            if seen.insert(slot.checkpoint.id().sha256.as_str()) {
                for obj in slot.checkpoint.header().objects() {
                    total = total.saturating_add(obj.length);
                }
            }
        }
        if total == 0
            && let Some((layout_total, _, _)) = &self.weight_layout
        {
            total = *layout_total;
        }
        if total == 0 {
            for obj in self.primary_checkpoint.header().objects() {
                total = total.saturating_add(obj.length);
            }
        }
        total
    }

    /// Bundled `"vae"` component weight bytes when the resolved VAE lives inside the same
    /// checkpoint manifest as `primary_checkpoint` (so `seen.insert(primary_sha)` would otherwise
    /// skip it even though `weight_layout` only accounts for `model.component_name()`).
    fn bundled_vae_weight_bytes(&self) -> u64 {
        let Some(vae_ck) = self.resolved_vae_checkpoint() else {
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

    /// Separate base companion GPU checkpoints (`SlotRole::is_base_resident()`, excluding primary),
    /// plus any bundled `"vae"` component living inside the primary checkpoint manifest.
    fn base_companion_gpu_weight_bytes(&self) -> u64 {
        let primary_sha = self.primary_checkpoint.id().sha256.as_str();
        let mut seen = BTreeSet::new();
        seen.insert(primary_sha);
        let mut companion_bytes = self.bundled_vae_weight_bytes();
        for (slot_name, slot) in &self.slots {
            if !self.slot_is_base_resident(slot_name, slot) {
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

    /// Estimated load-time peak VRAM demand for idle residency reporting (primary stored weights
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
        self.weight_layout
            .as_ref()
            .map(|(_, _, b)| b.len())
            .unwrap_or(0)
    }

    fn verified_peak_vram(&self) -> u64 {
        self.weight_layout
            .as_ref()
            .map(|(total, _, _)| *total)
            .unwrap_or(0)
    }

    fn residency_mode_value(&self) -> Option<Value> {
        self.execution_regime
            .map(|regime| Value::String(execution_regime_name(regime).to_owned()))
    }

    /// Explicit [`RegimeWeightProfile`] for `varena::select_regime` (zero subtraction).
    fn regime_weight_profile(&self) -> RegimeWeightProfile {
        let weight_bytes = self.estimated_gpu_weight_bytes();
        if let Some((total, pinned, blocks)) = self.weight_layout.as_ref() {
            let max_block = blocks.iter().copied().max().unwrap_or(0);
            return RegimeWeightProfile {
                total_weight_bytes: (*total).max(weight_bytes),
                pinned_weight_bytes: *pinned,
                max_block_bytes: max_block,
                tiled_activation_bytes: 0,
            };
        }
        RegimeWeightProfile {
            total_weight_bytes: weight_bytes,
            pinned_weight_bytes: weight_bytes,
            max_block_bytes: 0,
            tiled_activation_bytes: 0,
        }
    }

    /// Infer the model's hidden dimension directly from its `cozytensors/2` block 0 tensor shapes
    /// (zero hardcoded model names; defaults to `3072` when no 2D block weights exist).
    fn inferred_hidden_dim(&self) -> usize {
        let mut dims: Vec<usize> = Vec::new();
        let hdr = self.primary_checkpoint.header();
        if hdr.is_v2() {
            for t in hdr.group_tensors(self.model.component_name(), 1) {
                if t.shape.len() == 2 {
                    let d0 = usize::try_from(t.shape[0]).unwrap_or(0);
                    let d1 = usize::try_from(t.shape[1]).unwrap_or(0);
                    let smaller = d0.min(d1);
                    if smaller >= 512 && smaller <= 16384 {
                        dims.push(smaller);
                    }
                }
            }
        }
        if dims.is_empty() {
            return 3072;
        }
        dims.sort_unstable();
        dims[dims.len() / 2].clamp(256, 8192)
    }

    /// Build a non-zero [`LiveAdmissionSpec`] for `strassen::exec` lookahead admission using this
    /// construction's resolved block/pinned weights and concrete request geometry (`Zero DryRun`).
    fn live_admission_spec(
        &self,
        geometry: Option<DenoiseGeometry>,
        steps: usize,
        ranks: usize,
        copies: AttentionCopies,
    ) -> LiveAdmissionSpec {
        let weight_bytes = self.estimated_gpu_weight_bytes();
        let (total_weight_bytes, pinned_weight_bytes, block_vmm_bytes) =
            if let Some((total, pinned, blocks)) = self.weight_layout.as_ref() {
                let block_vmm: Vec<u64> = blocks
                    .iter()
                    .map(|&b| crate::gpu_residency::vmm_align_saturating(b))
                    .collect();
                (*total, *pinned, block_vmm)
            } else {
                (weight_bytes, weight_bytes, Vec::new())
            };
        let hidden_dim = self.inferred_hidden_dim();
        let lane = self.primary_checkpoint.header().component(self.model.component_name()).map_or(QuantLane::Bf16, strassen_model::detect_component_quant_lane);
        let (peak_activation_bytes, min_activation_bytes) = estimate_invoke_activation_working_set(
            geometry,
            hidden_dim,
            total_weight_bytes.max(weight_bytes),
            ranks,
            copies,
            lane,
        );
        LiveAdmissionSpec {
            total_weight_bytes,
            pinned_weight_bytes,
            block_vmm_bytes,
            peak_activation_bytes,
            min_activation_bytes,
            steps: steps.max(1),
        }
    }

    /// Generic base-checkpoint identity over `SlotRole::is_base_resident()` slots
    /// (`(family, variant, BTreeSet<(canonical_slot_key, sha256)>)`), allowing constructions
    /// differing ONLY in hot-swap adapter/LoRA or on-demand slots (e.g.
    /// `qwen-image-2/generate` vs `qwen-image-2/generate_turbo`), primary slot leaf names
    /// (e.g. `flux.3-klein/generate` `model` vs `flux.3-klein/image (turbo: false)` `full`), or
    /// bundled-vs-explicit VAE slots backed by the primary checkpoint to share one resident
    /// `Arc<ConstructionWarmCache>` without evicting and reloading the base DiT + VAE (`cl-1499`).
    /// A `--lora` is a view over the model's checkpoint, in the model's slot: it counts as its base (cr-759).
    fn base_warm_cache_key(&self) -> BaseWarmCacheKey {
        let primary_sha = self.primary_checkpoint.base_sha256().to_owned();
        let mut base_slots = BTreeSet::new();
        base_slots.insert(("primary".to_owned(), primary_sha.clone()));
        for (slot_name, slot) in &self.slots {
            if !self.slot_is_base_resident(slot_name, slot) || slot.role == SlotRole::Primary {
                continue;
            }
            let sha = slot.checkpoint.base_sha256();
            // Companion slots pointing to the exact same checkpoint manifest as primary
            // (e.g. explicit `vae` matching a bundled VAE in primary) share identical base
            // weights and must produce the same warm-cache key.
            if sha == primary_sha {
                continue;
            }
            let canonical_key = if is_explicit_vae_slot_name(slot_name) {
                "vae".to_owned()
            } else {
                slot_leaf_name(slot_name).trim().to_ascii_lowercase()
            };
            base_slots.insert((canonical_key, sha.to_owned()));
        }
        BaseWarmCacheKey {
            family: self.family(),
            variant: self.variant_name(),
            base_slots,
        }
    }

    /// Exact slot-name -> checkpoint-SHA signature across all bound slots (including adapter/LoRA
    /// slots and qualified entrypoint paths) to distinguish base vs adapter-overlay constructions.
    fn full_slot_signature(&self) -> BTreeMap<String, String> {
        self.slots
            .iter()
            .map(|(k, s)| (k.clone(), s.checkpoint.id().sha256.clone()))
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BaseWarmCacheKey {
    family: &'static str,
    variant: String,
    base_slots: BTreeSet<(String, String)>,
}

impl Drop for LoadedConstruction {
    fn drop(&mut self) {
        // Only clear the warm runner when this is the last LoadedConstruction sharing it
        // (preserving warm base-checkpoint caches shared across adapter/LoRA constructions,
        // Owner decision 2026-12-21 / `2eb14e403`).
        if Arc::strong_count(&self.warm_runner) == 1 {
            self.clear_warm_runner(false);
        }
    }
}

struct PreparedPluginEntry {
    construction: String,
    call: crate::plugin_host::PreparedPluginCall,
    #[allow(dead_code)]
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

/// Metadata for a loaded weightless construction (e.g. `cozy model quantize` recipes or CPU-only
/// `#[entrypoint]` workflow packages) inside a unified multi-package `gpu-worker` process.
struct WeightlessConstruction {
    application: String,
    package_interface: Option<Value>,
    entrypoint_package: Option<String>,
}

/// Resolve the per-construction `(application, package_interface)` from `Load.models` bindings
/// (falling back to runtime-described built-in package interfaces or session defaults when
/// bindings omit them).
fn resolve_binding_app_and_interface(
    registry: &crate::plugin_host::PluginRegistry,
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
                .then(|| crate::describe::interface_for_application(registry, &application))
                .flatten()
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
    let plugin = registry.resolve(declared)?.spec().id;
    if registry
        .resolve(weights.family())
        .is_some_and(|p| p.spec().id == plugin)
    {
        return None;
    }
    Some(format!(
        "This package runs `{declared}` models, but its checkpoint is a `{}` model ({}). Choose a `{declared}` checkpoint.",
        weights.family(),
        weights.variant_name()
    ))
}

/// Stateful `executor-api` session hosted by `gpu-worker`.
pub struct ExecutorSession {
    config: ServerConfig,
    started: bool,
    devices: String,
    application: String,
    package_interface: Option<Value>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    /// Non-lease machine VRAM ceiling (`machine.gpu_memory_limit`) preserved across dynamic
    /// `Command::SetVramCap` updates so arbiter `ShrinkVram`/`ExpandVram` can never widen past a
    /// tighter machine-configured limit.
    machine_gpu_memory_limit: Option<u64>,
    /// External GPU arbiter lease cap currently active on this session (`None` when running
    /// without an external arbiter lease). Tracked separately from `start_display_limit` so
    /// fluctuating desktop display limits never trigger idle reclaim or CUDA graph invalidation.
    external_vram_cap_bytes: Option<u64>,
    start_display_limit: Vec<u64>,
    shared_gpu: bool,
    constructions: BTreeMap<String, LoadedConstruction>,
    places: Places,
    weightless_constructions: BTreeMap<String, WeightlessConstruction>,
    prepared: Arc<Mutex<PreparedState>>,
    requested_attention_pins: BTreeMap<String, String>,
    plugin_host: Arc<crate::plugin_host::PluginHost>,
    active_llm_tasks: Arc<(Mutex<usize>, Condvar)>,
    wasm_modules: HashMap<String, CachedWasmPackage>,
    wasm_module_use_seq: u64,
    active_wasm_sha256: Option<String>,
    wasm_constructions: HashMap<String, String>,
    wasm_construction_use_seq: HashMap<String, u64>,
    call_interfaces: Vec<executor_api::CallInterface>,
    request_seq: Arc<AtomicU64>,
    /// The state that came with an `Invoke` that goes on with a paused call.
    resume_state: Option<SharedSlabRo>,
    /// The state of the call that just paused, for its reply to take along.
    paused_state: Option<SharedSlabRo>,
    preview_deadlines: BTreeMap<String, Instant>,
    cancelled_ids: Arc<Mutex<BTreeMap<String, Arc<AtomicBool>>>>,
    yield_registry: Arc<ActiveYieldRegistry>,
    /// Shared live VRAM cap controller (`Command::SetVramCap` -> step-boundary shrink/expand).
    vram_cap_controller: Arc<strassen::LiveVramCapController>,
    /// Single authoritative per-GPU memory coordinator tracking model weight pools and
    /// registered ephemeral/cache pools (`VmmScratchPool`, cuDNN/graph mempools).
    vram_authority: Arc<GpuMemoryAuthority>,
    /// Option B per-GPU pure-executor worker state (`cl-1443`, `cl-1444`, `cl-1445`).
    worker_state: Arc<WorkerState>,
    /// Process-resident CUDA sidecar handle loaded for this session (`#5031`, `cl-1446`),
    /// pinning the verified DSO in-process so `Hello` reports the exact loaded SHA-256 and
    /// schema hash rather than re-hashing an on-disk file that may be replaced after `dlopen`.
    #[cfg(feature = "cuda")]
    loaded_sidecar: Mutex<Option<Arc<strassen::internal::kernels::abi::KernelSidecarBundle>>>,
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    reclaim_hooks: BTreeSet<i32>,
    answer_rx: Option<mpsc::Receiver<DeliveredAnswer>>,
    active_fetcher: Arc<SwappableObjectFetcher>,
    stage_memo_settings: Option<executor_api::MemoSettings>,
    stage_memo_ipc: Option<crate::stage_memo::StageMemoIpcTransport>,
    child_dispatcher: Option<crate::child_dispatch::IpcChildDispatcher>,
    /// Test-only hooks (simulated VRAM, workspace resolver, parallel caps, admission snapshot).
    #[cfg(test)]
    test_hooks: tests::ExecutorTestHooks,
}

impl Drop for ExecutorSession {
    fn drop(&mut self) {
        self.wait_for_active_concurrent_llm();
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
        if !any_poisoned {
            let _ = self.worker_state.abort_all_nccl_comms("session_shutdown");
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
        config: ServerConfig,
        worker_state: Arc<WorkerState>,
        initial_devices: Option<String>,
    ) -> Self {
        if let Some(ref cache_root) = config.kernel_cache {
            strassen::engine::set_default_cudnn_cache_dir(Some(cache_root.join("cudnn_plans")));
        }
        let devices = initial_devices.unwrap_or_default();
        let (vram_cap_bytes, vram_budget_bytes) = resolve_vram_policy(
            config.explicit_vram_cap_bytes,
            None,
            &[],
            None,
            config.default_vram_bytes,
        );
        let active_fetcher = Arc::new(SwappableObjectFetcher::new());
        let vram_authority = worker_state.vram_authority();
        let prepared = Arc::new(Mutex::new(PreparedState::default()));
        let prepared_for_forget = Arc::clone(&prepared);
        worker_state.register_forget_hook(Arc::new(move |project: &str| {
            prepared_for_forget
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .forget_project(project)
        }));
        let vram_cap_controller = strassen::LiveVramCapController::new_arc();
        vram_cap_controller.set_static_cap_ceiling(config.explicit_vram_cap_bytes);
        let yield_registry = Arc::new(ActiveYieldRegistry::with_vram_cap(Arc::clone(
            &vram_cap_controller,
        )));
        Self {
            config,
            started: false,
            devices,
            application: String::new(),
            package_interface: None,
            vram_budget_bytes,
            vram_cap_bytes,
            machine_gpu_memory_limit: None,
            external_vram_cap_bytes: None,
            start_display_limit: Vec::new(),
            shared_gpu: false,
            constructions: BTreeMap::new(),
            places: Places::default(),
            weightless_constructions: BTreeMap::new(),
            prepared,
            requested_attention_pins: BTreeMap::new(),
            plugin_host: Arc::new(crate::plugin_host::PluginHost::default_builtin()),
            active_llm_tasks: Arc::new((Mutex::new(0), Condvar::new())),
            wasm_modules: HashMap::new(),
            wasm_module_use_seq: 0,
            active_wasm_sha256: None,
            wasm_constructions: HashMap::new(),
            wasm_construction_use_seq: HashMap::new(),
            call_interfaces: Vec::new(),
            request_seq: Arc::new(AtomicU64::new(1)),
            resume_state: None,
            paused_state: None,
            preview_deadlines: BTreeMap::new(),
            cancelled_ids: Arc::new(Mutex::new(BTreeMap::new())),
            yield_registry,
            vram_cap_controller,
            vram_authority,
            worker_state,
            #[cfg(feature = "cuda")]
            loaded_sidecar: Mutex::new(None),
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            reclaim_hooks: BTreeSet::new(),
            answer_rx: None,
            active_fetcher,
            stage_memo_settings: None,
            stage_memo_ipc: None,
            child_dispatcher: None,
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
        self.wait_for_active_concurrent_llm();
        Arc::get_mut(&mut self.plugin_host)
            .expect("plugin_host_mut called while concurrent LLM invoke holds Arc")
    }

    /// True when at least one `ConcurrencyMode::Multiplexed` LLM invoke thread is active.
    fn has_active_concurrent_llm(&self) -> bool {
        *self
            .active_llm_tasks
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            > 0
    }

    /// Block until all concurrently spawned multiplexed invoke threads have finished and released
    /// their handles (used before `Release`, `Map`, exclusive `Invoke`, or session shutdown).
    pub(crate) fn wait_for_active_concurrent_llm(&self) {
        let (lock, cvar) = &*self.active_llm_tasks;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *count > 0 {
            count = cvar.wait(count).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn wasm_package_for_construction(&mut self, construction: &str) -> Option<Arc<CompiledPackage>> {
        let sha = self.wasm_constructions.get(construction)?.clone();
        let pkg = self.wasm_modules.get_mut(&sha).map(|c| {
            self.wasm_module_use_seq = self.wasm_module_use_seq.wrapping_add(1);
            c.last_used_seq = self.wasm_module_use_seq;
            Arc::clone(&c.package)
        });
        if pkg.is_some() {
            self.wasm_construction_use_seq
                .insert(construction.to_owned(), self.wasm_module_use_seq);
        }
        pkg
    }

    fn resolve_or_compile_wasm_module(
        &mut self,
        wasm_path: &Path,
        expected_sha256: Option<&str>,
    ) -> std::result::Result<(String, CachedWasmPackage, bool, Vec<String>), (String, String)> {
        let normalized_expected = match expected_sha256 {
            Some(raw) => {
                let hex = raw
                    .trim()
                    .strip_prefix("sha256:")
                    .unwrap_or(raw.trim())
                    .to_ascii_lowercase();
                if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err((
                        "wasm_invalid_module".into(),
                        format!("invalid expected SHA-256 digest: {raw:?}"),
                    ));
                }
                Some(hex)
            }
            None => None,
        };

        if let Some(ref sha) = normalized_expected
            && let Some(cached) = self.wasm_modules.get_mut(sha)
        {
            self.wasm_module_use_seq = self.wasm_module_use_seq.wrapping_add(1);
            cached.last_used_seq = self.wasm_module_use_seq;
            return Ok((sha.clone(), cached.clone(), true, Vec::new()));
        }

        let bytes = cozy_wasm_host::read_wasm_file_bounded(wasm_path)
            .map_err(|err| (err.code().to_owned(), err.to_string()))?;
        let actual_sha = hex_digest(&bytes);
        if let Some(ref expected) = normalized_expected
            && actual_sha != *expected
        {
            return Err((
                "wasm_digest_mismatch".into(),
                format!(
                    "wasm module SHA-256 mismatch: expected {expected}, got {actual_sha}"
                ),
            ));
        }
        if let Some(cached) = self.wasm_modules.get_mut(&actual_sha) {
            self.wasm_module_use_seq = self.wasm_module_use_seq.wrapping_add(1);
            cached.last_used_seq = self.wasm_module_use_seq;
            return Ok((actual_sha, cached.clone(), true, Vec::new()));
        }

        let package = CompiledPackage::from_bytes(
            &bytes,
            Some(&actual_sha),
            self.config.wasm_sandbox.clone(),
        )
        .map_err(|err| (err.code().to_owned(), err.to_string()))?;

        // Always inspect `package.describe()` even when `Start.package_interface` was already
        // provided so a stale or crafted host interface file can never hide
        // `uses_custom_gpu_kernels: true`.
        let mut described_interface = None;
        let mut described_uses_custom_gpu_kernels = false;
        match package.describe() {
            Ok(Some(described)) => match serde_json::from_str::<Value>(&described) {
                Ok(doc) => {
                    if api::interface::uses_custom_gpu_kernels(&doc) {
                        described_uses_custom_gpu_kernels = true;
                    }
                    described_interface = Some(doc);
                }
                Err(err) => {
                    return Err((
                        "wasm_describe_invalid".into(),
                        format!("package describe() returned invalid JSON: {err}"),
                    ));
                }
            },
            Ok(None) => {}
            Err(err) => {
                return Err((
                    err.code().to_owned(),
                    format!("package describe() failed: {err}"),
                ));
            }
        }

        if !self.config.isolated_custom_gpu_kernel_worker && described_uses_custom_gpu_kernels {
            return Err((
                "custom_gpu_kernel_isolation_required".into(),
                "package declares uses_custom_gpu_kernels=true and must execute inside an isolated cozy __cozy_wasm_gpu_worker child process".into(),
            ));
        }

        self.wasm_module_use_seq = self.wasm_module_use_seq.wrapping_add(1);
        let entry = CachedWasmPackage {
            package: Arc::new(package),
            described_interface,
            described_uses_custom_gpu_kernels,
            last_used_seq: self.wasm_module_use_seq,
        };
        let mut evicted_constructions = Vec::new();
        if self.wasm_modules.len() >= MAX_CACHED_WASM_MODULES {
            let referenced: BTreeSet<&str> = self
                .wasm_constructions
                .values()
                .map(String::as_str)
                .chain(self.active_wasm_sha256.as_deref())
                .collect();
            let victim = self
                .wasm_modules
                .iter()
                .filter(|(sha, _)| !referenced.contains(sha.as_str()))
                .min_by_key(|(_, cached)| cached.last_used_seq)
                .or_else(|| {
                    self.wasm_modules
                        .iter()
                        .filter(|(sha, _)| Some(sha.as_str()) != self.active_wasm_sha256.as_deref())
                        .min_by_key(|(_, cached)| cached.last_used_seq)
                })
                .or_else(|| {
                    self.wasm_modules
                        .iter()
                        .min_by_key(|(_, cached)| cached.last_used_seq)
                })
                .map(|(sha, _)| sha.clone());
            if let Some(victim) = victim {
                self.wasm_modules.remove(&victim);
                evicted_constructions = self
                    .wasm_constructions
                    .iter()
                    .filter(|(_, sha)| *sha == &victim)
                    .map(|(name, _)| name.clone())
                    .collect();
                for name in &evicted_constructions {
                    self.wasm_constructions.remove(name);
                    self.wasm_construction_use_seq.remove(name);
                    self.prepared
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .retain_excluding_construction(name);
                }
            }
        }
        self.wasm_modules.insert(actual_sha.clone(), entry.clone());
        Ok((actual_sha, entry, false, evicted_constructions))
    }

    /// Resolve effective [`ConcurrencyMode`] for `invoke` from the construction's declarative
    /// [`EntrypointCapabilities`] (zero hardcoded family checks, `cl-1499`).
    fn invoke_concurrency_mode(&self, invoke: &executor_api::Invoke) -> ConcurrencyMode {
        if !self.is_cuda_poisoned()
            && !self.wasm_constructions.contains_key(&invoke.construction)
            && invoke.entrypoint != api::interface::RECIPES
            && resolve_invoke_comm_key(invoke) == 0
            && self
                .constructions
                .get(&invoke.construction)
                .is_some_and(|c| c.capabilities_for(&invoke.entrypoint).is_multiplexed())
        {
            ConcurrencyMode::Multiplexed
        } else {
            ConcurrencyMode::Exclusive
        }
    }

    /// Access this session's Option B pure-executor [`WorkerState`].
    pub fn worker_state(&self) -> Arc<WorkerState> {
        Arc::clone(&self.worker_state)
    }

    /// Snapshot authoritative post-command residency across every GPU tracked by this session's
    /// [`GpuMemoryAuthority`] and this lane's loaded constructions (`#4474`).
    ///
    /// Emitted on `Map` and `Invoke` replies so Engine immediately learns about in-process
    /// VRAM -> Host RAM demotions, Cold/NVMe evictions, and multi-GPU Ulysses gang quiesce.
    pub fn snapshot_resident_models(&self) -> Vec<ResidentModel> {
        let session_devs = parse_all_cuda_devices(&self.devices);
        let mut models = self.places.resident(&self.vram_authority, &session_devs);
        // Keep weightless & WASM constructions represented at `Cold` so Engine knows they remain
        // loaded in this executor (no redundant `Command::Load`) without reporting GPU/Host VRAM.
        for name in self
            .weightless_constructions
            .keys()
            .chain(self.wasm_constructions.keys())
        {
            for &dev in &session_devs {
                let Ok(gpu) = u32::try_from(dev) else {
                    continue;
                };
                if !models
                    .iter()
                    .any(|m| m.gpu == gpu && m.construction == *name)
                {
                    models.push(ResidentModel {
                        construction: name.clone(),
                        gpu,
                        tier: ResidencyTier::Cold,
                        ..ResidentModel::default()
                    });
                }
            }
        }
        models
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
            self.reclaim_hooks.retain(|dev| devs.contains(dev));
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
                if self.reclaim_hooks.contains(&device) {
                    continue;
                }
                if let Ok(mgr) = varena::GpuMemoryManager::open(device) {
                    mgr.set_vram_cap(self.vram_cap_bytes.and_then(|c| usize::try_from(c).ok()));
                    self.reclaim_hooks.insert(device);
                }
            }
        }
    }

    /// Synchronize live construction residency and global host-RAM budget into
    /// [`Self::vram_authority`] across all participating physical GPUs.
    ///
    /// Strictly attributes each construction ONLY to the GPU(s) owning its runner engines (or
    /// `devs[0]` before instantiation) and preserves each GPU's immutable physical VRAM capacity
    /// independently.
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
            let mut seen_warm_caches: std::collections::HashSet<usize> =
                std::collections::HashSet::new();
            for (name, c) in &self.constructions {
                let engines = c.warm_runner.resident_engines();
                let engine_devs: Vec<i32> = engines.iter().map(|e| e.device_ordinal()).collect();
                let cached_key_dev = c.warm_runner.cached_key().map(|k| k.device);
                let target_devs = construction_target_devices(&engine_devs, cached_key_dev, devs);
                if !target_devs.contains(&dev) {
                    ctx.remove_model(name);
                    continue;
                }
                let is_primary_cache_owner =
                    seen_warm_caches.insert(Arc::as_ptr(&c.warm_runner) as usize);
                let resident_weight_bytes = c
                    .warm_runner
                    .with_runner(|r| r.resident_weight_vram_bytes(dev))
                    .unwrap_or(0);
                let cuda_on_dev = engines
                    .iter()
                    .any(|e| e.device_ordinal() == dev && e.is_cuda());
                let tier = match c.warm_runner.residency() {
                    Some(WarmResidency::Gpu) => {
                        if cuda_on_dev && resident_weight_bytes == 0 {
                            ModelResidencyTier::HostRam
                        } else {
                            ModelResidencyTier::Gpu
                        }
                    }
                    Some(WarmResidency::HostRam) => ModelResidencyTier::HostRam,
                    None => ModelResidencyTier::Cold,
                };
                // Charge shared base-checkpoint VRAM/host-RAM weight bytes strictly ONCE across
                // alias constructions sharing the same `Arc<ConstructionWarmCache>`.
                let weight_vram_bytes = match tier {
                    ModelResidencyTier::Gpu if is_primary_cache_owner => {
                        if resident_weight_bytes > 0 {
                            resident_weight_bytes
                        } else {
                            c.estimated_gpu_weight_bytes()
                        }
                    }
                    ModelResidencyTier::Gpu
                    | ModelResidencyTier::HostRam
                    | ModelResidencyTier::Cold => 0,
                };
                let host_ram_bytes = if is_primary_cache_owner {
                    c.estimated_host_ram_bytes()
                } else {
                    0
                };
                ctx.set_model_residency(
                    name,
                    tier,
                    weight_vram_bytes,
                    c.default_peak_vram_bytes(),
                    host_ram_bytes,
                    c.warm_runner.last_used_seq().unwrap_or(0),
                );
            }
        }
    }

    fn set_answer_receiver(&mut self, rx: mpsc::Receiver<DeliveredAnswer>) {
        self.answer_rx = Some(rx);
    }

    fn set_stage_memo_ipc(
        &mut self,
        ipc: Option<crate::stage_memo::StageMemoIpcTransport>,
    ) {
        self.stage_memo_ipc = ipc;
    }

    /// What `request_id` calls its children through.
    fn child_dispatcher_of(&self, request_id: &str) -> Option<Arc<dyn strassen::author::ChildDispatcher>> {
        self.child_dispatcher.as_ref().map(|dispatcher| Arc::new(dispatcher.of_request(request_id)) as Arc<dyn strassen::author::ChildDispatcher>)
    }

    fn has_quantize_entrypoint_for(&self, iface: Option<&Value>) -> bool {
        iface.or(self.package_interface.as_ref()).is_some_and(|iface| {
            api::interface::entrypoint(iface, api::interface::RECIPES).is_some()
        })
    }

    fn weightless_entrypoint_family(
        &self,
        iface: Option<&Value>,
        application: &str,
    ) -> Option<String> {
        let iface = iface.or(self.package_interface.as_ref());
        let candidates = [
            iface.and_then(|d| d.get("package").and_then(Value::as_str)),
            iface.and_then(|d| d.get("family").and_then(Value::as_str)),
            (!application.is_empty()).then_some(application),
            (!self.application.is_empty()).then_some(self.application.as_str()),
        ];
        for cand in candidates.into_iter().flatten() {
            if let Some(pkg) = self.plugin_host.registry().resolve(cand)
                && pkg.is_weightless()
            {
                return Some(pkg.spec().id.to_owned());
            }
        }
        None
    }

    fn send_checkpoint_item<W: Write + Send>(
        &mut self,
        writer: &mut W,
        request_id: &str,
        item: &CheckpointItem,
    ) -> std::result::Result<(), String> {
        let seq = self.request_seq.fetch_add(1, Ordering::Relaxed);
        let wire = json!({
            "event": "request",
            "request_id": request_id,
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

    /// The limit on the GPU's memory, unless it's above what the GPU has.
    fn own_vram_limit(&self) -> Option<u64> {
        self.vram_cap_bytes.filter(|&cap| cap <= self.vram_budget_bytes)
    }

    fn short_at_admission(&self, gpu_id: i32, [asked, free, shortfall]: [u64; 3], geometry: Option<DenoiseGeometry>) -> Shortage {
        Shortage {
            asked: Some(asked),
            free: Some(free),
            limit: self.own_vram_limit(),
            by_length: geometry.is_some_and(|geometry| geometry.length_counts),
            by_limit: could_have(&self.worker_state, gpu_id).is_some_and(|(has, limit)| only_the_limit(has, shortfall, limit)),
            ..Shortage::of(Memory::Gpu, ShortAt::Admission)
        }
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

    /// Shared live VRAM cap controller for out-of-band `Command::SetVramCap`.
    pub(crate) fn vram_cap_controller(&self) -> Arc<strassen::LiveVramCapController> {
        Arc::clone(&self.vram_cap_controller)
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
                    self.emit_residency_report(writer, true)?;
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
            Command::Yield(yield_cmd) => {
                self.yield_registry
                    .request_clean_yield(&yield_cmd.request_id, yield_cmd.attempt_id);
                Ok(None)
            }
            Command::Preview(preview) => {
                self.on_preview(&preview.request_id, preview.for_ms);
                Ok(None)
            }
            Command::GiveBackRam(ram) => {
                if give_back_ram(ram) {
                    self.emit_residency_report(writer, true)?;
                }
                Ok(None)
            }
            Command::SetVramCap(cmd) => {
                let cap = (cmd.gpu_memory_limit > 0).then_some(cmd.gpu_memory_limit);
                self.vram_cap_controller.request_cap(cap, cmd.cap_seq);
                self.on_drain_vram_cap(cmd, writer)?;
                Ok(None)
            }
            Command::Release(release) => {
                self.on_release(&release.constructions);
                self.emit_residency_report(writer, true)?;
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
                    self.emit_residency_report(writer, true)?;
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
                self.emit_residency_report(writer, true)?;
                Ok(Some(frame))
            }
            Command::ForgetProject(forget) => Ok(Some(self.on_forget_project(&forget.project))),
            Command::MintNcclUniqueId(cmd) => Ok(Some(self.on_mint_nccl_unique_id(cmd))),
            Command::InitNcclComm(cmd) => Ok(Some(self.on_init_nccl_comm(cmd))),
            Command::AbortNcclComm(cmd) => Ok(Some(self.on_abort_nccl_comm(cmd))),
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

    /// Static non-display VRAM ceiling combining CLI `--vram-cap` and non-lease
    /// `machine_gpu_memory_limit` (never overwritten by dynamic `Command::SetVramCap`).
    fn static_non_display_cap_bytes(&self) -> Option<u64> {
        [
            self.config.explicit_vram_cap_bytes.filter(|&c| c > 0),
            self.machine_gpu_memory_limit.filter(|&c| c > 0),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    /// Effective non-display software cap combining any CLI cap, non-lease
    /// `machine_gpu_memory_limit`, and dynamic `external_vram_cap_bytes` (strictly independent
    /// of fluctuating desktop `display_limit`).
    fn effective_external_cap_bytes(&self) -> Option<u64> {
        [
            self.config.explicit_vram_cap_bytes.filter(|&c| c > 0),
            self.machine_gpu_memory_limit.filter(|&c| c > 0),
            self.external_vram_cap_bytes.filter(|&c| c > 0),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    /// Apply `cap_bytes` to all loaded idle warm runners (retiring captured CUDA graphs and
    /// demoting over-cap weights) and to every device's `GpuResidencyContext` / `varena`
    /// allocator, returning the post-reclaim actual VRAM bytes.
    fn apply_vram_cap_and_reclaim_idle(&mut self, cap_bytes: Option<u64>) -> u64 {
        #[cfg(test)]
        self.test_hooks.applied_idle_vram_caps.push(cap_bytes);

        let mut max_runner_actual = 0u64;
        for loaded in self.constructions.values() {
            let (runner_actual, _) = loaded.warm_runner.apply_live_vram_cap(cap_bytes);
            max_runner_actual = max_runner_actual.max(runner_actual);
        }

        let effective_devs = parse_all_cuda_devices(&self.devices);
        let target_devs: Vec<i32> = if effective_devs.is_empty() {
            vec![first_device_ordinal(&self.devices).unwrap_or(0)]
        } else {
            effective_devs
        };
        let single_dev = target_devs.len() == 1;
        let mut dev_actual_max = 0u64;
        for &dev in &target_devs {
            let phys_vram = self.query_device_physical_total_mem(dev).unwrap_or(0);
            let ctx = self.vram_authority.get_or_create_device(dev, phys_vram);
            record_device_uuid_on_ctx(&ctx, dev, &self.worker_state, single_dev);
            let (dev_actual, _) = ctx.apply_software_vram_cap_and_reclaim(cap_bytes);
            dev_actual_max = dev_actual_max.max(dev_actual);
        }
        #[cfg(feature = "cuda")]
        let has_live_device_accounting = target_devs
            .iter()
            .any(|&dev| varena::GpuMemoryManager::get(dev).is_some());
        #[cfg(not(feature = "cuda"))]
        let has_live_device_accounting = false;
        // Report strictly post-reclaim device usage when `varena`/NVML is active rather than
        // taking `max(pre_reclaim_runner_actual, post_reclaim_dev_actual)`.
        if has_live_device_accounting {
            dev_actual_max
        } else {
            dev_actual_max.max(max_runner_actual)
        }
    }

    /// Synchronize only idle warm runners whose last applied live cap differs from `cap_bytes`
    /// (for example, after an active sibling model consumed `ExpandVram` mid-run).
    fn sync_stale_idle_warm_runners(&mut self, cap_bytes: Option<u64>) {
        let mut any_synced = false;
        for (name, loaded) in &self.constructions {
            if loaded.warm_runner.needs_vram_cap_sync(cap_bytes) {
                let _ = loaded.warm_runner.apply_live_vram_cap(cap_bytes);
                #[cfg(test)]
                self.test_hooks
                    .synced_stale_warm_runners
                    .push((name.clone(), cap_bytes));
                let _ = name;
                any_synced = true;
            }
        }
        if any_synced {
            let effective_devs = parse_all_cuda_devices(&self.devices);
            let target_devs: Vec<i32> = if effective_devs.is_empty() {
                vec![first_device_ordinal(&self.devices).unwrap_or(0)]
            } else {
                effective_devs
            };
            let single_dev = target_devs.len() == 1;
            for &dev in &target_devs {
                let phys_vram = self.query_device_physical_total_mem(dev).unwrap_or(0);
                let ctx = self.vram_authority.get_or_create_device(dev, phys_vram);
                record_device_uuid_on_ctx(&ctx, dev, &self.worker_state, single_dev);
                ctx.set_software_vram_cap(cap_bytes);
            }
        }
    }

    /// True if any device managed by this session currently holds resident/accounted VRAM
    /// strictly exceeding `cap_bytes`.
    fn resident_vram_exceeds_cap(&self, cap_bytes: u64) -> bool {
        let effective_devs = parse_all_cuda_devices(&self.devices);
        let target_devs: Vec<i32> = if effective_devs.is_empty() {
            vec![first_device_ordinal(&self.devices).unwrap_or(0)]
        } else {
            effective_devs
        };
        for &dev in &target_devs {
            #[cfg(feature = "cuda")]
            if let Some(mgr) = varena::GpuMemoryManager::get(dev)
                && (mgr.total_accounted_bytes() as u64) > cap_bytes
            {
                return true;
            }
            if let Some(ctx) = self.vram_authority.device(dev)
                && ctx.snapshot().model_weight_vram_bytes > cap_bytes
            {
                return true;
            }
        }
        false
    }

    /// Update the session's cached VRAM cap policy from `cmd`, and if the pending cap was not
    /// already claimed and applied at an active `Invoke` step boundary (and no multiplexed LLM
    /// task is actively running on its worker thread), apply it now while idle (invalidating idle
    /// warm runners' CUDA graphs, reclaiming over-cap weights and `varena` slabs, and emitting
    /// `Event::VramCapApplied` + `Event::ResidencyReport`). When an active model already claimed
    /// and acknowledged the update mid-run, still widen/synchronize any other idle warm runners
    /// whose last applied cap is stale so they do not stay stuck at a prior shrunken budget.
    fn on_drain_vram_cap<W: Write + Send>(
        &mut self,
        cmd: executor_api::SetVramCap,
        writer: &mut W,
    ) -> io::Result<()> {
        let cap = (cmd.gpu_memory_limit > 0).then_some(cmd.gpu_memory_limit);
        let latest_seq = self
            .vram_cap_controller
            .highest_requested_seq()
            .max(self.vram_cap_controller.last_applied_seq());
        if cmd.cap_seq == 0 || cmd.cap_seq >= latest_seq {
            self.external_vram_cap_bytes = cap;
            self.refresh_live_vram_policy();
        }

        // Never claim `take_pending()` or block/mutate `varena` from the command loop while a
        // `ConcurrencyMode::Multiplexed` LLM worker is actively executing token steps; the worker
        // thread applies the pending cap cleanly between token steps (and on final task exit).
        if self.has_active_concurrent_llm() {
            return Ok(());
        }

        let Some(pending) = self.vram_cap_controller.take_pending() else {
            let target_cap = self.effective_external_cap_bytes();
            self.sync_stale_idle_warm_runners(target_cap);
            return Ok(());
        };

        let effective_pending_cap = match (pending.cap_bytes, self.static_non_display_cap_bytes()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let actual_vram_bytes = self.apply_vram_cap_and_reclaim_idle(effective_pending_cap);

        let notified_via_sink = self.vram_cap_controller.mark_applied(
            effective_pending_cap,
            actual_vram_bytes,
            pending.cap_seq,
        );
        if !notified_via_sink {
            let frame = Frame {
                event: Some(Event::VramCapApplied),
                ok: true,
                vram_cap_bytes: effective_pending_cap.unwrap_or(0),
                actual_vram_bytes,
                cap_seq: pending.cap_seq,
                hello: executor_api::Hello {
                    gpu_uuid: self.worker_state.gpu_uuid().0,
                    worker_incarnation: self.worker_state.worker_incarnation(),
                    ..executor_api::Hello::default()
                },
                ..Frame::default()
            };
            write_frame(&mut *writer, &frame)?;
            self.emit_residency_report(writer, true)?;
        }
        Ok(())
    }

    fn emit_residency_report<W: Write + Send>(
        &self,
        writer: &mut W,
        quiescent: bool,
    ) -> io::Result<()> {
        let primary_dev = first_device_ordinal(&self.devices).unwrap_or(0);
        let frame = build_residency_report_frame(
            &self.worker_state,
            primary_dev,
            self.snapshot_resident_models(),
            quiescent,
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
        let (stage_memo_dropped, prepared_dropped) = self.worker_state.forget_project(project);
        let mut seen_warm = BTreeSet::new();
        let mut llm_prefix_dropped = strassen::author::forget_saved_chats(project);
        for loaded in self.constructions.values() {
            if seen_warm.insert(Arc::as_ptr(&loaded.warm_runner) as usize) {
                llm_prefix_dropped =
                    llm_prefix_dropped.saturating_add(loaded.warm_runner.forget_project(project));
            }
        }
        tracing::info!(
            stage_memo_dropped,
            prepared_dropped,
            llm_prefix_dropped,
            "evicted project-scoped worker caches, LLM prefix caches, and preparations on ForgetProject"
        );
        Frame {
            reply: "forget_project".into(),
            ok: true,
            quiescent: true,
            fields: json!({
                "project": project,
                "stage_memo_dropped": stage_memo_dropped,
                "prepared_dropped": prepared_dropped,
                "llm_prefix_dropped": llm_prefix_dropped,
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
                && self.active_wasm_sha256.is_none()
                && self.config.wasm_module.is_none(),
        );
        let runtime_version = if self.config.isolated_custom_gpu_kernel_worker {
            format!("cozy-wasm-gpu-worker/{}", env!("CARGO_PKG_VERSION"))
        } else {
            format!("gpu-worker/{}", env!("CARGO_PKG_VERSION"))
        };
        let parallel_capabilities = if self.config.isolated_custom_gpu_kernel_worker
            || self.active_wasm_sha256.is_some()
            || self.config.wasm_module.is_some()
        {
            Vec::new()
        } else {
            crate::ulysses_runtime::parallel_capabilities_for_registry(
                self.plugin_host.registry(),
                cfg!(feature = "cuda"),
                crate::ulysses_runtime::nccl_multi_gpu_ready(),
            )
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
                option_b_worker,
                gpu_uuid: self.worker_state.gpu_uuid().0,
                worker_incarnation: self.worker_state.worker_incarnation(),
                nccl_version: self.worker_state.nccl_version_int(),
                parallel_capabilities,
                step_yield: 1,
                concurrent_llm: option_b_worker,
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
        let live_arch = self.live_arch();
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
        self.refresh_live_target_arch();
        self.application = start.application;
        self.call_interfaces = start.call_interfaces;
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
        } else if let Some(iface) = crate::describe::interface_for_application(
            self.plugin_host.registry(),
            &self.application,
        ) {
            self.package_interface = Some(iface);
        }
        let wasm_path = start
            .wasm_module
            .or_else(|| self.config.wasm_module.clone());
        let wasm_sha256 = start
            .wasm_sha256
            .or_else(|| self.config.wasm_sha256.clone());
        // Preserve compiled `wasm_modules` and loaded `wasm_constructions` across `Start`
        // package switches so switching packages never discards compiled Wasm modules (`cl-1497`).
        self.active_wasm_sha256 = None;
        if self.config.isolated_custom_gpu_kernel_worker && wasm_path.is_none() {
            self.started = false;
            return refusal(
                "start",
                "wasm_module_required",
                "cozy __cozy_wasm_gpu_worker requires a .wasm module path in Start.wasm_module",
            );
        }
        if !self.config.isolated_custom_gpu_kernel_worker
            && self
                .package_interface
                .as_ref()
                .is_some_and(api::interface::uses_custom_gpu_kernels)
        {
            self.started = false;
            return refusal(
                "start",
                "custom_gpu_kernel_isolation_required",
                "package declares uses_custom_gpu_kernels=true and must execute inside an isolated cozy __cozy_wasm_gpu_worker child process",
            );
        }
        let mut described_uses_custom_gpu_kernels = false;
        let mut wasm_cache_hit = None;
        let mut evicted_wasm_constructions = Vec::new();
        if let Some(wasm_path) = wasm_path {
            match self.resolve_or_compile_wasm_module(&wasm_path, wasm_sha256.as_deref()) {
                Ok((sha, cached, hit, evicted)) => {
                    described_uses_custom_gpu_kernels = cached.described_uses_custom_gpu_kernels;
                    if self.package_interface.is_none()
                        && let Some(doc) = cached.described_interface
                    {
                        self.package_interface = Some(doc);
                    }
                    self.active_wasm_sha256 = Some(sha);
                    wasm_cache_hit = Some(hit);
                    evicted_wasm_constructions = evicted;
                }
                Err((code, msg)) => {
                    self.started = false;
                    return refusal("start", &code, &msg);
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
            if let Some(refused_sha) = self.active_wasm_sha256.take() {
                self.wasm_modules.remove(&refused_sha);
            }
            self.started = false;
            return refusal(
                "start",
                "custom_gpu_kernel_isolation_required",
                "package declares uses_custom_gpu_kernels=true and must execute inside an isolated cozy __cozy_wasm_gpu_worker child process",
            );
        }
        let prev_external_cap = self.external_vram_cap_bytes;
        let start_ext_cap = start.external_vram_cap_bytes.filter(|&n| n > 0);
        let start_raw_limit = start.gpu_memory_limit.filter(|&n| n > 0);
        // Preserve non-lease `machine.gpu_memory_limit` separately from `external_vram_cap_bytes`:
        // when `external_vram_cap_bytes` is absent, `gpu_memory_limit` is the machine limit; when
        // both are present and differ, `gpu_memory_limit` reflects a distinct machine limit; when
        // equal, preserve any previously established machine limit `>= g` (e.g. a `Start` arriving
        // while shrunk below `machine.gpu_memory_limit`).
        self.machine_gpu_memory_limit = match (start_raw_limit, start_ext_cap) {
            (Some(g), Some(ext)) if g != ext => Some(g),
            (Some(g), Some(_)) => self.machine_gpu_memory_limit.filter(|&m| m >= g),
            (Some(g), None) => Some(g),
            (None, _) => None,
        };
        let static_ceiling = self.static_non_display_cap_bytes();
        self.vram_cap_controller
            .set_static_cap_ceiling(static_ceiling);
        let live_override = self.vram_cap_controller.live_cap_override();
        let clamped_ext_cap = match (start_ext_cap, live_override) {
            (Some(ext), Some(Some(live_cap))) => Some(ext.min(live_cap)),
            (Some(ext), _) => Some(ext),
            (None, Some(Some(live_cap))) => Some(live_cap),
            (None, _) => None,
        };
        // Never let an in-flight `Command::Start` built prior to an out-of-band `SetVramCap`
        // clobber a tighter live arbiter cap back upward.
        self.external_vram_cap_bytes = clamped_ext_cap;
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
        // Reclaim idle warm runners / `varena` on `Start` only when the external arbiter lease's
        // own cap changed (or resident VRAM exceeds the external cap) — never when only desktop
        // `display_limit` changed. Also widen any idle warm runner left stale after a sibling
        // active model consumed `ExpandVram` mid-run.
        if !self.has_active_concurrent_llm()
            && (self.external_vram_cap_bytes.is_some() || prev_external_cap.is_some())
        {
            let target_cap = self.effective_external_cap_bytes();
            let ext_changed = self.external_vram_cap_bytes != prev_external_cap;
            let ext_tightened = match (prev_external_cap, self.external_vram_cap_bytes) {
                (Some(old), Some(new)) => new < old,
                (None, Some(_)) => !self.constructions.is_empty(),
                _ => false,
            };
            let exceeds_resident = target_cap.is_some_and(|cap| self.resident_vram_exceeds_cap(cap));
            if ext_tightened
                || exceeds_resident
                || (ext_changed && (!self.constructions.is_empty() || prev_external_cap.is_some()))
            {
                let _ = self.apply_vram_cap_and_reclaim_idle(target_cap);
            } else if self.external_vram_cap_bytes.is_some() {
                self.sync_stale_idle_warm_runners(target_cap);
            }
        }
        let kernels_absent =
            if cfg!(any(feature = "cuda", feature = "metal")) || self.active_wasm_sha256.is_some() {
                String::new()
            } else {
                "gpu-worker built without `--features cuda` or `--features metal`; offline planning and IPC contract active"
                    .to_owned()
            };
        let reg = KernelRegistry::native_inventory();
        let stages = serde_json::to_value([("init_registry", 0.1_f64)]).unwrap_or(Value::Null);
        let fields = serde_json::to_value(StartFields {
            executor: if self.config.isolated_custom_gpu_kernel_worker {
                "cozy-wasm-gpu-worker"
            } else if self.active_wasm_sha256.is_some() {
                "gpu-worker-wasm"
            } else {
                "gpu-worker"
            },
            target_arch: self.config.target_arch,
            vram_budget_bytes: self.vram_budget_bytes,
            vram_cap_bytes: self.vram_cap_bytes,
            native_kernels: reg.descriptors().len(),
            fatbin_budget_mib: reg.total_estimated_fatbin_mib(),
            wasm_sha256: self.active_wasm_sha256.clone(),
            wasm_wit: self
                .active_wasm_sha256
                .as_ref()
                .map(|_| WIT_PACKAGE_CONTRACT_VERSION),
            wasm_cache_hit,
            evicted_wasm_constructions,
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
            self.refresh_live_target_arch();
            self.refresh_live_vram_policy();
            self.ensure_external_vram_donor_registered();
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
        if let Some(ref active_sha) = self.active_wasm_sha256 {
            if !self.wasm_modules.contains_key(active_sha) {
                return refusal(
                    "load",
                    "wasm_module_evicted",
                    "active wasm module is no longer cached; re-send Start before Load",
                );
            }
            self.wasm_module_use_seq = self.wasm_module_use_seq.wrapping_add(1);
            let use_seq = self.wasm_module_use_seq;
            if let Some(cached) = self.wasm_modules.get_mut(active_sha) {
                cached.last_used_seq = use_seq;
            }
            let mut evicted_constructions = Vec::new();
            if !self.wasm_constructions.contains_key(&load.construction)
                && self.wasm_constructions.len() >= MAX_CACHED_WASM_CONSTRUCTIONS
            {
                if let Some(victim) = self
                    .wasm_constructions
                    .keys()
                    .min_by_key(|name| self.wasm_construction_use_seq.get(*name).copied().unwrap_or(0))
                    .cloned()
                {
                    self.wasm_constructions.remove(&victim);
                    self.wasm_construction_use_seq.remove(&victim);
                    self.prepared
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .retain_excluding_construction(&victim);
                    evicted_constructions.push(victim);
                }
            }
            let reused = self
                .wasm_constructions
                .insert(load.construction.clone(), active_sha.clone())
                .as_deref()
                == Some(active_sha.as_str());
            self.wasm_construction_use_seq
                .insert(load.construction, use_seq);
            let fields = if evicted_constructions.is_empty() {
                Value::Null
            } else {
                json!({ "evicted_wasm_constructions": evicted_constructions })
            };
            return Frame {
                reply: "load".into(),
                ok: true,
                reused,
                quiescent: true,
                fields,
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
            self.plugin_host.registry(),
            &load.models,
            &self.application,
            self.package_interface.as_ref(),
        );

        // Load-time manifest field validation (`cr-362` / `cr-402` S6 / `cr-410` Wave 5).
        if let Some(ref doc) = construction_interface {
            let iface_key = doc
                .get("package")
                .and_then(Value::as_str)
                .filter(|p| self.plugin_host.registry().contains(p))
                .or_else(|| doc.get("family").and_then(Value::as_str));
            if let Some(fam) = iface_key
                && self.plugin_host.registry().contains(fam)
                && let Err(detail) = self
                    .plugin_host
                    .registry()
                    .validate_package_interface(fam, doc)
            {
                return refusal("load", "manifest_field_unsupported", &detail);
            }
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
            let weightless_pkg = self.weightless_entrypoint_family(
                construction_interface.as_ref(),
                &construction_application,
            );
            if weightless_pkg.is_some()
                || self.has_quantize_entrypoint_for(construction_interface.as_ref())
            {
                self.weightless_constructions.insert(
                    load.construction,
                    WeightlessConstruction {
                        application: construction_application,
                        package_interface: construction_interface,
                        entrypoint_package: weightless_pkg,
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
        let mut primary_slot_name: Option<String> = None;
        let mut text_encoder_binding: Option<(PathBuf, Option<PathBuf>, String, Arc<Checkpoint>)> =
            None;
        let mut text_encoder_weights_fingerprint: Option<String> = None;
        let mut text_encoder_model_name: Option<String> = None;
        let mut text_encoder_explicit = false;
        let mut first_arch_err: Option<Error> = None;
        let is_llm_app = is_llm_application(&construction_application)
            || construction_interface
                .as_ref()
                .and_then(|doc| doc.get("family"))
                .and_then(Value::as_str)
                == Some("llm");

        for (idx, binding) in bindings.iter().enumerate() {
            let slot_name = binding_slot_name(binding, idx);
            let ck = match open_binding_checkpoint(binding, &slot_name, self.config.store_root())
            {
                Ok(ck) => Arc::new(
                    ck.with_fetcher(Arc::clone(&self.active_fetcher) as Arc<dyn ObjectFetcher>),
                ),
                Err(e) => return refusal("load", "checkpoint_open_failed", &e.to_string()),
            };

            let slot_lower = slot_name.to_ascii_lowercase();
            let store_path = (!binding.store.is_empty()).then(|| PathBuf::from(&binding.store));

            let is_explicit_vae_slot = is_explicit_vae_slot_name(&slot_name)
                || slot_lower == "vae_encoder"
                || slot_lower.ends_with(".vae_encoder");

            let is_explicit_text_encoder_slot = slot_lower == "text_encoder"
                || slot_lower == "text_encoder_2"
                || slot_lower == "llm"
                || slot_lower == "clip"
                || slot_lower.ends_with(".text_encoder");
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
                    let snapshot_path = if binding.view.is_some() {
                        PathBuf::from(format!("sha256:{}", ck.id().sha256))
                    } else if !binding.snapshot.is_empty() {
                        PathBuf::from(&binding.snapshot)
                    } else if let Some(ref p) = store_path && p.is_file() {
                        p.clone()
                    } else {
                        PathBuf::from(format!("sha256:{}", ck.id().sha256))
                    };
                    text_encoder_binding = Some((
                        snapshot_path,
                        store_path
                            .clone()
                            .or_else(|| self.config.store_root().map(Path::to_path_buf)),
                        comp_name,
                        Arc::clone(&ck),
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

            // Per-slot tokenizers, each read once a model asks for it, for most models build their
            // own. Selection across slots uses deterministic `SlotRole::tokenizer_priority()` order
            // (`Primary` -> `TextEncoder` -> others) rather than `BTreeMap` slot-name order.
            let mut slot_tokenizers = BTreeMap::new();
            if !is_optional_companion_slot(&slot_name) {
                type Read = fn(&Checkpoint, &executor_api::Binding) -> Option<Tokenizer>;
                let reads: [(&str, Read); 2] = [
                    ("tokenizer", load_tokenizer_from_checkpoint),
                    ("tokenizer_2", load_second_tokenizer_from_checkpoint),
                ];
                // All they read of it; the whole can hold a LoRA's graph.
                let from = Arc::new(executor_api::Binding {
                    components: binding.components.clone(),
                    snapshot: binding.snapshot.clone(),
                    ..Default::default()
                });
                for (key, read) in reads {
                    let (ck, from) = (Arc::clone(&ck), Arc::clone(&from));
                    let tokenizer = LazyResource::new(move || read(&ck, &from).map(Arc::new));
                    slot_tokenizers.insert(key.to_owned(), Arc::new(tokenizer));
                }
            }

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
            let mut slot_component: Option<String> = None;
            if let Some(selection) = declared.get(&idx) {
                match selection.bind(ck.header(), &binding.components, primary.is_some()) {
                    Ok(Some(model)) => {
                        slot_component = Some(model.component_name().to_owned());
                        primary = Some((Arc::clone(&ck), model));
                        primary_slot_name = Some(slot_name.clone());
                    }
                    Ok(None) => {}
                    Err(e) => return refusal("load", "weight_validation_failed", &e.to_string()),
                }
            } else if declared.is_empty()
                && !is_explicit_vae_slot
                && !is_explicit_te_for_non_llm
                && (primary.is_none() || primary_is_face_identity || primary_is_llm)
            {
                match resolve_checkpoint_for_binding(&ck, is_llm_app, &binding.components) {
                    Ok(model) => {
                        let should_replace = match primary.as_ref().map(|(_, m)| m.family()) {
                            None => true,
                            Some("llm") => !is_llm_app && model.family() != "llm",
                            Some("face-identity") => {
                                model.family() != "face-identity" && model.family() != "llm"
                            }
                            Some(_) => false,
                        };
                        if should_replace {
                            slot_component = Some(model.component_name().to_owned());
                            primary = Some((Arc::clone(&ck), model));
                            primary_slot_name = Some(slot_name.clone());
                        }
                    }
                    Err(e) => {
                        if first_arch_err.is_none() {
                            first_arch_err = Some(e);
                        }
                    }
                }
            }
            if slot_component.is_none() {
                let non_empty: Vec<&str> = binding
                    .components
                    .iter()
                    .map(String::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                if non_empty.len() == 1 {
                    slot_component = Some(non_empty[0].to_owned());
                } else if !non_empty.is_empty() {
                    slot_component = non_empty
                        .iter()
                        .copied()
                        .find(|&c| {
                            ck.header()
                                .component(c)
                                .is_some_and(|comp| !comp.tensors.is_empty())
                        })
                        .map(str::to_owned);
                }
            }

            let role = classify_slot_role(
                &slot_name,
                &ck,
                false,
                is_llm_app,
                construction_interface.as_ref(),
            );
            slots.insert(
                slot_name.clone(),
                LoadedSlot {
                    slot_name,
                    checkpoint: ck,
                    role,
                    component: slot_component,
                    snapshot_path: (!binding.snapshot.is_empty())
                        .then(|| PathBuf::from(&binding.snapshot)),
                    store_path,
                    tokenizers: slot_tokenizers,
                },
            );
        }

        let Some((primary_checkpoint, model)) = primary else {
            let detail = first_arch_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "No supported model architecture was found in this run's model checkpoints.".into());
            return refusal("load", "unsupported_architecture", &detail);
        };
        if let Some(ref p_name) = primary_slot_name
            && let Some(slot) = slots.get_mut(p_name)
        {
            slot.role = SlotRole::Primary;
        }
        if model.family() == "llm" {
            text_encoder_binding = None;
            text_encoder_weights_fingerprint = None;
            text_encoder_model_name = None;
        }
        if let Some(detail) = foreign_weights_detail(
            self.plugin_host.registry(),
            construction_interface.as_ref(),
            &model,
        ) {
            return refusal("load", "weight_validation_failed", &detail);
        }

        let load_usable = first_device_ordinal(&load.devices)
            .or_else(|| first_device_ordinal(&self.devices))
            .and_then(|dev| self.vram_authority.device(dev))
            .map(|ctx| ctx.snapshot().usable_capacity_bytes)
            .filter(|&u| u > 0)
            .unwrap_or_else(|| {
                self.vram_budget_bytes
                    .saturating_sub(crate::gpu_residency::DEFAULT_DRIVER_OVERHEAD_BYTES)
            });
        let header = primary_checkpoint.header();
        if !header.is_v2() {
            return refusal(
                "load",
                "weight_validation_failed",
                tensorfs::format::V2_REQUIRED_ERROR,
            );
        }
        for (slot_name, slot) in &slots {
            if !is_adapter_or_lora_slot(slot) && !slot.checkpoint.header().is_v2() {
                return refusal(
                    "load",
                    "weight_validation_failed",
                    &format!("slot `{slot_name}`: {}", tensorfs::format::V2_REQUIRED_ERROR),
                );
            }
        }
        let weight_layout = extract_v2_header_group_layout(header, model.component_name());
        let (execution_regime, stored_bytes, dominant_lane) =
            if let Some((total, pinned, blocks)) = weight_layout.as_ref() {
                let max_block = blocks.iter().copied().max().unwrap_or(0);
                let v2_profile = RegimeWeightProfile {
                    total_weight_bytes: *total,
                    pinned_weight_bytes: *pinned,
                    max_block_bytes: max_block,
                    tiled_activation_bytes: 0,
                };
                let regime =
                    varena::select_regime(v2_profile.to_regime_input(load_usable, 0)).regime;
                let lane = header
                    .component(model.component_name())
                    .map(strassen_model::detect_component_quant_lane)
                    .unwrap_or(QuantLane::Bf16);
                (Some(regime), *total, lane)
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
        let (spec, capabilities) = resolve_construction_spec_and_caps(
            self.plugin_host.registry(),
            &construction_application,
            family,
            construction_interface.as_ref(),
        );
        let slot_count = slots.len();
        let has_text_encoder = text_encoder_binding.is_some();
        // An LLM-encoded package resolves its text encoder now, from metadata alone, so a request
        // that needs it is refused with `llm_unavailable` before any GPU work (cr-445, cl-1499).
        // Companion specs (e.g. `orbit:app` delegating to `minimax-h3`) inherit the owning
        // registered package's LLM text encoder requirement when `package_interface` is omitted.
        let uses_llm_te = family != "llm"
            && match spec {
                Some(s) => {
                    s.uses_llm_text_encoder()
                        || self
                            .plugin_host
                            .registry()
                            .resolve(s.id)
                            .is_some_and(|p| p.spec().uses_llm_text_encoder())
                }
                None => text_encoder_binding.is_some(),
            };
        let llm_te = if uses_llm_te {
            let binding = text_encoder_binding
                .map(|(snapshot, store, component, checkpoint)| TeBinding {
                    snapshot,
                    store,
                    component: Some(component),
                    checkpoint: Some(checkpoint),
                    weights_fingerprint: text_encoder_weights_fingerprint,
                    model_name: text_encoder_model_name,
                    stage_memo: crate::stage_memo::StageMemoHandle(None),
                    folder: None,
                })
                .unwrap_or_default();
            let bound: Vec<(&str, &Arc<Checkpoint>)> =
                slots.iter().map(|(k, s)| (k.as_str(), &s.checkpoint)).collect();
            let unservable = match evaluate_te_binding_load(&binding, &bound) {
                NativeTeEligibility::Eligible { .. } => None,
                NativeTeEligibility::Unavailable {
                    reason: NativeTeUnavailableReason::UnsupportedCheckpointFormat,
                    detail,
                } => {
                    return refusal("load", "weight_validation_failed", &detail);
                }
                NativeTeEligibility::Unavailable { reason, detail } => {
                    tracing::warn!(
                        ?reason,
                        %detail,
                        snapshot = %binding.snapshot.display(),
                        "{}",
                        LlmUnavailable
                    );
                    let model = binding
                        .model_name
                        .as_ref()
                        .map(|name| format!("{name}: "))
                        .unwrap_or_default();
                    Some(match reason {
                        NativeTeUnavailableReason::UnsupportedArchitecture => {
                            format!("{model}{detail}")
                        }
                        _ => LlmUnavailable.to_string(),
                    })
                }
            };
            Some(LlmTe { binding, unservable })
        } else {
            None
        };

        let mut loaded = LoadedConstruction {
            application: construction_application,
            package_interface: construction_interface,
            spec,
            capabilities,
            model,
            execution_regime,
            weight_layout,
            primary_checkpoint,
            llm_te,
            slots,
            store_root: self.config.store_root().map(Path::to_path_buf),
            warm_runner: Arc::new(ConstructionWarmCache::new()),
        };
        let has_vae = loaded.resolved_vae_checkpoint().is_some();
        // Share warm base-checkpoint `ConstructionWarmCache` across constructions that share the
        // exact same base DiT/VAE/companions and differ ONLY in adapter/LoRA slots or entrypoint
        // slot paths (e.g. `qwen-image-2/generate` <-> `qwen-image-2/generate_turbo`), so
        // attaching a 0.3 GB Turbo LoRA NEVER evicts and reloads an 18.5 GB base DiT + VAE
        // (Owner decision 2026-12-21 / `2eb14e403`).
        let base_cache_key = loaded.base_warm_cache_key();
        let full_slot_sig = loaded.full_slot_signature();
        if let Some((shared_with, existing)) = self.constructions.iter().find(|(_, existing)| {
            existing.base_warm_cache_key() == base_cache_key
                && existing.full_slot_signature() != full_slot_sig
        }) {
            loaded.warm_runner = Arc::clone(&existing.warm_runner);
            tracing::info!(
                construction = %load.construction,
                shared_with = %shared_with,
                family,
                "reusing shared base-checkpoint ConstructionWarmCache across adapter/LoRA construction"
            );
        }
        self.places
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                load.construction.clone(),
                Arc::downgrade(&loaded.warm_runner),
            );
        self.constructions.insert(load.construction.clone(), loaded);
        // Live `varena::select_regime` invocation on EVERY model load (`var-043`, Codex #11).
        let loaded_ref = &self.constructions[&load.construction];
        let load_profile = loaded_ref.regime_weight_profile();
        let load_regime = varena::select_regime(load_profile.to_regime_input(load_usable, 0));
        tracing::info!(construction = %load.construction, family, regime = execution_regime_name(load_regime.regime), fits = load_regime.fits, "varena::select_regime evaluated load");

        let prepare_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let stages = vec![("resolve_cozytensors".into(), prepare_ms)];
        let facts = LoadFacts {
            cuda_init_ms: Some(0.0),
            prepare_ms: Some(prepare_ms),
            stages,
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
            regime: execution_regime_name(load_regime.regime),
            slots: slot_count,
            has_vae,
            has_text_encoder,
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
        if self.wasm_constructions.contains_key(&prep.construction)
            || (self.active_wasm_sha256.is_some()
                && !self.constructions.contains_key(&prep.construction)
                && !self.weightless_constructions.contains_key(&prep.construction))
        {
            if !self.wasm_constructions.contains_key(&prep.construction) {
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
                    paused_checkpoint: None,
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
                    paused_checkpoint: None,
                }),
                features,
                ..Frame::default()
            };
        }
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
                paused_checkpoint: None,
            }),
            features,
            ..Frame::default()
        };

        if !self.constructions.contains_key(&prep.construction)
            && let Some(wl) = self.weightless_constructions.get(&prep.construction)
            && let Some(ref pkg_id) = wl.entrypoint_package
        {
            let output_schema = Self::resolve_output_schema_for(
                wl.package_interface
                    .as_ref()
                    .or(self.package_interface.as_ref()),
                &prep.entrypoint,
            );
            let construction_app = if wl.application.is_empty() {
                self.application.as_str()
            } else {
                wl.application.as_str()
            };
            let meta = PrepareMeta {
                application: construction_app,
                variant_name: pkg_id,
                block_count: 0,
                residency_mode: None,
                output_schema: Some(&output_schema),
                encode_only: false,
            };
            let prep_call = match self.plugin_host.prepare_request(
                pkg_id,
                &prep.entrypoint,
                &prep.payload.0,
                &meta,
            ) {
                Ok(c) => c,
                Err(detail) => return make_prepare_err(prep.request_id, detail),
            };
            let features = prep_call.features.clone();
            let geometry = prep_call.geometry;
            let adjustments = prep_call.adjustments.clone();
            let variant_name = prep_call.hints.variant_override.clone();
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
        let dispatch_key = loaded
            .package_interface
            .as_ref()
            .and_then(|d| d.get("package").and_then(Value::as_str))
            .filter(|p| self.plugin_host.registry().contains(p))
            .or_else(|| {
                (!construction_app.is_empty()
                    && self.plugin_host.registry().contains(construction_app))
                .then_some(construction_app)
            })
            .unwrap_or(family);
        let variant = loaded.variant_name();
        let block_count = loaded.block_count();
        let residency_mode = loaded.residency_mode_value();

        // Pure `#[entrypoint]` package dispatch (`Owner decision 2026-12-22`).
        if self.plugin_host.registry().contains(dispatch_key) {
            let meta = PrepareMeta {
                application: construction_app,
                variant_name: &variant,
                block_count,
                residency_mode,
                output_schema: Some(&output_schema),
                encode_only: false,
            };
            let prep_call = match self.plugin_host.prepare_request(
                dispatch_key,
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
            let variant_name = prep_call.hints.variant_override.clone();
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

        if self.plugin_host.registry().is_known_unmigrated(family) {
            return Frame {
                request_id: prep.request_id,
                ..refusal(
                    "prepare_request",
                    "model_unmigrated",
                    &format!(
                        "family `{family}` ({variant}) has not yet migrated onto #[entrypoint] + req.sample"
                    ),
                )
            };
        }
        make_prepare_err(
            prep.request_id,
            format!("family `{family}` ({variant}) is not registered in PluginRegistry"),
        )
    }

    fn on_invoke_wasm<W: Write + Send>(
        &mut self,
        package: Arc<CompiledPackage>,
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

        if !self.wasm_constructions.contains_key(&invoke.construction) {
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            return Ok(refusal(
                "invoke",
                "unknown_construction",
                &format!("construction {:?} is not loaded", invoke.construction),
            ));
        }

        if !invoke.spool.as_os_str().is_empty()
            && let Err(err) = validate_spool_dir(&invoke.spool)
        {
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
        let _model_need_cancel_guard = self.active_fetcher.serving(&invoke.request_id, Some(Arc::clone(&cancel_flag)));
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

        let allowed_inputs = executor_api::StagedInputs::from_invoke(&invoke.inputs);
        let deadline = invoke
            .deadline_s
            .filter(|d| d.is_finite() && *d > 0.0)
            .map(|d| Instant::now() + Duration::from_secs_f64(d));

        const WASM_HOST_BRIDGE_CAPACITY: usize = 16;

        struct BridgeSink {
            tx: mpsc::SyncSender<WasmHostEvent>,
            cancel_flag: Arc<AtomicBool>,
        }
        impl EventSink for BridgeSink {
            fn on_event(&mut self, event: WasmHostEvent) {
                if self.cancel_flag.load(Ordering::Acquire) {
                    return;
                }
                let _ = self.tx.send(event);
            }
        }

        fn parse_attempt_spool(asset_ref: &str) -> Option<(String, String)> {
            let rest = asset_ref.strip_prefix("attempt:")?;
            let tail: Vec<_> = rest.rsplitn(3, '/').collect();
            if tail.len() == 3 && !tail[1].is_empty() && !tail[0].is_empty() {
                Some((tail[1].to_owned(), format!("{}-{}", tail[1], tail[0])))
            } else {
                None
            }
        }

        fn parse_sha256_artifact_hex(raw: &str) -> Option<String> {
            let trimmed = raw.trim();
            let rest = trimmed.strip_prefix("artifact:").unwrap_or(trimmed);
            let hex = rest.strip_prefix("sha256:")?;
            (hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
                .then(|| hex.to_ascii_lowercase())
        }

        fn read_bounded_regular(path: &Path, max_bytes: usize) -> std::result::Result<Vec<u8>, HostError> {
            let meta = fs::symlink_metadata(path).map_err(|e| {
                HostError::new("io_error", format!("cannot stat artifact {}: {e}", path.display()), false)
            })?;
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(HostError::invalid_input(
                    "artifact must be a regular non-symlink file",
                ));
            }
            if meta.len() > max_bytes as u64 {
                return Err(HostError::new(
                    "artifact_too_large",
                    format!("artifact exceeds {max_bytes} byte limit"),
                    false,
                ));
            }
            let mut opts = fs::OpenOptions::new();
            opts.read(true);
            let mut file = platform::durable::open_nofollow(path, &opts).map_err(|e| {
                HostError::new("io_error", format!("cannot open artifact: {e}"), false)
            })?;
            let mut buf = Vec::with_capacity(meta.len() as usize);
            std::io::Read::by_ref(&mut file)
                .take((max_bytes as u64) + 1)
                .read_to_end(&mut buf)
                .map_err(|e| HostError::new("io_error", format!("cannot read artifact: {e}"), false))?;
            if buf.len() > max_bytes {
                return Err(HostError::new(
                    "artifact_too_large",
                    format!("artifact exceeds {max_bytes} byte limit"),
                    false,
                ));
            }
            Ok(buf)
        }

        struct BridgeBackend {
            child_dispatcher: Option<Arc<dyn strassen::author::ChildDispatcher>>,
            builtin_handler: Option<Arc<dyn Fn(&str, &str) -> std::result::Result<String, String> + Send + Sync>>,
            call_interfaces: Vec<executor_api::CallInterface>,
            package_interface: Option<Value>,
            caller_entrypoint: String,
            parent_cancel: strassen::author::CancelToken,
            cancel_flag: Arc<AtomicBool>,
            deadline: Option<Instant>,
            holds_gpu: bool,
            fallback_call_index: AtomicU64,
            spool: PathBuf,
            request_id: String,
            allowed_inputs: executor_api::StagedInputs,
            max_output_bytes: usize,
            grant_artifacts: HashMap<String, strassen::author::ChildByteGrant>,
            granted_inputs: HashMap<String, GrantedBytes>,
            emitted_records: Arc<Mutex<Vec<Output>>>,
            emit_seq: AtomicU64,
        }
        impl PackageHostBackend for BridgeBackend {
            fn call(&mut self, spec: CallSpec) -> std::result::Result<CallOutput, HostError> {
                if self.cancel_flag.load(Ordering::Acquire) {
                    return Err(HostError::cancelled());
                }
                if self.deadline.is_some_and(|dl| Instant::now() >= dl) {
                    return Err(HostError::timed_out());
                }
                if spec
                    .memo_key
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|k| !k.is_empty())
                {
                    return Err(HostError::new(
                        "memo_unsupported_in_gpu_worker",
                        "call(memo_key=...) is not supported inside GPU worker .wasm execution",
                        false,
                    ));
                }
                if let Some(handler) = &self.builtin_handler {
                    let result_json = handler(&spec.target, &spec.input_json)
                        .map_err(|msg| HostError::new("call_failed", msg, false))?;
                    return Ok(CallOutput {
                        result_json,
                        artifacts: Vec::new(),
                    });
                }
                let Some(dispatcher) = self.child_dispatcher.as_ref() else {
                    return Err(HostError::new(
                        "child_dispatcher_unavailable",
                        format!("call({:?}) requires an attached Engine IPC channel", spec.target),
                        false,
                    ));
                };
                let (module, export, schema_hash) = parse_child_call_target(
                    &spec.target,
                    &self.call_interfaces,
                    self.package_interface.as_ref(),
                    &self.caller_entrypoint,
                )
                .map_err(HostError::invalid_input)?;
                let parsed: Value = serde_json::from_str(&spec.input_json).map_err(|e| {
                    HostError::invalid_input(format!("child call request must be valid JSON: {e}"))
                })?;
                let payload_json = match parsed {
                    Value::Object(mut map) => {
                        let is_envelope = map.get("payload").is_some_and(Value::is_object)
                            && map.get("models").is_some_and(Value::is_object)
                            && map
                                .keys()
                                .all(|k| matches!(k.as_str(), "payload" | "models" | "assets"));
                        if is_envelope {
                            map.insert(
                                crate::child_dispatch::SERVING_ENVELOPE_MARKER.into(),
                                Value::Bool(true),
                            );
                        }
                        serde_json::to_string(&Value::Object(map)).map_err(|e| {
                            HostError::invalid_input(format!(
                                "child call payload encode failed: {e}"
                            ))
                        })?
                    }
                    _ => {
                        return Err(HostError::invalid_input(
                            "child call request must be a JSON object",
                        ));
                    }
                };
                let gpu_permit = if self.holds_gpu {
                    dispatcher.wait_permit()
                } else {
                    None
                };
                let gpu_guard = if let Some(ref permit) = gpu_permit {
                    Some(permit.suspend_for_child_wait().map_err(|err| {
                        HostError::new("gpu_release_refused", err.to_string(), false)
                    })?)
                } else {
                    None
                };
                let call_index = dispatcher
                    .next_call_index()
                    .unwrap_or_else(|| self.fallback_call_index.fetch_add(1, Ordering::Relaxed));
                let child_cancel = self.parent_cancel.child();
                let submit_res = dispatcher
                    .submit_checked(
                        call_index,
                        &module,
                        &export,
                        schema_hash,
                        payload_json,
                        child_cancel,
                    )
                    .map_err(author_err_to_host_err);
                let outcome = match submit_res {
                    Ok(mut pending) => await_pending_child(&mut pending, &self.cancel_flag, self.deadline)
                        .map_err(author_err_to_host_err)
                        .map(|result_json| (result_json, pending.byte_grants())),
                    Err(err) => Err(err),
                };
                // Explicitly release the wait-permit guard BEFORE returning so `gpu_reacquire`
                // executes and any reacquire refusal is surfaced loudly rather than silently
                // poisoning the permanent worker (`P1-1`).
                drop(gpu_guard);
                if let Some(ref permit) = gpu_permit
                    && let Some(err) = permit.reacquire_error()
                {
                    return Err(HostError::new(
                        "gpu_reacquire_failed",
                        err.to_string(),
                        false,
                    ));
                }
                let (result_json, byte_grants) = outcome?;
                let granted = child_byte_grants_to_wasm(byte_grants.clone())
                    .map_err(|msg| HostError::new("byte_grant_failed", msg, false))?;
                for g in granted {
                    if !g.handle.is_empty() {
                        self.granted_inputs
                            .insert(format!("artifact:{}", g.handle), g.bytes.clone());
                        self.granted_inputs.insert(g.handle, g.bytes);
                    }
                }
                let mut artifacts = Vec::with_capacity(byte_grants.len());
                for grant in byte_grants {
                    let media_type = if grant.media_type.trim().is_empty() {
                        "application/octet-stream".to_owned()
                    } else {
                        grant.media_type.clone()
                    };
                    artifacts.push(ArtifactDescriptor {
                        id: grant.digest.clone(),
                        media_type,
                    });
                    if !grant.blob_id.is_empty() {
                        self.grant_artifacts
                            .insert(grant.blob_id.clone(), grant.clone());
                    }
                    if !grant.output_id.is_empty() {
                        self.grant_artifacts
                            .insert(grant.output_id.clone(), grant.clone());
                    }
                    self.grant_artifacts
                        .insert(format!("artifact:{}", grant.digest), grant.clone());
                    self.grant_artifacts.insert(grant.digest.clone(), grant);
                }
                Ok(CallOutput {
                    result_json,
                    artifacts,
                })
            }

            fn get_input(&mut self, name: &str) -> Option<ArtifactDescriptor> {
                if let Some(grant) = self.grant_artifacts.get(name) {
                    let media_type = if grant.media_type.trim().is_empty() {
                        "application/octet-stream".to_owned()
                    } else {
                        grant.media_type.clone()
                    };
                    return Some(ArtifactDescriptor {
                        id: name.to_owned(),
                        media_type,
                    });
                }
                if self.granted_inputs.contains_key(name) {
                    return Some(ArtifactDescriptor {
                        id: name.to_owned(),
                        media_type: "application/octet-stream".to_owned(),
                    });
                }
                None
            }

            fn memo_get(&mut self, _key: &str) -> std::result::Result<Option<Vec<u8>>, HostError> {
                Err(HostError::new(
                    "memo_unsupported_in_gpu_worker",
                    "memo-get is not supported inside GPU worker .wasm execution",
                    false,
                ))
            }

            fn memo_put(&mut self, _key: &str, _value: &[u8]) -> std::result::Result<(), HostError> {
                Err(HostError::new(
                    "memo_unsupported_in_gpu_worker",
                    "memo-put is not supported inside GPU worker .wasm execution",
                    false,
                ))
            }

            fn read_artifact_bytes(
                &mut self,
                artifact_id: &str,
                max_bytes: usize,
            ) -> std::result::Result<Vec<u8>, HostError> {
                if let Some(granted) = self.granted_inputs.get(artifact_id) {
                    let slice = granted.as_slice();
                    if slice.len() > max_bytes {
                        return Err(HostError::new(
                            "artifact_too_large",
                            format!("artifact exceeds {max_bytes} byte limit"),
                            false,
                        ));
                    }
                    return Ok(slice.to_vec());
                }
                if let Some(grant) = self.grant_artifacts.get(artifact_id) {
                    if let Some(shared) = &grant.bytes {
                        let slice = shared.as_slice();
                        if slice.len() > max_bytes {
                            return Err(HostError::new(
                                "artifact_too_large",
                                format!("artifact exceeds {max_bytes} byte limit"),
                                false,
                            ));
                        }
                        return Ok(slice.to_vec());
                    }
                    return read_bounded_regular(Path::new(&grant.local), max_bytes);
                }
                if let Some((_, filename)) = parse_attempt_spool(artifact_id) {
                    return read_bounded_regular(&self.spool.join(filename), max_bytes);
                }
                if let Some(hex) = parse_sha256_artifact_hex(artifact_id) {
                    let path = self.spool.join(format!("sha256-{hex}"));
                    if path.exists() {
                        return read_bounded_regular(&path, max_bytes);
                    }
                }
                Err(HostError::new(
                    "artifact_unreadable",
                    format!("artifact {artifact_id:?} bytes are unavailable in GPU worker"),
                    false,
                ))
            }

            fn emit_output(
                &mut self,
                name: &str,
                artifact_id: &str,
                media_type: &str,
            ) -> std::result::Result<String, HostError> {
                validate_output_name(name).map_err(HostError::invalid_input)?;
                let mime_clean = media_type.trim();
                if let Some(grant) = self.grant_artifacts.get(artifact_id).cloned() {
                    let effective_mime = if !mime_clean.is_empty()
                        && mime_clean != "application/octet-stream"
                    {
                        mime_clean.to_owned()
                    } else if !grant.media_type.trim().is_empty() {
                        grant.media_type.clone()
                    } else {
                        "application/octet-stream".to_owned()
                    };
                    let kind = if !grant.kind.trim().is_empty() {
                        grant.kind.clone()
                    } else {
                        validate_mime(&effective_mime).unwrap_or("file").to_owned()
                    };
                    let Some(hex) = parse_sha256_artifact_hex(&grant.digest) else {
                        return Err(HostError::new(
                            "artifact_unavailable",
                            format!("child grant digest {:?} is invalid", grant.digest),
                            false,
                        ));
                    };
                    let (size, inline_bytes_b64) = if self.spool.as_os_str().is_empty() {
                        let bytes = if let Some(shared) = &grant.bytes {
                            shared.as_slice().to_vec()
                        } else {
                            read_bounded_regular(Path::new(&grant.local), self.max_output_bytes)?
                        };
                        let sz = bytes.len() as u64;
                        let inline = if bytes.len() < executor_api::INLINE_RESULT_MAX_BYTES {
                            use base64::Engine as _;
                            Some(base64::engine::general_purpose::STANDARD.encode(&bytes))
                        } else {
                            None
                        };
                        (sz, inline)
                    } else {
                        let spool_dest = self.spool.join(format!("sha256-{hex}"));
                        if !spool_dest.exists() {
                            let bytes = if let Some(shared) = &grant.bytes {
                                shared.as_slice().to_vec()
                            } else {
                                read_bounded_regular(
                                    Path::new(&grant.local),
                                    self.max_output_bytes,
                                )?
                            };
                            write_spool_file_checked(&spool_dest, &bytes).map_err(|e| {
                                HostError::new(
                                    "io_error",
                                    format!("failed staging child output: {e}"),
                                    false,
                                )
                            })?;
                        }
                        let sz = fs::symlink_metadata(&spool_dest)
                            .map(|m| m.len())
                            .unwrap_or(grant.length);
                        (sz, None)
                    };
                    self.emitted_records
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(Output {
                            output_id: name.to_owned(),
                            asset_ref: grant.digest.clone(),
                            kind,
                            media_type: effective_mime,
                            size_bytes: Some(size),
                            inline_bytes_b64,
                            blob_id: grant.blob_id.clone(),
                        });
                    return Ok(grant.digest);
                }
                if let Some((kind, filename)) = parse_attempt_spool(artifact_id) {
                    let size_bytes = if self.spool.as_os_str().is_empty() {
                        None
                    } else {
                        let path = self.spool.join(&filename);
                        let meta = fs::symlink_metadata(&path).map_err(|e| {
                            HostError::new(
                                "artifact_unavailable",
                                format!("spool artifact {artifact_id:?} is missing: {e}"),
                                false,
                            )
                        })?;
                        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                            return Err(HostError::invalid_input(
                                "spool artifact must be a regular non-symlink file",
                            ));
                        }
                        Some(meta.len())
                    };
                    let effective_mime = if mime_clean.is_empty() {
                        "application/octet-stream".to_owned()
                    } else {
                        mime_clean.to_owned()
                    };
                    self.emitted_records
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(Output {
                            output_id: name.to_owned(),
                            asset_ref: artifact_id.to_owned(),
                            kind,
                            media_type: effective_mime,
                            size_bytes,
                            inline_bytes_b64: None,
                            blob_id: String::new(),
                        });
                    return Ok(artifact_id.to_owned());
                }
                if let Some(input_path) = self.allowed_inputs.get(artifact_id) {
                    let bytes = read_bounded_regular(input_path, self.max_output_bytes)?;
                    let effective_mime = if mime_clean.is_empty() {
                        "application/octet-stream".to_owned()
                    } else {
                        mime_clean.to_owned()
                    };
                    let kind = validate_mime(&effective_mime).unwrap_or("file").to_owned();
                    let seq = self.emit_seq.fetch_add(1, Ordering::Relaxed);
                    let filename = format!("{kind}-emit-{seq}");
                    let asset_ref = format!("attempt:{}/{kind}/emit-{seq}", self.request_id);
                    let inline_bytes_b64 = if self.spool.as_os_str().is_empty() {
                        if bytes.len() >= executor_api::INLINE_RESULT_MAX_BYTES {
                            return Err(HostError::new(
                                "spool_required",
                                format!(
                                    "emitted output {name:?} ({} bytes) exceeds inline limit without a spool directory",
                                    bytes.len()
                                ),
                                false,
                            ));
                        }
                        use base64::Engine as _;
                        Some(base64::engine::general_purpose::STANDARD.encode(&bytes))
                    } else {
                        write_spool_file_checked(&self.spool.join(&filename), &bytes).map_err(|e| {
                            HostError::new("io_error", format!("failed writing emitted output: {e}"), false)
                        })?;
                        None
                    };
                    self.emitted_records
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(Output {
                            output_id: name.to_owned(),
                            asset_ref: asset_ref.clone(),
                            kind,
                            media_type: effective_mime,
                            size_bytes: Some(bytes.len() as u64),
                            inline_bytes_b64,
                            blob_id: String::new(),
                        });
                    return Ok(asset_ref);
                }
                if let Some(hex) = parse_sha256_artifact_hex(artifact_id) {
                    let path = self.spool.join(format!("sha256-{hex}"));
                    if let Ok(meta) = fs::symlink_metadata(&path)
                        && meta.file_type().is_file()
                        && !meta.file_type().is_symlink()
                    {
                        let effective_mime = if mime_clean.is_empty() {
                            "application/octet-stream".to_owned()
                        } else {
                            mime_clean.to_owned()
                        };
                        let kind = validate_mime(&effective_mime).unwrap_or("file").to_owned();
                        let asset_ref = format!("sha256:{hex}");
                        self.emitted_records
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(Output {
                                output_id: name.to_owned(),
                                asset_ref: asset_ref.clone(),
                                kind,
                                media_type: effective_mime,
                                size_bytes: Some(meta.len()),
                                inline_bytes_b64: None,
                                blob_id: String::new(),
                            });
                        return Ok(asset_ref);
                    }
                }
                Err(HostError::new(
                    "artifact_unavailable",
                    format!(
                        "cannot emit artifact {artifact_id:?} in GPU worker: no backing spool file"
                    ),
                    false,
                ))
            }
        }

        let now = Instant::now();
        let previews_enabled = self.supports_live_previews()
            && self
                .preview_deadlines
                .get(&invoke.request_id)
                .is_some_and(|dl| *dl > now);

        let caller_entrypoint = entrypoint.clone();
        let backend_allowed_inputs = executor_api::StagedInputs::from_invoke(&invoke.inputs);
        let max_output_read_bytes = usize::try_from(if invoke.max_output_bytes > 0 {
            invoke
                .max_output_bytes
                .min(self.config.wasm_sandbox.max_output_bytes)
        } else {
            self.config.wasm_sandbox.max_output_bytes
        })
        .unwrap_or(usize::MAX);
        let emitted_records = Arc::new(Mutex::new(Vec::<Output>::new()));

        let ctx = PackageInvokeContext {
            request_id: invoke.request_id.clone(),
            entrypoint,
            request_json,
            spool: invoke.spool.clone(),
            max_output_bytes: invoke.max_output_bytes,
            allowed_inputs,
            cancel: CancelSignal::from_flag(Arc::clone(&cancel_flag)),
            timed_out: Arc::new(AtomicBool::new(false)),
            deadline,
            previews_enabled,
            on_timeout: None,
        };

        let request_id = invoke.request_id.clone();
        let child_dispatcher = self.child_dispatcher_of(&request_id);
        let wait_permit = child_dispatcher.as_ref().and_then(|d| d.wait_permit());
        let spool_for_backend = invoke.spool.clone();
        let builtin_handler = self.config.builtin_handler.clone();
        let call_interfaces = self.call_interfaces.clone();
        let package_interface = self.package_interface.clone();
        let holds_gpu = !invoke.gpus.is_empty();
        let mut io_err: Option<io::Error> = None;

        let exec_res = std::thread::scope(|scope| {
            let (tx, rx) = mpsc::sync_channel::<WasmHostEvent>(WASM_HOST_BRIDGE_CAPACITY);
            let sink = Box::new(BridgeSink {
                tx,
                cancel_flag: Arc::clone(&cancel_flag),
            });
            let backend = Box::new(BridgeBackend {
                child_dispatcher,
                builtin_handler,
                call_interfaces,
                package_interface,
                caller_entrypoint,
                parent_cancel: strassen::author::CancelToken::from_flag(Arc::clone(&cancel_flag)),
                cancel_flag: Arc::clone(&cancel_flag),
                deadline,
                holds_gpu,
                fallback_call_index: AtomicU64::new(0),
                spool: spool_for_backend,
                request_id: request_id.clone(),
                allowed_inputs: backend_allowed_inputs,
                max_output_bytes: max_output_read_bytes,
                grant_artifacts: HashMap::new(),
                granted_inputs: HashMap::new(),
                emitted_records: Arc::clone(&emitted_records),
                emit_seq: AtomicU64::new(0),
            });
            let worker = scope.spawn(move || package.invoke(ctx, sink, backend));

            while let Ok(event) = rx.recv() {
                if cancel_flag.load(Ordering::Acquire) {
                    break;
                }
                match event {
                    WasmHostEvent::Progress {
                        stage,
                        fraction,
                        detail,
                    } => {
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
                    WasmHostEvent::Log { level, msg } => {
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
                    WasmHostEvent::Preview { mime, bytes } => {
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

        // Reacquire any GPU wait permit and surface sticky `gpu_reacquire` failures before
        // returning quiescent to Engine (matching native `on_invoke`, `P1-1`).
        let reacquire_res = if holds_gpu {
            wait_permit.map_or(Ok(()), |p| p.ensure_device_ready())
        } else {
            Ok(())
        };

        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
        if let Some(err) = io_err {
            return Err(err);
        }
        if let Err(err) = reacquire_res
            && !matches!(exec_res, Err(WasmError::Cancelled))
        {
            return Ok(Frame {
                reply: "invoke".into(),
                ok: true,
                request_id: invoke.request_id,
                quiescent: false,
                poisoned: format!("gpu_reacquire_failed: {err}"),
                outcome: Some(Outcome {
                    terminal: "failed".into(),
                    origin: "runtime".into(),
                    code: "gpu_reacquire_failed".into(),
                    message: err.to_string(),
                    traceback: String::new(),
                    paused_checkpoint: None,
                }),
                metrics: Some(Metrics {
                    handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                    ..Default::default()
                }),
                ..Frame::default()
            });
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
                            paused_checkpoint: None,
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
                            paused_checkpoint: None,
                        }),
                        metrics: Some(Metrics {
                            handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                            ..Default::default()
                        }),
                        ..Frame::default()
                    });
                }
                let result_ref = match emit_result_doc(&invoke.spool, &doc_bytes) {
                    Ok(r) => r,
                    Err(err) => {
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
                                paused_checkpoint: None,
                            }),
                            metrics: Some(Metrics {
                                handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                                ..Default::default()
                            }),
                            ..Frame::default()
                        });
                    }
                };
                // Merge `emit-output` outputs alongside `write-output` outputs so `emit-output`
                // artifacts (whether backed by spool files, staged inputs, or child byte grants)
                // are never silently discarded.
                let mut merged_outputs = outcome.outputs;
                let mut claimed_refs = BTreeSet::new();
                let mut alias_seq = 0usize;
                let emitted_list = emitted_records
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                for emitted in emitted_list {
                    if let Some(existing_idx) = merged_outputs
                        .iter()
                        .position(|o| o.asset_ref == emitted.asset_ref)
                    {
                        if merged_outputs[existing_idx].output_id == emitted.output_id {
                            claimed_refs.insert(emitted.asset_ref);
                        } else if claimed_refs.insert(emitted.asset_ref.clone()) {
                            merged_outputs[existing_idx].output_id = emitted.output_id;
                            if !emitted.media_type.is_empty() {
                                merged_outputs[existing_idx].media_type = emitted.media_type;
                            }
                        } else if let Some((kind, src_name)) =
                            parse_attempt_spool(&emitted.asset_ref)
                        {
                            let alias_name = format!("{kind}-alias-{alias_seq}");
                            let alias_ref =
                                format!("attempt:{}/{kind}/alias-{alias_seq}", invoke.request_id);
                            alias_seq += 1;
                            if invoke.spool.as_os_str().is_empty()
                                || merged_outputs[existing_idx].inline_bytes_b64.is_some()
                            {
                                let size_bytes = merged_outputs[existing_idx]
                                    .size_bytes
                                    .or(emitted.size_bytes);
                                let inline_bytes_b64 = merged_outputs[existing_idx]
                                    .inline_bytes_b64
                                    .clone()
                                    .or(emitted.inline_bytes_b64);
                                let blob_id = if !merged_outputs[existing_idx].blob_id.is_empty() {
                                    merged_outputs[existing_idx].blob_id.clone()
                                } else {
                                    emitted.blob_id
                                };
                                merged_outputs.push(Output {
                                    output_id: emitted.output_id,
                                    asset_ref: alias_ref,
                                    kind,
                                    media_type: emitted.media_type,
                                    size_bytes,
                                    inline_bytes_b64,
                                    blob_id,
                                });
                            } else {
                                let bytes = read_bounded_regular(
                                    &invoke.spool.join(&src_name),
                                    max_output_read_bytes,
                                )
                                .map_err(|e| io::Error::other(e.message))?;
                                write_spool_file_checked(&invoke.spool.join(&alias_name), &bytes)?;
                                merged_outputs.push(Output {
                                    output_id: emitted.output_id,
                                    asset_ref: alias_ref,
                                    kind,
                                    media_type: emitted.media_type,
                                    size_bytes: Some(bytes.len() as u64),
                                    inline_bytes_b64: None,
                                    blob_id: String::new(),
                                });
                            }
                        } else {
                            merged_outputs.push(emitted);
                        }
                    } else {
                        claimed_refs.insert(emitted.asset_ref.clone());
                        merged_outputs.push(emitted);
                    }
                }
                Ok(Frame {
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
                        paused_checkpoint: None,
                    }),
                    result_ref: Some(result_ref),
                    outputs: merged_outputs,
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
                    | WasmError::TimedOut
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
                        paused_checkpoint: None,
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

    fn on_cancel(&mut self, request_id: &str) {
        mark_cancelled(&self.cancelled_ids, request_id);
        self.yield_registry.cancel(request_id);
        self.on_cancel_cleanup(request_id);
    }

    /// Remove any queued preparation/preview state for `request_id` WITHOUT mutating
    /// `self.cancelled_ids` (used by `serve_stream_split` after the reader thread has already
    /// set the live cancel flag, so a Cancel arriving mid-invoke never re-inserts a stale flag
    /// after `on_invoke` has cleared it).
    fn on_cancel_cleanup(&mut self, request_id: &str) {
        {
            let mut prep = self.prepared.lock().unwrap_or_else(|e| e.into_inner());
            prep.apps.remove(request_id);
            prep.quantize.remove(request_id);
            prep.wasm.remove(request_id);
            prep.project_scopes.remove(request_id);
        }
        self.requested_attention_pins.remove(request_id);
        self.preview_deadlines.remove(request_id);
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
        let mut seen_caches: std::collections::HashSet<usize> = std::collections::HashSet::new();
        self.constructions
            .values()
            .filter(|c| {
                c.warm_runner.residency() == Some(WarmResidency::HostRam)
                    && seen_caches.insert(Arc::as_ptr(&c.warm_runner) as usize)
            })
            .map(LoadedConstruction::estimated_host_ram_bytes)
            .fold(0u64, u64::saturating_add)
    }

    /// Enforce the safe host-RAM budget across all `WarmResidency::HostRam` constructions by
    /// evicting least-recently-used host-RAM runners until total retained bytes fit within budget.
    fn enforce_host_ram_budget(&mut self) -> usize {
        self.enforce_host_ram_budget_excluding(None)
    }

    /// Same as [`Self::enforce_host_ram_budget`], while protecting `exclude` (e.g. the incoming
    /// construction about to be invoked) from eviction.
    fn enforce_host_ram_budget_excluding(&mut self, exclude: Option<&str>) -> usize {
        let budget = self.effective_host_ram_budget_bytes();
        let exclude_cache_ptr = exclude
            .and_then(|ex| self.constructions.get(ex))
            .map(|c| Arc::as_ptr(&c.warm_runner) as usize);
        let mut seen_caches: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut host_entries: Vec<(u64, String, u64, usize)> = self
            .constructions
            .iter()
            .filter(|(_, c)| {
                c.warm_runner.residency() == Some(WarmResidency::HostRam)
                    && seen_caches.insert(Arc::as_ptr(&c.warm_runner) as usize)
            })
            .map(|(name, c)| {
                (
                    c.warm_runner.last_used_seq().unwrap_or(0),
                    name.clone(),
                    c.estimated_host_ram_bytes(),
                    Arc::as_ptr(&c.warm_runner) as usize,
                )
            })
            .collect();
        host_entries.sort_by_key(|(seq, _, _, _)| *seq);

        let mut retained: u64 = host_entries
            .iter()
            .map(|(_, _, bytes, _)| *bytes)
            .fold(0u64, u64::saturating_add);
        let reclaim_device_idle = !self.has_active_gpu_construction();
        let session_devs = parse_all_cuda_devices(&self.devices);
        let mut evicted = 0usize;
        for (_, name, bytes, cache_ptr) in host_entries {
            if retained <= budget {
                break;
            }
            if exclude.is_some_and(|keep| keep == name.as_str())
                || exclude_cache_ptr.is_some_and(|ptr| ptr == cache_ptr)
            {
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

    /// Release ephemeral request-scoped scratch/buffers when an `Invoke` settles as `failed` or
    /// `canceled` while preserving warm cached model weights and pinned host weight slabs as
    /// reclaimable cache (Owner decision 2026-12-21, tracker master `2eb14e403`).
    fn settle_invoke(&mut self, frame: &Frame, construction: &str, active_devices: &[i32]) {
        if !invoke_settled_failed_or_cancelled(frame) {
            return;
        }
        #[cfg(any(feature = "cuda", feature = "metal"))]
        let poisoned = self.is_cuda_poisoned();
        #[cfg(any(feature = "cuda", feature = "metal"))]
        if !poisoned
            && let Some(loaded) = self.constructions.get(construction)
        {
            let _ = loaded.warm_runner.with_runner_mut(WarmRunner::release_scratch);
        }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        let _ = construction;
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        if !poisoned {
            for &dev in active_devices {
                let _ = crate::gpu_residency::trim_gpu_fast(dev);
            }
            if !active_devices.is_empty() {
                self.sync_vram_authority_for_devices(active_devices);
            }
        }
        #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
        let _ = active_devices;
    }

    /// The architecture of the first card, or the one that was asked for. `None` if no card answers.
    fn live_arch(&self) -> Option<SmArch> {
        if self.config.target_arch_explicit {
            return Some(self.config.target_arch);
        }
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
    }

    /// Single-authority pre-invoke VRAM relief: delegates Strassen weight/scratch reclamation to
    /// `varena::GpuMemoryManager::ensure_free_vram` (exact aligned shortfall, Rungs 1–4, zero
    /// manual sibling loops), falling back to external/non-varena caches (idle Ulysses follower
    /// cache) ONLY if live free VRAM remains short.
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    fn relieve_vram_pressure_for_invoke(
        &mut self,
        incoming_name: &str,
        devs: &[i32],
        regime: varena::ExecutionRegime,
        admitted_activation_bytes: u64,
    ) -> varena::Result<()> {
        let Some(&dev) = devs.first() else {
            return Ok(());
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
            return Ok(());
        };
        if incoming.warm_runner.is_leased() {
            // Concurrent request joining an already-active shared `WorkerLlmHost`: weights are
            // already resident and protected by the shared `LiveExecBackend` budget.
            return Ok(());
        }
        let profile = incoming.regime_weight_profile();
        let weight_bytes = incoming.estimated_gpu_weight_bytes();
        let incoming_already_on_gpu =
            incoming.warm_runner.residency() == Some(WarmResidency::Gpu);
        let incoming_engines = incoming
            .warm_runner
            .with_runner(WarmRunner::engines)
            .unwrap_or_default();
        let incoming_live_resident = incoming
            .warm_runner
            .with_runner(|r| r.resident_weight_vram_bytes(dev))
            .unwrap_or(0);
        let incoming_on_cuda = incoming_engines
            .iter()
            .any(|e| e.device_ordinal() == dev && e.is_cuda());
        let incoming_resident_weight_bytes = if incoming_already_on_gpu
            && (incoming_live_resident > 0 || incoming_on_cuda)
        {
            incoming_live_resident
        } else if incoming_already_on_gpu {
            weight_bytes
        } else {
            0
        };
        let active_required = regime_required_free_vram_bytes(
            profile,
            regime,
            admitted_activation_bytes,
            incoming_resident_weight_bytes,
            incoming_already_on_gpu,
            total_vram,
        );
        tracing::debug!(
            construction = %incoming_name,
            device = dev,
            regime = execution_regime_name(regime),
            active_required_mib = active_required >> 20,
            "varena regime-derived pre-invoke VRAM relief target"
        );
        let mut incoming_owner_ids_by_dev: Vec<(i32, u64)> = Vec::new();
        for eng in &incoming_engines {
            let d = eng.device_ordinal();
            if devs.contains(&d)
                && let Some(oid) = eng.varena_owner_id()
                && !incoming_owner_ids_by_dev.contains(&(d, oid))
            {
                incoming_owner_ids_by_dev.push((d, oid));
            }
        }
        for &d in devs {
            let owners: Vec<u64> = incoming_owner_ids_by_dev.iter().filter(|&&(on, _)| on == d).map(|&(_, owner)| owner).collect();
            if let Some(mgr) = varena::GpuMemoryManager::get(d) {
                mgr.run_begins(&owners);
            }
        }
        let relieved = run_pre_invoke_vram_relief(
            live_free,
            active_required,
            &query_free,
            |req| {
                let _owner_protects: Vec<varena::ReclaimProtectGuard> = incoming_owner_ids_by_dev
                    .iter()
                    .filter_map(|&(d, oid)| {
                        varena::GpuMemoryManager::get(d).map(|mgr| {
                            mgr.protect_reclaim(varena::ReclaimProtect::NONE.with_hook_owner(oid))
                        })
                    })
                    .collect();
                crate::gpu_residency::try_ensure_free_vram_across_devices_with(
                    devs,
                    req,
                    crate::gpu_residency::try_ensure_free_vram,
                )
            },
            || {},
        )?;
        if relieved {
            self.enforce_host_ram_budget_excluding(Some(incoming_name));
            self.sync_vram_authority_for_devices(devs);
            tracing::info!(
                construction = %incoming_name,
                device = dev,
                free_final_mib = query_free().unwrap_or(0) >> 20,
                required_mib = active_required >> 20,
                "completed pre-invoke VRAM pressure relief"
            );
        }
        Ok(())
    }

    fn on_release(&mut self, constructions: &[String]) {
        if !constructions.is_empty() {
            self.worker_state.clear_all_nccl_workspaces();
        }
        let session_devs: Vec<i32> = if self.devices.trim().is_empty() {
            Vec::new()
        } else {
            parse_all_cuda_devices(&self.devices)
        };
        #[cfg(feature = "cuda")]
        let gpu_free_mib: Vec<_> = session_devs.iter().map(|&dev| varena::query_nvml_free_bytes(dev).map(|free| free >> 20)).collect();
        #[cfg(not(feature = "cuda"))]
        let gpu_free_mib = Vec::<Option<u64>>::new();
        tracing::info!(?constructions, ?gpu_free_mib, "releasing loaded models: Engine asked");
        for name in constructions {
            self.worker_state.release_construction_leases(name);
            self.places
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(name);
            if let Some(loaded) = self.constructions.remove(name) {
                let still_shared = self
                    .constructions
                    .values()
                    .any(|other| Arc::ptr_eq(&other.warm_runner, &loaded.warm_runner));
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
                if !still_shared {
                    let reclaim_device_idle = !self.has_active_gpu_construction();
                    loaded.clear_warm_runner(reclaim_device_idle);
                }
                drop(loaded);
            }
            self.weightless_constructions.remove(name);
            self.wasm_constructions.remove(name);
            self.wasm_construction_use_seq.remove(name);
            self.prepared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain_excluding_construction(name);
        }
        #[cfg(any(feature = "cuda", feature = "metal"))]
        if !self.is_cuda_poisoned() {
            if !self.has_active_gpu_construction() {
                for &dev in &session_devs {
                    reclaim_gpu_idle(dev);
                }
            } else {
                for &dev in &session_devs {
                    let _ = crate::gpu_residency::reclaim_pending_persistent_vram(dev);
                }
            }
        }
        // The allocator would keep what was freed until something allocates again, and an idle worker doesn't (cr-514).
        platform::heap::give_back();
    }

    fn on_map(&mut self, map: executor_api::Map) -> Frame {
        if let Some(frame) = self.poisoned_command_refusal("map", map.request_id.clone()) {
            return frame;
        }
        if self.weightless_constructions.contains_key(&map.construction)
            || self.wasm_constructions.contains_key(&map.construction)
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
        let target_warm_runner = self
            .constructions
            .get(&map.construction)
            .map(|c| Arc::clone(&c.warm_runner));
        let any_other_gpu = self.constructions.iter().any(|(name, c)| {
            name != &map.construction
                && target_warm_runner
                    .as_ref()
                    .is_none_or(|tw| !Arc::ptr_eq(&c.warm_runner, tw))
                && c.warm_runner.residency() == Some(WarmResidency::Gpu)
        });
        let loaded = self
            .constructions
            .get_mut(&map.construction)
            .expect("construction presence checked above");
        let evicted_dev = match map.level {
            Level::Ram => {
                // Owner decision (2026-12-10 & 2026-12-12): demote this construction's GPU scratch
                // AND weights immediately while keeping its host-RAM copies within the safe host-RAM
                // budget — leaving sibling `Level::Gpu` constructions' resident VRAM pages
                // untouched. Non-VMM runners (`BiRefNet`, `FaceIdentity`) drop to
                // `Cold` so non-VMM GPU weights never leak across `Map(Level::Ram)`. Run
                // device-wide `reclaim_idle` only when no sibling construction (in this lane or
                // any sibling daemon lane) remains at `Level::Gpu` or active on this GPU.
                let outcome = loaded.demote_warm_runner_to_ram(!any_other_gpu);
                tracing::info!(construction = %map.construction, ?outcome, "moving a loaded model off the GPU: Engine asked for it in RAM");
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
                                let dev = ctx.gpu_id();
                                let resident = c
                                    .warm_runner
                                    .with_runner(|r| r.resident_weight_vram_bytes(dev))
                                    .unwrap_or(0);
                                if resident > 0 {
                                    resident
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
                    self.vram_authority
                        .device_contexts()
                        .into_iter()
                        .map(|ctx| ctx.gpu_id())
                        .collect()
                } else {
                    session_devs.clone()
                };
                for dev in candidate_devs {
                    if self
                        .vram_authority
                        .device(dev)
                        .is_none_or(|ctx| ctx.snapshot().gpu_model_count == 0)
                    {
                        reclaim_gpu_idle(dev);
                    }
                }
            }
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
        let _yield_guard = ActiveYieldGuard::register(
            Arc::clone(&self.yield_registry),
            &request_id,
            invoke.attempt_id,
        );
        let _invoke_lease_guard = self
            .worker_state
            .acquire_invoke_leases(&request_id, &invoke.store_leases);
        let telemetry_scope = strassen::telemetry::enter_scope();
        #[cfg(feature = "cuda")]
        let varena_before = snapshot_varena_device_stats(&self.devices);
        let t_obs = Instant::now();

        let mut res = self
            .execute_invoke(invoke, ConcurrencyMode::Exclusive, InvokeSink::Sync(writer))
            .map(|opt| opt.expect("Exclusive execute_invoke always returns a Frame"));
        self.preview_deadlines.remove(&request_id);
        drop(_yield_guard);
        if let Ok(ref mut frame) = res {
            self.settle_invoke(frame, &construction, &active_devices);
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
            if let Some((vt, pinned_up)) = self
                .constructions
                .get(&construction)
                .and_then(|c| {
                    c.warm_runner.with_runner_mut(|r| {
                        crate::warm_cache::WarmCacheValue::take_vram_telemetry(r, &request_id)
                    })
                })
                .flatten()
            {
                let vram_obs = json!({
                    "name": "kernel.vram",
                    "value": format!(
                        "peak_mib={:.1} end_mib={:.1} pinned_mib={:.1} uploaded_mib={:.1} cap_mib={} src={} interval_ms={}",
                        vt.peak_vram_bytes as f64 / (1024.0 * 1024.0),
                        vt.end_residency_bytes as f64 / (1024.0 * 1024.0),
                        vt.end_resident_pinned_bytes as f64 / (1024.0 * 1024.0),
                        pinned_up.unwrap_or(0) as f64 / (1024.0 * 1024.0),
                        vt.vram_cap_bytes
                            .map(|b| format!("{:.1}", b as f64 / (1024.0 * 1024.0)))
                            .unwrap_or_else(|| "uncapped".into()),
                        vt.sample_source,
                        vt.sampling_interval_ms,
                    ),
                    "fields": {
                        "component": family_label,
                        "peak_used_bytes": vt.peak_vram_bytes,
                        "peak_plan_vram_bytes": vt.peak_plan_vram_bytes,
                        "end_used_bytes": vt.end_residency_bytes,
                        "total_vram_bytes": vt.total_vram_bytes,
                        "end_resident_pinned_bytes": vt.end_resident_pinned_bytes,
                        "pinned_uploaded_last_run_bytes": pinned_up,
                        "vram_cap_bytes": vt.vram_cap_bytes,
                        "sampling_source": vt.sample_source,
                        "sampling_interval_ms": vt.sampling_interval_ms,
                        "sample_count": vt.sample_count,
                    }
                });
                match &mut frame.observations {
                    Value::Array(arr) => arr.push(vram_obs),
                    _ => frame.observations = Value::Array(vec![vram_obs]),
                }
            }
        }
        res
    }

    /// Unified invoke pipeline serving both [`ConcurrencyMode::Exclusive`] (synchronous on the
    /// IPC thread) and [`ConcurrencyMode::Multiplexed`] (spawned cooperatively atop a shared
    /// worker instance) with zero duplicated admission, binding, or execution logic (`cl-1499`).
    fn execute_invoke<W: Write + Send>(
        &mut self,
        invoke: executor_api::Invoke,
        mode: ConcurrencyMode,
        mut sink: InvokeSink<'_, W>,
    ) -> io::Result<Option<Frame>> {
        let req_id = invoke.request_id.clone();
        let (worker_state, answering, places) = (Arc::clone(&self.worker_state), Arc::clone(&self.active_llm_tasks), self.places.clone());
        let report_dev = first_device_ordinal(&self.devices).unwrap_or(0);
        let resume_state = self.resume_state.take();
        let finish_frame = |sink: &mut InvokeSink<'_, W>, mut frame: Frame| -> io::Result<Option<Frame>> {
            if frame.request_id.is_empty() && !req_id.is_empty() {
                frame.request_id = req_id.clone();
            }
            match sink {
                InvokeSink::Sync(_) => Ok(Some(frame)),
                InvokeSink::Async(s) => {
                    // Whoever places it again goes by what is free now.
                    if frame.needs_free_bytes.is_some() {
                        let last = *answering.0.lock().unwrap_or_else(|e| e.into_inner()) == 0;
                        ActiveYieldRegistry::emit_residency_to_sink(&worker_state, report_dev, &places, s, last);
                    }
                    let mut w = FrameSinkWriter(Arc::clone(s));
                    write_frame(&mut w, &frame)?;
                    Ok(None)
                }
            }
        };
        if mode == ConcurrencyMode::Multiplexed {
            let _ = self.requested_attention_pins.remove(&req_id);
        }
        if self.is_cuda_poisoned() {
            let devs = self.session_devices();
            let reason = self
                .worker_state
                .cuda_poisoned_reason_for(&devs)
                .unwrap_or_else(|| {
                    "CUDA context poisoned by a prior sticky fatal driver fault".into()
                });
            return finish_frame(
                &mut sink,
                Frame {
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
                        paused_checkpoint: None,
                    }),
                    ..Frame::default()
                },
            );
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
        let is_wasm_construction = self.wasm_constructions.contains_key(&invoke.construction);
        let target_family: Option<&str> = if is_wasm_construction || is_quantize {
            None
        } else {
            self.constructions
                .get(&invoke.construction)
                .map(|c| c.family())
        };
        let target_label = if is_wasm_construction {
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
                return finish_frame(
                    &mut sink,
                    Frame {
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
                            paused_checkpoint: None,
                        }),
                        metrics: Some(Metrics {
                            handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                            ..Default::default()
                        }),
                        ..Frame::default()
                    },
                );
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
            return finish_frame(
                &mut sink,
                Frame {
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
                        paused_checkpoint: None,
                    }),
                    ..Frame::default()
                },
            );
        }
        self.apply_invoke_display_limit(&invoke.display_limit, &target_devs);
        if let Some(package) = self.wasm_package_for_construction(&invoke.construction) {
            let InvokeSink::Sync(writer) = sink else {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return finish_frame(
                    &mut sink,
                    refusal(
                        "invoke",
                        "invalid_request",
                        "multiplexed invoke is unsupported for wasm packages",
                    ),
                );
            };
            return self.on_invoke_wasm(package, invoke, writer).map(Some);
        }
        if self.active_wasm_sha256.is_some()
            && !self.constructions.contains_key(&invoke.construction)
            && !self.weightless_constructions.contains_key(&invoke.construction)
        {
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            return finish_frame(
                &mut sink,
                refusal(
                    "invoke",
                    "unknown_construction",
                    &format!("construction {:?} is not loaded", invoke.construction),
                ),
            );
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
            return finish_frame(&mut sink, cancelled_invoke_frame(&invoke.request_id, t0));
        }

        if invoke.entrypoint == api::interface::RECIPES || prepared_quantize.is_some() {
            let InvokeSink::Sync(writer) = sink else {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return finish_frame(
                    &mut sink,
                    refusal(
                        "invoke",
                        "invalid_request",
                        "multiplexed invoke is unsupported for quantize",
                    ),
                );
            };
            if !self.constructions.contains_key(&invoke.construction)
                && !self.weightless_constructions.contains_key(&invoke.construction)
            {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return Ok(Some(refusal(
                    "invoke",
                    "unknown_construction",
                    &format!("construction {:?} is not loaded", invoke.construction),
                )));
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
                return Ok(Some(refusal(
                    "invoke",
                    "invalid_request",
                    "quantize invoke arrived without a matching prepare_request",
                )));
            };
            let Some(source_ref) = invoke
                .sources
                .get("source")
                .or_else(|| invoke.sources.values().next())
                .map(String::as_str)
                .filter(|s| !s.is_empty())
            else {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return Ok(Some(refusal(
                    "invoke",
                    "invalid_request",
                    "quantize invoke is missing a `source` weights checkpoint",
                )));
            };
            let max_new_bytes = invoke
                .weights
                .get(&prep.req.lane)
                .copied()
                .unwrap_or(u64::MAX);
            let (source_store, output_store) =
                quantize_store_paths(&self.config, invoke.store.as_deref());
            let quant_res = quantize::execute(
                &invoke.request_id,
                &prep.req,
                construction_iface.as_ref(),
                source_ref,
                source_store,
                output_store,
                invoke.tensorfs.as_ref(),
                max_new_bytes,
                Arc::clone(&prep.cancelled),
                writer,
            );
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            let out = match quant_res {
                Ok(out) => out,
                Err(detail) => {
                    return Ok(Some(Frame {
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
                            paused_checkpoint: None,
                        }),
                        metrics: Some(Metrics {
                            handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                            ..Default::default()
                        }),
                        ..Frame::default()
                    }));
                }
            };
            if out.cancelled {
                return Ok(Some(cancelled_invoke_frame(&invoke.request_id, t0)));
            }
            let item = CheckpointItem {
                output: out.lane.clone(),
                model_id: "local/quantized".into(),
                revision: out.tree_id.clone(),
                tag: String::new(),
                variant: String::new(),
            };
            if let Err(detail) = self.send_checkpoint_item(writer, &invoke.request_id, &item) {
                return Ok(Some(Frame {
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
                        paused_checkpoint: None,
                    }),
                    metrics: Some(Metrics {
                        handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                        ..Default::default()
                    }),
                    ..Frame::default()
                }));
            }
            let res = (|| -> io::Result<(ResultRef, Vec<Output>)> {
                let doc = serde_json::to_vec(&json!(format!("local/quantized@{}", out.tree_id)))
                    .map_err(io::Error::other)?;
                let result_ref = emit_result_doc(&invoke.spool, &doc)?;
                Ok((result_ref, Vec::new()))
            })();
            return Ok(Some(finalize_spool_result(res, &invoke, 0, false, t0)));
        }

        // Weightless CPU-only `#[entrypoint]` package invoke (e.g. multi-child workflow packages
        // executing on CPU while dispatching typed GPU children through `Engine::calls`).
        if !self.constructions.contains_key(&invoke.construction)
            && let Some(wl) = self.weightless_constructions.get(&invoke.construction)
            && let Some(ref pkg_id) = wl.entrypoint_package
        {
            let InvokeSink::Sync(writer) = sink else {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return finish_frame(
                    &mut sink,
                    refusal(
                        "invoke",
                        "invalid_request",
                        "multiplexed invoke is unsupported for weightless packages",
                    ),
                );
            };
            let mut prepared_app = match prepared_app {
                Some(p) if p.construction == invoke.construction => p,
                Some(p) => {
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    return Ok(Some(refusal(
                        "invoke",
                        "invalid_request",
                        &format!(
                            "invoke construction {:?} does not match prepare_request construction {:?}",
                            invoke.construction, p.construction
                        ),
                    )));
                }
                None => {
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    return Ok(Some(refusal(
                        "invoke",
                        "invalid_request",
                        "invoke without prepare_request",
                    )));
                }
            };
            let cancel_flag = Arc::clone(&prepared_app.cancelled);
            let _cancel_flag_guard = CancelFlagGuard::new(
                Arc::clone(&self.cancelled_ids),
                invoke.request_id.clone(),
            );
            let output_schema = Self::resolve_output_schema_for(
                wl.package_interface
                    .as_ref()
                    .or(self.package_interface.as_ref()),
                &invoke.entrypoint,
            );
            let pkg_id = pkg_id.clone();
            if let Err(err) = self.plugin_host.resolve_prepared_inputs(
                &pkg_id,
                &mut prepared_app.call,
                &invoke.inputs,
            ) {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return match err {
                    ResolvePreparedError::NotStaged(staged_err) => Ok(Some(
                        input_not_staged_invoke_frame(invoke.request_id, &staged_err, t0),
                    )),
                    ResolvePreparedError::TypeMismatch(detail) => {
                        Ok(Some(refusal("invoke", "invalid_request", &detail)))
                    }
                };
            }
            let (plugin_call, mut adjustments) = (prepared_app.call, prepared_app.adjustments);
            let work_base = invoke.scratch.as_deref().unwrap_or(invoke.spool.as_path());
            let policies = RunPolicies {
                device: 0,
                vram_budget_bytes: 0,
                vram_cap_bytes: None,
                sidecar_path: PathBuf::new(),
                profile: plugin_call.profile,
                attention_backend: plugin_call.attention_backend,
                quant_policy: strassen::adapter::QuantPolicy::auto(),
            };
            let mut run_ctx = RunCtx::new(
                &invoke.request_id,
                Arc::clone(&cancel_flag),
                writer,
                policies,
            )
            .with_scratch_base(work_base);
            if let Some(dispatcher) = self.child_dispatcher_of(&invoke.request_id) {
                // Weightless packages run deviceless (`degree == 0`, 0 GPU lease): wrap the
                // dispatcher to suppress `wait_permit()` so `spawn_via_dispatcher` cannot fall
                // back to `IpcGpuReleasePermit` and emit spurious `gpu-0` `ResidencyReport` /
                // `gpu_release` (`no_grant_held`) IPC round-trips.
                run_ctx = run_ctx.with_child_dispatcher(Arc::new(
                    crate::child_dispatch::WeightlessChildDispatcher(dispatcher),
                ));
            }
            let app_res = self
                .plugin_host
                .execute_weightless(
                    &pkg_id,
                    plugin_call,
                    &invoke.inputs,
                    Some(&invoke.spool),
                    &mut run_ctx,
                )
                .map_err(map_strassen_invoke_err);
            adjustments.extend(run_ctx.take_warnings());
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            let app_out = match app_res {
                Ok(out) => out,
                Err(err) => {
                    return invoke_error_to_frame(err, invoke.request_id, &pkg_id, 0, 0, t0)
                        .map(Some);
                }
            };
            if app_out.is_cancelled() {
                return Ok(Some(cancelled_invoke_frame(&invoke.request_id, t0)));
            }
            return Ok(Some(attach_frame_adjustments(
                finalize_spool_result(
                    write_plugin_spool_outputs(&invoke, &output_schema, &pkg_id, &app_out),
                    &invoke,
                    0,
                    false,
                    t0,
                ),
                &adjustments,
            )));
        }

        if !self.constructions.contains_key(&invoke.construction) {
            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
            return finish_frame(
                &mut sink,
                refusal(
                    "invoke",
                    "unknown_construction",
                    &format!("construction {:?} is not loaded", invoke.construction),
                ),
            );
        }

        // RT-6 (`cr-378`): every package `Invoke` must match a prior `PrepareRequest` for
        // the same `request_id` and `construction`; never synthesize an empty `{}` request.
        let mut prepared_app = match prepared_app {
            Some(p) if p.construction == invoke.construction => p,
            Some(p) => {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return finish_frame(
                    &mut sink,
                    refusal(
                        "invoke",
                        "invalid_request",
                        &format!(
                            "invoke construction {:?} does not match prepare_request construction {:?}",
                            invoke.construction, p.construction
                        ),
                    ),
                );
            }
            None => {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                return finish_frame(
                    &mut sink,
                    refusal("invoke", "invalid_request", "invoke without prepare_request"),
                );
            }
        };

        let cancel_flag = Arc::clone(&prepared_app.cancelled);

        // Resolve staged inputs BEFORE VRAM pressure planning so family-specific geometry
        // estimators can probe actual reference dimensions instead of falling back to output
        // dimension upper bounds.
        {
            let plugin_id = prepared_app.call.plugin_id;
            if let Err(err) = self.plugin_host.resolve_prepared_inputs(
                plugin_id,
                &mut prepared_app.call,
                &invoke.inputs,
            ) {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                let frame = match err {
                    ResolvePreparedError::NotStaged(staged_err) => {
                        input_not_staged_invoke_frame(invoke.request_id, &staged_err, t0)
                    }
                    ResolvePreparedError::TypeMismatch(detail) => {
                        refusal("invoke", "invalid_request", &detail)
                    }
                };
                return finish_frame(&mut sink, frame);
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
                return finish_frame(
                    &mut sink,
                    refusal(
                        "invoke",
                        "stale_worker_incarnation",
                        &format!(
                            "stale worker_incarnation {} (worker is at incarnation {current_inc})",
                            invoke.worker_incarnation
                        ),
                    ),
                );
            }
            self.worker_state
                .set_worker_incarnation(invoke.worker_incarnation);
        }
        varena::global_pinned_host_budget().owe(0, 0);
        if let Some(credit_bytes) = invoke.host_ram_credit_bytes {
            self.worker_state.set_host_ram_credit_bytes(credit_bytes);
            self.vram_authority
                .set_host_ram_budget_bytes(self.effective_host_ram_budget_bytes());
            if mode == ConcurrencyMode::Exclusive {
                // Explicit zero credit trims ALL retained host-RAM runners (including incoming)
                // so a warm worker cannot keep a prior non-zero host ceiling under zero grant (`S2`).
                let exclude = (credit_bytes > 0).then_some(invoke.construction.as_str());
                self.enforce_host_ram_budget_excluding(exclude);
            }
        }

        let (active_comm_key, active_comm_gen, active_pg, resume_checkpoint_bytes) =
            if mode == ConcurrencyMode::Exclusive {
                if let Some(ref boot) = invoke.nccl_bootstrap {
                    let comm_id = boot.effective_comm_id();
                    if !self.worker_state.has_nccl_comm(comm_id)
                        && let Err(err) = self.worker_state.init_nccl_comm_with_ranks(
                            comm_id,
                            boot.comm_generation,
                            boot.gang_gpus.clone(),
                            boot.rank as usize,
                            boot.world_size as usize,
                            boot.ordered_physical_ranks.clone(),
                            &boot.unique_id_b64,
                        )
                    {
                        let fail_evt = self.nccl_init_failed_frame(
                            "init_nccl_comm",
                            "nccl_init_failed",
                            comm_id,
                            boot.comm_generation,
                            boot.gang_gpus.clone(),
                            err.clone(),
                        );
                        if let InvokeSink::Sync(ref mut writer) = sink {
                            let _ = write_frame(&mut **writer, &fail_evt);
                        }
                        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                        return finish_frame(&mut sink, refusal("invoke", "nccl_init_failed", &err));
                    }
                }
                let comm_key = resolve_invoke_comm_key(&invoke);
                let comm_gen = invoke
                    .nccl_bootstrap
                    .as_ref()
                    .map_or(invoke.group_generation, |b| b.comm_generation);
                let pg: Option<Arc<strassen::engine::ProcessGroup>> = if comm_key != 0 {
                    let Some(pg) = self.worker_state.process_group_for(comm_key) else {
                        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                        return finish_frame(
                            &mut sink,
                            typed_invoke_refusal(
                                invoke.request_id,
                                "nccl_comm_missing",
                                format!(
                                    "Option B multi-GPU invoke references missing or poisoned NCCL comm key {comm_key}"
                                ),
                                t0,
                            ),
                        );
                    };
                    if pg.world_size() > 1 {
                        let fam = self
                            .constructions
                            .get(&invoke.construction)
                            .map(|c| c.family())
                            .unwrap_or("");
                        if !self.supports_multi_gpu_target(fam, &invoke.entrypoint, pg.world_size())
                        {
                            clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                            return finish_frame(
                                &mut sink,
                                typed_invoke_refusal(
                                    invoke.request_id,
                                    "unsupported_multi_gpu",
                                    format!(
                                        "multi-GPU Ulysses degree {} is unsupported for {fam}/{}",
                                        pg.world_size(),
                                        invoke.entrypoint
                                    ),
                                    t0,
                                ),
                            );
                        }
                    }
                    Some(pg)
                } else if target_devs.len() > 1 {
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    return finish_frame(
                        &mut sink,
                        typed_invoke_refusal(
                            invoke.request_id,
                            "nccl_bootstrap_required",
                            format!(
                                "multi-GPU invoke on devices {target_devs:?} requires Option B nccl_bootstrap or group_generation"
                            ),
                            t0,
                        ),
                    );
                } else {
                    None
                };

                // Load optional step-boundary resume checkpoint once on rank 0 BEFORE VRAM eviction
                // or kernel probing (`cr-497`); distributed followers receive it over NCCL.
                let is_follower = pg
                    .as_ref()
                    .is_some_and(|p| p.is_distributed() && p.rank() > 0)
                    || invoke
                        .nccl_bootstrap
                        .as_ref()
                        .is_some_and(|b| b.world_size > 1 && b.rank > 0);
                let resume_bytes: Option<Arc<[u8]>> = if !is_follower {
                    if invoke.resume_checkpoint {
                        match resume_state {
                            Some(state) => Some(Arc::from(state.as_slice())),
                            None => {
                                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                                return finish_frame(
                                    &mut sink,
                                    typed_invoke_refusal(
                                        invoke.request_id,
                                        "invalid_resume_checkpoint",
                                        "the state to go on from didn't come with the call".into(),
                                        t0,
                                    ),
                                );
                            }
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                (comm_key, comm_gen, pg, resume_bytes)
            } else {
                (0, 0, None, None)
            };

        // Ensure every participating GPU has its own immutable physical capacity, hardware UUID,
        // and software cap registered before live admission and VRAM reservation (`cr-415`).
        self.ensure_external_vram_donor_registered();
        for &dev in &target_devs {
            let phys_vram = self.query_device_physical_total_mem(dev).unwrap_or(0);
            let ctx = self.vram_authority.get_or_create_device(dev, phys_vram);
            record_device_uuid_on_ctx(&ctx, dev, &self.worker_state, target_devs.len() == 1);
            ctx.set_software_vram_cap(self.vram_cap_bytes);
        }

        let quant_policy = strassen::adapter::QuantPolicy::auto();
        let (effective_profile, effective_attention_backend) = (
            prepared_app.call.profile,
            prepared_app.call.attention_backend,
        );
        let effective_vram_budget = target_devs
            .iter()
            .filter_map(|&d| self.vram_authority.device(d))
            .map(|ctx| ctx.snapshot().effective_capacity_bytes)
            .filter(|&b| b > 0)
            .min()
            .unwrap_or(self.vram_budget_bytes);

        let construction_meta = |this: &Self| {
            this.constructions
                .get(&invoke.construction)
                .map(|c| {
                    (
                        c.variant_name(),
                        c.block_count(),
                        c.default_peak_vram_bytes(),
                    )
                })
                .unwrap_or_else(|| (invoke.construction.clone(), 0, 0))
        };
        let already_active_multiplexed = mode == ConcurrencyMode::Multiplexed
            && self
                .constructions
                .get(&invoke.construction)
                .is_some_and(|c| c.warm_runner.is_leased());
        let incoming_warm_runner = self
            .constructions
            .get(&invoke.construction)
            .map(|c| Arc::clone(&c.warm_runner));

        let admitted_regime_and_guard = if !target_devs.is_empty() && !already_active_multiplexed {
            let steps = prepared_app
                .call
                .features
                .get("steps")
                .and_then(Value::as_u64)
                .and_then(|s| usize::try_from(s).ok())
                .unwrap_or(1);
            let copies = AttentionCopies::of(
                effective_profile,
                effective_attention_backend,
                self.live_arch().unwrap_or(self.config.target_arch),
            );
            let admission_spec = self
                .constructions
                .get(&invoke.construction)
                .map(|c| c.live_admission_spec(prepared_app.geometry, steps, target_devs.len(), copies))
                .unwrap_or_else(|| {
                    let (peak_act, min_act) = estimate_invoke_activation_working_set(
                        prepared_app.geometry,
                        3072,
                        0,
                        target_devs.len(),
                        copies,
                        QuantLane::Bf16,
                    );
                    LiveAdmissionSpec {
                        total_weight_bytes: 0,
                        pinned_weight_bytes: 0,
                        block_vmm_bytes: Vec::new(),
                        peak_activation_bytes: peak_act,
                        min_activation_bytes: min_act,
                        steps: steps.max(1),
                    }
                });
            let mut protected = BTreeSet::from([invoke.construction.clone()]);
            if let Some(ref inc_wr) = incoming_warm_runner {
                for (name, c) in &self.constructions {
                    if Arc::ptr_eq(&c.warm_runner, inc_wr) {
                        protected.insert(name.clone());
                    }
                }
            }
            let mut decisions = Vec::with_capacity(target_devs.len());
            let mut per_gpu_floors: Vec<(i32, u64)> = Vec::with_capacity(target_devs.len());
            for &dev in &target_devs {
                let ctx = self.vram_authority.get_or_create_device(dev, 0);
                match ctx.evaluate_live_admission(&admission_spec, &protected) {
                    Ok(decision) => {
                        per_gpu_floors.push((dev, decision.min_floor_bytes));
                        decisions.push(decision);
                    }
                    Err(refusal_err) => {
                        let (variant_name, block_count, peak) = construction_meta(self);
                        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                        let (outcome, short, needs, extra_fields) = match refusal_err {
                            LiveAdmissionRefusal::UnknownDeviceCapacity { gpu_id } => (
                                runtime_outcome(
                                    "refused",
                                    "unknown_device_capacity",
                                    format!("unknown device VRAM capacity on gpu={gpu_id}"),
                                    String::new(),
                                ),
                                None,
                                None,
                                json!({
                                    "variant": variant_name,
                                    "block_count": block_count,
                                }),
                            ),
                            LiveAdmissionRefusal::InfeasibleFloor {
                                gpu_id,
                                required_bytes,
                                shortfall_bytes,
                                pinned_bytes,
                                largest_block_bytes,
                                min_activation_bytes,
                                ..
                            } => {
                                let needs = needs_free_bytes(&self.worker_state, gpu_id, shortfall_bytes);
                                let [required_bytes, available_bytes, shortfall_bytes] = refused_for(required_bytes, shortfall_bytes);
                                let short = self.short_at_admission(gpu_id, [required_bytes, available_bytes, shortfall_bytes], prepared_app.geometry);
                                let detail = format!(
                                    "infeasible minimum memory floor on gpu={gpu_id}: required {required_bytes} B > available {available_bytes} B (shortfall {shortfall_bytes} B; pinned={pinned_bytes} B, largest_block={largest_block_bytes} B, min_activation={min_activation_bytes} B)"
                                );
                                (
                                    runtime_outcome("refused", short.code(), short.in_words(), detail),
                                    Some(short),
                                    needs,
                                    json!({
                                        "variant": variant_name,
                                        "block_count": block_count,
                                        "gpu_id": gpu_id,
                                        "required_bytes": required_bytes,
                                        "available_bytes": available_bytes,
                                        "shortfall_bytes": shortfall_bytes,
                                        "pinned_bytes": pinned_bytes,
                                        "largest_block_bytes": largest_block_bytes,
                                        "min_activation_bytes": min_activation_bytes,
                                    }),
                                )
                            }
                        };
                        return finish_frame(
                            &mut sink,
                            Frame {
                                reply: "invoke".into(),
                                ok: true,
                                request_id: invoke.request_id,
                                quiescent: true,
                                outcome: Some(outcome),
                                metrics: Some(Metrics {
                                    handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                                    peak_vram_bytes: Some(peak as i64),
                                    gpu_count: Some(target_devs.len().max(1) as u32),
                                    ..Default::default()
                                }),
                                needs_free_bytes: needs,
                                short,
                                fields: extra_fields,
                                ..Frame::default()
                            },
                        );
                    }
                }
            }
            let gang_guard = match self.vram_authority.reserve_gang_floor_per_gpu(
                &per_gpu_floors,
                &invoke.request_id,
                &protected,
            ) {
                Ok(g) => g,
                Err(insuff) => {
                    let (variant_name, block_count, peak) = construction_meta(self);
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    let [required_bytes, available_bytes, shortfall_bytes] = refused_for(insuff.needed_bytes, insuff.shortfall_bytes);
                    let short = self.short_at_admission(insuff.gpu_id, [required_bytes, available_bytes, shortfall_bytes], prepared_app.geometry);
                    let detail = format!(
                        "insufficient VRAM on gpu={}: required {required_bytes} B > available {available_bytes} B (shortfall {shortfall_bytes} B)",
                        insuff.gpu_id
                    );
                    return finish_frame(
                        &mut sink,
                        Frame {
                            reply: "invoke".into(),
                            ok: true,
                            request_id: invoke.request_id,
                            quiescent: true,
                            outcome: Some(runtime_outcome("refused", short.code(), short.in_words(), detail)),
                            short: Some(short),
                            metrics: Some(Metrics {
                                handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                                peak_vram_bytes: Some(peak as i64),
                                gpu_count: Some(target_devs.len().max(1) as u32),
                                ..Default::default()
                            }),
                            needs_free_bytes: needs_free_bytes(&self.worker_state, insuff.gpu_id, insuff.shortfall_bytes),
                            fields: json!({
                                "variant": variant_name,
                                "block_count": block_count,
                                "gpu_id": insuff.gpu_id,
                                "required_bytes": required_bytes,
                                "available_bytes": available_bytes,
                                "shortfall_bytes": shortfall_bytes,
                            }),
                            ..Frame::default()
                        },
                    );
                }
            };
            let primary_decision = decisions
                .first()
                .expect("non-empty target_devs produces at least one LiveAdmissionDecision");
            let primary_regime = primary_decision.varena_regime;
            let primary_activation_bytes = primary_decision.activation_reservation_bytes();
            tracing::debug!(
                construction = %invoke.construction,
                request_id = %invoke.request_id,
                mode = ?primary_decision.residency_mode,
                regime = execution_regime_name(primary_regime),
                min_floor_mib = primary_decision.min_floor_bytes >> 20,
                activation_mib = primary_activation_bytes >> 20,
                resident_blocks = primary_decision.resident_blocks,
                stream_slots = primary_decision.ring_slots.max(1),
                "live strassen::exec + varena admission granted"
            );
            Some((
                primary_regime,
                primary_activation_bytes,
                gang_guard,
            ))
        } else {
            None
        };

        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        let gang_vram_guard =
            if let Some((
                admitted_regime,
                admitted_activation_bytes,
                gang_guard,
            )) = admitted_regime_and_guard
            {
                // A prompt no native encoder can serve is refused before idle models are evicted
                // for it (cr-445).
                if !prepared_app.call.hints.output_meta.prompt.is_empty()
                    && let Some(why) = self
                        .constructions
                        .get(&invoke.construction)
                        .and_then(|c| c.llm_te.as_ref()?.unservable.clone())
                {
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    return finish_frame(
                        &mut sink,
                        typed_invoke_refusal(
                            invoke.request_id,
                            LlmUnavailable::CODE,
                            why,
                            t0,
                        ),
                    );
                }
                if let Err(err) = self.relieve_vram_pressure_for_invoke(
                    &invoke.construction,
                    &target_devs,
                    admitted_regime,
                    admitted_activation_bytes,
                ) {
                    tracing::error!(
                        construction = %invoke.construction,
                        request_id = %invoke.request_id,
                        devices = ?target_devs,
                        error = %err,
                        "pre-invoke varena ensure_free_vram failed"
                    );
                    let (variant_name, block_count, peak) = construction_meta(self);
                    clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                    let mut frame = invoke_error_to_frame(
                        map_varena_reclaim_invoke_err(err),
                        invoke.request_id,
                        &variant_name,
                        block_count,
                        peak,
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
                    return finish_frame(&mut sink, frame);
                }
                Some(gang_guard)
            } else {
                None
            };
        #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
        let gang_vram_guard = admitted_regime_and_guard.map(|(_, _, g)| g);

        let active_model_leases: Vec<_> = target_devs
            .iter()
            .map(|&d| {
                let phys_vram = self.query_device_physical_total_mem(d).unwrap_or(0);
                let ctx = self.vram_authority.get_or_create_device(d, phys_vram);
                ctx.set_software_vram_cap(self.vram_cap_bytes);
                ctx.acquire_model_lease(&invoke.construction)
            })
            .collect();

        let loaded = self
            .constructions
            .get(&invoke.construction)
            .expect("construction presence checked above");
        let output_schema = Self::resolve_output_schema_for(
            loaded
                .package_interface
                .as_ref()
                .or(self.package_interface.as_ref()),
            &invoke.entrypoint,
        );
        let family = loaded.family();
        let variant_name = loaded.variant_name();
        let block_count = loaded.block_count();
        let verified_peak_vram = loaded.verified_peak_vram();
        let te_binding = loaded.llm_te.as_ref().map(|te| TeBinding {
            stage_memo: crate::stage_memo::StageMemoHandle(Some(Arc::new(
                crate::stage_memo::StageMemoClient::for_invoke(
                    self.worker_state.stage_memo_cache(),
                    self.stage_memo_ipc.as_ref().map(|ipc| Arc::new(ipc.of_request(&invoke.request_id))),
                    Some(invoke.spool.clone()),
                    self.stage_memo_settings,
                    crate::stage_memo::te_numerics_tag(
                        &devices,
                        &format!("{:?}", self.config.target_arch),
                    ),
                    Some(Arc::clone(&cancel_flag)),
                )
                .with_project_scope(invoke_project_scope.clone()),
            ))),
            folder: Some(invoke.scratch.as_deref().unwrap_or(&invoke.spool).to_path_buf()).filter(|dir| !dir.as_os_str().is_empty()),
            ..te.binding.clone()
        });
        let (plugin_call, adjustments, active_variant_override) = (
            prepared_app.call,
            prepared_app.adjustments,
            prepared_app.variant_name,
        );
        let effective_variant_name =
            active_variant_override.unwrap_or_else(|| variant_name.clone());
        let (device_ordinal, sidecar_path) = match probe_plugin_device(
            loaded,
            &invoke.entrypoint,
            &devices,
            self.config.target_arch,
            self.config.target_arch_explicit,
            self.config.sidecar_path.as_deref(),
        ) {
            Ok(pair) => pair,
            Err(err) => {
                clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
                let frame = invoke_error_to_frame(
                    err,
                    invoke.request_id,
                    &effective_variant_name,
                    block_count,
                    verified_peak_vram,
                    t0,
                )?;
                return finish_frame(&mut sink, frame);
            }
        };

        let authority_scope = derive_authority_scope(
            invoke_project_scope.as_deref(),
            invoke.scope_id,
            &invoke.actor,
        );
        let vram_cap_bytes = self.vram_cap_bytes;
        let invoke_display_cap = if invoke.display_limit.is_empty() {
            self.start_display_limit
                .iter()
                .copied()
                .filter(|&v| v > 0)
                .min()
        } else {
            invoke
                .display_limit
                .iter()
                .copied()
                .filter(|&v| v > 0)
                .min()
        };
        let static_vram_cap_bytes = [self.static_non_display_cap_bytes(), invoke_display_cap]
            .into_iter()
            .flatten()
            .min();
        let policies = RunPolicies {
            device: device_ordinal,
            vram_budget_bytes: effective_vram_budget,
            vram_cap_bytes,
            sidecar_path: sidecar_path.clone(),
            profile: effective_profile,
            attention_backend: effective_attention_backend,
            quant_policy: quant_policy.clone(),
        };
        let exec = PreparedPluginExecution {
            invoke,
            t0,
            family,
            variant_name,
            effective_variant_name,
            block_count,
            verified_peak_vram,
            devices,
            target_devs: target_devs.clone(),
            device_ordinal,
            effective_vram_budget,
            vram_cap_bytes,
            static_vram_cap_bytes,
            sidecar_path,
            primary_checkpoint: Arc::clone(&loaded.primary_checkpoint),
            primary_component: Some(loaded.model.component_name().to_owned()),
            owned_slots: loaded.snapshot_bound_slots(),
            store_root: loaded.store_root.clone(),
            warm_runner: Arc::clone(&loaded.warm_runner),
            plugin_host: Arc::clone(&self.plugin_host),
            plugin_call,
            adjustments,
            output_schema,
            cancel_flag: Arc::clone(&cancel_flag),
            cancelled_ids: Arc::clone(&self.cancelled_ids),
            active_fetcher: Arc::clone(&self.active_fetcher),
            worker_state: Arc::clone(&self.worker_state),
            vram_cap_controller: Arc::clone(&self.vram_cap_controller),
            authority_scope,
            policies,
            quant_policy,
            te_binding,
            active_pg,
            active_comm_key,
            active_comm_gen,
            resume_checkpoint_bytes,
            child_dispatcher: self.child_dispatcher_of(&req_id),
            mode,
        };

        match sink {
            InvokeSink::Sync(writer) => {
                let _gang_vram_guard = gang_vram_guard;
                let _active_model_leases = active_model_leases;
                let _cancel_flag_guard =
                    CancelFlagGuard::new(Arc::clone(&self.cancelled_ids), req_id.clone());
                let _model_need_cancel_guard =
                    self.active_fetcher.serving(&req_id, Some(Arc::clone(&cancel_flag)));
                let _stage_step_clock_guard = StageStepClockGuard(req_id);
                let mut frame = run_prepared_plugin_invoke(exec, writer, &mut self.paused_state);
                if frame.poisoned.is_empty()
                    && (!frame.ok
                        || !frame.quiescent
                        || frame.outcome.as_ref().is_none_or(|o| {
                            !matches!(o.terminal.as_str(), "succeeded" | "paused")
                        }))
                    && let Some(reason) = self.check_cuda_context_health(&target_devs, false)
                {
                    frame.quiescent = false;
                    frame.poisoned = reason.clone();
                    if let Some(ref mut outcome) = frame.outcome {
                        outcome.code = CUDA_CONTEXT_POISONED_CODE.into();
                    }
                }
                if !frame.poisoned.is_empty() {
                    self.poison_cuda_context_for(&target_devs, &frame.poisoned);
                }
                Ok(Some(frame))
            }
            InvokeSink::Async(async_sink) => {
                let invoke_lease_guard = self
                    .worker_state
                    .acquire_invoke_leases(&req_id, &exec.invoke.store_leases);
                let active_guard = ActiveLlmTaskGuard::enter(Arc::clone(&self.active_llm_tasks));
                let report_dev = first_device_ordinal(&self.devices).unwrap_or(0);
                let places = self.places.clone();
                let thread_name = format!(
                    "cozy-mux-inv-{}",
                    req_id.chars().take(16).collect::<String>()
                );
                let thread_req_id = req_id.clone();
                let thread_sink = Arc::clone(&async_sink);
                let worker_state = Arc::clone(&self.worker_state);
                let cancelled_ids = Arc::clone(&self.cancelled_ids);
                let serving = self.active_fetcher.serving(&req_id, None);
                let vram_cap_controller = Arc::clone(&self.vram_cap_controller);
                let vram_authority = Arc::clone(&self.vram_authority);
                let warm_runner_for_drain = Arc::clone(&exec.warm_runner);
                let sibling_warm_runners: Vec<Arc<ConstructionWarmCache>> = self
                    .constructions
                    .iter()
                    .filter(|(name, _)| *name != &exec.invoke.construction)
                    .map(|(_, c)| Arc::clone(&c.warm_runner))
                    .collect();
                let drain_devs = exec.target_devs.clone();
                let spawn_res = std::thread::Builder::new().name(thread_name).spawn(move || {
                    let held = (gang_vram_guard, active_model_leases, invoke_lease_guard, serving);
                    let _stage_step_clock_guard = StageStepClockGuard(thread_req_id.clone());
                    let _cancel_flag_guard =
                        CancelFlagGuard::new(Arc::clone(&cancelled_ids), thread_req_id);
                    let mut sink_writer = FrameSinkWriter(Arc::clone(&thread_sink));
                    // Its first output follows the load: what the model holds is reported before it.
                    let mut output = BeforeFirstWrite {
                        inner: FrameSinkWriter(Arc::clone(&thread_sink)),
                        before: Some(|| {
                            ActiveYieldRegistry::emit_residency_to_sink(
                                &worker_state,
                                report_dev,
                                &places,
                                &thread_sink,
                                false,
                            );
                        }),
                    };
                    let mut paused_state = None;
                    let frame = run_prepared_plugin_invoke(exec, &mut output, &mut paused_state);
                    // Whoever waits for the last answer to end finds its memory free to take, and nothing is asked for in an answered call's name.
                    drop(held);
                    active_guard.finish(|last| {
                        // If a live `SetVramCap` arrived while multiplexed tasks were winding down
                        // and was not yet claimed by `WorkerLlmHost`, drain it now on the last task
                        // before decrementing `active_llm_tasks` to 0 so it is never orphaned.
                        if last {
                            let target_devs = if drain_devs.is_empty() {
                                vec![report_dev]
                            } else {
                                drain_devs.clone()
                            };
                            if let Some(pending) = vram_cap_controller.take_pending() {
                                let (runner_actual, _) =
                                    warm_runner_for_drain.apply_live_vram_cap(pending.cap_bytes);
                                let mut dev_actual_max = 0u64;
                                for &dev in &target_devs {
                                    let ctx = vram_authority.get_or_create_device(dev, 0);
                                    let (dev_actual, _) =
                                        ctx.apply_software_vram_cap_and_reclaim(pending.cap_bytes);
                                    dev_actual_max = dev_actual_max.max(dev_actual);
                                }
                                #[cfg(feature = "cuda")]
                                let has_live_accounting = target_devs
                                    .iter()
                                    .any(|&dev| varena::GpuMemoryManager::get(dev).is_some());
                                #[cfg(not(feature = "cuda"))]
                                let has_live_accounting = false;
                                let actual = if has_live_accounting {
                                    dev_actual_max
                                } else {
                                    dev_actual_max.max(runner_actual)
                                };
                                vram_cap_controller.mark_applied(
                                    pending.cap_bytes,
                                    actual,
                                    pending.cap_seq,
                                );
                            }
                            // Synchronize the multiplexed LLM slot's `applied_vram_cap` and any
                            // stale sibling idle warm runners so mid-run ShrinkVram/ExpandVram
                            // consumed by `WorkerLlmHost` never leaves sibling runners behind.
                            if let Some((_, committed_cap)) = vram_cap_controller.committed_cap() {
                                warm_runner_for_drain.set_applied_vram_cap(committed_cap);
                                let mut synced_sibling = false;
                                for sibling in &sibling_warm_runners {
                                    if sibling.needs_vram_cap_sync(committed_cap) {
                                        let _ = sibling.apply_live_vram_cap(committed_cap);
                                        synced_sibling = true;
                                    }
                                }
                                if synced_sibling {
                                    for &dev in &target_devs {
                                        let ctx = vram_authority.get_or_create_device(dev, 0);
                                        ctx.set_software_vram_cap(committed_cap);
                                    }
                                }
                            }
                        }
                        // A poisoned worker's reply says so itself.
                        if frame.poisoned.is_empty() {
                            ActiveYieldRegistry::emit_residency_to_sink(
                                &worker_state,
                                report_dev,
                                &places,
                                &thread_sink,
                                last,
                            );
                        }
                        let _ = match paused_state {
                            Some(state) => send_with_state(&*thread_sink, &frame, &state),
                            None => write_frame(&mut sink_writer, &frame),
                        };
                    });
                });
                if let Err(err) = spawn_res {
                    clear_cancel_flag(&self.cancelled_ids, &req_id);
                    let mut w = FrameSinkWriter(async_sink);
                    let mut f = refusal(
                        "invoke",
                        "thread_spawn_failed",
                        &format!("failed to spawn multiplexed invoke thread: {err}"),
                    );
                    f.request_id = req_id;
                    write_frame(&mut w, &f)?;
                }
                Ok(None)
            }
        }
    }

    #[cfg(test)]
    fn resolve_output_schema(&self, entrypoint: &str) -> OutputSchema {
        Self::resolve_output_schema_for(self.package_interface.as_ref(), entrypoint)
    }

    /// Inspect a `cozy.package.interface/1` document to determine whether `entrypoint`'s
    /// declared result field is a single asset (`image`) or list (`images`).
    pub(crate) fn resolve_output_schema_for(doc: Option<&Value>, entrypoint: &str) -> OutputSchema {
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
        let start_and_ext_limit = [
            self.machine_gpu_memory_limit.filter(|&c| c > 0),
            self.external_vram_cap_bytes.filter(|&c| c > 0),
        ]
        .into_iter()
        .flatten()
        .min();
        let (cap, budget) = resolve_vram_policy(
            self.config.explicit_vram_cap_bytes,
            start_and_ext_limit,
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
        {
            self.query_device_physical_total_mem(0)
        }
        #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
        {
            None
        }
    }

}

enum InvokeSink<'a, W: Write + Send> {
    Sync(&'a mut W),
    Async(Arc<dyn FrameSink>),
}

struct PreparedPluginExecution {
    invoke: executor_api::Invoke,
    t0: Instant,
    family: &'static str,
    variant_name: String,
    effective_variant_name: String,
    block_count: usize,
    verified_peak_vram: u64,
    devices: String,
    target_devs: Vec<i32>,
    device_ordinal: i32,
    effective_vram_budget: u64,
    vram_cap_bytes: Option<u64>,
    static_vram_cap_bytes: Option<u64>,
    sidecar_path: PathBuf,
    primary_checkpoint: Arc<Checkpoint>,
    primary_component: Option<String>,
    owned_slots: Vec<OwnedBoundSlot>,
    store_root: Option<PathBuf>,
    warm_runner: Arc<ConstructionWarmCache>,
    plugin_host: Arc<crate::plugin_host::PluginHost>,
    plugin_call: crate::plugin_host::PreparedPluginCall,
    adjustments: Vec<Value>,
    output_schema: OutputSchema,
    cancel_flag: Arc<AtomicBool>,
    cancelled_ids: Arc<Mutex<BTreeMap<String, Arc<AtomicBool>>>>,
    active_fetcher: Arc<SwappableObjectFetcher>,
    worker_state: Arc<WorkerState>,
    vram_cap_controller: Arc<strassen::LiveVramCapController>,
    authority_scope: Option<String>,
    policies: RunPolicies,
    quant_policy: strassen::adapter::QuantPolicy,
    te_binding: Option<TeBinding>,
    active_pg: Option<Arc<strassen::engine::ProcessGroup>>,
    active_comm_key: u64,
    active_comm_gen: u64,
    resume_checkpoint_bytes: Option<Arc<[u8]>>,
    child_dispatcher: Option<Arc<dyn strassen::author::ChildDispatcher>>,
    mode: ConcurrencyMode,
}

fn run_prepared_plugin_invoke(
    exec: PreparedPluginExecution,
    writer: &mut (dyn Write + Send),
    paused_state: &mut Option<SharedSlabRo>,
) -> Frame {
    let PreparedPluginExecution {
        invoke,
        t0,
        family,
        variant_name,
        effective_variant_name,
        block_count,
        verified_peak_vram,
        devices,
        target_devs,
        device_ordinal,
        effective_vram_budget,
        vram_cap_bytes,
        static_vram_cap_bytes,
        sidecar_path,
        primary_checkpoint,
        primary_component,
        owned_slots,
        store_root,
        warm_runner,
        plugin_host,
        plugin_call,
        mut adjustments,
        output_schema,
        cancel_flag,
        cancelled_ids,
        active_fetcher,
        worker_state,
        vram_cap_controller,
        authority_scope,
        policies,
        quant_policy,
        te_binding,
        active_pg,
        active_comm_key,
        active_comm_gen,
        resume_checkpoint_bytes,
        child_dispatcher,
        mode,
    } = exec;

    let req_id = invoke.request_id.clone();
    let _running = RunningCall::start(&req_id);
    let unbound_slots: BTreeSet<String> = invoke.unbound.keys().cloned().collect();
    let slots_view: Vec<BoundSlot<'_>> = owned_slots.iter().map(OwnedBoundSlot::as_bound).collect();
    let binding = AppBinding {
        family,
        variant_name: &variant_name,
        primary_checkpoint,
        primary_component: primary_component.as_deref(),
        slots: slots_view,
        unbound_slots,
        invoke_unbound: &invoke.unbound,
        store_root: store_root.as_deref(),
        invoke_sources: &invoke.sources,
        invoke_strengths: &invoke.strengths,
        invoke_store: invoke.store.as_deref(),
        object_fetcher: Some(active_fetcher as Arc<dyn ObjectFetcher>),
    };
    let load_ctx = LoadCtx {
        device: device_ordinal,
        vram_budget_bytes: effective_vram_budget,
        vram_cap_bytes,
        static_vram_cap_bytes,
        sidecar_path: &sidecar_path,
        quant_policy,
        vram_cap_controller: Some(vram_cap_controller),
    };
    let work_base = invoke.scratch.as_deref().unwrap_or(invoke.spool.as_path());
    struct NcclInvokeGuard {
        worker_state: Arc<WorkerState>,
        comm_key: u64,
        comm_generation: u64,
        pg: Arc<strassen::engine::ProcessGroup>,
        invoke_lease: Option<strassen::engine::ProcessGroupInvokeGuard>,
        device: i32,
        vram_cap_bytes: Option<u64>,
        succeeded: bool,
        keep_workspaces: bool,
    }
    impl Drop for NcclInvokeGuard {
        fn drop(&mut self) {
            #[cfg(feature = "cuda")]
            const NCCL_KEEP_WORKSPACES_MIN_FREE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
            drop(self.invoke_lease.take());
            if !self.succeeded {
                let _ = self.worker_state.abort_nccl_comm_by_id(
                    self.comm_key,
                    self.comm_generation,
                    "invoke_error_or_cancel",
                );
                self.pg.clear_workspaces();
                return;
            }
            if !self.keep_workspaces {
                self.pg.clear_workspaces();
                return;
            }
            #[cfg(feature = "cuda")]
            let keep_warm = self.vram_cap_bytes.is_none()
                && varena::device_free_bytes(self.device)
                    .is_some_and(|free| free >= NCCL_KEEP_WORKSPACES_MIN_FREE_BYTES);
            #[cfg(not(feature = "cuda"))]
            let keep_warm = {
                let _ = (self.device, self.vram_cap_bytes);
                false
            };
            if !keep_warm {
                self.pg.clear_workspaces();
            }
        }
    }
    let mut nccl_guard = active_pg.as_ref().map(|pg| NcclInvokeGuard {
        worker_state: Arc::clone(&worker_state),
        comm_key: active_comm_key,
        comm_generation: active_comm_gen,
        pg: Arc::clone(pg),
        invoke_lease: Some(pg.enter_invoke()),
        device: device_ordinal,
        vram_cap_bytes,
        succeeded: false,
        keep_workspaces: false,
    });
    let mut run_ctx = RunCtx::new(&invoke.request_id, Arc::clone(&cancel_flag), writer, policies)
        .with_target_devices(&target_devs)
        .with_scratch_base(work_base)
        .with_authority_scope(authority_scope)
        .with_resume_checkpoint(resume_checkpoint_bytes)
        .with_te_binding(te_binding.as_ref());
    if let Some(ref pg) = active_pg {
        run_ctx = run_ctx.with_process_group(Arc::clone(pg));
    }
    if let Some(ref dispatcher) = child_dispatcher {
        run_ctx = run_ctx.with_child_dispatcher(Arc::clone(dispatcher));
        if let Some(permit) = dispatcher.wait_permit() {
            run_ctx = run_ctx.with_wait_permit(permit);
        }
    }
    let plugin_id = plugin_call.plugin_id;
    let app_res = plugin_host
        .execute_prepared(
            plugin_id,
            &binding,
            &warm_runner,
            plugin_call,
            &load_ctx,
            &mut run_ctx,
        )
        .map_err(map_strassen_invoke_err);
    // Reacquire any lazily-suspended GPU grant (e.g. parent returned immediately after
    // cancelling a child upon receiving its first event) before completing `invoke`.
    let reacquire_res = child_dispatcher
        .as_ref()
        .and_then(|d| d.wait_permit())
        .map_or(Ok(()), |p| p.ensure_device_ready());
    adjustments.extend(run_ctx.take_warnings());
    drop(run_ctx);
    clear_cancel_flag(&cancelled_ids, &req_id);
    let app_res = match (app_res, reacquire_res) {
        (Ok(out), Err(err)) if !out.is_cancelled() => Err(InvokeError::Categorized {
            code: "gpu_reacquire_failed",
            message: err.to_string(),
        }),
        (res, _) => res,
    };

    let app_res = app_res.and_then(|out| {
        if let AppOutputs::Paused { state: Some(state), .. } = &out {
            *paused_state = Some(seal_state(state.bytes()).map_err(|err| InvokeError::Categorized {
                code: "paused_state",
                message: err.to_string(),
            })?);
        }
        Ok(out)
    });

    let mut frame = match app_res {
        Ok(app_out) if app_out.is_cancelled() => {
            drop(nccl_guard);
            cancelled_invoke_frame(&req_id, t0)
        }
        Ok(AppOutputs::Paused {
            state,
            next_step,
            total_steps,
            peak_vram_bytes,
        }) => {
            if let Some(ref mut g) = nccl_guard {
                g.succeeded = true;
                // On `Paused` (`Resize(W -> 0)` preemption), keep the NCCL communicator intact
                // but release cached Ulysses workspaces so maximum VRAM is freed for `Interactive`
                // interactive jobs.
                g.keep_workspaces = false;
            }
            drop(nccl_guard);
            let peak = if mode == ConcurrencyMode::Multiplexed {
                peak_vram_bytes.max(verified_peak_vram)
            } else {
                peak_vram_bytes
            };
            attach_frame_adjustments(
                paused_invoke_frame(
                    &req_id,
                    state.is_some(),
                    next_step,
                    total_steps,
                    peak,
                    !devices.is_empty(),
                    t0,
                ),
                &adjustments,
            )
        }
        Ok(AppOutputs::FollowerCompleted { peak_vram_bytes }) => {
            if let Some(ref mut g) = nccl_guard {
                g.succeeded = true;
                g.keep_workspaces = true;
            }
            drop(nccl_guard);
            attach_frame_adjustments(
                Frame {
                    reply: "invoke".into(),
                    ok: true,
                    request_id: req_id.clone(),
                    quiescent: true,
                    outcome: Some(Outcome {
                        terminal: "succeeded".into(),
                        origin: String::new(),
                        code: String::new(),
                        message: String::new(),
                        traceback: String::new(),
                        paused_checkpoint: None,
                    }),
                    metrics: Some(Metrics {
                        handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                        peak_vram_bytes: Some(peak_vram_bytes as i64),
                        gpu_count: Some(u32::from(!devices.is_empty())),
                        ..Default::default()
                    }),
                    ..Frame::default()
                },
                &adjustments,
            )
        }
        Ok(app_out) => {
            if let Some(ref mut g) = nccl_guard {
                g.succeeded = true;
                g.keep_workspaces = true;
            }
            drop(nccl_guard);
            let peak_vram = if mode == ConcurrencyMode::Multiplexed {
                app_out.peak_vram_bytes().max(verified_peak_vram)
            } else {
                app_out.peak_vram_bytes()
            };
            attach_frame_adjustments(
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
            )
        }
        Err(err) => {
            drop(nccl_guard);
            invoke_error_to_frame(
                err,
                req_id.clone(),
                &effective_variant_name,
                block_count,
                verified_peak_vram,
                t0,
            )
            .unwrap_or_else(|e| refusal("invoke", "internal_error", &e.to_string()))
        }
    };
    if frame.request_id.is_empty() {
        frame.request_id = req_id;
    }
    if let Some(reason) = frame_cuda_poisoned_reason(&frame) {
        frame.quiescent = false;
        if frame.poisoned.is_empty() {
            frame.poisoned = reason.clone();
        }
        if let Some(ref mut outcome) = frame.outcome {
            outcome.code = CUDA_CONTEXT_POISONED_CODE.into();
        }
        worker_state.mark_devices_cuda_poisoned(&target_devs, &reason);
    }
    frame
}

fn is_weights_only_slot_in_interface(package_interface: Option<&Value>, slot_name: &str) -> bool {
    let Some(iface) = package_interface else {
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

fn is_adapter_or_lora_slot(slot: &LoadedSlot) -> bool {
    if matches!(slot.role, SlotRole::Adapter { .. }) {
        return true;
    }
    let leaf = slot_leaf_name(&slot.slot_name)
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_");
    if matches!(leaf.as_str(), "ipadapter" | "pdd" | "plate" | "style")
        || leaf.contains("lora")
        || leaf.ends_with("_adapter")
    {
        return true;
    }
    let comps = slot.checkpoint.header().components();
    !comps.is_empty() && comps.iter().all(|c| c.class.library == "peft")
}

fn classify_slot_role(
    slot_name: &str,
    ck: &Checkpoint,
    is_primary: bool,
    is_llm_app: bool,
    package_interface: Option<&Value>,
) -> SlotRole {
    if is_primary {
        return SlotRole::Primary;
    }
    let leaf = slot_leaf_name(slot_name)
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_");
    if !is_llm_app && matches!(leaf.as_str(), "text_encoder" | "text_encoder_2" | "llm" | "clip") {
        return SlotRole::TextEncoder;
    }
    let is_hot_swap_adapter = matches!(
        leaf.as_str(),
        "lora" | "turbo_lora" | "pdd8" | "turbo" | "restore" | "adapter"
    ) || leaf.starts_with("lora_")
        || leaf.ends_with("_lora")
        || leaf.contains("_lora_")
        || leaf.ends_with("_adapter")
        || ck.header().component("fl2va_turbo").is_some()
        || ck.header().component("ref2va_turbo").is_some()
        || ck.header().component("fl2va_regenerate").is_some();
    if is_hot_swap_adapter {
        return SlotRole::Adapter { hot_swap: true };
    }
    if is_optional_companion_slot(slot_name)
        || is_weights_only_slot_in_interface(package_interface, slot_name)
    {
        return SlotRole::OnDemand;
    }
    SlotRole::Companion
}

fn resolve_construction_spec_and_caps(
    registry: &PluginRegistry,
    application: &str,
    family: &str,
    package_interface: Option<&Value>,
) -> (Option<&'static ModelSpec>, EntrypointCapabilities) {
    let app_trimmed = application.trim();
    let spec = (!app_trimmed.is_empty())
        .then(|| {
            registry
                .packages()
                .into_iter()
                .find(|s| s.application.eq_ignore_ascii_case(app_trimmed))
        })
        .flatten()
        .or_else(|| {
            package_interface
                .and_then(|doc| doc.get("package").and_then(Value::as_str))
                .and_then(|pkg| registry.resolve(pkg).map(|p| p.spec()))
        })
        .or_else(|| {
            (!app_trimmed.is_empty())
                .then(|| cozy_model_catalog::find_spec_by_application(app_trimmed))
                .flatten()
        })
        .or_else(|| {
            package_interface
                .and_then(|doc| doc.get("package").and_then(Value::as_str))
                .and_then(cozy_model_catalog::find_spec)
        })
        .or_else(|| {
            cozy_model_catalog::ALL_SPECS
                .iter()
                .copied()
                .find(|s| s.family_name() == family)
        });
    let caps = spec.map(|s| s.capabilities).unwrap_or_else(|| {
        if family == "llm" {
            EntrypointCapabilities::MULTIPLEXED_LLM
        } else {
            EntrypointCapabilities::DEFAULT
        }
    });
    (spec, caps)
}
fn invoke_settled_failed_or_cancelled(frame: &Frame) -> bool {
    !frame.poisoned.is_empty()
        || frame.outcome.as_ref().is_some_and(|o| matches!(o.terminal.as_str(), "failed" | "canceled"))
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
    /// `message` is all that a person needs to read, `detail` for who looks closer.
    InWords {
        code: &'static str,
        message: String,
        detail: String,
        short: Option<Shortage>,
    },
    ExecutionFailed(String),
}

impl std::fmt::Display for InvokeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self { Self::Io(e) => write!(f, "I/O error: {e}"), Self::Cancelled => f.write_str("cancelled"), Self::CudaUnavailable(m) | Self::ExecutionFailed(m) => f.write_str(m), Self::InWords { detail, .. } => f.write_str(detail), Self::Categorized { code, message } => write!(f, "{code}: {message}") }
    }
}

/// How `AuthorError::ContextLengthExceeded` begins: a conversation longer than its model reads.
const CONTEXT_LENGTH_EXCEEDED: &str = "context_length_exceeded";

fn map_strassen_invoke_err(err: Error) -> InvokeError {
    // Reserve `InvokeError::Io` strictly for outer IPC socket writer failures so clients always
    // receive an explicit error frame instead of raw EOF when an internal call hits an I/O error.
    if let Some(full) = err.out_of_memory() {
        return out_of_memory(full);
    }
    match err {
        Error::Cancelled => InvokeError::Cancelled,
        Error::GpuHandover(detail) if !is_sticky_cuda_fault(&detail) => InvokeError::InWords {
            code: "gpu_handover_failed",
            message: "This run gives its GPU to a run it calls, and it didn't get there or didn't come back: start it again.".into(),
            detail,
            short: None,
        },
        Error::TextEncoder(ref msg) if msg.starts_with(LlmUnavailable::CODE) => {
            InvokeError::Categorized {
                code: LlmUnavailable::CODE,
                message: LlmUnavailable.to_string(),
            }
        }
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
        Error::Config(ref msg) if msg.starts_with(strassen::AuthorError::REFUSED) => InvokeError::Categorized {
            code: strassen::AuthorError::REFUSED,
            message: msg.trim_start_matches(strassen::AuthorError::REFUSED).trim_start_matches(": ").to_owned(),
        },
        Error::Config(ref msg) if msg.starts_with(CONTEXT_LENGTH_EXCEEDED) => {
            InvokeError::Categorized {
                code: CONTEXT_LENGTH_EXCEEDED,
                message: format!(
                    "{}. Start a new one.",
                    msg.trim_start_matches(CONTEXT_LENGTH_EXCEEDED)
                        .trim_start_matches(": ")
                ),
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
        other if other.is_oom() => {
            let (asked, free) = match other {
                varena::Error::OutOfMemory { requested_bytes } => (Some(requested_bytes), None),
                varena::Error::Exhausted { requested_bytes: asked, available_bytes: free }
                | varena::Error::InsufficientPhysicalVram { required_bytes: asked, available_bytes: free } => (Some(asked), Some(free)),
                _ => (None, None),
            };
            let [asked, free] = [asked, free].map(|bytes| bytes.map(|bytes| bytes as u64));
            let short = Shortage { asked, free, ..Shortage::of(Memory::Gpu, ShortAt::Admission) };
            out_of_memory(OutOfMemory { short, detail: message })
        }
        _ => map_strassen_invoke_err(Error::Kernel(message)),
    }
}

/// What a refusal says was required, available and missing, in whole MiB.
fn refused_for(required: u64, shortfall: u64) -> [u64; 3] {
    let [required, shortfall] = [required, shortfall].map(executor_api::whole_mib);
    [required, required.saturating_sub(shortfall), shortfall]
}

fn out_of_memory(OutOfMemory { short, detail }: OutOfMemory) -> InvokeError {
    InvokeError::InWords { code: short.code(), message: short.in_words(), detail, short: Some(short) }
}

fn runtime_outcome(terminal: &str, code: &str, message: String, detail: String) -> Outcome {
    Outcome {
        terminal: terminal.into(),
        origin: "runtime".into(),
        code: code.into(),
        message,
        traceback: detail,
        paused_checkpoint: None,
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
                paused_checkpoint: None,
            }),
            metrics: Some(Metrics {
                handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                peak_vram_bytes: Some(verified_peak_vram as i64),
                ..Default::default()
            }),
            ..Frame::default()
        }),
        InvokeError::Categorized { code, message } => {
            if code == LlmUnavailable::CODE {
                return Ok(typed_invoke_refusal(request_id, code, message, t0));
            }
            // The request's own doing, said in its words alone.
            if matches!(code, executor_api::INPUT_NOT_STAGED_CODE | CONTEXT_LENGTH_EXCEEDED | strassen::AuthorError::REFUSED) {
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
                        paused_checkpoint: None,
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
                    paused_checkpoint: None,
                }),
                metrics: Some(Metrics {
                    handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                    ..Default::default()
                }),
                ..Frame::default()
            })
        }
        InvokeError::InWords { code, message, detail, short } => Ok(Frame {
            reply: "invoke".into(),
            ok: true,
            request_id,
            quiescent: true,
            outcome: Some(runtime_outcome("failed", code, message, format!("{variant_name} ({block_count} blocks): {detail}"))),
            metrics: Some(Metrics {
                handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                ..Default::default()
            }),
            short,
            ..Frame::default()
        }),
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
                    paused_checkpoint: None,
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
                paused_checkpoint: None,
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
                paused_checkpoint: None,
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
        obs.push(json!({ "name": "kernel.planned", "value": k, "fields": { "component": family, "planned": k, "calls": calls } }));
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
/// Minimum GPU driver/context overhead subtracted from `total_vram_bytes` when capping demanded
/// free headroom so streaming models on tight GPUs never demand `>= total_vram_bytes`.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
pub(crate) const MIN_DRIVER_OVERHEAD_BYTES: u64 = 1024 * 1024 * 1024;

/// Compute live free VRAM headroom (bytes) required before invoking a construction from its
/// [`RegimeWeightProfile`], selected [`varena::ExecutionRegime`], working `activation_bytes`,
/// and currently-mapped `resident_weight_bytes` (zero magic safety constants or GPU-size gates).
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
fn regime_required_free_vram_bytes(
    profile: RegimeWeightProfile,
    regime: varena::ExecutionRegime,
    activation_bytes: u64,
    resident_weight_bytes: u64,
    incoming_already_on_gpu: bool,
    total_vram_bytes: u64,
) -> u64 {
    let (weight_target, regime_peak) = match regime {
        varena::ExecutionRegime::FullResident => {
            let w = profile.total_weight_bytes;
            (w, w.saturating_add(activation_bytes))
        }
        varena::ExecutionRegime::DoubleBuffered => {
            let w = profile.pinned_weight_bytes.saturating_add(profile.max_block_bytes.saturating_mul(2));
            (w, w.saturating_add(activation_bytes))
        }
        varena::ExecutionRegime::SingleBlock => {
            let w = profile.pinned_weight_bytes.saturating_add(profile.max_block_bytes);
            (w, w.saturating_add(activation_bytes))
        }
        varena::ExecutionRegime::TiledFallback => {
            let w = profile.pinned_weight_bytes.saturating_add(profile.max_block_bytes);
            let tiled = if profile.tiled_activation_bytes > 0 {
                profile.tiled_activation_bytes.min(activation_bytes)
            } else {
                activation_bytes
            };
            (w, w.saturating_add(tiled))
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

/// Align effective GPU capacity across `GpuDeviceContext` and `regime_required_free_vram_bytes` so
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
    mut query_free: impl FnMut() -> Option<u64>,
    mut varena_ensure_free: impl FnMut(u64) -> varena::Result<u64>,
    mut demote_ulysses_follower: impl FnMut(),
) -> varena::Result<bool> {
    if initial_free >= required_free {
        return Ok(false);
    }
    let varena_freed = varena_ensure_free(required_free)?;
    let mut still_short = || query_free().is_some_and(|f| f < required_free);
    if !still_short() {
        return Ok(varena_freed > 0);
    }
    demote_ulysses_follower();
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

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn unsupported_on_metal_err(family: &str) -> InvokeError {
    InvokeError::ExecutionFailed(format!(
        "model family `{family}` does not declare Metal backend support"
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
            "gpu-worker GPU invoke for {variant_name} ({block_count} blocks, {verified_peak} B peak VRAM verified) requires a CUDA device (Start.devices was empty)",
        )));
    }
    let device_ordinal = parse_first_cuda_device(devices);
    let live_sm_code = match strassen::internal::cuda_ffi::CudaBlockGraphRuntime::query_device_sm_code(
        device_ordinal,
    ) {
        Ok(code) => code,
        Err(err) => {
            return Err(InvokeError::CudaUnavailable(format!(
                "gpu-worker GPU invoke for {variant_name} ({block_count} blocks, {verified_peak} B peak VRAM verified) requires live CUDA device {device_ordinal}: {err}",
            )));
        }
    };
    let live_arch = resolve_live_sm_arch(live_sm_code, target_arch, target_arch_explicit)
        .map_err(|detail| {
            InvokeError::CudaUnavailable(format!(
                "gpu-worker GPU invoke for {variant_name} ({block_count} blocks, {verified_peak} B peak VRAM verified) on CUDA device {device_ordinal}: {detail}",
            ))
        })?;
    let Some(sidecar_path) = discover_sidecar_path(sidecar_override, live_arch) else {
        return Err(InvokeError::CudaUnavailable(format!(
            "gpu-worker GPU invoke for {variant_name} ({block_count} blocks, {verified_peak} B peak VRAM verified) requires precompiled sidecar `{}` for sm_{} (checked --sidecar, COZY_STRASSEN_SIDECAR, STRASSEN_SIDECAR_PATH, executable dir, /usr/local/lib/cozy/strassen, ~/.cozy/runtime/strassen, COZY_KERNEL_CACHE)",
            live_arch.sidecar_filename(),
            live_arch.sm_code(),
        )));
    };
    Ok((device_ordinal, sidecar_path))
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

/// The run's `done`th sign that it goes on. It names no stage, step or phase, so it changes nothing of what a page or the scheduler knows.
pub fn send_sign_frame<W: Write + ?Sized>(writer: &mut W, request_id: &str, done: u64) -> io::Result<()> {
    let substep = SubstepProgress { kind: "heartbeat".to_owned(), done, ..SubstepProgress::default() };
    write_frame(writer, &Frame {
        event: Some(Event::Progress),
        kind: Kind::Progress,
        request_id: request_id.to_owned(),
        substep: Some(substep),
        ..Frame::default()
    })
}

/// Emit one `Event::Progress` (`Kind::Progress`) frame over IPC and flush immediately. `phase` is `Denoise` only for the steps of a
/// loop that can pause: the machine's scheduler counts them against the run's own to tell how much is left.
#[allow(clippy::too_many_arguments)]
pub fn send_progress_frame<W: Write + ?Sized>(
    writer: &mut W,
    request_id: &str,
    stage: &str,
    phase: Option<StagePhase>,
    position: u64,
    total: u64,
    unit: &str,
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
        phase,
        position: Some(position),
        total: Some(total),
        unit: unit.to_owned(),
        stage_fraction: Some(stage_fraction),
        step_ms: Some(effective_step_ms),
        advance,
        ..Frame::default()
    };
    write_frame(writer, &frame)
}

/// Derive an explicit KV prefix-cache authority scope from `Invoke.project_scope`,
/// `Invoke.scope_id`, and `Invoke.actor` so projects/tenants can NEVER cross-read cached LLM KV
/// prefixes (even when two unencrypted projects share a remote machine's client `scratch:*` vault
/// scope — `Engine::job_scope_id` assigns each `(vault, project, actor)` tuple a distinct
/// `ScopeId`), while preserving `Command::ForgetProject { project }` eviction (`LlmPrefixCache`
/// matches both exact `project` and `"project:<project>:..."`).
fn derive_authority_scope(
    project_scope: Option<&str>,
    scope_id: Option<executor_api::ScopeId>,
    actor: &str,
) -> Option<String> {
    let sid = scope_id.filter(|s| s.0 != 0).map(|s| s.0);
    if let Some(proj) = project_scope.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(match sid {
            Some(s) => format!("project:{proj}:scope:{s}"),
            None => proj.to_owned(),
        });
    }
    if let Some(s) = sid {
        return Some(format!("scope:{s}"));
    }
    let actor = actor.trim();
    if !actor.is_empty() {
        return Some(format!("actor:{actor}"));
    }
    None
}

struct ActiveLlmTaskGuard {
    state: Arc<(Mutex<usize>, Condvar)>,
    counted: bool,
}

impl ActiveLlmTaskGuard {
    fn enter(state: Arc<(Mutex<usize>, Condvar)>) -> Self {
        let mut count = state.0.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_add(1);
        drop(count);
        Self { state, counted: true }
    }

    /// `reply` hears whether this was the last answer running; none starts or ends meanwhile.
    fn finish(mut self, reply: impl FnOnce(bool)) {
        let state = Arc::clone(&self.state);
        let mut count = state.0.lock().unwrap_or_else(|e| e.into_inner());
        reply(*count <= 1);
        self.counted = false;
        *count = count.saturating_sub(1);
        if *count == 0 {
            state.1.notify_all();
        }
    }
}

impl Drop for ActiveLlmTaskGuard {
    fn drop(&mut self) {
        if !self.counted {
            return;
        }
        let mut count = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        if *count == 0 {
            self.state.1.notify_all();
        }
    }
}

/// Runs `before` once, ahead of the first bytes written.
struct BeforeFirstWrite<W, F: FnOnce()> {
    inner: W,
    before: Option<F>,
}

impl<W: Write, F: FnOnce()> Write for BeforeFirstWrite<W, F> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Some(before) = self.before.take() {
            before();
        }
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Emit one committed structured text-delta `Event::Progress` (`Kind::Text`) frame over IPC
/// with full part/sequence/byte-offset tracking (`cr-401`, `cr-445`).
#[allow(clippy::too_many_arguments)]
pub fn send_committed_text_delta<W: Write + ?Sized>(
    writer: &mut W,
    request_id: &str,
    output: &str,
    index: u32,
    part_index: u32,
    part_kind: &str,
    sequence: u64,
    byte_offset: u64,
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
            part_index,
            part_kind: part_kind.to_owned(),
            sequence,
            byte_offset,
            delta: delta.to_owned(),
            ended: false,
        }),
        ..Frame::default()
    };
    write_frame(writer, &frame)
}

/// Says that a call's last word is out, before its result is worked out and kept.
pub(crate) fn send_text_end<W: Write + ?Sized>(writer: &mut W, request_id: &str, output: &str) -> io::Result<()> {
    let text = executor_api::TextFrame { output: output.to_owned(), ended: true, ..Default::default() };
    write_frame(writer, &Frame { event: Some(Event::Progress), kind: Kind::Text, request_id: request_id.to_owned(), text: Some(text), ..Frame::default() })
}

/// Emit one streaming text-delta `Event::Progress` (`Kind::Text`) frame over IPC (`cr-401`).
pub fn send_text_delta<W: Write + ?Sized>(
    writer: &mut W,
    request_id: &str,
    output: &str,
    index: u32,
    delta: &str,
) -> io::Result<()> {
    send_committed_text_delta(writer, request_id, output, index, 0, "text", 0, 0, delta)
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
            platform::durable::create_dir_below(spool.parent().unwrap_or(spool), spool)?;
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

/// Emit canonical result JSON (`cl-1495`): always inlines `< 4 MiB` payloads on `ResultRef`
/// so Engine reads directly from memory, and skips writing `result.canonical` to disk when
/// `spool` is empty (zero-spool child fast path).
///
/// When `spool` is empty (`inline_only` mode), canonical JSON `>= 4 MiB` (up to `MAX_FRAME / 4`)
/// is still inlined directly on `ResultRef` rather than omitting `inline_json` without a backing
/// `result.canonical` file on disk; anything larger or non-UTF-8 returns an explicit error.
fn emit_result_doc(spool: &Path, doc_bytes: &[u8]) -> io::Result<ResultRef> {
    let digest = format!("sha256:{}", hex_digest(doc_bytes));
    if !spool.as_os_str().is_empty() {
        validate_spool_dir(spool)?;
        write_spool_file_checked(&spool.join(RESULT_DOCUMENT), doc_bytes)?;
        return Ok(ResultRef::from_canonical_bytes(digest, doc_bytes));
    }
    let result_ref = ResultRef::from_canonical_bytes(digest.clone(), doc_bytes);
    if result_ref.inline_json.is_some() {
        return Ok(result_ref);
    }
    const INLINE_ONLY_MAX_JSON_BYTES: usize = MAX_FRAME / 4;
    if doc_bytes.len() > INLINE_ONLY_MAX_JSON_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "inline-only canonical result ({} bytes) exceeds maximum inline frame cap ({INLINE_ONLY_MAX_JSON_BYTES} bytes) without a spool directory",
                doc_bytes.len()
            ),
        ));
    }
    let inline_json = std::str::from_utf8(doc_bytes).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("inline-only canonical result is not valid UTF-8: {err}"),
        )
    })?;
    Ok(ResultRef {
        digest,
        length: doc_bytes.len() as u64,
        inline_json: Some(inline_json.to_owned()),
    })
}

/// Emit one output artifact (`cl-1495`): inlines base64 on the frame when `spool` is empty and
/// `bytes.len() < INLINE_RESULT_MAX_BYTES`, else writes checked bytes into `spool/<filename>`.
fn emit_output_bytes(spool: &Path, filename: &str, bytes: &[u8]) -> io::Result<Option<String>> {
    if spool.as_os_str().is_empty() && bytes.len() < executor_api::INLINE_RESULT_MAX_BYTES {
        use base64::Engine as _;
        return Ok(Some(base64::engine::general_purpose::STANDARD.encode(bytes)));
    }
    validate_spool_dir(spool)?;
    write_spool_file_checked(&spool.join(filename), bytes)?;
    Ok(None)
}

/// Write PNG/WebP artifact files into `<spool>/image-{i}` (or inline `< 4 MiB` when spool-less)
/// and the canonical `result.canonical` document, returning `(ResultRef, Vec<Output>)`.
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
    references: &[crate::host_binding::BoundReference],
    extra_doc_fields: &BTreeMap<String, Value>,
) -> io::Result<(ResultRef, Vec<Output>)> {
    if !invoke.spool.as_os_str().is_empty() {
        validate_spool_dir(&invoke.spool)?;
    }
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
        let inline_bytes_b64 = emit_output_bytes(&invoke.spool, &format!("image-{idx}"), &img.png_bytes)?;

        let png_digest = format!("sha256:{}", hex_digest(&img.png_bytes));
        outputs.push(Output {
            output_id: schema.output_id(idx),
            asset_ref: asset_ref.clone(),
            kind: "image".into(),
            media_type: media_type.into(),
            size_bytes: Some(size_bytes),
            inline_bytes_b64,
            blob_id: String::new(),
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
    let result_ref = emit_result_doc(&invoke.spool, &doc_bytes)?;
    Ok((result_ref, outputs))
}

/// Probe the target GPU device and sidecar/metallib path for a package invoke.
#[allow(unused_variables)]
fn probe_plugin_device(
    loaded: &LoadedConstruction,
    entrypoint: &str,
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
        if loaded
            .capabilities_for(entrypoint)
            .supports_backend(AcceleratorBackend::Metal)
        {
            Ok(probe_metal_runtime_ready(sidecar_override))
        } else {
            Err(unsupported_on_metal_err(loaded.family()))
        }
    }
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    {
        Err(InvokeError::CudaUnavailable(format!(
            "gpu-worker was compiled without `--features cuda`; rebuild with `--features cuda` on a GPU host to execute {}",
            loaded.variant_name(),
        )))
    }
}

/// Writes a package run's [`AppOutputs`] to its spool.
fn write_plugin_spool_outputs(
    invoke: &executor_api::Invoke,
    schema: &OutputSchema,
    variant_name: &str,
    out: &AppOutputs,
) -> io::Result<(ResultRef, Vec<Output>)> {
    match out {
        AppOutputs::NamedImages { images, document, .. } => {
            if !invoke.spool.as_os_str().is_empty() {
                validate_spool_dir(&invoke.spool)?;
            }
            let total = images.iter().fold(0u64, |sum, (_, image)| {
                sum.saturating_add(image.bytes.len() as u64)
            });
            if invoke.max_output_bytes > 0 && total > invoke.max_output_bytes {
                return Err(io::Error::new(io::ErrorKind::InvalidData,
                    format!("output bytes ({total}) exceed max_output_bytes ({})", invoke.max_output_bytes)));
            }
            let mut doc = document.clone();
            let mut outputs = Vec::with_capacity(images.len());
            for (idx, (name, image)) in images.iter().enumerate() {
                // `image`, or `frames[2]` in a list.
                let place = format!("/{}", name.replace('[', "/").replace(']', ""));
                let named = !name.is_empty() && place[1..].bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'/');
                let place = doc.pointer_mut(&place).filter(|_| named)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid image output name"))?;
                let asset_ref = format!("attempt:{}/image/{idx}", invoke.request_id);
                let media_type = image.artifact.format.media_type();
                let size = image.bytes.len() as u64;
                let inline_bytes_b64 = emit_output_bytes(&invoke.spool, &format!("image-{idx}"), &image.bytes)?;
                *place = json!({
                    "asset_ref": asset_ref, "kind": "image", "media_type": media_type,
                    "width": image.artifact.width, "height": image.artifact.height,
                    "digest": format!("sha256:{}", hex_digest(&image.bytes)), "length": size,
                });
                outputs.push(Output {
                    output_id: name.clone(), asset_ref, kind: "image".into(),
                    media_type: media_type.into(), size_bytes: Some(size),
                    inline_bytes_b64, blob_id: String::new(),
                });
            }
            let bytes = serde_json::to_vec(&doc)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            Ok((emit_result_doc(&invoke.spool, &bytes)?, outputs))
        }
        AppOutputs::SingleImage {
            bytes,
            media_type,
            width,
            height,
            has_alpha,
            extra_doc_fields,
            ..
        } => {
            if !invoke.spool.as_os_str().is_empty() {
                validate_spool_dir(&invoke.spool)?;
            }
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
            let inline_bytes_b64 = emit_output_bytes(&invoke.spool, "image-0", bytes)?;
            let digest = format!("sha256:{}", hex_digest(bytes));
            let outputs = vec![Output {
                output_id: "image".into(),
                asset_ref: asset_ref.clone(),
                kind: "image".into(),
                media_type: (*media_type).into(),
                size_bytes: Some(size_bytes),
                inline_bytes_b64,
                blob_id: String::new(),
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
            let result_ref = emit_result_doc(&invoke.spool, &doc_bytes)?;
            Ok((result_ref, outputs))
        }
        AppOutputs::ImageCollection {
            images,
            media_type,
            extra_doc_fields,
            ..
        } => {
            if !invoke.spool.as_os_str().is_empty() {
                validate_spool_dir(&invoke.spool)?;
            }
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
                let inline_bytes_b64 = emit_output_bytes(&invoke.spool, &format!("image-{idx}"), &item.bytes)?;
                let digest = format!("sha256:{}", hex_digest(&item.bytes));
                outputs.push(Output {
                    output_id: format!("images[{idx}]"),
                    asset_ref: asset_ref.clone(),
                    kind: "image".into(),
                    media_type: (*media_type).into(),
                    size_bytes: Some(size_bytes),
                    inline_bytes_b64,
                    blob_id: String::new(),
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
            let result_ref = emit_result_doc(&invoke.spool, &doc_bytes)?;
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
            if !invoke.spool.as_os_str().is_empty() {
                validate_spool_dir(&invoke.spool)?;
            }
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
            let video_inline_b64 = emit_output_bytes(&invoke.spool, "video-0", bytes)?;
            let digest = format!("sha256:{}", hex_digest(bytes));
            let mut outputs = Vec::with_capacity(1 + sidecars.len());
            outputs.push(Output {
                output_id: "video".into(),
                asset_ref: asset_ref.clone(),
                kind: "video".into(),
                media_type: (*media_type).into(),
                size_bytes: Some(video_size_bytes),
                inline_bytes_b64: video_inline_b64,
                blob_id: String::new(),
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
                let sc_inline_b64 = emit_output_bytes(
                    &invoke.spool,
                    &sidecar.spool_filename,
                    &sidecar.bytes,
                )?;
                let sc_digest = format!("sha256:{}", hex_digest(&sidecar.bytes));
                outputs.push(Output {
                    output_id: sidecar.output_id.clone(),
                    asset_ref: sc_ref.clone(),
                    kind: sidecar.kind.clone(),
                    media_type: sidecar.media_type.clone(),
                    size_bytes: Some(sc_size),
                    inline_bytes_b64: sc_inline_b64,
                    blob_id: String::new(),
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
            let result_ref = emit_result_doc(&invoke.spool, &doc_bytes)?;
            Ok((result_ref, outputs))
        }
        AppOutputs::Text { text, extra_doc_fields, .. } => {
            write_text_spool_doc(&invoke.spool, "text", json!(text), extra_doc_fields)
        }
        AppOutputs::TextBatch { texts, extra_doc_fields, .. } => {
            write_text_spool_doc(&invoke.spool, "texts", json!(texts), extra_doc_fields)
        }
        AppOutputs::Json { document, .. } => {
            let doc_bytes = serde_json::to_vec(document)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            let result_ref = emit_result_doc(&invoke.spool, &doc_bytes)?;
            Ok((result_ref, Vec::new()))
        }
        AppOutputs::Cancelled { .. } => Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "cannot spool cancelled plugin output",
        )),
        AppOutputs::Paused { .. } => Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "cannot spool paused plugin output",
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
            paused_checkpoint: None,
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
            paused_checkpoint: None,
        }),
        metrics: Some(Metrics {
            handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
            ..Default::default()
        }),
        ..Frame::default()
    }
}

/// Memory that has no name and can't be changed any more, holding `state`.
fn seal_state(state: &[u8]) -> platform::Result<SharedSlabRo> {
    let mut slab = SharedSlab::create("cozy-paused-state", state.len())?;
    slab.as_mut_slice().copy_from_slice(state);
    slab.seal()
}

/// Sends the reply of a call that paused, and its state right behind.
fn send_with_state(sink: &dyn FrameSink, frame: &Frame, state: &SharedSlabRo) -> io::Result<()> {
    sink.send_frame_with_slab(&serde_json::to_value(frame)?, state)
}

fn paused_invoke_frame(
    request_id: &str,
    has_state: bool,
    next_step: u32,
    total_steps: u32,
    peak_vram_bytes: u64,
    has_gpu: bool,
    t0: Instant,
) -> Frame {
    Frame {
        reply: "invoke".into(),
        ok: true,
        request_id: request_id.to_owned(),
        quiescent: true,
        outcome: Some(Outcome {
            terminal: "paused".into(),
            origin: String::new(),
            code: String::new(),
            message: String::new(),
            traceback: String::new(),
            paused_checkpoint: has_state.then_some(PausedCheckpoint { next_step, total_steps }),
        }),
        metrics: Some(Metrics {
            handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
            peak_vram_bytes: Some(peak_vram_bytes as i64),
            gpu_count: Some(u32::from(has_gpu)),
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

fn author_err_to_host_err(err: strassen::author::AuthorError) -> HostError {
    match err {
        strassen::author::AuthorError::Cancelled
        | strassen::author::AuthorError::ChildCancelled { .. } => HostError::cancelled(),
        strassen::author::AuthorError::ChildDispatch { code, detail } => {
            if code == "workflow_timeout" {
                HostError::timed_out()
            } else {
                HostError::new(code, detail, false)
            }
        }
        strassen::author::AuthorError::ChildSerialization(detail) => {
            HostError::invalid_input(detail)
        }
        strassen::author::AuthorError::ResourceExhausted(detail) => {
            HostError::new("resource_exhausted", detail, true)
        }
        other => HostError::new("call_failed", other.to_string(), false),
    }
}

struct WasmGrantBytesSlice(strassen::author::ChildGrantBytes);
impl AsRef<[u8]> for WasmGrantBytesSlice {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

fn child_byte_grants_to_wasm(
    byte_grants: Vec<strassen::author::ChildByteGrant>,
) -> std::result::Result<Vec<GrantedInput>, String> {
    let mut out = Vec::new();
    for g in byte_grants {
        let granted_bytes = if let Some(shared) = g.bytes {
            Some(GrantedBytes::from_shared(WasmGrantBytesSlice(shared)))
        } else if !g.local.is_empty() {
            let bytes = fs::read(&g.local).map_err(|e| {
                format!(
                    "byte_grant_read_failed: grant {} ({}): {e}",
                    g.output_id, g.digest
                )
            })?;
            Some(GrantedBytes::from_vec(bytes))
        } else {
            None
        };
        if let Some(bytes) = granted_bytes {
            if !g.digest.is_empty() {
                out.push(GrantedInput {
                    handle: g.digest.clone(),
                    bytes: bytes.clone(),
                });
            }
            if !g.blob_id.is_empty() && g.blob_id != g.digest {
                out.push(GrantedInput {
                    handle: g.blob_id.clone(),
                    bytes: bytes.clone(),
                });
            }
            if !g.output_id.is_empty()
                && g.output_id != g.digest
                && g.output_id != g.blob_id
            {
                out.push(GrantedInput {
                    handle: g.output_id,
                    bytes,
                });
            }
        }
    }
    Ok(out)
}

fn await_pending_child(
    pending: &mut strassen::author::PendingChild,
    cancel_flag: &AtomicBool,
    deadline: Option<Instant>,
) -> strassen::author::AuthorResult<String> {
    struct Notify {
        ready: Mutex<bool>,
        cv: Condvar,
    }
    impl std::task::Wake for Notify {
        fn wake(self: Arc<Self>) {
            *self.ready.lock().unwrap_or_else(|e| e.into_inner()) = true;
            self.cv.notify_one();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            *self.ready.lock().unwrap_or_else(|e| e.into_inner()) = true;
            self.cv.notify_one();
        }
    }

    let notify = Arc::new(Notify {
        ready: Mutex::new(false),
        cv: Condvar::new(),
    });
    let waker = std::task::Waker::from(Arc::clone(&notify));
    let mut cx = std::task::Context::from_waker(&waker);

    loop {
        if cancel_flag.load(Ordering::Acquire) {
            pending.cancel();
            return Err(strassen::author::AuthorError::Cancelled);
        }
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            pending.cancel();
            return Err(strassen::author::AuthorError::ChildDispatch {
                code: "workflow_timeout".into(),
                detail: "child call exceeded invocation deadline".into(),
            });
        }
        *notify.ready.lock().unwrap_or_else(|e| e.into_inner()) = false;
        if let std::task::Poll::Ready(outcome) = pending.poll_outcome(&mut cx) {
            return outcome;
        }
        let wait_dur = match deadline {
            Some(dl) => dl
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(25)),
            None => Duration::from_millis(25),
        };
        let guard = notify.ready.lock().unwrap_or_else(|e| e.into_inner());
        if !*guard {
            let _ = notify.cv.wait_timeout(guard, wait_dur);
        }
    }
}

fn canonical_pkg_or_builtin(raw: &str) -> String {
    let norm = api::registry::normalize_package(raw);
    api::builtins::find(&norm)
        .map(|b| b.package.to_owned())
        .unwrap_or(norm)
}

fn parse_schema_hash_u64(raw: &str) -> Option<u64> {
    let norm = api::registry::normalize_schema_hash(raw)?;
    u64::from_str_radix(&norm, 16).ok().filter(|&h| h != 0)
}

fn lookup_pinned_call_schema_hash(
    package_interface: Option<&Value>,
    caller_entrypoint: &str,
    canonical_pkg: Option<&str>,
    export: &str,
) -> Option<u64> {
    let iface = package_interface?;
    let want_pkg = canonical_pkg?;
    let caller_ep = caller_entrypoint.trim();
    if caller_ep.is_empty() {
        return None;
    }
    let entry = api::interface::entrypoint(iface, caller_ep)?;
    let calls = entry.get("calls").and_then(Value::as_array)?;
    for call in calls {
        let Some(pkg) = call.get("package").and_then(Value::as_str) else {
            continue;
        };
        let Some(func) = call.get("function").and_then(Value::as_str) else {
            continue;
        };
        if func == export
            && canonical_pkg_or_builtin(pkg) == want_pkg
            && let Some(hash) = call
                .get("schema_hash")
                .and_then(Value::as_str)
                .and_then(parse_schema_hash_u64)
        {
            return Some(hash);
        }
    }
    None
}

/// Parse a `.wasm` guest child call target (`<package>/<function>`, `<org>/<package>/<function>`,
/// or `<module>:<export>`) into `(module, export, schema_hash)` without refusing non-builtins
/// (`cl-1497`).
///
/// Looks up authorized `Start.call_interfaces` (and built-in module/alias normalizations from
/// `describe::default_registry()`), scoping any caller-pinned `calls[].schema_hash` strictly to
/// `caller_entrypoint`, and forwarding any syntactically valid `.wasm` or built-in target
/// uniformly to Engine for authoritative resolution, allowlist, cycle, depth, actor, and strict
/// `schema_hash` enforcement.
pub fn parse_child_call_target(
    target: &str,
    call_interfaces: &[executor_api::CallInterface],
    package_interface: Option<&Value>,
    caller_entrypoint: &str,
) -> std::result::Result<(String, String, u64), String> {
    let trimmed = target.trim();
    if trimmed.is_empty()
        || trimmed.bytes().any(|b| b.is_ascii_whitespace() || b == 0)
    {
        return Err("child call target must be a non-empty identifier without whitespace".into());
    }

    let valid_segment = |seg: &str| {
        !seg.is_empty() && seg != "." && seg != ".." && !seg.contains('\\')
    };

    let (parsed_module, parsed_pkg, export) = if let Some((module, export)) = trimmed.split_once(':')
    {
        if module.is_empty()
            || export.is_empty()
            || export.contains(':')
            || export.contains('/')
            || !valid_segment(export)
            || !module.split('/').all(valid_segment)
        {
            return Err(format!(
                "invalid child call target {target:?}; expected `<module>:<export>`"
            ));
        }
        let pkg = module
            .contains('/')
            .then(|| canonical_pkg_or_builtin(module));
        (Some(module.to_owned()), pkg, export.to_owned())
    } else {
        let parts: Vec<&str> = trimmed.split('/').collect();
        if !parts.iter().all(|p| valid_segment(p)) {
            return Err(format!(
                "invalid child call target {target:?}; expected `<package>/<function>` or `<org>/<package>/<function>`"
            ));
        }
        let (pkg, func) = match parts.as_slice() {
            [pkg, func] => (canonical_pkg_or_builtin(pkg), (*func).to_owned()),
            [org, pkg, func] => (
                canonical_pkg_or_builtin(&format!("{org}/{pkg}")),
                (*func).to_owned(),
            ),
            _ => {
                return Err(format!(
                    "invalid child call target {target:?}; expected `<package>/<function>` or `<org>/<package>/<function>`"
                ));
            }
        };
        (None, Some(pkg), func)
    };

    let caller_pinned_hash = lookup_pinned_call_schema_hash(
        package_interface,
        caller_entrypoint,
        parsed_pkg.as_deref(),
        &export,
    );

    // 1. Prefer Engine-supplied `Start.call_interfaces` (covers own, built-in, and installed `.wasm`).
    for ci in call_interfaces {
        if ci.export != export {
            continue;
        }
        let module_match = parsed_module.as_deref().is_some_and(|m| ci.module == m)
            || parsed_pkg.as_deref().is_some_and(|p| ci.module == p);
        let pkg_match = !ci.package.is_empty()
            && parsed_pkg
                .as_deref()
                .is_some_and(|p| canonical_pkg_or_builtin(&ci.package) == p);
        if module_match || pkg_match {
            let ci_hash = parse_schema_hash_u64(&ci.schema_hash).unwrap_or(0);
            return Ok((
                ci.module.clone(),
                ci.export.clone(),
                caller_pinned_hash.unwrap_or(ci_hash),
            ));
        }
    }

    // 2. Normalize built-in aliases/modules and resolve verified built-in `schema_hash` when matched.
    let registry = crate::describe::default_registry();
    if let Some(ref module) = parsed_module {
        for pkg in &registry.packages {
            for entry in api::interface::entrypoints(&pkg.interface) {
                if api::interface::internal(entry) {
                    continue;
                }
                if api::interface::callable(entry) == Some((module.as_str(), export.as_str())) {
                    let reg_hash = api::interface::resolved_schema_hash(&pkg.package, entry)
                        .and_then(|h| parse_schema_hash_u64(&h))
                        .unwrap_or(0);
                    return Ok((
                        module.clone(),
                        export,
                        caller_pinned_hash.unwrap_or(reg_hash),
                    ));
                }
            }
        }
    }
    if let Some(ref pkg_id) = parsed_pkg
        && let Some(entry) = registry.find(pkg_id)
    {
        for func_entry in api::interface::entrypoints(&entry.interface) {
            if api::interface::internal(func_entry) {
                continue;
            }
            if api::interface::name(func_entry) == Some(export.as_str()) {
                let (mod_name, exp_name) = api::interface::callable(func_entry)
                    .map(|(m, e)| (m.to_owned(), e.to_owned()))
                    .unwrap_or_else(|| (entry.package.clone(), export.clone()));
                let reg_hash = api::interface::resolved_schema_hash(&entry.package, func_entry)
                    .and_then(|h| parse_schema_hash_u64(&h))
                    .unwrap_or(0);
                return Ok((
                    mod_name,
                    exp_name,
                    caller_pinned_hash.unwrap_or(reg_hash),
                ));
            }
        }
    }

    // 3. Forward non-builtin (`.wasm` or registered release) targets uniformly to Engine.
    let wire_module = parsed_module
        .or(parsed_pkg)
        .ok_or_else(|| format!("invalid child call target {target:?}"))?;
    Ok((wire_module, export, caller_pinned_hash.unwrap_or(0)))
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
    let mut doc = serde_json::Map::new();
    doc.insert(key.into(), val);
    for (k, v) in extra_doc_fields {
        if k != "response_kind" { doc.insert(k.clone(), v.clone()); }
    }
    let doc_bytes = serde_json::to_vec(&Value::Object(doc))
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    Ok((emit_result_doc(spool, &doc_bytes)?, Vec::new()))
}

fn is_llm_application(app: &str) -> bool {
    let t = app.trim();
    if t.is_empty() {
        return false;
    }
    if let Some(entry) = crate::describe::default_registry().find_by_application(t) {
        return entry.is_llm();
    }
    if let Some(spec) = cozy_model_catalog::find_spec_by_application(t) {
        return spec.runtime == RuntimeKind::NativeLlm || spec.capabilities.is_multiplexed();
    }
    t.eq_ignore_ascii_case("llm:app")
}

/// Compute disjoint `(varena_reclaimable_bytes, varena_pinned_bytes)` reported to
/// `Engine::NodeScheduler` (`cl-1443`).
///
/// - When `quiescent == true` (between invokes), `Command::Release` drops all loaded runners
///   (v1 `WeightRegion`s — both streamed and pinned — plus `strassen::exec::CudaExecBackend`
///   `PersistentPool` / `ScratchArena` VMM allocations), so all live `varena` resident bytes
///   (`weight_resident_bytes + persistent_and_scratch_bytes`, excluding quarantined slabs) are
///   reported as reclaimable and `varena_pinned_bytes` is `0` (keeping the two buckets strictly
///   disjoint for `vram_shortfall_on_gpu` under `--vram-cap`).
/// - Mid-invoke (`quiescent == false`, including Tier-2 yield/restore), `pinned_bytes` plus
///   active `persistent_and_scratch_bytes` remain excluded from reclaimable VRAM (reported in
///   `varena_pinned_bytes` so `--vram-cap` accounts full worker VMM residency).
#[cfg(any(test, feature = "cuda"))]
fn compute_reported_reclaimable_and_pinned_vram(
    weight_resident_bytes: u64,
    pinned_bytes: u64,
    persistent_and_scratch_bytes: u64,
    quiescent: bool,
) -> (u64, u64) {
    if quiescent {
        (weight_resident_bytes.saturating_add(persistent_and_scratch_bytes), 0)
    } else {
        (
            weight_resident_bytes.saturating_sub(pinned_bytes),
            pinned_bytes.saturating_add(persistent_and_scratch_bytes),
        )
    }
}

/// The models a session has loaded, for all who report where each of them is now: the session, and each chat's thread
/// once its model is on the GPU and when it ends.
#[derive(Clone, Default)]
struct Places(Arc<Mutex<BTreeMap<String, std::sync::Weak<ConstructionWarmCache>>>>);

impl Places {
    fn resident(&self, authority: &GpuMemoryAuthority, session_devs: &[i32]) -> Vec<ResidentModel> {
        let mut entries: BTreeMap<(u32, String), (ResidencyTier, bool, Option<u64>, u64)> = BTreeMap::new();

        // 1. Authoritative node-wide per-GPU model residency from `GpuMemoryAuthority`.
        for ctx in authority.device_contexts() {
            let Ok(gpu) = u32::try_from(ctx.gpu_id()) else {
                continue;
            };
            for rec in ctx.models() {
                let tier = match rec.residency {
                    ModelResidencyTier::Gpu => ResidencyTier::Gpu,
                    ModelResidencyTier::HostRam => ResidencyTier::Ram,
                    ModelResidencyTier::Cold => ResidencyTier::Cold,
                };
                entries.insert((gpu, rec.name), (tier, tier == ResidencyTier::Ram, None, 0));
            }
        }

        // 2. Overlay this lane's own loaded constructions (ensuring non-CUDA builds and immediate
        //    post-`Map`/post-`Invoke` transitions are reflected accurately without downgrading
        //    sibling lanes on the same GPU).
        for (name, cache) in self.0.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            let Some(cache) = cache.upgrade() else {
                continue;
            };
            let tier = match cache.residency() {
                Some(WarmResidency::Gpu) => ResidencyTier::Gpu,
                Some(WarmResidency::HostRam) => ResidencyTier::Ram,
                None => ResidencyTier::Cold,
            };
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            let engine_devs: Vec<i32> = cache
                .resident_engines()
                .iter()
                .map(|e| e.device_ordinal())
                .collect();
            #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
            let engine_devs: Vec<i32> = Vec::new();
            let cached_key_dev = cache.cached_key().map(|k| k.device);
            for dev in construction_target_devices(&engine_devs, cached_key_dev, session_devs) {
                let Ok(gpu) = u32::try_from(dev) else {
                    continue;
                };
                let vram_bytes = cache.with_runner(|runner| crate::warm_cache::WarmCacheValue::weight_vram_bytes(runner, dev)).flatten();
                entries.insert((gpu, name.clone()), (tier, cache.holds_ram(), vram_bytes, Arc::as_ptr(&cache) as usize as u64));
            }
        }

        entries
            .into_iter()
            .map(|((gpu, construction), (tier, holds_ram, vram_bytes, session))| ResidentModel {
                construction,
                gpu,
                tier,
                holds_ram,
                vram_bytes,
                session,
                ..ResidentModel::default()
            })
            .collect()
    }
}

/// What the driver has free on `primary_dev`, what this worker can give back there and what it can't, and whether it is poisoned.
fn device_memory(worker_state: &WorkerState, primary_dev: i32, quiescent: bool) -> (u64, u64, u64, bool) {
    #[cfg(feature = "cuda")]
    {
        let mgr = varena::GpuMemoryManager::get(primary_dev);
        let stats = mgr.as_ref().map(|m| m.stats());
        let free = varena::query_nvml_free_bytes(primary_dev)
            .or_else(|| stats.as_ref().map(|st| st.free_bytes as u64))
            .unwrap_or(0);
        let poisoned = stats.as_ref().is_some_and(|st| st.poisoned)
            || mgr.as_ref().is_some_and(|m| m.is_poisoned())
            || worker_state.any_device_cuda_poisoned(&[primary_dev]);
        let quarantined = mgr
            .as_ref()
            .map_or(0u64, |m| m.persistent_stats().quarantined_bytes as u64);
        let (weight_res, pin, persistent_and_scratch) = match stats {
            Some(st) if !poisoned => (
                st.weight_resident_bytes as u64,
                st.pinned_bytes as u64,
                (st.persistent_mapped_bytes as u64)
                    .saturating_sub(quarantined)
                    .saturating_add(st.scratch_mapped_bytes as u64),
            ),
            _ => (0, 0, 0),
        };
        let (rec, rep_pin) = compute_reported_reclaimable_and_pinned_vram(
            weight_res,
            pin,
            persistent_and_scratch,
            quiescent,
        );
        (free, rec, rep_pin, poisoned)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = quiescent;
        (0, 0, 0, worker_state.any_device_cuda_poisoned(&[primary_dev]))
    }
}

/// `Frame::needs_free_bytes` of a request that `gpu_id` had `shortfall_bytes` too little for.
fn needs_free_bytes(worker_state: &WorkerState, gpu_id: i32, shortfall_bytes: u64) -> Option<u64> {
    could_have(worker_state, gpu_id).map(|(has, limit)| needs_in_all(has, shortfall_bytes, limit))
}

/// What `gpu_id` has free and this worker can give back, and the limit on it.
fn could_have(worker_state: &WorkerState, gpu_id: i32) -> Option<(u64, u64)> {
    let (free, reclaimable, _, poisoned) = device_memory(worker_state, gpu_id, true);
    let limit = worker_state.vram_authority().device(gpu_id).and_then(|on| on.snapshot().software_cap_bytes).unwrap_or(u64::MAX);
    (!poisoned && free > 0).then(|| (free.saturating_add(reclaimable), limit))
}

/// Whether a GPU that `has` so much could give a request what it needs, if it weren't for `limit`.
fn only_the_limit(has: u64, shortfall: u64, limit: u64) -> bool {
    has >= needs_in_all(has, shortfall, limit)
}

/// What a request needs that had `has` and lacked `shortfall`: at least 64 MiB more than it had, in whole MiB. What fits `limit`
/// isn't rounded past it, as the scheduler ends a run that needs more.
fn needs_in_all(has: u64, shortfall: u64, limit: u64) -> u64 {
    let needs = has.min(limit).saturating_add(shortfall.max(64 << 20));
    let whole = executor_api::whole_mib(needs);
    if needs <= limit { whole.min(limit) } else { whole }
}

fn build_residency_report_frame(
    worker_state: &WorkerState,
    primary_dev: i32,
    resident_models: Vec<ResidentModel>,
    quiescent: bool,
) -> Frame {
    let (nvml_free_bytes, varena_reclaimable_bytes, varena_pinned_bytes, varena_poisoned) =
        device_memory(worker_state, primary_dev, quiescent);
    let (gpu, inc) = (worker_state.gpu_uuid(), worker_state.worker_incarnation());
    Frame {
        event: Some(Event::ResidencyReport),
        gpu_residency: vec![executor_api::GpuResidency {
            gpu: gpu.clone(),
            local_ordinal: u32::try_from(primary_dev).unwrap_or(0),
            worker_incarnation: inc,
            nvml_free_bytes,
            varena_reclaimable_bytes,
            varena_pinned_bytes,
            nccl_comm_bytes: worker_state.total_nccl_comm_bytes(),
            host_ram_used_bytes: varena::global_pinned_host_budget().used_bytes() as u64,
            resident_models,
            quiescent,
            varena_poisoned,
            saved_chats_bytes: strassen::author::saved_chats_bytes(),
        }],
        hello: Hello { gpu_uuid: gpu.0, worker_incarnation: inc, ..Hello::default() },
        ..Frame::default()
    }
}

#[cfg(test)]
#[derive(Default)]
struct BufferedFrameSink { frames: Mutex<Vec<Value>> }
#[cfg(test)]
impl FrameSink for BufferedFrameSink {
    fn send_frame(&self, value: &Value) -> io::Result<()> {
        self.frames.lock().unwrap_or_else(|e| e.into_inner()).push(value.clone());
        Ok(())
    }
}

#[derive(Clone)]
struct ActiveYieldEntry {
    gate: Arc<strassen::yield_gate::StepYieldGate>,
    attempt_id: Option<executor_api::AttemptId>,
}

const MAX_PENDING_CLEAN_YIELDS: usize = 64;
const MAX_FINISHED_ATTEMPT_FENCES: usize = 256;

fn yield_attempt_matches(
    yield_attempt: Option<executor_api::AttemptId>,
    target_attempt: Option<executor_api::AttemptId>,
) -> bool {
    match (yield_attempt, target_attempt) {
        (Some(y), Some(t)) => y == t,
        (Some(_), None) => false,
        (None, _) => true,
    }
}

/// Out-of-band cooperative yield & cancel registry shared between the IPC reader thread and
/// active `on_invoke` calls (`cr-497`).
#[derive(Default)]
struct ActiveYieldRegistryState {
    entries: BTreeMap<String, ActiveYieldEntry>,
    /// Attempts already read off IPC (`Command::Invoke`) and queued for `on_invoke`.
    queued_attempts: BTreeMap<String, Option<executor_api::AttemptId>>,
    /// Bounded early-arrival clean yield latches keyed by `request_id -> attempt_id`.
    pending_clean_yields: BTreeMap<String, Option<executor_api::AttemptId>>,
    pending_clean_yields_order: VecDeque<String>,
    /// Bounded fence of recently finished attempts so a late `Command::Yield` arriving after an
    /// attempt unregisters is dropped immediately instead of leaking or pausing a resumed attempt.
    finished_attempts: BTreeMap<String, Option<executor_api::AttemptId>>,
    finished_attempts_order: VecDeque<String>,
}

impl ActiveYieldRegistryState {
    fn remove_pending_clean_yield(
        &mut self,
        request_id: &str,
    ) -> Option<Option<executor_api::AttemptId>> {
        let removed = self.pending_clean_yields.remove(request_id);
        if removed.is_some() {
            self.pending_clean_yields_order
                .retain(|id| id != request_id);
        }
        removed
    }

    fn latch_pending_clean_yield(
        &mut self,
        request_id: &str,
        attempt_id: Option<executor_api::AttemptId>,
    ) {
        if self
            .pending_clean_yields
            .insert(request_id.to_owned(), attempt_id)
            .is_some()
        {
            self.pending_clean_yields_order
                .retain(|id| id != request_id);
        }
        self.pending_clean_yields_order
            .push_back(request_id.to_owned());
        while self.pending_clean_yields.len() > MAX_PENDING_CLEAN_YIELDS {
            let Some(oldest) = self.pending_clean_yields_order.pop_front() else {
                break;
            };
            self.pending_clean_yields.remove(&oldest);
        }
    }

    fn remove_finished_attempt(&mut self, request_id: &str) {
        if self.finished_attempts.remove(request_id).is_some() {
            self.finished_attempts_order.retain(|id| id != request_id);
        }
    }

    fn record_finished_attempt(
        &mut self,
        request_id: &str,
        attempt_id: Option<executor_api::AttemptId>,
    ) {
        let updated = match (
            self.finished_attempts.get(request_id).copied().flatten(),
            attempt_id,
        ) {
            (Some(prev), Some(curr)) => Some(prev.max(curr)),
            (prev, curr) => curr.or(prev),
        };
        if self
            .finished_attempts
            .insert(request_id.to_owned(), updated)
            .is_some()
        {
            self.finished_attempts_order.retain(|id| id != request_id);
        }
        self.finished_attempts_order
            .push_back(request_id.to_owned());
        while self.finished_attempts.len() > MAX_FINISHED_ATTEMPT_FENCES {
            let Some(oldest) = self.finished_attempts_order.pop_front() else {
                break;
            };
            self.finished_attempts.remove(&oldest);
        }
    }
}

#[derive(Default)]
pub(crate) struct ActiveYieldRegistry {
    state: Mutex<ActiveYieldRegistryState>,
    vram_cap_controller: Option<Arc<strassen::LiveVramCapController>>,
}

thread_local! {
    /// Thread-local active [`StepYieldGate`] bound by [`ActiveYieldGuard`] during `on_invoke`.
    static LANE_ACTIVE_YIELD_GATE: std::cell::RefCell<
        Option<(String, Arc<strassen::yield_gate::StepYieldGate>)>,
    > = const { std::cell::RefCell::new(None) };
}

/// Look up the active [`strassen::yield_gate::StepYieldGate`] for the current in-flight
/// `request_id` (`cr-497`).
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
    pub(crate) fn with_vram_cap(vram_cap_controller: Arc<strassen::LiveVramCapController>) -> Self {
        Self {
            state: Mutex::new(ActiveYieldRegistryState::default()),
            vram_cap_controller: Some(vram_cap_controller),
        }
    }

    /// Record an incoming `Command::Invoke` read on the IPC thread before `on_invoke` registers
    /// its gate, clearing any stale clean-yield latch from an earlier attempt of `request_id`.
    pub(crate) fn note_queued_invoke(
        &self,
        request_id: &str,
        attempt_id: Option<executor_api::AttemptId>,
    ) {
        if request_id.is_empty() {
            return;
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .queued_attempts
            .insert(request_id.to_owned(), attempt_id);
        if let Some(&latched) = guard.pending_clean_yields.get(request_id)
            && !yield_attempt_matches(latched, attempt_id)
        {
            guard.remove_pending_clean_yield(request_id);
        }
        // Clear finished-attempt fence when a newer attempt (or unscoped re-invocation) is queued.
        let clear_fence = match (
            guard.finished_attempts.get(request_id).copied().flatten(),
            attempt_id,
        ) {
            (Some(prev), Some(curr)) => curr > prev,
            (_, None) | (None, Some(_)) => true,
        };
        if clear_fence {
            guard.remove_finished_attempt(request_id);
        }
    }

    fn register(
        &self,
        request_id: &str,
        attempt_id: Option<executor_api::AttemptId>,
    ) -> Arc<strassen::yield_gate::StepYieldGate> {
        let gate = match &self.vram_cap_controller {
            Some(ctrl) => {
                strassen::yield_gate::StepYieldGate::new_arc_with_vram_cap(Arc::clone(ctrl))
            }
            None => strassen::yield_gate::StepYieldGate::new_arc(),
        };
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.queued_attempts.remove(request_id);
        // Clear any stale latch for this `request_id`; only apply if it matches this attempt.
        if let Some(latched_attempt) = guard.remove_pending_clean_yield(request_id)
            && yield_attempt_matches(latched_attempt, attempt_id)
        {
            gate.request_clean_yield();
        }
        guard.remove_finished_attempt(request_id);
        guard.entries.insert(
            request_id.to_owned(),
            ActiveYieldEntry {
                gate: Arc::clone(&gate),
                attempt_id,
            },
        );
        gate
    }

    fn unregister(&self, request_id: &str) {
        let removed = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard.entries.remove(request_id);
            let finished_attempt = entry.as_ref().and_then(|e| e.attempt_id);
            if guard
                .queued_attempts
                .get(request_id)
                .is_some_and(|&queued| queued == finished_attempt)
            {
                guard.queued_attempts.remove(request_id);
            }
            if guard
                .pending_clean_yields
                .get(request_id)
                .is_some_and(|&latched| match (latched, finished_attempt) {
                    (Some(y), Some(f)) => y <= f,
                    (None, _) => true,
                    (Some(_), None) => false,
                })
            {
                guard.remove_pending_clean_yield(request_id);
            }
            if let Some(ref e) = entry {
                guard.record_finished_attempt(request_id, e.attempt_id);
            }
            entry
        };
        if let Some(entry) = removed {
            entry.gate.cancel();
        }
    }

    /// Out-of-band nonblocking clean step-boundary pause trigger (`Command::Yield`, `cr-497`).
    ///
    /// Scoped by `(request_id, attempt_id)`: drops stale yields from finished/older attempts
    /// immediately so they never leak in `pending_clean_yields` or falsely pause a resumed
    /// attempt reusing `request_id`.
    pub(crate) fn request_clean_yield(
        &self,
        request_id: &str,
        attempt_id: Option<executor_api::AttemptId>,
    ) {
        if request_id.is_empty() {
            return;
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.entries.get(request_id) {
            if yield_attempt_matches(attempt_id, entry.attempt_id) {
                entry.gate.request_clean_yield();
            }
            return;
        }
        if let Some(&queued_attempt) = guard.queued_attempts.get(request_id) {
            if yield_attempt_matches(attempt_id, queued_attempt) {
                guard.latch_pending_clean_yield(request_id, attempt_id);
            }
            return;
        }
        if let Some(&finished_attempt) = guard.finished_attempts.get(request_id) {
            let stale = match (attempt_id, finished_attempt) {
                (Some(y), Some(f)) => y <= f,
                // Late unscoped yield arriving after the request already finished: drop it so it
                // cannot leak or poison a subsequent resumed attempt with the same `request_id`.
                (None, _) => true,
                (Some(_), None) => false,
            };
            if stale {
                return;
            }
        }
        guard.latch_pending_clean_yield(request_id, attempt_id);
    }

    fn emit_residency_to_sink(
        ws: &WorkerState,
        local_device: i32,
        places: &Places,
        sink: &Arc<dyn FrameSink>,
        quiescent: bool,
    ) {
        let frame = build_residency_report_frame(
            ws,
            local_device,
            places.resident(&ws.vram_authority(), &[local_device]),
            quiescent,
        );
        if let Ok(val) = serde_json::to_value(&frame) {
            let _ = sink.send_frame(&val);
        }
    }

    pub(crate) fn cancel(&self, request_id: &str) {
        let gate = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.queued_attempts.remove(request_id);
            guard.remove_pending_clean_yield(request_id);
            guard.entries.get(request_id).map(|e| Arc::clone(&e.gate))
        };
        if let Some(gate) = gate {
            gate.cancel();
        }
    }

    pub(crate) fn cancel_all(&self) {
        let drained: Vec<Arc<strassen::yield_gate::StepYieldGate>> = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.queued_attempts.clear();
            guard.pending_clean_yields.clear();
            guard.pending_clean_yields_order.clear();
            std::mem::take(&mut guard.entries)
                .into_values()
                .map(|e| e.gate)
                .collect()
        };
        for gate in drained {
            gate.cancel();
        }
    }
}

struct ActiveYieldGuard {
    registry: Arc<ActiveYieldRegistry>,
    request_id: String,
    previous_tls: Option<(String, Arc<strassen::yield_gate::StepYieldGate>)>,
}
impl ActiveYieldGuard {
    fn register(
        registry: Arc<ActiveYieldRegistry>,
        request_id: &str,
        attempt_id: Option<executor_api::AttemptId>,
    ) -> Self {
        let previous_tls = if !request_id.is_empty() {
            let gate = registry.register(request_id, attempt_id);
            LANE_ACTIVE_YIELD_GATE.with(|slot| slot.replace(Some((request_id.to_owned(), gate))))
        } else {
            None
        };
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

/// Saved chats go at once, and the next step gives back the rest, between two steps of what runs. Whether some went: a worker where
/// nothing runs says so itself.
fn give_back_ram(ram: executor_api::GiveBackRam) -> bool {
    let [bytes, needed] = [ram.bytes, ram.needed].map(|bytes| usize::try_from(bytes).unwrap_or(usize::MAX));
    let budget = varena::global_pinned_host_budget();
    budget.owe(bytes, needed);
    let freed = strassen::author::drop_saved_chats(bytes);
    budget.gave_back(freed);
    freed > 0
}

/// Until it drops, the Engine hears of the RAM that copies of chats take once they were made, as no call's end tells it.
struct TellsCopies;

impl TellsCopies {
    fn through(sink: Arc<dyn FrameSink>, worker_state: Arc<WorkerState>, device: i32, places: Places) -> Self {
        strassen::author::when_chats_are_copied(Some(Arc::new(move || {
            let idle = RUNNING_CALLS.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
            ActiveYieldRegistry::emit_residency_to_sink(&worker_state, device, &places, &sink, idle);
        })));
        Self
    }
}

impl Drop for TellsCopies {
    fn drop(&mut self) {
        strassen::author::when_chats_are_copied(None);
    }
}

/// Until it drops, the calls are told once each that they go on much slower for want of RAM.
struct TellsSlower;

impl TellsSlower {
    fn through(sink: Arc<dyn FrameSink>) -> Self {
        varena::when_runs_slow_down(Some(Arc::new(move || {
            // Sent without the lock: while the pipe is full, no call could begin or end.
            let untold: Vec<String> = {
                let mut calls = RUNNING_CALLS.lock().unwrap_or_else(|e| e.into_inner());
                calls.iter_mut().filter_map(|(call, told)| (!std::mem::replace(told, true)).then(|| call.clone())).collect()
            };
            for request_id in untold {
                let frame = Frame {
                    event: Some(Event::Progress),
                    request_id,
                    kind: Kind::Log,
                    name: "Other programs need this computer's RAM, so this goes on much slower.".into(),
                    value: json!("warning"),
                    ..Frame::default()
                };
                if let Ok(frame) = serde_json::to_value(&frame) {
                    let _ = sink.send_frame(&frame);
                }
            }
        })));
        Self
    }
}

impl Drop for TellsSlower {
    fn drop(&mut self) {
        varena::when_runs_slow_down(None);
    }
}

/// The calls that run in this process now, and whether each was told that it's slower for want of RAM.
static RUNNING_CALLS: Mutex<BTreeMap<String, bool>> = Mutex::new(BTreeMap::new());

/// One of them, until it drops.
struct RunningCall(String);

impl RunningCall {
    fn start(id: &str) -> Self {
        RUNNING_CALLS.lock().unwrap_or_else(|e| e.into_inner()).insert(id.to_owned(), false);
        Self(id.to_owned())
    }
}

impl Drop for RunningCall {
    fn drop(&mut self) {
        RUNNING_CALLS.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.0);
    }
}

/// Until it drops, any live step-boundary `Command::SetVramCap` applied by an active session
/// updates `GpuMemoryAuthority` and emits `Event::VramCapApplied` + `Event::ResidencyReport`
/// immediately on the IPC stream.
struct TellsVramCapApplied(Arc<strassen::LiveVramCapController>);

impl TellsVramCapApplied {
    fn through(
        controller: Arc<strassen::LiveVramCapController>,
        sink: Arc<dyn FrameSink>,
        worker_state: Arc<WorkerState>,
        vram_authority: Arc<GpuMemoryAuthority>,
        device: i32,
        places: Places,
    ) -> Self {
        controller.set_on_applied(Some(Arc::new(move |cap_bytes, actual_vram_bytes, cap_seq| {
            let ctx = vram_authority.get_or_create_device(device, 0);
            ctx.set_software_vram_cap(cap_bytes);
            let frame = Frame {
                event: Some(Event::VramCapApplied),
                ok: true,
                vram_cap_bytes: cap_bytes.unwrap_or(0),
                actual_vram_bytes,
                cap_seq,
                hello: executor_api::Hello {
                    gpu_uuid: worker_state.gpu_uuid().0,
                    worker_incarnation: worker_state.worker_incarnation(),
                    ..executor_api::Hello::default()
                },
                ..Frame::default()
            };
            if let Ok(val) = serde_json::to_value(&frame) {
                let _ = sink.send_frame(&val);
            }
            let idle = RUNNING_CALLS.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
            ActiveYieldRegistry::emit_residency_to_sink(&worker_state, device, &places, &sink, idle);
        })));
        Self(controller)
    }

    fn through_reply_fn(
        controller: Arc<strassen::LiveVramCapController>,
        emit_frame: Arc<dyn Fn(Frame) + Send + Sync>,
        worker_state: Arc<WorkerState>,
        vram_authority: Arc<GpuMemoryAuthority>,
        device: i32,
        places: Places,
    ) -> Self {
        controller.set_on_applied(Some(Arc::new(move |cap_bytes, actual_vram_bytes, cap_seq| {
            let ctx = vram_authority.get_or_create_device(device, 0);
            ctx.set_software_vram_cap(cap_bytes);
            let frame = Frame {
                event: Some(Event::VramCapApplied),
                ok: true,
                vram_cap_bytes: cap_bytes.unwrap_or(0),
                actual_vram_bytes,
                cap_seq,
                hello: executor_api::Hello {
                    gpu_uuid: worker_state.gpu_uuid().0,
                    worker_incarnation: worker_state.worker_incarnation(),
                    ..executor_api::Hello::default()
                },
                ..Frame::default()
            };
            emit_frame(frame);
            let idle = RUNNING_CALLS.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
            let res_frame = build_residency_report_frame(
                &worker_state,
                device,
                places.resident(&worker_state.vram_authority(), &[device]),
                idle,
            );
            emit_frame(res_frame);
        })));
        Self(controller)
    }
}

impl Drop for TellsVramCapApplied {
    fn drop(&mut self) {
        self.0.set_on_applied(None);
    }
}

/// Shared split-stream IPC reader/writer loop powering both [`serve_stream_split`] and
/// [`serve_stream_split_owned`]. Keeps `Command::Cancel`, `Command::Yield`,
/// `Command::SetVramCap`, and `Command::AbortNcclComm` out-of-band so active invokes never
/// block control frames.
fn serve_stream_split_impl<R: Read + Send + 'static, W: Write + Send>(
    mut reader: R,
    writer: &mut W,
    session: &mut ExecutorSession,
    demux: Arc<AnswerDemux>,
    yield_sink: Option<Arc<dyn FrameSink>>,
    recv_slab: Option<fn(&R) -> std::result::Result<SharedSlabRo, String>>,
) -> Result<()> {
    enum ReaderMsg {
        Command(Command),
        /// Drain a `SetVramCap` already registered on `vram_cap_controller` out-of-band.
        DrainVramCap(executor_api::SetVramCap),
        /// The state for the `Invoke` right behind it to go on from.
        PausedState(SharedSlabRo),
        Reply(Frame),
        CancelCleanup(String),
        DecodeError(String),
        Eof,
        IoError(io::Error),
    }

    let (tx, rx) = mpsc::channel::<ReaderMsg>();
    let cancel_reg = session.cancel_registry();
    let yield_reg = session.yield_registry();
    let reader_vram_cap = session.vram_cap_controller();
    let reader_worker_state = session.worker_state();
    let reader_demux = Arc::clone(&demux);
    let (llm_yield_sink, state_sink, ram_sink) = (yield_sink.clone(), yield_sink.clone(), yield_sink.clone());
    let (places, device) = (session.places.clone(), first_device_ordinal(&session.devices).unwrap_or(0));
    let _tells = yield_sink.clone().map(TellsSlower::through);
    let _copies = yield_sink.clone().map(|sink| TellsCopies::through(sink, session.worker_state(), device, places.clone()));
    let _vram_cap_applied = match yield_sink.clone() {
        Some(sink) => TellsVramCapApplied::through(
            session.vram_cap_controller(),
            sink,
            session.worker_state(),
            session.vram_authority(),
            device,
            places.clone(),
        ),
        None => {
            let reply_tx = tx.clone();
            TellsVramCapApplied::through_reply_fn(
                session.vram_cap_controller(),
                Arc::new(move |frame| {
                    let _ = reply_tx.send(ReaderMsg::Reply(frame));
                }),
                session.worker_state(),
                session.vram_authority(),
                device,
                places.clone(),
            )
        }
    };
    let reader_handle = std::thread::Builder::new()
        .name("gpu-worker-ipc-reader".into())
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
                            let slab_count = answer
                                .byte_grants
                                .iter()
                                .filter(|g| g.slab_fd)
                                .count();
                            let mut slabs = Vec::with_capacity(slab_count);
                            if slab_count > 0 {
                                let Some(recv_slab_fn) = recv_slab else {
                                    cancel_all_active(&cancel_reg);
                                    yield_reg.cancel_all();
                                    reader_demux.close();
                                    let _ = tx.send(ReaderMsg::IoError(io::Error::new(
                                        io::ErrorKind::Unsupported,
                                        "received Answer with slab_fd byte grants on a stream without SCM_RIGHTS support",
                                    )));
                                    break;
                                };
                                let mut recv_err = None;
                                for _ in 0..slab_count {
                                    match recv_slab_fn(&reader) {
                                        Ok(slab) => slabs.push(Arc::new(slab)),
                                        Err(err) => {
                                            recv_err = Some(err);
                                            break;
                                        }
                                    }
                                }
                                if let Some(err) = recv_err {
                                    cancel_all_active(&cancel_reg);
                                    yield_reg.cancel_all();
                                    reader_demux.close();
                                    let _ = tx.send(ReaderMsg::IoError(io::Error::other(format!(
                                        "failed receiving SCM_RIGHTS byte grant slab: {err}"
                                    ))));
                                    break;
                                }
                            }
                            reader_demux.deliver(DeliveredAnswer::new(answer, slabs));
                            continue;
                        }
                        match Command::decode(&raw) {
                            Ok(Command::Cancel(cancel)) => {
                                mark_cancelled(&cancel_reg, &cancel.request_id);
                                yield_reg.cancel(&cancel.request_id);
                                if tx.send(ReaderMsg::CancelCleanup(cancel.request_id)).is_err() {
                                    break;
                                }
                            }
                            Ok(Command::Yield(yield_cmd)) => {
                                yield_reg.request_clean_yield(
                                    &yield_cmd.request_id,
                                    yield_cmd.attempt_id,
                                );
                            }
                            Ok(Command::GiveBackRam(ram)) => {
                                if give_back_ram(ram) && let Some(sink) = &ram_sink {
                                    let idle = RUNNING_CALLS.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
                                    ActiveYieldRegistry::emit_residency_to_sink(&reader_worker_state, device, &places, sink, idle);
                                }
                            }
                            Ok(Command::SetVramCap(cmd)) => {
                                let cap = (cmd.gpu_memory_limit > 0).then_some(cmd.gpu_memory_limit);
                                reader_vram_cap.request_cap(cap, cmd.cap_seq);
                                if tx.send(ReaderMsg::DrainVramCap(cmd)).is_err() {
                                    break;
                                }
                            }
                            Ok(Command::ForgetProject(forget)) => {
                                // At once: the command itself waits for the call that runs. It clears what that one still has.
                                strassen::author::forget_saved_chats(&forget.project);
                                reader_worker_state.forget_project(&forget.project);
                                if tx.send(ReaderMsg::Command(Command::ForgetProject(forget))).is_err() {
                                    break;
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
                            Ok(cmd) => {
                                if let Some(recv) = recv_slab.filter(|_| matches!(&cmd, Command::Invoke(inv) if inv.resume_checkpoint)) {
                                    let msg = recv(&reader).map_or_else(
                                        |err| ReaderMsg::IoError(io::Error::other(format!("failed receiving a paused call's state: {err}"))),
                                        ReaderMsg::PausedState,
                                    );
                                    let failed = matches!(msg, ReaderMsg::IoError(_));
                                    if failed {
                                        cancel_all_active(&cancel_reg);
                                        yield_reg.cancel_all();
                                        reader_demux.close();
                                    }
                                    if tx.send(msg).is_err() || failed {
                                        break;
                                    }
                                }
                                match &cmd {
                                    Command::PrepareRequest(prep) => {
                                        let _ = acquire_cancel_flag(&cancel_reg, &prep.request_id);
                                    }
                                    Command::Invoke(inv) => {
                                        let _ = acquire_cancel_flag(&cancel_reg, &inv.request_id);
                                        yield_reg
                                            .note_queued_invoke(&inv.request_id, inv.attempt_id);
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
            ReaderMsg::PausedState(state) => session.resume_state = Some(state),
            ReaderMsg::DrainVramCap(cmd) => {
                if let Err(err) = session.on_drain_vram_cap(cmd, writer) {
                    result = Err(Error::Io(err));
                    break;
                }
            }
            ReaderMsg::Command(Command::Invoke(invoke))
                if llm_yield_sink.is_some()
                    && session.invoke_concurrency_mode(&invoke) == ConcurrencyMode::Multiplexed =>
            {
                let sink = Arc::clone(llm_yield_sink.as_ref().expect("checked Some"));
                if let Err(err) = session.execute_invoke::<io::Sink>(
                    *invoke,
                    ConcurrencyMode::Multiplexed,
                    InvokeSink::Async(sink),
                ) {
                    result = Err(Error::Io(err));
                    break;
                }
            }
            ReaderMsg::Command(cmd) => {
                if matches!(
                    cmd,
                    Command::Release(_) | Command::Map(_) | Command::Invoke(_) | Command::Start(_)
                ) {
                    session.wait_for_active_concurrent_llm();
                }
                match session.handle_command_with_writer(cmd, writer) {
                    Ok(Some(frame)) => {
                        let sent = match (session.paused_state.take(), &state_sink) {
                            (Some(state), Some(sink)) => send_with_state(&**sink, &frame, &state),
                            _ => write_frame(&mut *writer, &frame),
                        };
                        if let Err(err) = sent {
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
                }
            }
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
    session.wait_for_active_concurrent_llm();
    drop(_vram_cap_applied);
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
    let (answer_tx, answer_rx) = mpsc::channel::<DeliveredAnswer>();
    session.set_answer_receiver(answer_rx);
    let demux = Arc::new(AnswerDemux::new(Some(answer_tx)));
    serve_stream_split_impl(reader, writer, session, demux, None, None)
}

/// Run the `executor-api` frame loop with an owned writer and dedicated IPC reader thread,
/// enabling full-duplex `Request::ModelNeed` read-through fetch-on-miss on every loaded
/// `Checkpoint` while keeping `Command::Cancel` responsive out-of-band.
pub fn serve_stream_split_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
    reader: R, writer: W, session: &mut ExecutorSession,
) -> Result<()> { serve_stream_split_owned_with_slabs(reader, writer, session, None, None) }

/// Pre-release hook executed when a GPU parent parks to await child run(s) (`GEMINI-NEXT-11` §4 #5).
///
/// Paul's rule: cached weights stay resident until memory is actually needed. This hook verifies
/// the CUDA context is not poisoned, drains ONLY completed / pending stream-fenced ephemeral Rung-1
/// `PersistentPool` slabs (NEVER invoking Rung-2 weight eviction on an unpressured park), and emits
/// a fresh `ResidencyReport` ahead of `gpu_release` so the scheduler observes truthful live
/// physical free VRAM alongside retained warm models.
fn prepare_gpu_park_release(
    ws: &WorkerState,
    local_device: i32,
    sink: &Arc<dyn FrameSink>,
) -> std::result::Result<(), String> {
    if ws.is_cuda_poisoned() {
        return Err("CUDA context poisoned".to_owned());
    }
    #[cfg(feature = "cuda")]
    crate::gpu_residency::try_reclaim_pending_persistent_vram(local_device)
        .map_err(|err| format!("ephemeral VRAM drain before gpu_release failed: {err}"))?;
    ActiveYieldRegistry::emit_residency_to_sink(ws, local_device, &Places::default(), sink, false);
    Ok(())
}

fn serve_stream_split_owned_with_slabs<R: Read + Send + 'static, W: Write + Send + 'static>(
    reader: R, writer: W, session: &mut ExecutorSession,
    recv_slab: Option<fn(&R) -> std::result::Result<SharedSlabRo, String>>,
    send_slab: Option<SendSlab<W>>,
) -> Result<()> {
    let mut shared_writer = SharedWriter::new(writer).with_slabs(send_slab);
    let (answer_tx, answer_rx) = mpsc::channel::<DeliveredAnswer>();
    session.set_answer_receiver(answer_rx);
    let demux = Arc::new(AnswerDemux::new(Some(answer_tx)));
    let ipc_fetcher: Arc<dyn ObjectFetcher> = Arc::new(IpcObjectFetcher::for_served(
        shared_writer.frame_sink(),
        Arc::clone(&demux),
        Arc::clone(&session.request_seq),
        session.active_fetcher.served(),
    ));
    let stage_memo_ipc = crate::stage_memo::StageMemoIpcTransport::new(
        shared_writer.frame_sink(),
        Arc::clone(&demux),
        Arc::clone(&session.request_seq),
    );
    let wait_ws_release = session.worker_state();
    let wait_sink_release = shared_writer.frame_sink();
    let wait_ws_reacquire = session.worker_state();
    let wait_sink_reacquire = shared_writer.frame_sink();
    let wait_permit = Arc::new(
        crate::child_dispatch::IpcGpuReleasePermit::new(
            shared_writer.frame_sink(),
            Arc::clone(&demux),
            Arc::clone(&session.request_seq),
        )
        .with_hooks(
            Arc::new(move || prepare_gpu_park_release(&wait_ws_release, 0, &wait_sink_release)),
            Arc::new(move || {
                if wait_ws_reacquire.is_cuda_poisoned() {
                    return Err("CUDA context poisoned during child wait".to_owned());
                }
                #[cfg(feature = "cuda")]
                ActiveYieldRegistry::emit_residency_to_sink(
                    &wait_ws_reacquire,
                    0,
                    &Places::default(),
                    &wait_sink_reacquire,
                    false,
                );
                #[cfg(not(feature = "cuda"))]
                let _ = &wait_sink_reacquire;
                Ok(())
            }),
        ),
    );
    let child_dispatcher = crate::child_dispatch::IpcChildDispatcher::new(
        shared_writer.frame_sink(), Arc::clone(&demux), Arc::clone(&session.request_seq),
    ).with_wait_permit(wait_permit);
    session.set_stage_memo_ipc(Some(stage_memo_ipc));
    session.child_dispatcher = Some(child_dispatcher);
    let _fetcher_guard = session.active_fetcher.scoped(ipc_fetcher);
    let yield_sink = shared_writer.frame_sink();
    let res = serve_stream_split_impl(reader, &mut shared_writer, session, demux, Some(yield_sink), recv_slab);
    session.set_stage_memo_ipc(None);
    session.child_dispatcher = None;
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
    let res = serve_stream_split_owned_with_slabs(
        reader,
        stream,
        &mut session,
        Some(|s: &LocalStream| platform::shm::recv_slab_fd(s).map_err(|e| e.to_string())),
        Some(|s: &LocalStream, slab: &SharedSlabRo| platform::shm::send_slab_fd(s, slab).map_err(io::Error::from)),
    );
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
///
/// Construct `ExecutorSession` (including static built-in plugin registration) BEFORE dialing the
/// endpoint so any deterministic startup/registry failure exits before accept and surfaces as
/// `EndedBeforeStart` with full stderr instead of a post-connect `Connection reset by peer`
/// (`cr-454`).
pub fn serve_connect(endpoint: &Path, config: ServerConfig) -> Result<()> {
    let session = ExecutorSession::new(config);
    let stream = connect_local_stream(endpoint)?;
    serve_ipc_stream_with_session(stream, session)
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

    let explicit_vae = loaded
        .slots
        .iter()
        .find(|(k, _)| is_explicit_vae_slot_name(k) && !is_slot_unbound(invoke, k))
        .map(|(_, s)| Arc::clone(&s.checkpoint));
    let bundled_vae = checkpoint_has_bundled_vae(&active_dit).then(|| Arc::clone(&active_dit));
    let active_vae = explicit_vae
        .or(bundled_vae)
        .or_else(|| loaded.resolved_vae_checkpoint());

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

/// Open per-invoke `weights: true` checkpoints from an [`AppBinding`] (shared by
/// prompt expanders such as `flux3-klein` and `qwen-image-2`).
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
    for p in bind.slots.iter().filter_map(|s| s.store_path) {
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
            || bind.slots.iter().any(|s| s.name == param.as_str())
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
    // 1. Check embedded `tokenizer.json` asset in the TensorFS checkpoint, prioritizing components
    //    explicitly selected by `binding.components` and their scoped `{comp}_processor` /
    //    `{comp}_tokenizer` companions before falling back to other components.
    let mut ordered_comps = Vec::with_capacity(checkpoint.components().len());
    let mut seen_comps = BTreeSet::new();
    for raw in &binding.components {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        if let Some(comp) = checkpoint.header().component(name)
            && seen_comps.insert(comp.name.as_str())
        {
            ordered_comps.push(comp);
        }
        let scoped_proc = format!("{name}_processor");
        let scoped_tok = format!("{name}_tokenizer");
        for scoped in [scoped_proc.as_str(), scoped_tok.as_str()] {
            if let Some(comp) = checkpoint.header().component(scoped)
                && seen_comps.insert(comp.name.as_str())
            {
                ordered_comps.push(comp);
            }
        }
    }
    for comp in checkpoint.components() {
        if seen_comps.insert(comp.name.as_str()) {
            ordered_comps.push(comp);
        }
    }
    for comp in ordered_comps {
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
                    Ok(bytes) => match Tokenizer::from_json_bytes(&bytes) {
                        Ok(tok) => return Some(tok),
                        Err(e) => {
                            tracing::warn!(component = %comp.name, asset = %asset_name, "tokenizer refused: {e}")
                        }
                    },
                    Err(err) => {
                        let detail = strassen::internal::weights::describe_checkpoint_asset_error(
                            checkpoint, &comp.name, asset_name, err,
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
                        Ok(bytes) => match Tokenizer::from_json_bytes(&bytes) {
                            Ok(tok) => return Some(tok),
                            Err(e) => {
                                tracing::warn!(component = %comp.name, asset = %asset_name, "tokenizer refused: {e}")
                            }
                        },
                        Err(err) => {
                            let detail =
                                strassen::internal::weights::describe_checkpoint_asset_error(
                                    checkpoint, &comp.name, asset_name, err,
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
        let opened = store.view(&header_bytes, &own).map(|ck| if view.base.is_empty() { ck } else { ck.over(&view.base) });
        return opened.map_err(|e| match e {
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
    err: &executor_api::StagedInputError,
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
            paused_checkpoint: None,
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
    use tensorfs_tools::format::layout::{
        GROUP_STAGE_LM_HEAD, GROUP_STAGE_MTP, GROUP_STAGE_VISION, group_kind_for_id,
    };

    use strassen::prelude::{ModelInputs, Request, entrypoint};

    use super::*;
    use flux_3_klein::Flux3KleinConfig;

    fn align_chunk(offset: u64) -> u64 {
        let align = tensorfs::format::ALIGN;
        (offset + align - 1) & !(align - 1)
    }

    fn build_synthetic_klein_v2_header_cbor(
        cfg: &Flux3KleinConfig,
        sha_seed: u8,
        include_text_encoder: bool,
    ) -> Vec<u8> {
        use tensorfs::format::{
            COZY_ARCH_FLUX3_KLEIN_DIT, COZY_ARCH_QWEN3_VL_LM, ComponentV2,
            GROUP_PINNED_SHARED, GroupKind, GroupMeta,
        };

        let manifest = flux_3_klein::derive_manifest_from_author_forward(cfg)
            .expect("derive Flux3Klein manifest");
        let by_key: BTreeMap<&str, &strassen::manifest::ExpectedWeight> = manifest
            .weights
            .iter()
            .map(|w| (w.key.as_str(), w))
            .collect();

        let mut pinned_keys: Vec<&str> = Vec::new();
        let mut block_key_groups: Vec<Vec<&str>> = Vec::new();
        for grp in &manifest.groups {
            if grp.weights.is_empty() {
                continue;
            }
            match grp.kind {
                strassen::models::BlockGroupKind::PinnedShared => {
                    pinned_keys.extend(grp.weights.iter().map(String::as_str));
                }
                strassen::models::BlockGroupKind::StreamedBlock => {
                    block_key_groups.push(grp.weights.iter().map(String::as_str).collect());
                }
            }
        }

        let mut chunks: Vec<ObjectRef> = Vec::new();
        let mut tensors: Vec<Tensor> = Vec::new();
        let mut groups: BTreeMap<u32, GroupMeta> = BTreeMap::new();
        let mut tensor_groups: Vec<u32> = Vec::new();

        let mut push_group = |gid: u32, kind: GroupKind, keys: &[&str]| {
            if keys.is_empty() {
                return;
            }
            let chunk_idx = chunks.len() as u32;
            let mut cursor = 0u64;
            for &key in keys {
                let w = by_key[key];
                cursor = align_chunk(cursor);
                let shape: Vec<u64> = w.shape.to_u64_vec();
                let len = Dtype::BF16.byte_len(&shape).unwrap();
                tensors.push(Tensor {
                    key: w.key.clone(),
                    dtype: Dtype::BF16,
                    shape,
                    body: Body::Data(Location {
                        chunk: u64::from(chunk_idx),
                        offset: cursor,
                        length: len,
                    }),
                });
                tensor_groups.push(gid);
                cursor += len;
            }
            cursor = align_chunk(cursor);
            chunks.push(ObjectRef {
                sha256: format!("{:02x}{:062x}", sha_seed, chunk_idx),
                length: cursor,
            });
            groups.insert(
                gid,
                GroupMeta {
                    kind,
                    aligned_bytes: cursor,
                },
            );
        };

        push_group(GROUP_PINNED_SHARED, GroupKind::PinnedShared, &pinned_keys);
        for (b_idx, keys) in block_key_groups.iter().enumerate() {
            let b = b_idx as u32;
            push_group(b + 1, GroupKind::StreamedBlock { index: b }, keys);
        }

        let cfg_map = serde_json::to_value(cfg)
            .unwrap()
            .as_object()
            .unwrap()
            .clone();
        let mut components_v2 = vec![ComponentV2 {
            component: Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.36.0", "Flux3Transformer2DModel"),
                config: cfg_map,
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            },
            arch: COZY_ARCH_FLUX3_KLEIN_DIT.into(),
            groups,
            tensor_groups,
        }];

        if include_text_encoder {
            let te_chunk_idx = chunks.len() as u32;
            let te_len = Dtype::BF16.byte_len(&[4, 4]).unwrap();
            let te_chunk_len = align_chunk(te_len);
            chunks.push(ObjectRef {
                sha256: format!("{:02x}{:062x}", sha_seed.wrapping_add(1), te_chunk_idx),
                length: te_chunk_len,
            });
            components_v2.push(ComponentV2 {
                component: Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("transformers", "4.51.0", "Qwen3VLForConditionalGeneration"),
                    config: Config::new(),
                    tensors: vec![Tensor {
                        key: "token_embd.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(Location {
                            chunk: u64::from(te_chunk_idx),
                            offset: 0,
                            length: te_len,
                        }),
                    }],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                arch: COZY_ARCH_QWEN3_VL_LM.into(),
                groups: BTreeMap::from([(
                    GROUP_PINNED_SHARED,
                    GroupMeta {
                        kind: GroupKind::PinnedShared,
                        aligned_bytes: te_chunk_len,
                    },
                )]),
                tensor_groups: vec![GROUP_PINNED_SHARED],
            });
        }

        let header = Header::new_v2(chunks, None, components_v2, Metadata::new()).unwrap();
        header.to_cbor().unwrap()
    }

    fn build_synthetic_flux2_header_cbor() -> Vec<u8> {
        build_synthetic_klein_v2_header_cbor(&Flux3KleinConfig::distilled(), 0x10, false)
    }

    /// Synthetic non-Klein `cozytensors/2` `transformer` component header for testing
    /// cross-family and declared-binding weight validation without linking unmigrated crates.
    fn build_synthetic_foreign_transformer_header_cbor() -> Vec<u8> {
        use tensorfs::format::{ComponentV2, GROUP_PINNED_SHARED, GroupKind, GroupMeta};

        let shape = vec![64u64, 64u64];
        let len = Dtype::BF16.byte_len(&shape).unwrap();
        let chunk_len = align_chunk(len);
        let chunk = ObjectRef {
            sha256: "f".repeat(64),
            length: chunk_len,
        };
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
            config: Config::new(),
            tensors: vec![Tensor {
                key: "double_blocks.0.img_attn.qkv.weight".into(),
                dtype: Dtype::BF16,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: len,
                }),
            }],
            assets: BTreeMap::new(),
            config_file: None,
        };
        Header::new_v2(
            vec![chunk],
            None,
            vec![ComponentV2 {
                component: comp,
                arch: "cozy.foreign_dit/1".into(),
                groups: BTreeMap::from([(
                    GROUP_PINNED_SHARED,
                    GroupMeta {
                        kind: GroupKind::PinnedShared,
                        aligned_bytes: chunk_len,
                    },
                )]),
                tensor_groups: vec![GROUP_PINNED_SHARED],
            }],
            Metadata::new(),
        )
        .unwrap()
        .to_cbor()
        .unwrap()
    }

    #[test]
    fn a_checkpoints_request_carries_its_calls_id() {
        let item = CheckpointItem { output: "model".into(), model_id: "a/b".into(), revision: String::new(), tag: String::new(), variant: String::new() };
        let mut sent = Vec::new();
        ExecutorSession::new(ServerConfig::default()).send_checkpoint_item(&mut sent, "job-7", &item).unwrap();
        let sent: Value = serde_json::from_slice(&read_frame(&mut sent.as_slice()).unwrap().unwrap()).unwrap();
        assert_eq!((&sent["kind"], &sent["request_id"]), (&json!("checkpoint_item"), &json!("job-7")));
    }

    #[test]
    fn declared_checkpoint_binding_refuses_cross_family_weights() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.cozytensors");
        let foreign = dir.path().join("foreign.cozytensors");
        fs::write(&path, build_synthetic_flux2_header_cbor()).unwrap();
        fs::write(&foreign, build_synthetic_foreign_transformer_header_cbor()).unwrap();
        for (application, component, ckpt, expected_ok) in [
            ("flux_3_klein:app", "transformer", &path, true),
            ("flux_3_klein:app", "vae", &path, false),
            ("flux_3_klein:app", "transformer", &foreign, false),
        ] {
            let mut session = ExecutorSession::new(ServerConfig::default());
            let Command::Start(mut start) = sample_start_command() else { unreachable!() };
            start.application = application.into();
            assert!(session.handle_command(Command::Start(start)).unwrap().ok);
            let Command::Load(mut load) = sample_load_command(ckpt) else { unreachable!() };
            let binding = &mut load.models[0];
            binding.application = application.into();
            binding.model_parameter_name = "model".into();
            binding.model_binding_path = "generate.models.model".into();
            binding.components = vec![component.into()];
            let reply = session.handle_command(Command::Load(load)).unwrap();
            assert_eq!(reply.ok, expected_ok, "declared {application} {component}, supplied {:?}", ckpt.file_name());
            assert_eq!(session.constructions.contains_key("c1"), expected_ok);
        }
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
    fn declared_checkpoint_binding_checks_both_populated_klein_variants() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base.cozytensors");
        let turbo = dir.path().join("turbo.cozytensors");
        let foreign = dir.path().join("flux.cozytensors");
        fs::write(&base, build_synthetic_klein_base_header_cbor()).unwrap();
        fs::write(&turbo, build_synthetic_flux2_header_cbor()).unwrap();
        fs::write(&foreign, build_synthetic_foreign_transformer_header_cbor()).unwrap();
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
            application: "flux_3_klein:app".into(),
            package_interface: Default::default(),
            call_interfaces: vec![],
            constructions: vec![],
            memo: None,
            gpu_memory_limit: Some(6 * 1024 * 1024 * 1024),
            external_vram_cap_bytes: None,
            shared: false,
            display_limit: vec![],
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
            strengths: BTreeMap::new(),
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
            attempt_id: None,
            scope_id: None,
            worker_incarnation: 0,
            gpus: Vec::new(),
            group_generation: 0,
            vram_budget: None,
            host_ram_credit_bytes: None,
            nccl_bootstrap: None,
            store_leases: Vec::new(),
            resume_checkpoint: false,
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
        assert_eq!(report.total_tensors, 359);
        assert_eq!(report.block_count, 43);
        assert_eq!(report.vram_bytes, 6 * 1024 * 1024 * 1024);
        assert!(report.recommended_lookahead_depth >= 1);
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
        // Load, Map, Invoke, and Release each emit an authoritative Event::ResidencyReport.
        let residency_reports: Vec<&Frame> = all_frames
            .iter()
            .filter(|f| f.event == Some(Event::ResidencyReport))
            .collect();
        assert_eq!(residency_reports.len(), 4);
        assert!(
            residency_reports
                .iter()
                .all(|f| f.gpu_residency.first().is_some_and(|g| g.quiescent && !g.varena_poisoned)),
            "Load/Map/Invoke/Release ResidencyReports must report quiescent=true and varena_poisoned=false"
        );
        assert!(
            residency_reports[3]
                .gpu_residency
                .first()
                .is_some_and(|g| g.resident_models.is_empty()),
            "Release ResidencyReport must reflect cleared resident_models"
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
        let header_path = dir.path().join("klein.cozytensors");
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
                application: "flux_3_klein:app".into(),
                package_interface: iface_path,
                call_interfaces: vec![],
                constructions: vec![],
                memo: None,
                gpu_memory_limit: Some(6 * 1024 * 1024 * 1024),
                external_vram_cap_bytes: None,
                shared: false,
                display_limit: vec![],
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
        assert!(
            frames[3].detail.contains("single-image output schema"),
            "expected single-image schema refusal, got: {}",
            frames[3].detail
        );
        assert_eq!(frames[4].reply, "prepare_request");
        assert!(frames[4].ok, "num_images=1 must pass single-image schema: {}", frames[4].detail);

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

    fn build_synthetic_klein_base_header_cbor() -> Vec<u8> {
        build_synthetic_klein_v2_header_cbor(&Flux3KleinConfig::base(), 0x20, false)
    }

    fn build_synthetic_klein_with_text_encoder_header_cbor() -> Vec<u8> {
        build_synthetic_klein_v2_header_cbor(&Flux3KleinConfig::base(), 0x30, true)
    }

    #[test]
    fn on_load_binds_llm_text_encoder_with_root_store_fallback_and_marks_it_unservable() {
        let dir = tempfile::tempdir().unwrap();
        let store_root = dir.path().join("executor-root");
        fs::create_dir_all(&store_root).unwrap();
        let klein_path = dir.path().join("klein-unified.cozytensors");
        fs::write(&klein_path, build_synthetic_klein_with_text_encoder_header_cbor()).unwrap();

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
                    application: "flux_3_klein:app".into(),
                    package_interface: Default::default(),
                    call_interfaces: vec![],
                    constructions: vec![],
                    memo: None,
                    gpu_memory_limit: Some(24 * 1024 * 1024 * 1024),
                    external_vram_cap_bytes: None,
                    shared: false,
                    display_limit: vec![],
                    wasm_module: None,
                    wasm_sha256: None,
                }))
                .unwrap()
                .ok
        );

        let load_reply = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "klein-root-fallback".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    snapshot: klein_path.to_string_lossy().into_owned(),
                    store: String::new(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            })))
            .unwrap();
        assert!(load_reply.ok, "Load failed: {:?}", load_reply.detail);

        let loaded = session.constructions.get("klein-root-fallback").unwrap();
        let te = loaded.llm_te.as_ref().expect("flux3-klein binds an LLM text encoder");
        assert_eq!(te.binding.snapshot, klein_path);
        assert_eq!(te.binding.store.as_deref(), Some(store_root.as_path()));
        assert_eq!(te.binding.component.as_deref(), Some("text_encoder"));
        assert!(te.binding.checkpoint.is_some());
        assert!(te.unservable.is_some());
    }

    #[test]
    fn on_load_inline_view_ignores_conflicting_snapshot_and_store_file_binds_te() {
        use base64::Engine as _;

        let dir = tempfile::tempdir().unwrap();
        let store_root = dir.path().join("tfs-store");
        let _store = Store::shared(&store_root).unwrap();
        let header_cbor = build_synthetic_klein_with_text_encoder_header_cbor();
        let expected_sha = tensorfs::format::ObjectRef::of(&header_cbor).sha256;
        let klein_file = dir.path().join("klein-via-store.cozytensors");
        fs::write(&klein_file, &header_cbor).unwrap();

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
                    application: "flux_3_klein:app".into(),
                    package_interface: Default::default(),
                    call_interfaces: vec![],
                    constructions: vec![],
                    memo: None,
                    gpu_memory_limit: Some(24 * 1024 * 1024 * 1024),
                    external_vram_cap_bytes: None,
                    shared: false,
                    display_limit: vec![],
                    wasm_module: None,
                    wasm_sha256: None,
                }))
                .unwrap()
                .ok
        );

        // 1. Inline `view: Some(...)` with a stale/conflicting `.gguf` `snapshot` MUST bind the
        //    exact view checkpoint and canonicalize `te.binding.snapshot` to `sha256:<view_sha>`
        //    so the conflicting snapshot never leaks into `stage_memo` keys or logs.
        let view_reply = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "klein-inline-view".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    model: "flux3-klein".into(),
                    snapshot: "/tmp/stale-conflicting.gguf".into(),
                    store: store_root.to_string_lossy().into_owned(),
                    view: Some(executor_api::View {
                        header: base64::engine::general_purpose::STANDARD.encode(&header_cbor),
                        own: Vec::new(),
                        base: String::new(),
                    }),
                    ..Default::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            })))
            .unwrap();
        assert!(view_reply.ok, "inline view Load failed: {:?}", view_reply.detail);
        let view_te = session
            .constructions
            .get("klein-inline-view")
            .unwrap()
            .llm_te
            .as_ref()
            .expect("inline view must bind LLM text encoder");
        assert_eq!(
            view_te.binding.snapshot,
            PathBuf::from(format!("sha256:{expected_sha}"))
        );
        assert_eq!(
            view_te
                .binding
                .checkpoint
                .as_ref()
                .map(|ck| ck.id().sha256.as_str()),
            Some(expected_sha.as_str())
        );
        assert_eq!(view_te.binding.component.as_deref(), Some("text_encoder"));
        assert!(view_te.binding.weights_fingerprint.is_some());
        assert_eq!(view_te.binding.model_name.as_deref(), Some("flux3-klein"));

        // 2. Thin `.cozytensors` file passed via `binding.store` with empty `binding.snapshot`
        //    MUST still populate `TeBinding.checkpoint`, `snapshot`, `weights_fingerprint`, and `model_name`.
        let store_file_reply = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "klein-store-file".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    model: "flux3-klein-file".into(),
                    snapshot: String::new(),
                    store: klein_file.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            })))
            .unwrap();
        assert!(
            store_file_reply.ok,
            "thin store-file Load failed: {:?}",
            store_file_reply.detail
        );
        let file_te = session
            .constructions
            .get("klein-store-file")
            .unwrap()
            .llm_te
            .as_ref()
            .expect("thin .cozytensors file bound via store must bind LLM text encoder");
        assert_eq!(file_te.binding.snapshot, klein_file);
        assert_eq!(
            file_te
                .binding
                .checkpoint
                .as_ref()
                .map(|ck| ck.id().sha256.as_str()),
            Some(expected_sha.as_str())
        );
        assert_eq!(file_te.binding.component.as_deref(), Some("text_encoder"));
        assert!(file_te.binding.weights_fingerprint.is_some());
        assert_eq!(file_te.binding.model_name.as_deref(), Some("flux3-klein-file"));
    }

    #[test]
    fn a_lora_shares_the_session_of_its_model() {
        use base64::Engine as _;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("store");
        let _store = Store::shared(&root).unwrap();
        let mut session = ExecutorSession::new(ServerConfig { default_vram_bytes: 24 << 30, root: Some(root.clone()), ..ServerConfig::default() });
        let Command::Start(mut start) = sample_start_command() else { unreachable!() };
        start.application = "flux_3_klein:app".into();
        assert!(session.handle_command(Command::Start(start)).unwrap().ok);

        let (own, other) = (build_synthetic_klein_base_header_cbor(), build_synthetic_klein_with_text_encoder_header_cbor());
        let id = |header: &[u8]| format!("sha256:{}", tensorfs::format::ObjectRef::of(header).sha256);
        // As the engine composes one: the model's tensors under a header that differs with each LoRA and strength.
        let view = |lora: &str, base: String| {
            let mut header = tensorfs::format::Header::from_cbor(&own).unwrap();
            header.metadata.insert("lora".into(), lora.into());
            executor_api::View { header: base64::engine::general_purpose::STANDARD.encode(header.to_cbor().unwrap()), own: vec![], base }
        };
        let mut load = |name: &str, snapshot: Option<&[u8]>, view: Option<executor_api::View>| {
            let file = dir.path().join(format!("{name}.cozytensors"));
            if let Some(header) = snapshot {
                fs::write(&file, header).unwrap();
            }
            let model = Binding {
                model_binding_path: "generate.models.model".into(),
                application: "flux_3_klein:app".into(),
                snapshot: if snapshot.is_some() { file.to_string_lossy().into_owned() } else { String::new() },
                store: root.to_string_lossy().into_owned(),
                view,
                ..Default::default()
            };
            let load = Load {
                construction: name.into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![model],
                attention_pin: String::new(),
                store_leases: vec![],
            };
            let reply = session.handle_command(Command::Load(Box::new(load))).unwrap();
            assert!(reply.ok, "{name}: {:?}", reply.detail);
        };
        load("model", Some(&own), None);
        load("lora a", None, Some(view("a", id(&own))));
        load("lora b", None, Some(view("b", id(&own))));
        load("another model", Some(&other), None);
        load("its lora", None, Some(view("a", id(&other))));
        // Without a base it counts as a model of its own.
        load("no base", None, Some(view("c", String::new())));

        let shares = |a: &str, b: &str| Arc::ptr_eq(&session.constructions[a].warm_runner, &session.constructions[b].warm_runner);
        assert!(shares("model", "lora a") && shares("model", "lora b"));
        for (a, b) in [("model", "another model"), ("model", "its lora"), ("model", "no base"), ("lora a", "no base")] {
            assert!(!shares(a, b), "{a} and {b}");
        }
        assert!(shares("another model", "its lora"));

        let told: BTreeMap<_, _> = session.places.resident(&session.vram_authority, &[0]).into_iter().map(|model| (model.construction, model.session)).collect();
        assert!(told["model"] != 0 && told["model"] == told["lora a"] && told["model"] != told["another model"], "{told:?}");
    }

    #[test]
    fn every_registered_builtin_accepts_only_its_own_detected_family() {
        let registry = crate::plugin_host::PluginRegistry::default_builtin();
        let doc = crate::describe::interface_for_application(&registry, "flux_3_klein:app")
            .expect("flux_3_klein:app");
        let own = ResolvedCheckpoint::new("flux3-klein", "flux3-klein", "transformer");
        assert!(foreign_weights_detail(&registry, Some(&doc), &own).is_none());
        for foreign in ["flux2", "qwen-image-2", "sdxl", "minimax-h3"] {
            let weights = ResolvedCheckpoint::new(foreign, foreign, "model");
            assert!(
                foreign_weights_detail(&registry, Some(&doc), &weights).is_some(),
                "flux_3_klein:app must refuse {foreign} weights"
            );
        }
        for unknown_doc in [
            json!({"format": "cozy.package/1"}),
            json!({"family": "acme-net"}),
        ] {
            assert!(foreign_weights_detail(&registry, Some(&unknown_doc), &own).is_none());
        }

        // BiRefNet accepts only `bi-ref-net` weights and refuses foreign checkpoints.
        let biref_doc = crate::describe::interface_for_application(&registry, "birefnet:app")
            .expect("birefnet:app");
        let biref_own = ResolvedCheckpoint::new("bi-ref-net", "birefnet-swin-l", "model");
        assert!(foreign_weights_detail(&registry, Some(&biref_doc), &biref_own).is_none());
        for foreign in ["flux3-klein", "qwen-image-2", "minimax-h3", "llm"] {
            let weights = ResolvedCheckpoint::new(foreign, foreign, "model");
            assert!(
                foreign_weights_detail(&registry, Some(&biref_doc), &weights).is_some(),
                "birefnet:app must refuse {foreign} weights"
            );
        }
        assert!(
            foreign_weights_detail(&registry, Some(&doc), &biref_own).is_some(),
            "flux_3_klein:app must refuse bi-ref-net weights"
        );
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
            strengths: BTreeMap::new(),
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
            attempt_id: None,
            scope_id: None,
            worker_incarnation: 0,
            gpus: Vec::new(),
            group_generation: 0,
            vram_budget: None,
            host_ram_credit_bytes: None,
            nccl_bootstrap: None,
            store_leases: Vec::new(),
            resume_checkpoint: false,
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
    fn server_config_default_enables_live_sm_auto_detect() {
        let cfg = ServerConfig::default();
        assert!(!cfg.target_arch_explicit);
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

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "warns", summary = "Answers with a warning")]
    struct WarnsInputs {
        prompt: String,
    }

    #[entrypoint(package = "_/test-warns")]
    async fn warns(req: &mut Request<'_>, _args: WarnsInputs) -> strassen::AuthorResult<Value> {
        req.warn("images", "one is too dark to read");
        Ok(json!({"text": "ok"}))
    }

    /// What a request asked for in vain reaches the engine: a field its function doesn't use, and
    /// what a language model says from its worker thread.
    #[test]
    fn an_ignored_field_and_a_models_warning_reach_the_engine() {
        let request = json!({"prompt": "test", "lora_mode": "bake"});
        let prepared = prepare_plugin_for_test("flux3-klein", "generate", "flux-3-klein-9b-distilled", &request).unwrap();

        let mut registry = strassen::author::OperationRegistry::new();
        registry.register(&WARNS_REGISTRATION).unwrap();
        let engine = strassen::Engine::cpu(strassen::SmArch::Sm120);
        let store = Arc::new(strassen::author::CheckpointWeightStore::new());
        let worker = strassen_model::WorkerLlmHost::open_mounted(engine, None, store, "model", BTreeMap::new(), BTreeMap::new(), None).unwrap();
        let job = strassen_model::LlmWorkerJob {
            request_id: 1,
            package: "_/test-warns".into(),
            entrypoint: "warns".into(),
            expected_schema_hash: Some(WARNS_REGISTRATION.schema_hash()),
            payload: json!({"prompt": "test"}),
            decoded_input: None,
            registry: Arc::new(registry),
            authority_scope: None,
            cancel: Arc::new(AtomicBool::new(false)),
            loras: strassen::adapter::LoraSet::empty_arc(),
            staged_media: Vec::new(),
            staged_media_digests: BTreeMap::new(),
            staged_image_max_edge: None,
            staged_videos: Vec::new(),
            resolved_slot_configs: BTreeMap::new(),
            prepared_resources: BTreeMap::new(),
            folder: None,
        };
        let mut rows = prepared.adjustments;
        rows.extend(worker.submit_and_stream(job, |_| {}).unwrap().warnings);

        let line = serde_json::to_vec(&attach_frame_adjustments(Frame::default(), &rows)).unwrap();
        let read: Frame = serde_json::from_slice(&line).unwrap();
        let read: Vec<_> = read.adjustment_rows().map(|row| row.unwrap()).collect();
        let said: Vec<_> = read.iter().map(|row| (row.field.as_str(), row.kind.as_str(), row.requested.as_str(), row.reason.as_str())).collect();
        assert_eq!(said, [
            ("lora_mode", "ignored", "bake", "`flux3-klein/generate` doesn't use this field"),
            ("images", "warn", "", "one is too dark to read"),
        ]);
    }

    #[test]
    fn cr366_explicit_image_sizes_snap_and_clamp_with_adjustment_warning() {
        let p_k = prepare_plugin_for_test(
            "flux3-klein",
            "generate",
            "flux-3-klein-9b-distilled",
            &json!({"prompt": "test", "width": 1000, "height": 1000}),
        )
        .unwrap();
        assert_eq!((p_k.features["width"].as_u64(), p_k.features["height"].as_u64()), (Some(1008), Some(1008)));
        assert_eq!(p_k.adjustments.len(), 1);
        assert_eq!(p_k.adjustments[0]["field"], "size");
        assert_eq!(p_k.adjustments[0]["kind"], "adjusted");

        let (clamped_u64_w, clamped_u64_h, clamped_warn) =
            strassen_media::SizeRule::new(32, 64, 4096)
                .snap_explicit_size(9_999_999_999_u64, 12);
        assert_eq!((clamped_u64_w, clamped_u64_h), (4096, 64));
        assert!(clamped_warn.is_some());

        let p_exact = prepare_plugin_for_test(
            "flux3-klein",
            "generate",
            "flux-3-klein-9b-distilled",
            &json!({"prompt": "test", "width": 1024, "height": 1024}),
        )
        .unwrap();
        assert_eq!((p_exact.features["width"].as_u64(), p_exact.features["height"].as_u64()), (Some(1024), Some(1024)));
        assert!(p_exact.adjustments.is_empty());

        assert!(
            prepare_plugin_for_test("flux3-klein", "generate", "flux-3-klein-9b-distilled", &json!({"prompt": "test", "width": 0}))
                .is_err()
        );
        assert!(
            prepare_plugin_for_test("flux3-klein", "generate", "flux-3-klein-9b-distilled", &json!({"prompt": "test", "height": -5}))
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
        let f3_default = prepare_plugin_for_test("flux3-klein", "generate_turbo", "flux-3-klein-9b", &json!({"prompt": "test"})).unwrap();
        assert_eq!(wh(&f3_default), (2048, 2048));
        assert_eq!(f3_default.features["turbo"], json!(true));
        let f3_1mp = prepare_plugin_for_test("flux3-klein", "generate_turbo", "flux-3-klein-9b", &json!({"prompt": "test", "megapixels": 1})).unwrap();
        assert_eq!(wh(&f3_1mp), (1024, 1024));
        let f3_4mp = prepare_plugin_for_test("flux3-klein", "generate_turbo", "flux-3-klein-9b", &json!({"prompt": "test", "megapixels": 4})).unwrap();
        assert_eq!(wh(&f3_4mp), (2048, 2048));
        let f3_2_3 = prepare_plugin_for_test("flux3-klein", "generate", "flux-3-klein-9b", &json!({"prompt": "test", "aspect_ratio": "2:3", "megapixels": 4})).unwrap();
        assert_eq!(wh(&f3_2_3), (1664, 2496));
        let f3_up = prepare_plugin_for_test("flux3-klein", "upscale", "flux-3-klein-9b", &json!({"image": {"asset": "img-0"}})).unwrap();
        assert_eq!(wh(&f3_up), (2048, 2048));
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

        let primary_path = dir.path().join("klein_model.cbor");
        let base_cbor = build_synthetic_klein_base_header_cbor();
        let base_hdr = Header::from_cbor(&base_cbor).unwrap();
        let mut primary_vae_cfg = Config::new();
        primary_vae_cfg.insert("source".into(), json!("primary_model_vae"));
        let mut primary_comps_v2: Vec<tensorfs::format::ComponentV2> = base_hdr
            .components()
            .iter()
            .map(|c| {
                let tensor_groups = c
                    .tensors
                    .iter()
                    .map(|t| base_hdr.tensor_group_id(&c.name, &t.key).unwrap())
                    .collect();
                tensorfs::format::ComponentV2 {
                    component: c.clone(),
                    arch: base_hdr.component_arch(&c.name).unwrap().to_owned(),
                    groups: base_hdr.component_groups(&c.name).unwrap().clone(),
                    tensor_groups,
                }
            })
            .collect();
        primary_comps_v2.push(tensorfs::format::ComponentV2 {
            component: Component {
                name: "vae".into(),
                class: ClassRef::new("cozy", "0.1.0", "AutoencoderKLFlux2"),
                config: primary_vae_cfg,
                tensors: vec![],
                assets: BTreeMap::new(),
                config_file: None,
            },
            arch: tensorfs::format::COZY_ARCH_AUTOENCODER_KL.into(),
            groups: BTreeMap::new(),
            tensor_groups: Vec::new(),
        });
        let primary_hdr = Header::new_v2(
            base_hdr.chunks.to_vec(),
            None,
            primary_comps_v2,
            Metadata::new(),
        )
        .unwrap();
        fs::write(&primary_path, primary_hdr.to_cbor().unwrap()).unwrap();

        let vae_path = dir.path().join("explicit_vae.cbor");
        let mut explicit_vae_cfg = Config::new();
        explicit_vae_cfg.insert("source".into(), json!("explicit_companion_vae"));
        let vae_hdr = Header::new_v2(
            vec![],
            None,
            vec![tensorfs::format::ComponentV2 {
                component: Component {
                    name: "vae".into(),
                    class: ClassRef::new("cozy", "0.1.0", "AutoencoderKLFlux2"),
                    config: explicit_vae_cfg,
                    tensors: vec![],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                arch: tensorfs::format::COZY_ARCH_AUTOENCODER_KL.into(),
                groups: BTreeMap::new(),
                tensor_groups: Vec::new(),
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
                    application: "flux_3_klein:app".into(),
                    package_interface: Default::default(),
                    call_interfaces: vec![],
                    constructions: vec![],
                    memo: None,
                    gpu_memory_limit: Some(24 * 1024 * 1024 * 1024),
                    external_vram_cap_bytes: None,
                    shared: false,
                    display_limit: vec![],
                    wasm_module: None,
                    wasm_sha256: None,
                }))
                .unwrap()
                .ok
        );

        let load = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "c-klein-vae-priority".into(),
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
            .get("c-klein-vae-priority")
            .expect("loaded construction");
        let chosen_vae = loaded
            .resolved_vae_checkpoint()
            .expect("resolved VAE checkpoint must be populated");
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
    fn on_start_falls_back_to_embedded_builtin_manifest_offline() {
        let mut session = ExecutorSession::new(ServerConfig::default());
        let reply = session
            .handle_command(Command::Start(Start {
                devices: "cuda:0".into(),
                application: "flux_3_klein:app".into(),
                package_interface: PathBuf::new(),
                call_interfaces: vec![],
                constructions: vec![],
                memo: None,
                gpu_memory_limit: Some(6 * 1024 * 1024 * 1024),
                external_vram_cap_bytes: None,
                shared: false,
                display_limit: vec![],
                wasm_module: None,
                wasm_sha256: None,
            }))
            .expect("start reply");
        assert!(reply.ok);
        let iface = session
            .package_interface
            .as_ref()
            .expect("built-in application must fall back to runtime-described manifest offline");
        // cr-426 Step B + #5469 invariant: runtime-internal lookups preserve every verified
        // 16-hex `OperationDescriptor::schema_hash` on `package_interface`.
        for (op, expected) in [
            ("generate", flux_3_klein::GENERATE.schema_hash()),
            ("generate_turbo", flux_3_klein::GENERATE_TURBO.schema_hash()),
            ("image", flux_3_klein::IMAGE.schema_hash()),
            ("upscale", flux_3_klein::UPSCALE.schema_hash()),
        ] {
            let func = iface["functions"]
                .as_array()
                .expect("functions")
                .iter()
                .find(|f| f["name"] == op)
                .unwrap_or_else(|| panic!("missing {op} on start interface"));
            assert_eq!(
                func["schema_hash"].as_str(),
                Some(format!("{expected:016x}").as_str()),
                "on_start fallback must preserve exact 16-hex schema_hash for {op}"
            );
        }
        let (_, binding_iface) = resolve_binding_app_and_interface(
            session.plugin_host.registry(),
            &[executor_api::Binding {
                application: "flux_3_klein:app".into(),
                ..Default::default()
            }],
            "",
            None,
        );
        assert_eq!(binding_iface.as_ref(), Some(iface));
        assert!(is_llm_application("qwen3:app"));
        assert!(is_llm_application("qwen3_5:app"));
        assert!(is_llm_application("qwen4:app"));
        assert!(!is_llm_application("flux_3_klein:app"));
        assert!(!is_llm_application("birefnet:app"));
        assert_eq!(
            session.resolve_output_schema("image"),
            OutputSchema::Single("image".into())
        );
    }

    #[test]
    fn on_load_refuses_manifest_declaring_field_missing_from_model_app_request_before_download() {
        let dir = tempfile::tempdir().unwrap();
        let bad_manifest_path = dir.path().join("bad-klein.json");
        let bad_manifest = json!({
            "format": "cozy.package/1",
            "application": "flux_3_klein:app",
            "family": "flux3-klein",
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
                application: "flux_3_klein:app".into(),
                devices: String::new(),
                package_interface: PathBuf::new(),
                call_interfaces: Default::default(),
                constructions: vec![],
                memo: None,
                gpu_memory_limit: Some(6 * 1024 * 1024 * 1024),
                external_vram_cap_bytes: None,
                shared: false,
                display_limit: vec![],
                wasm_module: None,
                wasm_sha256: None,
            }))
            .expect("start reply");
        assert!(start_reply.ok);

        let load_reply = session
            .handle_command(Command::Load(Box::new(executor_api::Load {
                construction: "klein-bad".into(),
                tensorfs: None,
                actor: String::new(),
                devices: String::new(),
                models: vec![executor_api::Binding {
                    model_parameter_name: "model".into(),
                    application: "flux_3_klein:app".into(),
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
        for ep in ["generate", "generate_turbo"] {
            let prep = prepare_plugin_for_test("flux3-klein", ep, "flux-3-klein-9b", &calcifer_payload)
                .unwrap_or_else(|e| panic!("flux3-klein/{ep} rejected Calcifer structured prompt: {e}"));
            assert!(
                prep.hints.output_meta.prompt.contains("A red fox standing in fresh powder snow"),
                "prompt mismatch: {:?}",
                prep.hints.output_meta.prompt
            );
        }
        // Canvas `image` entrypoint accepts Calcifer structured prompts and strictly rejects unknown `steps`.
        let calcifer_image_payload = json!({
            "prompt": {
                "references": [],
                "text": "A red fox standing in fresh powder snow"
            },
            "aspect_ratio": "1:1",
            "seed": 42
        });
        let img_prep = prepare_plugin_for_test("flux3-klein", "image", "flux-3-klein-9b", &calcifer_image_payload)
            .unwrap_or_else(|e| panic!("flux3-klein/image rejected Calcifer structured prompt: {e}"));
        assert!(
            img_prep.hints.output_meta.prompt.contains("A red fox standing in fresh powder snow"),
            "prompt mismatch: {:?}",
            img_prep.hints.output_meta.prompt
        );
        assert!(
            prepare_plugin_for_test("flux3-klein", "image", "flux-3-klein-9b", &calcifer_payload).is_err(),
            "flux3-klein/image must still reject undeclared field `steps`"
        );
        let bad = json!({ "prompt": 42 });
        assert!(prepare_plugin_for_test("flux3-klein", "generate", "flux-3-klein-9b", &bad).is_err());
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
                external_vram_cap_bytes: None,
                shared: false,
                display_limit: Vec::new(),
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
                external_vram_cap_bytes: None,
                shared: false,
                display_limit: Vec::new(),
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
                external_vram_cap_bytes: None,
                shared: false,
                display_limit: vec![20 * gib],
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
                external_vram_cap_bytes: None,
                shared: false,
                display_limit: Vec::new(),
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
                external_vram_cap_bytes: None,
                shared: false,
                display_limit: Vec::new(),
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
                external_vram_cap_bytes: None,
                shared: false,
                display_limit: Vec::new(),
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
        let p_default = prepare_plugin_for_test(
            "flux3-klein",
            "image",
            "flux-3-klein-base",
            &json!({"prompt": "test"}),
        )
        .unwrap();
        assert_eq!(p_default.features["turbo"], json!(true));
        let p_false = prepare_plugin_for_test(
            "flux3-klein",
            "image",
            "flux-3-klein-base",
            &json!({"prompt": "test", "turbo": false}),
        )
        .unwrap();
        assert_eq!(p_false.features["turbo"], json!(false));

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
                role: SlotRole::Primary,
                component: None,
                snapshot_path: None,
                store_path: None,
                tokenizers: BTreeMap::new(),
            },
        );
        slots.insert(
            "image.models.model".into(),
            LoadedSlot {
                slot_name: "image.models.model".into(),
                checkpoint: Arc::clone(&model_ck),
                role: SlotRole::Companion,
                component: None,
                snapshot_path: None,
                store_path: None,
                tokenizers: BTreeMap::new(),
            },
        );

        let mut loaded = LoadedConstruction {
            application: String::new(),
            package_interface: None,
            spec: None,
            capabilities: EntrypointCapabilities::DEFAULT,
            model: ResolvedCheckpoint::new(
                "flux3-klein",
                "flux-3-klein-distilled",
                "transformer",
            ),
            execution_regime: None,
            weight_layout: None,
            primary_checkpoint: Arc::clone(&full_ck),
            llm_te: None,
            slots,
            store_root: None,
            warm_runner: Arc::new(ConstructionWarmCache::new()),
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
            strengths: BTreeMap::new(),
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
            attempt_id: None,
            scope_id: None,
            worker_incarnation: 0,
            gpus: Vec::new(),
            group_generation: 0,
            vram_budget: None,
            host_ram_credit_bytes: None,
            nccl_bootstrap: None,
            store_leases: Vec::new(),
            resume_checkpoint: false,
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
        loaded.slots.insert(
            "image.models.vae".into(),
            LoadedSlot {
                slot_name: "image.models.vae".into(),
                checkpoint: Arc::clone(&explicit_vae_ck),
                role: SlotRole::Companion,
                component: None,
                snapshot_path: None,
                store_path: None,
                tokenizers: BTreeMap::new(),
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
            map_strassen_invoke_err(Error::OutOfMemory(OutOfMemory::gpu("cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY (CUresult 2)"))),
            "req-1".into(),
            "fibo-2-dev",
            46,
            0,
            t0,
        )
        .unwrap();
        let oom_out = oom_frame.outcome.unwrap();
        assert_eq!(oom_out.code, "device_out_of_memory");
        assert_eq!(oom_out.message, "The GPU ran out of memory: use a smaller size or a larger GPU.");
        assert!(oom_out.traceback.contains("cuMemAlloc_v2 failed"), "{}", oom_out.traceback);

        let short = Shortage { asked: Some(3 << 30), limit: Some(1 << 30), ..Shortage::of(Memory::Ram, ShortAt::HostRamTier) };
        let ram = map_strassen_invoke_err(Error::OutOfMemory(OutOfMemory { short, detail: "tensor 7".into() }));
        let ram = invoke_error_to_frame(ram, "req-ram".into(), "fibo-2-dev", 46, 0, t0).unwrap();
        assert_eq!(ram.short, Some(short));
        let ram = ram.outcome.unwrap();
        assert_eq!((ram.terminal.as_str(), ram.code.as_str()), ("failed", "host_out_of_memory"));
        assert!(ram.message.starts_with("The run ran out of RAM (3.00 GiB asked for, 1.00 GiB is Cozy's limit on this machine)"), "{}", ram.message);

        // A GPU that wasn't given back: what to do, and the reason beside it. One that broke on the way still ends its worker.
        let handover = |why: &str| {
            let err = map_strassen_invoke_err(Error::GpuHandover(why.into()));
            invoke_error_to_frame(err, "req-call".into(), "fibo-2-dev", 46, 0, t0).unwrap()
        };
        let lost = handover("gpu_reacquire IPC demux closed");
        assert!(lost.quiescent && lost.short.is_none());
        let lost = lost.outcome.unwrap();
        assert_eq!(lost.code, "gpu_handover_failed");
        assert!(lost.message.ends_with("start it again.") && lost.traceback.ends_with("IPC demux closed"), "{lost:?}");
        let broken = handover("CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)");
        assert!(!broken.quiescent && broken.outcome.unwrap().code == CUDA_CONTEXT_POISONED_CODE);

        let te_frame = invoke_error_to_frame(
            map_strassen_invoke_err(Error::TextEncoder("failed to prepare text encoder metadata/tokenizer".into())),
            "req-2".into(),
            "fibo-2-dev",
            46,
            0,
            t0,
        )
        .unwrap();
        assert_eq!(te_frame.outcome.unwrap().code, "text_encoder_failed");

        // A conversation longer than its model reads says so in words, by its own code.
        let long = strassen_model::ModelError::InvalidInput(
            strassen::AuthorError::ContextLengthExceeded { prompt: 50_000, limit: 40_960, on_card: true }.to_string(),
        );
        let long = map_strassen_invoke_err(crate::plugin_host::model_error_to_strassen(long));
        let long = invoke_error_to_frame(long, "req-long".into(), "qwen3", 1, 0, t0).unwrap().outcome.unwrap();
        assert_eq!(long.code, CONTEXT_LENGTH_EXCEEDED);
        assert_eq!(
            long.message,
            "the conversation is 50000 tokens and this model reads at most 40960 on this GPU. Start a new one."
        );

        // A function's own no comes out as a refusal of the request, in the function's words alone.
        let no = strassen_model::ModelError::InvalidInput(format!("{}: Describe the new Look.", strassen::AuthorError::REFUSED));
        let no = map_strassen_invoke_err(crate::plugin_host::model_error_to_strassen(no));
        let no = invoke_error_to_frame(no, "req-no".into(), "_/character", 0, 0, t0).unwrap().outcome.unwrap();
        assert_eq!([&no.terminal, &no.origin, &no.code, &no.message], ["refused", "request", "request_refused", "Describe the new Look."]);

        // A plugin's typed `LlmUnavailable` is refused as `llm_unavailable`, never a generic failure.
        let llm_frame = invoke_error_to_frame(
            map_strassen_invoke_err(crate::plugin_host::model_error_to_strassen(
                strassen_model::ModelError::LlmUnavailable(LlmUnavailable),
            )),
            "req-llm".into(),
            "fibo-2-dev",
            46,
            0,
            t0,
        )
        .unwrap();
        let llm_out = llm_frame.outcome.unwrap();
        assert_eq!((llm_out.terminal.as_str(), llm_out.code.as_str()), ("refused", LlmUnavailable::CODE));
        assert_eq!(llm_out.message, LlmUnavailable.to_string());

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
            map_strassen_invoke_err(Error::OutOfMemory(OutOfMemory::gpu(
                "cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY (CUresult 2)",
            ))),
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

        // 4. Innocent non-CUDA errors with digits / "oxide" do NOT trigger poisoning.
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
                    msg.contains("does not declare Metal backend support"),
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

    #[test]
    fn vram_pressure_eviction_demotes_lru_siblings_uniformly_from_verified_peak() {
        let (gib, mib) = (1024u64 * 1024 * 1024, 1024u64 * 1024);
        let prof = |total, pinned, blk, tiled| RegimeWeightProfile {
            total_weight_bytes: total,
            pinned_weight_bytes: pinned,
            max_block_bytes: blk,
            tiled_activation_bytes: tiled,
        };
        // 80 GB H100, 24 GB RTX 4090, and 192 GB B200 all derive directly from RegimeWeightProfile (zero magic cliffs).
        assert_eq!(regime_required_free_vram_bytes(prof(24 * gib, 2 * gib, 512 * mib, 2 * gib), varena::ExecutionRegime::FullResident, 6 * gib, 0, false, 80 * gib), 30 * gib);
        assert_eq!(regime_required_free_vram_bytes(prof(6 * gib, 512 * mib, 256 * mib, 512 * mib), varena::ExecutionRegime::FullResident, gib, 0, false, 24 * gib), 7 * gib);
        assert_eq!(regime_required_free_vram_bytes(prof(110 * gib, 4 * gib, 2 * gib, 4 * gib), varena::ExecutionRegime::FullResident, 10 * gib, 0, false, 192 * gib), 120 * gib);
    }

    #[test]
    fn vram_pressure_eviction_respects_streaming_verified_peak_caps_to_total_vram_and_spares_host_ram_siblings() {
        let gib = 1024u64 * 1024 * 1024;
        let profile = RegimeWeightProfile { total_weight_bytes: 30 * gib, pinned_weight_bytes: 2 * gib, max_block_bytes: gib, tiled_activation_bytes: 2 * gib };
        // 30 GiB streaming model in DoubleBuffered regime on 24 GiB GPU: pinned (2) + 2*block (2) + act (4) = 8 GiB.
        assert_eq!(regime_required_free_vram_bytes(profile, varena::ExecutionRegime::DoubleBuffered, 4 * gib, 0, false, 24 * gib), 8 * gib);
        // Warm DoubleBuffered caps resident weights at weight_target (4 GiB) -> exact 4 GiB activation headroom.
        assert_eq!(regime_required_free_vram_bytes(profile, varena::ExecutionRegime::DoubleBuffered, 4 * gib, 30 * gib, true, 24 * gib), 4 * gib);
        // Regime peak exceeding usable VRAM caps cleanly at `total - 1 GiB`.
        assert_eq!(regime_required_free_vram_bytes(profile, varena::ExecutionRegime::DoubleBuffered, 20 * gib, 0, false, 24 * gib), 23 * gib);
    }

    #[test]
    fn phase2_review_regressions_capacity_alignment_and_multi_gpu_attribution() {
        let gib = 1024u64 * 1024 * 1024;
        // Finding #6: multi-GPU construction attribution never smears GPU 0 onto GPU 1.
        assert_eq!(construction_target_devices(&[0, 0], Some(1), &[0, 1]), vec![0]);
        assert_eq!(construction_target_devices(&[0, 1], Some(0), &[0, 1]), vec![0, 1]);
        assert_eq!(construction_target_devices(&[], Some(1), &[0, 1]), vec![1]);
        assert_eq!(construction_target_devices(&[], None, &[0, 1]), vec![0]);
        // Finding #7: `--vram-gib` cap aligns `GpuDeviceContext` capacity with `regime_required_free_vram_bytes`.
        let capped = effective_gpu_capacity_bytes(80 * gib, Some(24 * gib), 24 * gib);
        assert_eq!(capped, 24 * gib);
        let prof = RegimeWeightProfile { total_weight_bytes: 20 * gib, pinned_weight_bytes: gib, max_block_bytes: 512 * 1024 * 1024, tiled_activation_bytes: 2 * gib };
        assert_eq!(regime_required_free_vram_bytes(prof, varena::ExecutionRegime::FullResident, 6 * gib, 0, false, capped), 23 * gib);
        assert_eq!(effective_gpu_capacity_bytes(80 * gib, None, 24 * gib), 80 * gib);
    }

    #[test]
    fn tiny_invoke_uses_lean_vram_headroom() {
        let (mib, gib) = (1024u64 * 1024, 1024u64 * 1024 * 1024);
        let util_prof = |w| RegimeWeightProfile { total_weight_bytes: w, pinned_weight_bytes: w, max_block_bytes: 0, tiled_activation_bytes: 0 };
        // Tiny utility models demand exact weight + activation bytes (no 2 GiB safety floor!).
        assert_eq!(regime_required_free_vram_bytes(util_prof(450 * mib), varena::ExecutionRegime::FullResident, 62 * mib, 0, false, 80 * gib), 512 * mib);
        assert_eq!(regime_required_free_vram_bytes(util_prof(1200 * mib), varena::ExecutionRegime::FullResident, 336 * mib, 0, false, 80 * gib), 1536 * mib);
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn enforce_host_ram_budget_excluding_protects_incoming_runner() {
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
    }

    #[test]
    fn pre_invoke_vram_relief_runs_varena_shortfall_first_without_sibling_loops() {
        let gib = 1024u64 * 1024 * 1024;
        let run = |init: u64, satisfy_at: &str| {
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
                || Some(*free.borrow()),
                |req| {
                    assert_eq!(req, 12 * gib);
                    record("varena");
                    Ok(if satisfy_at == "varena" { 8 * gib } else { 0 })
                },
                || record("ulysses"),
            )
            .expect("successful pre-invoke relief must return Ok");
            (relieved, steps.into_inner())
        };
        assert_eq!(run(12 * gib, "none"), (false, vec![]));
        assert_eq!(run(4 * gib, "varena"), (true, vec!["varena"]));
        assert_eq!(run(4 * gib, "ulysses"), (true, vec!["varena", "ulysses"]));
        assert_eq!(run(4 * gib, "none"), (true, vec!["varena", "ulysses"]));

        // S3 follow-up: reclaim errors MUST propagate cleanly as Err instead of collapsing into Ok(0).
        let err = run_pre_invoke_vram_relief(
            4 * gib,
            12 * gib,
            || Some(4 * gib),
            |_| Err(varena::Error::Poisoned("sticky fault".into())),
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
            external_vram_cap_bytes: None,
            shared: true,
            display_limit: Vec::new(),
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
            external_vram_cap_bytes: None,
            shared: false,
            display_limit: Vec::new(),
            wasm_module: None,
            wasm_sha256: None,
        });
        assert!(exclusive_reply.ok);
        assert!(!session.shared_gpu);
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
                role: SlotRole::Primary,
                component: None,
                snapshot_path: None,
                store_path: Some(dir.path().to_path_buf()),
                tokenizers: BTreeMap::new(),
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
            strengths: BTreeMap::new(),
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
            attempt_id: None,
            scope_id: None,
            worker_incarnation: 0,
            gpus: Vec::new(),
            group_generation: 0,
            vram_budget: None,
            host_ram_credit_bytes: None,
            nccl_bootstrap: None,
            store_leases: Vec::new(),
            resume_checkpoint: false,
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
            let role = classify_slot_role(
                name,
                &ck,
                name == "generate.models.model",
                false,
                Some(&pkg_iface),
            );
            slots.insert(
                name.to_owned(),
                LoadedSlot {
                    slot_name: name.to_owned(),
                    checkpoint: ck,
                    role,
                    component: None,
                    snapshot_path: None,
                    store_path: None,
                    tokenizers: BTreeMap::new(),
                },
            );
        }

        let flux2_rf = store.put_bytes(&build_synthetic_flux2_header_cbor()).unwrap();
        let flux2_ck = store.checkpoint_by_digest(&flux2_rf.sha256).unwrap();
        let model = resolve_checkpoint(flux2_ck.header()).unwrap();

        let loaded = LoadedConstruction {
            application: "moss_image:app".into(),
            package_interface: Some(pkg_iface),
            spec: None,
            capabilities: EntrypointCapabilities::DEFAULT,
            model,
            execution_regime: None,
            weight_layout: None,
            primary_checkpoint: base_dit,
            llm_te: None,
            slots,
            store_root: None,
            warm_runner: Arc::new(ConstructionWarmCache::new()),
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
                role: SlotRole::Companion,
                component: None,
                snapshot_path: None,
                store_path: None,
                tokenizers: BTreeMap::new(),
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
    fn on_map_ram_updates_vram_authority_to_zero_gpu_models() {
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
            "Map(Level::Ram) must bring vram_authority gpu_model_count to 0 so VAE/GPU reclaim run"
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

        // 2. Shared non-isolated `gpu-worker` refuses packages declaring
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

        // 3. Shared non-isolated `gpu-worker` fails closed on unreadable/invalid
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
    fn telemetry_records_planned_kernels() {
        let (scope, planned, mut frame) = (strassen::telemetry::enter_scope(), BTreeMap::from([("flash_attention_d128_causal".into(), 32usize), ("cudnn_conv2d".into(), 2usize)]), Frame::default());
        strassen::telemetry::record_planned_kernel_counts(&planned);
        let snap = scope.snapshot();
        attach_invoke_telemetry(&mut frame, "req-b1", "qwen", "generate", "", Some(0), &[0], None, SmArch::Sm120, &snap, &[], &[], 12.0);
        let obs = frame.observations.as_array().expect("observations");
        assert!(snap.planned_kernel_counts == planned && frame.metrics.as_ref().unwrap().planned_kernel_counts == planned && obs.iter().any(|o| o["name"] == "kernel.planned" && o["value"] == "flash_attention_d128_causal" && o["fields"]["calls"] == 32) && obs.iter().any(|o| o["name"] == "kernel.planned" && o["value"] == "cudnn_conv2d" && o["fields"]["calls"] == 2));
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
            EXPECTED_MANIFEST_KERNEL_COUNT, KERNEL_TABLE_SLOT_COUNT, KERNEL_TABLE_SPECS,
            RawKernelTable, SIDECAR_ABI_VERSION, SIDECAR_SCHEMA_HASH, SIDECAR_TARGET_OS_LINUX,
            STRASSEN_MANIFEST_FLAG_ACTIVE, STRASSEN_MANIFEST_FLAG_OPTIONAL,
            STRASSEN_MANIFEST_FLAG_REQUIRED_SYMBOL,
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let so_path = dir.path().join(SmArch::Sm89.sidecar_filename());
        let struct_size = std::mem::size_of::<RawKernelTable>();
        let mut entries_c = String::with_capacity(KERNEL_TABLE_SPECS.len() * 128);
        let mut slot_inits_c = String::with_capacity(KERNEL_TABLE_SPECS.len() * 48);
        let mut active_count = 0u32;
        for (idx, spec) in KERNEL_TABLE_SPECS.iter().enumerate() {
            let active = spec.supports_sm_str("sm89") && spec.supports_os_str("linux");
            let mut flags = 0u32;
            if active {
                flags |= STRASSEN_MANIFEST_FLAG_ACTIVE;
                active_count += 1;
                slot_inits_c.push_str(&format!(
                    "    kTable.slots[{idx}] = (void*)&dummy_fn;\n"
                ));
            } else {
                slot_inits_c.push_str(&format!("    kTable.slots[{idx}] = (void*)0;\n"));
            }
            if spec.optional {
                flags |= STRASSEN_MANIFEST_FLAG_OPTIONAL;
            }
            if spec.required_symbol {
                flags |= STRASSEN_MANIFEST_FLAG_REQUIRED_SYMBOL;
            }
            entries_c.push_str(&format!(
                "    {{ {:?}, {:?}, {:?}, {:?}, {:?}, {:?}, {flags}u, {}u }},\n",
                spec.name,
                spec.group,
                spec.precision,
                spec.sm_csv,
                spec.domain_csv,
                spec.head_dims_csv,
                spec.max_spill_bytes
            ));
        }
        let compile_mock = |out: &Path, build_tag: u32, schema_hash: u64| {
            let src = dir.path().join(format!("mock_sm89_{build_tag}.c"));
            let code = format!(
                r#"
#include <stdint.h>
static int dummy_fn(void) {{ return {build_tag}; }}
typedef struct {{
    const char* name;
    const char* group;
    const char* precision;
    const char* sm;
    const char* domain;
    const char* head_dims;
    uint32_t flags;
    uint32_t max_spill_bytes;
}} FakeManifestEntry;
typedef struct {{
    uint32_t abi_version;
    uint32_t struct_size;
    uint64_t schema_hash;
    uint32_t built_sm;
    uint32_t built_os;
    uint32_t kernel_count;
    uint32_t active_kernel_count;
    const FakeManifestEntry* kernels;
}} FakeManifest;
typedef struct {{
    uint32_t abi_version;
    uint32_t struct_size;
    uint64_t schema_hash;
    uint32_t built_sm;
    uint32_t built_os;
    const FakeManifest* manifest;
    void* slots[{KERNEL_TABLE_SLOT_COUNT}];
}} FakeKernelTable;

static const FakeManifestEntry kEntries[] = {{
{entries_c}
}};
static const FakeManifest kManifest = {{
    {SIDECAR_ABI_VERSION}u, (uint32_t)sizeof(FakeManifest), 0x{schema_hash:016x}ULL, 89u, {SIDECAR_TARGET_OS_LINUX}u, {EXPECTED_MANIFEST_KERNEL_COUNT}u, {active_count}u, kEntries
}};
static FakeKernelTable kTable;
__attribute__((constructor)) static void init_table(void) {{
    kTable.abi_version = {SIDECAR_ABI_VERSION}u;
    kTable.struct_size = {struct_size}u;
    kTable.schema_hash = 0x{schema_hash:016x}ULL;
    kTable.built_sm = 89u;
    kTable.built_os = {SIDECAR_TARGET_OS_LINUX}u;
    kTable.manifest = &kManifest;
{slot_inits_c}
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
    fn required_vram_headroom_accounts_for_evicted_vmm_pages_on_warm_gpu_runner() {
        let gib = 1024u64 * 1024 * 1024;
        let (total_5090, weights) = (32 * gib, 20 * gib);
        let profile = RegimeWeightProfile { total_weight_bytes: weights, pinned_weight_bytes: gib, max_block_bytes: 512 * 1024 * 1024, tiled_activation_bytes: 2 * gib };
        let full_resident = regime_required_free_vram_bytes(profile, varena::ExecutionRegime::FullResident, 4 * gib, weights, true, total_5090);
        let evicted_vmm = regime_required_free_vram_bytes(profile, varena::ExecutionRegime::FullResident, 4 * gib, 0, true, total_5090);
        let cold = regime_required_free_vram_bytes(profile, varena::ExecutionRegime::FullResident, 4 * gib, 0, false, total_5090);
        let partial = regime_required_free_vram_bytes(profile, varena::ExecutionRegime::FullResident, 4 * gib, 8 * gib, true, total_5090);
        assert_eq!((full_resident, evicted_vmm, cold, partial), (4 * gib, 24 * gib, 24 * gib, 16 * gib));
    }

    #[test]
    fn non_vmm_utility_families_cannot_demote_to_host_ram_and_evict_to_cold() {
        let reg = PluginRegistry::default_builtin();
        let caps_of = |fam: &str| {
            let (spec, caps) = resolve_construction_spec_and_caps(&reg, "", fam, None);
            // An unknown family gets defaults, which would pass most checks below.
            assert!(spec.is_some(), "`{fam}` is not in the catalog");
            caps
        };
        assert!(!caps_of("bi-ref-net").supports_host_ram_demotion, "a utility family must evict to Cold instead of stranding HostRam");
        for fam in ["flux3-klein", "qwen-image-2", "minimax-h3", "llm"] {
            assert!(caps_of(fam).supports_host_ram_demotion, "{fam}");
        }
        // Declarative Metal backend capability check (replaces hardcoded Metal family allowlist).
        assert!(caps_of("llm").supports_backend(AcceleratorBackend::Metal));
        assert!(!caps_of("qwen-image-2").supports_backend(AcceleratorBackend::Metal));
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
            assert_eq!(families, vec!["minimax-h3"]);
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
            outcome.message.contains("[0, 1]") && outcome.message.contains("flux3-klein/generate_turbo"),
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

        // Non-Ulysses entrypoints and single-GPU models MUST always fail closed on multi-GPU even
        // under `--features cuda`!
        for (fam, ep) in [
            ("minimax-h3", "latent_upscale"),
            ("minimax-h3-image", "generate"),
            ("flux3-klein", "generate"),
            ("qwen-image-2", "generate"),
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
            assert!(
                matches!(res, Err(InvokeDeviceError::UnsupportedMultiGpu(_))),
                "{label} must fail closed on multi-GPU"
            );
        }

        // Active multi-GPU entrypoints (`#[entrypoint(ranks = [1, 2, 4, 7, 8])]`) admit multi-GPU
        // under `--features cuda` when NCCL >= 2.28 (`ncclCommRevoke`) is available and fail closed
        // otherwise!
        for (fam, ep) in [
            ("minimax-h3", "generate"),
            ("minimax-h3", "edit"),
            ("orbit", "orbit"),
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
            if cfg!(feature = "cuda") && crate::ulysses_runtime::nccl_multi_gpu_ready() {
                assert_eq!(res.unwrap(), ("0,1".to_owned(), vec![0, 1]));
            } else {
                assert!(matches!(res, Err(InvokeDeviceError::UnsupportedMultiGpu(_))));
            }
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

        // 1. Passing a real worker path OR `/etc/passwd` in `prompt.references` or `upscale.image`
        //    without staging MUST fail with `outcome.terminal == "refused"` and `outcome.code == "input_not_staged"`.
        for (req_id, entrypoint, payload) in [
            (
                "req-raw-png",
                "generate",
                json!({
                    "prompt": {
                        "text": "restyle <img0>",
                        "references": { "img0": real_png.to_string_lossy().into_owned() },
                    },
                    "width": 64,
                    "height": 64,
                    "steps": 1,
                }),
            ),
            (
                "req-etc-passwd",
                "generate",
                json!({
                    "prompt": {
                        "text": "restyle <img0>",
                        "references": { "img0": "/etc/passwd" },
                    },
                    "width": 64,
                    "height": 64,
                    "steps": 1,
                }),
            ),
            (
                "req-upscale-etc-passwd",
                "upscale",
                json!({
                    "image": "/etc/passwd",
                }),
            ),
        ] {
            let spool = dir.path().join(format!("spool-{req_id}"));
            let frames = round_trip_commands(
                vec![
                    sample_start_command(),
                    sample_load_command(&header_path),
                    Command::PrepareRequest(PrepareRequest {
                        request_id: req_id.into(),
                        construction: "c1".into(),
                        entrypoint: entrypoint.into(),
                        payload: Json(payload),
                        attention_kernel: String::new(),
                        bits: 8,
                        input_metadata: BTreeMap::new(),
                        project_scope: None,
                    }),
                    Command::Invoke(Box::new(Invoke {
                        entrypoint: entrypoint.into(),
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
                ..executor_api::InputFile::default()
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
                        "prompt": {
                            "text": "restyle <img0>",
                            "references": { "img0": digest },
                        },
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

        // 2. Direct `varena::select_regime` sweeps cleanly across 6/16/32 GiB budgets.
        let profile = RegimeWeightProfile { total_weight_bytes: 12 * GIB, pinned_weight_bytes: 2 * GIB, max_block_bytes: 512 * MIB, tiled_activation_bytes: 256 * MIB };
        let sess = ExecutorSession::new(ServerConfig::default());
        let regimes: Vec<_> = [(20, 6 * GIB), (21, 16 * GIB), (22, 32 * GIB)]
            .into_iter()
            .map(|(id, cap)| {
                sess.vram_authority.get_or_create_device(id, cap).select_regime(profile.to_regime_input(0, 0)).regime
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
            let call_secret = prepare_plugin_for_test(
                "flux3-klein",
                "generate",
                "flux-3-klein-distilled",
                &json!({"prompt": "secret"}),
            )
            .unwrap();
            let call_keep = prepare_plugin_for_test(
                "flux3-klein",
                "generate",
                "flux-3-klein-distilled",
                &json!({"prompt": "keep"}),
            )
            .unwrap();
            let mut prep = child_lane.prepared.lock().unwrap();
            prep.project_scopes
                .insert("req-secret".into(), "proj-secret".into());
            prep.apps.insert(
                "req-secret".into(),
                PreparedPluginEntry {
                    construction: "flux3-klein".into(),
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
                    construction: "flux3-klein".into(),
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
    fn derive_authority_scope_isolates_projects_sharing_scratch_vault_and_preserves_forget_scope() {
        let scratch = "scratch:11111111111111111111111111111111";
        let scope_a = derive_authority_scope(Some(scratch), Some(executor_api::ScopeId(1)), "alice");
        let scope_a_turn2 =
            derive_authority_scope(Some(scratch), Some(executor_api::ScopeId(1)), "alice");
        let scope_b = derive_authority_scope(Some(scratch), Some(executor_api::ScopeId(2)), "alice");
        assert_eq!(
            scope_a, scope_a_turn2,
            "consecutive turns of the same project must share one authority scope"
        );
        assert_ne!(
            scope_a, scope_b,
            "distinct projects sharing a remote scratch vault scope MUST NOT share KV prefixes"
        );
        assert!(
            scope_a
                .as_deref()
                .is_some_and(|s| s.starts_with(&format!("project:{scratch}:"))),
            "composed authority scope must match LlmPrefixCache::forget_scope prefix format: {scope_a:?}"
        );
        assert_eq!(
            derive_authority_scope(Some("proj-local"), Some(executor_api::ScopeId(0)), "alice")
                .as_deref(),
            Some("proj-local")
        );
        assert_eq!(
            derive_authority_scope(None, Some(executor_api::ScopeId(7)), "alice").as_deref(),
            Some("scope:7")
        );
        assert_eq!(
            derive_authority_scope(None, None, "alice").as_deref(),
            Some("actor:alice")
        );
        assert_eq!(derive_authority_scope(None, None, "  "), None);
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
            primary_component: None,
            slots: Vec::new(),
            unbound_slots: BTreeSet::new(),
            invoke_unbound: &empty_unbound,
            store_root: Some(store_dir.as_path()),
            invoke_sources: &invoke_sources,
            invoke_strengths: &BTreeMap::new(),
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
            invoke_strengths: &BTreeMap::new(),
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
        send_progress_frame(&mut wire, req_id, "denoising", Some(StagePhase::Denoise), 1, 4, "", 0.1, 1).unwrap();
        // 4. A decode's slices name their unit and no phase: the machine's scheduler isn't told of each.
        send_progress_frame(&mut wire, req_id, "decoding", None, 7, 992, "slices", 0.1, 2).unwrap();

        let mut cursor = std::io::Cursor::new(wire);
        let f_stage: Frame =
            serde_json::from_slice(&read_frame(&mut cursor).unwrap().unwrap()).unwrap();
        let f_hb1: Frame =
            serde_json::from_slice(&read_frame(&mut cursor).unwrap().unwrap()).unwrap();
        let f_hb2: Frame =
            serde_json::from_slice(&read_frame(&mut cursor).unwrap().unwrap()).unwrap();
        let f_step: Frame =
            serde_json::from_slice(&read_frame(&mut cursor).unwrap().unwrap()).unwrap();
        let f_slice: Frame =
            serde_json::from_slice(&read_frame(&mut cursor).unwrap().unwrap()).unwrap();
        assert!(read_frame(&mut cursor).unwrap().is_none());
        assert_eq!((f_step.unit.as_str(), f_step.phase), ("", Some(StagePhase::Denoise)));
        assert_eq!((f_slice.unit.as_str(), f_slice.phase, f_slice.position), ("slices", None, Some(7)));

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
    fn residency_report_folds_pinned_into_reclaimable_only_when_quiescent() {
        const GIB_U64: u64 = 1024 * 1024 * 1024;
        const MIB_U64: u64 = 1024 * 1024;
        // Quiescent: pinned weights fold into reclaimable and reported pinned = 0 (disjoint for
        // `--vram-cap`).
        assert_eq!(
            compute_reported_reclaimable_and_pinned_vram(2 * GIB_U64, 512 << 20, 0, true),
            (2 * GIB_U64, 0)
        );
        // Mid-invoke: pinned bytes stay separate so Tier-2 borrowing never overcounts.
        assert_eq!(
            compute_reported_reclaimable_and_pinned_vram(2 * GIB_U64, 512 << 20, 0, false),
            (2 * GIB_U64 - (512 << 20), 512 << 20)
        );
        // CudaExecBackend PersistentPool residency (e.g. 160 MiB v1 weights + 10,110 MiB
        // persistent VMM on a 12 GiB GPU with 1.7 GiB NVML free): quiescent reports all
        // 10,270 MiB reclaimable so warm GPU reuse and eviction work; mid-invoke keeps
        // persistent VMM non-reclaimable in pinned_bytes so Tier-1/Tier-2 never overcount.
        assert_eq!(
            compute_reported_reclaimable_and_pinned_vram(
                160 * MIB_U64,
                0,
                10_110 * MIB_U64,
                true,
            ),
            (10_270 * MIB_U64, 0)
        );
        assert_eq!(
            compute_reported_reclaimable_and_pinned_vram(
                160 * MIB_U64,
                0,
                10_110 * MIB_U64,
                false,
            ),
            (160 * MIB_U64, 10_110 * MIB_U64)
        );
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
    fn zero_live_rw_store_shared_calls_in_gpu_worker_src() {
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
            use tensorfs::format::{
                COZY_ARCH_QWEN3_LM, ComponentV2, GROUP_PINNED_SHARED, GroupKind, GroupMeta,
            };
            let mut cfg = Config::new();
            cfg.insert("model_type".into(), json!(model_type));
            let chunk_len = align_chunk(16);
            let comp = Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "5.0.0", "Qwen3ForCausalLM"),
                config: cfg,
                tensors: vec![Tensor {
                    key: "token_embd.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![2, 4],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 16,
                    }),
                }],
                assets: BTreeMap::new(),
                config_file: None,
            };
            let p = dir.path().join(name);
            fs::write(
                &p,
                Header::new_v2(
                    vec![ObjectRef {
                        sha256: "1".repeat(64),
                        length: chunk_len,
                    }],
                    None,
                    vec![ComponentV2 {
                        component: comp,
                        arch: COZY_ARCH_QWEN3_LM.into(),
                        groups: BTreeMap::from([(
                            GROUP_PINNED_SHARED,
                            GroupMeta {
                                kind: GroupKind::PinnedShared,
                                aligned_bytes: chunk_len,
                            },
                        )]),
                        tensor_groups: vec![GROUP_PINNED_SHARED],
                    }],
                    Metadata::new(),
                )
                .unwrap()
                .to_cbor()
                .unwrap(),
            )
            .unwrap();
            p
        };
        let (qwen, klein) = (make_llm_ckpt("qwen3.cozytensors", "qwen3"), dir.path().join("klein.cozytensors"));
        fs::write(&klein, build_synthetic_flux2_header_cbor()).unwrap();
        let mk_load = |c: &str, models: Vec<Binding>| Command::Load(Box::new(Load { construction: c.into(), tensorfs: None, actor: String::new(), devices: "cuda:0".into(), models, attention_pin: String::new(), store_leases: Vec::new() }));
        let bind = |slot: &str, app: &str, p: &Path| Binding { model_binding_path: slot.into(), application: app.into(), snapshot: p.to_string_lossy().into_owned(), ..Default::default() };

        let mut s = ExecutorSession::new(ServerConfig::default());
        assert!(s.handle_command(sample_start_command()).unwrap().ok);
        assert!(s.handle_command(mk_load("klein-te", vec![bind("text_encoder", "flux_3_klein:app", &qwen), bind("transformer", "flux_3_klein:app", &klein)])).unwrap().ok);
        assert_eq!(s.constructions["klein-te"].family(), "flux3-klein");
        assert!(s.constructions["klein-te"].llm_te.is_some());
        // Spool write: `TextBatch` -> `{"texts": [...]}` (zero `"text"` / `"response_kind"`); `Text` -> `{"text": "..."}` (zero `"response_kind"`).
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

    pub(super) struct ExecutorTestHooks {
        pub(super) device_total_mem: Option<Option<u64>>,
        pub(super) parallel_capabilities: Option<Vec<executor_api::ParallelCapability>>,
        pub(super) applied_idle_vram_caps: Vec<Option<u64>>,
        pub(super) synced_stale_warm_runners: Vec<(String, Option<u64>)>,
    }

    impl Default for ExecutorTestHooks {
        fn default() -> Self {
            Self {
                device_total_mem: Some(None),
                parallel_capabilities: None,
                applied_idle_vram_caps: Vec::new(),
                synced_stale_warm_runners: Vec::new(),
            }
        }
    }

    #[test]
    fn kernel_cache_plumbing_and_invoke_telemetry_compile_ms() {
        let dir = tempfile::tempdir().unwrap();
        let (cache_root, hdr) = (dir.path().join("kernel-cache"), dir.path().join("flux2-load.cozytensors"));
        fs::write(&hdr, build_synthetic_flux2_header_cbor()).unwrap();
        let mut session = ExecutorSession::new(ServerConfig { kernel_cache: Some(cache_root.clone()), ..ServerConfig::default() });
        assert_eq!(strassen::engine::default_cudnn_cache_dir(), Some(cache_root.join("cudnn_plans")));
        let Command::Start(mut start) = sample_start_command() else { unreachable!() };
        start.gpu_memory_limit = Some(24 * 1024 * 1024 * 1024);
        assert!(session.handle_command(Command::Start(start)).unwrap().ok);
        let load = session.handle_command(sample_load_command(&hdr)).unwrap();
        let facts = load.facts.expect("load facts");
        assert!(load.ok && facts.warm_ms == Some(0.0) && facts.stages.iter().any(|(n, _)| n == "resolve_cozytensors"));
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
            outcome: Some(Outcome { terminal: t.into(), origin: String::new(), code: String::new(), message: String::new(), traceback: String::new(), paused_checkpoint: None }),
            ..Frame::default()
        };
        assert!(invoke_settled_failed_or_cancelled(&mk("failed")) && invoke_settled_failed_or_cancelled(&mk("canceled")));
        assert!(invoke_settled_failed_or_cancelled(&Frame { poisoned: "sticky cuda fault".into(), ..Frame::default() }));
        assert!(!invoke_settled_failed_or_cancelled(&mk("succeeded")) && !invoke_settled_failed_or_cancelled(&mk("completed")) && !invoke_settled_failed_or_cancelled(&mk("refused")));
    }

    // Owner decision (2026-12-21, tracker master `2eb14e403`): model cache is independent of
    // request lifecycle — cancelling or failing a request must NOT eagerly evict cached model
    // weights or pinned host weight slabs (explicit `Command::Release` handles eviction).
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn failed_and_cancelled_invoke_preserves_warm_model_cache() {
        use crate::warm_cache::WarmRunnerKey;
        const GIB: u64 = 1024 * 1024 * 1024;
        let dir = tempfile::tempdir().unwrap();
        let (hdr_a, hdr_b) = (dir.path().join("a.cozytensors"), dir.path().join("b.cozytensors"));
        fs::write(&hdr_a, build_synthetic_klein_base_header_cbor()).unwrap();
        fs::write(&hdr_b, build_synthetic_flux2_header_cbor()).unwrap();
        let mut session = ExecutorSession::new(ServerConfig::default())
            .with_simulated_device_total_mem(Some(24 * GIB));
        let Command::Start(mut start) = sample_start_command() else { unreachable!() };
        (start.application, start.gpu_memory_limit) = ("flux_3_klein:app".into(), None);
        assert!(session.handle_command(Command::Start(start)).unwrap().ok);
        for (name, path) in [("model-a", &hdr_a), ("model-b", &hdr_b)] {
            let Command::Load(mut load) = sample_load_command(path) else { unreachable!() };
            load.construction = name.into();
            assert!(session.handle_command(Command::Load(load)).unwrap().ok);
        }
        let key_a = WarmRunnerKey::new("flux3-klein", 0, "sha-a", "", strassen::adapter::QuantPolicy::auto());
        session.constructions["model-a"].warm_runner.insert(key_a, ());
        session.constructions["model-b"].warm_runner.insert(WarmRunnerKey::new("flux3-klein", 0, "sha-b", "", strassen::adapter::QuantPolicy::auto()), ());
        let gpu0 = session.vram_authority.get_or_create_device(0, 24 * GIB);
        gpu0.set_model_residency("model-a", ModelResidencyTier::Gpu, 10 * GIB, 10 * GIB, 8 * GIB, 1);
        gpu0.set_model_residency("model-b", ModelResidencyTier::Gpu, 8 * GIB, 8 * GIB, 6 * GIB, 2);
        let assert_warm = |session: &ExecutorSession| {
            for name in ["model-a", "model-b"] {
                assert_eq!(
                    session.constructions[name].warm_runner.residency(),
                    Some(WarmResidency::Gpu),
                    "{name} must stay warm"
                );
            }
            assert_eq!(gpu0.snapshot().gpu_model_count, 2);
        };

        let prep = make_test_prepare(
            "req-a-probe", "model-a", "generate",
            json!({"prompt": "storm"}),
        );
        assert!(session.handle_command(prep).unwrap().ok);
        let Command::Invoke(mut probe) =
            make_test_invoke("req-a-probe", "model-a", "generate", dir.path().join("s1"))
        else {
            unreachable!()
        };
        probe.target_devices = vec![0];
        let refusal = session.handle_command(Command::Invoke(probe)).unwrap();
        let outcome = refusal.outcome.as_ref().unwrap();
        assert_eq!(outcome.terminal, "refused");
        assert_eq!(outcome.code, "cuda_kernels_unavailable");
        assert!(!invoke_settled_failed_or_cancelled(&refusal));
        assert_warm(&session);

        let loaded = &session.constructions["model-a"];
        let missing = fs::read(dir.path().join("missing.chunk")).unwrap_err();
        let failed = invoke_error_to_frame(
            map_strassen_invoke_err(Error::Io(missing)),
            "req-a-fail".into(),
            &loaded.variant_name(),
            loaded.block_count(),
            loaded.verified_peak_vram(),
            Instant::now(),
        )
        .unwrap();
        let outcome = failed.outcome.as_ref().unwrap();
        assert_eq!(outcome.terminal, "failed");
        assert_eq!(outcome.code, "execution_failed");
        assert!(failed.quiescent && failed.poisoned.is_empty());
        assert!(invoke_settled_failed_or_cancelled(&failed));
        session.settle_invoke(&failed, "model-a", &[0]);
        assert_warm(&session);

        assert!(session.handle_command(make_test_prepare("req-a-cancel", "model-a", "generate", json!({"prompt": "cancel"}))).unwrap().ok);
        assert!(session.handle_command(Command::Cancel(Cancel { request_id: "req-a-cancel".into() })).is_none());
        let Command::Invoke(mut inv_cancel) = sample_invoke_command("req-a-cancel", &dir.path().join("s2")) else { unreachable!() };
        (inv_cancel.construction, inv_cancel.entrypoint, inv_cancel.target_devices) = ("model-a".into(), "generate".into(), vec![0]);
        let cancel_reply = session.handle_command(Command::Invoke(inv_cancel)).unwrap();
        assert_eq!(cancel_reply.outcome.as_ref().map(|o| o.terminal.as_str()), Some("canceled"));
        assert!(invoke_settled_failed_or_cancelled(&cancel_reply));
        assert_warm(&session);
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn a_chat_reports_where_each_model_is_when_it_ends() {
        // cr-514: the memory records a chat starts with say its model is parked. Loaded since, it holds no RAM any more.
        use crate::warm_cache::WarmRunnerKey;
        let dir = tempfile::tempdir().unwrap();
        let (hdr_a, hdr_b) = (
            dir.path().join("chat-a.cozytensors"),
            dir.path().join("chat-b.cozytensors"),
        );
        fs::write(&hdr_a, build_synthetic_klein_base_header_cbor()).unwrap();
        fs::write(&hdr_b, build_synthetic_flux2_header_cbor()).unwrap();
        let mut session = ExecutorSession::new(ServerConfig::default());
        let Command::Start(mut start) = sample_start_command() else {
            unreachable!()
        };
        start.application = "flux_3_klein:app".into();
        assert!(session.handle_command(Command::Start(start)).unwrap().ok);
        let run = |session: &ExecutorSession, name: &str| {
            let key = WarmRunnerKey::new(
                "flux3-klein",
                0,
                name,
                "",
                strassen::adapter::QuantPolicy::auto(),
            );
            session.constructions[name].warm_runner.insert(key, ());
        };
        for (name, path) in [("model-a", &hdr_a), ("model-b", &hdr_b)] {
            let Command::Load(mut load) = sample_load_command(path) else {
                unreachable!()
            };
            load.construction = name.into();
            assert!(session.handle_command(Command::Load(load)).unwrap().ok);
            run(&session, name);
            assert!(
                session.constructions[name]
                    .warm_runner
                    .demote_to_ram()
                    .is_some()
            );
        }
        let records = session.vram_authority.get_or_create_device(0, 0);
        for name in ["model-a", "model-b"] {
            records.set_model_residency(name, ModelResidencyTier::HostRam, 0, 0, 0, 1);
        }
        let places = session.places.clone();
        let report = |session: &ExecutorSession| {
            let sink = Arc::new(BufferedFrameSink::default());
            let dyn_sink: Arc<dyn FrameSink> = sink.clone();
            ActiveYieldRegistry::emit_residency_to_sink(
                &session.worker_state,
                0,
                &places,
                &dyn_sink,
                true,
            );
            let frame: Frame =
                serde_json::from_value(sink.frames.lock().unwrap()[0].clone()).unwrap();
            frame.gpu_residency[0]
                .resident_models
                .iter()
                .map(|m| (m.construction.clone(), m.tier, m.holds_ram))
                .collect::<Vec<_>>()
        };
        run(&session, "model-a");
        assert_eq!(
            report(&session),
            [
                ("model-a".to_owned(), ResidencyTier::Gpu, false),
                ("model-b".to_owned(), ResidencyTier::Ram, true)
            ]
        );
        let _ = session.handle_command(Command::Release(executor_api::Release {
            constructions: vec!["model-b".into()],
        }));
        assert_eq!(
            report(&session),
            [("model-a".to_owned(), ResidencyTier::Gpu, false)]
        );
    }

    #[test]
    fn a_need_is_in_whole_mib_and_no_larger_than_the_limit_it_fits() {
        const MIB: u64 = 1 << 20;
        let limit = (12 << 30) + 5;
        assert_eq!(needs_in_all((8 << 30) + 7, 100 * MIB + 9, limit), (8 << 30) + 101 * MIB);
        assert_eq!([limit - 64 * MIB, limit - 65 * MIB].map(|has| needs_in_all(has, 0, limit)), [limit, 12 << 30]);
        assert_eq!(needs_in_all(limit - 64 * MIB + 1, 0, limit), (12 << 30) + MIB, "it was too much before it was rounded");
        assert_eq!(refused_for(300 * MIB, 99 * MIB + 1), [300 * MIB, 200 * MIB, 100 * MIB]);
        // A higher limit than 8 GiB helps on a GPU of 24, unless others hold 18 of them, and never where there's no limit.
        let raise = |has: u64, limit| only_the_limit(has << 30, 200 * MIB, limit);
        assert_eq!([raise(24, 8 << 30), raise(6, 8 << 30), raise(8, 8 << 30), raise(24, u64::MAX)], [true, false, false, false]);
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    /// Codex Counterexample #4 (`design/strassen-model-cutover.md`):
    /// (a) Impossible memory floor is refused upfront before preparation with nonzero
    ///     `required_bytes > available_bytes` and nonzero `min_activation_bytes`.
    /// (b) Feasible request is admitted with nonzero `HardwareBudget`, nonzero activation floor,
    ///     and nonzero per-GPU reservation on `vram_authority` (never a 0-byte placeholder!).
    #[test]
    fn codex_counterexample_4_live_admission_refuses_impossible_floor_and_admits_feasible_nonzero() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        let dir = tempfile::tempdir().unwrap();
        let klein_hdr = dir.path().join("klein-admission.cozytensors");
        fs::write(&klein_hdr, build_synthetic_klein_base_header_cbor()).unwrap();

        let mut tight_sess = ExecutorSession::new(ServerConfig::default())
            .with_simulated_device_total_mem(Some(2 * GIB));
        let Command::Start(mut start_tight) = sample_start_command() else {
            unreachable!()
        };
        start_tight.application = "flux_3_klein:app".into();
        start_tight.gpu_memory_limit = Some(768 * MIB);
        assert!(tight_sess.handle_command(Command::Start(start_tight)).unwrap().ok);
        assert!(tight_sess.handle_command(sample_load_command(&klein_hdr)).unwrap().ok);
        assert!(
            tight_sess
                .handle_command(make_test_prepare(
                    "req-impossible",
                    "c1",
                    "generate",
                    json!({"prompt": "fox", "megapixels": 1}),
                ))
                .unwrap()
                .ok
        );
        let refused = tight_sess
            .handle_command(sample_invoke_command(
                "req-impossible",
                &dir.path().join("spool-impossible"),
            ))
            .unwrap();
        assert!(refused.ok && refused.quiescent);
        let outcome = refused.outcome.as_ref().expect("typed refusal outcome");
        assert_eq!(outcome.terminal, "refused");
        assert_eq!(outcome.origin, "runtime");
        assert_eq!(outcome.code, "device_out_of_memory");
        let required_bytes = refused.fields["required_bytes"].as_u64().unwrap_or(0);
        let available_bytes = refused.fields["available_bytes"].as_u64().unwrap_or(0);
        let sizes = [required_bytes, available_bytes, required_bytes - available_bytes];
        assert_eq!(refused.short, Some(tight_sess.short_at_admission(0, sizes, None)));
        assert!(outcome.message.contains("768 MiB is Cozy's limit"), "{}", outcome.message);
        let min_act_bytes = refused.fields["min_activation_bytes"].as_u64().unwrap_or(0);
        assert!(
            required_bytes > available_bytes && available_bytes > 0,
            "refusal must report nonzero required ({required_bytes}) > available ({available_bytes})"
        );
        assert!(
            min_act_bytes > 0,
            "live admission must enforce nonzero activation working-set floor (got 0)"
        );

        let mut ok_sess = ExecutorSession::new(ServerConfig::default())
            .with_simulated_device_total_mem(Some(24 * GIB));
        let Command::Start(mut start_ok) = sample_start_command() else {
            unreachable!()
        };
        start_ok.application = "flux_3_klein:app".into();
        start_ok.gpu_memory_limit = Some(24 * GIB);
        assert!(ok_sess.handle_command(Command::Start(start_ok)).unwrap().ok);
        assert!(ok_sess.handle_command(sample_load_command(&klein_hdr)).unwrap().ok);

        let gpu0 = ok_sess.vram_authority.get_or_create_device(0, 24 * GIB);
        gpu0.set_software_vram_cap(Some(24 * GIB));
        let spec = ok_sess.constructions["c1"].live_admission_spec(
            Some(DenoiseGeometry::image(1024, 1024)),
            8,
            1,
            AttentionCopies::EightBit,
        );
        assert!(spec.peak_activation_bytes > 0 && spec.min_activation_bytes > 0);
        assert!(!spec.block_vmm_bytes.is_empty());

        let protected = BTreeSet::from(["c1".to_owned()]);
        let decision = gpu0
            .evaluate_live_admission(&spec, &protected)
            .expect("24 GiB GPU must admit Qwen-Image 2.1");
        assert!(decision.min_floor_bytes > 0);
        assert!(decision.min_floor_bytes <= decision.available_bytes);
        assert_eq!(
            decision.hardware_budget.effective_cap_bytes(),
            decision.available_bytes
        );

        let guard = ok_sess
            .vram_authority
            .reserve_gang_floor_per_gpu(&[(0, decision.min_floor_bytes)], "req-ok", &protected)
            .expect("non-zero gang floor reservation must succeed");
        assert_eq!(
            gpu0.snapshot().reserved_vram_bytes,
            decision.min_floor_bytes,
            "live reservation must hold real nonzero floor bytes, never 0"
        );
        drop(guard);
        assert_eq!(gpu0.snapshot().reserved_vram_bytes, 0);

        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            assert!(
                ok_sess
                    .handle_command(make_test_prepare(
                        "req-ok-invoke",
                        "c1",
                        "generate",
                        json!({"prompt": "fox", "megapixels": 1}),
                    ))
                    .unwrap()
                    .ok
            );
            let inv_reply = ok_sess
                .handle_command(sample_invoke_command(
                    "req-ok-invoke",
                    &dir.path().join("spool-ok"),
                ))
                .unwrap();
            assert_eq!(
                inv_reply.outcome.as_ref().map(|o| o.code.as_str()),
                Some("cuda_kernels_unavailable"),
                "feasible 24 GiB request must pass live admission and reach device probe (not device_out_of_memory)"
            );
        }
    }

    /// Qwen-Image 2.1 Turbo construction warm-cache sharing (`server.rs` `on_load`, Owner decision
    /// 2026-12-21 / `2eb14e403`): switching between base (`qwen-image-2/generate`) and base+LoRA
    /// (`qwen-image-2/generate_turbo` with `turbo_lora`) shares the exact same
    /// `Arc<ConstructionWarmCache>` without evicting base DiT + VAE weights, while a construction
    /// with a different base DiT stays isolated.
    #[test]
    fn qwen_image_2_turbo_construction_shares_base_warm_cache_without_evicting_base_dit() {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, ObjectRef, Tensor};

        const GIB: u64 = 1024 * 1024 * 1024;
        let dir = tempfile::tempdir().unwrap();

        let klein_dit_path = dir.path().join("klein-base-dit.cozytensors");
        fs::write(&klein_dit_path, build_synthetic_klein_base_header_cbor()).unwrap();
        let klein_distilled_path = dir.path().join("klein-distilled-dit.cozytensors");
        fs::write(&klein_distilled_path, build_synthetic_flux2_header_cbor()).unwrap();

        let make_small_ckpt = |file_name: &str, comp_name: &str, class_name: &str, sha_ch: &str| {
            use tensorfs::format::{
                COZY_ARCH_AUTOENCODER_KL, COZY_ARCH_LORA, ComponentV2, GROUP_PINNED_SHARED,
                GroupKind, GroupMeta,
            };
            let chunk = ObjectRef {
                sha256: sha_ch.repeat(64),
                length: align_chunk(16),
            };
            let comp = Component {
                name: comp_name.into(),
                class: ClassRef::new("cozy", "1", class_name),
                config: Config::new(),
                tensors: vec![Tensor {
                    key: format!("{comp_name}.weight"),
                    dtype: Dtype::BF16,
                    shape: vec![2, 4],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 16,
                    }),
                }],
                assets: BTreeMap::new(),
                config_file: None,
            };
            let arch = if comp_name == "vae" {
                COZY_ARCH_AUTOENCODER_KL
            } else {
                COZY_ARCH_LORA
            };
            let groups = BTreeMap::from([(
                GROUP_PINNED_SHARED,
                GroupMeta {
                    kind: GroupKind::PinnedShared,
                    aligned_bytes: chunk.length,
                },
            )]);
            let p = dir.path().join(file_name);
            fs::write(
                &p,
                Header::new_v2(
                    vec![chunk],
                    None,
                    vec![ComponentV2 {
                        component: comp,
                        arch: arch.into(),
                        groups,
                        tensor_groups: vec![GROUP_PINNED_SHARED],
                    }],
                    Metadata::new(),
                )
                .unwrap()
                .to_cbor()
                .unwrap(),
            )
            .unwrap();
            p
        };
        let vae_path = make_small_ckpt("klein-vae.cozytensors", "vae", "AutoencoderKLFlux2", "a");
        let turbo_lora_path =
            make_small_ckpt("klein-turbo-lora.cozytensors", "lora", "FunAccPddLora", "b");

        let mk_binding = |path: &str, ck: &Path| Binding {
            model_binding_path: path.into(),
            model_parameter_name: path.rsplit('.').next().unwrap_or(path).into(),
            application: "flux_3_klein:app".into(),
            snapshot: ck.to_string_lossy().into_owned(),
            ..Default::default()
        };

        let mut session = ExecutorSession::new(ServerConfig::default())
            .with_simulated_device_total_mem(Some(24 * GIB));
        let Command::Start(mut start) = sample_start_command() else {
            unreachable!()
        };
        start.application = "flux_3_klein:app".into();
        start.gpu_memory_limit = Some(24 * GIB);
        assert!(session.handle_command(Command::Start(start)).unwrap().ok);

        let load_base = Command::Load(Box::new(Load {
            construction: "qwen-base".into(),
            tensorfs: None,
            actor: String::new(),
            devices: "cuda:0".into(),
            models: vec![
                mk_binding("generate.models.model", &klein_dit_path),
                mk_binding("generate.models.vae", &vae_path),
            ],
            attention_pin: String::new(),
            store_leases: Vec::new(),
        }));
        assert!(session.handle_command(load_base).unwrap().ok);

        let load_turbo = Command::Load(Box::new(Load {
            construction: "qwen-turbo".into(),
            tensorfs: None,
            actor: String::new(),
            devices: "cuda:0".into(),
            models: vec![
                mk_binding("generate_turbo.models.model", &klein_dit_path),
                mk_binding("generate_turbo.models.vae", &vae_path),
                mk_binding("generate_turbo.models.turbo_lora", &turbo_lora_path),
            ],
            attention_pin: String::new(),
            store_leases: Vec::new(),
        }));
        assert!(session.handle_command(load_turbo).unwrap().ok);

        let load_other = Command::Load(Box::new(Load {
            construction: "flux-other".into(),
            tensorfs: None,
            actor: String::new(),
            devices: "cuda:0".into(),
            models: vec![Binding {
                model_binding_path: "generate.models.model".into(),
                model_parameter_name: "model".into(),
                application: "flux_3_klein:app".into(),
                snapshot: klein_distilled_path.to_string_lossy().into_owned(),
                ..Default::default()
            }],
            attention_pin: String::new(),
            store_leases: Vec::new(),
        }));
        assert!(session.handle_command(load_other).unwrap().ok);

        // Core sharing invariant: `qwen-base` & `qwen-turbo` share the EXACT `Arc<ConstructionWarmCache>`,
        // while `flux-other` (different base DiT) gets a distinct cache!
        assert!(
            Arc::ptr_eq(
                &session.constructions["qwen-base"].warm_runner,
                &session.constructions["qwen-turbo"].warm_runner
            ),
            "constructions differing only in adapter/LoRA slots must share base ConstructionWarmCache"
        );
        assert!(
            !Arc::ptr_eq(
                &session.constructions["qwen-base"].warm_runner,
                &session.constructions["flux-other"].warm_runner
            ),
            "different base DiT checkpoints must NOT share ConstructionWarmCache"
        );

        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            use crate::warm_cache::WarmRunnerKey;

            let dit_sha = session.constructions["qwen-base"]
                .primary_checkpoint
                .id()
                .sha256
                .clone();
            let vae_sha = session.constructions["qwen-base"]
                .resolved_vae_checkpoint()
                .unwrap()
                .id()
                .sha256
                .clone();
            let warm_key = WarmRunnerKey::new(
                "qwen-image-2",
                0,
                &dit_sha,
                &vae_sha,
                strassen::adapter::QuantPolicy::auto(),
            );
            // Warm the 18.5 GB base DiT + VAE via `qwen-base`.
            session.constructions["qwen-base"]
                .warm_runner
                .insert(warm_key.clone(), ());

            // Switching to `qwen-turbo` sees an immediate warm GPU hit (zero eviction / reload)!
            assert_eq!(
                session.constructions["qwen-turbo"].warm_runner.residency(),
                Some(WarmResidency::Gpu)
            );
            assert_eq!(
                session.constructions["qwen-turbo"].warm_runner.cached_key(),
                Some(warm_key.clone())
            );

            let turbo_wr = Arc::clone(&session.constructions["qwen-turbo"].warm_runner);

            // Host-RAM accounting counts the shared cache strictly ONCE (not 2x), and excluding
            // `qwen-turbo` protects the shared cache from eviction!
            let base_ram = session.constructions["qwen-base"].estimated_host_ram_bytes();
            session.constructions["qwen-base"]
                .demote_warm_runner_to_ram(false);
            assert_eq!(session.retained_host_ram_bytes(), base_ram);
            session.config.host_ram_budget_bytes = Some(base_ram / 2);
            assert_eq!(
                session.enforce_host_ram_budget_excluding(Some("qwen-turbo")),
                0,
                "excluding qwen-turbo must protect its shared base cache from eviction"
            );
            assert_eq!(
                session.constructions["qwen-turbo"].warm_runner.residency(),
                Some(WarmResidency::HostRam)
            );

            // Re-promote to GPU and release `qwen-base`: `qwen-turbo` MUST retain the warm base
            // DiT + VAE (`2eb14e403` cache independence) until the LAST owner is released!
            session.constructions["qwen-turbo"]
                .warm_runner
                .insert(warm_key, ());
            let _ = session.handle_command(Command::Release(executor_api::Release {
                constructions: vec!["qwen-base".into()],
            }));
            assert_eq!(
                session.constructions["qwen-turbo"].warm_runner.residency(),
                Some(WarmResidency::Gpu),
                "releasing qwen-base while qwen-turbo remains loaded must NOT evict shared base DiT"
            );

            // Releasing the final owner (`qwen-turbo`) clears the cache cleanly.
            let _ = session.handle_command(Command::Release(executor_api::Release {
                constructions: vec!["qwen-turbo".into()],
            }));
            assert!(!turbo_wr.is_occupied());
        }
    }

    #[test]
    fn base_warm_cache_key_matches_across_primary_slot_leaf_names_and_bundled_vs_explicit_vae() {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, ObjectRef, Tensor};

        const GIB: u64 = 1024 * 1024 * 1024;
        let dir = tempfile::tempdir().unwrap();

        let klein_dit_path = dir.path().join("klein-base-dit.cozytensors");
        fs::write(&klein_dit_path, build_synthetic_klein_base_header_cbor()).unwrap();

        let separate_vae_path = dir.path().join("separate-vae.cozytensors");
        let vae_chunk = ObjectRef {
            sha256: "e".repeat(64),
            length: align_chunk(16),
        };
        let vae_comp = Component {
            name: "vae".into(),
            class: ClassRef::new("cozy", "1", "AutoencoderKLFlux2"),
            config: Config::new(),
            tensors: vec![Tensor {
                key: "vae.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![2, 4],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 16,
                }),
            }],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let vae_groups = BTreeMap::from([(
            tensorfs::format::GROUP_PINNED_SHARED,
            tensorfs::format::GroupMeta {
                kind: tensorfs::format::GroupKind::PinnedShared,
                aligned_bytes: vae_chunk.length,
            },
        )]);
        fs::write(
            &separate_vae_path,
            Header::new_v2(
                vec![vae_chunk],
                None,
                vec![tensorfs::format::ComponentV2 {
                    component: vae_comp,
                    arch: tensorfs::format::COZY_ARCH_AUTOENCODER_KL.into(),
                    groups: vae_groups,
                    tensor_groups: vec![tensorfs::format::GROUP_PINNED_SHARED],
                }],
                Metadata::new(),
            )
            .unwrap()
            .to_cbor()
            .unwrap(),
        )
        .unwrap();

        let mk_binding = |path: &str, ck: &Path| Binding {
            model_binding_path: path.into(),
            model_parameter_name: path.rsplit('.').next().unwrap_or(path).into(),
            application: "flux_3_klein:app".into(),
            snapshot: ck.to_string_lossy().into_owned(),
            ..Default::default()
        };

        let mut session = ExecutorSession::new(ServerConfig::default())
            .with_simulated_device_total_mem(Some(24 * GIB));
        let Command::Start(mut start) = sample_start_command() else {
            unreachable!()
        };
        start.application = "flux_3_klein:app".into();
        start.gpu_memory_limit = Some(24 * GIB);
        assert!(session.handle_command(Command::Start(start)).unwrap().ok);

        // 1. `generate.models.model` (primary leaf `"model"`, bundled VAE).
        assert!(
            session
                .handle_command(Command::Load(Box::new(Load {
                    construction: "klein-generate".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: "cuda:0".into(),
                    models: vec![mk_binding("generate.models.model", &klein_dit_path)],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
                })))
                .unwrap()
                .ok
        );

        // 2. `image.models.full` (primary leaf `"full"`, identical base checkpoint SHA).
        assert!(
            session
                .handle_command(Command::Load(Box::new(Load {
                    construction: "klein-image-full".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: "cuda:0".into(),
                    models: vec![mk_binding("image.models.full", &klein_dit_path)],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
                })))
                .unwrap()
                .ok
        );

        // 3. Explicit `vae` slot pointing to the exact same checkpoint manifest as primary.
        assert!(
            session
                .handle_command(Command::Load(Box::new(Load {
                    construction: "klein-explicit-same-vae".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: "cuda:0".into(),
                    models: vec![
                        mk_binding("generate.models.model", &klein_dit_path),
                        mk_binding("generate.models.vae", &klein_dit_path),
                    ],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
                })))
                .unwrap()
                .ok
        );

        // 4. Explicit `vae` slot pointing to a DIFFERENT checkpoint manifest.
        assert!(
            session
                .handle_command(Command::Load(Box::new(Load {
                    construction: "klein-different-vae".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: "cuda:0".into(),
                    models: vec![
                        mk_binding("generate.models.model", &klein_dit_path),
                        mk_binding("generate.models.vae", &separate_vae_path),
                    ],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
                })))
                .unwrap()
                .ok
        );

        let k_gen = session.constructions["klein-generate"].base_warm_cache_key();
        let k_full = session.constructions["klein-image-full"].base_warm_cache_key();
        let k_same_vae = session.constructions["klein-explicit-same-vae"].base_warm_cache_key();
        let k_diff_vae = session.constructions["klein-different-vae"].base_warm_cache_key();

        assert_eq!(
            k_gen, k_full,
            "`model` and `full` primary slots with identical SHA must produce equal BaseWarmCacheKey"
        );
        assert_eq!(
            k_gen, k_same_vae,
            "bundled VAE vs explicit `vae` slot backed by primary checkpoint must produce equal BaseWarmCacheKey"
        );
        assert_ne!(
            k_gen, k_diff_vae,
            "distinct explicit VAE checkpoint must produce a distinct BaseWarmCacheKey"
        );
        assert!(
            Arc::ptr_eq(
                &session.constructions["klein-generate"].warm_runner,
                &session.constructions["klein-image-full"].warm_runner,
            ),
            "`flux.3-klein/generate` and `flux.3-klein/image (turbo: false)` must share ConstructionWarmCache"
        );
        assert!(
            Arc::ptr_eq(
                &session.constructions["klein-generate"].warm_runner,
                &session.constructions["klein-explicit-same-vae"].warm_runner,
            ),
            "bundled-vs-explicit same-SHA VAE constructions must share ConstructionWarmCache"
        );
        assert!(
            !Arc::ptr_eq(
                &session.constructions["klein-generate"].warm_runner,
                &session.constructions["klein-different-vae"].warm_runner,
            ),
            "different explicit VAE must NOT share ConstructionWarmCache"
        );
    }

    #[test]
    fn llm_physical_block_layout_blocks_false_full_resident_on_tight_vram() {
            use tensorfs::format::{
                Body, COZY_ARCH_QWEN3_5_LM, ClassRef, Component, ComponentV2, Config, Dtype,
                GROUP_PINNED_SHARED, GroupKind, GroupMeta, Header, Location, Metadata, ObjectRef,
                Tensor,
            };

            const GIB: u64 = 1 << 30;
            // 1 GiB pinned shared + 24 transformer blocks × 640 MiB = 16 GiB total in v2 groups.
            let block_bytes = (15 * GIB) / 24;
            let mut chunks = vec![ObjectRef::new("a".repeat(64), GIB).unwrap()];
            let mut tensors = vec![Tensor {
                key: "token_embd.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![1024, GIB / 2048],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: GIB,
                }),
            }];
            let mut groups = BTreeMap::from([(
                GROUP_PINNED_SHARED,
                GroupMeta {
                    kind: GroupKind::PinnedShared,
                    aligned_bytes: GIB,
                },
            )]);
            let mut tensor_groups = vec![GROUP_PINNED_SHARED];
            for i in 0u32..24 {
                let chunk_idx = i + 1;
                chunks.push(
                    ObjectRef::new(format!("b{:063x}", chunk_idx), block_bytes).unwrap(),
                );
                tensors.push(Tensor {
                    key: format!("blk.{i}.ffn_gate.weight"),
                    dtype: Dtype::BF16,
                    shape: vec![1024, block_bytes / 2048],
                    body: Body::Data(Location {
                        chunk: u64::from(chunk_idx),
                        offset: 0,
                        length: block_bytes,
                    }),
                });
                let gid = i + 1;
                groups.insert(
                    gid,
                    GroupMeta {
                        kind: GroupKind::StreamedBlock { index: i },
                        aligned_bytes: block_bytes,
                    },
                );
                tensor_groups.push(gid);
            }
            let comp = Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "1", "Qwen35"),
                config: Config::default(),
                tensors,
                assets: BTreeMap::new(),
                ..Default::default()
            };
            let hdr = Header::new_v2(
                chunks,
                None,
                vec![ComponentV2 {
                    component: comp,
                    arch: COZY_ARCH_QWEN3_5_LM.into(),
                    groups,
                    tensor_groups,
                }],
                Metadata::new(),
            )
            .unwrap();
            let (total, pinned, blocks) =
                extract_v2_header_group_layout(&hdr, "model").expect("layout extracted");
            assert_eq!(blocks.len(), 24);
            assert_eq!(pinned + blocks.iter().sum::<u64>(), total);
            assert_eq!(total, 16 * GIB);

            let profile = RegimeWeightProfile {
                total_weight_bytes: total,
                pinned_weight_bytes: pinned,
                max_block_bytes: blocks.iter().copied().max().unwrap_or(0),
                tiled_activation_bytes: 0,
            };
            let sel = varena::select_regime(profile.to_regime_input(4 * GIB, 0));
            assert_ne!(
                sel.regime,
                varena::ExecutionRegime::FullResident,
                "16 GiB 24-block LLM under 4 GiB usable VRAM MUST NOT select FullResident"
            );

            // Monolithic single-group layout (PinnedShared only, zero StreamedBlock groups) must
            // report pinned == total and refuse FullResident under a tighter budget.
            let mono_chunk = ObjectRef::new("c".repeat(64), 16 * GIB).unwrap();
            let unknown_comp = Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "1", "UnknownLlm"),
                config: Config::default(),
                tensors: vec![Tensor {
                    key: "monolith.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![1024, 16 * GIB / 2048],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 16 * GIB,
                    }),
                }],
                assets: BTreeMap::new(),
                ..Default::default()
            };
            let hdr_u = Header::new_v2(
                vec![mono_chunk],
                None,
                vec![ComponentV2 {
                    component: unknown_comp,
                    arch: COZY_ARCH_QWEN3_5_LM.into(),
                    groups: BTreeMap::from([(
                        GROUP_PINNED_SHARED,
                        GroupMeta {
                            kind: GroupKind::PinnedShared,
                            aligned_bytes: 16 * GIB,
                        },
                    )]),
                    tensor_groups: vec![GROUP_PINNED_SHARED],
                }],
                Metadata::new(),
            )
            .unwrap();
            let (u_total, u_pinned, u_blocks) =
                extract_v2_header_group_layout(&hdr_u, "model").expect("unknown layout extracted");
            assert!(u_blocks.is_empty());
            assert_eq!(u_pinned, u_total);
            let u_profile = RegimeWeightProfile {
                total_weight_bytes: u_total,
                pinned_weight_bytes: u_pinned,
                max_block_bytes: 0,
                tiled_activation_bytes: 0,
            };
            let u_sel = varena::select_regime(u_profile.to_regime_input(4 * GIB, 0));
            assert_ne!(
                u_sel.regime,
                varena::ExecutionRegime::FullResident,
                "unknown 16 GiB layout under 4 GiB VRAM MUST NOT select FullResident"
            );
    }

    #[test]
    fn families_without_a_plan_have_blocks_and_fit_a_small_card() {
        // cr-554: SeedVR2 & RelayVSR packed into canonical cozytensors/2 groups via
        // `default_group_for_key` expose all transformer blocks and fit a 6 GiB card cleanly.
        use tensorfs::format::{
            Body, COZY_ARCH_RELAYVSR_WAN, COZY_ARCH_SEEDVR2_DIT, Component, ComponentV2, Config,
            Dtype, GroupMeta, Header, Location, Metadata, ObjectRef, SLAB_ALIGN, Tensor,
        };
        const GIB: u64 = 1 << 30;
        let mut seedvr2_specs: Vec<(String, Vec<usize>)> = vec![
            ("vid_in.proj.weight".into(), vec![3072, 132]),
            ("txt_in.weight".into(), vec![3072, 5120]),
            ("emb_in.proj_out.weight".into(), vec![18432, 3072]),
            ("vid_out.proj.weight".into(), vec![64, 3072]),
        ];
        for i in 0..36usize {
            let p = format!("blocks.{i}");
            seedvr2_specs.extend([
                (format!("{p}.attn.proj_qkv.vid.weight"), vec![9216, 3072]),
                (format!("{p}.attn.proj_qkv.txt.weight"), vec![9216, 3072]),
                (format!("{p}.attn.proj_out.vid.weight"), vec![3072, 3072]),
                (format!("{p}.attn.proj_out.txt.weight"), vec![3072, 3072]),
                (format!("{p}.mlp.vid.proj_in.weight"), vec![12288, 3072]),
                (format!("{p}.mlp.vid.proj_out.weight"), vec![3072, 12288]),
                (format!("{p}.mlp.txt.proj_in.weight"), vec![12288, 3072]),
                (format!("{p}.mlp.txt.proj_out.weight"), vec![3072, 12288]),
            ]);
        }
        let mut relayvsr_specs: Vec<(String, Vec<usize>)> = vec![
            ("patch_embedding.weight".into(), vec![3072, 48, 1, 2, 2]),
            ("lq_proj.conv2.weight".into(), vec![3072, 768, 3, 3]),
            ("prompt_embeds".into(), vec![1, 512, 4096]),
            ("proj_out.weight".into(), vec![192, 3072]),
        ];
        for i in 0..30usize {
            let p = format!("blocks.{i}");
            for attn in ["attn1", "attn2"] {
                for proj in ["to_q", "to_k", "to_v", "to_out.0"] {
                    relayvsr_specs.push((format!("{p}.{attn}.{proj}.weight"), vec![3072, 3072]));
                }
            }
            relayvsr_specs.push((format!("{p}.ffn.net.0.proj.weight"), vec![14336, 3072]));
            relayvsr_specs.push((format!("{p}.ffn.net.2.weight"), vec![3072, 14336]));
        }
        let cases = [
            ("dit", COZY_ARCH_SEEDVR2_DIT, 36, seedvr2_specs),
            ("wan", COZY_ARCH_RELAYVSR_WAN, 30, relayvsr_specs),
        ];
        for (name, arch, block_count, specs) in cases {
            let mut by_group: BTreeMap<u32, (tensorfs::format::GroupKind, Vec<(String, Vec<u64>, u64)>)> =
                BTreeMap::new();
            for (key, shape) in specs {
                let shape_u64: Vec<u64> = shape.into_iter().map(|d| d as u64).collect();
                let length = 2 * shape_u64.iter().product::<u64>();
                let (gid, kind) = tensorfs_tools::format::layout::default_group_for_key(&key);
                by_group
                    .entry(gid)
                    .or_insert_with(|| (kind, Vec::new()))
                    .1
                    .push((key, shape_u64, length));
            }
            let mut chunks = Vec::new();
            let mut groups = BTreeMap::new();
            let mut tensors = Vec::new();
            let mut tensor_groups = Vec::new();
            for (gid, (kind, items)) in by_group {
                let chunk_idx = chunks.len() as u64;
                let mut cursor = 0u64;
                for (key, shape, length) in items {
                    let offset = cursor.next_multiple_of(SLAB_ALIGN);
                    cursor = offset + length;
                    tensors.push(Tensor {
                        key,
                        dtype: Dtype::BF16,
                        shape,
                        body: Body::Data(Location {
                            chunk: chunk_idx,
                            offset,
                            length,
                        }),
                    });
                    tensor_groups.push(gid);
                }
                let aligned_bytes = cursor.next_multiple_of(SLAB_ALIGN);
                chunks.push(ObjectRef::new(format!("{chunk_idx:064x}"), aligned_bytes).unwrap());
                groups.insert(gid, GroupMeta { kind, aligned_bytes });
            }
            let comp = Component {
                name: name.into(),
                config: Config::default(),
                tensors,
                ..Default::default()
            };
            let header = Header::new_v2(
                chunks,
                None,
                vec![ComponentV2 {
                    component: comp,
                    arch: arch.into(),
                    groups,
                    tensor_groups,
                }],
                Metadata::new(),
            )
            .unwrap();
            let (total, pinned, blocks) =
                extract_v2_header_group_layout(&header, name).expect("v2 layout extracted");
            assert_eq!(blocks.len(), block_count, "{name}");
            assert!(
                pinned + blocks.iter().sum::<u64>() <= total,
                "{name}: pinned ({pinned}) + blocks > total ({total})"
            );
            let spec = LiveAdmissionSpec {
                total_weight_bytes: total,
                pinned_weight_bytes: pinned,
                block_vmm_bytes: blocks,
                peak_activation_bytes: GIB,
                min_activation_bytes: GIB / 4,
                steps: 1,
            };
            assert!(
                total > 6 * GIB,
                "{name} must be larger than the card for this to say anything"
            );
            let card = GpuDeviceResidency::new(-1, 6 * GIB);
            assert!(
                card.evaluate_live_admission(&spec, &BTreeSet::new()).is_ok(),
                "{name}"
            );
        }
    }

    /// A language model with one tensor of the given size in each of its groups, and a picture encoder of 3 GiB beside it.
    fn language_model_header(groups: &[(u32, u64)]) -> Header {
        use tensorfs::format::{COZY_ARCH_QWEN3_5_LM, COZY_ARCH_QWEN3_VL_VISION, ComponentV2, GroupMeta};

        let mut chunks = Vec::new();
        let mut tensors = Vec::new();
        for (chunk, &(group, bytes)) in groups.iter().enumerate() {
            chunks.push(ObjectRef::new(format!("{chunk:064x}"), bytes).unwrap());
            tensors.push(Tensor {
                key: match group {
                    0 => "token_embd.weight".into(),
                    GROUP_STAGE_LM_HEAD => "output.weight".into(),
                    GROUP_STAGE_VISION => "v.patch_embd.weight".into(),
                    GROUP_STAGE_MTP => "mtp.eh_proj.weight".into(),
                    block => format!("blk.{}.ffn_gate.weight", block - 1),
                },
                dtype: Dtype::BF16,
                shape: vec![1024, bytes / 2048],
                body: Body::Data(Location { chunk: chunk as u64, offset: 0, length: bytes }),
            });
        }
        let model = ComponentV2 {
            component: Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "5", "Qwen3_5ForConditionalGeneration"),
                config: json!({ "model_type": "qwen3_5", "tie_word_embeddings": false }).as_object().unwrap().clone(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            },
            arch: COZY_ARCH_QWEN3_5_LM.into(),
            groups: groups
                .iter()
                .map(|&(group, aligned_bytes)| (group, GroupMeta { kind: group_kind_for_id(group), aligned_bytes }))
                .collect(),
            tensor_groups: groups.iter().map(|&(group, _)| group).collect(),
        };
        let bytes = 3 << 30;
        let encoder = ComponentV2 {
            component: Component {
                name: "mmproj".into(),
                class: ClassRef::new("transformers", "5", "Qwen3VLVisionModel"),
                tensors: vec![Tensor {
                    key: "v.patch_embd.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![1024, bytes / 2048],
                    body: Body::Data(Location { chunk: chunks.len() as u64, offset: 0, length: bytes }),
                }],
                ..Default::default()
            },
            arch: COZY_ARCH_QWEN3_VL_VISION.into(),
            groups: BTreeMap::from([(
                GROUP_STAGE_VISION,
                GroupMeta { kind: group_kind_for_id(GROUP_STAGE_VISION), aligned_bytes: bytes },
            )]),
            tensor_groups: vec![GROUP_STAGE_VISION],
        };
        chunks.push(ObjectRef::new("e".repeat(64), bytes).unwrap());
        Header::new_v2(chunks, None, vec![model, encoder], Metadata::new()).unwrap()
    }

    #[test]
    fn a_layout_pins_the_lm_head_and_no_other_stage_only_group() {
        const GIB: u64 = 1 << 30;

        let mut groups = vec![(0, GIB), (GROUP_STAGE_LM_HEAD, GIB / 2), (GROUP_STAGE_VISION, 2 * GIB), (GROUP_STAGE_MTP, GIB)];
        groups.extend((1..=24).map(|block| (block, GIB / 4)));
        let (total, pinned, blocks) =
            extract_v2_header_group_layout(&language_model_header(&groups), "model").unwrap();
        assert_eq!((total, pinned), (10 * GIB + GIB / 2, GIB + GIB / 2));
        assert_eq!(blocks, [GIB / 4; 24]);

        let profile = RegimeWeightProfile {
            total_weight_bytes: total,
            pinned_weight_bytes: pinned,
            max_block_bytes: GIB / 4,
            tiled_activation_bytes: 0,
        };
        let sel = varena::select_regime(profile.to_regime_input(4 * GIB, 0));
        assert!(sel.fits);
        assert_eq!(sel.regime, varena::ExecutionRegime::DoubleBuffered);

        // Without blocks nothing can be streamed, so all of it is pinned.
        let whole = language_model_header(&[(0, GIB), (GROUP_STAGE_VISION, 3 * GIB)]);
        assert_eq!(extract_v2_header_group_layout(&whole, "model"), Some((4 * GIB, 4 * GIB, vec![])));
    }

    #[test]
    fn live_admission_counts_the_weights_outside_the_blocks() {
        const MIB: u64 = 1 << 20;

        // Qwen3.5 9B in BF16.
        let (table, block, head) = (1940 * MIB, 412 * MIB, 1940 * MIB);
        let mut groups = vec![(0, table), (GROUP_STAGE_LM_HEAD, head), (GROUP_STAGE_VISION, 870 * MIB), (GROUP_STAGE_MTP, 460 * MIB)];
        groups.extend((1..=32).map(|index| (index, block)));
        let dir = tempfile::tempdir().unwrap();
        let header = dir.path().join("chat.cozytensors");
        fs::write(&header, language_model_header(&groups).to_cbor().unwrap()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig::default())
            .with_simulated_device_total_mem(Some(24 * 1024 * MIB));
        let Command::Start(mut start) = sample_start_command() else {
            unreachable!()
        };
        start.application = "qwen3_5:app".into();
        assert!(session.handle_command(Command::Start(start)).unwrap().ok);
        let loaded = session.handle_command(sample_load_command(&header)).unwrap();
        assert!(loaded.ok, "{} ({})", loaded.code, loaded.detail);
        let spec = session.constructions["c1"].live_admission_spec(None, 1, 1, AttentionCopies::None);
        let admit = |usable: u64| {
            let card = usable + crate::gpu_residency::DEFAULT_DRIVER_OVERHEAD_BYTES;
            GpuDeviceResidency::new(-1, card).evaluate_live_admission(&spec, &BTreeSet::new())
        };
        let full = |usable| admit(usable).unwrap().varena_regime == varena::ExecutionRegime::FullResident;

        let embeddings_and_blocks = table + 32 * block + spec.peak_activation_bytes;
        let all = embeddings_and_blocks + head + (870 + 460) * MIB;
        assert!(!full(embeddings_and_blocks), "the LM head has no room");
        assert!(!full(embeddings_and_blocks + head), "the vision tower and the draft head have no room");
        assert!(!full(all - 2 * MIB));
        assert!(full(all), "the picture encoder is a model of its own");

        // The least a pass can run with holds the head beside one block, and nothing that it doesn't read.
        let least = table + head + block + spec.min_activation_bytes;
        assert_eq!(admit(least).unwrap().min_floor_bytes, least);
        assert!(matches!(admit(least - 2 * MIB), Err(LiveAdmissionRefusal::InfeasibleFloor { .. })));

        // Before the GPU's libraries are loaded it isn't refused for what they may leave free.
        let card = GpuDeviceResidency::new(-1, least + crate::gpu_residency::DEFAULT_DRIVER_OVERHEAD_BYTES);
        let more = 192 * MIB;
        let fresh = crate::gpu_residency::GpuResidencySnapshot { unmeasured_reserve_bytes: more, ..card.snapshot() };
        assert_eq!(card.admit(&spec, &fresh, more).unwrap().min_floor_bytes, least);
        assert!(card.admit(&spec, &fresh, more + 2 * MIB).is_err());
    }

    #[test]
    fn park_release_hook_preserves_cached_weights_without_memory_pressure() {
        // GEMINI-NEXT-11 §4 #5: Parking a GPU parent to await child runs must NOT evict warm
        // cached weights without memory pressure — only ephemeral pending Rung-1 slabs drain,
        // and a fresh ResidencyReport is emitted with warm GPU models still resident.
        const GIB: u64 = 1 << 30;
        let ws = WorkerState::new(&[0]);
        let dev = ws.vram_authority().get_or_create_device(0, 24 * GIB);
        dev.set_model_residency(
            "flux3-klein",
            ModelResidencyTier::Gpu,
            10 * GIB,
            12 * GIB,
            10 * GIB,
            1,
        );

        let sink = Arc::new(BufferedFrameSink::default());
        let dyn_sink: Arc<dyn FrameSink> = sink.clone();
        prepare_gpu_park_release(&ws, 0, &dyn_sink)
            .expect("unpressured park release hook must succeed");

        let rec = dev.model("flux3-klein").expect("cached model must remain tracked");
        assert_eq!(
            rec.residency,
            ModelResidencyTier::Gpu,
            "park release hook must NOT evict or demote cached weights without memory pressure"
        );
        assert_eq!(rec.weight_vram_bytes, 10 * GIB);

        let frames = sink.frames.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert_eq!(frames.len(), 1, "expected one fresh ResidencyReport frame");
        let report: Frame = serde_json::from_value(frames[0].clone()).expect("valid Frame JSON");
        assert_eq!(report.event, Some(Event::ResidencyReport));
        assert_eq!(report.gpu_residency.len(), 1);
        assert!(
            report.gpu_residency[0]
                .resident_models
                .iter()
                .any(|m| m.construction == "flux3-klein" && m.tier == ResidencyTier::Gpu),
            "ResidencyReport emitted on park must advertise warm GPU model as still resident: {:?}",
            report.gpu_residency[0].resident_models
        );

        // Poisoned CUDA device must still fail closed before parking.
        ws.mark_devices_cuda_poisoned(&[0], "test xid 79");
        let err = prepare_gpu_park_release(&ws, 0, &dyn_sink)
            .expect_err("poisoned CUDA context must fail park release hook");
        assert!(err.contains("poisoned"), "unexpected error: {err}");
    }

    #[test]
    fn load_qwen35_accepts_ph3_prompt_upsampler_component_and_refuses_unscoped_or_foreign() {
        use tensorfs::format::{
            Body, COZY_ARCH_P_H3_IMAGE_DIT, COZY_ARCH_P_H3_TEXT_CONNECTOR, COZY_ARCH_PROCESSOR,
            COZY_ARCH_QWEN3_5_LM, COZY_ARCH_QWEN3_VL_LM, ClassRef, Component, ComponentV2,
            Config, Dtype, GROUP_PINNED_SHARED, GroupKind, GroupMeta, Header, Location, Metadata,
            Tensor as TfsTensor,
        };

        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let align = tensorfs::format::ALIGN;
        let mut chunks = Vec::new();
        let mut build_comp_tensors =
            |specs: &[(&str, Dtype, Vec<u64>)]| -> (Vec<TfsTensor>, BTreeMap<u32, GroupMeta>, Vec<u32>) {
                let chunk_idx = chunks.len() as u32;
                let mut cursor = 0u64;
                let mut tensors = Vec::with_capacity(specs.len());
                for (key, dtype, shape) in specs {
                    cursor = (cursor + align - 1) & !(align - 1);
                    let length = dtype.byte_len(shape).unwrap();
                    tensors.push(TfsTensor {
                        key: (*key).to_owned(),
                        dtype: dtype.clone(),
                        shape: shape.clone(),
                        body: Body::Data(Location {
                            chunk: u64::from(chunk_idx),
                            offset: cursor,
                            length,
                        }),
                    });
                    cursor += length;
                }
                cursor = (cursor + align - 1) & !(align - 1);
                let chunk_ref = store.put_bytes(&vec![0u8; cursor as usize]).unwrap();
                chunks.push(chunk_ref);
                let n = tensors.len();
                let groups = BTreeMap::from([(
                    GROUP_PINNED_SHARED,
                    GroupMeta {
                        kind: GroupKind::PinnedShared,
                        aligned_bytes: cursor,
                    },
                )]);
                (tensors, groups, vec![GROUP_PINNED_SHARED; n])
            };

        let (transformer_tensors, transformer_groups, transformer_tg) = build_comp_tensors(&[
            ("audio_proj_in.weight", Dtype::BF16, vec![64, 32]),
            ("token_refiner.final_norm.weight", Dtype::BF16, vec![64]),
            ("transformer_blocks.0.adaln_proj.table", Dtype::BF16, vec![1, 6, 64]),
        ]);
        let (connector_tensors, connector_groups, connector_tg) = build_comp_tensors(&[
            ("input_mean", Dtype::F32, vec![4]),
            ("input_std", Dtype::F32, vec![4]),
            ("proj.weight", Dtype::F32, vec![4, 4]),
            ("output_mean", Dtype::F32, vec![4]),
            ("output_std", Dtype::F32, vec![4]),
            ("sink_embedding", Dtype::F32, vec![4]),
        ]);
        let (te_tensors, te_groups, te_tg) = build_comp_tensors(&[
            ("token_embd.weight", Dtype::BF16, vec![16, 16]),
        ]);
        let (pup_tensors, pup_groups, pup_tg) = build_comp_tensors(&[
            ("token_embd.weight", Dtype::BF16, vec![16, 16]),
            ("blk.0.ffn_gate.weight", Dtype::BF16, vec![16, 16]),
            ("output.weight", Dtype::BF16, vec![16, 16]),
        ]);

        let mk_tok = |marker: &str| {
            let bytes = serde_json::to_vec(&json!({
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
                    "vocab": { "<unk>": 0, marker: 1 },
                    "unk_token": "<unk>"
                }
            }))
            .unwrap();
            store.put_bytes(&bytes).unwrap()
        };
        let te_tok_ref = mk_tok("te_qwen3vl_tok");
        let pup_tok_ref = mk_tok("pup_qwen35_tok");

        let mut dit_cfg = minimax_h3::MinimaxH3Config::fl2va();
        dit_cfg.modulation = minimax_h3::MinimaxH3Modulation::AdalnPruned;
        let dit_cfg_map = serde_json::to_value(&dit_cfg)
            .unwrap()
            .as_object()
            .unwrap()
            .clone();
        let conn_cfg_map = serde_json::to_value(&minimax_h3::TextConnectorConfig::canonical())
            .unwrap()
            .as_object()
            .unwrap()
            .clone();
        let te_cfg = json!({ "model_type": "qwen3_vl", "tie_word_embeddings": false })
            .as_object()
            .unwrap()
            .clone();
        let pup_cfg = json!({ "model_type": "qwen3_5", "tie_word_embeddings": false })
            .as_object()
            .unwrap()
            .clone();

        let hdr = Header::new_v2(
            chunks,
            None,
            vec![
                ComponentV2 {
                    component: Component {
                        name: "transformer".into(),
                        class: ClassRef::new("diffusers", "0.36.0", "PH3Image"),
                        config: dit_cfg_map,
                        tensors: transformer_tensors,
                        assets: BTreeMap::new(),
                        config_file: None,
                    },
                    arch: COZY_ARCH_P_H3_IMAGE_DIT.into(),
                    groups: transformer_groups,
                    tensor_groups: transformer_tg,
                },
                ComponentV2 {
                    component: Component {
                        name: "text_connector".into(),
                        class: ClassRef::new("cozy", "0.30.0", "TextConnector"),
                        config: conn_cfg_map,
                        tensors: connector_tensors,
                        assets: BTreeMap::new(),
                        config_file: None,
                    },
                    arch: COZY_ARCH_P_H3_TEXT_CONNECTOR.into(),
                    groups: connector_groups,
                    tensor_groups: connector_tg,
                },
                ComponentV2 {
                    component: Component {
                        name: "text_encoder".into(),
                        class: ClassRef::new("transformers", "5", "Qwen3VLModel"),
                        config: te_cfg,
                        tensors: te_tensors,
                        assets: BTreeMap::new(),
                        config_file: None,
                    },
                    arch: COZY_ARCH_QWEN3_VL_LM.into(),
                    groups: te_groups,
                    tensor_groups: te_tg,
                },
                ComponentV2 {
                    component: Component {
                        name: "processor".into(),
                        class: ClassRef::new("transformers", "5", "Qwen2VLProcessor"),
                        config: Config::new(),
                        tensors: vec![],
                        assets: BTreeMap::from([("tokenizer.json".into(), te_tok_ref)]),
                        config_file: None,
                    },
                    arch: COZY_ARCH_PROCESSOR.into(),
                    groups: BTreeMap::new(),
                    tensor_groups: Vec::new(),
                },
                ComponentV2 {
                    component: Component {
                        name: "prompt_upsampler".into(),
                        class: ClassRef::new("transformers", "5", "Qwen3_5ForConditionalGeneration"),
                        config: pup_cfg,
                        tensors: pup_tensors,
                        assets: BTreeMap::new(),
                        config_file: None,
                    },
                    arch: COZY_ARCH_QWEN3_5_LM.into(),
                    groups: pup_groups,
                    tensor_groups: pup_tg,
                },
                ComponentV2 {
                    component: Component {
                        name: "prompt_upsampler_processor".into(),
                        class: ClassRef::new("transformers", "5", "Qwen3_5Processor"),
                        config: Config::new(),
                        tensors: vec![],
                        assets: BTreeMap::from([("tokenizer.json".into(), pup_tok_ref)]),
                        config_file: None,
                    },
                    arch: COZY_ARCH_PROCESSOR.into(),
                    groups: BTreeMap::new(),
                    tensor_groups: Vec::new(),
                },
            ],
            Metadata::new(),
        )
        .unwrap();
        let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let snapshot = format!("sha256:{}", href.sha256);

        let mut session = ExecutorSession::new(ServerConfig {
            root: Some(dir.path().to_path_buf()),
            ..ServerConfig::default()
        })
        .with_simulated_device_total_mem(Some(24 * GIB));
        let Command::Start(mut start) = sample_start_command() else {
            unreachable!()
        };
        start.application = "qwen3_5:app".into();
        start.gpu_memory_limit = Some(24 * GIB);
        assert!(session.handle_command(Command::Start(start)).unwrap().ok);

        let mk_load = |construction: &str, components: Vec<String>| {
            Command::Load(Box::new(Load {
                construction: construction.into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![Binding {
                    model_binding_path: "ask.models.model".into(),
                    model_parameter_name: "model".into(),
                    application: "qwen3_5:app".into(),
                    store: dir.path().to_string_lossy().into_owned(),
                    snapshot: snapshot.clone(),
                    components,
                    ..Default::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            }))
        };

        // 1. Explicit `components: ["prompt_upsampler"]` succeeds, binds `"prompt_upsampler"`, and
        //    loads the scoped `prompt_upsampler_processor` tokenizer (NOT `processor`).
        let ok_frame = session
            .handle_command(mk_load("ph3-pup-ok", vec!["prompt_upsampler".into()]))
            .unwrap();
        assert!(
            ok_frame.ok,
            "qwen3.5/ask must load p-h3-image:prompt_upsampler cleanly: {} ({})",
            ok_frame.code, ok_frame.detail
        );
        let loaded = &session.constructions["ph3-pup-ok"];
        assert_eq!(loaded.family(), "llm");
        assert_eq!(loaded.model.component_name(), "prompt_upsampler");
        assert_eq!(
            loaded.slots["ask.models.model"].component.as_deref(),
            Some("prompt_upsampler")
        );
        let tok = loaded.primary_tokenizer().expect("tokenizer loaded");
        assert!(tok.token_to_id("pup_qwen35_tok").is_some());
        assert!(tok.token_to_id("te_qwen3vl_tok").is_none());

        // 2. Unscoped `components: []` refuses cleanly with `weight_validation_failed`.
        let unscoped = session
            .handle_command(mk_load("ph3-unscoped", vec![]))
            .unwrap();
        assert!(!unscoped.ok);
        assert_eq!(unscoped.code, "weight_validation_failed");
        assert!(
            unscoped.detail.contains("p-h3-image"),
            "unexpected detail: {}",
            unscoped.detail
        );

        // 3. Explicit `components: ["transformer"]` refuses cleanly with `weight_validation_failed`.
        let foreign_dit = session
            .handle_command(mk_load("ph3-dit", vec!["transformer".into()]))
            .unwrap();
        assert!(!foreign_dit.ok);
        assert_eq!(foreign_dit.code, "weight_validation_failed");

        // 4. Explicit `components: ["text_encoder"]` refuses loudly as encode-only.
        let encode_only = session
            .handle_command(mk_load("ph3-te", vec!["text_encoder".into()]))
            .unwrap();
        assert!(!encode_only.ok);
        assert!(
            encode_only.detail.contains("encode-only"),
            "unexpected detail: {}",
            encode_only.detail
        );
    }

    #[test]
    fn command_yield_and_paused_invoke_frame_preserve_warm_worker_and_validate_resume_path() {
        // 1. Early `request_clean_yield` (before Invoke registers its gate) latches cleanly for
        //    the matching attempt and never trips legacy parking `is_yield_requested`.
        let reg = ActiveYieldRegistry::default();
        reg.request_clean_yield("req-early", Some(executor_api::AttemptId(1)));
        let g_early = reg.register("req-early", Some(executor_api::AttemptId(1)));
        assert!(g_early.is_clean_yield_requested());
        assert!(!g_early.is_yield_requested());
        reg.cancel("req-early");
        assert!(g_early.is_cancelled() && !g_early.is_clean_yield_requested());
        reg.unregister("req-early");

        // 1b. Regression (PR #5598 P1): a late `Yield` for attempt 1 arriving AFTER attempt 1
        //     unregisters MUST NOT leak in `pending_clean_yields` and MUST NEVER falsely pause
        //     resumed attempt 2 reusing the same `request_id` (both attempt-fenced & unscoped!).
        let g_a1 = reg.register("req-reuse", Some(executor_api::AttemptId(1)));
        assert!(!g_a1.is_clean_yield_requested());
        reg.unregister("req-reuse");
        reg.request_clean_yield("req-reuse", Some(executor_api::AttemptId(1)));
        reg.request_clean_yield("req-reuse", None);
        assert!(
            reg.state.lock().unwrap().pending_clean_yields.is_empty(),
            "late yields after attempt 1 unregister must be dropped without leaking"
        );
        let g_a2 = reg.register("req-reuse", Some(executor_api::AttemptId(2)));
        assert!(
            !g_a2.is_clean_yield_requested(),
            "late yield for attempt 1 must NEVER pause resumed attempt 2"
        );
        // Late yield for attempt 1 arriving while attempt 2 is active is also ignored.
        reg.request_clean_yield("req-reuse", Some(executor_api::AttemptId(1)));
        assert!(!g_a2.is_clean_yield_requested());
        // Yield targeting attempt 2 DOES pause attempt 2 cleanly.
        reg.request_clean_yield("req-reuse", Some(executor_api::AttemptId(2)));
        assert!(g_a2.is_clean_yield_requested());
        reg.unregister("req-reuse");

        // 1c. Queued attempt 2 ignores stale attempt-1 yield and latches genuine early attempt-2 yield.
        reg.note_queued_invoke("req-reuse", Some(executor_api::AttemptId(2)));
        reg.request_clean_yield("req-reuse", Some(executor_api::AttemptId(1)));
        assert!(reg.state.lock().unwrap().pending_clean_yields.is_empty());
        reg.request_clean_yield("req-reuse", Some(executor_api::AttemptId(2)));
        let g_q2 = reg.register("req-reuse", Some(executor_api::AttemptId(2)));
        assert!(g_q2.is_clean_yield_requested());
        reg.unregister("req-reuse");

        // 2. Live `Command::Yield` via `ExecutorSession` sets the active gate's clean yield flag
        //    with zero reply frame, and synchronous `on_cancel` cancels the active yield gate.
        let mut session = ExecutorSession::new(ServerConfig::default());
        let g_live = session.yield_registry().register(
            "req-live",
            Some(executor_api::AttemptId(1)),
        );
        assert!(!g_live.is_clean_yield_requested());
        let mut sink = Vec::new();
        let reply = session
            .handle_command_with_writer(
                Command::Yield(executor_api::Yield {
                    request_id: "req-live".into(),
                    attempt_id: Some(executor_api::AttemptId(1)),
                }),
                &mut sink,
            )
            .unwrap();
        assert!(reply.is_none());
        assert!(g_live.is_clean_yield_requested());
        assert!(!g_live.is_yield_requested());
        session.on_cancel("req-live");
        assert!(
            g_live.stats().is_cancelled,
            "synchronous ExecutorSession::on_cancel must cancel the active yield gate"
        );
        session.yield_registry().unregister("req-live");

        // 3. `paused_invoke_frame` reports `terminal == "paused"`, `quiescent == true`, carries
        //    `PausedCheckpoint` on rank 0 (None on followers), and is NOT classified as failed/canceled.
        let r0_frame = paused_invoke_frame(
            "req-pause-r0",
            true,
            3,
            20,
            128 << 20,
            true,
            Instant::now(),
        );
        assert!(r0_frame.ok && r0_frame.quiescent);
        assert!(!invoke_settled_failed_or_cancelled(&r0_frame));
        let r0_out = r0_frame.outcome.as_ref().expect("outcome");
        assert_eq!(r0_out.terminal, "paused");
        assert_eq!(
            r0_out.paused_checkpoint,
            Some(PausedCheckpoint { next_step: 3, total_steps: 20 })
        );
        let follower_frame =
            paused_invoke_frame("req-pause-f", false, 3, 20, 64 << 20, true, Instant::now());
        assert_eq!(
            follower_frame.outcome.as_ref().and_then(|o| o.paused_checkpoint.as_ref()),
            None
        );

        // 4. An `Invoke` that is to go on with a paused call without its state fails closed with
        //    `invalid_resume_checkpoint` before GPU kernel probing.
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("flux2.cozytensors");
        fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();
        let spool = dir.path().join("spool-resume-missing");
        fs::create_dir_all(&spool).unwrap();
        let mut inv = match sample_invoke_command("req-missing-ckpt", &spool) {
            Command::Invoke(i) => *i,
            _ => unreachable!(),
        };
        inv.resume_checkpoint = true;
        let frames = round_trip_commands(
            vec![
                sample_start_command(),
                sample_load_command(&header_path),
                Command::PrepareRequest(PrepareRequest {
                    request_id: "req-missing-ckpt".into(),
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
        let inv_reply = frames.last().expect("invoke reply");
        assert_eq!(inv_reply.reply, "invoke");
        assert!(inv_reply.ok && inv_reply.quiescent);
        assert_eq!(
            inv_reply.outcome.as_ref().map(|o| (o.terminal.as_str(), o.code.as_str())),
            Some(("refused", "invalid_resume_checkpoint"))
        );
    }

    #[test]
    fn quantize_store_paths_propagates_configured_tensorfs_store() {
        let tfs_store = PathBuf::from("/var/lib/tensorfs");
        let inv_store = PathBuf::from("/var/lib/custom-invoke-store");
        let work_root = PathBuf::from("/var/lib/cozy/work-root");

        // Production worker case (`leviathan`): `--tensorfs-store` is set, `--root` and
        // `Invoke.store` are both `None`. Both source and output MUST target `--tensorfs-store`
        // rather than falling back to `None` (`$HOME/.cache/tensorfs`).
        let cfg_tfs = ServerConfig {
            tensorfs_store: Some(tfs_store.clone()),
            ..ServerConfig::default()
        };
        assert_eq!(
            quantize_store_paths(&cfg_tfs, None),
            (Some(tfs_store.as_path()), Some(tfs_store.as_path()))
        );
        assert_eq!(cfg_tfs.store_root(), Some(tfs_store.as_path()));

        // Per-invoke `Invoke.store` overrides output_store while preserving configured source store.
        assert_eq!(
            quantize_store_paths(&cfg_tfs, Some(inv_store.as_path())),
            (Some(tfs_store.as_path()), Some(inv_store.as_path()))
        );

        // When `--tensorfs-store` is absent, `Invoke.store` takes precedence over `--root`.
        let cfg_root_only = ServerConfig {
            root: Some(work_root.clone()),
            ..ServerConfig::default()
        };
        assert_eq!(
            quantize_store_paths(&cfg_root_only, Some(inv_store.as_path())),
            (Some(inv_store.as_path()), Some(inv_store.as_path()))
        );
        assert_eq!(
            quantize_store_paths(&cfg_root_only, None),
            (Some(work_root.as_path()), Some(work_root.as_path()))
        );

        // `--tensorfs-store` wins over `--root` when both are set.
        let cfg_both = ServerConfig {
            root: Some(work_root),
            tensorfs_store: Some(tfs_store.clone()),
            ..ServerConfig::default()
        };
        assert_eq!(
            quantize_store_paths(&cfg_both, None),
            (Some(tfs_store.as_path()), Some(tfs_store.as_path()))
        );
        assert_eq!(cfg_both.store_root(), Some(tfs_store.as_path()));
    }

    #[test]
    fn cl1495_inline_only_empty_spool_handles_work_dir_and_large_canonical_json() {
        // 1. `RunCtx::with_scratch_base(Path::new(""))` must allow `create_optional_work_dir()`
        //    to return `Ok(None)` instead of crashing with `"invoke.spool path must not be empty"`.
        let mut sink = Vec::<u8>::new();
        let policies = RunPolicies {
            device: 0,
            vram_budget_bytes: 0,
            vram_cap_bytes: None,
            sidecar_path: PathBuf::new(),
            profile: strassen::adapter::InferenceProfile::Quality,
            attention_backend: None,
            quant_policy: strassen::adapter::QuantPolicy::auto(),
        };
        let run_ctx = RunCtx::new(
            "inline-child-1",
            Arc::new(AtomicBool::new(false)),
            &mut sink,
            policies,
        )
        .with_scratch_base(Path::new(""));
        assert!(
            run_ctx
                .create_optional_work_dir()
                .expect("empty spool must succeed cleanly")
                .is_none()
        );

        // 2. Small JSON with empty spool inlines directly without creating any file.
        let small = br#"{"text":"ok"}"#;
        let small_ref = emit_result_doc(Path::new(""), small).expect("small inline_only doc");
        assert_eq!(small_ref.inline_json.as_deref(), Some(r#"{"text":"ok"}"#));
        assert_eq!(small_ref.length, small.len() as u64);

        // 3. >= 4 MiB canonical JSON with empty spool STILL inlines cleanly instead of omitting
        //    `inline_json` without a `result.canonical` file on disk.
        let large_str = format!(r#"{{"payload":"{}"}}"#, "x".repeat(5 * 1024 * 1024));
        let large_ref =
            emit_result_doc(Path::new(""), large_str.as_bytes()).expect("5 MiB inline_only doc");
        assert_eq!(large_ref.inline_json.as_deref(), Some(large_str.as_str()));
        assert_eq!(large_ref.length, large_str.len() as u64);

        // 4. Non-UTF-8 bytes with empty spool fail loudly rather than returning `inline_json: None`.
        let err = emit_result_doc(Path::new(""), &[0xff, 0xfe, 0x00])
            .expect_err("non-utf8 inline_only must fail loudly");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[cfg(feature = "wasm")]
    #[test]
    fn wasm_cache_eviction_prunes_constructions_and_bridge_wires_emit_and_rejects_memo() {
        let dir = tempfile::tempdir().unwrap();

        // 1. Cache eviction at >64 distinct `.wasm` modules prunes matching `wasm_constructions`
        //    and reports evicted construction names in `Start.fields.evicted_wasm_constructions`.
        let mut sess = ExecutorSession::new(ServerConfig::default());
        let build_unique_wasm = |tag: u32| {
            let body = format!("{{\"tag\":{tag}}}");
            let body_len = body.len();
            let body_escaped = body.replace('"', "\\\"");
            wat::parse_str(&format!(
                r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
  ))
  (alias export $host "error" (type $herr))
  (core module $m
    (memory (export "memory") 1)
    (data (i32.const 1024) "{body_escaped}")
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 2048))
    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      (i32.store8 (i32.const 64) (i32.const 0))
      (i32.store (i32.const 68) (i32.const 1024))
      (i32.store (i32.const 72) (i32.const {body_len}))
      (i32.const 64)
    )
  )
  (core instance $mi (instantiate $m))
  (alias core export $mi "memory" (core memory $mem))
  (alias core export $mi "cabi_realloc" (core func $realloc))
  (alias core export $mi "invoke" (core func $c_inv))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_inv) (memory $mem) (realloc $realloc))
  )
)
"#
            ))
            .expect("valid unique wasm component")
        };

        let mut total_evicted = Vec::new();
        for i in 0..=(MAX_CACHED_WASM_MODULES as u32) {
            let wasm_path = dir.path().join(format!("mod_{i}.wasm"));
            fs::write(&wasm_path, build_unique_wasm(i)).unwrap();
            let start = sess.on_start(executor_api::Start {
                devices: "cpu".into(),
                application: format!("wasm:app-{i}"),
                wasm_module: Some(wasm_path),
                ..executor_api::Start::default()
            });
            assert!(start.ok, "start {i} failed: {} {}", start.code, start.detail);
            if let Some(arr) = start
                .fields
                .get("evicted_wasm_constructions")
                .and_then(Value::as_array)
            {
                for v in arr {
                    if let Some(s) = v.as_str() {
                        total_evicted.push(s.to_owned());
                    }
                }
            }
            let load = sess.on_load(executor_api::Load {
                construction: format!("c-wasm-{i}"),
                tensorfs: None,
                actor: String::new(),
                devices: "cpu".into(),
                models: vec![],
                attention_pin: String::new(),
                store_leases: vec![],
            });
            assert!(load.ok, "load {i} failed: {} {}", load.code, load.detail);
        }
        assert!(
            total_evicted.contains(&"c-wasm-0".to_owned()),
            "expected LRU construction c-wasm-0 to be pruned and reported on eviction; got {total_evicted:?}"
        );
        assert!(
            !sess.wasm_constructions.contains_key("c-wasm-0"),
            "evicted construction must not remain dangling in wasm_constructions"
        );
        assert!(sess.wasm_modules.len() <= MAX_CACHED_WASM_MODULES);
        assert!(sess.wasm_constructions.len() <= MAX_CACHED_WASM_CONSTRUCTIONS);

        // 2. BridgeBackend fails loudly on `memo-get` instead of silently returning None, AND
        //    wires `emit-output` into `Frame.outputs` with the emitted name and media_type.
        let bridge_wasm = wat::parse_str(
            r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (export "artifact" (type $art (sub resource)))
    (export "memo-get" (func (param "key" string) (result (result (option (list u8)) (error $err)))))
    (export "write-output" (func (param "name" string) (param "mime" string) (param "bytes" (list u8)) (result (result (own $art) (error $err)))))
    (export "emit-output" (func (param "name" string) (param "art" (borrow $art)) (result (result (error $err)))))
  ))
  (alias export $host "error" (type $herr))
  (alias export $host "artifact" (type $hart))

  (core module $mem_mod
    (memory (export "memory") 2)
    (global $bump (mut i32) (i32.const 8192))
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
      (local $ptr i32)
      (local.set $ptr (global.get $bump))
      (global.set $bump (i32.add (local.get $ptr) (i32.and (i32.add (local.get 3) (i32.const 7)) (i32.const -8))))
      (local.get $ptr)
    )
  )
  (core instance $mem_inst (instantiate $mem_mod))
  (alias core export $mem_inst "memory" (core memory $mem))
  (alias core export $mem_inst "cabi_realloc" (core func $realloc))

  (alias export $host "memo-get" (func $f_mget))
  (alias export $host "write-output" (func $f_write))
  (alias export $host "emit-output" (func $f_emit))
  (core func $c_mget (canon lower (func $f_mget) (memory $mem) (realloc $realloc)))
  (core func $c_write (canon lower (func $f_write) (memory $mem) (realloc $realloc)))
  (core func $c_emit (canon lower (func $f_emit) (memory $mem) (realloc $realloc)))
  (core func $c_drop (canon resource.drop $hart))

  (core instance $hc
    (export "memo-get" (func $c_mget))
    (export "write-output" (func $c_write))
    (export "emit-output" (func $c_emit))
    (export "art-drop" (func $c_drop))
  )

  (core module $core
    (import "mem" "memory" (memory 2))
    (import "h" "memo-get" (func $mget (param i32 i32 i32)))
    (import "h" "write-output" (func $write (param i32 i32 i32 i32 i32 i32 i32)))
    (import "h" "emit-output" (func $emit (param i32 i32 i32 i32)))
    (import "h" "art-drop" (func $drop (param i32)))

    (data (i32.const 100) "k1")
    (data (i32.const 120) "raw")
    (data (i32.const 140) "hero_video")
    (data (i32.const 160) "video/mp4")
    (data (i32.const 180) "MP4BYTES")
    (data (i32.const 200) "{\"memo_rejected\":true}")
    (data (i32.const 240) "unexpected_memo_ok")

    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      (local $h i32)
      ;; memo-get MUST return Err (discriminant byte == 1) in GPU worker
      (call $mget (i32.const 100) (i32.const 2) (i32.const 2000))
      (if (i32.eqz (i32.load8_u (i32.const 2000)))
        (then
          (i32.store8 (i32.const 4200) (i32.const 1))
          (i32.store (i32.const 4204) (i32.const 240))
          (i32.store (i32.const 4208) (i32.const 18))
          (i32.store (i32.const 4212) (i32.const 240))
          (i32.store (i32.const 4216) (i32.const 18))
          (i32.store8 (i32.const 4220) (i32.const 0))
          (return (i32.const 4200))
        )
      )
      ;; write-output("raw", "video/mp4") then emit-output("hero_video", h)
      (call $write (i32.const 120) (i32.const 3) (i32.const 160) (i32.const 9) (i32.const 180) (i32.const 8) (i32.const 2100))
      (local.set $h (i32.load (i32.const 2104)))
      (call $emit (i32.const 140) (i32.const 10) (local.get $h) (i32.const 2140))
      (call $drop (local.get $h))

      (i32.store8 (i32.const 4200) (i32.const 0))
      (i32.store (i32.const 4204) (i32.const 200))
      (i32.store (i32.const 4208) (i32.const 22))
      (i32.const 4200)
    )
  )

  (core instance $ci (instantiate $core (with "mem" (instance $mem_inst)) (with "h" (instance $hc))))
  (alias core export $ci "invoke" (core func $c_invoke))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_invoke) (memory $mem) (realloc $realloc))
  )
)
"#,
        )
        .expect("valid bridge parity component");
        let bridge_path = dir.path().join("bridge.wasm");
        fs::write(&bridge_path, &bridge_wasm).unwrap();
        let spool = dir.path().join("spool-bridge");
        fs::create_dir_all(&spool).unwrap();

        let mut bridge_sess = ExecutorSession::new(ServerConfig::default());
        assert!(
            bridge_sess
                .on_start(executor_api::Start {
                    devices: "cpu".into(),
                    application: "wasm:bridge".into(),
                    wasm_module: Some(bridge_path),
                    ..executor_api::Start::default()
                })
                .ok
        );
        assert!(
            bridge_sess
                .on_load(executor_api::Load {
                    construction: "c-bridge".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: "cpu".into(),
                    models: vec![],
                    attention_pin: String::new(),
                    store_leases: vec![],
                })
                .ok
        );
        let mut sink = Vec::new();
        let mut bridge_inv = match sample_invoke_command("req-bridge", &spool) {
            Command::Invoke(i) => *i,
            _ => unreachable!(),
        };
        bridge_inv.construction = "c-bridge".into();
        bridge_inv.entrypoint = "run".into();
        let inv = bridge_sess
            .on_invoke(bridge_inv, &mut sink)
            .expect("invoke bridge");
        assert_eq!(
            inv.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded"),
            "bridge invoke failed: {:?}",
            inv.outcome
        );
        assert!(
            inv.outputs
                .iter()
                .any(|o| o.output_id == "hero_video" && o.media_type == "video/mp4"),
            "expected emitted hero_video (video/mp4) in Frame.outputs, got {:?}",
            inv.outputs
        );
    }

    #[test]
    fn load_refuses_legacy_v1_checkpoint_loudly() {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, ObjectRef, Tensor};

        let dir = tempfile::tempdir().unwrap();
        let v2_bytes = build_synthetic_flux2_header_cbor();
        let v2_path = dir.path().join("primary_v2.cozytensors");
        fs::write(&v2_path, &v2_bytes).unwrap();

        let v2_hdr = Header::from_cbor(&v2_bytes).unwrap();
        let v1_hdr = Header::new(
            v2_hdr.chunks.clone(),
            None,
            v2_hdr.components().to_vec(),
            Metadata::new(),
        )
        .unwrap();
        let v1_path = dir.path().join("legacy_v1.cozytensors");
        fs::write(&v1_path, v1_hdr.to_cbor().unwrap()).unwrap();

        let make_v1_companion = |file_name: &str, comp_name: &str, class_ns: &str, class_name: &str, sha_ch: &str| {
            let chunk = ObjectRef {
                sha256: sha_ch.repeat(64),
                length: align_chunk(16),
            };
            let comp = Component {
                name: comp_name.into(),
                class: ClassRef::new(class_ns, "1", class_name),
                config: Config::new(),
                tensors: vec![Tensor {
                    key: format!("{comp_name}.weight"),
                    dtype: Dtype::BF16,
                    shape: vec![2, 4],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 16,
                    }),
                }],
                assets: BTreeMap::new(),
                config_file: None,
            };
            let p = dir.path().join(file_name);
            fs::write(
                &p,
                Header::new(vec![chunk], None, vec![comp], Metadata::new())
                    .unwrap()
                    .to_cbor()
                    .unwrap(),
            )
            .unwrap();
            p
        };
        let v1_vae_path = make_v1_companion("legacy_vae.cozytensors", "vae", "cozy", "AutoencoderKLFlux2", "a");
        let v1_te_path = make_v1_companion("legacy_te.cozytensors", "text_encoder", "transformers", "Qwen3Model", "b");
        let v1_lora_path = make_v1_companion("legacy_lora.cozytensors", "lora", "peft", "Adapter", "c");

        let mk_binding = |path: &str, ck: &Path| Binding {
            model_binding_path: path.into(),
            model_parameter_name: path.rsplit('.').next().unwrap_or(path).into(),
            application: "flux_3_klein:app".into(),
            snapshot: ck.to_string_lossy().into_owned(),
            ..Default::default()
        };

        let mut session = ExecutorSession::new(ServerConfig::default());
        assert!(session.handle_command(Command::Hello).unwrap().ok);
        let Command::Start(mut start) = sample_start_command() else {
            unreachable!()
        };
        start.application = "flux_3_klein:app".into();
        assert!(session.handle_command(Command::Start(start)).unwrap().ok);

        // 1. Legacy v1 primary checkpoint is refused loudly.
        let reply = session
            .handle_command(sample_load_command(&v1_path))
            .unwrap();
        assert!(!reply.ok, "legacy v1 primary checkpoint must be refused on Load");
        assert!(
            reply.detail.contains(tensorfs::format::V2_REQUIRED_ERROR),
            "expected loud v2 migration hint, got: {} ({})",
            reply.code,
            reply.detail
        );

        // 2. v2 primary + legacy v1 companion VAE is refused loudly.
        let vae_reply = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "v1-vae".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![
                    mk_binding("generate.models.model", &v2_path),
                    mk_binding("generate.models.vae", &v1_vae_path),
                ],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            })))
            .unwrap();
        assert!(!vae_reply.ok, "legacy v1 companion VAE slot must be refused on Load");
        assert!(
            vae_reply.detail.contains(tensorfs::format::V2_REQUIRED_ERROR),
            "expected loud v2 migration hint for v1 VAE, got: {} ({})",
            vae_reply.code,
            vae_reply.detail
        );

        // 3. v2 primary + legacy v1 text_encoder is refused loudly (never collapsed to servable=false).
        let te_reply = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "v1-te".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![
                    mk_binding("generate.models.model", &v2_path),
                    mk_binding("generate.models.text_encoder", &v1_te_path),
                ],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            })))
            .unwrap();
        assert!(!te_reply.ok, "legacy v1 text_encoder slot must be refused on Load");
        assert!(
            te_reply.detail.contains(tensorfs::format::V2_REQUIRED_ERROR),
            "expected loud v2 migration hint for v1 TE, got: {} ({})",
            te_reply.code,
            te_reply.detail
        );

        // 4. v2 primary + legacy v1 user-supplied LoRA adapter slot remains allowed on Load.
        let lora_reply = session
            .handle_command(Command::Load(Box::new(Load {
                construction: "v1-lora".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                models: vec![
                    mk_binding("generate.models.model", &v2_path),
                    mk_binding("generate.models.turbo_lora", &v1_lora_path),
                ],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            })))
            .unwrap();
        assert!(
            lora_reply.ok,
            "v2 primary with legacy v1 LoRA slot must stay allowed, got: {} ({})",
            lora_reply.code,
            lora_reply.detail
        );
    }

    #[test]
    fn set_vram_cap_updates_residency_emits_applied_and_deduplicates_step_boundary_drain() {
        const GIB: u64 = 1 << 30;
        let mut session = ExecutorSession::new(ServerConfig {
            default_vram_bytes: 96 * GIB,
            ..ServerConfig::default()
        })
        .with_simulated_device_total_mem(Some(96 * GIB));

        let start_reply = session
            .handle_command(Command::Start(executor_api::Start {
                devices: "cuda:0".into(),
                application: "flux_3_klein:app".into(),
                gpu_memory_limit: Some(94 * GIB),
                external_vram_cap_bytes: Some(94 * GIB),
                ..Default::default()
            }))
            .expect("Start reply");
        assert!(start_reply.ok);
        assert_eq!(session.vram_cap_bytes(), Some(94 * GIB));

        // 1. Live shrink while idle: emits Event::VramCapApplied + Event::ResidencyReport and
        //    lowers both ExecutorSession::vram_cap_bytes and GpuDeviceResidency software cap.
        let mut wire_buf = Vec::new();
        let ret = session
            .handle_command_with_writer(
                Command::SetVramCap(executor_api::SetVramCap {
                    gpu_memory_limit: 47 * GIB,
                    cap_seq: 1,
                }),
                &mut wire_buf,
            )
            .expect("SetVramCap shrink");
        assert!(ret.is_none());
        assert_eq!(session.vram_cap_bytes(), Some(47 * GIB));
        let dev0 = session.vram_authority().device(0).expect("device 0 context");
        assert_eq!(dev0.snapshot().software_cap_bytes, Some(47 * GIB));

        let mut cursor = std::io::Cursor::new(&wire_buf);
        let mut frames = Vec::new();
        while let Some(raw) = read_frame(&mut cursor).unwrap() {
            frames.push(serde_json::from_slice::<Frame>(&raw).unwrap());
        }
        assert!(
            frames.iter().any(|f| {
                f.event == Some(Event::VramCapApplied)
                    && f.ok
                    && f.vram_cap_bytes == 47 * GIB
                    && f.cap_seq == 1
                    && f.actual_vram_bytes <= 47 * GIB
            }),
            "expected Event::VramCapApplied for cap_seq=1, got {frames:?}"
        );
        assert!(
            frames
                .iter()
                .any(|f| f.event == Some(Event::ResidencyReport)),
            "expected Event::ResidencyReport after SetVramCap"
        );

        // 2. Step-boundary application via ActiveYieldRegistry's shared LiveVramCapController:
        //    when applied during an active invoke, the later post-invoke `on_drain_vram_cap`
        //    updates session policy without emitting a duplicate Event::VramCapApplied.
        let ctrl = session.vram_cap_controller();
        let gate = session.yield_registry().register("req-live-shrink", None);
        assert!(gate.vram_cap_controller().is_some());
        let applied_events: Arc<Mutex<Vec<(Option<u64>, u64, u64)>>> =
            Arc::new(Mutex::new(Vec::new()));
        {
            let log = Arc::clone(&applied_events);
            ctrl.set_on_applied(Some(Arc::new(move |cap, actual, seq| {
                log.lock().unwrap().push((cap, actual, seq));
            })));
        }

        // Simulate IPC reader receiving SetVramCap(94 GiB, seq=2) mid-invoke.
        ctrl.request_cap(Some(94 * GIB), 2);
        let pending = gate
            .vram_cap_controller()
            .unwrap()
            .take_pending()
            .expect("pending cap visible on active invoke gate");
        assert_eq!(pending.cap_bytes, Some(94 * GIB));
        assert_eq!(pending.cap_seq, 2);
        assert!(ctrl.mark_applied(pending.cap_bytes, 12 * GIB, pending.cap_seq));

        // Post-invoke drain updates session state with zero duplicate wire frames.
        let mut drain_buf = Vec::new();
        session
            .on_drain_vram_cap(
                executor_api::SetVramCap {
                    gpu_memory_limit: 94 * GIB,
                    cap_seq: 2,
                },
                &mut drain_buf,
            )
            .unwrap();
        assert_eq!(session.vram_cap_bytes(), Some(94 * GIB));
        assert!(
            drain_buf.is_empty(),
            "post-invoke drain must not emit duplicate VramCapApplied when already applied at step boundary"
        );
        assert_eq!(
            *applied_events.lock().unwrap(),
            vec![(Some(94 * GIB), 12 * GIB, 2)]
        );
        ctrl.set_on_applied(None);
        session.yield_registry().unregister("req-live-shrink");

        // 3. Multiplexed LLM concurrency + in-flight Start cap clamp + stale-seq guard:
        //    - While a multiplexed LLM task is active (`active_llm_tasks > 0`), `on_drain_vram_cap`
        //      must not block or claim `take_pending()`; it leaves the cap for the LLM worker thread
        //      to apply between token steps and emit `VramCapApplied` via `on_applied`.
        //    - A stale out-of-order `DrainVramCap` (`cap_seq < latest_seq`) must not roll back
        //      `start_gpu_memory_limit`.
        //    - An in-flight `Command::Start` built with a wider pre-shrink limit (`94 GiB`) must
        //      not clobber the tighter live `SetVramCap` (`32 GiB`) back upward.
        {
            let applied_mux: Arc<Mutex<Vec<(Option<u64>, u64, u64)>>> =
                Arc::new(Mutex::new(Vec::new()));
            {
                let log = Arc::clone(&applied_mux);
                ctrl.set_on_applied(Some(Arc::new(move |cap, actual, seq| {
                    log.lock().unwrap().push((cap, actual, seq));
                })));
            }
            let _mux_guard = ActiveLlmTaskGuard::enter(Arc::clone(&session.active_llm_tasks));
            ctrl.request_cap(Some(32 * GIB), 3);
            let mut mux_buf = Vec::new();
            session
                .on_drain_vram_cap(
                    executor_api::SetVramCap {
                        gpu_memory_limit: 32 * GIB,
                        cap_seq: 3,
                    },
                    &mut mux_buf,
                )
                .unwrap();
            assert!(
                ctrl.has_pending(),
                "on_drain_vram_cap must leave pending cap for active multiplexed LLM worker thread"
            );
            assert!(mux_buf.is_empty());
            assert_eq!(session.vram_cap_bytes(), Some(32 * GIB));

            // Stale older seq=1 must not roll back `start_gpu_memory_limit`.
            session
                .on_drain_vram_cap(
                    executor_api::SetVramCap {
                        gpu_memory_limit: 94 * GIB,
                        cap_seq: 1,
                    },
                    &mut mux_buf,
                )
                .unwrap();
            assert_eq!(session.vram_cap_bytes(), Some(32 * GIB));

            // Simulated LLM worker thread claims and applies between token steps -> emits callback.
            let pending = ctrl.take_pending().expect("LLM worker claims pending cap");
            assert_eq!((pending.cap_bytes, pending.cap_seq), (Some(32 * GIB), 3));
            assert!(ctrl.mark_applied(pending.cap_bytes, 24 * GIB, pending.cap_seq));
            assert_eq!(
                *applied_mux.lock().unwrap(),
                vec![(Some(32 * GIB), 24 * GIB, 3)]
            );
            drop(_mux_guard);
            ctrl.set_on_applied(None);

            // In-flight `Command::Start` with wider pre-shrink limit (`94 GiB`) clamps to `32 GiB`.
            let start_clamped = session
                .handle_command(Command::Start(executor_api::Start {
                    devices: "cuda:0".into(),
                    application: "flux_3_klein:app".into(),
                    gpu_memory_limit: Some(94 * GIB),
                    external_vram_cap_bytes: Some(94 * GIB),
                    ..Default::default()
                }))
                .expect("Start reply");
            assert!(start_clamped.ok);
            assert_eq!(
                session.vram_cap_bytes(),
                Some(32 * GIB),
                "in-flight Command::Start must not clobber tighter live SetVramCap"
            );

            // When a subsequent Lease #2 Grant(94 GiB) pushes `SetVramCap(94 GiB, seq=4)`
            // to this warm worker, `Start(94 GiB)` cleanly restores `94 GiB` without staying stuck
            // at the prior lease's `32 GiB` override.
            let mut widen_buf = Vec::new();
            session
                .handle_command_with_writer(
                    Command::SetVramCap(executor_api::SetVramCap {
                        gpu_memory_limit: 94 * GIB,
                        cap_seq: 4,
                    }),
                    &mut widen_buf,
                )
                .expect("SetVramCap widen on Lease #2");
            let start_restored = session
                .handle_command(Command::Start(executor_api::Start {
                    devices: "cuda:0".into(),
                    application: "flux_3_klein:app".into(),
                    gpu_memory_limit: Some(94 * GIB),
                    external_vram_cap_bytes: Some(94 * GIB),
                    ..Default::default()
                }))
                .expect("Start reply on Lease #2");
            assert!(start_restored.ok);
            assert_eq!(
                session.vram_cap_bytes(),
                Some(94 * GIB),
                "Lease #2 SetVramCap(94 GiB) + Start(94 GiB) must restore full 94 GiB cap"
            );
            let dev0 = session.vram_authority().device(0).expect("device 0 context");
            assert_eq!(dev0.snapshot().software_cap_bytes, Some(94 * GIB));
        }
    }

    #[test]
    fn on_start_tighter_external_vram_cap_reclaims_warm_worker_residency() {
        const GIB: u64 = 1 << 30;
        let mut session = ExecutorSession::new(ServerConfig {
            default_vram_bytes: 96 * GIB,
            ..ServerConfig::default()
        })
        .with_simulated_device_total_mem(Some(96 * GIB));

        // 1. Cold initial Start(64 GiB): no prior cap or resident weights -> zero redundant reclaim.
        let r1 = session
            .handle_command(Command::Start(executor_api::Start {
                devices: "cuda:0".into(),
                application: "minimax_h3:app".into(),
                gpu_memory_limit: Some(64 * GIB),
                external_vram_cap_bytes: Some(64 * GIB),
                ..Default::default()
            }))
            .expect("initial Start(64 GiB)");
        assert!(r1.ok);
        assert_eq!(session.vram_cap_bytes(), Some(64 * GIB));
        assert!(
            session.test_hooks.applied_idle_vram_caps.is_empty(),
            "cold initial Start must not run redundant reclaim"
        );

        // Seed 24 GiB of warm resident model weights on device 0 (simulating a warm rank).
        let dev0 = session.vram_authority().get_or_create_device(0, 96 * GIB);
        dev0.set_software_vram_cap(Some(64 * GIB));
        dev0.upsert_model(crate::gpu_residency::ModelVramRecord {
            name: "minimax-h3".into(),
            residency: crate::gpu_residency::ModelResidencyTier::Gpu,
            weight_vram_bytes: 24 * GIB,
            verified_peak_vram_bytes: 24 * GIB,
            host_ram_bytes: 0,
            last_used_seq: 1,
            active_leases: 0,
        });

        // 2. Resumed Start(16 GiB) tightens external cap below 64 GiB (and below 24 GiB resident):
        //    synchronously runs `apply_vram_cap_and_reclaim_idle(Some(16 GiB))` and lowers device 0's
        //    software cap to 16 GiB before replying.
        let r2 = session
            .handle_command(Command::Start(executor_api::Start {
                devices: "cuda:0".into(),
                application: "minimax_h3:app".into(),
                gpu_memory_limit: Some(16 * GIB),
                external_vram_cap_bytes: Some(16 * GIB),
                ..Default::default()
            }))
            .expect("resumed Start(16 GiB)");
        assert!(r2.ok);
        assert_eq!(session.vram_cap_bytes(), Some(16 * GIB));
        assert_eq!(dev0.snapshot().software_cap_bytes, Some(16 * GIB));
        assert_eq!(session.test_hooks.applied_idle_vram_caps, vec![Some(16 * GIB)]);

        // 3. Once resident drops <= 16 GiB, steady-state repeated Start(16 GiB) does zero extra work.
        dev0.upsert_model(crate::gpu_residency::ModelVramRecord {
            name: "minimax-h3".into(),
            residency: crate::gpu_residency::ModelResidencyTier::Gpu,
            weight_vram_bytes: 12 * GIB,
            verified_peak_vram_bytes: 24 * GIB,
            host_ram_bytes: 0,
            last_used_seq: 2,
            active_leases: 0,
        });
        let r3 = session
            .handle_command(Command::Start(executor_api::Start {
                devices: "cuda:0".into(),
                application: "minimax_h3:app".into(),
                gpu_memory_limit: Some(16 * GIB),
                external_vram_cap_bytes: Some(16 * GIB),
                ..Default::default()
            }))
            .expect("steady-state Start(16 GiB)");
        assert!(r3.ok);
        assert_eq!(session.test_hooks.applied_idle_vram_caps, vec![Some(16 * GIB)]);

        // 4. Subsequent Start(64 GiB) widens the warm worker cleanly back to 64 GiB.
        let r4 = session
            .handle_command(Command::Start(executor_api::Start {
                devices: "cuda:0".into(),
                application: "minimax_h3:app".into(),
                gpu_memory_limit: Some(64 * GIB),
                external_vram_cap_bytes: Some(64 * GIB),
                ..Default::default()
            }))
            .expect("widened Start(64 GiB)");
        assert!(r4.ok);
        assert_eq!(session.vram_cap_bytes(), Some(64 * GIB));
        assert_eq!(dev0.snapshot().software_cap_bytes, Some(64 * GIB));
        assert_eq!(
            session.test_hooks.applied_idle_vram_caps,
            vec![Some(16 * GIB), Some(64 * GIB)]
        );
    }

    #[test]
    fn on_start_display_limit_change_only_never_reclaims_or_drops_graphs() {
        const GIB: u64 = 1 << 30;
        let mut session = ExecutorSession::new(ServerConfig {
            default_vram_bytes: 24 * GIB,
            ..ServerConfig::default()
        })
        .with_simulated_device_total_mem(Some(24 * GIB));

        // Seed a warm resident model on a desktop display GPU.
        let dev0 = session.vram_authority().get_or_create_device(0, 24 * GIB);
        dev0.upsert_model(crate::gpu_residency::ModelVramRecord {
            name: "flux-klein".into(),
            residency: crate::gpu_residency::ModelResidencyTier::Gpu,
            weight_vram_bytes: 14 * GIB,
            verified_peak_vram_bytes: 14 * GIB,
            host_ram_bytes: 0,
            last_used_seq: 1,
            active_leases: 0,
        });

        // Two Start messages that differ ONLY in `display_limit` (simulating a desktop window
        // resize/open on a monitor GPU) must never run idle reclaim or drop captured graphs.
        let r1 = session
            .handle_command(Command::Start(executor_api::Start {
                devices: "cuda:0".into(),
                application: "flux_3_klein:app".into(),
                display_limit: vec![20 * GIB],
                ..Default::default()
            }))
            .expect("Start #1");
        assert!(r1.ok);
        assert_eq!(session.vram_cap_bytes(), Some(20 * GIB));

        let r2 = session
            .handle_command(Command::Start(executor_api::Start {
                devices: "cuda:0".into(),
                application: "flux_3_klein:app".into(),
                display_limit: vec![12 * GIB],
                ..Default::default()
            }))
            .expect("Start #2 with tighter display_limit");
        assert!(r2.ok);
        assert_eq!(session.vram_cap_bytes(), Some(12 * GIB));
        assert!(
            session.test_hooks.applied_idle_vram_caps.is_empty(),
            "display_limit changes alone must never trigger apply_vram_cap_and_reclaim_idle: {:?}",
            session.test_hooks.applied_idle_vram_caps
        );
        assert_eq!(dev0.reclaim_invocations(), 0);

        // Even when an external arbiter cap IS present, changing ONLY `display_limit` while the
        // external cap stays unchanged (and resident <= external cap) must not trigger reclaim.
        let mut ext_session = ExecutorSession::new(ServerConfig {
            default_vram_bytes: 96 * GIB,
            ..ServerConfig::default()
        })
        .with_simulated_device_total_mem(Some(96 * GIB));
        let ext_dev0 = ext_session.vram_authority().get_or_create_device(0, 96 * GIB);
        ext_dev0.upsert_model(crate::gpu_residency::ModelVramRecord {
            name: "flux-klein".into(),
            residency: crate::gpu_residency::ModelResidencyTier::Gpu,
            weight_vram_bytes: 16 * GIB,
            verified_peak_vram_bytes: 16 * GIB,
            host_ram_bytes: 0,
            last_used_seq: 1,
            active_leases: 0,
        });
        assert!(
            ext_session
                .handle_command(Command::Start(executor_api::Start {
                    devices: "cuda:0".into(),
                    application: "flux_3_klein:app".into(),
                    gpu_memory_limit: Some(64 * GIB),
                    external_vram_cap_bytes: Some(64 * GIB),
                    display_limit: vec![20 * GIB],
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );
        assert!(
            ext_session
                .handle_command(Command::Start(executor_api::Start {
                    devices: "cuda:0".into(),
                    application: "flux_3_klein:app".into(),
                    gpu_memory_limit: Some(64 * GIB),
                    external_vram_cap_bytes: Some(64 * GIB),
                    display_limit: vec![12 * GIB],
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );
        assert!(
            ext_session.test_hooks.applied_idle_vram_caps.is_empty(),
            "display_limit change with unchanged external_vram_cap_bytes must not reclaim: {:?}",
            ext_session.test_hooks.applied_idle_vram_caps
        );
        assert_eq!(ext_dev0.reclaim_invocations(), 0);
    }

    #[test]
    fn apply_invoke_display_limit_tighter_cap_never_reclaims_or_stalls_concurrent_llm() {
        const GIB: u64 = 1 << 30;
        let mut session = ExecutorSession::new(ServerConfig {
            default_vram_bytes: 24 * GIB,
            ..ServerConfig::default()
        })
        .with_simulated_device_total_mem(Some(24 * GIB));

        assert!(
            session
                .handle_command(Command::Start(executor_api::Start {
                    devices: "cuda:0".into(),
                    application: "qwen_lm:app".into(),
                    display_limit: vec![20 * GIB],
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );
        let dev0 = session.vram_authority().get_or_create_device(0, 24 * GIB);
        dev0.set_software_vram_cap(Some(20 * GIB));

        // Simulate a concurrently running multiplexed LLM invoke on device 0 when a second
        // concurrent Invoke arrives carrying a tighter desktop `display_limit` (14 GiB).
        let _mux_guard = ActiveLlmTaskGuard::enter(Arc::clone(&session.active_llm_tasks));
        session.apply_invoke_display_limit(&[14 * GIB], &[0]);

        assert_eq!(session.vram_cap_bytes(), Some(14 * GIB));
        assert_eq!(dev0.snapshot().software_cap_bytes, Some(14 * GIB));
        assert_eq!(
            dev0.reclaim_invocations(),
            0,
            "apply_invoke_display_limit must never run varena reclaim/fence-wait from display_limit"
        );
        assert!(session.test_hooks.applied_idle_vram_caps.is_empty());
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn mid_run_expand_vram_widens_other_warm_idle_models_after_active_model_finishes() {
        use crate::warm_cache::WarmRunnerKey;
        use strassen::author::{AuthorSession, OperationId, RequestSpec};
        use strassen::{Engine, HardwareBudget, SmArch};

        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().unwrap();
        let (hdr_klein, hdr_h3) = (
            dir.path().join("klein.cozytensors"),
            dir.path().join("h3.cozytensors"),
        );
        fs::write(&hdr_klein, build_synthetic_klein_base_header_cbor()).unwrap();
        fs::write(&hdr_h3, build_synthetic_flux2_header_cbor()).unwrap();

        let mut session = ExecutorSession::new(ServerConfig {
            default_vram_bytes: 96 * GIB,
            ..ServerConfig::default()
        })
        .with_simulated_device_total_mem(Some(96 * GIB));

        assert!(
            session
                .handle_command(Command::Start(executor_api::Start {
                    devices: "cuda:0".into(),
                    application: "flux_3_klein:app".into(),
                    gpu_memory_limit: Some(94 * GIB),
                    external_vram_cap_bytes: Some(94 * GIB),
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );
        for (name, path) in [("klein", &hdr_klein), ("h3", &hdr_h3)] {
            let Command::Load(mut load) = sample_load_command(path) else {
                unreachable!()
            };
            load.construction = name.into();
            assert!(session.handle_command(Command::Load(load)).unwrap().ok);
        }

        // Warm both constructions in `ExecutorSession` AND back each with a real `AuthorSession`
        // sharing the session's `LiveVramCapController`.
        let key_klein =
            WarmRunnerKey::new("flux3-klein", 0, "sha-klein", "", strassen::adapter::QuantPolicy::auto());
        let key_h3 =
            WarmRunnerKey::new("minimax-h3", 0, "sha-h3", "", strassen::adapter::QuantPolicy::auto());
        session.constructions["klein"].warm_runner.insert(key_klein, ());
        session.constructions["h3"].warm_runner.insert(key_h3, ());

        let ctrl = session.vram_cap_controller();
        let klein_engine = Engine::cpu_with_vram_budget(SmArch::Sm120, 96 * GIB);
        let h3_engine = Engine::cpu_with_vram_budget(SmArch::Sm120, 96 * GIB);
        let mk_spec = |id, op| {
            RequestSpec::new(
                id,
                OperationId::new("test", op),
                HardwareBudget {
                    usable_vram_bytes: 94 * GIB,
                    vram_cap_bytes: Some(94 * GIB),
                    steps: 4,
                },
            )
        };
        let mut klein_author = AuthorSession::new(Arc::clone(&klein_engine), mk_spec(1, "klein"))
            .with_vram_cap_controller(Arc::clone(&ctrl));
        let mut h3_author = AuthorSession::new(Arc::clone(&h3_engine), mk_spec(2, "h3"))
            .with_vram_cap_controller(Arc::clone(&ctrl));

        // 1. Idle shrink to 24 GiB lowers BOTH Klein and H3 to 24 GiB.
        let mut wire_buf = Vec::new();
        session
            .handle_command_with_writer(
                Command::SetVramCap(executor_api::SetVramCap {
                    gpu_memory_limit: 24 * GIB,
                    cap_seq: 1,
                }),
                &mut wire_buf,
            )
            .unwrap();
        let _ = klein_author.apply_live_vram_cap(Some(24 * GIB));
        let _ = h3_author.apply_live_vram_cap(Some(24 * GIB));
        assert_eq!(session.constructions["klein"].warm_runner.applied_vram_cap(), Some(Some(24 * GIB)));
        assert_eq!(session.constructions["h3"].warm_runner.applied_vram_cap(), Some(Some(24 * GIB)));
        assert_eq!(klein_engine.vram_budget_bytes(), 24 * GIB);
        assert_eq!(klein_author.backend().oom_limit_bytes(), Some(24 * GIB));

        // 2. H3 runs, ExpandVram(94 GiB, seq=2) arrives mid-run, and H3 consumes `take_pending()`.
        ctrl.request_cap(Some(94 * GIB), 2);
        assert!(h3_author.apply_pending_live_vram_cap());
        assert!(!ctrl.has_pending());
        session.constructions["h3"].warm_runner.set_applied_vram_cap(Some(94 * GIB));
        assert_eq!(h3_engine.vram_budget_bytes(), 94 * GIB);
        assert_eq!(h3_author.backend().oom_limit_bytes(), Some(94 * GIB));

        // 3. H3 finishes and `on_drain_vram_cap` sees nothing pending: Klein MUST still be widened
        //    from 24 GiB to 94 GiB without emitting a duplicate VramCapApplied wire frame.
        let mut drain_buf = Vec::new();
        session
            .on_drain_vram_cap(
                executor_api::SetVramCap {
                    gpu_memory_limit: 94 * GIB,
                    cap_seq: 2,
                },
                &mut drain_buf,
            )
            .unwrap();
        assert!(drain_buf.is_empty());
        assert_eq!(
            session.constructions["klein"].warm_runner.applied_vram_cap(),
            Some(Some(94 * GIB)),
            "on_drain_vram_cap must widen warm idle Klein after H3 consumed ExpandVram mid-run"
        );
        assert_eq!(
            session.test_hooks.synced_stale_warm_runners,
            vec![("klein".into(), Some(94 * GIB))],
            "only stale idle runner Klein should be synced (H3 already at 94 GiB)"
        );

        // 4. When Klein runs next, its `AuthorSession` also synchronizes Engine budget and
        //    `oom_limit_bytes` to 94 GiB (never stuck at 24 GiB).
        assert!(klein_author.apply_pending_live_vram_cap());
        assert_eq!(klein_engine.vram_budget_bytes(), 94 * GIB);
        assert_eq!(klein_author.backend().oom_limit_bytes(), Some(94 * GIB));

        // 5. Multiplexed-LLM deferred-drain case: if `on_drain_vram_cap` ran while a concurrent
        //    LLM was active and returned early before syncing Klein, Klein's next `Start(94 GiB)`
        //    still detects Klein's stale applied cap (24 GiB != 94 GiB) and widens Klein!
        session.constructions["klein"].warm_runner.set_applied_vram_cap(Some(24 * GIB));
        session.test_hooks.synced_stale_warm_runners.clear();
        let start_klein = session
            .handle_command(Command::Start(executor_api::Start {
                devices: "cuda:0".into(),
                application: "flux_3_klein:app".into(),
                gpu_memory_limit: Some(94 * GIB),
                external_vram_cap_bytes: Some(94 * GIB),
                ..Default::default()
            }))
            .expect("Start(Klein)");
        assert!(start_klein.ok);
        assert_eq!(
            session.constructions["klein"].warm_runner.applied_vram_cap(),
            Some(Some(94 * GIB))
        );
        assert_eq!(
            session.test_hooks.synced_stale_warm_runners,
            vec![("klein".into(), Some(94 * GIB))]
        );
    }

    #[test]
    fn canceled_invoke_during_live_shrink_still_commits_vram_cap_on_drain() {
        const GIB: u64 = 1 << 30;
        let mut session = ExecutorSession::new(ServerConfig {
            default_vram_bytes: 96 * GIB,
            ..ServerConfig::default()
        })
        .with_simulated_device_total_mem(Some(96 * GIB));
        assert!(
            session
                .handle_command(Command::Start(executor_api::Start {
                    devices: "cuda:0".into(),
                    application: "flux_3_klein:app".into(),
                    gpu_memory_limit: Some(94 * GIB),
                    external_vram_cap_bytes: Some(94 * GIB),
                    ..Default::default()
                }))
                .unwrap()
                .ok
        );

        let ctrl = session.vram_cap_controller();
        let gate = session.yield_registry().register("req-cancel-shrink", None);

        // Shrink arrives out-of-band during invoke, then invoke is canceled before hitting a step
        // boundary (so `take_pending` was never called during the invoke).
        ctrl.request_cap(Some(32 * GIB), 5);
        session.yield_registry().cancel("req-cancel-shrink");
        assert!(gate.is_cancelled());
        session.yield_registry().unregister("req-cancel-shrink");
        assert!(ctrl.has_pending());

        // Post-cancel `on_drain_vram_cap` claims the pending cap cleanly and emits `VramCapApplied`.
        let mut wire_buf = Vec::new();
        session
            .on_drain_vram_cap(
                executor_api::SetVramCap {
                    gpu_memory_limit: 32 * GIB,
                    cap_seq: 5,
                },
                &mut wire_buf,
            )
            .unwrap();
        assert!(!ctrl.has_pending());
        assert_eq!(session.vram_cap_bytes(), Some(32 * GIB));
        let mut cursor = std::io::Cursor::new(&wire_buf);
        let mut frames = Vec::new();
        while let Some(raw) = read_frame(&mut cursor).unwrap() {
            frames.push(serde_json::from_slice::<Frame>(&raw).unwrap());
        }
        assert!(
            frames.iter().any(|f| {
                f.event == Some(Event::VramCapApplied)
                    && f.ok
                    && f.vram_cap_bytes == 32 * GIB
                    && f.cap_seq == 5
            }),
            "post-cancel drain must emit VramCapApplied without hanging, got {frames:?}"
        );
    }

    /// Regression for MUST-FIX #3 & MUST-FIX #1 (`LoadCtx::effective_live_vram_cap`):
    /// - `Command::SetVramCap` (including `ShrinkVram(47 GiB)`, `ExpandVram(94 GiB)`, and
    ///   `SetVramCap(0)`) MUST NEVER widen past CLI `--vram-cap` (`explicit_vram_cap_bytes`) OR
    ///   non-lease `machine.gpu_memory_limit`, while still allowing tighter shrinks below them.
    /// - Out-of-band `reader_vram_cap.request_cap` clamps immediately via `static_cap_ceiling`.
    /// - `LoadCtx::effective_live_vram_cap()` reconciles live shrink/expand with `static_vram_cap_bytes`.
    #[test]
    fn set_vram_cap_never_widens_cli_explicit_cap_or_machine_gpu_memory_limit() {
        const GIB: u64 = 1 << 30;

        // A. CLI `--vram-cap 24G` (`explicit_vram_cap_bytes = Some(24 GiB)`).
        {
            let mut session = ExecutorSession::new(ServerConfig {
                default_vram_bytes: 96 * GIB,
                explicit_vram_cap_bytes: Some(24 * GIB),
                ..ServerConfig::default()
            })
            .with_simulated_device_total_mem(Some(96 * GIB));

            assert!(
                session
                    .handle_command(Command::Start(executor_api::Start {
                        devices: "cuda:0".into(),
                        application: "flux_3_klein:app".into(),
                        gpu_memory_limit: Some(94 * GIB),
                        external_vram_cap_bytes: Some(94 * GIB),
                        ..Default::default()
                    }))
                    .unwrap()
                    .ok
            );
            assert_eq!(session.vram_cap_bytes(), Some(24 * GIB));

            // ShrinkVram(47 GiB) must NOT widen 24 GiB CLI cap!
            let mut buf = Vec::new();
            session
                .handle_command_with_writer(
                    Command::SetVramCap(executor_api::SetVramCap {
                        gpu_memory_limit: 47 * GIB,
                        cap_seq: 1,
                    }),
                    &mut buf,
                )
                .unwrap();
            assert_eq!(session.vram_cap_bytes(), Some(24 * GIB));
            let dev0 = session.vram_authority().device(0).unwrap();
            assert_eq!(dev0.snapshot().software_cap_bytes, Some(24 * GIB));
            let mut cursor = std::io::Cursor::new(&buf);
            let applied: Frame = serde_json::from_slice(&read_frame(&mut cursor).unwrap().unwrap()).unwrap();
            assert_eq!(applied.event, Some(Event::VramCapApplied));
            assert_eq!(applied.vram_cap_bytes, 24 * GIB);

            // Tighter ShrinkVram(16 GiB) still shrinks cleanly below 24 GiB.
            let mut buf2 = Vec::new();
            session
                .handle_command_with_writer(
                    Command::SetVramCap(executor_api::SetVramCap {
                        gpu_memory_limit: 16 * GIB,
                        cap_seq: 2,
                    }),
                    &mut buf2,
                )
                .unwrap();
            assert_eq!(session.vram_cap_bytes(), Some(16 * GIB));
            assert_eq!(dev0.snapshot().software_cap_bytes, Some(16 * GIB));

            // ExpandVram(94 GiB) and SetVramCap(0) widen only back to 24 GiB, never past it.
            let mut buf3 = Vec::new();
            session
                .handle_command_with_writer(
                    Command::SetVramCap(executor_api::SetVramCap {
                        gpu_memory_limit: 94 * GIB,
                        cap_seq: 3,
                    }),
                    &mut buf3,
                )
                .unwrap();
            assert_eq!(session.vram_cap_bytes(), Some(24 * GIB));
            assert_eq!(dev0.snapshot().software_cap_bytes, Some(24 * GIB));

            let mut buf4 = Vec::new();
            session
                .handle_command_with_writer(
                    Command::SetVramCap(executor_api::SetVramCap {
                        gpu_memory_limit: 0,
                        cap_seq: 4,
                    }),
                    &mut buf4,
                )
                .unwrap();
            assert_eq!(session.vram_cap_bytes(), Some(24 * GIB));
            assert_eq!(dev0.snapshot().software_cap_bytes, Some(24 * GIB));
        }

        // B. Non-lease `machine.gpu_memory_limit = 24 GiB` (strictly tighter than 94 GiB lease).
        {
            let mut session = ExecutorSession::new(ServerConfig {
                default_vram_bytes: 96 * GIB,
                ..ServerConfig::default()
            })
            .with_simulated_device_total_mem(Some(96 * GIB));

            assert!(
                session
                    .handle_command(Command::Start(executor_api::Start {
                        devices: "cuda:0".into(),
                        application: "flux_3_klein:app".into(),
                        gpu_memory_limit: Some(24 * GIB),
                        external_vram_cap_bytes: Some(94 * GIB),
                        ..Default::default()
                    }))
                    .unwrap()
                    .ok
            );
            assert_eq!(session.vram_cap_bytes(), Some(24 * GIB));

            // Out-of-band reader path clamps immediately before queuing into `take_pending()`.
            let ctrl = session.vram_cap_controller();
            ctrl.request_cap(Some(47 * GIB), 10);
            let pending = ctrl.take_pending().expect("clamped pending cap");
            assert_eq!(pending.cap_bytes, Some(24 * GIB));
            ctrl.mark_applied(pending.cap_bytes, 0, pending.cap_seq);

            // Command-loop `SetVramCap(47 GiB)` preserves `machine_gpu_memory_limit = 24 GiB`.
            let mut buf = Vec::new();
            session
                .handle_command_with_writer(
                    Command::SetVramCap(executor_api::SetVramCap {
                        gpu_memory_limit: 47 * GIB,
                        cap_seq: 11,
                    }),
                    &mut buf,
                )
                .unwrap();
            assert_eq!(session.vram_cap_bytes(), Some(24 * GIB));
            let dev0 = session.vram_authority().device(0).unwrap();
            assert_eq!(dev0.snapshot().software_cap_bytes, Some(24 * GIB));

            // Tighter `SetVramCap(16 GiB)` shrinks below 24 GiB; a subsequent `Start` arriving
            // while shrunk to 16 GiB (`gpu_memory_limit == external_vram_cap_bytes == 16 GiB`)
            // MUST preserve `machine_gpu_memory_limit = 24 GiB`, so `SetVramCap(94 GiB)` still
            // clamps at 24 GiB.
            let mut buf2 = Vec::new();
            session
                .handle_command_with_writer(
                    Command::SetVramCap(executor_api::SetVramCap {
                        gpu_memory_limit: 16 * GIB,
                        cap_seq: 12,
                    }),
                    &mut buf2,
                )
                .unwrap();
            assert_eq!(session.vram_cap_bytes(), Some(16 * GIB));

            assert!(
                session
                    .handle_command(Command::Start(executor_api::Start {
                        devices: "cuda:0".into(),
                        application: "flux_3_klein:app".into(),
                        gpu_memory_limit: Some(16 * GIB),
                        external_vram_cap_bytes: Some(16 * GIB),
                        ..Default::default()
                    }))
                    .unwrap()
                    .ok
            );
            assert_eq!(session.vram_cap_bytes(), Some(16 * GIB));

            let mut buf3 = Vec::new();
            session
                .handle_command_with_writer(
                    Command::SetVramCap(executor_api::SetVramCap {
                        gpu_memory_limit: 94 * GIB,
                        cap_seq: 13,
                    }),
                    &mut buf3,
                )
                .unwrap();
            assert_eq!(session.vram_cap_bytes(), Some(24 * GIB));
            assert_eq!(dev0.snapshot().software_cap_bytes, Some(24 * GIB));
        }

        // C. `LoadCtx::effective_live_vram_cap` reconciles mid-setup shrink, expand, and static caps.
        {
            let ctrl = strassen::LiveVramCapController::new_arc();
            let sidecar = PathBuf::from("/tmp/sidecar");
            let ctx = crate::host_binding::LoadCtx {
                device: 0,
                vram_budget_bytes: 94 * GIB,
                vram_cap_bytes: Some(94 * GIB),
                static_vram_cap_bytes: Some(80 * GIB),
                sidecar_path: &sidecar,
                quant_policy: strassen::adapter::QuantPolicy::auto(),
                vram_cap_controller: Some(Arc::clone(&ctrl)),
            };
            assert_eq!(ctx.effective_live_vram_cap(), Some(94 * GIB));
            ctrl.request_cap(Some(24 * GIB), 1);
            assert_eq!(ctx.effective_live_vram_cap(), Some(24 * GIB));
            // ExpandVram(94 GiB) widens past stale 24 GiB, clamped by static_vram_cap_bytes (80 GiB).
            ctrl.request_cap(Some(94 * GIB), 2);
            assert_eq!(ctx.effective_live_vram_cap(), Some(80 * GIB));
        }
    }
}
