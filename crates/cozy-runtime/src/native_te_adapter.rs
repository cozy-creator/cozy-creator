//! Production D3 cutover adapter routing parity-qualified diffusion text encoders directly to
//! native in-process Strassen [`qwen_lm::NativeTextEncoderService`] inside the worker's existing
//! `Engine` / `varena::GpuMemoryManager`, with automatic fail-safe fallback to
//! [`crate::plugin_host::LlmClientTextEncoder`] (`cozy-llama`) (`cr-418`, D3).
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - **Fail-closed parity gate**: [`NATIVE_TE_QUALIFIED_ARCHES`] defaults to empty (`&[]`) until
//!   per-layer hidden-state parity against `cozy-llama` is verified on real CUDA hardware, routing
//!   all diffusion text encoding safely through `cozy-llama` with
//!   [`NativeTeFallbackReason::ParityUnverified`].
//! - **CUDA only**: requires `#[cfg(feature = "cuda")]`, non-macOS, live CUDA [`Engine`], and
//!   runtime `has_ggml_ops()`. macOS Metal and CPU always fall back cleanly to `cozy-llama`.
//! - **VRAM single-authority**: native TE weights live inside `primary_engine`'s `varena` budget
//!   (no second process CUDA context, no unmanaged 14 GiB sidecar leak on 6 GiB pods).
//! - **Fail-safe fallback**: any `precomputed_override`, PEFT LoRA TE adapter, unqualified or
//!   unsupported architecture/format, missing native vision projector, or pre-execution
//!   `Error::Unsupported` routes cleanly to `cozy-llama` with a crisp `tracing::info!` / `warn!`
//!   reason — NEVER swallowing errors after partial execution!

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use qwen_lm::{
    ChatTemplateMode, NativeTextEncoderConfig, NativeTextEncoderService, QwenArch, TargetPlatform,
};
use strassen::Error;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::nn::has_ggml_ops;
use strassen::diffusion::f32_to_bf16_bits;
use strassen_model::{ModelError, TextEncodeOutput, TextEncodeRequest, TextEncoderService};
use tensorfs::store::Checkpoint;

use crate::llm_client::{LlmClientConfig, SharedLlmClientCache};
use crate::plugin_host::LlmClientTextEncoder;

// ============================================================================
// 1. D3 Cutover Policy (`NativeTeEligibility`)
// ============================================================================

/// Backing weight container format resolved for a native text encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTeSourceKind {
    CozytensorsCheckpoint,
    GgufFile,
}

/// Structured reason why a request or binding routed through the `cozy-llama` fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTeFallbackReason {
    PrecomputedOverride,
    SyntheticFallbackRequested,
    ExplicitExternalEndpoint,
    NonCudaBackend,
    CudaGgmlOpsUnavailable,
    PeftLoraAdapterRequested,
    MissingCheckpointSource,
    ParityUnverified,
    UnsupportedArchitecture,
    UnsupportedCheckpointFormat,
    MultimodalVisionUnavailable,
    UnsupportedRequestOption,
    NativeLoadUnsupported,
}

/// Result of evaluating the D3 cutover policy for a binding + runtime backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeTeEligibility {
    /// Eligible for zero-IPC native in-process Strassen `qwen-lm` execution inside `varena`.
    Eligible {
        arch: QwenArch,
        source: NativeTeSourceKind,
    },
    /// Route through `LlmClientTextEncoder` (`cozy-llama`) with an explicit diagnostic reason.
    FallbackToCozyLlama {
        reason: NativeTeFallbackReason,
        detail: String,
    },
}

impl NativeTeEligibility {
    #[inline]
    pub const fn is_eligible(&self) -> bool {
        matches!(self, Self::Eligible { .. })
    }
}

/// Architectures that have passed real-GPU per-layer hidden-state parity against `cozy-llama`
/// (`cr-418`, D3) and are approved for live production native TE dispatch.
///
/// Intentionally empty (fail-closed) until `prefill_hidden_states_cuda` layer-aliasing / BF16
/// residual parity fixes land and per-architecture real-GPU parity evidence is recorded.
pub const NATIVE_TE_QUALIFIED_ARCHES: &[QwenArch] = &[];

/// Whether `arch` is a D3 candidate diffusion text-encoder family:
/// `Qwen3` (FLUX.2 Klein, Anima), `Qwen25Vl` (Kandinsky-6, Hy-Nomas), `Qwen3Vl` (FLUX.3-Klein,
/// Qwen-Image-2, Krea-2, Fibo-2, Ideogram-4.6, MiniMax-H3 / Image / P-H3), `Qwen35` (MOSS-Image),
/// `Mistral3` (FLUX.2 Dev), and `Gemma4` (LTX-2.5).
#[inline]
pub const fn is_native_te_candidate_arch(arch: QwenArch) -> bool {
    matches!(
        arch,
        QwenArch::Qwen3
            | QwenArch::Qwen25Vl
            | QwenArch::Qwen3Vl
            | QwenArch::Qwen35
            | QwenArch::Mistral3
            | QwenArch::Gemma4
    )
}

/// Whether `arch` is currently parity-qualified for production D3 diffusion text-encoder native
/// cutover.
///
/// Fail-closed (`false` for all architectures while [`NATIVE_TE_QUALIFIED_ARCHES`] is empty)
/// until per-layer hidden-state parity against `cozy-llama` passes on real CUDA hardware
/// (`cr-418`).
#[inline]
pub const fn is_native_te_arch_eligible(arch: QwenArch) -> bool {
    if !is_native_te_candidate_arch(arch) {
        return false;
    }
    let mut i = 0;
    while i < NATIVE_TE_QUALIFIED_ARCHES.len() {
        if arch as usize == NATIVE_TE_QUALIFIED_ARCHES[i] as usize {
            return true;
        }
        i += 1;
    }
    false
}

/// Resolved native TE weight source (either an opened TensorFS `.cozytensors` [`Checkpoint`] or
/// a standalone `.gguf` file on disk).
#[derive(Clone)]
pub enum ResolvedNativeTeSource {
    Cozytensors {
        checkpoint: Arc<Checkpoint>,
        component: Option<String>,
        fingerprint: String,
    },
    GgufFile {
        path: PathBuf,
        fingerprint: String,
    },
}

impl std::fmt::Debug for ResolvedNativeTeSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cozytensors {
                component,
                fingerprint,
                ..
            } => f
                .debug_struct("ResolvedNativeTeSource::Cozytensors")
                .field("component", component)
                .field("fingerprint", fingerprint)
                .finish(),
            Self::GgufFile { path, fingerprint } => f
                .debug_struct("ResolvedNativeTeSource::GgufFile")
                .field("path", path)
                .field("fingerprint", fingerprint)
                .finish(),
        }
    }
}

impl ResolvedNativeTeSource {
    #[inline]
    pub const fn kind(&self) -> NativeTeSourceKind {
        match self {
            Self::Cozytensors { .. } => NativeTeSourceKind::CozytensorsCheckpoint,
            Self::GgufFile { .. } => NativeTeSourceKind::GgufFile,
        }
    }

    #[inline]
    pub fn fingerprint(&self) -> &str {
        match self {
            Self::Cozytensors { fingerprint, .. } | Self::GgufFile { fingerprint, .. } => {
                fingerprint.as_str()
            }
        }
    }

    #[inline]
    pub fn component_key(&self) -> &str {
        match self {
            Self::Cozytensors { component, .. } => component.as_deref().unwrap_or("default"),
            Self::GgufFile { .. } => "gguf",
        }
    }

    /// Lightweight metadata-only architecture probe (zero weight reads / zero GPU allocations).
    pub fn inspect_arch(&self) -> strassen::Result<QwenArch> {
        match self {
            Self::Cozytensors {
                checkpoint,
                component,
                ..
            } => NativeTextEncoderService::inspect_cozytensors_arch(
                checkpoint,
                component.as_deref(),
            ),
            Self::GgufFile { path, .. } => NativeTextEncoderService::inspect_gguf_arch(path),
        }
    }

    /// Load a live [`NativeTextEncoderService`] inside `engine`'s `varena` budget.
    pub fn load_service(
        &self,
        engine: Arc<Engine>,
        config: NativeTextEncoderConfig,
    ) -> strassen::Result<NativeTextEncoderService> {
        match self {
            Self::Cozytensors {
                checkpoint,
                component,
                ..
            } => NativeTextEncoderService::from_cozytensors_checkpoint(
                engine,
                checkpoint,
                component.as_deref(),
                config,
            ),
            Self::GgufFile { path, .. } => {
                NativeTextEncoderService::from_gguf_file(engine, path, config)
            }
        }
    }
}

/// Resolve a native TE weight source from `cfg` and already-opened `bound_checkpoints`.
///
/// Prefers already-opened `Checkpoint`s in `bound_checkpoints` (preserving any attached remote
/// `ObjectFetcher` and avoiding redundant header parsing), then falls back to TensorFS store
/// lookup or local `.cozytensors` / `.gguf` files on disk.
pub fn resolve_native_te_source(
    cfg: &LlmClientConfig,
    bound_checkpoints: &[(&str, &Arc<Checkpoint>)],
) -> Option<ResolvedNativeTeSource> {
    let component = cfg
        .model_component
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    if let Some(snap) = cfg.model_snapshot.as_deref() {
        let raw = snap.to_string_lossy();
        let trimmed = raw.trim();
        let digest = trimmed.strip_prefix("sha256:").unwrap_or(trimmed);
        let is_hex64 = digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit());

        if is_hex64 {
            let digest_lc = digest.to_ascii_lowercase();
            // 1. Match an already-opened bound checkpoint by exact SHA-256 digest.
            if let Some((_, ck)) = bound_checkpoints
                .iter()
                .find(|(_, ck)| ck.id().sha256.eq_ignore_ascii_case(&digest_lc))
            {
                let fp = cfg
                    .weights_fingerprint
                    .clone()
                    .unwrap_or_else(|| ck.id().sha256.clone());
                return Some(ResolvedNativeTeSource::Cozytensors {
                    checkpoint: Arc::clone(ck),
                    component,
                    fingerprint: fp,
                });
            }
            // 2. Open directly from local TensorFS store.
            if let Some(store_root) = cfg
                .model_store
                .as_deref()
                .or(cfg.companion_root.as_deref())
                .filter(|p| p.join("blobs").is_dir())
                && let Ok(store) = tensorfs::store::ReadOnlyStore::open(store_root)
                && let Ok(ck) = store.checkpoint_by_digest(&digest_lc)
            {
                let fp = cfg
                    .weights_fingerprint
                    .clone()
                    .unwrap_or_else(|| ck.id().sha256.clone());
                return Some(ResolvedNativeTeSource::Cozytensors {
                    checkpoint: Arc::new(ck),
                    component,
                    fingerprint: fp,
                });
            }
        }

        // 3. Direct `.gguf` file on disk.
        if snap.is_file()
            && snap
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            let fp = cfg
                .weights_fingerprint
                .clone()
                .unwrap_or_else(|| snap.display().to_string());
            return Some(ResolvedNativeTeSource::GgufFile {
                path: snap.to_path_buf(),
                fingerprint: fp,
            });
        }

        // 4. Local `.cozytensors` folder or thin header file.
        if (snap.is_dir()
            || (snap.is_file()
                && snap
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("cozytensors"))))
            && let Ok(ck) = Checkpoint::folder(snap, None)
        {
            let fp = cfg
                .weights_fingerprint
                .clone()
                .unwrap_or_else(|| ck.id().sha256.clone());
            return Some(ResolvedNativeTeSource::Cozytensors {
                checkpoint: Arc::new(ck),
                component,
                fingerprint: fp,
            });
        }

        // 5. Plain directory containing a non-`mmproj` `.gguf` file.
        if snap.is_dir()
            && let Ok(entries) = std::fs::read_dir(snap)
        {
            let mut ggufs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                        && !p
                            .file_name()
                            .is_some_and(|n| n.to_string_lossy().to_ascii_lowercase().contains("mmproj"))
                })
                .collect();
            ggufs.sort();
            if let Some(gguf_path) = ggufs.into_iter().next() {
                let fp = cfg
                    .weights_fingerprint
                    .clone()
                    .unwrap_or_else(|| gguf_path.display().to_string());
                return Some(ResolvedNativeTeSource::GgufFile {
                    path: gguf_path,
                    fingerprint: fp,
                });
            }
        }
    }

    // 6. Fallback slot match when `model_snapshot` wasn't populated separately from `bind.slots`.
    for (slot_name, ck) in bound_checkpoints {
        let leaf = slot_name.rsplit('.').next().unwrap_or(slot_name);
        let has_te_comp = component
            .as_deref()
            .is_some_and(|c| ck.header().component(c).is_some())
            || ck.header().component("text_encoder").is_some();
        if (leaf == "text_encoder" || has_te_comp)
            && ck.header().components().iter().any(|c| {
                c.tensors
                    .iter()
                    .any(|t| t.key == "token_embd.weight" || t.key == "model.embed_tokens.weight")
            })
        {
            let fp = cfg
                .weights_fingerprint
                .clone()
                .unwrap_or_else(|| ck.id().sha256.clone());
            return Some(ResolvedNativeTeSource::Cozytensors {
                checkpoint: Arc::clone(ck),
                component: component.or_else(|| {
                    ck.header()
                        .component("text_encoder")
                        .map(|_| "text_encoder".to_owned())
                }),
                fingerprint: fp,
            });
        }
    }

    None
}

/// Evaluate the D3 native TE cutover policy for `(engine, cfg, precomputed_override, source)`.
///
/// Pure policy evaluator (takes explicit `cuda_enabled`, `is_macos`, `has_ggml_ops` flags via
/// [`evaluate_native_te_eligibility_with_env`] so unit tests can exhaustively verify macOS Metal,
/// CPU, non-ggml CUDA, and eligible CUDA branches deterministically on any host).
pub fn evaluate_native_te_eligibility(
    engine: &Engine,
    cuda_ggml_ops_available: bool,
    cfg: &LlmClientConfig,
    precomputed_override: Option<&Path>,
    resolved_source: Option<&ResolvedNativeTeSource>,
) -> NativeTeEligibility {
    let is_metal = cfg!(feature = "metal") && engine.is_metal();
    evaluate_native_te_eligibility_with_env(
        is_metal || cfg!(feature = "cuda"),
        is_metal || cfg!(target_os = "macos"),
        engine.is_cuda() || is_metal,
        cuda_ggml_ops_available,
        cfg,
        precomputed_override,
        resolved_source,
    )
}

/// Parameterized D3 cutover policy evaluator using the production [`NATIVE_TE_QUALIFIED_ARCHES`]
/// allowlist for deterministic cross-platform unit tests.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_native_te_eligibility_with_env(
    cuda_feature_compiled: bool,
    is_macos: bool,
    engine_is_cuda: bool,
    cuda_ggml_ops_available: bool,
    cfg: &LlmClientConfig,
    precomputed_override: Option<&Path>,
    resolved_source: Option<&ResolvedNativeTeSource>,
) -> NativeTeEligibility {
    evaluate_native_te_eligibility_with_qualified(
        cuda_feature_compiled,
        is_macos,
        engine_is_cuda,
        cuda_ggml_ops_available,
        cfg,
        precomputed_override,
        resolved_source,
        NATIVE_TE_QUALIFIED_ARCHES,
    )
}

/// Parameterized D3 cutover policy evaluator with an explicit parity-qualified architecture
/// allowlist. Production callers always pass [`NATIVE_TE_QUALIFIED_ARCHES`]; tests and per-arch
/// parity harnesses can pass an explicit slice without global state or environment variables.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_native_te_eligibility_with_qualified(
    cuda_feature_compiled: bool,
    is_macos: bool,
    engine_is_cuda: bool,
    cuda_ggml_ops_available: bool,
    cfg: &LlmClientConfig,
    precomputed_override: Option<&Path>,
    resolved_source: Option<&ResolvedNativeTeSource>,
    qualified_arches: &[QwenArch],
) -> NativeTeEligibility {
    if precomputed_override.is_some() || cfg.precomputed_safetensors.is_some() {
        return NativeTeEligibility::FallbackToCozyLlama {
            reason: NativeTeFallbackReason::PrecomputedOverride,
            detail: "precomputed hidden-state safetensors override is configured".into(),
        };
    }
    if cfg.allow_synthetic_fallback {
        return NativeTeEligibility::FallbackToCozyLlama {
            reason: NativeTeFallbackReason::SyntheticFallbackRequested,
            detail: "allow_synthetic_fallback requested".into(),
        };
    }
    if cfg.endpoint.is_some() {
        return NativeTeEligibility::FallbackToCozyLlama {
            reason: NativeTeFallbackReason::ExplicitExternalEndpoint,
            detail: "explicit --llm-socket endpoint pinned by caller".into(),
        };
    }
    let platform = match (is_macos, cuda_feature_compiled && engine_is_cuda, cuda_ggml_ops_available) {
        (true, true, true) => TargetPlatform::MacOsMetal,
        (false, true, _) if cfg!(target_os = "windows") => TargetPlatform::WindowsCuda,
        (false, true, _) => TargetPlatform::LinuxCuda,
        _ => TargetPlatform::Cpu,
    };
    if platform == TargetPlatform::Cpu {
        let (reason, detail) = if is_macos && cuda_feature_compiled && engine_is_cuda && !cuda_ggml_ops_available {
            (NativeTeFallbackReason::CudaGgmlOpsUnavailable, "macOS Metal ggml kernel ops unavailable (`has_ggml_ops() == false`)")
        } else {
            (NativeTeFallbackReason::NonCudaBackend, if is_macos { "macOS non-Metal engine retains cozy-llama fallback under D3" } else { "non-CUDA engine retains cozy-llama fallback under D3" })
        };
        return NativeTeEligibility::FallbackToCozyLlama { reason, detail: detail.into() };
    }
    if !cuda_ggml_ops_available {
        return NativeTeEligibility::FallbackToCozyLlama {
            reason: NativeTeFallbackReason::CudaGgmlOpsUnavailable,
            detail: "CUDA ggml-cuda kernel ops unavailable in active Strassen sidecar".into(),
        };
    }
    if cfg.lora_snapshot.is_some() {
        return NativeTeEligibility::FallbackToCozyLlama {
            reason: NativeTeFallbackReason::PeftLoraAdapterRequested,
            detail: "PEFT LoRA text-encoder adapter requires cozy-llama baking".into(),
        };
    }
    let Some(source) = resolved_source else {
        return NativeTeEligibility::FallbackToCozyLlama {
            reason: NativeTeFallbackReason::MissingCheckpointSource,
            detail: "no local TensorFS checkpoint or GGUF text-encoder source resolved".into(),
        };
    };
    match source.inspect_arch() {
        Ok(arch) if is_native_te_candidate_arch(arch) && qualified_arches.contains(&arch) => {
            NativeTeEligibility::Eligible {
                arch,
                source: source.kind(),
            }
        }
        Ok(arch) if is_native_te_candidate_arch(arch) => {
            NativeTeEligibility::FallbackToCozyLlama {
                reason: NativeTeFallbackReason::ParityUnverified,
                detail: format!(
                    "architecture `{}` native TE cutover gated off pending real-GPU per-layer parity verification (cr-418)",
                    arch.as_str()
                ),
            }
        }
        Ok(arch) => NativeTeEligibility::FallbackToCozyLlama {
            reason: NativeTeFallbackReason::UnsupportedArchitecture,
            detail: format!(
                "architecture `{}` is not supported for native TE cutover",
                arch.as_str()
            ),
        },
        Err(Error::Unsupported(detail)) => NativeTeEligibility::FallbackToCozyLlama {
            reason: NativeTeFallbackReason::UnsupportedCheckpointFormat,
            detail,
        },
        Err(err) => NativeTeEligibility::FallbackToCozyLlama {
            reason: NativeTeFallbackReason::NativeLoadUnsupported,
            detail: err.to_string(),
        },
    }
}

/// Probe whether `engine` has live CUDA/Metal `ggml` ops loaded.
pub fn probe_engine_has_ggml_ops(engine: &Arc<Engine>) -> bool {
    if !engine.is_cuda() && !engine.is_metal() {
        return false;
    }
    StepCtx::with_engine(Arc::clone(engine), 64 * 1024)
        .map(|ctx| has_ggml_ops(&ctx))
        .unwrap_or(false)
}

// ============================================================================
// 2. Warm Session Cache (`SharedNativeTeCache`)
// ============================================================================

/// Cache identity for a resident in-process [`NativeTextEncoderService`] inside `varena`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NativeTeCacheKey {
    pub engine_ptr_id: usize,
    pub device_ordinal: i32,
    pub checkpoint_fingerprint: String,
    pub component: String,
}

impl NativeTeCacheKey {
    pub fn for_source(engine: &Arc<Engine>, source: &ResolvedNativeTeSource) -> Self {
        Self {
            engine_ptr_id: Arc::as_ptr(engine) as usize,
            device_ordinal: engine.device_ordinal(),
            checkpoint_fingerprint: source.fingerprint().to_owned(),
            component: source.component_key().to_owned(),
        }
    }
}

struct CachedNativeTeEntry {
    key: NativeTeCacheKey,
    service: Arc<NativeTextEncoderService>,
}

/// Single-slot warm cache holding the resident in-process [`NativeTextEncoderService`] on a
/// `WarmPluginRunner`.
///
/// - Holds at most 1 entry so switching checkpoints drops the prior TE's device weights BEFORE
///   allocating the new TE inside `varena`.
/// - Cleared automatically on `WarmPluginRunner::demote()`, `WarmPluginRunner::drop` (ordered
///   BEFORE `session`/`Engine`), and tight-VRAM `HostVramReliever::relieve_for_decode()`.
#[derive(Clone, Default)]
pub struct SharedNativeTeCache {
    slot: Arc<Mutex<Option<CachedNativeTeEntry>>>,
}

impl std::fmt::Debug for SharedNativeTeCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        f.debug_struct("SharedNativeTeCache")
            .field("cached_key", &guard.as_ref().map(|e| &e.key))
            .finish()
    }
}

impl SharedNativeTeCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, key: &NativeTeCacheKey) -> Option<Arc<NativeTextEncoderService>> {
        let guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .filter(|e| &e.key == key)
            .map(|e| Arc::clone(&e.service))
    }

    /// Return cached `(service, hit=true)` on key match, or evict any stale entry FIRST (freeing
    /// `varena` weights cleanly before loading), run `load()`, cache, and return `(service, false)`.
    pub fn get_or_try_insert_with<F>(
        &self,
        key: NativeTeCacheKey,
        load: F,
    ) -> strassen::Result<(Arc<NativeTextEncoderService>, bool)>
    where
        F: FnOnce() -> strassen::Result<NativeTextEncoderService>,
    {
        {
            let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = guard.as_ref()
                && entry.key == key
            {
                return Ok((Arc::clone(&entry.service), true));
            }
            // Release stale resident TE weights BEFORE loading a different model/engine.
            *guard = None;
        }
        let loaded = Arc::new(load()?);
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(CachedNativeTeEntry {
            key,
            service: Arc::clone(&loaded),
        });
        Ok((loaded, false))
    }

    pub fn insert(&self, key: NativeTeCacheKey, service: Arc<NativeTextEncoderService>) {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(CachedNativeTeEntry { key, service });
    }

    /// Release any resident native TE weights back to `varena`. Returns `true` if an entry existed.
    pub fn clear(&self) -> bool {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        guard.take().is_some()
    }

    pub fn is_populated(&self) -> bool {
        let guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        guard.is_some()
    }

    pub fn cached_device_bytes(&self) -> usize {
        let guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .map_or(0, |e| e.service.total_device_bytes())
    }
}

// ============================================================================
// 3. `HybridTextEncoder`: Native Strassen TE + Fail-Safe `cozy-llama` Fallback
// ============================================================================

/// Production hybrid [`TextEncoderService`] implementing D3 (`cr-418`):
/// - Dispatches eligible CUDA diffusion text encoders directly in-process via
///   [`NativeTextEncoderService`] inside `engine`'s `varena` budget (zero `cozy-llama` IPC!).
/// - Automatically falls back to [`LlmClientTextEncoder`] (`cozy-llama`) on macOS Metal, non-CUDA
///   engines, precomputed overrides, PEFT LoRA TE adapters, unsupported checkpoints/architectures,
///   or multimodal vision requests when native vision weights are unavailable.
pub struct HybridTextEncoder<'a> {
    engine: Arc<Engine>,
    cfg: LlmClientConfig,
    fallback: LlmClientTextEncoder<'a>,
    native_cache: Option<&'a SharedNativeTeCache>,
    resolved_source: Option<ResolvedNativeTeSource>,
    precomputed_override: Option<&'a Path>,
    label: String,
    eligibility: NativeTeEligibility,
    native_dispatch_count: Arc<AtomicUsize>,
    fallback_dispatch_count: Arc<AtomicUsize>,
    #[cfg(test)]
    test_native_override: Option<Arc<NativeTextEncoderService>>,
}

impl<'a> HybridTextEncoder<'a> {
    /// Construct a production [`HybridTextEncoder`] for one `ModelPlugin` invoke.
    pub fn new(
        engine: Arc<Engine>,
        cfg: LlmClientConfig,
        llm_cache: Option<&'a SharedLlmClientCache>,
        native_cache: Option<&'a SharedNativeTeCache>,
        precomputed_override: Option<&'a Path>,
        bound_checkpoints: &[(&str, &Arc<Checkpoint>)],
        label: impl Into<String>,
    ) -> Self {
        let label = label.into();
        let resolved_source = resolve_native_te_source(&cfg, bound_checkpoints);
        let has_ggml = probe_engine_has_ggml_ops(&engine);
        let eligibility = evaluate_native_te_eligibility(
            &engine,
            has_ggml,
            &cfg,
            precomputed_override,
            resolved_source.as_ref(),
        );
        let fallback = LlmClientTextEncoder::new(
            cfg.clone(),
            llm_cache,
            precomputed_override,
            label.clone(),
        );
        Self {
            engine,
            cfg,
            fallback,
            native_cache,
            resolved_source,
            precomputed_override,
            label,
            eligibility,
            native_dispatch_count: Arc::new(AtomicUsize::new(0)),
            fallback_dispatch_count: Arc::new(AtomicUsize::new(0)),
            #[cfg(test)]
            test_native_override: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_test_native_service(
        mut self,
        svc: Arc<NativeTextEncoderService>,
    ) -> Self {
        if self.precomputed_override.is_none()
            && self.cfg.precomputed_safetensors.is_none()
            && !self.cfg.allow_synthetic_fallback
            && self.cfg.endpoint.is_none()
            && self.cfg.lora_snapshot.is_none()
        {
            self.eligibility = NativeTeEligibility::Eligible {
                arch: svc.arch(),
                source: NativeTeSourceKind::CozytensorsCheckpoint,
            };
            self.test_native_override = Some(svc);
        }
        self
    }

    #[inline]
    pub fn eligibility(&self) -> &NativeTeEligibility {
        &self.eligibility
    }

    #[inline]
    pub fn native_dispatch_count(&self) -> usize {
        self.native_dispatch_count.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn fallback_dispatch_count(&self) -> usize {
        self.fallback_dispatch_count.load(Ordering::Relaxed)
    }

    fn resolve_or_load_native_service<'cb>(
        &self,
        on_stage: &mut Option<&'cb mut (dyn FnMut(&str) + Send)>,
    ) -> std::result::Result<Arc<NativeTextEncoderService>, NativeTeFallback> {
        #[cfg(test)]
        if let Some(ref svc) = self.test_native_override {
            return Ok(Arc::clone(svc));
        }

        match &self.eligibility {
            NativeTeEligibility::FallbackToCozyLlama { reason, detail } => {
                return Err(NativeTeFallback::Fallback {
                    reason: *reason,
                    detail: detail.clone(),
                });
            }
            NativeTeEligibility::Eligible { .. } => {}
        }

        let Some(ref source) = self.resolved_source else {
            return Err(NativeTeFallback::Fallback {
                reason: NativeTeFallbackReason::MissingCheckpointSource,
                detail: "no resolved native TE checkpoint source".into(),
            });
        };

        let key = NativeTeCacheKey::for_source(&self.engine, source);
        let te_cfg = NativeTextEncoderConfig {
            chat_template: ChatTemplateMode::Raw,
            include_pooled_last_token: false,
            scratch_capacity_bytes: 32 * 1024 * 1024,
            ..NativeTextEncoderConfig::default()
        };

        let load_fn = || {
            if let Some(cb) = on_stage.as_deref_mut() {
                let stage = match self.cfg.model_name.as_deref() {
                    Some(name) if !name.trim().is_empty() => {
                        format!("loading text encoder ({name})")
                    }
                    _ => "loading text encoder".into(),
                };
                cb(&stage);
            }
            source.load_service(Arc::clone(&self.engine), te_cfg)
        };

        let res = match self.native_cache {
            Some(cache) => cache.get_or_try_insert_with(key, load_fn),
            None => load_fn().map(|svc| (Arc::new(svc), false)),
        };

        match res {
            Ok((svc, hit)) => {
                tracing::debug!(
                    label = %self.label,
                    arch = svc.arch().as_str(),
                    cache_hit = hit,
                    device_bytes = svc.total_device_bytes(),
                    "HybridTextEncoder resolved native in-process Strassen TE"
                );
                Ok(svc)
            }
            Err(Error::Unsupported(detail)) => Err(NativeTeFallback::Fallback {
                reason: NativeTeFallbackReason::NativeLoadUnsupported,
                detail,
            }),
            Err(Error::Cancelled) => Err(NativeTeFallback::Fatal(ModelError::Cancelled)),
            Err(err) => Err(NativeTeFallback::Fatal(ModelError::Strassen(err))),
        }
    }

    fn check_request_native_eligibility(
        svc: &NativeTextEncoderService,
        req: &TextEncodeRequest,
    ) -> std::result::Result<(), (NativeTeFallbackReason, String)> {
        if (!req.images.is_empty() || !req.references.is_empty())
            && !svc.can_execute_multimodal_natively()
        {
            return Err((
                NativeTeFallbackReason::MultimodalVisionUnavailable,
                format!(
                    "multimodal request ({} images, {} refs) requires cozy-llama (has_vision={}, quantized_lm={})",
                    req.images.len(),
                    req.references.len(),
                    svc.has_native_vision(),
                    svc.has_quantized_ggml_weights()
                ),
            ));
        }
        if !req.concat_layers
            && req.layer_indices.len() + usize::from(req.include_final_norm) > 1
            && req.packing.as_deref() != Some("gemma_interleaved")
        {
            return Err((
                NativeTeFallbackReason::UnsupportedRequestOption,
                "unconcatenated multi-layer stacking requires cozy-llama".into(),
            ));
        }
        Ok(())
    }

    fn try_encode_native(
        &self,
        req: &TextEncodeRequest,
        mut on_stage: Option<&mut (dyn FnMut(&str) + Send)>,
    ) -> std::result::Result<TextEncodeOutput, NativeTeFallback> {
        let svc = self.resolve_or_load_native_service(&mut on_stage)?;
        if let Err((reason, detail)) = Self::check_request_native_eligibility(&svc, req) {
            return Err(NativeTeFallback::Fallback { reason, detail });
        }
        if let Some(cb) = on_stage {
            cb("encoding prompt");
        }
        match svc.encode(req) {
            Ok(raw_out) => {
                self.native_dispatch_count.fetch_add(1, Ordering::Relaxed);
                normalize_native_output_for_plugin(raw_out, req)
                    .map_err(NativeTeFallback::Fatal)
            }
            // Only `Error::Unsupported` (raised BEFORE any partial execution) triggers fallback!
            Err(ModelError::Strassen(Error::Unsupported(detail))) => {
                Err(NativeTeFallback::Fallback {
                    reason: NativeTeFallbackReason::NativeLoadUnsupported,
                    detail,
                })
            }
            Err(err) => Err(NativeTeFallback::Fatal(err)),
        }
    }
}

enum NativeTeFallback {
    Fallback {
        reason: NativeTeFallbackReason,
        detail: String,
    },
    Fatal(ModelError),
}

/// Convert [`NativeTextEncoderService`]'s `[1, S, D]` FP32 [`TextEncodeOutput`] into the exact
/// 2D `[S, D]` BF16/F32 [`TextEncodeOutput`] contract returned by [`LlmClientTextEncoder`].
pub fn normalize_native_output_for_plugin(
    out: TextEncodeOutput,
    req: &TextEncodeRequest,
) -> strassen_model::Result<TextEncodeOutput> {
    let (seq_len, hidden_dim) = match out.shape.as_slice() {
        [1, s, d] => (*s, *d),
        [s, d] => (*s, *d),
        other => {
            return Err(ModelError::TextEncoder(format!(
                "NativeTextEncoderService returned unexpected hidden-state rank/shape {other:?}"
            )));
        }
    };
    let attention_mask = out.attention_mask.clone();
    let image_pad_mask = out.image_pad_mask.clone();
    if req.dtype.as_deref() == Some("f32") {
        let f32_vals = out.to_f32_vec();
        let mut norm = TextEncodeOutput::from_f32(f32_vals, seq_len, hidden_dim);
        norm.attention_mask = attention_mask;
        norm.image_pad_mask = image_pad_mask;
        return Ok(norm);
    }
    let bf16_bytes = if let Some(bytes) = out.hidden_states_bf16 {
        bytes
    } else {
        let mut buf = Vec::with_capacity(out.hidden_states.len() * 2);
        for &v in &out.hidden_states {
            buf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        buf
    };
    let mut norm =
        TextEncodeOutput::from_bf16_with_mask(bf16_bytes, seq_len, hidden_dim, attention_mask);
    norm.image_pad_mask = image_pad_mask;
    Ok(norm)
}

impl TextEncoderService for HybridTextEncoder<'_> {
    fn encode(&self, req: &TextEncodeRequest) -> strassen_model::Result<TextEncodeOutput> {
        if req.empty_prompt_zeros
            && req.prompt.is_empty()
            && self.precomputed_override.is_none()
            && self.cfg.precomputed_safetensors.is_none()
        {
            let dim = req.expected_hidden_dim.unwrap_or(1024);
            return Ok(TextEncodeOutput::from_bf16(vec![0u8; dim * 2], 1, dim));
        }

        match self.try_encode_native(req, None) {
            Ok(out) => Ok(out),
            Err(NativeTeFallback::Fatal(err)) => Err(err),
            Err(NativeTeFallback::Fallback { reason, detail }) => {
                if matches!(reason, NativeTeFallbackReason::NativeLoadUnsupported) {
                    tracing::warn!(
                        label = %self.label,
                        ?reason,
                        %detail,
                        "HybridTextEncoder falling back to cozy-llama"
                    );
                } else {
                    tracing::info!(
                        label = %self.label,
                        ?reason,
                        %detail,
                        "HybridTextEncoder routing to cozy-llama fallback"
                    );
                }
                self.fallback_dispatch_count.fetch_add(1, Ordering::Relaxed);
                self.fallback.encode(req)
            }
        }
    }

    fn encode_batch(
        &self,
        reqs: &[TextEncodeRequest],
    ) -> strassen_model::Result<Vec<TextEncodeOutput>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        if reqs.len() == 1 {
            return Ok(vec![self.encode(&reqs[0])?]);
        }

        // Load/verify native TE once and pre-check ALL items in the batch before executing so a
        // mid-batch fallback never duplicates work.
        let mut no_stage = None;
        let svc = match self.resolve_or_load_native_service(&mut no_stage) {
            Ok(svc) => svc,
            Err(NativeTeFallback::Fatal(err)) => return Err(err),
            Err(NativeTeFallback::Fallback { reason, detail }) => {
                tracing::info!(
                    label = %self.label,
                    batch_len = reqs.len(),
                    ?reason,
                    %detail,
                    "HybridTextEncoder routing batch to cozy-llama fallback"
                );
                self.fallback_dispatch_count.fetch_add(1, Ordering::Relaxed);
                return self.fallback.encode_batch(reqs);
            }
        };

        for req in reqs {
            if let Err((reason, detail)) = Self::check_request_native_eligibility(&svc, req) {
                tracing::info!(
                    label = %self.label,
                    batch_len = reqs.len(),
                    ?reason,
                    %detail,
                    "HybridTextEncoder batch item requires cozy-llama fallback"
                );
                self.fallback_dispatch_count.fetch_add(1, Ordering::Relaxed);
                return self.fallback.encode_batch(reqs);
            }
        }

        let mut outputs = Vec::with_capacity(reqs.len());
        for (idx, req) in reqs.iter().enumerate() {
            match svc.encode(req) {
                Ok(raw_out) => {
                    self.native_dispatch_count.fetch_add(1, Ordering::Relaxed);
                    outputs.push(normalize_native_output_for_plugin(raw_out, req)?);
                }
                Err(ModelError::Strassen(Error::Unsupported(detail))) if idx == 0 => {
                    tracing::warn!(
                        label = %self.label,
                        %detail,
                        "HybridTextEncoder batch native encode unsupported before execution; falling back to cozy-llama"
                    );
                    self.fallback_dispatch_count.fetch_add(1, Ordering::Relaxed);
                    return self.fallback.encode_batch(reqs);
                }
                Err(err) => return Err(err),
            }
        }
        Ok(outputs)
    }

    fn encode_with_tags(
        &self,
        req: &TextEncodeRequest,
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        if !req.images.is_empty() || !req.references.is_empty() {
            // Multimodal modality tags (0 = vision block, 1 = text) stay on `cozy-llama` unless
            // verified per-segment tag alignment is needed.
            self.fallback_dispatch_count.fetch_add(1, Ordering::Relaxed);
            return self.fallback.encode_with_tags(req);
        }
        match self.try_encode_native(req, None) {
            Ok(out) => {
                let n = out.token_count;
                Ok((out, vec![1u8; n]))
            }
            Err(NativeTeFallback::Fatal(err)) => Err(err),
            Err(NativeTeFallback::Fallback { reason, detail }) => {
                tracing::info!(
                    label = %self.label,
                    ?reason,
                    %detail,
                    "HybridTextEncoder encode_with_tags routing to cozy-llama fallback"
                );
                self.fallback_dispatch_count.fetch_add(1, Ordering::Relaxed);
                self.fallback.encode_with_tags(req)
            }
        }
    }

    fn encode_with_tags_and_stage(
        &self,
        req: &TextEncodeRequest,
        on_stage: &mut (dyn FnMut(&str) + Send),
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        if !req.images.is_empty() || !req.references.is_empty() {
            self.fallback_dispatch_count.fetch_add(1, Ordering::Relaxed);
            return self.fallback.encode_with_tags_and_stage(req, on_stage);
        }
        match self.try_encode_native(req, Some(on_stage)) {
            Ok(out) => {
                let n = out.token_count;
                Ok((out, vec![1u8; n]))
            }
            Err(NativeTeFallback::Fatal(err)) => Err(err),
            Err(NativeTeFallback::Fallback { reason, detail }) => {
                tracing::info!(
                    label = %self.label,
                    ?reason,
                    %detail,
                    "HybridTextEncoder encode_with_tags_and_stage routing to cozy-llama fallback"
                );
                self.fallback_dispatch_count.fetch_add(1, Ordering::Relaxed);
                self.fallback.encode_with_tags_and_stage(req, on_stage)
            }
        }
    }

    fn is_disjoint_from_device(&self, engine_device: i32) -> bool {
        // When native TE runs in-process on `self.engine`, it shares `engine_device` with the DiT!
        if self.eligibility.is_eligible() && self.engine.device_ordinal() == engine_device {
            return false;
        }
        self.fallback.is_disjoint_from_device(engine_device)
    }

    fn supports_layer_extraction(&self) -> bool {
        true
    }
}

// ============================================================================
// 4. Hidden-State Numerical Parity Helper (`te_parity_diff`)
// ============================================================================

/// Exact numerical & structural parity summary comparing a native Strassen TE output against a
/// reference `cozy-llama` output (for live RTX 5090 hidden-state parity gates).
#[derive(Debug, Clone, PartialEq)]
pub struct TeParityMetrics {
    pub max_abs_diff: f32,
    pub mean_abs_diff: f64,
    pub cosine_similarity: f64,
    pub shape_match: bool,
    pub mask_match: bool,
    pub native_shape: Vec<usize>,
    pub ref_shape: Vec<usize>,
    pub compared_elements: usize,
}

fn logical_2d_shape(shape: &[usize]) -> Option<(usize, usize)> {
    match shape {
        [1, s, d] => Some((*s, *d)),
        [s, d] => Some((*s, *d)),
        _ => None,
    }
}

fn masks_equivalent(
    a: Option<&[u8]>,
    b: Option<&[u8]>,
    seq_a: usize,
    seq_b: usize,
) -> bool {
    match (a, b) {
        (Some(ma), Some(mb)) => ma == mb,
        (None, None) => seq_a == seq_b,
        (Some(m), None) => m.len() == seq_b && m.iter().all(|&v| v != 0),
        (None, Some(m)) => m.len() == seq_a && m.iter().all(|&v| v != 0),
    }
}

/// Compare `native_out` against `ref_out` in exact `f64` accumulation, returning
/// `max_abs_diff`, `mean_abs_diff`, `cosine_similarity`, `shape_match`, and `mask_match`.
pub fn te_parity_diff(
    native_out: &TextEncodeOutput,
    ref_out: &TextEncodeOutput,
) -> TeParityMetrics {
    let native_shape = native_out.shape.clone();
    let ref_shape = ref_out.shape.clone();
    let shape_match = native_shape == ref_shape
        || matches!(
            (logical_2d_shape(&native_shape), logical_2d_shape(&ref_shape)),
            (Some(a), Some(b)) if a == b
        );
    let mask_match = masks_equivalent(
        native_out.attention_mask.as_deref(),
        ref_out.attention_mask.as_deref(),
        native_out.token_count,
        ref_out.token_count,
    );

    let a = native_out.to_f32_vec();
    let b = ref_out.to_f32_vec();
    let n = a.len().min(b.len());
    if n == 0 {
        return TeParityMetrics {
            max_abs_diff: 0.0,
            mean_abs_diff: 0.0,
            cosine_similarity: if a.len() == b.len() { 1.0 } else { 0.0 },
            shape_match,
            mask_match,
            native_shape,
            ref_shape,
            compared_elements: 0,
        };
    }

    let mut max_abs_diff = 0.0_f32;
    let mut sum_abs_diff = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;

    for (&va, &vb) in a.iter().take(n).zip(b.iter().take(n)) {
        let diff = (va - vb).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
        sum_abs_diff += f64::from(diff);
        let fa = f64::from(va);
        let fb = f64::from(vb);
        dot += fa * fb;
        norm_a += fa * fa;
        norm_b += fb * fb;
    }

    let denom = norm_a.sqrt() * norm_b.sqrt();
    let cosine_similarity = if denom > 0.0 {
        dot / denom
    } else if norm_a == 0.0 && norm_b == 0.0 {
        1.0
    } else {
        0.0
    };

    TeParityMetrics {
        max_abs_diff,
        mean_abs_diff: sum_abs_diff / (n as f64),
        cosine_similarity,
        shape_match,
        mask_match,
        native_shape,
        ref_shape,
        compared_elements: n,
    }
}

// ============================================================================
// 5. Deterministic Unit Tests (`cr-418`)
// ============================================================================

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use qwen_lm::{DeterministicHashTokenizer, QwenLmConfig, QwenLmModel};
    use strassen::weights::WeightLoader;
    use strassen::{QuantLane, SmArch};
    use strassen_model::TextEncodeRgbImage;

    use super::*;

    fn tiny_native_service(arch: QwenArch, seed: u64) -> (Arc<Engine>, Arc<NativeTextEncoderService>) {
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = QwenLmConfig::tiny_for_arch(arch);
        let vocab = cfg.vocab_size;
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, seed);
        let model = loader
            .pinned_group("hybrid_te_test", |g| QwenLmModel::load(cfg, g))
            .unwrap()
            .into_inner();
        let svc = NativeTextEncoderService::new(
            Arc::clone(&engine),
            Arc::new(model),
            Arc::new(DeterministicHashTokenizer::new(vocab)),
            NativeTextEncoderConfig {
                chat_template: ChatTemplateMode::Raw,
                include_pooled_last_token: false,
                ..NativeTextEncoderConfig::default()
            },
        );
        (engine, Arc::new(svc))
    }

    fn write_minimal_gguf_header(path: &Path, arch: &str) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        // 6 KV pairs: general.architecture, block_count, embedding_length, attention.head_count,
        // attention.head_count_kv, tokenizer.ggml.tokens
        buf.extend_from_slice(&6u64.to_le_bytes());

        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let write_kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            write_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes()); // string
            write_str(b, v);
        };
        let write_kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            write_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes()); // u32
            b.extend_from_slice(&v.to_le_bytes());
        };

        write_kv_str(&mut buf, "general.architecture", arch);
        write_kv_u32(&mut buf, &format!("{arch}.block_count"), 2);
        write_kv_u32(&mut buf, &format!("{arch}.embedding_length"), 16);
        write_kv_u32(&mut buf, &format!("{arch}.attention.head_count"), 4);
        write_kv_u32(&mut buf, &format!("{arch}.attention.head_count_kv"), 2);
        write_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&8u32.to_le_bytes()); // string elements
        buf.extend_from_slice(&4u64.to_le_bytes()); // 4 tokens
        for tok in ["<unk>", "a", "b", "c"] {
            write_str(&mut buf, tok);
        }

        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&buf).unwrap();
    }

    #[test]
    fn d3_cutover_policy_enforces_cuda_macos_precomputed_lora_and_arch_gates() {
        let dir = tempfile::tempdir().unwrap();
        let qwen3_gguf = dir.path().join("qwen3.gguf");
        write_minimal_gguf_header(&qwen3_gguf, "qwen3");
        let qwen3_src = ResolvedNativeTeSource::GgufFile {
            path: qwen3_gguf.clone(),
            fingerprint: "fp-qwen3".into(),
        };

        let qwen4_gguf = dir.path().join("qwen4.gguf");
        write_minimal_gguf_header(&qwen4_gguf, "qwen4exp");
        let qwen4_src = ResolvedNativeTeSource::GgufFile {
            path: qwen4_gguf,
            fingerprint: "fp-qwen4".into(),
        };

        let unknown_gguf = dir.path().join("gemma3.gguf");
        write_minimal_gguf_header(&unknown_gguf, "gemma3");
        let unknown_src = ResolvedNativeTeSource::GgufFile {
            path: unknown_gguf,
            fingerprint: "fp-gemma3".into(),
        };

        let base_cfg = LlmClientConfig::default();

        // 1. Eligible CUDA + ggml ops + explicitly parity-qualified Qwen3 -> Eligible!
        let ok = evaluate_native_te_eligibility_with_qualified(
            true,
            false,
            true,
            true,
            &base_cfg,
            None,
            Some(&qwen3_src),
            &[QwenArch::Qwen3],
        );
        assert_eq!(
            ok,
            NativeTeEligibility::Eligible {
                arch: QwenArch::Qwen3,
                source: NativeTeSourceKind::GgufFile,
            }
        );

        // 2. macOS Metal (`TargetPlatform::MacOsMetal`) is allowed when `has_ggml_ops()` is true
        //    (still fail-closed on `NATIVE_TE_QUALIFIED_ARCHES = &[]`), and falls back without GGML ops or on CPU.
        assert_eq!(
            evaluate_native_te_eligibility_with_qualified(true, true, true, true, &base_cfg, None, Some(&qwen3_src), &[QwenArch::Qwen3]),
            NativeTeEligibility::Eligible { arch: QwenArch::Qwen3, source: NativeTeSourceKind::GgufFile }
        );
        assert!(matches!(
            evaluate_native_te_eligibility_with_env(true, true, true, true, &base_cfg, None, Some(&qwen3_src)),
            NativeTeEligibility::FallbackToCozyLlama { reason: NativeTeFallbackReason::ParityUnverified, .. }
        ));
        assert!(matches!(
            evaluate_native_te_eligibility_with_env(true, true, true, false, &base_cfg, None, Some(&qwen3_src)),
            NativeTeEligibility::FallbackToCozyLlama { reason: NativeTeFallbackReason::CudaGgmlOpsUnavailable, .. }
        ));
        assert!(matches!(
            evaluate_native_te_eligibility_with_env(true, true, false, true, &base_cfg, None, Some(&qwen3_src)),
            NativeTeEligibility::FallbackToCozyLlama { reason: NativeTeFallbackReason::NonCudaBackend, .. }
        ));

        // 3. Non-CUDA engine or missing ggml ops falls back cleanly.
        let no_cuda = evaluate_native_te_eligibility_with_env(
            true,
            false,
            false,
            true,
            &base_cfg,
            None,
            Some(&qwen3_src),
        );
        assert!(matches!(
            no_cuda,
            NativeTeEligibility::FallbackToCozyLlama {
                reason: NativeTeFallbackReason::NonCudaBackend,
                ..
            }
        ));
        let no_ggml = evaluate_native_te_eligibility_with_env(
            true,
            false,
            true,
            false,
            &base_cfg,
            None,
            Some(&qwen3_src),
        );
        assert!(matches!(
            no_ggml,
            NativeTeEligibility::FallbackToCozyLlama {
                reason: NativeTeFallbackReason::CudaGgmlOpsUnavailable,
                ..
            }
        ));

        // 4. `precomputed_override` routes to `LlmClientTextEncoder` identically to before.
        let precomp = evaluate_native_te_eligibility_with_env(
            true,
            false,
            true,
            true,
            &base_cfg,
            Some(Path::new("/tmp/precomp.safetensors")),
            Some(&qwen3_src),
        );
        assert!(matches!(
            precomp,
            NativeTeEligibility::FallbackToCozyLlama {
                reason: NativeTeFallbackReason::PrecomputedOverride,
                ..
            }
        ));

        // 5. PEFT LoRA adapter on TE falls back cleanly.
        let lora_cfg = LlmClientConfig {
            lora_snapshot: Some(PathBuf::from("sha256:abcd")),
            ..LlmClientConfig::default()
        };
        let lora_res = evaluate_native_te_eligibility_with_env(
            true,
            false,
            true,
            true,
            &lora_cfg,
            None,
            Some(&qwen3_src),
        );
        assert!(matches!(
            lora_res,
            NativeTeEligibility::FallbackToCozyLlama {
                reason: NativeTeFallbackReason::PeftLoraAdapterRequested,
                ..
            }
        ));

        // 6. Unqualified arch (`qwen4exp`) and unsupported arch (`gemma3`) fall back cleanly.
        let q4_res = evaluate_native_te_eligibility_with_env(
            true,
            false,
            true,
            true,
            &base_cfg,
            None,
            Some(&qwen4_src),
        );
        assert!(matches!(
            q4_res,
            NativeTeEligibility::FallbackToCozyLlama {
                reason: NativeTeFallbackReason::UnsupportedArchitecture,
                ..
            }
        ));
        let g3_res = evaluate_native_te_eligibility_with_env(
            true,
            false,
            true,
            true,
            &base_cfg,
            None,
            Some(&unknown_src),
        );
        assert!(matches!(
            g3_res,
            NativeTeEligibility::FallbackToCozyLlama {
                reason: NativeTeFallbackReason::UnsupportedCheckpointFormat,
                ..
            }
        ));

        // 7. All 6 D3 candidate architecture families are recognized; non-candidates stay rejected.
        for arch in [
            QwenArch::Qwen3,
            QwenArch::Qwen25Vl,
            QwenArch::Qwen3Vl,
            QwenArch::Qwen35,
            QwenArch::Mistral3,
            QwenArch::Gemma4,
        ] {
            assert!(is_native_te_candidate_arch(arch), "{arch:?} must be a D3 candidate");
        }
        assert!(!is_native_te_candidate_arch(QwenArch::Qwen4Exp));
        assert!(!is_native_te_candidate_arch(QwenArch::Qwen35Moe));
    }

    #[test]
    fn default_production_policy_gates_all_six_arches_off_until_parity_verified() {
        assert!(NATIVE_TE_QUALIFIED_ARCHES.is_empty());
        for arch in [
            QwenArch::Qwen3,
            QwenArch::Qwen25Vl,
            QwenArch::Qwen3Vl,
            QwenArch::Qwen35,
            QwenArch::Mistral3,
            QwenArch::Gemma4,
            QwenArch::Qwen4Exp,
            QwenArch::Qwen35Moe,
        ] {
            assert!(!is_native_te_arch_eligible(arch), "{arch:?} must stay gated off");
        }

        let dir = tempfile::tempdir().unwrap();
        let base_cfg = LlmClientConfig::default();
        for (gguf_arch, expected_arch) in [
            ("qwen3", QwenArch::Qwen3),
            ("qwen25vl", QwenArch::Qwen25Vl),
            ("qwen3vl", QwenArch::Qwen3Vl),
            ("qwen35", QwenArch::Qwen35),
            ("mistral3", QwenArch::Mistral3),
            ("gemma4", QwenArch::Gemma4),
        ] {
            let gguf_path = dir.path().join(format!("{gguf_arch}.gguf"));
            write_minimal_gguf_header(&gguf_path, gguf_arch);
            let src = ResolvedNativeTeSource::GgufFile {
                path: gguf_path,
                fingerprint: format!("fp-{gguf_arch}"),
            };
            assert_eq!(src.inspect_arch().unwrap(), expected_arch);
            let res = evaluate_native_te_eligibility_with_env(
                true, false, true, true, &base_cfg, None, Some(&src),
            );
            assert!(
                matches!(
                    res,
                    NativeTeEligibility::FallbackToCozyLlama {
                        reason: NativeTeFallbackReason::ParityUnverified,
                        ..
                    }
                ),
                "expected ParityUnverified fallback for {expected_arch:?}, got {res:?}"
            );
        }
    }

    #[test]
    fn hybrid_text_encoder_dispatches_natively_with_zero_ipc_and_normalizes_2d_outputs() {
        let (engine, native_svc) = tiny_native_service(QwenArch::Qwen3, 101);
        let d = native_svc.model().config.hidden_size;

        // `LlmClientConfig::default()` has `endpoint = None, auto_spawn = false` — any attempt to
        // touch `cozy-llama` IPC would fail immediately!
        let hybrid = HybridTextEncoder::new(
            Arc::clone(&engine),
            LlmClientConfig::default(),
            None,
            None,
            None,
            &[],
            "FLUX.2-Klein",
        )
        .with_test_native_service(Arc::clone(&native_svc));

        assert!(hybrid.eligibility().is_eligible());
        assert!(!hybrid.is_disjoint_from_device(engine.device_ordinal()));

        // 1. BF16 default request -> 2D `[S, 2*D]` BF16 bytes, zero cozy-llama IPC!
        let req_bf16 = TextEncodeRequest::new("red fox over snowy ridge", 64)
            .with_layer_indices(vec![0, -1])
            .with_expected_hidden_dim(2 * d);
        let out_bf16 = hybrid.encode(&req_bf16).unwrap();
        assert_eq!(out_bf16.shape, vec![5, 2 * d]);
        assert!(out_bf16.hidden_states_bf16.is_some());
        assert_eq!(out_bf16.to_bf16_bytes().len(), 5 * 2 * d * 2);
        assert_eq!(hybrid.native_dispatch_count(), 1);
        assert_eq!(hybrid.fallback_dispatch_count(), 0);

        // 2. FP32 request (Fibo 2.0 pattern) -> 2D `[S, 2*D]` FP32 vec, zero cozy-llama IPC!
        let req_f32 = TextEncodeRequest::new("red fox over snowy ridge", 64)
            .with_layer_indices(vec![0, 2])
            .with_dtype("f32");
        let out_f32 = hybrid.encode(&req_f32).unwrap();
        assert_eq!(out_f32.shape, vec![5, 2 * d]);
        assert!(out_f32.hidden_states_bf16.is_none());
        assert_eq!(out_f32.hidden_states.len(), 5 * 2 * d);
        assert_eq!(hybrid.native_dispatch_count(), 2);
        assert_eq!(hybrid.fallback_dispatch_count(), 0);

        // 3. Batch CFG encode executes natively on the same cached TE with zero IPC!
        let batch = hybrid.encode_batch(&[req_bf16.clone(), req_f32]).unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(hybrid.native_dispatch_count(), 4);
        assert_eq!(hybrid.fallback_dispatch_count(), 0);

        // 4. Text-only `encode_with_tags` emits all `1u8` text tags natively!
        let (tagged_out, tags) = hybrid.encode_with_tags(&req_bf16).unwrap();
        assert_eq!(tags, vec![1u8; tagged_out.token_count]);
        assert_eq!(hybrid.native_dispatch_count(), 5);
        assert_eq!(hybrid.fallback_dispatch_count(), 0);
    }

    #[test]
    fn hybrid_text_encoder_falls_back_on_unsupported_multimodal_and_respects_precomputed_override() {
        let (engine, native_svc) = tiny_native_service(QwenArch::Qwen3, 202);
        let d = native_svc.model().config.hidden_size;

        // 1. Multimodal request on text-only Qwen3 (`vision == None`) falls back cleanly to
        //    `LlmClientTextEncoder` (which here has `allow_synthetic_fallback = false`, proving
        //    fallback was genuinely invoked!).
        let hybrid = HybridTextEncoder::new(
            Arc::clone(&engine),
            LlmClientConfig::default(),
            None,
            None,
            None,
            &[],
            "Qwen-Image-2",
        )
        .with_test_native_service(Arc::clone(&native_svc));

        let img = TextEncodeRgbImage::new(4, 4, vec![64u8; 4 * 4 * 3], None);
        let mm_req = TextEncodeRequest::new("Picture 1: <__media__> edit", 64).with_images(vec![img]);
        let err = hybrid.encode(&mm_req).unwrap_err();
        assert!(
            matches!(err, ModelError::TextEncoder(_)),
            "expected fallback LlmClientTextEncoder error, got {err:?}"
        );
        assert_eq!(hybrid.native_dispatch_count(), 0);
        assert_eq!(hybrid.fallback_dispatch_count(), 1);

        // 2. Non-CUDA CPU engine without test override routes directly to fallback (D3 policy).
        let cpu_cfg = LlmClientConfig {
            allow_synthetic_fallback: true,
            ..LlmClientConfig::default()
        };
        let cpu_hybrid = HybridTextEncoder::new(
            Arc::clone(&engine),
            cpu_cfg,
            None,
            None,
            None,
            &[],
            "Anima-CPU",
        );
        assert!(!cpu_hybrid.eligibility().is_eligible());
        let syn_out = cpu_hybrid
            .encode(&TextEncodeRequest::new("hello", 16).with_expected_hidden_dim(d))
            .unwrap();
        assert_eq!(syn_out.shape[1], d);
        assert_eq!(cpu_hybrid.native_dispatch_count(), 0);
        assert_eq!(cpu_hybrid.fallback_dispatch_count(), 1);

        // 3. `precomputed_override` ALWAYS bypasses native TE identically to `LlmClientTextEncoder`.
        let tmp = tempfile::tempdir().unwrap();
        let precomp_path = tmp.path().join("missing_precomp.safetensors");
        let precomp_hybrid = HybridTextEncoder::new(
            Arc::clone(&engine),
            LlmClientConfig::default(),
            None,
            None,
            Some(&precomp_path),
            &[],
            "Precomputed",
        )
        .with_test_native_service(Arc::clone(&native_svc));
        assert!(matches!(
            precomp_hybrid.eligibility(),
            NativeTeEligibility::FallbackToCozyLlama {
                reason: NativeTeFallbackReason::PrecomputedOverride,
                ..
            }
        ));
        // Invoking encode must route to `LlmClientTextEncoder` (which attempts to read `precomp_path`),
        // NOT native TE!
        assert!(precomp_hybrid.encode(&TextEncodeRequest::new("hello", 16)).is_err());
        assert_eq!(precomp_hybrid.native_dispatch_count(), 0);
        assert_eq!(precomp_hybrid.fallback_dispatch_count(), 1);
    }

    #[test]
    fn shared_native_te_cache_reuses_same_key_and_evicts_cleanly_on_clear_or_key_change() {
        let (engine, svc1) = tiny_native_service(QwenArch::Qwen3, 301);
        let (_, svc2) = tiny_native_service(QwenArch::Qwen3Vl, 302);
        let cache = SharedNativeTeCache::new();

        let key1 = NativeTeCacheKey {
            engine_ptr_id: Arc::as_ptr(&engine) as usize,
            device_ordinal: 0,
            checkpoint_fingerprint: "sha256:aaa".into(),
            component: "text_encoder".into(),
        };
        let key2 = NativeTeCacheKey {
            checkpoint_fingerprint: "sha256:bbb".into(),
            ..key1.clone()
        };

        assert!(!cache.is_populated());
        cache.insert(key1.clone(), Arc::clone(&svc1));
        assert!(cache.is_populated());
        assert!(Arc::ptr_eq(&cache.get(&key1).unwrap(), &svc1));
        assert!(cache.get(&key2).is_none());

        // Switching key drops previous entry cleanly.
        cache.insert(key2.clone(), Arc::clone(&svc2));
        assert!(cache.get(&key1).is_none());
        assert!(Arc::ptr_eq(&cache.get(&key2).unwrap(), &svc2));

        // Explicit clear (demote / VRAM relief) releases resident entry.
        assert!(cache.clear());
        assert!(!cache.is_populated());
        assert!(!cache.clear());
    }

    #[test]
    fn te_parity_diff_computes_exact_metrics_shapes_and_masks() {
        let a = TextEncodeOutput::from_f32(vec![1.0, 2.0, 3.0, 4.0], 2, 2);
        let mut b = TextEncodeOutput::from_f32(vec![1.0, 2.0, 3.0, 4.0], 2, 2);
        b.attention_mask = Some(vec![1, 1]);

        let exact = te_parity_diff(&a, &b);
        assert!(exact.shape_match);
        assert!(exact.mask_match);
        assert_eq!(exact.max_abs_diff, 0.0);
        assert_eq!(exact.mean_abs_diff, 0.0);
        assert!((exact.cosine_similarity - 1.0).abs() < 1e-12);
        assert_eq!(exact.compared_elements, 4);

        let mut c = TextEncodeOutput::from_f32(vec![1.5, 2.0, 3.0, 3.5], 2, 2);
        c.attention_mask = Some(vec![1, 0]);
        let diff = te_parity_diff(&b, &c);
        assert!(diff.shape_match);
        assert!(!diff.mask_match);
        assert!((diff.max_abs_diff - 0.5).abs() < 1e-6);
        assert!((diff.mean_abs_diff - 0.25).abs() < 1e-12);
        assert!(diff.cosine_similarity > 0.99);
    }
}
