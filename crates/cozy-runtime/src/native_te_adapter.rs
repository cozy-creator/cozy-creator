//! Native in-process Strassen diffusion text encoders ([`qwen_lm::NativeTextEncoderService`])
//! inside the worker's existing `Engine` / `varena::GpuMemoryManager` (`cr-418`).
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - **Fail-closed parity gate**: [`NATIVE_TE_QUALIFIED_ARCHES`] is empty until per-layer
//!   hidden-state parity is verified on real hardware.
//! - **No other LLM runtime**: a binding, platform or request the native path cannot serve fails
//!   with [`LlmUnavailable`]; [`check_te_binding_servable`] refuses it at Load, before GPU work.
//! - **VRAM single-authority**: native TE weights live inside `primary_engine`'s `varena` budget.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cozy_plugin_spec::LlmUnavailable;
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

use crate::stage_memo::{
    ExtractedHiddenStates, ExtractedHiddenStatesF32, StageMemoHandle, StageMemoPendingStore,
    check_memo_hidden_dim, check_memo_hidden_dim_f32,
};

/// Model families whose prompts are encoded by an LLM text encoder.
pub const LLM_TEXT_ENCODER_FAMILIES: &[&str] = &[
    "minimax-h3",
    "minimax-h3-image",
    "p-h3-image",
    "flux2",
    "flux3-klein",
    "qwen-image-2",
    "krea2",
    "moss-image",
    "fibo-2",
    "ideogram-4-6",
    "anima",
    "ltx25",
    "kandinsky-6",
    "hy-nomas",
];

/// The LLM text encoder a construction binds: its checkpoint, component and identity.
#[derive(Clone, Debug, Default)]
pub struct TeBinding {
    /// Checkpoint digest (`sha256:<hex>`), `.gguf` file or `.cozytensors` folder.
    pub snapshot: PathBuf,
    pub store: Option<PathBuf>,
    pub component: Option<String>,
    pub weights_fingerprint: Option<String>,
    /// Display name for `loading text encoder (<name>)` stages.
    pub model_name: Option<String>,
    /// Per-invoke stage memo (Tier 0 host-RAM LRU + Tier 1 Engine disk store).
    pub stage_memo: StageMemoHandle,
}

// ============================================================================
// 1. Native TE Eligibility (`NativeTeEligibility`)
// ============================================================================

/// Backing weight container format resolved for a native text encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTeSourceKind {
    CozytensorsCheckpoint,
    GgufFile,
}

/// Why the native path cannot serve a binding or request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTeUnavailableReason {
    NonCudaBackend,
    CudaGgmlOpsUnavailable,
    MissingCheckpointSource,
    ParityUnverified,
    UnsupportedArchitecture,
    UnsupportedCheckpointFormat,
    MultimodalVisionUnavailable,
    UnsupportedRequestOption,
    NativeLoadUnsupported,
}

/// Result of evaluating native TE eligibility for a binding + runtime backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeTeEligibility {
    /// Eligible for in-process Strassen `qwen-lm` execution inside `varena`.
    Eligible {
        arch: QwenArch,
        source: NativeTeSourceKind,
    },
    /// No LLM runtime can serve it: requests fail with [`LlmUnavailable`].
    Unavailable {
        reason: NativeTeUnavailableReason,
        detail: String,
    },
}

impl NativeTeEligibility {
    #[inline]
    pub const fn is_eligible(&self) -> bool {
        matches!(self, Self::Eligible { .. })
    }
}

/// Architectures that have passed real-GPU per-layer hidden-state parity (`cr-418`) and are
/// approved for production native TE dispatch.
///
/// Intentionally empty (fail-closed) until per-architecture real-GPU parity evidence is recorded.
pub const NATIVE_TE_QUALIFIED_ARCHES: &[QwenArch] = &[];

/// Whether `arch` is a candidate diffusion text-encoder family:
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

/// Whether `arch` is parity-qualified for production native TE dispatch (`false` for all while
/// [`NATIVE_TE_QUALIFIED_ARCHES`] is empty, `cr-418`).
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

/// Resolve a native TE weight source from `binding` and already-opened `bound_checkpoints`.
///
/// Prefers already-opened `Checkpoint`s in `bound_checkpoints` (preserving any attached remote
/// `ObjectFetcher` and avoiding redundant header parsing), then falls back to TensorFS store
/// lookup or local `.cozytensors` / `.gguf` files on disk.
pub fn resolve_native_te_source(
    binding: &TeBinding,
    bound_checkpoints: &[(&str, &Arc<Checkpoint>)],
) -> Option<ResolvedNativeTeSource> {
    let component = binding
        .component
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let fingerprint_or = |fallback: String| binding.weights_fingerprint.clone().unwrap_or(fallback);

    let snap = binding.snapshot.as_path();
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
            return Some(ResolvedNativeTeSource::Cozytensors {
                checkpoint: Arc::clone(ck),
                component,
                fingerprint: fingerprint_or(ck.id().sha256.clone()),
            });
        }
        // 2. Open directly from local TensorFS store.
        if let Some(store_root) = binding.store.as_deref().filter(|p| p.join("blobs").is_dir())
            && let Ok(store) = tensorfs::store::ReadOnlyStore::open(store_root)
            && let Ok(ck) = store.checkpoint_by_digest(&digest_lc)
        {
            let fingerprint = fingerprint_or(ck.id().sha256.clone());
            return Some(ResolvedNativeTeSource::Cozytensors {
                checkpoint: Arc::new(ck),
                component,
                fingerprint,
            });
        }
    }

    // 3. Direct `.gguf` file on disk.
    if snap.is_file()
        && snap
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return Some(ResolvedNativeTeSource::GgufFile {
            path: snap.to_path_buf(),
            fingerprint: fingerprint_or(snap.display().to_string()),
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
        let fingerprint = fingerprint_or(ck.id().sha256.clone());
        return Some(ResolvedNativeTeSource::Cozytensors {
            checkpoint: Arc::new(ck),
            component,
            fingerprint,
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
            let fingerprint = fingerprint_or(gguf_path.display().to_string());
            return Some(ResolvedNativeTeSource::GgufFile {
                path: gguf_path,
                fingerprint,
            });
        }
    }

    // 6. Bound slot carrying an LLM text-encoder component.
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
            return Some(ResolvedNativeTeSource::Cozytensors {
                checkpoint: Arc::clone(ck),
                component: component.or_else(|| {
                    ck.header()
                        .component("text_encoder")
                        .map(|_| "text_encoder".to_owned())
                }),
                fingerprint: fingerprint_or(ck.id().sha256.clone()),
            });
        }
    }

    None
}

/// Evaluate native TE eligibility for `engine` and `resolved_source`.
pub fn evaluate_native_te_eligibility(
    engine: &Engine,
    cuda_ggml_ops_available: bool,
    resolved_source: Option<&ResolvedNativeTeSource>,
) -> NativeTeEligibility {
    let is_metal = cfg!(feature = "metal") && engine.is_metal();
    evaluate_native_te_eligibility_with_env(
        is_metal || cfg!(feature = "cuda"),
        is_metal || cfg!(target_os = "macos"),
        engine.is_cuda() || is_metal,
        cuda_ggml_ops_available,
        resolved_source,
    )
}

/// [`evaluate_native_te_eligibility`] with explicit platform flags, against the production
/// [`NATIVE_TE_QUALIFIED_ARCHES`] allowlist.
pub fn evaluate_native_te_eligibility_with_env(
    cuda_feature_compiled: bool,
    is_macos: bool,
    engine_is_cuda: bool,
    cuda_ggml_ops_available: bool,
    resolved_source: Option<&ResolvedNativeTeSource>,
) -> NativeTeEligibility {
    evaluate_native_te_eligibility_with_qualified(
        cuda_feature_compiled,
        is_macos,
        engine_is_cuda,
        cuda_ggml_ops_available,
        resolved_source,
        NATIVE_TE_QUALIFIED_ARCHES,
    )
}

/// Native TE eligibility with an explicit parity-qualified architecture allowlist. Production
/// callers pass [`NATIVE_TE_QUALIFIED_ARCHES`]; tests and per-arch parity harnesses pass a slice.
pub fn evaluate_native_te_eligibility_with_qualified(
    cuda_feature_compiled: bool,
    is_macos: bool,
    engine_is_cuda: bool,
    cuda_ggml_ops_available: bool,
    resolved_source: Option<&ResolvedNativeTeSource>,
    qualified_arches: &[QwenArch],
) -> NativeTeEligibility {
    use NativeTeUnavailableReason as R;
    let unavailable = |reason, detail: String| NativeTeEligibility::Unavailable { reason, detail };
    let platform = match (is_macos, cuda_feature_compiled && engine_is_cuda, cuda_ggml_ops_available) {
        (true, true, true) => TargetPlatform::MacOsMetal,
        (false, true, _) if cfg!(target_os = "windows") => TargetPlatform::WindowsCuda,
        (false, true, _) => TargetPlatform::LinuxCuda,
        _ => TargetPlatform::Cpu,
    };
    if platform == TargetPlatform::Cpu {
        return if is_macos && cuda_feature_compiled && engine_is_cuda && !cuda_ggml_ops_available {
            unavailable(R::CudaGgmlOpsUnavailable, "macOS Metal ggml kernel ops unavailable (`has_ggml_ops() == false`)".into())
        } else {
            unavailable(R::NonCudaBackend, "native text encoders need a CUDA or Metal engine".into())
        };
    }
    if !cuda_ggml_ops_available {
        return unavailable(R::CudaGgmlOpsUnavailable, "CUDA ggml-cuda kernel ops unavailable in active Strassen sidecar".into());
    }
    let Some(source) = resolved_source else {
        return unavailable(R::MissingCheckpointSource, "no local TensorFS checkpoint or GGUF text-encoder source resolved".into());
    };
    match source.inspect_arch() {
        Ok(arch) if is_native_te_candidate_arch(arch) && qualified_arches.contains(&arch) => {
            NativeTeEligibility::Eligible {
                arch,
                source: source.kind(),
            }
        }
        Ok(arch) if is_native_te_candidate_arch(arch) => unavailable(
            R::ParityUnverified,
            format!(
                "architecture `{}` native TE gated off pending real-GPU per-layer parity verification (cr-418)",
                arch.as_str()
            ),
        ),
        Ok(arch) => unavailable(
            R::UnsupportedArchitecture,
            format!("architecture `{}` is not supported as a native text encoder", arch.as_str()),
        ),
        Err(Error::Unsupported(detail)) => unavailable(R::UnsupportedCheckpointFormat, detail),
        Err(err) => unavailable(R::NativeLoadUnsupported, err.to_string()),
    }
}

/// Refuse, from metadata alone (zero weight reads, zero GPU work), a binding no native text
/// encoder can serve on this build. `has_ggml_ops()` needs a live engine and is re-checked at
/// encode time.
pub fn check_te_binding_servable(
    binding: &TeBinding,
    bound_checkpoints: &[(&str, &Arc<Checkpoint>)],
) -> std::result::Result<(), LlmUnavailable> {
    let gpu_build = cfg!(feature = "cuda") || cfg!(feature = "metal");
    let source = resolve_native_te_source(binding, bound_checkpoints);
    match evaluate_native_te_eligibility_with_env(gpu_build, cfg!(target_os = "macos"), gpu_build, true, source.as_ref()) {
        NativeTeEligibility::Eligible { .. } => Ok(()),
        NativeTeEligibility::Unavailable { reason, detail } => {
            tracing::warn!(?reason, %detail, snapshot = %binding.snapshot.display(), "{}", LlmUnavailable);
            Err(LlmUnavailable)
        }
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
// 3. `NativeTeAdapter`: the runtime's only text encoder for LLM-encoded models
// ============================================================================

/// Production [`TextEncoderService`] for LLM-encoded models (`cr-418`): dispatches eligible text
/// encoders in-process via [`NativeTextEncoderService`] inside `engine`'s `varena` budget, and
/// fails every other binding or request with [`LlmUnavailable`] (never zeros, never a skip).
pub struct NativeTeAdapter<'a> {
    engine: Arc<Engine>,
    binding: TeBinding,
    native_cache: Option<&'a SharedNativeTeCache>,
    resolved_source: Option<ResolvedNativeTeSource>,
    label: String,
    eligibility: NativeTeEligibility,
    native_dispatch_count: Arc<AtomicUsize>,
    memo_hit_count: Arc<AtomicUsize>,
    #[cfg(test)]
    test_native_override: Option<Arc<NativeTextEncoderService>>,
}

impl<'a> NativeTeAdapter<'a> {
    /// Construct a production [`NativeTeAdapter`] for one `ModelPlugin` invoke.
    pub fn new(
        engine: Arc<Engine>,
        binding: TeBinding,
        native_cache: Option<&'a SharedNativeTeCache>,
        bound_checkpoints: &[(&str, &Arc<Checkpoint>)],
        label: impl Into<String>,
    ) -> Self {
        let resolved_source = resolve_native_te_source(&binding, bound_checkpoints);
        let has_ggml = probe_engine_has_ggml_ops(&engine);
        let eligibility = evaluate_native_te_eligibility(&engine, has_ggml, resolved_source.as_ref());
        Self {
            engine,
            binding,
            native_cache,
            resolved_source,
            label: label.into(),
            eligibility,
            native_dispatch_count: Arc::new(AtomicUsize::new(0)),
            memo_hit_count: Arc::new(AtomicUsize::new(0)),
            #[cfg(test)]
            test_native_override: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_test_native_service(mut self, svc: Arc<NativeTextEncoderService>) -> Self {
        self.eligibility = NativeTeEligibility::Eligible {
            arch: svc.arch(),
            source: NativeTeSourceKind::CozytensorsCheckpoint,
        };
        self.test_native_override = Some(svc);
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
    pub fn memo_hit_count(&self) -> usize {
        self.memo_hit_count.load(Ordering::Relaxed)
    }

    fn check_native_binding_eligibility(&self) -> std::result::Result<(), NativeTeMiss> {
        match &self.eligibility {
            NativeTeEligibility::Unavailable { reason, detail } => {
                Err(NativeTeMiss::Unavailable { reason: *reason, detail: detail.clone() })
            }
            NativeTeEligibility::Eligible { .. } => Ok(()),
        }
    }

    /// Map a [`NativeTeMiss`] to the error the plugin sees.
    fn fail(&self, miss: NativeTeMiss) -> ModelError {
        match miss {
            NativeTeMiss::Unavailable { reason, detail } => {
                tracing::warn!(label = %self.label, ?reason, %detail, "{}", LlmUnavailable);
                ModelError::LlmUnavailable(LlmUnavailable)
            }
            NativeTeMiss::Fatal(err) => err,
        }
    }

    fn lookup_stage_memo(
        &self, req: &TextEncodeRequest, resolved_layers: Option<&[usize]>, need_tags: bool,
    ) -> std::result::Result<NativeMemoLookup, ModelError> {
        let Some(memo) = self.binding.stage_memo.0.as_ref() else { return Ok(NativeMemoLookup::Miss(None)); };
        if resolved_layers.is_none() && req.layer_indices.iter().any(|&idx| idx < 0) {
            return Ok(NativeMemoLookup::Miss(None));
        }
        if req.dtype.as_deref() == Some("f32") {
            if req.return_image_pad_mask || req.pad_multiple.is_some()
                || (need_tags && (!req.images.is_empty() || !req.references.is_empty()))
            {
                return Ok(NativeMemoLookup::Miss(None));
            }
            let (hit, pending) = memo.lookup_or_claim_f32(&self.binding, req, resolved_layers);
            if let Some(raw) = hit {
                check_memo_hidden_dim_f32(&raw, req.expected_hidden_dim)
                    .map_err(|e| ModelError::TextEncoder(e.to_string()))?;
                self.memo_hit_count.fetch_add(1, Ordering::Relaxed);
                let seq_len = raw.seq_len;
                return Ok(NativeMemoLookup::Hit((
                    TextEncodeOutput::from_f32(raw.data_f32, seq_len, raw.hidden_dim),
                    vec![1u8; seq_len],
                )));
            }
            return Ok(NativeMemoLookup::Miss(Some(NativeMemoPending::F32(pending))));
        }
        let (hit, pending) = memo.lookup_or_claim_bf16(&self.binding, req, resolved_layers);
        if let Some(hs) = hit {
            check_memo_hidden_dim(&hs, req.expected_hidden_dim)
                .map_err(|e| ModelError::TextEncoder(e.to_string()))?;
            self.memo_hit_count.fetch_add(1, Ordering::Relaxed);
            let mut out = TextEncodeOutput::from_bf16_with_mask(
                hs.hidden_states_bf16, hs.seq_len, hs.hidden_dim, hs.attention_mask,
            );
            out.image_pad_mask = hs.image_pad_mask;
            return Ok(NativeMemoLookup::Hit((out, hs.token_tags)));
        }
        Ok(NativeMemoLookup::Miss(Some(NativeMemoPending::Bf16(pending))))
    }

    fn resolve_or_load_native_service<'cb>(
        &self,
        on_stage: &mut Option<&'cb mut (dyn FnMut(&str) + Send)>,
    ) -> std::result::Result<Arc<NativeTextEncoderService>, NativeTeMiss> {
        #[cfg(test)]
        if let Some(ref svc) = self.test_native_override {
            return Ok(Arc::clone(svc));
        }
        self.check_native_binding_eligibility()?;

        let Some(ref source) = self.resolved_source else {
            return Err(NativeTeMiss::Unavailable {
                reason: NativeTeUnavailableReason::MissingCheckpointSource,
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
                let stage = match self.binding.model_name.as_deref() {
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
                    "NativeTeAdapter resolved native in-process Strassen TE"
                );
                Ok(svc)
            }
            Err(Error::Unsupported(detail)) => Err(NativeTeMiss::Unavailable {
                reason: NativeTeUnavailableReason::NativeLoadUnsupported,
                detail,
            }),
            Err(Error::Cancelled) => Err(NativeTeMiss::Fatal(ModelError::Cancelled)),
            Err(err) => Err(NativeTeMiss::Fatal(ModelError::Strassen(err))),
        }
    }

    fn check_request_native_eligibility(
        svc: &NativeTextEncoderService,
        req: &TextEncodeRequest,
    ) -> std::result::Result<(), NativeTeMiss> {
        if (!req.images.is_empty() || !req.references.is_empty())
            && !svc.can_execute_multimodal_natively()
        {
            return Err(NativeTeMiss::Unavailable {
                reason: NativeTeUnavailableReason::MultimodalVisionUnavailable,
                detail: format!(
                    "multimodal request ({} images, {} refs) has no native vision path (has_vision={}, quantized_lm={})",
                    req.images.len(),
                    req.references.len(),
                    svc.has_native_vision(),
                    svc.has_quantized_ggml_weights()
                ),
            });
        }
        if !req.concat_layers
            && req.layer_indices.len() + usize::from(req.include_final_norm) > 1
            && req.packing.as_deref() != Some("gemma_interleaved")
        {
            return Err(NativeTeMiss::Unavailable {
                reason: NativeTeUnavailableReason::UnsupportedRequestOption,
                detail: "unconcatenated multi-layer stacking has no native path".into(),
            });
        }
        Ok(())
    }

    fn try_encode_native_with_tags(
        &self, req: &TextEncodeRequest, mut on_stage: Option<&mut (dyn FnMut(&str) + Send)>, need_tags: bool,
    ) -> std::result::Result<(TextEncodeOutput, Vec<u8>), NativeTeMiss> {
        self.check_native_binding_eligibility()?;
        // Check `stage_memo` (Tier 0 host-RAM LRU + Tier 1 Engine disk store) BEFORE loading
        // native TE weights into VRAM so repeated prompts return in 0 ms with zero GPU work.
        let memo_pending = if req.layer_indices.iter().all(|&idx| idx >= 0) {
            match self.lookup_stage_memo(req, None, need_tags).map_err(NativeTeMiss::Fatal)? {
                NativeMemoLookup::Hit(hit) => {
                    if let Some(cb) = on_stage { cb("encoding prompt"); }
                    return Ok(hit);
                }
                NativeMemoLookup::Miss(pending) => pending,
            }
        } else {
            None
        };
        let svc = self.resolve_or_load_native_service(&mut on_stage)?;
        Self::check_request_native_eligibility(&svc, req)?;
        self.encode_one_with_svc(&svc, req, memo_pending, on_stage, need_tags)
    }

    fn encode_one_with_svc(
        &self, svc: &NativeTextEncoderService, req: &TextEncodeRequest,
        mut memo_pending: Option<NativeMemoPending>, on_stage: Option<&mut (dyn FnMut(&str) + Send)>, need_tags: bool,
    ) -> std::result::Result<(TextEncodeOutput, Vec<u8>), NativeTeMiss> {
        if memo_pending.is_none() && req.layer_indices.iter().any(|&idx| idx < 0) {
            let spec = svc.resolve_extract_spec(req).map_err(|err| match err {
                Error::Unsupported(detail) => NativeTeMiss::Unavailable { reason: NativeTeUnavailableReason::NativeLoadUnsupported, detail },
                other => NativeTeMiss::Fatal(ModelError::Strassen(other)),
            })?;
            match self.lookup_stage_memo(req, Some(&spec.extract_layers), need_tags).map_err(NativeTeMiss::Fatal)? {
                NativeMemoLookup::Hit(hit) => {
                    if let Some(cb) = on_stage { cb("encoding prompt"); }
                    return Ok(hit);
                }
                NativeMemoLookup::Miss(pending) => memo_pending = pending,
            }
        }
        if let Some(cb) = on_stage { cb("encoding prompt"); }
        match svc.encode_with_tags(req) {
            Ok((raw_out, tags)) => {
                self.native_dispatch_count.fetch_add(1, Ordering::Relaxed);
                let norm = normalize_native_output_for_plugin(raw_out, req).map_err(NativeTeMiss::Fatal)?;
                if let Some(pending) = memo_pending { commit_stage_memo(pending, &norm, &tags); }
                Ok((norm, tags))
            }
            Err(ModelError::Strassen(Error::Unsupported(detail))) => {
                Err(NativeTeMiss::Unavailable { reason: NativeTeUnavailableReason::NativeLoadUnsupported, detail })
            }
            Err(err) => Err(NativeTeMiss::Fatal(err)),
        }
    }
}

enum NativeMemoPending { Bf16(StageMemoPendingStore), F32(StageMemoPendingStore) }
enum NativeMemoLookup { Hit((TextEncodeOutput, Vec<u8>)), Miss(Option<NativeMemoPending>) }

fn commit_stage_memo(pending: NativeMemoPending, norm: &TextEncodeOutput, token_tags: &[u8]) {
    let Some((seq_len, hidden_dim)) = logical_2d_shape(&norm.shape) else { return; };
    match pending {
        NativeMemoPending::Bf16(store) => store.commit_bf16(&ExtractedHiddenStates {
            hidden_states_bf16: norm.to_bf16_bytes(), seq_len, hidden_dim,
            token_tags: token_tags.to_vec(), attention_mask: norm.attention_mask.clone(),
            image_pad_mask: norm.image_pad_mask.clone(), captured_layers: Vec::new(),
        }),
        NativeMemoPending::F32(store) => store.commit_f32(&ExtractedHiddenStatesF32 {
            data_f32: norm.to_f32_vec(), seq_len, hidden_dim, captured_layers: Vec::new(),
        }),
    }
}

enum NativeTeMiss {
    Unavailable {
        reason: NativeTeUnavailableReason,
        detail: String,
    },
    Fatal(ModelError),
}

/// Convert [`NativeTextEncoderService`]'s `[1, S, D]` FP32 [`TextEncodeOutput`] into the 2D
/// `[S, D]` BF16/F32 [`TextEncodeOutput`] contract model plugins consume.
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
        // F32 stage-memo contract: omit an all-ones unpadded mask.
        norm.attention_mask = attention_mask.filter(|m| m.contains(&0));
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

impl TextEncoderService for NativeTeAdapter<'_> {
    fn encode(&self, req: &TextEncodeRequest) -> strassen_model::Result<TextEncodeOutput> {
        if req.empty_prompt_zeros && req.prompt.is_empty() {
            let dim = req.expected_hidden_dim.unwrap_or(1024);
            return Ok(TextEncodeOutput::from_bf16(vec![0u8; dim * 2], 1, dim));
        }
        self.try_encode_native_with_tags(req, None, false)
            .map(|(out, _)| out)
            .map_err(|miss| self.fail(miss))
    }

    fn encode_batch(
        &self,
        reqs: &[TextEncodeRequest],
    ) -> strassen_model::Result<Vec<TextEncodeOutput>> {
        if reqs.is_empty() { return Ok(Vec::new()); }
        if reqs.len() == 1 { return Ok(vec![self.encode(&reqs[0])?]); }
        self.check_native_binding_eligibility().map_err(|miss| self.fail(miss))?;

        let mut results: Vec<Option<TextEncodeOutput>> = vec![None; reqs.len()];
        let mut pendings: Vec<Option<NativeMemoPending>> = (0..reqs.len()).map(|_| None).collect();
        for (i, req) in reqs.iter().enumerate() {
            if let Some(prev) = reqs[..i].iter().position(|p| p == req) {
                results[i] = results[prev].clone();
                continue;
            }
            if req.layer_indices.iter().all(|&idx| idx >= 0) {
                match self.lookup_stage_memo(req, None, false)? {
                    NativeMemoLookup::Hit((out, _)) => results[i] = Some(out),
                    NativeMemoLookup::Miss(p) => pendings[i] = p,
                }
            }
        }
        if results.iter().all(Option::is_some) {
            return Ok(results.into_iter().flatten().collect());
        }

        let mut no_stage = None;
        let svc = self.resolve_or_load_native_service(&mut no_stage).map_err(|miss| self.fail(miss))?;
        for req in reqs.iter().enumerate().filter(|(i, _)| results[*i].is_none()).map(|(_, r)| r) {
            Self::check_request_native_eligibility(&svc, req).map_err(|miss| self.fail(miss))?;
        }

        for (idx, req) in reqs.iter().enumerate() {
            if results[idx].is_some() { continue; }
            if let Some(prev) = reqs[..idx].iter().position(|p| p == req)
                && let Some(ref out) = results[prev]
            {
                results[idx] = Some(out.clone());
                continue;
            }
            let (norm, _) = self
                .encode_one_with_svc(&svc, req, pendings[idx].take(), None, false)
                .map_err(|miss| self.fail(miss))?;
            results[idx] = Some(norm);
        }
        Ok(results.into_iter().flatten().collect())
    }

    fn encode_with_tags(
        &self,
        req: &TextEncodeRequest,
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        self.try_encode_native_with_tags(req, None, true).map_err(|miss| self.fail(miss))
    }

    fn encode_with_tags_and_stage(
        &self,
        req: &TextEncodeRequest,
        on_stage: &mut (dyn FnMut(&str) + Send),
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        self.try_encode_native_with_tags(req, Some(on_stage), true).map_err(|miss| self.fail(miss))
    }

    fn is_disjoint_from_device(&self, engine_device: i32) -> bool {
        // The native TE runs in-process on `self.engine`.
        self.engine.device_ordinal() != engine_device
    }

    fn supports_layer_extraction(&self) -> bool {
        true
    }
}

// ============================================================================
// 4. Hidden-State Numerical Parity & Qualification (`te_parity_diff`, `te_parity_qualify`)
// ============================================================================

/// Exact numerical & structural parity summary comparing native Strassen TE vs a reference encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct TeParityMetrics {
    pub max_abs_diff: f32,
    pub mean_abs_diff: f64,
    pub cosine_similarity: f64,
    pub shape_match: bool,
    pub element_count_match: bool,
    pub attention_mask_match: bool,
    pub image_pad_mask_match: bool,
    pub mask_match: bool,
    pub native_shape: Vec<usize>,
    pub ref_shape: Vec<usize>,
    pub native_elements: usize,
    pub ref_elements: usize,
    pub compared_elements: usize,
    pub native_nonfinite_count: usize,
    pub ref_nonfinite_count: usize,
}

/// Per-layer hidden-state parity summary when `num_layers` layers are concatenated along last dim.
#[derive(Debug, Clone, PartialEq)]
pub struct TeLayerParityMetrics {
    pub layer_index: usize,
    pub cosine_similarity: f64,
    pub max_abs_diff: f32,
    pub mean_abs_diff: f64,
    pub nonfinite_count: usize,
    pub passed: bool,
}

/// Strict fail-closed tolerance configuration for [`te_parity_qualify`].
#[derive(Debug, Clone, PartialEq)]
pub struct TeParityQualifyConfig {
    pub min_cosine: f64,
    pub max_abs_diff: Option<f32>,
    pub num_layers: usize,
}

impl Default for TeParityQualifyConfig {
    fn default() -> Self {
        Self { min_cosine: 0.9995, max_abs_diff: None, num_layers: 1 }
    }
}

/// Structured fail-closed qualification verdict returned by [`te_parity_qualify`].
#[derive(Debug, Clone, PartialEq)]
pub struct TeParityQualification {
    pub passed: bool,
    pub metrics: TeParityMetrics,
    pub tags_match: bool,
    pub num_layers: usize,
    pub first_failing_layer: Option<usize>,
    pub first_failing_token: Option<usize>,
    pub per_layer: Vec<TeLayerParityMetrics>,
    pub failure_reasons: Vec<String>,
}

fn logical_2d_shape(shape: &[usize]) -> Option<(usize, usize)> {
    match shape { [1, s, d] | [s, d] => Some((*s, *d)), _ => None }
}

fn shape_element_count(shape: &[usize]) -> Option<usize> {
    (!shape.is_empty()).then(|| shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)))?
}

fn output_bf16_byte_aligned(out: &TextEncodeOutput) -> bool {
    !out.hidden_states.is_empty()
        || out.hidden_states_bf16.as_deref().is_none_or(|b| b.len().is_multiple_of(2))
}

fn masks_equivalent(a: Option<&[u8]>, b: Option<&[u8]>, seq_a: usize, seq_b: usize) -> bool {
    match (a, b) {
        (Some(ma), Some(mb)) => ma == mb && ma.len() == seq_a && mb.len() == seq_b,
        (None, None) => seq_a == seq_b,
        (Some(m), None) | (None, Some(m)) => m.len() == seq_a && m.len() == seq_b && m.iter().all(|&v| v != 0),
    }
}

fn image_pad_masks_equivalent(a: Option<&[bool]>, b: Option<&[bool]>, seq_a: usize, seq_b: usize) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(ma), Some(mb)) => ma == mb && ma.len() == seq_a && mb.len() == seq_b,
        _ => false,
    }
}

fn pair_diff_stats(pairs: impl Iterator<Item = (f32, f32)>) -> (f64, f32, f64, usize) {
    let (mut max_abs, mut sum_abs, mut dot, mut norm_a, mut norm_b) = (0.0_f32, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut nonfinite, mut count) = (0usize, 0usize);
    for (va, vb) in pairs {
        count += 1;
        if !va.is_finite() || !vb.is_finite() { nonfinite += 1; continue; }
        let diff = (va - vb).abs();
        if diff > max_abs { max_abs = diff; }
        sum_abs += f64::from(diff);
        let (fa, fb) = (f64::from(va), f64::from(vb));
        dot += fa * fb;
        norm_a += fa * fa;
        norm_b += fb * fb;
    }
    if count == 0 { return (0.0, 0.0, 0.0, nonfinite); }
    if nonfinite > 0 { return (0.0, f32::INFINITY, f64::INFINITY, nonfinite); }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    let cos = if denom > 0.0 { dot / denom } else if norm_a == 0.0 && norm_b == 0.0 { 1.0 } else { 0.0 };
    (cos, max_abs, sum_abs / (count as f64), 0)
}

fn slice_diff_stats(
    a: &[f32], b: &[f32], hidden_dim: usize,
    tok_range: std::ops::Range<usize>, dim_range: std::ops::Range<usize>,
) -> (f64, f32, f64, usize) {
    pair_diff_stats(tok_range.flat_map(|t| {
        let base = t * hidden_dim;
        dim_range.clone().map(move |d| (a[base + d], b[base + d]))
    }))
}

/// Compare `native_out` against `ref_out` in exact `f64` accumulation, validating element counts,
/// finiteness on every element of both outputs, attention masks, and `image_pad_mask`.
///
/// Empty buffers (`compared_elements == 0`) and any `NaN`/`Inf` ALWAYS score `cosine_similarity = 0.0`.
pub fn te_parity_diff(native_out: &TextEncodeOutput, ref_out: &TextEncodeOutput) -> TeParityMetrics {
    let (native_shape, ref_shape) = (native_out.shape.clone(), ref_out.shape.clone());
    let shape_match = native_shape == ref_shape
        || matches!((logical_2d_shape(&native_shape), logical_2d_shape(&ref_shape)), (Some(a), Some(b)) if a == b);
    let seq_a = logical_2d_shape(&native_shape).map_or(native_out.token_count, |(s, _)| s);
    let seq_b = logical_2d_shape(&ref_shape).map_or(ref_out.token_count, |(s, _)| s);
    let attention_mask_match = masks_equivalent(native_out.attention_mask.as_deref(), ref_out.attention_mask.as_deref(), seq_a, seq_b);
    let image_pad_mask_match = image_pad_masks_equivalent(native_out.image_pad_mask.as_deref(), ref_out.image_pad_mask.as_deref(), seq_a, seq_b);
    let mask_match = attention_mask_match && image_pad_mask_match;

    let (a, b) = (native_out.to_f32_vec(), ref_out.to_f32_vec());
    let (native_elements, ref_elements) = (a.len(), b.len());
    let element_count_match = native_elements == ref_elements
        && output_bf16_byte_aligned(native_out)
        && output_bf16_byte_aligned(ref_out)
        && shape_element_count(&native_shape) == Some(native_elements)
        && shape_element_count(&ref_shape) == Some(ref_elements);
    let native_nonfinite_count = a.iter().filter(|v| !v.is_finite()).count();
    let ref_nonfinite_count = b.iter().filter(|v| !v.is_finite()).count();
    let n = native_elements.min(ref_elements);

    let (cosine_similarity, max_abs_diff, mean_abs_diff) = if native_nonfinite_count > 0 || ref_nonfinite_count > 0 {
        (0.0, f32::INFINITY, f64::INFINITY)
    } else if n == 0 {
        (0.0, 0.0, 0.0)
    } else {
        let (cos, max_abs, mean_abs, _) = pair_diff_stats(a.iter().take(n).copied().zip(b.iter().take(n).copied()));
        (cos, max_abs, mean_abs)
    };

    TeParityMetrics {
        max_abs_diff, mean_abs_diff, cosine_similarity, shape_match, element_count_match,
        attention_mask_match, image_pad_mask_match, mask_match, native_shape, ref_shape,
        native_elements, ref_elements, compared_elements: n, native_nonfinite_count, ref_nonfinite_count,
    }
}

/// Fail-closed parity qualification gate checking shape, exact element count, non-emptiness,
/// finiteness, attention mask, `image_pad_mask`, modality tags, overall tolerance, and per-layer
/// tolerances with `(first_failing_layer, first_failing_token)` localization.
pub fn te_parity_qualify(
    native_out: &TextEncodeOutput, native_tags: &[u8],
    ref_out: &TextEncodeOutput, ref_tags: &[u8],
    cfg: &TeParityQualifyConfig,
) -> TeParityQualification {
    let metrics = te_parity_diff(native_out, ref_out);
    let mut failure_reasons = Vec::new();
    if !cfg.min_cosine.is_finite() || cfg.min_cosine > 1.0 { failure_reasons.push(format!("invalid min_cosine {}", cfg.min_cosine)); }
    if let Some(tol) = cfg.max_abs_diff && (!tol.is_finite() || tol < 0.0) { failure_reasons.push(format!("invalid max_abs_diff {tol}")); }
    if cfg.num_layers == 0 { failure_reasons.push("num_layers must be >= 1".into()); }
    if metrics.compared_elements == 0 || metrics.native_elements == 0 || metrics.ref_elements == 0 {
        failure_reasons.push(format!("empty hidden-state buffer (native={}, ref={}, compared={})", metrics.native_elements, metrics.ref_elements, metrics.compared_elements));
    }
    if metrics.native_nonfinite_count > 0 || metrics.ref_nonfinite_count > 0 {
        failure_reasons.push(format!("non-finite values (native={}, ref={})", metrics.native_nonfinite_count, metrics.ref_nonfinite_count));
    }
    if !metrics.shape_match { failure_reasons.push(format!("shape mismatch (native={:?}, ref={:?})", metrics.native_shape, metrics.ref_shape)); }
    if !metrics.element_count_match {
        failure_reasons.push(format!("element count mismatch (native={}, ref={}, native_shape={:?}, ref_shape={:?})", metrics.native_elements, metrics.ref_elements, metrics.native_shape, metrics.ref_shape));
    }
    if !metrics.attention_mask_match { failure_reasons.push("attention_mask mismatch".into()); }
    if !metrics.image_pad_mask_match { failure_reasons.push("image_pad_mask mismatch".into()); }

    let expected_seq = logical_2d_shape(&metrics.native_shape).map(|(s, _)| s);
    let tags_match = native_tags == ref_tags && expected_seq.is_none_or(|s| native_tags.len() == s && ref_tags.len() == s);
    if !tags_match {
        if let Some((idx, (a, b))) = native_tags.iter().zip(ref_tags.iter()).enumerate().find(|(_, (a, b))| a != b) {
            failure_reasons.push(format!("modality tags mismatch at token {idx} (native={a}, ref={b})"));
        } else {
            failure_reasons.push(format!("modality tags length mismatch (native={}, ref={}, expected_seq={expected_seq:?})", native_tags.len(), ref_tags.len()));
        }
    }

    let cos_ok = |v: f64| v.is_finite() && v >= cfg.min_cosine;
    let abs_ok = |v: f32| cfg.max_abs_diff.is_none_or(|tol| v.is_finite() && v <= tol);
    let all_finite = metrics.native_nonfinite_count == 0 && metrics.ref_nonfinite_count == 0;
    let overall_cos_failed = metrics.compared_elements > 0 && all_finite && !cos_ok(metrics.cosine_similarity);
    if overall_cos_failed { failure_reasons.push(format!("cosine_similarity {:.6} < min_cosine {:.6}", metrics.cosine_similarity, cfg.min_cosine)); }
    let overall_abs_failed = metrics.compared_elements > 0 && all_finite && !abs_ok(metrics.max_abs_diff);
    if overall_abs_failed && let Some(tol) = cfg.max_abs_diff { failure_reasons.push(format!("max_abs_diff {:.6} > allowed {tol:.6}", metrics.max_abs_diff)); }

    let (mut per_layer, mut first_failing_layer, mut first_failing_token) = (Vec::new(), None, None);
    if metrics.shape_match && metrics.element_count_match && cfg.num_layers > 0
        && let Some((seq_len, hidden_dim)) = logical_2d_shape(&metrics.native_shape)
        && seq_len > 0 && hidden_dim > 0
    {
        if !hidden_dim.is_multiple_of(cfg.num_layers) {
            failure_reasons.push(format!("hidden_dim {hidden_dim} is not divisible by num_layers {}", cfg.num_layers));
        } else {
            let (layer_dim, a, b) = (hidden_dim / cfg.num_layers, native_out.to_f32_vec(), ref_out.to_f32_vec());
            for layer_index in 0..cfg.num_layers {
                let d0 = layer_index * layer_dim;
                let (cos, max_abs, mean_abs, nonfinite) = slice_diff_stats(&a, &b, hidden_dim, 0..seq_len, d0..(d0 + layer_dim));
                let passed = nonfinite == 0 && cos_ok(cos) && abs_ok(max_abs);
                if !passed && first_failing_layer.is_none() { first_failing_layer = Some(layer_index); }
                per_layer.push(TeLayerParityMetrics { layer_index, cosine_similarity: cos, max_abs_diff: max_abs, mean_abs_diff: mean_abs, nonfinite_count: nonfinite, passed });
            }
            if let Some(fl) = first_failing_layer {
                let lm = &per_layer[fl];
                failure_reasons.push(format!("layer {fl} failed tolerance (cosine={:.6}, max_abs_diff={:.6}, nonfinite={})", lm.cosine_similarity, lm.max_abs_diff, lm.nonfinite_count));
            }
            if first_failing_layer.is_some() || overall_cos_failed || overall_abs_failed || !all_finite {
                let d0 = first_failing_layer.unwrap_or(0) * layer_dim;
                let (mut worst_tok, mut worst_cos, mut worst_abs) = (0usize, f64::INFINITY, -1.0_f32);
                for t in 0..seq_len {
                    let (cos, max_abs, _, nonfinite) = slice_diff_stats(&a, &b, hidden_dim, t..(t + 1), d0..(d0 + layer_dim));
                    if nonfinite > 0 || !cos_ok(cos) || !abs_ok(max_abs) {
                        first_failing_token = Some(t);
                        break;
                    }
                    if overall_abs_failed && max_abs > worst_abs { (worst_abs, worst_tok) = (max_abs, t); }
                    else if !overall_abs_failed && cos < worst_cos { (worst_cos, worst_tok) = (cos, t); }
                }
                first_failing_token = first_failing_token.or(Some(worst_tok));
            }
        }
    }

    TeParityQualification {
        passed: failure_reasons.is_empty(), metrics, tags_match, num_layers: cfg.num_layers,
        first_failing_layer, first_failing_token, per_layer, failure_reasons,
    }
}

// ============================================================================
// 5. Deterministic Unit Tests (`cr-418`)
// ============================================================================

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::path::Path;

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
    fn eligibility_enforces_cuda_macos_and_arch_gates() {
        use NativeTeUnavailableReason as R;
        let dir = tempfile::tempdir().unwrap();
        let src = |name: &str, arch: &str| {
            let path = dir.path().join(format!("{name}.gguf"));
            write_minimal_gguf_header(&path, arch);
            ResolvedNativeTeSource::GgufFile { path, fingerprint: format!("fp-{name}") }
        };
        let qwen3_src = src("qwen3", "qwen3");
        let qwen4_src = src("qwen4", "qwen4exp");
        let unknown_src = src("gemma3", "gemma3");
        let reason = |e: NativeTeEligibility| match e {
            NativeTeEligibility::Unavailable { reason, .. } => Some(reason),
            NativeTeEligibility::Eligible { .. } => None,
        };

        // 1. CUDA + ggml ops + explicitly parity-qualified Qwen3 is eligible, as is macOS Metal.
        let eligible = NativeTeEligibility::Eligible { arch: QwenArch::Qwen3, source: NativeTeSourceKind::GgufFile };
        assert_eq!(evaluate_native_te_eligibility_with_qualified(true, false, true, true, Some(&qwen3_src), &[QwenArch::Qwen3]), eligible);
        assert_eq!(evaluate_native_te_eligibility_with_qualified(true, true, true, true, Some(&qwen3_src), &[QwenArch::Qwen3]), eligible);

        // 2. Production allowlist, missing ggml ops, non-GPU engines and missing sources are unavailable.
        assert_eq!(reason(evaluate_native_te_eligibility_with_env(true, true, true, true, Some(&qwen3_src))), Some(R::ParityUnverified));
        assert_eq!(reason(evaluate_native_te_eligibility_with_env(true, true, true, false, Some(&qwen3_src))), Some(R::CudaGgmlOpsUnavailable));
        assert_eq!(reason(evaluate_native_te_eligibility_with_env(true, true, false, true, Some(&qwen3_src))), Some(R::NonCudaBackend));
        assert_eq!(reason(evaluate_native_te_eligibility_with_env(true, false, false, true, Some(&qwen3_src))), Some(R::NonCudaBackend));
        assert_eq!(reason(evaluate_native_te_eligibility_with_env(true, false, true, false, Some(&qwen3_src))), Some(R::CudaGgmlOpsUnavailable));
        assert_eq!(reason(evaluate_native_te_eligibility_with_env(true, false, true, true, None)), Some(R::MissingCheckpointSource));

        // 3. Unqualified (`qwen4exp`) and unsupported (`gemma3`) architectures are unavailable.
        assert_eq!(reason(evaluate_native_te_eligibility_with_env(true, false, true, true, Some(&qwen4_src))), Some(R::UnsupportedArchitecture));
        assert_eq!(reason(evaluate_native_te_eligibility_with_env(true, false, true, true, Some(&unknown_src))), Some(R::UnsupportedCheckpointFormat));

        // 4. All 6 candidate architecture families are recognized; non-candidates stay rejected.
        for arch in [QwenArch::Qwen3, QwenArch::Qwen25Vl, QwenArch::Qwen3Vl, QwenArch::Qwen35, QwenArch::Mistral3, QwenArch::Gemma4] {
            assert!(is_native_te_candidate_arch(arch), "{arch:?} must be a candidate");
        }
        assert!(!is_native_te_candidate_arch(QwenArch::Qwen4Exp));
        assert!(!is_native_te_candidate_arch(QwenArch::Qwen35Moe));

        // 5. A binding no native encoder serves is refused at Load with the typed error.
        let binding = TeBinding { snapshot: dir.path().join("qwen3.gguf"), ..TeBinding::default() };
        assert_eq!(check_te_binding_servable(&binding, &[]), Err(LlmUnavailable));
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
            let res = evaluate_native_te_eligibility_with_env(true, false, true, true, Some(&src));
            assert!(
                matches!(
                    res,
                    NativeTeEligibility::Unavailable {
                        reason: NativeTeUnavailableReason::ParityUnverified,
                        ..
                    }
                ),
                "expected ParityUnverified for {expected_arch:?}, got {res:?}"
            );
        }
    }

    #[test]
    fn hybrid_text_encoder_dispatches_natively_with_zero_ipc_and_normalizes_2d_outputs() {
        let (engine, native_svc) = tiny_native_service(QwenArch::Qwen3, 101);
        let d = native_svc.model().config.hidden_size;

        let hybrid = NativeTeAdapter::new(Arc::clone(&engine), TeBinding::default(), None, &[], "FLUX.2-Klein")
            .with_test_native_service(Arc::clone(&native_svc));

        assert!(hybrid.eligibility().is_eligible());
        assert!(!hybrid.is_disjoint_from_device(engine.device_ordinal()));

        // 1. BF16 default request -> 2D `[S, 2*D]` BF16 bytes
        let req_bf16 = TextEncodeRequest::new("red fox over snowy ridge", 64)
            .with_layer_indices(vec![0, -1])
            .with_expected_hidden_dim(2 * d);
        let out_bf16 = hybrid.encode(&req_bf16).unwrap();
        assert_eq!(out_bf16.shape, vec![5, 2 * d]);
        assert!(out_bf16.hidden_states_bf16.is_some());
        assert_eq!(out_bf16.to_bf16_bytes().len(), 5 * 2 * d * 2);
        assert_eq!(hybrid.native_dispatch_count(), 1);

        // 2. FP32 request (Fibo 2.0 pattern) -> 2D `[S, 2*D]` FP32 vec
        let req_f32 = TextEncodeRequest::new("red fox over snowy ridge", 64)
            .with_layer_indices(vec![0, 2])
            .with_dtype("f32");
        let out_f32 = hybrid.encode(&req_f32).unwrap();
        assert_eq!(out_f32.shape, vec![5, 2 * d]);
        assert!(out_f32.hidden_states_bf16.is_none());
        assert_eq!(out_f32.hidden_states.len(), 5 * 2 * d);
        assert_eq!(hybrid.native_dispatch_count(), 2);

        // 3. Batch CFG encode executes natively on the same cached TE
        let batch = hybrid.encode_batch(&[req_bf16.clone(), req_f32]).unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(hybrid.native_dispatch_count(), 4);

        // 4. Text-only `encode_with_tags` emits all `1u8` text tags natively!
        let (tagged_out, tags) = hybrid.encode_with_tags(&req_bf16).unwrap();
        assert_eq!(tags, vec![1u8; tagged_out.token_count]);
        assert_eq!(hybrid.native_dispatch_count(), 5);
    }

    #[test]
    fn unservable_requests_fail_with_llm_unavailable() {
        let (engine, native_svc) = tiny_native_service(QwenArch::Qwen3, 202);
        let d = native_svc.model().config.hidden_size;

        // 1. Multimodal request on text-only Qwen3 (`vision == None`) has no native path.
        let adapter = NativeTeAdapter::new(Arc::clone(&engine), TeBinding::default(), None, &[], "Qwen-Image-2")
            .with_test_native_service(Arc::clone(&native_svc));
        let img = TextEncodeRgbImage::new(4, 4, vec![64u8; 4 * 4 * 3], None);
        let mm_req = TextEncodeRequest::new("Picture 1: <__media__> edit", 64).with_images(vec![img]);
        assert!(matches!(adapter.encode(&mm_req), Err(ModelError::LlmUnavailable(LlmUnavailable))));
        assert_eq!(adapter.native_dispatch_count(), 0);

        // 2. A CPU engine is never eligible: every entry point fails with the typed error.
        let cpu = NativeTeAdapter::new(Arc::clone(&engine), TeBinding::default(), None, &[], "Anima-CPU");
        assert!(!cpu.eligibility().is_eligible());
        let req = TextEncodeRequest::new("hello", 16).with_expected_hidden_dim(d);
        assert!(matches!(cpu.encode(&req), Err(ModelError::LlmUnavailable(_))));
        assert!(matches!(cpu.encode_with_tags(&req), Err(ModelError::LlmUnavailable(_))));
        assert!(matches!(cpu.encode_batch(&[req.clone(), req.clone().with_drop_idx(1)]), Err(ModelError::LlmUnavailable(_))));
        assert_eq!(cpu.native_dispatch_count(), 0);

        // 3. An explicit empty-prompt zeros request is the model's own semantics, not a substitute.
        let mut empty = TextEncodeRequest::new("", 16).with_expected_hidden_dim(d);
        empty.empty_prompt_zeros = true;
        assert_eq!(cpu.encode(&empty).unwrap().shape, vec![1, d]);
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

    struct HybridMultimodalTokenizer;

    impl qwen_lm::PromptTokenizer for HybridMultimodalTokenizer {
        fn tokenize(&self, text: &str, max_tokens: usize) -> strassen::Result<qwen_lm::TokenizedPrompt> {
            const SPECIALS: [(&str, u32); 3] =
                [("<|vision_start|>", 50), ("<|vision_end|>", 51), ("<|image_pad|>", 55)];
            let (mut ids, mut rest) = (Vec::new(), text);
            while !rest.is_empty() {
                if let Some((tok, id)) = SPECIALS.iter().find(|&&(s, _)| rest.starts_with(s)) {
                    ids.push(*id);
                    rest = &rest[tok.len()..];
                } else {
                    let next = SPECIALS.iter().filter_map(|&(s, _)| rest.find(s)).min().unwrap_or(rest.len());
                    for w in rest[..next].split_whitespace() {
                        ids.push(1 + (w.bytes().fold(0usize, |a, b| a + usize::from(b)) % 40) as u32);
                    }
                    rest = &rest[next..];
                }
            }
            if ids.is_empty() { ids.push(1); }
            if max_tokens > 0 { ids.truncate(max_tokens); }
            let len = ids.len();
            Ok(qwen_lm::TokenizedPrompt { input_ids: ids, attention_mask: vec![1u8; len] })
        }

        fn token_to_id(&self, token: &str) -> Option<u32> {
            match token { "<|vision_start|>" => Some(50), "<|vision_end|>" => Some(51), "<|image_pad|>" => Some(55), _ => None }
        }
    }

    fn tiny_multimodal_qwen3vl_service(seed: u64) -> (Arc<Engine>, Arc<NativeTextEncoderService>) {
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen3Vl);
        let model = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, seed)
            .pinned_group("hybrid_te_mm_test", |g| QwenLmModel::load(cfg, g))
            .unwrap()
            .into_inner();
        let svc = NativeTextEncoderService::new(
            Arc::clone(&engine), Arc::new(model), Arc::new(HybridMultimodalTokenizer),
            NativeTextEncoderConfig { chat_template: ChatTemplateMode::Raw, include_pooled_last_token: false, ..NativeTextEncoderConfig::default() },
        );
        (engine, Arc::new(svc))
    }

    #[test]
    fn hybrid_encode_with_tags_dispatches_multimodal_natively_when_vision_available() {
        let (engine, mm_svc) = tiny_multimodal_qwen3vl_service(404);
        assert!(mm_svc.can_execute_multimodal_natively());
        let hybrid = NativeTeAdapter::new(Arc::clone(&engine), TeBinding::default(), None, &[], "MiniMax-H3")
            .with_test_native_service(mm_svc);

        let img = TextEncodeRgbImage::new(4, 4, vec![96u8; 4 * 4 * 3], None);
        let req = TextEncodeRequest::new("Picture 1: <__media__> describe", 64)
            .with_images(vec![img])
            .with_return_image_pad_mask(true);

        let (out, tags) = hybrid.encode_with_tags(&req).unwrap();
        assert_eq!((out.token_count, tags.as_slice()), (6, &[1, 1, 0, 0, 0, 1][..]));
        assert_eq!(hybrid.native_dispatch_count(), 1);

        let mut stages = Vec::new();
        let (sliced_out, sliced_tags) = hybrid
            .encode_with_tags_and_stage(&req.clone().with_drop_idx(2), &mut |s| stages.push(s.to_owned()))
            .unwrap();
        assert_eq!((sliced_out.token_count, sliced_tags.as_slice()), (4, &[0, 0, 0, 1][..]));
        assert_eq!(stages, vec!["encoding prompt"]);
        assert_eq!(hybrid.native_dispatch_count(), 2);

        // Text-only Qwen3 (`can_execute_multimodal_natively() == false`) fails with the typed error.
        let (cpu_engine, text_only_svc) = tiny_native_service(QwenArch::Qwen3, 405);
        assert!(!text_only_svc.can_execute_multimodal_natively());
        let text_hybrid = NativeTeAdapter::new(cpu_engine, TeBinding::default(), None, &[], "Qwen3")
            .with_test_native_service(text_only_svc);
        assert!(matches!(text_hybrid.encode_with_tags(&req), Err(ModelError::LlmUnavailable(_))));
        assert_eq!(text_hybrid.native_dispatch_count(), 0);
    }

    #[test]
    fn hybrid_try_encode_native_hits_stage_memo_without_reinvoking_encoder() {
        use crate::stage_memo::{StageMemoCache, StageMemoClient, StageMemoHandle};

        let (engine, mm_svc) = tiny_multimodal_qwen3vl_service(505);
        let memo_client = Arc::new(StageMemoClient::tier0_only(StageMemoCache::new(), "native-te:cpu:test"));
        let binding = TeBinding {
            snapshot: PathBuf::from("sha256:native-te-memo-test"),
            stage_memo: StageMemoHandle(Some(memo_client)),
            ..TeBinding::default()
        };
        let hybrid = NativeTeAdapter::new(engine, binding, None, &[], "NativeTeMemo")
            .with_test_native_service(mm_svc);

        // 1. Standard BF16 `encode()`: 2nd identical call hits stage_memo without re-invoking encoder.
        let req_bf16 = TextEncodeRequest::new("red fox snow", 64).with_layer_indices(vec![0, 2]);
        let first = hybrid.encode(&req_bf16).unwrap();
        let second = hybrid.encode(&req_bf16).unwrap();
        assert_eq!(second, first);
        assert_eq!((hybrid.native_dispatch_count(), hybrid.memo_hit_count()), (1, 1));

        // 2. Identical `encode_with_tags()` reuses the exact same BF16 stage_memo entry.
        let (tagged_hit, tags) = hybrid.encode_with_tags(&req_bf16).unwrap();
        assert_eq!(tagged_hit, first);
        assert_eq!(tags, vec![1u8; first.token_count]);
        assert_eq!((hybrid.native_dispatch_count(), hybrid.memo_hit_count()), (1, 2));

        // 3. Multimodal `encode_with_tags()` caches both hidden states AND modality tags.
        let img = TextEncodeRgbImage::new(4, 4, vec![128u8; 4 * 4 * 3], None);
        let mm_req = TextEncodeRequest::new("Picture 1: <__media__> describe", 64)
            .with_images(vec![img])
            .with_return_image_pad_mask(true);
        let (mm_first, mm_tags_first) = hybrid.encode_with_tags(&mm_req).unwrap();
        let (mm_second, mm_tags_second) = hybrid.encode_with_tags(&mm_req).unwrap();
        assert_eq!((mm_second, mm_tags_second.as_slice()), (mm_first, &[1, 1, 0, 0, 0, 1][..]));
        assert_eq!(mm_tags_first, mm_tags_second);
        assert_eq!((hybrid.native_dispatch_count(), hybrid.memo_hit_count()), (2, 3));

        // 4. F32 `encode()` and `encode_batch()` also hit stage_memo cleanly.
        let req_f32 = TextEncodeRequest::new("blue whale ocean", 64).with_layer_indices(vec![0, 2]).with_dtype("f32");
        let f32_first = hybrid.encode(&req_f32).unwrap();
        assert_eq!(hybrid.encode(&req_f32).unwrap(), f32_first);
        assert_eq!((hybrid.native_dispatch_count(), hybrid.memo_hit_count()), (3, 4));
        assert_eq!(hybrid.encode_batch(&[req_bf16, req_f32]).unwrap(), vec![first, f32_first]);
        assert_eq!((hybrid.native_dispatch_count(), hybrid.memo_hit_count()), (3, 6));
    }

    #[test]
    fn te_parity_qualify_rejects_truncation_swapped_tag_flipped_image_mask_nonfinite_and_empty() {
        let cfg = TeParityQualifyConfig::default();
        let base_a = TextEncodeOutput::from_f32(vec![1.0, 2.0, 3.0, 4.0], 2, 2);
        let mut base_b = TextEncodeOutput::from_f32(vec![1.0, 2.0, 3.0, 4.0], 2, 2);
        base_b.attention_mask = Some(vec![1, 1]);
        let ok = te_parity_qualify(&base_a, &[1, 1], &base_b, &[1, 1], &cfg);
        assert!(ok.passed && ok.first_failing_layer.is_none() && ok.first_failing_token.is_none());
        assert!(ok.metrics.element_count_match && ok.metrics.attention_mask_match && ok.metrics.image_pad_mask_match);

        // (a) One-element truncation (FP32 and odd-byte BF16) MUST fail qualification.
        let mut truncated = base_a.clone();
        truncated.hidden_states.pop();
        let trunc_res = te_parity_qualify(&base_a, &[1, 1], &truncated, &[1, 1], &cfg);
        assert!(!trunc_res.passed && trunc_res.metrics.shape_match && !trunc_res.metrics.element_count_match);
        assert_eq!((trunc_res.metrics.native_elements, trunc_res.metrics.ref_elements), (4, 3));
        assert!(!te_parity_qualify(&TextEncodeOutput::from_bf16(vec![0u8; 8], 2, 2), &[1, 1], &TextEncodeOutput::from_bf16(vec![0u8; 7], 2, 2), &[1, 1], &cfg).passed);

        // (b) Swapped modality tag MUST fail qualification.
        let tag_res = te_parity_qualify(&base_a, &[1, 0], &base_b, &[0, 1], &cfg);
        assert!(!tag_res.passed && !tag_res.tags_match && tag_res.failure_reasons.iter().any(|r| r.contains("modality tags mismatch")));

        // (c) Flipped `image_pad_mask` bit (or `Some` vs `None`) MUST fail qualification.
        let (mut img_a, mut img_b) = (base_a.clone(), base_a.clone());
        img_a.image_pad_mask = Some(vec![false, true]);
        img_b.image_pad_mask = Some(vec![false, false]);
        let img_res = te_parity_qualify(&img_a, &[1, 0], &img_b, &[1, 0], &cfg);
        assert!(!img_res.passed && img_res.metrics.attention_mask_match && !img_res.metrics.image_pad_mask_match && !img_res.metrics.mask_match);
        assert!(!te_parity_qualify(&img_a, &[1, 0], &base_a, &[1, 0], &cfg).passed);

        // (d) Single NaN / Inf MUST fail qualification; empty buffers MUST fail and never score 1.0.
        let nan_res = te_parity_qualify(&TextEncodeOutput::from_f32(vec![1.0, 2.0, f32::NAN, 4.0], 2, 2), &[1, 1], &base_a, &[1, 1], &cfg);
        assert!(!nan_res.passed && (nan_res.metrics.native_nonfinite_count, nan_res.metrics.ref_nonfinite_count) == (1, 0));
        assert_eq!((nan_res.metrics.cosine_similarity, nan_res.first_failing_layer, nan_res.first_failing_token), (0.0, Some(0), Some(1)));
        let inf_res = te_parity_qualify(&base_a, &[1, 1], &TextEncodeOutput::from_f32(vec![1.0, f32::INFINITY, 3.0, 4.0], 2, 2), &[1, 1], &cfg);
        assert!(!inf_res.passed && (inf_res.metrics.native_nonfinite_count, inf_res.metrics.ref_nonfinite_count) == (0, 1));
        assert_eq!((inf_res.first_failing_layer, inf_res.first_failing_token), (Some(0), Some(0)));
        let empty_res = te_parity_qualify(&TextEncodeOutput::from_f32(Vec::new(), 0, 4), &[], &TextEncodeOutput::from_f32(Vec::new(), 0, 4), &[], &cfg);
        assert!(!empty_res.passed && empty_res.metrics.compared_elements == 0 && empty_res.metrics.cosine_similarity == 0.0);

        // Per-layer + per-token localization (3 tokens x 2 concatenated layers, divergence at L1 T2).
        let ref_vals = vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0, 6.0, 5.0, 6.0];
        let mut nat_vals = ref_vals.clone();
        nat_vals[2 * 4 + 2] = -5.0;
        let loc_cfg = TeParityQualifyConfig { min_cosine: 0.9995, max_abs_diff: Some(0.01), num_layers: 2 };
        let loc = te_parity_qualify(&TextEncodeOutput::from_f32(nat_vals, 3, 4), &[1, 1, 1], &TextEncodeOutput::from_f32(ref_vals, 3, 4), &[1, 1, 1], &loc_cfg);
        assert!(!loc.passed && loc.per_layer.len() == 2 && loc.per_layer[0].passed && !loc.per_layer[1].passed);
        assert_eq!((loc.first_failing_layer, loc.first_failing_token), (Some(1), Some(2)));
    }

    #[test]
    fn hybrid_adapter_cold_warm_and_changed_reference_cache_behavior() {
        use crate::stage_memo::{StageMemoCache, StageMemoClient, StageMemoHandle};
        use strassen_model::TextEncodeRefMedia;

        let (engine, mm_svc) = tiny_multimodal_qwen3vl_service(606);
        let memo_client = Arc::new(StageMemoClient::tier0_only(StageMemoCache::new(), "native-te:ref-miss:test"));
        let cached = TeBinding {
            snapshot: PathBuf::from("sha256:native-te-ref-miss-test"),
            stage_memo: StageMemoHandle(Some(memo_client)),
            ..TeBinding::default()
        };
        let hybrid = NativeTeAdapter::new(Arc::clone(&engine), cached, None, &[], "RefMemoTest")
            .with_test_native_service(Arc::clone(&mm_svc));

        let mut req_a = TextEncodeRequest::new("edit subject", 64).with_return_image_pad_mask(true);
        req_a.qwen3vl_mode = Some("minimax_h3_image".into());
        req_a.references = vec![TextEncodeRefMedia::Image(TextEncodeRgbImage::new(4, 4, vec![32u8; 48], None))];
        let mut req_b = req_a.clone();
        req_b.references = vec![TextEncodeRefMedia::Image(TextEncodeRgbImage::new(4, 4, vec![224u8; 48], None))];

        // Cold -> warm hit -> changed reference cache miss -> warm hit on changed ref.
        let (cold_out, cold_tags) = hybrid.encode_with_tags(&req_a).unwrap();
        assert_eq!((hybrid.native_dispatch_count(), hybrid.memo_hit_count()), (1, 0));
        assert_eq!(hybrid.encode_with_tags(&req_a).unwrap(), (cold_out.clone(), cold_tags.clone()));
        assert_eq!((hybrid.native_dispatch_count(), hybrid.memo_hit_count()), (1, 1));
        let (changed_out, changed_tags) = hybrid.encode_with_tags(&req_b).unwrap();
        assert_eq!((hybrid.native_dispatch_count(), hybrid.memo_hit_count()), (2, 1));
        assert_eq!(changed_tags, cold_tags);
        assert_ne!(changed_out.to_bf16_bytes(), cold_out.to_bf16_bytes());
        assert_eq!(hybrid.encode_with_tags(&req_b).unwrap(), (changed_out, changed_tags));
        assert_eq!((hybrid.native_dispatch_count(), hybrid.memo_hit_count()), (2, 2));

        // Uncached adapter (`stage_memo: None`) always dispatches natively with 0 memo hits.
        let uncached = NativeTeAdapter::new(engine, TeBinding::default(), None, &[], "Uncached")
            .with_test_native_service(mm_svc);
        let _ = (uncached.encode_with_tags(&req_a).unwrap(), uncached.encode_with_tags(&req_a).unwrap());
        assert_eq!((uncached.native_dispatch_count(), uncached.memo_hit_count()), (2, 0));
    }
}
