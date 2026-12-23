//! Native in-process Strassen diffusion text encoders backed by [`strassen_model::LlmArchRegistry`]
//! (`qwen3`, `qwen3_vl`, `qwen3_5` via `qwen-lm`) executing inside the worker's existing `Engine` /
//! `varena::GpuMemoryManager` (`cr-445`, `cr-470`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-llama` dependency:
//! - **Real-GPU-qualified allowlist**: [`NATIVE_TE_QUALIFIED_ARCHES`] enables `Qwen3`, `Qwen3Vl`,
//!   and `Qwen35` on CUDA (`FLUX.3 Klein`, `Qwen-Image 2.1`, `MiniMax-H3`, `Anima`, `MOSS-Image`,
//!   `Krea-2`, `P-H3-Image`) while failing closed with [`LlmUnavailable`] for unsupported
//!   architectures/encodings (`Gemma4`, `Mistral3`, `Qwen25Vl`, `Qwen4`, MoE, non-CUDA).
//! - **VRAM single-authority**: native TE weights run on `primary_engine` via `AuthorSession` +
//!   `LiveExecBackend` inside `varena`, evicting idle DiT weights before TE if VRAM is tight and
//!   releasing ephemeral (and, when VRAM headroom is tight, pinned) TE buffers before DiT starts.

#![forbid(unsafe_code)]

use std::future::Future;
use std::path::PathBuf;
use std::pin::pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;

use cozy_plugin_spec::LlmUnavailable;
use strassen::Error;
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{
    ArtifactStore, AuthorError, AuthorSession, CheckpointWeightStore, HostTensor, LayerPack, Media,
    OperationId, Overflow, RationalFps, RequestSpec, Tap, Taps, TextEncode, TokenKind, VideoSpec,
};
use strassen::author::session::EncoderParent;
use strassen::ctx::StepCtx;
use strassen::diffusion::f32_to_bf16_bits;
use strassen::engine::Engine;
use strassen::exec::{HardwareBudget, LiveBackendConfig, LiveExecBackend, PinnedDmaConfig};
use strassen::nn::has_ggml_ops;
use strassen::prelude::{DType, TensorDesc};
use strassen_model::native_llm::{
    compact_arch_tag, LlmArchProbe, MountedNativeLlm, cozytensors_uses_ggml_encoding, find_sibling_mmproj_gguf,
    inspect_cozytensors_te_arch, inspect_gguf_te_arch, mount_cozytensors_llm_into_store,
    mount_gguf_llm_into_store,
};
use strassen_model::{
    ModelError, TextEncodeOutput, TextEncodeRefMedia, TextEncodeRequest, TextEncoderService,
};
use tensorfs::store::Checkpoint;

use crate::stage_memo::{
    ExtractedHiddenStates, ExtractedHiddenStatesF32, StageMemoHandle, StageMemoPendingStore,
    check_memo_hidden_dim, check_memo_hidden_dim_f32,
};

/// Canonical Qwen-Image 2.1 Qwen3-VL system prompt prefix dropped via dynamic `drop_idx`.
pub const QWEN_IMAGE_2_SYS_PREFIX: &str =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

/// Default multimodal media placeholder marker (`mtmd` / Qwen-Image-2 / MiniMax-H3 / Krea-2).
const DEFAULT_MEDIA_MARKER: &str = "<__media__>";

/// Logical weight slot name inside the TE's dedicated [`CheckpointWeightStore`].
const TE_SLOT_NAME: &str = "text_encoder";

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

struct ThreadWake(Thread);

impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::park(),
        }
    }
}

// ============================================================================
// 1. Native TE Eligibility (`NativeTeEligibility`)
// ============================================================================

/// Runtime eligibility policy only. Architecture tags and weight formats are resolved by the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedTeArch {
    Qwen3, Qwen25Vl, Qwen3Vl, Qwen35, Qwen4Exp, Gemma4, Mistral3, Other(&'static str),
}

impl DetectedTeArch {
    fn registered(id: &'static str) -> Self {
        match id {
            "qwen3" => Self::Qwen3,
            "qwen3_vl" => Self::Qwen3Vl,
            "qwen3_5" => Self::Qwen35,
            "qwen4" => Self::Qwen4Exp,
            _ => Self::Other(id),
        }
    }

    fn from_probe(probe: LlmArchProbe) -> strassen::Result<Self> {
        match probe {
            LlmArchProbe::Registered(id) => Ok(Self::registered(id)),
            LlmArchProbe::Unregistered(tag) => match compact_arch_tag(&tag).as_str() {
                "qwen25vl" | "qwen25vltext" | "qwen25vlforconditionalgeneration" => Ok(Self::Qwen25Vl),
                "mistral3" | "ministral3" | "mistral3model" => Ok(Self::Mistral3),
                "gemma4" | "gemma4unified" | "gemma4forcausallm" | "gemma4forconditionalgeneration" => Ok(Self::Gemma4),
                _ => Err(Error::Unsupported(format!("unregistered text encoder architecture {tag:?}"))),
            },
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen3 => "qwen3",
            Self::Qwen25Vl => "qwen25vl",
            Self::Qwen3Vl => "qwen3vl",
            Self::Qwen35 => "qwen35",
            Self::Qwen4Exp => "qwen4exp",
            Self::Gemma4 => "gemma4",
            Self::Mistral3 => "mistral3",
            Self::Other(id) => id,
        }
    }
}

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
    /// Eligible for in-process `strassen-llm` execution inside `varena`.
    Eligible {
        arch: DetectedTeArch,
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

/// Architectures that have passed real-GPU `cr-445` qualification (`#5408` Qwen3, `#5410`
/// Qwen3-VL & Qwen3.5) and are enabled for production native TE dispatch inside `varena`.
pub const NATIVE_TE_QUALIFIED_ARCHES: &[DetectedTeArch] = &[
    DetectedTeArch::Qwen3,
    DetectedTeArch::Qwen3Vl,
    DetectedTeArch::Qwen35,
];

/// Whether `arch` is a candidate diffusion text-encoder family:
/// `Qwen3` (Anima, FLUX.2 Klein), `Qwen25Vl` (Kandinsky-6, Hy-Nomas), `Qwen3Vl` (FLUX.3-Klein,
/// Qwen-Image-2, Krea-2, Fibo-2, Ideogram-4.6, MiniMax-H3 / Image / P-H3), `Qwen35` (MOSS-Image),
/// `Mistral3` (FLUX.2 Dev), and `Gemma4` (LTX-2.5).
#[inline]
pub const fn is_native_te_candidate_arch(arch: DetectedTeArch) -> bool {
    matches!(
        arch,
        DetectedTeArch::Qwen3
            | DetectedTeArch::Qwen25Vl
            | DetectedTeArch::Qwen3Vl
            | DetectedTeArch::Qwen35
            | DetectedTeArch::Mistral3
            | DetectedTeArch::Gemma4
    )
}

/// Whether `arch` is parity-qualified for production native TE dispatch (`Qwen3`, `Qwen3Vl`,
/// `Qwen35`; `Gemma4`/`Mistral3`/`Qwen25Vl` stay gated off until real-GPU parity lands).
#[inline]
pub fn is_native_te_arch_eligible(arch: DetectedTeArch) -> bool {
    NATIVE_TE_QUALIFIED_ARCHES.contains(&arch)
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

    /// True if executing this source requires CUDA `ggml` ops (`Q8_0`/`Q4_K`).
    pub fn requires_ggml_ops(&self) -> bool {
        match self {
            Self::Cozytensors {
                checkpoint,
                component,
                ..
            } => cozytensors_uses_ggml_encoding(checkpoint, component.as_deref()),
            Self::GgufFile { .. } => true,
        }
    }

    /// Lightweight metadata-only architecture probe (zero weight reads / zero GPU allocations).
    pub fn inspect_arch(&self) -> strassen::Result<DetectedTeArch> {
        crate::ensure_builtin_llm_architectures_registered();
        match self {
            Self::Cozytensors {
                checkpoint,
                component,
                ..
            } => inspect_cozytensors_te_arch(checkpoint, component.as_deref()),
            Self::GgufFile { path, .. } => inspect_gguf_te_arch(path),
        }.and_then(DetectedTeArch::from_probe)
    }

    /// Load a live [`StrassenNativeTeService`] inside `engine`'s `varena` budget.
    pub fn load_service(
        &self,
        engine: Arc<Engine>,
        vram_cap_bytes: Option<u64>,
    ) -> strassen::Result<StrassenNativeTeService> {
        StrassenNativeTeService::from_source(engine, self, vram_cap_bytes)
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
                c.tensors.iter().any(|t| {
                    matches!(
                        t.key.as_str(),
                        "token_embd.weight"
                            | "model.embed_tokens.weight"
                            | "model.language_model.embed_tokens.weight"
                            | "language_model.model.embed_tokens.weight"
                    )
                })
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
    evaluate_native_te_eligibility_with_env(
        cfg!(feature = "cuda"),
        cfg!(target_os = "macos"),
        engine.is_cuda(),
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
    qualified_arches: &[DetectedTeArch],
) -> NativeTeEligibility {
    use NativeTeUnavailableReason as R;
    let unavailable = |reason, detail: String| NativeTeEligibility::Unavailable { reason, detail };
    if is_macos || !cuda_feature_compiled || !engine_is_cuda {
        return unavailable(
            R::NonCudaBackend,
            "native strassen-llm text encoders require a CUDA engine".into(),
        );
    }
    let Some(source) = resolved_source else {
        return unavailable(
            R::MissingCheckpointSource,
            "no local TensorFS checkpoint or GGUF text-encoder source resolved".into(),
        );
    };
    if source.requires_ggml_ops() && !cuda_ggml_ops_available {
        return unavailable(
            R::CudaGgmlOpsUnavailable,
            "CUDA ggml-cuda kernel ops unavailable in active Strassen sidecar".into(),
        );
    }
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
                "architecture `{}` native TE gated off pending real-GPU per-layer parity verification (cr-445)",
                arch.as_str()
            ),
        ),
        Ok(arch) => unavailable(
            R::UnsupportedArchitecture,
            format!(
                "architecture `{}` is not supported as a native text encoder",
                arch.as_str()
            ),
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
    let gpu_build = cfg!(feature = "cuda");
    let source = resolve_native_te_source(binding, bound_checkpoints);
    match evaluate_native_te_eligibility_with_env(
        gpu_build,
        cfg!(target_os = "macos"),
        gpu_build,
        true,
        source.as_ref(),
    ) {
        NativeTeEligibility::Eligible { .. } => Ok(()),
        NativeTeEligibility::Unavailable { reason, detail } => {
            tracing::warn!(
                ?reason,
                %detail,
                snapshot = %binding.snapshot.display(),
                "{}",
                LlmUnavailable
            );
            Err(LlmUnavailable)
        }
    }
}

/// Probe whether `engine` has live CUDA `ggml` ops loaded.
pub fn probe_engine_has_ggml_ops(engine: &Arc<Engine>) -> bool {
    if !engine.is_cuda() {
        return false;
    }
    StepCtx::with_engine(Arc::clone(engine), 64 * 1024)
        .map(|ctx| has_ggml_ops(&ctx))
        .unwrap_or(false)
}

// ============================================================================
// 2. Native `strassen-llm` Service (`StrassenNativeTeService`) & Warm Cache
// ============================================================================

/// Whether a native TE is large enough relative to GPU VRAM (or under a VRAM cap) that
/// `post_encode_vram_hygiene` will immediately unpin its weights after a single forward pass.
/// For these 1-step encoders, pinning 26+ GiB in VRAM gains zero reuse while evicting warm
/// DiT/VAE weights; instead they stream via `FullDoubleBuffered` (~2.6–4 GiB working set) from
/// page cache via parallel `PinnedDmaRing`.
#[inline]
fn is_streaming_large_te(approx_weight_bytes: u64, total_vram: u64, vram_cap_bytes: Option<u64>) -> bool {
    vram_cap_bytes.is_some() || (total_vram > 0 && approx_weight_bytes > total_vram / 5)
}

/// Stateless-per-request in-process text encoder powered by registered [`strassen_model::LlmArchSpec`]s
/// (`qwen3`, `qwen3_vl`, `qwen3_5`) executing inside `engine`'s `varena` pool via [`AuthorSession`] +
/// [`LiveExecBackend`] (`cr-445`, `cr-470`).
///
/// Field drop order is safety-critical: `_reclaim_guard` unregisters first, `session` drops next
/// so all `DeviceBuf`s release while the CUDA context is live, and `engine` drops last.
pub struct StrassenNativeTeService {
    #[cfg(feature = "cuda")]
    _reclaim_guard: Option<varena::HookGuard>,
    session: Arc<Mutex<AuthorSession>>,
    mounted: MountedNativeLlm,
    store: Arc<CheckpointWeightStore>,
    vram_cap_bytes: Option<u64>,
    engine: Arc<Engine>,
}

impl std::fmt::Debug for StrassenNativeTeService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrassenNativeTeService")
            .field("mounted", &self.mounted)
            .field("vram_cap_bytes", &self.vram_cap_bytes)
            .finish()
    }
}

impl StrassenNativeTeService {
    /// Load a native [`StrassenNativeTeService`] from a resolved `.cozytensors` or `.gguf` source
    /// bound to `engine`'s `varena` memory pool.
    pub fn from_source(
        engine: Arc<Engine>,
        source: &ResolvedNativeTeSource,
        vram_cap_bytes: Option<u64>,
    ) -> strassen::Result<Self> {
        crate::ensure_builtin_llm_architectures_registered();
        let store = Arc::new(CheckpointWeightStore::new());
        let mounted = match source {
            ResolvedNativeTeSource::Cozytensors {
                checkpoint,
                component,
                ..
            } => mount_cozytensors_llm_into_store(
                &store,
                TE_SLOT_NAME,
                checkpoint,
                component.as_deref(),
                true,
            )?,
            ResolvedNativeTeSource::GgufFile { path, .. } => {
                let mmproj = find_sibling_mmproj_gguf(path);
                mount_gguf_llm_into_store(&store, TE_SLOT_NAME, path, mmproj.as_deref(), true)?
            }
        };
        Self::from_mounted(engine, store, mounted, vram_cap_bytes, true)
    }

    /// Construct directly from an already-mounted [`CheckpointWeightStore`] + [`MountedNativeLlm`].
    pub fn from_mounted(
        engine: Arc<Engine>,
        store: Arc<CheckpointWeightStore>,
        mounted: MountedNativeLlm,
        vram_cap_bytes: Option<u64>,
        require_cuda: bool,
    ) -> strassen::Result<Self> {
        // Variable-length text-encoder prefill uses one-shot sequence lengths; disabling CUDA
        // graphs avoids retaining per-seq-len graph mempool pages across prompts.
        let cfg = LiveBackendConfig {
            enable_cuda_graphs: false,
            oom_limit_bytes: vram_cap_bytes,
        };
        let mut backend = if require_cuda {
            LiveExecBackend::with_config_cuda(Arc::clone(&engine), cfg)
                .map_err(|e| Error::Unsupported(e.to_string()))?
        } else {
            LiveExecBackend::with_config(Arc::clone(&engine), cfg)
        };
        backend.set_pinned_dma_config(PinnedDmaConfig::default());
        let budget = strassen_model::author_host::build_engine_budget(&engine, vram_cap_bytes, 1)
            .map_err(|e| Error::Config(e.to_string()))?;
        let spec = RequestSpec::new(1, OperationId::new("strassen-llm", "native-te"), budget);
        let mut session = AuthorSession::with_backend(backend, spec);
        session.rebind_weights(Arc::clone(&store));
        let session = Arc::new(Mutex::new(session));

        // Register a `HookPriority::WarmCache` reclaim hook on `varena::GpuMemoryManager` so any
        // downstream DiT or VAE encountering VRAM pressure automatically evicts resident pinned
        // TE weights (`DeviceBuf`s in `varena::PersistentPool`) before `varena` can ever OOM.
        #[cfg(feature = "cuda")]
        let reclaim_guard = if engine.is_cuda() {
            let dev = engine.device_ordinal();
            varena::GpuMemoryManager::get(dev).map(|mgr| {
                let weak_sess = Arc::downgrade(&session);
                let arch_name = mounted.arch_id;
                mgr.register_hook(Arc::new(varena::FnReclaimHook::new(
                    format!("gpu{dev}:native_te_{arch_name}"),
                    varena::HookPriority::WarmCache,
                    move |_| {
                        let Some(sess_arc) = weak_sess.upgrade() else {
                            return 0;
                        };
                        let Ok(mut sess) = sess_arc.try_lock() else {
                            return 0;
                        };
                        let pinned_before = sess.backend().resident_pinned_bytes() as usize;
                        let scratch_before = sess.backend().idle_scratch_bytes();
                        let tensor_before = sess.tensor_store().resident_tensor_bytes() as usize;
                        let before = pinned_before
                            .saturating_add(scratch_before)
                            .saturating_add(tensor_before);
                        if before == 0 {
                            return 0;
                        }
                        sess.drain_ephemeral();
                        tracing::info!(
                            device = dev,
                            arch = arch_name,
                            retired_mib = before / (1024 * 1024),
                            "varena WarmCache hook evicted pinned native TE weights"
                        );
                        // DeviceBuf drops enqueue stream-fenced PersistentPool retirements;
                        // only varena can credit physical slabs once retirement fences complete.
                        0
                    },
                )))
            })
        } else {
            None
        };

        Ok(Self {
            #[cfg(feature = "cuda")]
            _reclaim_guard: reclaim_guard,
            session,
            mounted,
            store,
            vram_cap_bytes,
            engine,
        })
    }

    #[inline]
    pub fn arch(&self) -> DetectedTeArch {
        DetectedTeArch::registered(self.mounted.arch_id)
    }

    #[inline]
    pub fn mounted(&self) -> &MountedNativeLlm {
        &self.mounted
    }

    #[inline]
    pub fn has_native_vision(&self) -> bool {
        self.mounted.has_vision
    }

    #[inline]
    pub fn total_device_bytes(&self) -> usize {
        self.mounted.approx_weight_bytes as usize
    }

    /// Release all resident pinned + ephemeral GPU allocations held by this TE back to `varena`.
    pub fn release_device_weights(&self) {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        sess.drain_ephemeral();
    }

    /// Resolve layer taps, packing, and minimum execution depth from `req`.
    pub fn resolve_taps_and_depth(
        &self,
        req: &TextEncodeRequest,
    ) -> strassen::Result<(Taps, Vec<usize>, usize)> {
        if req.max_layer == Some(0) || req.pad_multiple == Some(0) {
            return Err(Error::Config(
                "max_layer and pad_multiple must be positive".into(),
            ));
        }
        let declared = self.mounted.declared_layers;
        let retained = self.mounted.retained_layers;
        let pack = match req.packing.as_deref().map(str::trim) {
            None | Some("") | Some("default") | Some("concat") => LayerPack::Concat,
            Some("gemma_interleaved") => LayerPack::Interleaved,
            Some(other) => {
                return Err(Error::Unsupported(format!(
                    "StrassenNativeTeService unsupported packing {other:?}"
                )));
            }
        };

        let mut ordered: Vec<Tap> = Vec::new();
        let mut resolved_indices: Vec<usize> = Vec::new();
        let mut max_block_needed: Option<usize> = None;

        if let Some(count) = req.all_layers_count {
            if count == 0 || count > retained || !req.layer_indices.is_empty() {
                return Err(Error::Config(format!(
                    "all_layers_count must be in 1..={retained} and used without layer_indices"
                )));
            }
            ordered.push(Tap::Embedding);
            for i in 0..count {
                ordered.push(Tap::BlockOut(i as u32));
                resolved_indices.push(i);
            }
            max_block_needed = Some(count - 1);
        } else if !req.layer_indices.is_empty() {
            let limit = declared + usize::from(req.hf_hidden_state_index);
            for &raw_idx in &req.layer_indices {
                let resolved = if raw_idx < 0 {
                    limit.checked_sub(raw_idx.unsigned_abs() as usize)
                } else {
                    Some(raw_idx as usize).filter(|&i| i < limit)
                }
                .ok_or_else(|| {
                    Error::Config(format!(
                        "layer index {raw_idx} out of range for {declared}-layer model"
                    ))
                })?;
                resolved_indices.push(resolved);
                if req.hf_hidden_state_index {
                    if resolved == 0 {
                        ordered.push(Tap::Embedding);
                    } else {
                        let blk = resolved - 1;
                        if blk >= retained {
                            return Err(Error::Config(format!(
                                "HF layer index {resolved} (block {blk}) exceeds retained layer count {retained}"
                            )));
                        }
                        ordered.push(Tap::BlockOut(blk as u32));
                        max_block_needed = Some(max_block_needed.map_or(blk, |m| m.max(blk)));
                    }
                } else {
                    if resolved >= retained {
                        return Err(Error::Config(format!(
                            "layer index {resolved} exceeds retained layer count {retained}"
                        )));
                    }
                    ordered.push(Tap::BlockOut(resolved as u32));
                    max_block_needed = Some(max_block_needed.map_or(resolved, |m| m.max(resolved)));
                }
            }
        }

        if req.include_final_norm {
            if !self.mounted.has_output_norm {
                return Err(Error::Unsupported(
                    "checkpoint stripped output_norm.weight; cannot satisfy include_final_norm"
                        .into(),
                ));
            }
            ordered.push(Tap::FinalNorm);
        } else if req.pre_final_norm {
            ordered.push(Tap::PreFinalNorm);
        } else if ordered.is_empty() {
            if self.mounted.has_output_norm {
                ordered.push(Tap::FinalNorm);
            } else {
                ordered.push(Tap::PreFinalNorm);
            }
        }

        if !req.concat_layers && ordered.len() > 1 && pack == LayerPack::Concat {
            return Err(Error::Unsupported(
                "unconcatenated multi-layer stacking has no native path".into(),
            ));
        }

        let depth = if req.include_final_norm || req.pre_final_norm {
            req.max_layer.map_or(retained, |ml| ml.min(retained))
        } else if let Some(max_blk) = max_block_needed {
            let needed = max_blk + 1;
            if let Some(ml) = req.max_layer {
                if needed > ml {
                    return Err(Error::Config(format!(
                        "requested layer {max_blk} exceeds max_layer {ml}"
                    )));
                }
                needed.min(ml)
            } else {
                needed
            }
        } else {
            // Embedding-only or default FinalNorm
            if ordered.iter().all(|t| matches!(t, Tap::Embedding)) {
                1
            } else {
                req.max_layer.map_or(retained, |ml| ml.min(retained))
            }
        };

        Ok((Taps::new(ordered, pack), resolved_indices, depth))
    }

    fn validate_request(req: &TextEncodeRequest) -> strassen::Result<()> {
        if let Some(ref dt) = req.dtype {
            match dt.trim() {
                "" | "bf16" | "BF16" | "f32" | "F32" => {}
                other => {
                    return Err(Error::Unsupported(format!(
                        "StrassenNativeTeService unsupported output dtype {other:?}"
                    )));
                }
            }
        }
        if req.negative_prompt.as_ref().is_some_and(|s| !s.is_empty()) {
            return Err(Error::Unsupported(
                "encode negative conditioning separately".into(),
            ));
        }
        if !req.images.is_empty() && (!req.references.is_empty() || req.qwen3vl_mode.is_some()) {
            return Err(Error::Unsupported(
                "inline images cannot be mixed with ordered reference modes".into(),
            ));
        }
        if req.pad_multiple.is_some() && (!req.images.is_empty() || !req.references.is_empty()) {
            return Err(Error::Unsupported(
                "right-padding with visual references".into(),
            ));
        }
        if req.system_prompt.as_deref().is_some_and(|s| !s.is_empty())
            && (req.qwen3vl_mode.is_some() || !req.references.is_empty())
        {
            return Err(Error::Unsupported(
                "system prompt with a fixed multimodal template".into(),
            ));
        }
        if !req.references.is_empty() {
            let mode = req.qwen3vl_mode.as_deref().unwrap_or("ref2va");
            let images_only = req
                .references
                .iter()
                .all(|r| matches!(r, TextEncodeRefMedia::Image(_)));
            match mode.trim().to_ascii_lowercase().as_str() {
                "ref2va" | "ref2va_turbo" | "preformatted" => {}
                "fl2va" | "fl2va_turbo" | "fl2va_regenerate" | "minimax_h3_image"
                | "qwen_image_2"
                    if images_only => {}
                _ => {
                    return Err(Error::Unsupported(format!(
                        "unsupported reference types for qwen3vl_mode {mode:?}"
                    )));
                }
            }
        }
        Ok(())
    }

    fn prepare_prompt_and_media(
        &self,
        req: &TextEncodeRequest,
        artifacts: &mut ArtifactStore,
    ) -> strassen::Result<(String, Vec<Media>, usize, bool, bool)> {
        let mut media_items: Vec<Media> = Vec::new();
        let mut resolved_drop_idx = req.drop_idx;

        // 1. Inline RGB images (e.g. Krea-2 / Fibo-2 `<__media__>` convention).
        if !req.images.is_empty() {
            for img in &req.images {
                let handle = artifacts
                    .register_image_rgb8(img.width, img.height, img.rgb.clone())
                    .map_err(|e| Error::Config(format!("stage inline TE image: {e}")))?;
                media_items.push(Media::Image(handle));
            }
            let formatted = match req.system_prompt.as_deref() {
                Some(sys) if !sys.is_empty() => format!("{sys}\n{}", req.prompt),
                _ => req.prompt.clone(),
            };
            return Ok((
                formatted,
                media_items,
                resolved_drop_idx,
                req.add_special_tokens,
                true,
            ));
        }

        // 2. Ordered multimodal references (`qwen_image_2`, `minimax_h3_image`, `fl2va`, `ref2va`).
        if !req.references.is_empty() {
            let mode = req
                .qwen3vl_mode
                .as_deref()
                .map(|m| m.trim().to_ascii_lowercase())
                .unwrap_or_else(|| "ref2va".to_owned());
            let is_preformatted = mode == "preformatted";
            let mut prompt_out = String::new();
            let mut audio_idx = 0usize;
            let mut pic_idx = 0usize;
            let mut vid_idx = 0usize;

            if mode == "qwen_image_2" {
                prompt_out.push_str(QWEN_IMAGE_2_SYS_PREFIX);
                prompt_out.push_str("<|im_start|>user\n");
                if resolved_drop_idx == 0 {
                    resolved_drop_idx = self
                        .mounted
                        .tokenizer
                        .encode_with_special_parsing(QWEN_IMAGE_2_SYS_PREFIX, true)
                        .len();
                }
            }

            for r in &req.references {
                match r {
                    TextEncodeRefMedia::Audio => {
                        audio_idx += 1;
                        if !is_preformatted {
                            prompt_out.push_str(&format!("<Audio {audio_idx}>: "));
                        }
                    }
                    TextEncodeRefMedia::Image(img) => {
                        pic_idx += 1;
                        let handle = artifacts
                            .register_image_rgb8(img.width, img.height, img.rgb.clone())
                            .map_err(|e| Error::Config(format!("stage TE ref image: {e}")))?;
                        media_items.push(Media::Image(handle));
                        if !is_preformatted {
                            if mode == "qwen_image_2" {
                                if pic_idx > 1 {
                                    prompt_out.push(' ');
                                }
                                prompt_out
                                    .push_str(&format!("<image{pic_idx}>{DEFAULT_MEDIA_MARKER}"));
                            } else if mode == "minimax_h3_image" {
                                prompt_out
                                    .push_str(&format!("Picture {pic_idx}: {DEFAULT_MEDIA_MARKER}"));
                            } else {
                                prompt_out
                                    .push_str(&format!("<Picture {pic_idx}>: {DEFAULT_MEDIA_MARKER}"));
                            }
                        }
                    }
                    TextEncodeRefMedia::Video(vid) => {
                        if vid.frames.is_empty() {
                            return Err(Error::Config(
                                "TextEncodeRefMedia::Video contains 0 frames".into(),
                            ));
                        }
                        if vid.has_audio {
                            audio_idx += 1;
                            if !is_preformatted {
                                prompt_out.push_str(&format!("<Audio {audio_idx}>: "));
                            }
                        }
                        vid_idx += 1;
                        if !is_preformatted {
                            prompt_out
                                .push_str(&format!("<Video {vid_idx}>: {DEFAULT_MEDIA_MARKER}"));
                        }
                        let first = &vid.frames[0];
                        let fps_f64 = vid.source_fps.unwrap_or(vid.sample_fps).max(0.1);
                        let fps = RationalFps::new((fps_f64 * 1000.0).round().max(1.0) as u32, 1000);
                        let spec = VideoSpec::mp4(first.width, first.height, fps);
                        let mut frame_tensors = Vec::with_capacity(vid.frames.len());
                        for f in &vid.frames {
                            let ht = HostTensor::from_raw(
                                TensorDesc::contiguous(
                                    vec![f.height as usize, f.width as usize, 3],
                                    DType::U8,
                                ),
                                f.rgb.clone(),
                            )
                            .map_err(|e| Error::Config(format!("stage TE video frame: {e}")))?;
                            frame_tensors.push(ht);
                        }
                        let video_handle = artifacts
                            .register_video(&spec, frame_tensors, None)
                            .map_err(|e| Error::Config(format!("register TE ref video: {e}")))?;
                        let frame_times = match vid.timestamps_sec.as_ref() {
                            Some(ts) if ts.len() == vid.frames.len() => ts.clone(),
                            Some(ts) => {
                                return Err(Error::Config(format!(
                                    "TE ref video timestamps_sec len {} != frames {}",
                                    ts.len(),
                                    vid.frames.len()
                                )));
                            }
                            None => (0..vid.frames.len())
                                .map(|i| (i as f64) / fps_f64)
                                .collect(),
                        };
                        media_items.push(Media::Video {
                            video: video_handle,
                            fps: vid.sample_fps as f32,
                            frame_times,
                        });
                    }
                }
            }

            if is_preformatted {
                let formatted = if req.prompt.is_empty() {
                    " ".to_owned()
                } else {
                    req.prompt.clone()
                };
                return Ok((
                    formatted,
                    media_items,
                    resolved_drop_idx,
                    req.add_special_tokens,
                    req.parse_special,
                ));
            }

            let body = if mode == "qwen_image_2" && req.prompt.is_empty() {
                " "
            } else {
                req.prompt.as_str()
            };
            if mode == "qwen_image_2" {
                prompt_out.push_str(&format!("{body}<|im_end|>\n<|im_start|>assistant\n"));
            } else {
                prompt_out.push_str(body);
            }
            return Ok((prompt_out, media_items, resolved_drop_idx, false, true));
        }

        // 3. Text-only modes (`qwen_image_2`, `t2va`, `fl2va`, `ref2va`, `minimax_h3_image`, raw).
        if let Some(ref mode_raw) = req.qwen3vl_mode {
            match mode_raw.trim().to_ascii_lowercase().as_str() {
                "qwen_image_2" => {
                    let body = if req.prompt.is_empty() {
                        " "
                    } else {
                        req.prompt.as_str()
                    };
                    let formatted = if req.prompt.starts_with(QWEN_IMAGE_2_SYS_PREFIX) {
                        req.prompt.clone()
                    } else {
                        format!(
                            "{QWEN_IMAGE_2_SYS_PREFIX}<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
                        )
                    };
                    if resolved_drop_idx == 0 {
                        resolved_drop_idx = self
                            .mounted
                            .tokenizer
                            .encode_with_special_parsing(QWEN_IMAGE_2_SYS_PREFIX, true)
                            .len();
                    }
                    return Ok((formatted, Vec::new(), resolved_drop_idx, false, true));
                }
                "t2va" | "t2va_turbo" | "fl2va" | "fl2va_turbo" | "fl2va_regenerate" | "ref2va"
                | "ref2va_turbo" | "minimax_h3_image" | "preformatted" => {
                    let formatted = if req.prompt.is_empty() {
                        " ".to_owned()
                    } else {
                        req.prompt.clone()
                    };
                    return Ok((formatted, Vec::new(), resolved_drop_idx, false, true));
                }
                other => {
                    return Err(Error::Unsupported(format!(
                        "unsupported qwen3vl_mode {other:?} in StrassenNativeTeService"
                    )));
                }
            }
        }

        let mut formatted = match req.system_prompt.as_deref() {
            Some(sys) if !sys.is_empty() => format!("{sys}\n{}", req.prompt),
            _ => req.prompt.clone(),
        };
        if formatted.is_empty() {
            formatted.push(' ');
        }
        Ok((
            formatted,
            Vec::new(),
            resolved_drop_idx,
            req.add_special_tokens,
            req.parse_special,
        ))
    }

    fn post_encode_vram_hygiene(
        &self,
        sess: &mut AuthorSession,
        has_vram_cap: bool,
        headroom: u64,
    ) {
        // Retain immutable weights until pressure, except when an effective VRAM cap is active
        // or the TE's resident pinned weights exceed the caller's resume headroom.
        // Always retire one-shot scratch before the caller imports the hidden states.
        if has_vram_cap || sess.backend().resident_pinned_bytes() > headroom {
            sess.drain_ephemeral();
            let _ = self.engine.flush_pending_persistent_vram();
        } else {
            sess.drain_ephemeral_keep_pinned();
        }
    }

    fn finish_batch_vram_hygiene(&self, has_vram_cap: bool, headroom: u64) {
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        self.post_encode_vram_hygiene(&mut sess, has_vram_cap, headroom);
    }

    fn batch_exit_hygiene_target(
        &self,
        parent: Option<&EncoderParent<'_>>,
    ) -> strassen_model::Result<(bool, u64)> {
        let base = strassen_model::author_host::build_engine_budget(
            &self.engine,
            self.vram_cap_bytes,
            1,
        )?;
        match parent {
            Some(caller) if caller.same_cuda_device(&self.engine) => {
                let effective_cap =
                    tighter_vram_cap(base.vram_cap_bytes, caller.budget().vram_cap_bytes);
                let ceiling = base
                    .effective_cap_bytes()
                    .min(caller.budget().effective_cap_bytes());
                let headroom = ceiling.min(caller.resume_headroom());
                Ok((effective_cap.is_some(), headroom))
            }
            _ => Ok((
                base.vram_cap_bytes.filter(|&b| b > 0).is_some(),
                base.effective_cap_bytes(),
            )),
        }
    }

    pub fn encode_with_tags(
        &self,
        req: &TextEncodeRequest,
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        self.encode_with_tags_staged(req, None)
    }

    /// Encode `req` while forwarding per-pair visual encoder / prefill stage heartbeats into
    /// `on_stage` so long Ref2VA video encodings never hit the worker's 240s watchdog (`#5415`).
    pub fn encode_with_tags_staged(
        &self,
        req: &TextEncodeRequest,
        on_stage: Option<&mut (dyn FnMut(&str) + Send)>,
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        self.encode_scoped(req, on_stage, None, PostEncodeHygieneMode::Final)
    }

    fn encode_scoped(
        &self,
        req: &TextEncodeRequest,
        on_stage: Option<&mut (dyn FnMut(&str) + Send)>,
        parent: Option<&mut EncoderParent<'_>>,
        hygiene: PostEncodeHygieneMode,
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        Self::validate_request(req).map_err(ModelError::Strassen)?;

        if req.empty_prompt_zeros
            && req.prompt.is_empty()
            && req.images.is_empty()
            && req.references.is_empty()
        {
            let dim = req.expected_hidden_dim.unwrap_or(self.mounted.hidden_size);
            return Ok((
                TextEncodeOutput::from_bf16_with_mask(
                    vec![0u8; dim * 2],
                    1,
                    dim,
                    Some(vec![1u8]),
                ),
                vec![1u8],
            ));
        }

        let (taps, _, depth) = self
            .resolve_taps_and_depth(req)
            .map_err(ModelError::Strassen)?;

        let artifacts = Arc::new(Mutex::new(ArtifactStore::new()));
        let (formatted, media_items, drop_prefix, add_special, parse_special) = {
            let mut art = artifacts.lock().unwrap_or_else(|e| e.into_inner());
            self.prepare_prompt_and_media(req, &mut art)
                .map_err(ModelError::Strassen)?
        };

        if !media_items.is_empty() && !self.mounted.has_vision {
            return Err(ModelError::Strassen(Error::Unsupported(format!(
                "multimodal request ({} media items) has no native vision tower on `{}`",
                media_items.len(),
                self.mounted.arch_id
            ))));
        }

        // Compute exact absolute `pad_to` length when `req.pad_multiple` is requested (e.g.
        // FLUX.3 Klein `pad_multiple = 80`: round real token count up to multiple of 80, capped
        // by `max_tokens`, then subtract `drop_prefix`).
        let pad_to_opt: Option<u32> = if let Some(mult) = req.pad_multiple {
            let mut raw_ids = self
                .mounted
                .tokenizer
                .encode_with_special_parsing(&formatted, parse_special);
            if add_special {
                let sp = self.mounted.tokenizer.special_tokens();
                if sp.add_bos_default
                    && let Some((_, bos)) = sp.bos
                    && raw_ids.first().copied() != Some(bos)
                {
                    raw_ids.insert(0, bos);
                }
                if sp.add_eos_default
                    && let Some((_, eos)) = sp.eos
                    && raw_ids.last().copied() != Some(eos)
                {
                    raw_ids.push(eos);
                }
            }
            let mut real_len = raw_ids.len().max(1);
            if req.max_tokens > 0 {
                real_len = real_len.min(req.max_tokens);
            }
            let cap = if req.max_tokens > 0 {
                req.max_tokens
            } else {
                usize::MAX
            };
            let padded_len = real_len.div_ceil(mult).saturating_mul(mult).min(cap);
            if padded_len < real_len || drop_prefix >= real_len {
                return Err(ModelError::TextEncoder(
                    "prefix drop or token cap leaves no valid conditioning".into(),
                ));
            }
            Some((padded_len - drop_prefix) as u32)
        } else {
            None
        };

        let mut enc_spec = TextEncode::raw(self.mounted.model, &formatted)
            .with_media(&media_items)
            .with_taps(taps)
            .with_special(add_special, parse_special)
            .with_drop_prefix(drop_prefix as u32)
            .with_overflow(if media_items.is_empty() {
                Overflow::Truncate
            } else {
                Overflow::Fail
            });
        if req.max_tokens > 0 {
            enc_spec = enc_spec.with_max_tokens(req.max_tokens as u32);
        }
        if let Some(pad_to) = pad_to_opt {
            enc_spec = enc_spec.with_pad_to(pad_to);
        }

        let cfg_for_depth = self.mounted.config_json_for_depth(depth);
        let tok_clone = self.mounted.tokenizer.clone();

        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let base_budget = strassen_model::author_host::build_engine_budget(
            &self.engine,
            self.vram_cap_bytes,
            1,
        )?;
        let caller_budget = parent.as_ref().map(|caller| ScopedCallerBudget {
            same_cuda_device: caller.same_cuda_device(&self.engine),
            caller_budget: caller.budget(),
            caller_live_tensor_bytes: caller.live_tensor_bytes(),
            caller_resume_headroom: caller.resume_headroom(),
        });
        let scoped = resolve_scoped_te_budget(base_budget, caller_budget)?;
        let mut spec =
            RequestSpec::new(1, OperationId::new("strassen-llm", "native-te"), scoped.budget);
        if let Some(caller) = parent.as_ref() {
            spec = spec.with_cancel_token(caller.cancellation());
        }
        // Large 1-step text encoders (e.g. 32B Qwen3-VL on 24–32 GiB GPUs) stream via
        // `FullDoubleBuffered` (~3.5 GiB peak VRAM) instead of pinning 33 GiB and evicting warm
        // DiT/VAE weights on every new prompt.
        if self.engine.is_cuda()
            && let Some((_, total)) = self.engine.mem_info()
            && is_streaming_large_te(self.mounted.approx_weight_bytes, total, self.vram_cap_bytes)
        {
            spec = spec.with_streaming_block_threshold_bytes(total / 5);
        }
        let mut sess_guard = ScopedOomLimitGuard::new(
            &mut sess,
            scoped.oom_limit_bytes,
            self.vram_cap_bytes,
        );
        sess_guard.sess.set_request_spec(spec);

        let run_res = {
            let mut host = SessionRequestHost::new(sess_guard.sess)
                .with_encoder_parent(parent)
                .with_resolver(self.store.as_ref())
                .with_artifact_store(Arc::clone(&artifacts))
                .with_slot_config_json(TE_SLOT_NAME, cfg_for_depth)
                .with_tokenizer(TE_SLOT_NAME, tok_clone);
            if let Some(cb) = on_stage {
                host = host.with_stage_cb(move |stage| cb(stage));
            }
            with_request(&mut host, |request| {
                block_on(async move {
                    let encoded = request.encode_text(TE_SLOT_NAME, &enc_spec).await?;
                    let hidden = request.readback(&encoded.hidden).await?;
                    let mask = match encoded.mask.as_ref() {
                        Some(m) => Some(request.readback(m).await?),
                        None => None,
                    };
                    Ok((hidden, mask, encoded.meta))
                })
            })
        };

        match hygiene {
            PostEncodeHygieneMode::Final => {
                self.post_encode_vram_hygiene(
                    sess_guard.sess,
                    scoped.has_vram_cap,
                    scoped.resume_headroom,
                );
            }
            PostEncodeHygieneMode::KeepPinnedMidBatch => {
                sess_guard.sess.drain_ephemeral_keep_pinned();
            }
        }
        drop(sess_guard);

        let (hidden_ht, mask_ht, meta) = run_res.map_err(|e| match e {
            AuthorError::Cancelled => ModelError::Cancelled,
            AuthorError::Unsupported { detail, .. } => {
                ModelError::Strassen(Error::Unsupported(detail))
            }
            AuthorError::Strassen(err) => ModelError::Strassen(err),
            other => ModelError::TextEncoder(other.to_string()),
        })?;

        let (seq_len, hidden_dim) = match hidden_ht.desc().shape.as_slice() {
            [1, s, d] => (*s, *d),
            [s, d] => (*s, *d),
            other => {
                return Err(ModelError::TextEncoder(format!(
                    "strassen-llm returned unexpected hidden-state shape {other:?}"
                )));
            }
        };

        if let Some(expected_dim) = req.expected_hidden_dim
            && hidden_dim != expected_dim
        {
            return Err(ModelError::TextEncoder(format!(
                "StrassenNativeTeService hidden dim {hidden_dim} != expected {expected_dim}"
            )));
        }

        let attention_mask = mask_ht.map(|m| m.bytes().to_vec());
        let image_pad_mask = req
            .return_image_pad_mask
            .then(|| meta.kinds.iter().map(|&k| k == TokenKind::Vision).collect());

        // Per-token modality tags (`0` = vision token OR `<|vision_start|>`/`<|vision_end|>`
        // delimiter; `1` = text/pad), matching MiniMax-H3's `encode_with_tags` contract.
        let mut token_tags: Vec<u8> = meta
            .kinds
            .iter()
            .map(|&k| {
                if matches!(k, TokenKind::Vision | TokenKind::Special) {
                    0u8
                } else {
                    1u8
                }
            })
            .collect();
        token_tags.resize(seq_len, 1u8);

        let out = if req.dtype.as_deref() == Some("f32") {
            let f32_vals = hidden_ht
                .to_f32()
                .map_err(|e| ModelError::TextEncoder(e.to_string()))?;
            let mut o = TextEncodeOutput::from_f32(f32_vals, seq_len, hidden_dim);
            o.attention_mask = attention_mask.filter(|m| m.contains(&0));
            o.image_pad_mask = image_pad_mask;
            o
        } else {
            let bf16_bytes = if hidden_ht.desc().dtype == DType::Bf16 {
                hidden_ht.bytes().to_vec()
            } else {
                let f32_vals = hidden_ht
                    .to_f32()
                    .map_err(|e| ModelError::TextEncoder(e.to_string()))?;
                let mut buf = Vec::with_capacity(f32_vals.len() * 2);
                for &v in &f32_vals {
                    buf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
                buf
            };
            let mut o = TextEncodeOutput::from_bf16_with_mask(
                bf16_bytes,
                seq_len,
                hidden_dim,
                attention_mask,
            );
            o.image_pad_mask = image_pad_mask;
            o
        };

        debug_assert_eq!(token_tags.len(), out.token_count);
        Ok((out, token_tags))
    }
}

#[derive(Debug, Clone, Copy)]
struct ScopedCallerBudget {
    same_cuda_device: bool,
    caller_budget: HardwareBudget,
    caller_live_tensor_bytes: u64,
    caller_resume_headroom: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ScopedTeBudget {
    budget: HardwareBudget,
    oom_limit_bytes: Option<u64>,
    resume_headroom: u64,
    has_vram_cap: bool,
}

fn tighter_vram_cap(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a.filter(|&v| v > 0), b.filter(|&v| v > 0)) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

fn resolve_scoped_te_budget(
    base: HardwareBudget,
    caller: Option<ScopedCallerBudget>,
) -> strassen_model::Result<ScopedTeBudget> {
    let Some(caller) = caller.filter(|c| c.same_cuda_device) else {
        let base_cap = base.vram_cap_bytes.filter(|&b| b > 0);
        return Ok(ScopedTeBudget {
            budget: base,
            oom_limit_bytes: base_cap,
            resume_headroom: base.effective_cap_bytes(),
            has_vram_cap: base_cap.is_some(),
        });
    };
    let effective_cap = tighter_vram_cap(base.vram_cap_bytes, caller.caller_budget.vram_cap_bytes);
    let ceiling = base
        .effective_cap_bytes()
        .min(caller.caller_budget.effective_cap_bytes());
    let live = caller.caller_live_tensor_bytes;
    let usable_after_live = ceiling.saturating_sub(live);
    if usable_after_live == 0 {
        return Err(ModelError::Strassen(Error::OutOfMemory(format!(
            "live caller tensors ({live} B) exhaust available VRAM budget ({ceiling} B) for native text encoder"
        ))));
    }
    let cap_after_live = effective_cap.map(|cap| cap.saturating_sub(live).max(usable_after_live));
    let mut budget = base;
    budget.usable_vram_bytes = usable_after_live;
    budget.vram_cap_bytes = cap_after_live;
    let resume_headroom = ceiling.min(caller.caller_resume_headroom);
    Ok(ScopedTeBudget {
        budget,
        oom_limit_bytes: cap_after_live,
        resume_headroom,
        has_vram_cap: cap_after_live.is_some(),
    })
}

struct ScopedOomLimitGuard<'a> {
    sess: &'a mut AuthorSession,
    restore_oom_limit: Option<u64>,
}

impl<'a> ScopedOomLimitGuard<'a> {
    fn new(
        sess: &'a mut AuthorSession,
        scoped_oom_limit: Option<u64>,
        restore_oom_limit: Option<u64>,
    ) -> Self {
        sess.backend_mut().config_mut().oom_limit_bytes = scoped_oom_limit;
        Self {
            sess,
            restore_oom_limit,
        }
    }
}

impl Drop for ScopedOomLimitGuard<'_> {
    fn drop(&mut self) {
        self.sess.backend_mut().config_mut().oom_limit_bytes = self.restore_oom_limit;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PostEncodeHygieneMode {
    /// Standalone encode: evict pinned TE weights if capped or above caller resume headroom.
    Final,
    /// Intra-batch encode: keep pinned TE weights across consecutive misses; only drain arena.
    KeepPinnedMidBatch,
}

struct BatchVramHygieneGuard<'a> {
    svc: &'a StrassenNativeTeService,
    has_vram_cap: bool,
    headroom: u64,
    dispatched_any: bool,
}

impl Drop for BatchVramHygieneGuard<'_> {
    fn drop(&mut self) {
        if self.dispatched_any {
            self.svc
                .finish_batch_vram_hygiene(self.has_vram_cap, self.headroom);
        }
    }
}

/// Cache identity for a resident in-process [`StrassenNativeTeService`] inside `varena`.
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
    service: Arc<StrassenNativeTeService>,
}

/// Single-slot warm cache holding the resident in-process [`StrassenNativeTeService`] on a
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

    pub fn get(&self, key: &NativeTeCacheKey) -> Option<Arc<StrassenNativeTeService>> {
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
    ) -> strassen::Result<(Arc<StrassenNativeTeService>, bool)>
    where
        F: FnOnce() -> strassen::Result<StrassenNativeTeService>,
    {
        {
            let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = guard.as_ref()
                && entry.key == key
            {
                return Ok((Arc::clone(&entry.service), true));
            }
            if let Some(old) = guard.take() {
                old.service.release_device_weights();
            }
        }
        let loaded = Arc::new(load()?);
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(CachedNativeTeEntry {
            key,
            service: Arc::clone(&loaded),
        });
        Ok((loaded, false))
    }

    pub fn insert(&self, key: NativeTeCacheKey, service: Arc<StrassenNativeTeService>) {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = guard.take() {
            old.service.release_device_weights();
        }
        *guard = Some(CachedNativeTeEntry { key, service });
    }

    /// Release any resident native TE weights back to `varena`. Returns `true` if an entry existed.
    pub fn clear(&self) -> bool {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = guard.take() {
            old.service.release_device_weights();
            true
        } else {
            false
        }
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

/// Production [`TextEncoderService`] for LLM-encoded models (`cr-445`): dispatches qualified
/// `strassen-llm` architectures (`Qwen3`, `Qwen3Vl`, `Qwen35`) in-process inside `engine`'s
/// `varena` budget, and fails every other binding or request with [`LlmUnavailable`] (never zeros,
/// never a fake success).
pub struct NativeTeAdapter<'a> {
    engine: Arc<Engine>,
    binding: TeBinding,
    native_cache: Option<&'a SharedNativeTeCache>,
    resolved_source: Option<ResolvedNativeTeSource>,
    label: String,
    eligibility: NativeTeEligibility,
    vram_cap_bytes: Option<u64>,
    native_dispatch_count: Arc<AtomicUsize>,
    memo_hit_count: Arc<AtomicUsize>,
    #[cfg(test)]
    test_native_override: Option<Arc<StrassenNativeTeService>>,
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
            vram_cap_bytes: None,
            native_dispatch_count: Arc::new(AtomicUsize::new(0)),
            memo_hit_count: Arc::new(AtomicUsize::new(0)),
            #[cfg(test)]
            test_native_override: None,
        }
    }

    /// Propagate an optional `--vram-cap` ceiling to the native TE's `HardwareBudget`.
    pub fn with_vram_cap_bytes(mut self, vram_cap_bytes: Option<u64>) -> Self {
        self.vram_cap_bytes = vram_cap_bytes.filter(|&b| b > 0);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_test_native_service(mut self, svc: Arc<StrassenNativeTeService>) -> Self {
        self.eligibility = NativeTeEligibility::Eligible {
            arch: svc.arch(),
            source: NativeTeSourceKind::CozytensorsCheckpoint,
        };
        self.test_native_override = Some(svc);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_test_eligible_without_source(mut self) -> Self {
        self.eligibility = NativeTeEligibility::Eligible {
            arch: DetectedTeArch::Qwen3,
            source: NativeTeSourceKind::CozytensorsCheckpoint,
        };
        self.resolved_source = None;
        self.test_native_override = None;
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
            NativeTeEligibility::Unavailable { reason, detail } => Err(NativeTeMiss::Unavailable {
                reason: *reason,
                detail: detail.clone(),
            }),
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
        &self,
        req: &TextEncodeRequest,
        resolved_layers: Option<&[usize]>,
        need_tags: bool,
    ) -> std::result::Result<NativeMemoLookup, ModelError> {
        let Some(memo) = self.binding.stage_memo.0.as_ref() else {
            return Ok(NativeMemoLookup::Miss(None));
        };
        if resolved_layers.is_none() && req.layer_indices.iter().any(|&idx| idx < 0) {
            return Ok(NativeMemoLookup::Miss(None));
        }
        if req.dtype.as_deref() == Some("f32") {
            if req.return_image_pad_mask
                || req.pad_multiple.is_some()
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
                hs.hidden_states_bf16,
                hs.seq_len,
                hs.hidden_dim,
                hs.attention_mask,
            );
            out.image_pad_mask = hs.image_pad_mask;
            return Ok(NativeMemoLookup::Hit((out, hs.token_tags)));
        }
        Ok(NativeMemoLookup::Miss(Some(NativeMemoPending::Bf16(
            pending,
        ))))
    }

    fn resolve_or_load_native_service<'cb>(
        &self,
        on_stage: &mut Option<&'cb mut (dyn FnMut(&str) + Send)>,
    ) -> std::result::Result<Arc<StrassenNativeTeService>, NativeTeMiss> {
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
        let vram_cap_bytes = self.vram_cap_bytes;
        let mut load_fn = || {
            if let Some(cb) = on_stage.as_deref_mut() {
                let stage = match self.binding.model_name.as_deref() {
                    Some(name) if !name.trim().is_empty() => {
                        format!("loading text encoder ({name})")
                    }
                    _ => "loading text encoder".into(),
                };
                cb(&stage);
            }
            source.load_service(Arc::clone(&self.engine), vram_cap_bytes)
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
                    approx_weight_bytes = svc.total_device_bytes(),
                    "NativeTeAdapter resolved native in-process strassen-llm TE"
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
        svc: &StrassenNativeTeService,
        req: &TextEncodeRequest,
    ) -> std::result::Result<(), NativeTeMiss> {
        let needs_vision = !req.images.is_empty()
            || req
                .references
                .iter()
                .any(|r| !matches!(r, TextEncodeRefMedia::Audio));
        if needs_vision && !svc.has_native_vision() {
            return Err(NativeTeMiss::Unavailable {
                reason: NativeTeUnavailableReason::MultimodalVisionUnavailable,
                detail: format!(
                    "multimodal request ({} images, {} refs) has no native vision tower on `{}`",
                    req.images.len(),
                    req.references.len(),
                    svc.arch().as_str()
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

    fn encode_single(
        &self,
        req: &TextEncodeRequest,
        parent: Option<&mut EncoderParent<'_>>,
    ) -> strassen_model::Result<TextEncodeOutput> {
        if req.empty_prompt_zeros
            && req.prompt.is_empty()
            && req.images.is_empty()
            && req.references.is_empty()
        {
            let dim = req.expected_hidden_dim.unwrap_or(1024);
            return Ok(TextEncodeOutput::from_bf16(vec![0u8; dim * 2], 1, dim));
        }
        self.try_encode_native_with_tags(req, None, false, parent)
            .map(|(out, _)| out)
            .map_err(|miss| self.fail(miss))
    }

    fn try_encode_native_with_tags(
        &self,
        req: &TextEncodeRequest,
        mut on_stage: Option<&mut (dyn FnMut(&str) + Send)>,
        need_tags: bool,
        parent: Option<&mut EncoderParent<'_>>,
    ) -> std::result::Result<(TextEncodeOutput, Vec<u8>), NativeTeMiss> {
        self.check_native_binding_eligibility()?;
        // Check `stage_memo` (Tier 0 host-RAM LRU + Tier 1 Engine disk store) BEFORE loading
        // native TE weights into VRAM so repeated prompts return in 0 ms with zero GPU work.
        let memo_pending = if req.layer_indices.iter().all(|&idx| idx >= 0) {
            match self
                .lookup_stage_memo(req, None, need_tags)
                .map_err(NativeTeMiss::Fatal)?
            {
                NativeMemoLookup::Hit(hit) => {
                    if let Some(cb) = on_stage {
                        cb("encoding prompt");
                    }
                    return Ok(hit);
                }
                NativeMemoLookup::Miss(pending) => pending,
            }
        } else {
            None
        };
        if parent
            .as_ref()
            .is_some_and(|p| p.cancellation().is_cancelled())
        {
            return Err(NativeTeMiss::Fatal(ModelError::Cancelled));
        }
        let svc = self.resolve_or_load_native_service(&mut on_stage)?;
        Self::check_request_native_eligibility(&svc, req)?;
        self.encode_one_with_svc(
            &svc,
            req,
            memo_pending,
            on_stage,
            need_tags,
            parent,
            PostEncodeHygieneMode::Final,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_one_with_svc(
        &self,
        svc: &StrassenNativeTeService,
        req: &TextEncodeRequest,
        mut memo_pending: Option<NativeMemoPending>,
        mut on_stage: Option<&mut (dyn FnMut(&str) + Send)>,
        need_tags: bool,
        parent: Option<&mut EncoderParent<'_>>,
        hygiene: PostEncodeHygieneMode,
        mut dispatched_flag: Option<&mut bool>,
    ) -> std::result::Result<(TextEncodeOutput, Vec<u8>), NativeTeMiss> {
        if memo_pending.is_none() && req.layer_indices.iter().any(|&idx| idx < 0) {
            let (_, resolved_layers, _) = svc.resolve_taps_and_depth(req).map_err(|err| match err {
                Error::Unsupported(detail) => NativeTeMiss::Unavailable {
                    reason: NativeTeUnavailableReason::NativeLoadUnsupported,
                    detail,
                },
                other => NativeTeMiss::Fatal(ModelError::Strassen(other)),
            })?;
            match self
                .lookup_stage_memo(req, Some(&resolved_layers), need_tags)
                .map_err(NativeTeMiss::Fatal)?
            {
                NativeMemoLookup::Hit(hit) => {
                    if let Some(cb) = on_stage {
                        cb("encoding prompt");
                    }
                    return Ok(hit);
                }
                NativeMemoLookup::Miss(pending) => memo_pending = pending,
            }
        }
        if parent
            .as_ref()
            .is_some_and(|p| p.cancellation().is_cancelled())
        {
            return Err(NativeTeMiss::Fatal(ModelError::Cancelled));
        }
        if let Some(cb) = on_stage.as_deref_mut() {
            cb("encoding prompt");
        }
        let cancellation = parent.as_ref().map(|p| p.cancellation());
        if let Some(flag) = dispatched_flag.as_deref_mut() {
            *flag = true;
        }
        match svc.encode_scoped(req, on_stage, parent, hygiene) {
            Ok((raw_out, tags)) => {
                self.native_dispatch_count.fetch_add(1, Ordering::Relaxed);
                let norm =
                    normalize_native_output_for_plugin(raw_out, req).map_err(NativeTeMiss::Fatal)?;
                if cancellation.is_some_and(|c| c.is_cancelled()) {
                    return Err(NativeTeMiss::Fatal(ModelError::Cancelled));
                }
                if let Some(pending) = memo_pending {
                    commit_stage_memo(pending, &norm, &tags);
                }
                Ok((norm, tags))
            }
            Err(ModelError::Strassen(Error::Unsupported(detail))) => Err(NativeTeMiss::Unavailable {
                reason: NativeTeUnavailableReason::NativeLoadUnsupported,
                detail,
            }),
            Err(err) => Err(NativeTeMiss::Fatal(err)),
        }
    }
}

enum NativeMemoPending {
    Bf16(StageMemoPendingStore),
    F32(StageMemoPendingStore),
}
enum NativeMemoLookup {
    Hit((TextEncodeOutput, Vec<u8>)),
    Miss(Option<NativeMemoPending>),
}

fn commit_stage_memo(pending: NativeMemoPending, norm: &TextEncodeOutput, token_tags: &[u8]) {
    let Some((seq_len, hidden_dim)) = logical_2d_shape(&norm.shape) else {
        return;
    };
    match pending {
        NativeMemoPending::Bf16(store) => store.commit_bf16(&ExtractedHiddenStates {
            hidden_states_bf16: norm.to_bf16_bytes(),
            seq_len,
            hidden_dim,
            token_tags: token_tags.to_vec(),
            attention_mask: norm.attention_mask.clone(),
            image_pad_mask: norm.image_pad_mask.clone(),
            captured_layers: Vec::new(),
        }),
        NativeMemoPending::F32(store) => store.commit_f32(&ExtractedHiddenStatesF32 {
            data_f32: norm.to_f32_vec(),
            seq_len,
            hidden_dim,
            captured_layers: Vec::new(),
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

/// Convert a native TE's `[1, S, D]` or `[S, D]` [`TextEncodeOutput`] into the canonical 2D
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
                "StrassenNativeTeService returned unexpected hidden-state rank/shape {other:?}"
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
        self.encode_single(req, None)
    }

    fn encode_batch(
        &self,
        reqs: &[TextEncodeRequest],
    ) -> strassen_model::Result<Vec<TextEncodeOutput>> {
        self.encode_batch_scoped(reqs, None)
    }

    fn encode_batch_scoped(
        &self,
        reqs: &[TextEncodeRequest],
        mut parent: Option<&mut EncoderParent<'_>>,
    ) -> strassen_model::Result<Vec<TextEncodeOutput>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        if let [req] = reqs {
            return Ok(vec![self.encode_single(req, parent)?]);
        }
        self.check_native_binding_eligibility()
            .map_err(|miss| self.fail(miss))?;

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

        if parent
            .as_ref()
            .is_some_and(|p| p.cancellation().is_cancelled())
        {
            return Err(ModelError::Cancelled);
        }

        let mut no_stage = None;
        let svc = self
            .resolve_or_load_native_service(&mut no_stage)
            .map_err(|miss| self.fail(miss))?;
        for req in reqs
            .iter()
            .enumerate()
            .filter(|(i, _)| results[*i].is_none())
            .map(|(_, r)| r)
        {
            Self::check_request_native_eligibility(&svc, req).map_err(|miss| self.fail(miss))?;
        }

        let (initial_has_vram_cap, initial_headroom) =
            svc.batch_exit_hygiene_target(parent.as_deref())?;
        let mut batch_hygiene = BatchVramHygieneGuard {
            svc: &svc,
            has_vram_cap: initial_has_vram_cap,
            headroom: initial_headroom,
            dispatched_any: false,
        };

        for (idx, req) in reqs.iter().enumerate() {
            if results[idx].is_some() {
                continue;
            }
            if let Some(prev) = reqs[..idx].iter().position(|p| p == req)
                && let Some(ref out) = results[prev]
            {
                results[idx] = Some(out.clone());
                continue;
            }
            if parent
                .as_ref()
                .is_some_and(|p| p.cancellation().is_cancelled())
            {
                return Err(ModelError::Cancelled);
            }
            let (norm, _) = self
                .encode_one_with_svc(
                    &svc,
                    req,
                    pendings[idx].take(),
                    None,
                    false,
                    parent.as_deref_mut(),
                    PostEncodeHygieneMode::KeepPinnedMidBatch,
                    Some(&mut batch_hygiene.dispatched_any),
                )
                .map_err(|miss| self.fail(miss))?;
            results[idx] = Some(norm);
        }
        drop(batch_hygiene);
        Ok(results.into_iter().flatten().collect())
    }

    fn encode_with_tags(
        &self,
        req: &TextEncodeRequest,
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        self.try_encode_native_with_tags(req, None, true, None)
            .map_err(|miss| self.fail(miss))
    }

    fn encode_with_tags_and_stage(
        &self,
        req: &TextEncodeRequest,
        on_stage: &mut (dyn FnMut(&str) + Send),
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        self.encode_with_tags_scoped(req, on_stage, None)
    }

    fn encode_with_tags_scoped(
        &self,
        req: &TextEncodeRequest,
        on_stage: &mut (dyn FnMut(&str) + Send),
        parent: Option<&mut EncoderParent<'_>>,
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        self.try_encode_native_with_tags(req, Some(on_stage), true, parent)
            .map_err(|miss| self.fail(miss))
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
        Self {
            min_cosine: 0.9995,
            max_abs_diff: None,
            num_layers: 1,
        }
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
    match shape {
        [1, s, d] | [s, d] => Some((*s, *d)),
        _ => None,
    }
}

fn shape_element_count(shape: &[usize]) -> Option<usize> {
    (!shape.is_empty()).then(|| shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)))?
}

fn output_bf16_byte_aligned(out: &TextEncodeOutput) -> bool {
    !out.hidden_states.is_empty()
        || out
            .hidden_states_bf16
            .as_deref()
            .is_none_or(|b| b.len().is_multiple_of(2))
}

fn masks_equivalent(a: Option<&[u8]>, b: Option<&[u8]>, seq_a: usize, seq_b: usize) -> bool {
    match (a, b) {
        (Some(ma), Some(mb)) => ma == mb && ma.len() == seq_a && mb.len() == seq_b,
        (None, None) => seq_a == seq_b,
        (Some(m), None) | (None, Some(m)) => {
            m.len() == seq_a && m.len() == seq_b && m.iter().all(|&v| v != 0)
        }
    }
}

fn image_pad_masks_equivalent(
    a: Option<&[bool]>,
    b: Option<&[bool]>,
    seq_a: usize,
    seq_b: usize,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(ma), Some(mb)) => ma == mb && ma.len() == seq_a && mb.len() == seq_b,
        _ => false,
    }
}

fn pair_diff_stats(pairs: impl Iterator<Item = (f32, f32)>) -> (f64, f32, f64, usize) {
    let (mut max_abs, mut sum_abs, mut dot, mut norm_a, mut norm_b) =
        (0.0_f32, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut nonfinite, mut count) = (0usize, 0usize);
    for (va, vb) in pairs {
        count += 1;
        if !va.is_finite() || !vb.is_finite() {
            nonfinite += 1;
            continue;
        }
        let diff = (va - vb).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        sum_abs += f64::from(diff);
        let (fa, fb) = (f64::from(va), f64::from(vb));
        dot += fa * fb;
        norm_a += fa * fa;
        norm_b += fb * fb;
    }
    if count == 0 {
        return (0.0, 0.0, 0.0, nonfinite);
    }
    if nonfinite > 0 {
        return (0.0, f32::INFINITY, f64::INFINITY, nonfinite);
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    let cos = if denom > 0.0 {
        dot / denom
    } else if norm_a == 0.0 && norm_b == 0.0 {
        1.0
    } else {
        0.0
    };
    (cos, max_abs, sum_abs / (count as f64), 0)
}

fn slice_diff_stats(
    a: &[f32],
    b: &[f32],
    hidden_dim: usize,
    tok_range: std::ops::Range<usize>,
    dim_range: std::ops::Range<usize>,
) -> (f64, f32, f64, usize) {
    pair_diff_stats(tok_range.flat_map(|t| {
        let base = t * hidden_dim;
        dim_range.clone().map(move |d| (a[base + d], b[base + d]))
    }))
}

/// Compare `native_out` against `ref_out` in exact `f64` accumulation, validating element counts,
/// finiteness on every element of both outputs, attention masks, and `image_pad_mask`.
pub fn te_parity_diff(native_out: &TextEncodeOutput, ref_out: &TextEncodeOutput) -> TeParityMetrics {
    let (native_shape, ref_shape) = (native_out.shape.clone(), ref_out.shape.clone());
    let shape_match = native_shape == ref_shape
        || matches!(
            (logical_2d_shape(&native_shape), logical_2d_shape(&ref_shape)),
            (Some(a), Some(b)) if a == b
        );
    let seq_a = logical_2d_shape(&native_shape).map_or(native_out.token_count, |(s, _)| s);
    let seq_b = logical_2d_shape(&ref_shape).map_or(ref_out.token_count, |(s, _)| s);
    let attention_mask_match = masks_equivalent(
        native_out.attention_mask.as_deref(),
        ref_out.attention_mask.as_deref(),
        seq_a,
        seq_b,
    );
    let image_pad_mask_match = image_pad_masks_equivalent(
        native_out.image_pad_mask.as_deref(),
        ref_out.image_pad_mask.as_deref(),
        seq_a,
        seq_b,
    );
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

    let (cosine_similarity, max_abs_diff, mean_abs_diff) =
        if native_nonfinite_count > 0 || ref_nonfinite_count > 0 {
            (0.0, f32::INFINITY, f64::INFINITY)
        } else if n == 0 {
            (0.0, 0.0, 0.0)
        } else {
            let (cos, max_abs, mean_abs, _) =
                pair_diff_stats(a.iter().take(n).copied().zip(b.iter().take(n).copied()));
            (cos, max_abs, mean_abs)
        };

    TeParityMetrics {
        max_abs_diff,
        mean_abs_diff,
        cosine_similarity,
        shape_match,
        element_count_match,
        attention_mask_match,
        image_pad_mask_match,
        mask_match,
        native_shape,
        ref_shape,
        native_elements,
        ref_elements,
        compared_elements: n,
        native_nonfinite_count,
        ref_nonfinite_count,
    }
}

/// Fail-closed parity qualification gate checking shape, exact element count, non-emptiness,
/// finiteness, attention mask, `image_pad_mask`, modality tags, overall tolerance, and per-layer
/// tolerances with `(first_failing_layer, first_failing_token)` localization.
pub fn te_parity_qualify(
    native_out: &TextEncodeOutput,
    native_tags: &[u8],
    ref_out: &TextEncodeOutput,
    ref_tags: &[u8],
    cfg: &TeParityQualifyConfig,
) -> TeParityQualification {
    let metrics = te_parity_diff(native_out, ref_out);
    let mut failure_reasons = Vec::new();
    if !cfg.min_cosine.is_finite() || cfg.min_cosine > 1.0 {
        failure_reasons.push(format!("invalid min_cosine {}", cfg.min_cosine));
    }
    if let Some(tol) = cfg.max_abs_diff
        && (!tol.is_finite() || tol < 0.0)
    {
        failure_reasons.push(format!("invalid max_abs_diff {tol}"));
    }
    if cfg.num_layers == 0 {
        failure_reasons.push("num_layers must be >= 1".into());
    }
    if metrics.compared_elements == 0
        || metrics.native_elements == 0
        || metrics.ref_elements == 0
    {
        failure_reasons.push(format!(
            "empty hidden-state buffer (native={}, ref={}, compared={})",
            metrics.native_elements, metrics.ref_elements, metrics.compared_elements
        ));
    }
    if metrics.native_nonfinite_count > 0 || metrics.ref_nonfinite_count > 0 {
        failure_reasons.push(format!(
            "non-finite values (native={}, ref={})",
            metrics.native_nonfinite_count, metrics.ref_nonfinite_count
        ));
    }
    if !metrics.shape_match {
        failure_reasons.push(format!(
            "shape mismatch (native={:?}, ref={:?})",
            metrics.native_shape, metrics.ref_shape
        ));
    }
    if !metrics.element_count_match {
        failure_reasons.push(format!(
            "element count mismatch (native={}, ref={}, native_shape={:?}, ref_shape={:?})",
            metrics.native_elements, metrics.ref_elements, metrics.native_shape, metrics.ref_shape
        ));
    }
    if !metrics.attention_mask_match {
        failure_reasons.push("attention_mask mismatch".into());
    }
    if !metrics.image_pad_mask_match {
        failure_reasons.push("image_pad_mask mismatch".into());
    }

    let expected_seq = logical_2d_shape(&metrics.native_shape).map(|(s, _)| s);
    let tags_match = native_tags == ref_tags
        && expected_seq.is_none_or(|s| native_tags.len() == s && ref_tags.len() == s);
    if !tags_match {
        if let Some((idx, (a, b))) = native_tags
            .iter()
            .zip(ref_tags.iter())
            .enumerate()
            .find(|(_, (a, b))| a != b)
        {
            failure_reasons.push(format!(
                "modality tags mismatch at token {idx} (native={a}, ref={b})"
            ));
        } else {
            failure_reasons.push(format!(
                "modality tags length mismatch (native={}, ref={}, expected_seq={expected_seq:?})",
                native_tags.len(),
                ref_tags.len()
            ));
        }
    }

    let cos_ok = |v: f64| v.is_finite() && v >= cfg.min_cosine;
    let abs_ok = |v: f32| cfg.max_abs_diff.is_none_or(|tol| v.is_finite() && v <= tol);
    let all_finite = metrics.native_nonfinite_count == 0 && metrics.ref_nonfinite_count == 0;
    let overall_cos_failed =
        metrics.compared_elements > 0 && all_finite && !cos_ok(metrics.cosine_similarity);
    if overall_cos_failed {
        failure_reasons.push(format!(
            "cosine_similarity {:.6} < min_cosine {:.6}",
            metrics.cosine_similarity, cfg.min_cosine
        ));
    }
    let overall_abs_failed =
        metrics.compared_elements > 0 && all_finite && !abs_ok(metrics.max_abs_diff);
    if overall_abs_failed && let Some(tol) = cfg.max_abs_diff {
        failure_reasons.push(format!(
            "max_abs_diff {:.6} > allowed {tol:.6}",
            metrics.max_abs_diff
        ));
    }

    let (mut per_layer, mut first_failing_layer, mut first_failing_token) = (Vec::new(), None, None);
    if metrics.shape_match
        && metrics.element_count_match
        && cfg.num_layers > 0
        && let Some((seq_len, hidden_dim)) = logical_2d_shape(&metrics.native_shape)
        && seq_len > 0
        && hidden_dim > 0
    {
        if !hidden_dim.is_multiple_of(cfg.num_layers) {
            failure_reasons.push(format!(
                "hidden_dim {hidden_dim} is not divisible by num_layers {}",
                cfg.num_layers
            ));
        } else {
            let (layer_dim, a, b) = (
                hidden_dim / cfg.num_layers,
                native_out.to_f32_vec(),
                ref_out.to_f32_vec(),
            );
            for layer_index in 0..cfg.num_layers {
                let d0 = layer_index * layer_dim;
                let (cos, max_abs, mean_abs, nonfinite) =
                    slice_diff_stats(&a, &b, hidden_dim, 0..seq_len, d0..(d0 + layer_dim));
                let passed = nonfinite == 0 && cos_ok(cos) && abs_ok(max_abs);
                if !passed && first_failing_layer.is_none() {
                    first_failing_layer = Some(layer_index);
                }
                per_layer.push(TeLayerParityMetrics {
                    layer_index,
                    cosine_similarity: cos,
                    max_abs_diff: max_abs,
                    mean_abs_diff: mean_abs,
                    nonfinite_count: nonfinite,
                    passed,
                });
            }
            if let Some(fl) = first_failing_layer {
                let lm = &per_layer[fl];
                failure_reasons.push(format!(
                    "layer {fl} failed tolerance (cosine={:.6}, max_abs_diff={:.6}, nonfinite={})",
                    lm.cosine_similarity, lm.max_abs_diff, lm.nonfinite_count
                ));
            }
            if first_failing_layer.is_some()
                || overall_cos_failed
                || overall_abs_failed
                || !all_finite
            {
                let d0 = first_failing_layer.unwrap_or(0) * layer_dim;
                let (mut worst_tok, mut worst_cos, mut worst_abs) = (0usize, f64::INFINITY, -1.0_f32);
                for t in 0..seq_len {
                    let (cos, max_abs, _, nonfinite) =
                        slice_diff_stats(&a, &b, hidden_dim, t..(t + 1), d0..(d0 + layer_dim));
                    if nonfinite > 0 || !cos_ok(cos) || !abs_ok(max_abs) {
                        first_failing_token = Some(t);
                        break;
                    }
                    if overall_abs_failed && max_abs > worst_abs {
                        (worst_abs, worst_tok) = (max_abs, t);
                    } else if !overall_abs_failed && cos < worst_cos {
                        (worst_cos, worst_tok) = (cos, t);
                    }
                }
                first_failing_token = first_failing_token.or(Some(worst_tok));
            }
        }
    }

    TeParityQualification {
        passed: failure_reasons.is_empty(),
        metrics,
        tags_match,
        num_layers: cfg.num_layers,
        first_failing_layer,
        first_failing_token,
        per_layer,
        failure_reasons,
    }
}

// ============================================================================
// 5. Deterministic Unit Tests (`cr-445`)
// ============================================================================

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::Write as _;
    use std::path::Path;

    use strassen::SmArch;
    use strassen::tokenizer::Tokenizer;
    use qwen_lm::arch::{QWEN3_ARCH, QWEN3_VL_ARCH};
    use qwen_lm::qwen3::{self, Qwen3Config};
    use qwen_lm::qwen3_vl::{self, Qwen3VlConfig};
    use strassen_model::native_llm::MountedArchFacts;
    use strassen_model::TextEncodeRgbImage;
    use tensorfs::format::{
        ALIGN, Body, ClassRef, Component, Dtype as CozyDtype, Header, Location, Metadata,
        Tensor as CozyTensor,
    };

    use super::*;

    fn write_minimal_gguf_header(path: &Path, arch: &str) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, arch);
        let aligned = buf.len().next_multiple_of(32);
        buf.resize(aligned, 0);
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&buf).unwrap();
    }

    fn build_synthetic_cozytensors_ckpt(
        dir: &Path,
        model_type: &str,
        architecture_class: &str,
    ) -> Arc<Checkpoint> {
        let store = tensorfs::store::Store::shared(dir).unwrap();
        let mut chunk = vec![0u8; ALIGN as usize];
        chunk[..32].fill(0x3f);
        let chunk_ref = store.put_bytes(&chunk).unwrap();
        let cfg_map = serde_json::json!({
            "architectures": [architecture_class],
            "model_type": model_type,
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "intermediate_size": 16,
            "vocab_size": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0
        })
        .as_object()
        .unwrap()
        .clone();
        let comp = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("transformers", "4.57.0", architecture_class),
            config: cfg_map,
            tensors: vec![CozyTensor {
                key: "model.embed_tokens.weight".into(),
                dtype: CozyDtype::F32,
                shape: vec![2, 4],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 32,
                }),
            }],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let hdr = Header::new(vec![chunk_ref], None, vec![comp], Metadata::new()).unwrap();
        let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        Arc::new(store.checkpoint(&href).unwrap())
    }

    fn tiny_native_qwen3_service(layers: usize, seed: usize) -> (Arc<Engine>, Arc<StrassenNativeTeService>) {
        tiny_native_qwen3_service_with_cap(layers, seed, None)
    }

    fn tiny_native_qwen3_service_with_cap(
        layers: usize,
        seed: usize,
        vram_cap_bytes: Option<u64>,
    ) -> (Arc<Engine>, Arc<StrassenNativeTeService>) {
        let engine = Engine::cpu(SmArch::Sm120);
        let hidden = 8usize;
        let head_dim = 4usize;
        let heads = 2usize;
        let kv_heads = 1usize;
        let inter = 16usize;
        let vocab = 16usize;

        let store = Arc::new(CheckpointWeightStore::new());
        let fill = |n: usize, bias: f32, tag: usize| -> Vec<f32> {
            (0..n)
                .map(|i| bias + (((i + seed * 13 + tag * 7) % 19) as f32 - 9.0) * 0.01)
                .collect()
        };
        store
            .insert_f32(TE_SLOT_NAME, "token_embd.weight", [vocab, hidden], &fill(vocab * hidden, 0.1, 1))
            .unwrap();
        for l in 0..layers {
            let p = format!("blk.{l}");
            store.insert_f32(TE_SLOT_NAME, format!("{p}.attn_norm.weight"), [hidden], &vec![1.0; hidden]).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.attn_q.weight"), [heads * head_dim, hidden], &fill(heads * head_dim * hidden, 0.02, 10 + l)).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.attn_k.weight"), [kv_heads * head_dim, hidden], &fill(kv_heads * head_dim * hidden, 0.02, 20 + l)).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.attn_v.weight"), [kv_heads * head_dim, hidden], &fill(kv_heads * head_dim * hidden, 0.02, 30 + l)).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.attn_q_norm.weight"), [head_dim], &vec![1.0; head_dim]).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.attn_k_norm.weight"), [head_dim], &vec![1.0; head_dim]).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.attn_output.weight"), [hidden, heads * head_dim], &fill(hidden * heads * head_dim, 0.02, 40 + l)).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.ffn_norm.weight"), [hidden], &vec![1.0; hidden]).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.ffn_gate.weight"), [inter, hidden], &fill(inter * hidden, 0.02, 50 + l)).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.ffn_up.weight"), [inter, hidden], &fill(inter * hidden, 0.02, 60 + l)).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.ffn_down.weight"), [hidden, inter], &fill(hidden * inter, 0.02, 70 + l)).unwrap();
        }
        store.insert_f32(TE_SLOT_NAME, "output_norm.weight", [hidden], &vec![1.0; hidden]).unwrap();

        let cfg = Qwen3Config {
            layers,
            hidden_size: hidden,
            heads,
            kv_heads,
            head_dim,
            intermediate_size: inter,
            vocab_size: vocab,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            tie_word_embeddings: false,
            fused_qkv: false,
            qkv_bias: false,
            max_position_embeddings: None,
        };
        let tokenizer = Tokenizer::from_whitespace_vocab(&[
            "red", "fox", "over", "snowy", "ridge", "hello", "world", "alpha", "beta", "gamma",
            "delta", "one", "two", "three", "four", "five",
        ]);
        let mounted = MountedNativeLlm {
            spec: &QWEN3_ARCH,
            arch_id: "qwen3",
            model: &qwen3::MODEL,
            config_json: serde_json::to_value(&cfg).unwrap(),
            tokenizer,
            facts: MountedArchFacts {
                declared_layers: layers,
                retained_layers: layers,
                hidden_size: hidden,
                kv_heads,
                vocab_size: vocab,
                has_vision: false,
                video_sample_fps: None,
                eos_token_ids: Vec::new(),
                has_mtp_draft: false,
            },
            declared_layers: layers,
            retained_layers: layers,
            hidden_size: hidden,
            has_vision: false,
            has_output_norm: true,
            uses_gguf_keys: true,
            approx_weight_bytes: 16 * 1024,
        };
        let svc = StrassenNativeTeService::from_mounted(
            Arc::clone(&engine),
            store,
            mounted,
            vram_cap_bytes,
            false,
        )
        .unwrap();
        (engine, Arc::new(svc))
    }

    fn tiny_native_qwen3vl_text_service(layers: usize) -> (Arc<Engine>, Arc<StrassenNativeTeService>) {
        let engine = Engine::cpu(SmArch::Sm120);
        let hidden = 8usize;
        let head_dim = 4usize;
        let heads = 2usize;
        let kv_heads = 1usize;
        let inter = 16usize;
        let vocab = 16usize;

        let store = Arc::new(CheckpointWeightStore::new());
        store
            .insert_f32(TE_SLOT_NAME, "token_embd.weight", [vocab, hidden], &vec![0.1; vocab * hidden])
            .unwrap();
        for l in 0..layers {
            let p = format!("blk.{l}");
            store.insert_f32(TE_SLOT_NAME, format!("{p}.attn_norm.weight"), [hidden], &vec![1.0; hidden]).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.attn_q.weight"), [heads * head_dim, hidden], &vec![0.02; heads * head_dim * hidden]).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.attn_k.weight"), [kv_heads * head_dim, hidden], &vec![0.02; kv_heads * head_dim * hidden]).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.attn_v.weight"), [kv_heads * head_dim, hidden], &vec![0.02; kv_heads * head_dim * hidden]).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.attn_q_norm.weight"), [head_dim], &vec![1.0; head_dim]).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.attn_k_norm.weight"), [head_dim], &vec![1.0; head_dim]).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.attn_output.weight"), [hidden, heads * head_dim], &vec![0.02; hidden * heads * head_dim]).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.ffn_norm.weight"), [hidden], &vec![1.0; hidden]).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.ffn_gate.weight"), [inter, hidden], &vec![0.02; inter * hidden]).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.ffn_up.weight"), [inter, hidden], &vec![0.02; inter * hidden]).unwrap();
            store.insert_f32(TE_SLOT_NAME, format!("{p}.ffn_down.weight"), [hidden, inter], &vec![0.02; hidden * inter]).unwrap();
        }
        let cfg = Qwen3VlConfig {
            vocab_size: vocab,
            output_vocab_size: None,
            missing_low_vocab_ids: 0,
            hidden_size: hidden,
            layers,
            heads,
            kv_heads,
            head_dim,
            intermediate_size: inter,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            mrope_sections: [2, 0, 0, 0],
            tie_word_embeddings: false,
            deepstack_layers: 0,
            max_position_embeddings: None,
            vision: None,
        };
        let tokenizer = Tokenizer::from_whitespace_vocab(&[
            "red", "fox", "over", "snowy", "ridge", "hello", "world", "alpha", "beta", "gamma",
            "delta", "one", "two", "three", "four", "five",
        ]);
        let mounted = MountedNativeLlm {
            spec: &QWEN3_VL_ARCH,
            arch_id: "qwen3_vl",
            model: &qwen3_vl::MODEL,
            config_json: serde_json::to_value(&cfg).unwrap(),
            tokenizer,
            facts: MountedArchFacts {
                declared_layers: layers,
                retained_layers: layers,
                hidden_size: hidden,
                kv_heads,
                vocab_size: vocab,
                has_vision: false,
                video_sample_fps: None,
                eos_token_ids: Vec::new(),
                has_mtp_draft: false,
            },
            declared_layers: layers,
            retained_layers: layers,
            hidden_size: hidden,
            has_vision: false,
            has_output_norm: false,
            uses_gguf_keys: true,
            approx_weight_bytes: 16 * 1024,
        };
        let svc = StrassenNativeTeService::from_mounted(
            Arc::clone(&engine),
            store,
            mounted,
            None,
            false,
        )
        .unwrap();
        (engine, Arc::new(svc))
    }

    #[test]
    fn eligibility_accepts_qualified_qwen3_family_on_cuda_and_refuses_unqualified_or_non_cuda() {
        use NativeTeUnavailableReason as R;
        let dir = tempfile::tempdir().unwrap();
        let ck_src = |sub: &str, mt: &str, cls: &str| {
            let sub_dir = dir.path().join(sub);
            let ck = build_synthetic_cozytensors_ckpt(&sub_dir, mt, cls);
            ResolvedNativeTeSource::Cozytensors {
                checkpoint: ck,
                component: Some("text_encoder".into()),
                fingerprint: format!("fp-{sub}"),
            }
        };
        let qwen3_src = ck_src("qwen3", "qwen3", "Qwen3Model");
        let qwen3vl_src = ck_src("qwen3vl", "qwen3_vl", "Qwen3VLForConditionalGeneration");
        let qwen35_src = ck_src("qwen35", "qwen3_5", "Qwen3_5Model");
        let gemma4_src = ck_src("gemma4", "gemma4", "Gemma4ForConditionalGeneration");
        let mistral3_src = ck_src("mistral3", "mistral3", "Mistral3Model");
        let qwen4_src = ck_src("qwen4", "qwen4exp", "Qwen4ExpForCausalLM");
        let unknown_src = ck_src("gemma3", "gemma3", "Gemma3ForCausalLM");

        let reason = |e: NativeTeEligibility| match e {
            NativeTeEligibility::Unavailable { reason, .. } => Some(reason),
            NativeTeEligibility::Eligible { .. } => None,
        };

        // 1. Real-GPU-qualified Qwen3, Qwen3Vl, Qwen35 `.cozytensors` on CUDA are Eligible!
        assert_eq!(
            evaluate_native_te_eligibility_with_env(true, false, true, true, Some(&qwen3_src)),
            NativeTeEligibility::Eligible {
                arch: DetectedTeArch::Qwen3,
                source: NativeTeSourceKind::CozytensorsCheckpoint,
            }
        );
        assert_eq!(
            evaluate_native_te_eligibility_with_env(true, false, true, true, Some(&qwen3vl_src)),
            NativeTeEligibility::Eligible {
                arch: DetectedTeArch::Qwen3Vl,
                source: NativeTeSourceKind::CozytensorsCheckpoint,
            }
        );
        assert_eq!(
            evaluate_native_te_eligibility_with_env(true, false, true, true, Some(&qwen35_src)),
            NativeTeEligibility::Eligible {
                arch: DetectedTeArch::Qwen35,
                source: NativeTeSourceKind::CozytensorsCheckpoint,
            }
        );

        // 2. Non-CUDA (CPU or macOS) and missing sources stay refused honestly.
        assert_eq!(
            reason(evaluate_native_te_eligibility_with_env(true, true, true, true, Some(&qwen3_src))),
            Some(R::NonCudaBackend)
        );
        assert_eq!(
            reason(evaluate_native_te_eligibility_with_env(true, false, false, true, Some(&qwen3_src))),
            Some(R::NonCudaBackend)
        );
        assert_eq!(
            reason(evaluate_native_te_eligibility_with_env(false, false, true, true, Some(&qwen3_src))),
            Some(R::NonCudaBackend)
        );
        assert_eq!(
            reason(evaluate_native_te_eligibility_with_env(true, false, true, true, None)),
            Some(R::MissingCheckpointSource)
        );

        // 3. Unqualified candidates (`Gemma4`, `Mistral3`), unsupported (`Qwen4Exp`), and unknown
        //    (`gemma3`) architectures stay refused honestly with LlmUnavailable!
        assert_eq!(
            reason(evaluate_native_te_eligibility_with_env(true, false, true, true, Some(&gemma4_src))),
            Some(R::ParityUnverified)
        );
        assert_eq!(
            reason(evaluate_native_te_eligibility_with_env(true, false, true, true, Some(&mistral3_src))),
            Some(R::ParityUnverified)
        );
        assert_eq!(
            reason(evaluate_native_te_eligibility_with_env(true, false, true, true, Some(&qwen4_src))),
            Some(R::UnsupportedArchitecture)
        );
        assert_eq!(
            reason(evaluate_native_te_eligibility_with_env(true, false, true, true, Some(&unknown_src))),
            Some(R::UnsupportedCheckpointFormat)
        );

        // 4. Production allowlist contains exactly Qwen3, Qwen3Vl, Qwen35.
        assert!(is_native_te_arch_eligible(DetectedTeArch::Qwen3));
        assert!(is_native_te_arch_eligible(DetectedTeArch::Qwen3Vl));
        assert!(is_native_te_arch_eligible(DetectedTeArch::Qwen35));
        assert!(!is_native_te_arch_eligible(DetectedTeArch::Gemma4));
        assert!(!is_native_te_arch_eligible(DetectedTeArch::Mistral3));
        assert!(!is_native_te_arch_eligible(DetectedTeArch::Qwen25Vl));
        assert!(!is_native_te_arch_eligible(DetectedTeArch::Qwen4Exp));
        assert!(!is_native_te_arch_eligible(DetectedTeArch::Other("qwen3_5_moe")));

        // 5. Standalone GGUF files: qualified Qwen3/Qwen3-VL/Qwen3.5 are Eligible when CUDA ggml
        //    ops are available, refused when ggml ops are absent, and unqualified Gemma4 stays refused.
        let gguf_qwen3 = dir.path().join("qwen3.gguf");
        write_minimal_gguf_header(&gguf_qwen3, "qwen3");
        let gguf_qwen3_src = ResolvedNativeTeSource::GgufFile {
            path: gguf_qwen3,
            fingerprint: "fp-gguf-q3".into(),
        };
        assert_eq!(
            evaluate_native_te_eligibility_with_env(true, false, true, true, Some(&gguf_qwen3_src)),
            NativeTeEligibility::Eligible {
                arch: DetectedTeArch::Qwen3,
                source: NativeTeSourceKind::GgufFile,
            }
        );
        assert_eq!(
            reason(evaluate_native_te_eligibility_with_env(
                true,
                false,
                true,
                false,
                Some(&gguf_qwen3_src),
            )),
            Some(R::CudaGgmlOpsUnavailable)
        );

        let gguf_gemma4 = dir.path().join("gemma4.gguf");
        write_minimal_gguf_header(&gguf_gemma4, "gemma4");
        let gguf_src = ResolvedNativeTeSource::GgufFile {
            path: gguf_gemma4.clone(),
            fingerprint: "fp-gguf-g4".into(),
        };
        assert_eq!(gguf_src.inspect_arch().unwrap(), DetectedTeArch::Gemma4);
        assert_eq!(
            reason(evaluate_native_te_eligibility_with_env(true, false, true, true, Some(&gguf_src))),
            Some(R::ParityUnverified)
        );
        let binding = TeBinding {
            snapshot: gguf_gemma4,
            ..TeBinding::default()
        };
        assert_eq!(check_te_binding_servable(&binding, &[]), Err(LlmUnavailable));
    }

    #[test]
    fn native_adapter_dispatches_strassen_llm_with_zero_ipc_and_normalizes_2d_outputs() {
        let (engine, native_svc) = tiny_native_qwen3_service(3, 101);
        let d = native_svc.mounted().hidden_size;

        let adapter = NativeTeAdapter::new(
            Arc::clone(&engine),
            TeBinding::default(),
            None,
            &[],
            "Anima-Qwen3",
        )
        .with_test_native_service(Arc::clone(&native_svc));

        assert!(adapter.eligibility().is_eligible());
        assert!(!adapter.is_disjoint_from_device(engine.device_ordinal()));

        // 1. BF16 multi-layer concat request -> 2D `[S, 2*D]` BF16 bytes
        let req_bf16 = TextEncodeRequest::new("red fox over snowy ridge", 64)
            .with_layer_indices(vec![0, -1])
            .with_chat_template_tokens(false, false)
            .with_expected_hidden_dim(2 * d);
        let out_bf16 = adapter.encode(&req_bf16).unwrap();
        assert_eq!(out_bf16.shape, vec![5, 2 * d]);
        assert!(out_bf16.hidden_states_bf16.is_some());
        assert_eq!(out_bf16.to_bf16_bytes().len(), 5 * 2 * d * 2);
        assert_eq!(adapter.native_dispatch_count(), 1);

        // 2. FP32 request -> 2D `[S, 2*D]` FP32 vec
        let req_f32 = TextEncodeRequest::new("red fox over snowy ridge", 64)
            .with_layer_indices(vec![0, 2])
            .with_chat_template_tokens(false, false)
            .with_dtype("f32");
        let out_f32 = adapter.encode(&req_f32).unwrap();
        assert_eq!(out_f32.shape, vec![5, 2 * d]);
        assert!(out_f32.hidden_states_bf16.is_none());
        assert_eq!(out_f32.hidden_states.len(), 5 * 2 * d);
        assert_eq!(adapter.native_dispatch_count(), 2);

        // 3. Batch CFG encode executes natively on the same cached TE
        let batch = adapter.encode_batch(&[req_bf16.clone(), req_f32]).unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(adapter.native_dispatch_count(), 4);

        // 4. Text-only `encode_with_tags` emits all `1u8` text tags natively!
        let (tagged_out, tags) = adapter.encode_with_tags(&req_bf16).unwrap();
        assert_eq!(tags, vec![1u8; tagged_out.token_count]);
        assert_eq!(adapter.native_dispatch_count(), 5);

        // 5. `pad_multiple` right-pads hidden states and binary mask cleanly (FLUX.3 Klein pattern)!
        let req_pad = TextEncodeRequest::new("red fox over", 64)
            .with_layer_indices(vec![1, 2])
            .with_hf_hidden_state_index(true)
            .with_pad_multiple(8)
            .with_chat_template_tokens(false, false);
        let out_pad = adapter.encode(&req_pad).unwrap();
        assert_eq!(out_pad.shape, vec![8, 2 * d]);
        assert_eq!(out_pad.attention_mask.as_deref(), Some(&[1, 1, 1, 0, 0, 0, 0, 0][..]));
    }

    #[test]
    fn truncated_pre_norm_qwen3vl_without_output_norm_encodes_block_tap_cleanly() {
        // Exercises MiniMax-H3's exact pattern (`retained_layers` with stripped `output_norm`).
        let (engine, svc) = tiny_native_qwen3vl_text_service(3);
        let d = svc.mounted().hidden_size;
        let adapter = NativeTeAdapter::new(
            Arc::clone(&engine),
            TeBinding::default(),
            None,
            &[],
            "MiniMax-H3",
        )
        .with_test_native_service(svc);

        let req = TextEncodeRequest::new("red fox over", 0)
            .with_layer_indices(vec![2])
            .with_max_layer(3)
            .with_chat_template_tokens(false, true)
            .with_qwen3vl_mode("t2va")
            .with_expected_hidden_dim(d);
        let (out, tags) = adapter.encode_with_tags(&req).unwrap();
        assert_eq!(out.shape, vec![3, d]);
        assert_eq!(tags, vec![1u8; 3]);
    }

    #[test]
    fn unservable_requests_fail_with_llm_unavailable() {
        let (engine, native_svc) = tiny_native_qwen3_service(2, 202);
        let d = native_svc.mounted().hidden_size;

        // 1. Multimodal request on text-only Qwen3 (`has_vision == false`) fails honestly.
        let adapter = NativeTeAdapter::new(
            Arc::clone(&engine),
            TeBinding::default(),
            None,
            &[],
            "Qwen-Image-2",
        )
        .with_test_native_service(Arc::clone(&native_svc));
        let img = TextEncodeRgbImage::new(4, 4, vec![64u8; 4 * 4 * 3], None);
        let mm_req = TextEncodeRequest::new("Picture 1: <__media__> edit", 64).with_images(vec![img]);
        assert!(matches!(
            adapter.encode(&mm_req),
            Err(ModelError::LlmUnavailable(LlmUnavailable))
        ));
        assert_eq!(adapter.native_dispatch_count(), 0);

        // 2. A CPU engine is never eligible: every entry point fails with the typed error.
        let cpu = NativeTeAdapter::new(
            Arc::clone(&engine),
            TeBinding::default(),
            None,
            &[],
            "Anima-CPU",
        );
        assert!(!cpu.eligibility().is_eligible());
        let req = TextEncodeRequest::new("hello", 16).with_expected_hidden_dim(d);
        assert!(matches!(cpu.encode(&req), Err(ModelError::LlmUnavailable(_))));
        assert!(matches!(
            cpu.encode_with_tags(&req),
            Err(ModelError::LlmUnavailable(_))
        ));
        assert!(matches!(
            cpu.encode_batch(&[req.clone(), req.clone().with_drop_idx(1)]),
            Err(ModelError::LlmUnavailable(_))
        ));
        assert_eq!(cpu.native_dispatch_count(), 0);

        // 3. Explicit empty-prompt zeros is the model's own semantics, not a substitute.
        let mut empty = TextEncodeRequest::new("", 16).with_expected_hidden_dim(d);
        empty.empty_prompt_zeros = true;
        assert_eq!(cpu.encode(&empty).unwrap().shape, vec![1, d]);
    }

    #[test]
    fn shared_native_te_cache_reuses_same_key_and_evicts_cleanly_on_clear_or_key_change() {
        let (engine, svc1) = tiny_native_qwen3_service(2, 301);
        let (_, svc2) = tiny_native_qwen3vl_text_service(2);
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

        cache.insert(key2.clone(), Arc::clone(&svc2));
        assert!(cache.get(&key1).is_none());
        assert!(Arc::ptr_eq(&cache.get(&key2).unwrap(), &svc2));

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

    #[test]
    fn stage_memo_short_circuits_native_strassen_llm_te_on_repeat_prompt() {
        use crate::stage_memo::{StageMemoCache, StageMemoClient};

        let (engine, svc) = tiny_native_qwen3_service(2, 404);
        let d = svc.mounted().hidden_size;
        let settings = Some(executor_api::MemoSettings {
            process_bytes: 4 * 1024 * 1024,
            entry_bytes: 1024 * 1024,
        });
        let cache = StageMemoCache::new();
        cache.configure(settings);
        let client = Arc::new(StageMemoClient::for_invoke(
            cache,
            None,
            None,
            settings,
            "test-cpu".into(),
            None,
        ));
        let binding = TeBinding {
            snapshot: PathBuf::from("sha256:test"),
            weights_fingerprint: Some("fp-memo-qwen3".into()),
            stage_memo: StageMemoHandle(Some(client)),
            ..TeBinding::default()
        };
        let adapter = NativeTeAdapter::new(
            Arc::clone(&engine),
            binding,
            None,
            &[],
            "NativeTeMemo",
        )
        .with_test_native_service(svc);

        let req = TextEncodeRequest::new("red fox over", 64)
            .with_layer_indices(vec![0, 1])
            .with_chat_template_tokens(false, false)
            .with_expected_hidden_dim(2 * d);

        let (out1, tags1) = adapter.encode_with_tags(&req).unwrap();
        assert_eq!(adapter.native_dispatch_count(), 1);
        assert_eq!(adapter.memo_hit_count(), 0);

        let (out2, tags2) = adapter.encode_with_tags(&req).unwrap();
        assert_eq!(adapter.native_dispatch_count(), 1);
        assert_eq!(adapter.memo_hit_count(), 1);
        assert_eq!(out1.to_bf16_bytes(), out2.to_bf16_bytes());
        assert_eq!(tags1, tags2);
    }

    fn make_stage_memo_binding(fingerprint: &str) -> TeBinding {
        use crate::stage_memo::{StageMemoCache, StageMemoClient};

        let settings = Some(executor_api::MemoSettings {
            process_bytes: 4 * 1024 * 1024,
            entry_bytes: 1024 * 1024,
        });
        let cache = StageMemoCache::new();
        cache.configure(settings);
        let client = Arc::new(StageMemoClient::for_invoke(
            cache,
            None,
            None,
            settings,
            "test-cpu".into(),
            None,
        ));
        TeBinding {
            snapshot: PathBuf::from("sha256:test"),
            weights_fingerprint: Some(fingerprint.into()),
            stage_memo: StageMemoHandle(Some(client)),
            ..TeBinding::default()
        }
    }

    fn make_parent_session(
        engine: Arc<Engine>,
        cancel: strassen::author::CancelToken,
    ) -> AuthorSession {
        let budget = HardwareBudget {
            usable_vram_bytes: 64 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let init_spec = RequestSpec::new(1, OperationId::new("test", "parent"), budget);
        let mut sess = AuthorSession::new(engine, init_spec.clone());
        sess.rebind_weights(Arc::new(CheckpointWeightStore::new()));
        {
            let mut host = SessionRequestHost::new(&mut sess);
            with_request(&mut host, |r| {
                block_on(async move {
                    let x = r
                        .import(HostTensor::from_f32(&[1.0; 16], [16]).unwrap())
                        .await
                        .unwrap();
                    let _ = r.compute(&x, |ops, t| ops.scale(t, 2.0)).await.unwrap();
                });
            });
        }
        sess.set_request_spec(init_spec.with_cancel_token(cancel));
        sess
    }

    #[test]
    fn stage_memo_hit_on_single_and_batch_never_loads_te_or_drains_parent() {
        let (engine, svc) = tiny_native_qwen3_service(2, 505);
        let d = svc.mounted().hidden_size;
        let binding = make_stage_memo_binding("fp-hit-no-load");
        let req1 = TextEncodeRequest::new("red fox over", 64)
            .with_layer_indices(vec![0, 1])
            .with_chat_template_tokens(false, false)
            .with_expected_hidden_dim(2 * d);
        let req2 = TextEncodeRequest::new("snowy ridge alpha", 64)
            .with_layer_indices(vec![0, 1])
            .with_chat_template_tokens(false, false)
            .with_expected_hidden_dim(2 * d);

        // Prime both entries into `stage_memo`.
        let primer = NativeTeAdapter::new(
            Arc::clone(&engine),
            binding.clone(),
            None,
            &[],
            "Primer",
        )
        .with_test_native_service(svc);
        let (primed1, primed_tags1) = primer.encode_with_tags(&req1).unwrap();
        let (primed2, _) = primer.encode_with_tags(&req2).unwrap();
        assert_eq!(primer.native_dispatch_count(), 2);

        // Second adapter has NO native service and NO resolved source: calling
        // `resolve_or_load_native_service` would fail with `LlmUnavailable`.
        let te_cache = SharedNativeTeCache::new();
        let adapter = NativeTeAdapter::new(
            Arc::clone(&engine),
            binding,
            Some(&te_cache),
            &[],
            "HitOnly",
        )
        .with_test_eligible_without_source();
        let mut parent = make_parent_session(Arc::clone(&engine), strassen::author::CancelToken::new());
        assert!(parent.backend().allocated_arena_bytes() > 0);
        let drains_before = parent.stats().drain_count;

        let mut stages = Vec::new();
        let mut on_stage = |s: &str| stages.push(s.to_owned());
        let (hit1, hit_tags1) = adapter
            .encode_with_tags_scoped(&req1, &mut on_stage, Some(&mut parent.encoder_parent()))
            .unwrap();
        assert_eq!(hit1.to_bf16_bytes(), primed1.to_bf16_bytes());
        assert_eq!(hit_tags1, primed_tags1);
        assert_eq!(stages, vec!["encoding prompt"]);

        let batch_hits = adapter
            .encode_batch_scoped(
                &[req1.clone(), req2.clone()],
                Some(&mut parent.encoder_parent()),
            )
            .unwrap();
        assert_eq!(batch_hits.len(), 2);
        assert_eq!(batch_hits[0].to_bf16_bytes(), primed1.to_bf16_bytes());
        assert_eq!(batch_hits[1].to_bf16_bytes(), primed2.to_bf16_bytes());

        assert_eq!(adapter.native_dispatch_count(), 0);
        assert_eq!(adapter.memo_hit_count(), 3);
        assert!(!te_cache.is_populated());
        assert_eq!(parent.stats().drain_count, drains_before);
        assert!(parent.backend().allocated_arena_bytes() > 0);
    }

    #[test]
    fn cancelled_parent_during_miss_returns_cancelled_without_committing_stage_memo() {
        let (engine, svc) = tiny_native_qwen3_service(2, 606);
        let d = svc.mounted().hidden_size;
        let binding = make_stage_memo_binding("fp-cancel-no-commit");
        let req1 = TextEncodeRequest::new("alpha beta gamma", 64)
            .with_layer_indices(vec![0, 1])
            .with_chat_template_tokens(false, false)
            .with_expected_hidden_dim(2 * d);
        let req2 = TextEncodeRequest::new("delta one two", 64)
            .with_layer_indices(vec![0, 1])
            .with_chat_template_tokens(false, false)
            .with_expected_hidden_dim(2 * d);

        // 1. Pre-cancelled parent fails with `Cancelled` BEFORE loading TE service on single + batch.
        let pre_cancel = strassen::author::CancelToken::new();
        pre_cancel.cancel();
        let mut pre_parent = make_parent_session(Arc::clone(&engine), pre_cancel);
        let no_load = NativeTeAdapter::new(
            Arc::clone(&engine),
            binding.clone(),
            None,
            &[],
            "PreCancelled",
        )
        .with_test_eligible_without_source();
        let mut noop_stage = |_: &str| {};
        assert!(matches!(
            no_load.encode_with_tags_scoped(
                &req1,
                &mut noop_stage,
                Some(&mut pre_parent.encoder_parent()),
            ),
            Err(ModelError::Cancelled)
        ));
        assert!(matches!(
            no_load.encode_batch_scoped(
                &[req1.clone(), req2.clone()],
                Some(&mut pre_parent.encoder_parent()),
            ),
            Err(ModelError::Cancelled)
        ));
        assert_eq!(no_load.native_dispatch_count(), 0);

        // 2. Parent cancelled mid-miss (after stage_memo claim & service resolution) returns
        //    `Cancelled` and MUST NOT commit to `stage_memo`.
        let mid_cancel = strassen::author::CancelToken::new();
        let cancel_trigger = mid_cancel.clone();
        let mut mid_parent = make_parent_session(Arc::clone(&engine), mid_cancel);
        let adapter = NativeTeAdapter::new(
            Arc::clone(&engine),
            binding,
            None,
            &[],
            "MidCancel",
        )
        .with_test_native_service(svc);
        let mut trip_on_stage = |stage: &str| {
            if stage == "encoding prompt" {
                cancel_trigger.cancel();
            }
        };
        assert!(matches!(
            adapter.encode_with_tags_scoped(
                &req1,
                &mut trip_on_stage,
                Some(&mut mid_parent.encoder_parent()),
            ),
            Err(ModelError::Cancelled)
        ));
        assert_eq!(adapter.native_dispatch_count(), 0);
        assert_eq!(adapter.memo_hit_count(), 0);

        // Follow-up uncancelled encode MUST miss `stage_memo` (proving cancelled miss was not
        // committed), dispatch once, and then hit on the subsequent call.
        let (out1, _) = adapter.encode_with_tags(&req1).unwrap();
        assert_eq!(adapter.native_dispatch_count(), 1);
        assert_eq!(adapter.memo_hit_count(), 0);

        let (out2, _) = adapter.encode_with_tags(&req1).unwrap();
        assert_eq!(adapter.native_dispatch_count(), 1);
        assert_eq!(adapter.memo_hit_count(), 1);
        assert_eq!(out1.to_bf16_bytes(), out2.to_bf16_bytes());
    }

    #[test]
    fn mixed_hit_miss_batch_dispatches_only_misses_and_keeps_weights_warm_mid_batch() {
        let cap = Some(64 * 1024 * 1024);
        let (engine, svc) = tiny_native_qwen3_service_with_cap(2, 707, cap);
        let d = svc.mounted().hidden_size;
        let binding = make_stage_memo_binding("fp-mixed-batch");

        let req_hit = TextEncodeRequest::new("red fox over", 64)
            .with_layer_indices(vec![0, 1])
            .with_chat_template_tokens(false, false)
            .with_expected_hidden_dim(2 * d);
        let req_miss_a = TextEncodeRequest::new("snowy ridge alpha", 64)
            .with_layer_indices(vec![0, 1])
            .with_chat_template_tokens(false, false)
            .with_expected_hidden_dim(2 * d);
        let req_miss_b = TextEncodeRequest::new("beta gamma delta", 64)
            .with_layer_indices(vec![0, 1])
            .with_chat_template_tokens(false, false)
            .with_expected_hidden_dim(2 * d);

        // Prime `req_hit` using a separate service instance so `svc` starts cold.
        let (_, prime_svc) = tiny_native_qwen3_service_with_cap(2, 707, cap);
        let primer = NativeTeAdapter::new(
            Arc::clone(&engine),
            binding.clone(),
            None,
            &[],
            "MixedPrimer",
        )
        .with_test_native_service(prime_svc);
        let primed_hit = primer.encode(&req_hit).unwrap();
        assert_eq!(primer.native_dispatch_count(), 1);

        let adapter = NativeTeAdapter::new(
            Arc::clone(&engine),
            binding,
            None,
            &[],
            "MixedBatch",
        )
        .with_test_native_service(Arc::clone(&svc));
        let mut parent = make_parent_session(Arc::clone(&engine), strassen::author::CancelToken::new());

        // 5-item batch: [hit, miss_a, dup_hit, miss_b, dup_miss_a] -> exactly 2 native dispatches!
        let outs = adapter
            .encode_batch_scoped(
                &[
                    req_hit.clone(),
                    req_miss_a.clone(),
                    req_hit.clone(),
                    req_miss_b.clone(),
                    req_miss_a.clone(),
                ],
                Some(&mut parent.encoder_parent()),
            )
            .unwrap();
        assert_eq!(outs.len(), 5);
        assert_eq!(outs[0].to_bf16_bytes(), primed_hit.to_bf16_bytes());
        assert_eq!(outs[2].to_bf16_bytes(), outs[0].to_bf16_bytes());
        assert_eq!(outs[4].to_bf16_bytes(), outs[1].to_bf16_bytes());
        assert_ne!(outs[1].to_bf16_bytes(), outs[3].to_bf16_bytes());
        assert_eq!(adapter.native_dispatch_count(), 2);
        assert_eq!(adapter.memo_hit_count(), 1);

        // Verify mid-batch weight retention (miss #2 hit warm pinned weights with 0 B re-upload)
        // AND single final post-encode eviction under the active `vram_cap_bytes`.
        {
            let sess = svc.session.lock().unwrap();
            assert!(
                sess.stats().warm_prepare_hits >= 1,
                "second miss in batch must reuse pinned TE weights instead of thrashing"
            );
            assert_eq!(sess.stats().pinned_bytes_uploaded_last_run, 0);
            assert_eq!(
                sess.backend().resident_pinned_bytes(),
                0,
                "capped batch must evict pinned TE weights once on exit"
            );
        }

        // Re-running the entire mixed batch now resolves 100% from `stage_memo` (0 new dispatches).
        let outs_repeat = adapter
            .encode_batch_scoped(
                &[req_hit, req_miss_a, req_miss_b],
                Some(&mut parent.encoder_parent()),
            )
            .unwrap();
        assert_eq!(outs_repeat.len(), 3);
        assert_eq!(adapter.native_dispatch_count(), 2);
    }

    #[test]
    fn scoped_te_budget_accounts_for_live_tensors_tighter_cap_cross_device_and_oom_restore() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        let base = HardwareBudget {
            usable_vram_bytes: 20 * GIB,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 16.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let caller_capped = HardwareBudget {
            usable_vram_bytes: 5 * GIB,
            vram_cap_bytes: Some(6 * GIB),
            pcie_h2d_gbps: 16.0,
            steps: 10,
            block_compute_ms_hint: 1.0,
        };

        // 1. Cross-device caller leaves TE budget, cap, oom_limit, and headroom untouched.
        let cross = resolve_scoped_te_budget(
            base,
            Some(ScopedCallerBudget {
                same_cuda_device: false,
                caller_budget: caller_capped,
                caller_live_tensor_bytes: 4 * GIB,
                caller_resume_headroom: 512 * MIB,
            }),
        )
        .unwrap();
        assert_eq!(cross.budget.usable_vram_bytes, 20 * GIB);
        assert_eq!(cross.budget.vram_cap_bytes, None);
        assert_eq!(cross.oom_limit_bytes, None);
        assert!(!cross.has_vram_cap);
        assert_eq!(cross.resume_headroom, 20 * GIB);

        // 2. Same-device caller subtracts live un-evictable tensors and propagates tighter cap.
        let same = resolve_scoped_te_budget(
            base,
            Some(ScopedCallerBudget {
                same_cuda_device: true,
                caller_budget: caller_capped,
                caller_live_tensor_bytes: 1 * GIB,
                caller_resume_headroom: 2 * GIB,
            }),
        )
        .unwrap();
        assert_eq!(same.budget.usable_vram_bytes, 4 * GIB);
        assert_eq!(same.budget.vram_cap_bytes, Some(5 * GIB));
        assert_eq!(same.oom_limit_bytes, Some(5 * GIB));
        assert!(same.has_vram_cap);
        assert_eq!(same.resume_headroom, 2 * GIB);

        // 3. Live caller tensors exhausting the entire grant refuse cleanly with OOM.
        let exhausted = resolve_scoped_te_budget(
            base,
            Some(ScopedCallerBudget {
                same_cuda_device: true,
                caller_budget: caller_capped,
                caller_live_tensor_bytes: 5 * GIB,
                caller_resume_headroom: 0,
            }),
        );
        assert!(matches!(
            exhausted,
            Err(ModelError::Strassen(Error::OutOfMemory(_)))
        ));

        // 4. RAII `ScopedOomLimitGuard` restores original `oom_limit_bytes` on drop.
        let engine = Engine::cpu(SmArch::Sm120);
        let mut sess = AuthorSession::with_config(
            engine,
            LiveBackendConfig {
                enable_cuda_graphs: false,
                oom_limit_bytes: Some(12 * GIB),
            },
            RequestSpec::new(1, OperationId::new("test", "guard"), base),
        );
        {
            let guard = ScopedOomLimitGuard::new(&mut sess, Some(5 * GIB), Some(12 * GIB));
            assert_eq!(guard.sess.backend().config().oom_limit_bytes, Some(5 * GIB));
        }
        assert_eq!(sess.backend().config().oom_limit_bytes, Some(12 * GIB));
    }

    #[test]
    fn streaming_large_te_predicate_gates_on_vram_ratio_and_cap() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let total_32g = 32 * GIB;
        let total_24g = 24 * GIB;
        // 32B Qwen3-VL (~33 GiB) streams on both 24 GiB and 32 GiB GPUs.
        assert!(is_streaming_large_te(33 * GIB, total_32g, None));
        assert!(is_streaming_large_te(33 * GIB, total_24g, None));
        // Small 4 GiB TE stays resident on uncapped 32 GiB, but streams under an active VRAM cap.
        assert!(!is_streaming_large_te(4 * GIB, total_32g, None));
        assert!(is_streaming_large_te(4 * GIB, total_32g, Some(6 * GIB)));
    }
}
