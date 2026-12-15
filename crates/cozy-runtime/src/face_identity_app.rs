//! Face Identity runtime integration: Phase 1 (`face-detailer`) & Phase 2 (`face-swap`).
//!
//! Provides two cohesive surfaces on `cozy-runtime`:
//! 1. **Universal `face_identity` post-pass (`"off" | "refine" | "lock"`)** shared across Cozy's
//!    multi-reference image generation apps (`qwen-image-2`, `flux-2`, `minimax-h3-image`,
//!    `ideogram-4-6`, `fibo-2`, `sdxl`) and temporal video pipelines, guaranteed to be a zero-cost
//!    no-op when `"off"` or when no reference images are present.
//! 2. **Standalone post-processing builtins (`refine_faces` & `swap_face`)** serving
//!    `ModelFamily::FaceIdentity` (`_/face-identity`, application `face_identity:app`) over the
//!    `executor-api` IPC protocol with warm GPU caching and deterministic CPU smoke support.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use executor_api::{Output, RESULT_DOCUMENT, ResultRef};
use face_detailer::{
    CompositeConfig, DetailerConfig, DetectedFace, FaceDetailerPipeline, FaceDetector,
    FaceEmbedder, FaceRefineRequest, FaceRefiner, FeatheredMask, HistogramGeometryEmbedder,
    ReferenceAugmentConfig, ReferenceAugmentOutput, augment_references_with_face_crops,
    color_match_tile,
};
#[cfg(any(feature = "cuda", feature = "metal", test))]
use face_detailer::YuNet;
use face_detailer::{YuNetConfig, YuNetDetector};
use face_swap::{
    AdaInLatentSwapper, AdaInSwapperConfig, AlignTemplate, AlignedDiffusionRefiner, ArcFaceConfig,
    ArcFaceEmbedder, DiffusionFaceSwapBackend, FaceOccluder, FaceSwapBackend, FaceSwapConfig,
    FaceSwapError, FaceSwapPipeline, SourceIdentity, SwapPolicy, VideoFrameSwapOutput,
    WeightLicenseClass,
};
#[cfg(any(feature = "cuda", feature = "metal", test))]
use face_swap::{AdaInSwapperNet, ArcFaceResNet};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen::adapter::QuantPolicy;
use strassen::engine::Engine;
use strassen::models::ModelFamily;
use strassen::{Error, Result};
use strassen_media::{RgbImage, RoundingMode, resize_bilinear_rgb8};
use tensorfs::sha256::hex_digest;
use tensorfs::store::Checkpoint;

use crate::dispatch::{
    infer_adain_swapper_config_from_component, infer_arcface_config_from_component,
    infer_yunet_config_from_component, looks_like_adain_swapper_component,
    looks_like_arcface_component, looks_like_yunet_component,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, encode_rgb_with_format, extract_prompt_and_references,
};
use crate::server::{
    send_progress_frame, validate_spool_dir_pub, write_spool_file_checked_pub,
};
use crate::warm_cache::WarmRunnerKey;

#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmRunner};
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
#[cfg(any(feature = "cuda", feature = "metal"))]
use strassen::v1::weights::WeightLoader;

/// Default blend strength for Phase 1 (`refine` / `refine_faces`).
pub const DEFAULT_FACE_REFINE_STRENGTH: f32 = 0.45;
/// Default blend strength for Phase 2 (`lock` / `swap_face`).
pub const DEFAULT_FACE_LOCK_STRENGTH: f32 = 1.0;
/// Default maximum faces processed per image.
pub const DEFAULT_MAX_FACES: usize = 8;
/// Upper bound on `max_faces` accepted by standalone requests.
pub const MAX_ALLOWED_FACES: usize = 16;

// ============================================================================
// Universal `face_identity` Mode & Companion Bindings
// ============================================================================

/// Universal post-generation face-identity preservation mode (`"off" | "refine" | "lock"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaceIdentityMode {
    /// Disabled (default): zero overhead and zero behavior change.
    #[default]
    Off,
    /// Phase 1 (`face-detailer`): multi-face detection, reference crop augmentation, bipartite
    /// matching, zoomed masked refinement, and feathered CIE L*a*b* compositing.
    Refine,
    /// Phase 2 (`face-swap`): post-gen occluder-aware multi-face identity lock (with temporal
    /// landmark smoothing on video sequences).
    Lock,
}

impl FaceIdentityMode {
    /// Canonical lowercase wire string (`"off"`, `"refine"`, `"lock"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Refine => "refine",
            Self::Lock => "lock",
        }
    }

    /// Returns `true` when post-generation face identity preservation is active (`Refine` or `Lock`).
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Parse a wire string into a [`FaceIdentityMode`] with a calm, actionable error on unknown values.
    pub fn parse_str(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "refine" => Ok(Self::Refine),
            "lock" => Ok(Self::Lock),
            _ => Err("`face_identity` must be `off`, `refine`, or `lock`.".to_owned()),
        }
    }

    /// Parse the optional top-level `"face_identity"` field from a JSON request object.
    ///
    /// Omitted or `null` values default cleanly to [`FaceIdentityMode::Off`].
    pub fn parse_field(obj: &serde_json::Map<String, Value>) -> std::result::Result<Self, String> {
        match obj.get("face_identity") {
            None | Some(Value::Null) => Ok(Self::Off),
            Some(Value::String(s)) => Self::parse_str(s),
            Some(_) => Err("`face_identity` must be `off`, `refine`, or `lock`.".to_owned()),
        }
    }
}

/// Resolved companion face-identity checkpoint descriptor (`(checkpoint, component, config, prefix)`).
#[derive(Clone)]
pub struct BoundFaceComponent<C> {
    pub checkpoint: Arc<Checkpoint>,
    pub component_name: String,
    pub config: C,
    pub key_prefix: String,
}

impl<C: fmt::Debug> fmt::Debug for BoundFaceComponent<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BoundFaceComponent")
            .field("checkpoint_sha256", &self.checkpoint.id().sha256)
            .field("component_name", &self.component_name)
            .field("config", &self.config)
            .field("key_prefix", &self.key_prefix)
            .finish()
    }
}

/// Optional face-identity model weights discovered on a `LoadedConstruction` (either on the
/// standalone `face-identity` package or bound as companion slots on an image model).
#[derive(Clone, Default, Debug)]
pub struct FaceIdentityBindings {
    pub face_detector: Option<BoundFaceComponent<YuNetConfig>>,
    pub face_embedder: Option<BoundFaceComponent<ArcFaceConfig>>,
    pub face_swapper: Option<BoundFaceComponent<AdaInSwapperConfig>>,
}

impl FaceIdentityBindings {
    /// Returns `true` when at least the YuNet face detector checkpoint is bound.
    pub fn has_detector(&self) -> bool {
        self.face_detector.is_some()
    }
}

/// Scan a primary checkpoint and all bound companion slots for YuNet (`face_detector`),
/// ArcFace (`face_embedder`), and AdaIN swapper (`face_swapper`) components.
pub fn extract_face_identity_bindings<'a>(
    primary: &Arc<Checkpoint>,
    slots: impl IntoIterator<Item = (&'a str, &'a Arc<Checkpoint>)>,
) -> FaceIdentityBindings {
    let mut bindings = FaceIdentityBindings::default();
    let mut inspect_checkpoint = |ck: &Arc<Checkpoint>| {
        for comp in ck.header().components() {
            if bindings.face_detector.is_none()
                && looks_like_yunet_component(comp)
                && let Ok((config, key_prefix)) = infer_yunet_config_from_component(comp)
            {
                bindings.face_detector = Some(BoundFaceComponent {
                    checkpoint: Arc::clone(ck),
                    component_name: comp.name.clone(),
                    config,
                    key_prefix,
                });
            }
            if bindings.face_embedder.is_none()
                && looks_like_arcface_component(comp)
                && let Ok((config, key_prefix)) = infer_arcface_config_from_component(comp)
            {
                bindings.face_embedder = Some(BoundFaceComponent {
                    checkpoint: Arc::clone(ck),
                    component_name: comp.name.clone(),
                    config,
                    key_prefix,
                });
            }
            if bindings.face_swapper.is_none()
                && looks_like_adain_swapper_component(comp)
                && let Ok((config, key_prefix)) = infer_adain_swapper_config_from_component(comp)
            {
                bindings.face_swapper = Some(BoundFaceComponent {
                    checkpoint: Arc::clone(ck),
                    component_name: comp.name.clone(),
                    config,
                    key_prefix,
                });
            }
        }
    };

    inspect_checkpoint(primary);
    for (_slot_name, ck) in slots {
        inspect_checkpoint(ck);
    }
    bindings
}

// ============================================================================
// Pluggable Borrowed Adapters & Commercial-Safe Reference-Guided Tile Refiner
// ============================================================================

struct BorrowedDetector<'a, D: ?Sized>(&'a D);

impl<D: FaceDetector + ?Sized> FaceDetector for BorrowedDetector<'_, D> {
    fn detect(&self, image: &RgbImage) -> face_detailer::Result<Vec<DetectedFace>> {
        self.0.detect(image)
    }
}

struct BorrowedEmbedder<'a, E: ?Sized>(&'a E);

impl<E: FaceEmbedder + ?Sized> FaceEmbedder for BorrowedEmbedder<'_, E> {
    fn embed(
        &self,
        face_crop: &RgbImage,
        face_in_crop: &DetectedFace,
    ) -> face_detailer::Result<Vec<f32>> {
        self.0.embed(face_crop, face_in_crop)
    }
}

struct BorrowedSwapBackend<'a, B: ?Sized>(&'a B);

impl<B: FaceSwapBackend + ?Sized> FaceSwapBackend for BorrowedSwapBackend<'_, B> {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn license_class(&self) -> WeightLicenseClass {
        self.0.license_class()
    }

    fn align_template(&self) -> AlignTemplate {
        self.0.align_template()
    }

    fn crop_size(&self) -> usize {
        self.0.crop_size()
    }

    fn swap_aligned_face(
        &self,
        target_aligned: &RgbImage,
        source_embedding: &[f32],
        source_crop: &RgbImage,
    ) -> face_swap::Result<RgbImage> {
        self.0
            .swap_aligned_face(target_aligned, source_embedding, source_crop)
    }
}

/// Commercially clean pure-Rust tile refiner used when refining or locking faces without a
/// dedicated second-pass diffusion callback or AdaIN swapper checkpoint.
///
/// Resizes the matched tight reference face crop to the zoomed tile resolution, aligns skin tone
/// and lighting via CIE L*a*b* border-ring color transfer (`color_match_tile`), and blends
/// reference identity structure inside the feathered mask according to `strength`.
#[derive(Debug, Clone, Copy)]
pub struct ReferenceGuidedTileRefiner {
    pub strength: f32,
}

impl Default for ReferenceGuidedTileRefiner {
    fn default() -> Self {
        Self {
            strength: DEFAULT_FACE_REFINE_STRENGTH,
        }
    }
}

impl ReferenceGuidedTileRefiner {
    pub fn new(strength: f32) -> Self {
        Self {
            strength: strength.clamp(0.0, 1.0),
        }
    }

    fn refine_tile_inner(
        &self,
        tile: &RgbImage,
        mask: &FeatheredMask,
        reference_face: &RgbImage,
    ) -> face_detailer::Result<RgbImage> {
        let resized_ref = if reference_face.width == tile.width
            && reference_face.height == tile.height
        {
            reference_face.clone()
        } else {
            let bytes = resize_bilinear_rgb8(
                &reference_face.data,
                reference_face.width,
                reference_face.height,
                tile.width,
                tile.height,
                RoundingMode::HalfAwayFromZero,
            )?;
            RgbImage::new(tile.width, tile.height, bytes)?
        };

        let matched = color_match_tile(&resized_ref, tile, &mask.data, &CompositeConfig::default())?;
        let strength = self.strength.clamp(0.0, 1.0);
        let mut blended = Vec::with_capacity(tile.data.len());
        for (px_idx, (src_px, dst_px)) in matched
            .data
            .chunks_exact(3)
            .zip(tile.data.chunks_exact(3))
            .enumerate()
        {
            let alpha = (mask.data.get(px_idx).copied().unwrap_or(0.0) * strength).clamp(0.0, 1.0);
            let keep = 1.0 - alpha;
            for c in 0..3 {
                let v = f32::from(src_px[c]) * alpha + f32::from(dst_px[c]) * keep;
                blended.push(v.round().clamp(0.0, 255.0) as u8);
            }
        }
        Ok(RgbImage::new(tile.width, tile.height, blended)?)
    }
}

impl FaceRefiner for ReferenceGuidedTileRefiner {
    fn refine_face(&mut self, request: &FaceRefineRequest<'_>) -> face_detailer::Result<RgbImage> {
        self.refine_tile_inner(request.tile, request.mask, request.reference_face)
    }
}

impl AlignedDiffusionRefiner for ReferenceGuidedTileRefiner {
    fn refine_aligned_face(
        &self,
        target_aligned: &RgbImage,
        mask: &FeatheredMask,
        source_crop: &RgbImage,
        _source_embedding: &[f32],
    ) -> face_swap::Result<RgbImage> {
        self.refine_tile_inner(target_aligned, mask, source_crop)
            .map_err(FaceSwapError::Detailer)
    }
}

// ============================================================================
// Shared Phase 1 (`Refine`) & Phase 2 (`Lock`) Post-Pass Orchestrators
// ============================================================================

/// Options controlling a face-identity post-pass.
#[derive(Debug, Clone)]
pub struct FaceIdentityPostPassOptions {
    pub mode: FaceIdentityMode,
    /// Blend strength in `(0.0, 1.0]`.
    pub strength: f32,
    /// Maximum number of target faces refined/swapped per image/frame.
    pub max_faces: usize,
    /// Explicit local/research opt-in for non-commercial swap weights (`false` by default = strict
    /// commercial-safe policy).
    pub allow_non_commercial_research: bool,
}

impl FaceIdentityPostPassOptions {
    pub fn for_mode(mode: FaceIdentityMode) -> Self {
        let strength = match mode {
            FaceIdentityMode::Lock => DEFAULT_FACE_LOCK_STRENGTH,
            FaceIdentityMode::Off | FaceIdentityMode::Refine => DEFAULT_FACE_REFINE_STRENGTH,
        };
        Self {
            mode,
            strength,
            max_faces: DEFAULT_MAX_FACES,
            allow_non_commercial_research: false,
        }
    }
}

impl Default for FaceIdentityPostPassOptions {
    fn default() -> Self {
        Self::for_mode(FaceIdentityMode::Off)
    }
}

/// Output summary of a single-image face-identity post-pass.
#[derive(Debug, Clone)]
pub struct FaceIdentityPostPassResult {
    pub image: RgbImage,
    pub faces_detected: usize,
    pub faces_processed: usize,
}

fn calm_face_swap_error(err: FaceSwapError) -> String {
    match err {
        FaceSwapError::LicenseRefused { model, .. } => format!(
            "Face swap model `{model}` is marked for non-commercial research use only and cannot run under the default commercial policy."
        ),
        FaceSwapError::Config(msg)
        | FaceSwapError::Geometry(msg)
        | FaceSwapError::Backend(msg) => format!("Face identity processing failed: {msg}"),
        FaceSwapError::Detailer(err) => format!("Face identity refinement failed: {err}"),
        FaceSwapError::Strassen(err) => format!("Face identity inference failed: {err}"),
        FaceSwapError::Media(err) => format!("Face identity image processing failed: {err}"),
    }
}

/// Strategy A (Pass-1 augmentation): detect small faces in reference RGB images and return tight
/// head-and-hair face crops to strengthen Pass-1 multi-reference conditioning.
pub fn augment_reference_rgb_with_face_crops(
    detector: &dyn FaceDetector,
    references: &[RgbImage],
    cfg: &ReferenceAugmentConfig,
) -> std::result::Result<ReferenceAugmentOutput, String> {
    if references.is_empty() {
        return Ok(ReferenceAugmentOutput {
            references: Vec::new(),
            extracted_crops: Vec::new(),
        });
    }
    augment_references_with_face_crops(detector, references, cfg)
        .map_err(|e| format!("Failed to extract reference face crops: {e}"))
}

/// Phase 1 (`"refine"`): multi-face detection, optimal bipartite matching (`ref_face_i <-> gen_face_i`),
/// bystander rejection, zoomed masked refinement through `refiner`, and seamless CIE L*a*b*
/// feathered compositing.
///
/// Guaranteed no-op when `opts.mode == FaceIdentityMode::Off` or `references.is_empty()`.
pub fn run_face_refine_pass<D, E>(
    generated: &RgbImage,
    references: &[RgbImage],
    detector: &D,
    embedder: &E,
    refiner: &mut dyn FaceRefiner,
    opts: &FaceIdentityPostPassOptions,
) -> std::result::Result<FaceIdentityPostPassResult, String>
where
    D: FaceDetector + ?Sized,
    E: FaceEmbedder + ?Sized,
{
    if !opts.mode.is_enabled() || references.is_empty() {
        return Ok(FaceIdentityPostPassResult {
            image: generated.clone(),
            faces_detected: 0,
            faces_processed: 0,
        });
    }

    let cfg = DetailerConfig {
        max_faces_to_detail: opts.max_faces.clamp(1, MAX_ALLOWED_FACES),
        composite: CompositeConfig {
            blend_strength: opts.strength.clamp(0.0, 1.0),
            ..CompositeConfig::default()
        },
        ..DetailerConfig::default()
    };

    let pipeline = FaceDetailerPipeline::new(BorrowedDetector(detector), BorrowedEmbedder(embedder));
    let out = pipeline
        .detail_faces(generated, references, refiner, &cfg)
        .map_err(|e| format!("Face refinement failed: {e}"))?;

    Ok(FaceIdentityPostPassResult {
        image: out.image,
        faces_detected: out.detected_targets.len(),
        faces_processed: out.detailed_faces.len(),
    })
}

fn build_source_identities<D, E, B>(
    pipeline: &FaceSwapPipeline<D, E, B>,
    references: &[RgbImage],
    cfg: &FaceSwapConfig,
) -> std::result::Result<Vec<SourceIdentity>, String>
where
    D: FaceDetector,
    E: FaceEmbedder,
    B: FaceSwapBackend,
{
    let mut sources = Vec::with_capacity(references.len());
    for (idx, ref_img) in references.iter().enumerate() {
        match pipeline.build_source_identity(
            std::slice::from_ref(ref_img),
            Some(format!("ref_{idx}")),
            cfg,
        ) {
            Ok(id) => sources.push(id),
            Err(FaceSwapError::Geometry(_)) => {
                // Skip non-portrait reference images (e.g. environments or props) cleanly.
                continue;
            }
            Err(other) => return Err(calm_face_swap_error(other)),
        }
    }
    Ok(sources)
}

fn build_face_swap_config(opts: &FaceIdentityPostPassOptions) -> FaceSwapConfig {
    let policy = if opts.allow_non_commercial_research {
        SwapPolicy::allow_non_commercial_research()
    } else {
        SwapPolicy::commercial_only()
    };
    FaceSwapConfig {
        policy,
        max_faces_to_swap: opts.max_faces.clamp(1, MAX_ALLOWED_FACES),
        composite: CompositeConfig {
            blend_strength: opts.strength.clamp(0.0, 1.0),
            ..CompositeConfig::default()
        },
        ..FaceSwapConfig::default()
    }
}

/// Phase 2 (`"lock"`): post-gen occluder-aware multi-face swap/lock with commercial-license
/// provenance gating and bystander protection.
///
/// Guaranteed no-op when `opts.mode == FaceIdentityMode::Off` or `references.is_empty()`.
pub fn run_face_lock_pass<D, E, B>(
    generated: &RgbImage,
    references: &[RgbImage],
    detector: &D,
    embedder: &E,
    backend: &B,
    occluder: Option<&dyn FaceOccluder>,
    opts: &FaceIdentityPostPassOptions,
) -> std::result::Result<FaceIdentityPostPassResult, String>
where
    D: FaceDetector + ?Sized,
    E: FaceEmbedder + ?Sized,
    B: FaceSwapBackend + ?Sized,
{
    if !opts.mode.is_enabled() || references.is_empty() {
        return Ok(FaceIdentityPostPassResult {
            image: generated.clone(),
            faces_detected: 0,
            faces_processed: 0,
        });
    }

    let cfg = build_face_swap_config(opts);
    cfg.policy
        .check_backend(&BorrowedSwapBackend(backend))
        .map_err(calm_face_swap_error)?;

    let pipeline = FaceSwapPipeline::new(
        BorrowedDetector(detector),
        BorrowedEmbedder(embedder),
        BorrowedSwapBackend(backend),
    );
    let sources = build_source_identities(&pipeline, references, &cfg)?;
    if sources.is_empty() {
        return Ok(FaceIdentityPostPassResult {
            image: generated.clone(),
            faces_detected: 0,
            faces_processed: 0,
        });
    }

    let out = pipeline
        .swap_image_with_occluder(generated, &sources, occluder, &cfg)
        .map_err(calm_face_swap_error)?;

    Ok(FaceIdentityPostPassResult {
        image: out.image,
        faces_detected: out.detected_targets.len(),
        faces_processed: out.swapped_faces.len(),
    })
}

/// Phase 2 (`"lock"`) video sequence helper: applies temporally smoothed EMA landmark alignment
/// and occlusion-resilient identity locking across contiguous RGB8 video frames.
///
/// Guaranteed no-op when `opts.mode == FaceIdentityMode::Off`, `frames.is_empty()`, or
/// `references.is_empty()`.
pub fn run_face_lock_video_pass<D, E, B>(
    frames: &[RgbImage],
    references: &[RgbImage],
    detector: &D,
    embedder: &E,
    backend: &B,
    occluder: Option<&dyn FaceOccluder>,
    opts: &FaceIdentityPostPassOptions,
) -> std::result::Result<Vec<VideoFrameSwapOutput>, String>
where
    D: FaceDetector + ?Sized,
    E: FaceEmbedder + ?Sized,
    B: FaceSwapBackend + ?Sized,
{
    if !opts.mode.is_enabled() || frames.is_empty() || references.is_empty() {
        return Ok(frames
            .iter()
            .enumerate()
            .map(|(frame_index, frame)| VideoFrameSwapOutput {
                frame_index,
                image: frame.clone(),
                tracked_detections: Vec::new(),
                swapped_faces: Vec::new(),
            })
            .collect());
    }

    let cfg = build_face_swap_config(opts);
    cfg.policy
        .check_backend(&BorrowedSwapBackend(backend))
        .map_err(calm_face_swap_error)?;

    let pipeline = FaceSwapPipeline::new(
        BorrowedDetector(detector),
        BorrowedEmbedder(embedder),
        BorrowedSwapBackend(backend),
    );
    let sources = build_source_identities(&pipeline, references, &cfg)?;
    if sources.is_empty() {
        return Ok(frames
            .iter()
            .enumerate()
            .map(|(frame_index, frame)| VideoFrameSwapOutput {
                frame_index,
                image: frame.clone(),
                tracked_detections: Vec::new(),
                swapped_faces: Vec::new(),
            })
            .collect());
    }

    pipeline
        .swap_video_sequence_with_occluder(frames, &sources, occluder, &cfg)
        .map_err(calm_face_swap_error)
}

// ============================================================================
// Loaded Runtime Model Bundle & Universal Image-App Post-Pass Hook
// ============================================================================

/// Loaded Strassen face-identity models usable identically on CPU and CUDA.
pub struct LoadedFaceIdentityModels {
    pub detector: YuNetDetector,
    pub embedder: Option<ArcFaceEmbedder>,
    pub swapper: Option<AdaInLatentSwapper>,
}

impl LoadedFaceIdentityModels {
    /// Execute either Phase 1 (`Refine`) or Phase 2 (`Lock`) against pre-loaded models.
    pub fn apply_post_pass(
        &self,
        generated: &RgbImage,
        references: &[RgbImage],
        opts: &FaceIdentityPostPassOptions,
    ) -> std::result::Result<FaceIdentityPostPassResult, String> {
        if !opts.mode.is_enabled() || references.is_empty() {
            return Ok(FaceIdentityPostPassResult {
                image: generated.clone(),
                faces_detected: 0,
                faces_processed: 0,
            });
        }
        let fallback_embedder = HistogramGeometryEmbedder::default();
        let embedder_ref: &dyn FaceEmbedder = match self.embedder.as_ref() {
            Some(arc) => arc,
            None => &fallback_embedder,
        };

        match opts.mode {
            FaceIdentityMode::Off => Ok(FaceIdentityPostPassResult {
                image: generated.clone(),
                faces_detected: 0,
                faces_processed: 0,
            }),
            FaceIdentityMode::Refine => {
                let mut refiner = ReferenceGuidedTileRefiner::new(opts.strength);
                run_face_refine_pass(
                    generated,
                    references,
                    &self.detector,
                    embedder_ref,
                    &mut refiner,
                    opts,
                )
            }
            FaceIdentityMode::Lock => {
                if let Some(ref swapper) = self.swapper {
                    run_face_lock_pass(
                        generated,
                        references,
                        &self.detector,
                        embedder_ref,
                        swapper,
                        None,
                        opts,
                    )
                } else {
                    let refiner = ReferenceGuidedTileRefiner::new(opts.strength);
                    let backend = DiffusionFaceSwapBackend::new(
                        "cozy-reference-diffusion-swap",
                        256,
                        refiner,
                    )
                    .map_err(calm_face_swap_error)?;
                    run_face_lock_pass(
                        generated,
                        references,
                        &self.detector,
                        embedder_ref,
                        &backend,
                        None,
                        opts,
                    )
                }
            }
        }
    }

    /// Execute either Phase 1 (`Refine`, per-frame) or Phase 2 (`Lock`, temporally smoothed EMA
    /// video sequence via [`run_face_lock_video_pass`]) across contiguous RGB8 video frames.
    ///
    /// Returns `(processed_frames, total_faces_detected, total_faces_processed)`.
    pub fn apply_video_post_pass(
        &self,
        frames: &[RgbImage],
        references: &[RgbImage],
        opts: &FaceIdentityPostPassOptions,
    ) -> std::result::Result<(Vec<RgbImage>, usize, usize), String> {
        if !opts.mode.is_enabled() || frames.is_empty() || references.is_empty() {
            return Ok((frames.to_vec(), 0, 0));
        }
        let fallback_embedder = HistogramGeometryEmbedder::default();
        let embedder_ref: &dyn FaceEmbedder = match self.embedder.as_ref() {
            Some(arc) => arc,
            None => &fallback_embedder,
        };

        match opts.mode {
            FaceIdentityMode::Off => Ok((frames.to_vec(), 0, 0)),
            FaceIdentityMode::Refine => {
                let mut refiner = ReferenceGuidedTileRefiner::new(opts.strength);
                let mut out_frames = Vec::with_capacity(frames.len());
                let mut detected = 0usize;
                let mut processed = 0usize;
                for frame in frames {
                    let res = run_face_refine_pass(
                        frame,
                        references,
                        &self.detector,
                        embedder_ref,
                        &mut refiner,
                        opts,
                    )?;
                    detected = detected.saturating_add(res.faces_detected);
                    processed = processed.saturating_add(res.faces_processed);
                    out_frames.push(res.image);
                }
                Ok((out_frames, detected, processed))
            }
            FaceIdentityMode::Lock => {
                let seq = if let Some(ref swapper) = self.swapper {
                    run_face_lock_video_pass(
                        frames,
                        references,
                        &self.detector,
                        embedder_ref,
                        swapper,
                        None,
                        opts,
                    )?
                } else {
                    let refiner = ReferenceGuidedTileRefiner::new(opts.strength);
                    let backend = DiffusionFaceSwapBackend::new(
                        "cozy-reference-diffusion-swap",
                        256,
                        refiner,
                    )
                    .map_err(calm_face_swap_error)?;
                    run_face_lock_video_pass(
                        frames,
                        references,
                        &self.detector,
                        embedder_ref,
                        &backend,
                        None,
                        opts,
                    )?
                };
                let mut detected = 0usize;
                let mut processed = 0usize;
                let mut out_frames = Vec::with_capacity(seq.len());
                for frame_out in seq {
                    detected = detected.saturating_add(frame_out.tracked_detections.len());
                    processed = processed.saturating_add(frame_out.swapped_faces.len());
                    out_frames.push(frame_out.image);
                }
                Ok((out_frames, detected, processed))
            }
        }
    }
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn load_face_identity_models_from_bindings(
    engine: Arc<Engine>,
    bindings: &FaceIdentityBindings,
) -> Result<LoadedFaceIdentityModels> {
    let Some(det_slot) = bindings.face_detector.as_ref() else {
        return Err(Error::Config(
            "Face identity preservation requires face detector model weights to be loaded.".into(),
        ));
    };
    let quant_policy = QuantPolicy::force_bf16();
    let det_base = WeightLoader::from_checkpoint_live(
        Arc::clone(&engine),
        Arc::clone(&det_slot.checkpoint),
        &det_slot.component_name,
        quant_policy.clone(),
    )?;
    let det_loader = if det_slot.key_prefix.is_empty() {
        det_base
    } else {
        det_base.pp(det_slot.key_prefix.trim_end_matches('.'))
    };
    let yunet = YuNet::from_loader(&det_loader, det_slot.config.clone())
        .map_err(|e| Error::Weights(format!("Failed to load face detector weights: {e}")))?;
    let detector = YuNetDetector::new(yunet, Arc::clone(&engine));

    let embedder = if let Some(emb_slot) = bindings.face_embedder.as_ref() {
        let emb_base = WeightLoader::from_checkpoint_live(
            Arc::clone(&engine),
            Arc::clone(&emb_slot.checkpoint),
            &emb_slot.component_name,
            quant_policy.clone(),
        )?;
        let emb_loader = if emb_slot.key_prefix.is_empty() {
            emb_base
        } else {
            emb_base.pp(emb_slot.key_prefix.trim_end_matches('.'))
        };
        let net = ArcFaceResNet::from_loader(&emb_loader, emb_slot.config.clone())
            .map_err(|e| Error::Weights(format!("Failed to load face embedder weights: {e}")))?;
        Some(ArcFaceEmbedder::new(net, Arc::clone(&engine)))
    } else {
        None
    };

    let swapper = if let Some(swp_slot) = bindings.face_swapper.as_ref() {
        let swp_base = WeightLoader::from_checkpoint_live(
            Arc::clone(&engine),
            Arc::clone(&swp_slot.checkpoint),
            &swp_slot.component_name,
            quant_policy,
        )?;
        let swp_loader = if swp_slot.key_prefix.is_empty() {
            swp_base
        } else {
            swp_base.pp(swp_slot.key_prefix.trim_end_matches('.'))
        };
        let net = AdaInSwapperNet::from_loader(&swp_loader, swp_slot.config.clone())
            .map_err(|e| Error::Weights(format!("Failed to load face swapper weights: {e}")))?;
        Some(AdaInLatentSwapper::new(net, Arc::clone(&engine)))
    } else {
        None
    };

    Ok(LoadedFaceIdentityModels {
        detector,
        embedder,
        swapper,
    })
}

/// Apply the universal `face_identity` (`"off" | "refine" | "lock"`) post-pass to a generated RGB8
/// image using decoded `(width, height, rgb8)` references and optional companion bindings.
///
/// Guaranteed zero-overhead no-op when `mode == FaceIdentityMode::Off` or `references.is_empty()`.
#[allow(clippy::too_many_arguments)]
pub fn apply_image_face_identity_post_pass(
    mode: FaceIdentityMode,
    generated_rgb: Vec<u8>,
    width: u32,
    height: u32,
    references: &[(u32, u32, Vec<u8>)],
    bindings: &FaceIdentityBindings,
    engine: Option<Arc<Engine>>,
    model_label: &str,
) -> Result<Vec<u8>> {
    if !mode.is_enabled() || references.is_empty() {
        return Ok(generated_rgb);
    }
    let mut ref_images = Vec::with_capacity(references.len());
    for (rw, rh, rrgb) in references {
        ref_images.push(
            RgbImage::new(*rw as usize, *rh as usize, rrgb.clone())
                .map_err(|e| Error::Media(format!("Reference image decode error: {e}")))?,
        );
    }
    apply_image_face_identity_post_pass_rgb_images(
        mode,
        generated_rgb,
        width,
        height,
        &ref_images,
        bindings,
        engine,
        model_label,
    )
}

/// Apply the universal `face_identity` (`"off" | "refine" | "lock"`) post-pass using already
/// decoded [`RgbImage`] references.
///
/// Guaranteed zero-overhead no-op when `mode == FaceIdentityMode::Off` or `references.is_empty()`.
#[allow(clippy::too_many_arguments)]
pub fn apply_image_face_identity_post_pass_rgb_images(
    mode: FaceIdentityMode,
    generated_rgb: Vec<u8>,
    width: u32,
    height: u32,
    references: &[RgbImage],
    bindings: &FaceIdentityBindings,
    engine: Option<Arc<Engine>>,
    model_label: &str,
) -> Result<Vec<u8>> {
    if !mode.is_enabled() || references.is_empty() {
        return Ok(generated_rgb);
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    {
        let generated = RgbImage::new(width as usize, height as usize, generated_rgb)
            .map_err(|e| Error::Media(format!("Generated image buffer error: {e}")))?;
        let active_engine = match engine {
            Some(e) => e,
            None => {
                return Err(Error::Config(
                    "Face identity post-processing requires an active GPU engine.".into(),
                ));
            }
        };
        let models = load_face_identity_models_from_bindings(active_engine, bindings)?;
        let opts = FaceIdentityPostPassOptions::for_mode(mode);
        let result = models
            .apply_post_pass(&generated, references, &opts)
            .map_err(Error::Config)?;
        tracing::info!(
            model = model_label,
            mode = mode.as_str(),
            faces_detected = result.faces_detected,
            faces_processed = result.faces_processed,
            "face_identity post-pass complete"
        );
        Ok(result.image.data)
    }
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    {
        let _ = (generated_rgb, width, height, bindings, engine, model_label);
        Err(Error::Config(
            "Face identity preservation requires GPU execution with face detector model weights loaded.".into(),
        ))
    }
}

/// Apply the universal `face_identity` (`"off" | "refine" | "lock"`) video post-pass to a tightly
/// packed flat RGB8 video buffer (`num_frames * height * width * 3`).
///
/// Guaranteed zero-overhead no-op when `mode == FaceIdentityMode::Off`, `num_frames == 0`, or
/// `references.is_empty()`.
#[allow(clippy::too_many_arguments)]
pub fn apply_video_face_identity_post_pass_flat_rgb(
    mode: FaceIdentityMode,
    frames_rgb: Vec<u8>,
    num_frames: u32,
    width: u32,
    height: u32,
    references: &[RgbImage],
    bindings: &FaceIdentityBindings,
    engine: Option<Arc<Engine>>,
    model_label: &str,
) -> Result<Vec<u8>> {
    if !mode.is_enabled() || num_frames == 0 || references.is_empty() {
        return Ok(frames_rgb);
    }
    let w = width as usize;
    let h = height as usize;
    let nf = num_frames as usize;
    let frame_bytes = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| Error::Media("Video frame dimensions overflow RGB8 buffer size".into()))?;
    let expected_bytes = frame_bytes
        .checked_mul(nf)
        .ok_or_else(|| Error::Media("Video sequence dimensions overflow RGB8 buffer size".into()))?;
    if frames_rgb.len() != expected_bytes {
        return Err(Error::Media(format!(
            "{model_label} face_identity video buffer length mismatch: expected {expected_bytes} bytes for {num_frames}x{width}x{height}x3, got {}",
            frames_rgb.len()
        )));
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    {
        let active_engine = match engine {
            Some(e) => e,
            None => {
                return Err(Error::Config(
                    "Face identity video post-processing requires an active GPU engine.".into(),
                ));
            }
        };
        let mut frames = Vec::with_capacity(nf);
        for f_idx in 0..nf {
            let start = f_idx * frame_bytes;
            let end = start + frame_bytes;
            frames.push(
                RgbImage::new(w, h, frames_rgb[start..end].to_vec())
                    .map_err(|e| Error::Media(format!("Video frame {f_idx} buffer error: {e}")))?,
            );
        }
        drop(frames_rgb);
        let models = load_face_identity_models_from_bindings(active_engine, bindings)?;
        let opts = FaceIdentityPostPassOptions::for_mode(mode);
        let (processed_frames, faces_detected, faces_processed) = models
            .apply_video_post_pass(&frames, references, &opts)
            .map_err(Error::Config)?;
        let mut flat_out = Vec::with_capacity(expected_bytes);
        for frame in processed_frames {
            flat_out.extend_from_slice(&frame.data);
        }
        tracing::info!(
            model = model_label,
            mode = mode.as_str(),
            num_frames,
            faces_detected,
            faces_processed,
            "face_identity video post-pass complete"
        );
        Ok(flat_out)
    }
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    {
        let _ = (frames_rgb, bindings, engine, model_label);
        Err(Error::Config(
            "Face identity preservation requires GPU execution with face detector model weights loaded.".into(),
        ))
    }
}

// ============================================================================
// Standalone Post-Processing Builtins (`refine_faces` & `swap_face`)
// ============================================================================

/// Standalone entrypoint dispatched by `ModelFamily::FaceIdentity` (`face_identity:app`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FaceIdentityEntrypoint {
    /// Phase 1 standalone FaceDetailer (`face-identity/refine_faces`).
    RefineFaces,
    /// Phase 2 standalone FaceSwap / identity lock (`face-identity/swap_face`).
    SwapFace,
}

impl FaceIdentityEntrypoint {
    pub fn from_entrypoint(entrypoint: &str) -> std::result::Result<Self, String> {
        let normalized = entrypoint.trim().to_ascii_lowercase().replace('-', "_");
        match normalized.as_str() {
            "" | "refine_faces" | "detail_faces" | "refine" => Ok(Self::RefineFaces),
            "swap_face" | "swap_faces" | "lock_faces" | "lock" => Ok(Self::SwapFace),
            other => Err(format!(
                "Unsupported face-identity entrypoint `{other}` (expected `refine_faces` or `swap_face`)."
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RefineFaces => "refine_faces",
            Self::SwapFace => "swap_face",
        }
    }

    pub const fn mode(self) -> FaceIdentityMode {
        match self {
            Self::RefineFaces => FaceIdentityMode::Refine,
            Self::SwapFace => FaceIdentityMode::Lock,
        }
    }

    pub const fn stage_label(self) -> &'static str {
        match self {
            Self::RefineFaces => "refining faces",
            Self::SwapFace => "swapping faces",
        }
    }

    pub const fn processed_field_name(self) -> &'static str {
        match self {
            Self::RefineFaces => "faces_refined",
            Self::SwapFace => "faces_swapped",
        }
    }
}

/// Validated standalone `face-identity` request parsed during `PrepareRequest` / `Invoke`.
#[derive(Debug, Clone)]
pub struct FaceIdentityRequest {
    pub entrypoint: FaceIdentityEntrypoint,
    pub image: ImageInputSource,
    pub references: Vec<ImageInputSource>,
    pub strength: f32,
    pub max_faces: usize,
    pub allow_non_commercial_research: bool,
    pub output_format: ImageFormat,
}

impl FaceIdentityRequest {
    pub fn from_payload(
        payload: &Value,
        entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let ep = FaceIdentityEntrypoint::from_entrypoint(entrypoint)?;
        let obj = payload
            .as_object()
            .ok_or_else(|| "Face identity request must be a JSON object.".to_owned())?;

        let img_val = obj
            .get("image")
            .or_else(|| obj.get("target"))
            .or_else(|| obj.get("picture"))
            .or_else(|| obj.get("input"))
            .filter(|v| !v.is_null())
            .ok_or_else(|| "Please provide an input `image` to process.".to_owned())?;
        let image = ImageInputSource::from_json(img_val, inputs_map, "image")?;

        let mut references = Vec::new();
        for key in ["references", "reference_images", "sources", "images"] {
            if let Some(val) = obj.get(key).filter(|v| !v.is_null()) {
                let arr = val
                    .as_array()
                    .ok_or_else(|| format!("`{key}` must be a list of reference images."))?;
                for (i, item) in arr.iter().enumerate() {
                    references.push(ImageInputSource::from_json(
                        item,
                        inputs_map,
                        &format!("{key}[{i}]"),
                    )?);
                }
            }
        }
        if let Some(single) = obj.get("source").filter(|v| !v.is_null()) {
            references.push(ImageInputSource::from_json(single, inputs_map, "source")?);
        }
        if references.is_empty() {
            let extracted = extract_prompt_and_references(obj, inputs_map)?;
            for (_key, src) in extracted.image_references {
                references.push(src);
            }
        }
        if ep == FaceIdentityEntrypoint::SwapFace && references.is_empty() {
            return Err("Face swap requires at least one reference portrait image in `references`.".to_owned());
        }

        let default_strength = match ep {
            FaceIdentityEntrypoint::RefineFaces => DEFAULT_FACE_REFINE_STRENGTH,
            FaceIdentityEntrypoint::SwapFace => DEFAULT_FACE_LOCK_STRENGTH,
        };
        let strength = match obj.get("strength").filter(|v| !v.is_null()) {
            None => default_strength,
            Some(v) => {
                let s = v
                    .as_f64()
                    .ok_or_else(|| "`strength` must be a number between 0 and 1.".to_owned())?;
                if !s.is_finite() || s <= 0.0 || s > 1.0 {
                    return Err("`strength` must be greater than 0 and at most 1.".to_owned());
                }
                s as f32
            }
        };

        let max_faces = match obj.get("max_faces").filter(|v| !v.is_null()) {
            None => DEFAULT_MAX_FACES,
            Some(v) => {
                let n = v
                    .as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .filter(|&n| (1..=MAX_ALLOWED_FACES).contains(&n))
                    .ok_or_else(|| {
                        format!("`max_faces` must be an integer between 1 and {MAX_ALLOWED_FACES}.")
                    })?;
                n
            }
        };

        let allow_non_commercial_research = obj
            .get("allow_non_commercial_research")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };

        Ok(Self {
            entrypoint: ep,
            image,
            references,
            strength,
            max_faces,
            allow_non_commercial_research,
            output_format,
        })
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        self.image.resolve_inputs(inputs_map);
        for r in &mut self.references {
            r.resolve_inputs(inputs_map);
        }
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("entrypoint".into(), Value::from(self.entrypoint.as_str()));
        f.insert("mode".into(), Value::from(self.entrypoint.mode().as_str()));
        f.insert("references".into(), Value::from(self.references.len()));
        f.insert("strength".into(), Value::from(f64::from(self.strength)));
        f.insert("max_faces".into(), Value::from(self.max_faces));
        f.insert("output_format".into(), Value::from(self.output_format.as_str()));
        f
    }

    pub fn post_pass_options(&self) -> FaceIdentityPostPassOptions {
        FaceIdentityPostPassOptions {
            mode: self.entrypoint.mode(),
            strength: self.strength,
            max_faces: self.max_faces,
            allow_non_commercial_research: self.allow_non_commercial_research,
        }
    }
}

/// Output produced by standalone `face-identity` (`refine_faces` / `swap_face`).
#[derive(Debug, Clone)]
pub struct FaceIdentityOutput {
    pub bytes: Vec<u8>,
    pub media_type: &'static str,
    pub width: u32,
    pub height: u32,
    pub faces_detected: usize,
    pub faces_processed: usize,
    pub cancelled: bool,
    pub peak_vram_bytes: u64,
}

/// Execute standalone `face-identity` against pre-loaded Strassen models (CPU and CUDA identical).
pub fn execute_face_identity_with_models<W: Write>(
    request_id: &str,
    req: &FaceIdentityRequest,
    models: &LoadedFaceIdentityModels,
    peak_vram_bytes: u64,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> Result<FaceIdentityOutput> {
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(FaceIdentityOutput {
            bytes: Vec::new(),
            media_type: req.output_format.media_type(),
            width: 0,
            height: 0,
            faces_detected: 0,
            faces_processed: 0,
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }

    let (iw, ih, irgb) = req.image.decode_rgb()?;
    let target = RgbImage::new(iw as usize, ih as usize, irgb)
        .map_err(|e| Error::Media(format!("Input image decode error: {e}")))?;

    let mut references = Vec::with_capacity(req.references.len());
    for src in &req.references {
        let (rw, rh, rrgb) = src.decode_rgb()?;
        references.push(
            RgbImage::new(rw as usize, rh as usize, rrgb)
                .map_err(|e| Error::Media(format!("Reference image decode error: {e}")))?,
        );
    }

    let t0 = Instant::now();
    let opts = req.post_pass_options();
    let post = models
        .apply_post_pass(&target, &references, &opts)
        .map_err(Error::Config)?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    if cancel_flag.load(Ordering::Acquire) {
        return Ok(FaceIdentityOutput {
            bytes: Vec::new(),
            media_type: req.output_format.media_type(),
            width: 0,
            height: 0,
            faces_detected: 0,
            faces_processed: 0,
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }

    send_progress_frame(
        writer,
        request_id,
        req.entrypoint.stage_label(),
        1,
        1,
        ms,
        1,
    )?;

    let out_w = post.image.width as u32;
    let out_h = post.image.height as u32;
    let bytes = encode_rgb_with_format(&post.image.data, out_w, out_h, req.output_format)?;

    Ok(FaceIdentityOutput {
        bytes,
        media_type: req.output_format.media_type(),
        width: out_w,
        height: out_h,
        faces_detected: post.faces_detected,
        faces_processed: post.faces_processed,
        cancelled: false,
        peak_vram_bytes,
    })
}

/// Build the exact [`WarmRunnerKey`] for `ModelFamily::FaceIdentity`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_face_identity_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    bindings: &FaceIdentityBindings,
    sidecar_path: &Path,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    let mut key = WarmRunnerKey::new(
        ModelFamily::FaceIdentity,
        device,
        vram_budget_bytes,
        primary_sha256,
        "",
        quant_policy,
    )
    .with_flag("sidecar", sidecar_path.display().to_string());
    if let Some(ref det) = bindings.face_detector {
        key = key.with_companion("face_detector", &det.checkpoint.id().sha256);
    }
    if let Some(ref emb) = bindings.face_embedder {
        key = key.with_companion("face_embedder", &emb.checkpoint.id().sha256);
    }
    if let Some(ref swp) = bindings.face_swapper {
        key = key.with_companion("face_swapper", &swp.checkpoint.id().sha256);
    }
    key
}

/// Cached resident GPU runner held in `LoadedConstruction.warm_runner` for `ModelFamily::FaceIdentity`.
#[cfg(feature = "cuda")]
pub(crate) struct WarmFaceIdentityRunner {
    engine: Arc<Engine>,
    models: LoadedFaceIdentityModels,
}

#[cfg(feature = "cuda")]
impl WarmFaceIdentityRunner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.engine.release_ephemeral_buffers();
        self.engine.reclaim_own_vmm_weights();
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }
}

/// Live CUDA GPU execution for standalone `ModelFamily::FaceIdentity` backed by
/// [`ConstructionWarmCache`].
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_face_identity_real_gpu_pipeline<W: Write>(
    request_id: &str,
    req: &FaceIdentityRequest,
    primary_sha256: &str,
    bindings: &FaceIdentityBindings,
    warm_cache: &ConstructionWarmCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> Result<FaceIdentityOutput> {
    let quant_policy = QuantPolicy::force_bf16();
    let warm_key = build_face_identity_warm_key(
        device,
        vram_budget_bytes,
        primary_sha256,
        bindings,
        sidecar_path,
        quant_policy,
    );
    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::alloc::reclaim_idle(ev_dev, true);
    }
    let warm = match cached {
        Some(WarmRunner::FaceIdentity(runner)) => *runner,
        _ => {
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_vmm_streaming(false)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;
            let models = load_face_identity_models_from_bindings(Arc::clone(&engine), bindings)?;
            WarmFaceIdentityRunner { engine, models }
        }
    };
    let peak_vram = warm.engine.mem_info().map_or(0, |(used, _)| used);
    let res = execute_face_identity_with_models(
        request_id,
        req,
        &warm.models,
        peak_vram,
        cancel_flag,
        writer,
    );
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::FaceIdentity(Box::new(warm)));
    }
    res
}

/// Deterministic CPU smoke/contract execution for `ServerConfig.cpu_smoke_mode` (never used in
/// production GPU mode).
pub fn run_face_identity_synthetic_pipeline<W: Write>(
    request_id: &str,
    req: &FaceIdentityRequest,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> Result<FaceIdentityOutput> {
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(FaceIdentityOutput {
            bytes: Vec::new(),
            media_type: req.output_format.media_type(),
            width: 0,
            height: 0,
            faces_detected: 0,
            faces_processed: 0,
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }
    let (iw, ih, irgb) = req.image.decode_rgb()?;
    for src in &req.references {
        let _ = src.decode_rgb()?;
    }
    send_progress_frame(
        writer,
        request_id,
        req.entrypoint.stage_label(),
        1,
        1,
        0.5,
        1,
    )?;
    let bytes = encode_rgb_with_format(&irgb, iw, ih, req.output_format)?;
    Ok(FaceIdentityOutput {
        bytes,
        media_type: req.output_format.media_type(),
        width: iw,
        height: ih,
        faces_detected: 0,
        faces_processed: 0,
        cancelled: false,
        peak_vram_bytes: 0,
    })
}

/// Write standalone `face-identity` output artifact into `<spool>/image-0` and `result.canonical`.
pub fn write_face_identity_spool_outputs(
    invoke: &executor_api::Invoke,
    variant_name: &str,
    req: &FaceIdentityRequest,
    out: &FaceIdentityOutput,
) -> io::Result<(ResultRef, Vec<Output>)> {
    validate_spool_dir_pub(&invoke.spool)?;
    let size_bytes = out.bytes.len() as u64;
    if invoke.max_output_bytes > 0 && size_bytes > invoke.max_output_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Output image size ({size_bytes} bytes) exceeds the maximum allowed size ({} bytes).",
                invoke.max_output_bytes
            ),
        ));
    }

    let asset_ref = format!("attempt:{}/image/0", invoke.request_id);
    let spool_file = invoke.spool.join("image-0");
    write_spool_file_checked_pub(&spool_file, &out.bytes)?;

    let digest = format!("sha256:{}", hex_digest(&out.bytes));
    let outputs = vec![Output {
        output_id: "image".into(),
        asset_ref: asset_ref.clone(),
        kind: "image".into(),
        media_type: out.media_type.into(),
        size_bytes: Some(size_bytes),
    }];

    let mut doc = serde_json::Map::new();
    doc.insert(
        "image".into(),
        json!({
            "asset_ref": asset_ref,
            "kind": "image",
            "media_type": out.media_type,
            "width": out.width,
            "height": out.height,
            "digest": digest,
            "length": size_bytes,
        }),
    );
    doc.insert("model".into(), json!(variant_name));
    doc.insert("entrypoint".into(), json!(req.entrypoint.as_str()));
    doc.insert("width".into(), json!(out.width));
    doc.insert("height".into(), json!(out.height));
    doc.insert("faces_detected".into(), json!(out.faces_detected));
    doc.insert(
        req.entrypoint.processed_field_name().into(),
        json!(out.faces_processed),
    );

    let doc_bytes = serde_json::to_vec(&Value::Object(doc))
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    write_spool_file_checked_pub(&invoke.spool.join(RESULT_DOCUMENT), &doc_bytes)?;

    let result_ref = ResultRef {
        digest: format!("sha256:{}", hex_digest(&doc_bytes)),
        length: doc_bytes.len() as u64,
    };
    Ok((result_ref, outputs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm_client::encode_base64;
    use strassen::kernels::{QuantLane, SmArch};
    use strassen::v1::weights::WeightLoader;

    struct StubDetector {
        /// Per-image-size scripted detections (width -> faces).
        faces_by_width: BTreeMap<usize, Vec<DetectedFace>>,
    }

    impl FaceDetector for StubDetector {
        fn detect(&self, image: &RgbImage) -> face_detailer::Result<Vec<DetectedFace>> {
            Ok(self
                .faces_by_width
                .get(&image.width)
                .cloned()
                .unwrap_or_default())
        }
    }

    fn make_face(x1: f32, y1: f32, x2: f32, y2: f32, score: f32) -> DetectedFace {
        let w = x2 - x1;
        let h = y2 - y1;
        DetectedFace {
            bbox: [x1, y1, x2, y2],
            score,
            landmarks: [
                [x1 + 0.30 * w, y1 + 0.38 * h],
                [x1 + 0.70 * w, y1 + 0.38 * h],
                [x1 + 0.50 * w, y1 + 0.56 * h],
                [x1 + 0.34 * w, y1 + 0.75 * h],
                [x1 + 0.66 * w, y1 + 0.75 * h],
            ],
        }
    }

    fn solid_rgb(w: usize, h: usize, rgb: [u8; 3]) -> RgbImage {
        let mut data = Vec::with_capacity(w * h * 3);
        for _ in 0..(w * h) {
            data.extend_from_slice(&rgb);
        }
        RgbImage::new(w, h, data).unwrap()
    }

    fn paint_rect(img: &mut RgbImage, x0: usize, y0: usize, x1: usize, y1: usize, rgb: [u8; 3]) {
        for y in y0.min(img.height)..y1.min(img.height) {
            for x in x0.min(img.width)..x1.min(img.width) {
                let p = (y * img.width + x) * 3;
                img.data[p..p + 3].copy_from_slice(&rgb);
            }
        }
    }

    #[test]
    fn face_identity_mode_parsing_and_calm_errors() {
        assert_eq!(FaceIdentityMode::default(), FaceIdentityMode::Off);
        assert!(!FaceIdentityMode::Off.is_enabled());
        assert!(FaceIdentityMode::Refine.is_enabled());
        assert!(FaceIdentityMode::Lock.is_enabled());

        assert_eq!(FaceIdentityMode::parse_str("off").unwrap(), FaceIdentityMode::Off);
        assert_eq!(FaceIdentityMode::parse_str(" Refine ").unwrap(), FaceIdentityMode::Refine);
        assert_eq!(FaceIdentityMode::parse_str("LOCK").unwrap(), FaceIdentityMode::Lock);

        assert_eq!(
            FaceIdentityMode::parse_field(json!({}).as_object().unwrap()).unwrap(),
            FaceIdentityMode::Off
        );
        assert_eq!(
            FaceIdentityMode::parse_field(json!({"face_identity": null}).as_object().unwrap())
                .unwrap(),
            FaceIdentityMode::Off
        );
        assert_eq!(
            FaceIdentityMode::parse_field(json!({"face_identity": "refine"}).as_object().unwrap())
                .unwrap(),
            FaceIdentityMode::Refine
        );

        for bad in [
            json!({"face_identity": "auto"}),
            json!({"face_identity": ""}),
            json!({"face_identity": true}),
            json!({"face_identity": 1}),
        ] {
            let err = FaceIdentityMode::parse_field(bad.as_object().unwrap()).unwrap_err();
            assert!(err.contains("off") && err.contains("refine") && err.contains("lock"));
            assert!(!err.contains("#4347"));
            assert!(!err.to_ascii_lowercase().contains("owner decision"));
        }
    }

    #[test]
    fn off_mode_and_empty_references_are_exact_noops() {
        let generated = vec![42u8; 32 * 32 * 3];
        let refs = vec![(32u32, 32u32, vec![100u8; 32 * 32 * 3])];
        let empty_bindings = FaceIdentityBindings::default();

        // Off mode is an exact no-op even without GPU/weights.
        let out_off = apply_image_face_identity_post_pass(
            FaceIdentityMode::Off,
            generated.clone(),
            32,
            32,
            &refs,
            &empty_bindings,
            None,
            "qwen-image-2",
        )
        .unwrap();
        assert_eq!(out_off, generated);

        // Enabled mode with ZERO references is also an exact no-op.
        let out_no_refs = apply_image_face_identity_post_pass(
            FaceIdentityMode::Refine,
            generated.clone(),
            32,
            32,
            &[],
            &empty_bindings,
            None,
            "flux-2",
        )
        .unwrap();
        assert_eq!(out_no_refs, generated);
    }

    #[test]
    fn strategy_a_augments_small_faces_in_wide_references() {
        let wide_ref = solid_rgb(256, 256, [120, 120, 120]);
        let mut map = BTreeMap::new();
        map.insert(256, vec![make_face(100.0, 40.0, 140.0, 88.0, 0.95)]);
        let detector = StubDetector { faces_by_width: map };

        let out = augment_reference_rgb_with_face_crops(
            &detector,
            &[wide_ref],
            &ReferenceAugmentConfig::default(),
        )
        .unwrap();
        assert_eq!(out.extracted_crops.len(), 1);
        assert_eq!(out.references.len(), 2);
    }

    #[test]
    fn phase1_refine_matches_multi_face_and_preserves_bystander() {
        // Two distinct references (warm portrait vs cool portrait) and a 3-face generated canvas
        // (left = warm, middle = bystander green, right = cool).
        let mut ref_a = solid_rgb(120, 120, [210, 150, 120]);
        paint_rect(&mut ref_a, 24, 24, 96, 96, [230, 165, 130]);

        let mut ref_b = solid_rgb(124, 124, [115, 140, 210]);
        paint_rect(&mut ref_b, 26, 26, 98, 98, [125, 155, 225]);

        let mut generated = solid_rgb(320, 160, [50, 50, 50]);
        paint_rect(&mut generated, 20, 36, 84, 112, [225, 160, 125]);
        paint_rect(&mut generated, 128, 36, 192, 112, [40, 210, 60]); // bystander
        paint_rect(&mut generated, 236, 36, 300, 112, [120, 150, 220]);

        let mut map = BTreeMap::new();
        map.insert(120, vec![make_face(24.0, 24.0, 96.0, 96.0, 0.96)]);
        map.insert(124, vec![make_face(26.0, 26.0, 98.0, 98.0, 0.96)]);
        map.insert(
            320,
            vec![
                make_face(20.0, 36.0, 84.0, 112.0, 0.95),
                make_face(128.0, 36.0, 192.0, 112.0, 0.92),
                make_face(236.0, 36.0, 300.0, 112.0, 0.94),
            ],
        );
        let detector = StubDetector { faces_by_width: map };
        let embedder = HistogramGeometryEmbedder::default();
        let mut refiner = ReferenceGuidedTileRefiner::new(0.6);
        let opts = FaceIdentityPostPassOptions::for_mode(FaceIdentityMode::Refine);

        let result = run_face_refine_pass(
            &generated,
            &[ref_a, ref_b],
            &detector,
            &embedder,
            &mut refiner,
            &opts,
        )
        .unwrap();

        assert_eq!(result.faces_detected, 3);
        assert_eq!(result.faces_processed, 2, "only matched ref faces should be refined");
        // Bystander center pixel must remain completely untouched!
        let bystander_idx = (74 * 320 + 160) * 3;
        assert_eq!(
            &result.image.data[bystander_idx..bystander_idx + 3],
            &[40, 210, 60]
        );
    }

    #[test]
    fn phase2_lock_enforces_commercial_license_policy_and_runs_video_temporal_lock() {
        let mut ref_a = solid_rgb(120, 120, [220, 170, 140]);
        paint_rect(&mut ref_a, 24, 24, 96, 96, [235, 180, 150]);
        let mut generated = solid_rgb(160, 160, [60, 60, 60]);
        paint_rect(&mut generated, 40, 40, 120, 120, [215, 165, 135]);

        let mut map = BTreeMap::new();
        map.insert(120, vec![make_face(24.0, 24.0, 96.0, 96.0, 0.97)]);
        map.insert(160, vec![make_face(40.0, 40.0, 120.0, 120.0, 0.95)]);
        let detector = StubDetector { faces_by_width: map };
        let embedder = HistogramGeometryEmbedder::default();

        // 1. Non-commercial research backend is refused calmly under default commercial policy.
        let non_comm_backend = DiffusionFaceSwapBackend::new(
            "research-swapper",
            128,
            ReferenceGuidedTileRefiner::new(1.0),
        )
        .unwrap()
        .with_license_class(WeightLicenseClass::NonCommercialResearch);
        let default_opts = FaceIdentityPostPassOptions::for_mode(FaceIdentityMode::Lock);
        let err = run_face_lock_pass(
            &generated,
            &[ref_a.clone()],
            &detector,
            &embedder,
            &non_comm_backend,
            None,
            &default_opts,
        )
        .unwrap_err();
        assert!(err.contains("non-commercial"));
        assert!(!err.contains("#4347"));
        assert!(!err.to_ascii_lowercase().contains("owner decision"));

        // 2. Commercially safe backend succeeds on both single image and multi-frame video sequence.
        let safe_backend = DiffusionFaceSwapBackend::new(
            "cozy-commercial-swap",
            128,
            ReferenceGuidedTileRefiner::new(1.0),
        )
        .unwrap();
        let img_out = run_face_lock_pass(
            &generated,
            &[ref_a.clone()],
            &detector,
            &embedder,
            &safe_backend,
            None,
            &default_opts,
        )
        .unwrap();
        assert_eq!(img_out.faces_detected, 1);
        assert_eq!(img_out.faces_processed, 1);

        let video_out = run_face_lock_video_pass(
            &[generated.clone(), generated],
            &[ref_a],
            &detector,
            &embedder,
            &safe_backend,
            None,
            &default_opts,
        )
        .unwrap();
        assert_eq!(video_out.len(), 2);
        assert_eq!(video_out[0].swapped_faces.len(), 1);
        assert_eq!(video_out[1].swapped_faces.len(), 1);
        assert_eq!(
            video_out[0].swapped_faces[0].track_id,
            video_out[1].swapped_faces[0].track_id
        );
    }

    #[test]
    fn standalone_requests_cpu_models_synthetic_and_spool_outputs() {
        let rgb = [100u8, 140, 180].repeat(64 * 64);
        let img_json = json!({
            "width": 64,
            "height": 64,
            "rgb_base64": encode_base64(&rgb),
        });

        // 1. `refine_faces` parses defaults & validates ranges.
        let refine_req = FaceIdentityRequest::from_payload(
            &json!({
                "image": img_json,
                "references": [img_json],
                "output_format": "png",
            }),
            "refine_faces",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(refine_req.entrypoint, FaceIdentityEntrypoint::RefineFaces);
        assert!((refine_req.strength - DEFAULT_FACE_REFINE_STRENGTH).abs() < 1e-6);
        assert_eq!(refine_req.max_faces, DEFAULT_MAX_FACES);

        // 2. `swap_face` requires at least one reference portrait and refuses calmly when missing.
        let missing_ref_err = FaceIdentityRequest::from_payload(
            &json!({ "image": img_json }),
            "swap-face",
            &BTreeMap::new(),
        )
        .unwrap_err();
        assert!(missing_ref_err.contains("reference"));

        let swap_req = FaceIdentityRequest::from_payload(
            &json!({
                "image": img_json,
                "references": [img_json],
                "strength": 0.85,
                "max_faces": 4,
            }),
            "swap_face",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(swap_req.entrypoint, FaceIdentityEntrypoint::SwapFace);
        assert_eq!(swap_req.max_faces, 4);

        // 3. Real CPU execution with synthetic Strassen `YuNet` + `ArcFaceResNet::tiny` + `AdaInSwapperNet::tiny`!
        let engine = Engine::cpu(SmArch::Sm120);
        let yunet_wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17);
        let yunet = YuNet::from_loader(&yunet_wl, YuNetConfig::yunet_s()).unwrap();
        let arc_wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 29);
        let arcface = ArcFaceResNet::from_loader(&arc_wl, ArcFaceConfig::tiny()).unwrap();
        let swap_wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 41);
        let swap_net = AdaInSwapperNet::from_loader(
            &swap_wl,
            AdaInSwapperConfig::tiny("cozy-adain-tiny", WeightLicenseClass::CommercialSafe),
        )
        .unwrap();
        let models = LoadedFaceIdentityModels {
            detector: YuNetDetector::new(yunet, Arc::clone(&engine)),
            embedder: Some(ArcFaceEmbedder::new(arcface, Arc::clone(&engine))),
            swapper: Some(AdaInLatentSwapper::new(swap_net, Arc::clone(&engine))),
        };
        let mut sink = Vec::new();
        let out = execute_face_identity_with_models(
            "req-face-1",
            &refine_req,
            &models,
            0,
            &AtomicBool::new(false),
            &mut sink,
        )
        .unwrap();
        assert!(!out.cancelled);
        assert_eq!((out.width, out.height), (64, 64));
        assert_eq!(&out.bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // 4. Synthetic smoke pipeline & spool output serialization.
        let mut sink2 = Vec::new();
        let smoke = run_face_identity_synthetic_pipeline(
            "req-face-2",
            &swap_req,
            &AtomicBool::new(false),
            &mut sink2,
        )
        .unwrap();
        assert_eq!(smoke.media_type, "image/webp");
        assert_eq!(&smoke.bytes[..4], b"RIFF");
        assert_eq!(&smoke.bytes[8..12], b"WEBP");

        let dir = tempfile::tempdir().unwrap();
        let invoke: executor_api::Invoke = serde_json::from_value(json!({
            "request_id": "req-face-2",
            "construction": "face-identity",
            "entrypoint": "swap_face",
            "spool": dir.path(),
            "max_output_bytes": 0
        }))
        .unwrap();
        let (res_ref, outputs) =
            write_face_identity_spool_outputs(&invoke, "face-identity", &swap_req, &smoke).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].output_id, "image");
        assert!(res_ref.length > 0);
        let doc: Value = serde_json::from_slice(
            &std::fs::read(dir.path().join(RESULT_DOCUMENT)).unwrap(),
        )
        .unwrap();
        assert_eq!(doc["entrypoint"], "swap_face");
        assert_eq!(doc["faces_swapped"], 0);
        assert_eq!(doc["faces_detected"], 0);
    }

    #[test]
    fn all_six_image_apps_parse_face_identity_and_default_off() {
        let empty = BTreeMap::new();
        let default_payload = json!({ "prompt": "a portrait" });
        let refine_payload = json!({ "prompt": "a portrait", "face_identity": "refine" });
        let lock_payload = json!({ "prompt": "a portrait", "face_identity": "LOCK" });
        let bad_payload = json!({ "prompt": "a portrait", "face_identity": "invalid" });

        // 1. Qwen-Image 2.1
        assert_eq!(
            crate::qwen_image_2_app::QwenImage2RequestExtras::from_payload(&default_payload, &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::qwen_image_2_app::QwenImage2RequestExtras::from_payload(&refine_payload, &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::qwen_image_2_app::QwenImage2RequestExtras::from_payload(&lock_payload, &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(
            crate::qwen_image_2_app::QwenImage2RequestExtras::from_payload(&bad_payload, &empty)
                .is_err()
        );

        // 2. FLUX.2
        assert_eq!(
            crate::flux2_app::Flux2RequestExtras::from_payload(&default_payload, &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::flux2_app::Flux2RequestExtras::from_payload(&refine_payload, &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::flux2_app::Flux2RequestExtras::from_payload(&lock_payload, &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(crate::flux2_app::Flux2RequestExtras::from_payload(&bad_payload, &empty).is_err());

        // 3. MiniMax-H3-Image
        assert_eq!(
            crate::minimax_h3_image_app::MinimaxH3ImageRequest::from_payload(
                &default_payload,
                "generate",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::minimax_h3_image_app::MinimaxH3ImageRequest::from_payload(
                &refine_payload,
                "generate",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::minimax_h3_image_app::MinimaxH3ImageRequest::from_payload(
                &lock_payload,
                "generate",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(
            crate::minimax_h3_image_app::MinimaxH3ImageRequest::from_payload(
                &bad_payload,
                "generate",
                &empty,
            )
            .is_err()
        );

        // 4. Ideogram 4.6
        assert_eq!(
            crate::ideogram_4_6_app::Ideogram46RequestExtras::from_payload(&default_payload, &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::ideogram_4_6_app::Ideogram46RequestExtras::from_payload(&refine_payload, &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::ideogram_4_6_app::Ideogram46RequestExtras::from_payload(&lock_payload, &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(
            crate::ideogram_4_6_app::Ideogram46RequestExtras::from_payload(&bad_payload, &empty)
                .is_err()
        );

        // 5. Fibo 2.0
        assert_eq!(
            crate::fibo2_app::Fibo2RequestExtras::from_payload(&default_payload, "image", &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::fibo2_app::Fibo2RequestExtras::from_payload(&refine_payload, "image", &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::fibo2_app::Fibo2RequestExtras::from_payload(&lock_payload, "image", &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(
            crate::fibo2_app::Fibo2RequestExtras::from_payload(&bad_payload, "image", &empty)
                .is_err()
        );

        // 6. SDXL
        assert_eq!(
            crate::sdxl_app::SdxlRequestExtras::from_payload(&default_payload, &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::sdxl_app::SdxlRequestExtras::from_payload(&refine_payload, &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::sdxl_app::SdxlRequestExtras::from_payload(&lock_payload, &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(crate::sdxl_app::SdxlRequestExtras::from_payload(&bad_payload, &empty).is_err());

        // 7. FLUX.3 Klein
        assert_eq!(
            crate::flux3_klein_app::Flux3KleinRequestExtras::from_payload(
                &default_payload,
                "image",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::flux3_klein_app::Flux3KleinRequestExtras::from_payload(
                &refine_payload,
                "image",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::flux3_klein_app::Flux3KleinRequestExtras::from_payload(
                &lock_payload,
                "image",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(
            crate::flux3_klein_app::Flux3KleinRequestExtras::from_payload(
                &bad_payload,
                "image",
                &empty,
            )
            .is_err()
        );

        // 8. Krea 2
        assert_eq!(
            crate::krea2_app::Krea2RequestExtras::from_payload(&default_payload, "image", &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::krea2_app::Krea2RequestExtras::from_payload(&refine_payload, "image", &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::krea2_app::Krea2RequestExtras::from_payload(&lock_payload, "image", &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(
            crate::krea2_app::Krea2RequestExtras::from_payload(&bad_payload, "image", &empty)
                .is_err()
        );

        // 9. MOSS-Image
        assert_eq!(
            crate::moss_image_app::MossImageRequestExtras::from_payload(
                &default_payload,
                "image",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::moss_image_app::MossImageRequestExtras::from_payload(
                &refine_payload,
                "image",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::moss_image_app::MossImageRequestExtras::from_payload(
                &lock_payload,
                "image",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(
            crate::moss_image_app::MossImageRequestExtras::from_payload(
                &bad_payload,
                "image",
                &empty,
            )
            .is_err()
        );

        // 10. P-H3-Image
        assert_eq!(
            crate::p_h3_image_app::PH3ImageRequest::from_payload(
                &default_payload,
                "generate",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::p_h3_image_app::PH3ImageRequest::from_payload(
                &refine_payload,
                "generate",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::p_h3_image_app::PH3ImageRequest::from_payload(&lock_payload, "generate", &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(
            crate::p_h3_image_app::PH3ImageRequest::from_payload(&bad_payload, "generate", &empty)
                .is_err()
        );

        // 11. HunyuanImage 3.0
        assert_eq!(
            crate::hunyuan_image_3_app::HunyuanImage3RequestExtras::from_payload(
                &default_payload,
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::hunyuan_image_3_app::HunyuanImage3RequestExtras::from_payload(
                &refine_payload,
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::hunyuan_image_3_app::HunyuanImage3RequestExtras::from_payload(
                &lock_payload,
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(
            crate::hunyuan_image_3_app::HunyuanImage3RequestExtras::from_payload(
                &bad_payload,
                &empty,
            )
            .is_err()
        );

        // 12. HiDream-O1
        assert_eq!(
            crate::hidream_o1_app::HiDreamO1RequestExtras::from_payload(
                &default_payload,
                "generate",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::hidream_o1_app::HiDreamO1RequestExtras::from_payload(
                &refine_payload,
                "generate",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::hidream_o1_app::HiDreamO1RequestExtras::from_payload(
                &lock_payload,
                "generate",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(
            crate::hidream_o1_app::HiDreamO1RequestExtras::from_payload(
                &bad_payload,
                "generate",
                &empty,
            )
            .is_err()
        );

        // 13. Anima
        assert_eq!(
            crate::anima_app::AnimaRequestExtras::from_payload(&default_payload, "image", &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::anima_app::AnimaRequestExtras::from_payload(&refine_payload, "image", &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::anima_app::AnimaRequestExtras::from_payload(&lock_payload, "image", &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(
            crate::anima_app::AnimaRequestExtras::from_payload(&bad_payload, "image", &empty)
                .is_err()
        );

        // 14. MiniMax-H3 (video)
        assert_eq!(
            crate::minimax_h3_app::MinimaxH3Request::from_payload(
                &default_payload,
                "generate",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::minimax_h3_app::MinimaxH3Request::from_payload(
                &refine_payload,
                "generate",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::minimax_h3_app::MinimaxH3Request::from_payload(
                &lock_payload,
                "generate",
                &empty,
            )
            .unwrap()
            .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(
            crate::minimax_h3_app::MinimaxH3Request::from_payload(
                &bad_payload,
                "generate",
                &empty,
            )
            .is_err()
        );

        // 15. LTX-2.5 (video)
        assert_eq!(
            crate::ltx25_app::Ltx25Request::from_payload(&default_payload, "generate", &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Off
        );
        assert_eq!(
            crate::ltx25_app::Ltx25Request::from_payload(&refine_payload, "generate", &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Refine
        );
        assert_eq!(
            crate::ltx25_app::Ltx25Request::from_payload(&lock_payload, "generate", &empty)
                .unwrap()
                .face_identity,
            FaceIdentityMode::Lock
        );
        assert!(
            crate::ltx25_app::Ltx25Request::from_payload(&bad_payload, "generate", &empty).is_err()
        );
    }

    #[test]
    fn apply_video_face_identity_post_pass_flat_rgb_noop_and_validation() {
        let bindings = FaceIdentityBindings::default();
        let ref_img = RgbImage::new(8, 8, vec![128u8; 8 * 8 * 3]).unwrap();
        let frames = vec![42u8; 2 * 8 * 8 * 3];

        // 1. Off mode is a strict zero-overhead no-op.
        let out_off = apply_video_face_identity_post_pass_flat_rgb(
            FaceIdentityMode::Off,
            frames.clone(),
            2,
            8,
            8,
            std::slice::from_ref(&ref_img),
            &bindings,
            None,
            "minimax-h3",
        )
        .unwrap();
        assert_eq!(out_off, frames);

        // 2. Empty references is a strict no-op even when Lock/Refine is enabled.
        let out_no_refs = apply_video_face_identity_post_pass_flat_rgb(
            FaceIdentityMode::Lock,
            frames.clone(),
            2,
            8,
            8,
            &[],
            &bindings,
            None,
            "ltx-2.5",
        )
        .unwrap();
        assert_eq!(out_no_refs, frames);

        // 3. Zero frames is a strict no-op.
        let out_zero = apply_video_face_identity_post_pass_flat_rgb(
            FaceIdentityMode::Refine,
            Vec::new(),
            0,
            8,
            8,
            std::slice::from_ref(&ref_img),
            &bindings,
            None,
            "minimax-h3",
        )
        .unwrap();
        assert!(out_zero.is_empty());

        // 4. Mismatched buffer length fails loudly instead of silently truncating or panicking.
        assert!(
            apply_video_face_identity_post_pass_flat_rgb(
                FaceIdentityMode::Lock,
                vec![0u8; 10],
                2,
                8,
                8,
                std::slice::from_ref(&ref_img),
                &bindings,
                None,
                "minimax-h3",
            )
            .is_err()
        );
    }
}
