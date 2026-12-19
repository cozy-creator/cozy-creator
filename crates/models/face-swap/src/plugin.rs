//! Strassen v1 [`ModelPlugin`] implementation for **Face Identity** (`_/face-identity`,
//! aliases `_/face-detailer`, `_/face-swap`, `_/refine-faces`, `_/swap-face`, `cr-409` Wave 4).
//!
//! Owns all face detection, reference face cropping/upscaling (`extract_faces`), face refinement
//! (`refine_faces`), and identity-locked face swapping (`swap_face`) with strict
//! `#![forbid(unsafe_code)]`, single-declaration `#[derive(ModelInputs)]` contracts,
//! `DryRunTape` Stage-1 recording (`cr-415`), and `TapRecorder` oracle taps (`cr-420`).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use cozy_model_catalog::models::face_identity::{
    ExtractFacesInput, ExtractFacesInputFields, RefineFacesInput, RefineFacesInputFields,
    SPEC as FACE_IDENTITY_SPEC, SwapFaceInput, SwapFaceInputFields,
};
use cozy_plugin_spec::{
    ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact, PromptInput,
    StagedInputs, StagedMedia,
};
use face_detailer::{
    CompositeConfig, DetailerConfig, DetectedFace, FaceDetailerPipeline, FaceDetector,
    FaceEmbedder, FaceRefineRequest, FaceRefiner, FeatheredMask, HistogramGeometryEmbedder,
    ReferenceAugmentConfig, ReferenceAugmentOutput, ReferenceCropConfig, YuNetConfig,
    YuNetDetector, augment_references_with_face_crops, color_match_tile,
    infer_yunet_config_from_component, looks_like_yunet_component,
};
#[cfg(any(feature = "cuda", test))]
use face_detailer::YuNet;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
#[cfg(feature = "cuda")]
use strassen::adapter::QuantPolicy;
use strassen::engine::Engine;
use strassen::plan::{DryRunTape, TapeOp};
use strassen::tensor::DType;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen_media::image::{ImageOutputFormat, decode_image_file_rgb, encode_image_rgb};
use strassen_media::{RgbImage, RoundingMode, resize_bilinear_rgb8};
use strassen_model::{
    ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, Result, RunCtx,
    WeightSlots,
};
use tensorfs::format::Component;
use tensorfs::store::Checkpoint;

use crate::align::AlignTemplate;
use crate::embedder::{ARCFACE_COMPONENT_NAME, ArcFaceConfig, ArcFaceEmbedder};
#[cfg(any(feature = "cuda", test))]
use crate::embedder::ArcFaceResNet;
use crate::occluder::FaceOccluder;
use crate::pipeline::{FaceSwapConfig, FaceSwapPipeline, SourceIdentity, VideoFrameSwapOutput};
use crate::swapper::{
    AdaInLatentSwapper, AdaInSwapperConfig, AlignedDiffusionRefiner, DiffusionFaceSwapBackend,
    FaceSwapBackend,
};
#[cfg(any(feature = "cuda", test))]
use crate::swapper::AdaInSwapperNet;
use crate::FaceSwapError;

/// Default blend strength for Phase 1 (`refine` / `refine_faces`).
pub const DEFAULT_FACE_REFINE_STRENGTH: f32 = 0.45;
/// Default blend strength for Phase 2 (`lock` / `swap_face`).
pub const DEFAULT_FACE_LOCK_STRENGTH: f32 = 1.0;
/// Default maximum faces processed per image.
pub const DEFAULT_MAX_FACES: usize = 8;
/// Upper bound on `max_faces` accepted by standalone requests.
pub const MAX_ALLOWED_FACES: usize = 16;
/// Default maximum extracted face crops per reference image for `extract_faces`.
pub const DEFAULT_MAX_CROPS_PER_REFERENCE: usize = 2;
/// Default maximum total extracted face crops for `extract_faces`.
pub const DEFAULT_MAX_TOTAL_CROPS: usize = 4;
/// Default target square size (px) for cropped/upscaled face portraits in `extract_faces`.
pub const DEFAULT_EXTRACT_TARGET_SIZE: usize = 512;
/// Default maximum face area fraction below which a wide/full-body reference gets a tight crop.
pub const DEFAULT_MAX_FACE_AREA_FRACTION: f32 = 0.20;

// ============================================================================
// Component Discovery & Config Inference (ArcFace & AdaIN Swapper)
// ============================================================================

/// Structural heuristic identifying a native Strassen **ArcFace** (`face-swap`) component.
pub fn looks_like_arcface_component(component: &Component) -> bool {
    let has = |bare: &str| {
        let emb_prefixed = format!("{ARCFACE_COMPONENT_NAME}.{bare}");
        let model_prefixed = format!("model.{bare}");
        component
            .tensors
            .iter()
            .any(|t| t.key == bare || t.key == emb_prefixed || t.key == model_prefixed)
    };
    has("conv1.weight")
        && has("layer1.0.conv1.weight")
        && has("fc.weight")
        && has("features.running_mean")
}

/// Infer [`ArcFaceConfig`] and tensor key prefix (`""`, `"face_embedder."`, or `"model."`)
/// from a `cozytensors/1` component.
pub fn infer_arcface_config_from_component(
    component: &Component,
) -> strassen::Result<(ArcFaceConfig, String)> {
    let mut shapes = BTreeMap::new();
    for t in &component.tensors {
        shapes.insert(
            t.key.clone(),
            t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>(),
        );
    }
    let emb_key = format!("{ARCFACE_COMPONENT_NAME}.conv1.weight");
    let key_prefix = if shapes.contains_key("conv1.weight") {
        String::new()
    } else if shapes.contains_key(&emb_key) {
        format!("{ARCFACE_COMPONENT_NAME}.")
    } else if shapes.contains_key("model.conv1.weight") {
        "model.".to_owned()
    } else {
        return Err(strassen::Error::Config(
            "face_embedder component is missing conv1.weight".into(),
        ));
    };
    let get = |bare: &str| -> Option<&[usize]> {
        if key_prefix.is_empty() {
            shapes.get(bare).map(Vec::as_slice)
        } else {
            shapes
                .get(&format!("{key_prefix}{bare}"))
                .map(Vec::as_slice)
        }
    };

    let mut cfg = ArcFaceConfig::ir_se50();
    if let Some(stem) = get("conv1.weight")
        && stem.len() == 4
    {
        cfg.stem_channels = stem[0];
    }
    for stage in 0..4 {
        let mut blocks = 0usize;
        while get(&format!("layer{}.{blocks}.conv1.weight", stage + 1)).is_some() {
            blocks += 1;
        }
        if blocks > 0 {
            cfg.stage_blocks[stage] = blocks;
        }
        if let Some(s0) = get(&format!("layer{}.0.conv1.weight", stage + 1))
            && s0.len() == 4
        {
            cfg.stage_channels[stage] = s0[0];
        }
    }
    if let Some(se1) = get("layer1.0.se.fc1.weight")
        && se1.len() == 4
        && se1[0] > 0
    {
        cfg.use_se = true;
        cfg.se_reduction = (cfg.stage_channels[0] / se1[0]).max(1);
    } else {
        cfg.use_se = false;
    }
    if let Some(fc) = get("fc.weight")
        && fc.len() == 2
        && cfg.stage_channels[3] > 0
    {
        cfg.embedding_dim = fc[0];
        let area = fc[1] / cfg.stage_channels[3];
        let side = area.isqrt();
        if side > 0 && side * side == area {
            cfg.input_size = side * 16;
        }
    }
    cfg.model_name = match (cfg.stage_blocks, cfg.use_se) {
        ([3, 13, 30, 3], false) => "arcface-ir100".to_owned(),
        ([3, 13, 30, 3], true) => "arcface-ir-se100".to_owned(),
        ([3, 4, 14, 3], false) => "arcface-ir50".to_owned(),
        ([3, 4, 14, 3], true) => "arcface-ir-se50".to_owned(),
        ([2, 2, 2, 2], false) => "arcface-r18".to_owned(),
        ([1, 1, 1, 1], true) if cfg.stem_channels == 8 => "arcface-ir-se-tiny".to_owned(),
        _ => cfg.model_name,
    };
    if let Some(name) = component
        .config
        .get("model_name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cfg.model_name = name.to_owned();
    }
    cfg.validate()
        .map_err(|e| strassen::Error::Config(e.to_string()))?;
    Ok((cfg, key_prefix))
}

/// Structural heuristic identifying a native Strassen **AdaIN Latent Swapper** (`face-swap`)
/// component.
pub fn looks_like_adain_swapper_component(component: &Component) -> bool {
    let has = |bare: &str| {
        let swp_prefixed = format!("face_swapper.{bare}");
        let model_prefixed = format!("model.{bare}");
        component
            .tensors
            .iter()
            .any(|t| t.key == bare || t.key == swp_prefixed || t.key == model_prefixed)
    };
    has("encoder.stem.weight")
        && has("bottleneck.0.style1.weight")
        && has("decoder.out_conv.weight")
}

/// Infer [`AdaInSwapperConfig`] and tensor key prefix (`""`, `"face_swapper."`, or `"model."`)
/// from a `cozytensors/1` component.
pub fn infer_adain_swapper_config_from_component(
    component: &Component,
) -> strassen::Result<(AdaInSwapperConfig, String)> {
    let mut shapes = BTreeMap::new();
    for t in &component.tensors {
        shapes.insert(
            t.key.clone(),
            t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>(),
        );
    }
    let key_prefix = if shapes.contains_key("encoder.stem.weight") {
        String::new()
    } else if shapes.contains_key("face_swapper.encoder.stem.weight") {
        "face_swapper.".to_owned()
    } else if shapes.contains_key("model.encoder.stem.weight") {
        "model.".to_owned()
    } else {
        return Err(strassen::Error::Config(
            "face_swapper component is missing encoder.stem.weight".into(),
        ));
    };
    let get = |bare: &str| -> Option<&[usize]> {
        if key_prefix.is_empty() {
            shapes.get(bare).map(Vec::as_slice)
        } else {
            shapes
                .get(&format!("{key_prefix}{bare}"))
                .map(Vec::as_slice)
        }
    };

    let base_channels = get("encoder.stem.weight")
        .filter(|s| s.len() == 4)
        .map_or(64, |s| s[0]);
    let mut num_downsamples = 0usize;
    let mut max_channels = base_channels;
    while let Some(d) = get(&format!("encoder.down.{num_downsamples}.weight")) {
        if d.len() == 4 {
            max_channels = max_channels.max(d[0]);
        }
        num_downsamples += 1;
    }
    let mut num_adain_blocks = 0usize;
    while get(&format!("bottleneck.{num_adain_blocks}.style1.weight")).is_some() {
        num_adain_blocks += 1;
    }
    let embedding_dim = get("bottleneck.0.style1.weight")
        .filter(|s| s.len() == 2)
        .map_or(512, |s| s[1]);

    let model_name = component
        .config
        .get("model_name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| {
            if !component.class.name.trim().is_empty() {
                component.class.name.clone()
            } else {
                "adain-swapper".to_owned()
            }
        });
    let input_size = component
        .config
        .get("input_size")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or_else(|| {
            if base_channels < 32 {
                64
            } else if model_name.to_ascii_lowercase().contains("128") {
                128
            } else {
                256
            }
        });
    let align_template = if input_size == 128 {
        AlignTemplate::InSwapper128
    } else {
        AlignTemplate::HyperSwap256
    };

    let cfg = AdaInSwapperConfig {
        model_name,
        input_size,
        align_template,
        embedding_dim,
        base_channels,
        max_channels,
        num_downsamples: num_downsamples.max(1),
        num_adain_blocks: num_adain_blocks.max(1),
        adain_eps: 1e-5,
    };
    cfg.validate()
        .map_err(|e| strassen::Error::Config(e.to_string()))?;
    Ok((cfg, key_prefix))
}

// ============================================================================
// Universal `face_identity` Mode & Companion Bindings
// ============================================================================

/// Universal post-generation face-identity preservation mode (`"off" | "refine" | "lock"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaceIdentityMode {
    #[default]
    Off,
    Refine,
    Lock,
}

impl FaceIdentityMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Refine => "refine",
            Self::Lock => "lock",
        }
    }

    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub fn parse_str(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "refine" => Ok(Self::Refine),
            "lock" => Ok(Self::Lock),
            _ => Err("`face_identity` must be `off`, `refine`, or `lock`.".to_owned()),
        }
    }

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

/// Optional face-identity model weights discovered across bound checkpoints.
#[derive(Clone, Default, Debug)]
pub struct FaceIdentityBindings {
    pub face_detector: Option<BoundFaceComponent<YuNetConfig>>,
    pub face_embedder: Option<BoundFaceComponent<ArcFaceConfig>>,
    pub face_swapper: Option<BoundFaceComponent<AdaInSwapperConfig>>,
}

impl FaceIdentityBindings {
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
// Pluggable Borrowed Adapters & Reference-Guided Tile Refiner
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
    ) -> crate::Result<RgbImage> {
        self.0
            .swap_aligned_face(target_aligned, source_embedding, source_crop)
    }
}

/// Pure-Rust tile refiner used when refining or locking faces without a dedicated second-pass
/// diffusion callback or AdaIN swapper checkpoint.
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
            .as_chunks::<3>()
            .0
            .iter()
            .zip(tile.data.as_chunks::<3>().0)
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
    ) -> crate::Result<RgbImage> {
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
    pub strength: f32,
    pub max_faces: usize,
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

/// Phase 1 (`"refine"`): multi-face detection, optimal bipartite matching, bystander rejection,
/// zoomed masked refinement, and feathered CIE L*a*b* compositing.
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
            Err(FaceSwapError::Geometry(_)) => continue,
            Err(other) => return Err(calm_face_swap_error(other)),
        }
    }
    Ok(sources)
}

fn build_face_swap_config(opts: &FaceIdentityPostPassOptions) -> FaceSwapConfig {
    FaceSwapConfig {
        max_faces_to_swap: opts.max_faces.clamp(1, MAX_ALLOWED_FACES),
        composite: CompositeConfig {
            blend_strength: opts.strength.clamp(0.0, 1.0),
            ..CompositeConfig::default()
        },
        ..FaceSwapConfig::default()
    }
}

/// Phase 2 (`"lock"`): post-gen occluder-aware multi-face swap/lock with bystander protection.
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

/// Phase 2 (`"lock"`) video sequence helper with temporal EMA landmark smoothing.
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
}

// ============================================================================
// Typed Wire Input Contracts (`extract_faces`, `refine_faces`, `swap_face`)
// ============================================================================

/// Wire input contract for `face-identity/extract_faces`.
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "extract_faces",
    summary = "Detect faces in reference images and return cropped, upscaled face portraits (or an empty list if no small faces are detected)."
)]
pub struct FaceExtractInputs {
    #[cozy(flatten)]
    pub catalog: ExtractFacesInput,
    #[cozy(staged_media(image), alias = "target", alias = "picture", alias = "input")]
    pub image: Option<StagedMedia>,
    #[cozy(staged_media(image))]
    pub source: Option<StagedMedia>,
    #[cozy(staged_media(image), alias = "instructions")]
    pub prompt: Option<PromptInput>,
    pub output_format: Option<String>,
}

/// Wire input contract for `face-identity/refine_faces`.
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "refine_faces",
    summary = "Detect, match, and refine faces in an image against supplied reference portraits."
)]
pub struct FaceRefineInputs {
    #[cozy(flatten)]
    pub catalog: RefineFacesInput,
    #[cozy(staged_media(image))]
    pub source: Option<StagedMedia>,
    #[cozy(staged_media(image), alias = "instructions")]
    pub prompt: Option<PromptInput>,
    pub output_format: Option<String>,
}

/// Wire input contract for `face-identity/swap_face`.
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "swap_face",
    summary = "Swap and lock matched reference identities onto detected faces with occlusion-aware blending."
)]
pub struct FaceSwapInputs {
    #[cozy(flatten)]
    pub catalog: SwapFaceInput,
    #[cozy(staged_media(image))]
    pub source: Option<StagedMedia>,
    #[cozy(staged_media(image), alias = "instructions")]
    pub prompt: Option<PromptInput>,
    pub output_format: Option<String>,
}

/// Canonical entrypoint handled by [`FaceIdentityPlugin`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FaceIdentityEntrypoint {
    ExtractFaces,
    RefineFaces,
    SwapFace,
}

impl FaceIdentityEntrypoint {
    pub fn from_entrypoint(entrypoint: &str) -> Result<Self> {
        let normalized = entrypoint.trim().to_ascii_lowercase().replace('-', "_");
        match normalized.as_str() {
            "extract_faces" | "crop_faces" | "extract" | "crop" => Ok(Self::ExtractFaces),
            "" | "refine_faces" | "detail_faces" | "refine" => Ok(Self::RefineFaces),
            "swap_face" | "swap_faces" | "lock_faces" | "lock" => Ok(Self::SwapFace),
            other => Err(ModelError::InvalidInput(format!(
                "Unsupported face-identity entrypoint `{other}` (expected `extract_faces`, `refine_faces`, or `swap_face`)."
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExtractFaces => "extract_faces",
            Self::RefineFaces => "refine_faces",
            Self::SwapFace => "swap_face",
        }
    }

    pub const fn mode(self) -> FaceIdentityMode {
        match self {
            Self::ExtractFaces | Self::RefineFaces => FaceIdentityMode::Refine,
            Self::SwapFace => FaceIdentityMode::Lock,
        }
    }

    pub const fn stage_label(self) -> &'static str {
        match self {
            Self::ExtractFaces => "cropping reference faces",
            Self::RefineFaces => "refining faces",
            Self::SwapFace => "locking face identity",
        }
    }

    pub const fn processed_field_name(self) -> &'static str {
        match self {
            Self::ExtractFaces => "crops_extracted",
            Self::RefineFaces => "faces_refined",
            Self::SwapFace => "faces_swapped",
        }
    }
}

#[derive(Debug, Clone)]
struct NormalizedFaceIdentityRequest {
    entrypoint: FaceIdentityEntrypoint,
    image: Option<StagedMedia>,
    references: Vec<StagedMedia>,
    strength: f32,
    max_faces: usize,
    max_crops_per_reference: usize,
    max_total_crops: usize,
    target_size: usize,
    max_face_area_fraction: f32,
    output_format: ImageFormat,
}

impl NormalizedFaceIdentityRequest {
    fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("entrypoint".into(), Value::from(self.entrypoint.as_str()));
        f.insert("mode".into(), Value::from(self.entrypoint.mode().as_str()));
        f.insert("references".into(), Value::from(self.references.len()));
        f.insert("strength".into(), Value::from(f64::from(self.strength)));
        f.insert("max_faces".into(), Value::from(self.max_faces));
        f.insert(
            "output_format".into(),
            Value::from(self.output_format.as_str()),
        );
        f
    }

    fn post_pass_options(&self) -> FaceIdentityPostPassOptions {
        FaceIdentityPostPassOptions {
            mode: self.entrypoint.mode(),
            strength: self.strength,
            max_faces: self.max_faces,
        }
    }

    fn augment_config(&self) -> ReferenceAugmentConfig {
        ReferenceAugmentConfig {
            max_crops_per_reference: self.max_crops_per_reference,
            max_total_augmented_crops: self.max_total_crops,
            max_face_area_fraction: self.max_face_area_fraction,
            crop: ReferenceCropConfig {
                target_size: Some(self.target_size),
                ..ReferenceCropConfig::default()
            },
            ..ReferenceAugmentConfig::default()
        }
    }
}

fn parse_output_format(raw: Option<String>) -> Result<ImageFormat> {
    match raw.as_deref().map(str::trim) {
        None | Some("") => Ok(ImageFormat::Webp),
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "webp" => Ok(ImageFormat::Webp),
            "png" => Ok(ImageFormat::Png),
            other => Err(ModelError::InvalidInput(format!(
                "unsupported face-identity `output_format` {other:?} (expected `webp` or `png`)"
            ))),
        },
    }
}

fn collect_references(
    mut refs: Vec<StagedMedia>,
    source: Option<StagedMedia>,
    prompt: Option<PromptInput>,
) -> Vec<StagedMedia> {
    if let Some(s) = source {
        refs.push(s);
    }
    if refs.is_empty()
        && let Some(p) = prompt
    {
        for r in p.references {
            refs.push(r.media);
        }
    }
    refs
}

fn consume_extract_inputs(inputs: FaceExtractInputs) -> Result<NormalizedFaceIdentityRequest> {
    let FaceExtractInputsFields {
        catalog,
        image,
        source,
        prompt,
        output_format,
    } = inputs.into_fields();
    let ExtractFacesInputFields {
        references,
        max_crops_per_reference,
        max_total_crops,
        target_size,
        max_face_area_fraction,
    } = catalog.into_fields();

    let mut references = collect_references(references, source, prompt);
    if references.is_empty()
        && let Some(ref single_img) = image
    {
        references.push(single_img.clone());
    }
    Ok(NormalizedFaceIdentityRequest {
        entrypoint: FaceIdentityEntrypoint::ExtractFaces,
        image,
        references,
        strength: DEFAULT_FACE_REFINE_STRENGTH,
        max_faces: DEFAULT_MAX_FACES,
        max_crops_per_reference: max_crops_per_reference as usize,
        max_total_crops: max_total_crops as usize,
        target_size: target_size as usize,
        max_face_area_fraction: max_face_area_fraction as f32,
        output_format: parse_output_format(output_format)?,
    })
}

fn consume_refine_inputs(inputs: FaceRefineInputs) -> Result<NormalizedFaceIdentityRequest> {
    let FaceRefineInputsFields {
        catalog,
        source,
        prompt,
        output_format,
    } = inputs.into_fields();
    let RefineFacesInputFields {
        image,
        references,
        strength,
        max_faces,
    } = catalog.into_fields();

    let references = collect_references(references, source, prompt);
    Ok(NormalizedFaceIdentityRequest {
        entrypoint: FaceIdentityEntrypoint::RefineFaces,
        image: Some(image),
        references,
        strength: strength as f32,
        max_faces: max_faces as usize,
        max_crops_per_reference: DEFAULT_MAX_CROPS_PER_REFERENCE,
        max_total_crops: DEFAULT_MAX_TOTAL_CROPS,
        target_size: DEFAULT_EXTRACT_TARGET_SIZE,
        max_face_area_fraction: DEFAULT_MAX_FACE_AREA_FRACTION,
        output_format: parse_output_format(output_format)?,
    })
}

fn consume_swap_inputs(inputs: FaceSwapInputs) -> Result<NormalizedFaceIdentityRequest> {
    let FaceSwapInputsFields {
        catalog,
        source,
        prompt,
        output_format,
    } = inputs.into_fields();
    let SwapFaceInputFields {
        image,
        references,
        strength,
        max_faces,
    } = catalog.into_fields();

    let references = collect_references(references, source, prompt);
    if references.is_empty() {
        return Err(ModelError::InvalidInput(
            "Face swap requires at least one reference portrait image in `references`.".to_owned(),
        ));
    }
    Ok(NormalizedFaceIdentityRequest {
        entrypoint: FaceIdentityEntrypoint::SwapFace,
        image: Some(image),
        references,
        strength: strength as f32,
        max_faces: max_faces as usize,
        max_crops_per_reference: DEFAULT_MAX_CROPS_PER_REFERENCE,
        max_total_crops: DEFAULT_MAX_TOTAL_CROPS,
        target_size: DEFAULT_EXTRACT_TARGET_SIZE,
        max_face_area_fraction: DEFAULT_MAX_FACE_AREA_FRACTION,
        output_format: parse_output_format(output_format)?,
    })
}

/// Build a Stage-1 [`DryRunTape`] describing the face-identity detection/embedding/swap ops
/// (`cr-415`, zero hand-rolled VRAM formulas).
pub fn build_face_identity_dry_run_tape(
    width: usize,
    height: usize,
    entrypoint: FaceIdentityEntrypoint,
) -> DryRunTape {
    let mut tape = DryRunTape::new("face-identity");
    tape.record_op(TapeOp::new(
        "yunet.detect",
        vec![vec![1, 3, height.max(32), width.max(32)]],
        vec![vec![1, 15, (height / 8).max(1), (width / 8).max(1)]],
        DType::F32,
    ));
    if matches!(
        entrypoint,
        FaceIdentityEntrypoint::RefineFaces | FaceIdentityEntrypoint::SwapFace
    ) {
        tape.record_op(TapeOp::new(
            "arcface.embed",
            vec![vec![1, 3, 112, 112]],
            vec![vec![1, 512]],
            DType::F32,
        ));
    }
    if entrypoint == FaceIdentityEntrypoint::SwapFace {
        tape.record_op(TapeOp::new(
            "adain.swap_face",
            vec![vec![1, 3, 256, 256], vec![1, 512]],
            vec![vec![1, 3, 256, 256]],
            DType::F32,
        ));
    }
    tape
}

/// Resident warm GPU/CPU session for `face-identity` (`YuNet` + optional `ArcFace` + optional
/// `AdaInLatentSwapper`).
///
/// Returns `supports_host_ram_demotion() == false` because face-identity weights are non-VMM
/// allocations that must be dropped to free 100% of GPU VRAM on host-RAM demotion.
pub struct FaceIdentitySession {
    engine: Arc<Engine>,
    models: LoadedFaceIdentityModels,
}

impl FaceIdentitySession {
    pub fn new(engine: Arc<Engine>, models: LoadedFaceIdentityModels) -> Self {
        Self { engine, models }
    }

    pub fn models(&self) -> &LoadedFaceIdentityModels {
        &self.models
    }
}

impl ModelSession for FaceIdentitySession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn supports_host_ram_demotion(&self) -> bool {
        false
    }

    fn release_scratch(&mut self) {
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Strassen v1 [`ModelPlugin`] for **Face Identity** (`_/face-identity`).
#[derive(Debug, Default)]
pub struct FaceIdentityPlugin;

impl FaceIdentityPlugin {
    pub fn new() -> Self {
        Self
    }

    fn decode_staged_rgb(media: &StagedMedia) -> Result<RgbImage> {
        let resolved = media.resolved().ok_or_else(|| {
            ModelError::InvalidInput(format!("staged image `{}` was not resolved", media.id()))
        })?;
        let path = resolved.path().ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "staged image `{}` has no backing file path",
                media.id()
            ))
        })?;
        let (w, h, rgb) = decode_image_file_rgb(path).map_err(|e| {
            ModelError::Execution(format!(
                "decode face-identity input {}: {e}",
                path.display()
            ))
        })?;
        RgbImage::new(w as usize, h as usize, rgb)
            .map_err(|e| ModelError::Execution(format!("face-identity RGB buffer error: {e}")))
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedFaceIdentityRequest,
    ) -> Result<ModelOutput> {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        let mut references = Vec::with_capacity(req.references.len());
        for src in &req.references {
            references.push(Self::decode_staged_rgb(src)?);
        }

        let media_fmt = match req.output_format {
            ImageFormat::Png => ImageOutputFormat::Png,
            ImageFormat::Webp | ImageFormat::Jpeg => ImageOutputFormat::Webp,
        };

        if req.entrypoint == FaceIdentityEntrypoint::ExtractFaces {
            let (peak_vram_bytes, aug) = if references.is_empty() {
                let peak = ctx.engine().mem_info().map_or(0, |(used, _)| used);
                (
                    peak,
                    ReferenceAugmentOutput {
                        references: Vec::new(),
                        extracted_crops: Vec::new(),
                    },
                )
            } else {
                let mut local_session: Option<Box<dyn ModelSession>> = None;
                if ctx.session_mut().is_none() {
                    let sess = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
                    local_session = Some(sess);
                }
                let session_ref: &mut FaceIdentitySession = match local_session.as_deref_mut() {
                    Some(s) => s.as_any_mut().downcast_mut::<FaceIdentitySession>(),
                    None => ctx
                        .session_mut()
                        .and_then(|s| s.as_any_mut().downcast_mut::<FaceIdentitySession>()),
                }
                .ok_or_else(|| {
                    ModelError::Execution("face-identity session missing or type mismatch".into())
                })?;
                let peak = session_ref.engine.mem_info().map_or(0, |(used, _)| used);
                let cfg = req.augment_config();
                let aug = augment_reference_rgb_with_face_crops(
                    &session_ref.models.detector,
                    &references,
                    &cfg,
                )
                .map_err(ModelError::Execution)?;
                (peak, aug)
            };

            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }

            ctx.set_stage(req.entrypoint.stage_label());
            ctx.progress(1, 1);

            let mut artifacts = Vec::with_capacity(aug.extracted_crops.len());
            let mut source_ref_indices = Vec::with_capacity(aug.extracted_crops.len());
            let mut per_image_meta = Vec::with_capacity(aug.extracted_crops.len());
            for crop in &aug.extracted_crops {
                let w = crop.crop.image.width as u32;
                let h = crop.crop.image.height as u32;
                let bytes = encode_image_rgb(&crop.crop.image.data, w, h, media_fmt).map_err(
                    |e| ModelError::Execution(format!("face-identity crop encode failed: {e}")),
                )?;
                let art = ctx.emit_image(bytes, req.output_format, w, h, None, None)?;
                artifacts.push(OutputArtifact::Image(art));
                source_ref_indices.push(crop.source_ref_index);
                let mut item_meta = BTreeMap::new();
                item_meta.insert("source_ref_index".into(), json!(crop.source_ref_index));
                per_image_meta.push(item_meta);
            }

            let count = artifacts.len();
            if ctx.tap_enabled() {
                ctx.tap_f32("faces.extracted", None, vec![1], &[count as f32]);
            }

            let meta = ctx.run_meta_mut();
            meta.format = req.output_format;
            meta.image_collection_result = true;
            meta.per_image_meta = per_image_meta;
            meta.peak_vram_bytes = peak_vram_bytes;
            meta.extra_doc_fields
                .insert("entrypoint".into(), json!(req.entrypoint.as_str()));
            meta.extra_doc_fields
                .insert("faces_detected".into(), json!(count));
            meta.extra_doc_fields.insert(
                req.entrypoint.processed_field_name().into(),
                json!(count),
            );
            meta.extra_doc_fields
                .insert("source_ref_indices".into(), json!(source_ref_indices));

            return Ok(ModelOutput::Multi { artifacts });
        }

        let Some(image_src) = req.image.as_ref() else {
            return Err(ModelError::InvalidInput(
                "Please provide an input `image` to process.".into(),
            ));
        };
        let target = Self::decode_staged_rgb(image_src)?;
        let opts = req.post_pass_options();

        // When `refine_faces` is called with zero references, face refinement is a clean no-op
        // that does not require `face_embedder` (or any model weights) to be loaded.
        let (peak_vram_bytes, post) = if !opts.mode.is_enabled() || references.is_empty() {
            let peak = ctx.engine().mem_info().map_or(0, |(used, _)| used);
            (
                peak,
                FaceIdentityPostPassResult {
                    image: target,
                    faces_detected: 0,
                    faces_processed: 0,
                },
            )
        } else {
            let mut local_session: Option<Box<dyn ModelSession>> = None;
            if ctx.session_mut().is_none() {
                let sess = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
                local_session = Some(sess);
            }
            let session_ref: &mut FaceIdentitySession = match local_session.as_deref_mut() {
                Some(s) => s.as_any_mut().downcast_mut::<FaceIdentitySession>(),
                None => ctx
                    .session_mut()
                    .and_then(|s| s.as_any_mut().downcast_mut::<FaceIdentitySession>()),
            }
            .ok_or_else(|| {
                ModelError::Execution("face-identity session missing or type mismatch".into())
            })?;
            let peak = session_ref.engine.mem_info().map_or(0, |(used, _)| used);
            let post = session_ref
                .models
                .apply_post_pass(&target, &references, &opts)
                .map_err(ModelError::Execution)?;
            (peak, post)
        };

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        ctx.set_stage(req.entrypoint.stage_label());
        ctx.progress(1, 1);

        let out_w = post.image.width as u32;
        let out_h = post.image.height as u32;

        if ctx.tap_enabled() {
            ctx.tap_f32(
                "faces.summary",
                None,
                vec![2],
                &[post.faces_detected as f32, post.faces_processed as f32],
            );
            let rgb_f32: Vec<f32> = post
                .image
                .data
                .iter()
                .map(|&b| f32::from(b) / 255.0)
                .collect();
            ctx.tap_f32(
                "image",
                None,
                vec![out_h as usize, out_w as usize, 3],
                &rgb_f32,
            );
            ctx.tap_recorder_mut()
                .set_decoded_rgb(post.image.data.clone());
        }

        let bytes = encode_image_rgb(&post.image.data, out_w, out_h, media_fmt)
            .map_err(|e| ModelError::Execution(format!("face-identity image encode failed: {e}")))?;
        let artifact = ctx.emit_image(bytes, req.output_format, out_w, out_h, None, None)?;

        let meta = ctx.run_meta_mut();
        meta.width = out_w;
        meta.height = out_h;
        meta.format = req.output_format;
        meta.single_image_result = true;
        meta.peak_vram_bytes = peak_vram_bytes;
        meta.extra_doc_fields
            .insert("entrypoint".into(), json!(req.entrypoint.as_str()));
        meta.extra_doc_fields
            .insert("faces_detected".into(), json!(post.faces_detected));
        meta.extra_doc_fields.insert(
            req.entrypoint.processed_field_name().into(),
            json!(post.faces_processed),
        );

        Ok(ModelOutput::Image(artifact))
    }
}

impl ModelPlugin for FaceIdentityPlugin {
    type Inputs = FaceExtractInputs;

    fn spec(&self) -> &'static ModelSpec {
        &FACE_IDENTITY_SPEC
    }

    fn wire_fields_for_entrypoint(
        &self,
        entrypoint: &str,
    ) -> Option<&'static [cozy_plugin_spec::InputFieldSpec]> {
        match FaceIdentityEntrypoint::from_entrypoint(entrypoint).ok()? {
            FaceIdentityEntrypoint::ExtractFaces => Some(FaceExtractInputs::FIELDS),
            FaceIdentityEntrypoint::RefineFaces => Some(FaceRefineInputs::FIELDS),
            FaceIdentityEntrypoint::SwapFace => Some(FaceSwapInputs::FIELDS),
        }
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        let all_ckpts = weights.all_checkpoints();
        let Some(primary) = all_ckpts.first() else {
            return Err(ModelError::Weights(
                "Face identity preservation requires face detector model weights to be loaded."
                    .into(),
            ));
        };
        let bindings = extract_face_identity_bindings(
            primary,
            weights.checkpoints(),
        );

        #[cfg(feature = "cuda")]
        {
            let Some(det_slot) = bindings.face_detector.as_ref() else {
                return Err(ModelError::Weights(
                    "Face identity preservation requires face detector model weights to be loaded."
                        .into(),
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
                .map_err(|e| ModelError::Weights(format!("Failed to load face detector weights: {e}")))?;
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
                    .map_err(|e| {
                        ModelError::Weights(format!("Failed to load face embedder weights: {e}"))
                    })?;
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
                    .map_err(|e| {
                        ModelError::Weights(format!("Failed to load face swapper weights: {e}"))
                    })?;
                Some(AdaInLatentSwapper::new(net, Arc::clone(&engine)))
            } else {
                None
            };

            Ok(Box::new(FaceIdentitySession::new(
                engine,
                LoadedFaceIdentityModels {
                    detector,
                    embedder,
                    swapper,
                },
            )))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (engine, bindings);
            Err(ModelError::Execution(
                "FaceIdentity live checkpoint loading requires a CUDA build (`--features cuda`)"
                    .into(),
            ))
        }
    }

    fn prepare(
        &self,
        entrypoint: &str,
        mut payload: Value,
        _meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let ep = FaceIdentityEntrypoint::from_entrypoint(entrypoint)?;
        if payload.is_null() {
            payload = json!({});
        }
        if let Some(obj) = payload.as_object() {
            for k in obj.keys() {
                self.spec().check_retired_field(Some(ep.as_str()), k)?;
            }
        }
        // For `swap_face`, if the caller supplied `source` or `prompt`/`instructions` without
        // `references`, allow the wire parser to proceed so `consume_swap_inputs` merges them and
        // returns the calm reference-required message when none are present.
        if ep == FaceIdentityEntrypoint::SwapFace
            && let Some(obj) = payload.as_object_mut()
            && !obj.contains_key("references")
            && !obj.contains_key("reference_images")
            && !obj.contains_key("sources")
            && !obj.contains_key("images")
        {
            obj.insert("references".to_owned(), json!([]));
        }

        let req = match ep {
            FaceIdentityEntrypoint::ExtractFaces => {
                consume_extract_inputs(FaceExtractInputs::from_wire_value(payload)?)?
            }
            FaceIdentityEntrypoint::RefineFaces => {
                consume_refine_inputs(FaceRefineInputs::from_wire_value(payload)?)?
            }
            FaceIdentityEntrypoint::SwapFace => {
                consume_swap_inputs(FaceSwapInputs::from_wire_value(payload)?)?
            }
        };
        let features = req.summary_features();
        Ok(PreparedInvocation {
            entrypoint: ep.as_str().to_owned(),
            request: Box::new(req),
            features,
            geometry: None,
            adjustments: Vec::new(),
            text_pre_encode: None,
            turbo: false,
            variant_override: None,
            lora_activations: BTreeMap::new(),
            session_key_tags: BTreeMap::new(),
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared
            .request
            .downcast_mut::<NormalizedFaceIdentityRequest>()
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "face-identity received mismatched prepared request type".into(),
                )
            })?;
        if let Some(ref mut img) = req.image {
            img.resolve("image", MediaKind::Image, staged)?;
        }
        for (i, r) in req.references.iter_mut().enumerate() {
            r.resolve(&format!("references[{i}]"), MediaKind::Image, staged)?;
        }
        Ok(())
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        let req = *prepared
            .request
            .downcast::<NormalizedFaceIdentityRequest>()
            .map_err(|_| {
                ModelError::InvalidInput(
                    "face-identity received mismatched prepared request type".into(),
                )
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let mut req = consume_extract_inputs(inputs)?;
        if let Some(ref mut img) = req.image {
            img.resolve("image", MediaKind::Image, ctx.staged_inputs())?;
        }
        for (i, r) in req.references.iter_mut().enumerate() {
            r.resolve(
                &format!("references[{i}]"),
                MediaKind::Image,
                ctx.staged_inputs(),
            )?;
        }
        self.execute_normalized(ctx, req)
    }
}

#[cfg(test)]
mod tests {
    use cozy_plugin_spec::ResolvedStagedMedia;
    use strassen::weights::WeightLoader;
    use strassen::{QuantLane, SmArch};
    use strassen_model::{ErasedModelPlugin, LocalRunHarness, compare_against_oracle};

    use super::*;

    struct StubDetector {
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
    fn face_identity_spec_inputs_parity_and_dry_run_tape() {
        let plugin = FaceIdentityPlugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/face-identity");
        assert_eq!(spec.family, "face-identity");
        for ep_name in ["extract_faces", "refine_faces", "swap_face"] {
            let ep = spec.entrypoint(ep_name).expect("catalog entrypoint");
            let wire_fields = ModelPlugin::wire_fields_for_entrypoint(&plugin, ep_name)
                .expect("wire fields");
            for catalog_field in ep.fields {
                assert!(
                    wire_fields.iter().any(|f| f.name == catalog_field.name),
                    "entrypoint `{ep_name}` missing catalog field `{}`",
                    catalog_field.name
                );
            }
        }

        let mut t1 = build_face_identity_dry_run_tape(512, 512, FaceIdentityEntrypoint::SwapFace);
        let mut t2 = build_face_identity_dry_run_tape(512, 512, FaceIdentityEntrypoint::SwapFace);
        t1.label = "face-identity".into();
        t2.label = "renamed".into();
        assert_eq!(t1.ops.len(), 3);
        assert_eq!(t1.op_sequence_fingerprint(), t2.op_sequence_fingerprint());
    }

    #[test]
    fn face_identity_mode_parsing_and_calm_errors() {
        assert_eq!(FaceIdentityMode::default(), FaceIdentityMode::Off);
        assert!(!FaceIdentityMode::Off.is_enabled());
        assert!(FaceIdentityMode::Refine.is_enabled());
        assert!(FaceIdentityMode::Lock.is_enabled());

        assert_eq!(
            FaceIdentityMode::parse_str("off").unwrap(),
            FaceIdentityMode::Off
        );
        assert_eq!(
            FaceIdentityMode::parse_str(" Refine ").unwrap(),
            FaceIdentityMode::Refine
        );
        assert_eq!(
            FaceIdentityMode::parse_str("LOCK").unwrap(),
            FaceIdentityMode::Lock
        );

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
        let mut ref_a = solid_rgb(120, 120, [210, 150, 120]);
        paint_rect(&mut ref_a, 24, 24, 96, 96, [230, 165, 130]);

        let mut ref_b = solid_rgb(124, 124, [115, 140, 210]);
        paint_rect(&mut ref_b, 26, 26, 98, 98, [125, 155, 225]);

        let mut generated = solid_rgb(320, 160, [50, 50, 50]);
        paint_rect(&mut generated, 20, 36, 84, 112, [225, 160, 125]);
        paint_rect(&mut generated, 128, 36, 192, 112, [40, 210, 60]);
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
        assert_eq!(result.faces_processed, 2);
        let bystander_idx = (74 * 320 + 160) * 3;
        assert_eq!(
            &result.image.data[bystander_idx..bystander_idx + 3],
            &[40, 210, 60]
        );
    }

    #[test]
    fn phase2_lock_runs_single_image_and_video_temporal_lock() {
        let mut ref_a = solid_rgb(120, 120, [220, 170, 140]);
        paint_rect(&mut ref_a, 24, 24, 96, 96, [235, 180, 150]);
        let mut generated = solid_rgb(160, 160, [60, 60, 60]);
        paint_rect(&mut generated, 40, 40, 120, 120, [215, 165, 135]);

        let mut map = BTreeMap::new();
        map.insert(120, vec![make_face(24.0, 24.0, 96.0, 96.0, 0.97)]);
        map.insert(160, vec![make_face(40.0, 40.0, 120.0, 120.0, 0.95)]);
        let detector = StubDetector { faces_by_width: map };
        let embedder = HistogramGeometryEmbedder::default();

        let default_opts = FaceIdentityPostPassOptions::for_mode(FaceIdentityMode::Lock);
        let backend = DiffusionFaceSwapBackend::new(
            "cozy-face-swap",
            128,
            ReferenceGuidedTileRefiner::new(1.0),
        )
        .unwrap();
        let img_out = run_face_lock_pass(
            &generated,
            &[ref_a.clone()],
            &detector,
            &embedder,
            &backend,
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
            &backend,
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
    fn standalone_plugin_requests_cpu_models_synthetic_and_taps() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("face.png");
        let rgb = [100u8, 140, 180].repeat(64 * 64);
        std::fs::write(
            &img_path,
            strassen_media::image::encode_png_rgb(&rgb, 64, 64).unwrap(),
        )
        .unwrap();

        let plugin = FaceIdentityPlugin::new();
        let meta = PrepareMeta::default();

        // 1. `extract_faces` allows empty references cleanly.
        let empty_prep = plugin
            .prepare_wire("extract_faces", json!({ "references": [] }), &meta)
            .unwrap();
        assert_eq!(empty_prep.features["entrypoint"], json!("extract_faces"));
        assert_eq!(empty_prep.features["references"], json!(0));

        // 2. `swap_face` requires at least one reference portrait and refuses calmly when missing.
        let missing_ref_err = plugin
            .prepare_wire("swap-face", json!({ "image": "face_img" }), &meta)
            .unwrap_err();
        assert!(missing_ref_err.to_string().contains("reference"));

        // 3. Real CPU execution across `extract_faces`, `refine_faces`, and `swap_face`!
        let engine = Engine::cpu(SmArch::Sm120);
        let make_session = || -> Box<dyn ModelSession> {
            let yunet_wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17);
            let yunet = YuNet::from_loader(&yunet_wl, YuNetConfig::yunet_s()).unwrap();
            let arc_wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 29);
            let arcface = ArcFaceResNet::from_loader(&arc_wl, ArcFaceConfig::tiny()).unwrap();
            let swap_wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 41);
            let swap_net = AdaInSwapperNet::from_loader(
                &swap_wl,
                AdaInSwapperConfig::tiny("cozy-adain-tiny"),
            )
            .unwrap();
            Box::new(FaceIdentitySession::new(
                Arc::clone(&engine),
                LoadedFaceIdentityModels {
                    detector: YuNetDetector::new(yunet, Arc::clone(&engine)),
                    embedder: Some(ArcFaceEmbedder::new(arcface, Arc::clone(&engine))),
                    swapper: Some(AdaInLatentSwapper::new(swap_net, Arc::clone(&engine))),
                },
            ))
        };

        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            "face_img",
            MediaKind::Image,
            img_path,
        ));

        // 3a. `refine_faces` (PNG + TapRecorder)
        let mut harness = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_staged_inputs(staged.clone())
            .with_session(make_session())
            .with_taps_enabled();
        let mut ctx = harness.ctx().unwrap();
        let refine_out = plugin
            .run_wire(
                &mut ctx,
                "refine_faces",
                json!({
                    "image": "face_img",
                    "references": ["face_img"],
                    "output_format": "png",
                }),
            )
            .unwrap();
        assert!(matches!(refine_out, ModelOutput::Image(ref a) if a.width == 64 && a.height == 64));
        assert_eq!(&ctx.emitted_images()[0].bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        let report = ctx.oracle_report(plugin.spec().id, "f32", 0);
        assert_eq!(report.taps.len(), 2);
        let cmp = compare_against_oracle(&report, &report, 0.999, 40.0).unwrap();
        assert!(cmp.passed);

        // 3b. `swap_face` (default WebP)
        let mut harness2 = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_staged_inputs(staged.clone())
            .with_session(make_session());
        let mut ctx2 = harness2.ctx().unwrap();
        let swap_out = plugin
            .run_wire(
                &mut ctx2,
                "swap_face",
                json!({
                    "image": "face_img",
                    "references": ["face_img"],
                    "strength": 0.85,
                    "max_faces": 4,
                }),
            )
            .unwrap();
        assert!(matches!(swap_out, ModelOutput::Image(ref a) if a.format == ImageFormat::Webp));
        assert_eq!(&ctx2.emitted_images()[0].bytes[..4], b"RIFF");
        assert_eq!(&ctx2.emitted_images()[0].bytes[8..12], b"WEBP");
        assert_eq!(ctx2.run_meta().extra_doc_fields["faces_swapped"], json!(0));

        // 3c. `extract_faces` with empty references returns empty Multi + image_collection_result
        let mut harness3 = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_staged_inputs(staged)
            .with_session(make_session());
        let mut ctx3 = harness3.ctx().unwrap();
        let ext_out = plugin
            .run_wire(&mut ctx3, "extract_faces", json!({ "references": [] }))
            .unwrap();
        assert!(matches!(ext_out, ModelOutput::Multi { ref artifacts } if artifacts.is_empty()));
        assert!(ctx3.run_meta().image_collection_result);
        assert_eq!(ctx3.run_meta().extra_doc_fields["crops_extracted"], json!(0));
    }

    #[test]
    fn refine_faces_handles_zero_references_without_embedder_and_runs_with_references() {
        let dir = tempfile::tempdir().unwrap();
        let target_path = dir.path().join("target.png");
        let ref_path = dir.path().join("ref.png");
        let target_rgb = [90u8, 130, 175].repeat(64 * 64);
        let ref_rgb = [180u8, 120, 95].repeat(64 * 64);
        std::fs::write(
            &target_path,
            strassen_media::image::encode_png_rgb(&target_rgb, 64, 64).unwrap(),
        )
        .unwrap();
        std::fs::write(
            &ref_path,
            strassen_media::image::encode_png_rgb(&ref_rgb, 64, 64).unwrap(),
        )
        .unwrap();

        let plugin = FaceIdentityPlugin::new();

        // Catalog contract: `refine_faces` declares `face_embedder` (`fal/auraface@0.1.0`)
        // on-demand gated by `size(request.references) > 0` so Engine skips downloading it for
        // 0-reference calls and pre-fetches it whenever references are supplied.
        let refine_ep = plugin
            .spec()
            .entrypoint("refine_faces")
            .expect("refine_faces entrypoint");
        let emb_slot = refine_ep
            .slots
            .expect("refine_faces slots")
            .iter()
            .find(|s| s.name == "face_embedder")
            .expect("face_embedder slot");
        assert!(!emb_slot.required);
        assert_eq!(emb_slot.default_ref, Some("fal/auraface@0.1.0"));
        assert_eq!(emb_slot.needs, Some("size(request.references) > 0"));

        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            "target_img",
            MediaKind::Image,
            target_path,
        ));
        staged.insert(ResolvedStagedMedia::from_path(
            "ref_img",
            MediaKind::Image,
            ref_path,
        ));

        let engine = Engine::cpu(SmArch::Sm120);

        // 1. `refine_faces` with 0 references (both omitted and explicit `[]`) MUST succeed
        //    even with NO pre-loaded session and empty `WeightSlots` (never loading `face_embedder`).
        for payload in [
            json!({ "image": "target_img", "output_format": "png" }),
            json!({ "image": "target_img", "references": [], "output_format": "png" }),
        ] {
            let mut harness = LocalRunHarness::new()
                .with_engine(Arc::clone(&engine))
                .with_staged_inputs(staged.clone());
            let mut ctx = harness.ctx().unwrap();
            let out = plugin
                .run_wire(&mut ctx, "refine_faces", payload)
                .expect("refine_faces with 0 references must succeed without face_embedder weights");
            assert!(matches!(out, ModelOutput::Image(ref a) if a.width == 64 && a.height == 64));
            assert_eq!(ctx.run_meta().extra_doc_fields["faces_detected"], json!(0));
            assert_eq!(ctx.run_meta().extra_doc_fields["faces_refined"], json!(0));
        }

        // 2. `refine_faces` with >= 1 reference runs through detector + `ArcFaceEmbedder` cleanly.
        let yunet_wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17);
        let yunet = YuNet::from_loader(&yunet_wl, YuNetConfig::yunet_s()).unwrap();
        let arc_wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 29);
        let arcface = ArcFaceResNet::from_loader(&arc_wl, ArcFaceConfig::tiny()).unwrap();
        let session = Box::new(FaceIdentitySession::new(
            Arc::clone(&engine),
            LoadedFaceIdentityModels {
                detector: YuNetDetector::new(yunet, Arc::clone(&engine)),
                embedder: Some(ArcFaceEmbedder::new(arcface, Arc::clone(&engine))),
                swapper: None,
            },
        ));

        let mut harness_with_ref = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_staged_inputs(staged)
            .with_session(session);
        let mut ctx_ref = harness_with_ref.ctx().unwrap();
        let out_ref = plugin
            .run_wire(
                &mut ctx_ref,
                "refine_faces",
                json!({
                    "image": "target_img",
                    "references": ["ref_img"],
                    "strength": 0.5,
                    "output_format": "png",
                }),
            )
            .expect("refine_faces with reference portrait must succeed");
        assert!(matches!(out_ref, ModelOutput::Image(ref a) if a.width == 64 && a.height == 64));
        assert_eq!(ctx_ref.run_meta().extra_doc_fields["entrypoint"], json!("refine_faces"));
    }
}
