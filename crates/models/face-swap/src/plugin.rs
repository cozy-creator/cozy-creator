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
    ExtractFacesInputFields, RefineFacesInput, RefineFacesInputFields,
    SPEC as FACE_IDENTITY_SPEC, SwapFaceInput, SwapFaceInputFields,
};
use cozy_plugin_spec::{
    ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, StagedInputs,
    StagedMedia,
};
use face_detailer::{
    CompositeConfig, DetailerConfig, DetectedFace, FaceDetailerPipeline, FaceDetector,
    FaceEmbedder, FaceRefineRequest, FaceRefiner, FeatheredMask, HistogramGeometryEmbedder,
    ReferenceAugmentConfig, ReferenceAugmentOutput, ReferenceCropConfig, YuNet, YuNetConfig,
    YuNetDetector, augment_references_with_face_crops, color_match_tile,
    infer_yunet_config_from_component, looks_like_yunet_component,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
#[cfg(feature = "cuda")]
use strassen::adapter::QuantPolicy;
use strassen::engine::Engine;
use strassen::plan::DryRunTape;
use strassen::tensor::{DType, Layout};
use strassen::{DenoiseGeometry, SmArch, StepCtx};
use strassen_media::image::decode_image_file_rgb;
use strassen_media::{RgbImage, RoundingMode, resize_bilinear_rgb8};
use strassen_model::{
    ModelError, ModelPlugin, ModelSession, NormalizedModelPlugin, PrepareMeta, PreparedInvocation,
    Result, RunCtx, WeightSlots, emit_rgb8_image,
};
use tensorfs::format::Component;
use tensorfs::store::Checkpoint;

use crate::align::{
    AlignTemplate, SimilarityTransform, estimate_similarity_transform, landmarks_f32_to_f64,
    warp_affine_rgb_onto_base,
};
use crate::embedder::{ARCFACE_COMPONENT_NAME, ArcFaceConfig, ArcFaceEmbedder, ArcFaceResNet};
use crate::occluder::FaceOccluder;
use crate::pipeline::{FaceSwapConfig, FaceSwapPipeline, SourceIdentity, VideoFrameSwapOutput};
use crate::swapper::{
    AdaInLatentSwapper, AdaInSwapperConfig, AdaInSwapperNet, AlignedDiffusionRefiner,
    DiffusionFaceSwapBackend, FaceSwapBackend,
};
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
/// Default maximum face area fraction for standalone `extract_faces` (`1.0` extracts portraits
/// of any framing; callers may pass a smaller fraction such as `0.20` for wide-shot-only crops).
pub const DEFAULT_MAX_FACE_AREA_FRACTION: f32 = 1.0;

// ============================================================================
// Component Discovery & Config Inference (ArcFace & AdaIN Swapper)
// ============================================================================

fn has_face_keys(component: &Component, name: &str, keys: &[&str]) -> bool {
    let prefix = format!("{name}.");
    keys.iter().all(|&key| component.tensors.iter().any(|t| {
        t.key == key || t.key.strip_prefix(&prefix) == Some(key)
            || t.key.strip_prefix("model.") == Some(key)
    }))
}

/// Borrow both keys and shapes from the checkpoint. Select one consistent
/// prefix by the stem key, with bare names winning over the two aliases.
struct FaceShapes<'a> {
    prefix: String,
    shapes: BTreeMap<&'a str, &'a [u64]>,
}

impl<'a> FaceShapes<'a> {
    fn new(component: &'a Component, name: &str, stem: &str) -> strassen::Result<Self> {
        let shapes: BTreeMap<_, _> = component.tensors.iter()
            .map(|t| (t.key.as_str(), t.shape.as_slice())).collect();
        let prefix = [String::new(), format!("{name}."), "model.".to_owned()]
            .into_iter()
            .find(|p| shapes.contains_key(format!("{p}{stem}").as_str()))
            .ok_or_else(|| strassen::Error::Config(format!("{name} component is missing {stem}")))?;
        Ok(Self { prefix, shapes })
    }

    fn get(&self, key: &str) -> Option<&[u64]> {
        if self.prefix.is_empty() {
            self.shapes.get(key).copied()
        } else {
            self.shapes.get(format!("{}{key}", self.prefix).as_str()).copied()
        }
    }
}

/// Structural heuristic identifying a native Strassen **ArcFace** (`face-swap`) component.
pub fn looks_like_arcface_component(component: &Component) -> bool {
    has_face_keys(component, ARCFACE_COMPONENT_NAME, &[
        "conv1.weight", "layer1.0.conv1.weight", "fc.weight", "features.running_mean",
    ])
}

/// Infer [`ArcFaceConfig`] and tensor key prefix (`""`, `"face_embedder."`, or `"model."`)
/// from a `cozytensors/1` component.
pub fn infer_arcface_config_from_component(
    component: &Component,
) -> strassen::Result<(ArcFaceConfig, String)> {
    let shapes = FaceShapes::new(component, ARCFACE_COMPONENT_NAME, "conv1.weight")?;
    let mut cfg = ArcFaceConfig::ir_se50();
    if let Some(stem) = shapes.get("conv1.weight")
        && stem.len() == 4
    {
        cfg.stem_channels = stem[0] as usize;
    }
    for stage in 0..4 {
        let mut blocks = 0usize;
        while shapes.get(&format!("layer{}.{blocks}.conv1.weight", stage + 1)).is_some() {
            blocks += 1;
        }
        if blocks > 0 {
            cfg.stage_blocks[stage] = blocks;
        }
        if let Some(s0) = shapes.get(&format!("layer{}.0.conv1.weight", stage + 1))
            && s0.len() == 4
        {
            cfg.stage_channels[stage] = s0[0] as usize;
        }
    }
    if let Some(se1) = shapes.get("layer1.0.se.fc1.weight")
        && se1.len() == 4
        && se1[0] > 0
    {
        cfg.use_se = true;
        cfg.se_reduction = (cfg.stage_channels[0] / se1[0] as usize).max(1);
    } else {
        cfg.use_se = false;
    }
    if let Some(fc) = shapes.get("fc.weight")
        && fc.len() == 2
        && cfg.stage_channels[3] > 0
    {
        cfg.embedding_dim = fc[0] as usize;
        let area = fc[1] as usize / cfg.stage_channels[3];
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
    Ok((cfg, shapes.prefix))
}

/// Structural heuristic identifying a native Strassen **AdaIN Latent Swapper** (`face-swap`)
/// component.
pub fn looks_like_adain_swapper_component(component: &Component) -> bool {
    has_face_keys(component, "face_swapper", &[
        "encoder.stem.weight", "bottleneck.0.style1.weight", "decoder.out_conv.weight",
    ])
}

/// Infer [`AdaInSwapperConfig`] and tensor key prefix (`""`, `"face_swapper."`, or `"model."`)
/// from a `cozytensors/1` component.
pub fn infer_adain_swapper_config_from_component(
    component: &Component,
) -> strassen::Result<(AdaInSwapperConfig, String)> {
    let shapes = FaceShapes::new(component, "face_swapper", "encoder.stem.weight")?;
    let base_channels = shapes.get("encoder.stem.weight")
        .filter(|s| s.len() == 4)
        .map_or(64, |s| s[0] as usize);
    let mut num_downsamples = 0usize;
    let mut max_channels = base_channels;
    while let Some(d) = shapes.get(&format!("encoder.down.{num_downsamples}.weight")) {
        if d.len() == 4 {
            max_channels = max_channels.max(d[0] as usize);
        }
        num_downsamples += 1;
    }
    let mut num_adain_blocks = 0usize;
    while shapes.get(&format!("bottleneck.{num_adain_blocks}.style1.weight")).is_some() {
        num_adain_blocks += 1;
    }
    let embedding_dim = shapes.get("bottleneck.0.style1.weight")
        .filter(|s| s.len() == 2)
        .map_or(512, |s| s[1] as usize);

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
    Ok((cfg, shapes.prefix))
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

#[cfg(feature = "cuda")]
impl<C> BoundFaceComponent<C> {
    fn loader(&self, engine: &Arc<Engine>) -> Result<strassen::weights::WeightLoader> {
        Ok(strassen_model::open_component_loader(
            engine, &self.checkpoint, &self.component_name, QuantPolicy::force_bf16(),
        )?.pp(&self.key_prefix))
    }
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
    fn bind<C>(
        slot: &mut Option<BoundFaceComponent<C>>,
        ck: &Arc<Checkpoint>,
        comp: &Component,
        matches: fn(&Component) -> bool,
        infer: fn(&Component) -> strassen::Result<(C, String)>,
    ) {
        if slot.is_none() && matches(comp) && let Ok((config, key_prefix)) = infer(comp) {
            *slot = Some(BoundFaceComponent {
                checkpoint: Arc::clone(ck),
                component_name: comp.name.clone(),
                config,
                key_prefix,
            });
        }
    }

    let mut bindings = FaceIdentityBindings::default();
    let mut inspect = |ck: &Arc<Checkpoint>| {
        for comp in ck.header().components() {
            bind(
                &mut bindings.face_detector, ck, comp,
                looks_like_yunet_component, infer_yunet_config_from_component,
            );
            bind(
                &mut bindings.face_embedder, ck, comp,
                looks_like_arcface_component, infer_arcface_config_from_component,
            );
            bind(
                &mut bindings.face_swapper, ck, comp,
                looks_like_adain_swapper_component, infer_adain_swapper_config_from_component,
            );
        }
    };
    inspect(primary);
    for (_, ck) in slots {
        if !Arc::ptr_eq(primary, ck) {
            inspect(ck);
        }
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

    /// Align `reference_face` onto `tile` via 5-point Umeyama similarity warp (falling back to
    /// bbox alignment if landmarks are degenerate) so `ReferenceCropConfig` (1.6x) and
    /// `DetailerTileConfig` (2.2x + top clamp) never double-expose eyes onto cheeks.
    fn align_reference_to_tile(
        tile: &RgbImage,
        reference_face: &RgbImage,
        src_face: &DetectedFace,
        dst_face: &DetectedFace,
    ) -> face_detailer::Result<RgbImage> {
        let map_err = |e: FaceSwapError| face_detailer::FaceDetailerError::Geometry(e.to_string());
        let (src_lm, dst_lm) = (landmarks_f32_to_f64(&src_face.landmarks), landmarks_f32_to_f64(&dst_face.landmarks));
        if let Ok(m) = estimate_similarity_transform(&src_lm, &dst_lm) {
            return warp_affine_rgb_onto_base(reference_face, tile, &m).map_err(map_err);
        }
        let (sw, sh) = (f64::from(src_face.width()), f64::from(src_face.height()));
        let (dw, dh) = (f64::from(dst_face.width()), f64::from(dst_face.height()));
        if sw > 1e-3 && sh > 1e-3 && dw > 1e-3 && dh > 1e-3 {
            let s = ((dw / sw) * (dh / sh)).sqrt();
            let (scx, scy) = (0.5 * f64::from(src_face.bbox[0] + src_face.bbox[2]), 0.5 * f64::from(src_face.bbox[1] + src_face.bbox[3]));
            let (dcx, dcy) = (0.5 * f64::from(dst_face.bbox[0] + dst_face.bbox[2]), 0.5 * f64::from(dst_face.bbox[1] + dst_face.bbox[3]));
            let m = SimilarityTransform { a: s, b: 0.0, tx: dcx - s * scx, ty: dcy - s * scy };
            return warp_affine_rgb_onto_base(reference_face, tile, &m).map_err(map_err);
        }
        Self::resize_reference_to_tile(tile, reference_face)
    }

    fn resize_reference_to_tile(tile: &RgbImage, reference_face: &RgbImage) -> face_detailer::Result<RgbImage> {
        if reference_face.width == tile.width && reference_face.height == tile.height {
            return Ok(reference_face.clone());
        }
        let bytes = resize_bilinear_rgb8(
            &reference_face.data, reference_face.width, reference_face.height,
            tile.width, tile.height, RoundingMode::HalfAwayFromZero,
        )?;
        Ok(RgbImage::new(tile.width, tile.height, bytes)?)
    }

    fn refine_aligned_tile(
        &self,
        tile: &RgbImage,
        mask: &FeatheredMask,
        aligned_reference: &RgbImage,
    ) -> face_detailer::Result<RgbImage> {
        let matched =
            color_match_tile(aligned_reference, tile, &mask.data, &CompositeConfig::default())?;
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
        let aligned_ref = Self::align_reference_to_tile(
            request.tile,
            request.reference_face,
            request.reference_face_in_crop,
            &request.plan.face_in_tile,
        )?;
        self.refine_aligned_tile(request.tile, request.mask, &aligned_ref)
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
        let resized_ref = Self::resize_reference_to_tile(target_aligned, source_crop)
            .map_err(FaceSwapError::Detailer)?;
        self.refine_aligned_tile(target_aligned, mask, &resized_ref)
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

impl FaceIdentityPostPassResult {
    fn unchanged(image: RgbImage) -> Self {
        Self { image, faces_detected: 0, faces_processed: 0 }
    }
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
            faces_detected: 0,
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
        return Ok(FaceIdentityPostPassResult::unchanged(generated.clone()));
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
        allow_cross_identity_fallback: true,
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
        return Ok(FaceIdentityPostPassResult::unchanged(generated.clone()));
    }

    let cfg = build_face_swap_config(opts);
    let pipeline = FaceSwapPipeline::new(
        BorrowedDetector(detector),
        BorrowedEmbedder(embedder),
        BorrowedSwapBackend(backend),
    );
    let sources = build_source_identities(&pipeline, references, &cfg)?;
    if sources.is_empty() {
        return Err(
            "Face identity processing failed: no face detected in the supplied reference image(s)."
                .to_owned(),
        );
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
    let unchanged = || {
        frames
            .iter()
            .enumerate()
            .map(|(frame_index, frame)| VideoFrameSwapOutput {
                frame_index,
                image: frame.clone(),
                tracked_detections: Vec::new(),
                swapped_faces: Vec::new(),
            })
            .collect()
    };
    if !opts.mode.is_enabled() || frames.is_empty() || references.is_empty() {
        return Ok(unchanged());
    }

    let cfg = build_face_swap_config(opts);
    let pipeline = FaceSwapPipeline::new(
        BorrowedDetector(detector),
        BorrowedEmbedder(embedder),
        BorrowedSwapBackend(backend),
    );
    let sources = build_source_identities(&pipeline, references, &cfg)?;
    if sources.is_empty() {
        return Err(
            "Face identity processing failed: no face detected in the supplied reference image(s)."
                .to_owned(),
        );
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
        self.apply_post_pass_with_detector(&self.detector, generated, references, opts)
    }

    fn apply_post_pass_with_detector(
        &self,
        detector: &dyn FaceDetector,
        generated: &RgbImage,
        references: &[RgbImage],
        opts: &FaceIdentityPostPassOptions,
    ) -> std::result::Result<FaceIdentityPostPassResult, String> {
        if !opts.mode.is_enabled() || references.is_empty() {
            return Ok(FaceIdentityPostPassResult::unchanged(generated.clone()));
        }
        let fallback_embedder = HistogramGeometryEmbedder::default();
        let embedder_ref: &dyn FaceEmbedder = match self.embedder.as_ref() {
            Some(arc) => arc,
            None => &fallback_embedder,
        };

        match opts.mode {
            FaceIdentityMode::Off => Ok(FaceIdentityPostPassResult::unchanged(generated.clone())),
            FaceIdentityMode::Refine => {
                // `run_face_refine_pass` applies `opts.strength` via `CompositeConfig::blend_strength`;
                // keep the refiner at 1.0 so strength is not squared.
                let mut refiner = ReferenceGuidedTileRefiner::new(1.0);
                run_face_refine_pass(
                    generated,
                    references,
                    detector,
                    embedder_ref,
                    &mut refiner,
                    opts,
                )
            }
            FaceIdentityMode::Lock => {
                let fallback;
                let backend: &dyn FaceSwapBackend = if let Some(ref swapper) = self.swapper {
                    swapper
                } else {
                    fallback = DiffusionFaceSwapBackend::new(
                        "cozy-reference-diffusion-swap",
                        256,
                        ReferenceGuidedTileRefiner::new(1.0),
                    )
                    .map_err(calm_face_swap_error)?;
                    &fallback
                };
                run_face_lock_pass(
                    generated, references, detector, embedder_ref, backend, None, opts,
                )
            }
        }
    }
}

pub use cozy_model_catalog::models::face_identity::ExtractFacesInput as FaceExtractInputs;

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
            Value::from(ImageFormat::Webp.as_str()),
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

fn consume_extract_inputs(
    inputs: FaceExtractInputs,
    image: Option<StagedMedia>,
) -> Result<NormalizedFaceIdentityRequest> {
    let ExtractFacesInputFields {
        mut references,
        max_crops_per_reference,
        max_total_crops,
        target_size,
        max_face_area_fraction,
    } = inputs.into_fields();

    if references.is_empty()
        && let Some(ref single_img) = image
    {
        references.push(single_img.clone());
    }
    if references.is_empty() {
        return Err(ModelError::InvalidInput("Face extraction requires at least one input image in `references`.".into()));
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
    })
}

fn consume_refine_inputs(inputs: RefineFacesInput) -> Result<NormalizedFaceIdentityRequest> {
    let RefineFacesInputFields {
        image,
        references,
        strength,
        max_faces,
    } = inputs.into_fields();

    if references.is_empty() {
        return Err(ModelError::InvalidInput("Face refinement requires at least one reference portrait image in `references`.".into()));
    }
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
    })
}

fn consume_swap_inputs(inputs: SwapFaceInput) -> Result<NormalizedFaceIdentityRequest> {
    let SwapFaceInputFields {
        image,
        references,
        strength,
        max_faces,
    } = inputs.into_fields();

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
    })
}

fn canonical_adain_swapper_config() -> AdaInSwapperConfig {
    AdaInSwapperConfig {
        model_name: "cozy-adain-swap-256".into(),
        input_size: 256,
        align_template: AlignTemplate::HyperSwap256,
        embedding_dim: 512,
        base_channels: 64,
        max_channels: 512,
        num_downsamples: 3,
        num_adain_blocks: 4,
        adain_eps: 1e-5,
    }
}

fn run_face_identity_dry_run_step(
    ctx: &mut StepCtx,
    width: usize,
    height: usize,
    entrypoint: FaceIdentityEntrypoint,
    weights: &WeightSlots,
) -> Result<()> {
    let all_ckpts = weights.all_checkpoints();
    let bindings = all_ckpts
        .first()
        .map(|primary| extract_face_identity_bindings(primary, weights.checkpoints()))
        .unwrap_or_default();

    let det_cfg = bindings
        .face_detector
        .as_ref()
        .map(|b| b.config.clone())
        .unwrap_or_default();
    let div = det_cfg.spatial_divisor().max(1);
    let det_h = height.max(div).div_ceil(div) * div;
    let det_w = width.max(div).div_ceil(div) * div;

    let det_loader = if let Some(b) = bindings.face_detector.as_ref() {
        let base = strassen::weights::WeightLoader::dry_run_from_checkpoint(
            &b.checkpoint,
            &b.component_name,
            ctx.engine(),
        )?;
        if b.key_prefix.is_empty() { base } else { base.pp(&b.key_prefix) }
    } else {
        strassen_model::dry_run_weight_loader(
            ctx.engine(),
            weights,
            &["face_detector", "detector", "model"],
            "face_detector",
        )?
    };
    let yunet = YuNet::from_loader(&det_loader, det_cfg)
        .map_err(|e| ModelError::Weights(format!("YuNet dry-run load failed: {e}")))?;
    let det_in = ctx
        .alloc_persistent([1, 3, det_h, det_w], DType::F32)?
        .with_layout(Layout::Nchw);
    ctx.scope(|s| {
        let _ = yunet
            .forward_raw(s, &det_in)
            .map_err(|e| strassen::Error::Kernel(e.to_string()))?;
        Ok(())
    })?;

    if matches!(
        entrypoint,
        FaceIdentityEntrypoint::RefineFaces | FaceIdentityEntrypoint::SwapFace
    ) {
        let emb_cfg = bindings
            .face_embedder
            .as_ref()
            .map(|b| b.config.clone())
            .unwrap_or_default();
        let emb_size = emb_cfg.input_size;
        let emb_loader = if let Some(b) = bindings.face_embedder.as_ref() {
            let base = strassen::weights::WeightLoader::dry_run_from_checkpoint(
                &b.checkpoint,
                &b.component_name,
                ctx.engine(),
            )?;
            if b.key_prefix.is_empty() { base } else { base.pp(&b.key_prefix) }
        } else {
            strassen_model::dry_run_weight_loader(
                ctx.engine(),
                weights,
                &["face_embedder", "embedder"],
                ARCFACE_COMPONENT_NAME,
            )?
        };
        let arcface = ArcFaceResNet::from_loader(&emb_loader, emb_cfg)
            .map_err(|e| ModelError::Weights(format!("ArcFace dry-run load failed: {e}")))?;
        let crop_112 = ctx
            .alloc_persistent([1, 3, emb_size, emb_size], DType::F32)?
            .with_layout(Layout::Nchw);
        ctx.scope(|s| {
            let _ = arcface
                .forward(s, &crop_112)
                .map_err(|e| strassen::Error::Kernel(e.to_string()))?;
            Ok(())
        })?;
    }

    if entrypoint == FaceIdentityEntrypoint::SwapFace {
        let swp_cfg = bindings
            .face_swapper
            .as_ref()
            .map(|b| b.config.clone())
            .unwrap_or_else(canonical_adain_swapper_config);
        let swp_size = swp_cfg.input_size;
        let emb_dim = swp_cfg.embedding_dim;
        let swp_loader = if let Some(b) = bindings.face_swapper.as_ref() {
            let base = strassen::weights::WeightLoader::dry_run_from_checkpoint(
                &b.checkpoint,
                &b.component_name,
                ctx.engine(),
            )?;
            if b.key_prefix.is_empty() { base } else { base.pp(&b.key_prefix) }
        } else {
            strassen_model::dry_run_weight_loader(
                ctx.engine(),
                weights,
                &["face_swapper", "swapper"],
                "face_swapper",
            )?
        };
        let swapper = AdaInSwapperNet::from_loader(&swp_loader, swp_cfg)
            .map_err(|e| ModelError::Weights(format!("AdaInSwapper dry-run load failed: {e}")))?;
        let crop_256 = ctx
            .alloc_persistent([1, 3, swp_size, swp_size], DType::F32)?
            .with_layout(Layout::Nchw);
        let id_emb = ctx.alloc_persistent([1, emb_dim], DType::F32)?;
        ctx.scope(|s| {
            let _ = swapper
                .forward(s, &crop_256, &id_emb)
                .map_err(|e| strassen::Error::Kernel(e.to_string()))?;
            Ok(())
        })?;
    }

    Ok(())
}

/// Record a real Stage-1 [`DryRunTape`] (`cr-415`) by running YuNet, ArcFace, and AdaInSwapper
/// forward passes under `Engine::dry_run`.
pub fn build_face_identity_dry_run_tape(
    width: usize,
    height: usize,
    entrypoint: FaceIdentityEntrypoint,
) -> DryRunTape {
    let empty_weights = WeightSlots::new();
    strassen_model::record_dry_run_tape("face-identity", SmArch::Sm89, 1, 0, |ctx| {
        run_face_identity_dry_run_step(ctx, width, height, entrypoint, &empty_weights)
    })
    .expect("FaceIdentityPlugin Engine::dry_run step")
}

/// Resident warm GPU/CPU session for `face-identity` (`YuNet` + optional `ArcFace` + optional
/// `AdaInLatentSwapper`).
///
/// Returns `supports_host_ram_demotion() == false` because face-identity weights are non-VMM
/// allocations that must be dropped to free 100% of GPU VRAM on host-RAM demotion.
pub struct FaceIdentitySession {
    engine: Arc<Engine>,
    models: LoadedFaceIdentityModels,
    #[cfg(test)]
    detector_override: Option<Box<dyn FaceDetector + Send>>,
}

impl FaceIdentitySession {
    pub fn new(engine: Arc<Engine>, models: LoadedFaceIdentityModels) -> Self {
        Self { engine, models, #[cfg(test)] detector_override: None }
    }

    #[cfg(test)]
    fn with_test_detector(engine: Arc<Engine>, models: LoadedFaceIdentityModels, detector: impl FaceDetector + Send + 'static) -> Self {
        Self { engine, models, detector_override: Some(Box::new(detector)) }
    }

    pub fn models(&self) -> &LoadedFaceIdentityModels {
        &self.models
    }

    fn detector(&self) -> &dyn FaceDetector {
        #[cfg(test)]
        if let Some(ref det) = self.detector_override { return det.as_ref(); }
        &self.models.detector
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
        let path = strassen_model::media::staged_image_path(media)?;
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

        if req.entrypoint == FaceIdentityEntrypoint::ExtractFaces {
            if references.is_empty() {
                return Err(ModelError::InvalidInput("Face extraction requires at least one input image in `references`.".into()));
            }
            let session_ref = ctx.ensure_session::<FaceIdentitySession>(self)?;
            let peak_vram_bytes = session_ref.engine.mem_info().map_or(0, |(used, _)| used);
            let aug = augment_reference_rgb_with_face_crops(session_ref.detector(), &references, &req.augment_config())
                .map_err(ModelError::Execution)?;

            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            if aug.faces_detected == 0 {
                return Err(ModelError::Execution("Face extraction detected 0 faces in the supplied reference image(s).".into()));
            }
            if aug.extracted_crops.is_empty() {
                return Err(ModelError::InvalidInput(format!(
                    "Face extraction detected {} face(s) in the supplied reference image(s) but extracted 0 crops because all exceeded `max_face_area_fraction` ({:.2}).",
                    aug.faces_detected, req.max_face_area_fraction
                )));
            }

            ctx.set_stage(req.entrypoint.stage_label());
            ctx.progress(1, 1);

            let count = aug.extracted_crops.len();
            let mut source_ref_indices = Vec::with_capacity(count);
            let images = aug.extracted_crops.iter().map(|crop| {
                source_ref_indices.push(crop.source_ref_index);
                let tag = ("source_ref_index".into(), json!(crop.source_ref_index));
                (&crop.crop.image, BTreeMap::from([tag]))
            });
            let output = ctx.emit_rgb8_collection(images, ImageFormat::Webp)?;
            if ctx.tap_enabled() {
                ctx.tap_f32("faces.extracted", None, vec![1], &[count as f32]);
            }

            let meta = ctx.run_meta_mut();
            meta.peak_vram_bytes = peak_vram_bytes;
            meta.extra_doc_fields
                .insert("entrypoint".into(), json!(req.entrypoint.as_str()));
            meta.extra_doc_fields
                .insert("faces_detected".into(), json!(aug.faces_detected));
            meta.extra_doc_fields.insert(
                req.entrypoint.processed_field_name().into(),
                json!(count),
            );
            meta.extra_doc_fields
                .insert("source_ref_indices".into(), json!(source_ref_indices));

            return Ok(output);
        }

        if references.is_empty() {
            return Err(ModelError::InvalidInput(format!("`{}` requires at least one reference portrait image in `references`.", req.entrypoint.as_str())));
        }

        let Some(image_src) = req.image.as_ref() else {
            return Err(ModelError::InvalidInput(
                "Please provide an input `image` to process.".into(),
            ));
        };
        let target = Self::decode_staged_rgb(image_src)?;
        let opts = req.post_pass_options();

        let session_ref = ctx.ensure_session::<FaceIdentitySession>(self)?;
        let peak_vram_bytes = session_ref.engine.mem_info().map_or(0, |(used, _)| used);
        let post = session_ref
            .models
            .apply_post_pass_with_detector(session_ref.detector(), &target, &references, &opts)
            .map_err(ModelError::Execution)?;

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        if post.faces_detected == 0 {
            return Err(ModelError::Execution(format!("`{}` detected 0 faces in the input `image`.", req.entrypoint.as_str())));
        }
        if post.faces_processed == 0 {
            let verb = if req.entrypoint == FaceIdentityEntrypoint::SwapFace { "swapped" } else { "refined" };
            return Err(ModelError::Execution(format!(
                "`{}` detected {} face(s) in `image` but {verb} 0 against the supplied `references`.",
                req.entrypoint.as_str(), post.faces_detected
            )));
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
        }

        let artifact = emit_rgb8_image(
            ctx, &post.image.data, out_w, out_h, ImageFormat::Webp, None, None,
        )?;

        let meta = ctx.run_meta_mut();
        meta.width = out_w;
        meta.height = out_h;
        meta.format = ImageFormat::Webp;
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

    fn dry_run_step(
        &self,
        ctx: &mut StepCtx,
        geom: &DenoiseGeometry,
        weights: &WeightSlots,
    ) -> Result<()> {
        run_face_identity_dry_run_step(
            ctx,
            (geom.width as usize).max(32),
            (geom.height as usize).max(32),
            FaceIdentityEntrypoint::SwapFace,
            weights,
        )
    }

    fn wire_fields_for_entrypoint(
        &self,
        entrypoint: &str,
    ) -> Option<&'static [cozy_plugin_spec::InputFieldSpec]> {
        match FaceIdentityEntrypoint::from_entrypoint(entrypoint).ok()? {
            FaceIdentityEntrypoint::ExtractFaces => Some(FaceExtractInputs::FIELDS),
            FaceIdentityEntrypoint::RefineFaces => Some(RefineFacesInput::FIELDS),
            FaceIdentityEntrypoint::SwapFace => Some(SwapFaceInput::FIELDS),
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
            let det_loader = det_slot.loader(&engine)?;
            let yunet = YuNet::from_loader(&det_loader, det_slot.config.clone())
                .map_err(|e| ModelError::Weights(format!("Failed to load face detector weights: {e}")))?;
            let detector = YuNetDetector::new(yunet, Arc::clone(&engine));

            let embedder = if let Some(emb_slot) = bindings.face_embedder.as_ref() {
                let emb_loader = emb_slot.loader(&engine)?;
                let net = ArcFaceResNet::from_loader(&emb_loader, emb_slot.config.clone())
                    .map_err(|e| {
                        ModelError::Weights(format!("Failed to load face embedder weights: {e}"))
                    })?;
                Some(ArcFaceEmbedder::new(net, Arc::clone(&engine)))
            } else {
                None
            };

            let swapper = if let Some(swp_slot) = bindings.face_swapper.as_ref() {
                let swp_loader = swp_slot.loader(&engine)?;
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
        payload: Value,
        _meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let ep = FaceIdentityEntrypoint::from_entrypoint(entrypoint)?;
        let mut payload = self.normalize_request(ep.as_str(), payload)?;
        // If a direct runtime caller omitted `references`, allow wire parsing to proceed so
        // `consume_*_inputs` returns a calm `InvalidInput` (or merges single-source `image` for
        // direct runtime `extract_faces`). Calcifer still rejects omitted `references` at submit.
        if let Some(obj) = payload.as_object_mut()
            && !obj.contains_key("references")
            && !obj.contains_key("reference_images")
            && !obj.contains_key("sources")
            && !obj.contains_key("images")
        {
            obj.insert("references".to_owned(), json!([]));
        }

        let req = match ep {
            FaceIdentityEntrypoint::ExtractFaces => {
                // A single source is still accepted by the direct runtime entrypoint.
                let single = strassen_model::prepare::take_wire_field::<Value>(
                    &mut payload, FaceExtractInputs::ENTRYPOINT, "image", &[],
                )?
                .map(|v| StagedMedia::from_wire_value("image", v))
                .transpose()?;
                consume_extract_inputs(FaceExtractInputs::from_wire_value(payload)?, single)?
            }
            FaceIdentityEntrypoint::RefineFaces => {
                consume_refine_inputs(RefineFacesInput::from_wire_value(payload)?)?
            }
            FaceIdentityEntrypoint::SwapFace => {
                consume_swap_inputs(SwapFaceInput::from_wire_value(payload)?)?
            }
        };
        let features = req.summary_features();
        let mut prepared = PreparedInvocation::new(ep.as_str(), req);
        prepared.features = features;
        Ok(prepared)
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared.request_mut::<NormalizedFaceIdentityRequest>()?;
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
        self.execute_normalized(ctx, prepared.into_request()?)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let req = consume_extract_inputs(inputs, None)?;
        let mut prepared = PreparedInvocation::new(FaceExtractInputs::ENTRYPOINT, req);
        self.resolve_staged_prepared(&mut prepared, ctx.staged_inputs())?;
        self.run_prepared(ctx, prepared)
    }
}

#[cfg(test)]
mod tests {
    use cozy_plugin_spec::ResolvedStagedMedia;
    use strassen::weights::WeightLoader;
    use strassen::{QuantLane, SmArch};
    use strassen_model::{ErasedModelPlugin, LocalRunHarness, compare_against_oracle};

    use super::*;

    #[test]
    fn component_prefix_precedence_is_consistent_across_all_keys() {
        use tensorfs::format::{Body, Dtype, Location, Tensor};
        let stem = |key: &str, dim| Tensor {
            key: key.into(), shape: vec![dim, 1, 1, 1], dtype: Dtype::F32,
            body: Body::Data(Location { chunk: 0, offset: 0, length: dim * 4 }),
        };
        let mut comp = Component {
            tensors: vec![
                stem("model.stem", 3), stem("model.extra", 4), stem("face_embedder.stem", 2),
            ],
            ..Component::default()
        };
        let index = FaceShapes::new(&comp, ARCFACE_COMPONENT_NAME, "stem").unwrap();
        assert_eq!(index.get("stem").unwrap()[0], 2);
        assert_eq!(index.get("extra"), None);
        assert!(has_face_keys(&comp, ARCFACE_COMPONENT_NAME, &["extra"]));
        comp.tensors.push(stem("stem", 1));
        let index = FaceShapes::new(&comp, ARCFACE_COMPONENT_NAME, "stem").unwrap();
        assert_eq!(index.get("stem").unwrap()[0], 1);
        assert!(FaceShapes::new(&comp, "face_swapper", "absent").is_err());
    }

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
    fn catalog_wire_single_source_still_requires_staging() {
        let plugin = FaceIdentityPlugin::new();
        let mut prepared = plugin.prepare_wire("extract_faces", json!({"image":{"file":"source"}}), &PrepareMeta::default()).unwrap();
        assert_eq!(prepared.features["references"], 1);
        assert!(ModelPlugin::resolve_staged_prepared(&plugin, &mut prepared, &StagedInputs::new()).is_err());
        assert!(plugin.prepare_wire("extract_faces", json!({"image":"data:image/jpeg;base64,aa"}), &PrepareMeta::default()).is_err());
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
        assert!(t1.ops.len() > 20, "real Engine::dry_run tape must record YuNet/ArcFace/AdaInSwapper ops");
        assert!(t1.ops.iter().any(|o| o.vendor_plan_tag.as_deref().is_some_and(|t| t.starts_with("conv2d:"))));
        assert_eq!(t1.op_sequence_fingerprint(), t2.op_sequence_fingerprint());

        let plugin_tape = ModelPlugin::build_dry_run_tape(
            &plugin,
            SmArch::Sm89,
            1,
            0,
            &DenoiseGeometry::image(512, 512),
            &WeightSlots::new(),
        )
        .expect("FaceIdentityPlugin::build_dry_run_tape");
        assert_eq!(plugin_tape.op_sequence_fingerprint(), t1.op_sequence_fingerprint());

        let small_plan = strassen::plan::DevicePrepPlan::prepare(
            &build_face_identity_dry_run_tape(256, 256, FaceIdentityEntrypoint::ExtractFaces),
            &strassen::plan::OfflineUnknownResolver,
            1,
        );
        let large_plan = strassen::plan::DevicePrepPlan::prepare(
            &build_face_identity_dry_run_tape(1024, 1024, FaceIdentityEntrypoint::ExtractFaces),
            &strassen::plan::OfflineUnknownResolver,
            1,
        );
        assert!(small_plan.activation_peak_bytes > 0);
        assert!(
            large_plan.activation_peak_bytes > small_plan.activation_peak_bytes,
            "Engine::dry_run activation peak must scale monotonically with input resolution ({} vs {})",
            large_plan.activation_peak_bytes,
            small_plan.activation_peak_bytes
        );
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
        let other_path = dir.path().join("other.png");
        let rgb: Vec<u8> = (0..64 * 64).flat_map(|i| [(40 + (i % 64) * 3) as u8, (60 + (i / 64) * 2) as u8, 140]).collect();
        let other_rgb: Vec<u8> = (0..80 * 80).flat_map(|i| [(200 - (i % 80) * 2) as u8, (50 + (i / 80) * 2) as u8, 70]).collect();
        std::fs::write(
            &img_path,
            strassen_media::image::encode_png_rgb(&rgb, 64, 64).unwrap(),
        )
        .unwrap();
        std::fs::write(&other_path, strassen_media::image::encode_png_rgb(&other_rgb, 80, 80).unwrap()).unwrap();

        let plugin = FaceIdentityPlugin::new();
        let meta = PrepareMeta::default();

        // 1. P1.10: all three entrypoints reject missing/empty `references` with `InvalidInput`.
        for (ep, payload) in [
            ("extract_faces", json!({})),
            ("extract_faces", json!({ "references": [] })),
            ("refine_faces", json!({ "image": "face_img" })),
            ("refine_faces", json!({ "image": "face_img", "references": [] })),
            ("swap-face", json!({ "image": "face_img" })),
            ("swap_face", json!({ "image": "face_img", "references": [] })),
        ] {
            let err = plugin.prepare_wire(ep, payload, &meta).unwrap_err();
            assert!(matches!(err, ModelError::InvalidInput(_)), "{ep}: {err:?}");
        }

        // 2b. Non-catalog keys stripped by Engine (`output_format`, `source`, `prompt`) fail loudly.
        for (ep, bad) in [
            ("refine_faces", json!({ "image": "face_img", "references": ["face_img"], "output_format": "png" })),
            ("refine_faces", json!({ "image": "face_img", "references": ["face_img"], "source": "face_img" })),
            ("swap_face", json!({ "image": "face_img", "references": ["face_img"], "output_format": "png" })),
        ] {
            assert!(plugin.prepare_wire(ep, bad, &meta).is_err());
        }

        // 3. Real CPU execution across `extract_faces`, `refine_faces`, and `swap_face`!
        let engine = Engine::cpu(SmArch::Sm120);
        let make_session = |faces_by_width: BTreeMap<usize, Vec<DetectedFace>>| -> Box<dyn ModelSession> {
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
            Box::new(FaceIdentitySession::with_test_detector(
                Arc::clone(&engine),
                LoadedFaceIdentityModels {
                    detector: YuNetDetector::new(yunet, Arc::clone(&engine)),
                    embedder: Some(ArcFaceEmbedder::new(arcface, Arc::clone(&engine))),
                    swapper: Some(AdaInLatentSwapper::new(swap_net, Arc::clone(&engine))),
                },
                StubDetector { faces_by_width },
            ))
        };

        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            "face_img",
            MediaKind::Image,
            img_path,
        ));
        staged.insert(ResolvedStagedMedia::from_path("other_img", MediaKind::Image, other_path));

        let one_face = BTreeMap::from([(64, vec![make_face(16.0, 16.0, 36.0, 36.0, 0.96)])]);

        // 3a. `refine_faces` (WebP + TapRecorder)
        let mut harness = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_staged_inputs(staged.clone())
            .with_session(make_session(one_face.clone()))
            .with_taps_enabled();
        let mut ctx = harness.ctx().unwrap();
        let refine_out = plugin
            .run_wire(
                &mut ctx,
                "refine_faces",
                json!({
                    "image": "face_img",
                    "references": ["face_img"],
                }),
            )
            .unwrap();
        assert!(matches!(refine_out, ModelOutput::Image(ref a) if a.width == 64 && a.height == 64 && a.format == ImageFormat::Webp));
        assert_eq!(&ctx.emitted_images()[0].bytes[..4], b"RIFF");
        assert_eq!(&ctx.emitted_images()[0].bytes[8..12], b"WEBP");
        assert_eq!(ctx.run_meta().extra_doc_fields["faces_refined"], json!(1));
        let report = ctx.oracle_report(plugin.spec().id, "f32", 0);
        assert_eq!(report.taps.len(), 2);
        let cmp = compare_against_oracle(&report, &report, 0.999, 40.0).unwrap();
        assert!(cmp.passed);

        // 3b. `swap_face` (default WebP)
        let mut harness2 = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_staged_inputs(staged.clone())
            .with_session(make_session(one_face.clone()));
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
        assert_eq!(ctx2.run_meta().extra_doc_fields["faces_swapped"], json!(1));

        // 3c. `extract_faces`: default `max_face_area_fraction=1.0` extracts close-up portraits;
        //     explicit smaller threshold filtering all faces fails loudly with `InvalidInput`.
        let closeup_face = BTreeMap::from([(64, vec![make_face(8.0, 8.0, 56.0, 56.0, 0.98)])]);
        let mut harness3 = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_staged_inputs(staged.clone())
            .with_session(make_session(closeup_face.clone()));
        let mut ctx3 = harness3.ctx().unwrap();
        let ext_out = plugin
            .run_wire(&mut ctx3, "extract_faces", json!({ "references": ["face_img"] }))
            .unwrap();
        assert!(matches!(ext_out, ModelOutput::Multi { ref artifacts } if artifacts.len() == 1));
        assert!(ctx3.run_meta().image_collection_result);
        assert_eq!(ctx3.run_meta().extra_doc_fields["faces_detected"], json!(1));
        assert_eq!(ctx3.run_meta().extra_doc_fields["crops_extracted"], json!(1));

        let run_err = |ep: &str, payload: Value, det_map| {
            let mut h = LocalRunHarness::new().with_engine(Arc::clone(&engine))
                .with_staged_inputs(staged.clone()).with_session(make_session(det_map));
            let mut c = h.ctx().unwrap();
            plugin.run_wire(&mut c, ep, payload).unwrap_err()
        };
        let err_filtered = run_err("extract_faces", json!({ "references": ["face_img"], "max_face_area_fraction": 0.20 }), closeup_face);
        assert!(matches!(err_filtered, ModelError::InvalidInput(ref m) if m.contains("1 face(s)") && m.contains("max_face_area_fraction")), "{err_filtered:?}");

        // 3d. P1.10: 0 detected faces & 0 processed/swapped faces MUST fail loudly across all entrypoints.
        for (ep, payload, det_map, needle) in [
            ("extract_faces", json!({ "references": ["face_img"] }), BTreeMap::new(), "0 faces"),
            ("refine_faces", json!({ "image": "face_img", "references": ["face_img"] }), BTreeMap::new(), "0 faces"),
            ("swap_face", json!({ "image": "other_img", "references": ["face_img"] }), one_face.clone(), "0 faces"),
            ("refine_faces", json!({ "image": "face_img", "references": ["other_img"] }), one_face.clone(), "refined 0"),
            ("swap_face", json!({ "image": "face_img", "references": ["other_img"] }), one_face, "no face detected in the supplied reference"),
        ] {
            let err = run_err(ep, payload, det_map);
            assert!(matches!(err, ModelError::Execution(ref m) if m.contains(needle)), "{ep} zero-work error mismatch: {err:?}");
        }
    }

    #[test]
    fn refine_faces_requires_references_and_aligns_without_cheek_blotches() {
        let plugin = FaceIdentityPlugin::new();
        let refine_ep = plugin.spec().entrypoint("refine_faces").expect("refine_faces entrypoint");
        let emb_slot = refine_ep.slots.expect("slots").iter().find(|s| s.name == "face_embedder").unwrap();
        assert!(emb_slot.required && emb_slot.default_ref == Some("fal/auraface@0.1.0") && emb_slot.needs.is_none());

        // P1.10: omitted or empty `references` errors cleanly without misleading `(or image)` hint.
        for (ep, payload) in [
            ("extract_faces", json!({})),
            ("refine_faces", json!({ "image": "target_img" })),
            ("refine_faces", json!({ "image": "target_img", "references": [] })),
        ] {
            let err = plugin.prepare_wire(ep, payload, &PrepareMeta::default()).unwrap_err();
            assert!(matches!(err, ModelError::InvalidInput(ref m) if !m.contains("(or `image`)")), "{ep}: {err:?}");
        }

        // Cheek-blotch alignment regression test: face near top border clamps 2.2x tile to y0=0
        // while 1.6x ref_crop does not. Aligned same-face refine must keep cheeks clean.
        let mut portrait = solid_rgb(512, 512, [130, 125, 120]);
        paint_rect(&mut portrait, 120, 30, 392, 330, [55, 30, 20]);
        paint_rect(&mut portrait, 180, 95, 332, 295, [210, 155, 130]);
        paint_rect(&mut portrait, 212, 162, 240, 180, [35, 25, 20]);
        paint_rect(&mut portrait, 272, 162, 300, 180, [35, 25, 20]);
        paint_rect(&mut portrait, 232, 240, 280, 252, [240, 235, 230]);

        let detector = StubDetector { faces_by_width: BTreeMap::from([(512, vec![make_face(180.0, 95.0, 332.0, 295.0, 0.98)])]) };
        let refined = run_face_refine_pass(
            &portrait, std::slice::from_ref(&portrait), &detector, &HistogramGeometryEmbedder::default(),
            &mut ReferenceGuidedTileRefiner::new(1.0), &FaceIdentityPostPassOptions::for_mode(FaceIdentityMode::Refine),
        ).unwrap();
        assert_eq!((refined.faces_detected, refined.faces_processed), (1, 1));

        let (mut err_sum, mut n) = (0u64, 0u64);
        for (x0, x1) in [(200usize, 235usize), (277usize, 312usize)] {
            for y in 200..235 {
                for x in x0..x1 {
                    let p = (y * 512 + x) * 3;
                    for c in 0..3 { err_sum += u64::from(portrait.data[p + c].abs_diff(refined.image.data[p + c])); n += 1; }
                }
            }
        }
        let cheek_mae = err_sum as f64 / n as f64;
        assert!(cheek_mae < 4.0, "aligned same-face refine must not smear eyes onto cheeks (mae={cheek_mae:.2})");
    }

    #[test]
    fn swap_face_cross_identity_swaps_unmatched_pair() {
        struct OrthoEmbedder;
        impl FaceEmbedder for OrthoEmbedder {
            fn embed(&self, crop: &RgbImage, _: &DetectedFace) -> face_detailer::Result<Vec<f32>> {
                let p = ((crop.height / 2) * crop.width + (crop.width / 2)) * 3;
                Ok(if crop.data[p] > crop.data[p + 2] { vec![1.0, 0.0, 0.0] } else { vec![0.0, 1.0, 0.0] })
            }
        }
        let mut target = solid_rgb(160, 160, [60, 60, 60]);
        paint_rect(&mut target, 40, 40, 120, 120, [220, 150, 120]);
        let mut source_ref = solid_rgb(120, 120, [50, 50, 50]);
        paint_rect(&mut source_ref, 24, 24, 96, 96, [90, 140, 225]);
        paint_rect(&mut source_ref, 36, 70, 84, 88, [20, 20, 20]); // high-contrast chin/beard feature

        let detector = StubDetector {
            faces_by_width: BTreeMap::from([
                (160, vec![make_face(40.0, 40.0, 120.0, 120.0, 0.96)]),
                (120, vec![make_face(24.0, 24.0, 96.0, 96.0, 0.97)]),
            ]),
        };
        let backend = DiffusionFaceSwapBackend::new("cozy-face-swap", 128, ReferenceGuidedTileRefiner::new(1.0)).unwrap();
        let swapped = run_face_lock_pass(
            &target, &[source_ref.clone()], &detector, &OrthoEmbedder, &backend, None,
            &FaceIdentityPostPassOptions::for_mode(FaceIdentityMode::Lock),
        ).unwrap();
        assert_eq!((swapped.faces_detected, swapped.faces_processed), (1, 1));
        assert_ne!(swapped.image.data, target.data);

        // Video pass also errors when no reference contains a detectable face (no silent no-op).
        let empty_ref_detector = StubDetector { faces_by_width: BTreeMap::from([(160, vec![make_face(40.0, 40.0, 120.0, 120.0, 0.96)])]) };
        let err_vid = run_face_lock_video_pass(
            &[target], &[source_ref], &empty_ref_detector, &OrthoEmbedder, &backend, None,
            &FaceIdentityPostPassOptions::for_mode(FaceIdentityMode::Lock),
        ).unwrap_err();
        assert!(err_vid.contains("no face detected in the supplied reference"), "{err_vid}");
    }
}
