//! End-to-end model-agnostic `FaceDetailerPipeline` orchestrator (`cozy-creator#4347`).
//!
//! Exposes two complementary, architecture-agnostic strategies ready for `cozy-runtime`:
//! - **Strategy A ([`augment_references_with_face_crops`])**: Pass-1 input reference
//!   augmentation — detects small faces (`area < max_face_area_fraction`, default `20%`) inside
//!   wide/full-body reference photos and appends tight, head-and-hair-inclusive face crops so
//!   multi-reference diffusion models receive high-resolution identity signal on Pass 1.
//! - **Strategy B ([`FaceDetailerPipeline::detail_faces`])**: Pass-2 `FaceDetailer` — detects
//!   all faces in a Pass-1 generated canvas, optimally assigns them to reference faces via
//!   Hungarian bipartite matching (rejecting unmatched bystanders), extracts zoomed tiles +
//!   soft feathered masks, invokes a caller-supplied [`FaceRefiner`] (wrapping any Strassen
//!   multi-reference pipeline such as `Qwen-Image-2.1`, `FLUX.3-Klein`, `Fibo-2`, or
//!   `MiniMax-H3-Image`), and seamlessly color-matches & composites refined faces back into the
//!   canvas.

use serde::{Deserialize, Serialize};
use strassen_media::{CropRegion, RgbImage};

use crate::composite::{CompositeConfig, composite_face_tile};
use crate::crop::{
    DetailerTileConfig, DetailerTilePlan, FeatheredMask, ReferenceCropConfig, ReferenceFaceCrop,
    extract_detailer_tile, extract_reference_face_crop, plan_detailer_tile,
};
use crate::detector::{DetectedFace, FaceDetector};
use crate::matcher::{
    FaceEmbedder, FaceMatch, HistogramGeometryEmbedder, MatchReport, MatcherConfig, match_faces,
};
use crate::{FaceDetailerError, Result};

// ============================================================================
// Strategy A: Pass-1 Reference Face-Crop Augmentation
// ============================================================================

/// Configuration for [`augment_references_with_face_crops`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceAugmentConfig {
    /// Minimum face detection confidence score to extract a reference crop (default `0.5`).
    pub min_face_score: f32,
    /// Only extract a tight face crop when `face.area() / (w * h) < max_face_area_fraction`
    /// (default `0.20`, i.e., wide/medium/full-body references; skips close-ups that already fill
    /// the reference frame).
    pub max_face_area_fraction: f32,
    /// Minimum face bounding-box side in pixels to avoid upscaling tiny background noise (default `16.0`).
    pub min_face_size_px: f32,
    /// Maximum tight face crops extracted per individual reference image (default `2`).
    pub max_crops_per_reference: usize,
    /// Hard cap on total extracted face crops appended across all references (default `4`).
    pub max_total_augmented_crops: usize,
    /// Tight reference face-crop parameters (padding, hair/chin expansion, target size, grid).
    pub crop: ReferenceCropConfig,
}

impl Default for ReferenceAugmentConfig {
    fn default() -> Self {
        Self {
            min_face_score: 0.5,
            max_face_area_fraction: 0.20,
            min_face_size_px: 16.0,
            max_crops_per_reference: 2,
            max_total_augmented_crops: 4,
            crop: ReferenceCropConfig::default(),
        }
    }
}

impl ReferenceAugmentConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.min_face_score.is_finite() || !(0.0..=1.0).contains(&self.min_face_score) {
            return Err(FaceDetailerError::Config(format!(
                "ReferenceAugmentConfig min_face_score must be in [0.0, 1.0], got {}",
                self.min_face_score
            )));
        }
        if !self.max_face_area_fraction.is_finite()
            || self.max_face_area_fraction <= 0.0
            || self.max_face_area_fraction > 1.0
        {
            return Err(FaceDetailerError::Config(format!(
                "ReferenceAugmentConfig max_face_area_fraction must be in (0.0, 1.0], got {}",
                self.max_face_area_fraction
            )));
        }
        if !self.min_face_size_px.is_finite() || self.min_face_size_px < 0.0 {
            return Err(FaceDetailerError::Config(format!(
                "ReferenceAugmentConfig min_face_size_px must be finite and >= 0.0, got {}",
                self.min_face_size_px
            )));
        }
        self.crop.validate()?;
        Ok(())
    }
}

/// Provenance of an image in [`ReferenceAugmentOutput::references`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ReferenceKind {
    /// Original caller-supplied reference image.
    Original,
    /// Tight face crop automatically extracted from a wide/full-body reference image.
    ExtractedFaceCrop {
        face: DetectedFace,
        source_region: CropRegion,
    },
}

/// Entry in an augmented reference set ready for Pass-1 multi-reference conditioning.
#[derive(Debug, Clone)]
pub struct AugmentedReference {
    pub image: RgbImage,
    /// Index of the originating input image in `references`.
    pub source_ref_index: usize,
    pub kind: ReferenceKind,
}

/// Metadata for a newly extracted reference face crop.
#[derive(Debug, Clone)]
pub struct ExtractedReferenceFace {
    pub source_ref_index: usize,
    pub crop: ReferenceFaceCrop,
}

/// Output of [`augment_references_with_face_crops`].
#[derive(Debug, Clone)]
pub struct ReferenceAugmentOutput {
    /// Full augmented reference list: all originals in order followed by extracted tight crops.
    pub references: Vec<AugmentedReference>,
    /// Newly extracted tight face crops (also present at the tail of `references`).
    pub extracted_crops: Vec<ExtractedReferenceFace>,
    /// Total faces detected across all references above `min_face_score` and `min_face_size_px`
    /// (before `max_face_area_fraction` close-up filtering).
    pub faces_detected: usize,
}

/// Strategy A (Pass-1 input augmentation): detect faces in wide/full-body reference images and
/// append tight head-and-hair face crops whenever a face occupies less than
/// `cfg.max_face_area_fraction` of its frame.
pub fn augment_references_with_face_crops(
    detector: &dyn FaceDetector,
    references: &[RgbImage],
    cfg: &ReferenceAugmentConfig,
) -> Result<ReferenceAugmentOutput> {
    cfg.validate()?;

    let mut augmented = Vec::with_capacity(references.len() + cfg.max_total_augmented_crops);
    let mut extracted_crops = Vec::new();
    let mut faces_detected = 0usize;

    for (ref_idx, ref_img) in references.iter().enumerate() {
        augmented.push(AugmentedReference {
            image: ref_img.clone(),
            source_ref_index: ref_idx,
            kind: ReferenceKind::Original,
        });
    }

    if cfg.max_crops_per_reference == 0 || cfg.max_total_augmented_crops == 0 {
        return Ok(ReferenceAugmentOutput {
            references: augmented,
            extracted_crops,
            faces_detected,
        });
    }

    for (ref_idx, ref_img) in references.iter().enumerate() {
        if extracted_crops.len() >= cfg.max_total_augmented_crops {
            break;
        }
        let mut faces = detector.detect(ref_img)?;
        faces.retain(|f| {
            f.score >= cfg.min_face_score
                && f.width().min(f.height()) >= cfg.min_face_size_px
        });
        faces_detected += faces.len();
        faces.retain(|f| {
            cfg.max_face_area_fraction >= 1.0
                || f.area_fraction(ref_img.width, ref_img.height) < cfg.max_face_area_fraction
        });
        // Prefer highest-confidence (then largest) faces when capping per-reference crops.
        faces.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.area().total_cmp(&a.area()))
        });
        faces.truncate(cfg.max_crops_per_reference);
        // Order extracted crops within the same reference left-to-right for deterministic prompts.
        faces.sort_by(|a, b| a.center()[0].total_cmp(&b.center()[0]));

        for face in faces {
            if extracted_crops.len() >= cfg.max_total_augmented_crops {
                break;
            }
            let crop = extract_reference_face_crop(ref_img, &face, &cfg.crop)?;
            augmented.push(AugmentedReference {
                image: crop.image.clone(),
                source_ref_index: ref_idx,
                kind: ReferenceKind::ExtractedFaceCrop {
                    face: crop.face.clone(),
                    source_region: crop.source_region,
                },
            });
            extracted_crops.push(ExtractedReferenceFace {
                source_ref_index: ref_idx,
                crop,
            });
        }
    }

    Ok(ReferenceAugmentOutput {
        references: augmented,
        extracted_crops,
        faces_detected,
    })
}

// ============================================================================
// Strategy B: Pass-2 Model-Agnostic `FaceRefiner` & `FaceDetailerPipeline`
// ============================================================================

/// Inputs passed to [`FaceRefiner::refine_face`] for a single matched face.
#[derive(Debug, Clone)]
pub struct FaceRefineRequest<'a> {
    /// Zoomed face tile extracted from the Pass-1 generated canvas (`plan.work_width × plan.work_height`).
    pub tile: &'a RgbImage,
    /// Smooth `[0.0, 1.0]` feathered face mask in tile coordinates.
    pub mask: &'a FeatheredMask,
    /// Tight reference face crop matched to this target face.
    pub reference_face: &'a RgbImage,
    /// Detected face bounding box and 5-point landmarks inside `reference_face`.
    pub reference_face_in_crop: &'a DetectedFace,
    /// Geometry plan mapping `tile` back to the generated canvas.
    pub plan: &'a DetailerTilePlan,
    /// Bipartite match metadata (`ref_index`, `target_index`, `similarity`, `score`).
    pub match_info: &'a FaceMatch,
}

/// Model-agnostic Pass-2 face refiner trait.
///
/// Any Strassen multi-reference image pipeline (`Qwen-Image-2.1`, `FLUX.3-Klein`, `Fibo-2`,
/// `MiniMax-H3-Image`, etc.) implements this trait to refine a single zoomed face tile given
/// its matched reference face crop and feathered mask.
pub trait FaceRefiner {
    /// Produce a refined RGB8 image corresponding to `request.tile` (normally at
    /// `request.plan.work_width × request.plan.work_height`).
    fn refine_face(&mut self, request: &FaceRefineRequest<'_>) -> Result<RgbImage>;
}

/// Closure adapter implementing [`FaceRefiner`] for any `FnMut(&FaceRefineRequest<'_>) -> Result<RgbImage>`.
pub struct FnFaceRefiner<F>(pub F);

impl<F> FaceRefiner for FnFaceRefiner<F>
where
    F: FnMut(&FaceRefineRequest<'_>) -> Result<RgbImage>,
{
    fn refine_face(&mut self, request: &FaceRefineRequest<'_>) -> Result<RgbImage> {
        (self.0)(request)
    }
}

/// Configuration for [`FaceDetailerPipeline::detail_faces`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetailerConfig {
    /// Minimum detector score for target faces in the Pass-1 generated canvas (default `0.5`).
    pub min_target_face_score: f32,
    /// Minimum detector score for faces in reference images (default `0.5`).
    pub min_ref_face_score: f32,
    /// Maximum number of target faces refined per image (default `8`).
    pub max_faces_to_detail: usize,
    /// Skip tiny target detections smaller than this minimum side in pixels (default `16.0`).
    pub min_face_size_px: f32,
    /// Optional upper bound on target face area fraction (set e.g. `Some(0.45)` to skip faces
    /// that are already extreme close-ups). Default `None` (refine all matched faces).
    pub max_target_face_area_fraction: Option<f32>,
    /// Maximum faces extracted per reference image during reference indexing (default `4`).
    pub max_faces_per_reference: usize,
    /// Tight reference face-crop configuration.
    pub ref_crop: ReferenceCropConfig,
    /// Pass-2 zoomed tile & feathered mask configuration.
    pub tile: DetailerTileConfig,
    /// Multi-face bipartite matcher configuration.
    pub matcher: MatcherConfig,
    /// Seamless color-matched compositing configuration.
    pub composite: CompositeConfig,
}

impl Default for DetailerConfig {
    fn default() -> Self {
        Self {
            min_target_face_score: 0.5,
            min_ref_face_score: 0.5,
            max_faces_to_detail: 8,
            min_face_size_px: 16.0,
            max_target_face_area_fraction: None,
            max_faces_per_reference: 4,
            ref_crop: ReferenceCropConfig::default(),
            tile: DetailerTileConfig::default(),
            matcher: MatcherConfig::default(),
            composite: CompositeConfig::default(),
        }
    }
}

impl DetailerConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.min_target_face_score.is_finite()
            || !(0.0..=1.0).contains(&self.min_target_face_score)
            || !self.min_ref_face_score.is_finite()
            || !(0.0..=1.0).contains(&self.min_ref_face_score)
        {
            return Err(FaceDetailerError::Config(
                "DetailerConfig face score thresholds must be finite in [0.0, 1.0]".into(),
            ));
        }
        if !self.min_face_size_px.is_finite() || self.min_face_size_px < 0.0 {
            return Err(FaceDetailerError::Config(
                "DetailerConfig min_face_size_px must be finite and >= 0.0".into(),
            ));
        }
        if let Some(max_frac) = self.max_target_face_area_fraction
            && (!max_frac.is_finite() || max_frac <= 0.0 || max_frac > 1.0)
        {
            return Err(FaceDetailerError::Config(format!(
                "DetailerConfig max_target_face_area_fraction must be in (0.0, 1.0], got {max_frac}"
            )));
        }
        self.ref_crop.validate()?;
        self.tile.validate()?;
        self.matcher.validate()?;
        self.composite.validate()?;
        Ok(())
    }
}

/// Execution record for a single refined face in [`FaceDetailerOutput`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaceDetailRecord {
    pub match_info: FaceMatch,
    pub plan: DetailerTilePlan,
}

/// Output of [`FaceDetailerPipeline::detail_faces`].
#[derive(Debug, Clone)]
pub struct FaceDetailerOutput {
    /// Final RGB8 canvas with all matched faces refined and seamlessly composited.
    pub image: RgbImage,
    /// Filtered target faces detected in the Pass-1 generated canvas.
    pub detected_targets: Vec<DetectedFace>,
    /// Extracted tight reference face crops used for matching & refinement.
    pub reference_crops: Vec<ReferenceFaceCrop>,
    /// Bipartite reference-to-target matching report (includes unmatched bystanders).
    pub match_report: MatchReport,
    /// Per-face detailer execution records in the order composited.
    pub detailed_faces: Vec<FaceDetailRecord>,
}

/// End-to-end orchestrator pairing a [`FaceDetector`] and [`FaceEmbedder`] for both Strategy A
/// (Pass-1 reference augmentation) and Strategy B (Pass-2 zoomed `FaceDetailer`).
#[derive(Debug, Clone)]
pub struct FaceDetailerPipeline<D, E = HistogramGeometryEmbedder> {
    detector: D,
    embedder: E,
}

impl<D: FaceDetector> FaceDetailerPipeline<D, HistogramGeometryEmbedder> {
    /// Construct a pipeline using the built-in zero-weight [`HistogramGeometryEmbedder`].
    pub fn with_default_embedder(detector: D) -> Self {
        Self {
            detector,
            embedder: HistogramGeometryEmbedder::default(),
        }
    }
}

impl<D: FaceDetector, E: FaceEmbedder> FaceDetailerPipeline<D, E> {
    /// Construct a pipeline with a custom [`FaceDetector`] and [`FaceEmbedder`].
    pub fn new(detector: D, embedder: E) -> Self {
        Self { detector, embedder }
    }

    /// Borrow the configured [`FaceDetector`].
    pub fn detector(&self) -> &D {
        &self.detector
    }

    /// Borrow the configured [`FaceEmbedder`].
    pub fn embedder(&self) -> &E {
        &self.embedder
    }

    /// Strategy A: detect small faces in reference images and append tight face crops.
    pub fn augment_references_with_face_crops(
        &self,
        references: &[RgbImage],
        cfg: &ReferenceAugmentConfig,
    ) -> Result<ReferenceAugmentOutput> {
        augment_references_with_face_crops(&self.detector, references, cfg)
    }

    /// Strategy B: detect all faces in `generated`, extract tight reference face crops from
    /// `references`, match identities via optimal bipartite assignment, refine each matched face
    /// at zoomed resolution through `refiner`, and color-match + feather-composite back into the
    /// canvas.
    pub fn detail_faces(
        &self,
        generated: &RgbImage,
        references: &[RgbImage],
        refiner: &mut dyn FaceRefiner,
        cfg: &DetailerConfig,
    ) -> Result<FaceDetailerOutput> {
        cfg.validate()?;
        let reference_crops = self.extract_reference_crops(references, cfg)?;
        self.detail_faces_with_preextracted_refs(generated, reference_crops, refiner, cfg)
    }

    /// Convenience wrapper around [`Self::detail_faces`] accepting a closure refiner.
    pub fn detail_faces_with_fn<F>(
        &self,
        generated: &RgbImage,
        references: &[RgbImage],
        cfg: &DetailerConfig,
        refine_fn: F,
    ) -> Result<FaceDetailerOutput>
    where
        F: FnMut(&FaceRefineRequest<'_>) -> Result<RgbImage>,
    {
        let mut adapter = FnFaceRefiner(refine_fn);
        self.detail_faces(generated, references, &mut adapter, cfg)
    }

    /// Strategy B variant accepting already-extracted [`ReferenceFaceCrop`]s (e.g., reused from
    /// Strategy A) without re-running face detection on reference images.
    pub fn detail_faces_with_preextracted_refs(
        &self,
        generated: &RgbImage,
        reference_crops: Vec<ReferenceFaceCrop>,
        refiner: &mut dyn FaceRefiner,
        cfg: &DetailerConfig,
    ) -> Result<FaceDetailerOutput> {
        cfg.validate()?;
        if generated.width == 0 || generated.height == 0 {
            return Err(FaceDetailerError::Geometry(format!(
                "generated canvas must be non-empty, got {}x{}",
                generated.width, generated.height
            )));
        }

        let mut detected_targets = self.detector.detect(generated)?;
        detected_targets.retain(|f| {
            let min_side_ok = f.width().min(f.height()) >= cfg.min_face_size_px;
            let max_area_ok = cfg.max_target_face_area_fraction.is_none_or(|max_f| {
                f.area_fraction(generated.width, generated.height) <= max_f
            });
            f.score >= cfg.min_target_face_score && min_side_ok && max_area_ok
        });
        detected_targets.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.area().total_cmp(&a.area()))
        });
        detected_targets.truncate(cfg.max_faces_to_detail);
        // Canonical left-to-right target ordering for clean reporting and tie-breaking.
        detected_targets.sort_by(|a, b| a.center()[0].total_cmp(&b.center()[0]));

        if detected_targets.is_empty() || reference_crops.is_empty() {
            let match_report = MatchReport {
                matches: Vec::new(),
                unmatched_refs: (0..reference_crops.len()).collect(),
                unmatched_targets: (0..detected_targets.len()).collect(),
            };
            return Ok(FaceDetailerOutput {
                image: generated.clone(),
                detected_targets,
                reference_crops,
                match_report,
                detailed_faces: Vec::new(),
            });
        }

        // Extract standardized tight crops around each detected target face for embedding matching.
        let mut target_crops = Vec::with_capacity(detected_targets.len());
        let mut target_x_positions = Vec::with_capacity(detected_targets.len());
        let canvas_w_f = generated.width as f32;
        for face in &detected_targets {
            target_crops.push(extract_reference_face_crop(generated, face, &cfg.ref_crop)?);
            target_x_positions.push((face.center()[0] / canvas_w_f).clamp(0.0, 1.0));
        }

        let ref_pairs: Vec<(&RgbImage, &DetectedFace)> = reference_crops
            .iter()
            .map(|c| (&c.image, &c.face_in_crop))
            .collect();
        let target_pairs: Vec<(&RgbImage, &DetectedFace)> = target_crops
            .iter()
            .map(|c| (&c.image, &c.face_in_crop))
            .collect();

        let match_report = match_faces(
            &self.embedder,
            &ref_pairs,
            &target_pairs,
            None,
            Some(&target_x_positions),
            &cfg.matcher,
        )?;

        if match_report.matches.is_empty() {
            return Ok(FaceDetailerOutput {
                image: generated.clone(),
                detected_targets,
                reference_crops,
                match_report,
                detailed_faces: Vec::new(),
            });
        }

        // Composite smaller/background faces first so larger foreground faces layer naturally on top.
        let mut ordered_matches = match_report.matches.clone();
        ordered_matches.sort_by(|a, b| {
            let area_a = detected_targets[a.target_index].area();
            let area_b = detected_targets[b.target_index].area();
            area_a
                .total_cmp(&area_b)
                .then_with(|| a.target_index.cmp(&b.target_index))
        });

        let mut canvas = generated.clone();
        let mut detailed_faces = Vec::with_capacity(ordered_matches.len());

        for m in ordered_matches {
            let target_face = &detected_targets[m.target_index];
            let plan = plan_detailer_tile(canvas.width, canvas.height, target_face, &cfg.tile)?;
            let tile = extract_detailer_tile(&canvas, &plan, &cfg.tile)?;
            let ref_crop = &reference_crops[m.ref_index];
            let req = FaceRefineRequest {
                tile: &tile.tile_image,
                mask: &tile.mask,
                reference_face: &ref_crop.image,
                reference_face_in_crop: &ref_crop.face_in_crop,
                plan: &tile.plan,
                match_info: &m,
            };
            let refined = refiner.refine_face(&req)?;
            if refined.width == 0 || refined.height == 0 {
                return Err(FaceDetailerError::Refiner(
                    "FaceRefiner returned an empty image".into(),
                ));
            }
            composite_face_tile(
                &mut canvas,
                tile.plan.source_region,
                &refined,
                &tile.mask,
                &cfg.composite,
            )?;
            detailed_faces.push(FaceDetailRecord {
                match_info: m,
                plan: tile.plan,
            });
        }

        Ok(FaceDetailerOutput {
            image: canvas,
            detected_targets,
            reference_crops,
            match_report,
            detailed_faces,
        })
    }

    fn extract_reference_crops(
        &self,
        references: &[RgbImage],
        cfg: &DetailerConfig,
    ) -> Result<Vec<ReferenceFaceCrop>> {
        let mut out = Vec::new();
        for ref_img in references {
            let mut faces = self.detector.detect(ref_img)?;
            faces.retain(|f| f.score >= cfg.min_ref_face_score);
            faces.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| b.area().total_cmp(&a.area()))
            });
            faces.truncate(cfg.max_faces_per_reference);
            faces.sort_by(|a, b| a.center()[0].total_cmp(&b.center()[0]));
            for face in faces {
                out.push(extract_reference_face_crop(ref_img, &face, &cfg.ref_crop)?);
            }
        }
        Ok(out)
    }
}
