//! End-to-end single-image, multi-face, and video-sequence [`FaceSwapPipeline`] orchestrator.
//!
//! Composes [`face_detailer`] (`FaceDetector`, `FaceEmbedder`, `match_faces_with_embeddings`,
//! `color_match_tile`, `extract_reference_face_crop`), Umeyama 5-point alignment ([`crate::align`]),
//! occlusion-aware hull masks ([`crate::occluder`]), pluggable swap backends ([`crate::swapper`]),
//! and video temporal tracking ([`crate::temporal`]).

use face_detailer::{
    CompositeConfig, DetectedFace, FaceDetector, FaceEmbedder, MatchReport, MatcherConfig,
    ReferenceCropConfig, color_match_tile, extract_reference_face_crop,
    match_faces_with_embeddings,
};
use serde::{Deserialize, Serialize};
use strassen_media::RgbImage;

use crate::align::{SimilarityTransform, paste_back_warped_face, warp_face_align};
use crate::embedder::{MultiRefConfig, MultiRefIdentity};
use crate::occluder::{
    FaceOccluder, OccluderMaskConfig, build_landmark_hull_mask, combine_hull_and_occluder_mask,
};
use crate::swapper::FaceSwapBackend;
use crate::temporal::{TemporalFaceTracker, TemporalTrackerConfig, TrackedDetection};
use crate::{FaceSwapError, Result};

/// Configuration for [`FaceSwapPipeline`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaceSwapConfig {
    /// Minimum detector score for target faces in the scene (default `0.5`).
    pub min_target_face_score: f32,
    /// Minimum detector score for reference faces during [`FaceSwapPipeline::build_source_identity`]
    /// (default `0.5`).
    pub min_ref_face_score: f32,
    /// Minimum face bounding-box side in pixels (default `16.0`).
    pub min_face_size_px: f32,
    /// Maximum number of target faces considered per image/frame (default `8`).
    pub max_faces_to_swap: usize,
    /// Tight crop configuration used when embedding faces with `FaceEmbedder`.
    pub ref_crop: ReferenceCropConfig,
    /// Multi-angle reference identity aggregation & outlier rejection config.
    pub multi_ref: MultiRefConfig,
    /// Optimal Hungarian bipartite matcher config (with bystander protection).
    pub matcher: MatcherConfig,
    /// Landmark-hull blending mask config in aligned crop space.
    pub occluder_mask: OccluderMaskConfig,
    /// Optional Gaussian blur sigma applied to external [`FaceOccluder`] predictions (default `1.5`).
    pub occluder_blur_sigma: f32,
    /// Border-ring color matching & blend strength config (reused from `face-detailer`).
    pub composite: CompositeConfig,
    /// Video temporal tracker & EMA landmark smoothing config.
    pub temporal: TemporalTrackerConfig,
    /// When `true` and strict embedding matching finds zero pairs despite non-empty `sources`
    /// and `detected_targets`, retry matching without a similarity floor (`min_similarity = -1.0`)
    /// so explicit cross-identity face swaps succeed while preserving bystander protection when
    /// same-identity matches exist (default `false`).
    #[serde(default)]
    pub allow_cross_identity_fallback: bool,
}

impl Default for FaceSwapConfig {
    fn default() -> Self {
        Self {
            min_target_face_score: 0.5,
            min_ref_face_score: 0.5,
            min_face_size_px: 16.0,
            max_faces_to_swap: 8,
            ref_crop: ReferenceCropConfig::default(),
            multi_ref: MultiRefConfig::default(),
            matcher: MatcherConfig::default(),
            occluder_mask: OccluderMaskConfig::default(),
            occluder_blur_sigma: 1.5,
            composite: CompositeConfig::default(),
            temporal: TemporalTrackerConfig::default(),
            allow_cross_identity_fallback: false,
        }
    }
}

impl FaceSwapConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.min_target_face_score.is_finite()
            || !(0.0..=1.0).contains(&self.min_target_face_score)
            || !self.min_ref_face_score.is_finite()
            || !(0.0..=1.0).contains(&self.min_ref_face_score)
        {
            return Err(FaceSwapError::Config(
                "FaceSwapConfig face score thresholds must be finite in [0.0, 1.0]".into(),
            ));
        }
        if !self.min_face_size_px.is_finite() || self.min_face_size_px < 0.0 {
            return Err(FaceSwapError::Config(
                "FaceSwapConfig min_face_size_px must be finite and >= 0.0".into(),
            ));
        }
        if !self.occluder_blur_sigma.is_finite() || self.occluder_blur_sigma < 0.0 {
            return Err(FaceSwapError::Config(
                "FaceSwapConfig occluder_blur_sigma must be finite and >= 0.0".into(),
            ));
        }
        self.ref_crop.validate()?;
        self.multi_ref.validate()?;
        self.matcher.validate()?;
        self.occluder_mask.validate()?;
        self.composite.validate()?;
        self.temporal.validate()?;
        Ok(())
    }
}

/// Prepared source person identity ready for single-image, multi-face, or video face swapping.
#[derive(Debug, Clone)]
pub struct SourceIdentity {
    /// Outlier-rejected L2-normalized identity anchor (averaged across 1+ reference photos).
    pub identity: MultiRefIdentity,
    /// Representative aligned/tight reference face crop for diffusion or hybrid backends.
    pub canonical_crop: RgbImage,
    /// Optional human-readable label (e.g., character name).
    pub label: Option<String>,
}

/// Execution record for a single swapped face.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwappedFaceRecord {
    /// Index into the caller's `sources` slice.
    pub ref_index: usize,
    /// Index into the detected faces slice for this image/frame.
    pub target_index: usize,
    /// Persistent video track ID (`Some(id)` in video mode, `None` in single-image mode).
    pub track_id: Option<u64>,
    /// Embedding cosine similarity of the match.
    pub similarity: f32,
    /// Forward Umeyama similarity transform (`canvas -> aligned crop`).
    pub forward_transform: SimilarityTransform,
    /// Inverse Umeyama similarity transform (`aligned crop -> canvas`).
    pub inverse_transform: SimilarityTransform,
}

/// Output of [`FaceSwapPipeline::swap_image`] / [`FaceSwapPipeline::swap_image_with_occluder`].
#[derive(Debug, Clone)]
pub struct FaceSwapOutput {
    /// Final RGB8 image with all matched faces swapped, color-matched, and inverse-warped back.
    pub image: RgbImage,
    /// Filtered target faces detected in the scene (ordered left-to-right).
    pub detected_targets: Vec<DetectedFace>,
    /// Bipartite matching report (including untouched bystanders in `unmatched_targets`).
    pub match_report: MatchReport,
    /// Per-face swap records in compositing order.
    pub swapped_faces: Vec<SwappedFaceRecord>,
}

/// Output for one frame in a video sequence swap.
#[derive(Debug, Clone)]
pub struct VideoFrameSwapOutput {
    /// Zero-based frame index.
    pub frame_index: usize,
    /// Swapped RGB8 video frame.
    pub image: RgbImage,
    /// Per-detection temporal tracking & EMA smoothing records for this frame.
    pub tracked_detections: Vec<TrackedDetection>,
    /// Per-face swap records composited onto this frame.
    pub swapped_faces: Vec<SwappedFaceRecord>,
}

/// End-to-end face-swap orchestrator pairing a [`FaceDetector`], [`FaceEmbedder`], and pluggable
/// [`FaceSwapBackend`].
#[derive(Debug, Clone)]
pub struct FaceSwapPipeline<D, E, B> {
    detector: D,
    embedder: E,
    backend: B,
}

impl<D: FaceDetector, E: FaceEmbedder, B: FaceSwapBackend> FaceSwapPipeline<D, E, B> {
    /// Construct a new [`FaceSwapPipeline`].
    pub fn new(detector: D, embedder: E, backend: B) -> Self {
        Self {
            detector,
            embedder,
            backend,
        }
    }

    /// Borrow the configured [`FaceDetector`].
    pub fn detector(&self) -> &D {
        &self.detector
    }

    /// Borrow the configured [`FaceEmbedder`].
    pub fn embedder(&self) -> &E {
        &self.embedder
    }

    /// Borrow the configured [`FaceSwapBackend`].
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Build a [`SourceIdentity`] for one person from one or more reference photographs.
    ///
    /// Detects the highest-confidence face in each reference image, extracts embeddings via
    /// `self.embedder`, aggregates them via [`MultiRefIdentity::from_embeddings`] (rejecting
    /// outliers), and selects the most representative aligned crop as `canonical_crop`.
    pub fn build_source_identity(
        &self,
        ref_images: &[RgbImage],
        label: Option<String>,
        cfg: &FaceSwapConfig,
    ) -> Result<SourceIdentity> {
        cfg.validate()?;
        if ref_images.is_empty() {
            return Err(FaceSwapError::Config(
                "build_source_identity requires at least one reference image".into(),
            ));
        }

        let mut embeddings = Vec::with_capacity(ref_images.len());
        let mut aligned_crops = Vec::with_capacity(ref_images.len());

        for (idx, img) in ref_images.iter().enumerate() {
            let mut faces = self.detector.detect(img)?;
            faces.retain(|f| f.score >= cfg.min_ref_face_score);
            faces.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| b.area().total_cmp(&a.area()))
            });
            let Some(best_face) = faces.into_iter().next() else {
                return Err(FaceSwapError::Geometry(format!(
                    "no face detected above min_ref_face_score ({}) in reference image[{idx}]",
                    cfg.min_ref_face_score
                )));
            };

            let tight_crop = extract_reference_face_crop(img, &best_face, &cfg.ref_crop)?;
            let emb = self
                .embedder
                .embed(&tight_crop.image, &tight_crop.face_in_crop)?;
            embeddings.push(emb);

            let aligned = warp_face_align(
                img,
                &best_face.landmarks,
                self.backend.align_template(),
                self.backend.crop_size(),
            )
            .map(|a| a.image)
            .unwrap_or(tight_crop.image);
            aligned_crops.push(aligned);
        }

        let identity =
            MultiRefIdentity::from_embeddings(&embeddings, &cfg.multi_ref, label.clone())?;
        let rep_idx = identity.representative_index();
        let canonical_crop = aligned_crops[rep_idx].clone();

        Ok(SourceIdentity {
            identity,
            canonical_crop,
            label,
        })
    }

    /// Swap matched source identities onto a single image (single-face or multi-face with
    /// Hungarian matching and bystander protection).
    pub fn swap_image(
        &self,
        target: &RgbImage,
        sources: &[SourceIdentity],
        cfg: &FaceSwapConfig,
    ) -> Result<FaceSwapOutput> {
        self.swap_image_with_occluder(target, sources, None, cfg)
    }

    /// Variant of [`Self::swap_image`] accepting an optional learned [`FaceOccluder`] mask
    /// predictor to preserve foreground glasses, hands, microphones, or hair strands.
    pub fn swap_image_with_occluder(
        &self,
        target: &RgbImage,
        sources: &[SourceIdentity],
        occluder: Option<&dyn FaceOccluder>,
        cfg: &FaceSwapConfig,
    ) -> Result<FaceSwapOutput> {
        cfg.validate()?;

        if target.width == 0 || target.height == 0 {
            return Err(FaceSwapError::Geometry(format!(
                "target image must be non-empty, got {}x{}",
                target.width, target.height
            )));
        }

        let detected_targets = self.detect_filtered_targets(target, cfg)?;
        if detected_targets.is_empty() || sources.is_empty() {
            return Ok(FaceSwapOutput {
                image: target.clone(),
                match_report: MatchReport {
                    matches: Vec::new(),
                    unmatched_refs: (0..sources.len()).collect(),
                    unmatched_targets: (0..detected_targets.len()).collect(),
                },
                detected_targets,
                swapped_faces: Vec::new(),
            });
        }

        let target_embeddings = self.embed_detected_faces(target, &detected_targets, cfg)?;
        let ref_embeddings: Vec<Vec<f32>> = sources
            .iter()
            .map(|s| s.identity.embedding.clone())
            .collect();
        let canvas_w = target.width as f32;
        let target_x_positions: Vec<f32> = detected_targets
            .iter()
            .map(|f| (f.center()[0] / canvas_w).clamp(0.0, 1.0))
            .collect();

        let mut match_report = match_faces_with_embeddings(
            &ref_embeddings,
            &target_embeddings,
            None,
            Some(&target_x_positions),
            &cfg.matcher,
        )?;

        if match_report.matches.is_empty() && cfg.allow_cross_identity_fallback {
            let unconditional = MatcherConfig {
                min_similarity: -1.0,
                spatial_tiebreak_weight: cfg.matcher.spatial_tiebreak_weight,
            };
            match_report = match_faces_with_embeddings(
                &ref_embeddings,
                &target_embeddings,
                None,
                Some(&target_x_positions),
                &unconditional,
            )?;
        }

        if match_report.matches.is_empty() {
            return Ok(FaceSwapOutput {
                image: target.clone(),
                detected_targets,
                match_report,
                swapped_faces: Vec::new(),
            });
        }

        // Composite smaller/background faces first so foreground faces layer cleanly on top.
        let mut ordered = match_report.matches.clone();
        ordered.sort_by(|a, b| {
            let area_a = detected_targets[a.target_index].area();
            let area_b = detected_targets[b.target_index].area();
            area_a
                .total_cmp(&area_b)
                .then_with(|| a.target_index.cmp(&b.target_index))
        });

        let mut canvas = target.clone();
        let mut swapped_faces = Vec::with_capacity(ordered.len());

        for m in ordered {
            let face = &detected_targets[m.target_index];
            let source = &sources[m.ref_index];
            let (fwd, inv) = self.swap_single_face_onto_canvas(
                &mut canvas,
                face,
                source,
                occluder,
                cfg,
            )?;
            swapped_faces.push(SwappedFaceRecord {
                ref_index: m.ref_index,
                target_index: m.target_index,
                track_id: None,
                similarity: m.similarity,
                forward_transform: fwd,
                inverse_transform: inv,
            });
        }

        Ok(FaceSwapOutput {
            image: canvas,
            detected_targets,
            match_report,
            swapped_faces,
        })
    }

    /// Swap a single video frame using a caller-owned [`TemporalFaceTracker`] for streaming video
    /// pipelines.
    ///
    /// Aligns each matched person using their **EMA-smoothed 5-point landmarks** to eliminate
    /// frame-to-frame warp jitter while keeping identities locked across occlusions.
    pub fn swap_video_frame(
        &self,
        frame_index: usize,
        frame: &RgbImage,
        sources: &[SourceIdentity],
        tracker: &mut TemporalFaceTracker,
        occluder: Option<&dyn FaceOccluder>,
        cfg: &FaceSwapConfig,
    ) -> Result<VideoFrameSwapOutput> {
        cfg.validate()?;

        if frame.width == 0 || frame.height == 0 {
            return Err(FaceSwapError::Geometry(format!(
                "video frame[{frame_index}] must be non-empty, got {}x{}",
                frame.width, frame.height
            )));
        }

        let detected = self.detect_filtered_targets(frame, cfg)?;
        let embeddings = self.embed_detected_faces(frame, &detected, cfg)?;
        let ref_ids: Vec<MultiRefIdentity> = sources.iter().map(|s| s.identity.clone()).collect();

        let tracked = tracker.update(&detected, &embeddings, &ref_ids, &cfg.matcher)?;

        let mut work_items: Vec<&TrackedDetection> = tracked
            .iter()
            .filter(|t| t.locked_ref_index.is_some())
            .collect();
        work_items.sort_by(|a, b| {
            a.smoothed_face
                .area()
                .total_cmp(&b.smoothed_face.area())
                .then_with(|| a.detection_index.cmp(&b.detection_index))
        });

        let mut canvas = frame.clone();
        let mut swapped_faces = Vec::with_capacity(work_items.len());
        for td in work_items {
            let Some(ref_idx) = td.locked_ref_index else {
                continue;
            };
            let source = sources.get(ref_idx).ok_or_else(|| {
                FaceSwapError::Config(format!(
                    "video frame[{frame_index}] track {} references out-of-range source index {ref_idx} (sources len {})",
                    td.track_id,
                    sources.len()
                ))
            })?;
            let (fwd, inv) = self.swap_single_face_onto_canvas(
                &mut canvas,
                &td.smoothed_face,
                source,
                occluder,
                cfg,
            )?;
            swapped_faces.push(SwappedFaceRecord {
                ref_index: ref_idx,
                target_index: td.detection_index,
                track_id: Some(td.track_id),
                similarity: td.locked_ref_similarity,
                forward_transform: fwd,
                inverse_transform: inv,
            });
        }

        Ok(VideoFrameSwapOutput {
            frame_index,
            image: canvas,
            tracked_detections: tracked,
            swapped_faces,
        })
    }

    /// Swap a contiguous slice of video frames with automatic temporal landmark smoothing and
    /// identity locking.
    pub fn swap_video_sequence(
        &self,
        frames: &[RgbImage],
        sources: &[SourceIdentity],
        cfg: &FaceSwapConfig,
    ) -> Result<Vec<VideoFrameSwapOutput>> {
        self.swap_video_sequence_with_occluder(frames, sources, None, cfg)
    }

    /// Variant of [`Self::swap_video_sequence`] accepting an optional [`FaceOccluder`].
    pub fn swap_video_sequence_with_occluder(
        &self,
        frames: &[RgbImage],
        sources: &[SourceIdentity],
        occluder: Option<&dyn FaceOccluder>,
        cfg: &FaceSwapConfig,
    ) -> Result<Vec<VideoFrameSwapOutput>> {
        cfg.validate()?;

        let mut tracker = TemporalFaceTracker::new(cfg.temporal.clone())?;
        let mut outputs = Vec::with_capacity(frames.len());
        for (idx, frame) in frames.iter().enumerate() {
            outputs.push(self.swap_video_frame(idx, frame, sources, &mut tracker, occluder, cfg)?);
        }
        Ok(outputs)
    }

    fn detect_filtered_targets(
        &self,
        image: &RgbImage,
        cfg: &FaceSwapConfig,
    ) -> Result<Vec<DetectedFace>> {
        let mut targets = self.detector.detect(image)?;
        targets.retain(|f| {
            f.score >= cfg.min_target_face_score
                && f.width().min(f.height()) >= cfg.min_face_size_px
        });
        targets.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.area().total_cmp(&a.area()))
        });
        targets.truncate(cfg.max_faces_to_swap);
        targets.sort_by(|a, b| a.center()[0].total_cmp(&b.center()[0]));
        Ok(targets)
    }

    fn embed_detected_faces(
        &self,
        image: &RgbImage,
        faces: &[DetectedFace],
        cfg: &FaceSwapConfig,
    ) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(faces.len());
        for face in faces {
            let crop = extract_reference_face_crop(image, face, &cfg.ref_crop)?;
            out.push(self.embedder.embed(&crop.image, &crop.face_in_crop)?);
        }
        Ok(out)
    }

    fn swap_single_face_onto_canvas(
        &self,
        canvas: &mut RgbImage,
        face: &DetectedFace,
        source: &SourceIdentity,
        occluder: Option<&dyn FaceOccluder>,
        cfg: &FaceSwapConfig,
    ) -> Result<(SimilarityTransform, SimilarityTransform)> {
        let crop_size = self.backend.crop_size();
        let template = self.backend.align_template();
        let aligned = warp_face_align(canvas, &face.landmarks, template, crop_size)?;

        let hull_mask = build_landmark_hull_mask(
            crop_size,
            crop_size,
            &aligned.dst_landmarks,
            &cfg.occluder_mask,
        )?;
        let occ_mask = match occluder {
            Some(occ) => Some(occ.predict_mask(&aligned.image)?),
            None => None,
        };
        let final_mask =
            combine_hull_and_occluder_mask(&hull_mask, occ_mask.as_ref(), cfg.occluder_blur_sigma)?;

        let swapped = self.backend.swap_aligned_face(
            &aligned.image,
            &source.identity.embedding,
            &source.canonical_crop,
        )?;
        if swapped.width != crop_size || swapped.height != crop_size {
            return Err(FaceSwapError::Backend(format!(
                "backend '{}' returned {}x{}, expected {}x{}",
                self.backend.name(),
                swapped.width,
                swapped.height,
                crop_size,
                crop_size
            )));
        }

        let color_matched =
            color_match_tile(&swapped, &aligned.image, &final_mask.data, &cfg.composite)?;

        paste_back_warped_face(
            canvas,
            &color_matched,
            &final_mask,
            &aligned.inverse,
            cfg.composite.blend_strength,
        )?;

        Ok((aligned.forward, aligned.inverse))
    }
}
