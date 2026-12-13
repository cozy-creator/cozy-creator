//! Clean, zero-CLI-coupling pure-Rust [`RewardScorer`] trait boundary for both evaluation and
//! future RL / preference-optimization training (`Flow-GRPO`, `MixGRPO`, `DanceGRPO`).
//!
//! Provides:
//! - [`MediaOutput`]: unified image/video rollout payload.
//! - [`ScoreBreakdown`]: normalized `[0.0, 1.0]` scalar reward + named sub-components + notes.
//! - [`RewardScorer`]: `Send + Sync` single-item and rollout-group scoring trait.
//! - [`CompositeRewardScorer`]: weighted multi-objective reward combiner guaranteed to stay in
//!   `[0.0, 1.0]`.
//! - Adapters for all native `cozy-eval` calculators:
//!   [`VlmRewardScorer`], [`ClipImageRewardScorer`], [`ClipTextRewardScorer`],
//!   [`PickScoreRewardScorer`], [`FaceIdRewardScorer`], [`VerbatimCopyPenaltyScorer`],
//!   [`OcrRewardScorer`], [`DpgRewardScorer`], [`GenEvalRewardScorer`], and
//!   [`VideoQualityRewardScorer`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use face_detailer::{FaceDetector, FaceEmbedder};
use serde::{Deserialize, Serialize};
use strassen_media::{RgbImage, decode_image_file_rgb};

use crate::manifest::EvalItem;
use crate::metrics::clip::NativeClipScorer;
use crate::metrics::dinov2::NativeDinov2Scorer;
use crate::metrics::face_id::{FaceIdScorer, FaceIdStatus};
use crate::metrics::ssim::{CopyPasteConfig, compute_copy_paste_report};
use crate::metrics::video::{
    VideoEvalConfig, VideoExtractionOutcome, VideoQualityMetrics, compute_video_frame_metrics,
    evaluate_video_file, extract_video_data,
};
use crate::metrics::vlm_judge::{
    DEFAULT_VLM_MAX_SIDE, VieScoreJudge, VlmBatchItem, VlmBatchMedia, VlmJudgeBackend,
};
use crate::protocols::{grade_dpg_item, grade_geneval_item, grade_ocr_item};
use crate::{EvalError, Result};

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

/// Generated media payload evaluated by a [`RewardScorer`].
#[derive(Debug, Clone)]
pub enum MediaOutput {
    /// Path to a rendered image file (`.png`, `.jpg`, `.webp`, etc.).
    Image(PathBuf),
    /// Rendered video file path along with optional pre-extracted RGB keyframes.
    Video {
        path: PathBuf,
        keyframes: Vec<RgbImage>,
    },
}

impl MediaOutput {
    /// Borrow the underlying media file path.
    pub fn path(&self) -> &Path {
        match self {
            Self::Image(p) => p.as_path(),
            Self::Video { path, .. } => path.as_path(),
        }
    }

    /// Load a representative RGB frame (the decoded image for [`Self::Image`], or the middle
    /// keyframe for [`Self::Video`]).
    pub fn load_primary_rgb(&self) -> Result<RgbImage> {
        match self {
            Self::Image(path) => {
                let (w, h, data) = decode_image_file_rgb(path)?;
                Ok(RgbImage::new(w as usize, h as usize, data)?)
            }
            Self::Video { path, keyframes } => {
                if !keyframes.is_empty() {
                    return Ok(keyframes[keyframes.len() / 2].clone());
                }
                match extract_video_data(path, &VideoEvalConfig::default())? {
                    VideoExtractionOutcome::Extracted(data) if !data.keyframes.is_empty() => {
                        Ok(data.keyframes[data.keyframes.len() / 2].clone())
                    }
                    VideoExtractionOutcome::Extracted(_) => Err(EvalError::Metric(format!(
                        "video `{}` yielded 0 keyframes",
                        path.display()
                    ))),
                    VideoExtractionOutcome::ToolUnavailable(reason) => Err(EvalError::Metric(
                        format!(
                            "cannot decode video `{}` without pre-extracted keyframes ({reason})",
                            path.display()
                        ),
                    )),
                }
            }
        }
    }
}

/// Normalized scalar reward (`[0.0, 1.0]`) plus named component breakdown and diagnostic notes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    /// Normalized scalar reward strictly in `[0.0, 1.0]`.
    pub scalar: f64,
    /// Named sub-component metrics for telemetry, logging, and multi-objective RL diagnostics.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub components: BTreeMap<String, f64>,
    /// Optional concise explanation or judge rationale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

impl ScoreBreakdown {
    /// Construct a [`ScoreBreakdown`], validating that `scalar` and every component are finite and
    /// clamping `scalar` strictly into `[0.0, 1.0]`.
    pub fn checked(
        scalar: f64,
        components: BTreeMap<String, f64>,
        notes: Option<String>,
    ) -> Result<Self> {
        if !scalar.is_finite() {
            return Err(EvalError::Metric(format!(
                "RewardScorer produced non-finite scalar `{scalar}`"
            )));
        }
        for (k, &v) in &components {
            if !v.is_finite() {
                return Err(EvalError::Metric(format!(
                    "RewardScorer produced non-finite component `{k}` = `{v}`"
                )));
            }
        }
        Ok(Self {
            scalar: round4(scalar.clamp(0.0, 1.0)),
            components,
            notes,
        })
    }

    /// Convenience constructor with no extra components or notes.
    pub fn scalar_only(scalar: f64) -> Result<Self> {
        Self::checked(scalar, BTreeMap::new(), None)
    }
}

/// Pure-Rust, zero-CLI-coupling reward scorer boundary usable for both offline benchmark grading
/// and online RL rollout group scoring (`Flow-GRPO` / `MixGRPO` / `DanceGRPO`).
pub trait RewardScorer: Send + Sync {
    /// Stable scorer identifier (e.g. `"vlm"`, `"clip_i"`, `"pickscore"`, `"face_id"`).
    fn name(&self) -> &str;

    /// Score one generated [`MediaOutput`] conditioned on `item` and optional `reference` image.
    fn score(
        &self,
        item: &EvalItem,
        output: &MediaOutput,
        reference: Option<&RgbImage>,
    ) -> Result<ScoreBreakdown>;

    /// Score a rollout group of candidate outputs for the same prompt (e.g. GRPO group advantage
    /// calculation). Default implementation scores sequentially; batch-capable scorers override.
    fn score_group(
        &self,
        item: &EvalItem,
        outputs: &[MediaOutput],
        reference: Option<&RgbImage>,
    ) -> Result<Vec<ScoreBreakdown>> {
        outputs
            .iter()
            .map(|out| self.score(item, out, reference))
            .collect()
    }
}

// ============================================================================
// CompositeRewardScorer (Weighted Multi-Objective Reward Combiner)
// ============================================================================

/// Weighted sum of multiple [`RewardScorer`] instances whose normalized output is guaranteed to
/// remain in `[0.0, 1.0]`.
pub struct CompositeRewardScorer {
    name: String,
    entries: Vec<(f64, Arc<dyn RewardScorer>)>,
}

impl CompositeRewardScorer {
    /// Create an empty composite scorer with a descriptive name (e.g. `"grpo_composite"`).
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            entries: Vec::new(),
        }
    }

    /// Add a weighted [`RewardScorer`]. Rejects non-finite or non-positive (`<= 0.0`) weights.
    pub fn add<S: RewardScorer + 'static>(&mut self, weight: f64, scorer: S) -> Result<&mut Self> {
        self.add_shared(weight, Arc::new(scorer))
    }

    /// Add a shared `Arc<dyn RewardScorer>` with weight `weight > 0.0`.
    pub fn add_shared(
        &mut self,
        weight: f64,
        scorer: Arc<dyn RewardScorer>,
    ) -> Result<&mut Self> {
        if !weight.is_finite() || weight <= 0.0 {
            return Err(EvalError::Config(format!(
                "CompositeRewardScorer weight for `{}` must be finite and > 0.0, got {weight}",
                scorer.name()
            )));
        }
        self.entries.push((weight, scorer));
        Ok(self)
    }

    /// Builder-style variant of [`Self::add`].
    pub fn with_scorer<S: RewardScorer + 'static>(
        mut self,
        weight: f64,
        scorer: S,
    ) -> Result<Self> {
        self.add(weight, scorer)?;
        Ok(self)
    }

    /// Number of constituent scorers.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no constituent scorers have been added.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Sum of configured weights.
    pub fn total_weight(&self) -> f64 {
        self.entries.iter().map(|(w, _)| *w).sum()
    }

    fn combine_breakdowns(&self, per_scorer: &[ScoreBreakdown]) -> Result<ScoreBreakdown> {
        let total_w = self.total_weight();
        if total_w <= 0.0 || !total_w.is_finite() {
            return Err(EvalError::Config(
                "CompositeRewardScorer must contain at least one scorer with positive weight"
                    .into(),
            ));
        }
        let mut weighted_sum = 0.0_f64;
        let mut components = BTreeMap::new();
        let mut note_parts = Vec::new();

        for ((weight, scorer), bd) in self.entries.iter().zip(per_scorer.iter()) {
            if !bd.scalar.is_finite() {
                return Err(EvalError::Metric(format!(
                    "CompositeRewardScorer received non-finite scalar `{}` from `{}`",
                    bd.scalar,
                    scorer.name()
                )));
            }
            let norm_w = *weight / total_w;
            let clamped = bd.scalar.clamp(0.0, 1.0);
            weighted_sum += norm_w * clamped;
            components.insert(scorer.name().to_owned(), clamped);
            for (k, &v) in &bd.components {
                components.insert(format!("{}.{k}", scorer.name()), v);
            }
            if let Some(ref note) = bd.notes
                && !note.is_empty()
            {
                note_parts.push(format!("{}: {note}", scorer.name()));
            }
        }

        let notes = if note_parts.is_empty() {
            None
        } else {
            Some(note_parts.join(" | "))
        };
        ScoreBreakdown::checked(weighted_sum, components, notes)
    }
}

impl RewardScorer for CompositeRewardScorer {
    fn name(&self) -> &str {
        &self.name
    }

    fn score(
        &self,
        item: &EvalItem,
        output: &MediaOutput,
        reference: Option<&RgbImage>,
    ) -> Result<ScoreBreakdown> {
        if self.entries.is_empty() {
            return Err(EvalError::Config(
                "CompositeRewardScorer has no constituent scorers".into(),
            ));
        }
        let mut per_scorer = Vec::with_capacity(self.entries.len());
        for (_, scorer) in &self.entries {
            per_scorer.push(scorer.score(item, output, reference)?);
        }
        self.combine_breakdowns(&per_scorer)
    }

    fn score_group(
        &self,
        item: &EvalItem,
        outputs: &[MediaOutput],
        reference: Option<&RgbImage>,
    ) -> Result<Vec<ScoreBreakdown>> {
        if self.entries.is_empty() {
            return Err(EvalError::Config(
                "CompositeRewardScorer has no constituent scorers".into(),
            ));
        }
        if outputs.is_empty() {
            return Ok(Vec::new());
        }
        // Dispatch each constituent scorer's `score_group` so batch-capable scorers (e.g. VLM)
        // batch across the entire rollout group!
        let mut scorer_groups: Vec<Vec<ScoreBreakdown>> = Vec::with_capacity(self.entries.len());
        for (_, scorer) in &self.entries {
            let group_res = scorer.score_group(item, outputs, reference)?;
            if group_res.len() != outputs.len() {
                return Err(EvalError::Metric(format!(
                    "scorer `{}` returned {} scores for {} rollout outputs",
                    scorer.name(),
                    group_res.len(),
                    outputs.len()
                )));
            }
            scorer_groups.push(group_res);
        }
        let mut combined = Vec::with_capacity(outputs.len());
        for out_idx in 0..outputs.len() {
            let slice: Vec<ScoreBreakdown> = scorer_groups
                .iter()
                .map(|g| g[out_idx].clone())
                .collect();
            combined.push(self.combine_breakdowns(&slice)?);
        }
        Ok(combined)
    }
}

// ============================================================================
// Built-in RewardScorer Adapters
// ============================================================================

/// VLM / VIEScore / UnifiedReward / HPSv3 [`RewardScorer`] adapter.
pub struct VlmRewardScorer<B: VlmJudgeBackend> {
    name: String,
    judge: Arc<VieScoreJudge<B>>,
}

impl<B: VlmJudgeBackend> VlmRewardScorer<B> {
    pub fn new(judge: Arc<VieScoreJudge<B>>) -> Self {
        let name = format!("vlm_{}", judge.preset().as_str());
        Self { name, judge }
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }
}

impl<B: VlmJudgeBackend> RewardScorer for VlmRewardScorer<B> {
    fn name(&self) -> &str {
        &self.name
    }

    fn score(
        &self,
        item: &EvalItem,
        output: &MediaOutput,
        reference: Option<&RgbImage>,
    ) -> Result<ScoreBreakdown> {
        let group = self.score_group(item, std::slice::from_ref(output), reference)?;
        group
            .into_iter()
            .next()
            .ok_or_else(|| EvalError::Judge("VLM reward scorer returned empty batch".into()))
    }

    fn score_group(
        &self,
        item: &EvalItem,
        outputs: &[MediaOutput],
        reference: Option<&RgbImage>,
    ) -> Result<Vec<ScoreBreakdown>> {
        if outputs.is_empty() {
            return Ok(Vec::new());
        }
        // Materialize decoded images up front for Image variants.
        enum OwnedMedia {
            Image(RgbImage),
            VideoFrames(Vec<RgbImage>),
            VideoFile(PathBuf),
        }
        let mut owned = Vec::with_capacity(outputs.len());
        for out in outputs {
            match out {
                MediaOutput::Image(path) => {
                    let (w, h, data) = decode_image_file_rgb(path)?;
                    owned.push(OwnedMedia::Image(RgbImage::new(w as usize, h as usize, data)?));
                }
                MediaOutput::Video { path, keyframes } => {
                    if self.judge.supports_native_video() && path.is_file() {
                        owned.push(OwnedMedia::VideoFile(path.clone()));
                    } else if !keyframes.is_empty() {
                        owned.push(OwnedMedia::VideoFrames(keyframes.clone()));
                    } else {
                        owned.push(OwnedMedia::VideoFile(path.clone()));
                    }
                }
            }
        }
        let batch_items: Vec<VlmBatchItem<'_>> = owned
            .iter()
            .map(|m| VlmBatchItem {
                item,
                media: match m {
                    OwnedMedia::Image(img) => VlmBatchMedia::Image(img),
                    OwnedMedia::VideoFrames(frames) => VlmBatchMedia::VideoFrames(frames),
                    OwnedMedia::VideoFile(p) => VlmBatchMedia::VideoFile(p),
                },
                reference,
            })
            .collect();
        let results = self.judge.judge_batch_results_with_components(&batch_items)?;
        let mut breakdowns = Vec::with_capacity(results.len());
        for res in results {
            let (vie, mut extra) = res?;
            extra.insert("sc".to_owned(), vie.sc);
            extra.insert("pq".to_owned(), vie.pq);
            extra.insert("overall".to_owned(), vie.overall);
            extra.insert(
                "copy_paste_detected".to_owned(),
                if vie.copy_paste_detected { 1.0 } else { 0.0 },
            );
            let scalar = (vie.overall / 10.0).clamp(0.0, 1.0);
            let notes = (!vie.rationale.is_empty()).then_some(vie.rationale);
            breakdowns.push(ScoreBreakdown::checked(scalar, extra, notes)?);
        }
        Ok(breakdowns)
    }
}

/// Native Strassen DINOv2 (DINOv2-I subject consistency + video temporal consistency)
/// [`RewardScorer`] adapter sharing an [`Arc<NativeDinov2Scorer>`].
pub struct Dinov2RewardScorer {
    scorer: Arc<NativeDinov2Scorer>,
}

impl Dinov2RewardScorer {
    pub fn new(scorer: Arc<NativeDinov2Scorer>) -> Self {
        Self { scorer }
    }
}

impl RewardScorer for Dinov2RewardScorer {
    fn name(&self) -> &str {
        self.scorer.name()
    }

    fn score(
        &self,
        item: &EvalItem,
        output: &MediaOutput,
        reference: Option<&RgbImage>,
    ) -> Result<ScoreBreakdown> {
        self.scorer.score(item, output, reference)
    }
}

/// Native Strassen CLIP-I (reference-to-output image similarity) [`RewardScorer`] adapter.
pub struct ClipImageRewardScorer {
    scorer: Arc<NativeClipScorer>,
}

impl ClipImageRewardScorer {
    pub fn new(scorer: Arc<NativeClipScorer>) -> Self {
        Self { scorer }
    }
}

impl RewardScorer for ClipImageRewardScorer {
    fn name(&self) -> &str {
        "clip_i"
    }

    fn score(
        &self,
        _item: &EvalItem,
        output: &MediaOutput,
        reference: Option<&RgbImage>,
    ) -> Result<ScoreBreakdown> {
        let Some(ref_img) = reference else {
            return ScoreBreakdown::checked(
                0.0,
                BTreeMap::new(),
                Some("no reference image provided for CLIP-I".to_owned()),
            );
        };
        let out_img = output.load_primary_rgb()?;
        let cos = self.scorer.clip_image_similarity(ref_img, &out_img)?;
        let scalar = ((cos.clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0);
        let mut comps = BTreeMap::new();
        comps.insert("clip_i_cosine".to_owned(), cos);
        ScoreBreakdown::checked(scalar, comps, None)
    }
}

/// Native Strassen CLIP-T (prompt-to-image alignment) [`RewardScorer`] adapter.
pub struct ClipTextRewardScorer {
    scorer: Arc<NativeClipScorer>,
}

impl ClipTextRewardScorer {
    pub fn new(scorer: Arc<NativeClipScorer>) -> Self {
        Self { scorer }
    }
}

impl RewardScorer for ClipTextRewardScorer {
    fn name(&self) -> &str {
        "clip_t"
    }

    fn score(
        &self,
        item: &EvalItem,
        output: &MediaOutput,
        _reference: Option<&RgbImage>,
    ) -> Result<ScoreBreakdown> {
        let out_img = output.load_primary_rgb()?;
        let cos = self
            .scorer
            .clip_text_similarity(item.effective_prompt_plain(), &out_img)?;
        let scalar = ((cos.clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0);
        let mut comps = BTreeMap::new();
        comps.insert("clip_t_cosine".to_owned(), cos);
        ScoreBreakdown::checked(scalar, comps, None)
    }
}

/// Native Strassen `PickScore_v1` human-preference [`RewardScorer`] adapter.
///
/// Normalizes raw `PickScore` (`logit_scale * cosine`, typically `15..26`) smoothly into `[0, 1]`
/// via `(raw / norm_ceiling).clamp(0.0, 1.0)` (default `norm_ceiling = 30.0`), while preserving
/// the exact raw `pick_score` in `components`.
pub struct PickScoreRewardScorer {
    scorer: Arc<NativeClipScorer>,
    norm_ceiling: f64,
}

impl PickScoreRewardScorer {
    pub fn new(scorer: Arc<NativeClipScorer>) -> Self {
        Self {
            scorer,
            norm_ceiling: 30.0,
        }
    }

    pub fn with_norm_ceiling(mut self, ceiling: f64) -> Result<Self> {
        if !ceiling.is_finite() || ceiling <= 0.0 {
            return Err(EvalError::Config(format!(
                "PickScore norm_ceiling must be finite and > 0.0, got {ceiling}"
            )));
        }
        self.norm_ceiling = ceiling;
        Ok(self)
    }
}

impl RewardScorer for PickScoreRewardScorer {
    fn name(&self) -> &str {
        "pickscore"
    }

    fn score(
        &self,
        item: &EvalItem,
        output: &MediaOutput,
        _reference: Option<&RgbImage>,
    ) -> Result<ScoreBreakdown> {
        let out_img = output.load_primary_rgb()?;
        let raw = self
            .scorer
            .pick_score(item.effective_prompt_plain(), &out_img)?;
        let scalar = (raw / self.norm_ceiling).clamp(0.0, 1.0);
        let mut comps = BTreeMap::new();
        comps.insert("pick_score".to_owned(), raw);
        comps.insert("logit_scale".to_owned(), self.scorer.logit_scale());
        ScoreBreakdown::checked(scalar, comps, None)
    }
}

/// Native Strassen FaceID (YuNet + 5-point Umeyama + ArcFace) [`RewardScorer`] adapter.
pub struct FaceIdRewardScorer<D: FaceDetector, E: FaceEmbedder> {
    scorer: Arc<FaceIdScorer<D, E>>,
}

impl<D: FaceDetector, E: FaceEmbedder> FaceIdRewardScorer<D, E> {
    pub fn new(scorer: Arc<FaceIdScorer<D, E>>) -> Self {
        Self { scorer }
    }
}

impl<D: FaceDetector + Send + Sync, E: FaceEmbedder + Send + Sync> RewardScorer
    for FaceIdRewardScorer<D, E>
{
    fn name(&self) -> &str {
        "face_id"
    }

    fn score(
        &self,
        _item: &EvalItem,
        output: &MediaOutput,
        reference: Option<&RgbImage>,
    ) -> Result<ScoreBreakdown> {
        let Some(ref_img) = reference else {
            return ScoreBreakdown::checked(
                0.0,
                BTreeMap::new(),
                Some("no reference image provided for FaceID".to_owned()),
            );
        };
        let out_img = output.load_primary_rgb()?;
        let fid = self.scorer.score_pair(ref_img, &out_img);
        let mut comps = BTreeMap::new();
        comps.insert("ref_faces".to_owned(), fid.ref_faces_detected as f64);
        comps.insert("out_faces".to_owned(), fid.out_faces_detected as f64);
        let (scalar, notes) = match (&fid.status, fid.similarity) {
            (FaceIdStatus::Scored, Some(sim)) => {
                comps.insert("cosine_similarity".to_owned(), sim);
                (sim.clamp(0.0, 1.0), None)
            }
            (FaceIdStatus::MissingFaceInOutput, _) => {
                (0.0, Some("missing face in output".to_owned()))
            }
            (FaceIdStatus::MissingFaceInRef, _) => {
                (0.0, Some("missing face in reference".to_owned()))
            }
            (FaceIdStatus::Error(e), _) => (0.0, Some(format!("face_id error: {e}"))),
            (_, None) => (0.0, None),
        };
        ScoreBreakdown::checked(scalar, comps, notes)
    }
}

/// Verbatim-copy / ignored-edit anti-reward-hacking penalty [`RewardScorer`].
///
/// Returns `1.0` when the output is NOT a verbatim copy of the input reference (or when no
/// reference image is present), and `0.0` when [`compute_copy_paste_report`] flags
/// `verbatim_copy_suspected`.
pub struct VerbatimCopyPenaltyScorer {
    config: CopyPasteConfig,
}

impl VerbatimCopyPenaltyScorer {
    pub fn new(config: CopyPasteConfig) -> Self {
        Self { config }
    }
}

impl Default for VerbatimCopyPenaltyScorer {
    fn default() -> Self {
        Self::new(CopyPasteConfig::default())
    }
}

impl RewardScorer for VerbatimCopyPenaltyScorer {
    fn name(&self) -> &str {
        "verbatim_copy_guard"
    }

    fn score(
        &self,
        item: &EvalItem,
        output: &MediaOutput,
        reference: Option<&RgbImage>,
    ) -> Result<ScoreBreakdown> {
        let Some(ref_img) = reference else {
            return ScoreBreakdown::checked(
                1.0,
                BTreeMap::new(),
                Some("no reference image; copy penalty not applicable".to_owned()),
            );
        };
        let out_img = output.load_primary_rgb()?;
        let report = compute_copy_paste_report(
            ref_img,
            &out_img,
            item.track,
            item.expect_scene_change,
            &self.config,
        )?;
        let mut comps = BTreeMap::new();
        comps.insert("ssim_luma".to_owned(), report.ssim_luma);
        comps.insert("norm_l1".to_owned(), report.norm_l1);
        comps.insert("edge_diff".to_owned(), report.edge_diff);
        comps.insert(
            "verbatim_copy_suspected".to_owned(),
            if report.verbatim_copy_suspected {
                1.0
            } else {
                0.0
            },
        );
        let scalar = if report.verbatim_copy_suspected {
            0.0
        } else {
            1.0
        };
        ScoreBreakdown::checked(scalar, comps, report.reason)
    }
}

/// OCR exact-text accuracy [`RewardScorer`] adapter.
pub struct OcrRewardScorer<B: VlmJudgeBackend> {
    backend: Arc<B>,
    allow_prompt_extraction: bool,
    max_side: usize,
}

impl<B: VlmJudgeBackend> OcrRewardScorer<B> {
    pub fn new(backend: Arc<B>) -> Self {
        Self {
            backend,
            allow_prompt_extraction: true,
            max_side: DEFAULT_VLM_MAX_SIDE,
        }
    }

    pub fn with_allow_prompt_extraction(mut self, allow: bool) -> Self {
        self.allow_prompt_extraction = allow;
        self
    }

    pub fn with_max_side(mut self, max_side: usize) -> Self {
        self.max_side = max_side;
        self
    }
}

impl<B: VlmJudgeBackend> RewardScorer for OcrRewardScorer<B> {
    fn name(&self) -> &str {
        "ocr_exact_text"
    }

    fn score(
        &self,
        item: &EvalItem,
        output: &MediaOutput,
        _reference: Option<&RgbImage>,
    ) -> Result<ScoreBreakdown> {
        let out_img = output.load_primary_rgb()?;
        let Some(res) = grade_ocr_item(
            self.backend.as_ref(),
            item,
            &out_img,
            self.allow_prompt_extraction,
            self.max_side,
        )?
        else {
            return ScoreBreakdown::checked(
                1.0,
                BTreeMap::new(),
                Some("no expected text targets for item".to_owned()),
            );
        };
        let mut comps = BTreeMap::new();
        comps.insert(
            "normalized_levenshtein".to_owned(),
            res.normalized_levenshtein,
        );
        comps.insert("exact_match_accuracy".to_owned(), res.exact_match_accuracy);
        comps.insert("word_accuracy".to_owned(), res.word_accuracy);
        let scalar = (0.5 * res.normalized_levenshtein + 0.5 * res.exact_match_accuracy)
            .clamp(0.0, 1.0);
        ScoreBreakdown::checked(
            scalar,
            comps,
            Some(format!("extracted=\"{}\"", res.extracted_text)),
        )
    }
}

/// DPG-Bench VQA dependency-graph [`RewardScorer`] adapter.
pub struct DpgRewardScorer<B: VlmJudgeBackend> {
    backend: Arc<B>,
    max_side: usize,
}

impl<B: VlmJudgeBackend> DpgRewardScorer<B> {
    pub fn new(backend: Arc<B>) -> Self {
        Self {
            backend,
            max_side: DEFAULT_VLM_MAX_SIDE,
        }
    }

    pub fn with_max_side(mut self, max_side: usize) -> Self {
        self.max_side = max_side;
        self
    }
}

impl<B: VlmJudgeBackend> RewardScorer for DpgRewardScorer<B> {
    fn name(&self) -> &str {
        "dpg_vqa_graph"
    }

    fn score(
        &self,
        item: &EvalItem,
        output: &MediaOutput,
        _reference: Option<&RgbImage>,
    ) -> Result<ScoreBreakdown> {
        let out_img = output.load_primary_rgb()?;
        let Some(res) = grade_dpg_item(self.backend.as_ref(), item, &out_img, self.max_side)?
        else {
            return ScoreBreakdown::checked(
                0.0,
                BTreeMap::new(),
                Some("item has no DPG/VQA questions".to_owned()),
            );
        };
        let mut comps = BTreeMap::new();
        comps.insert("item_score".to_owned(), res.item_score);
        comps.insert("raw_yes_rate".to_owned(), res.raw_yes_rate);
        comps.insert("nodes_total".to_owned(), res.nodes_total as f64);
        comps.insert(
            "nodes_zeroed_by_parent".to_owned(),
            res.nodes_zeroed_by_parent as f64,
        );
        ScoreBreakdown::checked(res.item_score, comps, None)
    }
}

/// GenEval structured constraint strict-AND [`RewardScorer`] adapter.
pub struct GenEvalRewardScorer<B: VlmJudgeBackend> {
    backend: Arc<B>,
    max_side: usize,
}

impl<B: VlmJudgeBackend> GenEvalRewardScorer<B> {
    pub fn new(backend: Arc<B>) -> Self {
        Self {
            backend,
            max_side: DEFAULT_VLM_MAX_SIDE,
        }
    }

    pub fn with_max_side(mut self, max_side: usize) -> Self {
        self.max_side = max_side;
        self
    }
}

impl<B: VlmJudgeBackend> RewardScorer for GenEvalRewardScorer<B> {
    fn name(&self) -> &str {
        "geneval_constraints"
    }

    fn score(
        &self,
        item: &EvalItem,
        output: &MediaOutput,
        _reference: Option<&RgbImage>,
    ) -> Result<ScoreBreakdown> {
        let out_img = output.load_primary_rgb()?;
        let Some(res) = grade_geneval_item(self.backend.as_ref(), item, &out_img, self.max_side)?
        else {
            return ScoreBreakdown::checked(
                0.0,
                BTreeMap::new(),
                Some("item has no GenEval constraints".to_owned()),
            );
        };
        let mut comps = BTreeMap::new();
        comps.insert("strict_pass".to_owned(), res.item_score);
        comps.insert("constraint_pass_rate".to_owned(), res.constraint_pass_rate);
        comps.insert("constraints_total".to_owned(), res.constraints.len() as f64);
        ScoreBreakdown::checked(res.item_score, comps, None)
    }
}

/// Pure-Rust video temporal & audio quality [`RewardScorer`] adapter.
pub struct VideoQualityRewardScorer {
    config: VideoEvalConfig,
}

impl VideoQualityRewardScorer {
    pub fn new(config: VideoEvalConfig) -> Self {
        Self { config }
    }

    fn score_metrics(metrics: &VideoQualityMetrics) -> Result<ScoreBreakdown> {
        let mut comps = BTreeMap::new();
        let t_ssim = metrics.mean_temporal_ssim.clamp(0.0, 1.0);
        let anti_flicker = (1.0 - metrics.temporal_flicker * 4.0).clamp(0.0, 1.0);
        let non_blank = (1.0 - metrics.blank_frame_ratio).clamp(0.0, 1.0);
        let non_frozen = (1.0 - metrics.frozen_frame_ratio).clamp(0.0, 1.0);
        let subj = metrics.subject_consistency.clamp(0.0, 1.0);

        comps.insert("temporal_ssim".to_owned(), metrics.mean_temporal_ssim);
        comps.insert("temporal_flicker".to_owned(), metrics.temporal_flicker);
        comps.insert("motion_energy".to_owned(), metrics.motion_energy);
        comps.insert("blank_frame_ratio".to_owned(), metrics.blank_frame_ratio);
        comps.insert("frozen_frame_ratio".to_owned(), metrics.frozen_frame_ratio);
        comps.insert("subject_consistency".to_owned(), metrics.subject_consistency);

        let mut parts = vec![t_ssim, anti_flicker, non_blank, non_frozen, subj];

        if let Some(ref aud) = metrics.audio
            && aud.has_audio
        {
            if let Some(clip) = aud.clipping_ratio {
                comps.insert("audio_clipping_ratio".to_owned(), clip);
                parts.push((1.0 - clip * 10.0).clamp(0.0, 1.0));
            }
            if let Some(sil) = aud.silence_ratio {
                comps.insert("audio_silence_ratio".to_owned(), sil);
                parts.push((1.0 - sil).clamp(0.0, 1.0));
            }
            if let Some(delta) = aud.av_duration_delta_s {
                comps.insert("av_duration_delta_s".to_owned(), delta);
                parts.push((1.0 - delta.abs()).clamp(0.0, 1.0));
            }
        }

        let scalar = (parts.iter().sum::<f64>() / (parts.len() as f64)).clamp(0.0, 1.0);
        ScoreBreakdown::checked(scalar, comps, None)
    }
}

impl Default for VideoQualityRewardScorer {
    fn default() -> Self {
        Self::new(VideoEvalConfig::default())
    }
}

impl RewardScorer for VideoQualityRewardScorer {
    fn name(&self) -> &str {
        "video_quality"
    }

    fn score(
        &self,
        _item: &EvalItem,
        output: &MediaOutput,
        _reference: Option<&RgbImage>,
    ) -> Result<ScoreBreakdown> {
        match output {
            MediaOutput::Image(_) => ScoreBreakdown::checked(
                0.0,
                BTreeMap::new(),
                Some("VideoQualityRewardScorer requires MediaOutput::Video".to_owned()),
            ),
            MediaOutput::Video { path, keyframes } => {
                if path.is_file()
                    && let Some((vmetrics, _)) = evaluate_video_file(path, &self.config)?
                {
                    return Self::score_metrics(&vmetrics);
                }
                if !keyframes.is_empty() {
                    let vmetrics =
                        compute_video_frame_metrics(keyframes, None, None, &self.config)?;
                    return Self::score_metrics(&vmetrics);
                }
                Err(EvalError::Metric(format!(
                    "cannot evaluate video quality for `{}` (no keyframes and ffmpeg extraction unavailable)",
                    path.display()
                )))
            }
        }
    }
}
