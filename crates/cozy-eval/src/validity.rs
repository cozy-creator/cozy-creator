//! Protocol stamping, lane validity enforcement, population statistics, null controls,
//! hard failure flags, baseline-vs-candidate regression diffing, and multi-checkpoint
//! fine-tuning/training trajectory analysis.

use std::collections::{BTreeMap, BTreeSet};

use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::manifest::{ChangeKind, EvalLane, EvalTrack};
use crate::metrics::face_id::{FaceIdScore, FaceIdStatus};
use crate::metrics::similarity::PairwiseDiversityReport;
use crate::metrics::ssim::{CopyPasteReport, ImageSignalStats};
use crate::metrics::video::VideoQualityMetrics;
use crate::metrics::video::motion::{MotionCheck, Observation};
use crate::metrics::vlm_judge::VieScore;
use crate::protocols::{DpgItemResult, GenEvalItemResult, OcrItemResult};
use crate::{EvalError, Result};

/// Schema version for evaluation reports and protocols.
pub const REPORT_SCHEMA_VERSION: u32 = 1;

/// Minimum VLM Semantic Consistency (`SC`) required for an Edit/Ref item to count toward gated
/// preservation and identity aggregates (`Edit SSIM`, `PSNR`, `CLIP-I`, `DINOv2-I`, `Subject Sim`,
/// `ArcFace` / `FaceID`).
pub const PRESERVATION_GATE_MIN_VLM_SC: f64 = 8.0;

/// Maximum fraction of degenerate/blank keyframes tolerated before flagging a video clip as
/// [`FailureFlag::DegenerateOutput`] (`0.20` allows a single-frame 1/8 black fade-in/out while
/// rejecting clips that are substantially blank).
pub const MAX_BLANK_FRAME_RATIO: f64 = 0.20;

/// Required audio must be audible for at least this long; a click on a silent track fails.
pub const MIN_AUDIBLE_REQUIRED_AUDIO_S: f64 = 0.25;

/// Return `true` when an evaluated item passes the success gate (`VLM SC >= 8.0 && !vlm_cp`)
/// required for preservation/identity aggregation so ignored no-op edits and copy-pastes cannot
/// inflate `Edit SSIM`, non-paired-parity `PSNR`, `CLIP-I`, `DINOv2-I`, `Subject Sim`, or `FaceID`.
///
/// When no VLM judge ran on the cohort (`any_vlm_judged == false`), unjudged items (`vlm == None`)
/// remain eligible so offline / paired-parity / `--skip-judge` runs continue to summarize raw
/// structural metrics.
pub fn passes_preservation_gate(vlm: Option<&VieScore>, any_vlm_judged: bool) -> bool {
    match vlm {
        Some(v) => v.sc >= PRESERVATION_GATE_MIN_VLM_SC && !v.copy_paste_detected,
        None => !any_vlm_judged,
    }
}

/// Immutable protocol stamp attached to every evaluation report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalProtocol {
    #[serde(default = "default_report_schema")]
    pub schema_version: u32,
    pub suite_name: String,
    pub eval_lane: EvalLane,
    #[serde(default)]
    pub changes: Vec<ChangeKind>,
    pub git_sha: String,
    pub runtime_version: String,
    pub machine: String,
    pub gpu_model: String,
    pub execution_lane: String,
    pub seed: u64,
    pub timestamp_utc: String,
    pub same_pod: bool,
    /// Equal, concrete producer identities are required for paired qualification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_machine: Option<String>,
    /// Digest of the selected suite items, effective seeds and baseline media bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_source: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub vlm_judge: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub vlm_preset: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub face_id_backend: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub clip_backend: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub dinov2_backend: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metric_impls: BTreeMap<String, String>,
}

fn default_report_schema() -> u32 {
    REPORT_SCHEMA_VERSION
}

impl EvalProtocol {
    /// Construct a new protocol stamp with current UTC timestamp and crate version.
    pub fn new(
        suite_name: impl Into<String>,
        eval_lane: EvalLane,
        changes: Vec<ChangeKind>,
        seed: u64,
    ) -> Self {
        Self {
            schema_version: REPORT_SCHEMA_VERSION,
            suite_name: suite_name.into(),
            eval_lane,
            changes,
            git_sha: "unknown".to_owned(),
            runtime_version: env!("CARGO_PKG_VERSION").to_owned(),
            machine: "local".to_owned(),
            gpu_model: "unknown".to_owned(),
            execution_lane: "default".to_owned(),
            seed,
            timestamp_utc: Timestamp::now().to_string(),
            same_pod: false,
            baseline_machine: None,
            paired_source: None,
            vlm_judge: "disabled".to_owned(),
            vlm_preset: String::new(),
            face_id_backend: "disabled".to_owned(),
            clip_backend: "disabled".to_owned(),
            dinov2_backend: String::new(),
            metric_impls: BTreeMap::new(),
        }
    }

    /// Stamp the two explicit render locations. A routing selector is not a machine.
    pub fn declare_pair(&mut self, candidate: String, baseline: String) -> Result<()> {
        validate_lane_for_changes(self.eval_lane, &self.changes)?;
        if !concrete_machine(&candidate) || !concrete_machine(&baseline) {
            return Err(EvalError::Config(
                "paired-parity requires explicit --machine and --baseline-machine render identities".into(),
            ));
        }
        self.same_pod = baseline == candidate;
        self.machine = candidate;
        self.baseline_machine = Some(baseline);
        Ok(())
    }

    fn has_paired_provenance(&self) -> bool {
        self.same_pod
            && concrete_machine(&self.machine)
            && self.baseline_machine.as_ref() == Some(&self.machine)
            && self.paired_source.as_ref().is_some_and(|h| !h.is_empty())
            && validate_lane_for_changes(self.eval_lane, &self.changes).is_ok()
    }

    /// Compute a deterministic RFC 8785 canonical JSON SHA-256 digest (`sha256:<hex>`).
    pub fn canonical_digest(&self) -> Result<String> {
        let canonical = serde_json_canonicalizer::to_vec(self)?;
        Ok(format!(
            "sha256:{}",
            hex::encode(Sha256::digest(&canonical))
        ))
    }
}

fn concrete_machine(id: &str) -> bool {
    id == id.trim()
        && !matches!(
            id.to_ascii_lowercase().as_str(),
            "" | "any" | "unknown" | "new"
        )
        && !id.starts_with("new:")
}

/// Enforce the core trajectory-validity invariant: `EvalLane::PairedParity` is ONLY valid when
/// every declared [`ChangeKind`] is post-latent (`ChangeKind::PostLatent`).
///
/// Trying to run pixel-wise parity on weight/activation quantization, attention swaps, LoRAs,
/// fine-tunes, or new weights returns [`EvalError::LaneViolation`].
pub fn validate_lane_for_changes(lane: EvalLane, changes: &[ChangeKind]) -> Result<()> {
    if lane == EvalLane::PairedParity {
        if changes.is_empty() {
            return Err(EvalError::Config(
                "paired-parity requires the actual --change (only post-latent is eligible)".into(),
            ));
        }
        let perturbing: Vec<ChangeKind> = changes
            .iter()
            .copied()
            .filter(|c| c.is_trajectory_perturbing())
            .collect();
        if !perturbing.is_empty() {
            return Err(EvalError::LaneViolation {
                lane,
                metric: "paired_parity".to_owned(),
                reason: format!(
                    "trajectory-perturbing change(s) {perturbing:?} produce a different take of \
                     the prompt; use `quality-benchmark` or `training-trajectory` instead"
                ),
            });
        }
    }
    Ok(())
}

/// Hard failure flags raised per evaluated item or model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureFlag {
    /// Output collapsed to copying the input reference image instead of following the prompt.
    VerbatimCopy,
    /// Human portrait prompt produced an image with no detectable face.
    MissingFace,
    /// Detected face cosine similarity fell below the configured minimum threshold.
    LowIdentity,
    /// VIEScore Semantic Consistency (`SC`) fell below the configured floor.
    LowAdherence,
    /// Model failed to render, timed out, or produced no valid output image.
    RenderError,
    /// Output is blank/constant/near-zero contrast (NO SIGNAL).
    DegenerateOutput,
    /// Video clip is frozen / static across sampled keyframes.
    FrozenVideo,
    /// The manifest requires audio, but inspection found no audio stream.
    MissingRequiredAudio,
    /// Every measured window is silent and covers the required stream.
    SilentRequiredAudio,
    /// Missing measurements or truncated silent samples do not establish absence.
    AudioEvidenceUnavailable,
    /// Audio could not be inspected or yielded no usable measurements.
    AudioInspectionError,
    /// Measured movement is opposite, perpendicular or stationary.
    WrongMotionDirection,
    /// Required direction could not be established.
    MotionEvidenceUnavailable,
    /// VLM judge failed or returned an unparseable response for this item.
    JudgeError,
    /// Population outputs collapsed into near-identical structure/color across prompts.
    ModeCollapse,
}

/// Complete per-item evaluation record combining run status, signal stats, copy-paste, FaceID,
/// semantic similarity, VIEScore, and hard failure flags.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ItemEvalScore {
    pub model: String,
    pub track: EvalTrack,
    pub item_id: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub is_human: bool,
    #[serde(default)]
    pub expect_scene_change: bool,
    #[serde(default)]
    pub expect_audio: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion: Option<MotionCheck>,
    /// `"ok"`, `"missing"`, `"failed"`, `"timeout"`, etc.
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_image: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_video: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_image: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal: Option<ImageSignalStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video: Option<VideoQualityMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy_paste: Option<CopyPasteReport>,
    /// Candidate-output vs. baseline-output pixel parity report (populated only in `paired-parity`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_parity: Option<CopyPasteReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_id: Option<FaceIdScore>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vlm: Option<VieScore>,
    /// Recorded error when the VLM judge failed or produced an unparseable reply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vlm_error: Option<String>,
    /// Recorded structured errors when protocol VLM graders (`dpg`, `ocr`, `geneval`) failed.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub protocol_errors: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_sim: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_text_sim: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_i_sim: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dinov2_i: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dinov2_subject_consistency: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dpg: Option<DpgItemResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ocr: Option<OcrItemResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geneval: Option<GenEvalItemResult>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_metrics: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failure_flags: Vec<FailureFlag>,
}

impl ItemEvalScore {
    fn eligible_for_preservation(&self, any_vlm_judged: bool) -> bool {
        !self.failure_flags.contains(&FailureFlag::VerbatimCopy)
            && passes_preservation_gate(self.vlm.as_ref(), any_vlm_judged)
    }

    /// Populate deterministic hard failure flags from the item's measured signals and thresholds.
    pub fn compute_failure_flags(&mut self, thresholds: &GateThresholds) {
        let mut flags = BTreeSet::new();
        if self.status != "ok" {
            flags.insert(FailureFlag::RenderError);
        }
        let is_degenerate = if let Some(ref v) = self.video {
            v.blank_frame_ratio >= MAX_BLANK_FRAME_RATIO
        } else {
            self.signal.as_ref().is_some_and(|s| s.is_degenerate)
        };
        if is_degenerate {
            flags.insert(FailureFlag::DegenerateOutput);
        }
        if let Some(check) = &self.motion {
            match check.observation {
                Observation::Measured { observed } if observed == check.required => {}
                Observation::Measured { .. } | Observation::Stationary => {
                    flags.insert(FailureFlag::WrongMotionDirection);
                }
                _ => {
                    flags.insert(FailureFlag::MotionEvidenceUnavailable);
                }
            }
        }
        if self.expect_audio && self.track == EvalTrack::VideoGeneration {
            if matches!(self.status.as_str(), "video_uninspectable" | "decode_error") {
                flags.insert(FailureFlag::AudioInspectionError);
            } else if self.status == "ok" {
                let audio = self.video.as_ref().and_then(|v| v.audio.as_ref());
                match audio {
                    None => {
                        flags.insert(FailureFlag::AudioEvidenceUnavailable);
                    }
                    Some(a) if !a.has_audio => {
                        flags.insert(FailureFlag::MissingRequiredAudio);
                    }
                    Some(a) => {
                        match a.silence_ratio {
                            Some(ratio) if (0.0..1.0).contains(&ratio) => {
                                match a.audio_duration_s {
                                    Some(d) if (1.0 - ratio) * d >= MIN_AUDIBLE_REQUIRED_AUDIO_S => {}
                                    Some(_) => {
                                        flags.insert(FailureFlag::SilentRequiredAudio);
                                    }
                                    None => {
                                        flags.insert(FailureFlag::AudioEvidenceUnavailable);
                                    }
                                }
                            }
                            Some(1.0) => {
                                // The decoder bounds audio length. Silent samples prove
                                // absence of audible sound only for the covered interval.
                                let covered = a
                                    .max_silence_run_s
                                    .zip(a.audio_duration_s)
                                    .is_some_and(|(run, duration)| duration > 0.0 && run >= duration);
                                flags.insert(if covered {
                                    FailureFlag::SilentRequiredAudio
                                } else {
                                    FailureFlag::AudioEvidenceUnavailable
                                });
                            }
                            _ => {
                                flags.insert(FailureFlag::AudioInspectionError);
                            }
                        }
                    }
                }
            }
        }
        if let Some(ref v) = self.video
            && v.frame_count >= 2
            && v.frozen_frame_ratio >= thresholds.max_frozen_frame_ratio
        {
            flags.insert(FailureFlag::FrozenVideo);
        }
        if self.vlm_error.is_some() || !self.protocol_errors.is_empty() {
            flags.insert(FailureFlag::JudgeError);
        }
        let cp_vlm = self.vlm.as_ref().is_some_and(|v| v.copy_paste_detected);
        if cp_vlm || self.extra_metrics.get("verbatim_input_copy") == Some(&1.0) {
            flags.insert(FailureFlag::VerbatimCopy);
        }
        if self.is_human
            && let Some(ref fid) = self.face_id
        {
            if matches!(fid.status, FaceIdStatus::Error(_)) {
                flags.insert(FailureFlag::JudgeError);
            }
            if fid.status == FaceIdStatus::MissingFaceInOutput {
                flags.insert(FailureFlag::MissingFace);
            }
            if let Some(sim) = fid.similarity
                && sim < thresholds.min_face_id
            {
                flags.insert(FailureFlag::LowIdentity);
            }
        }
        if let Some(ref vlm) = self.vlm
            && vlm.sc < thresholds.min_vlm_sc
        {
            flags.insert(FailureFlag::LowAdherence);
        }
        self.failure_flags = flags.into_iter().collect();
    }

    /// Returns `true` if the item rendered successfully and carries zero hard failure flags.
    pub fn passed(&self) -> bool {
        self.status == "ok" && self.failure_flags.is_empty()
    }
}

/// Population distribution summary statistics (mean, median, p10, p90, min, max).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricStats {
    pub count: usize,
    pub mean: f64,
    pub median: f64,
    pub p10: f64,
    pub p90: f64,
    pub min: f64,
    pub max: f64,
}

impl MetricStats {
    /// Compute robust summary statistics over finite values; returns `None` if empty.
    pub fn from_values(values: &[f64]) -> Option<Self> {
        let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.is_empty() {
            return None;
        }
        sorted.sort_by(f64::total_cmp);
        let count = sorted.len();
        let mean = sorted.iter().sum::<f64>() / (count as f64);
        let median = percentile_sorted(&sorted, 0.50);
        let p10 = percentile_sorted(&sorted, 0.10);
        let p90 = percentile_sorted(&sorted, 0.90);
        let min = sorted[0];
        let max = sorted[count - 1];
        Some(Self {
            count,
            mean: round4(mean),
            median: round4(median),
            p10: round4(p10),
            p90: round4(p90),
            min: round4(min),
            max: round4(max),
        })
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Aggregated statistics for one `(model, track)` slice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackAggregate {
    pub track: EvalTrack,
    pub total: usize,
    pub ok: usize,
    pub passed: usize,
    pub pass_rate: f64,
    pub vlm_sc: Option<MetricStats>,
    pub vlm_overall: Option<MetricStats>,
    pub face_id: Option<MetricStats>,
    pub subject_sim: Option<MetricStats>,
    pub image_text_sim: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_i_sim: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dinov2_i: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dinov2_subject_consistency: Option<MetricStats>,
    pub ssim_luma: Option<MetricStats>,
    pub psnr_db: Option<MetricStats>,
    /// Native resolution, over every decoded frame. Other PSNR values are diagnostic only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_native_psnr_db: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion_energy: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal_ssim: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal_flicker: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blank_frame_ratio: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_frame_ratio: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_subject_consistency: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_id_consistency: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_rms_dbfs: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_peak_dbfs: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_clipping_ratio: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_silence_ratio: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub av_duration_delta_s: Option<MetricStats>,
    pub elapsed_s: Option<MetricStats>,
    pub flag_counts: BTreeMap<FailureFlag, usize>,
}

/// Aggregated statistics across all tracks for one model or checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelAggregate {
    pub model: String,
    pub total: usize,
    pub ok: usize,
    pub passed: usize,
    pub pass_rate: f64,
    pub vlm_sc: Option<MetricStats>,
    pub vlm_overall: Option<MetricStats>,
    pub face_id: Option<MetricStats>,
    pub subject_sim: Option<MetricStats>,
    pub image_text_sim: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_i_sim: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dinov2_i: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dinov2_subject_consistency: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion_energy: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal_ssim: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal_flicker: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_id_consistency: Option<MetricStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_rms_dbfs: Option<MetricStats>,
    pub elapsed_s: Option<MetricStats>,
    pub diversity: Option<PairwiseDiversityReport>,
    pub flag_counts: BTreeMap<FailureFlag, usize>,
    pub tracks: BTreeMap<EvalTrack, TrackAggregate>,
}

/// Aggregate per-item evaluation rows into per-model and per-track statistics.
pub fn aggregate_report(
    items: &[ItemEvalScore],
    models: &[String],
    diversity_by_model: &BTreeMap<String, PairwiseDiversityReport>,
) -> BTreeMap<String, ModelAggregate> {
    let mut out = BTreeMap::new();
    for model in models {
        let m_items: Vec<&ItemEvalScore> = items.iter().filter(|r| &r.model == model).collect();
        let mut tracks_present = BTreeSet::new();
        for it in &m_items {
            tracks_present.insert(it.track);
        }
        let mut tracks = BTreeMap::new();
        for track in tracks_present {
            let t_items: Vec<&ItemEvalScore> =
                m_items.iter().copied().filter(|r| r.track == track).collect();
            tracks.insert(track, aggregate_slice(track, &t_items));
        }

        let total = m_items.len();
        let ok_items: Vec<&ItemEvalScore> = m_items
            .iter()
            .copied()
            .filter(|r| r.status == "ok")
            .collect();
        let passed = m_items.iter().filter(|r| r.passed()).count();
        let mut flag_counts = count_flags(&m_items);
        let diversity = diversity_by_model.get(model).cloned();
        if diversity
            .as_ref()
            .is_some_and(|d| d.mode_collapse_suspected)
        {
            *flag_counts.entry(FailureFlag::ModeCollapse).or_insert(0) += 1;
        }

        let any_vlm_judged = ok_items
            .iter()
            .any(|r| r.vlm.is_some() || r.vlm_error.is_some());
        let any_vlm_missing_when_active =
            any_vlm_judged && ok_items.iter().any(|r| r.vlm.is_none());

        out.insert(
            model.clone(),
            ModelAggregate {
                model: model.clone(),
                total,
                ok: ok_items.len(),
                passed,
                pass_rate: if total > 0 {
                    round4((passed as f64) / (total as f64))
                } else {
                    0.0
                },
                vlm_sc: if any_vlm_missing_when_active {
                    None
                } else {
                    MetricStats::from_values(
                        &ok_items
                            .iter()
                            .filter_map(|r| r.vlm.as_ref().map(|v| v.sc))
                            .collect::<Vec<_>>(),
                    )
                },
                vlm_overall: if any_vlm_missing_when_active {
                    None
                } else {
                    MetricStats::from_values(
                        &ok_items
                            .iter()
                            .filter_map(|r| r.vlm.as_ref().map(|v| v.overall))
                            .collect::<Vec<_>>(),
                    )
                },
                face_id: MetricStats::from_values(
                    &ok_items
                        .iter()
                        .filter(|r| {
                            r.is_human && r.eligible_for_preservation(any_vlm_judged)
                        })
                        .filter_map(|r| r.face_id.as_ref().and_then(|f| f.similarity))
                        .collect::<Vec<_>>(),
                ),
                subject_sim: MetricStats::from_values(
                    &ok_items
                        .iter()
                        .filter(|r| r.eligible_for_preservation(any_vlm_judged))
                        .filter_map(|r| r.subject_sim)
                        .collect::<Vec<_>>(),
                ),
                image_text_sim: MetricStats::from_values(
                    &ok_items
                        .iter()
                        .filter_map(|r| r.image_text_sim)
                        .collect::<Vec<_>>(),
                ),
                clip_i_sim: MetricStats::from_values(
                    &ok_items
                        .iter()
                        .filter(|r| r.eligible_for_preservation(any_vlm_judged))
                        .filter_map(|r| r.clip_i_sim)
                        .collect::<Vec<_>>(),
                ),
                dinov2_i: MetricStats::from_values(
                    &ok_items
                        .iter()
                        .filter(|r| r.eligible_for_preservation(any_vlm_judged))
                        .filter_map(|r| r.dinov2_i)
                        .collect::<Vec<_>>(),
                ),
                dinov2_subject_consistency: MetricStats::from_values(
                    &ok_items
                        .iter()
                        .filter_map(|r| {
                            r.dinov2_subject_consistency
                                .or_else(|| r.video.as_ref().and_then(|v| v.dinov2_subject_consistency))
                        })
                        .collect::<Vec<_>>(),
                ),
                motion_energy: MetricStats::from_values(
                    &ok_items
                        .iter()
                        .filter_map(|r| r.video.as_ref().map(|v| v.motion_energy))
                        .collect::<Vec<_>>(),
                ),
                temporal_ssim: MetricStats::from_values(
                    &ok_items
                        .iter()
                        .filter_map(|r| r.video.as_ref().map(|v| v.mean_temporal_ssim))
                        .collect::<Vec<_>>(),
                ),
                temporal_flicker: MetricStats::from_values(
                    &ok_items
                        .iter()
                        .filter_map(|r| r.video.as_ref().map(|v| v.temporal_flicker))
                        .collect::<Vec<_>>(),
                ),
                face_id_consistency: MetricStats::from_values(
                    &ok_items
                        .iter()
                        .filter_map(|r| r.video.as_ref().and_then(|v| v.face_id_consistency))
                        .collect::<Vec<_>>(),
                ),
                audio_rms_dbfs: MetricStats::from_values(
                    &ok_items
                        .iter()
                        .filter_map(|r| {
                            r.video
                                .as_ref()
                                .and_then(|v| v.audio.as_ref())
                                .and_then(|a| a.rms_dbfs)
                        })
                        .collect::<Vec<_>>(),
                ),
                elapsed_s: MetricStats::from_values(
                    &ok_items.iter().filter_map(|r| r.elapsed_s).collect::<Vec<_>>(),
                ),
                diversity,
                flag_counts,
                tracks,
            },
        );
    }
    out
}

fn aggregate_slice(track: EvalTrack, slice: &[&ItemEvalScore]) -> TrackAggregate {
    let total = slice.len();
    let ok_items: Vec<&ItemEvalScore> = slice.iter().copied().filter(|r| r.status == "ok").collect();
    let passed = slice.iter().filter(|r| r.passed()).count();
    let any_vlm_judged = ok_items
        .iter()
        .any(|r| r.vlm.is_some() || r.vlm_error.is_some());
    let any_vlm_missing_when_active =
        any_vlm_judged && ok_items.iter().any(|r| r.vlm.is_none());
    let has_paired_parity = ok_items.iter().any(|r| r.paired_parity.is_some());
    TrackAggregate {
        track,
        total,
        ok: ok_items.len(),
        passed,
        pass_rate: if total > 0 {
            round4((passed as f64) / (total as f64))
        } else {
            0.0
        },
        vlm_sc: if any_vlm_missing_when_active {
            None
        } else {
            MetricStats::from_values(
                &ok_items
                    .iter()
                    .filter_map(|r| r.vlm.as_ref().map(|v| v.sc))
                    .collect::<Vec<_>>(),
            )
        },
        vlm_overall: if any_vlm_missing_when_active {
            None
        } else {
            MetricStats::from_values(
                &ok_items
                    .iter()
                    .filter_map(|r| r.vlm.as_ref().map(|v| v.overall))
                    .collect::<Vec<_>>(),
            )
        },
        face_id: MetricStats::from_values(
            &ok_items
                .iter()
                .filter(|r| r.is_human && r.eligible_for_preservation(any_vlm_judged))
                .filter_map(|r| r.face_id.as_ref().and_then(|f| f.similarity))
                .collect::<Vec<_>>(),
        ),
        subject_sim: MetricStats::from_values(
            &ok_items
                .iter()
                .filter(|r| r.eligible_for_preservation(any_vlm_judged))
                .filter_map(|r| r.subject_sim)
                .collect::<Vec<_>>(),
        ),
        image_text_sim: MetricStats::from_values(
            &ok_items
                .iter()
                .filter_map(|r| r.image_text_sim)
                .collect::<Vec<_>>(),
        ),
        clip_i_sim: MetricStats::from_values(
            &ok_items
                .iter()
                .filter(|r| r.eligible_for_preservation(any_vlm_judged))
                .filter_map(|r| r.clip_i_sim)
                .collect::<Vec<_>>(),
        ),
        dinov2_i: MetricStats::from_values(
            &ok_items
                .iter()
                .filter(|r| r.eligible_for_preservation(any_vlm_judged))
                .filter_map(|r| r.dinov2_i)
                .collect::<Vec<_>>(),
        ),
        dinov2_subject_consistency: MetricStats::from_values(
            &ok_items
                .iter()
                .filter_map(|r| {
                    r.dinov2_subject_consistency
                        .or_else(|| r.video.as_ref().and_then(|v| v.dinov2_subject_consistency))
                })
                .collect::<Vec<_>>(),
        ),
        ssim_luma: if has_paired_parity {
            MetricStats::from_values(
                &ok_items
                    .iter()
                    .filter_map(|r| r.paired_parity.as_ref().map(|c| c.ssim_luma))
                    .collect::<Vec<_>>(),
            )
        } else {
            MetricStats::from_values(
                &ok_items
                    .iter()
                    .filter(|r| r.eligible_for_preservation(any_vlm_judged))
                    .filter_map(|r| r.copy_paste.as_ref().map(|c| c.ssim_luma))
                    .collect::<Vec<_>>(),
            )
        },
        paired_native_psnr_db: MetricStats::from_values(
            &ok_items.iter().filter(|r| r.paired_parity.is_some())
                .filter_map(|r| r.extra_metrics.get("paired_native_psnr_db").copied())
                .collect::<Vec<_>>(),
        ),
        psnr_db: if has_paired_parity {
            MetricStats::from_values(
                &ok_items
                    .iter()
                    .filter_map(|r| r.paired_parity.as_ref().map(|c| c.psnr_db))
                    .collect::<Vec<_>>(),
            )
        } else {
            MetricStats::from_values(
                &ok_items
                    .iter()
                    .filter(|r| r.eligible_for_preservation(any_vlm_judged))
                    .filter_map(|r| r.copy_paste.as_ref().map(|c| c.psnr_db))
                    .collect::<Vec<_>>(),
            )
        },
        motion_energy: MetricStats::from_values(
            &ok_items
                .iter()
                .filter_map(|r| r.video.as_ref().map(|v| v.motion_energy))
                .collect::<Vec<_>>(),
        ),
        temporal_ssim: MetricStats::from_values(
            &ok_items
                .iter()
                .filter_map(|r| r.video.as_ref().map(|v| v.mean_temporal_ssim))
                .collect::<Vec<_>>(),
        ),
        temporal_flicker: MetricStats::from_values(
            &ok_items
                .iter()
                .filter_map(|r| r.video.as_ref().map(|v| v.temporal_flicker))
                .collect::<Vec<_>>(),
        ),
        blank_frame_ratio: MetricStats::from_values(
            &ok_items
                .iter()
                .filter_map(|r| r.video.as_ref().map(|v| v.blank_frame_ratio))
                .collect::<Vec<_>>(),
        ),
        frozen_frame_ratio: MetricStats::from_values(
            &ok_items
                .iter()
                .filter_map(|r| r.video.as_ref().map(|v| v.frozen_frame_ratio))
                .collect::<Vec<_>>(),
        ),
        video_subject_consistency: MetricStats::from_values(
            &ok_items
                .iter()
                .filter_map(|r| r.video.as_ref().map(|v| v.subject_consistency))
                .collect::<Vec<_>>(),
        ),
        face_id_consistency: MetricStats::from_values(
            &ok_items
                .iter()
                .filter_map(|r| r.video.as_ref().and_then(|v| v.face_id_consistency))
                .collect::<Vec<_>>(),
        ),
        audio_rms_dbfs: MetricStats::from_values(
            &ok_items
                .iter()
                .filter_map(|r| {
                    r.video
                        .as_ref()
                        .and_then(|v| v.audio.as_ref())
                        .and_then(|a| a.rms_dbfs)
                })
                .collect::<Vec<_>>(),
        ),
        audio_peak_dbfs: MetricStats::from_values(
            &ok_items
                .iter()
                .filter_map(|r| {
                    r.video
                        .as_ref()
                        .and_then(|v| v.audio.as_ref())
                        .and_then(|a| a.peak_dbfs)
                })
                .collect::<Vec<_>>(),
        ),
        audio_clipping_ratio: MetricStats::from_values(
            &ok_items
                .iter()
                .filter_map(|r| {
                    r.video
                        .as_ref()
                        .and_then(|v| v.audio.as_ref())
                        .and_then(|a| a.clipping_ratio)
                })
                .collect::<Vec<_>>(),
        ),
        audio_silence_ratio: MetricStats::from_values(
            &ok_items
                .iter()
                .filter_map(|r| {
                    r.video
                        .as_ref()
                        .and_then(|v| v.audio.as_ref())
                        .and_then(|a| a.silence_ratio)
                })
                .collect::<Vec<_>>(),
        ),
        av_duration_delta_s: MetricStats::from_values(
            &ok_items
                .iter()
                .filter_map(|r| {
                    r.video
                        .as_ref()
                        .and_then(|v| v.audio.as_ref())
                        .and_then(|a| a.av_duration_delta_s)
                })
                .collect::<Vec<_>>(),
        ),
        elapsed_s: MetricStats::from_values(
            &ok_items.iter().filter_map(|r| r.elapsed_s).collect::<Vec<_>>(),
        ),
        flag_counts: count_flags(slice),
    }
}

fn count_flags(items: &[&ItemEvalScore]) -> BTreeMap<FailureFlag, usize> {
    let mut counts = BTreeMap::new();
    for item in items {
        for &flag in &item.failure_flags {
            *counts.entry(flag).or_insert(0) += 1;
        }
    }
    counts
}

// ---------------------------------------------------------------------------
// Null Controls & Quality Gate Verdicts
// ---------------------------------------------------------------------------

/// Four-state release/CI gate verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Verdict {
    /// Every required check passed with valid protocol and transferable budgets.
    Pass,
    /// At least one hard check or regression threshold failed.
    Fail,
    /// Cannot declare PASS due to missing evidence, cross-pod mismatch, or disregarded null-control
    /// budgets.
    Indeterminate,
    /// Output arm emitted blank/constant/no-signal frames; do not rank against healthy arms.
    Degenerate,
}

/// Configurable thresholds governing per-item failure flags and release gates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateThresholds {
    /// Minimum per-item VIEScore Semantic Consistency (`SC`) before raising `LowAdherence`.
    pub min_vlm_sc: f64,
    /// Minimum mean VIEScore overall `O` required to pass a quality gate.
    pub min_mean_vlm_overall: f64,
    /// Minimum per-item FaceID cosine similarity on human portraits before raising `LowIdentity`.
    pub min_face_id: f64,
    /// Maximum tolerated fraction of verbatim-copy flags across paired items.
    pub max_verbatim_copy_rate: f64,
    /// Minimum required overall pass rate across evaluated items.
    pub min_pass_rate: f64,
    /// Minimum mean PSNR (dB) required on `EvalLane::PairedParity`.
    pub min_paired_psnr_db: f64,
    /// Minimum paired prompts required before a population verdict can rise above `Indeterminate`.
    pub min_population_items: usize,
    /// Maximum tolerated adjacent-keyframe frozen ratio in `[0.0, 1.0]` before raising `FrozenVideo`.
    #[serde(default = "default_max_frozen_frame_ratio")]
    pub max_frozen_frame_ratio: f64,
}

fn default_max_frozen_frame_ratio() -> f64 {
    0.9
}

impl Default for GateThresholds {
    fn default() -> Self {
        Self {
            min_vlm_sc: 4.0,
            min_mean_vlm_overall: 6.0,
            min_face_id: 0.35,
            max_verbatim_copy_rate: 0.0,
            min_pass_rate: 0.85,
            min_paired_psnr_db: 36.0,
            min_population_items: 1,
            max_frozen_frame_ratio: default_max_frozen_frame_ratio(),
        }
    }
}

/// Measured zero-change (`ChangeKind::SeedOnly`) null control proving which thresholds transfer to
/// a model family before using them to gate candidates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NullControlReport {
    pub protocol_digest: String,
    pub sample_count: usize,
    pub vlm_overall_delta_max: Option<f64>,
    pub face_id_delta_max: Option<f64>,
    pub disregarded_checks: Vec<String>,
}

/// Compute a [`NullControlReport`] from two same-weight, different-seed runs.
///
/// Refuses unless the control protocol explicitly declares ONLY [`ChangeKind::SeedOnly`].
pub fn measure_null_control(
    arm_a: &[ItemEvalScore],
    arm_b: &[ItemEvalScore],
    protocol: &EvalProtocol,
    max_vlm_noise_budget: f64,
    max_face_noise_budget: f64,
) -> Result<NullControlReport> {
    if protocol.changes != [ChangeKind::SeedOnly] {
        return Err(EvalError::Config(format!(
            "null control protocol must declare exactly [ChangeKind::SeedOnly], got {:?}",
            protocol.changes
        )));
    }
    if !max_vlm_noise_budget.is_finite() || !max_face_noise_budget.is_finite() {
        return Err(EvalError::Config(
            "null control noise budgets must be finite".into(),
        ));
    }

    let map_b: BTreeMap<(&str, &str), &ItemEvalScore> = arm_b
        .iter()
        .map(|r| ((r.model.as_str(), r.item_id.as_str()), r))
        .collect();

    let mut vlm_deltas = Vec::new();
    let mut face_deltas = Vec::new();
    let mut matched = 0usize;

    for a in arm_a {
        if let Some(b) = map_b.get(&(a.model.as_str(), a.item_id.as_str())) {
            matched += 1;
            if let (Some(va), Some(vb)) = (&a.vlm, &b.vlm) {
                let d = (va.overall - vb.overall).abs();
                if !d.is_finite() {
                    return Err(EvalError::Metric(format!(
                        "non-finite VIEScore null-control delta on {}/{}",
                        a.model, a.item_id
                    )));
                }
                vlm_deltas.push(d);
            }
            if let (Some(fa), Some(fb)) = (
                a.face_id.as_ref().and_then(|f| f.similarity),
                b.face_id.as_ref().and_then(|f| f.similarity),
            ) {
                let d = (fa - fb).abs();
                if !d.is_finite() {
                    return Err(EvalError::Metric(format!(
                        "non-finite FaceID null-control delta on {}/{}",
                        a.model, a.item_id
                    )));
                }
                face_deltas.push(d);
            }
        }
    }

    let vlm_max = vlm_deltas
        .into_iter()
        .max_by(f64::total_cmp)
        .map(round4);
    let face_max = face_deltas
        .into_iter()
        .max_by(f64::total_cmp)
        .map(round4);

    let mut disregarded_checks = Vec::new();
    if matched == 0 {
        disregarded_checks.push("null_control_empty".to_owned());
    }
    if vlm_max.is_some_and(|d| d > max_vlm_noise_budget) {
        disregarded_checks.push("vlm_overall".to_owned());
    }
    if face_max.is_some_and(|d| d > max_face_noise_budget) {
        disregarded_checks.push("face_id".to_owned());
    }

    Ok(NullControlReport {
        protocol_digest: protocol.canonical_digest()?,
        sample_count: matched,
        vlm_overall_delta_max: vlm_max,
        face_id_delta_max: face_max,
        disregarded_checks,
    })
}

/// Gate evaluation summary attached to a report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateVerdict {
    pub verdict: Verdict,
    pub reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disregarded_checks: Vec<String>,
}

/// Evaluate an aggregated set of models against [`GateThresholds`] and optional [`NullControlReport`].
pub fn evaluate_gate(
    protocol: &EvalProtocol,
    aggregates: &BTreeMap<String, ModelAggregate>,
    thresholds: &GateThresholds,
    null_control: Option<&NullControlReport>,
) -> Result<GateVerdict> {
    validate_lane_for_changes(protocol.eval_lane, &protocol.changes)?;

    if aggregates.is_empty() {
        return Ok(GateVerdict {
            verdict: Verdict::Indeterminate,
            reasons: vec!["no evaluated models in report".to_owned()],
            disregarded_checks: Vec::new(),
        });
    }

    let disregarded: BTreeSet<String> = null_control
        .map(|nc| nc.disregarded_checks.iter().cloned().collect())
        .unwrap_or_default();

    let mut reasons = Vec::new();
    let mut any_degenerate = false;
    let mut any_fail = false;
    let mut any_indeterminate = false;

    if protocol.eval_lane == EvalLane::PairedParity && !protocol.has_paired_provenance() {
        any_indeterminate = true;
        reasons.push("paired parity requires matching machines and baseline provenance".to_owned());
    }

    for (model, agg) in aggregates {
        if agg.total < thresholds.min_population_items {
            any_indeterminate = true;
            reasons.push(format!(
                "{model}: evaluated {} items < required min_population_items {}",
                agg.total, thresholds.min_population_items
            ));
        }

        let degen_count = agg
            .flag_counts
            .get(&FailureFlag::DegenerateOutput)
            .copied()
            .unwrap_or(0);
        if degen_count > 0 && degen_count == agg.ok && agg.ok > 0 {
            any_degenerate = true;
            reasons.push(format!(
                "{model}: all {degen_count} rendered outputs are degenerate (blank/constant)"
            ));
            continue;
        }

        let cp_count = agg
            .flag_counts
            .get(&FailureFlag::VerbatimCopy)
            .copied()
            .unwrap_or(0);
        let cp_rate = if agg.ok > 0 {
            (cp_count as f64) / (agg.ok as f64)
        } else {
            0.0
        };
        if cp_rate > thresholds.max_verbatim_copy_rate {
            any_fail = true;
            reasons.push(format!(
                "{model}: verbatim-copy rate {cp_rate:.3} ({cp_count}/{}) > max {:.3}",
                agg.ok, thresholds.max_verbatim_copy_rate
            ));
        }

        let unknown = agg
            .flag_counts
            .get(&FailureFlag::MotionEvidenceUnavailable)
            .copied()
            .unwrap_or(0);
        if unknown > 0 {
            any_indeterminate = true;
            reasons.push(format!(
                "{model}: insufficient motion evidence on {unknown} video item(s)"
            ));
        }
        // Abstentions cannot earn a pass or, on their own, a measured failure.
        let only_abstentions =
            unknown > 0 && agg.flag_counts.len() == 1 && agg.passed + unknown == agg.total;
        if agg.pass_rate < thresholds.min_pass_rate && !only_abstentions {
            any_fail = true;
            reasons.push(format!(
                "{model}: pass rate {:.3} < min {:.3}",
                agg.pass_rate, thresholds.min_pass_rate
            ));
        }

        for (kind, reason) in [
            (
                FailureFlag::WrongMotionDirection,
                "required movement absent or in the wrong direction",
            ),
            (
                FailureFlag::MissingRequiredAudio,
                "no required audio stream",
            ),
            (
                FailureFlag::SilentRequiredAudio,
                "entire required audio stream silent",
            ),
            (
                FailureFlag::AudioEvidenceUnavailable,
                "incomplete required audio evidence",
            ),
            (
                FailureFlag::AudioInspectionError,
                "required audio inspection failed",
            ),
        ] {
            let count = agg.flag_counts.get(&kind).copied().unwrap_or(0);
            if count > 0 {
                any_fail = true;
                reasons.push(format!("{model}: {count} video item(s) with {reason}"));
            }
        }

        let frozen_count = agg
            .flag_counts
            .get(&FailureFlag::FrozenVideo)
            .copied()
            .unwrap_or(0);
        if frozen_count > 0 {
            any_fail = true;
            reasons.push(format!(
                "{model}: {frozen_count} video item(s) flagged frozen (frozen_frame_ratio >= {:.2})",
                thresholds.max_frozen_frame_ratio
            ));
        }

        let judge_err_count = agg
            .flag_counts
            .get(&FailureFlag::JudgeError)
            .copied()
            .unwrap_or(0);
        if judge_err_count > 0 {
            any_fail = true;
            reasons.push(format!(
                "{model}: VLM judge failed/unparseable on {judge_err_count}/{} item(s); refusing parsed-only VIEScore average",
                agg.ok
            ));
        } else if !protocol.vlm_judge.is_empty()
            && protocol.vlm_judge != "disabled"
            && agg.ok > 0
            && agg.vlm_overall.as_ref().map_or(0, |s| s.count) < agg.ok
        {
            any_fail = true;
            reasons.push(format!(
                "{model}: VLM judge `{}` scored only {}/{} ok item(s); refusing incomplete VIEScore average",
                protocol.vlm_judge,
                agg.vlm_overall.as_ref().map_or(0, |s| s.count),
                agg.ok
            ));
        }

        if !disregarded.contains("vlm_overall")
            && let Some(ref vlm_o) = agg.vlm_overall
            && vlm_o.mean < thresholds.min_mean_vlm_overall
        {
            any_fail = true;
            reasons.push(format!(
                "{model}: mean VIEScore O {:.2} < min {:.2}",
                vlm_o.mean, thresholds.min_mean_vlm_overall
            ));
        }

        if !disregarded.contains("face_id")
            && let Some(ref fid) = agg.face_id
            && fid.mean < thresholds.min_face_id
        {
            any_fail = true;
            reasons.push(format!(
                "{model}: mean FaceID {:.3} < min {:.3}",
                fid.mean, thresholds.min_face_id
            ));
        }

        if protocol.eval_lane == EvalLane::PairedParity {
            for t in agg.tracks.values() {
                if t.paired_native_psnr_db
                    .as_ref()
                    .is_none_or(|s| s.count != t.total || !s.mean.is_finite())
                {
                    any_fail = true;
                    reasons.push(format!(
                        "{model}/{}: incomplete full-resolution baseline output PSNR coverage",
                        t.track
                    ));
                } else if let Some(ref psnr) = t.paired_native_psnr_db
                    && psnr.min < thresholds.min_paired_psnr_db
                {
                    any_fail = true;
                    reasons.push(format!(
                        "{model}/{}: worst full-resolution paired PSNR {:.2} dB < min {:.2} dB",
                        t.track, psnr.min, thresholds.min_paired_psnr_db
                    ));
                }
            }
        }
    }

    if let Some(nc) = null_control
        && nc.sample_count == 0
    {
        any_indeterminate = true;
        reasons.push("null control matched 0 paired items; verdict capped at INDETERMINATE".to_owned());
    }

    if !disregarded.is_empty() {
        any_indeterminate = true;
        reasons.push(format!(
            "null control disregarded check(s) {:?}; verdict capped at INDETERMINATE",
            disregarded
        ));
    }

    let verdict = if any_degenerate {
        Verdict::Degenerate
    } else if any_fail {
        Verdict::Fail
    } else if any_indeterminate {
        Verdict::Indeterminate
    } else {
        Verdict::Pass
    };

    Ok(GateVerdict {
        verdict,
        reasons,
        disregarded_checks: disregarded.into_iter().collect(),
    })
}

// ---------------------------------------------------------------------------
// Baseline vs. Candidate Regression Diffing (`compare_reports`)
// ---------------------------------------------------------------------------

/// Tolerance configuration for [`compare_reports`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComparisonConfig {
    /// Maximum allowed drop in mean VIEScore `O` before flagging regression (default `0.5`).
    pub max_vlm_overall_drop: f64,
    /// Maximum allowed drop in mean VIEScore `SC` before flagging regression (default `0.6`).
    pub max_vlm_sc_drop: f64,
    /// Maximum allowed drop in mean FaceID similarity before flagging regression (default `0.05`).
    pub max_face_id_drop: f64,
    /// Maximum allowed drop in overall pass rate before flagging regression (default `0.05`).
    pub max_pass_rate_drop: f64,
    /// Maximum allowed drop in video mean temporal SSIM before flagging regression (default `0.05`).
    #[serde(default = "default_max_temporal_ssim_drop")]
    pub max_temporal_ssim_drop: f64,
    /// Maximum allowed increase in video temporal flicker before flagging regression (default `0.03`).
    #[serde(default = "default_max_temporal_flicker_increase")]
    pub max_temporal_flicker_increase: f64,
    /// Maximum allowed drop in video motion energy before flagging regression (default `0.02`).
    #[serde(default = "default_max_motion_energy_drop")]
    pub max_motion_energy_drop: f64,
    /// Maximum allowed drop in audio RMS dBFS before flagging regression (default `6.0` dB).
    #[serde(default = "default_max_audio_rms_drop_db")]
    pub max_audio_rms_drop_db: f64,
    /// Require identical `suite_name` and `eval_lane` between baseline and candidate.
    pub strict_protocol_match: bool,
}

fn default_max_temporal_ssim_drop() -> f64 {
    0.05
}

fn default_max_temporal_flicker_increase() -> f64 {
    0.03
}

fn default_max_motion_energy_drop() -> f64 {
    0.02
}

fn default_max_audio_rms_drop_db() -> f64 {
    6.0
}

impl Default for ComparisonConfig {
    fn default() -> Self {
        Self {
            max_vlm_overall_drop: 0.5,
            max_vlm_sc_drop: 0.6,
            max_face_id_drop: 0.05,
            max_pass_rate_drop: 0.05,
            max_temporal_ssim_drop: default_max_temporal_ssim_drop(),
            max_temporal_flicker_increase: default_max_temporal_flicker_increase(),
            max_motion_energy_drop: default_max_motion_energy_drop(),
            max_audio_rms_drop_db: default_max_audio_rms_drop_db(),
            strict_protocol_match: true,
        }
    }
}

/// Scalar delta between candidate and baseline for one metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricDelta {
    pub baseline: f64,
    pub candidate: f64,
    pub delta: f64,
}

impl MetricDelta {
    fn new(baseline: f64, candidate: f64) -> Self {
        Self {
            baseline: round4(baseline),
            candidate: round4(candidate),
            delta: round4(candidate - baseline),
        }
    }
}

/// Per-model comparison row in [`ComparisonReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelComparison {
    pub model: String,
    pub pass_rate: MetricDelta,
    pub vlm_overall: Option<MetricDelta>,
    pub vlm_sc: Option<MetricDelta>,
    pub face_id: Option<MetricDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_i_sim: Option<MetricDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dinov2_i: Option<MetricDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dinov2_subject_consistency: Option<MetricDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_id_consistency: Option<MetricDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion_energy: Option<MetricDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal_ssim: Option<MetricDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal_flicker: Option<MetricDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_rms_dbfs: Option<MetricDelta>,
    pub baseline_copy_paste: usize,
    pub candidate_copy_paste: usize,
    pub regressions: Vec<String>,
    pub improvements: Vec<String>,
}

/// Regression diff report produced by [`compare_reports`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComparisonReport {
    pub baseline_suite: String,
    pub candidate_suite: String,
    pub baseline_git_sha: String,
    pub candidate_git_sha: String,
    /// Qualification requires both a relative pass and an absolute candidate pass.
    pub verdict: Verdict,
    #[serde(default)]
    pub candidate_verdict: Option<Verdict>,
    #[serde(default)]
    pub relative_verdict: Option<Verdict>,
    pub models: Vec<ModelComparison>,
    pub regressions: Vec<String>,
    pub improvements: Vec<String>,
    pub warnings: Vec<String>,
}

/// Compare a baseline and candidate [`crate::report::EvalReport`] for regressions and improvements.
pub fn compare_reports(
    baseline: &crate::report::EvalReport,
    candidate: &crate::report::EvalReport,
    cfg: &ComparisonConfig,
) -> Result<ComparisonReport> {
    let mut warnings = Vec::new();
    if baseline.protocol.suite_name != candidate.protocol.suite_name {
        if cfg.strict_protocol_match {
            return Err(EvalError::ProtocolMismatch {
                field: "suite_name".to_owned(),
                baseline: baseline.protocol.suite_name.clone(),
                candidate: candidate.protocol.suite_name.clone(),
            });
        }
        warnings.push(format!(
            "suite_name mismatch: baseline={} vs candidate={}",
            baseline.protocol.suite_name, candidate.protocol.suite_name
        ));
    }
    if baseline.protocol.eval_lane != candidate.protocol.eval_lane {
        if cfg.strict_protocol_match {
            return Err(EvalError::ProtocolMismatch {
                field: "eval_lane".to_owned(),
                baseline: baseline.protocol.eval_lane.to_string(),
                candidate: candidate.protocol.eval_lane.to_string(),
            });
        }
        warnings.push(format!(
            "eval_lane mismatch: baseline={} vs candidate={}",
            baseline.protocol.eval_lane, candidate.protocol.eval_lane
        ));
    }
    if baseline.protocol.gpu_model != candidate.protocol.gpu_model {
        warnings.push(format!(
            "different GPU models: baseline={} vs candidate={}",
            baseline.protocol.gpu_model, candidate.protocol.gpu_model
        ));
    }
    if baseline.protocol.vlm_judge != candidate.protocol.vlm_judge {
        warnings.push(format!(
            "VLM judge drift: baseline={} vs candidate={}",
            baseline.protocol.vlm_judge, candidate.protocol.vlm_judge
        ));
    }
    if baseline.protocol.vlm_preset != candidate.protocol.vlm_preset {
        let base_preset = if baseline.protocol.vlm_preset.is_empty() {
            "unset"
        } else {
            baseline.protocol.vlm_preset.as_str()
        };
        let cand_preset = if candidate.protocol.vlm_preset.is_empty() {
            "unset"
        } else {
            candidate.protocol.vlm_preset.as_str()
        };
        warnings.push(format!(
            "VLM rubric preset drift: baseline={base_preset} vs candidate={cand_preset}"
        ));
    }
    if baseline.protocol.face_id_backend != candidate.protocol.face_id_backend {
        warnings.push(format!(
            "FaceID backend drift: baseline={} vs candidate={}",
            baseline.protocol.face_id_backend, candidate.protocol.face_id_backend
        ));
    }
    let base_clip_backend = if baseline.protocol.clip_backend.is_empty() {
        "disabled"
    } else {
        baseline.protocol.clip_backend.as_str()
    };
    let cand_clip_backend = if candidate.protocol.clip_backend.is_empty() {
        "disabled"
    } else {
        candidate.protocol.clip_backend.as_str()
    };
    if base_clip_backend != cand_clip_backend {
        warnings.push(format!(
            "CLIP backend drift: baseline={base_clip_backend} vs candidate={cand_clip_backend}"
        ));
    }
    let base_dinov2_backend = if baseline.protocol.dinov2_backend.is_empty() {
        "disabled"
    } else {
        baseline.protocol.dinov2_backend.as_str()
    };
    let cand_dinov2_backend = if candidate.protocol.dinov2_backend.is_empty() {
        "disabled"
    } else {
        candidate.protocol.dinov2_backend.as_str()
    };
    if base_dinov2_backend != cand_dinov2_backend {
        warnings.push(format!(
            "DINOv2 backend drift: baseline={base_dinov2_backend} vs candidate={cand_dinov2_backend}"
        ));
    }
    if baseline.protocol.metric_impls != candidate.protocol.metric_impls {
        warnings.push(format!(
            "metric implementation version drift: baseline={:?} vs candidate={:?}",
            baseline.protocol.metric_impls, candidate.protocol.metric_impls
        ));
    }

    if candidate.protocol.eval_lane == EvalLane::PairedParity {
        let (a, b) = (&baseline.protocol, &candidate.protocol);
        if !a.has_paired_provenance()
            || !b.has_paired_provenance()
            || a.paired_source != b.paired_source
            || a.machine != b.machine
            || a.seed != b.seed
        {
            warnings.push("paired source, machine or seed missing or mismatched".to_owned());
        }
    }

    let common_models: Vec<String> = baseline
        .aggregates
        .keys()
        .filter(|m| candidate.aggregates.contains_key(*m))
        .cloned()
        .collect();

    if common_models.is_empty() {
        warnings.push("no overlapping models between baseline and candidate".to_owned());
        return Ok(ComparisonReport {
            baseline_suite: baseline.protocol.suite_name.clone(),
            candidate_suite: candidate.protocol.suite_name.clone(),
            baseline_git_sha: baseline.protocol.git_sha.clone(),
            candidate_git_sha: candidate.protocol.git_sha.clone(),
            verdict: Verdict::Indeterminate,
            relative_verdict: Some(Verdict::Indeterminate),
            candidate_verdict: Some(candidate.gate.verdict),
            models: Vec::new(),
            regressions: Vec::new(),
            improvements: Vec::new(),
            warnings,
        });
    }

    let mut model_rows = Vec::new();
    let mut all_regressions = Vec::new();
    let mut all_improvements = Vec::new();

    // Full-report aggregates are comparable only for a one-to-one cohort.
    // A partial intersection must never be reported as a full regression pass.
    let coverage = |items: &[ItemEvalScore]| {
        let mut by_model = BTreeMap::<String, BTreeSet<(EvalTrack, String)>>::new();
        let mut duplicates = BTreeSet::new();
        for row in items {
            let samples = by_model.entry(row.model.clone()).or_default();
            if !samples.insert((row.track, row.item_id.clone())) {
                duplicates.insert(row.model.clone());
            }
        }
        (by_model, duplicates)
    };
    let (base_samples, base_dupes) = coverage(&baseline.items);
    let (cand_samples, cand_dupes) = coverage(&candidate.items);
    let empty = BTreeSet::new();
    if common_models.len() != baseline.aggregates.len() || common_models.len() != candidate.aggregates.len() {
        let missing_from_candidate: Vec<&str> = baseline
            .aggregates
            .keys()
            .filter(|m| !candidate.aggregates.contains_key(*m))
            .map(String::as_str)
            .collect();
        let extra_in_candidate: Vec<&str> = candidate
            .aggregates
            .keys()
            .filter(|m| !baseline.aggregates.contains_key(*m))
            .map(String::as_str)
            .collect();
        let mut msg = format!(
            "Incomplete model coverage: {} shared, {} baseline, {} candidate",
            common_models.len(),
            baseline.aggregates.len(),
            candidate.aggregates.len(),
        );
        if !missing_from_candidate.is_empty() {
            msg.push_str(&format!(
                "; missing in candidate: [{}]",
                missing_from_candidate.join(", ")
            ));
        }
        if !extra_in_candidate.is_empty() {
            msg.push_str(&format!(
                "; unexpected in candidate: [{}]",
                extra_in_candidate.join(", ")
            ));
        }
        warnings.push(msg);
    }
    for model in common_models {
        let before = base_samples.get(&model).unwrap_or(&empty);
        let after = cand_samples.get(&model).unwrap_or(&empty);
        let duplicate = base_dupes.contains(&model) || cand_dupes.contains(&model);
        let base_total = baseline.aggregates[&model].total;
        let cand_total = candidate.aggregates[&model].total;
        let aggregate_mismatch = base_total != before.len() || cand_total != after.len();
        if before.is_empty() || before != after || duplicate || aggregate_mismatch {
            let mut msg = format!(
                "{model} sample coverage mismatch: {} matched, {} baseline, {} candidate, duplicates={duplicate}",
                before.intersection(after).count(),
                before.len(),
                after.len(),
            );
            if aggregate_mismatch {
                msg.push_str(&format!(
                    ", aggregate total mismatch (baseline.total={base_total}, candidate.total={cand_total})"
                ));
            }
            warnings.push(msg);
            continue;
        }
        let base = &baseline.aggregates[&model];
        let cand = &candidate.aggregates[&model];

        let pass_rate = MetricDelta::new(base.pass_rate, cand.pass_rate);
        let mut compare_opt_metric =
            |name: &str, b_opt: &Option<MetricStats>, c_opt: &Option<MetricStats>| -> Option<MetricDelta> {
                match (b_opt, c_opt) {
                    (Some(b), Some(c)) => {
                        if c.count < b.count {
                            warnings.push(format!(
                                "{model}: metric `{name}` sample count dropped ({} -> {})",
                                b.count, c.count
                            ));
                        }
                        Some(MetricDelta::new(b.mean, c.mean))
                    }
                    (Some(b), None) => {
                        warnings.push(format!(
                            "{model}: baseline metric `{name}` (n={}, mean={:.4}) vanished in candidate",
                            b.count, b.mean
                        ));
                        None
                    }
                    _ => None,
                }
            };
        // The default rubric stores SC twice for old report readers.
        // Keep its stricter configured tolerance without casting a second vote.
        let alias = baseline.protocol.vlm_preset == "viescore" && candidate.protocol.vlm_preset == "viescore";
        let vlm_overall = if alias {
            None
        } else {
            compare_opt_metric("vlm_overall", &base.vlm_overall, &cand.vlm_overall)
        };
        let vlm_sc = compare_opt_metric("vlm_sc", &base.vlm_sc, &cand.vlm_sc);
        let face_id = compare_opt_metric("face_id", &base.face_id, &cand.face_id);
        let _subject_sim = compare_opt_metric("subject_sim", &base.subject_sim, &cand.subject_sim);
        let _image_text_sim =
            compare_opt_metric("image_text_sim", &base.image_text_sim, &cand.image_text_sim);
        let clip_i_sim = compare_opt_metric("clip_i_sim", &base.clip_i_sim, &cand.clip_i_sim);
        let dinov2_i = compare_opt_metric("dinov2_i", &base.dinov2_i, &cand.dinov2_i);
        let dinov2_subject_consistency = compare_opt_metric(
            "dinov2_subject_consistency",
            &base.dinov2_subject_consistency,
            &cand.dinov2_subject_consistency,
        );
        let face_id_consistency = compare_opt_metric(
            "face_id_consistency",
            &base.face_id_consistency,
            &cand.face_id_consistency,
        );
        let motion_energy =
            compare_opt_metric("motion_energy", &base.motion_energy, &cand.motion_energy);
        let temporal_ssim =
            compare_opt_metric("temporal_ssim", &base.temporal_ssim, &cand.temporal_ssim);
        let temporal_flicker = compare_opt_metric(
            "temporal_flicker",
            &base.temporal_flicker,
            &cand.temporal_flicker,
        );
        let audio_rms_dbfs = compare_opt_metric(
            "audio_rms_dbfs",
            &base.audio_rms_dbfs,
            &cand.audio_rms_dbfs,
        );

        let base_cp = base
            .flag_counts
            .get(&FailureFlag::VerbatimCopy)
            .copied()
            .unwrap_or(0);
        let cand_cp = cand
            .flag_counts
            .get(&FailureFlag::VerbatimCopy)
            .copied()
            .unwrap_or(0);

        let mut regressions = Vec::new();
        let mut improvements = Vec::new();

        if cand_cp > base_cp {
            regressions.push(format!(
                "{model}: verbatim-copy flags increased ({base_cp} -> {cand_cp})"
            ));
        } else if cand_cp < base_cp {
            improvements.push(format!(
                "{model}: verbatim-copy flags reduced ({base_cp} -> {cand_cp})"
            ));
        }

        if pass_rate.delta < -cfg.max_pass_rate_drop {
            regressions.push(format!(
                "{model}: pass rate dropped {:.3} -> {:.3} ({:+.3})",
                pass_rate.baseline, pass_rate.candidate, pass_rate.delta
            ));
        } else if pass_rate.delta > cfg.max_pass_rate_drop {
            improvements.push(format!(
                "{model}: pass rate improved {:.3} -> {:.3} ({:+.3})",
                pass_rate.baseline, pass_rate.candidate, pass_rate.delta
            ));
        }

        if let Some(ref d) = vlm_overall {
            if d.delta < -cfg.max_vlm_overall_drop {
                regressions.push(format!(
                    "{model}: VIEScore O dropped {:.2} -> {:.2} ({:+.2})",
                    d.baseline, d.candidate, d.delta
                ));
            } else if d.delta > cfg.max_vlm_overall_drop {
                improvements.push(format!(
                    "{model}: VIEScore O improved {:.2} -> {:.2} ({:+.2})",
                    d.baseline, d.candidate, d.delta
                ));
            }
        }

        let sc_limit = if alias {
            cfg.max_vlm_sc_drop.min(cfg.max_vlm_overall_drop)
        } else {
            cfg.max_vlm_sc_drop
        };
        if let Some(ref d) = vlm_sc {
            if d.delta < -sc_limit {
                regressions.push(format!(
                    "{model}: VIEScore SC dropped {:.2} -> {:.2} ({:+.2})",
                    d.baseline, d.candidate, d.delta
                ));
            } else if alias && d.delta > sc_limit {
                improvements.push(format!(
                    "{model}: VIEScore SC improved {:.2} -> {:.2} ({:+.2})",
                    d.baseline, d.candidate, d.delta
                ));
            }
        }

        if let Some(ref d) = face_id {
            if d.delta < -cfg.max_face_id_drop {
                regressions.push(format!(
                    "{model}: FaceID dropped {:.3} -> {:.3} ({:+.3})",
                    d.baseline, d.candidate, d.delta
                ));
            } else if d.delta > cfg.max_face_id_drop {
                improvements.push(format!(
                    "{model}: FaceID improved {:.3} -> {:.3} ({:+.3})",
                    d.baseline, d.candidate, d.delta
                ));
            }
        }

        if let Some(ref d) = face_id_consistency {
            if d.delta < -cfg.max_face_id_drop {
                regressions.push(format!(
                    "{model}: video FaceID consistency dropped {:.3} -> {:.3} ({:+.3})",
                    d.baseline, d.candidate, d.delta
                ));
            } else if d.delta > cfg.max_face_id_drop {
                improvements.push(format!(
                    "{model}: video FaceID consistency improved {:.3} -> {:.3} ({:+.3})",
                    d.baseline, d.candidate, d.delta
                ));
            }
        }

        if let Some(ref d) = temporal_ssim {
            if d.delta < -cfg.max_temporal_ssim_drop {
                regressions.push(format!(
                    "{model}: temporal SSIM dropped {:.3} -> {:.3} ({:+.3})",
                    d.baseline, d.candidate, d.delta
                ));
            } else if d.delta > cfg.max_temporal_ssim_drop {
                improvements.push(format!(
                    "{model}: temporal SSIM improved {:.3} -> {:.3} ({:+.3})",
                    d.baseline, d.candidate, d.delta
                ));
            }
        }

        if let Some(ref d) = temporal_flicker {
            if d.delta > cfg.max_temporal_flicker_increase {
                regressions.push(format!(
                    "{model}: temporal flicker increased {:.4} -> {:.4} ({:+.4})",
                    d.baseline, d.candidate, d.delta
                ));
            } else if d.delta < -cfg.max_temporal_flicker_increase {
                improvements.push(format!(
                    "{model}: temporal flicker reduced {:.4} -> {:.4} ({:+.4})",
                    d.baseline, d.candidate, d.delta
                ));
            }
        }

        if let Some(ref d) = motion_energy
            && d.delta < -cfg.max_motion_energy_drop
        {
            regressions.push(format!(
                "{model}: motion energy dropped {:.3} -> {:.3} ({:+.3})",
                d.baseline, d.candidate, d.delta
            ));
        }

        if let Some(ref d) = audio_rms_dbfs
            && d.delta < -cfg.max_audio_rms_drop_db
        {
            regressions.push(format!(
                "{model}: audio RMS dropped {:.1} -> {:.1} dBFS ({:+.1} dB)",
                d.baseline, d.candidate, d.delta
            ));
        }

        all_regressions.extend(regressions.iter().cloned());
        all_improvements.extend(improvements.iter().cloned());

        model_rows.push(ModelComparison {
            model,
            pass_rate,
            vlm_overall,
            vlm_sc,
            face_id,
            clip_i_sim,
            dinov2_i,
            dinov2_subject_consistency,
            face_id_consistency,
            motion_energy,
            temporal_ssim,
            temporal_flicker,
            audio_rms_dbfs,
            baseline_copy_paste: base_cp,
            candidate_copy_paste: cand_cp,
            regressions,
            improvements,
        });
    }

    let relative = if !all_regressions.is_empty() {
        Verdict::Fail
    } else if !warnings.is_empty() {
        Verdict::Indeterminate
    } else {
        Verdict::Pass
    };

    if candidate.gate.verdict != Verdict::Pass {
        warnings.push(format!(
            "absolute candidate gate {:?} ({})",
            candidate.gate.verdict,
            candidate.gate.reasons.join(", ")
        ));
    }
    Ok(ComparisonReport {
        baseline_suite: baseline.protocol.suite_name.clone(),
        candidate_suite: candidate.protocol.suite_name.clone(),
        baseline_git_sha: baseline.protocol.git_sha.clone(),
        candidate_git_sha: candidate.protocol.git_sha.clone(),
        verdict: match (relative, candidate.gate.verdict) {
            (Verdict::Fail, _) => Verdict::Fail,
            (_, Verdict::Pass) => relative,
            (_, absolute) => absolute,
        },
        relative_verdict: Some(relative),
        candidate_verdict: Some(candidate.gate.verdict),
        models: model_rows,
        regressions: all_regressions,
        improvements: all_improvements,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// Training & Fine-Tuning Trajectory Analysis (`EvalSeries`)
// ---------------------------------------------------------------------------

/// One checkpoint observation along a fine-tuning, LoRA, or from-scratch training run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointPoint {
    /// Human-readable checkpoint label (e.g. `"base"`, `"step_500"`, `"step_1000"`).
    pub label: String,
    /// Monotonic training step (`0` for base checkpoint).
    pub step: u64,
    /// Mean identity / subject preservation score (`face_id` or `subject_sim`) in `[0, 1]`.
    pub identity_score: Option<f64>,
    /// Mean prompt adherence (`VIEScore SC`, 0–10).
    pub adherence_sc: Option<f64>,
    /// Mean primary summary score (equals `adherence_sc` for VIEScore, or preset overall).
    pub overall_o: Option<f64>,
    /// Population pairwise diversity score in `[0, 1]` (higher = less mode collapse).
    pub diversity_score: Option<f64>,
    /// Number of verbatim-copy collapse flags at this checkpoint.
    pub copy_paste_flags: usize,
    /// Overall pass rate in `[0, 1]`.
    pub pass_rate: f64,
}

impl CheckpointPoint {
    /// Extract a [`CheckpointPoint`] from one [`ModelAggregate`].
    pub fn from_aggregate(label: impl Into<String>, step: u64, agg: &ModelAggregate) -> Self {
        let identity_score = agg
            .face_id
            .as_ref()
            .or(agg.subject_sim.as_ref())
            .map(|s| s.mean);
        Self {
            label: label.into(),
            step,
            identity_score,
            adherence_sc: agg.vlm_sc.as_ref().map(|s| s.mean),
            overall_o: agg.vlm_overall.as_ref().map(|s| s.mean),
            diversity_score: agg.diversity.as_ref().map(|d| d.diversity_score),
            copy_paste_flags: agg
                .flag_counts
                .get(&FailureFlag::VerbatimCopy)
                .copied()
                .unwrap_or(0),
            pass_rate: agg.pass_rate,
        }
    }
}

/// Ordered series of checkpoints across a fine-tuning or training sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalSeries {
    pub series_name: String,
    pub checkpoints: Vec<CheckpointPoint>,
}

/// Diagnostic warning emitted when a fine-tuning/training checkpoint exhibits overfitting or
/// mode collapse.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryAlert {
    pub checkpoint: String,
    pub step: u64,
    pub kind: String,
    pub detail: String,
}

/// Structured multi-checkpoint Pareto & overfitting analysis produced by [`analyze_trajectory`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryReport {
    pub series_name: String,
    pub checkpoints: Vec<CheckpointPoint>,
    /// Labels of checkpoints on the Pareto frontier over `(identity_score, adherence_sc)`.
    pub pareto_frontier: Vec<String>,
    /// Recommended best checkpoint (highest composite `overall_o` or balanced score on the Pareto
    /// frontier without copy-paste/collapse alerts).
    pub recommended_checkpoint: Option<String>,
    /// Overfitting, adherence-drop, diversity-collapse, or verbatim-copy alerts.
    pub alerts: Vec<TrajectoryAlert>,
}

/// Analyze a fine-tuning / LoRA / training checkpoint series to find Pareto-optimal checkpoints
/// and detect overfitting or mode collapse.
pub fn analyze_trajectory(series: &EvalSeries) -> TrajectoryReport {
    let mut checkpoints = series.checkpoints.clone();
    checkpoints.sort_by_key(|c| c.step);

    // 1. Pareto frontier over (identity, adherence_sc)
    let mut pareto_frontier = Vec::new();
    for (i, a) in checkpoints.iter().enumerate() {
        let dominated = checkpoints.iter().enumerate().any(|(j, b)| {
            if i == j {
                return false;
            }
            let a_id = a.identity_score.unwrap_or(0.0);
            let b_id = b.identity_score.unwrap_or(0.0);
            let a_sc = a.adherence_sc.unwrap_or(0.0);
            let b_sc = b.adherence_sc.unwrap_or(0.0);

            let ge_all = b_id >= a_id && b_sc >= a_sc;
            let gt_any = b_id > a_id || b_sc > a_sc;
            ge_all && gt_any
        });
        if !dominated {
            pareto_frontier.push(a.label.clone());
        }
    }

    // 2. Overfitting & mode-collapse alerts relative to step-0 / baseline checkpoint
    let mut alerts = Vec::new();
    if let Some(base) = checkpoints.first() {
        for ckpt in checkpoints.iter().skip(1) {
            // Overfitting signature: identity rises noticeably while prompt adherence (SC) drops sharply
            if let (Some(b_id), Some(c_id), Some(b_sc), Some(c_sc)) = (
                base.identity_score,
                ckpt.identity_score,
                base.adherence_sc,
                ckpt.adherence_sc,
            ) && (c_id - b_id) >= 0.05
                && (b_sc - c_sc) >= 1.0
            {
                alerts.push(TrajectoryAlert {
                    checkpoint: ckpt.label.clone(),
                    step: ckpt.step,
                    kind: "overfitting_adherence_drop".to_owned(),
                    detail: format!(
                        "identity rose {b_id:.3}->{c_id:.3} while prompt adherence SC dropped {b_sc:.2}->{c_sc:.2}"
                    ),
                });
            }

            // Mode-collapse signature: diversity drops > 35% vs baseline or below 0.12
            if let Some(c_div) = ckpt.diversity_score {
                let rel_drop = base
                    .diversity_score
                    .filter(|&b| b > 0.05)
                    .is_some_and(|b| c_div < b * 0.65);
                if c_div < 0.12 || rel_drop {
                    alerts.push(TrajectoryAlert {
                        checkpoint: ckpt.label.clone(),
                        step: ckpt.step,
                        kind: "mode_collapse_diversity".to_owned(),
                        detail: format!(
                            "diversity_score={c_div:.3} (baseline={:?})",
                            base.diversity_score
                        ),
                    });
                }
            }

            if ckpt.copy_paste_flags > base.copy_paste_flags {
                alerts.push(TrajectoryAlert {
                    checkpoint: ckpt.label.clone(),
                    step: ckpt.step,
                    kind: "verbatim_copy_regression".to_owned(),
                    detail: format!(
                        "copy-paste flags increased {} -> {}",
                        base.copy_paste_flags, ckpt.copy_paste_flags
                    ),
                });
            }
        }
    }

    // 3. Pick recommended checkpoint from Pareto frontier preferring zero alerts & highest composite score
    let alert_labels: BTreeSet<&str> = alerts.iter().map(|a| a.checkpoint.as_str()).collect();
    let frontier_set: BTreeSet<&str> = pareto_frontier.iter().map(String::as_str).collect();

    let recommended_checkpoint = checkpoints
        .iter()
        .filter(|c| frontier_set.contains(c.label.as_str()))
        .max_by(|a, b| {
            let a_clean = !alert_labels.contains(a.label.as_str()) && a.copy_paste_flags == 0;
            let b_clean = !alert_labels.contains(b.label.as_str()) && b.copy_paste_flags == 0;
            a_clean
                .cmp(&b_clean)
                .then_with(|| checkpoint_composite(a).total_cmp(&checkpoint_composite(b)))
        })
        .map(|c| c.label.clone());

    TrajectoryReport {
        series_name: series.series_name.clone(),
        checkpoints,
        pareto_frontier,
        recommended_checkpoint,
        alerts,
    }
}

fn checkpoint_composite(c: &CheckpointPoint) -> f64 {
    let o = c.overall_o.unwrap_or(0.0);
    let id = c.identity_score.unwrap_or(0.0) * 10.0;
    let div = c.diversity_score.unwrap_or(0.5) * 2.0;
    o + 0.35 * id + 0.15 * div + c.pass_rate
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}
