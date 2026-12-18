//! Pure-Rust identity anchor, held-out photo similarity, match-rate curve (`[0.4..=0.8]`),
//! anti-copy-paste guard, and 16-frame video motion-paired identity evaluation harness
//! (`xs-265` R9).
//!
//! Supports two complementary workflows with zero external dependencies:
//! 1. **Native Strassen FaceID mode:** runs YuNet + ArcFace (and optional AdaFace IR-ResNet
//!    weights) directly on reference images, held-out photos, generated images, or 16-frame video
//!    clips extracted via `ffmpeg`.
//! 2. **JSON Embedding Bundle mode:** aggregates precomputed ArcFace (and optional AdaFace)
//!    embedding vectors from JSON into an L2-normalized mean-embedding anchor, evaluates held-out
//!    similarity, copy-paste gating, and match-rate curves at `[0.4, 0.5, 0.6, 0.7, 0.8]`
//!    completely offline without model weights on disk.

use std::fmt::Write as _;
use std::path::Path;

use face_detailer::{FaceDetector, FaceEmbedder};
use serde::{Deserialize, Serialize};
use strassen_media::RgbImage;

use crate::metrics::edit_probe::{EditProbeConfig, probe_copy_paste_against_refs};
use crate::metrics::face_id::{FaceIdScorer, select_primary_face};
use crate::metrics::similarity::cosine_similarity_f64;
use crate::metrics::video::{
    STATIC_VIDEO_MOTION_THRESHOLD, VIDEO_IDENTITY_PROTOCOL_FRAMES, VideoEvalConfig,
    VideoExtractionOutcome, VideoMotionMetrics, compute_video_motion_amplitude, extract_video_data,
};
use crate::{EvalError, Result};

/// Canonical cosine similarity thresholds for the identity match-rate curve (`xs-265` R9 /
/// arXiv 2609.04151).
pub const DEFAULT_IDENTITY_THRESHOLDS: [f64; 5] = [0.4, 0.5, 0.6, 0.7, 0.8];

/// One threshold operating point on a [`MatchRateCurve`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchRatePoint {
    /// Cosine similarity threshold (e.g. `0.4`, `0.5`, `0.6`, `0.7`, `0.8`).
    pub threshold: f64,
    /// Number of samples/frames whose similarity met or exceeded `threshold`.
    pub matched_count: usize,
    /// Match rate over ALL evaluated samples/frames (`matched_count / sample_count`, counting
    /// missed-face frames as misses).
    pub match_rate: f64,
    /// Conditional match rate over samples/frames where a face was detected
    /// (`matched_count / detected_count`).
    pub detected_match_rate: f64,
}

/// Complete match-rate curve and detection-coverage summary over a set of candidate samples or
/// video keyframes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchRateCurve {
    /// Total samples/frames evaluated.
    pub sample_count: usize,
    /// Samples/frames with a valid similarity score.
    pub detected_count: usize,
    /// Samples/frames with missing/undected faces (`sample_count - detected_count`).
    pub missed_count: usize,
    /// Fraction of samples/frames with a detected face (`detected_count / sample_count`).
    pub detection_coverage: f64,
    /// Mean similarity across detected samples only (`None` if `detected_count == 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_detected_similarity: Option<f64>,
    /// Coverage-weighted mean similarity across ALL samples (missed faces contribute `0.0`).
    pub mean_all_similarity: f64,
    /// Minimum similarity across detected samples.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_detected_similarity: Option<f64>,
    /// Maximum similarity across detected samples.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_detected_similarity: Option<f64>,
    /// Normalized trapezoidal area under `match_rate(threshold)` in `[0.0, 1.0]`.
    pub auc: f64,
    /// Per-threshold match-rate points in ascending threshold order.
    pub points: Vec<MatchRatePoint>,
}

/// L2-normalized mean-embedding identity anchor computed over all valid reference photos of a
/// subject (`xs-265` R9).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdentityAnchor {
    /// Backbone label (e.g. `"arcface"`, `"adaface"`).
    pub backbone: String,
    /// Total reference inputs supplied.
    pub reference_count: usize,
    /// Number of valid references contributing to the anchor.
    pub valid_reference_count: usize,
    /// Dimensionality of each embedding vector.
    pub embedding_dim: usize,
    /// Unit-norm mean embedding across all valid references.
    pub anchor_embedding: Vec<f64>,
    /// Mean pairwise cosine similarity among the reference embeddings themselves (when `>= 2`
    /// valid references exist), measuring reference-set coherence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intra_reference_mean_sim: Option<f64>,
}

/// Per-output or per-video-frame identity, held-out similarity, and copy-paste diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdentitySampleScore {
    pub id: String,
    pub detected_faces: usize,
    /// Primary (ArcFace) cosine similarity against the multi-reference mean anchor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_similarity: Option<f64>,
    /// Optional secondary (AdaFace) cosine similarity against the AdaFace multi-reference anchor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaface_anchor_similarity: Option<f64>,
    /// Mean of ArcFace and AdaFace anchor similarities when both backbones are present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fused_anchor_similarity: Option<f64>,
    /// Maximum similarity against any individual input reference photo.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ref_similarity: Option<f64>,
    /// Minimum similarity against any individual input reference photo.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_ref_similarity: Option<f64>,
    /// Mean similarity across all valid individual input reference photos.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_ref_similarity: Option<f64>,
    /// Cosine similarity against held-out photo(s) NOT supplied to the generator (WithAnyone
    /// protocol).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_similarity: Option<f64>,
    /// Optional AdaFace cosine similarity against held-out photo(s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaface_held_out_similarity: Option<f64>,
    /// `max_ref_similarity - held_out_similarity`: a large gap alongside high SSIM indicates
    /// reference copy-paste rather than true identity generalization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy_paste_gap: Option<f64>,
    /// Worst (highest) luminance SSIM against any input reference image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy_paste_ssim: Option<f64>,
    /// Lowest mean CIE76 Lab ΔE against any input reference image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy_paste_delta_e: Option<f64>,
    /// `true` when pixel copy-paste guard fired against any input reference image.
    pub is_copy_paste: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy_paste_reason: Option<String>,
    /// Copy-paste-gated anchor similarity: `0.0` if `is_copy_paste`, else
    /// `fused_anchor_similarity.or(anchor_similarity)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_anchor_similarity: Option<f64>,
}

/// One candidate output or video frame in an offline [`IdentityEmbeddingBundle`] JSON file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdentityEmbeddingSample {
    /// Sample or frame identifier (e.g. `"output_01"`, `"frame_00"`).
    pub id: String,
    /// Primary (ArcFace) embedding (`None` when no face was detected in this output/frame).
    #[serde(default)]
    pub embedding: Option<Vec<f64>>,
    /// Optional secondary (AdaFace) embedding.
    #[serde(default)]
    pub adaface_embedding: Option<Vec<f64>>,
    /// Number of faces detected in this output/frame (defaults to `1` if `embedding.is_some()` else `0`).
    #[serde(default)]
    pub detected_faces: Option<usize>,
    /// Optional pixel SSIM against the closest input reference image.
    #[serde(default)]
    pub copy_paste_ssim: Option<f64>,
    /// Optional mean CIE76 Lab ΔE against the closest input reference image.
    #[serde(default)]
    pub copy_paste_delta_e: Option<f64>,
}

/// Offline JSON embedding bundle accepted by [`score_identity_embedding_bundle`] and
/// `cozy-eval identity-probe --embeddings-json <FILE>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdentityEmbeddingBundle {
    /// Optional backbone label (defaults to `"arcface"` or `"arcface+adaface"`).
    #[serde(default)]
    pub backbone: Option<String>,
    /// Primary (ArcFace) embeddings for all input references.
    pub references: Vec<Vec<f64>>,
    /// Optional AdaFace embeddings for all input references.
    #[serde(default)]
    pub adaface_references: Vec<Vec<f64>>,
    /// Optional primary (ArcFace) embeddings for held-out photo(s) NOT given to the generator.
    #[serde(default)]
    pub held_out: Vec<Vec<f64>>,
    /// Optional AdaFace embeddings for held-out photo(s).
    #[serde(default)]
    pub adaface_held_out: Vec<Vec<f64>>,
    /// Candidate outputs or video frames to score against the anchor.
    pub outputs: Vec<IdentityEmbeddingSample>,
    /// Optional precomputed motion amplitude in `[0.0, 1.0]` when scoring a video embedding trace.
    #[serde(default)]
    pub motion_amplitude: Option<f64>,
}

/// Complete report emitted by [`score_identity_images`], [`score_identity_video`],
/// [`score_identity_embedding_bundle`], and `cozy-eval identity-probe`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdentityProbeReport {
    /// Evaluation mode (`"image"`, `"video"`, or `"embeddings-json"`).
    pub mode: String,
    /// Active identity backbones (e.g. `["arcface"]` or `["arcface", "adaface"]`).
    pub backbones: Vec<String>,
    /// Total reference inputs provided.
    pub reference_count: usize,
    /// References with a detectable/valid face embedding.
    pub valid_reference_count: usize,
    /// Total held-out photos/embeddings provided.
    pub held_out_count: usize,
    /// Mean pairwise cosine similarity among valid references.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intra_reference_mean_sim: Option<f64>,
    /// Match-rate curve using raw anchor similarities (primary/fused).
    pub anchor_match_curve: MatchRateCurve,
    /// Match-rate curve using copy-paste-gated effective similarities (`0.0` on copy-paste).
    pub effective_match_curve: MatchRateCurve,
    /// Optional match-rate curve against held-out photo(s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_match_curve: Option<MatchRateCurve>,
    /// Optional AdaFace-only anchor match-rate curve when AdaFace is active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaface_match_curve: Option<MatchRateCurve>,
    /// Number of candidate outputs/frames flagged as copy-paste of an input reference.
    pub copy_paste_count: usize,
    /// Fraction of candidate outputs/frames flagged as copy-paste.
    pub copy_paste_rate: f64,
    /// Number of candidate outputs/frames with more detected faces than expected.
    pub extra_face_samples: usize,
    /// Motion amplitude diagnostics when evaluating video clips.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_motion: Option<VideoMotionMetrics>,
    /// Per-sample or per-frame detailed scores.
    pub samples: Vec<IdentitySampleScore>,
    /// Actionable harness warnings (copy-paste, low detection coverage, static video, etc.).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------------------
// Anchor & Match-Rate Curve Math
// ---------------------------------------------------------------------------

/// Return the L2-normalized copy of `vec`, or `None` if `vec` is empty, non-finite, or zero-norm.
pub fn l2_normalize(vec: &[f64]) -> Option<Vec<f64>> {
    if vec.is_empty() || vec.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let norm = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !norm.is_finite() || norm < 1e-12 {
        return None;
    }
    Some(vec.iter().map(|v| v / norm).collect())
}

/// Build an L2-normalized mean-embedding [`IdentityAnchor`] from all valid reference embeddings.
pub fn build_identity_anchor(backbone: &str, embeddings: &[Vec<f64>]) -> Result<IdentityAnchor> {
    if embeddings.is_empty() {
        return Err(EvalError::Config(format!(
            "cannot build `{backbone}` identity anchor from 0 reference embeddings"
        )));
    }
    let mut normalized: Vec<Vec<f64>> = Vec::with_capacity(embeddings.len());
    let mut dim: Option<usize> = None;
    for emb in embeddings {
        if let Some(u) = l2_normalize(emb) {
            if let Some(expected_dim) = dim {
                if u.len() != expected_dim {
                    return Err(EvalError::Config(format!(
                        "`{backbone}` reference embedding dim mismatch: expected {expected_dim}, got {}",
                        u.len()
                    )));
                }
            } else {
                dim = Some(u.len());
            }
            normalized.push(u);
        }
    }
    let Some(embedding_dim) = dim else {
        return Err(EvalError::Metric(format!(
            "no valid finite non-zero `{backbone}` reference embeddings found"
        )));
    };

    let mut mean = vec![0.0_f64; embedding_dim];
    for u in &normalized {
        for (acc, &v) in mean.iter_mut().zip(u.iter()) {
            *acc += v;
        }
    }
    let inv_n = 1.0 / (normalized.len() as f64);
    for acc in &mut mean {
        *acc *= inv_n;
    }
    let anchor_embedding = l2_normalize(&mean).ok_or_else(|| {
        EvalError::Metric(format!(
            "`{backbone}` reference embeddings cancelled to near-zero mean anchor"
        ))
    })?;

    let intra_reference_mean_sim = if normalized.len() >= 2 {
        let mut sum = 0.0_f64;
        let mut pairs = 0usize;
        for (i, emb_a) in normalized.iter().enumerate() {
            for emb_b in &normalized[(i + 1)..] {
                sum += cosine_similarity_f64(emb_a, emb_b);
                pairs += 1;
            }
        }
        Some(round4(sum / (pairs.max(1) as f64)))
    } else {
        None
    };

    Ok(IdentityAnchor {
        backbone: backbone.to_owned(),
        reference_count: embeddings.len(),
        valid_reference_count: normalized.len(),
        embedding_dim,
        anchor_embedding,
        intra_reference_mean_sim,
    })
}

/// Compute a [`MatchRateCurve`] over `similarities` at the sorted `thresholds` (defaults to
/// [`DEFAULT_IDENTITY_THRESHOLDS`] `[0.4, 0.5, 0.6, 0.7, 0.8]` when `thresholds` is empty).
///
/// Missed detections (`None`) remain in `sample_count` and count as misses (`0.0`) in both
/// `mean_all_similarity` and `match_rate` so missing faces cannot hide behind detected-only means.
pub fn compute_match_rate_curve(
    similarities: &[Option<f64>],
    thresholds: &[f64],
) -> MatchRateCurve {
    let mut thrs: Vec<f64> = if thresholds.is_empty() {
        DEFAULT_IDENTITY_THRESHOLDS.to_vec()
    } else {
        thresholds
            .iter()
            .copied()
            .filter(|t| t.is_finite())
            .collect()
    };
    if thrs.is_empty() {
        thrs = DEFAULT_IDENTITY_THRESHOLDS.to_vec();
    }
    thrs.sort_by(f64::total_cmp);

    let sample_count = similarities.len();
    let mut detected_vals: Vec<f64> = Vec::with_capacity(sample_count);
    for s in similarities {
        if let Some(v) = *s
            && v.is_finite()
        {
            detected_vals.push(v);
        }
    }
    let detected_count = detected_vals.len();
    let missed_count = sample_count.saturating_sub(detected_count);
    let detection_coverage = if sample_count > 0 {
        round4((detected_count as f64) / (sample_count as f64))
    } else {
        0.0
    };

    let sum: f64 = detected_vals.iter().sum();
    let mean_detected_similarity = if detected_count > 0 {
        Some(round4(sum / (detected_count as f64)))
    } else {
        None
    };
    let mean_all_similarity = if sample_count > 0 {
        round4(sum / (sample_count as f64))
    } else {
        0.0
    };
    let min_detected_similarity = detected_vals
        .iter()
        .copied()
        .min_by(f64::total_cmp)
        .map(round4);
    let max_detected_similarity = detected_vals
        .iter()
        .copied()
        .max_by(f64::total_cmp)
        .map(round4);

    let mut points = Vec::with_capacity(thrs.len());
    for &t in &thrs {
        let matched = detected_vals.iter().filter(|&&v| v >= t).count();
        let match_rate = if sample_count > 0 {
            round4((matched as f64) / (sample_count as f64))
        } else {
            0.0
        };
        let detected_match_rate = if detected_count > 0 {
            round4((matched as f64) / (detected_count as f64))
        } else {
            0.0
        };
        points.push(MatchRatePoint {
            threshold: round4(t),
            matched_count: matched,
            match_rate,
            detected_match_rate,
        });
    }

    let auc = compute_curve_auc(&points);
    MatchRateCurve {
        sample_count,
        detected_count,
        missed_count,
        detection_coverage,
        mean_detected_similarity,
        mean_all_similarity,
        min_detected_similarity,
        max_detected_similarity,
        auc: round4(auc),
        points,
    }
}

fn compute_curve_auc(points: &[MatchRatePoint]) -> f64 {
    if points.is_empty() {
        return 0.0;
    }
    if points.len() == 1 {
        return points[0].match_rate;
    }
    let span = points.last().unwrap().threshold - points.first().unwrap().threshold;
    if span <= 1e-12 {
        return points.iter().map(|p| p.match_rate).sum::<f64>() / (points.len() as f64);
    }
    let mut area = 0.0_f64;
    for pair in points.windows(2) {
        let dt = (pair[1].threshold - pair[0].threshold).max(0.0);
        area += 0.5 * (pair[0].match_rate + pair[1].match_rate) * dt;
    }
    (area / span).clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Offline JSON Embedding Bundle Scoring
// ---------------------------------------------------------------------------

/// Score an offline [`IdentityEmbeddingBundle`] (ArcFace + optional AdaFace embeddings, optional
/// held-out embeddings, optional copy-paste SSIM/ΔE metadata, and optional video motion amplitude).
pub fn score_identity_embedding_bundle(
    bundle: &IdentityEmbeddingBundle,
    thresholds: &[f64],
    edit_cfg: &EditProbeConfig,
) -> Result<IdentityProbeReport> {
    if bundle.references.is_empty() {
        return Err(EvalError::Config(
            "identity embedding bundle requires at least one reference embedding".into(),
        ));
    }
    if bundle.outputs.is_empty() {
        return Err(EvalError::Config(
            "identity embedding bundle requires at least one candidate output".into(),
        ));
    }

    let primary_name = bundle.backbone.as_deref().unwrap_or("arcface");
    let primary_anchor = build_identity_anchor(primary_name, &bundle.references)?;
    let norm_refs: Vec<Vec<f64>> = bundle
        .references
        .iter()
        .filter_map(|e| l2_normalize(e))
        .collect();
    let held_out_anchor = if bundle.held_out.is_empty() {
        None
    } else {
        let anchor = build_identity_anchor("held_out", &bundle.held_out)?;
        if anchor.embedding_dim != primary_anchor.embedding_dim {
            return Err(EvalError::Config(format!(
                "`held_out` embedding dim {} does not match `{primary_name}` reference dim {}",
                anchor.embedding_dim, primary_anchor.embedding_dim
            )));
        }
        Some(anchor)
    };

    let adaface_anchor = if bundle.adaface_references.is_empty() {
        None
    } else {
        Some(build_identity_anchor(
            "adaface",
            &bundle.adaface_references,
        )?)
    };
    let adaface_held_out_anchor = if bundle.adaface_held_out.is_empty() {
        None
    } else {
        let anchor = build_identity_anchor("adaface_held_out", &bundle.adaface_held_out)?;
        if let Some(ref ada_ref) = adaface_anchor
            && anchor.embedding_dim != ada_ref.embedding_dim
        {
            return Err(EvalError::Config(format!(
                "`adaface_held_out` embedding dim {} does not match `adaface` reference dim {}",
                anchor.embedding_dim, ada_ref.embedding_dim
            )));
        }
        Some(anchor)
    };

    let mut backbones = vec![primary_name.to_owned()];
    if adaface_anchor.is_some() {
        backbones.push("adaface".to_owned());
    }

    let mut samples = Vec::with_capacity(bundle.outputs.len());
    for item in &bundle.outputs {
        let primary_emb = item.embedding.as_deref().and_then(l2_normalize);
        if let Some(ref e) = primary_emb
            && e.len() != primary_anchor.embedding_dim
        {
            return Err(EvalError::Config(format!(
                "output `{}` `{primary_name}` embedding dim {} does not match reference dim {}",
                item.id,
                e.len(),
                primary_anchor.embedding_dim
            )));
        }
        let ada_emb = item.adaface_embedding.as_deref().and_then(l2_normalize);
        if let (Some(ada_ref), Some(e)) = (&adaface_anchor, &ada_emb)
            && e.len() != ada_ref.embedding_dim
        {
            return Err(EvalError::Config(format!(
                "output `{}` `adaface` embedding dim {} does not match reference dim {}",
                item.id,
                e.len(),
                ada_ref.embedding_dim
            )));
        }
        let detected_faces = item
            .detected_faces
            .unwrap_or_else(|| usize::from(primary_emb.is_some() || ada_emb.is_some()));

        let anchor_sim = primary_emb.as_deref().map(|e| {
            round4(cosine_similarity_f64(&primary_anchor.anchor_embedding, e))
        });
        let ada_anchor_sim = match (&adaface_anchor, &ada_emb) {
            (Some(anchor), Some(e)) => {
                Some(round4(cosine_similarity_f64(&anchor.anchor_embedding, e)))
            }
            _ => None,
        };
        let fused_anchor_sim = match (anchor_sim, ada_anchor_sim) {
            (Some(a), Some(b)) => Some(round4(0.5 * (a + b))),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        let (max_ref, min_ref, mean_ref) = if let Some(ref e) = primary_emb {
            ref_similarity_stats(&norm_refs, e)
        } else {
            (None, None, None)
        };
        let held_out_sim = match (&held_out_anchor, &primary_emb) {
            (Some(h), Some(e)) => Some(round4(cosine_similarity_f64(&h.anchor_embedding, e))),
            _ => None,
        };
        let ada_held_out_sim = match (&adaface_held_out_anchor, &ada_emb) {
            (Some(h), Some(e)) => Some(round4(cosine_similarity_f64(&h.anchor_embedding, e))),
            _ => None,
        };
        let copy_paste_gap = match (max_ref, held_out_sim) {
            (Some(mr), Some(hs)) => Some(round4(mr - hs)),
            _ => None,
        };

        let finite_cp_ssim = item.copy_paste_ssim.filter(|s| s.is_finite());
        let finite_cp_de = item.copy_paste_delta_e.filter(|d| d.is_finite());
        let ssim_hit = finite_cp_ssim.is_some_and(|s| s >= edit_cfg.copy_paste_ssim_threshold);
        let de_hit = finite_cp_de.is_some_and(|d| d < edit_cfg.copy_paste_delta_e_threshold);
        let is_copy_paste = ssim_hit || de_hit;
        let copy_paste_reason = if is_copy_paste {
            let mut parts = Vec::new();
            if let Some(s) = finite_cp_ssim
                && s >= edit_cfg.copy_paste_ssim_threshold
            {
                parts.push(format!(
                    "SSIM={s:.4} >= {:.2}",
                    edit_cfg.copy_paste_ssim_threshold
                ));
            }
            if let Some(d) = finite_cp_de
                && d < edit_cfg.copy_paste_delta_e_threshold
            {
                parts.push(format!(
                    "mean ΔE={d:.2} < {:.2}",
                    edit_cfg.copy_paste_delta_e_threshold
                ));
            }
            Some(parts.join(", "))
        } else {
            None
        };

        let effective = if is_copy_paste {
            fused_anchor_sim.map(|_| 0.0)
        } else {
            fused_anchor_sim
        };

        samples.push(IdentitySampleScore {
            id: item.id.clone(),
            detected_faces,
            anchor_similarity: anchor_sim,
            adaface_anchor_similarity: ada_anchor_sim,
            fused_anchor_similarity: fused_anchor_sim,
            max_ref_similarity: max_ref,
            min_ref_similarity: min_ref,
            mean_ref_similarity: mean_ref,
            held_out_similarity: held_out_sim,
            adaface_held_out_similarity: ada_held_out_sim,
            copy_paste_gap,
            copy_paste_ssim: finite_cp_ssim.map(round4),
            copy_paste_delta_e: finite_cp_de.map(round3),
            is_copy_paste,
            copy_paste_reason,
            effective_anchor_similarity: effective,
        });
    }

    let video_motion = bundle
        .motion_amplitude
        .filter(|amp| amp.is_finite())
        .map(|amp| {
        let clamped = amp.clamp(0.0, 1.0);
        VideoMotionMetrics {
            sampled_frames: bundle.outputs.len(),
            transitions: bundle.outputs.len().saturating_sub(1),
            mean_luma_diff: 0.0,
            mean_luminance_flux: 0.0,
            p90_luminance_flux: 0.0,
            motion_amplitude: round4(clamped),
            frozen_transition_ratio: if clamped < STATIC_VIDEO_MOTION_THRESHOLD {
                1.0
            } else {
                0.0
            },
            is_static_video: clamped < STATIC_VIDEO_MOTION_THRESHOLD,
        }
    });

    Ok(assemble_identity_report(
        "embeddings-json",
        backbones,
        primary_anchor.reference_count,
        primary_anchor.valid_reference_count,
        bundle.held_out.len(),
        primary_anchor.intra_reference_mean_sim,
        1,
        samples,
        video_motion,
        thresholds,
    ))
}

// ---------------------------------------------------------------------------
// Native Strassen Image & 16-Frame Video Identity Scoring
// ---------------------------------------------------------------------------

/// Score one or more generated candidate images against multi-reference identity anchor(s),
/// optional held-out photo(s), and the anti-copy-paste pixel guard.
pub fn score_identity_images<D: FaceDetector, E: FaceEmbedder>(
    references: &[RgbImage],
    held_out: &[RgbImage],
    outputs: &[(String, &RgbImage)],
    scorer: &FaceIdScorer<D, E>,
    adaface_scorer: Option<&FaceIdScorer<D, E>>,
    thresholds: &[f64],
    edit_cfg: &EditProbeConfig,
) -> Result<IdentityProbeReport> {
    score_identity_frames_internal(
        "image",
        references,
        held_out,
        outputs,
        scorer,
        adaface_scorer,
        None,
        thresholds,
        edit_cfg,
    )
}

/// Score a video clip using the 16-frame ConsisID identity protocol paired with pure-Rust
/// luminance-flux motion amplitude (`xs-265` R9).
#[allow(clippy::too_many_arguments)]
pub fn score_identity_video<D: FaceDetector, E: FaceEmbedder>(
    references: &[RgbImage],
    held_out: &[RgbImage],
    video_path: &Path,
    sample_frames: usize,
    scorer: &FaceIdScorer<D, E>,
    adaface_scorer: Option<&FaceIdScorer<D, E>>,
    thresholds: &[f64],
    edit_cfg: &EditProbeConfig,
) -> Result<IdentityProbeReport> {
    let target_frames = if sample_frames == 0 {
        VIDEO_IDENTITY_PROTOCOL_FRAMES
    } else {
        sample_frames.clamp(1, 32)
    };
    let vcfg = VideoEvalConfig {
        keyframe_count: target_frames,
        ..VideoEvalConfig::default()
    };
    let extracted = match extract_video_data(video_path, &vcfg)? {
        VideoExtractionOutcome::Extracted(data) => data,
        VideoExtractionOutcome::ToolUnavailable(msg) => {
            return Err(EvalError::Metric(format!(
                "video identity probe requires ffmpeg/ffprobe: {msg}"
            )));
        }
    };
    let motion = compute_video_motion_amplitude(&extracted.keyframes)?;
    let frame_refs: Vec<(String, &RgbImage)> = extracted
        .keyframes
        .iter()
        .enumerate()
        .map(|(idx, img)| (format!("frame_{idx:02}"), img))
        .collect();

    score_identity_frames_internal(
        "video",
        references,
        held_out,
        &frame_refs,
        scorer,
        adaface_scorer,
        Some(motion),
        thresholds,
        edit_cfg,
    )
}

#[allow(clippy::too_many_arguments)]
fn score_identity_frames_internal<D: FaceDetector, E: FaceEmbedder>(
    mode: &str,
    references: &[RgbImage],
    held_out: &[RgbImage],
    outputs: &[(String, &RgbImage)],
    scorer: &FaceIdScorer<D, E>,
    adaface_scorer: Option<&FaceIdScorer<D, E>>,
    video_motion: Option<VideoMotionMetrics>,
    thresholds: &[f64],
    edit_cfg: &EditProbeConfig,
) -> Result<IdentityProbeReport> {
    if references.is_empty() {
        return Err(EvalError::Config(
            "identity-probe requires at least one --ref image".into(),
        ));
    }
    if outputs.is_empty() {
        return Err(EvalError::Config(
            "identity-probe requires at least one candidate output image or video".into(),
        ));
    }

    let primary_ref_embs = extract_primary_embeddings_f64(references, scorer)?;
    if primary_ref_embs.is_empty() {
        return Err(EvalError::Metric(
            "no detectable face found in any supplied --ref image".into(),
        ));
    }
    let primary_anchor = build_identity_anchor("arcface", &primary_ref_embs)?;
    let norm_refs: Vec<Vec<f64>> = primary_ref_embs
        .iter()
        .filter_map(|e| l2_normalize(e))
        .collect();

    let held_out_embs = extract_primary_embeddings_f64(held_out, scorer)?;
    let held_out_anchor = if held_out_embs.is_empty() {
        None
    } else {
        Some(build_identity_anchor("held_out", &held_out_embs)?)
    };

    let mut backbones = vec!["arcface".to_owned()];
    let (adaface_anchor, adaface_held_out_anchor) = if let Some(ada) = adaface_scorer {
        let ada_refs = extract_primary_embeddings_f64(references, ada)?;
        let ada_anchor = if ada_refs.is_empty() {
            None
        } else {
            backbones.push("adaface".to_owned());
            Some(build_identity_anchor("adaface", &ada_refs)?)
        };
        let ada_ho = extract_primary_embeddings_f64(held_out, ada)?;
        let ada_ho_anchor = if ada_ho.is_empty() {
            None
        } else {
            Some(build_identity_anchor("adaface_held_out", &ada_ho)?)
        };
        (ada_anchor, ada_ho_anchor)
    } else {
        (None, None)
    };

    let mut samples = Vec::with_capacity(outputs.len());
    for (label, out_img) in outputs {
        let out_img: &RgbImage = *out_img;
        let (out_faces, out_embs) = scorer.extract_face_embeddings(out_img)?;
        let detected_faces = out_faces.len();

        // Pick the face in the candidate output that best matches the identity anchor so multi-
        // person scenes evaluate the target person rather than failing if another face is larger.
        let primary_out_emb = select_best_matching_embedding(&out_embs, &primary_anchor.anchor_embedding);
        let anchor_sim = primary_out_emb.as_deref().map(|e| {
            round4(cosine_similarity_f64(&primary_anchor.anchor_embedding, e))
        });

        let ada_out_emb = match (adaface_scorer, &adaface_anchor) {
            (Some(ada), Some(anchor)) => {
                let (_, ada_embs) = ada.extract_face_embeddings(out_img)?;
                select_best_matching_embedding(&ada_embs, &anchor.anchor_embedding)
            }
            _ => None,
        };
        let ada_anchor_sim = match (&adaface_anchor, &ada_out_emb) {
            (Some(anchor), Some(e)) => {
                Some(round4(cosine_similarity_f64(&anchor.anchor_embedding, e)))
            }
            _ => None,
        };

        let fused_anchor_sim = match (anchor_sim, ada_anchor_sim) {
            (Some(a), Some(b)) => Some(round4(0.5 * (a + b))),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        let (max_ref, min_ref, mean_ref) = if let Some(ref e) = primary_out_emb {
            ref_similarity_stats(&norm_refs, e)
        } else {
            (None, None, None)
        };
        let held_out_sim = match (&held_out_anchor, &primary_out_emb) {
            (Some(h), Some(e)) => Some(round4(cosine_similarity_f64(&h.anchor_embedding, e))),
            _ => None,
        };
        let ada_held_out_sim = match (&adaface_held_out_anchor, &ada_out_emb) {
            (Some(h), Some(e)) => Some(round4(cosine_similarity_f64(&h.anchor_embedding, e))),
            _ => None,
        };
        let copy_paste_gap = match (max_ref, held_out_sim) {
            (Some(mr), Some(hs)) => Some(round4(mr - hs)),
            _ => None,
        };

        let cp = probe_copy_paste_against_refs(references, out_img, edit_cfg)?;
        let effective = if cp.is_copy_paste {
            fused_anchor_sim.map(|_| 0.0)
        } else {
            fused_anchor_sim
        };

        samples.push(IdentitySampleScore {
            id: label.clone(),
            detected_faces,
            anchor_similarity: anchor_sim,
            adaface_anchor_similarity: ada_anchor_sim,
            fused_anchor_similarity: fused_anchor_sim,
            max_ref_similarity: max_ref,
            min_ref_similarity: min_ref,
            mean_ref_similarity: mean_ref,
            held_out_similarity: held_out_sim,
            adaface_held_out_similarity: ada_held_out_sim,
            copy_paste_gap,
            copy_paste_ssim: Some(cp.max_ref_ssim),
            copy_paste_delta_e: Some(cp.min_ref_mean_delta_e),
            is_copy_paste: cp.is_copy_paste,
            copy_paste_reason: cp.reason,
            effective_anchor_similarity: effective,
        });
    }

    Ok(assemble_identity_report(
        mode,
        backbones,
        references.len(),
        primary_anchor.valid_reference_count,
        held_out.len(),
        primary_anchor.intra_reference_mean_sim,
        1,
        samples,
        video_motion,
        thresholds,
    ))
}

/// Format an [`IdentityProbeReport`] as concise Markdown for terminal output or PR proof notes.
pub fn render_identity_probe_markdown(report: &IdentityProbeReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Identity Anchor & Match-Rate Probe");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- **Mode / Backbones**: `{}` / `{}`",
        report.mode,
        report.backbones.join(" + ")
    );
    let _ = writeln!(
        out,
        "- **References**: `{}/{}` valid face(s){}, **Held-Out**: `{}`",
        report.valid_reference_count,
        report.reference_count,
        report
            .intra_reference_mean_sim
            .map(|s| format!(" (intra-ref mean cos=`{s:.4}`)"))
            .unwrap_or_default(),
        report.held_out_count
    );
    let _ = writeln!(
        out,
        "- **Detection Coverage**: `{}/{}` (`{:.1}%`), extra-face samples=`{}`",
        report.anchor_match_curve.detected_count,
        report.anchor_match_curve.sample_count,
        report.anchor_match_curve.detection_coverage * 100.0,
        report.extra_face_samples
    );
    let _ = writeln!(
        out,
        "- **Anchor Cosine**: raw mean(all)=`{:.4}` (detected=`{}`), **effective (copy-paste gated)** mean(all)=`{:.4}`, AUC=`{:.4}`",
        report.anchor_match_curve.mean_all_similarity,
        report
            .anchor_match_curve
            .mean_detected_similarity
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "n/a".to_owned()),
        report.effective_match_curve.mean_all_similarity,
        report.effective_match_curve.auc
    );
    if let Some(ref ho) = report.held_out_match_curve {
        let _ = writeln!(
            out,
            "- **Held-Out Similarity**: mean(all)=`{:.4}` (detected=`{}`), AUC=`{:.4}`",
            ho.mean_all_similarity,
            ho.mean_detected_similarity
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "n/a".to_owned()),
            ho.auc
        );
    }
    let _ = writeln!(
        out,
        "- **Copy-Paste Guard**: `{}/{}` flagged (`{:.1}%`)",
        report.copy_paste_count,
        report.samples.len(),
        report.copy_paste_rate * 100.0
    );
    if let Some(ref vm) = report.video_motion {
        let _ = writeln!(
            out,
            "- **Video Motion ({} frames)**: amplitude=`{:.4}`, mean_flux=`{:.3}`, p90_flux=`{:.3}`, luma_diff=`{:.4}`, static_video=`{}`",
            vm.sampled_frames,
            vm.motion_amplitude,
            vm.mean_luminance_flux,
            vm.p90_luminance_flux,
            vm.mean_luma_diff,
            vm.is_static_video
        );
    }
    if !report.warnings.is_empty() {
        let _ = writeln!(out, "- **Warnings**:");
        for w in &report.warnings {
            let _ = writeln!(out, "  - {w}");
        }
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "## Match-Rate Curve");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Threshold | Raw Match Rate (all) | Effective Match Rate (cp-gated) | Detected-Only Rate |"
    );
    let _ = writeln!(out, "|---:|---:|---:|---:|");
    for (raw_pt, eff_pt) in report
        .anchor_match_curve
        .points
        .iter()
        .zip(report.effective_match_curve.points.iter())
    {
        let _ = writeln!(
            out,
            "| {:.2} | {:.1}% ({}/{}) | {:.1}% ({}/{}) | {:.1}% |",
            raw_pt.threshold,
            raw_pt.match_rate * 100.0,
            raw_pt.matched_count,
            report.anchor_match_curve.sample_count,
            eff_pt.match_rate * 100.0,
            eff_pt.matched_count,
            report.effective_match_curve.sample_count,
            raw_pt.detected_match_rate * 100.0
        );
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "## Per-Sample Scores");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Sample | Faces | Anchor Cos | Held-Out Cos | Effective Cos | Max Ref SSIM | Min Ref ΔE | Copy-Paste |"
    );
    let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|:---:|");
    for s in &report.samples {
        let fmt_opt = |v: Option<f64>, prec: usize| -> String {
            v.map(|x| format!("{x:.prec$}"))
                .unwrap_or_else(|| "—".to_owned())
        };
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} | {} | {} | {} |",
            s.id,
            s.detected_faces,
            fmt_opt(s.fused_anchor_similarity.or(s.anchor_similarity), 4),
            fmt_opt(s.held_out_similarity, 4),
            fmt_opt(s.effective_anchor_similarity, 4),
            fmt_opt(s.copy_paste_ssim, 4),
            fmt_opt(s.copy_paste_delta_e, 2),
            if s.is_copy_paste { "YES" } else { "no" }
        );
    }

    out
}

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn assemble_identity_report(
    mode: &str,
    backbones: Vec<String>,
    reference_count: usize,
    valid_reference_count: usize,
    held_out_count: usize,
    intra_reference_mean_sim: Option<f64>,
    expected_faces: usize,
    samples: Vec<IdentitySampleScore>,
    video_motion: Option<VideoMotionMetrics>,
    thresholds: &[f64],
) -> IdentityProbeReport {
    let raw_sims: Vec<Option<f64>> = samples
        .iter()
        .map(|s| s.fused_anchor_similarity.or(s.anchor_similarity))
        .collect();
    let eff_sims: Vec<Option<f64>> = samples
        .iter()
        .map(|s| s.effective_anchor_similarity)
        .collect();
    let anchor_match_curve = compute_match_rate_curve(&raw_sims, thresholds);
    let effective_match_curve = compute_match_rate_curve(&eff_sims, thresholds);

    let has_held_out = samples.iter().any(|s| s.held_out_similarity.is_some());
    let held_out_match_curve = has_held_out.then(|| {
        let ho_sims: Vec<Option<f64>> = samples.iter().map(|s| s.held_out_similarity).collect();
        compute_match_rate_curve(&ho_sims, thresholds)
    });

    let has_adaface = samples
        .iter()
        .any(|s| s.adaface_anchor_similarity.is_some());
    let adaface_match_curve = has_adaface.then(|| {
        let ada_sims: Vec<Option<f64>> = samples
            .iter()
            .map(|s| s.adaface_anchor_similarity)
            .collect();
        compute_match_rate_curve(&ada_sims, thresholds)
    });

    let copy_paste_count = samples.iter().filter(|s| s.is_copy_paste).count();
    let copy_paste_rate = if samples.is_empty() {
        0.0
    } else {
        round4((copy_paste_count as f64) / (samples.len() as f64))
    };
    let extra_face_samples = samples
        .iter()
        .filter(|s| s.detected_faces > expected_faces.max(1))
        .count();

    let mut warnings = Vec::new();
    if copy_paste_count > 0 {
        warnings.push(format!(
            "copy-paste detected in {copy_paste_count}/{} sample(s); effective identity gated to 0.0 for flagged items",
            samples.len()
        ));
    }
    if anchor_match_curve.missed_count > 0 {
        warnings.push(format!(
            "missed face detection in {}/{} sample(s) (coverage={:.1}%)",
            anchor_match_curve.missed_count,
            anchor_match_curve.sample_count,
            anchor_match_curve.detection_coverage * 100.0
        ));
    }
    if extra_face_samples > 0 {
        warnings.push(format!(
            "extra unexpected faces detected in {extra_face_samples}/{} sample(s)",
            samples.len()
        ));
    }
    if let Some(ref vm) = video_motion
        && vm.is_static_video
    {
        warnings.push(format!(
            "static/frozen video detected (motion_amplitude={:.4} < {:.3}); identity score cannot be trusted without motion",
            vm.motion_amplitude, STATIC_VIDEO_MOTION_THRESHOLD
        ));
    }
    if let Some(intra) = intra_reference_mean_sim
        && intra < 0.45
    {
        warnings.push(format!(
            "low intra-reference face coherence (mean cos={intra:.4} < 0.45); check whether references belong to the same person or contain blurred crops"
        ));
    }

    IdentityProbeReport {
        mode: mode.to_owned(),
        backbones,
        reference_count,
        valid_reference_count,
        held_out_count,
        intra_reference_mean_sim,
        anchor_match_curve,
        effective_match_curve,
        held_out_match_curve,
        adaface_match_curve,
        copy_paste_count,
        copy_paste_rate,
        extra_face_samples,
        video_motion,
        samples,
        warnings,
    }
}

fn extract_primary_embeddings_f64<D: FaceDetector, E: FaceEmbedder>(
    images: &[RgbImage],
    scorer: &FaceIdScorer<D, E>,
) -> Result<Vec<Vec<f64>>> {
    let mut out = Vec::new();
    for img in images {
        let (faces, embs) = scorer.extract_face_embeddings(img)?;
        if let Some((idx, _)) = select_primary_face(&faces)
            && let Some(emb) = embs.get(idx)
        {
            out.push(emb.iter().map(|&v| f64::from(v)).collect());
        }
    }
    Ok(out)
}

fn select_best_matching_embedding(embs: &[Vec<f32>], anchor: &[f64]) -> Option<Vec<f64>> {
    let mut best: Option<(f64, Vec<f64>)> = None;
    for emb in embs {
        let f64_vec: Vec<f64> = emb.iter().map(|&v| f64::from(v)).collect();
        let Some(norm) = l2_normalize(&f64_vec) else {
            continue;
        };
        let sim = cosine_similarity_f64(anchor, &norm);
        if best.as_ref().is_none_or(|(b_sim, _)| sim > *b_sim) {
            best = Some((sim, norm));
        }
    }
    best.map(|(_, v)| v)
}

fn ref_similarity_stats(norm_refs: &[Vec<f64>], emb: &[f64]) -> (Option<f64>, Option<f64>, Option<f64>) {
    if norm_refs.is_empty() {
        return (None, None, None);
    }
    let mut max_s = f64::NEG_INFINITY;
    let mut min_s = f64::INFINITY;
    let mut sum_s = 0.0_f64;
    for r in norm_refs {
        let s = cosine_similarity_f64(r, emb);
        if s > max_s {
            max_s = s;
        }
        if s < min_s {
            min_s = s;
        }
        sum_s += s;
    }
    let mean_s = sum_s / (norm_refs.len() as f64);
    (Some(round4(max_s)), Some(round4(min_s)), Some(round4(mean_s)))
}

fn round3(v: f64) -> f64 {
    (v * 1_000.0).round() / 1_000.0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}
