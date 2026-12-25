//! Optimal bipartite (Hungarian / Kuhn-Munkres) multi-face reference-to-target matching.
//!
//! Handles 1-to-1, N-to-N, and N-to-M scenes with:
//! - Pluggable [`FaceEmbedder`] (e.g., 512-D ArcFace embeddings),
//! - Optional gentle left-to-right spatial tie-breaking that preserves left/right swap invariance
//!   whenever embeddings distinguish identities,
//! - Pre-assignment similarity thresholding so background bystanders never steal valid matches.

use serde::{Deserialize, Serialize};
use strassen_media::RgbImage;

use super::yunet::DetectedFace;
use crate::{EvalError, Result};

/// Pluggable face embedding extractor for [`crate::metrics::face_id::FaceIdScorer`].
///
/// Implementations may return raw or unit-normalized vectors (e.g., 512-D ArcFace embeddings);
/// [`cosine_similarity`] normalizes defensively.
pub trait FaceEmbedder {
    /// Extract an identity descriptor for a face given its cropped RGB image and coordinates
    /// inside that crop.
    fn embed(&self, face_crop: &RgbImage, face_in_crop: &DetectedFace) -> Result<Vec<f32>>;
}

/// Cosine similarity between two equal-length embeddings in `[-1.0, 1.0]`.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(EvalError::Config(format!(
            "embedding dimension mismatch: {} != {}",
            a.len(),
            b.len()
        )));
    }
    if a.is_empty() {
        return Ok(0.0);
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        if !xf.is_finite() || !yf.is_finite() {
            return Err(EvalError::Config(
                "embedding contains non-finite value".into(),
            ));
        }
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-24 {
        Ok(0.0)
    } else {
        Ok((dot / denom).clamp(-1.0, 1.0) as f32)
    }
}

/// Configuration for [`match_faces_with_embeddings`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatcherConfig {
    /// Minimum cosine similarity required to accept a reference ↔ target match.
    /// Targets below this threshold remain unmatched (bystander protection). Default `0.35`.
    pub min_similarity: f32,
    /// Small spatial left-to-right ordering tie-break weight (default `0.02`).
    /// Keeps left/right swap invariance intact whenever embeddings distinguish people while
    /// deterministically breaking exact similarity ties.
    pub spatial_tiebreak_weight: f32,
}

impl Default for MatcherConfig {
    fn default() -> Self {
        Self {
            min_similarity: 0.35,
            spatial_tiebreak_weight: 0.02,
        }
    }
}

impl MatcherConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.min_similarity.is_finite() || !(-1.0..=1.0).contains(&self.min_similarity) {
            return Err(EvalError::Config(format!(
                "MatcherConfig min_similarity must be finite in [-1.0, 1.0], got {}",
                self.min_similarity
            )));
        }
        if !self.spatial_tiebreak_weight.is_finite() || self.spatial_tiebreak_weight < 0.0 {
            return Err(EvalError::Config(format!(
                "MatcherConfig spatial_tiebreak_weight must be finite and >= 0.0, got {}",
                self.spatial_tiebreak_weight
            )));
        }
        Ok(())
    }
}

/// A single accepted reference-to-target face assignment.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FaceMatch {
    /// Index into the reference faces slice.
    pub ref_index: usize,
    /// Index into the target detected faces slice.
    pub target_index: usize,
    /// Raw embedding cosine similarity in `[-1.0, 1.0]`.
    pub similarity: f32,
    /// Effective assignment score including any spatial tie-break bonus.
    pub score: f32,
}

/// Result of multi-face bipartite matching.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchReport {
    /// Accepted `(ref_index, target_index)` pairs sorted by `ref_index`.
    pub matches: Vec<FaceMatch>,
    /// Reference indices that had no valid match above `min_similarity`.
    pub unmatched_refs: Vec<usize>,
    /// Target face indices (e.g. background bystanders) left untouched.
    pub unmatched_targets: Vec<usize>,
}

fn normalized_positions(n: usize, explicit: Option<&[f32]>, label: &str) -> Result<Vec<f32>> {
    if let Some(pos) = explicit {
        if pos.len() != n {
            return Err(EvalError::Config(format!(
                "{label} length {} != expected {n}",
                pos.len()
            )));
        }
        let mut out = Vec::with_capacity(n);
        for (idx, &x) in pos.iter().enumerate() {
            if !x.is_finite() {
                return Err(EvalError::Config(format!(
                    "{label}[{idx}] must be finite, got {x}"
                )));
            }
            out.push(x.clamp(0.0, 1.0));
        }
        return Ok(out);
    }
    if n <= 1 {
        return Ok(vec![0.5; n]);
    }
    Ok((0..n).map(|i| (i as f32) / ((n - 1) as f32)).collect())
}

/// Optimal bipartite (Hungarian) assignment directly from precomputed reference and target
/// embeddings.
pub fn match_faces_with_embeddings(
    ref_embeddings: &[Vec<f32>],
    target_embeddings: &[Vec<f32>],
    ref_x_positions: Option<&[f32]>,
    target_x_positions: Option<&[f32]>,
    cfg: &MatcherConfig,
) -> Result<MatchReport> {
    cfg.validate()?;
    let n_ref = ref_embeddings.len();
    let n_tgt = target_embeddings.len();
    if n_ref == 0 || n_tgt == 0 {
        return Ok(MatchReport {
            matches: Vec::new(),
            unmatched_refs: (0..n_ref).collect(),
            unmatched_targets: (0..n_tgt).collect(),
        });
    }

    let ref_pos = normalized_positions(n_ref, ref_x_positions, "ref_x_positions")?;
    let tgt_pos = normalized_positions(n_tgt, target_x_positions, "target_x_positions")?;

    let mut sims = vec![vec![0.0_f32; n_tgt]; n_ref];
    let mut scores = vec![vec![0.0_f64; n_tgt]; n_ref];
    let mut rewards = vec![vec![0.0_f64; n_tgt]; n_ref];
    let shift = 1.0 - f64::from(cfg.min_similarity.min(0.0));
    let mut max_reward = 0.0_f64;

    for i in 0..n_ref {
        for j in 0..n_tgt {
            let sim = cosine_similarity(&ref_embeddings[i], &target_embeddings[j])?;
            sims[i][j] = sim;
            let spatial_bonus = f64::from(cfg.spatial_tiebreak_weight)
                * (1.0 - f64::from((ref_pos[i] - tgt_pos[j]).abs()));
            let effective = f64::from(sim) + spatial_bonus;
            scores[i][j] = effective;
            if sim >= cfg.min_similarity {
                // Strictly positive reward for valid matches; disallowed edges stay at 0.0 so a
                // below-threshold bystander can never steal a valid assignment.
                let rew = (f64::from(sim) + shift + spatial_bonus).max(1e-6);
                rewards[i][j] = rew;
                if rew > max_reward {
                    max_reward = rew;
                }
            }
        }
    }

    // Pad to square K x K where dummy rows/cols carry reward 0.0 (cost = max_reward).
    let k = n_ref.max(n_tgt);
    let mut cost = vec![vec![max_reward; k]; k];
    for i in 0..n_ref {
        for j in 0..n_tgt {
            cost[i][j] = (max_reward - rewards[i][j]).max(0.0);
        }
    }

    let assignment = hungarian_min_cost(&cost);
    let mut matches = Vec::new();
    let mut matched_ref = vec![false; n_ref];
    let mut matched_tgt = vec![false; n_tgt];

    for (i, &j) in assignment.iter().enumerate().take(n_ref) {
        if j < n_tgt && sims[i][j] >= cfg.min_similarity {
            matched_ref[i] = true;
            matched_tgt[j] = true;
            matches.push(FaceMatch {
                ref_index: i,
                target_index: j,
                similarity: sims[i][j],
                score: scores[i][j] as f32,
            });
        }
    }

    let unmatched_refs = (0..n_ref).filter(|&i| !matched_ref[i]).collect();
    let unmatched_targets = (0..n_tgt).filter(|&j| !matched_tgt[j]).collect();

    Ok(MatchReport {
        matches,
        unmatched_refs,
        unmatched_targets,
    })
}

/// Exact `O(n^3)` Hungarian / Kuhn-Munkres minimum-cost square assignment.
///
/// Returns `row_to_col` of length `n` where `row_to_col[i]` is the assigned column for row `i`.
fn hungarian_min_cost(cost: &[Vec<f64>]) -> Vec<usize> {
    let n = cost.len();
    if n == 0 {
        return Vec::new();
    }
    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];

        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;

            for j in 1..=n {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }

            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }

            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }

        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut row_to_col = vec![0usize; n];
    for j in 1..=n {
        if p[j] != 0 {
            row_to_col[p[j] - 1] = j - 1;
        }
    }
    row_to_col
}
