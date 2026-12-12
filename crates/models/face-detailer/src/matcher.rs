//! Optimal bipartite (Hungarian / Kuhn-Munkres) multi-face reference-to-target matching.
//!
//! Handles 1-to-1, N-to-N, and N-to-M scenes (e.g., 2 reference identities inside a 3-person
//! generated scene) with:
//! - Pluggable [`FaceEmbedder`] (e.g., 512-D ArcFace/InsightFace embeddings or built-in
//!   zero-weight [`HistogramGeometryEmbedder`] fallback),
//! - Optional gentle left-to-right spatial tie-breaking that preserves left/right swap
//!   invariance whenever embeddings distinguish identities,
//! - Pre-assignment similarity thresholding so background bystanders never steal matches or
//!   receive the wrong person's identity.

use serde::{Deserialize, Serialize};
use strassen_media::RgbImage;

use crate::detector::DetectedFace;
use crate::{FaceDetailerError, Result};

/// Pluggable face embedding extractor for [`match_faces`].
///
/// Implementations may return raw or unit-normalized vectors (e.g., 512-D ArcFace embeddings);
/// [`cosine_similarity`] normalizes defensively.
pub trait FaceEmbedder {
    /// Extract an identity descriptor for a face given its cropped RGB image and coordinates
    /// inside that crop.
    fn embed(&self, face_crop: &RgbImage, face_in_crop: &DetectedFace) -> Result<Vec<f32>>;
}

/// Built-in zero-weight fallback [`FaceEmbedder`] combining spatial YCbCr color histograms
/// (robust to mild global illumination shifts) and scale-invariant 5-point landmark geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistogramGeometryEmbedder {
    /// Relative weight applied to color appearance features (default `1.0`).
    pub color_weight: f32,
    /// Relative weight applied to scale-invariant landmark geometry features (default `0.45`).
    pub geometry_weight: f32,
}

impl Default for HistogramGeometryEmbedder {
    fn default() -> Self {
        Self {
            color_weight: 1.0,
            geometry_weight: 0.45,
        }
    }
}

impl FaceEmbedder for HistogramGeometryEmbedder {
    fn embed(&self, face_crop: &RgbImage, face_in_crop: &DetectedFace) -> Result<Vec<f32>> {
        if face_crop.width == 0 || face_crop.height == 0 {
            return Err(FaceDetailerError::Geometry(format!(
                "embedder input crop must be non-empty, got {}x{}",
                face_crop.width, face_crop.height
            )));
        }

        let w = face_crop.width;
        let h = face_crop.height;

        // 1) Color appearance descriptor:
        //    - 3x3 spatial cell means in YCbCr (with centered Y for lighting robustness) = 27 dims
        //    - 8-bin histograms for Y, Cb, Cr inside the crop = 24 dims
        const GRID: usize = 3;
        const BINS: usize = 8;
        let mut cell_sum = [[0.0_f64; 3]; GRID * GRID];
        let mut cell_cnt = [0usize; GRID * GRID];
        let mut hist_y = [0.0_f64; BINS];
        let mut hist_cb = [0.0_f64; BINS];
        let mut hist_cr = [0.0_f64; BINS];
        let mut total_y = 0.0_f64;
        let mut total_px = 0usize;

        for y in 0..h {
            let gy = ((y * GRID) / h).min(GRID - 1);
            let row = y * w * 3;
            for x in 0..w {
                let gx = ((x * GRID) / w).min(GRID - 1);
                let p = row + x * 3;
                let r = face_crop.data[p] as f64 / 255.0;
                let g = face_crop.data[p + 1] as f64 / 255.0;
                let b = face_crop.data[p + 2] as f64 / 255.0;

                // BT.601 YCbCr in [0, 1]
                let y_val = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 1.0);
                let cb_val = (0.5 - 0.168736 * r - 0.331264 * g + 0.5 * b).clamp(0.0, 1.0);
                let cr_val = (0.5 + 0.5 * r - 0.418688 * g - 0.081312 * b).clamp(0.0, 1.0);

                let ci = gy * GRID + gx;
                cell_sum[ci][0] += y_val;
                cell_sum[ci][1] += cb_val;
                cell_sum[ci][2] += cr_val;
                cell_cnt[ci] += 1;

                let by = ((y_val * (BINS as f64)).floor() as usize).min(BINS - 1);
                let bcb = ((cb_val * (BINS as f64)).floor() as usize).min(BINS - 1);
                let bcr = ((cr_val * (BINS as f64)).floor() as usize).min(BINS - 1);
                hist_y[by] += 1.0;
                hist_cb[bcb] += 1.0;
                hist_cr[bcr] += 1.0;

                total_y += y_val;
                total_px += 1;
            }
        }

        let mean_y = if total_px > 0 {
            total_y / (total_px as f64)
        } else {
            0.5
        };
        let inv_px = if total_px > 0 {
            1.0 / (total_px as f64)
        } else {
            1.0
        };

        let mut color_feat = Vec::with_capacity(GRID * GRID * 3 + BINS * 3);
        for ci in 0..(GRID * GRID) {
            let cnt = cell_cnt[ci].max(1) as f64;
            color_feat.push(((cell_sum[ci][0] / cnt) - mean_y) as f32);
            color_feat.push(((cell_sum[ci][1] / cnt) - 0.5) as f32 * 2.0);
            color_feat.push(((cell_sum[ci][2] / cnt) - 0.5) as f32 * 2.0);
        }
        for bin in hist_y {
            color_feat.push((bin * inv_px) as f32);
        }
        for bin in hist_cb {
            color_feat.push((bin * inv_px) as f32);
        }
        for bin in hist_cr {
            color_feat.push((bin * inv_px) as f32);
        }
        l2_normalize_in_place(&mut color_feat);

        // 2) Scale-invariant 5-point landmark geometry descriptor (11 dims):
        let bw = face_in_crop.width().max(1.0);
        let bh = face_in_crop.height().max(1.0);
        let lm = face_in_crop.landmarks;
        let eye_dx = lm[1][0] - lm[0][0];
        let eye_dy = lm[1][1] - lm[0][1];
        let iod = eye_dx.hypot(eye_dy).max(0.1 * bw);
        let eye_mid = [0.5 * (lm[0][0] + lm[1][0]), 0.5 * (lm[0][1] + lm[1][1])];
        let mouth_mid = [0.5 * (lm[3][0] + lm[4][0]), 0.5 * (lm[3][1] + lm[4][1])];

        let mut geom_feat = vec![
            bw / bh,
            (lm[2][0] - eye_mid[0]) / iod,
            (lm[2][1] - eye_mid[1]) / iod,
            (mouth_mid[0] - eye_mid[0]) / iod,
            (mouth_mid[1] - eye_mid[1]) / iod,
            (lm[4][0] - lm[3][0]).hypot(lm[4][1] - lm[3][1]) / iod,
            (lm[2][0] - lm[0][0]).hypot(lm[2][1] - lm[0][1]) / iod,
            (lm[2][0] - lm[1][0]).hypot(lm[2][1] - lm[1][1]) / iod,
            (mouth_mid[0] - lm[2][0]).hypot(mouth_mid[1] - lm[2][1]) / iod,
            iod / bw,
            (mouth_mid[1] - eye_mid[1]) / bh,
        ];
        for v in &mut geom_feat {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        l2_normalize_in_place(&mut geom_feat);

        let cw = self.color_weight.max(0.0);
        let gw = self.geometry_weight.max(0.0);
        let mut combined = Vec::with_capacity(color_feat.len() + geom_feat.len());
        combined.extend(color_feat.into_iter().map(|v| v * cw));
        combined.extend(geom_feat.into_iter().map(|v| v * gw));
        l2_normalize_in_place(&mut combined);
        Ok(combined)
    }
}

fn l2_normalize_in_place(v: &mut [f32]) {
    let norm_sq: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    if norm_sq > 1e-24 {
        let inv = (1.0 / norm_sq.sqrt()) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Cosine similarity between two equal-length embeddings in `[-1.0, 1.0]`.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(FaceDetailerError::Config(format!(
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
            return Err(FaceDetailerError::Config(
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

/// Configuration for [`match_faces`] and [`match_faces_with_embeddings`].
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
            return Err(FaceDetailerError::Config(format!(
                "MatcherConfig min_similarity must be finite in [-1.0, 1.0], got {}",
                self.min_similarity
            )));
        }
        if !self.spatial_tiebreak_weight.is_finite() || self.spatial_tiebreak_weight < 0.0 {
            return Err(FaceDetailerError::Config(format!(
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

/// Match reference face crops to detected target face crops using `embedder` and optimal
/// bipartite assignment.
///
/// `ref_x_positions` and `target_x_positions` are optional normalized `[0.0, 1.0]` horizontal
/// centers used solely for small tie-breaking; pass `None` to default to index order for
/// references and crop-center order for targets.
pub fn match_faces(
    embedder: &dyn FaceEmbedder,
    ref_crops: &[(&RgbImage, &DetectedFace)],
    target_crops: &[(&RgbImage, &DetectedFace)],
    ref_x_positions: Option<&[f32]>,
    target_x_positions: Option<&[f32]>,
    cfg: &MatcherConfig,
) -> Result<MatchReport> {
    cfg.validate()?;
    let mut ref_embs = Vec::with_capacity(ref_crops.len());
    for &(img, face) in ref_crops {
        ref_embs.push(embedder.embed(img, face)?);
    }
    let mut target_embs = Vec::with_capacity(target_crops.len());
    for &(img, face) in target_crops {
        target_embs.push(embedder.embed(img, face)?);
    }
    match_faces_with_embeddings(
        &ref_embs,
        &target_embs,
        ref_x_positions,
        target_x_positions,
        cfg,
    )
}

fn normalized_positions(n: usize, explicit: Option<&[f32]>, label: &str) -> Result<Vec<f32>> {
    if let Some(pos) = explicit {
        if pos.len() != n {
            return Err(FaceDetailerError::Config(format!(
                "{label} length {} != expected {n}",
                pos.len()
            )));
        }
        let mut out = Vec::with_capacity(n);
        for (idx, &x) in pos.iter().enumerate() {
            if !x.is_finite() {
                return Err(FaceDetailerError::Config(format!(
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
