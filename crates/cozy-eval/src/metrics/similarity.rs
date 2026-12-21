//! Pluggable semantic similarity traits (`ImageTextScorer`, `SubjectSimilarityScorer`,
//! `DistributionScorer`) plus pure-Rust cosine, RGB histogram, perceptual difference-hash (`dHash`),
//! and population diversity (mode-collapse) metrics.
//!
//! Native Strassen CLIP / SigLIP2 / DINOv2 encoders plug straight into these traits without
//! changing downstream scoring, reporting, or trajectory gates.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::json;
use strassen_media::{RgbImage, RoundingMode, resize_bilinear_rgb8};

use crate::manifest::EvalLane;
use crate::metrics::{Metric, MetricCostClass, MetricInput, MetricOutput, MetricScope, MetricSpec};
use crate::Result;

/// Pluggable image-text alignment scorer (e.g. CLIP-T, SigLIP2-T).
pub trait ImageTextScorer: Send + Sync {
    /// Scorer implementation name for protocol metadata (e.g. `"strassen:clip-vit-l14"`).
    fn name(&self) -> &str;

    /// Return semantic similarity between `image` and `prompt` (typically cosine similarity).
    fn score_image_text(&self, image: &RgbImage, prompt: &str) -> Result<f64>;
}

/// Pluggable visual subject similarity scorer (e.g. DINOv2, CLIP-I, or color histogram baseline).
pub trait SubjectSimilarityScorer: Send + Sync {
    /// Scorer implementation name for protocol metadata (e.g. `"strassen:dinov2-base"`).
    fn name(&self) -> &str;

    /// Return subject similarity between `reference` and `candidate`.
    fn score_subject_pair(&self, reference: &RgbImage, candidate: &RgbImage) -> Result<f64>;
}

/// Pluggable population distribution distance scorer (e.g. embedding FID / KID for training runs).
pub trait DistributionScorer: Send + Sync {
    /// Scorer implementation name (e.g. `"strassen:dinov2-kid@1"`).
    fn name(&self) -> &str;

    /// Compute distribution distance between a reference image set and a candidate image set.
    fn score_distribution(&self, reference_set: &[&RgbImage], candidate_set: &[&RgbImage]) -> Result<f64>;
}

/// Compute cosine similarity in `[-1.0, 1.0]` between two equal-length float vectors (`0.0` if
/// either vector has near-zero norm or lengths mismatch).
pub fn cosine_similarity_f64(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if !dot.is_finite() || !denom.is_finite() || denom < 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Compute normalized per-channel RGB histogram cosine similarity in `[0.0, 1.0]`.
pub fn rgb_histogram_similarity(a: &RgbImage, b: &RgbImage, bins: usize) -> f64 {
    let bins = bins.clamp(2, 256);
    let ha = rgb_histogram(a, bins);
    let hb = rgb_histogram(b, bins);
    cosine_similarity_f64(&ha, &hb).clamp(0.0, 1.0)
}

fn rgb_histogram(img: &RgbImage, bins: usize) -> Vec<f64> {
    let mut h = vec![0.0_f64; bins * 3];
    for px in img.data.as_chunks::<3>().0 {
        for c in 0..3 {
            let idx = ((usize::from(px[c]) * bins) / 256).min(bins - 1);
            h[c * bins + idx] += 1.0;
        }
    }
    h
}

/// Compute a 64-bit horizontal difference perceptual hash (`dHash`) over a `9x8` luminance resize.
pub fn dhash_64(img: &RgbImage) -> Result<u64> {
    img.validate()?;
    let small = resize_bilinear_rgb8(
        &img.data,
        img.width,
        img.height,
        9,
        8,
        RoundingMode::HalfAwayFromZero,
    )?;
    let mut luma = [0.0_f64; 9 * 8];
    for (i, px) in small.as_chunks::<3>().0.iter().enumerate() {
        luma[i] = 0.299 * f64::from(px[0]) + 0.587 * f64::from(px[1]) + 0.114 * f64::from(px[2]);
    }
    let mut bits = 0u64;
    let mut bit_idx = 0u32;
    for y in 0..8 {
        for x in 0..8 {
            let left = luma[y * 9 + x];
            let right = luma[y * 9 + x + 1];
            if left > right {
                bits |= 1u64 << bit_idx;
            }
            bit_idx += 1;
        }
    }
    Ok(bits)
}

/// Normalized perceptual similarity in `[0.0, 1.0]` derived from 64-bit dHash Hamming distance.
pub fn perceptual_hash_similarity(a: &RgbImage, b: &RgbImage) -> Result<f64> {
    let ha = dhash_64(a)?;
    let hb = dhash_64(b)?;
    let dist = (ha ^ hb).count_ones();
    Ok(1.0 - (f64::from(dist) / 64.0))
}

/// Population diversity summary over a set of generated images (used to detect mode collapse and
/// LoRA overfitting across multi-prompt or multi-seed sweeps).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairwiseDiversityReport {
    /// Number of images analyzed.
    pub sample_count: usize,
    /// Number of distinct image pairs compared (`n * (n - 1) / 2`).
    pub pair_count: usize,
    /// Mean pairwise normalized dHash distance in `[0.0, 1.0]` (higher = more structurally diverse).
    pub mean_dhash_distance: f64,
    /// Mean pairwise `1 - histogram_cosine_similarity` in `[0.0, 1.0]` (higher = more color diverse).
    pub mean_hist_distance: f64,
    /// Composite diversity score in `[0.0, 1.0]`.
    pub diversity_score: f64,
    /// `true` when images collapse into near-identical structure/palette (`diversity_score < 0.12`).
    pub mode_collapse_suspected: bool,
}

/// Pairwise diversity in one pass with memory independent of the set size.
/// Each differing pair adds one to a bit's ones × zeros product. For unit
/// histograms u, ||Σu||² = N + 2 Σ_{i<j} cos(u_i, u_j).
pub struct DiversityAccumulator {
    count: usize,
    pairs: usize,
    ones: [usize; 64],
    histogram_sum: [f64; 96],
}

impl Default for DiversityAccumulator {
    fn default() -> Self {
        Self {
            count: 0,
            pairs: 0,
            ones: [0; 64],
            histogram_sum: [0.0; 96],
        }
    }
}

impl DiversityAccumulator {
    pub fn observe(&mut self, image: &RgbImage) -> Result<()> {
        let bits = dhash_64(image)?;
        let hist = rgb_histogram(image, 32);
        let norm = hist.iter().map(|v| v * v).sum::<f64>().sqrt();
        self.pairs = self
            .pairs
            .checked_add(self.count)
            .ok_or_else(|| crate::EvalError::Metric("too many diversity pairs".into()))?;
        self.count += 1;
        for (j, count) in self.ones.iter_mut().enumerate() {
            *count += ((bits >> j) & 1) as usize;
        }
        for (sum, x) in self.histogram_sum.iter_mut().zip(hist) {
            *sum += x / norm;
        }
        Ok(())
    }

    pub fn report(&self) -> PairwiseDiversityReport {
        let n = self.count;
        let pairs = self.pairs;
        let denom = pairs.max(1) as f64;
        let differing = self.ones.iter().map(|&k| (k * (n - k)) as f64).sum::<f64>();
        let mean_dhash_distance = differing / (64.0 * denom);
        let sum_sq = self.histogram_sum.iter().map(|x| x * x).sum::<f64>();
        let mean_hist_distance = if pairs == 0 {
            0.0
        } else {
            (1.0 - (sum_sq - n as f64) / (2.0 * denom)).clamp(0.0, 1.0)
        };
        let diversity_score = 0.65 * mean_dhash_distance + 0.35 * mean_hist_distance;
        PairwiseDiversityReport {
            sample_count: n,
            pair_count: pairs,
            mean_dhash_distance: round4(mean_dhash_distance),
            mean_hist_distance: round4(mean_hist_distance),
            diversity_score: round4(diversity_score),
            mode_collapse_suspected: pairs > 0 && diversity_score < 0.12,
        }
    }
}

/// Compute pairwise structural and color diversity across a slice of generated images.
pub fn compute_set_diversity(images: &[&RgbImage]) -> Result<PairwiseDiversityReport> {
    let mut set = DiversityAccumulator::default();
    for img in images {
        set.observe(img)?;
    }
    Ok(set.report())
}

/// Zero-weight pure-Rust color histogram + perceptual hash subject similarity baseline.
#[derive(Debug, Clone)]
pub struct ColorHistogramScorer {
    pub bins: usize,
}

impl Default for ColorHistogramScorer {
    fn default() -> Self {
        Self { bins: 32 }
    }
}

impl SubjectSimilarityScorer for ColorHistogramScorer {
    fn name(&self) -> &str {
        "cozy-eval/color-histogram@1"
    }

    fn score_subject_pair(&self, reference: &RgbImage, candidate: &RgbImage) -> Result<f64> {
        Ok(round4(rgb_histogram_similarity(
            reference, candidate, self.bins,
        )))
    }
}

impl Metric for ColorHistogramScorer {
    fn spec(&self) -> MetricSpec {
        MetricSpec {
            name: "color_histogram".to_owned(),
            impl_version: "cozy-eval/color-histogram@1".to_owned(),
            cost_class: MetricCostClass::CheapDeterministic,
            scope: MetricScope::PairedReference,
            admissible_lanes: vec![
                EvalLane::PairedParity,
                EvalLane::QualityBenchmark,
                EvalLane::TrainingTrajectory,
            ],
            description: "32-bin RGB color histogram cosine similarity and 64-bit dHash perceptual similarity".to_owned(),
        }
    }

    fn evaluate(&self, input: &MetricInput<'_>) -> Result<Option<MetricOutput>> {
        let Some(reference) = input.reference else {
            return Ok(None);
        };
        let hist_sim = rgb_histogram_similarity(reference, input.output, self.bins);
        let dhash_sim = perceptual_hash_similarity(reference, input.output)?;
        let mut details = BTreeMap::new();
        details.insert("hist_sim".to_owned(), json!(round4(hist_sim)));
        details.insert("dhash_sim".to_owned(), json!(round4(dhash_sim)));
        Ok(Some(MetricOutput {
            name: self.spec().name,
            impl_version: self.spec().impl_version,
            value: round4(hist_sim),
            details,
            flags: Vec::new(),
        }))
    }
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod diversity_tests {
    use super::*;

    #[test]
    fn streaming_matches_brute_force_after_each_image() {
        let mut acc = DiversityAccumulator::default();
        let mut images: Vec<RgbImage> = Vec::new();
        let (mut hash, mut hist, mut pairs) = (0.0, 0.0, 0usize);
        assert_eq!(acc.report().pair_count, 0);
        assert!(!acc.report().mode_collapse_suspected);
        for i in 0..35 {
            let w = 17 + (i % 7);
            let h = 29 + (i % 5);
            let bytes = (0..w * h * 3)
                .map(|k| ((i + 3) * k + (k % (i + 1))) as u8)
                .collect();
            let img = if i % 4 == 1 {
                images[0].clone()
            } else {
                RgbImage::new(w, h, bytes).unwrap()
            };
            acc.observe(&img).unwrap();
            for other in &images {
                hash += 1.0 - perceptual_hash_similarity(&img, other).unwrap();
                hist += 1.0 - rgb_histogram_similarity(&img, other, 32);
                pairs += 1;
            }
            images.push(img);
            let got = acc.report();
            let denom = pairs.max(1) as f64;
            let expected = 0.65 * (hash / denom) + 0.35 * (hist / denom);
            assert_eq!((got.sample_count, got.pair_count), (images.len(), pairs));
            assert_eq!(got.mean_dhash_distance, round4(hash / denom));
            assert_eq!(got.mean_hist_distance, round4(hist / denom));
            assert_eq!(got.diversity_score, round4(expected));
            assert_eq!(got.mode_collapse_suspected, pairs > 0 && expected < 0.12);
        }
    }
}
