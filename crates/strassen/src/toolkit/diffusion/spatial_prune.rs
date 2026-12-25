//! Modular post-VAE spatial (non-temporal) reference-image token compressor
//! (`strassen::diffusion::spatial_prune`, `cr-612`).
//!
//! Pure, model-agnostic, training-free Spatial-PCRG + 2×2 centroid pooling over contiguous
//! `[height, width, patch_dim]` reference-image latent grids. Unlike target image latents
//! (which must be unmerged cleanly for VAE decoding), reference-image conditioning tokens act
//! strictly as read-only Key/Value context, allowing:
//!
//! 1. **100% 1×1 full-resolution preservation** on high-frequency detail patches (faces, eyes,
//!    hands, edges, typography) and explicit `roi_mask` regions at exact integer `(y, x)` RoPE
//!    coordinates.
//! 2. **Uniform / blank-margin dropping** on redundant solid/studio background patches detected
//!    from the dominant smooth border mode, while preserving sparse perimeter anchors
//!    (`border_anchor_stride`) so framing and studio lighting context stay intact.
//! 3. **2×2 spatial centroid pooling** on remaining smooth non-uniform regions (sky, walls, soft
//!    bokeh) with exact `(y + 0.5, x + 0.5)` centroid RoPE coordinates and area weight `4`.
//! 4. **Deterministic `min_keep_ratio` / `max_keep_ratio` bounds** with NaN/Inf safety (non-finite
//!    patches are never dropped and never averaged into neighbors).

#![forbid(unsafe_code)]

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Minimum L2 norm denominator preventing division-by-zero on all-zero reference patches.
const REL_L2_NORM_EPS: f64 = 1e-6;
/// Maximum evenly-spaced smooth border samples evaluated for dominant background mode detection.
const MAX_BORDER_MODE_SAMPLES: usize = 64;

/// Configuration for [`compress_spatial_ref_tokens`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialRefPruneConfig {
    /// Relative L2 threshold classifying low-gradient border-matching patches as redundant
    /// uniform/blank margins (e.g. white or solid studio background on character sheets).
    /// Set to `0.0` to disable uniform-margin dropping.
    pub uniform_drop_threshold: f32,
    /// Relative L2 threshold for 2×2 spatial centroid pooling of smooth non-uniform regions.
    /// Patches with local 4-neighbor gradient energy strictly exceeding `pool_2x2_threshold`
    /// are treated as high-frequency detail and kept 100% at full 1×1 resolution.
    /// Set to `0.0` to disable 2×2 pooling.
    pub pool_2x2_threshold: f32,
    /// Minimum fraction of input tokens in `[0.0, 1.0]` that MUST be emitted.
    pub min_keep_ratio: f32,
    /// Upper bound on emitted token fraction in `[0.0, 1.0]` (defaults to `1.0` = no cap).
    /// Protected patches (`roi_mask`, non-finite patches, and kept perimeter anchors) are never
    /// dropped even if they exceed `max_keep_ratio`.
    #[serde(default = "default_one")]
    pub max_keep_ratio: f32,
    /// Sparse perimeter anchor stride along the 4 image borders (`>= 1` preserves corners and
    /// every `border_anchor_stride`-th uniform border patch so framing & lighting remain anchored;
    /// `0` disables forced border anchors).
    pub border_anchor_stride: usize,
}

const fn default_one() -> f32 {
    1.0
}

impl Default for SpatialRefPruneConfig {
    fn default() -> Self {
        Self {
            uniform_drop_threshold: 0.08,
            pool_2x2_threshold: 0.16,
            min_keep_ratio: 0.25,
            max_keep_ratio: 1.0,
            border_anchor_stride: 8,
        }
    }
}

impl SpatialRefPruneConfig {
    /// Conservative profile preserving finer subtle textures (`Quality`-grade).
    pub fn conservative() -> Self {
        Self {
            uniform_drop_threshold: 0.05,
            pool_2x2_threshold: 0.10,
            min_keep_ratio: 0.35,
            max_keep_ratio: 1.0,
            border_anchor_stride: 6,
        }
    }

    /// Tighter multi-reference compression profile capping busy real-world photos cleanly.
    pub fn aggressive() -> Self {
        Self {
            uniform_drop_threshold: 0.10,
            pool_2x2_threshold: 0.20,
            min_keep_ratio: 0.20,
            max_keep_ratio: 0.65,
            border_anchor_stride: 8,
        }
    }

    /// Resolve the default spatial reference-token compression configuration for an
    /// [`crate::adapter::InferenceProfile`]:
    /// - `Exact`: `None` (100% unpruned bit-exact control).
    /// - `Quality`: `Some(Self::conservative())` (border-only uniform dropping + tight 2×2 pooling).
    /// - `Fast`: `Some(Self::default())`.
    /// - `Aggressive`: `Some(Self::aggressive())`.
    pub fn for_profile(profile: crate::adapter::InferenceProfile) -> Option<Self> {
        use crate::adapter::InferenceProfile;
        match profile {
            InferenceProfile::Exact => None,
            InferenceProfile::Quality => Some(Self::conservative()),
            InferenceProfile::Fast => Some(Self::default()),
            InferenceProfile::Aggressive => Some(Self::aggressive()),
        }
    }
}

/// Optional spatially compressed `(y, x)` patch coordinates for a single reference image (`None` =
/// uncompressed full integer grid; `Some(coords)` = compressed 1×1 / 2×2 centroid coords in
/// `[0, grid_h) × [0, grid_w)`).
pub type CompressedRefCoords = Option<Vec<(f32, f32)>>;

/// Aggregated spatial reference-token compression statistics across all reference images in a run.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpatialRefPruneStats {
    pub refs_compressed: usize,
    pub tokens_before: usize,
    pub tokens_after: usize,
    pub full_res_tokens: usize,
    pub pooled_2x2_tokens: usize,
    pub dropped_uniform_tokens: usize,
}

impl SpatialRefPruneStats {
    /// Record an uncompressed reference image contributing `orig_tokens` full-resolution tokens.
    #[inline]
    pub fn record_uncompressed(&mut self, orig_tokens: usize) {
        self.tokens_before = self.tokens_before.saturating_add(orig_tokens);
        self.tokens_after = self.tokens_after.saturating_add(orig_tokens);
        self.full_res_tokens = self.full_res_tokens.saturating_add(orig_tokens);
    }

    /// Record the result of [`compress_spatial_ref_tokens`] for one reference image, returning
    /// `true` iff the reference was strictly compressed (`0 < kept_tokens < total_tokens`).
    #[inline]
    pub fn record_result(&mut self, res: &SpatialRefCompressResult) -> bool {
        self.tokens_before = self.tokens_before.saturating_add(res.total_tokens);
        self.tokens_after = self.tokens_after.saturating_add(res.kept_tokens);
        self.full_res_tokens = self.full_res_tokens.saturating_add(res.full_res_tokens);
        self.pooled_2x2_tokens = self.pooled_2x2_tokens.saturating_add(res.pooled_2x2_tokens);
        self.dropped_uniform_tokens = self
            .dropped_uniform_tokens
            .saturating_add(res.dropped_uniform_tokens);
        let compressed = res.kept_tokens > 0 && res.kept_tokens < res.total_tokens;
        if compressed {
            self.refs_compressed += 1;
        }
        compressed
    }
}

/// Validate per-reference [`CompressedRefCoords`] against `ref_grids` (latent/token `(height, width)`
/// divided by `grid_divisor` — e.g. `1` for already-patched token grids like FLUX.3 Klein and
/// Qwen-Image-2, `2` for 2×2-patched latent grids like MiniMax-H3-Image) and return the exact
/// total emitted reference token count.
pub fn validate_compressed_ref_coords(
    ref_grids: &[(u32, u32)],
    compressed: &[CompressedRefCoords],
    grid_divisor: u32,
) -> Result<usize> {
    if grid_divisor == 0 {
        return Err(Error::Config(
            "validate_compressed_ref_coords grid_divisor must be >= 1".into(),
        ));
    }
    if compressed.len() != ref_grids.len() {
        return Err(Error::Config(format!(
            "ref_compressed_coords len ({}) != ref_grids len ({})",
            compressed.len(),
            ref_grids.len()
        )));
    }
    let mut total = 0usize;
    for (idx, (&(rh, rw), coords_opt)) in ref_grids.iter().zip(compressed.iter()).enumerate() {
        if rh == 0
            || rw == 0
            || !rh.is_multiple_of(grid_divisor)
            || !rw.is_multiple_of(grid_divisor)
        {
            return Err(Error::Config(format!(
                "ref_grid {idx} ({rh}x{rw}) must be positive and divisible by {grid_divisor}"
            )));
        }
        let (gh, gw) = (rh / grid_divisor, rw / grid_divisor);
        let orig = (gh as usize)
            .checked_mul(gw as usize)
            .ok_or_else(|| Error::Config(format!("ref_grid {idx} ({gh}x{gw}) overflows usize")))?;
        let count = match coords_opt.as_deref() {
            Some(coords) => {
                if coords.is_empty() || coords.len() > orig {
                    return Err(Error::Config(format!(
                        "compressed ref {idx} token count {} out of range 1..={orig}",
                        coords.len()
                    )));
                }
                let (gh_f, gw_f) = (gh as f32, gw as f32);
                for &(y, x) in coords {
                    if !y.is_finite()
                        || !x.is_finite()
                        || y < 0.0
                        || x < 0.0
                        || y >= gh_f
                        || x >= gw_f
                    {
                        return Err(Error::Config(format!(
                            "compressed ref {idx} coord ({y}, {x}) out of [0, {gh})×[0, {gw})"
                        )));
                    }
                }
                coords.len()
            }
            None => orig,
        };
        total = total
            .checked_add(count)
            .ok_or_else(|| Error::Config("compressed reference token count overflow".into()))?;
    }
    Ok(total)
}

/// Estimate resident DiT weight bytes across `num_layers` from a single mounted sample linear
/// weight's encoded device footprint (e.g. `to_q.weight`), preserving accurate `KvCache` Tier 0
/// VRAM budgets across BF16 (~2.0 B/param), INT8/FP8 (~1.15 B/param), and 4-bit (~0.6 B/param)
/// checkpoints while falling back conservatively to BF16 when the sample weight is absent.
pub fn estimate_dit_weight_bytes(
    num_layers: usize,
    per_layer_params: u64,
    sample_params: u64,
    sample_weight_bytes: Option<u64>,
) -> u64 {
    let denom = sample_params.max(1);
    let bpp_x100 = sample_weight_bytes
        .filter(|&b| b > 0)
        .map_or(205u64, |b| {
            let measured = b.saturating_mul(100).div_ceil(denom);
            // Add 15% overhead for quantization scales/headers, shared embeddings, and norms.
            measured.saturating_mul(115).div_ceil(100).clamp(60, 240)
        });
    (num_layers as u64)
        .saturating_mul(per_layer_params)
        .saturating_mul(bpp_x100)
        / 100
}

/// Flat, zero-per-token-allocation output of [`compress_spatial_ref_tokens`].
///
/// Exact token conservation invariant:
/// - `kept_tokens == full_res_tokens + pooled_2x2_tokens`
/// - `full_res_tokens + 4 * pooled_2x2_tokens + dropped_uniform_tokens == total_tokens`
/// - `latents_f32.len() == kept_tokens * patch_dim`
/// - `coords_yx.len() == kept_tokens` and `weights.len() == kept_tokens`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialRefCompressResult {
    /// Packed compressed latent vectors: contiguous `[kept_tokens, patch_dim]` row-major `f32`.
    pub latents_f32: Vec<f32>,
    /// Exact `(y, x)` coordinates in `[0.0, height) × [0.0, width)` per emitted token:
    /// exact integer `(y as f32, x as f32)` for 1×1 full-res patches and exact centroid
    /// `(y as f32 + 0.5, x as f32 + 0.5)` for 2×2 pooled tokens.
    pub coords_yx: Vec<(f32, f32)>,
    /// Spatial patch weight per emitted token (`1` for full-res 1×1, `4` for pooled 2×2).
    pub weights: Vec<u16>,
    /// Input latent grid height (`H`).
    pub height: usize,
    /// Input latent grid width (`W`).
    pub width: usize,
    /// Patch feature dimension (`D`).
    pub patch_dim: usize,
    /// Total input tokens (`height * width`).
    pub total_tokens: usize,
    /// Total emitted tokens (`full_res_tokens + pooled_2x2_tokens`).
    pub kept_tokens: usize,
    /// Number of emitted full-resolution 1×1 tokens.
    pub full_res_tokens: usize,
    /// Number of emitted 2×2 pooled centroid tokens.
    pub pooled_2x2_tokens: usize,
    /// Number of input patches dropped as redundant uniform margins (or trimmed by `max_keep_ratio`).
    pub dropped_uniform_tokens: usize,
    /// Fraction of input tokens emitted (`kept_tokens / total_tokens`, or `1.0` when `total_tokens == 0`).
    pub kept_ratio: f32,
}

/// Symmetric relative L2 distance between two patch vectors in `f64`:
/// `||a - b||_2 / max(||a||_2, ||b||_2, 1e-6)`.
///
/// Any non-finite element returns `f64::INFINITY` so corrupted patches are never silently
/// dropped or pooled into clean neighbors.
#[inline]
fn symmetric_rel_l2(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut diff_sq = 0.0_f64;
    let mut a_sq = 0.0_f64;
    let mut b_sq = 0.0_f64;
    for (&av, &bv) in a.iter().zip(b.iter()) {
        if !av.is_finite() || !bv.is_finite() {
            return f64::INFINITY;
        }
        let af = f64::from(av);
        let bf = f64::from(bv);
        let d = af - bf;
        diff_sq += d * d;
        a_sq += af * af;
        b_sq += bf * bf;
    }
    if diff_sq == 0.0 {
        return 0.0;
    }
    let denom = a_sq.sqrt().max(b_sq.sqrt()).max(REL_L2_NORM_EPS);
    diff_sq.sqrt() / denom
}

#[inline]
fn patch_slice(latents: &[f32], idx: usize, patch_dim: usize) -> &[f32] {
    let off = idx * patch_dim;
    &latents[off..off + patch_dim]
}

#[inline]
fn is_border_cell(y: usize, x: usize, height: usize, width: usize) -> bool {
    y == 0 || y + 1 == height || x == 0 || x + 1 == width
}

#[inline]
fn is_border_anchor(y: usize, x: usize, height: usize, width: usize, stride: usize) -> bool {
    if stride == 0 || !is_border_cell(y, x, height, width) {
        return false;
    }
    let top_or_bottom = y == 0 || y + 1 == height;
    let left_or_right = x == 0 || x + 1 == width;
    if top_or_bottom && left_or_right {
        return true;
    }
    (top_or_bottom && x.is_multiple_of(stride)) || (left_or_right && y.is_multiple_of(stride))
}

#[inline]
fn ratio_to_count(total_tokens: usize, ratio: f32) -> usize {
    if ratio <= 0.0 {
        0
    } else if ratio >= 1.0 {
        total_tokens
    } else {
        let raw = (total_tokens as f64) * f64::from(ratio);
        let nearest = raw.round();
        let snapped =
            if raw > nearest && (raw - nearest) <= f64::from(f32::EPSILON) * nearest.max(1.0) {
                nearest
            } else {
                raw
            };
        snapped.ceil().clamp(0.0, total_tokens as f64) as usize
    }
}

/// Detect the dominant smooth border background prototype (e.g. solid white/grey studio canvas on
/// a character sheet) deterministically without letting a foreground object touching part of the
/// border pull the background mean.
///
/// Requires `>= 35%` of the perimeter to be smooth and match the winning cluster across `>= 2`
/// distinct edges (requiring `>= 2` matching cells per edge so a 1-row sky/shadow strip whose
/// corners touch adjacent edges never falsely counts as 3 edges).
#[allow(clippy::too_many_arguments)]
fn detect_border_background_prototype(
    latents_f32: &[f32],
    height: usize,
    width: usize,
    patch_dim: usize,
    energy: &[f64],
    non_finite: &[bool],
    roi_mask: Option<&[bool]>,
    uniform_thresh: f64,
) -> Option<Vec<f32>> {
    if uniform_thresh <= 0.0 || height < 2 || width < 2 {
        return None;
    }
    let mut border_total = 0usize;
    let mut smooth_border = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if !is_border_cell(y, x, height, width) {
                continue;
            }
            border_total += 1;
            let idx = y * width + x;
            let is_roi = roi_mask.is_some_and(|m| m[idx]);
            if !non_finite[idx] && !is_roi && energy[idx] <= uniform_thresh {
                smooth_border.push(idx);
            }
        }
    }
    let min_cluster = (border_total.saturating_mul(35)).div_ceil(100).max(4);
    if smooth_border.len() < min_cluster {
        return None;
    }

    let sample_count = smooth_border.len().min(MAX_BORDER_MODE_SAMPLES);
    let mut best: Option<(usize, f64, usize)> = None; // (cluster_count, dist_sum, candidate_idx)
    for k in 0..sample_count {
        let c_idx = if sample_count == smooth_border.len() {
            smooth_border[k]
        } else {
            smooth_border[(k * smooth_border.len()) / sample_count]
        };
        let c_vec = patch_slice(latents_f32, c_idx, patch_dim);
        let mut count = 0usize;
        let mut dist_sum = 0.0_f64;
        let mut edge_counts = [0usize; 4]; // [top, bottom, left, right]
        for &b_idx in &smooth_border {
            let d = symmetric_rel_l2(c_vec, patch_slice(latents_f32, b_idx, patch_dim));
            if d <= uniform_thresh {
                count += 1;
                dist_sum += d;
                let by = b_idx / width;
                let bx = b_idx % width;
                if by == 0 {
                    edge_counts[0] += 1;
                }
                if by + 1 == height {
                    edge_counts[1] += 1;
                }
                if bx == 0 {
                    edge_counts[2] += 1;
                }
                if bx + 1 == width {
                    edge_counts[3] += 1;
                }
            }
        }
        let distinct_edges = edge_counts.iter().filter(|&&n| n >= 2).count();
        if count < min_cluster || distinct_edges < 2 {
            continue;
        }
        let better = match best {
            None => true,
            Some((bc, bd, bi)) => {
                count > bc
                    || (count == bc
                        && (dist_sum.total_cmp(&bd).is_lt()
                            || (dist_sum.total_cmp(&bd).is_eq() && c_idx < bi)))
            }
        };
        if better {
            best = Some((count, dist_sum, c_idx));
        }
    }

    let (_, _, best_c_idx) = best?;
    let c_vec = patch_slice(latents_f32, best_c_idx, patch_dim);
    let mut accum = vec![0.0_f64; patch_dim];
    let mut members = 0usize;
    for &b_idx in &smooth_border {
        let b_vec = patch_slice(latents_f32, b_idx, patch_dim);
        if symmetric_rel_l2(c_vec, b_vec) <= uniform_thresh {
            for (acc, &v) in accum.iter_mut().zip(b_vec.iter()) {
                *acc += f64::from(v);
            }
            members += 1;
        }
    }
    if members < min_cluster {
        return None;
    }
    let inv = 1.0_f64 / (members as f64);
    Some(accum.into_iter().map(|s| (s * inv) as f32).collect())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CellClass {
    /// Protected 1×1 full-res (`roi_mask`, non-finite, or uniform perimeter anchor).
    ProtectedFull,
    /// High-frequency detail 1×1 full-res (exact integer `(y, x)`).
    DetailFull,
    /// Dropped redundant uniform/blank background patch (candidate for `min_keep_ratio` promotion).
    UniformDropped,
    /// Smooth non-uniform patch eligible for 2×2 centroid pooling.
    SmoothCandidate,
}

#[derive(Debug, Clone)]
enum EmittedToken {
    Full {
        idx: usize,
        y: usize,
        x: usize,
        energy: f64,
        protected: bool,
    },
    Pooled2x2 {
        y: usize,
        x: usize,
        cells: [usize; 4],
        energy: f64,
    },
}

impl EmittedToken {
    #[inline]
    fn row_major_key(&self, width: usize) -> usize {
        match *self {
            Self::Full { idx, .. } => idx,
            Self::Pooled2x2 { y, x, .. } => y * width + x,
        }
    }

    #[inline]
    fn energy(&self) -> f64 {
        match *self {
            Self::Full { energy, .. } | Self::Pooled2x2 { energy, .. } => energy,
        }
    }

    #[inline]
    fn is_protected(&self) -> bool {
        match *self {
            Self::Full { protected, .. } => protected,
            Self::Pooled2x2 { .. } => false,
        }
    }

    #[inline]
    fn coord_yx(&self) -> (f32, f32) {
        match *self {
            Self::Full { y, x, .. } => (y as f32, x as f32),
            Self::Pooled2x2 { y, x, .. } => (y as f32 + 0.5, x as f32 + 0.5),
        }
    }
}

/// Compress a single reference image's spatial latent grid `[height, width, patch_dim]` via
/// training-free Spatial-PCRG + 2×2 centroid pooling while preserving exact 2D RoPE coordinates.
///
/// # Layout
/// - `latents_f32`: contiguous `[height, width, patch_dim]` row-major `f32` patch vectors.
/// - `roi_mask`: optional `[height * width]` row-major mask marking foreground / face / region-of-
///   interest patches that MUST be kept 100% at full 1×1 resolution with exact integer `(y, x)`.
pub fn compress_spatial_ref_tokens(
    latents_f32: &[f32],
    height: usize,
    width: usize,
    patch_dim: usize,
    roi_mask: Option<&[bool]>,
    cfg: &SpatialRefPruneConfig,
) -> Result<SpatialRefCompressResult> {
    if !cfg.uniform_drop_threshold.is_finite() || cfg.uniform_drop_threshold < 0.0 {
        return Err(Error::Config(format!(
            "SpatialRefPruneConfig.uniform_drop_threshold must be finite and >= 0.0, got {}",
            cfg.uniform_drop_threshold
        )));
    }
    if !cfg.pool_2x2_threshold.is_finite() || cfg.pool_2x2_threshold < 0.0 {
        return Err(Error::Config(format!(
            "SpatialRefPruneConfig.pool_2x2_threshold must be finite and >= 0.0, got {}",
            cfg.pool_2x2_threshold
        )));
    }
    if !cfg.min_keep_ratio.is_finite() || !(0.0..=1.0).contains(&cfg.min_keep_ratio) {
        return Err(Error::Config(format!(
            "SpatialRefPruneConfig.min_keep_ratio must be finite and in [0.0, 1.0], got {}",
            cfg.min_keep_ratio
        )));
    }
    if !cfg.max_keep_ratio.is_finite() || !(0.0..=1.0).contains(&cfg.max_keep_ratio) {
        return Err(Error::Config(format!(
            "SpatialRefPruneConfig.max_keep_ratio must be finite and in [0.0, 1.0], got {}",
            cfg.max_keep_ratio
        )));
    }
    if cfg.max_keep_ratio < cfg.min_keep_ratio {
        return Err(Error::Config(format!(
            "SpatialRefPruneConfig.max_keep_ratio ({}) must be >= min_keep_ratio ({})",
            cfg.max_keep_ratio, cfg.min_keep_ratio
        )));
    }
    if patch_dim == 0 {
        return Err(Error::Config(
            "patch_dim must be >= 1 for compress_spatial_ref_tokens".into(),
        ));
    }

    let total_tokens = height
        .checked_mul(width)
        .ok_or_else(|| Error::Config("height * width overflows usize".into()))?;
    let expected_floats = total_tokens
        .checked_mul(patch_dim)
        .ok_or_else(|| Error::Config("total_tokens * patch_dim overflows usize".into()))?;
    if latents_f32.len() != expected_floats {
        return Err(Error::Config(format!(
            "latents_f32 length {} != expected height({height}) * width({width}) * patch_dim({patch_dim}) = {expected_floats}",
            latents_f32.len()
        )));
    }
    if let Some(mask) = roi_mask
        && mask.len() != total_tokens
    {
        return Err(Error::Config(format!(
            "roi_mask length {} != total_tokens ({total_tokens})",
            mask.len()
        )));
    }

    if total_tokens == 0 {
        return Ok(SpatialRefCompressResult {
            latents_f32: Vec::new(),
            coords_yx: Vec::new(),
            weights: Vec::new(),
            height,
            width,
            patch_dim,
            total_tokens: 0,
            kept_tokens: 0,
            full_res_tokens: 0,
            pooled_2x2_tokens: 0,
            dropped_uniform_tokens: 0,
            kept_ratio: 1.0,
        });
    }

    // 1. Detect non-finite patches and compute local 4-neighbor relative L2 gradient energy.
    let mut non_finite = vec![false; total_tokens];
    for (idx, flag) in non_finite.iter_mut().enumerate() {
        if patch_slice(latents_f32, idx, patch_dim)
            .iter()
            .any(|v| !v.is_finite())
        {
            *flag = true;
        }
    }

    let mut energy = vec![0.0_f64; total_tokens];
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if non_finite[idx] {
                energy[idx] = f64::INFINITY;
                continue;
            }
            let cur = patch_slice(latents_f32, idx, patch_dim);
            let mut max_d = 0.0_f64;
            if y > 0 {
                max_d = max_d.max(symmetric_rel_l2(
                    cur,
                    patch_slice(latents_f32, idx - width, patch_dim),
                ));
            }
            if y + 1 < height {
                max_d = max_d.max(symmetric_rel_l2(
                    cur,
                    patch_slice(latents_f32, idx + width, patch_dim),
                ));
            }
            if x > 0 {
                max_d = max_d.max(symmetric_rel_l2(
                    cur,
                    patch_slice(latents_f32, idx - 1, patch_dim),
                ));
            }
            if x + 1 < width {
                max_d = max_d.max(symmetric_rel_l2(
                    cur,
                    patch_slice(latents_f32, idx + 1, patch_dim),
                ));
            }
            energy[idx] = max_d;
        }
    }

    let uniform_thresh = f64::from(cfg.uniform_drop_threshold);
    let pool_thresh = f64::from(cfg.pool_2x2_threshold);

    // 2. Detect dominant border background prototype for blank/uniform margin dropping.
    let bg_proto = detect_border_background_prototype(
        latents_f32,
        height,
        width,
        patch_dim,
        &energy,
        &non_finite,
        roi_mask,
        uniform_thresh,
    );

    // 3. Classify every patch into ProtectedFull / DetailFull / UniformDropped / SmoothCandidate.
    //    `UniformDropped` is determined strictly via 4-connected BFS flood-fill starting from
    //    border cells matching `bg_proto`, so disconnected interior regions of the same color
    //    (e.g. a white shirt on a white character sheet) are NEVER dropped!
    let mut classes = vec![CellClass::SmoothCandidate; total_tokens];
    let mut matches_bg = vec![false; total_tokens];
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let is_roi = roi_mask.is_some_and(|m| m[idx]);
            if is_roi || non_finite[idx] {
                classes[idx] = CellClass::ProtectedFull;
                continue;
            }
            let e = energy[idx];
            let is_detail = (pool_thresh > 0.0 && e > pool_thresh)
                || (pool_thresh == 0.0 && uniform_thresh > 0.0 && e > uniform_thresh);
            if is_detail {
                classes[idx] = CellClass::DetailFull;
                continue;
            }
            if let Some(bg) = bg_proto.as_deref()
                && e <= uniform_thresh
                && symmetric_rel_l2(patch_slice(latents_f32, idx, patch_dim), bg) <= uniform_thresh
            {
                matches_bg[idx] = true;
            }
        }
    }

    let mut border_connected_bg = vec![false; total_tokens];
    if bg_proto.is_some() {
        let mut queue = VecDeque::new();
        for y in 0..height {
            for x in 0..width {
                if !is_border_cell(y, x, height, width) {
                    continue;
                }
                let idx = y * width + x;
                if matches_bg[idx] && !border_connected_bg[idx] {
                    border_connected_bg[idx] = true;
                    queue.push_back((y, x));
                }
            }
        }
        while let Some((cy, cx)) = queue.pop_front() {
            let neighbors = [
                (cy > 0).then(|| (cy - 1, cx)),
                (cy + 1 < height).then(|| (cy + 1, cx)),
                (cx > 0).then(|| (cy, cx - 1)),
                (cx + 1 < width).then(|| (cy, cx + 1)),
            ];
            for (ny, nx) in neighbors.into_iter().flatten() {
                let n_idx = ny * width + nx;
                if matches_bg[n_idx] && !border_connected_bg[n_idx] {
                    border_connected_bg[n_idx] = true;
                    queue.push_back((ny, nx));
                }
            }
        }
    }

    let mut dropped_uniform_candidates: Vec<(usize, f64)> = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if !border_connected_bg[idx] {
                continue;
            }
            if is_border_anchor(y, x, height, width, cfg.border_anchor_stride) {
                classes[idx] = CellClass::ProtectedFull;
            } else {
                classes[idx] = CellClass::UniformDropped;
                dropped_uniform_candidates.push((idx, energy[idx]));
            }
        }
    }

    // 4. Form 2×2 centroid pooled tokens over eligible smooth non-uniform 2×2 blocks.
    let mut consumed = vec![false; total_tokens];
    let mut emitted: Vec<EmittedToken> = Vec::new();

    if pool_thresh > 0.0 {
        for by in 0..(height / 2) {
            let y0 = by * 2;
            for bx in 0..(width / 2) {
                let x0 = bx * 2;
                let c00 = y0 * width + x0;
                let c01 = c00 + 1;
                let c10 = c00 + width;
                let c11 = c10 + 1;
                let cells = [c00, c01, c10, c11];
                if !cells.iter().all(|&c| classes[c] == CellClass::SmoothCandidate) {
                    continue;
                }
                let p = [
                    patch_slice(latents_f32, c00, patch_dim),
                    patch_slice(latents_f32, c01, patch_dim),
                    patch_slice(latents_f32, c10, patch_dim),
                    patch_slice(latents_f32, c11, patch_dim),
                ];
                let mut max_pair = 0.0_f64;
                'pairs: for i in 0..4 {
                    for j in (i + 1)..4 {
                        max_pair = max_pair.max(symmetric_rel_l2(p[i], p[j]));
                        if max_pair > pool_thresh {
                            break 'pairs;
                        }
                    }
                }
                if max_pair <= pool_thresh {
                    for &c in &cells {
                        consumed[c] = true;
                    }
                    let blk_energy = cells
                        .iter()
                        .map(|&c| energy[c])
                        .fold(0.0_f64, f64::max);
                    emitted.push(EmittedToken::Pooled2x2 {
                        y: y0,
                        x: x0,
                        cells,
                        energy: blk_energy,
                    });
                }
            }
        }
    }

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if consumed[idx] || classes[idx] == CellClass::UniformDropped {
                continue;
            }
            emitted.push(EmittedToken::Full {
                idx,
                y,
                x,
                energy: energy[idx],
                protected: classes[idx] == CellClass::ProtectedFull,
            });
        }
    }

    // 5. Enforce deterministic `max_keep_ratio` and `min_keep_ratio` bounds.
    let min_keep = ratio_to_count(total_tokens, cfg.min_keep_ratio);
    let max_keep = ratio_to_count(total_tokens, cfg.max_keep_ratio).max(min_keep);
    let mut dropped_uniform_tokens = dropped_uniform_candidates.len();

    if emitted.len() > max_keep {
        // Phase 5a (zero-hole compaction): greedily 2×2-pool remaining lowest-delta aligned 2×2
        // blocks of non-protected 1×1 tokens first (saving 3 tokens per merge with zero holes!)
        // before ever dropping tokens under `max_keep_ratio`.
        let mut full_pos: Vec<Option<usize>> = vec![None; total_tokens];
        for (pos, tok) in emitted.iter().enumerate() {
            if let EmittedToken::Full {
                idx,
                protected: false,
                ..
            } = *tok
            {
                full_pos[idx] = Some(pos);
            }
        }
        struct MergeBlockCandidate {
            max_pair: f64,
            blk_energy: f64,
            key: usize,
            y0: usize,
            x0: usize,
            cells: [usize; 4],
        }
        let mut merge_candidates: Vec<MergeBlockCandidate> = Vec::new();
        for by in 0..(height / 2) {
            let y0 = by * 2;
            for bx in 0..(width / 2) {
                let x0 = bx * 2;
                let c00 = y0 * width + x0;
                let cells = [c00, c00 + 1, c00 + width, c00 + width + 1];
                if !cells.iter().all(|&c| full_pos[c].is_some()) {
                    continue;
                }
                let p = [
                    patch_slice(latents_f32, cells[0], patch_dim),
                    patch_slice(latents_f32, cells[1], patch_dim),
                    patch_slice(latents_f32, cells[2], patch_dim),
                    patch_slice(latents_f32, cells[3], patch_dim),
                ];
                let mut max_pair = 0.0_f64;
                for i in 0..4 {
                    for j in (i + 1)..4 {
                        max_pair = max_pair.max(symmetric_rel_l2(p[i], p[j]));
                    }
                }
                if !max_pair.is_finite() {
                    continue;
                }
                let blk_energy = cells
                    .iter()
                    .map(|&c| energy[c])
                    .fold(0.0_f64, f64::max);
                merge_candidates.push(MergeBlockCandidate {
                    max_pair,
                    blk_energy,
                    key: c00,
                    y0,
                    x0,
                    cells,
                });
            }
        }
        merge_candidates.sort_by(|a, b| {
            a.max_pair
                .total_cmp(&b.max_pair)
                .then_with(|| a.blk_energy.total_cmp(&b.blk_energy))
                .then_with(|| b.key.cmp(&a.key))
        });

        let mut merged_flags = vec![false; emitted.len()];
        let mut newly_pooled: Vec<EmittedToken> = Vec::new();
        let mut cur_kept = emitted.len();
        for cand in &merge_candidates {
            if cur_kept <= max_keep || cur_kept.saturating_sub(3) < min_keep {
                break;
            }
            for c in cand.cells {
                if let Some(pos) = full_pos[c] {
                    merged_flags[pos] = true;
                }
            }
            newly_pooled.push(EmittedToken::Pooled2x2 {
                y: cand.y0,
                x: cand.x0,
                cells: cand.cells,
                energy: cand.blk_energy,
            });
            cur_kept -= 3;
        }
        if !newly_pooled.is_empty() {
            let mut m_idx = 0usize;
            emitted.retain(|_| {
                let keep = !merged_flags[m_idx];
                m_idx += 1;
                keep
            });
            emitted.extend(newly_pooled);
        }
    }

    if emitted.len() > max_keep {
        // Phase 5b (fallback): only after zero-hole 2×2 pooling is exhausted, drop lowest-energy
        // non-protected tokens (descending row-major key tie-break preserves earlier tokens).
        let mut droppable: Vec<(usize, f64, usize)> = emitted
            .iter()
            .enumerate()
            .filter_map(|(pos, tok)| {
                (!tok.is_protected()).then_some((pos, tok.energy(), tok.row_major_key(width)))
            })
            .collect();
        droppable.sort_by(|&(_, ea, ka), &(_, eb, kb)| {
            ea.total_cmp(&eb).then_with(|| kb.cmp(&ka))
        });
        let drop_n = (emitted.len() - max_keep).min(droppable.len());
        let mut drop_flags = vec![false; emitted.len()];
        for &(pos, _, _) in &droppable[..drop_n] {
            drop_flags[pos] = true;
            dropped_uniform_tokens += match emitted[pos] {
                EmittedToken::Full { .. } => 1,
                EmittedToken::Pooled2x2 { .. } => 4,
            };
        }
        let mut keep_idx = 0usize;
        emitted.retain(|_| {
            let keep = !drop_flags[keep_idx];
            keep_idx += 1;
            keep
        });
    }

    if emitted.len() < min_keep && !dropped_uniform_candidates.is_empty() {
        // Highest energy first; deterministic ascending row-major index tie-break.
        dropped_uniform_candidates.sort_by(|&(idx_a, ea), &(idx_b, eb)| {
            eb.total_cmp(&ea).then_with(|| idx_a.cmp(&idx_b))
        });
        let need = (min_keep - emitted.len()).min(dropped_uniform_candidates.len());
        for &(idx, e) in &dropped_uniform_candidates[..need] {
            emitted.push(EmittedToken::Full {
                idx,
                y: idx / width,
                x: idx % width,
                energy: e,
                protected: false,
            });
            dropped_uniform_tokens -= 1;
        }
    }

    if emitted.len() < min_keep {
        // Still below `min_keep` due to 2×2 pooling: un-pool highest-energy 2×2 blocks first
        // with deterministic ascending row-major tie-break.
        let mut pooled_positions: Vec<(usize, f64, usize)> = emitted
            .iter()
            .enumerate()
            .filter_map(|(pos, tok)| match *tok {
                EmittedToken::Pooled2x2 { y, x, energy: e, .. } => {
                    Some((pos, e, y * width + x))
                }
                EmittedToken::Full { .. } => None,
            })
            .collect();
        pooled_positions.sort_by(|&(_, ea, ka), &(_, eb, kb)| {
            eb.total_cmp(&ea).then_with(|| ka.cmp(&kb))
        });

        let mut replace_flags = vec![false; emitted.len()];
        let mut promoted_full: Vec<EmittedToken> = Vec::new();
        let mut cur_kept = emitted.len();
        for &(pos, _, _) in &pooled_positions {
            if cur_kept >= min_keep {
                break;
            }
            let EmittedToken::Pooled2x2 { cells, .. } = emitted[pos] else {
                continue;
            };
            replace_flags[pos] = true;
            if cur_kept + 3 <= max_keep {
                for c in cells {
                    promoted_full.push(EmittedToken::Full {
                        idx: c,
                        y: c / width,
                        x: c % width,
                        energy: energy[c],
                        protected: false,
                    });
                }
                cur_kept += 3;
            } else {
                let mut sorted_cells: Vec<(usize, f64)> =
                    cells.into_iter().map(|c| (c, energy[c])).collect();
                sorted_cells.sort_by(|&(ia, ea), &(ib, eb)| {
                    eb.total_cmp(&ea).then_with(|| ia.cmp(&ib))
                });
                let take_n = (min_keep - (cur_kept - 1)).clamp(1, 4);
                for &(c, e) in &sorted_cells[..take_n] {
                    promoted_full.push(EmittedToken::Full {
                        idx: c,
                        y: c / width,
                        x: c % width,
                        energy: e,
                        protected: false,
                    });
                }
                dropped_uniform_tokens += 4 - take_n;
                cur_kept = cur_kept - 1 + take_n;
            }
        }
        let mut r_idx = 0usize;
        emitted.retain(|_| {
            let keep = !replace_flags[r_idx];
            r_idx += 1;
            keep
        });
        emitted.extend(promoted_full);
    }

    // 6. Sort deterministically in row-major `(y, x)` order and pack contiguous output arrays.
    emitted.sort_by(|a, b| {
        let (ay, ax) = a.coord_yx();
        let (by, bx) = b.coord_yx();
        ay.total_cmp(&by).then_with(|| ax.total_cmp(&bx))
    });

    let kept_tokens = emitted.len();
    let mut out_latents = Vec::with_capacity(kept_tokens * patch_dim);
    let mut coords_yx = Vec::with_capacity(kept_tokens);
    let mut weights = Vec::with_capacity(kept_tokens);
    let mut full_res_tokens = 0usize;
    let mut pooled_2x2_tokens = 0usize;

    for tok in &emitted {
        match *tok {
            EmittedToken::Full { idx, y, x, .. } => {
                out_latents.extend_from_slice(patch_slice(latents_f32, idx, patch_dim));
                coords_yx.push((y as f32, x as f32));
                weights.push(1);
                full_res_tokens += 1;
            }
            EmittedToken::Pooled2x2 { y, x, cells, .. } => {
                let p0 = patch_slice(latents_f32, cells[0], patch_dim);
                let p1 = patch_slice(latents_f32, cells[1], patch_dim);
                let p2 = patch_slice(latents_f32, cells[2], patch_dim);
                let p3 = patch_slice(latents_f32, cells[3], patch_dim);
                for d in 0..patch_dim {
                    let avg = (f64::from(p0[d])
                        + f64::from(p1[d])
                        + f64::from(p2[d])
                        + f64::from(p3[d]))
                        * 0.25;
                    out_latents.push(avg as f32);
                }
                coords_yx.push((y as f32 + 0.5, x as f32 + 0.5));
                weights.push(4);
                pooled_2x2_tokens += 1;
            }
        }
    }

    debug_assert_eq!(kept_tokens, full_res_tokens + pooled_2x2_tokens);
    debug_assert_eq!(
        full_res_tokens + 4 * pooled_2x2_tokens + dropped_uniform_tokens,
        total_tokens
    );

    let kept_ratio = (kept_tokens as f64 / total_tokens as f64) as f32;
    Ok(SpatialRefCompressResult {
        latents_f32: out_latents,
        coords_yx,
        weights,
        height,
        width,
        patch_dim,
        total_tokens,
        kept_tokens,
        full_res_tokens,
        pooled_2x2_tokens,
        dropped_uniform_tokens,
        kept_ratio,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn make_grid(
        height: usize,
        width: usize,
        patch_dim: usize,
        mut f: impl FnMut(usize, usize, usize) -> f32,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(height * width * patch_dim);
        for y in 0..height {
            for x in 0..width {
                for d in 0..patch_dim {
                    out.push(f(y, x, d));
                }
            }
        }
        out
    }

    fn assert_conservation(res: &SpatialRefCompressResult) {
        assert_eq!(res.kept_tokens, res.full_res_tokens + res.pooled_2x2_tokens);
        assert_eq!(
            res.full_res_tokens + 4 * res.pooled_2x2_tokens + res.dropped_uniform_tokens,
            res.total_tokens
        );
        assert_eq!(res.latents_f32.len(), res.kept_tokens * res.patch_dim);
        assert_eq!(res.coords_yx.len(), res.kept_tokens);
        assert_eq!(res.weights.len(), res.kept_tokens);
        let weight_sum: usize = res.weights.iter().map(|&w| w as usize).sum();
        assert_eq!(weight_sum + res.dropped_uniform_tokens, res.total_tokens);
    }

    #[test]
    fn character_sheet_white_canvas_drops_over_half_and_preserves_all_sharp_foreground() {
        // 24×24 = 576 patches: outer blank white studio canvas (~75% area) + sharp central
        // 12×12 face/figure (`y in 6..18, x in 6..18`, 144 patches = 25% area) with high-frequency
        // spatial detail (eyes, contours, wardrobe seams).
        let (h, w, dim) = (24usize, 24usize, 8usize);
        let is_fg = |y: usize, x: usize| (6..18).contains(&y) && (6..18).contains(&x);
        let latents = make_grid(h, w, dim, |y, x, d| {
            if is_fg(y, x) {
                // Alternating high-frequency detail pattern so every foreground patch has strong
                // local neighbor gradient energy.
                let sign = if (y + x + d).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                sign * (1.2 + 0.1 * ((y * 3 + x * 5 + d) % 7) as f32)
            } else {
                // Uniform studio white canvas with tiny VAE ripple (< 0.01 relative L2).
                2.0 + 0.005 * (((y + x + d) % 3) as f32 - 1.0)
            }
        });

        let cfg = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.08,
            pool_2x2_threshold: 0.16,
            min_keep_ratio: 0.25,
            max_keep_ratio: 1.0,
            border_anchor_stride: 8,
        };
        let res = compress_spatial_ref_tokens(&latents, h, w, dim, None, &cfg).unwrap();
        assert_conservation(&res);

        // Must drop >= 50% of input tokens!
        assert!(
            res.kept_ratio <= 0.50,
            "expected >=50% token reduction on white-canvas sheet, got kept_ratio={}",
            res.kept_ratio
        );
        assert!(res.dropped_uniform_tokens >= h * w / 2);

        // 100% of sharp foreground patches MUST be kept at exact integer (y, x) with weight == 1
        // and unmodified latent values!
        let mut kept_full: HashSet<(usize, usize)> = HashSet::new();
        for (i, (&(cy, cx), &wt)) in res.coords_yx.iter().zip(&res.weights).enumerate() {
            if wt == 1 {
                let (yi, xi) = (cy as usize, cx as usize);
                assert_eq!(cy, yi as f32);
                assert_eq!(cx, xi as f32);
                let orig = &latents[(yi * w + xi) * dim..(yi * w + xi + 1) * dim];
                let got = &res.latents_f32[i * dim..(i + 1) * dim];
                assert_eq!(got, orig);
                kept_full.insert((yi, xi));
            }
        }
        for y in 6..18 {
            for x in 6..18 {
                assert!(
                    kept_full.contains(&(y, x)),
                    "foreground detail patch ({y}, {x}) was lost!"
                );
            }
        }
        // Corners MUST be preserved as sparse perimeter anchors.
        for corner in [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)] {
            assert!(
                kept_full.contains(&corner),
                "perimeter anchor corner {corner:?} must be retained"
            );
        }
    }

    #[test]
    fn roi_mask_is_100_percent_preserved_at_full_1x1_even_inside_uniform_or_capped_regions() {
        let (h, w, dim) = (12usize, 12usize, 4usize);
        // Entire image is completely flat uniform white — normally dropped except anchors!
        let latents = make_grid(h, w, dim, |_, _, _| 1.5_f32);
        let mut roi = vec![false; h * w];
        // Mark an arbitrary interior face box `(4..7, 5..8)` (9 patches) as ROI.
        for y in 4..7 {
            for x in 5..8 {
                roi[y * w + x] = true;
            }
        }
        let cfg = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.10,
            pool_2x2_threshold: 0.20,
            min_keep_ratio: 0.0,
            max_keep_ratio: 0.05, // tighter than ROI + anchors! Protected tokens must STILL survive.
            border_anchor_stride: 6,
        };
        let res = compress_spatial_ref_tokens(&latents, h, w, dim, Some(&roi), &cfg).unwrap();
        assert_conservation(&res);

        let kept_full: HashSet<(usize, usize)> = res
            .coords_yx
            .iter()
            .zip(&res.weights)
            .filter_map(|(&(cy, cx), &wt)| (wt == 1).then_some((cy as usize, cx as usize)))
            .collect();
        for y in 4..7 {
            for x in 5..8 {
                assert!(
                    kept_full.contains(&(y, x)),
                    "ROI patch ({y}, {x}) must ALWAYS be preserved at 1×1"
                );
            }
        }
    }

    #[test]
    fn smooth_non_blank_gradient_triggers_2x2_pooling_with_exact_half_centroids() {
        // 8×8 smooth non-blank 2D color ramp: adjacent relative L2 delta is ~0.07–0.12
        // (above uniform_drop_threshold = 0.03, well below pool_2x2_threshold = 0.30).
        let (h, w, dim) = (8usize, 8usize, 4usize);
        let latents = make_grid(h, w, dim, |y, x, d| match d {
            0 => 1.0 + 0.12 * (y as f32),
            1 => 1.0 + 0.12 * (x as f32),
            2 => 0.5 + 0.06 * ((y + x) as f32),
            _ => 0.25,
        });
        let cfg = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.03,
            pool_2x2_threshold: 0.30,
            min_keep_ratio: 0.0,
            max_keep_ratio: 1.0,
            border_anchor_stride: 8,
        };
        let res = compress_spatial_ref_tokens(&latents, h, w, dim, None, &cfg).unwrap();
        assert_conservation(&res);

        assert_eq!(res.total_tokens, 64);
        assert_eq!(res.full_res_tokens, 0);
        assert_eq!(res.dropped_uniform_tokens, 0);
        assert_eq!(res.pooled_2x2_tokens, 16);
        assert_eq!(res.kept_tokens, 16);
        assert_eq!(res.weights, vec![4u16; 16]);

        // Verify exact `(y + 0.5, x + 0.5)` centroid coordinates AND exact mean latent values!
        let mut tok = 0usize;
        for by in 0..(h / 2) {
            for bx in 0..(w / 2) {
                let (y0, x0) = (by * 2, bx * 2);
                assert_eq!(res.coords_yx[tok], (y0 as f32 + 0.5, x0 as f32 + 0.5));
                for d in 0..dim {
                    let expected = (f64::from(latents[(y0 * w + x0) * dim + d])
                        + f64::from(latents[(y0 * w + x0 + 1) * dim + d])
                        + f64::from(latents[((y0 + 1) * w + x0) * dim + d])
                        + f64::from(latents[((y0 + 1) * w + x0 + 1) * dim + d]))
                        * 0.25;
                    let got = res.latents_f32[tok * dim + d];
                    assert!(
                        (got - expected as f32).abs() < 1e-6,
                        "2×2 mean mismatch at block ({by}, {bx}) dim {d}: got={got}, expected={expected}"
                    );
                }
                tok += 1;
            }
        }
    }

    #[test]
    fn nan_inf_safety_and_deterministic_tie_breaking() {
        // 1. Non-finite patches (NaN and +Inf) are preserved at 1×1 and NEVER averaged into 2×2
        //    neighbors!
        let (h, w, dim) = (4usize, 4usize, 2usize);
        let mut latents = make_grid(h, w, dim, |_, _, _| 1.0_f32);
        // Poison patch (1, 1) with NaN and patch (2, 3) with +Inf.
        latents[(w + 1) * dim] = f32::NAN;
        latents[(2 * w + 3) * dim + 1] = f32::INFINITY;

        let cfg = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.10,
            pool_2x2_threshold: 0.20,
            min_keep_ratio: 0.0,
            max_keep_ratio: 0.10,
            border_anchor_stride: 0,
        };
        let res = compress_spatial_ref_tokens(&latents, h, w, dim, None, &cfg).unwrap();
        assert_conservation(&res);

        let nan_pos = res
            .coords_yx
            .iter()
            .position(|&c| c == (1.0, 1.0))
            .expect("NaN patch (1, 1) must be kept at 1×1");
        assert_eq!(res.weights[nan_pos], 1);
        assert!(res.latents_f32[nan_pos * dim].is_nan());

        let inf_pos = res
            .coords_yx
            .iter()
            .position(|&c| c == (2.0, 3.0))
            .expect("+Inf patch (2, 3) must be kept at 1×1");
        assert_eq!(res.weights[inf_pos], 1);
        assert!(res.latents_f32[inf_pos * dim + 1].is_infinite());

        // Zero other emitted tokens may be poisoned with NaN or Inf!
        for i in 0..res.kept_tokens {
            if i == nan_pos || i == inf_pos {
                continue;
            }
            for d in 0..dim {
                assert!(
                    res.latents_f32[i * dim + d].is_finite(),
                    "clean token {:?} must never be poisoned by non-finite neighbor",
                    res.coords_yx[i]
                );
            }
        }

        // 2. Deterministic tie-breaking under `min_keep_ratio` promotion on completely identical
        //    uniform grid (every interior patch has exact energy 0.0!).
        let flat = vec![1.0_f32; 4 * 4 * 2];
        let cfg_tie = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.05,
            pool_2x2_threshold: 0.0,
            min_keep_ratio: 0.25, // 4 of 16 tokens; stride=0 -> promotes first 4 in row-major order!
            max_keep_ratio: 1.0,
            border_anchor_stride: 0,
        };
        let r1 = compress_spatial_ref_tokens(&flat, 4, 4, 2, None, &cfg_tie).unwrap();
        let r2 = compress_spatial_ref_tokens(&flat, 4, 4, 2, None, &cfg_tie).unwrap();
        assert_conservation(&r1);
        assert_eq!(r1, r2);
        assert_eq!(
            r1.coords_yx,
            vec![(0.0, 0.0), (0.0, 1.0), (0.0, 2.0), (0.0, 3.0)]
        );
    }

    #[test]
    fn min_keep_unpools_smooth_blocks_and_validates_degenerate_inputs() {
        // 1. Odd grid (5×7) + `min_keep_ratio` exceeding 2×2 pooled count triggers deterministic
        //    un-pooling while upholding exact token conservation.
        let (h, w, dim) = (5usize, 7usize, 2usize);
        let latents = make_grid(h, w, dim, |y, x, d| {
            1.0 + 0.08 * (y as f32) + 0.05 * (x as f32) + 0.1 * (d as f32)
        });
        let cfg = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.01,
            pool_2x2_threshold: 0.30,
            min_keep_ratio: 0.70, // ceil(35 * 0.70) = 25
            max_keep_ratio: 0.75, // ceil(35 * 0.75) = 27
            border_anchor_stride: 0,
        };
        let res = compress_spatial_ref_tokens(&latents, h, w, dim, None, &cfg).unwrap();
        assert_conservation(&res);
        assert!(res.kept_tokens >= 25 && res.kept_tokens <= 27);

        // 2. Empty and 1×1 grids + invalid configs fail loudly.
        let def = SpatialRefPruneConfig::default();
        let empty = compress_spatial_ref_tokens(&[], 0, 4, 4, None, &def).unwrap();
        assert_eq!(empty.total_tokens, 0);
        assert_eq!(empty.kept_tokens, 0);
        assert!((empty.kept_ratio - 1.0).abs() < 1e-6);

        let one = compress_spatial_ref_tokens(&[1.0, 2.0], 1, 1, 2, None, &def).unwrap();
        assert_conservation(&one);
        assert_eq!(one.kept_tokens, 1);
        assert_eq!(one.coords_yx, vec![(0.0, 0.0)]);

        assert!(compress_spatial_ref_tokens(&[], 1, 1, 0, None, &def).is_err());
        assert!(compress_spatial_ref_tokens(&[0.0; 3], 1, 2, 2, None, &def).is_err());
        assert!(compress_spatial_ref_tokens(&[0.0; 4], 1, 2, 2, Some(&[true]), &def).is_err());
        assert!(
            compress_spatial_ref_tokens(
                &[0.0; 4],
                1,
                2,
                2,
                None,
                &SpatialRefPruneConfig {
                    uniform_drop_threshold: -0.1,
                    ..def.clone()
                }
            )
            .is_err()
        );
        assert!(
            compress_spatial_ref_tokens(
                &[0.0; 4],
                1,
                2,
                2,
                None,
                &SpatialRefPruneConfig {
                    min_keep_ratio: 0.8,
                    max_keep_ratio: 0.5,
                    ..def
                }
            )
            .is_err()
        );
    }

    #[test]
    fn interior_white_shirt_inside_white_character_sheet_is_never_dropped() {
        // 24×24 white studio character sheet with a sharp character outline ring (`6..18 × 6..18`)
        // enclosing an interior solid white shirt (`9..15 × 9..15`) whose latent vector is
        // IDENTICAL to the outer white studio canvas (`[2.0; dim]`)!
        let (h, w, dim) = (24usize, 24usize, 8usize);
        let in_char = |y: usize, x: usize| (6..18).contains(&y) && (6..18).contains(&x);
        let in_shirt = |y: usize, x: usize| (9..15).contains(&y) && (9..15).contains(&x);
        let latents = make_grid(h, w, dim, |y, x, d| {
            if in_char(y, x) && !in_shirt(y, x) {
                let sign = if (y + x + d).is_multiple_of(2) { 1.0 } else { -1.0 };
                sign * 1.8
            } else {
                2.0_f32
            }
        });

        let cfg = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.08,
            pool_2x2_threshold: 0.16,
            min_keep_ratio: 0.10,
            max_keep_ratio: 1.0,
            border_anchor_stride: 8,
        };
        let res = compress_spatial_ref_tokens(&latents, h, w, dim, None, &cfg).unwrap();
        assert_conservation(&res);

        // Exterior white studio margins MUST still drop cleanly!
        assert!(
            res.dropped_uniform_tokens >= 300,
            "expected outer studio canvas to drop, got dropped={}",
            res.dropped_uniform_tokens
        );

        // Build exact spatial coverage map: every patch of the interior white shirt MUST be
        // covered either by a 1×1 token OR a 2×2 pooled centroid token (ZERO holes!).
        let mut covered = vec![false; h * w];
        for (&(cy, cx), &wt) in res.coords_yx.iter().zip(&res.weights) {
            if wt == 1 {
                covered[(cy as usize) * w + (cx as usize)] = true;
            } else if wt == 4 {
                let y0 = (cy - 0.5) as usize;
                let x0 = (cx - 0.5) as usize;
                for dy in 0..2 {
                    for dx in 0..2 {
                        covered[(y0 + dy) * w + (x0 + dx)] = true;
                    }
                }
            }
        }
        for y in 9..15 {
            for x in 9..15 {
                assert!(
                    covered[y * w + x],
                    "disconnected interior white shirt patch ({y}, {x}) was wrongly dropped!"
                );
            }
        }
    }

    #[test]
    fn single_edge_sky_or_shadow_border_does_not_trigger_blank_margin_dropping() {
        // 12×12 photo with a uniform solid top sky strip (`y == 0` touching top-left & top-right
        // corners, plus `y == 1` still < 35% of perimeter) above a textured landscape scene.
        let (h, w, dim) = (12usize, 12usize, 4usize);
        for sky_rows in [1usize, 2usize] {
            let latents = make_grid(h, w, dim, |y, x, d| {
                if y < sky_rows {
                    1.5_f32
                } else {
                    0.5 + 0.25 * (y as f32) + 0.18 * (x as f32) + 0.1 * (d as f32)
                }
            });
            let cfg = SpatialRefPruneConfig {
                uniform_drop_threshold: 0.08,
                pool_2x2_threshold: 0.25,
                min_keep_ratio: 0.0,
                max_keep_ratio: 1.0,
                border_anchor_stride: 4,
            };
            let res = compress_spatial_ref_tokens(&latents, h, w, dim, None, &cfg).unwrap();
            assert_conservation(&res);
            assert_eq!(
                res.dropped_uniform_tokens, 0,
                "single-edge sky strip (rows={sky_rows}) must NOT trigger blank-margin dropping"
            );
        }
    }

    #[test]
    fn tight_max_keep_ratio_pools_2x2_before_dropping_tokens() {
        // 8×8 smooth non-blank gradient with adjacent relative delta ~0.08–0.12.
        // Set `pool_2x2_threshold = 0.04` so the initial pass keeps all 64 patches at 1×1, then
        // cap via `max_keep_ratio = 0.40` (26 tokens): Phase 5a must compact via zero-hole 2×2
        // pooling instead of punching holes by dropping tokens!
        let (h, w, dim) = (8usize, 8usize, 4usize);
        let latents = make_grid(h, w, dim, |y, x, d| match d {
            0 => 1.0 + 0.12 * (y as f32),
            1 => 1.0 + 0.12 * (x as f32),
            2 => 0.5 + 0.05 * ((y + x) as f32),
            _ => 0.3,
        });
        let cfg = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.0,
            pool_2x2_threshold: 0.04,
            min_keep_ratio: 0.0,
            max_keep_ratio: 0.40,
            border_anchor_stride: 0,
        };
        let res = compress_spatial_ref_tokens(&latents, h, w, dim, None, &cfg).unwrap();
        assert_conservation(&res);
        assert!(res.kept_tokens <= 26, "kept_tokens={} exceeded max_keep=26", res.kept_tokens);
        assert_eq!(
            res.dropped_uniform_tokens, 0,
            "tight max_keep_ratio must pool 2×2 blocks cleanly before punching holes"
        );
        assert!(res.pooled_2x2_tokens >= 13);
    }

    #[test]
    fn profile_mapping_coord_validation_and_dit_weight_estimator_invariants() {
        use crate::adapter::InferenceProfile;

        assert!(SpatialRefPruneConfig::for_profile(InferenceProfile::Exact).is_none());
        assert_eq!(
            SpatialRefPruneConfig::for_profile(InferenceProfile::Quality),
            Some(SpatialRefPruneConfig::conservative())
        );
        assert_eq!(
            SpatialRefPruneConfig::for_profile(InferenceProfile::Fast),
            Some(SpatialRefPruneConfig::default())
        );
        assert_eq!(
            SpatialRefPruneConfig::for_profile(InferenceProfile::Aggressive),
            Some(SpatialRefPruneConfig::aggressive())
        );

        // `grid_divisor = 1` (FLUX.3 Klein / Qwen-Image-2) and `grid_divisor = 2` (H3 latent grid).
        let comp = vec![Some(vec![(0.0, 0.0), (0.5, 1.5)]), None];
        assert_eq!(validate_compressed_ref_coords(&[(4, 4), (2, 3)], &comp, 1).unwrap(), 2 + 6);
        assert_eq!(validate_compressed_ref_coords(&[(4, 4), (4, 6)], &comp, 2).unwrap(), 2 + 6);
        assert!(validate_compressed_ref_coords(&[(4, 4)], &[Some(vec![(2.0, 0.0)])], 2).is_err());
        assert!(validate_compressed_ref_coords(&[(4, 4)], &[Some(vec![(f32::NAN, 0.0)])], 1).is_err());
        assert!(validate_compressed_ref_coords(&[(4, 4)], &[Some(vec![])], 1).is_err());
        assert!(validate_compressed_ref_coords(&[(4, 4)], &comp, 0).is_err());

        // Weight byte estimator scales cleanly across BF16, INT8, 4-bit, and fallback.
        let bf16 = estimate_dit_weight_bytes(10, 1000, 100, Some(200));
        let int8 = estimate_dit_weight_bytes(10, 1000, 100, Some(100));
        let fallback = estimate_dit_weight_bytes(10, 1000, 100, None);
        assert!(bf16 > int8 && int8 > 0);
        assert_eq!(fallback, 20_500);
    }
}
