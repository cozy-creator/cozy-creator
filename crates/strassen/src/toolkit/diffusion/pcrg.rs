//! Modular post-VAE spatiotemporal conditioning token pruner (`strassen::diffusion::pcrg`, `cr-577`,
//! `cr-623`).
//!
//! Pure, model-agnostic PCRG-style static background patch pruning over packed video conditioning
//! latents. Any video or image DiT crate (`minimax-h3`, future Wan / LTX / Flux-Kontext) can prune
//! unchanged background patches while preserving exact RoPE/position IDs via the returned
//! `keep_mask` with zero custom CUDA kernels and zero unmerging.
//!
//! # Key Invariants
//!
//! 1. **Drift Prevention:** Each spatial patch `p` at frame `t` is compared against the **last kept
//!    latent at `(p)`** (NOT `t - 1`). Slow background drift accumulates relative to the last
//!    emitted token and is automatically re-emitted as soon as the cumulative relative L2 delta
//!    exceeds its effective threshold.
//! 2. **Content-Adaptive 2D Spatial-Detail Weighting (`cr-623`):** On 2D latent grids via
//!    [`prune_static_video_tokens_2d`], local 4-neighbor spatial gradient energy protects
//!    high-frequency foreground detail (faces, eyes, hands, patterned wardrobe) with a tighter
//!    effective temporal threshold while compressing flat/static backgrounds (studio walls, sky)
//!    aggressively without requiring a forced `max_keep_ratio` cap.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Minimum L2 norm denominator preventing division-by-zero on all-zero reference patches.
const REL_L2_NORM_EPS: f64 = 1e-6;

/// Configuration for [`prune_static_video_tokens`] and [`prune_static_video_tokens_2d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcrgPruneConfig {
    /// Retain 100% of spatial patches on every frame `t` where `t % anchor_every_frames == 0`.
    /// Set to `0` to disable periodic full-frame anchors past frame `0`.
    pub anchor_every_frames: usize,
    /// Base relative L2 delta threshold:
    /// `||x(t, p) - x(last_kept(p), p)||_2 / max(||x(last_kept(p), p)||_2, 1e-6)`.
    /// A patch is kept whenever its relative L2 delta strictly exceeds its effective threshold
    /// (`l2_rel_threshold` on flat regions or the 1D path, scaled down by local 2D spatial detail
    /// energy when `spatial_detail_sensitivity > 0.0` in [`prune_static_video_tokens_2d`]).
    pub l2_rel_threshold: f32,
    /// Minimum fraction of total tokens in `[0.0, 1.0]` that MUST be retained.
    /// If thresholding keeps fewer than `ceil(total_tokens * min_keep_ratio)` tokens, the pruned
    /// patches with the largest detail-weighted motion scores are promoted (breaking ties
    /// deterministically by ascending token index `(frame * patches_per_frame + patch)`).
    pub min_keep_ratio: f32,
    /// Optional upper bound on retained token fraction in `[0.0, 1.0]` (defaults to `1.0` = no
    /// cap). When real video VAE latents have elevated static-background grain so more than
    /// `ceil(total_tokens * max_keep_ratio)` tokens exceed threshold, non-forced tokens are pruned
    /// from lowest detail-weighted motion score upward while keeping 100% of forced anchor/first/
    /// last/protected/non-finite tokens and the highest-motion / highest-detail foreground patches.
    #[serde(default = "default_one")]
    pub max_keep_ratio: f32,
    /// Always keep 100% of frame `0` (defaults to `true`). When `false`, frame `0` still
    /// establishes the initial temporal reference baseline for frames `1..num_frames` unless a
    /// later frame is kept, but frame `0` patches themselves may be pruned (unless protected or
    /// preserved via `preserve_last_frame` on a 1-frame clip).
    #[serde(default = "default_true")]
    pub preserve_first_frame: bool,
    /// Always keep 100% of the final frame `num_frames - 1` (defaults to `false`).
    #[serde(default)]
    pub preserve_last_frame: bool,
    /// Sensitivity weighting temporal thresholds by dimensionless clip-relative 2D 4-neighbor
    /// spatial gradient excess `((detail_energy - g_floor) / max(g_floor, 0.05)).max(0.0)` in
    /// [`prune_static_video_tokens_2d`] (defaults to `0.0` on [`Self::default`] for 1D backwards
    /// compatibility; set `> 0.0` via [`Self::adaptive`] for content-adaptive pruning).
    #[serde(default)]
    pub spatial_detail_sensitivity: f32,
    /// Minimum floor `>= 0.0` (defaults to `0.08`) clamped below the clip's own 30th-percentile
    /// spatial gradient baseline (`g_floor = p30(g).max(spatial_flat_floor)`). Patches with
    /// `detail_energy <= g_floor` are flat/low-detail background and use `detail_weight = 1.0`.
    #[serde(default = "default_spatial_flat_floor")]
    pub spatial_flat_floor: f32,
    /// Multiplier applied to the clip's 15th-percentile frame-to-frame temporal noise floor
    /// (`delta_p15`) to auto-calibrate the effective base temporal threshold across different
    /// Video VAE latent scales (defaults to `0.0` on [`Self::default`] to disable auto-calibration
    /// for fixed-threshold / 1D backwards compatibility; `1.65` on [`Self::adaptive`]).
    #[serde(default)]
    pub auto_noise_floor_multiplier: f32,
    /// Upper clamp for the auto-calibrated base temporal threshold when
    /// `auto_noise_floor_multiplier > 0.0` and `max_auto_threshold > l2_rel_threshold` (defaults to
    /// `0.0` on [`Self::default`]; `0.58` on [`Self::adaptive`]). Prevents whole-frame whip-pans
    /// from mistaking global camera motion for static VAE noise.
    #[serde(default)]
    pub max_auto_threshold: f32,
    /// Optional 2D spatial tile edge length for Sol-block-coherent whole-tile pruning & tile-major
    /// ordering in [`prune_static_video_tokens_2d`] (`cr-623`).
    /// - `0` or `1` (default on [`Self::default`]): per-patch row-major behavior (100% backwards
    ///   compatible).
    /// - `8` (default on [`Self::adaptive`]): whole `8×8` (64-token) 2D tiles aligned to Sol's
    ///   `block_size = 64` so retained tokens form razor-sharp single-frame `128×128 px` key blocks
    ///   without ragged block-mean smearing.
    #[serde(default)]
    pub tile_size: usize,
}

const fn default_true() -> bool {
    true
}

const fn default_one() -> f32 {
    1.0
}

const fn default_spatial_flat_floor() -> f32 {
    0.08
}

impl Default for PcrgPruneConfig {
    fn default() -> Self {
        Self {
            anchor_every_frames: 8,
            l2_rel_threshold: 0.08,
            min_keep_ratio: 0.25,
            max_keep_ratio: 1.0,
            preserve_first_frame: true,
            preserve_last_frame: false,
            spatial_detail_sensitivity: 0.0,
            spatial_flat_floor: default_spatial_flat_floor(),
            auto_noise_floor_multiplier: 0.0,
            max_auto_threshold: 0.0,
            tile_size: 0,
        }
    }
}

impl PcrgPruneConfig {
    /// Content-adaptive, VAE-scale-invariant, Sol-block-coherent 2D `8×8` tile PCRG profile
    /// (`cr-623`): self-calibrates its background spatial baseline (`p30`) and static temporal
    /// jitter floor (`1.85 * p15`, clamped to `[0.06, 0.58]`), scores whole `8×8` tiles via upper-
    /// tail `p85` detail-weighted motion so any face/hand/wardrobe corner keeps all 64 patches
    /// intact, and emits retained tiles in contiguous tile-major order for Sol `block_size = 64`.
    pub fn adaptive() -> Self {
        Self {
            anchor_every_frames: 8,
            l2_rel_threshold: 0.06,
            min_keep_ratio: 0.25,
            max_keep_ratio: 1.0,
            preserve_first_frame: true,
            preserve_last_frame: true,
            spatial_detail_sensitivity: 3.0,
            spatial_flat_floor: 0.08,
            auto_noise_floor_multiplier: 1.85,
            max_auto_threshold: 0.58,
            tile_size: 8,
        }
    }
}

/// Output of [`prune_static_video_tokens`] and [`prune_static_video_tokens_2d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcrgPruneResult {
    /// Row-major mask of length `num_frames * patches_per_frame` (`true` = keep token).
    pub keep_mask: Vec<bool>,
    /// Retained row-major token indices in optimal attention packing order:
    /// - Strictly ascending row-major order on 1D or `tile_size <= 1`.
    /// - Contiguous tile-major `(t, ty, tx, ly, lx)` order (full `tile_size × tile_size` tiles
    ///   first so Sol 64-token blocks stay phase-aligned across frames, followed by partial edge
    ///   tiles) when `tile_size > 1` on the 2D path.
    #[serde(default)]
    pub kept_order: Vec<usize>,
    /// Total input conditioning tokens (`num_frames * patches_per_frame`).
    pub total_tokens: usize,
    /// Number of retained tokens (`keep_mask.iter().filter(|&&k| k).count()`).
    pub kept_tokens: usize,
    /// Number of pruned tokens (`total_tokens - kept_tokens`).
    pub pruned_tokens: usize,
    /// Fraction of tokens kept (`kept_tokens / total_tokens`, or `1.0` when `total_tokens == 0`).
    pub kept_ratio: f32,
    /// Mean local 4-neighbor spatial gradient energy across all finite tokens on the 2D path
    /// ([`prune_static_video_tokens_2d`]), or `0.0` on the 1D path ([`prune_static_video_tokens`]).
    #[serde(default)]
    pub mean_spatial_energy: f32,
    /// Clip-adaptive 30th-percentile spatial gradient energy baseline (`p30(g)`) on the 2D path
    /// (`0.0` on the 1D path or when `frame_height * frame_width <= 1`).
    #[serde(default)]
    pub spatial_floor_p30: f32,
    /// Clip-adaptive 15th-percentile frame-to-frame temporal relative-L2 noise floor (`p15`) across
    /// finite non-forced patches (`0.0` when unavailable).
    #[serde(default)]
    pub temporal_noise_p15: f32,
    /// Effective base temporal relative-L2 threshold used after optional auto-calibration.
    #[serde(default)]
    pub effective_threshold: f32,
    /// Median (`p50`) frame-to-frame temporal relative-L2 delta across finite non-forced patches.
    #[serde(default)]
    pub delta_p50: f32,
    /// 75th-percentile (`p75`) frame-to-frame temporal relative-L2 delta across finite non-forced
    /// patches.
    #[serde(default)]
    pub delta_p75: f32,
}

impl PcrgPruneResult {
    /// Collect retained token indices in strictly ascending row-major order.
    pub fn kept_indices(&self) -> Vec<usize> {
        self.keep_mask
            .iter()
            .enumerate()
            .filter_map(|(idx, &keep)| keep.then_some(idx))
            .collect()
    }

    /// Collect retained token indices in Sol-coherent packing order (tile-major `(t, ty, tx, ly, lx)`
    /// when `tile_size > 1`, or strictly ascending row-major order when `tile_size <= 1` / 1D).
    pub fn kept_indices_ordered(&self) -> Vec<usize> {
        if self.kept_order.len() == self.kept_tokens {
            self.kept_order.clone()
        } else {
            self.kept_indices()
        }
    }
}

/// Compute relative L2 distance between `cur` and `reference` in `f64`.
///
/// Any non-finite element returns `f64::INFINITY` so corrupted or extreme tokens are never
/// silently pruned.
#[inline]
fn relative_l2_delta(cur: &[f32], reference: &[f32]) -> f64 {
    debug_assert_eq!(cur.len(), reference.len());
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&c, &r) in cur.iter().zip(reference.iter()) {
        if !c.is_finite() || !r.is_finite() {
            return f64::INFINITY;
        }
        let d = f64::from(c) - f64::from(r);
        let rv = f64::from(r);
        diff_sq += d * d;
        ref_sq += rv * rv;
    }
    if diff_sq == 0.0 {
        return 0.0;
    }
    diff_sq.sqrt() / ref_sq.sqrt().max(REL_L2_NORM_EPS)
}

/// Symmetric relative L2 distance between two patch vectors in `f64`:
/// `||a - b||_2 / max(||a||_2, ||b||_2, 1e-6)` (matching `strassen::diffusion::spatial_prune`).
///
/// Any non-finite element returns `f64::INFINITY` so corrupted patches are never silently pruned.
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
    if !diff_sq.is_finite() || !a_sq.is_finite() || !b_sq.is_finite() {
        return f64::INFINITY;
    }
    if diff_sq == 0.0 {
        return 0.0;
    }
    let denom = a_sq.sqrt().max(b_sq.sqrt()).max(REL_L2_NORM_EPS);
    diff_sq.sqrt() / denom
}

/// Deterministic index for empirical quantile `q ∈ [0.0, 1.0]` over `len >= 1` items.
#[inline]
fn quantile_idx(len: usize, q: f64) -> usize {
    debug_assert!(len > 0);
    (((len - 1) as f64) * q.clamp(0.0, 1.0)).round() as usize
}

/// Compute per-token 4-neighbor spatial gradient energy `g(t, y, x)`, mean finite spatial energy,
/// and the 30th-percentile finite spatial energy baseline `p30(g)` across a contiguous
/// `[num_frames, frame_height, frame_width, patch_dim]` grid.
///
/// Exploits symmetry of [`symmetric_rel_l2`] across horizontal and vertical edges (2 comparisons
/// per interior cell instead of 4). Non-finite patches or neighbors produce `f64::INFINITY`.
fn compute_spatial_energies_2d(
    latents_f32: &[f32],
    num_frames: usize,
    frame_height: usize,
    frame_width: usize,
    patch_dim: usize,
) -> (Vec<f64>, f32, f64) {
    let patches_per_frame = frame_height * frame_width;
    let total_tokens = num_frames * patches_per_frame;
    if total_tokens == 0 || patches_per_frame <= 1 {
        return (vec![0.0_f64; total_tokens], 0.0, 0.0);
    }

    let mut energies = vec![0.0_f64; total_tokens];
    let patch_at = |idx: usize| -> &[f32] {
        let off = idx * patch_dim;
        &latents_f32[off..off + patch_dim]
    };

    for t in 0..num_frames {
        let frame_base = t * patches_per_frame;
        for y in 0..frame_height {
            let row_base = frame_base + y * frame_width;
            for x in 0..frame_width {
                let idx = row_base + x;
                let cur = patch_at(idx);
                if x + 1 < frame_width {
                    let right_idx = idx + 1;
                    let d = symmetric_rel_l2(cur, patch_at(right_idx));
                    if d > energies[idx] {
                        energies[idx] = d;
                    }
                    if d > energies[right_idx] {
                        energies[right_idx] = d;
                    }
                }
                if y + 1 < frame_height {
                    let down_idx = idx + frame_width;
                    let d = symmetric_rel_l2(cur, patch_at(down_idx));
                    if d > energies[idx] {
                        energies[idx] = d;
                    }
                    if d > energies[down_idx] {
                        energies[down_idx] = d;
                    }
                }
            }
        }
    }

    let mut finite_sum = 0.0_f64;
    let mut finite_vals = Vec::with_capacity(total_tokens);
    for &e in &energies {
        if e.is_finite() {
            finite_sum += e;
            finite_vals.push(e);
        }
    }
    let (mean_spatial_energy, spatial_floor_p30) = if !finite_vals.is_empty() {
        let mean = (finite_sum / (finite_vals.len() as f64)) as f32;
        let p30_idx = quantile_idx(finite_vals.len(), 0.30);
        let (_, p30, _) = finite_vals.select_nth_unstable_by(p30_idx, f64::total_cmp);
        (mean, *p30)
    } else {
        (0.0, 0.0)
    };
    (energies, mean_spatial_energy, spatial_floor_p30)
}

/// Fast O(N) read-only scan of frame-to-frame `relative_l2_delta(t, t - 1)` across all finite
/// non-forced patches (`t in 1..num_frames`), returning `(p15, p50, p75)` and whether any sample
/// was observed.
fn compute_temporal_delta_quantiles(
    latents_f32: &[f32],
    num_frames: usize,
    patches_per_frame: usize,
    patch_dim: usize,
    protected_patches: Option<&[bool]>,
    cfg: &PcrgPruneConfig,
) -> Option<(f64, f64, f64)> {
    if num_frames < 2 || patches_per_frame == 0 {
        return None;
    }
    let mut raw_deltas = Vec::with_capacity((num_frames - 1) * patches_per_frame);
    for t in 1..num_frames {
        let is_anchor = cfg.anchor_every_frames > 0 && t % cfg.anchor_every_frames == 0;
        let is_last = cfg.preserve_last_frame && t + 1 == num_frames;
        if is_anchor || is_last {
            continue;
        }
        let frame_base = t * patches_per_frame;
        let prev_base = (t - 1) * patches_per_frame;
        for p in 0..patches_per_frame {
            let idx = frame_base + p;
            if protected_patches.is_some_and(|m| m[idx]) {
                continue;
            }
            let cur_off = idx * patch_dim;
            let prev_off = (prev_base + p) * patch_dim;
            let d = relative_l2_delta(
                &latents_f32[cur_off..cur_off + patch_dim],
                &latents_f32[prev_off..prev_off + patch_dim],
            );
            if d.is_finite() {
                raw_deltas.push(d);
            }
        }
    }
    if raw_deltas.is_empty() {
        return None;
    }
    let n = raw_deltas.len();
    let i75 = quantile_idx(n, 0.75);
    let i50 = quantile_idx(n, 0.50);
    let i15 = quantile_idx(n, 0.15);
    let (_, p75_ref, _) = raw_deltas.select_nth_unstable_by(i75, f64::total_cmp);
    let p75 = *p75_ref;
    let (_, p50_ref, _) = raw_deltas[..=i75].select_nth_unstable_by(i50, f64::total_cmp);
    let p50 = *p50_ref;
    let (_, p15_ref, _) = raw_deltas[..=i50].select_nth_unstable_by(i15, f64::total_cmp);
    let p15 = *p15_ref;
    Some((p15, p50, p75))
}

/// Prune temporally redundant conditioning video latent patches using PCRG-style spatial
/// change detection against each spatial location's **last kept** latent.
///
/// # Layout
/// - `latents_f32`: contiguous `[num_frames, patches_per_frame, patch_dim]` row-major `f32`
///   patch vectors.
/// - `protected_patches`: optional `[num_frames * patches_per_frame]` boolean mask marking
///   foreground or region-of-interest patches that must NEVER be pruned.
///
/// # Invariants
/// 1. Frame `0` is always kept when `cfg.preserve_first_frame` is `true` (establishing the
///    temporal reference for every spatial patch `p`).
/// 2. Every periodic anchor frame `t` where `cfg.anchor_every_frames > 0 && t % cfg.anchor_every_frames == 0`
///    is 100% kept.
/// 3. The final frame `num_frames - 1` is 100% kept when `cfg.preserve_last_frame` is `true`.
/// 4. Every patch where `protected_patches[t * patches_per_frame + p] == true` is kept.
/// 5. Every non-forced patch `(t, p)` is compared against `last_kept_frame[p]` (NOT `t - 1`),
///    updating `last_kept_frame[p] = t` whenever `(t, p)` is retained so slow drift cannot
///    accumulate unpruned.
/// 6. If the resulting kept count falls below `ceil(total_tokens * cfg.min_keep_ratio)`, the
///    pruned patches with the highest relative L2 deltas are promoted with deterministic
///    ascending-index tie-breaking.
pub fn prune_static_video_tokens(
    latents_f32: &[f32],
    num_frames: usize,
    patches_per_frame: usize,
    patch_dim: usize,
    protected_patches: Option<&[bool]>,
    cfg: &PcrgPruneConfig,
) -> Result<PcrgPruneResult> {
    prune_static_video_tokens_inner(
        latents_f32,
        num_frames,
        patches_per_frame,
        None,
        patch_dim,
        protected_patches,
        cfg,
    )
}

/// Content-adaptive 2D spatial-detail-weighted PCRG token pruner over a contiguous
/// `[num_frames, frame_height, frame_width, patch_dim]` row-major video conditioning latent grid
/// (`cr-623`).
///
/// Extends [`prune_static_video_tokens`] with zero-overhead local 4-neighbor spatial gradient
/// weighting when `cfg.spatial_detail_sensitivity > 0.0` and `frame_height * frame_width > 1`:
/// - Computes `g(t, y, x) = max(symmetric_rel_l2(patch(t, y, x), neighbor))` over in-bounds
///   4-neighbors `(y-1, x), (y+1, x), (y, x-1), (y, x+1)`.
/// - Takes `detail_energy = max(g(t, y, x), g(last_kept(p), y, x))` so high-detail regions moving
///   into OR out of a cell are both protected.
/// - Tightens the effective temporal threshold strictly on textured/high-detail patches while
///   leaving flat background patches (`detail_energy <= cfg.spatial_flat_floor`) at the full
///   `cfg.l2_rel_threshold`:
///   `effective_threshold = l2_rel_threshold / (1 + spatial_detail_sensitivity * max(detail_energy - spatial_flat_floor, 0))`.
/// - Force-keeps any patch whose `detail_energy` or temporal delta is non-finite.
pub fn prune_static_video_tokens_2d(
    latents_f32: &[f32],
    num_frames: usize,
    frame_height: usize,
    frame_width: usize,
    patch_dim: usize,
    protected_patches: Option<&[bool]>,
    cfg: &PcrgPruneConfig,
) -> Result<PcrgPruneResult> {
    let patches_per_frame = frame_height
        .checked_mul(frame_width)
        .ok_or_else(|| Error::Config("frame_height * frame_width overflows usize".into()))?;
    prune_static_video_tokens_inner(
        latents_f32,
        num_frames,
        patches_per_frame,
        Some((frame_height, frame_width)),
        patch_dim,
        protected_patches,
        cfg,
    )
}

fn prune_static_video_tokens_inner(
    latents_f32: &[f32],
    num_frames: usize,
    patches_per_frame: usize,
    frame_hw: Option<(usize, usize)>,
    patch_dim: usize,
    protected_patches: Option<&[bool]>,
    cfg: &PcrgPruneConfig,
) -> Result<PcrgPruneResult> {
    if !cfg.l2_rel_threshold.is_finite() || cfg.l2_rel_threshold < 0.0 {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.l2_rel_threshold must be finite and >= 0.0, got {}",
            cfg.l2_rel_threshold
        )));
    }
    if !cfg.min_keep_ratio.is_finite() || !(0.0..=1.0).contains(&cfg.min_keep_ratio) {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.min_keep_ratio must be finite and in [0.0, 1.0], got {}",
            cfg.min_keep_ratio
        )));
    }
    if !cfg.max_keep_ratio.is_finite() || !(0.0..=1.0).contains(&cfg.max_keep_ratio) {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.max_keep_ratio must be finite and in [0.0, 1.0], got {}",
            cfg.max_keep_ratio
        )));
    }
    if cfg.max_keep_ratio < cfg.min_keep_ratio {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.max_keep_ratio ({}) must be >= min_keep_ratio ({})",
            cfg.max_keep_ratio, cfg.min_keep_ratio
        )));
    }
    if !cfg.spatial_detail_sensitivity.is_finite() || cfg.spatial_detail_sensitivity < 0.0 {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.spatial_detail_sensitivity must be finite and >= 0.0, got {}",
            cfg.spatial_detail_sensitivity
        )));
    }
    if !cfg.spatial_flat_floor.is_finite() || cfg.spatial_flat_floor < 0.0 {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.spatial_flat_floor must be finite and >= 0.0, got {}",
            cfg.spatial_flat_floor
        )));
    }
    if !cfg.auto_noise_floor_multiplier.is_finite() || cfg.auto_noise_floor_multiplier < 0.0 {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.auto_noise_floor_multiplier must be finite and >= 0.0, got {}",
            cfg.auto_noise_floor_multiplier
        )));
    }
    if !cfg.max_auto_threshold.is_finite() || cfg.max_auto_threshold < 0.0 {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.max_auto_threshold must be finite and >= 0.0, got {}",
            cfg.max_auto_threshold
        )));
    }

    if patch_dim == 0 {
        return Err(Error::Config(
            "patch_dim must be >= 1 for prune_static_video_tokens".into(),
        ));
    }
    let total_tokens = num_frames
        .checked_mul(patches_per_frame)
        .ok_or_else(|| Error::Config("num_frames * patches_per_frame overflows usize".into()))?;
    let expected_floats = total_tokens
        .checked_mul(patch_dim)
        .ok_or_else(|| Error::Config("total_tokens * patch_dim overflows usize".into()))?;
    if latents_f32.len() != expected_floats {
        return Err(Error::Config(format!(
            "latents_f32 length {} != expected num_frames({num_frames}) * patches_per_frame({patches_per_frame}) * patch_dim({patch_dim}) = {expected_floats}",
            latents_f32.len()
        )));
    }
    if let Some(prot) = protected_patches
        && prot.len() != total_tokens
    {
        return Err(Error::Config(format!(
            "protected_patches length {} != total_tokens ({total_tokens})",
            prot.len()
        )));
    }

    if total_tokens == 0 {
        return Ok(PcrgPruneResult {
            keep_mask: Vec::new(),
            kept_order: Vec::new(),
            total_tokens: 0,
            kept_tokens: 0,
            pruned_tokens: 0,
            kept_ratio: 1.0,
            mean_spatial_energy: 0.0,
            spatial_floor_p30: 0.0,
            temporal_noise_p15: 0.0,
            effective_threshold: cfg.l2_rel_threshold,
            delta_p50: 0.0,
            delta_p75: 0.0,
        });
    }

    let (spatial_energies, mean_spatial_energy, spatial_floor_p30) = match frame_hw {
        Some((h, w)) if h * w > 1 => {
            let (energies, mean, p30) =
                compute_spatial_energies_2d(latents_f32, num_frames, h, w, patch_dim);
            (Some(energies), mean, p30)
        }
        _ => (None, 0.0, 0.0),
    };
    let use_spatial_weighting =
        spatial_energies.is_some() && cfg.spatial_detail_sensitivity > 0.0;
    let sensitivity = f64::from(cfg.spatial_detail_sensitivity);
    let g_floor = spatial_floor_p30.max(f64::from(cfg.spatial_flat_floor));
    let g_floor_denom = g_floor.max(0.05);

    let base_threshold = f64::from(cfg.l2_rel_threshold);
    let auto_cal_enabled =
        cfg.auto_noise_floor_multiplier > 0.0 && cfg.max_auto_threshold > cfg.l2_rel_threshold;
    let (temporal_noise_p15, delta_p50, delta_p75, effective_base_threshold) =
        if auto_cal_enabled || frame_hw.is_some() {
            if let Some((p15, p50, p75)) = compute_temporal_delta_quantiles(
                latents_f32,
                num_frames,
                patches_per_frame,
                patch_dim,
                protected_patches,
                cfg,
            ) {
                let eff = if auto_cal_enabled {
                    (p15 * f64::from(cfg.auto_noise_floor_multiplier))
                        .clamp(base_threshold, f64::from(cfg.max_auto_threshold))
                } else {
                    base_threshold
                };
                (p15, p50, p75, eff)
            } else {
                (0.0, 0.0, 0.0, base_threshold)
            }
        } else {
            (0.0, 0.0, 0.0, base_threshold)
        };
    let threshold = effective_base_threshold;
    let ratio_to_count = |ratio: f32| -> usize {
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
    };
    let min_keep = ratio_to_count(cfg.min_keep_ratio);
    let max_keep = ratio_to_count(cfg.max_keep_ratio).max(min_keep);

    let mut keep_mask = vec![false; total_tokens];
    let mut kept_tokens = 0usize;
    // Frame 0 always serves as the initial temporal reference baseline for every spatial patch `p`;
    // whenever a patch `(t, p)` is retained, `last_ref` advances to `t` so slow drift accumulates
    // against the last emitted token rather than `t - 1`.
    let mut last_kept_frame: Vec<usize> = vec![0; patches_per_frame];

    let kept_order = if let Some((frame_h, frame_w)) = frame_hw
        && cfg.tile_size > 1
    {
        // Sol-block-coherent 2D whole-tile pruning (`cr-623`): evaluate and keep/drop whole
        // `tile_size × tile_size` tiles (zero fragmented tiles!), using upper-tail `p85`
        // detail-weighted motion inside each tile so any small face/hand/wardrobe corner retains
        // all patches in its tile while static background tiles drop cleanly.
        struct TileRecord {
            tile_id: usize,
            frame: usize,
            y0: usize,
            y1: usize,
            x0: usize,
            x1: usize,
            score: f64,
            len: usize,
        }

        let tile_size = cfg.tile_size;
        let full_tile_area = tile_size.saturating_mul(tile_size);
        let tiles_y = frame_h.div_ceil(tile_size);
        let tiles_x = frame_w.div_ceil(tile_size);
        let mut optional_kept_tiles: Vec<TileRecord> = Vec::new();
        let mut pruned_tile_candidates: Vec<TileRecord> = Vec::new();
        let mut tile_scores: Vec<f64> = Vec::with_capacity(full_tile_area.min(patches_per_frame));

        for t in 0..num_frames {
            let is_first = t == 0;
            let is_anchor = cfg.anchor_every_frames > 0 && t > 0 && t % cfg.anchor_every_frames == 0;
            let is_last = cfg.preserve_last_frame && t + 1 == num_frames;
            let frame_forced = (is_first && cfg.preserve_first_frame) || is_anchor || is_last;
            let frame_base = t * patches_per_frame;

            for ty in 0..tiles_y {
                let y0 = ty * tile_size;
                let y1 = (y0 + tile_size).min(frame_h);
                for tx in 0..tiles_x {
                    let x0 = tx * tile_size;
                    let x1 = (x0 + tile_size).min(frame_w);
                    let tile_len = (y1 - y0) * (x1 - x0);
                    let tile_id = (t * tiles_y + ty) * tiles_x + tx;

                    let mut tile_forced = frame_forced;
                    tile_scores.clear();

                    if !tile_forced {
                        'scan_tile: for y in y0..y1 {
                            for x in x0..x1 {
                                let p = y * frame_w + x;
                                let idx = frame_base + p;
                                if protected_patches.is_some_and(|m| m[idx]) {
                                    tile_forced = true;
                                    break 'scan_tile;
                                }
                                if is_first {
                                    let cur_off = idx * patch_dim;
                                    let patch_non_finite = latents_f32[cur_off..cur_off + patch_dim]
                                        .iter()
                                        .any(|v| !v.is_finite());
                                    let spatial_non_finite = use_spatial_weighting
                                        && spatial_energies
                                            .as_ref()
                                            .is_some_and(|e| !e[idx].is_finite());
                                    if patch_non_finite || spatial_non_finite {
                                        tile_forced = true;
                                        break 'scan_tile;
                                    }
                                    continue;
                                }
                                let ref_t = last_kept_frame[p];
                                let ref_idx = ref_t * patches_per_frame + p;
                                let weight = if use_spatial_weighting
                                    && let Some(ref energies) = spatial_energies
                                {
                                    let cur_e = energies[idx];
                                    let ref_e = energies[ref_idx];
                                    if !cur_e.is_finite() || !ref_e.is_finite() {
                                        tile_forced = true;
                                        break 'scan_tile;
                                    }
                                    let detail_energy = cur_e.max(ref_e);
                                    let g_excess =
                                        ((detail_energy - g_floor) / g_floor_denom).max(0.0);
                                    1.0 + sensitivity * g_excess
                                } else {
                                    1.0
                                };
                                let cur_off = idx * patch_dim;
                                let ref_off = ref_idx * patch_dim;
                                let delta = relative_l2_delta(
                                    &latents_f32[cur_off..cur_off + patch_dim],
                                    &latents_f32[ref_off..ref_off + patch_dim],
                                );
                                if !delta.is_finite() {
                                    tile_forced = true;
                                    break 'scan_tile;
                                }
                                tile_scores.push(delta * weight);
                            }
                        }
                    }

                    let keep_tile = if tile_forced {
                        true
                    } else if is_first {
                        pruned_tile_candidates.push(TileRecord {
                            tile_id,
                            frame: t,
                            y0,
                            y1,
                            x0,
                            x1,
                            score: 0.0,
                            len: tile_len,
                        });
                        false
                    } else {
                        let p85_idx = quantile_idx(tile_scores.len(), 0.85);
                        let (_, p85_ref, _) =
                            tile_scores.select_nth_unstable_by(p85_idx, f64::total_cmp);
                        let tile_score = *p85_ref;
                        let rec = TileRecord {
                            tile_id,
                            frame: t,
                            y0,
                            y1,
                            x0,
                            x1,
                            score: tile_score,
                            len: tile_len,
                        };
                        if tile_score > threshold {
                            optional_kept_tiles.push(rec);
                            true
                        } else {
                            pruned_tile_candidates.push(rec);
                            false
                        }
                    };

                    if keep_tile {
                        for y in y0..y1 {
                            for x in x0..x1 {
                                let p = y * frame_w + x;
                                let idx = frame_base + p;
                                keep_mask[idx] = true;
                                last_kept_frame[p] = t;
                            }
                        }
                        kept_tokens += tile_len;
                    }
                }
            }
        }

        // Enforce `max_keep_ratio` and `min_keep_ratio` strictly at whole-tile granularity (never
        // shredding a tile and never violating `min_keep` while trimming toward `max_keep`).
        if kept_tokens > max_keep && !optional_kept_tiles.is_empty() {
            optional_kept_tiles.sort_by(|a, b| {
                a.score
                    .total_cmp(&b.score)
                    .then_with(|| b.tile_id.cmp(&a.tile_id))
            });
            for tile in &optional_kept_tiles {
                if kept_tokens <= max_keep {
                    break;
                }
                if kept_tokens.saturating_sub(tile.len) < min_keep {
                    continue;
                }
                let frame_base = tile.frame * patches_per_frame;
                for y in tile.y0..tile.y1 {
                    for x in tile.x0..tile.x1 {
                        keep_mask[frame_base + y * frame_w + x] = false;
                    }
                }
                kept_tokens -= tile.len;
            }
        }

        if kept_tokens < min_keep && !pruned_tile_candidates.is_empty() {
            pruned_tile_candidates.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.tile_id.cmp(&b.tile_id))
            });
            for tile in &pruned_tile_candidates {
                if kept_tokens >= min_keep {
                    break;
                }
                let frame_base = tile.frame * patches_per_frame;
                for y in tile.y0..tile.y1 {
                    for x in tile.x0..tile.x1 {
                        keep_mask[frame_base + y * frame_w + x] = true;
                    }
                }
                kept_tokens += tile.len;
            }
        }

        // Emit retained tokens in contiguous tile-major `(t, ty, tx, ly, lx)` order: ALL full
        // `tile_size × tile_size` tiles first (preventing edge-strip phase drift across Sol
        // 64-token blocks on non-multiple frame widths like 24×42), followed by partial edge tiles.
        let mut order = Vec::with_capacity(kept_tokens);
        let mut edge_order = Vec::new();
        for t in 0..num_frames {
            let frame_base = t * patches_per_frame;
            for ty in 0..tiles_y {
                let y0 = ty * tile_size;
                let y1 = (y0 + tile_size).min(frame_h);
                for tx in 0..tiles_x {
                    let x0 = tx * tile_size;
                    let x1 = (x0 + tile_size).min(frame_w);
                    let first_idx = frame_base + y0 * frame_w + x0;
                    if !keep_mask[first_idx] {
                        continue;
                    }
                    let tile_len = (y1 - y0) * (x1 - x0);
                    let dst = if tile_len == full_tile_area {
                        &mut order
                    } else {
                        &mut edge_order
                    };
                    for y in y0..y1 {
                        let row_base = frame_base + y * frame_w;
                        for x in x0..x1 {
                            dst.push(row_base + x);
                        }
                    }
                }
            }
        }
        order.extend(edge_order);
        order
    } else {
        let mut pruned_candidates: Vec<(usize, f64)> = Vec::new();
        let mut optional_kept: Vec<(usize, f64)> = Vec::new();

        for t in 0..num_frames {
            let is_first = t == 0;
            let is_anchor = cfg.anchor_every_frames > 0 && t > 0 && t % cfg.anchor_every_frames == 0;
            let is_last = cfg.preserve_last_frame && t + 1 == num_frames;
            let frame_base = t * patches_per_frame;

            for (p, last_ref) in last_kept_frame.iter_mut().enumerate() {
                let idx = frame_base + p;
                let is_protected = protected_patches.is_some_and(|m| m[idx]);
                let force_keep =
                    (is_first && cfg.preserve_first_frame) || is_anchor || is_last || is_protected;

                let keep = if force_keep {
                    true
                } else if is_first {
                    // `preserve_first_frame == false`: frame 0 establishes the baseline reference for
                    // subsequent frames while remaining eligible for pruning (delta = 0.0), unless
                    // frame 0 itself contains non-finite values or spatial-detail weighting flags a
                    // non-finite neighbor.
                    let cur_off = idx * patch_dim;
                    let patch_non_finite = latents_f32[cur_off..cur_off + patch_dim]
                        .iter()
                        .any(|v| !v.is_finite());
                    let spatial_non_finite = use_spatial_weighting
                        && spatial_energies
                            .as_ref()
                            .is_some_and(|e| !e[idx].is_finite());
                    if patch_non_finite || spatial_non_finite {
                        true
                    } else {
                        pruned_candidates.push((idx, 0.0));
                        false
                    }
                } else {
                    let ref_t = *last_ref;
                    let ref_idx = ref_t * patches_per_frame + p;
                    let detail_weight = if use_spatial_weighting
                        && let Some(ref energies) = spatial_energies
                    {
                        let cur_e = energies[idx];
                        let ref_e = energies[ref_idx];
                        if !cur_e.is_finite() || !ref_e.is_finite() {
                            None
                        } else {
                            let detail_energy = cur_e.max(ref_e);
                            let g_excess = ((detail_energy - g_floor) / g_floor_denom).max(0.0);
                            Some(1.0 + sensitivity * g_excess)
                        }
                    } else {
                        Some(1.0)
                    };

                    if let Some(weight) = detail_weight {
                        let effective_threshold = threshold / weight;
                        let cur_off = idx * patch_dim;
                        let ref_off = ref_idx * patch_dim;
                        let delta = relative_l2_delta(
                            &latents_f32[cur_off..cur_off + patch_dim],
                            &latents_f32[ref_off..ref_off + patch_dim],
                        );
                        if !delta.is_finite() {
                            // Never allow corrupted/non-finite patches to be dropped even by max_keep_ratio.
                            true
                        } else if delta > effective_threshold {
                            optional_kept.push((idx, delta * weight));
                            true
                        } else {
                            pruned_candidates.push((idx, delta * weight));
                            false
                        }
                    } else {
                        // Non-finite detail_energy -> force keep.
                        true
                    }
                };

                if keep {
                    keep_mask[idx] = true;
                    kept_tokens += 1;
                    *last_ref = t;
                }
            }
        }

        if kept_tokens > max_keep && !optional_kept.is_empty() {
            // Drop the lowest detail-weighted motion optional tokens first (deterministic descending
            // token-index tie-break so earlier frames/patches survive), never dropping forced
            // anchor/protected/non-finite tokens.
            optional_kept.sort_by(|&(idx_a, score_a), &(idx_b, score_b)| {
                score_a.total_cmp(&score_b).then_with(|| idx_b.cmp(&idx_a))
            });
            let drop_count = (kept_tokens - max_keep).min(optional_kept.len());
            for &(idx, _) in &optional_kept[..drop_count] {
                keep_mask[idx] = false;
                kept_tokens -= 1;
            }
        }

        if kept_tokens < min_keep && !pruned_candidates.is_empty() {
            // Highest detail-weighted motion score first; deterministic ascending token-index tie-break.
            pruned_candidates.sort_by(|&(idx_a, score_a), &(idx_b, score_b)| {
                score_b.total_cmp(&score_a).then_with(|| idx_a.cmp(&idx_b))
            });
            let need = (min_keep - kept_tokens).min(pruned_candidates.len());
            for &(idx, _) in &pruned_candidates[..need] {
                keep_mask[idx] = true;
                kept_tokens += 1;
            }
        }

        keep_mask
            .iter()
            .enumerate()
            .filter_map(|(idx, &k)| k.then_some(idx))
            .collect()
    };

    let pruned_tokens = total_tokens - kept_tokens;
    let kept_ratio = (kept_tokens as f64 / total_tokens as f64) as f32;

    Ok(PcrgPruneResult {
        keep_mask,
        kept_order,
        total_tokens,
        kept_tokens,
        pruned_tokens,
        kept_ratio,
        mean_spatial_energy,
        spatial_floor_p30: spatial_floor_p30 as f32,
        temporal_noise_p15: temporal_noise_p15 as f32,
        effective_threshold: effective_base_threshold as f32,
        delta_p50: delta_p50 as f32,
        delta_p75: delta_p75 as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_latents(
        num_frames: usize,
        patches_per_frame: usize,
        patch_dim: usize,
        mut f: impl FnMut(usize, usize, usize) -> f32,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(num_frames * patches_per_frame * patch_dim);
        for t in 0..num_frames {
            for p in 0..patches_per_frame {
                for d in 0..patch_dim {
                    out.push(f(t, p, d));
                }
            }
        }
        out
    }

    #[test]
    fn drift_accumulation_is_prevented_by_comparing_against_last_kept_patch() {
        // Each frame drifts by +0.03 relative to 1.0 (below threshold 0.10 per single frame step!).
        // Comparing against `t - 1` would wrongly prune EVERY frame 1..=9.
        // Comparing against `last_kept_frame[p]` must trigger keeps at t = 4 (+0.12 > 0.10) and
        // t = 8 (+0.12 / 1.12 = 0.107 > 0.10)!
        let num_frames = 10;
        let patches = 2;
        let dim = 4;
        let latents = make_latents(num_frames, patches, dim, |t, _p, d| {
            if d == 0 {
                1.0 + 0.03 * (t as f32)
            } else {
                0.0
            }
        });
        let cfg = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 0.10,
            min_keep_ratio: 0.0,
            ..Default::default()
        };

        let res = prune_static_video_tokens(&latents, num_frames, patches, dim, None, &cfg)
            .expect("drift test must succeed");

        let kept_frames: Vec<usize> = (0..num_frames)
            .filter(|&t| res.keep_mask[t * patches])
            .collect();
        assert_eq!(
            kept_frames,
            vec![0, 4, 8],
            "must compare against last kept latent at (p), not t - 1"
        );
        assert_eq!(res.kept_tokens, 6);
        assert_eq!(res.pruned_tokens, 14);
    }

    #[test]
    fn all_static_vs_all_moving_videos() {
        let num_frames = 6;
        let patches = 4;
        let dim = 8;

        // Completely static video: only frame 0 is kept when anchors & min_keep are disabled.
        let static_latents = make_latents(num_frames, patches, dim, |_t, p, d| {
            ((p * dim + d) as f32) * 0.1 + 1.0
        });
        let cfg = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 0.05,
            min_keep_ratio: 0.0,
            ..Default::default()
        };
        let static_res =
            prune_static_video_tokens(&static_latents, num_frames, patches, dim, None, &cfg)
                .unwrap();
        assert_eq!(static_res.total_tokens, 24);
        assert_eq!(static_res.kept_tokens, patches);
        assert_eq!(static_res.pruned_tokens, 20);
        assert_eq!(static_res.kept_indices(), vec![0, 1, 2, 3]);

        // Rapidly moving video: every frame doubles -> 100% kept.
        let moving_latents = make_latents(num_frames, patches, dim, |t, _p, _d| (t + 1) as f32);
        let moving_res =
            prune_static_video_tokens(&moving_latents, num_frames, patches, dim, None, &cfg)
                .unwrap();
        assert_eq!(moving_res.kept_tokens, moving_res.total_tokens);
        assert_eq!(moving_res.pruned_tokens, 0);
        assert!((moving_res.kept_ratio - 1.0).abs() < 1e-6);
    }

    #[test]
    fn anchor_frames_last_frame_and_protected_foreground_mask() {
        let num_frames = 9;
        let patches = 3;
        let dim = 2;
        // Completely static scene so only anchors, last frame, and protected patches are kept.
        let latents = vec![1.0_f32; num_frames * patches * dim];
        let mut protected = vec![false; num_frames * patches];
        // Mark foreground patch p=1 on frames t=2 and t=6.
        protected[2 * patches + 1] = true;
        protected[6 * patches + 1] = true;

        let cfg = PcrgPruneConfig {
            anchor_every_frames: 4, // keeps frames 0, 4, 8
            l2_rel_threshold: 0.1,
            min_keep_ratio: 0.0,
            preserve_last_frame: true, // frame 8 already anchor; let's also test non-anchor last frame below
            ..Default::default()
        };
        let res = prune_static_video_tokens(
            &latents,
            num_frames,
            patches,
            dim,
            Some(&protected),
            &cfg,
        )
        .unwrap();

        // Expected: frames 0, 4, 8 (3*3=9) + protected (2,1) and (6,1) = 11 tokens.
        assert_eq!(res.kept_tokens, 11);
        for t in [0, 4, 8] {
            for p in 0..patches {
                assert!(res.keep_mask[t * patches + p]);
            }
        }
        assert!(res.keep_mask[2 * patches + 1]);
        assert!(res.keep_mask[6 * patches + 1]);
        assert!(!res.keep_mask[2 * patches]);
        assert!(!res.keep_mask[5 * patches + 2]);

        // Verify preserve_last_frame on a non-multiple frame count (num_frames = 7, anchor = 4 -> 0, 4, 6).
        let latents7 = vec![1.0_f32; 7 * patches * dim];
        let res7 = prune_static_video_tokens(&latents7, 7, patches, dim, None, &cfg).unwrap();
        assert_eq!(res7.kept_tokens, 3 * patches);
        for p in 0..patches {
            assert!(res7.keep_mask[6 * patches + p]);
        }
    }

    #[test]
    fn min_keep_ratio_promotes_highest_delta_with_deterministic_tie_break() {
        let num_frames = 4;
        let patches = 2;
        let dim = 1;
        // Frame 0: [10.0, 10.0] (kept -> 2/8 = 0.25)
        // Frame 1: [10.1, 10.4] -> deltas: 0.01, 0.04
        // Frame 2: [10.4, 10.2] -> deltas: 0.04, 0.02 (tie on 0.04 with (1,1)!)
        // Frame 3: [10.3, 10.0] -> deltas: 0.03, 0.00
        let latents = vec![
            10.0, 10.0, // t=0 (idx 0, 1)
            10.1, 10.4, // t=1 (idx 2, 3)
            10.4, 10.2, // t=2 (idx 4, 5)
            10.3, 10.0, // t=3 (idx 6, 7)
        ];
        let cfg = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 0.50, // threshold prunes everything after t=0
            min_keep_ratio: 0.50,   // requires ceil(8 * 0.5) = 4 kept -> promote top 2!
            ..Default::default()
        };
        let res = prune_static_video_tokens(&latents, num_frames, patches, dim, None, &cfg).unwrap();
        // Top 2 deltas are idx 3 (0.04) and idx 4 (0.04).
        assert_eq!(res.kept_indices(), vec![0, 1, 3, 4]);

        // Now ask for only 1 promotion (min_keep_ratio = 3/8 = 0.375):
        // Tie between idx 3 (delta 0.04) and idx 4 (delta 0.04) MUST deterministically pick idx 3!
        let cfg_tie = PcrgPruneConfig {
            min_keep_ratio: 0.375,
            ..cfg
        };
        let res_tie =
            prune_static_video_tokens(&latents, num_frames, patches, dim, None, &cfg_tie).unwrap();
        assert_eq!(res_tie.kept_indices(), vec![0, 1, 3]);
    }

    #[test]
    fn degenerate_inputs_and_validation() {
        let cfg = PcrgPruneConfig::default();

        // 0 frames
        let r0 = prune_static_video_tokens(&[], 0, 4, 8, None, &cfg).unwrap();
        assert_eq!(r0.total_tokens, 0);
        assert_eq!(r0.kept_tokens, 0);
        assert_eq!(r0.pruned_tokens, 0);
        assert!((r0.kept_ratio - 1.0).abs() < 1e-6);

        // 0 patches
        let rp0 = prune_static_video_tokens(&[], 5, 0, 8, None, &cfg).unwrap();
        assert_eq!(rp0.total_tokens, 0);
        assert!(rp0.keep_mask.is_empty());

        // 1 frame -> 100% kept
        let r1 = prune_static_video_tokens(&[1.0, 2.0, 3.0, 4.0], 1, 2, 2, None, &cfg).unwrap();
        assert_eq!(r1.kept_tokens, 2);
        assert_eq!(r1.keep_mask, vec![true, true]);

        // Zero reference followed by non-zero signal must be kept (never divide by zero / NaN).
        let zero_to_sig = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0];
        let rz = prune_static_video_tokens(
            &zero_to_sig,
            2,
            2,
            2,
            None,
            &PcrgPruneConfig {
                anchor_every_frames: 0,
                l2_rel_threshold: 0.1,
                min_keep_ratio: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rz.keep_mask, vec![true, true, false, true]);

        // Non-finite latent values are kept safely rather than silently pruned.
        let nan_latents = vec![1.0, 1.0, f32::NAN, 1.0];
        let rnan = prune_static_video_tokens(
            &nan_latents,
            2,
            1,
            2,
            None,
            &PcrgPruneConfig {
                anchor_every_frames: 0,
                l2_rel_threshold: 100.0,
                min_keep_ratio: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rnan.keep_mask, vec![true, true]);

        // Invalid lengths, patch_dim == 0, & invalid config fail loudly.
        assert!(prune_static_video_tokens(&[], 1, 2, 0, None, &cfg).is_err());
        assert!(prune_static_video_tokens(&[], 0, 0, 0, None, &cfg).is_err());
        assert!(prune_static_video_tokens(&[0.0; 3], 1, 2, 2, None, &cfg).is_err());
        assert!(prune_static_video_tokens(&[0.0; 4], 1, 2, 2, Some(&[true]), &cfg).is_err());
        assert!(
            prune_static_video_tokens(
                &[0.0; 4],
                1,
                2,
                2,
                None,
                &PcrgPruneConfig {
                    l2_rel_threshold: -0.1,
                    ..cfg.clone()
                }
            )
            .is_err()
        );
        assert!(
            prune_static_video_tokens(
                &[0.0; 4],
                1,
                2,
                2,
                None,
                &PcrgPruneConfig {
                    min_keep_ratio: 1.5,
                    ..cfg
                }
            )
            .is_err()
        );
    }

    #[test]
    fn min_keep_ratio_avoids_f32_to_f64_ceil_overshoot_and_preserve_first_frame_false_prunes_frame0() {
        // 1. `100 * 0.3_f32` must yield exact `30` (NOT `31` from f32->f64 promotion overshoot).
        let latents = make_latents(10, 10, 2, |_t, _p, d| if d == 0 { 1.0 } else { 0.0 });
        let cfg_exact = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 0.5,
            min_keep_ratio: 0.3_f32,
            ..Default::default()
        };
        let res_exact = prune_static_video_tokens(&latents, 10, 10, 2, None, &cfg_exact).unwrap();
        assert_eq!(res_exact.total_tokens, 100);
        assert_eq!(res_exact.kept_tokens, 30);

        // 2. `preserve_first_frame = false` allows frame 0 patches to be pruned while still using
        //    frame 0 as the temporal reference baseline for change detection on frames >= 1.
        let mut latents_f0 = make_latents(4, 2, 2, |_t, _p, d| if d == 0 { 1.0 } else { 0.0 });
        // Mutate patch 1 on frame 2 -> only (t=2, p=1) exceeds threshold.
        let off = (2 * 2 + 1) * 2;
        latents_f0[off] = 2.0;
        let cfg_no_first = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 0.1,
            min_keep_ratio: 0.0,
            preserve_first_frame: false,
            ..Default::default()
        };
        let res_no_first =
            prune_static_video_tokens(&latents_f0, 4, 2, 2, None, &cfg_no_first).unwrap();
        assert_eq!(res_no_first.kept_indices(), vec![2 * 2 + 1, 3 * 2 + 1]);
        assert!(!res_no_first.keep_mask[0]);
        assert!(!res_no_first.keep_mask[1]);
    }

    #[test]
    fn max_keep_ratio_caps_noisy_latents_to_top_motion_while_preserving_anchors() {
        // 4 frames x 2 patches = 8 tokens; all non-first patches exceed threshold=0.05
        // (simulating noisy video VAE background grain), but patch 1 moves much more than patch 0.
        let latents = vec![
            1.0, 1.0, // t=0 (anchor: idx 0, 1)
            1.1, 2.5, // t=1 (deltas: 0.1, 1.5 -> idx 2, 3)
            1.2, 5.0, // t=2 (deltas: ~0.09, 1.0 -> idx 4, 5)
            1.3, 9.0, // t=3 (deltas: ~0.08, 0.8 -> idx 6, 7)
        ];
        let cfg = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 0.05,
            min_keep_ratio: 0.25,
            max_keep_ratio: 0.50, // cap at 4/8 tokens: frame 0 (2) + top 2 moving (idx 3, 5)
            preserve_first_frame: true,
            preserve_last_frame: false,
            ..Default::default()
        };
        let res = prune_static_video_tokens(&latents, 4, 2, 1, None, &cfg).unwrap();
        assert_eq!(res.kept_tokens, 4);
        assert_eq!(res.kept_indices(), vec![0, 1, 3, 5]);
        assert_eq!(res.mean_spatial_energy, 0.0);
    }

    #[test]
    fn adaptive_2d_flat_static_scene_prunes_aggressively_without_max_keep_cap() {
        // 24 frames of an 8x8 flat studio backdrop (gentle spatial ramp g <= 0.02 <= 0.08)
        // with small oscillating background VAE grain (delta ~ 0.025 < base threshold 0.06).
        let (frames, h, w, dim) = (24usize, 8usize, 8usize, 4usize);
        let latents = make_latents(frames, h * w, dim, |t, p, d| {
            let y = p / w;
            let x = p % w;
            let grain = if t % 2 == 1 { 0.25 } else { 0.0 };
            match d {
                0 => 10.0 + 0.05 * (y as f32) + 0.05 * (x as f32),
                1 => grain,
                _ => 0.0,
            }
        });
        let cfg = PcrgPruneConfig::adaptive();
        assert_eq!(cfg.max_keep_ratio, 1.0, "adaptive profile must not impose a forced max_keep_ratio cap");

        let res = prune_static_video_tokens_2d(&latents, frames, h, w, dim, None, &cfg).unwrap();
        let pruned_ratio = 1.0 - res.kept_ratio;
        assert!(
            pruned_ratio > 0.55,
            "flat static scene with mild grain must prune >55% automatically without max_keep_ratio cap, got pruned={pruned_ratio:.3} (kept={:.3})",
            res.kept_ratio
        );
        assert!(
            res.mean_spatial_energy > 0.0 && res.mean_spatial_energy <= cfg.spatial_flat_floor,
            "flat backdrop mean_spatial_energy ({}) must sit within spatial_flat_floor ({})",
            res.mean_spatial_energy,
            cfg.spatial_flat_floor
        );
    }

    #[test]
    fn adaptive_2d_keeps_high_detail_subtle_motion_while_pruning_flat_background() {
        // Same 16-frame 8x16 clip (two 8x8 Sol-aligned tiles side-by-side) containing BOTH:
        // - Left 8x8 tile (`x < 8`): flat studio wall (`p85` sits strictly inside `x < 7`)
        // - Right 8x8 tile (`x >= 8`): high-detail checkerboard face/plaid
        // BOTH regions receive IDENTICAL subtle temporal motion (`delta = 0.025 < base 0.06`) on
        // alternating frames.
        let (frames, h, w, dim) = (16usize, 8usize, 16usize, 4usize);
        let latents = make_latents(frames, h * w, dim, |t, p, d| {
            let y = p / w;
            let x = p % w;
            let odd_frame = t % 2 == 1;
            if x < 8 {
                // Flat background: base vector [10, 0, 0, 0], norm = 10.0.
                // Perturbation 0.25 on d=3 gives exact delta = 0.025 vs even frame.
                match d {
                    0 => 10.0,
                    3 => if odd_frame { 0.25 } else { 0.0 },
                    _ => 0.0,
                }
            } else {
                // High-detail plaid/face checkerboard: base norm = sqrt(100 + 16 + 16) = sqrt(132).
                // Perturbation 0.025 * sqrt(132) on d=3 gives exact delta = 0.025 vs even frame!
                let sign = if (y + x).is_multiple_of(2) { 1.0 } else { -1.0 };
                let base_norm = (132.0_f32).sqrt();
                match d {
                    0 => 10.0,
                    1 => 4.0 * sign,
                    2 => -4.0 * sign,
                    3 => if odd_frame { 0.025 * base_norm } else { 0.0 },
                    _ => 0.0,
                }
            }
        });

        let cfg = PcrgPruneConfig::adaptive();
        let res = prune_static_video_tokens_2d(&latents, frames, h, w, dim, None, &cfg).unwrap();

        let mut detail_total = 0usize;
        let mut detail_kept = 0usize;
        let mut flat_total = 0usize;
        let mut flat_kept = 0usize;
        for t in 0..frames {
            for y in 0..h {
                for x in 0..w {
                    let kept = res.keep_mask[t * (h * w) + y * w + x];
                    if x >= 8 {
                        detail_total += 1;
                        detail_kept += usize::from(kept);
                    } else {
                        flat_total += 1;
                        flat_kept += usize::from(kept);
                    }
                }
            }
        }
        let detail_ratio = detail_kept as f64 / detail_total as f64;
        let flat_ratio = flat_kept as f64 / flat_total as f64;
        assert!(
            detail_ratio > 0.90,
            "high-detail tile with subtle delta=0.025 must keep >90%, got {detail_ratio:.3} ({detail_kept}/{detail_total})"
        );
        assert!(
            flat_ratio < 0.30,
            "flat background tile with identical delta=0.025 must prune >70% (only anchors kept), got kept={flat_ratio:.3} ({flat_kept}/{flat_total})"
        );
        assert!(
            res.mean_spatial_energy > 0.40,
            "mixed flat+textured clip must report elevated mean_spatial_energy, got {}",
            res.mean_spatial_energy
        );
    }

    #[test]
    fn adaptive_2d_protected_patches_non_finite_compatibility_and_validation() {
        let (frames, h, w, dim) = (6usize, 4usize, 4usize, 2usize);
        let flat = vec![1.0_f32; frames * h * w * dim];
        let mut protected = vec![false; frames * h * w];
        protected[2 * (h * w) + 5] = true;
        protected[4 * (h * w) + 9] = true;

        // 1. `protected_patches` remain strictly protected on 2D adaptive path.
        let res_prot = prune_static_video_tokens_2d(
            &flat,
            frames,
            h,
            w,
            dim,
            Some(&protected),
            &PcrgPruneConfig::adaptive(),
        )
        .unwrap();
        assert!(res_prot.keep_mask[2 * (h * w) + 5]);
        assert!(res_prot.keep_mask[4 * (h * w) + 9]);

        // 2. Non-finite patch + its 4-neighbors are force-kept (even with tight max_keep_ratio)
        //    and `mean_spatial_energy` remains finite for clean serialization/logging.
        let mut with_nan = flat.clone();
        let nan_idx = 3 * (h * w) + 5; // (t=3, y=1, x=1)
        with_nan[nan_idx * dim] = f32::NAN;
        let tight_adaptive = PcrgPruneConfig {
            max_keep_ratio: 0.25,
            min_keep_ratio: 0.0,
            preserve_last_frame: false,
            ..PcrgPruneConfig::adaptive()
        };
        let res_nan =
            prune_static_video_tokens_2d(&with_nan, frames, h, w, dim, None, &tight_adaptive)
                .unwrap();
        assert!(res_nan.keep_mask[nan_idx]);
        assert!(res_nan.keep_mask[nan_idx - 1]); // left neighbor
        assert!(res_nan.keep_mask[nan_idx + 1]); // right neighbor
        assert!(res_nan.keep_mask[nan_idx - w]); // up neighbor
        assert!(res_nan.keep_mask[nan_idx + w]); // down neighbor
        assert!(res_nan.mean_spatial_energy.is_finite());

        // 3. `spatial_detail_sensitivity == 0.0` on 2D matches 1D `keep_mask` bit-for-bit.
        let mixed = make_latents(frames, h * w, dim, |t, p, d| {
            if d == 0 {
                1.0 + 0.05 * (t as f32) + 0.5 * ((p % 2) as f32)
            } else {
                0.2 * ((p / w) as f32)
            }
        });
        let cfg_flat = PcrgPruneConfig::default();
        let res_1d = prune_static_video_tokens(&mixed, frames, h * w, dim, None, &cfg_flat).unwrap();
        let res_2d =
            prune_static_video_tokens_2d(&mixed, frames, h, w, dim, None, &cfg_flat).unwrap();
        assert_eq!(res_1d.keep_mask, res_2d.keep_mask);
        assert_eq!(res_1d.mean_spatial_energy, 0.0);
        assert!(res_2d.mean_spatial_energy > 0.0);

        // 4. Backwards-compatible serde defaults for legacy configs omitting 2D fields.
        let legacy_json = r#"{"anchor_every_frames":8,"l2_rel_threshold":0.08,"min_keep_ratio":0.25}"#;
        let decoded: PcrgPruneConfig = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(decoded.spatial_detail_sensitivity, 0.0);
        assert!((decoded.spatial_flat_floor - 0.08).abs() < 1e-6);

        // 5. Invalid 2D config fields fail loudly.
        for bad_cfg in [
            PcrgPruneConfig {
                spatial_detail_sensitivity: -1.0,
                ..PcrgPruneConfig::adaptive()
            },
            PcrgPruneConfig {
                spatial_detail_sensitivity: f32::NAN,
                ..PcrgPruneConfig::adaptive()
            },
            PcrgPruneConfig {
                spatial_flat_floor: -0.01,
                ..PcrgPruneConfig::adaptive()
            },
            PcrgPruneConfig {
                spatial_flat_floor: f32::INFINITY,
                ..PcrgPruneConfig::adaptive()
            },
        ] {
            assert!(prune_static_video_tokens_2d(&flat, frames, h, w, dim, None, &bad_cfg).is_err());
        }

        // 6. Frame-0 non-finite patches are force-kept even when `preserve_first_frame = false`
        //    and `spatial_detail_sensitivity = 0.0` (1D and 1×1 2D paths).
        let f0_nan = vec![f32::NAN, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let cfg_f0_off = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 100.0,
            min_keep_ratio: 0.0,
            max_keep_ratio: 0.25,
            preserve_first_frame: false,
            preserve_last_frame: false,
            spatial_detail_sensitivity: 0.0,
            spatial_flat_floor: 0.08,
            auto_noise_floor_multiplier: 0.0,
            max_auto_threshold: 0.0,
            tile_size: 0,
        };
        let r_f0_1d = prune_static_video_tokens(&f0_nan, 2, 2, 2, None, &cfg_f0_off).unwrap();
        assert!(r_f0_1d.keep_mask[0], "non-finite frame-0 patch must be force-kept on 1D");
        let r_f0_1x1 =
            prune_static_video_tokens_2d(&f0_nan[..4], 2, 1, 1, 2, None, &cfg_f0_off).unwrap();
        assert!(r_f0_1x1.keep_mask[0], "non-finite frame-0 patch must be force-kept on 1x1 2D");

        // 7. Degenerate 2D geometries (`0×4`, `4×0`, `usize::MAX×2` overflow, `1×1`, `1×4`, `4×1`,
        //    `num_frames == 0`, `num_frames == 1`).
        let adapt = PcrgPruneConfig::adaptive();
        for (nf, gh, gw) in [(3, 0, 4), (3, 4, 0), (0, 4, 4)] {
            let r = prune_static_video_tokens_2d(&[], nf, gh, gw, 2, None, &adapt).unwrap();
            assert_eq!((r.total_tokens, r.kept_tokens, r.pruned_tokens), (0, 0, 0));
            assert!((r.kept_ratio - 1.0).abs() < 1e-6);
            assert_eq!(r.mean_spatial_energy, 0.0);
        }
        assert!(prune_static_video_tokens_2d(&[], 1, usize::MAX, 2, 2, None, &adapt).is_err());

        let r_1x1 = prune_static_video_tokens_2d(&vec![1.0; 4 * 2], 4, 1, 1, 2, None, &adapt)
            .unwrap();
        assert_eq!(r_1x1.total_tokens, 4);
        assert_eq!(r_1x1.mean_spatial_energy, 0.0);

        let strip_lat = make_latents(4, 4, 2, |_t, p, d| if d == 0 { (p + 1) as f32 } else { 0.0 });
        let r_1x4 = prune_static_video_tokens_2d(&strip_lat, 4, 1, 4, 2, None, &adapt).unwrap();
        let r_4x1 = prune_static_video_tokens_2d(&strip_lat, 4, 4, 1, 2, None, &adapt).unwrap();
        assert_eq!(r_1x4.keep_mask, r_4x1.keep_mask);
        assert!(r_1x4.mean_spatial_energy > 0.0 && r_1x4.mean_spatial_energy.is_finite());
        assert!((r_1x4.mean_spatial_energy - r_4x1.mean_spatial_energy).abs() < 1e-6);

        let r_1f = prune_static_video_tokens_2d(&vec![1.0; 16 * 2], 1, 4, 4, 2, None, &adapt)
            .unwrap();
        assert_eq!((r_1f.total_tokens, r_1f.kept_tokens, r_1f.pruned_tokens), (16, 16, 0));
        assert_eq!(r_1f.mean_spatial_energy, 0.0);

        // 8. Legacy serde JSON defaults new auto-calibration and tile fields to 0.
        assert_eq!(decoded.auto_noise_floor_multiplier, 0.0);
        assert_eq!(decoded.max_auto_threshold, 0.0);
        assert_eq!(decoded.tile_size, 0);
        for bad_auto in [
            PcrgPruneConfig {
                auto_noise_floor_multiplier: -0.5,
                ..PcrgPruneConfig::adaptive()
            },
            PcrgPruneConfig {
                auto_noise_floor_multiplier: f32::NAN,
                ..PcrgPruneConfig::adaptive()
            },
            PcrgPruneConfig {
                max_auto_threshold: -0.1,
                ..PcrgPruneConfig::adaptive()
            },
            PcrgPruneConfig {
                max_auto_threshold: f32::INFINITY,
                ..PcrgPruneConfig::adaptive()
            },
        ] {
            assert!(prune_static_video_tokens_2d(&flat, frames, h, w, dim, None, &bad_auto).is_err());
        }
    }

    #[test]
    fn adaptive_2d_self_calibrates_on_real_vae_scale_latents() {
        // Real 3D causal Video VAE scale simulation (matching `tadakuni` Studio/Bridge telemetry):
        // - Unit-variance codes (`||x|| ≈ 1.0`) where even a static studio wall (`x < 8`, 66.7%)
        //   has 4-neighbor spatial gradient `g ≈ 0.55` and per-frame VAE jitter `delta ≈ 0.28`.
        // - High-detail foreground face/dancer (`x >= 8`, 33.3%) has `g ≈ 1.05` and subtle-to-
        //   moderate motion `delta ≈ 0.35–0.70`.
        let (frames, h, w, dim) = (24usize, 8usize, 12usize, 16usize);
        // Orthogonal checkerboard channel `±a` gives 4-neighbor base diff `2*a` (`0.49` bg / `1.02` fg),
        // which combines in quadrature with per-frame jitter to yield `g_bg ≈ 0.55`, `g_fg ≈ 1.05`.
        let bg_a = 0.245_f32;
        let bg_c0 = (1.0 - bg_a * bg_a).sqrt();
        let fg_a = 0.51_f32;
        let fg_c0 = (1.0 - fg_a * fg_a).sqrt();

        // Deterministic unit-norm perturbation vector in channels 8..16 for `(t, y, x)`.
        let jitter_comp = |t: usize, y: usize, x: usize, k: usize| -> f32 {
            let mut h_val = (t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (y as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                ^ (x as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
                ^ (k as u64).wrapping_mul(0x2545_f491_4f6c_dd1d);
            h_val ^= h_val >> 30;
            h_val = h_val.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h_val ^= h_val >> 27;
            if (h_val & 1) == 0 { 1.0 } else { -1.0 }
        };
        let inv_sqrt8 = 1.0_f32 / (8.0_f32).sqrt();

        let latents = make_latents(frames, h * w, dim, |t, p, d| {
            let y = p / w;
            let x = p % w;
            let sign = if (y + x).is_multiple_of(2) { 1.0 } else { -1.0 };
            if x < 8 {
                // Static studio wall: g ≈ 0.55, per-frame jitter amplitude 0.19 -> frame-to-frame
                // delta ≈ sqrt(2) * 0.19 ≈ 0.27.
                match d {
                    0 => bg_c0,
                    1 => bg_a * sign,
                    8..16 => 0.19 * inv_sqrt8 * jitter_comp(t, y, x, d - 8),
                    _ => 0.0,
                }
            } else {
                // Textured face / dancer: g ≈ 1.05, motion amplitude 0.28 (x<10) to 0.50 (x>=10)
                // -> frame-to-frame delta ≈ 0.40–0.70.
                let motion_amp = if x < 10 { 0.28 } else { 0.50 };
                match d {
                    0 => fg_c0,
                    2 => fg_a * sign,
                    8..16 => motion_amp * inv_sqrt8 * jitter_comp(t, y, x, d - 8),
                    _ => 0.0,
                }
            }
        });

        let cfg = PcrgPruneConfig::adaptive();
        let res = prune_static_video_tokens_2d(&latents, frames, h, w, dim, None, &cfg).unwrap();

        assert!(
            (0.45..=0.68).contains(&res.spatial_floor_p30),
            "real-VAE background p30 spatial baseline must auto-calibrate near 0.55, got {}",
            res.spatial_floor_p30
        );
        assert!(
            (0.18..=0.35).contains(&res.temporal_noise_p15),
            "real-VAE temporal jitter p15 must auto-calibrate near 0.25, got {}",
            res.temporal_noise_p15
        );
        assert!(
            res.effective_threshold > 0.30 && res.effective_threshold <= cfg.max_auto_threshold,
            "effective_threshold must scale above 0.06 into static-wall noise range, got {}",
            res.effective_threshold
        );
        assert!(res.delta_p50 >= res.temporal_noise_p15 && res.delta_p75 >= res.delta_p50);

        let mut bg_total = 0usize;
        let mut bg_kept = 0usize;
        let mut fg_total = 0usize;
        let mut fg_kept = 0usize;
        for t in 0..frames {
            for y in 0..h {
                for x in 0..w {
                    let kept = res.keep_mask[t * (h * w) + y * w + x];
                    if x < 7 {
                        bg_total += 1;
                        bg_kept += usize::from(kept);
                    } else if x >= 8 {
                        fg_total += 1;
                        fg_kept += usize::from(kept);
                    }
                }
            }
        }
        let bg_pruned_ratio = 1.0 - (bg_kept as f64 / bg_total as f64);
        let fg_kept_ratio = fg_kept as f64 / fg_total as f64;
        assert!(
            bg_pruned_ratio > 0.50,
            "static background on real-VAE scale must prune >50%, got pruned={bg_pruned_ratio:.3} (kept={bg_kept}/{bg_total}, eff_thresh={:.3})",
            res.effective_threshold
        );
        assert!(
            fg_kept_ratio > 0.90,
            "high-detail foreground on real-VAE scale must keep >90%, got kept={fg_kept_ratio:.3} ({fg_kept}/{fg_total})"
        );
    }

    #[test]
    fn adaptive_2d_whip_pan_clamped_by_max_auto_threshold_keeps_global_motion() {
        // Fast camera whip-pan where EVERY spatial cell shifts heavily on every frame (`delta ≈ 1.1`).
        // `max_auto_threshold = 0.58` must clamp auto-calibration so global motion is never mistaken
        // for static VAE noise!
        let (frames, h, w, dim) = (16usize, 6usize, 8usize, 8usize);
        let latents = make_latents(frames, h * w, dim, |t, p, d| {
            let phase = (t as f32) * 1.15 + (p as f32) * 0.37;
            let angle = phase + (d as f32) * std::f32::consts::FRAC_PI_4;
            angle.sin()
        });
        let cfg = PcrgPruneConfig::adaptive();
        let res = prune_static_video_tokens_2d(&latents, frames, h, w, dim, None, &cfg).unwrap();

        assert!(
            res.temporal_noise_p15 > 0.80,
            "whip-pan clip must exhibit high frame-to-frame p15 delta, got {}",
            res.temporal_noise_p15
        );
        assert!(
            (res.effective_threshold - cfg.max_auto_threshold).abs() < 1e-6,
            "whip-pan effective_threshold ({}) must clamp at max_auto_threshold ({})",
            res.effective_threshold,
            cfg.max_auto_threshold
        );
        assert!(
            res.kept_ratio > 0.90,
            "whip-pan clip must keep >90% of tokens, got kept_ratio={:.3}",
            res.kept_ratio
        );
    }

    #[test]
    fn tile_8x8_whole_tile_coherence_contiguity_and_bounds() {
        // 1. 4 frames of 16x16 (`4` full 8x8 tiles per frame: (0,0) static, (0,1) tiny 12-patch
        //    moving corner -> p85 triggers whole tile!, (1,0) single isolated noise spike -> p85
        //    ignores isolated spike and drops whole tile!, (1,1) full moving tile).
        let (frames, h, w, dim) = (4usize, 16usize, 16usize, 2usize);
        let latents = make_latents(frames, h * w, dim, |t, p, d| {
            let y = p / w;
            let x = p % w;
            let ty = y / 8;
            let tx = x / 8;
            let ly = y % 8;
            let lx = x % 8;
            if d == 0 {
                10.0
            } else if t == 0 {
                0.0
            } else {
                match (ty, tx) {
                    (0, 0) => 0.0, // static tile
                    (0, 1) => {
                        // 12 moving patches (`ly < 3 && lx < 4`, 18.75% of tile > 15% p85 tail) -> keep ALL 64!
                        if ly < 3 && lx < 4 {
                            2.0 * (t as f32)
                        } else {
                            0.0
                        }
                    }
                    (1, 0) => {
                        // Only 2 isolated single-patch grain spikes (3.1% < 15% p85 tail) -> drop ALL 64!
                        if ly == 0 && lx < 2 {
                            5.0 * (t as f32)
                        } else {
                            0.0
                        }
                    }
                    _ => 3.0 * (t as f32), // full moving tile
                }
            }
        });
        let cfg = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 0.06,
            min_keep_ratio: 0.0,
            max_keep_ratio: 1.0,
            preserve_first_frame: true,
            preserve_last_frame: false,
            spatial_detail_sensitivity: 0.0,
            spatial_flat_floor: 0.08,
            auto_noise_floor_multiplier: 0.0,
            max_auto_threshold: 0.0,
            tile_size: 8,
        };
        let res = prune_static_video_tokens_2d(&latents, frames, h, w, dim, None, &cfg).unwrap();
        // Frame 0: 4 tiles; Frames 1..3: 2 tiles each ((0,1) and (1,1)) -> 10 whole tiles = 640 tokens!
        assert_eq!(res.kept_tokens, 10 * 64);

        // Verify ZERO shredded partial tiles in `keep_mask`.
        for t in 0..frames {
            for ty in 0..2 {
                for tx in 0..2 {
                    let first = res.keep_mask[t * (h * w) + (ty * 8) * w + (tx * 8)];
                    for ly in 0..8 {
                        for lx in 0..8 {
                            let idx = t * (h * w) + (ty * 8 + ly) * w + (tx * 8 + lx);
                            assert_eq!(
                                res.keep_mask[idx], first,
                                "tile ({t}, {ty}, {tx}) must never be partially shredded"
                            );
                        }
                    }
                }
            }
        }

        // Verify every retained 64-token chunk in `kept_indices_ordered()` is ONE exact 8x8 tile.
        let ordered = res.kept_indices_ordered();
        assert_eq!(ordered.len(), res.kept_tokens);
        assert!(ordered.len().is_multiple_of(64));
        for chunk in ordered.chunks_exact(64) {
            let t0 = chunk[0] / (h * w);
            let p0 = chunk[0] % (h * w);
            let ty0 = (p0 / w) / 8;
            let tx0 = (p0 % w) / 8;
            for (k, &idx) in chunk.iter().enumerate() {
                let expected = t0 * (h * w) + (ty0 * 8 + k / 8) * w + (tx0 * 8 + k % 8);
                assert_eq!(idx, expected, "8x8 tile must be strictly contiguous in tile-major order");
            }
        }

        // 2. Whole-tile `max_keep_ratio` and `min_keep_ratio` enforcement never shred a tile.
        let cfg_max = PcrgPruneConfig {
            max_keep_ratio: 0.50, // 50% of 1024 = 512 -> 8 whole tiles (drops 2 lowest-score optional tiles!)
            ..cfg.clone()
        };
        let r_max = prune_static_video_tokens_2d(&latents, frames, h, w, dim, None, &cfg_max).unwrap();
        assert_eq!(r_max.kept_tokens, 8 * 64);
        assert_eq!(r_max.kept_indices_ordered().len(), 8 * 64);

        let cfg_min = PcrgPruneConfig {
            min_keep_ratio: 0.75, // 75% of 1024 = 768 -> promotes 2 whole tiles from 10 to 12 tiles!
            ..cfg.clone()
        };
        let r_min = prune_static_video_tokens_2d(&latents, frames, h, w, dim, None, &cfg_min).unwrap();
        assert_eq!(r_min.kept_tokens, 12 * 64);

        // 3. Real MiniMax-H3 1344x768 grid (`24x42` = 15 full 8x8 tiles + 3 right-edge 8x2 tiles/frame):
        //    ALL full 64-token tiles stay strictly phase-aligned ahead of partial edge tiles!
        let (nf, h768, w768) = (3usize, 24usize, 42usize);
        let lat_768 = vec![1.0_f32; nf * h768 * w768 * 2];
        let cfg_all = PcrgPruneConfig {
            anchor_every_frames: 1, // keep all 3 frames -> 45 full tiles (2880 tok) + 9 edge tiles (144 tok)
            tile_size: 8,
            ..Default::default()
        };
        let r_768 =
            prune_static_video_tokens_2d(&lat_768, nf, h768, w768, 2, None, &cfg_all).unwrap();
        let ord_768 = r_768.kept_indices_ordered();
        assert_eq!(ord_768.len(), nf * h768 * w768);
        let full_tokens = nf * 15 * 64;
        for chunk in ord_768[..full_tokens].chunks_exact(64) {
            let t0 = chunk[0] / (h768 * w768);
            let p0 = chunk[0] % (h768 * w768);
            let (ty0, tx0) = ((p0 / w768) / 8, (p0 % w768) / 8);
            assert!(tx0 < 5, "full-tile prefix must contain strictly full 8x8 tiles");
            for (k, &idx) in chunk.iter().enumerate() {
                let expected = t0 * (h768 * w768) + (ty0 * 8 + k / 8) * w768 + (tx0 * 8 + k % 8);
                assert_eq!(idx, expected);
            }
        }
        for &idx in &ord_768[full_tokens..] {
            let x = (idx % (h768 * w768)) % w768;
            assert!(x >= 40, "trailing edge-tile suffix must contain strictly x in 40..42");
        }
    }
}
