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




use crate::{Error, Result};

/// Minimum L2 norm denominator preventing division-by-zero on all-zero reference patches.
const REL_L2_NORM_EPS: f64 = 1e-6;

/// Configuration for [`prune_static_video_tokens`], [`prune_static_video_tokens_2d`], and
/// [`prune_static_video_tokens_2d_with_rgb_guide`].
#[derive(Debug, Clone, PartialEq)]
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

    pub max_keep_ratio: f32,
    /// Always keep 100% of frame `0` (defaults to `true`). When `false`, frame `0` still
    /// establishes the initial temporal reference baseline for frames `1..num_frames` unless a
    /// later frame is kept, but frame `0` patches themselves may be pruned (unless protected or
    /// preserved via `preserve_last_frame` on a 1-frame clip).

    pub preserve_first_frame: bool,
    /// Always keep 100% of the final frame `num_frames - 1` (defaults to `false`).

    pub preserve_last_frame: bool,
    /// Sensitivity weighting temporal thresholds by dimensionless clip-relative 2D 4-neighbor
    /// spatial gradient excess `((detail_energy - g_floor) / max(g_floor, 0.05)).max(0.0)` in
    /// [`prune_static_video_tokens_2d`] (defaults to `0.0` on [`Self::default`] for 1D backwards
    /// compatibility; set `> 0.0` via [`Self::adaptive`] for content-adaptive pruning).

    pub spatial_detail_sensitivity: f32,
    /// Minimum floor `>= 0.0` (defaults to `0.08`) clamped below the clip's own 30th-percentile
    /// spatial gradient baseline (`g_floor = p30(g).max(spatial_flat_floor)`). Patches with
    /// `detail_energy <= g_floor` are flat/low-detail background and use `detail_weight = 1.0`.

    pub spatial_flat_floor: f32,
    /// Multiplier applied to the clip's 15th-percentile frame-to-frame temporal noise floor
    /// (`delta_p15`) to auto-calibrate the effective base temporal threshold across different
    /// Video VAE latent scales (defaults to `0.0` on [`Self::default`] to disable auto-calibration
    /// for fixed-threshold / 1D backwards compatibility; `1.85` on [`Self::adaptive`]).

    pub auto_noise_floor_multiplier: f32,
    /// Upper clamp for the auto-calibrated base temporal threshold when
    /// `auto_noise_floor_multiplier > 0.0` and `max_auto_threshold > l2_rel_threshold` (defaults to
    /// `0.0` on [`Self::default`]; `0.58` on [`Self::adaptive`]). Prevents whole-frame whip-pans
    /// from mistaking global camera motion for static VAE noise.

    pub max_auto_threshold: f32,
    /// Edge length of the 2D tiles that [`prune_static_video_tokens_2d`] keeps or drops whole:
    /// - `0` or `1` (default on [`Self::default`]): each patch by itself.
    /// - `8` (default on [`Self::adaptive`]): `8×8` patches.
    ///
    /// The kept tokens stay in their original order either way.

    pub tile_size: usize,
    /// Normalized sRGB temporal delta threshold in `[0.0, 1.0]` used when a [`PcrgRgbVideoGuide`]
    /// is passed to [`prune_static_video_tokens_2d_with_rgb_guide`] (`cr-623`, default `0.045`
    /// ≈ 11/255 sRGB; conservative `0.035`; aggressive `0.060`).

    pub rgb_delta_threshold: f32,
    /// Spatial-detail sensitivity weighting RGB temporal deltas on textured foreground patches
    /// (faces, eyes, hands, patterned wardrobe) without inflating motionless textured backgrounds
    /// (default `1.5`).

    pub rgb_spatial_detail_sensitivity: f32,
    /// Flat-region spatial detail floor in `[0.0, 1.0]` for RGB-guided mode (default `0.04`).

    pub rgb_spatial_flat_floor: f32,
    /// Upper clamp (`>= 1.0`) on the RGB spatial-detail multiplier (default `2.5`). Ensures truly
    /// motionless textured backgrounds (`delta <= 0.010`) stay below threshold while subtle motion
    /// on faces/hands/sleeves (`delta >= 0.020`) keeps the entire tile.

    pub rgb_detail_weight_cap: f32,
    /// Upper-tail quantile in `(0.0, 1.0]` aggregating per-patch detail-weighted motion scores
    /// inside each `tile_size × tile_size` 2D tile (default `0.85`, preserving existing latent
    /// `p85` behavior; RGB profiles typically use `0.75..=0.85`).

    pub tile_score_quantile: f32,
    /// When `true`, refuse to fall back to noisy latent-space scoring if no [`PcrgRgbVideoGuide`]
    /// is supplied: [`prune_static_video_tokens_2d_with_rgb_guide`] (and 1D/2D wrappers) return a
    /// 100%-kept unpruned no-op result instead of pruning in latent space (`cr-623`).

    pub require_rgb_guide: bool,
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

const fn default_rgb_delta_threshold() -> f32 {
    0.045
}

const fn default_rgb_spatial_detail_sensitivity() -> f32 {
    1.5
}

const fn default_rgb_spatial_flat_floor() -> f32 {
    0.04
}

const fn default_rgb_detail_weight_cap() -> f32 {
    2.5
}

const fn default_tile_score_quantile() -> f32 {
    0.85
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
            rgb_delta_threshold: default_rgb_delta_threshold(),
            rgb_spatial_detail_sensitivity: default_rgb_spatial_detail_sensitivity(),
            rgb_spatial_flat_floor: default_rgb_spatial_flat_floor(),
            rgb_detail_weight_cap: default_rgb_detail_weight_cap(),
            tile_score_quantile: default_tile_score_quantile(),
            require_rgb_guide: false,
        }
    }
}

impl PcrgPruneConfig {
    /// Content-adaptive, VAE-scale-invariant 2D `8×8` tile PCRG profile
    /// (`cr-623`): self-calibrates its background spatial baseline (`p30`) and static temporal
    /// jitter floor (`1.85 * p15`, clamped to `[0.06, 0.58]`) in latent mode or uses clean
    /// `[0, 1]` sRGB pixel scoring when paired with [`PcrgRgbVideoGuide`], scores whole `8×8`
    /// tiles via upper-tail detail-weighted motion so any face/hand/wardrobe corner keeps all 64
    /// patches intact.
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
            rgb_delta_threshold: default_rgb_delta_threshold(),
            rgb_spatial_detail_sensitivity: default_rgb_spatial_detail_sensitivity(),
            rgb_spatial_flat_floor: default_rgb_spatial_flat_floor(),
            rgb_detail_weight_cap: default_rgb_detail_weight_cap(),
            tile_score_quantile: default_tile_score_quantile(),
            require_rgb_guide: false,
        }
    }
}

/// Compact per-latent-patch RGB spatiotemporal guide computed once from decoded RGB8 video frames
/// right before Video VAE encoding (`cr-623`). Eliminates 3D Video VAE temporal jitter while
/// remaining 100% VAE-agnostic across any temporal compression schedule (`4n+1`, H3 `17n+5 -> 5n+2`, etc.).
#[derive(Debug, Clone, PartialEq)]
pub struct PcrgRgbVideoGuide {
    pub num_frames: usize,
    pub frame_height: usize,
    pub frame_width: usize,
    /// Per-patch `2×2` quadrant mean normalized sRGB `[r, g, b]` in `[0.0, 1.0]`,
    /// length `num_frames * frame_height * frame_width`.
    pub sub_rgb: Vec<[[f32; 3]; 4]>,
    /// Maximum normalized Euclidean sRGB delta across pixel frames WITHIN this latent frame's
    /// temporal group (`0.0` for 1-frame groups like `t = 0`), catching fast sub-group motion
    /// (e.g. a hand sweeping through a patch and returning within 4 frames).
    pub intra_temporal_motion: Vec<f32>,
    /// Intra-patch spatial detail energy in `[0.0, 1.0]` (`max pairwise RGB distance across the
    /// 2×2 sub-quadrants` maxed with local spatial variance/edge energy), high on faces/eyes/
    /// hands/patterned clothes and low on flat walls/sky/asphalt.
    pub spatial_detail: Vec<f32>,
}

/// Normalized Euclidean sRGB distance `sqrt((dr^2 + dg^2 + db^2) / 3.0)` in `[0.0, 1.0]`.
///
/// Any non-finite component returns `f64::INFINITY` so corrupted inputs are never silently pruned.
#[inline]
fn rgb_dist_f64(a: [f32; 3], b: [f32; 3]) -> f64 {
    let dr = f64::from(a[0]) - f64::from(b[0]);
    let dg = f64::from(a[1]) - f64::from(b[1]);
    let db = f64::from(a[2]) - f64::from(b[2]);
    let sq = (dr * dr + dg * dg + db * db) / 3.0;
    if !sq.is_finite() {
        f64::INFINITY
    } else {
        sq.sqrt()
    }
}

/// VAE-agnostic mapping from latent frame index `t ∈ 0..num_latent_frames` to its pixel frame
/// range `[f0, f1) ⊆ 0..num_pixel_frames` (handles `4n+1`, MiniMax-H3 `17n+5 -> 5n+2`, single-frame
/// clips, and degenerate `num_pixel_frames < num_latent_frames`).
#[inline]
fn latent_frame_pixel_range(
    t: usize,
    num_latent_frames: usize,
    num_pixel_frames: usize,
) -> (usize, usize) {
    debug_assert!(t < num_latent_frames && num_latent_frames > 0 && num_pixel_frames > 0);
    if num_latent_frames == 1 {
        (0, num_pixel_frames)
    } else if num_pixel_frames < num_latent_frames {
        let f0 = (((t as u128) * (num_pixel_frames as u128)) / (num_latent_frames as u128))
            as usize;
        let f0 = f0.min(num_pixel_frames - 1);
        (f0, f0 + 1)
    } else if t == 0 {
        (0, 1)
    } else {
        let num_p_m1 = (num_pixel_frames - 1) as u128;
        let num_l_m1 = (num_latent_frames - 1) as u128;
        let f0 = 1 + ((((t - 1) as u128) * num_p_m1) / num_l_m1) as usize;
        let ceil_end = 1 + ((t as u128) * num_p_m1).div_ceil(num_l_m1) as usize;
        let f1 = ceil_end.min(num_pixel_frames).max(f0 + 1);
        (f0, f1)
    }
}

impl PcrgRgbVideoGuide {
    /// Extract a compact per-latent-patch RGB spatiotemporal guide directly from contiguous RGB8
    /// video frames `[num_pixel_frames, img_h, img_w, 3]` before Video VAE encoding (`cr-623`),
    /// using the general VAE-agnostic linear temporal mapping (exact on `4n+1`).
    ///
    /// VAEs with non-uniform multi-clip temporal schedules (such as MiniMax-H3's `[1, 4, 4, 4, 4]`
    /// per-17-frame clip encoder) should call [`Self::from_rgb8_with_frame_ranges`] with exact
    /// per-latent `[f0, f1)` pixel frame windows.
    #[allow(clippy::too_many_arguments)]
    pub fn from_rgb8(
        rgb_frames: &[u8],
        num_pixel_frames: usize,
        img_h: usize,
        img_w: usize,
        num_latent_frames: usize,
        frame_h: usize,
        frame_w: usize,
    ) -> Result<Self> {
        if num_pixel_frames == 0 || num_latent_frames == 0 {
            return Err(Error::Config(format!(
                "PcrgRgbVideoGuide::from_rgb8 requires positive frame counts, got pixels={num_pixel_frames}, latents={num_latent_frames}"
            )));
        }
        let latent_pixel_ranges: Vec<(usize, usize)> = (0..num_latent_frames)
            .map(|t| latent_frame_pixel_range(t, num_latent_frames, num_pixel_frames))
            .collect();
        Self::from_rgb8_with_frame_ranges(
            rgb_frames,
            num_pixel_frames,
            img_h,
            img_w,
            frame_h,
            frame_w,
            &latent_pixel_ranges,
        )
    }

    /// Extract a compact per-latent-patch RGB spatiotemporal guide from contiguous RGB8 video
    /// frames `[num_pixel_frames, img_h, img_w, 3]` using caller-supplied exact per-latent pixel
    /// frame windows `latent_pixel_ranges` (`[f0, f1)` for each latent frame `t`; `cr-623`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_rgb8_with_frame_ranges(
        rgb_frames: &[u8],
        num_pixel_frames: usize,
        img_h: usize,
        img_w: usize,
        frame_h: usize,
        frame_w: usize,
        latent_pixel_ranges: &[(usize, usize)],
    ) -> Result<Self> {
        let num_latent_frames = latent_pixel_ranges.len();
        if num_pixel_frames == 0
            || img_h == 0
            || img_w == 0
            || num_latent_frames == 0
            || frame_h == 0
            || frame_w == 0
        {
            return Err(Error::Config(format!(
                "PcrgRgbVideoGuide::from_rgb8_with_frame_ranges requires positive dims, got pixels=({num_pixel_frames}, {img_h}x{img_w}), latents=({num_latent_frames}, {frame_h}x{frame_w})"
            )));
        }
        for (t, &(f0, f1)) in latent_pixel_ranges.iter().enumerate() {
            if f0 >= f1 || f1 > num_pixel_frames {
                return Err(Error::Config(format!(
                    "PcrgRgbVideoGuide::from_rgb8_with_frame_ranges invalid range [{f0}, {f1}) at latent frame {t} for num_pixel_frames={num_pixel_frames}"
                )));
            }
        }
        let row_stride = img_w
            .checked_mul(3)
            .ok_or_else(|| Error::Config("img_w * 3 overflows usize".into()))?;
        let frame_stride = img_h
            .checked_mul(row_stride)
            .ok_or_else(|| Error::Config("img_h * img_w * 3 overflows usize".into()))?;
        let expected_bytes = num_pixel_frames
            .checked_mul(frame_stride)
            .ok_or_else(|| Error::Config("num_pixel_frames * img_h * img_w * 3 overflows usize".into()))?;
        if rgb_frames.len() != expected_bytes {
            return Err(Error::Config(format!(
                "rgb_frames length {} != expected num_pixel_frames({num_pixel_frames}) * img_h({img_h}) * img_w({img_w}) * 3 = {expected_bytes}",
                rgb_frames.len()
            )));
        }
        let patches_per_frame = frame_h
            .checked_mul(frame_w)
            .ok_or_else(|| Error::Config("frame_h * frame_w overflows usize".into()))?;
        let total_tokens = num_latent_frames
            .checked_mul(patches_per_frame)
            .ok_or_else(|| Error::Config("num_latent_frames * frame_h * frame_w overflows usize".into()))?;

        // Precompute deterministic `2×2` sub-quadrant bounds and `<= 4×4` sampling strides for
        // each patch row/column so 362-frame 768p extraction runs in < 25 ms in release.
        let y_quads: Vec<[(usize, usize, usize); 2]> = (0..frame_h)
            .map(|gy| {
                let y0 = (((gy as u128) * (img_h as u128)) / (frame_h as u128)) as usize;
                let y0 = y0.min(img_h - 1);
                let y1 = ((((gy + 1) as u128) * (img_h as u128)) / (frame_h as u128)) as usize;
                let y1 = y1.max(y0 + 1).min(img_h);
                let y_mid = (y0 + y1) / 2;
                let top_end = y_mid.max(y0 + 1);
                let bot_start = y_mid.min(y1 - 1);
                let top_step = ((top_end - y0) / 4).max(1);
                let bot_step = ((y1 - bot_start) / 4).max(1);
                [(y0, top_end, top_step), (bot_start, y1, bot_step)]
            })
            .collect();
        let x_quads: Vec<[(usize, usize, usize); 2]> = (0..frame_w)
            .map(|gx| {
                let x0 = (((gx as u128) * (img_w as u128)) / (frame_w as u128)) as usize;
                let x0 = x0.min(img_w - 1);
                let x1 = ((((gx + 1) as u128) * (img_w as u128)) / (frame_w as u128)) as usize;
                let x1 = x1.max(x0 + 1).min(img_w);
                let x_mid = (x0 + x1) / 2;
                let left_end = x_mid.max(x0 + 1);
                let right_start = x_mid.min(x1 - 1);
                let left_step = ((left_end - x0) / 4).max(1);
                let right_step = ((x1 - right_start) / 4).max(1);
                [(x0, left_end, left_step), (right_start, x1, right_step)]
            })
            .collect();

        let mut sub_rgb = vec![[[0.0_f32; 3]; 4]; total_tokens];
        let mut intra_temporal_motion = vec![0.0_f32; total_tokens];
        let mut spatial_detail = vec![0.0_f32; total_tokens];

        // Reusable per-latent-frame scratch buffers so pixel reads stream linearly per frame.
        let mut sum_q = vec![[[0.0_f64; 3]; 4]; patches_per_frame];
        let mut first_q = vec![[[0.0_f32; 3]; 4]; patches_per_frame];
        let mut prev_q = vec![[[0.0_f32; 3]; 4]; patches_per_frame];
        let mut intra_max = vec![0.0_f32; patches_per_frame];
        let mut rms_sum = vec![0.0_f64; patches_per_frame];
        let mut patch_mean = vec![[0.0_f32; 3]; patches_per_frame];
        let mut frame_detail = vec![0.0_f64; patches_per_frame];

        const INV_255: f64 = 1.0 / 255.0;
        const INV_255_SQ: f64 = 1.0 / (255.0 * 255.0);

        for (t, &(f0, f1)) in latent_pixel_ranges.iter().enumerate() {
            let group_len = f1 - f0;
            sum_q.fill([[0.0_f64; 3]; 4]);
            intra_max.fill(0.0_f32);
            rms_sum.fill(0.0_f64);

            for (fi_off, fi) in (f0..f1).enumerate() {
                let frame_bytes = &rgb_frames[fi * frame_stride..(fi + 1) * frame_stride];
                for (gy, yq) in y_quads.iter().enumerate() {
                    let row_patch_base = gy * frame_w;
                    for (gx, xq) in x_quads.iter().enumerate() {
                        let p = row_patch_base + gx;
                        let mut cur_q = [[0.0_f32; 3]; 4];
                        let mut frame_rms = 0.0_f64;
                        for (q, cur_slot) in cur_q.iter_mut().enumerate() {
                            let (ry0, ry1, sy) = yq[q / 2];
                            let (rx0, rx1, sx) = xq[q % 2];
                            let mut sr = 0u64;
                            let mut sg = 0u64;
                            let mut sb = 0u64;
                            let mut ssq = 0u64;
                            let mut cnt = 0u64;
                            let mut y = ry0;
                            while y < ry1 {
                                let row_off = y * row_stride;
                                let mut x = rx0;
                                while x < rx1 {
                                    let off = row_off + x * 3;
                                    let r = u64::from(frame_bytes[off]);
                                    let g = u64::from(frame_bytes[off + 1]);
                                    let b = u64::from(frame_bytes[off + 2]);
                                    sr += r;
                                    sg += g;
                                    sb += b;
                                    ssq += r * r + g * g + b * b;
                                    cnt += 1;
                                    x += sx;
                                }
                                y += sy;
                            }
                            let inv_c = 1.0 / (cnt as f64);
                            let mr = (sr as f64) * inv_c * INV_255;
                            let mg = (sg as f64) * inv_c * INV_255;
                            let mb = (sb as f64) * inv_c * INV_255;
                            let mean_sq = (ssq as f64) * inv_c * INV_255_SQ;
                            let rms = (((mean_sq - (mr * mr + mg * mg + mb * mb)) / 3.0).max(0.0))
                                .sqrt();
                            *cur_slot = [mr as f32, mg as f32, mb as f32];
                            sum_q[p][q][0] += mr;
                            sum_q[p][q][1] += mg;
                            sum_q[p][q][2] += mb;
                            if rms > frame_rms {
                                frame_rms = rms;
                            }
                        }
                        rms_sum[p] += frame_rms;
                        if fi_off == 0 {
                            first_q[p] = cur_q;
                            prev_q[p] = cur_q;
                        } else {
                            let mut max_d = f64::from(intra_max[p]);
                            for q in 0..4 {
                                let d_first = rgb_dist_f64(cur_q[q], first_q[p][q]);
                                let d_prev = rgb_dist_f64(cur_q[q], prev_q[p][q]);
                                let d = d_first.max(d_prev);
                                if d > max_d {
                                    max_d = d;
                                }
                            }
                            intra_max[p] = max_d as f32;
                            prev_q[p] = cur_q;
                        }
                    }
                }
            }

            let inv_group = 1.0 / (group_len as f64);
            let frame_base = t * patches_per_frame;
            for p in 0..patches_per_frame {
                let mut avg_q = [[0.0_f32; 3]; 4];
                let mut pr = 0.0_f64;
                let mut pg = 0.0_f64;
                let mut pb = 0.0_f64;
                for q in 0..4 {
                    let r = sum_q[p][q][0] * inv_group;
                    let g = sum_q[p][q][1] * inv_group;
                    let b = sum_q[p][q][2] * inv_group;
                    avg_q[q] = [r as f32, g as f32, b as f32];
                    pr += r;
                    pg += g;
                    pb += b;
                }
                sub_rgb[frame_base + p] = avg_q;
                intra_temporal_motion[frame_base + p] = intra_max[p];
                patch_mean[p] = [(pr * 0.25) as f32, (pg * 0.25) as f32, (pb * 0.25) as f32];

                let mut pair_max = rms_sum[p] * inv_group;
                for i in 0..4 {
                    for j in (i + 1)..4 {
                        let d = rgb_dist_f64(avg_q[i], avg_q[j]);
                        if d > pair_max {
                            pair_max = d;
                        }
                    }
                }
                frame_detail[p] = pair_max;
            }

            // Include symmetric 4-neighbor inter-patch RGB edge energy so sharp edges crossing a
            // patch boundary are protected alongside intra-patch quadrant detail.
            for gy in 0..frame_h {
                let row_base = gy * frame_w;
                for gx in 0..frame_w {
                    let p = row_base + gx;
                    if gx + 1 < frame_w {
                        let d = rgb_dist_f64(patch_mean[p], patch_mean[p + 1]);
                        if d > frame_detail[p] {
                            frame_detail[p] = d;
                        }
                        if d > frame_detail[p + 1] {
                            frame_detail[p + 1] = d;
                        }
                    }
                    if gy + 1 < frame_h {
                        let down = p + frame_w;
                        let d = rgb_dist_f64(patch_mean[p], patch_mean[down]);
                        if d > frame_detail[p] {
                            frame_detail[p] = d;
                        }
                        if d > frame_detail[down] {
                            frame_detail[down] = d;
                        }
                    }
                }
            }

            for p in 0..patches_per_frame {
                spatial_detail[frame_base + p] = frame_detail[p].clamp(0.0, 1.0) as f32;
            }
        }

        Ok(Self {
            num_frames: num_latent_frames,
            frame_height: frame_h,
            frame_width: frame_w,
            sub_rgb,
            intra_temporal_motion,
            spatial_detail,
        })
    }
}

/// Output of [`prune_static_video_tokens`], [`prune_static_video_tokens_2d`], and
/// [`prune_static_video_tokens_2d_with_rgb_guide`].
#[derive(Debug, Clone, PartialEq)]
pub struct PcrgPruneResult {
    /// Row-major mask of length `num_frames * patches_per_frame` (`true` = keep token).
    pub keep_mask: Vec<bool>,
    /// Total input conditioning tokens (`num_frames * patches_per_frame`).
    pub total_tokens: usize,
    /// Number of retained tokens (`keep_mask.iter().filter(|&&k| k).count()`).
    pub kept_tokens: usize,
    /// Number of pruned tokens (`total_tokens - kept_tokens`).
    pub pruned_tokens: usize,
    /// Fraction of tokens kept (`kept_tokens / total_tokens`, or `1.0` when `total_tokens == 0`).
    pub kept_ratio: f32,
    /// Mean spatial detail energy across all finite tokens (normalized sRGB detail when
    /// `rgb_guided == true`, 4-neighbor latent gradient on the latent 2D path, or `0.0` on 1D).

    pub mean_spatial_energy: f32,
    /// Clip-adaptive 30th-percentile spatial detail energy baseline (`p30`) on the 2D path
    /// (`0.0` on the 1D path or when `frame_height * frame_width <= 1` in latent mode).

    pub spatial_floor_p30: f32,
    /// 15th-percentile frame-to-frame temporal delta (`p15`) across finite non-forced patches
    /// (in normalized sRGB units when `rgb_guided == true`, or relative-L2 latent units otherwise).

    pub temporal_noise_p15: f32,
    /// Effective base temporal threshold used (normalized sRGB `rgb_delta_threshold` when
    /// `rgb_guided == true`, or latent-space threshold after optional auto-calibration).

    pub effective_threshold: f32,
    /// Median (`p50`) frame-to-frame temporal delta across finite non-forced patches.

    pub delta_p50: f32,
    /// 75th-percentile (`p75`) frame-to-frame temporal delta across finite non-forced patches.

    pub delta_p75: f32,
    /// `true` when scoring used a [`PcrgRgbVideoGuide`] in normalized sRGB pixel space (`cr-623`).

    pub rgb_guided: bool,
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

#[inline]
fn patch_has_non_finite(slice: &[f32]) -> bool {
    slice.iter().any(|v| !v.is_finite())
}

#[inline]
fn guide_patch_has_non_finite(guide: &PcrgRgbVideoGuide, idx: usize) -> bool {
    if !guide.intra_temporal_motion[idx].is_finite() || !guide.spatial_detail[idx].is_finite() {
        return true;
    }
    for q in guide.sub_rgb[idx] {
        if !q[0].is_finite() || !q[1].is_finite() || !q[2].is_finite() {
            return true;
        }
    }
    false
}

/// RGB spatiotemporal delta between patch `idx` and its last-kept reference `ref_idx`, combining
/// inter-frame `2×2` quadrant max sRGB distance with `intra_temporal_motion[idx]`.
/// Returns `f64::INFINITY` if any involved guide entry is non-finite.
#[inline]
fn rgb_patch_delta(guide: &PcrgRgbVideoGuide, idx: usize, ref_idx: usize) -> f64 {
    let intra = f64::from(guide.intra_temporal_motion[idx]);
    if !intra.is_finite() {
        return f64::INFINITY;
    }
    let mut max_d = intra.max(0.0);
    for q in 0..4 {
        let d = rgb_dist_f64(guide.sub_rgb[idx][q], guide.sub_rgb[ref_idx][q]);
        if !d.is_finite() {
            return f64::INFINITY;
        }
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

/// Bounded RGB spatial-detail multiplier in `[1.0, cfg.rgb_detail_weight_cap]`, or `None` if
/// either patch's `spatial_detail` is non-finite (forcing retention).
#[inline]
fn rgb_detail_weight(
    guide: &PcrgRgbVideoGuide,
    idx: usize,
    ref_idx: usize,
    cfg: &PcrgPruneConfig,
) -> Option<f64> {
    let cur_sp = f64::from(guide.spatial_detail[idx]);
    let ref_sp = f64::from(guide.spatial_detail[ref_idx]);
    if !cur_sp.is_finite() || !ref_sp.is_finite() {
        return None;
    }
    let sp = cur_sp.max(ref_sp);
    let excess = ((sp - f64::from(cfg.rgb_spatial_flat_floor)) / 0.10).max(0.0);
    let weight = (1.0 + f64::from(cfg.rgb_spatial_detail_sensitivity) * excess)
        .min(f64::from(cfg.rgb_detail_weight_cap));
    Some(weight)
}

/// Summarize finite RGB spatial detail energy `(mean, p30)` across a [`PcrgRgbVideoGuide`].
fn summarize_rgb_spatial_detail(guide: &PcrgRgbVideoGuide) -> (f32, f64) {
    let mut finite_sum = 0.0_f64;
    let mut finite_vals = Vec::with_capacity(guide.spatial_detail.len());
    for &e in &guide.spatial_detail {
        if e.is_finite() {
            let ef = f64::from(e);
            finite_sum += ef;
            finite_vals.push(ef);
        }
    }
    if finite_vals.is_empty() {
        return (0.0, 0.0);
    }
    let mean = (finite_sum / (finite_vals.len() as f64)) as f32;
    let p30_idx = quantile_idx(finite_vals.len(), 0.30);
    let (_, p30, _) = finite_vals.select_nth_unstable_by(p30_idx, f64::total_cmp);
    (mean, *p30)
}

/// Frame-to-frame RGB temporal delta quantiles `(p15, p50, p75)` across finite non-forced patches.
fn compute_rgb_temporal_delta_quantiles(
    guide: &PcrgRgbVideoGuide,
    patches_per_frame: usize,
    protected_patches: Option<&[bool]>,
    cfg: &PcrgPruneConfig,
) -> Option<(f64, f64, f64)> {
    if guide.num_frames < 2 || patches_per_frame == 0 {
        return None;
    }
    let mut raw_deltas = Vec::with_capacity((guide.num_frames - 1) * patches_per_frame);
    for t in 1..guide.num_frames {
        let is_anchor = cfg.anchor_every_frames > 0 && t % cfg.anchor_every_frames == 0;
        let is_last = cfg.preserve_last_frame && t + 1 == guide.num_frames;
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
            let d = rgb_patch_delta(guide, idx, prev_base + p);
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
        None,
        cfg,
    )
}

/// Content-adaptive 2D spatial-detail-weighted PCRG token pruner over a contiguous
/// `[num_frames, frame_height, frame_width, patch_dim]` row-major video conditioning latent grid
/// (`cr-623`).
///
/// Delegates to [`prune_static_video_tokens_2d_with_rgb_guide`] with `rgb_guide = None` for
/// 100% backwards-compatible latent-space scoring.
pub fn prune_static_video_tokens_2d(
    latents_f32: &[f32],
    num_frames: usize,
    frame_height: usize,
    frame_width: usize,
    patch_dim: usize,
    protected_patches: Option<&[bool]>,
    cfg: &PcrgPruneConfig,
) -> Result<PcrgPruneResult> {
    prune_static_video_tokens_2d_with_rgb_guide(
        latents_f32,
        num_frames,
        frame_height,
        frame_width,
        patch_dim,
        protected_patches,
        None,
        cfg,
    )
}

/// Content-adaptive 2D PCRG token pruner with optional RGB pixel-guided scoring (`cr-623`).
///
/// When `rgb_guide` is `Some(guide)`, temporal change detection against each spatial location's
/// **last kept** frame and spatial detail weighting run in clean, VAE-agnostic `[0.0, 1.0]` sRGB
/// space (immune to unit-variance 3D Video VAE temporal jitter) while still force-keeping any
/// patch or tile with non-finite latent or guide values and preserving identical whole-tile
/// `tile_size × tile_size` coherence, anchors, first/last
/// frame policies, `protected_patches`, and `min_keep_ratio` / `max_keep_ratio` bounds.
#[allow(clippy::too_many_arguments)]
pub fn prune_static_video_tokens_2d_with_rgb_guide(
    latents_f32: &[f32],
    num_frames: usize,
    frame_height: usize,
    frame_width: usize,
    patch_dim: usize,
    protected_patches: Option<&[bool]>,
    rgb_guide: Option<&PcrgRgbVideoGuide>,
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
        rgb_guide,
        cfg,
    )
}

#[allow(clippy::too_many_arguments)]
fn prune_static_video_tokens_inner(
    latents_f32: &[f32],
    num_frames: usize,
    patches_per_frame: usize,
    frame_hw: Option<(usize, usize)>,
    patch_dim: usize,
    protected_patches: Option<&[bool]>,
    rgb_guide: Option<&PcrgRgbVideoGuide>,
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
    if !cfg.rgb_delta_threshold.is_finite() || cfg.rgb_delta_threshold < 0.0 {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.rgb_delta_threshold must be finite and >= 0.0, got {}",
            cfg.rgb_delta_threshold
        )));
    }
    if !cfg.rgb_spatial_detail_sensitivity.is_finite() || cfg.rgb_spatial_detail_sensitivity < 0.0 {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.rgb_spatial_detail_sensitivity must be finite and >= 0.0, got {}",
            cfg.rgb_spatial_detail_sensitivity
        )));
    }
    if !cfg.rgb_spatial_flat_floor.is_finite() || cfg.rgb_spatial_flat_floor < 0.0 {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.rgb_spatial_flat_floor must be finite and >= 0.0, got {}",
            cfg.rgb_spatial_flat_floor
        )));
    }
    if !cfg.rgb_detail_weight_cap.is_finite() || cfg.rgb_detail_weight_cap < 1.0 {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.rgb_detail_weight_cap must be finite and >= 1.0, got {}",
            cfg.rgb_detail_weight_cap
        )));
    }
    if !cfg.tile_score_quantile.is_finite()
        || cfg.tile_score_quantile <= 0.0
        || cfg.tile_score_quantile > 1.0
    {
        return Err(Error::Config(format!(
            "PcrgPruneConfig.tile_score_quantile must be finite and in (0.0, 1.0], got {}",
            cfg.tile_score_quantile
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
    if let Some(guide) = rgb_guide {
        let Some((frame_h, frame_w)) = frame_hw else {
            return Err(Error::Config(
                "PcrgRgbVideoGuide requires 2D frame geometry".into(),
            ));
        };
        if guide.num_frames != num_frames
            || guide.frame_height != frame_h
            || guide.frame_width != frame_w
        {
            return Err(Error::Config(format!(
                "PcrgRgbVideoGuide dims ({}, {}x{}) != latent dims ({num_frames}, {frame_h}x{frame_w})",
                guide.num_frames, guide.frame_height, guide.frame_width
            )));
        }
        if guide.sub_rgb.len() != total_tokens
            || guide.intra_temporal_motion.len() != total_tokens
            || guide.spatial_detail.len() != total_tokens
        {
            return Err(Error::Config(format!(
                "PcrgRgbVideoGuide vec lengths ({}, {}, {}) != total_tokens ({total_tokens})",
                guide.sub_rgb.len(),
                guide.intra_temporal_motion.len(),
                guide.spatial_detail.len()
            )));
        }
    }

    let rgb_guided = rgb_guide.is_some();
    if cfg.require_rgb_guide && !rgb_guided {
        return Ok(PcrgPruneResult {
            keep_mask: vec![true; total_tokens],
            total_tokens,
            kept_tokens: total_tokens,
            pruned_tokens: 0,
            kept_ratio: 1.0,
            mean_spatial_energy: 0.0,
            spatial_floor_p30: 0.0,
            temporal_noise_p15: 0.0,
            effective_threshold: cfg.rgb_delta_threshold,
            delta_p50: 0.0,
            delta_p75: 0.0,
            rgb_guided: false,
        });
    }
    if total_tokens == 0 {
        return Ok(PcrgPruneResult {
            keep_mask: Vec::new(),
            total_tokens: 0,
            kept_tokens: 0,
            pruned_tokens: 0,
            kept_ratio: 1.0,
            mean_spatial_energy: 0.0,
            spatial_floor_p30: 0.0,
            temporal_noise_p15: 0.0,
            effective_threshold: if rgb_guided {
                cfg.rgb_delta_threshold
            } else {
                cfg.l2_rel_threshold
            },
            delta_p50: 0.0,
            delta_p75: 0.0,
            rgb_guided,
        });
    }

    let (spatial_energies, mean_spatial_energy, spatial_floor_p30) = if let Some(guide) = rgb_guide
    {
        let (mean, p30) = summarize_rgb_spatial_detail(guide);
        (None, mean, p30)
    } else {
        match frame_hw {
            Some((h, w)) if h * w > 1 => {
                let (energies, mean, p30) =
                    compute_spatial_energies_2d(latents_f32, num_frames, h, w, patch_dim);
                (Some(energies), mean, p30)
            }
            _ => (None, 0.0, 0.0),
        }
    };
    let use_spatial_weighting =
        spatial_energies.is_some() && cfg.spatial_detail_sensitivity > 0.0;
    let sensitivity = f64::from(cfg.spatial_detail_sensitivity);
    let g_floor = spatial_floor_p30.max(f64::from(cfg.spatial_flat_floor));
    let g_floor_denom = g_floor.max(0.05);

    let (temporal_noise_p15, delta_p50, delta_p75, effective_base_threshold) =
        if let Some(guide) = rgb_guide {
            let eff = f64::from(cfg.rgb_delta_threshold);
            if let Some((p15, p50, p75)) =
                compute_rgb_temporal_delta_quantiles(guide, patches_per_frame, protected_patches, cfg)
            {
                (p15, p50, p75, eff)
            } else {
                (0.0, 0.0, 0.0, eff)
            }
        } else {
            let base_threshold = f64::from(cfg.l2_rel_threshold);
            let auto_cal_enabled = cfg.auto_noise_floor_multiplier > 0.0
                && cfg.max_auto_threshold > cfg.l2_rel_threshold;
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
            }
        };
    let threshold = effective_base_threshold;
    let tile_quantile = f64::from(cfg.tile_score_quantile);
    let (min_keep, max_keep) = cfg.kept_range(total_tokens);

    let mut keep_mask = vec![false; total_tokens];
    let mut kept_tokens = 0usize;
    // Frame 0 always serves as the initial temporal reference baseline for every spatial patch `p`;
    // whenever a patch `(t, p)` is retained, `last_ref` advances to `t` so slow drift accumulates
    // against the last emitted token rather than `t - 1`.
    let mut last_kept_frame: Vec<usize> = vec![0; patches_per_frame];

    if let Some((frame_h, frame_w)) = frame_hw
        && cfg.tile_size > 1
    {
        // 2D whole-tile pruning (`cr-623`): evaluate and keep/drop whole
        // `tile_size × tile_size` tiles (zero fragmented tiles!), using upper-tail
        // `cfg.tile_score_quantile` detail-weighted motion inside each tile so any small
        // face/hand/wardrobe corner retains all patches in its tile while static background tiles
        // drop cleanly.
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
                                    let patch_non_finite = patch_has_non_finite(
                                        &latents_f32[cur_off..cur_off + patch_dim],
                                    );
                                    let guide_non_finite = rgb_guide
                                        .is_some_and(|g| guide_patch_has_non_finite(g, idx));
                                    let spatial_non_finite = use_spatial_weighting
                                        && spatial_energies
                                            .as_ref()
                                            .is_some_and(|e| !e[idx].is_finite());
                                    if patch_non_finite || guide_non_finite || spatial_non_finite {
                                        tile_forced = true;
                                        break 'scan_tile;
                                    }
                                    continue;
                                }
                                let ref_t = last_kept_frame[p];
                                let ref_idx = ref_t * patches_per_frame + p;
                                let cur_off = idx * patch_dim;
                                let ref_off = ref_idx * patch_dim;
                                if let Some(guide) = rgb_guide {
                                    if patch_has_non_finite(
                                        &latents_f32[cur_off..cur_off + patch_dim],
                                    ) || patch_has_non_finite(
                                        &latents_f32[ref_off..ref_off + patch_dim],
                                    ) {
                                        tile_forced = true;
                                        break 'scan_tile;
                                    }
                                    let Some(weight) = rgb_detail_weight(guide, idx, ref_idx, cfg)
                                    else {
                                        tile_forced = true;
                                        break 'scan_tile;
                                    };
                                    let delta = rgb_patch_delta(guide, idx, ref_idx);
                                    if !delta.is_finite() {
                                        tile_forced = true;
                                        break 'scan_tile;
                                    }
                                    tile_scores.push(delta * weight);
                                } else {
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
                        let q_idx = quantile_idx(tile_scores.len(), tile_quantile);
                        let (_, q_ref, _) =
                            tile_scores.select_nth_unstable_by(q_idx, f64::total_cmp);
                        let tile_score = *q_ref;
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
                    let patch_non_finite =
                        patch_has_non_finite(&latents_f32[cur_off..cur_off + patch_dim]);
                    let guide_non_finite =
                        rgb_guide.is_some_and(|g| guide_patch_has_non_finite(g, idx));
                    let spatial_non_finite = use_spatial_weighting
                        && spatial_energies
                            .as_ref()
                            .is_some_and(|e| !e[idx].is_finite());
                    if patch_non_finite || guide_non_finite || spatial_non_finite {
                        true
                    } else {
                        pruned_candidates.push((idx, 0.0));
                        false
                    }
                } else {
                    let ref_t = *last_ref;
                    let ref_idx = ref_t * patches_per_frame + p;
                    let cur_off = idx * patch_dim;
                    let ref_off = ref_idx * patch_dim;
                    if let Some(guide) = rgb_guide {
                        if patch_has_non_finite(&latents_f32[cur_off..cur_off + patch_dim])
                            || patch_has_non_finite(&latents_f32[ref_off..ref_off + patch_dim])
                        {
                            true
                        } else if let Some(weight) = rgb_detail_weight(guide, idx, ref_idx, cfg) {
                            let delta = rgb_patch_delta(guide, idx, ref_idx);
                            if !delta.is_finite() {
                                true
                            } else {
                                let score = delta * weight;
                                if score > threshold {
                                    optional_kept.push((idx, score));
                                    true
                                } else {
                                    pruned_candidates.push((idx, score));
                                    false
                                }
                            }
                        } else {
                            true
                        }
                    } else {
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
    }

    let pruned_tokens = total_tokens - kept_tokens;
    let kept_ratio = (kept_tokens as f64 / total_tokens as f64) as f32;

    Ok(PcrgPruneResult {
        keep_mask,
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
        rgb_guided,
    })
}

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

impl PcrgPruneConfig {
    /// The fewest and the most of `total_tokens` that are kept, unless the frames kept whole are already more.
    pub fn kept_range(&self, total_tokens: usize) -> (usize, usize) {
        let fewest = ratio_to_count(total_tokens, self.min_keep_ratio);
        (fewest, ratio_to_count(total_tokens, self.max_keep_ratio).max(fewest))
    }
}

