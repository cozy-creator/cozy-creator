//! Final-latent 3D `M_dit(t, y, x)` (`z_gen` vs `z_src` at `sigma = 0.0`) anti-flicker gate and
//! temporal chunk-skip / per-window sparse canonical tile H3 3D ViT VAE decode planner (`cr-768`).
//!
//! Zero KV cache, zero changes to the DiT denoising loop, and ~0 GB extra RAM:
//! - Compares clean denoised target video latents `z_gen` against untouched encoded source-plate
//!   latents `z_src` directly in `[1, C, F_lat, H_lat, W_lat]` NCTHW planar order at `sigma = 0.0`.
//! - Applies per-frame 25%-trimmed interquartile mean (IQM) DC centering, p75-aggregated clip
//!   global mean-shift guards, 4-quadrant (2×2) directional side-lighting IQM guards on inactive
//!   background cells, per-frame robust background-floor (`p50_f` + lower-half IQR `p50_f - p25_f`)
//!   adaptive thresholding, 2D spatial despeckle + post-hysteresis connected-component pruning,
//!   source-plate shot-cut-aware 3-frame temporal union (`t-1, t, t+1`), and 1-cell spatial halo.
//! - Plans zero-seam temporal chunk skip (skipping any 7-latent H3 VAE temporal window where
//!   `M_dit == 0` across all frames of that window) and per-window set-cover sparse canonical
//!   `256×256` H3 ViT tile decode (preserving exact canonical tile coordinates with `>= 2` latent
//!   cells = `>= 32 px` outside `M_dit` = `>= 48 px` outside `hyst`, so every active interior
//!   pixel is bit-exact to full-frame decode with zero tile-grid phase shift and zero seams).

use std::collections::VecDeque;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen_media::tiling::{CausalTemporalDecodePlan, TileGridPlan};

use crate::{MinimaxH3Error, Result};

/// Calibrated on live RTX 5090 `sigma = 0` clean-latent edits (`cr-766` / `cr-768`).
pub const DEFAULT_LATENT_CELL_ENERGY_THRESHOLD: f32 = 0.70;
pub const DEFAULT_LATENT_SUBTLE_ENERGY_THRESHOLD: f32 = 0.25;
pub const DEFAULT_LATENT_BG_CORE_MARGIN: f32 = 0.40;
pub const DEFAULT_LATENT_BG_SUBTLE_MARGIN: f32 = 0.26;
pub const DEFAULT_LATENT_BG_CORE_SPREAD_MULT: f32 = 3.5;
pub const DEFAULT_LATENT_BG_SUBTLE_SPREAD_MULT: f32 = 2.4;
pub const DEFAULT_LATENT_BG_CORE_MARGIN_CAP: f32 = 0.55;
pub const DEFAULT_LATENT_BG_SUBTLE_MARGIN_CAP: f32 = 0.38;
/// Minimum 8-connected post-hysteresis component size (in `16×16 px` latent cells) retained on
/// full video grids (`>= 1024` cells/frame, e.g. 768p `4032` cells -> `6` cells ≈ `0.15%` of frame).
pub const DEFAULT_LATENT_MIN_COMPONENT_CELLS: usize = 6;
/// Normalized RMS L2 change between adjacent source-plate latent frames `z_src[f]` and
/// `z_src[f + 1]` above which the boundary is treated as a hard editorial shot cut (`sqrt(2) ≈ 1.41`).
pub const DEFAULT_LATENT_SHOT_CUT_RMS_THRESHOLD: f32 = 1.05;
pub const DEFAULT_LATENT_MAX_GLOBAL_MEAN_SHIFT: f32 = 0.70;
pub const DEFAULT_LATENT_MAX_CHANNEL_MEAN_SHIFT: f32 = 1.60;
pub const DEFAULT_LATENT_MAX_QUADRANT_MEAN_SHIFT: f32 = 0.70;
pub const DEFAULT_LATENT_MAX_QUADRANT_CHANNEL_SHIFT: f32 = 1.65;
pub const DEFAULT_LATENT_MAX_INACTIVE_MEAN_ENERGY: f32 = 0.65;
pub const DEFAULT_LATENT_MAX_INACTIVE_SUBTLE_FRACTION: f64 = 0.25;
pub const DEFAULT_LATENT_MAX_RAW_ACTIVE_FRACTION: f64 = 0.55;
pub const DEFAULT_LATENT_MAX_DILATED_ACTIVE_FRACTION: f64 = 0.65;
pub const DEFAULT_LATENT_IDENTITY_ENERGY_EPSILON: f32 = 1e-4;
pub const DEFAULT_LATENT_SPATIAL_HALO_CELLS: usize = 1;
pub const DEFAULT_LATENT_TEMPORAL_HALO_FRAMES: usize = 1;

/// Minimum spatial halo outside `M_dit` (in latent cells: `2 * 16 = 32 px`, on top of `M_dit`'s
/// own 1-cell halo -> `>= 48 px` outside `hyst`) guaranteed inside the union of decoded canonical
/// `256×256` H3 ViT tiles so pre-Lab Gaussian blur, smoothstep feathering, Lanczos-3 upscaling,
/// and `video_composite`'s annular Lab boundary color-matching ring stay strictly inside genuinely
/// decoded pixels with zero tile-border or edge bleed.
pub const DEFAULT_VAE_ROI_MIN_HALO_CELLS: usize = 2;
/// Fractional ROI halo relative to longest latent side (`2%` -> `2` cells @ 768p, `3` cells @ 1080p).
pub const DEFAULT_VAE_ROI_HALO_FRACTION: f64 = 0.02;
/// Maximum clip-wide effective decoded tile fraction (when zero chunks are skipped) before
/// auto-bypassing sparse tile decode to full-frame (`0.85`).
pub const DEFAULT_VAE_ROI_MAX_AREA_FRACTION: f64 = 0.85;

/// Tunable thresholds for clean `sigma = 0` final-latent 3D `M_dit(t, y, x)` analysis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H3LatentSnapbackConfig {
    pub cell_energy_threshold: f32,
    pub subtle_cell_energy_threshold: f32,
    pub bg_core_margin: f32,
    pub bg_subtle_margin: f32,
    pub bg_core_spread_mult: f32,
    pub bg_subtle_spread_mult: f32,
    pub bg_core_margin_cap: f32,
    pub bg_subtle_margin_cap: f32,
    pub min_component_cells: usize,
    pub shot_cut_rms_threshold: f32,
    pub max_global_mean_shift: f32,
    pub max_channel_mean_shift: f32,
    pub max_quadrant_mean_shift: f32,
    pub max_quadrant_channel_shift: f32,
    pub max_inactive_mean_energy: f32,
    pub max_inactive_subtle_fraction: f64,
    pub max_raw_active_fraction: f64,
    pub max_dilated_active_fraction: f64,
    pub identity_energy_epsilon: f32,
    pub spatial_halo_cells: usize,
    pub temporal_halo_frames: usize,
    pub roi_min_halo_cells: usize,
    pub roi_halo_fraction: f64,
    pub roi_max_area_fraction: f64,
}

impl Default for H3LatentSnapbackConfig {
    fn default() -> Self {
        Self {
            cell_energy_threshold: DEFAULT_LATENT_CELL_ENERGY_THRESHOLD,
            subtle_cell_energy_threshold: DEFAULT_LATENT_SUBTLE_ENERGY_THRESHOLD,
            bg_core_margin: DEFAULT_LATENT_BG_CORE_MARGIN,
            bg_subtle_margin: DEFAULT_LATENT_BG_SUBTLE_MARGIN,
            bg_core_spread_mult: DEFAULT_LATENT_BG_CORE_SPREAD_MULT,
            bg_subtle_spread_mult: DEFAULT_LATENT_BG_SUBTLE_SPREAD_MULT,
            bg_core_margin_cap: DEFAULT_LATENT_BG_CORE_MARGIN_CAP,
            bg_subtle_margin_cap: DEFAULT_LATENT_BG_SUBTLE_MARGIN_CAP,
            min_component_cells: DEFAULT_LATENT_MIN_COMPONENT_CELLS,
            shot_cut_rms_threshold: DEFAULT_LATENT_SHOT_CUT_RMS_THRESHOLD,
            max_global_mean_shift: DEFAULT_LATENT_MAX_GLOBAL_MEAN_SHIFT,
            max_channel_mean_shift: DEFAULT_LATENT_MAX_CHANNEL_MEAN_SHIFT,
            max_quadrant_mean_shift: DEFAULT_LATENT_MAX_QUADRANT_MEAN_SHIFT,
            max_quadrant_channel_shift: DEFAULT_LATENT_MAX_QUADRANT_CHANNEL_SHIFT,
            max_inactive_mean_energy: DEFAULT_LATENT_MAX_INACTIVE_MEAN_ENERGY,
            max_inactive_subtle_fraction: DEFAULT_LATENT_MAX_INACTIVE_SUBTLE_FRACTION,
            max_raw_active_fraction: DEFAULT_LATENT_MAX_RAW_ACTIVE_FRACTION,
            max_dilated_active_fraction: DEFAULT_LATENT_MAX_DILATED_ACTIVE_FRACTION,
            identity_energy_epsilon: DEFAULT_LATENT_IDENTITY_ENERGY_EPSILON,
            spatial_halo_cells: DEFAULT_LATENT_SPATIAL_HALO_CELLS,
            temporal_halo_frames: DEFAULT_LATENT_TEMPORAL_HALO_FRAMES,
            roi_min_halo_cells: DEFAULT_VAE_ROI_MIN_HALO_CELLS,
            roi_halo_fraction: DEFAULT_VAE_ROI_HALO_FRACTION,
            roi_max_area_fraction: DEFAULT_VAE_ROI_MAX_AREA_FRACTION,
        }
    }
}

/// Reason why final-latent 3D `M_dit` auto-bypassed to full-frame unmasked decode & composite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum H3LatentSnapbackBypassReason {
    NonFiniteLatent,
    GlobalMeanShift,
    QuadrantMeanShift,
    BackgroundEnergyExceeded,
    ActiveFractionExceeded,
    SubtleBelowThreshold,
}

impl H3LatentSnapbackBypassReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NonFiniteLatent => "non_finite_latent",
            Self::GlobalMeanShift => "global_mean_shift",
            Self::QuadrantMeanShift => "quadrant_mean_shift",
            Self::BackgroundEnergyExceeded => "background_energy_exceeded",
            Self::ActiveFractionExceeded => "active_fraction_exceeded",
            Self::SubtleBelowThreshold => "subtle_below_threshold",
        }
    }
}

/// Concise structured telemetry emitted in `output_meta["h3_latent_snapback"]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct H3LatentSnapbackTelemetry {
    pub active_fraction: f64,
    pub bypassed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bypass_reason: Option<String>,
    pub total_vae_chunks: usize,
    pub skipped_vae_chunks: usize,
    pub roi_vae_bbox_area_fraction: f64,
    pub full_vae_tiles_per_chunk: usize,
    pub roi_vae_tiles_per_chunk: usize,
    #[serde(default)]
    pub total_vae_tiles: usize,
    #[serde(default)]
    pub decoded_vae_tiles: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_chunk_vae_tiles: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roi_vae_bbox_px: Option<[usize; 4]>,
    pub fallback_full_decode: bool,
    pub global_mean_shift: f32,
    pub max_channel_mean_shift: f32,
    pub max_quadrant_mean_shift: f32,
    pub p50_energy: f32,
    pub elapsed_ms: u64,
}

/// Result of analyzing clean final `z_gen` vs `z_src` (`sigma = 0.0`).
#[derive(Debug, Clone, PartialEq)]
pub struct H3LatentSnapbackDecision {
    pub f_lat: usize,
    pub h_lat: usize,
    pub w_lat: usize,
    /// `Some(active_3d)` (`[f_lat * h_lat * w_lat]`, row-major) when active gating applies;
    /// `None` when auto-bypassed.
    pub active_3d: Option<Vec<bool>>,
    pub active_fraction: f64,
    pub bypass_reason: Option<H3LatentSnapbackBypassReason>,
    pub global_mean_shift: f32,
    pub max_channel_mean_shift: f32,
    pub max_quadrant_mean_shift: f32,
    pub p50_energy: f32,
    pub elapsed_ms: u64,
}

/// Derived temporal chunk-skip and per-window sparse canonical tile plan for H3 3D ViT VAE decode.
#[derive(Debug, Clone, PartialEq)]
pub struct H3VaeRoiDecodePlan {
    /// Per-temporal-window active flags (`len == temporal.windows.len()`; `false` = skip decode).
    pub active_windows: Vec<bool>,
    /// Per-temporal-window canonical `256×256` tile masks (`[total_vae_chunks][full_vae_tiles_per_chunk]`).
    /// `None` when full-frame decode runs (all windows & all tiles decoded).
    pub window_tiles: Option<Vec<Vec<bool>>>,
    /// Active canonical tile count for each temporal window (`len == total_vae_chunks`).
    pub per_chunk_vae_tiles: Vec<usize>,
    pub total_vae_chunks: usize,
    pub skipped_vae_chunks: usize,
    pub total_vae_tiles: usize,
    pub decoded_vae_tiles: usize,
    /// Optional union spatial bounding box `[y0, y1, x0, x1]` in latent coordinates across all
    /// decoded canonical tiles; `None` on full-frame or all-skipped decode.
    pub spatial_roi_lat: Option<[usize; 4]>,
    /// Mean decoded canvas area fraction across all temporal chunks (`0.0` if all chunks skipped,
    /// `1.0` on full-frame decode).
    pub roi_vae_bbox_area_fraction: f64,
    pub full_vae_tiles_per_chunk: usize,
    /// Rounded mean decoded canonical tiles per active chunk (`0` if all skipped, `full` on full-frame).
    pub roi_vae_tiles_per_chunk: usize,
}

#[inline]
fn trimmed_mean_25_in_place(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable_by(f32::total_cmp);
    let n = vals.len();
    let lo = n / 4;
    let hi = (n - lo).max(lo + 1).min(n);
    let sum: f64 = vals[lo..hi].iter().map(|&v| f64::from(v)).sum();
    (sum / (hi - lo) as f64) as f32
}

fn percentile_f32(vals: &[f32], q: f64) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut tmp = vals.to_vec();
    let idx = (((tmp.len() - 1) as f64) * q.clamp(0.0, 1.0)).round() as usize;
    let (_, nth, _) = tmp.select_nth_unstable_by(idx, f32::total_cmp);
    *nth
}

fn median_f32(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut tmp = vals.to_vec();
    let mid = tmp.len() / 2;
    let (_, nth, _) = tmp.select_nth_unstable_by(mid, f32::total_cmp);
    *nth
}

/// Per-frame 3×3 spatial despeckle: retains any cell with `>= 1` active 8-neighbor in the same
/// frame so isolated 1-cell static background edge artifacts (e.g. window-blind slats or wall
/// seams) never survive into hysteresis or 3×3 spatial dilation.
fn despeckle_spatial_3d(raw: &[bool], f_lat: usize, h: usize, w: usize) -> (Vec<bool>, usize) {
    let hw = h * w;
    let mut out = vec![false; f_lat * hw];
    let mut kept = 0usize;
    for f in 0..f_lat {
        let f_off = f * hw;
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let idx = f_off + y * w + x;
                if !raw[idx] {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut supported = false;
                'spatial: for ny in y0..=y1 {
                    let row = f_off + ny * w;
                    for nx in x0..=x1 {
                        let nb = row + nx;
                        if nb != idx && raw[nb] {
                            supported = true;
                            break 'spatial;
                        }
                    }
                }
                if supported {
                    out[idx] = true;
                    kept += 1;
                }
            }
        }
    }
    (out, kept)
}

/// Per-frame 8-connected 2D hysteresis expansion from `seeds` into cells with `energy > subtle_thr`.
fn hysteresis_2d(
    seeds: &[bool],
    energy: &[f32],
    h: usize,
    w: usize,
    subtle_thr: f32,
) -> Vec<bool> {
    let mut out = seeds.to_vec();
    let mut queue = VecDeque::new();
    for (i, &s) in seeds.iter().enumerate() {
        if s {
            queue.push_back(i);
        }
    }
    while let Some(idx) = queue.pop_front() {
        let y = idx / w;
        let x = idx % w;
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        let x0 = x.saturating_sub(1);
        let x1 = (x + 1).min(w - 1);
        for ny in y0..=y1 {
            let row = ny * w;
            for nx in x0..=x1 {
                let nb = row + nx;
                if !out[nb] && energy[nb] > subtle_thr {
                    out[nb] = true;
                    queue.push_back(nb);
                }
            }
        }
    }
    out
}

/// Prune isolated 8-connected 2D islands smaller than `min_cells` so tiny 2–5 cell background
/// shimmer speckles (which would expand 9× under spatial dilation and trigger wasted `256×256`
/// tiles) are removed while preserving real localized subjects, watermarks, and thin strands.
fn prune_small_components_2d(src: &[bool], h: usize, w: usize, min_cells: usize) -> (Vec<bool>, usize) {
    let hw = h * w;
    if min_cells <= 1 {
        let cnt = src.iter().filter(|&&v| v).count();
        return (src.to_vec(), cnt);
    }
    let mut out = vec![false; hw];
    let mut visited = vec![false; hw];
    let mut stack = Vec::with_capacity(64);
    let mut comp = Vec::with_capacity(64);
    let mut kept = 0usize;
    for start in 0..hw {
        if !src[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        stack.clear();
        comp.clear();
        stack.push(start);
        while let Some(idx) = stack.pop() {
            comp.push(idx);
            let y = idx / w;
            let x = idx % w;
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    let nb = row + nx;
                    if src[nb] && !visited[nb] {
                        visited[nb] = true;
                        stack.push(nb);
                    }
                }
            }
        }
        if comp.len() >= min_cells {
            for &idx in &comp {
                out[idx] = true;
            }
            kept += comp.len();
        }
    }
    (out, kept)
}

/// Shot-cut-aware temporal union across `[t - radius ..= t + radius]` (default radius 1 -> `t-1, t, t+1`),
/// stopping at any editorial shot boundary (`!same_shot_next[k]`) so edits on one shot never bleed
/// across a hard cut into an untouched cutaway shot.
fn dilate_temporal_3d_shot_aware(
    src: &[bool],
    f_lat: usize,
    h: usize,
    w: usize,
    radius: usize,
    same_shot_next: &[bool],
) -> Vec<bool> {
    if radius == 0 || f_lat <= 1 {
        return src.to_vec();
    }
    let hw = h * w;
    let mut out = vec![false; f_lat * hw];
    for f in 0..f_lat {
        let mut lo = f;
        for _ in 0..radius {
            if lo == 0 || !same_shot_next[lo - 1] {
                break;
            }
            lo -= 1;
        }
        let mut hi = f;
        for _ in 0..radius {
            if hi + 1 >= f_lat || !same_shot_next[hi] {
                break;
            }
            hi += 1;
        }
        let dst = &mut out[f * hw..(f + 1) * hw];
        for k in lo..=hi {
            let s = &src[k * hw..(k + 1) * hw];
            for (d, &v) in dst.iter_mut().zip(s.iter()) {
                *d |= v;
            }
        }
    }
    out
}

/// Per-frame 2D Chebyshev spatial dilation of `radius` latent cells (`1` -> 3×3 neighborhood).
fn dilate_spatial_2d(src: &[bool], h: usize, w: usize, radius: usize) -> Vec<bool> {
    if radius == 0 {
        return src.to_vec();
    }
    let mut horiz = vec![false; h * w];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let lo = x.saturating_sub(radius);
            let hi = (x + radius).min(w - 1);
            horiz[row + x] = src[row + lo..=row + hi].iter().any(|&v| v);
        }
    }
    let mut out = vec![false; h * w];
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius).min(h - 1);
        for x in 0..w {
            let mut any = false;
            for ny in y0..=y1 {
                if horiz[ny * w + x] {
                    any = true;
                    break;
                }
            }
            out[y * w + x] = any;
        }
    }
    out
}

/// Analyze clean final denoised `z_gen` vs untouched source plate `z_src` (`[1, C, F_lat, H_lat, W_lat]`,
/// `sigma = 0.0`) to produce a temporally-smoothed 3D `M_dit(t, y, x)` mask or an auto-bypass decision.
pub fn analyze_h3_final_latent_snapback(
    z_gen_ncthw: &[f32],
    z_src_ncthw: &[f32],
    shape: [usize; 5],
    cfg: &H3LatentSnapbackConfig,
) -> Result<H3LatentSnapbackDecision> {
    let started = Instant::now();
    let [batch, channels, f_lat, h_lat, w_lat] = shape;
    if batch != 1 || channels == 0 || f_lat == 0 || h_lat == 0 || w_lat == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "analyze_h3_final_latent_snapback requires [1, C>0, F>0, H>0, W>0], got {shape:?}"
        )));
    }
    let frame_cells = h_lat
        .checked_mul(w_lat)
        .ok_or_else(|| MinimaxH3Error::Geometry("latent frame spatial dims overflow".into()))?;
    let total_cells = f_lat
        .checked_mul(frame_cells)
        .ok_or_else(|| MinimaxH3Error::Geometry("latent 3D cell count overflow".into()))?;
    let expected = channels
        .checked_mul(total_cells)
        .ok_or_else(|| MinimaxH3Error::Geometry("latent element count overflow".into()))?;
    if z_gen_ncthw.len() != expected || z_src_ncthw.len() != expected {
        return Err(MinimaxH3Error::Geometry(format!(
            "analyze_h3_final_latent_snapback len mismatch: z_gen={}, z_src={}, expected={expected}",
            z_gen_ncthw.len(),
            z_src_ncthw.len()
        )));
    }

    let make_bypass = |reason: H3LatentSnapbackBypassReason,
                       global_mean_shift: f32,
                       max_channel_mean_shift: f32,
                       max_quadrant_mean_shift: f32,
                       p50_energy: f32| H3LatentSnapbackDecision {
        f_lat,
        h_lat,
        w_lat,
        active_3d: None,
        active_fraction: 1.0,
        bypass_reason: Some(reason),
        global_mean_shift,
        max_channel_mean_shift,
        max_quadrant_mean_shift,
        p50_energy,
        elapsed_ms: started.elapsed().as_millis() as u64,
    };

    // Pass 1: Finiteness + clip source channel mean & variance (FP64) -> per-channel scale.
    let inv_total = 1.0_f64 / total_cells as f64;
    let mut var_src = vec![0.0_f64; channels];

    for c in 0..channels {
        let c_off = c * total_cells;
        let src_c = &z_src_ncthw[c_off..c_off + total_cells];
        let out_c = &z_gen_ncthw[c_off..c_off + total_cells];
        let mut sum_s_all = 0.0_f64;
        for (&s, &o) in src_c.iter().zip(out_c.iter()) {
            if !s.is_finite() || !o.is_finite() {
                return Ok(make_bypass(
                    H3LatentSnapbackBypassReason::NonFiniteLatent,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ));
            }
            sum_s_all += f64::from(s);
        }
        let ms = sum_s_all * inv_total;
        let mut sq = 0.0_f64;
        for &s in src_c {
            let d = f64::from(s) - ms;
            sq += d * d;
        }
        var_src[c] = sq * inv_total;
    }

    let global_std = (var_src.iter().sum::<f64>() / channels as f64).sqrt();
    let mut inv_scale = vec![0.0_f32; channels];
    for c in 0..channels {
        let scale = var_src[c].sqrt().max(global_std * 0.25).max(0.5);
        inv_scale[c] = (1.0 / scale) as f32;
    }

    // Pass 2: Per-frame 25%-trimmed IQM `dc_bias` (driving both `GlobalMeanShift` and DC-centered
    // per-cell energy) aggregated with p75 across frames so global/half-clip relights retain full
    // sensitivity while 1–2 transient shot-cut slip frames cannot false-bypass an entire clip.
    let mut sum_sq = vec![0.0_f32; total_cells];
    let mut diff_scratch = vec![0.0_f32; frame_cells];
    let mut frame_shift_sq = vec![0.0_f64; f_lat];
    let mut frame_max_ch = vec![0.0_f32; f_lat];
    for (c, &inv_s) in inv_scale.iter().enumerate() {
        let c_off = c * total_cells;
        for f in 0..f_lat {
            let f_off = f * frame_cells;
            let src_f = &z_src_ncthw[c_off + f_off..c_off + f_off + frame_cells];
            let out_f = &z_gen_ncthw[c_off + f_off..c_off + f_off + frame_cells];
            for i in 0..frame_cells {
                diff_scratch[i] = out_f[i] - src_f[i];
            }
            let dc_bias = trimmed_mean_25_in_place(&mut diff_scratch);
            let dm = f64::from(dc_bias) * f64::from(inv_s);
            frame_shift_sq[f] += dm * dm;
            frame_max_ch[f] = frame_max_ch[f].max(dm.abs() as f32);
            let acc = &mut sum_sq[f_off..f_off + frame_cells];
            for i in 0..frame_cells {
                let d = (out_f[i] - src_f[i] - dc_bias) * inv_s;
                acc[i] += d * d;
            }
        }
    }
    let frame_shift_rms: Vec<f32> = frame_shift_sq
        .iter()
        .map(|&sq| (sq / channels as f64).sqrt() as f32)
        .collect();
    let global_mean_shift = percentile_f32(&frame_shift_rms, 0.75);
    let max_channel_mean_shift = percentile_f32(&frame_max_ch, 0.75);

    if global_mean_shift > cfg.max_global_mean_shift
        || max_channel_mean_shift > cfg.max_channel_mean_shift
    {
        return Ok(make_bypass(
            H3LatentSnapbackBypassReason::GlobalMeanShift,
            global_mean_shift,
            max_channel_mean_shift,
            0.0,
            0.0,
        ));
    }

    // Detect hard editorial shot cuts strictly from untouched source-plate latents `z_src` so
    // temporal union never smears an edit across a shot boundary into an untouched cutaway.
    let mut same_shot_next = Vec::with_capacity(f_lat.saturating_sub(1));
    if f_lat > 1 {
        let inv_norm = 1.0_f64 / (channels * frame_cells) as f64;
        for f in 0..f_lat - 1 {
            let mut sq = 0.0_f64;
            for (c, &inv_s) in inv_scale.iter().enumerate() {
                let off0 = (c * f_lat + f) * frame_cells;
                let off1 = off0 + frame_cells;
                let a = &z_src_ncthw[off0..off0 + frame_cells];
                let b = &z_src_ncthw[off1..off1 + frame_cells];
                let s = f64::from(inv_s);
                for (&va, &vb) in a.iter().zip(b.iter()) {
                    let d = (f64::from(vb) - f64::from(va)) * s;
                    sq += d * d;
                }
            }
            let rms = (sq * inv_norm).sqrt() as f32;
            same_shot_next.push(rms <= cfg.shot_cut_rms_threshold);
        }
    }

    // 4-quadrant (2×2 spatial grid) IQM directional side-lighting guard.
    // Evaluated strictly on inactive (`!active_3d`) background cells once `M_dit` is built (so a
    // 15–20% rule-of-thirds localized edit sitting inside one quadrant never false-bypasses),
    // with median aggregation across frames so a single transient frame cannot trip the guard.
    let compute_quadrant_shifts = |exclude_active: Option<&[bool]>| -> (f32, f32) {
        if h_lat < 4 || w_lat < 4 {
            return (0.0, 0.0);
        }
        let mid_y = h_lat / 2;
        let mid_x = w_lat / 2;
        let quads = [
            (0..mid_y, 0..mid_x),
            (0..mid_y, mid_x..w_lat),
            (mid_y..h_lat, 0..mid_x),
            (mid_y..h_lat, mid_x..w_lat),
        ];
        let mut max_q_rms = 0.0_f32;
        let mut max_q_ch = 0.0_f32;
        let mut q_scratch = Vec::with_capacity((h_lat - mid_y) * (w_lat - mid_x));
        let mut frame_rms = Vec::with_capacity(f_lat);
        let mut frame_ch = Vec::with_capacity(f_lat);
        for (yr, xr) in &quads {
            frame_rms.clear();
            frame_ch.clear();
            for f in 0..f_lat {
                let f_off = f * frame_cells;
                let eligible = if let Some(act) = exclude_active {
                    let mut cnt = 0usize;
                    for y in yr.clone() {
                        let row = f_off + y * w_lat;
                        for x in xr.clone() {
                            if !act[row + x] {
                                cnt += 1;
                            }
                        }
                    }
                    cnt
                } else {
                    yr.len() * xr.len()
                };
                if eligible < 4 {
                    continue;
                }
                let mut q_sq = 0.0_f64;
                let mut q_max_ch_f = 0.0_f32;
                for (c, &inv_s) in inv_scale.iter().enumerate() {
                    let base = (c * f_lat + f) * frame_cells;
                    q_scratch.clear();
                    for y in yr.clone() {
                        let mask_row = f_off + y * w_lat;
                        let val_row = base + y * w_lat;
                        for x in xr.clone() {
                            if exclude_active.is_some_and(|act| act[mask_row + x]) {
                                continue;
                            }
                            q_scratch.push(z_gen_ncthw[val_row + x] - z_src_ncthw[val_row + x]);
                        }
                    }
                    let dm = f64::from(trimmed_mean_25_in_place(&mut q_scratch)) * f64::from(inv_s);
                    q_sq += dm * dm;
                    q_max_ch_f = q_max_ch_f.max(dm.abs() as f32);
                }
                frame_rms.push((q_sq / channels as f64).sqrt() as f32);
                frame_ch.push(q_max_ch_f);
            }
            if !frame_rms.is_empty() {
                max_q_rms = max_q_rms.max(median_f32(&frame_rms));
                max_q_ch = max_q_ch.max(median_f32(&frame_ch));
            }
        }
        (max_q_rms, max_q_ch)
    };

    let inv_c = 1.0_f32 / channels as f32;
    let mut energy = vec![0.0_f32; total_cells];
    let mut max_cell_energy = 0.0_f32;
    for (dst, &sq) in energy.iter_mut().zip(sum_sq.iter()) {
        let e = (sq * inv_c).sqrt();
        *dst = e;
        if e > max_cell_energy {
            max_cell_energy = e;
        }
    }
    let p50_energy = median_f32(&energy);

    // Per-frame robust background floor (`p50_f`) + lower-half background spread (`p50_f - p25_f`)
    // so noisy high-texture backgrounds and multi-shot clips adapt cleanly per shot without
    // letting background diffusion ringing seed spurious hysteresis floods.
    let mut eff_core_thr_per_frame = vec![0.0_f32; f_lat];
    let mut eff_subtle_thr_per_frame = vec![0.0_f32; f_lat];
    let mut raw_active = vec![false; total_cells];
    let mut raw_active_count = 0usize;
    let mut base_core_count = 0usize;
    for f in 0..f_lat {
        let f_off = f * frame_cells;
        let e_f = &energy[f_off..f_off + frame_cells];
        let p25_f = percentile_f32(e_f, 0.25);
        let p50_f = percentile_f32(e_f, 0.50);
        let bg_floor_f = p50_f.min(cfg.max_inactive_mean_energy);
        let bg_spread_f = (p50_f - p25_f).max(0.0);
        let core_margin_f = cfg
            .bg_core_margin
            .max((cfg.bg_core_spread_mult * bg_spread_f).min(cfg.bg_core_margin_cap));
        let subtle_margin_f = cfg
            .bg_subtle_margin
            .max((cfg.bg_subtle_spread_mult * bg_spread_f).min(cfg.bg_subtle_margin_cap));
        let eff_core_f = cfg.cell_energy_threshold.max(bg_floor_f + core_margin_f);
        let eff_subtle_f = cfg
            .subtle_cell_energy_threshold
            .max(bg_floor_f + subtle_margin_f)
            .min(eff_core_f);
        eff_core_thr_per_frame[f] = eff_core_f;
        eff_subtle_thr_per_frame[f] = eff_subtle_f;

        for (i, &e) in e_f.iter().enumerate() {
            if e > cfg.cell_energy_threshold {
                base_core_count += 1;
            }
            if e > eff_core_f {
                raw_active[f_off + i] = true;
                raw_active_count += 1;
            }
        }
    }

    if p50_energy > cfg.max_inactive_mean_energy {
        let (max_quadrant_mean_shift, max_quadrant_channel_shift) = compute_quadrant_shifts(None);
        let reason = if max_quadrant_mean_shift > cfg.max_quadrant_mean_shift
            || max_quadrant_channel_shift > cfg.max_quadrant_channel_shift
        {
            H3LatentSnapbackBypassReason::QuadrantMeanShift
        } else if (base_core_count as f64 / total_cells as f64) > cfg.max_raw_active_fraction {
            H3LatentSnapbackBypassReason::ActiveFractionExceeded
        } else {
            H3LatentSnapbackBypassReason::BackgroundEnergyExceeded
        };
        return Ok(make_bypass(
            reason,
            global_mean_shift,
            max_channel_mean_shift,
            max_quadrant_mean_shift,
            p50_energy,
        ));
    }

    if (raw_active_count as f64 / total_cells as f64) > cfg.max_raw_active_fraction {
        return Ok(make_bypass(
            H3LatentSnapbackBypassReason::ActiveFractionExceeded,
            global_mean_shift,
            max_channel_mean_shift,
            0.0,
            p50_energy,
        ));
    }

    if raw_active_count == 0 {
        if max_cell_energy <= cfg.identity_energy_epsilon
            && global_mean_shift <= cfg.identity_energy_epsilon
        {
            return Ok(H3LatentSnapbackDecision {
                f_lat,
                h_lat,
                w_lat,
                active_3d: Some(vec![false; total_cells]),
                active_fraction: 0.0,
                bypass_reason: None,
                global_mean_shift,
                max_channel_mean_shift,
                max_quadrant_mean_shift: 0.0,
                p50_energy,
                elapsed_ms: started.elapsed().as_millis() as u64,
            });
        }
        let (max_quadrant_mean_shift, max_quadrant_channel_shift) = compute_quadrant_shifts(None);
        let reason = if max_quadrant_mean_shift > cfg.max_quadrant_mean_shift
            || max_quadrant_channel_shift > cfg.max_quadrant_channel_shift
        {
            H3LatentSnapbackBypassReason::QuadrantMeanShift
        } else {
            H3LatentSnapbackBypassReason::SubtleBelowThreshold
        };
        return Ok(make_bypass(
            reason,
            global_mean_shift,
            max_channel_mean_shift,
            max_quadrant_mean_shift,
            p50_energy,
        ));
    }

    // 3×3 spatial despeckle + per-frame 8-connected hysteresis + connected-component pruning
    // + shot-cut-aware 3-frame temporal union + 1-cell spatial halo.
    let (despeckled, despeckled_count) = despeckle_spatial_3d(&raw_active, f_lat, h_lat, w_lat);
    if despeckled_count == 0 {
        let (max_quadrant_mean_shift, max_quadrant_channel_shift) = compute_quadrant_shifts(None);
        let reason = if max_quadrant_mean_shift > cfg.max_quadrant_mean_shift
            || max_quadrant_channel_shift > cfg.max_quadrant_channel_shift
        {
            H3LatentSnapbackBypassReason::QuadrantMeanShift
        } else {
            H3LatentSnapbackBypassReason::SubtleBelowThreshold
        };
        return Ok(make_bypass(
            reason,
            global_mean_shift,
            max_channel_mean_shift,
            max_quadrant_mean_shift,
            p50_energy,
        ));
    }

    let min_comp = if frame_cells >= 1024 {
        cfg.min_component_cells.max(1)
    } else {
        cfg.min_component_cells.min(2).max(1)
    };
    let mut hyst = vec![false; total_cells];
    let mut pruned_total = 0usize;
    for f in 0..f_lat {
        let f_off = f * frame_cells;
        let frame_h = hysteresis_2d(
            &despeckled[f_off..f_off + frame_cells],
            &energy[f_off..f_off + frame_cells],
            h_lat,
            w_lat,
            eff_subtle_thr_per_frame[f],
        );
        let (pruned, kept_f) = prune_small_components_2d(&frame_h, h_lat, w_lat, min_comp);
        pruned_total += kept_f;
        hyst[f_off..f_off + frame_cells].copy_from_slice(&pruned);
    }

    if pruned_total == 0 {
        let (max_quadrant_mean_shift, max_quadrant_channel_shift) = compute_quadrant_shifts(None);
        let reason = if max_quadrant_mean_shift > cfg.max_quadrant_mean_shift
            || max_quadrant_channel_shift > cfg.max_quadrant_channel_shift
        {
            H3LatentSnapbackBypassReason::QuadrantMeanShift
        } else {
            H3LatentSnapbackBypassReason::SubtleBelowThreshold
        };
        return Ok(make_bypass(
            reason,
            global_mean_shift,
            max_channel_mean_shift,
            max_quadrant_mean_shift,
            p50_energy,
        ));
    }

    let temporal = dilate_temporal_3d_shot_aware(
        &hyst,
        f_lat,
        h_lat,
        w_lat,
        cfg.temporal_halo_frames,
        &same_shot_next,
    );
    let mut active = vec![false; total_cells];
    let mut active_count = 0usize;
    for f in 0..f_lat {
        let f_off = f * frame_cells;
        let dilated = dilate_spatial_2d(
            &temporal[f_off..f_off + frame_cells],
            h_lat,
            w_lat,
            cfg.spatial_halo_cells,
        );
        active_count += dilated.iter().filter(|&&v| v).count();
        active[f_off..f_off + frame_cells].copy_from_slice(&dilated);
    }

    let active_fraction = active_count as f64 / total_cells as f64;
    if active_fraction > cfg.max_dilated_active_fraction {
        return Ok(make_bypass(
            H3LatentSnapbackBypassReason::ActiveFractionExceeded,
            global_mean_shift,
            max_channel_mean_shift,
            0.0,
            p50_energy,
        ));
    }

    let (max_quadrant_mean_shift, max_quadrant_channel_shift) =
        compute_quadrant_shifts(Some(&active));
    if max_quadrant_mean_shift > cfg.max_quadrant_mean_shift
        || max_quadrant_channel_shift > cfg.max_quadrant_channel_shift
    {
        return Ok(make_bypass(
            H3LatentSnapbackBypassReason::QuadrantMeanShift,
            global_mean_shift,
            max_channel_mean_shift,
            max_quadrant_mean_shift,
            p50_energy,
        ));
    }

    let (mut inactive_count, mut inactive_subtle, mut inactive_energy_sum) =
        (0usize, 0usize, 0.0_f64);
    for f in 0..f_lat {
        let f_off = f * frame_cells;
        let subtle_thr = eff_subtle_thr_per_frame[f];
        for i in 0..frame_cells {
            let idx = f_off + i;
            if !active[idx] {
                let e = energy[idx];
                inactive_count += 1;
                inactive_energy_sum += f64::from(e);
                if e > subtle_thr {
                    inactive_subtle += 1;
                }
            }
        }
    }
    let inactive_mean_energy = if inactive_count > 0 {
        (inactive_energy_sum / inactive_count as f64) as f32
    } else {
        0.0
    };
    let inactive_subtle_frac = if inactive_count > 0 {
        inactive_subtle as f64 / inactive_count as f64
    } else {
        0.0
    };
    if inactive_mean_energy > cfg.max_inactive_mean_energy
        || inactive_subtle_frac > cfg.max_inactive_subtle_fraction
    {
        return Ok(make_bypass(
            H3LatentSnapbackBypassReason::BackgroundEnergyExceeded,
            global_mean_shift,
            max_channel_mean_shift,
            max_quadrant_mean_shift,
            p50_energy,
        ));
    }

    Ok(H3LatentSnapbackDecision {
        f_lat,
        h_lat,
        w_lat,
        active_3d: Some(active),
        active_fraction,
        bypass_reason: None,
        global_mean_shift,
        max_channel_mean_shift,
        max_quadrant_mean_shift,
        p50_energy,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

/// Build the canonical spatial tile grid (`TileGridPlan`) in pixels for `(h_lat, w_lat)` latents,
/// handling small single-tile canvases where `pix <= tile_size_px`.
pub fn build_h3_canonical_tile_grid(
    h_lat: usize,
    w_lat: usize,
    tile_size_px: usize,
    min_overlap_px: usize,
    spatial_ratio: usize,
) -> Result<TileGridPlan> {
    let pix_h = h_lat.saturating_mul(spatial_ratio);
    let pix_w = w_lat.saturating_mul(spatial_ratio);
    Ok(TileGridPlan::build(
        pix_h,
        pix_w,
        tile_size_px,
        min_overlap_px,
        spatial_ratio,
    )?)
}

/// Deterministic greedy set-cover over canonical tiles: picks a near-minimal subset of canonical
/// `256×256` H3 ViT tiles whose union covers 100% of `required_cells` (`[h_lat * w_lat]`).
fn select_canonical_tile_cover(
    required_cells: &[bool],
    w_lat: usize,
    tile_rects_lat: &[[usize; 4]],
) -> Vec<bool> {
    let num_tiles = tile_rects_lat.len();
    let mut selected = vec![false; num_tiles];
    let mut uncovered = required_cells.to_vec();
    let mut remaining = uncovered.iter().filter(|&&v| v).count();
    while remaining > 0 {
        let mut best_tid = None;
        let mut best_gain = 0usize;
        for (tid, &[y0, y1, x0, x1]) in tile_rects_lat.iter().enumerate() {
            if selected[tid] {
                continue;
            }
            let mut gain = 0usize;
            for y in y0..y1 {
                let row = y * w_lat;
                for x in x0..x1 {
                    if uncovered[row + x] {
                        gain += 1;
                    }
                }
            }
            if gain > best_gain {
                best_gain = gain;
                best_tid = Some(tid);
            }
        }
        let Some(tid) = best_tid else {
            break;
        };
        selected[tid] = true;
        let [y0, y1, x0, x1] = tile_rects_lat[tid];
        for y in y0..y1 {
            let row = y * w_lat;
            for x in x0..x1 {
                if uncovered[row + x] {
                    uncovered[row + x] = false;
                    remaining -= 1;
                }
            }
        }
    }
    debug_assert_eq!(remaining, 0);
    selected
}

/// Plan temporal chunk-skip and per-window sparse canonical tile H3 3D ViT VAE decode from
/// `M_dit(t, y, x)`.
#[allow(clippy::too_many_arguments)]
pub fn plan_h3_vae_roi_decode(
    active_3d: &[bool],
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    temporal: &CausalTemporalDecodePlan,
    tile_size_px: usize,
    min_overlap_px: usize,
    spatial_ratio: usize,
    cfg: &H3LatentSnapbackConfig,
) -> Result<H3VaeRoiDecodePlan> {
    let frame_cells = h_lat * w_lat;
    if f_lat == 0 || frame_cells == 0 || active_3d.len() != f_lat * frame_cells {
        return Err(MinimaxH3Error::Geometry(format!(
            "plan_h3_vae_roi_decode active_3d len {} != {f_lat}*{h_lat}*{w_lat}",
            active_3d.len()
        )));
    }
    let ratio = spatial_ratio.max(1);
    let grid = build_h3_canonical_tile_grid(h_lat, w_lat, tile_size_px, min_overlap_px, ratio)?;
    let full_tiles = grid.num_tiles();
    let total_vae_chunks = temporal.windows.len();
    let total_vae_tiles = total_vae_chunks * full_tiles;

    let mut tile_rects_lat = Vec::with_capacity(full_tiles);
    for r in 0..grid.num_rows() {
        let y0 = grid.y.starts[r] / ratio;
        let y1 = ((grid.y.starts[r] + grid.y.lengths[r]) / ratio).min(h_lat);
        for c in 0..grid.num_cols() {
            let x0 = grid.x.starts[c] / ratio;
            let x1 = ((grid.x.starts[c] + grid.x.lengths[c]) / ratio).min(w_lat);
            tile_rects_lat.push([y0, y1, x0, x1]);
        }
    }

    let halo_lat = ((cfg.roi_halo_fraction * h_lat.max(w_lat) as f64).ceil() as usize)
        .max(cfg.roi_min_halo_cells);

    let mut active_windows = Vec::with_capacity(total_vae_chunks);
    let mut window_tiles = Vec::with_capacity(total_vae_chunks);
    let mut per_chunk_vae_tiles = Vec::with_capacity(total_vae_chunks);
    let mut canvas_area_sum = 0.0_f64;
    let (mut union_y0, mut union_y1, mut union_x0, mut union_x1) = (h_lat, 0usize, w_lat, 0usize);

    for win in &temporal.windows {
        let lo = win.latent_start.min(f_lat - 1);
        let hi = win.latent_end.min(f_lat).max(lo + 1);
        let mut win_active = vec![false; frame_cells];
        let mut any_active = false;
        for t in lo..hi {
            let src = &active_3d[t * frame_cells..(t + 1) * frame_cells];
            for (dst, &v) in win_active.iter_mut().zip(src.iter()) {
                if v {
                    *dst = true;
                    any_active = true;
                }
            }
        }
        if !any_active {
            active_windows.push(false);
            window_tiles.push(vec![false; full_tiles]);
            per_chunk_vae_tiles.push(0);
            continue;
        }
        active_windows.push(true);
        let req_mask = dilate_spatial_2d(&win_active, h_lat, w_lat, halo_lat);
        let chosen = select_canonical_tile_cover(&req_mask, w_lat, &tile_rects_lat);
        let cnt = chosen.iter().filter(|&&a| a).count();
        per_chunk_vae_tiles.push(cnt);

        let mut covered = vec![false; frame_cells];
        for (tid, &is_sel) in chosen.iter().enumerate() {
            if !is_sel {
                continue;
            }
            let [y0, y1, x0, x1] = tile_rects_lat[tid];
            union_y0 = union_y0.min(y0);
            union_y1 = union_y1.max(y1);
            union_x0 = union_x0.min(x0);
            union_x1 = union_x1.max(x1);
            for y in y0..y1 {
                let row = y * w_lat;
                covered[row + x0..row + x1].fill(true);
            }
        }
        let cov_cells = covered.iter().filter(|&&v| v).count();
        canvas_area_sum += cov_cells as f64 / frame_cells as f64;
        window_tiles.push(chosen);
    }

    let skipped_vae_chunks = active_windows.iter().filter(|&&a| !a).count();
    let decoded_vae_tiles: usize = per_chunk_vae_tiles.iter().sum();

    if decoded_vae_tiles == 0 {
        return Ok(H3VaeRoiDecodePlan {
            active_windows,
            window_tiles: Some(window_tiles),
            per_chunk_vae_tiles,
            total_vae_chunks,
            skipped_vae_chunks,
            total_vae_tiles,
            decoded_vae_tiles: 0,
            spatial_roi_lat: None,
            roi_vae_bbox_area_fraction: 0.0,
            full_vae_tiles_per_chunk: full_tiles,
            roi_vae_tiles_per_chunk: 0,
        });
    }

    let tile_frac = decoded_vae_tiles as f64 / total_vae_tiles.max(1) as f64;
    let use_sparse =
        skipped_vae_chunks > 0 || (decoded_vae_tiles < total_vae_tiles && tile_frac < cfg.roi_max_area_fraction);

    if use_sparse {
        let active_chunks = total_vae_chunks.saturating_sub(skipped_vae_chunks).max(1);
        let mean_tiles_per_active = (decoded_vae_tiles + active_chunks / 2) / active_chunks;
        let mean_area_frac = canvas_area_sum / total_vae_chunks.max(1) as f64;
        let spatial_roi_lat = (union_y0 < union_y1 && union_x0 < union_x1)
            .then_some([union_y0, union_y1, union_x0, union_x1]);
        Ok(H3VaeRoiDecodePlan {
            active_windows,
            window_tiles: Some(window_tiles),
            per_chunk_vae_tiles,
            total_vae_chunks,
            skipped_vae_chunks,
            total_vae_tiles,
            decoded_vae_tiles,
            spatial_roi_lat,
            roi_vae_bbox_area_fraction: mean_area_frac,
            full_vae_tiles_per_chunk: full_tiles,
            roi_vae_tiles_per_chunk: mean_tiles_per_active.min(full_tiles),
        })
    } else {
        Ok(H3VaeRoiDecodePlan {
            active_windows: vec![true; total_vae_chunks],
            window_tiles: None,
            per_chunk_vae_tiles: vec![full_tiles; total_vae_chunks],
            total_vae_chunks,
            skipped_vae_chunks: 0,
            total_vae_tiles,
            decoded_vae_tiles: total_vae_tiles,
            spatial_roi_lat: None,
            roi_vae_bbox_area_fraction: 1.0,
            full_vae_tiles_per_chunk: full_tiles,
            roi_vae_tiles_per_chunk: full_tiles,
        })
    }
}

/// Build per-pixel-frame decoded cell coverage `[delivered_frames * h_lat * w_lat]` from a sparse
/// canonical tile plan for [`strassen_media::video_composite::DitActiveSpacetimeMask::with_decoded_cells`].
///
/// For any frame inside the temporal overlap of two active adjacent windows `w - 1` and `w`, uses
/// the conservative intersection `D_{w-1} ∩ D_w` (guaranteed to contain 100% of `M_dit ⊕ halo`)
/// so measurement only trusts pixels decoded and cross-faded from two genuinely decoded tiles.
#[allow(clippy::too_many_arguments)]
pub fn build_pixel_decoded_cells_from_tile_plan(
    window_tiles: &[Vec<bool>],
    grid: &TileGridPlan,
    temporal: &CausalTemporalDecodePlan,
    h_lat: usize,
    w_lat: usize,
    spatial_ratio: usize,
    deliver_start_frame: usize,
    delivered_frames: usize,
) -> Result<Vec<bool>> {
    let num_windows = temporal.windows.len();
    let num_tiles = grid.num_tiles();
    if window_tiles.len() != num_windows || window_tiles.iter().any(|w| w.len() != num_tiles) {
        return Err(MinimaxH3Error::Geometry(format!(
            "build_pixel_decoded_cells_from_tile_plan shape mismatch: {} windows vs {num_windows}x{num_tiles}",
            window_tiles.len()
        )));
    }
    let ratio = spatial_ratio.max(1);
    let frame_cells = h_lat * w_lat;
    let mut tile_rects_lat = Vec::with_capacity(num_tiles);
    for r in 0..grid.num_rows() {
        let y0 = grid.y.starts[r] / ratio;
        let y1 = ((grid.y.starts[r] + grid.y.lengths[r]) / ratio).min(h_lat);
        for c in 0..grid.num_cols() {
            let x0 = grid.x.starts[c] / ratio;
            let x1 = ((grid.x.starts[c] + grid.x.lengths[c]) / ratio).min(w_lat);
            tile_rects_lat.push([y0, y1, x0, x1]);
        }
    }

    let mut win_cov: Vec<Vec<bool>> = Vec::with_capacity(num_windows);
    let mut win_active = Vec::with_capacity(num_windows);
    for tiles in window_tiles {
        let mut cov = vec![false; frame_cells];
        let mut any = false;
        for (tid, &is_sel) in tiles.iter().enumerate() {
            if !is_sel {
                continue;
            }
            any = true;
            let [y0, y1, x0, x1] = tile_rects_lat[tid];
            for y in y0..y1 {
                let row = y * w_lat;
                cov[row + x0..row + x1].fill(true);
            }
        }
        win_cov.push(cov);
        win_active.push(any);
    }

    let adds = temporal
        .chunk_num_frames
        .saturating_sub(temporal.frame_pre_padding)
        .max(1);
    let ov = temporal.frame_overlap;
    let mut out = vec![false; delivered_frames * frame_cells];
    for rel_f in 0..delivered_frames {
        let global_f = deliver_start_frame + rel_f;
        let dst = &mut out[rel_f * frame_cells..(rel_f + 1) * frame_cells];
        if global_f >= num_windows * adds {
            let last_w = num_windows - 1;
            if win_active[last_w] {
                dst.copy_from_slice(&win_cov[last_w]);
            }
            continue;
        }
        let w_cur = global_f / adds;
        if !win_active[w_cur] {
            continue;
        }
        let in_prev_overlap = w_cur > 0 && ov > 0 && global_f < w_cur * adds + ov;
        if in_prev_overlap && win_active[w_cur - 1] {
            let a = &win_cov[w_cur - 1];
            let b = &win_cov[w_cur];
            for (d, (&va, &vb)) in dst.iter_mut().zip(a.iter().zip(b.iter())) {
                *d = va && vb;
            }
        } else {
            dst.copy_from_slice(&win_cov[w_cur]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_vae::tiling::{CLIP_LENGTH, MIN_OVERLAP, SPATIAL_RATIO, TEMPORAL_RATIO, TILE_SIZE, TOKEN_DROP};

    fn make_base_latent(shape: [usize; 5]) -> Vec<f32> {
        let [_, c, f, h, w] = shape;
        let mut out = vec![0.0_f32; c * f * h * w];
        for ci in 0..c {
            for fi in 0..f {
                for y in 0..h {
                    for x in 0..w {
                        let idx = (((ci * f + fi) * h + y) * w) + x;
                        let a = (ci as f32 * 0.37 + fi as f32 * 0.19 + y as f32 * 0.13 + x as f32 * 0.29).sin();
                        out[idx] = a * 1.1;
                    }
                }
            }
        }
        out
    }

    /// Deterministic hash-based zero-mean unit-variance pseudo-noise in `[-1.73, 1.73]`.
    fn det_noise(seed: u64) -> f32 {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        let u = (x >> 40) as f32 / ((1u64 << 24) as f32); // [0, 1)
        (u * 2.0 - 1.0) * 1.732_050_8
    }

    #[test]
    fn clean_localized_edit_despeckles_hysteresis_and_applies_3_frame_temporal_union() {
        let shape = [1, 8, 6, 16, 20];
        let [_, c, f_lat, h, w] = shape;
        let z_src = make_base_latent(shape);
        let mut z_gen = z_src.clone();

        // Strong localized edit ONLY on frames f=2,3 at y in 6..9, x in 10..13, plus attached
        // subtle shadow cell at (y=6, x=13) and ONE persistent isolated single-cell static edge
        // speck at (f=0..3, y=1, x=1) — must STILL be removed by spatial despeckle!
        for ci in 0..c {
            for fi in [2usize, 3usize] {
                for y in 6..9 {
                    for x in 10..13 {
                        z_gen[(((ci * f_lat + fi) * h + y) * w) + x] += 1.8;
                    }
                }
                // Attached cast-shadow subtle cell (energy ~ 0.45 > 0.25, < 0.70).
                z_gen[(((ci * f_lat + fi) * h + 6) * w) + 13] += 0.45;
            }
            // Persistent isolated 1-cell static background speck across frames f=0,1,2!
            for fi in 0..3 {
                z_gen[(((ci * f_lat + fi) * h + 1) * w) + 1] += 2.0;
            }
        }

        let dec = analyze_h3_final_latent_snapback(
            &z_gen,
            &z_src,
            shape,
            &H3LatentSnapbackConfig::default(),
        )
        .unwrap();
        assert!(dec.bypass_reason.is_none(), "localized edit must not bypass: {dec:?}");
        let active = dec.active_3d.expect("active 3D mask");
        let at = |f: usize, y: usize, x: usize| active[(f * h + y) * w + x];

        // Persistent isolated 1-cell static edge speck at (y=1, x=1) is strictly inactive!
        for fi in 0..3 {
            assert!(!at(fi, 1, 1), "persistent 1-cell static speck must be despeckled on f={fi}");
        }
        // Untouched frame f=5 (distance 2 from edited f=3) stays 100% inactive.
        assert!((0..h * w).all(|i| !active[5 * h * w + i]), "frame f=5 must stay untouched");
        // 3-frame temporal union (`t-1, t, t+1`) bridges edited core onto f=1 and f=4!
        assert!(at(1, 7, 11), "temporal union must include t-1 (f=1)");
        assert!(at(2, 7, 11) && at(3, 7, 11), "edited core must be active on f=2,3");
        assert!(at(4, 7, 11), "temporal union must include t+1 (f=4)");
        // Attached subtle shadow at (f=2, y=6, x=13) + 1-cell spatial halo at (f=2, y=6, x=14).
        assert!(at(2, 6, 13), "8-connected hysteresis must capture attached shadow cell");
        assert!(at(2, 6, 14), "1-cell spatial halo must pad outside shadow cell");
        // Far background stays strictly inactive.
        assert!(!at(2, 14, 2));
    }

    #[test]
    fn global_relight_and_4_quadrant_side_light_auto_bypass() {
        let shape = [1, 8, 4, 16, 16];
        let [_, c, f_lat, h, w] = shape;
        let z_src = make_base_latent(shape);

        // 1. Uniform global relight (+1.0 across all cells) -> GlobalMeanShift bypass.
        let z_relight: Vec<f32> = z_src.iter().map(|&v| v + 1.0).collect();
        let dec_global = analyze_h3_final_latent_snapback(
            &z_relight,
            &z_src,
            shape,
            &H3LatentSnapbackConfig::default(),
        )
        .unwrap();
        assert_eq!(dec_global.bypass_reason, Some(H3LatentSnapbackBypassReason::GlobalMeanShift));
        assert!(dec_global.active_3d.is_none());

        // 2. Balanced directional side-lighting: +1.1 on left half, -1.1 on right half -> whole-frame
        //    mean shift is 0.0, but 4-quadrant IQM catches it cleanly (`QuadrantMeanShift`)!
        let mut z_side = z_src.clone();
        for ci in 0..c {
            for fi in 0..f_lat {
                for y in 0..h {
                    for x in 0..w {
                        let idx = (((ci * f_lat + fi) * h + y) * w) + x;
                        z_side[idx] += if x < w / 2 { 1.1 } else { -1.1 };
                    }
                }
            }
        }
        let dec_side = analyze_h3_final_latent_snapback(
            &z_side,
            &z_src,
            shape,
            &H3LatentSnapbackConfig::default(),
        )
        .unwrap();
        assert!(
            dec_side.global_mean_shift < 0.1,
            "balanced side-light should have near-zero global mean shift, got {}",
            dec_side.global_mean_shift
        );
        assert_eq!(dec_side.bypass_reason, Some(H3LatentSnapbackBypassReason::QuadrantMeanShift));
        assert!(dec_side.active_3d.is_none());

        // 3. Asymmetric directional background side-light (`+0.75` on left half, `0.0` on right
        //    half, below `GlobalMeanShift` and `p50_energy` bypasses) WITH a small localized edit
        //    on the right half -> must STILL auto-bypass via `QuadrantMeanShift` on `!active_3d`!
        let mut z_asym = z_src.clone();
        for ci in 0..c {
            for fi in 0..f_lat {
                for y in 0..h {
                    for x in 0..w {
                        let idx = (((ci * f_lat + fi) * h + y) * w) + x;
                        if x < w / 2 {
                            z_asym[idx] += 0.75;
                        } else if (6..9).contains(&y) && (11..14).contains(&x) {
                            z_asym[idx] += 2.4;
                        }
                    }
                }
            }
        }
        let dec_asym = analyze_h3_final_latent_snapback(
            &z_asym,
            &z_src,
            shape,
            &H3LatentSnapbackConfig::default(),
        )
        .unwrap();
        assert!(
            dec_asym.global_mean_shift < H3LatentSnapbackConfig::default().max_global_mean_shift,
            "asymmetric side-light should stay below GlobalMeanShift, got {}",
            dec_asym.global_mean_shift
        );
        assert_eq!(
            dec_asym.bypass_reason,
            Some(H3LatentSnapbackBypassReason::QuadrantMeanShift),
            "background directional side-light must still auto-bypass on !active_3d: {dec_asym:?}"
        );
        assert!(dec_asym.active_3d.is_none());
    }

    #[test]
    fn single_quadrant_16pct_localized_edit_and_flash_do_not_false_bypass() {
        let shape = [1, 8, 6, 16, 16];
        let [_, c, f_lat, h, w] = shape;
        let z_src = make_base_latent(shape);
        let mut z_gen = z_src.clone();

        for ci in 0..c {
            for fi in 1..5 {
                let delta = if fi == 2 {
                    if ci == 0 { 6.5 } else { 4.0 }
                } else if ci == 0 {
                    3.2
                } else {
                    1.5
                };
                for y in 10..16 {
                    for x in 0..7 {
                        z_gen[(((ci * f_lat + fi) * h + y) * w) + x] += delta;
                    }
                }
            }
        }

        let dec = analyze_h3_final_latent_snapback(
            &z_gen,
            &z_src,
            shape,
            &H3LatentSnapbackConfig::default(),
        )
        .unwrap();
        assert!(
            dec.bypass_reason.is_none(),
            "16.4% single-quadrant localized edit + flash must NOT false-bypass: {dec:?}"
        );
        assert!(
            dec.global_mean_shift < 0.05,
            "25%-trimmed IQM global shift must ignore <=25% flash, got {}",
            dec.global_mean_shift
        );
        assert!(
            dec.max_quadrant_mean_shift < 0.05,
            "!active_3d quadrant guard must ignore localized foreground edit, got {}",
            dec.max_quadrant_mean_shift
        );
        let active = dec.active_3d.expect("active 3D mask");
        let at = |f: usize, y: usize, x: usize| active[(f * h + y) * w + x];
        assert!(at(2, 12, 3), "edited interior in bottom-left quadrant must be active");
        assert!(!at(2, 8, 3), "background row inside BL quadrant must remain inactive");
        assert!(!at(2, 2, 12), "untouched top-right quadrant must remain strictly inactive");
    }

    #[test]
    fn realistic_768p_ginda_l_shaped_edit_with_bg_ringing_and_speckles_gets_sub_55pct_sparse_tiles() {
        // Realistic 768p 5s Ginda-like latent grid: [1, 8, 37, 48, 84] (7 temporal windows, 28 canonical tiles).
        // - Center guitarist (~14% of cells): y in 6..45, x in 30..49
        // - Disjoint top-right watermark edit (~1.0% of cells): y in 3..7, x in 70..80
        // - Background VAE/diffusion ringing (p50 ~ 0.40) across whole frame + 2-cell corner noise
        //   speckle at far-left (y=12..14, x=1..2) & bottom-right (y=42..44, x=75..76).
        // Old single-bbox planner blew to 1.0 (28/28 tiles); per-window sparse canonical tiles +
        // component pruning must drop area fraction well below 0.55 with ZERO foreground clipping!
        let shape = [1, 8, 37, 48, 84];
        let [_, c, f_lat, h, w] = shape;
        let z_src = make_base_latent(shape);
        let mut z_gen = z_src.clone();

        for ci in 0..c {
            for fi in 0..f_lat {
                for y in 0..h {
                    for x in 0..w {
                        let idx = (((ci * f_lat + fi) * h + y) * w) + x;
                        let key = (ci as u64)
                            .wrapping_mul(1_000_003)
                            .wrapping_add((fi as u64).wrapping_mul(9176))
                            .wrapping_add((y as u64).wrapping_mul(257))
                            .wrapping_add(x as u64);
                        // Background VAE/diffusion ringing (~0.32 RMS across channels).
                        let mut delta = det_noise(key) * 0.25;
                        // Guitarist body/head (14.4% of frame).
                        let in_subject = (6..45).contains(&y) && (30..49).contains(&x);
                        // Disjoint top-right watermark (1.0% of frame).
                        let in_watermark = (3..7).contains(&y) && (70..80).contains(&x);
                        // Tiny 2-cell corner noise speckles (must be pruned!).
                        let in_speckle = ((12..14).contains(&y) && x == 1)
                            || (y == 43 && (75..77).contains(&x));
                        if in_subject {
                            delta += 2.0;
                        } else if in_watermark {
                            delta += 1.8;
                        } else if in_speckle {
                            delta += 2.2;
                        }
                        z_gen[idx] += delta;
                    }
                }
            }
        }

        let cfg = H3LatentSnapbackConfig::default();
        let dec = analyze_h3_final_latent_snapback(&z_gen, &z_src, shape, &cfg).unwrap();
        assert!(dec.bypass_reason.is_none(), "Ginda-like edit must not bypass: {dec:?}");
        assert!(
            dec.active_fraction < 0.28,
            "active_fraction should stay tight around subject+watermark+halo, got {:.3}",
            dec.active_fraction
        );
        let active = dec.active_3d.expect("active 3D mask");
        let at = |f: usize, y: usize, x: usize| active[(f * h + y) * w + x];

        // Zero foreground clipping: every cell of guitarist AND watermark stays active!
        for fi in [0usize, 18, 36] {
            for y in 6..45 {
                for x in 30..49 {
                    assert!(at(fi, y, x), "clipped guitarist cell ({fi},{y},{x})");
                }
            }
            for y in 3..7 {
                for x in 70..80 {
                    assert!(at(fi, y, x), "clipped watermark cell ({fi},{y},{x})");
                }
            }
            // Isolated 2-cell corner speckles pruned cleanly!
            assert!(!at(fi, 12, 1), "far-left speckle must be pruned");
            assert!(!at(fi, 43, 75), "bottom-right speckle must be pruned");
        }

        let temporal =
            CausalTemporalDecodePlan::with_params(f_lat, CLIP_LENGTH, TEMPORAL_RATIO, TOKEN_DROP)
                .unwrap();
        let plan = plan_h3_vae_roi_decode(
            &active,
            f_lat,
            h,
            w,
            &temporal,
            TILE_SIZE,
            MIN_OVERLAP,
            SPATIAL_RATIO,
            &cfg,
        )
        .unwrap();
        assert!(plan.window_tiles.is_some(), "L-shaped edit must enable sparse canonical tiles");
        assert!(
            plan.roi_vae_bbox_area_fraction < 0.55,
            "Ginda-like L-shaped edit decoded area fraction must drop < 0.55, got {:.3}",
            plan.roi_vae_bbox_area_fraction
        );
        assert!(
            plan.roi_vae_tiles_per_chunk <= 14,
            "Ginda-like L-shaped edit should decode <= 14/28 tiles/chunk (>=50% savings), got {}/{}",
            plan.roi_vae_tiles_per_chunk,
            plan.full_vae_tiles_per_chunk
        );

        // Verify per-pixel decoded cells strictly contain every active M_dit cell on every frame!
        let grid =
            build_h3_canonical_tile_grid(h, w, TILE_SIZE, MIN_OVERLAP, SPATIAL_RATIO).unwrap();
        let decoded_cells = build_pixel_decoded_cells_from_tile_plan(
            plan.window_tiles.as_ref().unwrap(),
            &grid,
            &temporal,
            h,
            w,
            SPATIAL_RATIO,
            0,
            temporal.output_frames,
        )
        .unwrap();
        assert_eq!(decoded_cells.len(), temporal.output_frames * h * w);
        for f in [0usize, 18, 50, 100, temporal.output_frames - 1] {
            for y in 6..45 {
                for x in 30..49 {
                    assert!(
                        decoded_cells[(f * h + y) * w + x],
                        "decoded_cells missing subject at pixel frame {f} ({y},{x})"
                    );
                }
            }
        }
    }

    #[test]
    fn realistic_768p_clarinet_multishot_skips_unchanged_cutaway_and_ignores_single_cut_slip_frame() {
        // Realistic 768p 5s Clarinet-like portrait multi-shot latent grid: [1, 8, 37, 84, 48] (7 chunks, 28 tiles).
        // - Shot 1 (latents 0..15): head-swap in top half [y=6..36, x=8..32] (~18% of frame)
        // - Hard editorial shot cut at f=15 -> Shot 2 (latents 15..25): UNTOUCHED cutaway!
        //   (Only background ringing, 0% real edit -> window 3 `[15..22)` MUST skip completely!)
        // - Hard editorial shot cut at f=25 -> Shot 3 (latents 25..37): tight head-swap [y=2..44, x=4..42]
        //   WITH a 1-frame shot-cut slip at f=25 where 75% of the frame shifted strongly (testing
        //   that p75 GlobalMeanShift does NOT false-bypass and shot-cut guard stops bleed into Shot 2!).
        let shape = [1, 8, 37, 84, 48];
        let [_, c, f_lat, h, w] = shape;
        let mut z_src = vec![0.0_f32; c * f_lat * h * w];
        for ci in 0..c {
            for fi in 0..f_lat {
                let shot_id: u64 = if fi < 15 {
                    1
                } else if fi < 25 {
                    2
                } else {
                    3
                };
                for y in 0..h {
                    for x in 0..w {
                        let idx = (((ci * f_lat + fi) * h + y) * w) + x;
                        // Uncorrelated spatial patterns across different shots -> RMS ~1.41 across cuts,
                        // smooth temporal evolution within each shot -> RMS ~0.22 within a shot!
                        let base_key = shot_id
                            .wrapping_mul(10_000_019)
                            .wrapping_add((ci as u64).wrapping_mul(99_991))
                            .wrapping_add((y as u64).wrapping_mul(313))
                            .wrapping_add(x as u64);
                        let motion = ((fi as f32) * 0.15 + (y as f32) * 0.07).sin() * 0.20;
                        z_src[idx] = det_noise(base_key) * 0.95 + motion;
                    }
                }
            }
        }
        let mut z_gen = z_src.clone();
        for ci in 0..c {
            for fi in 0..f_lat {
                for y in 0..h {
                    for x in 0..w {
                        let idx = (((ci * f_lat + fi) * h + y) * w) + x;
                        let key = (ci as u64)
                            .wrapping_mul(777_773)
                            .wrapping_add((fi as u64).wrapping_mul(6151))
                            .wrapping_add((y as u64).wrapping_mul(193))
                            .wrapping_add(x as u64);
                        let mut delta = det_noise(key) * 0.22;
                        if fi < 15 && (6..36).contains(&y) && (8..32).contains(&x) {
                            delta += 2.1;
                        } else if fi == 25 {
                            // 1-frame shot-cut slip (75% frame mismatch + strong channel shift).
                            if y < 64 {
                                delta += if ci == 0 { 2.8 } else { 1.4 };
                            }
                        } else if fi > 25 && (2..44).contains(&y) && (4..42).contains(&x) {
                            delta += 2.1;
                        }
                        z_gen[idx] += delta;
                    }
                }
            }
        }

        let cfg = H3LatentSnapbackConfig::default();
        let dec = analyze_h3_final_latent_snapback(&z_gen, &z_src, shape, &cfg).unwrap();
        assert!(
            dec.bypass_reason.is_none(),
            "Clarinet-like multi-shot edit with 1-frame cut slip must NOT false-bypass: {dec:?}"
        );
        let active = dec.active_3d.expect("active 3D mask");
        let hw = h * w;
        // Shot-cut guard prevents Shot 1 (f=14) and Shot 3 (f=25) from bleeding into Shot 2 (f=15..25)!
        for fi in 15..25 {
            let cnt = active[fi * hw..(fi + 1) * hw].iter().filter(|&&v| v).count();
            assert_eq!(cnt, 0, "untouched cutaway frame f={fi} must remain 100% inactive");
        }

        let temporal =
            CausalTemporalDecodePlan::with_params(f_lat, CLIP_LENGTH, TEMPORAL_RATIO, TOKEN_DROP)
                .unwrap();
        let plan = plan_h3_vae_roi_decode(
            &active,
            f_lat,
            h,
            w,
            &temporal,
            TILE_SIZE,
            MIN_OVERLAP,
            SPATIAL_RATIO,
            &cfg,
        )
        .unwrap();
        assert!(
            plan.skipped_vae_chunks >= 1,
            "unchanged cutaway window `[15..22)` must be skipped, got skipped={}",
            plan.skipped_vae_chunks
        );
        assert!(!plan.active_windows[3], "window 3 `[15..22)` must be skipped");
        assert!(
            plan.roi_vae_bbox_area_fraction < 0.55,
            "Clarinet-like multi-shot edit decoded area fraction must drop < 0.55, got {:.3}",
            plan.roi_vae_bbox_area_fraction
        );
        // Shot 1 windows 0..2 should each decode <= 12/28 tiles (>57% tile savings)!
        for w_idx in 0..2 {
            assert!(
                plan.per_chunk_vae_tiles[w_idx] <= 12,
                "Shot 1 window {w_idx} expected <= 12/28 tiles, got {}",
                plan.per_chunk_vae_tiles[w_idx]
            );
        }
    }

    #[test]
    fn temporal_chunk_skip_and_sparse_tile_85pct_fallback() {
        // 720p 5s H3 shape: f_lat=37 (7 temporal chunks of 7 latents stepping by 5), h_lat=48, w_lat=84 (1344x768, 28 tiles).
        let (f_lat, h_lat, w_lat) = (37usize, 48usize, 84usize);
        let temporal = CausalTemporalDecodePlan::with_params(f_lat, CLIP_LENGTH, TEMPORAL_RATIO, TOKEN_DROP).unwrap();
        assert_eq!(temporal.windows.len(), 7);
        let cfg = H3LatentSnapbackConfig::default();

        // Case 1: Localized small edit ONLY on latents f in 12..15 (belongs strictly to window 2 `[10..17)`
        // and overlaps NOTHING in windows 0,1,3,4,5,6!) at y in 18..22, x in 36..42.
        let mut active = vec![false; f_lat * h_lat * w_lat];
        for f in 12..15 {
            for y in 18..22 {
                for x in 36..42 {
                    active[(f * h_lat + y) * w_lat + x] = true;
                }
            }
        }
        let plan = plan_h3_vae_roi_decode(
            &active,
            f_lat,
            h_lat,
            w_lat,
            &temporal,
            TILE_SIZE,
            MIN_OVERLAP,
            SPATIAL_RATIO,
            &cfg,
        )
        .unwrap();
        assert_eq!(plan.total_vae_chunks, 7);
        assert_eq!(plan.skipped_vae_chunks, 6, "only window 2 `[10..17)` should decode");
        assert_eq!(plan.active_windows, vec![false, false, true, false, false, false, false]);
        assert!(plan.window_tiles.is_some());
        assert!(plan.roi_vae_bbox_area_fraction < 0.15);
        assert!(
            plan.roi_vae_tiles_per_chunk <= 4,
            "small patch should decode <= 4/28 canonical tiles, got {}",
            plan.roi_vae_tiles_per_chunk
        );

        // Case 2: Wide full-frame edit covering >= 85% of tiles across all windows -> auto-bypasses to full-frame!
        let mut wide = vec![false; f_lat * h_lat * w_lat];
        for f in 0..f_lat {
            for y in 4..44 {
                for x in 6..78 {
                    wide[(f * h_lat + y) * w_lat + x] = true;
                }
            }
        }
        let wide_plan = plan_h3_vae_roi_decode(
            &wide,
            f_lat,
            h_lat,
            w_lat,
            &temporal,
            TILE_SIZE,
            MIN_OVERLAP,
            SPATIAL_RATIO,
            &cfg,
        )
        .unwrap();
        assert!(wide_plan.window_tiles.is_none(), "wide >= 85% edit must auto-bypass to full-frame");
        assert_eq!(wide_plan.roi_vae_bbox_area_fraction, 1.0);
        assert_eq!(wide_plan.roi_vae_tiles_per_chunk, wide_plan.full_vae_tiles_per_chunk);
    }
}
