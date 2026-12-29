//! Final-latent 3D `M_dit(t, y, x)` (`z_gen` vs `z_src` at `sigma = 0.0`) anti-flicker gate and
//! temporal chunk-skip / spatial ROI-bbox H3 3D VAE decode planner (`cr-768` v2).
//!
//! Zero KV cache, zero changes to the DiT denoising loop, and ~0 GB extra RAM:
//! - Compares clean denoised target video latents `z_gen` against untouched encoded source-plate
//!   latents `z_src` directly in `[1, C, F_lat, H_lat, W_lat]` NCTHW planar order at `sigma = 0.0`.
//! - Applies per-frame 25%-trimmed interquartile mean (IQM) DC centering, clip/per-frame global
//!   mean-shift guards, 4-quadrant (2×2) directional side-lighting IQM guards, 3×3 spatial
//!   despeckle (with temporal persistence), per-frame 8-connected hysteresis, 3-frame temporal
//!   union (`t-1, t, t+1`), and 1-cell spatial halo.
//! - Plans zero-seam temporal chunk skip (skipping any 7-latent H3 VAE temporal window where
//!   `M_dit == 0` across all frames of that window) and spatial ROI-bbox decode (padding
//!   `bbox(M_dit)` by `>= 6` latent cells = `>= 96 px`, snapped to H3's `256×256` ViT tile minimum
//!   and `16 px` stride, auto-bypassing to full-frame whenever padded ROI covers `>= 70%` area or
//!   saves zero tiles).

use std::collections::VecDeque;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen_media::tiling::{CausalTemporalDecodePlan, Rgb8FrameChunk, TileGridPlan};

use crate::{MinimaxH3Error, Result};

/// Calibrated on live RTX 5090 `sigma = 0` clean-latent edits (`cr-766`).
pub const DEFAULT_LATENT_CELL_ENERGY_THRESHOLD: f32 = 0.70;
pub const DEFAULT_LATENT_SUBTLE_ENERGY_THRESHOLD: f32 = 0.25;
pub const DEFAULT_LATENT_BG_CORE_MARGIN: f32 = 0.35;
pub const DEFAULT_LATENT_BG_SUBTLE_MARGIN: f32 = 0.22;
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

/// Minimum spatial ROI halo in latent cells (`6 * 16 = 96 px`) so `M_dit`, smoothstep feathering,
/// and `video_composite`'s annular Lab boundary color-matching ring all stay strictly inside the
/// decoded ROI with zero tile-border or H.264 4:2:0 edge bleed.
pub const DEFAULT_VAE_ROI_MIN_HALO_CELLS: usize = 6;
/// Fractional ROI halo relative to longest latent side (`6%` -> `6` cells @ 720p, `8` cells @ 1080p).
pub const DEFAULT_VAE_ROI_HALO_FRACTION: f64 = 0.06;
/// Maximum padded ROI area fraction before auto-bypassing spatial ROI decode to full-frame (`0.70`).
pub const DEFAULT_VAE_ROI_MAX_AREA_FRACTION: f64 = 0.70;

/// Tunable thresholds for clean `sigma = 0` final-latent 3D `M_dit(t, y, x)` analysis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H3LatentSnapbackConfig {
    pub cell_energy_threshold: f32,
    pub subtle_cell_energy_threshold: f32,
    pub bg_core_margin: f32,
    pub bg_subtle_margin: f32,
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

/// Derived temporal chunk-skip and spatial ROI-bbox plan for H3 3D ViT VAE decode.
#[derive(Debug, Clone, PartialEq)]
pub struct H3VaeRoiDecodePlan {
    /// Per-temporal-window active flags (`len == temporal.windows.len()`; `false` = skip decode).
    pub active_windows: Vec<bool>,
    pub total_vae_chunks: usize,
    pub skipped_vae_chunks: usize,
    /// Optional spatial ROI `[y0, y1, x0, x1]` in latent coordinates; `None` = full-frame decode.
    pub spatial_roi_lat: Option<[usize; 4]>,
    pub roi_vae_bbox_area_fraction: f64,
    pub full_vae_tiles_per_chunk: usize,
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

fn median_f32(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut tmp = vals.to_vec();
    let mid = tmp.len() / 2;
    let (_, nth, _) = tmp.select_nth_unstable_by(mid, f32::total_cmp);
    *nth
}

/// 3×3 spatial despeckle with 1-frame temporal persistence: retains any cell with `>= 1` active
/// 8-neighbor in the same frame OR active at `(t - 1, y, x)` / `(t + 1, y, x)`.
fn despeckle_3d(raw: &[bool], f_lat: usize, h: usize, w: usize) -> (Vec<bool>, usize) {
    let hw = h * w;
    let mut out = vec![false; f_lat * hw];
    let mut kept = 0usize;
    for f in 0..f_lat {
        let f_off = f * hw;
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let local = y * w + x;
                let idx = f_off + local;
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
                if !supported
                    && ((f > 0 && raw[(f - 1) * hw + local])
                        || (f + 1 < f_lat && raw[(f + 1) * hw + local]))
                {
                    supported = true;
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

/// Temporal union across `[t - radius ..= t + radius]` (default radius 1 -> `t-1, t, t+1`).
fn dilate_temporal_3d(src: &[bool], f_lat: usize, h: usize, w: usize, radius: usize) -> Vec<bool> {
    if radius == 0 || f_lat <= 1 {
        return src.to_vec();
    }
    let hw = h * w;
    let mut out = vec![false; f_lat * hw];
    for f in 0..f_lat {
        let lo = f.saturating_sub(radius);
        let hi = (f + radius).min(f_lat - 1);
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
    // per-cell energy) so localized high-contrast edits/flashes (`<= 25%` area) cannot trip
    // `GlobalMeanShift` while global relights (`> 50%` area) retain full sensitivity.
    let mut sum_sq = vec![0.0_f32; total_cells];
    let mut diff_scratch = vec![0.0_f32; frame_cells];
    let mut frame_shift_sq = vec![0.0_f64; f_lat];
    let mut max_channel_mean_shift = 0.0_f32;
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
            max_channel_mean_shift = max_channel_mean_shift.max(dm.abs() as f32);
            let acc = &mut sum_sq[f_off..f_off + frame_cells];
            for i in 0..frame_cells {
                let d = (out_f[i] - src_f[i] - dc_bias) * inv_s;
                acc[i] += d * d;
            }
        }
    }
    let global_mean_shift = frame_shift_sq
        .iter()
        .map(|&sq| (sq / channels as f64).sqrt() as f32)
        .fold(0.0_f32, f32::max);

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

    let bg_floor = p50_energy.min(cfg.max_inactive_mean_energy);
    let eff_core_thr = cfg.cell_energy_threshold.max(bg_floor + cfg.bg_core_margin);
    let eff_subtle_thr = cfg
        .subtle_cell_energy_threshold
        .max(bg_floor + cfg.bg_subtle_margin)
        .min(eff_core_thr);

    let mut raw_active = vec![false; total_cells];
    let mut raw_active_count = 0usize;
    let mut base_core_count = 0usize;
    for (i, &e) in energy.iter().enumerate() {
        if e > cfg.cell_energy_threshold {
            base_core_count += 1;
        }
        if e > eff_core_thr {
            raw_active[i] = true;
            raw_active_count += 1;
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

    // 3×3 spatial despeckle + per-frame 8-connected hysteresis + 3-frame temporal union + 1-cell halo.
    let (despeckled, despeckled_count) = despeckle_3d(&raw_active, f_lat, h_lat, w_lat);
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

    let mut hyst = vec![false; total_cells];
    for f in 0..f_lat {
        let f_off = f * frame_cells;
        let frame_h = hysteresis_2d(
            &despeckled[f_off..f_off + frame_cells],
            &energy[f_off..f_off + frame_cells],
            h_lat,
            w_lat,
            eff_subtle_thr,
        );
        hyst[f_off..f_off + frame_cells].copy_from_slice(&frame_h);
    }

    let temporal = dilate_temporal_3d(&hyst, f_lat, h_lat, w_lat, cfg.temporal_halo_frames);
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
    for (idx, &is_act) in active.iter().enumerate() {
        if !is_act {
            let e = energy[idx];
            inactive_count += 1;
            inactive_energy_sum += f64::from(e);
            if e > eff_subtle_thr {
                inactive_subtle += 1;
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

/// Expand `[lo..hi)` symmetrically inside `[0..limit]` to span at least `min_len` latent cells so
/// every H3 ViT decoder spatial tile keeps the canonical `256×256` (`16×16` latent) tile shape.
fn expand_axis_to_min_len(lo: usize, hi: usize, min_len: usize, limit: usize) -> (usize, usize) {
    let target = min_len.min(limit);
    let cur = hi.saturating_sub(lo);
    if cur >= target {
        return (lo.min(limit), hi.min(limit));
    }
    let need = target - cur;
    let grow_lo = need / 2;
    let grow_hi = need - grow_lo;
    let mut a = lo.saturating_sub(grow_lo);
    let mut b = (hi + grow_hi).min(limit);
    if b - a < target {
        if a == 0 {
            b = target.min(limit);
        } else {
            a = b.saturating_sub(target);
        }
    }
    (a, b)
}

fn tile_count_for_latent_dims(
    h_lat: usize,
    w_lat: usize,
    tile_size_px: usize,
    min_overlap_px: usize,
    spatial_ratio: usize,
) -> Result<usize> {
    let pix_h = h_lat.saturating_mul(spatial_ratio);
    let pix_w = w_lat.saturating_mul(spatial_ratio);
    if pix_h <= tile_size_px && pix_w <= tile_size_px {
        return Ok(1);
    }
    Ok(TileGridPlan::build(pix_h, pix_w, tile_size_px, min_overlap_px, spatial_ratio)?.num_tiles())
}

/// Plan temporal chunk-skip and spatial ROI-bbox H3 3D ViT VAE decode from `M_dit(t, y, x)`.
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
    let full_tiles =
        tile_count_for_latent_dims(h_lat, w_lat, tile_size_px, min_overlap_px, spatial_ratio)?;

    let frame_has_active: Vec<bool> = (0..f_lat)
        .map(|f| active_3d[f * frame_cells..(f + 1) * frame_cells].iter().any(|&v| v))
        .collect();

    let total_vae_chunks = temporal.windows.len();
    let active_windows: Vec<bool> = temporal
        .windows
        .iter()
        .map(|win| {
            let lo = win.latent_start.min(f_lat - 1);
            let hi = win.latent_end.min(f_lat).max(lo + 1);
            (lo..hi).any(|t| frame_has_active[t])
        })
        .collect();
    let skipped_vae_chunks = active_windows.iter().filter(|&&a| !a).count();

    // Compute clip-wide tight spatial bounding box across all active latent frames.
    let (mut min_y, mut max_y, mut min_x, mut max_x) = (h_lat, 0usize, w_lat, 0usize);
    for (f, &has_active) in frame_has_active.iter().enumerate() {
        if !has_active {
            continue;
        }
        let base = f * frame_cells;
        for y in 0..h_lat {
            let row = base + y * w_lat;
            for x in 0..w_lat {
                if active_3d[row + x] {
                    min_y = min_y.min(y);
                    max_y = max_y.max(y + 1);
                    min_x = min_x.min(x);
                    max_x = max_x.max(x + 1);
                }
            }
        }
    }

    if min_y >= max_y || min_x >= max_x {
        return Ok(H3VaeRoiDecodePlan {
            active_windows,
            total_vae_chunks,
            skipped_vae_chunks,
            spatial_roi_lat: None,
            roi_vae_bbox_area_fraction: 0.0,
            full_vae_tiles_per_chunk: full_tiles,
            roi_vae_tiles_per_chunk: 0,
        });
    }

    let halo_lat = ((cfg.roi_halo_fraction * h_lat.max(w_lat) as f64).ceil() as usize)
        .max(cfg.roi_min_halo_cells);
    let min_tile_lat = tile_size_px.div_ceil(spatial_ratio.max(1));
    let (ry0, ry1) = expand_axis_to_min_len(
        min_y.saturating_sub(halo_lat),
        (max_y + halo_lat).min(h_lat),
        min_tile_lat,
        h_lat,
    );
    let (rx0, rx1) = expand_axis_to_min_len(
        min_x.saturating_sub(halo_lat),
        (max_x + halo_lat).min(w_lat),
        min_tile_lat,
        w_lat,
    );
    let roi_h_lat = ry1 - ry0;
    let roi_w_lat = rx1 - rx0;
    let area_frac = (roi_h_lat * roi_w_lat) as f64 / frame_cells as f64;
    let roi_tiles = tile_count_for_latent_dims(
        roi_h_lat,
        roi_w_lat,
        tile_size_px,
        min_overlap_px,
        spatial_ratio,
    )?;

    if area_frac < cfg.roi_max_area_fraction && roi_tiles < full_tiles {
        Ok(H3VaeRoiDecodePlan {
            active_windows,
            total_vae_chunks,
            skipped_vae_chunks,
            spatial_roi_lat: Some([ry0, ry1, rx0, rx1]),
            roi_vae_bbox_area_fraction: area_frac,
            full_vae_tiles_per_chunk: full_tiles,
            roi_vae_tiles_per_chunk: roi_tiles,
        })
    } else {
        Ok(H3VaeRoiDecodePlan {
            active_windows,
            total_vae_chunks,
            skipped_vae_chunks,
            spatial_roi_lat: None,
            roi_vae_bbox_area_fraction: 1.0,
            full_vae_tiles_per_chunk: full_tiles,
            roi_vae_tiles_per_chunk: full_tiles,
        })
    }
}

/// Extract spatial ROI `[ry0..ry1, rx0..rx1]` from planar `[1, C, F_lat, H_lat, W_lat]` `f32` latents.
pub fn crop_ncthw_spatial_roi_f32(
    ncthw: &[f32],
    shape: [usize; 5],
    roi: [usize; 4],
) -> Result<(Vec<f32>, [usize; 5])> {
    let [batch, channels, f_lat, h_lat, w_lat] = shape;
    let [ry0, ry1, rx0, rx1] = roi;
    if batch != 1 || ry0 >= ry1 || ry1 > h_lat || rx0 >= rx1 || rx1 > w_lat {
        return Err(MinimaxH3Error::Geometry(format!(
            "invalid spatial ROI {roi:?} for shape {shape:?}"
        )));
    }
    let expected = channels
        .checked_mul(f_lat)
        .and_then(|v| v.checked_mul(h_lat))
        .and_then(|v| v.checked_mul(w_lat))
        .ok_or_else(|| MinimaxH3Error::Geometry(format!("latent shape overflow: {shape:?}")))?;
    if ncthw.len() != expected {
        return Err(MinimaxH3Error::Geometry(format!(
            "crop_ncthw_spatial_roi_f32 len {} != expected {expected} for shape {shape:?}",
            ncthw.len()
        )));
    }
    let roi_h = ry1 - ry0;
    let roi_w = rx1 - rx0;
    let out_shape = [1, channels, f_lat, roi_h, roi_w];
    let mut out = Vec::with_capacity(channels * f_lat * roi_h * roi_w);
    let planes = channels * f_lat;
    let src_plane = h_lat * w_lat;
    for p in 0..planes {
        let base = p * src_plane;
        for y in ry0..ry1 {
            let row = base + y * w_lat;
            out.extend_from_slice(&ncthw[row + rx0..row + rx1]);
        }
    }
    Ok((out, out_shape))
}

/// Blit an ROI-decoded [`Rgb8FrameChunk`] into a full-canvas `(full_h, full_w)` zero-filled chunk
/// at pixel offset `(y0_px, x0_px)`.
pub fn blit_roi_chunk_into_canvas(
    chunk: Rgb8FrameChunk,
    full_h: usize,
    full_w: usize,
    y0_px: usize,
    x0_px: usize,
) -> Result<Rgb8FrameChunk> {
    let y1_px = y0_px
        .checked_add(chunk.height)
        .ok_or_else(|| MinimaxH3Error::Geometry("ROI chunk y offset overflow".into()))?;
    let x1_px = x0_px
        .checked_add(chunk.width)
        .ok_or_else(|| MinimaxH3Error::Geometry("ROI chunk x offset overflow".into()))?;
    if y1_px > full_h || x1_px > full_w {
        return Err(MinimaxH3Error::Geometry(format!(
            "ROI chunk {}x{} at ({x0_px},{y0_px}) exceeds full canvas {full_w}x{full_h}",
            chunk.width, chunk.height
        )));
    }
    let src_row_bytes = chunk
        .width
        .checked_mul(3)
        .ok_or_else(|| MinimaxH3Error::Geometry("ROI chunk row byte size overflow".into()))?;
    let src_frame_bytes = chunk
        .height
        .checked_mul(src_row_bytes)
        .ok_or_else(|| MinimaxH3Error::Geometry("ROI chunk frame byte size overflow".into()))?;
    let expected_src_bytes = chunk
        .num_frames
        .checked_mul(src_frame_bytes)
        .ok_or_else(|| MinimaxH3Error::Geometry("ROI chunk total byte size overflow".into()))?;
    if chunk.data.len() != expected_src_bytes {
        return Err(MinimaxH3Error::Geometry(format!(
            "ROI chunk data len {} != expected {expected_src_bytes} ({}x{}x{}x3)",
            chunk.data.len(),
            chunk.num_frames,
            chunk.height,
            chunk.width
        )));
    }
    let dst_row_bytes = full_w
        .checked_mul(3)
        .ok_or_else(|| MinimaxH3Error::Geometry("full canvas row byte size overflow".into()))?;
    let dst_frame_bytes = full_h
        .checked_mul(dst_row_bytes)
        .ok_or_else(|| MinimaxH3Error::Geometry("full canvas frame byte size overflow".into()))?;
    let total_dst_bytes = chunk
        .num_frames
        .checked_mul(dst_frame_bytes)
        .ok_or_else(|| MinimaxH3Error::Geometry("full canvas total byte size overflow".into()))?;
    let mut out = vec![0u8; total_dst_bytes];
    for f in 0..chunk.num_frames {
        let src_f = &chunk.data[f * src_frame_bytes..(f + 1) * src_frame_bytes];
        let dst_f = &mut out[f * dst_frame_bytes..(f + 1) * dst_frame_bytes];
        for y in 0..chunk.height {
            let dst_off = (y0_px + y) * dst_row_bytes + x0_px * 3;
            let src_off = y * src_row_bytes;
            dst_f[dst_off..dst_off + src_row_bytes]
                .copy_from_slice(&src_f[src_off..src_off + src_row_bytes]);
        }
    }
    Ok(Rgb8FrameChunk {
        num_frames: chunk.num_frames,
        height: full_h,
        width: full_w,
        data: out,
    })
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

    #[test]
    fn clean_localized_edit_despeckles_hysteresis_and_applies_3_frame_temporal_union() {
        let shape = [1, 8, 6, 16, 20];
        let [_, c, f_lat, h, w] = shape;
        let z_src = make_base_latent(shape);
        let mut z_gen = z_src.clone();

        // Strong localized edit ONLY on frames f=2,3 at y in 6..9, x in 10..13, plus attached
        // subtle shadow cell at (y=6, x=13) and ONE isolated single-cell speck at (f=0, y=1, x=1).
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
            // Isolated 1-cell noise outlier at (f=0, y=1, x=1): must be removed by 3×3 despeckle!
            z_gen[(((ci * f_lat) * h + 1) * w) + 1] += 2.0;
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

        // Despeckled outlier at (f=0, y=1, x=1) is strictly inactive.
        assert!(!at(0, 1, 1), "isolated single-cell speck must be despeckled");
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
        // 16×16 latent grid (256 cells; each quadrant = 64 cells = 25% of frame).
        // Rule-of-thirds localized edit occupying 6×7 = 42 cells (16.4% of whole frame, 65.6% of
        // bottom-left quadrant) with a coherent +1.5 shift across all channels (+3.2 on channel 0)
        // AND a strong 1-frame high-contrast flash (+4.0 across all channels, +6.5 on channel 0)
        // on frame f=2. Untrimmed arithmetic mean or unmasked quadrant IQM would both false-bypass;
        // 25%-trimmed IQM + inactive-cell `!active_3d` quadrant guard (with >=8 inactive cells
        // remaining inside the edited BL quadrant itself) must keep gating active!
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
    fn crop_and_blit_reject_mismatched_slice_lengths() {
        let shape = [1, 2, 2, 4, 4];
        let short_latent = vec![0.0_f32; 10];
        assert!(crop_ncthw_spatial_roi_f32(&short_latent, shape, [0, 2, 0, 2]).is_err());

        let bad_chunk = Rgb8FrameChunk {
            num_frames: 2,
            height: 4,
            width: 4,
            data: vec![0u8; 10],
        };
        assert!(blit_roi_chunk_into_canvas(bad_chunk, 8, 8, 0, 0).is_err());
    }

    #[test]
    fn temporal_chunk_skip_and_spatial_roi_bbox_alignment_and_70pct_fallback() {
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
        let roi = plan.spatial_roi_lat.expect("small edit should enable spatial ROI-bbox decode");
        // Verify >= 6 latent cells (96 px) halo AND >= 16 latent cells (256 px) minimum tile size!
        assert!(roi[0] <= 18 - 6 && roi[1] >= 22 + 6);
        assert!(roi[2] <= 36 - 6 && roi[3] >= 42 + 6);
        assert!(roi[1] - roi[0] >= 16 && roi[3] - roi[2] >= 16);
        assert!(plan.roi_vae_bbox_area_fraction < 0.70);
        assert!(
            plan.roi_vae_tiles_per_chunk < plan.full_vae_tiles_per_chunk,
            "ROI tiles {} must be strictly fewer than full tiles {}",
            plan.roi_vae_tiles_per_chunk,
            plan.full_vae_tiles_per_chunk
        );

        // Case 2: Wide edit covering >= 70% after halo -> auto-bypasses spatial ROI to full-frame!
        let mut wide = vec![false; f_lat * h_lat * w_lat];
        for y in 6..42 {
            for x in 10..74 {
                wide[(12 * h_lat + y) * w_lat + x] = true;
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
        assert!(wide_plan.spatial_roi_lat.is_none(), "wide >= 70% bbox must auto-bypass to full-frame");
        assert_eq!(wide_plan.roi_vae_bbox_area_fraction, 1.0);
        assert_eq!(wide_plan.roi_vae_tiles_per_chunk, wide_plan.full_vae_tiles_per_chunk);
    }
}
