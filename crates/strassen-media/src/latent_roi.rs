//! Latent-space outer-ROI gating for Image & Video Pixel-Snapback (`cr-766`).
//!
//! Uses the DiT/VAE latent space (`z_out - z_src` or DiT Q-Pruning `M_dit` active token grids) to
//! emit a conservative coarse spatial gate [`LatentRoiGate`]:
//! - Everywhere strictly outside the projected dilated gate (`halo_px` receptive-field + shadow
//!   padding around active cells), Pixel-Snapback guarantees `α ≡ 0.0` (direct native source
//!   `memcpy` with zero RGB/Lab drift speckles and zero wasted per-pixel blending).
//! - Everywhere inside the projected dilated gate, Pixel-Snapback runs its exact sub-pixel
//!   CIE76 Lab ΔE + L2 EDT smoothstep feathering + boundary-ring CIE-Lab shade matching so edit
//!   transitions follow exact sub-pixel hair/clothing contours, never blocky latent patches.
//! - When global changes are detected (global RMS or single-channel DC shift, elevated background
//!   noise floor `p50`, inactive background energy, or dilated active ratio > `0.65`), sets
//!   `global_bypass = true` so global relights and style transfers bypass immediately without
//!   clipping or wasted pixel diffing.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::{MediaError, Result};

/// Default receptive-field + shadow dilation halo (in output pixels) for 8× spatial-stride VAEs
/// (e.g. Ideogram 4.6 raw `[1, 32, H/8, W/8]` latents).
pub const DEFAULT_LATENT_ROI_HALO_PX_8X: usize = 64;
/// Default receptive-field + shadow dilation halo (in output pixels) for 16× spatial-stride VAEs
/// and 2×2-packed DiT token grids (MiniMax-H3, P-H3, Qwen-Image 2.1, FLUX.3 Klein).
pub const DEFAULT_LATENT_ROI_HALO_PX_16X: usize = 96;

/// Default minimum DC-centered normalized RMS L2 per-latent-cell diff threshold (`0.70`) for
/// strong active cores (calibrated on live RTX 5090 4 MP runs alongside `cr-744`).
pub const DEFAULT_LATENT_ROI_CELL_ENERGY_THRESHOLD: f32 = 0.70;
/// Default minimum lower hysteresis & subtle-drift per-cell energy threshold (`0.25`).
pub const DEFAULT_LATENT_ROI_SUBTLE_ENERGY_THRESHOLD: f32 = 0.25;
/// Default additive margin above median background noise floor (`p50`) for strong active cores.
pub const DEFAULT_LATENT_ROI_BG_CORE_MARGIN: f32 = 0.35;
/// Default additive margin above median background noise floor (`p50`) for cast-shadow hysteresis
/// expansion and inactive background checks.
pub const DEFAULT_LATENT_ROI_BG_SUBTLE_MARGIN: f32 = 0.22;
/// Default maximum RMS channel mean shift before triggering `global_bypass` (`0.70`).
/// Calibrated on live RTX 5090 4 MP edits: distilled localized edits exhibit `~0.35–0.45`
/// intrinsic latent mean drift while global relights measure `1.14–1.35`.
pub const DEFAULT_LATENT_ROI_MAX_GLOBAL_MEAN_SHIFT: f32 = 0.70;
/// Default maximum single-channel normalized mean shift before triggering `global_bypass` (`1.60`),
/// preventing `1/sqrt(C)` RMS dilution of 1–2 channel exposure/tint shifts on 24/32/128-ch latents.
pub const DEFAULT_LATENT_ROI_MAX_CHANNEL_MEAN_SHIFT: f32 = 1.60;
/// Default maximum DC-centered median / inactive-cell mean energy before triggering `global_bypass`
/// (`0.65`). Distilled localized runs measure `p50 ≈ 0.50` while global relights measure `≈ 1.09`.
pub const DEFAULT_LATENT_ROI_MAX_INACTIVE_MEAN_ENERGY: f32 = 0.65;
/// Default maximum fraction of inactive (`!dilated`) cells exceeding the effective subtle
/// threshold before triggering `global_bypass` (`0.25`).
pub const DEFAULT_LATENT_ROI_MAX_INACTIVE_SUBTLE_FRACTION: f64 = 0.25;
/// Default maximum undilated active cell fraction before triggering `global_bypass` (`0.50`).
pub const DEFAULT_LATENT_ROI_MAX_ACTIVE_CELL_FRACTION: f64 = 0.50;
/// Default maximum dilated active fraction before triggering `global_bypass` (`0.65`).
pub const DEFAULT_LATENT_ROI_MAX_DILATED_ACTIVE_FRACTION: f64 = 0.65;
/// Default max cell energy below which `0` active cells counts as exact latent identity.
pub const DEFAULT_LATENT_ROI_IDENTITY_ENERGY_EPSILON: f32 = 1e-4;

/// Recommended output-pixel halo padding for a given VAE / packed-token spatial stride (`8` vs `16`).
#[inline]
pub const fn latent_roi_halo_px_for_stride(spatial_stride: usize) -> usize {
    if spatial_stride <= 8 {
        DEFAULT_LATENT_ROI_HALO_PX_8X
    } else {
        DEFAULT_LATENT_ROI_HALO_PX_16X
    }
}

/// Diagnostic reason why [`LatentRoiGate`] triggered `global_bypass = true`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LatentRoiBypassReason {
    /// Global RMS or per-channel max mean shifted beyond threshold (relight / color grade).
    GlobalMeanShift,
    /// Undilated raw or hysteresis-expanded active cell fraction exceeded `max_active_cell_fraction`.
    ActiveCellFractionExceeded,
    /// Dilated active region fraction exceeded `max_dilated_active_fraction`.
    DilatedActiveFractionExceeded,
    /// DC-centered median or inactive-cell background energy exceeded safe threshold.
    BackgroundEnergyExceeded,
}

impl LatentRoiBypassReason {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GlobalMeanShift => "global_mean_shift",
            Self::ActiveCellFractionExceeded => "active_cell_fraction_exceeded",
            Self::DilatedActiveFractionExceeded => "dilated_active_fraction_exceeded",
            Self::BackgroundEnergyExceeded => "background_energy_exceeded",
        }
    }
}

/// Calibrated thresholds for [`LatentRoiGate::from_latent_diff`] and
/// [`LatentRoiGate::from_latent_diff_hwc`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LatentRoiGateConfig {
    pub cell_energy_threshold: f32,
    pub subtle_cell_energy_threshold: f32,
    pub bg_core_margin: f32,
    pub bg_subtle_margin: f32,
    pub max_global_mean_shift: f32,
    pub max_channel_mean_shift: f32,
    pub max_inactive_mean_energy: f32,
    pub max_inactive_subtle_fraction: f64,
    pub max_active_cell_fraction: f64,
    pub max_dilated_active_fraction: f64,
    pub identity_energy_epsilon: f32,
    /// Nominal output pixels per latent cell (`8` for 8× VAEs, `16` for 16× VAEs / 2×2-packed
    /// DiT token grids), used to convert `halo_px` to latent cells for the dilated-fraction and
    /// inactive-background guards.
    pub spatial_ratio: usize,
}

impl Default for LatentRoiGateConfig {
    fn default() -> Self {
        Self::for_vae_stride(16)
    }
}

impl LatentRoiGateConfig {
    /// Build a calibrated config for a given nominal spatial stride (`8` or `16` pixels/cell).
    pub const fn for_vae_stride(spatial_ratio: usize) -> Self {
        Self {
            cell_energy_threshold: DEFAULT_LATENT_ROI_CELL_ENERGY_THRESHOLD,
            subtle_cell_energy_threshold: DEFAULT_LATENT_ROI_SUBTLE_ENERGY_THRESHOLD,
            bg_core_margin: DEFAULT_LATENT_ROI_BG_CORE_MARGIN,
            bg_subtle_margin: DEFAULT_LATENT_ROI_BG_SUBTLE_MARGIN,
            max_global_mean_shift: DEFAULT_LATENT_ROI_MAX_GLOBAL_MEAN_SHIFT,
            max_channel_mean_shift: DEFAULT_LATENT_ROI_MAX_CHANNEL_MEAN_SHIFT,
            max_inactive_mean_energy: DEFAULT_LATENT_ROI_MAX_INACTIVE_MEAN_ENERGY,
            max_inactive_subtle_fraction: DEFAULT_LATENT_ROI_MAX_INACTIVE_SUBTLE_FRACTION,
            max_active_cell_fraction: DEFAULT_LATENT_ROI_MAX_ACTIVE_CELL_FRACTION,
            max_dilated_active_fraction: DEFAULT_LATENT_ROI_MAX_DILATED_ACTIVE_FRACTION,
            identity_energy_epsilon: DEFAULT_LATENT_ROI_IDENTITY_ENERGY_EPSILON,
            spatial_ratio: if spatial_ratio == 0 { 1 } else { spatial_ratio },
        }
    }

    fn validate(&self) -> Result<()> {
        if self.spatial_ratio == 0
            || !self.cell_energy_threshold.is_finite()
            || self.cell_energy_threshold <= 0.0
            || !self.subtle_cell_energy_threshold.is_finite()
            || self.subtle_cell_energy_threshold <= 0.0
            || self.subtle_cell_energy_threshold > self.cell_energy_threshold
            || !self.bg_core_margin.is_finite()
            || self.bg_core_margin < 0.0
            || !self.bg_subtle_margin.is_finite()
            || self.bg_subtle_margin < 0.0
            || self.bg_subtle_margin > self.bg_core_margin
            || !self.max_global_mean_shift.is_finite()
            || self.max_global_mean_shift <= 0.0
            || !self.max_channel_mean_shift.is_finite()
            || self.max_channel_mean_shift <= 0.0
            || !self.max_inactive_mean_energy.is_finite()
            || self.max_inactive_mean_energy <= 0.0
            || !self.max_inactive_subtle_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.max_inactive_subtle_fraction)
            || !self.max_active_cell_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.max_active_cell_fraction)
            || !self.max_dilated_active_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.max_dilated_active_fraction)
            || !self.identity_energy_epsilon.is_finite()
            || self.identity_energy_epsilon < 0.0
        {
            return Err(MediaError::Config(
                "invalid LatentRoiGateConfig thresholds".into(),
            ));
        }
        Ok(())
    }
}

/// Coarse latent-space outer ROI gate (`M_dit` or `z_out - z_src`) guiding Image & Video
/// Pixel-Snapback (`cr-766`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatentRoiGate {
    /// Coarse latent grid dimensions (e.g. `H/8 × W/8` or `H/16 × W/16`).
    pub grid_h: usize,
    pub grid_w: usize,
    /// Per-cell boolean active mask (`grid_h * grid_w`, row-major): `false` = guaranteed untouched (`α ≡ 0`).
    pub active: Vec<bool>,
    /// Receptive-field + shadow dilation padding in output pixels applied around active cells when
    /// projecting to pixel space.
    pub halo_px: usize,
    /// True if global change was detected (`global_mean_shift`, elevated background energy, or
    /// active ratio > bypass threshold) — callers treat as full-frame / bypass!
    pub global_bypass: bool,
    /// Diagnostic reason when `global_bypass == true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bypass_reason: Option<LatentRoiBypassReason>,
    /// Fraction of coarse latent cells active (`0.0..=1.0`, or `1.0` when `global_bypass`).
    pub active_fraction: f32,
}

/// Precomputed `O(1)` pixel-space projection of a [`LatentRoiGate`] onto a target `(width, height)`
/// pixel or measurement grid, including exact conservative `halo_px` dilation, active bounding box,
/// and per-row empty-row skip flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PixelRoiProjection {
    width: usize,
    height: usize,
    grid_w: usize,
    grid_h: usize,
    dilated_cells: Vec<bool>,
    row_active: Vec<bool>,
    x_to_gx: Vec<usize>,
    y_to_gy: Vec<usize>,
    bbox: Option<(usize, usize, usize, usize)>,
    all_active: bool,
}

impl PixelRoiProjection {
    /// Tight half-open active pixel bounding box `(x0, y0, x1, y1)` covering every pixel where
    /// [`Self::contains_pixel`] can return `true`, or `None` when the entire image is untouched.
    #[inline]
    pub fn bbox(&self) -> Option<(usize, usize, usize, usize)> {
        self.bbox
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bbox.is_none()
    }

    #[inline]
    pub fn is_all_active(&self) -> bool {
        self.all_active
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    /// `O(1)` check for whether row `y` contains any active pixel (when `false`, the entire row is
    /// guaranteed `α ≡ 0` and can be `memcpy`'d verbatim from native source).
    #[inline]
    pub fn row_is_active(&self, y: usize) -> bool {
        if self.all_active {
            return y < self.height;
        }
        self.y_to_gy
            .get(y)
            .and_then(|&gy| self.row_active.get(gy))
            .copied()
            .unwrap_or(false)
    }

    /// `O(1)` check for whether pixel `(x, y)` lies inside the projected dilated ROI gate.
    #[inline]
    pub fn contains_pixel(&self, x: usize, y: usize) -> bool {
        if self.all_active {
            return x < self.width && y < self.height;
        }
        let Some(&gy) = self.y_to_gy.get(y) else {
            return false;
        };
        let Some(&gx) = self.x_to_gx.get(x) else {
            return false;
        };
        self.dilated_cells[gy * self.grid_w + gx]
    }

    /// Materialize a flat row-major `width * height` boolean pixel mask.
    pub fn expand_to_pixel_mask(&self) -> Vec<bool> {
        let hw = self.width * self.height;
        if self.all_active {
            return vec![true; hw];
        }
        let mut mask = vec![false; hw];
        if self.bbox.is_none() {
            return mask;
        }
        for y in 0..self.height {
            let gy = self.y_to_gy[y];
            if !self.row_active[gy] {
                continue;
            }
            let cell_row = &self.dilated_cells[gy * self.grid_w..(gy + 1) * self.grid_w];
            let dst_row = &mut mask[y * self.width..(y + 1) * self.width];
            for (dst, &gx) in dst_row.iter_mut().zip(self.x_to_gx.iter()) {
                *dst = cell_row[gx];
            }
        }
        mask
    }
}

#[derive(Clone, Copy)]
enum LatentOrder {
    /// Planar `[C, H_l, W_l]` (also `[1, C, H_l, W_l]` and `[1, C, 1, H_l, W_l]`).
    Chw,
    /// Interleaved `[H_l, W_l, C]` (e.g. `[1, H_l * W_l, C]` or `[H_l * W_l, C]` DiT tokens).
    Hwc,
}

impl LatentRoiGate {
    /// Validate grid dimensions against `active.len()`.
    pub fn validate(&self) -> Result<()> {
        let expected = self
            .grid_h
            .checked_mul(self.grid_w)
            .ok_or_else(|| MediaError::Geometry("LatentRoiGate grid size overflow".into()))?;
        if self.grid_h == 0 || self.grid_w == 0 || self.active.len() != expected {
            return Err(MediaError::Config(format!(
                "invalid LatentRoiGate {}x{}: active len {} != {expected}",
                self.grid_h,
                self.grid_w,
                self.active.len()
            )));
        }
        Ok(())
    }

    /// Returns `true` when every cell is active (or `global_bypass` is set).
    #[inline]
    pub fn is_all_active(&self) -> bool {
        self.global_bypass || self.active.iter().all(|&v| v)
    }

    /// Returns `true` when no cell is active and `global_bypass == false` (exact latent identity).
    #[inline]
    pub fn is_empty(&self) -> bool {
        !self.global_bypass && self.active.iter().all(|&v| !v)
    }

    /// Direct zero-cost constructor for models running DiT Q-Pruning (`RegionE` `M_dit`) that
    /// already possess the exact boolean active token grid (`grid_h * grid_w`, row-major).
    ///
    /// Automatically sets `global_bypass = true` when the active token ratio exceeds
    /// [`DEFAULT_LATENT_ROI_MAX_DILATED_ACTIVE_FRACTION`] (`0.65`).
    pub fn from_active_tokens(
        grid_h: usize,
        grid_w: usize,
        active: Vec<bool>,
        halo_px: usize,
    ) -> Result<Self> {
        Self::from_active_tokens_with_bypass_threshold(
            grid_h,
            grid_w,
            active,
            halo_px,
            DEFAULT_LATENT_ROI_MAX_DILATED_ACTIVE_FRACTION,
        )
    }

    /// Like [`Self::from_active_tokens`] with an explicit global-bypass active-fraction threshold
    /// in `[0.0, 1.0]` (pass `1.0` to never trigger automatic fraction bypass).
    pub fn from_active_tokens_with_bypass_threshold(
        grid_h: usize,
        grid_w: usize,
        active: Vec<bool>,
        halo_px: usize,
        max_active_fraction: f64,
    ) -> Result<Self> {
        if !max_active_fraction.is_finite() || !(0.0..=1.0).contains(&max_active_fraction) {
            return Err(MediaError::Config(format!(
                "invalid LatentRoiGate max_active_fraction {max_active_fraction}"
            )));
        }
        let total = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| MediaError::Geometry("LatentRoiGate grid size overflow".into()))?;
        if grid_h == 0 || grid_w == 0 || active.len() != total {
            return Err(MediaError::Geometry(format!(
                "LatentRoiGate::from_active_tokens len {} != {grid_h}x{grid_w} ({total})",
                active.len()
            )));
        }
        let active_count = active.iter().filter(|&&a| a).count();
        let frac = active_count as f64 / total as f64;
        if frac > max_active_fraction {
            Ok(Self {
                grid_h,
                grid_w,
                active: vec![true; total],
                halo_px,
                global_bypass: true,
                bypass_reason: Some(LatentRoiBypassReason::DilatedActiveFractionExceeded),
                active_fraction: 1.0,
            })
        } else {
            Ok(Self {
                grid_h,
                grid_w,
                active,
                halo_px,
                global_bypass: false,
                bypass_reason: None,
                active_fraction: frac as f32,
            })
        }
    }

    /// Estimate a [`LatentRoiGate`] directly from planar `[C, grid_h, grid_w]` (`[1, C, H, W]` or
    /// `[1, C, 1, H, W]`) FP32 denoised (`z_out_f32`) and reference (`z_src_f32`) latents right
    /// before VAE decode.
    pub fn from_latent_diff(
        z_out_f32: &[f32],
        z_src_f32: &[f32],
        channels: usize,
        grid_h: usize,
        grid_w: usize,
        halo_px: usize,
        cfg: &LatentRoiGateConfig,
    ) -> Result<Self> {
        Self::from_latent_diff_inner(
            z_out_f32,
            z_src_f32,
            channels,
            grid_h,
            grid_w,
            halo_px,
            cfg,
            LatentOrder::Chw,
        )
    }

    /// Estimate a [`LatentRoiGate`] directly from interleaved `[grid_h, grid_w, C]` (`[1, H*W, C]`
    /// or `[H*W, C]` packed DiT tokens, e.g. Qwen-Image 2.1 and FLUX.3 Klein) FP32 denoised and
    /// reference latents with zero transpose allocation.
    pub fn from_latent_diff_hwc(
        z_out_f32: &[f32],
        z_src_f32: &[f32],
        channels: usize,
        grid_h: usize,
        grid_w: usize,
        halo_px: usize,
        cfg: &LatentRoiGateConfig,
    ) -> Result<Self> {
        Self::from_latent_diff_inner(
            z_out_f32,
            z_src_f32,
            channels,
            grid_h,
            grid_w,
            halo_px,
            cfg,
            LatentOrder::Hwc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_latent_diff_inner(
        z_out_f32: &[f32],
        z_src_f32: &[f32],
        channels: usize,
        grid_h: usize,
        grid_w: usize,
        halo_px: usize,
        cfg: &LatentRoiGateConfig,
        order: LatentOrder,
    ) -> Result<Self> {
        cfg.validate()?;
        if channels == 0 || grid_h == 0 || grid_w == 0 {
            return Err(MediaError::Geometry(format!(
                "LatentRoiGate::from_latent_diff requires non-empty dims, got [{channels}, {grid_h}, {grid_w}]"
            )));
        }
        let total_cells = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| MediaError::Geometry("latent cell count overflow".into()))?;
        let expected = channels
            .checked_mul(total_cells)
            .ok_or_else(|| MediaError::Geometry("latent element count overflow".into()))?;
        if z_out_f32.len() != expected || z_src_f32.len() != expected {
            return Err(MediaError::Geometry(format!(
                "LatentRoiGate::from_latent_diff len mismatch: z_out={}, z_src={}, expected={expected}",
                z_out_f32.len(),
                z_src_f32.len()
            )));
        }

        let make_bypass = |reason: LatentRoiBypassReason| Self {
            grid_h,
            grid_w,
            active: vec![true; total_cells],
            halo_px,
            global_bypass: true,
            bypass_reason: Some(reason),
            active_fraction: 1.0,
        };
        let make_unrestricted = || Self {
            grid_h,
            grid_w,
            active: vec![true; total_cells],
            halo_px,
            global_bypass: false,
            bypass_reason: None,
            active_fraction: 1.0,
        };

        // Pass 1: Finiteness guard + per-channel source mean/variance & output mean (FP64 accum).
        let inv_n = 1.0_f64 / (total_cells as f64);
        let mut mean_src = vec![0.0_f64; channels];
        let mut mean_out = vec![0.0_f64; channels];
        let mut var_src = vec![0.0_f64; channels];

        match order {
            LatentOrder::Chw => {
                for ch in 0..channels {
                    let base = ch * total_cells;
                    let src_c = &z_src_f32[base..base + total_cells];
                    let out_c = &z_out_f32[base..base + total_cells];
                    let (mut sum_s, mut sum_o) = (0.0_f64, 0.0_f64);
                    for (&s, &o) in src_c.iter().zip(out_c.iter()) {
                        if !s.is_finite() || !o.is_finite() {
                            return Ok(make_unrestricted());
                        }
                        sum_s += f64::from(s);
                        sum_o += f64::from(o);
                    }
                    let ms = sum_s * inv_n;
                    mean_src[ch] = ms;
                    mean_out[ch] = sum_o * inv_n;
                    let mut sq = 0.0_f64;
                    for &s in src_c {
                        let d = f64::from(s) - ms;
                        sq += d * d;
                    }
                    var_src[ch] = sq * inv_n;
                }
            }
            LatentOrder::Hwc => {
                let mut sum_s = vec![0.0_f64; channels];
                let mut sum_o = vec![0.0_f64; channels];
                for cell in 0..total_cells {
                    let base = cell * channels;
                    let src_r = &z_src_f32[base..base + channels];
                    let out_r = &z_out_f32[base..base + channels];
                    for ch in 0..channels {
                        let s = src_r[ch];
                        let o = out_r[ch];
                        if !s.is_finite() || !o.is_finite() {
                            return Ok(make_unrestricted());
                        }
                        sum_s[ch] += f64::from(s);
                        sum_o[ch] += f64::from(o);
                    }
                }
                for ch in 0..channels {
                    mean_src[ch] = sum_s[ch] * inv_n;
                    mean_out[ch] = sum_o[ch] * inv_n;
                }
                let mut sq = vec![0.0_f64; channels];
                for cell in 0..total_cells {
                    let base = cell * channels;
                    let src_r = &z_src_f32[base..base + channels];
                    for ch in 0..channels {
                        let d = f64::from(src_r[ch]) - mean_src[ch];
                        sq[ch] += d * d;
                    }
                }
                for ch in 0..channels {
                    var_src[ch] = sq[ch] * inv_n;
                }
            }
        }

        let global_std = (var_src.iter().sum::<f64>() / (channels as f64)).sqrt();
        let mut inv_scale = vec![0.0_f32; channels];
        let mut mean_shift_sq = 0.0_f64;
        let mut max_channel_mean_shift = 0.0_f32;
        for ch in 0..channels {
            let scale = var_src[ch].sqrt().max(global_std * 0.25).max(0.5);
            inv_scale[ch] = (1.0 / scale) as f32;
            let dm = (mean_out[ch] - mean_src[ch]) / scale;
            mean_shift_sq += dm * dm;
            max_channel_mean_shift = max_channel_mean_shift.max(dm.abs() as f32);
        }
        let global_mean_shift = (mean_shift_sq / (channels as f64)).sqrt() as f32;

        if global_mean_shift > cfg.max_global_mean_shift
            || max_channel_mean_shift > cfg.max_channel_mean_shift
        {
            return Ok(make_bypass(LatentRoiBypassReason::GlobalMeanShift));
        }

        // Pass 2: Per-channel 25%-trimmed interquartile mean (IQM) DC-centered normalized RMS L2
        // diff energy + noise-floor-calibrated thresholds.
        let mut sum_sq = vec![0.0_f32; total_cells];
        let mut diff_scratch = vec![0.0_f32; total_cells];
        for ch in 0..channels {
            let inv_s = inv_scale[ch];
            match order {
                LatentOrder::Chw => {
                    let base = ch * total_cells;
                    let src_c = &z_src_f32[base..base + total_cells];
                    let out_c = &z_out_f32[base..base + total_cells];
                    for i in 0..total_cells {
                        diff_scratch[i] = out_c[i] - src_c[i];
                    }
                    let dc_bias = trimmed_mean_f32_in_place(&mut diff_scratch);
                    for i in 0..total_cells {
                        let d = (out_c[i] - src_c[i] - dc_bias) * inv_s;
                        sum_sq[i] += d * d;
                    }
                }
                LatentOrder::Hwc => {
                    for i in 0..total_cells {
                        let idx = i * channels + ch;
                        diff_scratch[i] = z_out_f32[idx] - z_src_f32[idx];
                    }
                    let dc_bias = trimmed_mean_f32_in_place(&mut diff_scratch);
                    for i in 0..total_cells {
                        let idx = i * channels + ch;
                        let d = (z_out_f32[idx] - z_src_f32[idx] - dc_bias) * inv_s;
                        sum_sq[i] += d * d;
                    }
                }
            }
        }
        let inv_c = 1.0_f32 / (channels as f32);
        let mut energy = vec![0.0_f32; total_cells];
        let mut max_cell_energy = 0.0_f32;
        for (i, &sq) in sum_sq.iter().enumerate() {
            let e = (sq * inv_c).sqrt();
            energy[i] = e;
            if e > max_cell_energy {
                max_cell_energy = e;
            }
        }
        let (_, p50_energy, _) = energy_percentiles_f32(&energy);

        let bg_floor = p50_energy.min(cfg.max_inactive_mean_energy);
        let eff_core_threshold = cfg
            .cell_energy_threshold
            .max(bg_floor + cfg.bg_core_margin);
        let eff_subtle_threshold = cfg
            .subtle_cell_energy_threshold
            .max(bg_floor + cfg.bg_subtle_margin)
            .min(eff_core_threshold);

        let mut raw_active = vec![false; total_cells];
        let mut raw_active_cells = 0usize;
        let mut base_core_cells = 0usize;
        for (i, &e) in energy.iter().enumerate() {
            if e > cfg.cell_energy_threshold {
                base_core_cells += 1;
            }
            if e > eff_core_threshold {
                raw_active[i] = true;
                raw_active_cells += 1;
            }
        }

        if p50_energy > cfg.max_inactive_mean_energy {
            let reason =
                if (base_core_cells as f64 / total_cells as f64) > cfg.max_active_cell_fraction {
                    LatentRoiBypassReason::ActiveCellFractionExceeded
                } else {
                    LatentRoiBypassReason::BackgroundEnergyExceeded
                };
            return Ok(make_bypass(reason));
        }
        if (raw_active_cells as f64 / total_cells as f64) > cfg.max_active_cell_fraction {
            return Ok(make_bypass(
                LatentRoiBypassReason::ActiveCellFractionExceeded,
            ));
        }

        if raw_active_cells == 0 {
            if max_cell_energy <= cfg.identity_energy_epsilon
                && global_mean_shift <= cfg.identity_energy_epsilon
            {
                return Ok(Self {
                    grid_h,
                    grid_w,
                    active: vec![false; total_cells],
                    halo_px,
                    global_bypass: false,
                    bypass_reason: None,
                    active_fraction: 0.0,
                });
            }
            // Ultra-subtle edit or sub-threshold tint: fail open so pixel-space Snapback's
            // CIE76 Lab ΔE + relight guard decides freely without clipping anything subtle.
            return Ok(make_unrestricted());
        }

        // Pass 2b: 3×3 isolated-speck despeckle pass — removes 1-cell stochastic VAE encoder
        // posterior outliers (`0` active 8-neighbors) while preserving every contiguous edit of
        // `>= 2` cells (`>= 1` active 8-neighbor).
        let mut despeckled = vec![false; total_cells];
        let mut despeckled_cells = 0usize;
        for y in 0..grid_h {
            let y_lo = y.saturating_sub(1);
            let y_hi = (y + 1).min(grid_h - 1);
            for x in 0..grid_w {
                let idx = y * grid_w + x;
                if !raw_active[idx] {
                    continue;
                }
                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(grid_w - 1);
                let mut has_neighbor = false;
                'nb: for ny in y_lo..=y_hi {
                    let row_off = ny * grid_w;
                    for nx in x_lo..=x_hi {
                        if (ny != y || nx != x) && raw_active[row_off + nx] {
                            has_neighbor = true;
                            break 'nb;
                        }
                    }
                }
                if has_neighbor {
                    despeckled[idx] = true;
                    despeckled_cells += 1;
                }
            }
        }
        if despeckled_cells == 0 {
            return Ok(make_unrestricted());
        }

        // Pass 3a: 8-connected hysteresis expansion from despeckled cores across connected soft
        // cast-shadow / lighting tails above `eff_subtle_threshold`.
        let (hysteresis_active, hysteresis_cells) =
            hysteresis_expand_2d(&despeckled, &energy, grid_h, grid_w, eff_subtle_threshold);
        if (hysteresis_cells as f64 / total_cells as f64) > cfg.max_active_cell_fraction {
            return Ok(make_bypass(
                LatentRoiBypassReason::ActiveCellFractionExceeded,
            ));
        }

        // Pass 3b: Dilate in coarse cell units to enforce inactive-background energy guard and
        // dilated active-fraction global-bypass threshold (`> 0.65`).
        let pad_cells = halo_px.div_ceil(cfg.spatial_ratio.max(1));
        let dilated =
            dilate_bool_mask_2d_xy(&hysteresis_active, grid_h, grid_w, pad_cells, pad_cells);
        let dilated_active_cells = dilated.iter().filter(|&&v| v).count();

        let (mut inactive_count, mut inactive_subtle_count, mut inactive_energy_sum) =
            (0usize, 0usize, 0.0_f64);
        for (i, &is_dil) in dilated.iter().enumerate() {
            if !is_dil {
                let e = energy[i];
                inactive_count += 1;
                inactive_energy_sum += f64::from(e);
                if e > eff_subtle_threshold {
                    inactive_subtle_count += 1;
                }
            }
        }
        let inactive_mean_energy = if inactive_count > 0 {
            (inactive_energy_sum / inactive_count as f64) as f32
        } else {
            0.0
        };
        let inactive_subtle_frac = if inactive_count > 0 {
            inactive_subtle_count as f64 / inactive_count as f64
        } else {
            0.0
        };
        if inactive_mean_energy > cfg.max_inactive_mean_energy
            || inactive_subtle_frac > cfg.max_inactive_subtle_fraction
        {
            return Ok(make_bypass(LatentRoiBypassReason::BackgroundEnergyExceeded));
        }
        if (dilated_active_cells as f64 / total_cells as f64) > cfg.max_dilated_active_fraction {
            return Ok(make_bypass(
                LatentRoiBypassReason::DilatedActiveFractionExceeded,
            ));
        }

        Ok(Self {
            grid_h,
            grid_w,
            active: hysteresis_active,
            halo_px,
            global_bypass: false,
            bypass_reason: None,
            active_fraction: (hysteresis_cells as f32) / (total_cells as f32),
        })
    }

    /// Project this gate (dilated by `self.halo_px` output pixels) onto an output canvas of
    /// `(width, height)` pixels, returning an `O(1)` lookup structure with exact active `bbox`
    /// and per-pixel/per-row mask queries.
    pub fn project_to_pixel_bbox_and_mask(
        &self,
        width: usize,
        height: usize,
    ) -> PixelRoiProjection {
        self.project_to_grid_with_xy_halo(width, height, self.halo_px, self.halo_px)
    }

    /// Project this gate onto a downsampled measurement grid `(target_w, target_h)`, scaling
    /// `self.halo_px` proportionally from reference pixel dimensions `(ref_w, ref_h)`.
    pub fn project_to_scaled_grid(
        &self,
        target_w: usize,
        target_h: usize,
        ref_w: usize,
        ref_h: usize,
    ) -> PixelRoiProjection {
        let halo_x = if self.halo_px == 0 {
            0
        } else {
            ((self.halo_px as f64) * (target_w as f64) / (ref_w.max(1) as f64)).ceil() as usize
        };
        let halo_y = if self.halo_px == 0 {
            0
        } else {
            ((self.halo_px as f64) * (target_h as f64) / (ref_h.max(1) as f64)).ceil() as usize
        };
        self.project_to_grid_with_xy_halo(target_w, target_h, halo_x, halo_y)
    }

    fn project_to_grid_with_xy_halo(
        &self,
        width: usize,
        height: usize,
        halo_x: usize,
        halo_y: usize,
    ) -> PixelRoiProjection {
        if width == 0 || height == 0 {
            return PixelRoiProjection {
                width,
                height,
                grid_w: 0,
                grid_h: 0,
                dilated_cells: Vec::new(),
                row_active: Vec::new(),
                x_to_gx: Vec::new(),
                y_to_gy: Vec::new(),
                bbox: None,
                all_active: false,
            };
        }
        let valid_grid = self.grid_h > 0
            && self.grid_w > 0
            && self.grid_h.checked_mul(self.grid_w) == Some(self.active.len());
        if !valid_grid || self.global_bypass {
            return PixelRoiProjection {
                width,
                height,
                grid_w: 1,
                grid_h: 1,
                dilated_cells: vec![true],
                row_active: vec![true],
                x_to_gx: vec![0; width],
                y_to_gy: vec![0; height],
                bbox: Some((0, 0, width, height)),
                all_active: true,
            };
        }

        let pad_gx = if halo_x == 0 {
            0
        } else {
            ((halo_x as f64) * (self.grid_w as f64) / (width as f64)).ceil() as usize
        };
        let pad_gy = if halo_y == 0 {
            0
        } else {
            ((halo_y as f64) * (self.grid_h as f64) / (height as f64)).ceil() as usize
        };
        let dilated_cells =
            dilate_bool_mask_2d_xy(&self.active, self.grid_h, self.grid_w, pad_gy, pad_gx);

        let mut row_active = vec![false; self.grid_h];
        let mut min_gx = self.grid_w;
        let mut max_gx = 0usize;
        let mut min_gy = self.grid_h;
        let mut max_gy = 0usize;
        let mut active_count = 0usize;
        for gy in 0..self.grid_h {
            let row = &dilated_cells[gy * self.grid_w..(gy + 1) * self.grid_w];
            let mut any_in_row = false;
            for (gx, &v) in row.iter().enumerate() {
                if v {
                    any_in_row = true;
                    active_count += 1;
                    min_gx = min_gx.min(gx);
                    max_gx = max_gx.max(gx);
                }
            }
            if any_in_row {
                row_active[gy] = true;
                min_gy = min_gy.min(gy);
                max_gy = max_gy.max(gy);
            }
        }

        let total_cells = self.grid_h * self.grid_w;
        let all_active = active_count == total_cells;
        let bbox = if active_count == 0 {
            None
        } else if all_active {
            Some((0, 0, width, height))
        } else {
            let x0 = ((min_gx as u128 * width as u128) / (self.grid_w as u128)) as usize;
            let x1 = ((((max_gx + 1) as u128 * width as u128).div_ceil(self.grid_w as u128))
                as usize)
                .min(width);
            let y0 = ((min_gy as u128 * height as u128) / (self.grid_h as u128)) as usize;
            let y1 = ((((max_gy + 1) as u128 * height as u128).div_ceil(self.grid_h as u128))
                as usize)
                .min(height);
            Some((x0, y0, x1, y1))
        };

        let x_to_gx: Vec<usize> = (0..width)
            .map(|x| ((x as u128 * self.grid_w as u128) / (width as u128)) as usize)
            .collect();
        let y_to_gy: Vec<usize> = (0..height)
            .map(|y| ((y as u128 * self.grid_h as u128) / (height as u128)) as usize)
            .collect();

        PixelRoiProjection {
            width,
            height,
            grid_w: self.grid_w,
            grid_h: self.grid_h,
            dilated_cells,
            row_active,
            x_to_gx,
            y_to_gy,
            bbox,
            all_active,
        }
    }
}

/// Exact `O(N)` 25%-trimmed interquartile mean (IQM) of a finite `f32` slice.
pub fn trimmed_mean_f32_in_place(buf: &mut [f32]) -> f32 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    if n < 4 {
        let sum: f64 = buf.iter().map(|&v| f64::from(v)).sum();
        return (sum / n as f64) as f32;
    }
    let lo = n / 4;
    let hi = (n * 3) / 4;
    buf.select_nth_unstable_by(hi, f32::total_cmp);
    buf[..hi].select_nth_unstable_by(lo, f32::total_cmp);
    let mid = &buf[lo..hi];
    let sum: f64 = mid.iter().map(|&v| f64::from(v)).sum();
    (sum / mid.len() as f64) as f32
}

/// Exact `O(N)` `(p25, p50, p90)` order statistics of a finite per-cell energy slice.
pub fn energy_percentiles_f32(energy: &[f32]) -> (f32, f32, f32) {
    let n = energy.len();
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mut buf = energy.to_vec();
    let idx90 = (n.saturating_mul(9) / 10).min(n - 1);
    let idx50 = (n / 2).min(idx90);
    let idx25 = (n / 4).min(idx50);
    let (lo90, p90_ref, _) = buf.select_nth_unstable_by(idx90, f32::total_cmp);
    let p90 = *p90_ref;
    let p50 = if idx50 == idx90 {
        p90
    } else {
        let (_, p50_ref, _) = lo90.select_nth_unstable_by(idx50, f32::total_cmp);
        *p50_ref
    };
    let p25 = if idx25 == idx50 {
        p50
    } else {
        let (_, p25_ref, _) = buf[..idx50].select_nth_unstable_by(idx25, f32::total_cmp);
        *p25_ref
    };
    (p25, p50, p90)
}

/// Exact `O(h * w)` separable 2D box dilation of a boolean mask by `(pad_y, pad_x)` cells.
fn dilate_bool_mask_2d_xy(
    mask: &[bool],
    h: usize,
    w: usize,
    pad_y: usize,
    pad_x: usize,
) -> Vec<bool> {
    if (pad_y == 0 && pad_x == 0) || h == 0 || w == 0 {
        return mask.to_vec();
    }
    let horiz = if pad_x == 0 {
        mask.to_vec()
    } else {
        let px = pad_x.min(w);
        let mut out = vec![false; h * w];
        for y in 0..h {
            let row = &mask[y * w..(y + 1) * w];
            let dst = &mut out[y * w..(y + 1) * w];
            let mut count = 0usize;
            let init_hi = px.min(w - 1);
            for &v in &row[..=init_hi] {
                count += usize::from(v);
            }
            for x in 0..w {
                dst[x] = count > 0;
                if x >= px && row[x - px] {
                    count -= 1;
                }
                if x + px + 1 < w && row[x + px + 1] {
                    count += 1;
                }
            }
        }
        out
    };
    if pad_y == 0 {
        return horiz;
    }
    let py = pad_y.min(h);
    let mut out = vec![false; h * w];
    let mut col_counts = vec![0usize; w];
    let init_hi = py.min(h - 1);
    for y in 0..=init_hi {
        let row = &horiz[y * w..(y + 1) * w];
        for x in 0..w {
            col_counts[x] += usize::from(row[x]);
        }
    }
    for y in 0..h {
        let dst = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            dst[x] = col_counts[x] > 0;
        }
        if y >= py {
            let leaving = &horiz[(y - py) * w..(y - py + 1) * w];
            for x in 0..w {
                col_counts[x] -= usize::from(leaving[x]);
            }
        }
        if y + py + 1 < h {
            let entering = &horiz[(y + py + 1) * w..(y + py + 2) * w];
            for x in 0..w {
                col_counts[x] += usize::from(entering[x]);
            }
        }
    }
    out
}

/// 8-connected double-threshold hysteresis expansion from `core` across neighbors above
/// `low_threshold` (captures soft cast shadows and lighting tails connected to edits).
fn hysteresis_expand_2d(
    core: &[bool],
    energy: &[f32],
    h: usize,
    w: usize,
    low_threshold: f32,
) -> (Vec<bool>, usize) {
    let mut active = core.to_vec();
    let mut queue = VecDeque::new();
    let mut count = 0usize;
    for (idx, &is_core) in core.iter().enumerate() {
        if is_core {
            queue.push_back(idx);
            count += 1;
        }
    }
    while let Some(idx) = queue.pop_front() {
        let (y, x) = (idx / w, idx % w);
        let y_lo = y.saturating_sub(1);
        let y_hi = (y + 1).min(h - 1);
        let x_lo = x.saturating_sub(1);
        let x_hi = (x + 1).min(w - 1);
        for ny in y_lo..=y_hi {
            let row_off = ny * w;
            for nx in x_lo..=x_hi {
                let nidx = row_off + nx;
                if !active[nidx] && energy[nidx] > low_threshold {
                    active[nidx] = true;
                    count += 1;
                    queue.push_back(nidx);
                }
            }
        }
    }
    (active, count)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_source_chw(c: usize, h: usize, w: usize) -> Vec<f32> {
        let mut z = vec![0.0_f32; c * h * w];
        for (i, slot) in z.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.37).sin() * 1.414;
        }
        z
    }

    fn chw_to_hwc(chw: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
        let hw = h * w;
        let mut hwc = vec![0.0_f32; chw.len()];
        for ch in 0..c {
            for cell in 0..hw {
                hwc[cell * c + ch] = chw[ch * hw + cell];
            }
        }
        hwc
    }

    #[test]
    fn from_latent_diff_isolates_contiguous_edit_despeckles_outliers_iqm_centers_and_bypasses_relight()
    {
        let (c, h, w) = (24usize, 64usize, 64usize);
        let z_src = synthetic_source_chw(c, h, w);
        let cfg = LatentRoiGateConfig::for_vae_stride(16);

        // 1. Exact identity -> empty gate (`active_fraction == 0.0`, `!global_bypass`).
        let id_gate =
            LatentRoiGate::from_latent_diff(&z_src, &z_src, c, h, w, 64, &cfg).unwrap();
        assert!(!id_gate.global_bypass);
        assert!(id_gate.is_empty());
        assert_eq!(id_gate.active_fraction, 0.0);

        // 2. Contiguous 4x4 edit at [28..32, 28..32] + 2-cell contiguous edit at [10, 10..12]
        //    + isolated 1-cell stochastic posterior outlier at (55, 55)
        //    + intrinsic distilled-DiT uniform per-channel DC bias (~0.45 RMS, ~1.05 max ch)
        //    + realistic background noise floor (`p50 ≈ 0.45`).
        let mut z_edit = z_src.clone();
        for ch in 0..c {
            let dc = if ch == 0 {
                1.05
            } else if ch % 2 == 0 {
                0.38
            } else {
                -0.38
            };
            for y in 0..h {
                for x in 0..w {
                    let idx = (ch * h + y) * w + x;
                    let noise = if (y + x + ch) % 2 == 0 { 0.45 } else { -0.45 };
                    z_edit[idx] += dc + noise;
                    // Main contiguous 4x4 edit
                    if (28..32).contains(&y) && (28..32).contains(&x) {
                        z_edit[idx] += if (y + x + ch) % 3 == 0 { 2.4 } else { -2.2 };
                    }
                    // Smallest contiguous 2-cell edit (must survive despeckle!)
                    if y == 10 && (x == 10 || x == 11) {
                        z_edit[idx] += 2.2;
                    }
                    // Isolated 1-cell VAE encoder posterior outlier (must be despeckled!)
                    if y == 55 && x == 55 {
                        z_edit[idx] += 2.5;
                    }
                }
            }
        }
        let gate = LatentRoiGate::from_latent_diff(&z_edit, &z_src, c, h, w, 64, &cfg).unwrap();
        assert!(
            !gate.global_bypass,
            "localized edit with intrinsic DC bias must not global-bypass: {gate:?}"
        );
        assert!(gate.active_fraction > 0.0 && gate.active_fraction < 0.05);
        // Contiguous 4x4 edit & 2-cell edit stay active:
        assert!(gate.active[30 * w + 30]);
        assert!(gate.active[10 * w + 10] && gate.active[10 * w + 11]);
        // Isolated 1-cell posterior speck is cleanly removed:
        assert!(
            !gate.active[55 * w + 55],
            "isolated 1-cell posterior outlier must be despeckled"
        );
        // Background corners are untouched:
        assert!(!gate.active[0]);
        assert!(!gate.active[(h - 1) * w + (w - 1)]);

        // 3. HWC layout parity (exact match with CHW for Qwen-Image 2.1 & FLUX.3 Klein tokens).
        let z_src_hwc = chw_to_hwc(&z_src, c, h, w);
        let z_edit_hwc = chw_to_hwc(&z_edit, c, h, w);
        let gate_hwc =
            LatentRoiGate::from_latent_diff_hwc(&z_edit_hwc, &z_src_hwc, c, h, w, 64, &cfg)
                .unwrap();
        assert_eq!(gate_hwc, gate);

        // 4. Uniform global relight shift -> `global_bypass = true` (`GlobalMeanShift`).
        let z_relight: Vec<f32> = z_src.iter().map(|&v| v + 0.95).collect();
        let relight_gate =
            LatentRoiGate::from_latent_diff(&z_relight, &z_src, c, h, w, 64, &cfg).unwrap();
        assert!(relight_gate.global_bypass);
        assert_eq!(
            relight_gate.bypass_reason,
            Some(LatentRoiBypassReason::GlobalMeanShift)
        );
        assert_eq!(relight_gate.active_fraction, 1.0);

        // 5. Single-channel tint shift (guards against 1/sqrt(24) RMS dilution).
        let mut z_tint = z_src.clone();
        for cell in 0..(h * w) {
            z_tint[cell] += 2.2;
        }
        let tint_gate =
            LatentRoiGate::from_latent_diff(&z_tint, &z_src, c, h, w, 64, &cfg).unwrap();
        assert!(tint_gate.global_bypass);
        assert_eq!(
            tint_gate.bypass_reason,
            Some(LatentRoiBypassReason::GlobalMeanShift)
        );

        // 6. Scattered edits whose dilated halo covers > 65% of canvas -> `global_bypass = true`.
        let mut z_scattered = z_src.clone();
        for ch in 0..c {
            for gy in (4..60).step_by(10) {
                for gx in (4..60).step_by(10) {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let idx = (ch * h + gy + dy) * w + (gx + dx);
                            let sign = if (gy + gx + dy + dx) % 2 == 0 { 2.0 } else { -2.0 };
                            z_scattered[idx] += sign;
                        }
                    }
                }
            }
        }
        let scattered_gate =
            LatentRoiGate::from_latent_diff(&z_scattered, &z_src, c, h, w, 96, &cfg).unwrap();
        assert!(scattered_gate.global_bypass);
        assert_eq!(
            scattered_gate.bypass_reason,
            Some(LatentRoiBypassReason::DilatedActiveFractionExceeded)
        );
    }

    #[test]
    fn from_active_tokens_and_pixel_projection_cover_halo_and_skip_untouched_rows() {
        let (gh, gw) = (32usize, 32usize);
        let mut active = vec![false; gh * gw];
        for y in 14..18 {
            for x in 14..18 {
                active[y * gw + x] = true;
            }
        }
        // 512x512 canvas -> 16 px/cell; halo=32 px -> 2 cells dilation -> cells [12..20) = px [192..320).
        let gate = LatentRoiGate::from_active_tokens(gh, gw, active, 32).unwrap();
        assert!(!gate.global_bypass);
        assert!((gate.active_fraction - (16.0 / 1024.0)).abs() < 1e-6);

        let proj = gate.project_to_pixel_bbox_and_mask(512, 512);
        assert_eq!(proj.bbox(), Some((192, 192, 320, 320)));
        assert!(!proj.row_is_active(0));
        assert!(!proj.row_is_active(191));
        assert!(proj.row_is_active(192));
        assert!(proj.row_is_active(319));
        assert!(!proj.row_is_active(320));
        assert!(proj.contains_pixel(256, 256));
        assert!(proj.contains_pixel(192, 192));
        assert!(!proj.contains_pixel(191, 256));
        assert!(!proj.contains_pixel(320, 256));

        // Scaled projection to 128x128 measurement grid preserves exact proportional box [48..80).
        let scaled = gate.project_to_scaled_grid(128, 128, 512, 512);
        assert_eq!(scaled.bbox(), Some((48, 48, 80, 80)));

        // > 65% active tokens automatically triggers `global_bypass`.
        let dense = LatentRoiGate::from_active_tokens(gh, gw, vec![true; gh * gw], 32).unwrap();
        assert!(dense.global_bypass);
    }
}
