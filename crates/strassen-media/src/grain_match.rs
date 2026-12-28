//! Boundary-ring Match-Grain & Optical Softness for Image & Video Pixel-Snapback (`cr-765`).
//!
//! Generative edits (e.g. MiniMax-H3, Qwen-Image) often synthesize hyper-clean, razor-sharp
//! pixels on top of grainy vintage photographs or softly compressed camera footage. When
//! pixel-snapback restores the untouched source plate around the edit, a clean AI edit can look
//! like a pasted cutout.
//!
//! This module measures the untouched source plate's **high-frequency noise floor**, **3-zone
//! luminance grain curve**, **spatial grain clump correlation**, **chroma grain ratio**, and
//! **contrast-invariant optical edge acuity** at native resolution (using edge-rejected smooth
//! untouched pixels in the expanded boundary ring), and synthesizes matching optical softness +
//! correlated luminance-weighted film grain strictly inside the edited region (`α > 0`):
//!
//! - **Hybrid 3×3 grain + 5×5 optical acuity estimation:** Measures high-frequency luma & chroma
//!   grain residuals via `HF3 = Y - blur3x3(Y)` (immune to smooth shading curvature and clean
//!   macro-textures, calibrated analytically for both fine 1–1.5 px digital noise and coarse
//!   2–3.5 px 35mm film grain clumps), while measuring contrast-invariant optical edge acuity via
//!   `|Y - blur5x5(Y)| / grad(blur5x5)` so both 1.5–3 px lens/codec softness differences and
//!   shallow-DOF bokeh are handled cleanly.
//! - **Exact auto-no-op deadband:** Clean studio/digital plates (`sigma_src < 1.2`) and
//!   already-grainy edits (`sigma_gen_eff >= 0.85 * sigma_src`, e.g. Ideogram 4.6) with matched
//!   sharpness (`sharp_gen <= 1.30 * sharp_src`) return immediately with zero pixel writes.
//! - **Bit-exact untouched pixels:** Softness and grain are applied strictly to the edited pixels
//!   under `α(x, y)`, so wherever `α == 0.0`, original source pixels stay 100% bit-exact.
//! - **Temporal video coherence:** [`TemporalGrainSmoother`] EMA-smooths `GrainProfile` across
//!   consecutive video frames (`α = 0.20`, initialized from frame 0) while the stateless
//!   SplitMix64 PRNG mixes `frame_index` with global `(x, y)` so grain moves organically each
//!   frame (never frozen "dirty-window" noise and never pumping frame-to-frame).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Minimum smooth source luma grain sigma (8-bit sRGB levels) below which Match-Grain no-ops.
pub const GRAIN_MIN_SOURCE_SIGMA: f32 = 1.2;
/// Deadband ratio: if `sigma_gen_eff >= GRAIN_NOOP_RATIO * sigma_src`, no luma grain is added.
pub const GRAIN_NOOP_RATIO: f32 = 0.85;
/// Maximum added luma grain sigma (8-bit sRGB levels, `18.0 / 255` in `[0, 1]`).
pub const GRAIN_MAX_ADDED_SIGMA: f32 = 18.0;
/// Minimum smooth source chroma grain sigma (8-bit `Cb`/`Cr` levels) to activate chroma grain.
pub const GRAIN_MIN_CHROMA_SIGMA: f32 = 0.8;
/// Maximum chroma grain sigma as a fraction of added luma sigma (`<= 0.45 * sigma_add`).
pub const GRAIN_MAX_CHROMA_RATIO: f32 = 0.45;
/// Maximum separable clump smoothing mix (`blur_mix in [0.0, 0.70]`) for synthesized luma grain.
pub const GRAIN_MAX_BLUR_MIX: f32 = 0.70;
/// Minimum edge-sharpness ratio (`sharp_gen / sharp_src`) before optical softness activates.
pub const GRAIN_SOFTNESS_MIN_RATIO: f32 = 1.30;
/// Edge-sharpness ratio above which softness switches from 3-tap `[1,2,1]/4` to 5-tap `[1,4,6,4,1]/16`.
pub const GRAIN_SOFTNESS_WIDE_RATIO: f32 = 1.80;
/// Maximum optical softness blend weight (`[0.0, 0.55]`).
pub const GRAIN_MAX_SOFTNESS_BLEND: f32 = 0.55;
/// Default temporal EMA smoothing factor for video grain profiles (`0.20`).
pub const GRAIN_VIDEO_EMA_ALPHA: f32 = 0.20;
/// Base seed for single-image deterministic grain synthesis (`"cr765"`).
pub const GRAIN_IMAGE_SEED: u64 = 0x6372_3736_3500_0000;

/// Minimum smooth untouched pixels in the expanded boundary ring before widening to full frame.
const MIN_RING_SMOOTH_PIXELS: usize = 2_048;
/// Minimum smooth samples needed to estimate grain robustly.
const MIN_SMOOTH_SAMPLES: usize = 64;
/// Minimum smooth samples in a luminance zone before falling back to global `sigma_src`.
const MIN_ZONE_SAMPLES: usize = 128;
/// Minimum non-flat edge pixels in both source & edited regions to estimate optical softness.
const MIN_EDGE_SAMPLES: usize = 64;
/// Anti-correlated periodic checkerboard/dithering cutoff on `HF3` lag-1 autocorrelation.
/// Pure white noise under `I - box3x3` has `rho_hf3 = -1/6 ≈ -0.1667`; 1×1 checkerboards have `-1.0`.
const MIN_RANDOM_GRAIN_RHO: f32 = -0.35;
/// Lag-1 `HF3` autocorrelation above which synthesized grain uses 5-tap `[1,4,6,4,1]/16` clump
/// smoothing (matching coarse 2–3.5 px scanned 35mm / 4K film grain clouds).
const COARSE_GRAIN_RHO_THRESHOLD: f32 = 0.25;
/// Upper bound on `rho_hf3` for genuine stochastic grain (smooth deterministic macro-waves or
/// shading gradients have `rho_hf3 > 0.65`, above even heavily clumped 35mm film grain).
const MAX_RANDOM_GRAIN_RHO: f32 = 0.65;
/// Upper bound on `p25(|HF|) / p75(|HF|)` for stochastic zero-centered noise.
/// Half-normal Gaussian grain has `0.3186 / 1.1503 = 0.277` (even uniform noise is `0.333`),
/// whereas periodic 1×1 / 2×2 checkerboards and halftone screentones have bimodal `|HF| ≈ const`
/// with `p25 / p75 >= 0.75`.
const MAX_STOCHASTIC_P25_P75_RATIO: f32 = 0.60;
/// Upper smooth-gradient ceiling (on 5×5 blurred luma) so pure high-contrast edge walls never
/// masquerade as flat smooth grain regions.
const MAX_SMOOTH_BLUR_GRAD: f32 = 25.0;
/// Ratio span above `GRAIN_SOFTNESS_MIN_RATIO` (`1.30 -> 2.15`) over which softness ramps to max.
const SOFTNESS_RATIO_SPAN: f32 = 0.85;
/// Parallel row strip height for L1-cache-resident correlated grain synthesis.
const GRAIN_STRIP_ROWS: usize = 16;

/// Measured and resolved Boundary-Ring Match-Grain & Optical Softness parameters.
///
/// All `sigma_*` quantities are calibrated 8-bit sRGB standard deviations (`0.0..=255.0` scale).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GrainProfile {
    /// Estimated smooth luma grain sigma of the untouched source plate (8-bit sRGB levels).
    pub sigma_src: f32,
    /// Estimated smooth luma grain sigma of the edited interior before grain matching.
    pub sigma_gen: f32,
    /// Resolved luma grain sigma to synthesize (`0.0` when auto-no-oped).
    pub sigma_add: f32,
    /// 3-zone luminance scale multipliers `[shadows (Y < 70), midtones (70..185), highlights (Y > 185)]`.
    pub zone_scales: [f32; 3],
    /// Measured lag-1 autocorrelation of source high-frequency luma residual `HF_src`.
    pub rho_src: f32,
    /// Separable clump smoothing mix (`0.0..=0.70`) for synthesized luma grain.
    pub blur_mix: f32,
    /// `true` when source film grain clumps exceed 2 px (`rho_src > 0.52`), using 1-pass separable
    /// 5-tap `[1, 4, 6, 4, 1]/16` clump smoothing instead of 3-tap `[1, 2, 1]/4`.
    #[serde(default)]
    pub coarse_grain: bool,
    /// Resolved chroma `Cb` (`B - Y`) grain sigma to add (`<= 0.45 * sigma_add`).
    pub sigma_cb_add: f32,
    /// Resolved chroma `Cr` (`R - Y`) grain sigma to add (`<= 0.45 * sigma_add`).
    pub sigma_cr_add: f32,
    /// Measured contrast-normalized optical edge acuity of untouched source edges.
    pub sharp_src: f32,
    /// Measured contrast-normalized optical edge acuity of edited interior edges (`α > 0.7`).
    pub sharp_gen: f32,
    /// Optical softness blend weight (`0.0..=0.55`; `0.0` when `sharp_gen <= 1.30 * sharp_src`).
    pub softness_blend: f32,
    /// `true` when optical softness uses 5-tap `[1, 4, 6, 4, 1]/16` (`ratio > 1.80`) rather than
    /// 3-tap `[1, 2, 1]/4`.
    pub softness_wide: bool,
}

impl Default for GrainProfile {
    fn default() -> Self {
        Self {
            sigma_src: 0.0,
            sigma_gen: 0.0,
            sigma_add: 0.0,
            zone_scales: [1.0, 1.0, 1.0],
            rho_src: 0.0,
            blur_mix: 0.0,
            coarse_grain: false,
            sigma_cb_add: 0.0,
            sigma_cr_add: 0.0,
            sharp_src: 0.0,
            sharp_gen: 0.0,
            softness_blend: 0.0,
            softness_wide: false,
        }
    }
}

impl GrainProfile {
    /// Returns `true` when both grain addition and optical softness are exact no-ops.
    #[inline]
    pub fn is_noop(&self) -> bool {
        self.sigma_add <= 0.0 && self.softness_blend <= 0.0
    }
}

/// Temporal EMA smoother for consecutive video frames, preventing frame-to-frame grain amplitude
/// or optical softness pumping.
#[derive(Debug, Clone)]
pub struct TemporalGrainSmoother {
    alpha: f32,
    state: Option<GrainProfile>,
}

impl TemporalGrainSmoother {
    /// Create a new smoother with EMA factor `alpha` (clamped to `(0.0, 1.0]`, default `0.20`).
    pub fn new(alpha: f32) -> Self {
        Self {
            alpha: alpha.clamp(0.01, 1.0),
            state: None,
        }
    }

    /// Update the smoother with frame `t`'s raw profile and return the smoothed profile.
    ///
    /// Frame 0 initializes the EMA state directly from `raw` so there is zero cold-start ramp.
    pub fn update(&mut self, raw: GrainProfile) -> GrainProfile {
        let Some(prev) = self.state else {
            self.state = Some(raw);
            return raw;
        };
        let a = self.alpha;
        let inv = 1.0 - a;
        let lerp = |p: f32, r: f32| p * inv + r * a;

        let mut sigma_add = lerp(prev.sigma_add, raw.sigma_add);
        let mut softness_blend = lerp(prev.softness_blend, raw.softness_blend);
        if sigma_add < 0.05 {
            sigma_add = 0.0;
        }
        if softness_blend < 0.005 {
            softness_blend = 0.0;
        }
        let sharp_src = lerp(prev.sharp_src, raw.sharp_src);
        let sharp_gen = lerp(prev.sharp_gen, raw.sharp_gen);
        let smoothed_ratio = if sharp_src > 0.04 {
            sharp_gen / sharp_src
        } else {
            1.0
        };
        let softness_wide = if softness_blend <= 0.0 {
            false
        } else if prev.softness_wide {
            smoothed_ratio > (GRAIN_SOFTNESS_WIDE_RATIO - 0.08)
        } else {
            smoothed_ratio > GRAIN_SOFTNESS_WIDE_RATIO
        };

        let rho_src = lerp(prev.rho_src, raw.rho_src);
        let coarse_grain = if prev.coarse_grain {
            rho_src > (COARSE_GRAIN_RHO_THRESHOLD - 0.05)
        } else {
            rho_src > COARSE_GRAIN_RHO_THRESHOLD
        };

        let sigma_cb_add = if sigma_add <= 0.0 {
            0.0
        } else {
            lerp(prev.sigma_cb_add, raw.sigma_cb_add).min(GRAIN_MAX_CHROMA_RATIO * sigma_add)
        };
        let sigma_cr_add = if sigma_add <= 0.0 {
            0.0
        } else {
            lerp(prev.sigma_cr_add, raw.sigma_cr_add).min(GRAIN_MAX_CHROMA_RATIO * sigma_add)
        };

        let next = GrainProfile {
            sigma_src: lerp(prev.sigma_src, raw.sigma_src),
            sigma_gen: lerp(prev.sigma_gen, raw.sigma_gen),
            sigma_add,
            zone_scales: [
                lerp(prev.zone_scales[0], raw.zone_scales[0]).clamp(0.35, 1.65),
                lerp(prev.zone_scales[1], raw.zone_scales[1]).clamp(0.35, 1.65),
                lerp(prev.zone_scales[2], raw.zone_scales[2]).clamp(0.35, 1.65),
            ],
            rho_src,
            blur_mix: lerp(prev.blur_mix, raw.blur_mix).clamp(0.0, GRAIN_MAX_BLUR_MIX),
            coarse_grain,
            sigma_cb_add,
            sigma_cr_add,
            sharp_src,
            sharp_gen,
            softness_blend,
            softness_wide,
        };
        self.state = Some(next);
        next
    }
}

impl Default for TemporalGrainSmoother {
    fn default() -> Self {
        Self::new(GRAIN_VIDEO_EMA_ALPHA)
    }
}

/// Tight pixel bounding box `[x0..x1, y0..y1]` inside an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PixelBbox {
    pub(crate) x0: usize,
    pub(crate) y0: usize,
    pub(crate) x1: usize,
    pub(crate) y1: usize,
}

impl PixelBbox {
    #[inline]
    pub(crate) fn width(&self) -> usize {
        self.x1.saturating_sub(self.x0)
    }

    #[inline]
    pub(crate) fn height(&self) -> usize {
        self.y1.saturating_sub(self.y0)
    }

    #[inline]
    pub(crate) fn pad_clamped(&self, pad: usize, w: usize, h: usize) -> Self {
        Self {
            x0: self.x0.saturating_sub(pad),
            y0: self.y0.saturating_sub(pad),
            x1: (self.x1 + pad).min(w),
            y1: (self.y1 + pad).min(h),
        }
    }
}

/// Compute the tight (or `<= 4 px` conservative superset on large images) bounding box where
/// `alpha_fn(x, y) > threshold`.
pub(crate) fn find_alpha_bbox(
    w: usize,
    h: usize,
    threshold: f32,
    alpha_fn: impl Fn(usize, usize) -> f32,
) -> Option<PixelBbox> {
    let scan = |step: usize| -> Option<PixelBbox> {
        let mut x0 = w;
        let mut y0 = h;
        let mut x1 = 0usize;
        let mut y1 = 0usize;
        let mut y = 0usize;
        while y < h {
            let mut row_hit = false;
            let mut x = 0usize;
            while x < w {
                if alpha_fn(x, y) > threshold {
                    if !row_hit {
                        row_hit = true;
                        if y < y0 {
                            y0 = y;
                        }
                        y1 = (y + step).min(h);
                    }
                    if x < x0 {
                        x0 = x;
                    }
                    let nx1 = (x + step).min(w);
                    if nx1 > x1 {
                        x1 = nx1;
                    }
                }
                x += step;
            }
            y += step;
        }
        if x1 > x0 && y1 > y0 {
            let pad = step.saturating_sub(1);
            Some(PixelBbox { x0, y0, x1, y1 }.pad_clamped(pad, w, h))
        } else {
            None
        }
    };

    if w.saturating_mul(h) > 262_144 {
        if let Some(bb) = scan(4) {
            return Some(bb);
        }
    }
    scan(1)
}

// ============================================================================
// Exact Analytical Calibration for `H5 = I - box5x5` & Clumped Grain Kernels
// ============================================================================

/// Exact `1 / ||G||_2` unit-variance normalization factor for 3-tap `[1,2,1]/4` or
/// 5-tap `[1,4,6,4,1]/16` 2D separable blur kernels so `blur_mix` blends equal-variance white
/// and clumped components cleanly (`w = 0.70` => ~85% organic clumped grain variance).
#[inline]
fn blur_unit_scale(coarse: bool) -> f64 {
    if coarse {
        256.0 / 70.0 // 1 / (70/256)
    } else {
        8.0 / 3.0 // 1 / (3/8)
    }
}

/// Exact L2 norm (`std_pix`) of `(1 - w)*I + w*(G / ||G||_2)` where `G` is separable
/// `[1,2,1]/4` (3-tap) or `[1,4,6,4,1]/16` (5-tap when `coarse == true`).
#[inline]
fn grain_kernel_std(blur_mix: f32, coarse: bool) -> f32 {
    let w = f64::from(blur_mix.clamp(0.0, 1.0));
    let ow = 1.0 - w;
    // Cross-term <I, G / ||G||_2> = G(0,0) / ||G||_2:
    // - 3-tap: (1/4) / (3/8) = 2/3
    // - 5-tap: (36/256) / (70/256) = 18/35
    let cross = if coarse { 18.0 / 35.0 } else { 2.0 / 3.0 };
    let var = ow * ow + w * w + 2.0 * w * ow * cross;
    var.max(1e-6).sqrt() as f32
}

/// Evaluate exact `(hf3_ratio, rho_hf3)` by direct 7×7 convolution of
/// `K_unit(w) = (1 - w)*I + w*(G / ||G||_2)` with `H3 = I - box3x3`.
fn exact_hf3_stats(blur_mix: f64, coarse: bool) -> (f64, f64) {
    let g1d: [f64; 5] = if coarse {
        [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0]
    } else {
        [0.0, 0.25, 0.5, 0.25, 0.0]
    };
    let w = blur_mix.clamp(0.0, 1.0);
    let ow = 1.0 - w;
    let g_scale = w * blur_unit_scale(coarse);

    let mut k = [[0.0_f64; 5]; 5];
    let mut k_var = 0.0_f64;
    for y in 0..5 {
        for x in 0..5 {
            let v = g_scale * g1d[y] * g1d[x] + if x == 2 && y == 2 { ow } else { 0.0 };
            k[y][x] = v;
            k_var += v * v;
        }
    }

    // Convolve 5×5 K_unit(w) with 3×3 H3 = I - box3x3 into a 7×7 grid (centered at (3, 3)).
    let mut hk = [[0.0_f64; 7]; 7];
    for ky in 0..5 {
        for kx in 0..5 {
            let kv = k[ky][kx];
            if kv == 0.0 {
                continue;
            }
            hk[ky + 1][kx + 1] += kv;
            let sub9 = kv * (1.0 / 9.0);
            for by in 0..3 {
                for bx in 0..3 {
                    hk[ky + by][kx + bx] -= sub9;
                }
            }
        }
    }

    let mut hk_var = 0.0_f64;
    let mut hk_lag1 = 0.0_f64;
    for y in 0..7 {
        for x in 0..7 {
            let v = hk[y][x];
            hk_var += v * v;
            if x + 1 < 7 {
                hk_lag1 += v * hk[y][x + 1];
            }
        }
    }
    let ratio_3 = (hk_var / k_var.max(1e-12)).max(1e-9).sqrt();
    let rho = hk_lag1 / hk_var.max(1e-12);
    (ratio_3, rho)
}

/// Invert `exact_hf3_stats(m, coarse).1` over `m in [0.0, max_mix]` via 14-step bisection,
/// returning `(blur_mix, coarse_grain, hf3_ratio)`.
fn resolve_clump_from_rho_hf3(rho_hf3: f32) -> (f32, bool, f32) {
    let target = f64::from(rho_hf3);
    let coarse = rho_hf3 > COARSE_GRAIN_RHO_THRESHOLD;
    let max_m = f64::from(GRAIN_MAX_BLUR_MIX);
    let (r0, rho0) = exact_hf3_stats(0.0, coarse);
    if target <= rho0 {
        return (0.0, false, r0 as f32);
    }
    let (rmax, rhomax) = exact_hf3_stats(max_m, coarse);
    if target >= rhomax {
        return (max_m as f32, coarse, rmax as f32);
    }
    let mut lo = 0.0_f64;
    let mut hi = max_m;
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        if exact_hf3_stats(mid, coarse).1 < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let m = 0.5 * (lo + hi);
    let (ratio, _) = exact_hf3_stats(m, coarse);
    (m as f32, coarse, ratio as f32)
}

// ============================================================================
// Native-Resolution 5×5 Neighborhood Sampling & Profile Estimation
// ============================================================================

/// Lightweight RGB pixel reader returning sRGB `[R, G, B]` in `0.0..=255.0`.
trait Rgb255Reader: Sync {
    fn rgb(&self, x: usize, y: usize) -> [f32; 3];
}

struct Chw01Reader<'a> {
    data: &'a [f32],
    w: usize,
    hw: usize,
}

impl Rgb255Reader for Chw01Reader<'_> {
    #[inline]
    fn rgb(&self, x: usize, y: usize) -> [f32; 3] {
        let i = y * self.w + x;
        [
            self.data[i].clamp(0.0, 1.0) * 255.0,
            self.data[self.hw + i].clamp(0.0, 1.0) * 255.0,
            self.data[2 * self.hw + i].clamp(0.0, 1.0) * 255.0,
        ]
    }
}

struct Rgb8RegionReader<'a> {
    data: &'a [u8],
    stride_w: usize,
    off_x: usize,
    off_y: usize,
    lut: Option<&'a [[f32; 256]; 3]>,
}

impl Rgb255Reader for Rgb8RegionReader<'_> {
    #[inline]
    fn rgb(&self, x: usize, y: usize) -> [f32; 3] {
        let p = ((y + self.off_y) * self.stride_w + (x + self.off_x)) * 3;
        let r = self.data[p];
        let g = self.data[p + 1];
        let b = self.data[p + 2];
        if let Some(lut) = self.lut {
            [
                lut[0][usize::from(r)],
                lut[1][usize::from(g)],
                lut[2][usize::from(b)],
            ]
        } else {
            [f32::from(r), f32::from(g), f32::from(b)]
        }
    }
}

#[inline]
fn rgb_to_ycbcr(rgb: [f32; 3]) -> [f32; 3] {
    let y = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
    [y, rgb[2] - y, rgb[0] - y]
}

#[derive(Clone, Copy)]
struct NativeSample {
    y_blur: f32,
    /// `3×3` blurred local gradient for edge-rejecting smooth pixels during `HF3` grain estimation.
    grad_blur3: f32,
    /// `5×5` blurred macro-gradient for contrast-invariant `HF5 / grad_blur5` optical edge acuity.
    grad_blur5: f32,
    /// `3×3` high-frequency luma residual (`Y - box3x3(Y)`) for curvature-free grain estimation.
    hf3_y: f32,
    hf3_r: f32,
    hf3_d: f32,
    hf3_cb: f32,
    hf3_cr: f32,
    /// `5×5` high-frequency luma residual (`Y - box5x5(Y)`) for contrast-invariant optical acuity.
    hf5_y: f32,
}

/// Evaluate exact native-resolution `3×3` grain residuals (center + lag-1 neighbors) and `5×5`
/// optical edge acuity residual + macro-gradient in a single 5×5 (+border) register pass
/// (`x >= 2, y >= 2, x + 3 < w, y + 3 < h`).
#[inline]
fn sample_native_patch<R: Rgb255Reader>(img: &R, x: usize, y: usize) -> NativeSample {
    let mut sum5_y = 0.0_f32;
    let mut left5_y = 0.0_f32;
    let mut top5_y = 0.0_f32;

    let mut sum3_y = 0.0_f32;
    let mut sum3_cb = 0.0_f32;
    let mut sum3_cr = 0.0_f32;
    let mut sum3_r_y = 0.0_f32;
    let mut sum3_d_y = 0.0_f32;

    let mut y_c = 0.0_f32;
    let mut y_r = 0.0_f32;
    let mut y_d = 0.0_f32;
    let mut cb_c = 0.0_f32;
    let mut cr_c = 0.0_f32;

    for dy in 0..5usize {
        let py = y + dy - 2;
        for dx in 0..5usize {
            let px = x + dx - 2;
            let [yv, cb, cr] = rgb_to_ycbcr(img.rgb(px, py));
            sum5_y += yv;
            if dx == 0 {
                left5_y += yv;
            }
            if dy == 0 {
                top5_y += yv;
            }
            if (1..=3).contains(&dy) && (1..=3).contains(&dx) {
                sum3_y += yv;
                sum3_cb += cb;
                sum3_cr += cr;
            }
            if (1..=3).contains(&dy) && (2..=4).contains(&dx) {
                sum3_r_y += yv;
            }
            if (2..=4).contains(&dy) && (1..=3).contains(&dx) {
                sum3_d_y += yv;
            }
            if dy == 2 && dx == 2 {
                y_c = yv;
                cb_c = cb;
                cr_c = cr;
            } else if dy == 2 && dx == 3 {
                y_r = yv;
            } else if dy == 3 && dx == 2 {
                y_d = yv;
            }
        }
    }

    let inv9 = 1.0_f32 / 9.0_f32;
    let inv25 = 1.0_f32 / 25.0_f32;
    let y_blur3 = sum3_y * inv9;
    let y_blur3_right = sum3_r_y * inv9;
    let y_blur3_down = sum3_d_y * inv9;
    let hf3_y = y_c - y_blur3;
    let hf3_r = y_r - y_blur3_right;
    let hf3_d = y_d - y_blur3_down;
    let hf3_cb = cb_c - sum3_cb * inv9;
    let hf3_cr = cr_c - sum3_cr * inv9;
    let grad_blur3 = (y_blur3_right - y_blur3).abs() + (y_blur3_down - y_blur3).abs();

    let y_blur5 = sum5_y * inv25;
    let hf5_y = y_c - y_blur5;

    // Extra right column (x + 3, y - 2..=y + 2) -> exact 5×5 blur at (x + 1, y).
    let mut right5_y = 0.0_f32;
    for dy in 0..5usize {
        right5_y += rgb_to_ycbcr(img.rgb(x + 3, y + dy - 2))[0];
    }
    let y_blur5_right = (sum5_y - left5_y + right5_y) * inv25;

    // Extra bottom row (x - 2..=x + 2, y + 3) -> exact 5×5 blur at (x, y + 1).
    let mut bot5_y = 0.0_f32;
    for dx in 0..5usize {
        bot5_y += rgb_to_ycbcr(img.rgb(x + dx - 2, y + 3))[0];
    }
    let y_blur5_down = (sum5_y - top5_y + bot5_y) * inv25;

    let grad_blur5 = 2.0 * ((y_blur5_right - y_blur5).abs() + (y_blur5_down - y_blur5).abs());

    NativeSample {
        y_blur: y_blur3,
        grad_blur3,
        grad_blur5,
        hf3_y,
        hf3_r,
        hf3_d,
        hf3_cb,
        hf3_cr,
        hf5_y,
    }
}

#[inline]
fn percentile_inplace(vals: &mut [f32], q: f64) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let idx = (((vals.len() - 1) as f64) * q.clamp(0.0, 1.0)).round() as usize;
    let (_, nth, _) = vals.select_nth_unstable_by(idx, f32::total_cmp);
    *nth
}

struct RegionNoiseStats {
    sigma_y_pix: f32,
    sigma_cb_pix: f32,
    sigma_cr_pix: f32,
    rho_hf: f32,
    blur_mix: f32,
    coarse_grain: bool,
    zone_scales: [f32; 3],
    sharp_acuity: f32,
    edge_count: usize,
    smooth_count: usize,
    p60_grad: f32,
}

fn compute_region_stats(samples: &[NativeSample], external_grad_cap: Option<f32>) -> RegionNoiseStats {
    if samples.len() < MIN_SMOOTH_SAMPLES {
        return RegionNoiseStats {
            sigma_y_pix: 0.0,
            sigma_cb_pix: 0.0,
            sigma_cr_pix: 0.0,
            rho_hf: 0.0,
            blur_mix: 0.0,
            coarse_grain: false,
            zone_scales: [1.0, 1.0, 1.0],
            sharp_acuity: 0.0,
            edge_count: 0,
            smooth_count: 0,
            p60_grad: 0.0,
        };
    }

    // 1. Edge rejection: use only smooth pixels below the 60th percentile of blurred gradient.
    //    For edited regions, cap gradient near the source's smooth threshold when enough genuinely
    //    smooth edited pixels exist (or fall back to the flattest 30%) so ribbed fabrics like
    //    corduroy/knits don't masquerade as flat film grain.
    let mut grads: Vec<f32> = samples.iter().map(|s| s.grad_blur3).collect();
    let raw_p60 = percentile_inplace(&mut grads, 0.60).min(MAX_SMOOTH_BLUR_GRAD);
    let smooth_cap = if let Some(ext_cap) = external_grad_cap {
        let tightened = raw_p60.min(ext_cap);
        let cnt_tight = samples.iter().filter(|s| s.grad_blur3 <= tightened).count();
        if cnt_tight >= MIN_SMOOTH_SAMPLES {
            tightened
        } else {
            percentile_inplace(&mut grads, 0.30).min(MAX_SMOOTH_BLUR_GRAD)
        }
    } else {
        raw_p60
    };

    let mut abs_hf_y = Vec::with_capacity(samples.len() * 2 / 3);
    let mut abs_hf_cb = Vec::with_capacity(samples.len() * 2 / 3);
    let mut abs_hf_cr = Vec::with_capacity(samples.len() * 2 / 3);
    let mut zone_hf: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut sum_prod = 0.0_f64;
    let mut sum_sq = 0.0_f64;

    for s in samples {
        if s.grad_blur3 > smooth_cap {
            continue;
        }
        let ay = s.hf3_y.abs();
        abs_hf_y.push(ay);
        abs_hf_cb.push(s.hf3_cb.abs());
        abs_hf_cr.push(s.hf3_cr.abs());

        let z = if s.y_blur < 70.0 {
            0
        } else if s.y_blur <= 185.0 {
            1
        } else {
            2
        };
        zone_hf[z].push(ay);

        let c = f64::from(s.hf3_y);
        let r = f64::from(s.hf3_r);
        let d = f64::from(s.hf3_d);
        sum_prod += c * r + c * d;
        sum_sq += 0.5 * (c * c + r * r) + 0.5 * (c * c + d * d);
    }

    let smooth_count = abs_hf_y.len();
    if smooth_count < MIN_SMOOTH_SAMPLES {
        return RegionNoiseStats {
            sigma_y_pix: 0.0,
            sigma_cb_pix: 0.0,
            sigma_cr_pix: 0.0,
            rho_hf: 0.0,
            blur_mix: 0.0,
            coarse_grain: false,
            zone_scales: [1.0, 1.0, 1.0],
            sharp_acuity: 0.0,
            edge_count: 0,
            smooth_count,
            p60_grad: raw_p60,
        };
    }

    let rho_hf = if sum_sq > 1e-6 {
        (sum_prod / sum_sq).clamp(-1.0, 1.0) as f32
    } else {
        0.0
    };

    // Guard against periodic structured micro-textures (1×1 / 2×2 checkerboards, halftone screens)
    // and smooth deterministic macro-waves (`rho_hf > 0.65`): true stochastic grain is zero-centered
    // unimodal (`p25 / p75 ≈ 0.28`, `rho_hf3 in [-0.17, 0.55]`).
    let p25_y = percentile_inplace(&mut abs_hf_y, 0.25);
    let p75_y = percentile_inplace(&mut abs_hf_y, 0.75);
    let is_non_grain_structure = rho_hf < MIN_RANDOM_GRAIN_RHO
        || rho_hf > MAX_RANDOM_GRAIN_RHO
        || (p75_y > 0.5 && (p25_y / p75_y) > MAX_STOCHASTIC_P25_P75_RATIO);

    let (sigma_y_pix, sigma_cb_pix, sigma_cr_pix, blur_mix, coarse_grain, zone_scales) =
        if is_non_grain_structure {
            (0.0, 0.0, 0.0, 0.0, false, [1.0, 1.0, 1.0])
        } else {
            let (blur_mix, coarse_grain, ratio_3) = resolve_clump_from_rho_hf3(rho_hf);
            let inv_ratio_3 = 1.0 / ratio_3.max(0.25);

            let sig_y_hf = 1.4826_f32 * percentile_inplace(&mut abs_hf_y, 0.50);
            let sig_cb_hf = 1.4826_f32 * percentile_inplace(&mut abs_hf_cb, 0.50);
            let sig_cr_hf = 1.4826_f32 * percentile_inplace(&mut abs_hf_cr, 0.50);

            let mut scales = [1.0_f32; 3];
            if sig_y_hf > 0.25 {
                for z in 0..3 {
                    if zone_hf[z].len() >= MIN_ZONE_SAMPLES {
                        let z_sig = 1.4826_f32 * percentile_inplace(&mut zone_hf[z], 0.50);
                        scales[z] = (z_sig / sig_y_hf).clamp(0.35, 1.65);
                    }
                }
            }
            (
                sig_y_hf * inv_ratio_3,
                sig_cb_hf * inv_ratio_3,
                sig_cr_hf * inv_ratio_3,
                blur_mix,
                coarse_grain,
                scales,
            )
        };

    // 2. Contrast-invariant optical edge acuity `clean_hf5 / grad_blur5` on genuinely non-flat
    //    in-focus edges (`grad_blur5 >= max(10.0, 2.5 * sigma_y_pix)`). Subtract `1.35 * sigma_y_pix`
    //    in quadrature so heavy ISO film grain does not inflate `sharp_acuity`.
    let edge_grad_floor = 10.0_f32.max(2.5 * sigma_y_pix);
    let noise_p85_sq = (1.35 * sigma_y_pix) * (1.35 * sigma_y_pix);
    let mut acuities = Vec::new();
    for s in samples {
        if s.grad_blur5 >= edge_grad_floor {
            let clean_hf = (s.hf5_y * s.hf5_y - noise_p85_sq).max(0.0).sqrt();
            acuities.push(clean_hf / s.grad_blur5);
        }
    }
    let edge_count = acuities.len();
    let sharp_acuity = if edge_count >= MIN_EDGE_SAMPLES {
        percentile_inplace(&mut acuities, 0.85)
    } else {
        0.0
    };

    RegionNoiseStats {
        sigma_y_pix,
        sigma_cb_pix,
        sigma_cr_pix,
        rho_hf,
        blur_mix,
        coarse_grain,
        zone_scales,
        sharp_acuity,
        edge_count,
        smooth_count,
        p60_grad: raw_p60,
    }
}

fn collect_samples<R: Rgb255Reader>(
    img: &R,
    w: usize,
    h: usize,
    bbox: PixelBbox,
    stride: usize,
    accept: impl Fn(usize, usize) -> bool,
) -> Vec<NativeSample> {
    if w < 6 || h < 6 {
        return Vec::new();
    }
    let step = stride.max(1);
    let x_start = bbox.x0.max(2);
    let y_start = bbox.y0.max(2);
    let x_end = bbox.x1.min(w - 3);
    let y_end = bbox.y1.min(h - 3);
    if x_start >= x_end || y_start >= y_end {
        return Vec::new();
    }
    let est_cap = ((x_end - x_start).div_ceil(step) * (y_end - y_start).div_ceil(step)).min(65_536);
    let mut out = Vec::with_capacity(est_cap);
    let mut y = y_start;
    while y < y_end {
        let mut x = x_start;
        while x < x_end {
            if accept(x, y) {
                out.push(sample_native_patch(img, x, y));
            }
            x += step;
        }
        y += step;
    }
    out
}

fn estimate_profile_generic<S: Rgb255Reader, G: Rgb255Reader>(
    src: &S,
    edited: &G,
    w: usize,
    h: usize,
    edit_bbox: PixelBbox,
    alpha_low: impl Fn(usize, usize) -> f32,
    alpha_high: impl Fn(usize, usize) -> f32,
) -> GrainProfile {
    if w < 8 || h < 8 {
        return GrainProfile::default();
    }
    let long = w.max(h);
    // Adaptive sampling stride targeting ~12k-16k exact native 5×5 samples per region
    // (keeps estimation < 2 ms at 1080p and < 4 ms at 4 MP while keeping MAD error < 1%).
    let adaptive_stride = |bbox: PixelBbox, target_samples: usize| -> usize {
        let area = bbox.width().saturating_mul(bbox.height());
        if area <= target_samples {
            1
        } else {
            ((area as f64 / target_samples as f64).sqrt().floor() as usize).clamp(1, 12)
        }
    };
    let full_bbox = PixelBbox {
        x0: 0,
        y0: 0,
        x1: w,
        y1: h,
    };

    // 1. Sample untouched pixels (`α < 0.05`) in the expanded boundary ring first;
    //    fall back to the full untouched image if the ring yields < 2,048 smooth pixels.
    let ring_pad = (long / 8).clamp(32, 256);
    let ring_bbox = edit_bbox.pad_clamped(ring_pad, w, h);
    let is_untouched = |x: usize, y: usize| -> bool {
        alpha_low(x, y) < 0.05 && alpha_low(x + 1, y) < 0.05 && alpha_low(x, y + 1) < 0.05
    };

    let ring_stride = adaptive_stride(ring_bbox, 16_000);
    let ring_samples = collect_samples(src, w, h, ring_bbox, ring_stride, is_untouched);
    let mut src_stats = compute_region_stats(&ring_samples, None);
    if src_stats.smooth_count < MIN_RING_SMOOTH_PIXELS {
        let full_stride = adaptive_stride(full_bbox, 16_000);
        let full_samples = collect_samples(src, w, h, full_bbox, full_stride, is_untouched);
        let full_stats = compute_region_stats(&full_samples, None);
        if full_stats.smooth_count > src_stats.smooth_count {
            src_stats = full_stats;
        }
        if src_stats.smooth_count < MIN_SMOOTH_SAMPLES * 4 && ring_stride > 1 {
            let dense_ring =
                collect_samples(src, w, h, ring_bbox, (ring_stride / 2).max(1), is_untouched);
            let dense_stats = compute_region_stats(&dense_ring, None);
            if dense_stats.smooth_count > src_stats.smooth_count {
                src_stats = dense_stats;
            }
        }
    }

    // 2. Sample edited interior pixels (`α > 0.70`) on the generated image.
    let is_edited = |x: usize, y: usize| -> bool {
        alpha_high(x, y) > 0.70 && alpha_high(x + 1, y) > 0.70 && alpha_high(x, y + 1) > 0.70
    };
    let edit_stride = adaptive_stride(edit_bbox, 12_000);
    let mut gen_samples = collect_samples(edited, w, h, edit_bbox, edit_stride, is_edited);
    if gen_samples.len() < 256 && edit_stride > 1 {
        gen_samples =
            collect_samples(edited, w, h, edit_bbox, (edit_stride / 2).max(1), is_edited);
    }
    let gen_grad_cap = (src_stats.p60_grad * 1.35).max(3.5);
    let gen_stats = compute_region_stats(&gen_samples, Some(gen_grad_cap));

    // 3. Optical softness matching: ONLY when edited edges are noticeably sharper than source edges.
    let (softness_blend, softness_wide) = if src_stats.edge_count >= MIN_EDGE_SAMPLES
        && gen_stats.edge_count >= MIN_EDGE_SAMPLES
        && src_stats.sharp_acuity >= 0.04
    {
        let ratio = gen_stats.sharp_acuity / src_stats.sharp_acuity;
        if ratio > GRAIN_SOFTNESS_MIN_RATIO {
            let t = ((ratio - GRAIN_SOFTNESS_MIN_RATIO) / SOFTNESS_RATIO_SPAN)
                .clamp(0.0, 1.0)
                .powf(0.75);
            (t * GRAIN_MAX_SOFTNESS_BLEND, ratio > GRAIN_SOFTNESS_WIDE_RATIO)
        } else {
            (0.0, false)
        }
    } else {
        (0.0, false)
    };

    // 4. Strict auto-no-op deadband + quadrature variance matching for luma & chroma grain.
    let softness_atten = 1.0 - (if softness_wide { 0.85 } else { 0.75 }) * softness_blend;
    let sigma_src = src_stats.sigma_y_pix;
    let sigma_gen = gen_stats.sigma_y_pix;
    let sigma_gen_eff = sigma_gen * softness_atten;

    let sigma_add = if sigma_src < GRAIN_MIN_SOURCE_SIGMA
        || sigma_gen_eff >= GRAIN_NOOP_RATIO * sigma_src
    {
        0.0
    } else {
        (sigma_src * sigma_src - sigma_gen_eff * sigma_gen_eff)
            .max(0.0)
            .sqrt()
            .min(GRAIN_MAX_ADDED_SIGMA)
    };

    let max_chroma = GRAIN_MAX_CHROMA_RATIO * sigma_add;
    let resolve_chroma = |s_src: f32, s_gen: f32| -> f32 {
        let s_gen_eff = s_gen * softness_atten;
        if sigma_add <= 0.0
            || s_src < GRAIN_MIN_CHROMA_SIGMA
            || s_gen_eff >= GRAIN_NOOP_RATIO * s_src
        {
            0.0
        } else {
            (s_src * s_src - s_gen_eff * s_gen_eff)
                .max(0.0)
                .sqrt()
                .min(max_chroma)
        }
    };
    let sigma_cb_add = resolve_chroma(src_stats.sigma_cb_pix, gen_stats.sigma_cb_pix);
    let sigma_cr_add = resolve_chroma(src_stats.sigma_cr_pix, gen_stats.sigma_cr_pix);

    GrainProfile {
        sigma_src,
        sigma_gen,
        sigma_add,
        zone_scales: src_stats.zone_scales,
        rho_src: src_stats.rho_hf,
        blur_mix: src_stats.blur_mix,
        coarse_grain: src_stats.coarse_grain,
        sigma_cb_add,
        sigma_cr_add,
        sharp_src: src_stats.sharp_acuity,
        sharp_gen: gen_stats.sharp_acuity,
        softness_blend,
        softness_wide,
    }
}

/// Estimate [`GrainProfile`] on planar `[3, H, W]` `f32` images in `[0, 1]` (used by image snapback).
pub(crate) fn estimate_profile_chw_f32(
    src_chw: &[f32],
    gen_chw: &[f32],
    w: usize,
    h: usize,
    edit_bbox: PixelBbox,
    alpha_low: &[f32],
    alpha_high: &[f32],
) -> GrainProfile {
    let hw = w * h;
    let src_reader = Chw01Reader {
        data: src_chw,
        w,
        hw,
    };
    let gen_reader = Chw01Reader {
        data: gen_chw,
        w,
        hw,
    };
    estimate_profile_generic(
        &src_reader,
        &gen_reader,
        w,
        h,
        edit_bbox,
        |x, y| alpha_low[y * w + x],
        |x, y| alpha_high[y * w + x],
    )
}

/// Estimate [`GrainProfile`] on interleaved RGB8 frames with optional sub-region crop on `orig`
/// and affine sRGB grade LUT on `gen` (used by video snapback and standalone RGB8 callers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn estimate_profile_rgb8_region(
    orig_rgb: &[u8],
    orig_w: usize,
    orig_off_x: usize,
    orig_off_y: usize,
    gen_region_rgb: &[u8],
    gen_grade_lut: Option<&[[f32; 256]; 3]>,
    region_w: usize,
    region_h: usize,
    edit_bbox: PixelBbox,
    alpha_at: impl Fn(usize, usize) -> f32,
) -> GrainProfile {
    let src_reader = Rgb8RegionReader {
        data: orig_rgb,
        stride_w: orig_w,
        off_x: orig_off_x,
        off_y: orig_off_y,
        lut: None,
    };
    let gen_reader = Rgb8RegionReader {
        data: gen_region_rgb,
        stride_w: region_w,
        off_x: 0,
        off_y: 0,
        lut: gen_grade_lut,
    };
    estimate_profile_generic(
        &src_reader,
        &gen_reader,
        region_w,
        region_h,
        edit_bbox,
        &alpha_at,
        &alpha_at,
    )
}

/// Public standalone RGB8 [`GrainProfile`] estimator for callers & diagnostics.
pub fn estimate_grain_profile_rgb8(
    src_rgb: &[u8],
    gen_rgb: &[u8],
    width: usize,
    height: usize,
    alpha: &[f32],
) -> GrainProfile {
    if width < 8
        || height < 8
        || src_rgb.len() != width * height * 3
        || gen_rgb.len() != width * height * 3
        || alpha.len() != width * height
    {
        return GrainProfile::default();
    }
    let Some(edit_bbox) = find_alpha_bbox(width, height, 0.05, |x, y| alpha[y * width + x]) else {
        return GrainProfile::default();
    };
    estimate_profile_rgb8_region(
        src_rgb,
        width,
        0,
        0,
        gen_rgb,
        None,
        width,
        height,
        edit_bbox,
        |x, y| alpha[y * width + x],
    )
}

// ============================================================================
// Fast Deterministic PRNG, Separable Optical Softness & Correlated Film Grain
// ============================================================================

/// Fast SplitMix64 mixing function (4 integer ops).
#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Stateless deterministic unit-variance Gaussian sample (4-lane Irwin-Hall CLT from one SplitMix64
/// hash: mean `0.0`, std `1.0000`, bounded `[-3.464, +3.464]` so zero freak `6σ` dead pixels).
#[inline]
fn white_gaussian(seed: u64, x: i64, y: i64, channel: u64) -> f32 {
    let key = seed
        ^ (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (y as u64).wrapping_mul(0xd6e8_feb8_6659_fd93)
        ^ channel.wrapping_mul(0xa076_1d64_78bd_642f);
    let h = splitmix64(key);
    let a = (h & 0xFFFF) as f32;
    let b = ((h >> 16) & 0xFFFF) as f32;
    let c = ((h >> 32) & 0xFFFF) as f32;
    let d = ((h >> 48) & 0xFFFF) as f32;
    ((a + b + c + d) * (1.0 / 65535.0) - 2.0) * 1.732_050_8
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Build 256-entry luminance grain sigma LUT (3-zone smooth curve + shadow/highlight roll-off to
/// exact `0.0` at pure black `Y <= 4` and clipped white `Y >= 251`, rolling off smoothly across
/// `Y < 12` and `Y > 243`) and matching shadow/highlight roll-off LUT for chroma grain.
fn build_grain_luts(profile: &GrainProfile) -> ([f32; 256], [f32; 256]) {
    let [s_sh, s_mid, s_hi] = profile.zone_scales;
    let mut luma_lut = [0.0_f32; 256];
    let mut roll_lut = [0.0_f32; 256];
    for y_i in 0..256usize {
        let y = y_i as f32;
        let zone_scale = if y <= 35.0 {
            s_sh
        } else if y <= 128.0 {
            let t = smoothstep(35.0, 128.0, y);
            s_sh + (s_mid - s_sh) * t
        } else if y <= 220.0 {
            let t = smoothstep(128.0, 220.0, y);
            s_mid + (s_hi - s_mid) * t
        } else {
            s_hi
        };
        let roll_lo = smoothstep(4.0, 20.0, y);
        let roll_hi = 1.0 - smoothstep(235.0, 251.0, y);
        let roll = roll_lo * roll_hi;
        roll_lut[y_i] = roll;
        luma_lut[y_i] = (profile.sigma_add * zone_scale).min(GRAIN_MAX_ADDED_SIGMA) * roll;
    }
    (luma_lut, roll_lut)
}

/// Apply 1-pass separable 3-tap `[1, 2, 1]/4` or 5-tap `[1, 4, 6, 4, 1]/16` optical softness
/// blend in-place on an interleaved RGB `f32` (`0..255`) bbox buffer.
fn apply_optical_softness_bbox(
    buf: &mut [f32],
    bw: usize,
    bh: usize,
    blend: f32,
    wide: bool,
    parallel: bool,
) {
    if blend <= 0.0 || bw == 0 || bh == 0 {
        return;
    }
    let row_len = bw * 3;
    let mut horiz = vec![0.0_f32; bh * row_len];

    let horiz_row = |y: usize, dst_row: &mut [f32]| {
        let src_row = &buf[y * row_len..(y + 1) * row_len];
        let last_x = bw - 1;
        if wide {
            for x in 0..bw {
                let xm2 = x.saturating_sub(2) * 3;
                let xm1 = x.saturating_sub(1) * 3;
                let x0 = x * 3;
                let xp1 = (x + 1).min(last_x) * 3;
                let xp2 = (x + 2).min(last_x) * 3;
                for c in 0..3 {
                    dst_row[x0 + c] = (src_row[xm2 + c]
                        + 4.0 * src_row[xm1 + c]
                        + 6.0 * src_row[x0 + c]
                        + 4.0 * src_row[xp1 + c]
                        + src_row[xp2 + c])
                        * 0.0625;
                }
            }
        } else {
            for x in 0..bw {
                let xm1 = x.saturating_sub(1) * 3;
                let x0 = x * 3;
                let xp1 = (x + 1).min(last_x) * 3;
                for c in 0..3 {
                    dst_row[x0 + c] =
                        (src_row[xm1 + c] + 2.0 * src_row[x0 + c] + src_row[xp1 + c]) * 0.25;
                }
            }
        }
    };

    if parallel && bw * bh >= 65_536 {
        horiz
            .par_chunks_exact_mut(row_len)
            .enumerate()
            .for_each(|(y, dst_row)| horiz_row(y, dst_row));
    } else {
        for (y, dst_row) in horiz.chunks_exact_mut(row_len).enumerate() {
            horiz_row(y, dst_row);
        }
    }

    let vert_row = |y: usize, dst_row: &mut [f32]| {
        let last_y = bh - 1;
        if wide {
            let rm2 = &horiz[y.saturating_sub(2) * row_len..][..row_len];
            let rm1 = &horiz[y.saturating_sub(1) * row_len..][..row_len];
            let r0 = &horiz[y * row_len..][..row_len];
            let rp1 = &horiz[(y + 1).min(last_y) * row_len..][..row_len];
            let rp2 = &horiz[(y + 2).min(last_y) * row_len..][..row_len];
            for i in 0..row_len {
                let blurred =
                    (rm2[i] + 4.0 * rm1[i] + 6.0 * r0[i] + 4.0 * rp1[i] + rp2[i]) * 0.0625;
                dst_row[i] = (dst_row[i] + blend * (blurred - dst_row[i])).clamp(0.0, 255.0);
            }
        } else {
            let rm1 = &horiz[y.saturating_sub(1) * row_len..][..row_len];
            let r0 = &horiz[y * row_len..][..row_len];
            let rp1 = &horiz[(y + 1).min(last_y) * row_len..][..row_len];
            for i in 0..row_len {
                let blurred = (rm1[i] + 2.0 * r0[i] + rp1[i]) * 0.25;
                dst_row[i] = (dst_row[i] + blend * (blurred - dst_row[i])).clamp(0.0, 255.0);
            }
        }
    };

    if parallel && bw * bh >= 65_536 {
        buf.par_chunks_exact_mut(row_len)
            .enumerate()
            .for_each(|(y, dst_row)| vert_row(y, dst_row));
    } else {
        for (y, dst_row) in buf.chunks_exact_mut(row_len).enumerate() {
            vert_row(y, dst_row);
        }
    }
}

/// Fill one row of raw white Gaussian noise + its horizontal 3-tap `[1,2,1]/4` or 5-tap
/// `[1,4,6,4,1]/16` smoothed row in a single pass.
#[inline]
#[allow(clippy::too_many_arguments)]
fn fill_noise_row(
    seed: u64,
    x0: usize,
    gy: i64,
    bw: usize,
    ch: u64,
    coarse: bool,
    z_out: &mut [f32],
    h_out: &mut [f32],
) {
    let gx0 = x0 as i64;
    if coarse {
        let mut p2 = white_gaussian(seed, gx0 - 2, gy, ch);
        let mut p1 = white_gaussian(seed, gx0 - 1, gy, ch);
        let mut cur = white_gaussian(seed, gx0, gy, ch);
        let mut n1 = white_gaussian(seed, gx0 + 1, gy, ch);
        for lx in 0..bw {
            let n2 = white_gaussian(seed, gx0 + lx as i64 + 2, gy, ch);
            z_out[lx] = cur;
            h_out[lx] = (p2 + 4.0 * p1 + 6.0 * cur + 4.0 * n1 + n2) * 0.0625;
            p2 = p1;
            p1 = cur;
            cur = n1;
            n1 = n2;
        }
    } else {
        let mut prev = white_gaussian(seed, gx0 - 1, gy, ch);
        let mut cur = white_gaussian(seed, gx0, gy, ch);
        for lx in 0..bw {
            let next = white_gaussian(seed, gx0 + lx as i64 + 1, gy, ch);
            z_out[lx] = cur;
            h_out[lx] = (prev + 2.0 * cur + next) * 0.25;
            prev = cur;
            cur = next;
        }
    }
}

/// Apply correlated luminance-weighted luma + chroma grain in-place on an interleaved RGB `f32`
/// (`0..255`) bbox buffer spanning global coordinates `(x0..x0+bw, y0..y0+bh)`.
#[allow(clippy::too_many_arguments)]
fn apply_correlated_grain_bbox(
    buf: &mut [f32],
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    profile: &GrainProfile,
    seed: u64,
    parallel: bool,
) {
    if profile.sigma_add <= 0.0 || bw == 0 || bh == 0 {
        return;
    }
    let (luma_lut, roll_lut) = build_grain_luts(profile);
    let mix_y = profile.blur_mix.clamp(0.0, GRAIN_MAX_BLUR_MIX);
    let om_y = 1.0 - mix_y;
    let coarse = profile.coarse_grain;
    let g_unit = blur_unit_scale(coarse) as f32;
    let mix_y_scaled = mix_y * g_unit;
    let inv_std_y = 1.0 / grain_kernel_std(mix_y, coarse);

    let has_cb = profile.sigma_cb_add > 0.0;
    let has_cr = profile.sigma_cr_add > 0.0;
    let mix_c = mix_y.max(0.45);
    let om_c = 1.0 - mix_c;
    let mix_c_scaled = mix_c * g_unit;
    let inv_std_c = 1.0 / grain_kernel_std(mix_c, coarse);
    let sig_cb = profile.sigma_cb_add;
    let sig_cr = profile.sigma_cr_add;

    let row_len = bw * 3;
    let ring_len: usize = if coarse { 5 } else { 3 };
    let rad: i64 = if coarse { 2 } else { 1 };

    let process_strip = |strip_idx: usize, strip_buf: &mut [f32]| {
        let ly_start = strip_idx * GRAIN_STRIP_ROWS;
        let strip_rows = strip_buf.len() / row_len;

        let mut zy: Vec<Vec<f32>> = (0..ring_len).map(|_| vec![0.0_f32; bw]).collect();
        let mut hy: Vec<Vec<f32>> = (0..ring_len).map(|_| vec![0.0_f32; bw]).collect();
        let mut zcb: Vec<Vec<f32>> = if has_cb {
            (0..ring_len).map(|_| vec![0.0_f32; bw]).collect()
        } else {
            Vec::new()
        };
        let mut hcb: Vec<Vec<f32>> = if has_cb {
            (0..ring_len).map(|_| vec![0.0_f32; bw]).collect()
        } else {
            Vec::new()
        };
        let mut zcr: Vec<Vec<f32>> = if has_cr {
            (0..ring_len).map(|_| vec![0.0_f32; bw]).collect()
        } else {
            Vec::new()
        };
        let mut hcr: Vec<Vec<f32>> = if has_cr {
            (0..ring_len).map(|_| vec![0.0_f32; bw]).collect()
        } else {
            Vec::new()
        };

        let gy0 = (y0 + ly_start) as i64;
        // Pre-fill initial `ring_len - 1` rows ending at `gy0 + rad - 1`.
        for k in 0..(ring_len - 1) {
            let gy = gy0 - rad + k as i64;
            fill_noise_row(seed, x0, gy, bw, 0, coarse, &mut zy[k], &mut hy[k]);
            if has_cb {
                fill_noise_row(seed, x0, gy, bw, 1, coarse, &mut zcb[k], &mut hcb[k]);
            }
            if has_cr {
                fill_noise_row(seed, x0, gy, bw, 2, coarse, &mut zcr[k], &mut hcr[k]);
            }
        }

        let eval_vert = |h_ring: &[Vec<f32>], r: usize, lx: usize| -> f32 {
            if coarse {
                let i0 = r % 5;
                let i1 = (r + 1) % 5;
                let i2 = (r + 2) % 5;
                let i3 = (r + 3) % 5;
                let i4 = (r + 4) % 5;
                (h_ring[i0][lx]
                    + 4.0 * h_ring[i1][lx]
                    + 6.0 * h_ring[i2][lx]
                    + 4.0 * h_ring[i3][lx]
                    + h_ring[i4][lx])
                    * 0.0625
            } else {
                let i0 = r % 3;
                let i1 = (r + 1) % 3;
                let i2 = (r + 2) % 3;
                (h_ring[i0][lx] + 2.0 * h_ring[i1][lx] + h_ring[i2][lx]) * 0.25
            }
        };

        for r in 0..strip_rows {
            let gy = gy0 + r as i64;
            let i_cur = (r + rad as usize) % ring_len;
            let i_next = (r + ring_len - 1) % ring_len;

            fill_noise_row(
                seed,
                x0,
                gy + rad,
                bw,
                0,
                coarse,
                &mut zy[i_next],
                &mut hy[i_next],
            );
            if has_cb {
                fill_noise_row(
                    seed,
                    x0,
                    gy + rad,
                    bw,
                    1,
                    coarse,
                    &mut zcb[i_next],
                    &mut hcb[i_next],
                );
            }
            if has_cr {
                fill_noise_row(
                    seed,
                    x0,
                    gy + rad,
                    bw,
                    2,
                    coarse,
                    &mut zcr[i_next],
                    &mut hcr[i_next],
                );
            }

            let row_slice = &mut strip_buf[r * row_len..(r + 1) * row_len];
            for lx in 0..bw {
                let p = lx * 3;
                let pr = row_slice[p];
                let pg = row_slice[p + 1];
                let pb = row_slice[p + 2];

                let y_val = 0.299 * pr + 0.587 * pg + 0.114 * pb;
                let y_idx = ((y_val + 0.5) as isize).clamp(0, 255) as usize;
                let s_y = luma_lut[y_idx];
                if s_y <= 0.0 {
                    continue;
                }

                let gy_blur = eval_vert(&hy, r, lx);
                let ny = (om_y * zy[i_cur][lx] + mix_y_scaled * gy_blur) * inv_std_y;
                let dy = ny * s_y;

                let dcb = if has_cb {
                    let gc_blur = eval_vert(&hcb, r, lx);
                    let nc = (om_c * zcb[i_cur][lx] + mix_c_scaled * gc_blur) * inv_std_c;
                    nc * sig_cb * roll_lut[y_idx]
                } else {
                    0.0
                };
                let dcr = if has_cr {
                    let gc_blur = eval_vert(&hcr, r, lx);
                    let nc = (om_c * zcr[i_cur][lx] + mix_c_scaled * gc_blur) * inv_std_c;
                    nc * sig_cr * roll_lut[y_idx]
                } else {
                    0.0
                };

                row_slice[p] = (pr + dy + dcr).clamp(0.0, 255.0);
                row_slice[p + 1] =
                    (pg + dy - 0.509_369_7 * dcr - 0.194_207_8 * dcb).clamp(0.0, 255.0);
                row_slice[p + 2] = (pb + dy + dcb).clamp(0.0, 255.0);
            }
        }
    };

    let strip_floats = GRAIN_STRIP_ROWS * row_len;
    if parallel && bw * bh >= 65_536 {
        buf.par_chunks_mut(strip_floats)
            .enumerate()
            .for_each(|(strip_idx, strip_buf)| process_strip(strip_idx, strip_buf));
    } else {
        for (strip_idx, strip_buf) in buf.chunks_mut(strip_floats).enumerate() {
            process_strip(strip_idx, strip_buf);
        }
    }
}

/// Apply optical softness (first) and correlated luminance-weighted grain (second) in-place on a
/// Lab-matched interleaved RGB `f32` (`0..255`) buffer spanning global coordinates `(x0..x0+bw, y0..y0+bh)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_profile_to_bbox_rgb255(
    buf: &mut [f32],
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    profile: &GrainProfile,
    seed: u64,
    parallel: bool,
) {
    if profile.is_noop() || bw == 0 || bh == 0 {
        return;
    }
    if profile.softness_blend > 0.0 {
        apply_optical_softness_bbox(
            buf,
            bw,
            bh,
            profile.softness_blend,
            profile.softness_wide,
            parallel,
        );
    }
    if profile.sigma_add > 0.0 {
        apply_correlated_grain_bbox(buf, x0, y0, bw, bh, profile, seed, parallel);
    }
}

/// Public standalone RGB8 Match-Grain & Optical Softness application strictly weighted by `alpha`
/// (`0.0` = untouched pixel left 100% bit-exact, `1.0` = full match-grain & softness).
pub fn apply_grain_profile_rgb8(
    gen_rgb: &mut [u8],
    width: usize,
    height: usize,
    alpha: &[f32],
    profile: &GrainProfile,
    seed: u64,
) {
    if profile.is_noop()
        || width == 0
        || height == 0
        || gen_rgb.len() != width * height * 3
        || alpha.len() != width * height
    {
        return;
    }
    let Some(tight) = find_alpha_bbox(width, height, 0.0, |x, y| alpha[y * width + x]) else {
        return;
    };
    let padded = tight.pad_clamped(2, width, height);
    let bw = padded.width();
    let bh = padded.height();
    let mut patch = vec![0.0_f32; bw * bh * 3];
    patch
        .par_chunks_exact_mut(bw * 3)
        .enumerate()
        .for_each(|(ly, dst_row)| {
            let gy = padded.y0 + ly;
            let src_row = &gen_rgb[(gy * width + padded.x0) * 3..(gy * width + padded.x1) * 3];
            for (dst, &src) in dst_row.iter_mut().zip(src_row.iter()) {
                *dst = f32::from(src);
            }
        });
    apply_profile_to_bbox_rgb255(
        &mut patch,
        padded.x0,
        padded.y0,
        bw,
        bh,
        profile,
        seed,
        true,
    );
    let row_bytes = width * 3;
    gen_rgb[padded.y0 * row_bytes..padded.y1 * row_bytes]
        .par_chunks_exact_mut(row_bytes)
        .enumerate()
        .for_each(|(ly, dst_row)| {
            let gy = padded.y0 + ly;
            let a_row = &alpha[gy * width..];
            let p_row = &patch[ly * bw * 3..];
            for lx in 0..bw {
                let gx = padded.x0 + lx;
                let a = a_row[gx].clamp(0.0, 1.0);
                if a <= 0.0 {
                    continue;
                }
                let dp = gx * 3;
                let sp = lx * 3;
                if a >= 1.0 {
                    dst_row[dp] = (p_row[sp] + 0.5) as u8;
                    dst_row[dp + 1] = (p_row[sp + 1] + 0.5) as u8;
                    dst_row[dp + 2] = (p_row[sp + 2] + 0.5) as u8;
                } else {
                    let inv = 1.0 - a;
                    for c in 0..3 {
                        let v = f32::from(dst_row[dp + c]) * inv + p_row[sp + c] * a;
                        dst_row[dp + c] = (v.clamp(0.0, 255.0) + 0.5) as u8;
                    }
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_clean_plate(w: usize, h: usize) -> Vec<u8> {
        let mut buf = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 3;
                buf[p] = (90 + (x * 60 / w)) as u8;
                buf[p + 1] = (100 + (y * 50 / h)) as u8;
                buf[p + 2] = (110 + ((x + y) * 30 / (w + h))) as u8;
            }
        }
        buf
    }

    fn make_center_alpha(w: usize, h: usize) -> Vec<f32> {
        let mut alpha = vec![0.0_f32; w * h];
        let x0 = w / 3;
        let x1 = (2 * w) / 3;
        let y0 = h / 3;
        let y1 = (2 * h) / 3;
        for y in y0..y1 {
            for x in x0..x1 {
                alpha[y * w + x] = 1.0;
            }
        }
        alpha
    }

    fn add_synthetic_film_grain(
        rgb: &mut [u8],
        w: usize,
        h: usize,
        sigma: f32,
        blur_mix: f32,
        coarse: bool,
        seed: u64,
    ) {
        let mut fbuf: Vec<f32> = rgb.iter().map(|&v| f32::from(v)).collect();
        let prof = GrainProfile {
            sigma_src: sigma,
            sigma_add: sigma,
            blur_mix,
            coarse_grain: coarse,
            zone_scales: [1.0, 1.0, 1.0],
            ..Default::default()
        };
        apply_correlated_grain_bbox(&mut fbuf, 0, 0, w, h, &prof, seed, false);
        for (dst, &src) in rgb.iter_mut().zip(fbuf.iter()) {
            *dst = (src.clamp(0.0, 255.0) + 0.5) as u8;
        }
    }

    fn measure_patch_sigma(
        rgb: &[u8],
        w: usize,
        h: usize,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
    ) -> f32 {
        let reader = Rgb8RegionReader {
            data: rgb,
            stride_w: w,
            off_x: 0,
            off_y: 0,
            lut: None,
        };
        let samples = collect_samples(
            &reader,
            w,
            h,
            PixelBbox { x0, y0, x1, y1 },
            1,
            |_, _| true,
        );
        compute_region_stats(&samples, None).sigma_y_pix
    }

    #[test]
    fn clean_studio_plate_is_exact_bit_for_bit_noop() {
        let (w, h) = (256usize, 256usize);
        let src = make_clean_plate(w, h);
        let mut edited = src.clone();
        let alpha = make_center_alpha(w, h);
        for y in (h / 3)..(2 * h / 3) {
            for x in (w / 3)..(2 * w / 3) {
                let p = (y * w + x) * 3;
                edited[p] = 180;
                edited[p + 1] = 85;
                edited[p + 2] = 60;
            }
        }
        let edited_before = edited.clone();
        let profile = estimate_grain_profile_rgb8(&src, &edited, w, h, &alpha);
        assert!(profile.is_noop(), "clean plate must auto-no-op, got {profile:?}");
        assert_eq!(profile.sigma_add, 0.0);
        assert_eq!(profile.softness_blend, 0.0);

        apply_grain_profile_rgb8(&mut edited, w, h, &alpha, &profile, GRAIN_IMAGE_SEED);
        assert_eq!(edited, edited_before, "clean plate must produce zero pixel writes");
    }

    #[test]
    fn already_grainy_edit_is_exact_noop() {
        let (w, h) = (256usize, 256usize);
        let mut src = make_clean_plate(w, h);
        let mut edited = make_clean_plate(w, h);
        let alpha = make_center_alpha(w, h);
        for y in (h / 3)..(2 * h / 3) {
            for x in (w / 3)..(2 * w / 3) {
                let p = (y * w + x) * 3;
                edited[p] = 165;
                edited[p + 1] = 95;
                edited[p + 2] = 75;
            }
        }
        // Both source and generated carry matching σ = 7.0 clumped film grain (like Ideogram 4.6).
        add_synthetic_film_grain(&mut src, w, h, 7.0, 0.45, false, 0x1111);
        add_synthetic_film_grain(&mut edited, w, h, 7.0, 0.45, false, 0x2222);

        let edited_before = edited.clone();
        let profile = estimate_grain_profile_rgb8(&src, &edited, w, h, &alpha);
        assert!(
            profile.sigma_src > 5.0 && profile.sigma_gen > 5.0,
            "expected measured grain on both plates: {profile:?}"
        );
        assert_eq!(
            profile.sigma_add, 0.0,
            "already-grainy edit must trigger deadband no-op: {profile:?}"
        );
        assert_eq!(profile.softness_blend, 0.0);
        apply_grain_profile_rgb8(&mut edited, w, h, &alpha, &profile, GRAIN_IMAGE_SEED);
        assert_eq!(edited, edited_before);
    }

    #[test]
    fn grainy_soft_source_with_crisp_clean_edit_matches_grain_rolls_off_extremes_and_activates_softness() {
        let (w, h) = (320usize, 320usize);
        // Build source with soft-edged stripes + organic clumped grain (σ = 8.0, blur_mix = 0.55).
        let mut src_f = vec![0.0_f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 3;
                let stripe = if (x / 16) % 2 == 0 { 165.0 } else { 85.0 };
                src_f[p] = stripe;
                src_f[p + 1] = stripe * 0.95;
                src_f[p + 2] = stripe * 0.90;
            }
        }
        // Soften source stripes twice with 5-tap blur so source has genuinely soft vintage optics.
        apply_optical_softness_bbox(&mut src_f, w, h, 1.0, true, false);
        apply_optical_softness_bbox(&mut src_f, w, h, 1.0, true, false);
        let mut src: Vec<u8> = src_f.iter().map(|&v| (v.clamp(0.0, 255.0) + 0.5) as u8).collect();
        add_synthetic_film_grain(&mut src, w, h, 8.0, 0.55, false, 0xAAAA);

        // Clean crisp AI edit in the center [96..224, 96..224]:
        // - Top half: sharp 1-px stripes (crisp optics, zero grain)
        // - Bottom-left band: midtone flat patch (to measure converged grain sigma cleanly)
        // - Bottom-right corners: pure black [0,0,0] and clipped white [255,255,255] (roll-off check)
        let mut alpha = vec![0.0_f32; w * h];
        let mut edited = src.clone();
        for y in 96..224 {
            for x in 96..224 {
                alpha[y * w + x] = 1.0;
                let p = (y * w + x) * 3;
                if y < 160 {
                    let v = if (x / 8) % 2 == 0 { 185u8 } else { 70u8 };
                    edited[p] = v;
                    edited[p + 1] = v;
                    edited[p + 2] = v;
                } else if x < 176 {
                    edited[p] = 128;
                    edited[p + 1] = 128;
                    edited[p + 2] = 128;
                } else if y < 192 {
                    edited[p] = 0;
                    edited[p + 1] = 0;
                    edited[p + 2] = 0;
                } else {
                    edited[p] = 255;
                    edited[p + 1] = 255;
                    edited[p + 2] = 255;
                }
            }
        }

        let profile = estimate_grain_profile_rgb8(&src, &edited, w, h, &alpha);
        assert!(
            profile.sigma_src > 6.0 && profile.sigma_src < 10.5,
            "expected sigma_src ~8.0, got {profile:?}"
        );
        assert!(
            profile.sigma_add > 5.5,
            "expected substantial sigma_add, got {profile:?}"
        );
        assert!(
            profile.blur_mix > 0.25,
            "expected correlated clump blur_mix > 0.25 for clumped grain, got {profile:?}"
        );
        assert!(
            profile.softness_blend > 0.15,
            "expected optical softness blend to activate on razor-sharp edit over soft source: {profile:?}"
        );

        let mut out = edited.clone();
        apply_grain_profile_rgb8(&mut out, w, h, &alpha, &profile, GRAIN_IMAGE_SEED);

        // 1. Untouched pixels (`α == 0`) must have EXACT 0 max abs diff!
        let mut max_untouched_diff = 0u8;
        for i in 0..(w * h) {
            if alpha[i] == 0.0 {
                for c in 0..3 {
                    max_untouched_diff = max_untouched_diff.max(out[i * 3 + c].abs_diff(src[i * 3 + c]));
                }
            }
        }
        assert_eq!(max_untouched_diff, 0, "untouched pixels must stay 100% bit-exact");

        // 2. Edited midtone interior's measured grain sigma converges close to sigma_src!
        let measured_out_sigma = measure_patch_sigma(&out, w, h, 102, 166, 170, 218);
        assert!(
            (measured_out_sigma - profile.sigma_src).abs() < 2.2,
            "edited interior grain sigma ({measured_out_sigma:.2}) should match source ({:.2})",
            profile.sigma_src
        );

        // 3. Grain rolls off cleanly in pure blacks and clipped whites (away from 2px blur border).
        let mut max_black_val = 0u8;
        let mut min_white_val = 255u8;
        for y in 166..186 {
            for x in 182..218 {
                let p = (y * w + x) * 3;
                max_black_val = max_black_val.max(out[p]).max(out[p + 1]).max(out[p + 2]);
            }
        }
        for y in 198..218 {
            for x in 182..218 {
                let p = (y * w + x) * 3;
                min_white_val = min_white_val.min(out[p]).min(out[p + 1]).min(out[p + 2]);
            }
        }
        assert_eq!(max_black_val, 0, "grain must roll off to 0 in pure black");
        assert_eq!(min_white_val, 255, "grain must roll off to 0 in clipped white");
    }

    #[test]
    fn video_temporal_grain_is_uncorrelated_across_frames_and_ema_smooths_spikes() {
        let (w, h) = (160usize, 160usize);
        let prof = GrainProfile {
            sigma_src: 7.5,
            sigma_add: 7.5,
            blur_mix: 0.45,
            zone_scales: [1.0, 1.0, 1.0],
            ..Default::default()
        };
        let mut f0 = vec![128.0_f32; w * h * 3];
        let mut f1 = vec![128.0_f32; w * h * 3];
        apply_correlated_grain_bbox(&mut f0, 0, 0, w, h, &prof, GRAIN_IMAGE_SEED ^ 0, false);
        apply_correlated_grain_bbox(&mut f1, 0, 0, w, h, &prof, GRAIN_IMAGE_SEED ^ 1, false);

        let mut dot = 0.0_f64;
        let mut n0 = 0.0_f64;
        let mut n1 = 0.0_f64;
        for i in 0..(w * h) {
            let a = f64::from(f0[i * 3] - 128.0);
            let b = f64::from(f1[i * 3] - 128.0);
            dot += a * b;
            n0 += a * a;
            n1 += b * b;
        }
        let corr = dot / (n0.sqrt() * n1.sqrt()).max(1e-9);
        assert!(
            corr.abs() < 0.15,
            "consecutive video frames must have uncorrelated moving grain, got corr={corr:.4}"
        );

        let mut smoother = TemporalGrainSmoother::new(GRAIN_VIDEO_EMA_ALPHA);
        let steady = GrainProfile {
            sigma_src: 5.0,
            sigma_add: 5.0,
            softness_blend: 0.20,
            sharp_src: 0.20,
            sharp_gen: 0.34,
            ..Default::default()
        };
        let spike = GrainProfile {
            sigma_src: 15.0,
            sigma_add: 15.0,
            softness_blend: 0.55,
            sharp_src: 0.20,
            sharp_gen: 0.50,
            ..Default::default()
        };
        let s0 = smoother.update(steady);
        assert!((s0.sigma_add - 5.0).abs() < 1e-5, "frame 0 must initialize directly");
        let s1 = smoother.update(steady);
        assert!((s1.sigma_add - 5.0).abs() < 1e-5);
        let s_spike = smoother.update(spike);
        assert!(
            (s_spike.sigma_add - 7.0).abs() < 1e-4,
            "EMA must dampen abrupt spike from 15.0 -> 7.0, got {}",
            s_spike.sigma_add
        );
        assert!(
            (s_spike.softness_blend - 0.27).abs() < 1e-4,
            "EMA must dampen softness spike from 0.55 -> 0.27, got {}",
            s_spike.softness_blend
        );
        let s_recover = smoother.update(steady);
        assert!(
            s_recover.sigma_add < s_spike.sigma_add && (s_recover.sigma_add - 6.6).abs() < 1e-4,
            "EMA must recover smoothly after single-frame spike, got {}",
            s_recover.sigma_add
        );
    }

    #[test]
    fn periodic_structured_checkerboard_pattern_is_rejected_as_non_grain() {
        let (w, h) = (192usize, 192usize);
        let mut src = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 3;
                let v = if ((x / 2) + (y / 2)) % 2 == 0 { 140u8 } else { 116u8 };
                src[p] = v;
                src[p + 1] = v;
                src[p + 2] = v;
            }
        }
        let mut edited = src.clone();
        let alpha = make_center_alpha(w, h);
        for y in (h / 3)..(2 * h / 3) {
            for x in (w / 3)..(2 * w / 3) {
                let p = (y * w + x) * 3;
                edited[p] = 60;
                edited[p + 1] = 120;
                edited[p + 2] = 180;
            }
        }
        let profile = estimate_grain_profile_rgb8(&src, &edited, w, h, &alpha);
        assert_eq!(
            profile.sigma_add, 0.0,
            "2x2 periodic checkerboard must be rejected as structured texture, not grain: {profile:?}"
        );
    }

    #[test]
    fn coarse_35mm_film_grain_detects_coarse_clumps_and_matches_end_to_end_image_and_video_snapback() {
        use crate::edit_preserve::{KeepUnchangedConfig, SourceImage, preserve_unchanged_rgb8};
        use crate::video_composite::{VideoCompositeConfig, composite_video_rgb8_frames};

        // 1. Image Snapback E2E with coarse 35mm film grain (σ = 7.0, 5-tap clump) on source + clean edit.
        let (w, h) = (256usize, 256usize);
        let mut src = make_clean_plate(w, h);
        add_synthetic_film_grain(&mut src, w, h, 7.0, 0.70, true, 0xBEEF);

        let mut edited = src.clone();
        for y in 88..168 {
            for x in 88..168 {
                let p = (y * w + x) * 3;
                edited[p] = 45;
                edited[p + 1] = 135;
                edited[p + 2] = 195;
            }
        }
        let pic = SourceImage::rgb8(w, h, src.clone()).unwrap();
        let cfg_snap = KeepUnchangedConfig {
            measure_side: 256,
            ..KeepUnchangedConfig::snapback()
        };
        let (snapped, kept) = preserve_unchanged_rgb8(&pic, &edited, w, h, &cfg_snap).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);
        assert!(
            kept.grain_added_sigma > 4.0,
            "expected coarse 35mm grain match to activate on clean edit, got {kept:?}"
        );
        // Untouched corners remain 100% bit-exact.
        for &(tx, ty) in &[(8, 8), (244, 8), (8, 244), (244, 244)] {
            let p = (ty * w + tx) * 3;
            assert_eq!(&snapped[p..p + 3], &src[p..p + 3]);
        }

        // 2. Video Snapback E2E with moving per-frame film grain across 6 frames:
        //    report populates `grain_added_sigma > 0`, untouched pixels stay bit-exact, and
        //    consecutive frames get uncorrelated moving grain inside the edited subject.
        let (vw, vh) = (256usize, 144usize);
        let n_frames = 6usize;
        let orig_frames: Vec<Vec<u8>> = (0..n_frames)
            .map(|t| {
                let mut f = make_clean_plate(vw, vh);
                add_synthetic_film_grain(&mut f, vw, vh, 6.5, 0.55, false, 0xCAFE ^ (t as u64));
                f
            })
            .collect();
        let gen_frames: Vec<Vec<u8>> = orig_frames
            .iter()
            .map(|orig| {
                let mut g = orig.clone();
                for y in 40..104 {
                    for x in 96..160 {
                        let p = (y * vw + x) * 3;
                        g[p] = 210;
                        g[p + 1] = 64;
                        g[p + 2] = 52;
                    }
                }
                g
            })
            .collect();
        let orig_refs: Vec<&[u8]> = orig_frames.iter().map(Vec::as_slice).collect();
        let gen_refs: Vec<&[u8]> = gen_frames.iter().map(Vec::as_slice).collect();
        let (out_opt, rep) = composite_video_rgb8_frames(
            &orig_refs,
            (vw as u32, vh as u32),
            &gen_refs,
            (vw as u32, vh as u32),
            &VideoCompositeConfig::auto(),
        )
        .unwrap();
        assert!(!rep.bypassed, "unexpected video bypass: {rep:?}");
        assert!(
            rep.grain_added_sigma > 3.5,
            "expected video report grain_added_sigma > 3.5, got {rep:?}"
        );
        let out_frames = out_opt.unwrap();
        // Untouched corner stays 100% bit-exact across all frames.
        for t in 0..n_frames {
            assert_eq!(&out_frames[t][0..3], &orig_frames[t][0..3]);
        }
        // Consecutive frames' added grain inside the clean edited patch must be uncorrelated!
        let mut dot = 0.0_f64;
        let mut n0 = 0.0_f64;
        let mut n1 = 0.0_f64;
        for y in 52..92 {
            for x in 108..148 {
                let p = (y * vw + x) * 3;
                let a = f64::from(out_frames[2][p]) - 210.0;
                let b = f64::from(out_frames[3][p]) - 210.0;
                dot += a * b;
                n0 += a * a;
                n1 += b * b;
            }
        }
        let corr = dot / (n0.sqrt() * n1.sqrt()).max(1e-9);
        assert!(
            corr.abs() < 0.20,
            "video edited patch grain must move across frames (|corr| < 0.20), got {corr:.4}"
        );
    }
}
