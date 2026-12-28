//! Shared pure-Rust `keep_unchanged` edit-preservation post-processing across image edit models.
//!
//! Mirrors `packages/qwen-image-2/qwen_image_2/keep.py` (`se-153`):
//! - **Opaque-only & framing guards:** skips transparently when either the source picture or
//!   decoded canvas has transparency (`mean(alpha < 0.5) > 0.001`), aspect ratio differs by
//!   `> 0.04` (`KEEP_RATIO_TOLERANCE`), or canvas upscales the source by `> 1.25×`
//!   (`KEEP_MAX_UPSCALE`).
//! - **512 px Edge Phase-Correlation Alignment:** 2D power-of-2 zero-padded `f32` real-to-complex
//!   radix-2 Cooley-Tukey FFT phase correlation on Hann-windowed gradient magnitudes, searching 25
//!   isotropic scales `1 + step/400` (`step in -12..=12`) followed by per-axis `±15/1000` scale
//!   refinement in parallel via Rayon, moving the output only when normalized edge correlation
//!   improves by at least `0.02` (`KEEP_ALIGNED_GAIN`). A result that lies farther off than drift does (`KEEP_MAX_MOVE`)
//!   was framed anew: it's left as the model made it.
//! - **CIE76 Lab ΔE Change Mask & Colour Drift Fit:** Gaussian-blurred (`sigma = 2.0`) sRGB->D65
//!   CIE Lab difference (`STILL = 6.0`, `CHANGED = 10.0`, `MIN_STILL = 0.08`,
//!   `GLOBAL_FRACTION = 0.85`), per-channel linear gain (`[0.8, 1.25]`) + offset fit on still
//!   pixels with global relight guard (`GLOBAL_SHIFT = 8.0`).
//! - **Exact 2D L2 EDT Smoothstep Feather & CIE-Lab Ring Shade-Match (`cr-667`):** replaces square
//!   box dilation + Gaussian blur with an exact `O(W·H)` Felzenszwalb-Huttenlocher 2D L2 Euclidean
//!   distance transform + cubic smoothstep feather (`t * t * (3 - 2*t)`) on the measurement grid
//!   (auto-scaling cleanly from 1 MP → 4 MP → 16 MP at `~3%` of longest side: ~30 px at 1K,
//!   ~60 px at 2K, ~120 px at 4K), optional CIE-Lab (D65) boundary-ring shade-matching
//!   (eliminating localized exposure/contrast steps at the edit boundary), and an optional
//!   lightweight 2-band frequency blend that keeps original high-frequency skin/fabric/hair detail
//!   razor-sharp across the outer feather ring while blending low-frequency tone/shadow smoothly.

use std::f64::consts::PI;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::latent_roi::{LatentRoiGate, PixelRoiProjection};
use crate::{MediaError, Result};

/// Maximum relative aspect-ratio difference before framing counts as changed (`keep.py::RATIO_TOLERANCE`).
pub const KEEP_RATIO_TOLERANCE: f64 = 0.04;
/// Maximum sqrt-area upscale factor from source to canvas (`keep.py::MAX_UPSCALE`).
pub const KEEP_MAX_UPSCALE: f64 = 1.25;
/// Canonical longest measurement side for alignment and change detection (`keep.py::MEASURE_SIDE`).
pub const KEEP_MEASURE_SIDE: usize = 512;
/// Minimum normalized edge-correlation gain before applying alignment warp (`keep.py::ALIGNED_GAIN`).
pub const KEEP_ALIGNED_GAIN: f64 = 0.02;
/// How far a result's farthest corner may lie from its original's, each direction as a part of its own side, and still count as drift. Edits whose
/// framing stays lie within 1.7 %, ones framed anew beyond 2.6 %, most of them beyond 7 % (cr-667: 184 results of all image models).
pub const KEEP_MAX_MOVE: f64 = 0.02;
/// CIE76 ΔE threshold above which a blurred region counts as edited (`keep.py::CHANGED_DELTA_E`).
pub const KEEP_CHANGED_DELTA_E: f32 = 10.0;
/// CIE76 ΔE threshold below which a pixel fits colour-drift correction (`keep.py::STILL_DELTA_E`).
pub const KEEP_STILL_DELTA_E: f32 = 6.0;
/// Changed-canvas fraction above which an edit is global and bypassed (`keep.py::GLOBAL_FRACTION`).
pub const KEEP_GLOBAL_FRACTION: f64 = 0.85;
/// Minimum still fraction required to fit colour correction (`keep.py::MIN_STILL`).
pub const KEEP_MIN_STILL: f64 = 0.08;
/// Mean Lab colour shift (ΔE) above which an edit is a relight and bypassed (`keep.py::GLOBAL_SHIFT`).
pub const KEEP_GLOBAL_SHIFT: f64 = 8.0;
/// Fraction of pixels with opacity `< 0.5` above which an image counts as transparent (`keep.py::TRANSPARENT`).
pub const KEEP_TRANSPARENT_THRESHOLD: f64 = 0.001;
/// Change-mask half-feather scale as a fraction of longest measurement side (`keep.py::GROW`).
/// Total L2 EDT reach (`core_pad + smoothstep_feather`) is `2 * grow_fraction` = `~3%` of longest
/// side (~30 px at 1024 px, ~61 px at 2048 px, ~123 px at 4096 px).
pub const KEEP_GROW_FRACTION: f64 = 0.015;
/// Canonical total L2 EDT smoothstep reach as a fraction of longest measurement side (`2 * GROW`).
pub const KEEP_FEATHER_FRACTION: f64 = 2.0 * KEEP_GROW_FRACTION;
/// Blur sigma applied before CIE76 Lab ΔE measurement (`keep.py`, `sigma = 2.0`).
pub const KEEP_BLUR_SIGMA: f32 = 2.0;
/// Low-pass Gaussian sigma (in measurement-grid pixels) used by 2-band frequency blending.
const KEEP_TWO_BAND_LOWPASS_SIGMA: f32 = 1.5;
/// High-frequency transition width as a fraction of the smoothstep feather radius (`~16 px` at 2K).
const KEEP_HIGH_BAND_FEATHER_RATIO: f32 = 0.35;

/// Source picture passed to [`keep_unchanged`] (interleaved HWC `u8`, 3=RGB8 or 4=RGBA8).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceImage {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub pixels: Vec<u8>,
}

impl SourceImage {
    pub fn rgb8(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MediaError::Config("SourceImage RGB8 size overflow".into()))?;
        if width == 0 || height == 0 || pixels.len() != expected {
            return Err(MediaError::Config(format!(
                "invalid SourceImage RGB8 {width}x{height}: got {} bytes, expected {expected}",
                pixels.len()
            )));
        }
        Ok(Self {
            width,
            height,
            channels: 3,
            pixels,
        })
    }

    pub fn rgba8(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MediaError::Config("SourceImage RGBA8 size overflow".into()))?;
        if width == 0 || height == 0 || pixels.len() != expected {
            return Err(MediaError::Config(format!(
                "invalid SourceImage RGBA8 {width}x{height}: got {} bytes, expected {expected}",
                pixels.len()
            )));
        }
        Ok(Self {
            width,
            height,
            channels: 4,
            pixels,
        })
    }

    pub fn from_rgb8(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self> {
        Self::rgb8(width, height, pixels)
    }

    pub fn from_rgba8(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self> {
        Self::rgba8(width, height, pixels)
    }
}

/// Summary report returned by [`keep_unchanged`] (matches `keep.py::Kept`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Kept {
    /// Fraction of the canvas filled with the source picture's own pixels (`0.0..=1.0`).
    pub fraction: f64,
    /// Geometric mean alignment scale `sqrt(sx * sy)`.
    pub scale: f64,
    /// Alignment translation in full-canvas pixels `(dx_px, dy_px)`.
    pub shift: (f64, f64),
    /// Non-empty bypass reason when `keep_unchanged` left `decoded` untouched.
    pub skipped: Option<String>,
    /// Active coarse latent cell fraction reported by [`KeepUnchangedConfig::outer_roi_gate`]
    /// when a latent-guided outer gate was supplied (`cr-766`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_gate_active_fraction: Option<f32>,
}

/// Tunable configuration for [`keep_unchanged_with_config`] (`Default` preserves `keep.py`
/// single-band exact-foreground semantics; [`KeepUnchangedConfig::snapback`] enables Ideogram 4.6
/// CIE-Lab boundary-ring shade-matching + 2-band frequency blending for localized in-place edits).
#[derive(Debug, Clone, PartialEq)]
pub struct KeepUnchangedConfig {
    pub ratio_tolerance: f64,
    pub max_upscale: f64,
    pub measure_side: usize,
    pub aligned_gain: f64,
    pub max_move: f64,
    pub changed_delta_e: f32,
    pub still_delta_e: f32,
    pub global_fraction: f64,
    pub min_still: f64,
    pub global_shift: f64,
    pub transparent_threshold: f64,
    pub grow_fraction: f64,
    pub blur_sigma: f32,
    /// Enable CIE-Lab (D65) boundary-ring shade-matching on the transition ring around `core`.
    pub shade_match: bool,
    /// Enable lightweight 2-band frequency blending (wide low-frequency smoothstep + tight
    /// high-frequency cutover so outer feather bands never soften fine skin/fabric texture).
    pub two_band_blend: bool,
    /// Optional latent-space outer ROI gate (`cr-766`): pixels strictly outside the projected
    /// dilated gate are guaranteed untouched (`α ≡ 0.0`, direct native source copy), while
    /// `global_bypass == true` bypasses Snapback immediately without pixel diffing.
    pub outer_roi_gate: Option<LatentRoiGate>,
}

impl Default for KeepUnchangedConfig {
    fn default() -> Self {
        Self {
            ratio_tolerance: KEEP_RATIO_TOLERANCE,
            max_upscale: KEEP_MAX_UPSCALE,
            measure_side: KEEP_MEASURE_SIDE,
            aligned_gain: KEEP_ALIGNED_GAIN,
            max_move: KEEP_MAX_MOVE,
            changed_delta_e: KEEP_CHANGED_DELTA_E,
            still_delta_e: KEEP_STILL_DELTA_E,
            global_fraction: KEEP_GLOBAL_FRACTION,
            min_still: KEEP_MIN_STILL,
            global_shift: KEEP_GLOBAL_SHIFT,
            transparent_threshold: KEEP_TRANSPARENT_THRESHOLD,
            grow_fraction: KEEP_GROW_FRACTION,
            blur_sigma: KEEP_BLUR_SIGMA,
            shade_match: false,
            two_band_blend: false,
            outer_roi_gate: None,
        }
    }
}

impl KeepUnchangedConfig {
    /// Canonical drift-less localized edit snapback configuration (`cr-667`):
    /// 512 px FFT edge alignment + global/relight/framing/upscale/alpha auto-bypass + exact 2D L2
    /// EDT smoothstep feather (`~3%` of longest side) + CIE-Lab (D65) boundary-ring shade-matching
    /// + 2-band high-frequency-preserving feather blend.
    pub fn snapback() -> Self {
        Self {
            shade_match: true,
            two_band_blend: true,
            ..Self::default()
        }
    }

    /// Attach a latent-space outer ROI gate (`cr-766`) to this Snapback configuration.
    pub fn with_outer_roi_gate(mut self, gate: LatentRoiGate) -> Self {
        self.outer_roi_gate = Some(gate);
        self
    }
}

fn outer_gate_bypass_reason(gate: &LatentRoiGate) -> String {
    match gate.bypass_reason {
        Some(r) => format!("latent outer ROI gate detected global edit ({})", r.as_str()),
        None => "latent outer ROI gate detected global edit".into(),
    }
}

/// Returns `true` when more than `KEEP_TRANSPARENT_THRESHOLD` (`0.001`) of pixels have opacity
/// strictly below `0.5` (`keep.py::transparent`).
pub fn is_transparent(opacity: &[f32]) -> bool {
    is_transparent_with_threshold(opacity, KEEP_TRANSPARENT_THRESHOLD)
}

fn is_transparent_with_threshold(opacity: &[f32], threshold: f64) -> bool {
    if opacity.is_empty() {
        return false;
    }
    let under_half = opacity.iter().filter(|&&a| a < 0.5).count();
    (under_half as f64 / opacity.len() as f64) > threshold
}

/// Preserve `picture`'s own pixels wherever `decoded` (`[C, H, W]` F32 in `[-1, 1]`, `C = 3` or
/// `4`) left the picture unchanged, using the canonical `keep.py` parameters (`MEASURE_SIDE = 512`).
pub fn keep_unchanged(
    picture: &SourceImage,
    decoded_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<(Vec<f32>, Kept)> {
    keep_unchanged_with_config(
        picture,
        decoded_chw,
        channels,
        height,
        width,
        &KeepUnchangedConfig::default(),
    )
}

enum KeepPlan {
    Bypass {
        reason: String,
        scale: f64,
        shift: (f64, f64),
    },
    KeepAllSource {
        source: Vec<f32>,
        scale: f64,
        shift: (f64, f64),
    },
    Blend {
        source: Vec<f32>,
        warped_full: Option<Vec<f32>>,
        mask_full: Vec<f32>,
        mask_high_full: Option<Vec<f32>>,
        low_diff_small: Option<(Vec<f32>, usize, usize)>,
        lab_shift: Option<[f32; 3]>,
        full_gate: Option<PixelRoiProjection>,
        scale: f64,
        shift: (f64, f64),
        aligned_identity: bool,
        fraction: f64,
    },
}

fn validate_source_image(picture: &SourceImage) -> Result<()> {
    if picture.width == 0
        || picture.height == 0
        || (picture.channels != 3 && picture.channels != 4)
        || picture
            .width
            .checked_mul(picture.height)
            .and_then(|p| p.checked_mul(picture.channels))
            != Some(picture.pixels.len())
    {
        return Err(MediaError::Config(format!(
            "keep_unchanged invalid SourceImage {}x{}x{} ({} bytes)",
            picture.width,
            picture.height,
            picture.channels,
            picture.pixels.len()
        )));
    }
    Ok(())
}

fn compute_keep_plan(
    picture: &SourceImage,
    output: &[f32],
    height: usize,
    width: usize,
    outpaint_mask: Option<&[u8]>,
    cfg: &KeepUnchangedConfig,
) -> Result<KeepPlan> {
    if let Some(gate) = cfg.outer_roi_gate.as_ref() {
        gate.validate()?;
        if gate.global_bypass {
            return Ok(KeepPlan::Bypass {
                reason: outer_gate_bypass_reason(gate),
                scale: 1.0,
                shift: (0.0, 0.0),
            });
        }
    }
    let hw = height * width;
    let valid_full_count = if let Some(mask) = outpaint_mask {
        if mask.len() != hw {
            return Err(MediaError::Geometry(format!(
                "keep_unchanged outpaint_mask len {} != {width}x{height} ({hw})",
                mask.len()
            )));
        }
        let cnt = mask.iter().filter(|&&m| m == 0).count();
        if cnt == 0 {
            return Ok(KeepPlan::Bypass {
                reason: "the outpaint mask has no valid interior overlap".into(),
                scale: 1.0,
                shift: (0.0, 0.0),
            });
        }
        cnt
    } else {
        hw
    };

    // 1. Opaque-only source guard.
    if picture.channels == 4 {
        let (alpha_under, denom) =
            if let Some(mask) = outpaint_mask && picture.width == width && picture.height == height {
                let under = picture
                    .pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(mask.iter())
                    .filter(|&(px, &m)| m == 0 && (f32::from(px[3]) / 255.0) < 0.5)
                    .count();
                (under, valid_full_count)
            } else {
                let under = picture
                    .pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|px| (f32::from(px[3]) / 255.0) < 0.5)
                    .count();
                (under, picture.width * picture.height)
            };
        if (alpha_under as f64 / denom as f64) > cfg.transparent_threshold {
            return Ok(KeepPlan::Bypass {
                reason: "the picture has transparency".into(),
                scale: 1.0,
                shift: (0.0, 0.0),
            });
        }
    }

    // 2. Framing / aspect ratio & max upscale guards.
    let pic_ratio = picture.width as f64 / picture.height as f64;
    let out_ratio = width as f64 / height as f64;
    if (pic_ratio / out_ratio - 1.0).abs() > cfg.ratio_tolerance {
        return Ok(KeepPlan::Bypass {
            reason: "the framing changed".into(),
            scale: 1.0,
            shift: (0.0, 0.0),
        });
    }
    let area_scale =
        ((width as f64 * height as f64) / (picture.width as f64 * picture.height as f64)).sqrt();
    if area_scale > cfg.max_upscale {
        return Ok(KeepPlan::Bypass {
            reason: "the picture is smaller than the canvas".into(),
            scale: 1.0,
            shift: (0.0, 0.0),
        });
    }

    // 3. Composite source over white -> zero-stretch cover-crop Lanczos-3 resize to (width, height) -> [3, H, W] in [0, 1].
    let src_rgb_orig = composite_over_white_chw(picture);
    let source = if picture.width == width && picture.height == height {
        src_rgb_orig
    } else {
        crate::resize::resize_cover_crop_lanczos3_chw_f32(
            &src_rgb_orig,
            3,
            picture.height,
            picture.width,
            height,
            width,
        )?
    };

    // Fast path: empty latent outer ROI gate (`z_out == z_src`, 0 active cells) -> preserve 100%
    // of original source pixels without FFT, blur, Lab, or EDT work (`cr-766`).
    if cfg
        .outer_roi_gate
        .as_ref()
        .is_some_and(LatentRoiGate::is_empty)
    {
        return Ok(KeepPlan::KeepAllSource {
            source,
            scale: 1.0,
            shift: (0.0, 0.0),
        });
    }

    // 4. Downsample to measurement resolution (max side = cfg.measure_side).
    let (sh, sw) = measurement_dims(height, width, cfg.measure_side);
    let meas_gate = cfg
        .outer_roi_gate
        .as_ref()
        .filter(|g| !g.global_bypass && !g.is_all_active())
        .map(|g| g.project_to_scaled_grid(sw, sh, width, height));
    if meas_gate.as_ref().is_some_and(PixelRoiProjection::is_empty) {
        return Ok(KeepPlan::KeepAllSource {
            source,
            scale: 1.0,
            shift: (0.0, 0.0),
        });
    }
    let small_source = crate::resize::resize_area_chw_f32(&source, 3, height, width, sh, sw)?;
    let small_output = crate::resize::resize_area_chw_f32(output, 3, height, width, sh, sw)?;
    let shw = sh * sw;
    let valid_small =
        outpaint_mask.map(|mask| downsample_valid_interior_mask(mask, height, width, sh, sw));
    let valid_count = match valid_small.as_deref() {
        Some(valid) => {
            let cnt = valid.iter().filter(|&&v| v).count();
            if cnt == 0 {
                return Ok(KeepPlan::Bypass {
                    reason: "the outpaint mask has no valid interior overlap".into(),
                    scale: 1.0,
                    shift: (0.0, 0.0),
                });
            }
            cnt
        }
        None => shw,
    };
    let is_valid = |i: usize| -> bool { valid_small.as_deref().is_none_or(|v| v[i]) };

    // 5. Phase-correlation alignment over isotropic & per-axis scale candidates (excluding
    //    synthetic outpaint margins when `outpaint_mask` is present).
    let (mut sx, mut sy, mut tx, mut ty, closer) =
        align_edges_masked(&small_source, &small_output, sh, sw, valid_small.as_deref());
    if closer < cfg.aligned_gain {
        sx = 1.0;
        sy = 1.0;
        tx = 0.0;
        ty = 0.0;
    }
    let aligned_identity = sx == 1.0 && sy == 1.0 && tx == 0.0 && ty == 0.0;
    let scale = (sx * sy).sqrt();
    let shift = (tx * (width as f64) * 0.5, ty * (height as f64) * 0.5);
    let corner = (((sx - 1.0).abs() + tx.abs()) * 0.5).hypot(((sy - 1.0).abs() + ty.abs()) * 0.5);
    if corner > cfg.max_move {
        return Ok(KeepPlan::Bypass { reason: "the framing changed".into(), scale, shift });
    }

    // 6. CIE76 Lab ΔE on normalized-masked Gaussian-blurred measurement images + channel
    //    gain/offset fit strictly over valid interior pixels (`mask == 0`).
    let lab_source = rgb_to_lab_chw(
        &gaussian_blur_chw_masked(
            &small_source,
            3,
            sh,
            sw,
            cfg.blur_sigma,
            valid_small.as_deref(),
        )?,
        sh,
        sw,
    );
    let moved = warp_chw(
        &small_output,
        3,
        sh,
        sw,
        sx,
        sy,
        tx,
        ty,
        WarpMode::Bilinear,
    );
    let lab_moved = rgb_to_lab_chw(
        &gaussian_blur_chw_masked(&moved, 3, sh, sw, cfg.blur_sigma, valid_small.as_deref())?,
        sh,
        sw,
    );

    let mut still_indices = Vec::with_capacity(valid_count);
    for i in 0..shw {
        if !is_valid(i) {
            continue;
        }
        let dl = lab_moved[i] - lab_source[i];
        let da = lab_moved[shw + i] - lab_source[shw + i];
        let db = lab_moved[2 * shw + i] - lab_source[2 * shw + i];
        let de = (dl * dl + da * da + db * db).sqrt();
        if de < cfg.still_delta_e {
            still_indices.push(i);
        }
    }
    if (still_indices.len() as f64 / valid_count as f64) < cfg.min_still {
        return Ok(KeepPlan::Bypass {
            reason: "the edit changed most of the picture".into(),
            scale,
            shift,
        });
    }

    let n_still = still_indices.len() as f64;
    let mut gain = [1.0_f64; 3];
    let mut offset = [0.0_f64; 3];
    for c in 0..3 {
        let base = c * shw;
        let mut mx = 0.0_f64;
        let mut my = 0.0_f64;
        for &i in &still_indices {
            mx += f64::from(moved[base + i]);
            my += f64::from(small_source[base + i]);
        }
        mx /= n_still;
        my /= n_still;
        let mut cov = 0.0_f64;
        let mut var_x = 0.0_f64;
        for &i in &still_indices {
            let dx = f64::from(moved[base + i]) - mx;
            let dy = f64::from(small_source[base + i]) - my;
            cov += dx * dy;
            var_x += dx * dx;
        }
        cov /= n_still;
        var_x = (var_x / n_still).max(1e-6);
        let g = (cov / var_x).clamp(0.8, 1.25);
        gain[c] = g;
        offset[c] = my - g * mx;
    }

    let mut corrected = vec![0.0_f32; 3 * shw];
    let mut mean_moved = [0.0_f64; 3];
    let mut mean_corr = [0.0_f64; 3];
    for c in 0..3 {
        let base = c * shw;
        let g = gain[c] as f32;
        let off = offset[c] as f32;
        for i in 0..shw {
            let mv = moved[base + i];
            let cv = (mv * g + off).clamp(0.0, 1.0);
            corrected[base + i] = cv;
            if is_valid(i) {
                mean_moved[c] += f64::from(mv);
                mean_corr[c] += f64::from(cv);
            }
        }
        mean_moved[c] /= valid_count as f64;
        mean_corr[c] /= valid_count as f64;
    }

    let lab_mean_corr = rgb_pixel_to_lab([
        mean_corr[0] as f32,
        mean_corr[1] as f32,
        mean_corr[2] as f32,
    ]);
    let lab_mean_moved = rgb_pixel_to_lab([
        mean_moved[0] as f32,
        mean_moved[1] as f32,
        mean_moved[2] as f32,
    ]);
    let drift = {
        let dl = f64::from(lab_mean_corr[0] - lab_mean_moved[0]);
        let da = f64::from(lab_mean_corr[1] - lab_mean_moved[1]);
        let db = f64::from(lab_mean_corr[2] - lab_mean_moved[2]);
        (dl * dl + da * da + db * db).sqrt()
    };
    if drift > cfg.global_shift {
        return Ok(KeepPlan::Bypass {
            reason: format!("the colour moved by {drift:.0} ΔE, a relight"),
            scale,
            shift,
        });
    }

    let lab_corr = rgb_to_lab_chw(
        &gaussian_blur_chw_masked(
            &corrected,
            3,
            sh,
            sw,
            cfg.blur_sigma,
            valid_small.as_deref(),
        )?,
        sh,
        sw,
    );
    // Also guard against zero-mean contrast/relight boosts (where mean RGB didn't move, e.g.
    // opposite pink/cyan rim light or heavy S-curve contrast relight, yet per-pixel corrected
    // Lab shifted significantly across the valid interior).
    let mut sum_corr_shift = 0.0_f64;
    for i in 0..shw {
        if !is_valid(i) {
            continue;
        }
        let dl = f64::from(lab_corr[i] - lab_moved[i]);
        let da = f64::from(lab_corr[shw + i] - lab_moved[shw + i]);
        let db = f64::from(lab_corr[2 * shw + i] - lab_moved[2 * shw + i]);
        sum_corr_shift += (dl * dl + da * da + db * db).sqrt();
    }
    let pixel_drift = sum_corr_shift / valid_count as f64;
    let effective_drift = drift.max(pixel_drift);
    if effective_drift > cfg.global_shift {
        return Ok(KeepPlan::Bypass {
            reason: format!("the colour moved by {effective_drift:.0} ΔE, a relight"),
            scale,
            shift,
        });
    }

    // What the shift uncovers at an edge has nothing to compare: it goes with the nearest that has.
    let covered = |n: usize, scale: f64, shift: f64| -> Vec<usize> {
        let inside = |i: usize| (-1e-6..=(n - 1) as f64 + 1e-6).contains(&read_at_free(i, n, scale, shift));
        let (first, last) = ((0..n).find(|&i| inside(i)).unwrap_or(0), (0..n).rfind(|&i| inside(i)).unwrap_or(n - 1));
        (0..n).map(|i| i.clamp(first, last)).collect()
    };
    let (rows, columns) = (covered(sh, sy, ty), covered(sw, sx, tx));
    let mut core = vec![false; shw];
    let mut de_corr = vec![0.0_f32; shw];
    let mut changed_count = 0usize;
    for i in 0..shw {
        if !is_valid(i) {
            continue;
        }
        let at = rows[i / sw] * sw + columns[i % sw];
        let dl = lab_corr[at] - lab_source[at];
        let da = lab_corr[shw + at] - lab_source[shw + at];
        let db = lab_corr[2 * shw + at] - lab_source[2 * shw + at];
        let de = (dl * dl + da * da + db * db).sqrt();
        de_corr[i] = de;
        if de > cfg.changed_delta_e
            && meas_gate
                .as_ref()
                .is_none_or(|mg| mg.contains_pixel(i % sw, i / sw))
        {
            core[i] = true;
            changed_count += 1;
        }
    }
    if (changed_count as f64 / valid_count as f64) > cfg.global_fraction {
        return Ok(KeepPlan::Bypass {
            reason: "the edit changed most of the picture".into(),
            scale,
            shift,
        });
    }

    // Fast path: nothing inside the valid interior exceeded `changed_delta_e` -> preserve 100%
    // of original interior pixels!
    if changed_count == 0 {
        return Ok(KeepPlan::KeepAllSource {
            source,
            scale,
            shift,
        });
    }

    // 7. Exact 2D Felzenszwalb-Huttenlocher L2 EDT + cubic smoothstep feather on measurement grid.
    //    Total reach = `2 * grow_fraction * long_meas` (~3% of longest side: ~30 px @ 1K,
    //    ~61 px @ 2K, ~123 px @ 4K): inner 25% is isotropic L2 `core_pad` (alpha = 1.0, protecting
    //    tight object edges & cast shadows), outer 75% is C¹ cubic smoothstep `t*t*(3 - 2*t)`
    //    with compact support (exact 0.0 outside `total_reach` -> bit-exact source copy!).
    let dist_sq = euclidean_distance_transform_sq(&core, sw, sh);
    let long_meas = sh.max(sw) as f64;
    let total_reach = (2.0 * cfg.grow_fraction.max(0.0) * long_meas) as f32;
    let core_pad = total_reach * 0.25;
    let feather = (total_reach - core_pad).max(0.0);

    let mut alpha_low_small = vec![0.0_f32; shw];
    if total_reach > 0.0 && feather > 0.0 {
        let inv_feather = 1.0 / feather;
        for i in 0..shw {
            if core[i] {
                alpha_low_small[i] = 1.0;
            } else {
                let d = dist_sq[i].sqrt();
                if d <= core_pad {
                    alpha_low_small[i] = 1.0;
                } else if d < total_reach {
                    let t = (1.0 - (d - core_pad) * inv_feather).clamp(0.0, 1.0);
                    alpha_low_small[i] = t * t * (3.0 - 2.0 * t);
                }
            }
        }
    } else {
        for i in 0..shw {
            alpha_low_small[i] = if core[i] { 1.0 } else { 0.0 };
        }
    }
    if let Some(ref mg) = meas_gate {
        for y in 0..sh {
            if !mg.row_is_active(y) {
                alpha_low_small[y * sw..(y + 1) * sw].fill(0.0);
                continue;
            }
            let row = y * sw;
            for x in 0..sw {
                if !mg.contains_pixel(x, y) {
                    alpha_low_small[row + x] = 0.0;
                }
            }
        }
    }

    // 8. Optional CIE-Lab (D65) boundary-ring shade-matching (`cr-667`, `cr-709`):
    //    Measure local `(ΔL*, Δa*, Δb*)` ONLY on genuinely still valid-interior pixels in the
    //    outer transition ring (`!core && is_valid && core_pad < d <= total_reach && de_corr <
    //    still_delta_e`). Require at least 16 still pixels (skip cleanly otherwise — never fall
    //    back to non-still shadow/glow halos) and clamp per-channel shift to
    //    `[-still_delta_e, still_delta_e]` (`[-6.0, 6.0]` default, matching `ideogram-4-6`).
    let lab_shift = if cfg.shade_match && total_reach > 0.0 {
        let outer_r = total_reach.max(1.0);
        let outer_r_sq = outer_r * outer_r;
        let inner_r_sq = core_pad * core_pad;
        let min_ring_px = 16usize;
        let max_ch_shift = cfg.still_delta_e.max(0.0);

        let mut ring_count = 0usize;
        let (mut sum_dl, mut sum_da, mut sum_db) = (0.0_f64, 0.0_f64, 0.0_f64);
        for i in 0..shw {
            if core[i]
                || !is_valid(i)
                || dist_sq[i] <= inner_r_sq
                || dist_sq[i] > outer_r_sq
                || de_corr[i] >= cfg.still_delta_e
            {
                continue;
            }
            let olab = rgb_pixel_to_lab([moved[i], moved[shw + i], moved[2 * shw + i]]);
            let rlab = rgb_pixel_to_lab([
                small_source[i],
                small_source[shw + i],
                small_source[2 * shw + i],
            ]);
            sum_dl += f64::from(rlab[0] - olab[0]);
            sum_da += f64::from(rlab[1] - olab[1]);
            sum_db += f64::from(rlab[2] - olab[2]);
            ring_count += 1;
        }

        if ring_count >= min_ring_px {
            let inv = 1.0 / ring_count as f64;
            let dl = ((sum_dl * inv) as f32).clamp(-max_ch_shift, max_ch_shift);
            let da = ((sum_da * inv) as f32).clamp(-max_ch_shift, max_ch_shift);
            let db = ((sum_db * inv) as f32).clamp(-max_ch_shift, max_ch_shift);
            if dl.abs() >= 0.05 || da.abs() >= 0.05 || db.abs() >= 0.05 {
                Some([dl, da, db])
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    // 9. Optional 2-band frequency blend inputs (compact 512 px low-pass residual + tight
    //    high-frequency smoothstep mask so outer feather pixels preserve 100% of original
    //    skin/hair/fabric high-frequency sharpness without any softening halo).
    let (mask_high_full, low_diff_small) = if cfg.two_band_blend && feather > 0.0 {
        let high_feather = (feather * KEEP_HIGH_BAND_FEATHER_RATIO).max(0.5);
        let high_reach = core_pad + high_feather;
        let inv_high_feather = 1.0 / high_feather;
        let mut alpha_high_small = vec![0.0_f32; shw];
        for i in 0..shw {
            if core[i] {
                alpha_high_small[i] = 1.0;
            } else {
                let d = dist_sq[i].sqrt();
                if d <= core_pad {
                    alpha_high_small[i] = 1.0;
                } else if d < high_reach {
                    let t = (1.0 - (d - core_pad) * inv_high_feather).clamp(0.0, 1.0);
                    alpha_high_small[i] = t * t * (3.0 - 2.0 * t);
                }
            }
        }
        if let Some(ref mg) = meas_gate {
            for y in 0..sh {
                if !mg.row_is_active(y) {
                    alpha_high_small[y * sw..(y + 1) * sw].fill(0.0);
                    continue;
                }
                let row = y * sw;
                for x in 0..sw {
                    if !mg.contains_pixel(x, y) {
                        alpha_high_small[row + x] = 0.0;
                    }
                }
            }
        }
        let mask_high = crate::resize::bilinear_interpolate_planes_f32(
            &alpha_high_small,
            1,
            sh,
            sw,
            height,
            width,
            false,
        )?;
        let mut diff_small = vec![0.0_f32; 3 * shw];
        for i in 0..shw {
            if !is_valid(i) {
                continue;
            }
            let mut mrgb = [moved[i], moved[shw + i], moved[2 * shw + i]];
            if let Some([dl, da, db]) = lab_shift {
                let lab = rgb_pixel_to_lab(mrgb);
                mrgb = lab_pixel_to_rgb([lab[0] + dl, lab[1] + da, lab[2] + db]);
            }
            diff_small[i] = mrgb[0] - small_source[i];
            diff_small[shw + i] = mrgb[1] - small_source[shw + i];
            diff_small[2 * shw + i] = mrgb[2] - small_source[2 * shw + i];
        }
        let low_diff = gaussian_blur_chw_masked(
            &diff_small,
            3,
            sh,
            sw,
            KEEP_TWO_BAND_LOWPASS_SIGMA,
            valid_small.as_deref(),
        )?;
        (Some(mask_high), Some((low_diff, sh, sw)))
    } else {
        (None, None)
    };

    let mask_full = crate::resize::bilinear_interpolate_planes_f32(
        &alpha_low_small,
        1,
        sh,
        sw,
        height,
        width,
        false,
    )?;

    let full_gate = cfg
        .outer_roi_gate
        .as_ref()
        .filter(|g| !g.global_bypass && !g.is_all_active())
        .map(|g| g.project_to_pixel_bbox_and_mask(width, height));

    let warped_full = if aligned_identity {
        None
    } else {
        Some(warp_chw_roi(
            output,
            3,
            height,
            width,
            sx,
            sy,
            tx,
            ty,
            WarpMode::Bicubic,
            full_gate.as_ref().and_then(PixelRoiProjection::bbox),
        ))
    };
    let mean_changed: f64 = if let Some(mask) = outpaint_mask {
        let mut sum = 0.0_f64;
        for y in 0..height {
            if full_gate.as_ref().is_some_and(|fg| !fg.row_is_active(y)) {
                continue;
            }
            let row = y * width;
            for x in 0..width {
                let i = row + x;
                if mask[i] == 0 && full_gate.as_ref().is_none_or(|fg| fg.contains_pixel(x, y)) {
                    sum += f64::from(mask_full[i].clamp(0.0, 1.0));
                }
            }
        }
        sum / valid_full_count as f64
    } else if let Some(ref fg) = full_gate {
        let mut sum = 0.0_f64;
        for y in 0..height {
            if !fg.row_is_active(y) {
                continue;
            }
            let row = y * width;
            for x in 0..width {
                if fg.contains_pixel(x, y) {
                    sum += f64::from(mask_full[row + x].clamp(0.0, 1.0));
                }
            }
        }
        sum / hw as f64
    } else {
        mask_full.iter().map(|&v| f64::from(v)).sum::<f64>() / hw as f64
    };
    Ok(KeepPlan::Blend {
        source,
        warped_full,
        mask_full,
        mask_high_full,
        low_diff_small,
        lab_shift,
        full_gate,
        scale,
        shift,
        aligned_identity,
        fraction: (1.0 - mean_changed).clamp(0.0, 1.0),
    })
}

/// Preserve unchanged pixels with an explicit [`KeepUnchangedConfig`].
pub fn keep_unchanged_with_config(
    picture: &SourceImage,
    decoded_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    cfg: &KeepUnchangedConfig,
) -> Result<(Vec<f32>, Kept)> {
    validate_source_image(picture)?;
    if channels != 3 && channels != 4 {
        return Err(MediaError::Config(format!(
            "keep_unchanged expects 3 or 4 channels, got {channels}"
        )));
    }
    if height == 0 || width == 0 {
        return Err(MediaError::Config(format!(
            "keep_unchanged expects non-zero canvas, got {width}x{height}"
        )));
    }
    let expected = channels
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .ok_or_else(|| MediaError::Config("keep_unchanged canvas size overflow".into()))?;
    if decoded_chw.len() != expected {
        return Err(MediaError::Config(format!(
            "keep_unchanged decoded len {} != [{channels}, {height}, {width}] ({expected})",
            decoded_chw.len()
        )));
    }

    let hw = height * width;
    let gate_frac = cfg.outer_roi_gate.as_ref().map(|g| g.active_fraction);
    if let Some(gate) = cfg.outer_roi_gate.as_ref() {
        gate.validate()?;
        if gate.global_bypass {
            return Ok((
                decoded_chw.to_vec(),
                Kept {
                    fraction: 0.0,
                    scale: 1.0,
                    shift: (0.0, 0.0),
                    skipped: Some(outer_gate_bypass_reason(gate)),
                    latent_gate_active_fraction: gate_frac,
                },
            ));
        }
    }
    if channels > 3 {
        let dec_alpha = &decoded_chw[3 * hw..4 * hw];
        let alpha_under = dec_alpha
            .iter()
            .filter(|&&v| (v * 0.5 + 0.5) < 0.5)
            .count();
        if (alpha_under as f64 / hw as f64) > cfg.transparent_threshold {
            return Ok((
                decoded_chw.to_vec(),
                Kept {
                    fraction: 0.0,
                    scale: 1.0,
                    shift: (0.0, 0.0),
                    skipped: Some("the edit made the picture transparent".into()),
                    latent_gate_active_fraction: gate_frac,
                },
            ));
        }
    }

    let mut output = vec![0.0_f32; 3 * hw];
    for i in 0..(3 * hw) {
        output[i] = (decoded_chw[i] * 0.5 + 0.5).clamp(0.0, 1.0);
    }

    match compute_keep_plan(picture, &output, height, width, None, cfg)? {
        KeepPlan::Bypass {
            reason,
            scale,
            shift,
        } => Ok((
            decoded_chw.to_vec(),
            Kept {
                fraction: 0.0,
                scale,
                shift,
                skipped: Some(reason),
                latent_gate_active_fraction: gate_frac,
            },
        )),
        KeepPlan::KeepAllSource {
            source,
            scale,
            shift,
        } => {
            let mut out_decoded = vec![0.0_f32; channels * hw];
            for c in 0..3 {
                let base = c * hw;
                for i in 0..hw {
                    out_decoded[base + i] = source[base + i] * 2.0 - 1.0;
                }
            }
            if channels > 3 {
                out_decoded[3 * hw..4 * hw].copy_from_slice(&decoded_chw[3 * hw..4 * hw]);
            }
            Ok((
                out_decoded,
                Kept {
                    fraction: 1.0,
                    scale,
                    shift,
                    skipped: None,
                    latent_gate_active_fraction: gate_frac,
                },
            ))
        }
        KeepPlan::Blend {
            source,
            warped_full,
            mask_full,
            mask_high_full,
            low_diff_small,
            lab_shift,
            full_gate,
            scale,
            shift,
            aligned_identity: _,
            fraction,
        } => {
            let warped = warped_full.as_deref().unwrap_or(&output);
            let mut out_decoded = vec![0.0_f32; channels * hw];
            for y in 0..height {
                let row = y * width;
                if full_gate.as_ref().is_some_and(|fg| !fg.row_is_active(y)) {
                    for x in 0..width {
                        let i = row + x;
                        out_decoded[i] = source[i] * 2.0 - 1.0;
                        out_decoded[hw + i] = source[hw + i] * 2.0 - 1.0;
                        out_decoded[2 * hw + i] = source[2 * hw + i] * 2.0 - 1.0;
                    }
                    continue;
                }
                for x in 0..width {
                    let i = row + x;
                    let m_low = if full_gate.as_ref().is_none_or(|fg| fg.contains_pixel(x, y)) {
                        mask_full[i].clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let blended = if m_low <= 0.0 {
                        [source[i], source[hw + i], source[2 * hw + i]]
                    } else {
                        let m_high = mask_high_full
                            .as_deref()
                            .map_or(m_low, |mh| mh[i].clamp(0.0, m_low));
                        blend_pixel_rgb01(
                            &source,
                            warped,
                            hw,
                            i,
                            y,
                            x,
                            height,
                            width,
                            m_low,
                            m_high,
                            lab_shift,
                            low_diff_small.as_ref(),
                        )
                    };
                    out_decoded[i] = blended[0] * 2.0 - 1.0;
                    out_decoded[hw + i] = blended[1] * 2.0 - 1.0;
                    out_decoded[2 * hw + i] = blended[2] * 2.0 - 1.0;
                }
            }
            if channels > 3 {
                out_decoded[3 * hw..4 * hw].copy_from_slice(&decoded_chw[3 * hw..4 * hw]);
            }
            Ok((
                out_decoded,
                Kept {
                    fraction,
                    scale,
                    shift,
                    skipped: None,
                    latent_gate_active_fraction: gate_frac,
                },
            ))
        }
    }
}

/// Shared smart non-fighting RGB8 pixel preservation for `<edit:name>` runs across all image
/// edit models.
///
/// Mirrors [`keep_unchanged_with_config`] with identical alignment, CIE76 Lab ΔE, colour-drift
/// relight guard, and global-edit auto-bypass gates (`> 85%` changed, `> 8.0` mean Lab ΔE relight,
/// `> 4%` aspect delta, `> 1.25×` upscale, `> 0.1%` alpha), while copying `picture.pixels`
/// **bit-exact** (zero ±1 float-roundtrip drift) wherever `mask == 0.0` and dimensions match.
pub fn preserve_unchanged_rgb8(
    picture: &SourceImage,
    output_rgb: &[u8],
    width: usize,
    height: usize,
    cfg: &KeepUnchangedConfig,
) -> Result<(Vec<u8>, Kept)> {
    preserve_unchanged_rgb8_inner(picture, None, output_rgb, width, height, cfg)
}

fn preserve_unchanged_rgb8_inner(
    picture: &SourceImage,
    outpaint_mask: Option<&[u8]>,
    output_rgb: &[u8],
    width: usize,
    height: usize,
    cfg: &KeepUnchangedConfig,
) -> Result<(Vec<u8>, Kept)> {
    validate_source_image(picture)?;
    if height == 0 || width == 0 {
        return Err(MediaError::Config(format!(
            "preserve_unchanged_rgb8 expects non-zero canvas, got {width}x{height}"
        )));
    }
    let hw = width
        .checked_mul(height)
        .ok_or_else(|| MediaError::Config("preserve_unchanged_rgb8 canvas size overflow".into()))?;
    let expected = hw
        .checked_mul(3)
        .ok_or_else(|| MediaError::Config("preserve_unchanged_rgb8 RGB8 size overflow".into()))?;
    if output_rgb.len() != expected {
        return Err(MediaError::Config(format!(
            "preserve_unchanged_rgb8 output len {} != {width}x{height}x3 ({expected})",
            output_rgb.len()
        )));
    }

    let gate_frac = cfg.outer_roi_gate.as_ref().map(|g| g.active_fraction);
    if let Some(gate) = cfg.outer_roi_gate.as_ref() {
        gate.validate()?;
        if gate.global_bypass {
            return Ok((
                output_rgb.to_vec(),
                Kept {
                    fraction: 0.0,
                    scale: 1.0,
                    shift: (0.0, 0.0),
                    skipped: Some(outer_gate_bypass_reason(gate)),
                    latent_gate_active_fraction: gate_frac,
                },
            ));
        }
    }

    let mut output_chw = vec![0.0_f32; 3 * hw];
    for (i, px) in output_rgb.as_chunks::<3>().0.iter().enumerate() {
        output_chw[i] = f32::from(px[0]) / 255.0;
        output_chw[hw + i] = f32::from(px[1]) / 255.0;
        output_chw[2 * hw + i] = f32::from(px[2]) / 255.0;
    }

    match compute_keep_plan(picture, &output_chw, height, width, outpaint_mask, cfg)? {
        KeepPlan::Bypass {
            reason,
            scale,
            shift,
        } => Ok((
            output_rgb.to_vec(),
            Kept {
                fraction: 0.0,
                scale,
                shift,
                skipped: Some(reason),
                latent_gate_active_fraction: gate_frac,
            },
        )),
        KeepPlan::KeepAllSource {
            source,
            scale,
            shift,
        } => {
            let same_dims = picture.width == width && picture.height == height;
            let mut out = vec![0u8; expected];
            if same_dims && picture.channels == 3 {
                out.copy_from_slice(&picture.pixels);
            } else {
                out.par_chunks_exact_mut(width * 3)
                    .enumerate()
                    .for_each(|(y, dst_row)| {
                        let row = y * width;
                        for x in 0..width {
                            let i = row + x;
                            let dst = &mut dst_row[x * 3..x * 3 + 3];
                            if same_dims {
                                copy_source_pixel_rgb8(picture, i, dst);
                            } else {
                                dst[0] = (source[i].clamp(0.0, 1.0) * 255.0).round() as u8;
                                dst[1] = (source[hw + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                                dst[2] = (source[2 * hw + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                            }
                        }
                    });
            }
            Ok((
                out,
                Kept {
                    fraction: 1.0,
                    scale,
                    shift,
                    skipped: None,
                    latent_gate_active_fraction: gate_frac,
                },
            ))
        }
        KeepPlan::Blend {
            source,
            warped_full,
            mask_full,
            mask_high_full,
            low_diff_small,
            lab_shift,
            full_gate,
            scale,
            shift,
            aligned_identity,
            fraction,
        } => {
            let same_dims = picture.width == width && picture.height == height;
            let warped = warped_full.as_deref().unwrap_or(&output_chw);
            let mut out = vec![0u8; expected];
            out.par_chunks_exact_mut(width * 3)
                .enumerate()
                .for_each(|(y, dst_row)| {
                    let row = y * width;
                    if full_gate.as_ref().is_some_and(|fg| !fg.row_is_active(y)) {
                        if same_dims && picture.channels == 3 {
                            dst_row.copy_from_slice(&picture.pixels[row * 3..(row + width) * 3]);
                        } else {
                            for x in 0..width {
                                let i = row + x;
                                let dst = &mut dst_row[x * 3..x * 3 + 3];
                                if same_dims {
                                    copy_source_pixel_rgb8(picture, i, dst);
                                } else {
                                    dst[0] = (source[i].clamp(0.0, 1.0) * 255.0).round() as u8;
                                    dst[1] = (source[hw + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                                    dst[2] = (source[2 * hw + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                                }
                            }
                        }
                        return;
                    }
                    for x in 0..width {
                        let i = row + x;
                        let m_low = if full_gate.as_ref().is_none_or(|fg| fg.contains_pixel(x, y)) {
                            mask_full[i].clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let dst = &mut dst_row[x * 3..x * 3 + 3];
                        if m_low <= 0.0 {
                            if same_dims {
                                copy_source_pixel_rgb8(picture, i, dst);
                            } else {
                                dst[0] = (source[i].clamp(0.0, 1.0) * 255.0).round() as u8;
                                dst[1] = (source[hw + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                                dst[2] = (source[2 * hw + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                            }
                            continue;
                        }
                        let m_high = match mask_high_full.as_deref() {
                            Some(mh) => mh[i].clamp(0.0, m_low),
                            None => m_low,
                        };
                        if m_high >= 1.0 && aligned_identity && lab_shift.is_none() {
                            dst.copy_from_slice(&output_rgb[i * 3..i * 3 + 3]);
                            continue;
                        }
                        let blended = blend_pixel_rgb01(
                            &source,
                            warped,
                            hw,
                            i,
                            y,
                            x,
                            height,
                            width,
                            m_low,
                            m_high,
                            lab_shift,
                            low_diff_small.as_ref(),
                        );
                        dst[0] = (blended[0] * 255.0).round() as u8;
                        dst[1] = (blended[1] * 255.0).round() as u8;
                        dst[2] = (blended[2] * 255.0).round() as u8;
                    }
                });
            Ok((
                out,
                Kept {
                    fraction,
                    scale,
                    shift,
                    skipped: None,
                    latent_gate_active_fraction: gate_frac,
                },
            ))
        }
    }
}

/// Blend `preserved_rgb` (inside original overlap, `mask == 0`) with freshly generated
/// `generated_rgb` (in outpaint margins, `mask == 255`) so pixel preservation never overwrites
/// newly outpainted margins with synthetic edge fill.
pub fn blend_outpaint_mask_rgb8(
    preserved_rgb: &[u8],
    generated_rgb: &[u8],
    outpaint_mask: &[u8],
) -> Result<Vec<u8>> {
    let expected = outpaint_mask
        .len()
        .checked_mul(3)
        .ok_or_else(|| MediaError::Geometry("outpaint mask RGB byte length overflow".into()))?;
    if preserved_rgb.len() != expected || generated_rgb.len() != expected {
        return Err(MediaError::Geometry(format!(
            "outpaint mask length ({} pixels -> {expected} RGB bytes) does not match buffers ({} / {})",
            outpaint_mask.len(),
            preserved_rgb.len(),
            generated_rgb.len()
        )));
    }
    let mut out = Vec::with_capacity(expected);
    for (idx, &m) in outpaint_mask.iter().enumerate() {
        let base = idx * 3;
        if m == 0 {
            out.extend_from_slice(&preserved_rgb[base..base + 3]);
        } else if m == 255 {
            out.extend_from_slice(&generated_rgb[base..base + 3]);
        } else {
            let keep = u16::from(255 - m);
            let gen_w = u16::from(m);
            for c in 0..3 {
                let blended = (keep * u16::from(preserved_rgb[base + c])
                    + gen_w * u16::from(generated_rgb[base + c])
                    + 127)
                    / 255;
                out.push(blended as u8);
            }
        }
    }
    Ok(out)
}

/// Apply [`preserve_unchanged_rgb8`] scoped strictly to the original overlap when `outpaint_mask`
/// (`0` = keep original overlap, `255` = outpaint margin) is present, excluding synthetic outpaint
/// margins from alignment, Lab blur, drift gates, change-mask EDT dilation, and shade-matching
/// (`cr-709`).
pub fn preserve_unchanged_rgb8_masked(
    picture: &SourceImage,
    outpaint_mask: Option<&[u8]>,
    output_rgb: &[u8],
    width: usize,
    height: usize,
    cfg: &KeepUnchangedConfig,
) -> Result<(Vec<u8>, Kept)> {
    let (preserved, kept) =
        preserve_unchanged_rgb8_inner(picture, outpaint_mask, output_rgb, width, height, cfg)?;
    let Some(mask) = outpaint_mask else {
        return Ok((preserved, kept));
    };
    let blended = blend_outpaint_mask_rgb8(&preserved, output_rgb, mask)?;
    Ok((blended, kept))
}

/// Apply [`preserve_unchanged_rgb8_masked`] to interleaved RGBA8 pixels while preserving exact
/// 8-bit alpha values verbatim (and bypassing cleanly when the decoded output itself carries
/// transparency, matching [`keep_unchanged_with_config`]).
pub fn preserve_unchanged_rgba8_masked(
    picture: &SourceImage,
    outpaint_mask: Option<&[u8]>,
    mut output_rgba: Vec<u8>,
    width: usize,
    height: usize,
    cfg: &KeepUnchangedConfig,
) -> Result<(Vec<u8>, Kept)> {
    validate_source_image(picture)?;
    if height == 0 || width == 0 {
        return Err(MediaError::Config(format!(
            "preserve_unchanged_rgba8_masked expects non-zero canvas, got {width}x{height}"
        )));
    }
    let hw = width
        .checked_mul(height)
        .ok_or_else(|| MediaError::Config("preserve_unchanged_rgba8_masked size overflow".into()))?;
    let expected = hw
        .checked_mul(4)
        .ok_or_else(|| MediaError::Config("preserve_unchanged_rgba8_masked RGBA8 overflow".into()))?;
    if output_rgba.len() != expected {
        return Err(MediaError::Config(format!(
            "preserve_unchanged_rgba8_masked output len {} != {width}x{height}x4 ({expected})",
            output_rgba.len()
        )));
    }
    let gate_frac = cfg.outer_roi_gate.as_ref().map(|g| g.active_fraction);
    if let Some(gate) = cfg.outer_roi_gate.as_ref() {
        gate.validate()?;
        if gate.global_bypass {
            return Ok((
                output_rgba,
                Kept {
                    fraction: 0.0,
                    scale: 1.0,
                    shift: (0.0, 0.0),
                    skipped: Some(outer_gate_bypass_reason(gate)),
                    latent_gate_active_fraction: gate_frac,
                },
            ));
        }
    }
    let alpha_under = output_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| (f32::from(px[3]) / 255.0) < 0.5)
        .count();
    if (alpha_under as f64 / hw as f64) > cfg.transparent_threshold {
        return Ok((
            output_rgba,
            Kept {
                fraction: 0.0,
                scale: 1.0,
                shift: (0.0, 0.0),
                skipped: Some("the edit made the picture transparent".into()),
                latent_gate_active_fraction: gate_frac,
            },
        ));
    }
    let rgb = crate::image::rgba8_to_rgb8(&output_rgba);
    let (processed, kept) =
        preserve_unchanged_rgb8_masked(picture, outpaint_mask, &rgb, width, height, cfg)?;
    for (dst, src) in output_rgba
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(processed.as_chunks::<3>().0)
    {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
    Ok((output_rgba, kept))
}

/// Left, top, right and bottom of the original on its canvas; `mask` is 255 on the added sides.
pub(crate) fn place_of_original(mask: &[u8], width: usize) -> Option<[usize; 4]> {
    let (first, last) = (mask.iter().position(|&m| m < 255)?, mask.iter().rposition(|&m| m < 255)?);
    Some([first % width, first / width, last % width + 1, last / width + 1])
}

/// Puts the original back into its place on a picture painted around it (cr-629). `canvas` holds the source at its place, `mask` is 255 on
/// the added sides. The whole painted picture first gets the original's colour: mean and spread of each channel, measured where both exist.
/// What still differs along the source's edge runs out over the added sides, so that no step shows. Without `paste` the colour is all.
/// Pixels of the original that aren't opaque stay as painted.
pub fn paste_original_rgba8(painted: &mut [u8], canvas: &SourceImage, mask: &[u8], paste: bool) -> Result<()> {
    const BLOCK: usize = 32;
    const SOFT_EDGE: usize = 16;
    /// A larger difference is another shape, not another colour.
    const COLOUR: f32 = 24.0;
    validate_source_image(canvas)?;
    let (width, height, channels) = (canvas.width, canvas.height, canvas.channels);
    if mask.len() != width * height || painted.len() != mask.len() * 4 {
        return Err(MediaError::Geometry(format!(
            "paste_original: {width}x{height} canvas, {} mask and {} RGBA bytes",
            mask.len(),
            painted.len()
        )));
    }
    let Some([x0, y0, x1, y1]) = place_of_original(mask, width) else { return Ok(()) };
    let original = |i: usize| -> Option<[f32; 3]> {
        let px = &canvas.pixels[i * channels..][..channels];
        (channels == 3 || px[3] == 255).then(|| [0, 1, 2].map(|c| f32::from(px[c])))
    };
    let inside = || (y0..y1).flat_map(move |y| (x0..x1).map(move |x| (x, y)));

    let (mut count, mut sums) = (0.0_f64, [[0.0_f64; 4]; 3]);
    for (x, y) in inside() {
        let i = y * width + x;
        let Some(o) = original(i) else { continue };
        count += 1.0;
        for c in 0..3 {
            let (p, o) = (f64::from(painted[i * 4 + c]), f64::from(o[c]));
            for (sum, v) in sums[c].iter_mut().zip([p, p * p, o, o * o]) {
                *sum += v;
            }
        }
    }
    if count == 0.0 {
        return Ok(());
    }
    let tables: [[u8; 256]; 3] = std::array::from_fn(|c| {
        let [p, pp, o, oo] = sums[c].map(|s| s / count);
        let gain = ((oo - o * o + 1.0) / (pp - p * p + 1.0)).max(0.0).sqrt().clamp(0.8, 1.25);
        std::array::from_fn(|v| (gain * (v as f64 - p) + o).round().clamp(0.0, 255.0) as u8)
    });
    for px in painted.as_chunks_mut::<4>().0 {
        for c in 0..3 {
            px[c] = tables[c][usize::from(px[c])];
        }
    }
    if !paste {
        return Ok(());
    }

    let (cols, rows) = ((x1 - x0).div_ceil(BLOCK), (y1 - y0).div_ceil(BLOCK));
    let mut left = vec![[(0.0_f32, 0.0_f32); 3]; cols * rows];
    for (x, y) in inside() {
        let i = y * width + x;
        let Some(o) = original(i) else { continue };
        for c in 0..3 {
            let d = o[c] - f32::from(painted[i * 4 + c]);
            if d.abs() < COLOUR {
                let sum = &mut left[(y - y0) / BLOCK * cols + (x - x0) / BLOCK][c];
                *sum = (sum.0 + d, sum.1 + 1.0);
            }
        }
    }
    let left: Vec<[f32; 3]> = left.iter().map(|b| b.map(|(sum, n)| sum / n.max(1.0))).collect();
    // The two blocks around a place inside the source and the second one's weight.
    let between = |at: usize, n: usize| {
        let f = ((at as f32 + 0.5) / BLOCK as f32 - 0.5).clamp(0.0, (n - 1) as f32);
        (f as usize, (f as usize + 1).min(n - 1), f.fract())
    };
    // How far outside the source, as a part of that side; and how far inside its open edges.
    let beyond = |at: usize, lo: usize, hi: usize, end: usize| match at {
        _ if at < lo => (lo - at) as f32 / lo as f32,
        _ if at >= hi => (at + 1 - hi) as f32 / (end - hi) as f32,
        _ => 0.0,
    };
    let depth = |at: usize, lo: usize, hi: usize, end: usize| {
        let soft = SOFT_EDGE.min((hi - lo) / 4).max(1) as f32;
        let from = |open: bool, d: usize| if open { ((d as f32 + 0.5) / soft).min(1.0) } else { 1.0 };
        from(lo > 0, at - lo).min(from(hi < end, hi - 1 - at))
    };
    for y in 0..height {
        let (r0, r1, fy) = between(y.clamp(y0, y1 - 1) - y0, rows);
        let (out_y, in_y) = (beyond(y, y0, y1, height), (y0..y1).contains(&y));
        for x in 0..width {
            let i = y * width + x;
            let px = &mut painted[i * 4..i * 4 + 4];
            let source = if in_y && (x0..x1).contains(&x) { original(i) } else { None };
            let keep = if source.is_some() { depth(x, x0, x1, width).min(depth(y, y0, y1, height)) } else { 0.0 };
            px[3] = (f32::from(px[3]) + keep * f32::from(255 - px[3])).round() as u8;
            if keep >= 1.0 {
                px[..3].copy_from_slice(&canvas.pixels[i * channels..][..3]);
                continue;
            }
            let (c0, c1, fx) = between(x.clamp(x0, x1 - 1) - x0, cols);
            let fade = (1.0 - beyond(x, x0, x1, width)) * (1.0 - out_y);
            for c in 0..3 {
                let row = |r: usize| left[r * cols + c0][c] * (1.0 - fx) + left[r * cols + c1][c] * fx;
                let p = f32::from(px[c]) + fade * (row(r0) * (1.0 - fy) + row(r1) * fy);
                px[c] = (p + source.map_or(0.0, |o| keep * (o[c] - p))).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(())
}

/// Automatic drift-less localized edit snapback on RGB8 outputs (`cr-667`): combines 512 px FFT
/// edge alignment, global-edit/relight/framing/upscale/alpha auto-bypass, exact 2D L2 EDT
/// smoothstep feathering, CIE-Lab (D65) boundary-ring shade-matching, and 2-band frequency
/// blending with bit-exact copy of untouched pixels (`mask == 0.0`).
pub fn snapback_localized_edit_rgb8(
    picture: &SourceImage,
    output_rgb: &[u8],
    width: usize,
    height: usize,
) -> Result<(Vec<u8>, Kept)> {
    snapback_localized_edit_rgb8_with_gate(picture, output_rgb, width, height, None)
}

/// Like [`snapback_localized_edit_rgb8`] with an optional latent-space outer ROI gate (`cr-766`).
pub fn snapback_localized_edit_rgb8_with_gate(
    picture: &SourceImage,
    output_rgb: &[u8],
    width: usize,
    height: usize,
    outer_roi_gate: Option<LatentRoiGate>,
) -> Result<(Vec<u8>, Kept)> {
    let cfg = KeepUnchangedConfig {
        outer_roi_gate,
        ..KeepUnchangedConfig::snapback()
    };
    preserve_unchanged_rgb8(picture, output_rgb, width, height, &cfg)
}

/// Automatic drift-less localized edit snapback on RGBA8 outputs (`cr-667`), preserving exact
/// 8-bit alpha values verbatim and bypassing cleanly when either input or output has transparency.
pub fn snapback_localized_edit_rgba8(
    picture: &SourceImage,
    output_rgba: Vec<u8>,
    width: usize,
    height: usize,
) -> Result<(Vec<u8>, Kept)> {
    snapback_localized_edit_rgba8_with_gate(picture, output_rgba, width, height, None)
}

/// Like [`snapback_localized_edit_rgba8`] with an optional latent-space outer ROI gate (`cr-766`).
pub fn snapback_localized_edit_rgba8_with_gate(
    picture: &SourceImage,
    output_rgba: Vec<u8>,
    width: usize,
    height: usize,
    outer_roi_gate: Option<LatentRoiGate>,
) -> Result<(Vec<u8>, Kept)> {
    let cfg = KeepUnchangedConfig {
        outer_roi_gate,
        ..KeepUnchangedConfig::snapback()
    };
    preserve_unchanged_rgba8_masked(picture, None, output_rgba, width, height, &cfg)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn blend_pixel_rgb01(
    source: &[f32],
    warped: &[f32],
    hw: usize,
    i: usize,
    y: usize,
    x: usize,
    height: usize,
    width: usize,
    m_low: f32,
    m_high: f32,
    lab_shift: Option<[f32; 3]>,
    low_diff_small: Option<&(Vec<f32>, usize, usize)>,
) -> [f32; 3] {
    let mut wv = [
        warped[i].clamp(0.0, 1.0),
        warped[hw + i].clamp(0.0, 1.0),
        warped[2 * hw + i].clamp(0.0, 1.0),
    ];
    if let Some([dl, da, db]) = lab_shift {
        let lab = rgb_pixel_to_lab(wv);
        wv = lab_pixel_to_rgb([lab[0] + dl, lab[1] + da, lab[2] + db]);
    }
    if m_high >= 1.0 {
        return wv;
    }
    if let Some((ld_buf, sh, sw)) = low_diff_small {
        let w_low = (m_low - m_high).max(0.0);
        let ld = if w_low > 0.0 {
            sample_bilinear_chw(ld_buf, *sh, *sw, y, x, height, width)
        } else {
            [0.0; 3]
        };
        [
            (source[i] * (1.0 - m_high) + wv[0] * m_high + w_low * ld[0]).clamp(0.0, 1.0),
            (source[hw + i] * (1.0 - m_high) + wv[1] * m_high + w_low * ld[1]).clamp(0.0, 1.0),
            (source[2 * hw + i] * (1.0 - m_high) + wv[2] * m_high + w_low * ld[2]).clamp(0.0, 1.0),
        ]
    } else {
        [
            (source[i] * (1.0 - m_low) + wv[0] * m_low).clamp(0.0, 1.0),
            (source[hw + i] * (1.0 - m_low) + wv[1] * m_low).clamp(0.0, 1.0),
            (source[2 * hw + i] * (1.0 - m_low) + wv[2] * m_low).clamp(0.0, 1.0),
        ]
    }
}

#[inline]
fn copy_source_pixel_rgb8(picture: &SourceImage, i: usize, dst: &mut [u8]) {
    if picture.channels == 3 {
        dst.copy_from_slice(&picture.pixels[i * 3..i * 3 + 3]);
    } else {
        let px = &picture.pixels[i * 4..i * 4 + 4];
        let a = u16::from(px[3]);
        if a == 255 {
            dst.copy_from_slice(&px[..3]);
        } else {
            let inv = 255 - a;
            dst[0] = ((u16::from(px[0]) * a + 255 * inv + 127) / 255) as u8;
            dst[1] = ((u16::from(px[1]) * a + 255 * inv + 127) / 255) as u8;
            dst[2] = ((u16::from(px[2]) * a + 255 * inv + 127) / 255) as u8;
        }
    }
}

// ============================================================================
// Image Resampling, Warping, Blur, Lab & Edge Correlation Helpers
// ============================================================================

fn measurement_dims(height: usize, width: usize, measure_side: usize) -> (usize, usize) {
    let long = height.max(width).max(1) as f64;
    let s = (measure_side.max(8) as f64) / long;
    let sh = ((height as f64 * s).round() as usize).max(8);
    let sw = ((width as f64 * s).round() as usize).max(8);
    (sh, sw)
}

fn composite_over_white_chw(pic: &SourceImage) -> Vec<f32> {
    let hw = pic.width * pic.height;
    let mut out = vec![0.0_f32; 3 * hw];
    if pic.channels == 3 {
        for (i, px) in pic.pixels.as_chunks::<3>().0.iter().enumerate() {
            out[i] = f32::from(px[0]) / 255.0;
            out[hw + i] = f32::from(px[1]) / 255.0;
            out[2 * hw + i] = f32::from(px[2]) / 255.0;
        }
    } else {
        for (i, px) in pic.pixels.as_chunks::<4>().0.iter().enumerate() {
            let a = f32::from(px[3]) / 255.0;
            let inv_a = 1.0 - a;
            out[i] = (f32::from(px[0]) / 255.0) * a + inv_a;
            out[hw + i] = (f32::from(px[1]) / 255.0) * a + inv_a;
            out[2 * hw + i] = (f32::from(px[2]) / 255.0) * a + inv_a;
        }
    }
    out
}

#[derive(Clone, Copy)]
enum WarpMode {
    /// For comparing.
    Bilinear,
    /// For showing: no row or column of the edge repeats ([`read_at`]).
    Bicubic,
}

/// Where pixel `i` of a side of `n` is read as the picture is scaled and moved; beyond its edges too.
#[inline]
fn read_at_free(i: usize, n: usize, scale: f64, shift: f64) -> f64 {
    let side = n as f64;
    (scale * (2.0 * (i as f64 + 0.5) / side - 1.0) + shift + 1.0) * side * 0.5 - 0.5
}

/// The same within the picture: beyond an edge `mirror` turns back, so that no row or column repeats there; else the last one does.
#[inline]
fn read_at(i: usize, n: usize, scale: f64, shift: f64, mirror: bool) -> f64 {
    let (at, end) = (read_at_free(i, n, scale, shift), (n - 1) as f64);
    let read = if !mirror { at } else if at < 0.0 { -at } else if at > end { 2.0 * end - at } else { at };
    read.clamp(0.0, end)
}

#[inline]
fn cubic_weight(t: f32) -> f32 {
    // Keys cubic with a = -0.75 (exact PyTorch `F.grid_sample(..., mode="bicubic")`).
    let a = -0.75_f32;
    let x = t.abs();
    if x <= 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    } else {
        0.0
    }
}

/// Affine warp matching `F.affine_grid([[sx, 0, tx], [0, sy, ty]])` +
/// `F.grid_sample(..., padding_mode="border", align_corners=False)`, but for the edges ([`read_at`]).
#[allow(clippy::too_many_arguments)]
fn warp_chw(
    x: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    sx: f64,
    sy: f64,
    tx: f64,
    ty: f64,
    mode: WarpMode,
) -> Vec<f32> {
    warp_chw_roi(x, channels, h, w, sx, sy, tx, ty, mode, None)
}

#[allow(clippy::too_many_arguments)]
fn warp_chw_roi(
    x: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    sx: f64,
    sy: f64,
    tx: f64,
    ty: f64,
    mode: WarpMode,
    roi_bbox: Option<(usize, usize, usize, usize)>,
) -> Vec<f32> {
    if sx == 1.0 && sy == 1.0 && tx == 0.0 && ty == 0.0 {
        return x.to_vec();
    }
    let hw = h * w;
    let mut out = vec![0.0_f32; channels * hw];
    let max_y = (h - 1) as isize;
    let max_x = (w - 1) as isize;
    let mirror = matches!(mode, WarpMode::Bicubic);

    match mode {
        WarpMode::Bilinear => {
            let mut x_lut = Vec::with_capacity(w);
            for ix in 0..w {
                let fx = read_at(ix, w, sx, tx, mirror);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let wx = (fx - x0 as f64) as f32;
                x_lut.push((x0, x1, wx));
            }
            for iy in 0..h {
                let fy = read_at(iy, h, sy, ty, mirror);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(h - 1);
                let wy = (fy - y0 as f64) as f32;
                for c in 0..channels {
                    let base = c * hw;
                    let r0 = &x[base + y0 * w..base + (y0 + 1) * w];
                    let r1 = &x[base + y1 * w..base + (y1 + 1) * w];
                    let dst_row = &mut out[base + iy * w..base + (iy + 1) * w];
                    for (dst, &(x0, x1, wx)) in dst_row.iter_mut().zip(x_lut.iter()) {
                        let v00 = r0[x0];
                        let v01 = r0[x1];
                        let v10 = r1[x0];
                        let v11 = r1[x1];
                        let top = v00 + (v01 - v00) * wx;
                        let bot = v10 + (v11 - v10) * wx;
                        *dst = top + (bot - top) * wy;
                    }
                }
            }
        }
        WarpMode::Bicubic => {
            let mut x_lut = Vec::with_capacity(w);
            for ix in 0..w {
                let fx = read_at(ix, w, sx, tx, mirror);
                let x_base = fx.floor() as isize;
                let dx = (fx - x_base as f64) as f32;
                let wx = [
                    cubic_weight(dx + 1.0),
                    cubic_weight(dx),
                    cubic_weight(1.0 - dx),
                    cubic_weight(2.0 - dx),
                ];
                let xs = [
                    (x_base - 1).clamp(0, max_x) as usize,
                    x_base.clamp(0, max_x) as usize,
                    (x_base + 1).clamp(0, max_x) as usize,
                    (x_base + 2).clamp(0, max_x) as usize,
                ];
                x_lut.push((xs, wx));
            }
            for c in 0..channels {
                let src_plane = &x[c * hw..(c + 1) * hw];
                let dst_plane = &mut out[c * hw..(c + 1) * hw];
                dst_plane
                    .par_chunks_exact_mut(w)
                    .enumerate()
                    .for_each(|(iy, dst_row)| {
                        if let Some((_, y0, _, y1)) = roi_bbox
                            && (iy < y0 || iy >= y1)
                        {
                            return;
                        }
                        let fy = read_at(iy, h, sy, ty, mirror);
                        let y_base = fy.floor() as isize;
                        let dy = (fy - y_base as f64) as f32;
                        let wy = [
                            cubic_weight(dy + 1.0),
                            cubic_weight(dy),
                            cubic_weight(1.0 - dy),
                            cubic_weight(2.0 - dy),
                        ];
                        let ys = [
                            (y_base - 1).clamp(0, max_y) as usize,
                            y_base.clamp(0, max_y) as usize,
                            (y_base + 1).clamp(0, max_y) as usize,
                            (y_base + 2).clamp(0, max_y) as usize,
                        ];
                        let r0 = &src_plane[ys[0] * w..(ys[0] + 1) * w];
                        let r1 = &src_plane[ys[1] * w..(ys[1] + 1) * w];
                        let r2 = &src_plane[ys[2] * w..(ys[2] + 1) * w];
                        let r3 = &src_plane[ys[3] * w..(ys[3] + 1) * w];
                        let (col_start, col_end) = roi_bbox
                            .map_or((0, w), |(x0, _, x1, _)| (x0.min(w), x1.min(w)));
                        for (dst, &(xs, wx)) in dst_row[col_start..col_end]
                            .iter_mut()
                            .zip(&x_lut[col_start..col_end])
                        {
                            let v0 = r0[xs[0]] * wx[0]
                                + r0[xs[1]] * wx[1]
                                + r0[xs[2]] * wx[2]
                                + r0[xs[3]] * wx[3];
                            let v1 = r1[xs[0]] * wx[0]
                                + r1[xs[1]] * wx[1]
                                + r1[xs[2]] * wx[2]
                                + r1[xs[3]] * wx[3];
                            let v2 = r2[xs[0]] * wx[0]
                                + r2[xs[1]] * wx[1]
                                + r2[xs[2]] * wx[2]
                                + r2[xs[3]] * wx[3];
                            let v3 = r3[xs[0]] * wx[0]
                                + r3[xs[1]] * wx[1]
                                + r3[xs[2]] * wx[2]
                                + r3[xs[3]] * wx[3];
                            *dst = v0 * wy[0] + v1 * wy[1] + v2 * wy[2] + v3 * wy[3];
                        }
                    });
            }
        }
    }
    out
}

/// Separable Gaussian blur over `[C, H, W]` with edge replication (`keep.py::_blur`,
/// delegated per channel to unclamped [`crate::mask::gaussian_blur_plane_unclamped_f32`] so
/// signed residuals in `[-1.0, 1.0]` are preserved without `[0.0, 1.0]` clamping).
pub(crate) fn gaussian_blur_chw(
    x: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    sigma: f32,
) -> Result<Vec<f32>> {
    let hw = h * w;
    let mut out = Vec::with_capacity(channels * hw);
    for c in 0..channels {
        let blurred =
            crate::mask::gaussian_blur_plane_unclamped_f32(&x[c * hw..(c + 1) * hw], w, h, sigma)?;
        out.extend_from_slice(&blurred);
    }
    Ok(out)
}

/// Normalized-convolution Gaussian blur scoped strictly to `valid == true` pixels so synthetic
/// outpaint margins (`valid == false`) contribute exact `0.0` weight and never bleed across the
/// interior boundary (`cr-709`), while keeping signed signal channels unclamped.
fn gaussian_blur_chw_masked(
    x: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    sigma: f32,
    valid: Option<&[bool]>,
) -> Result<Vec<f32>> {
    let Some(valid) = valid else {
        return gaussian_blur_chw(x, channels, h, w, sigma);
    };
    let hw = h * w;
    if sigma <= 0.0 {
        let mut out = vec![0.0_f32; channels * hw];
        for c in 0..channels {
            let base = c * hw;
            for i in 0..hw {
                if valid[i] {
                    out[base + i] = x[base + i];
                }
            }
        }
        return Ok(out);
    }
    let w_mask: Vec<f32> = valid.iter().map(|&v| if v { 1.0_f32 } else { 0.0_f32 }).collect();
    let w_blur = crate::mask::gaussian_blur_mask_separable_f32(&w_mask, w, h, sigma)?;
    let mut masked_plane = vec![0.0_f32; hw];
    let mut out = vec![0.0_f32; channels * hw];
    for c in 0..channels {
        let base = c * hw;
        for i in 0..hw {
            masked_plane[i] = if valid[i] { x[base + i] } else { 0.0_f32 };
        }
        let blurred = crate::mask::gaussian_blur_plane_unclamped_f32(&masked_plane, w, h, sigma)?;
        for i in 0..hw {
            if valid[i] {
                out[base + i] = blurred[i] / w_blur[i].max(1e-6);
            }
        }
    }
    Ok(out)
}

/// Conservatively downsample `outpaint_mask` (`0` = valid interior overlap, `> 0` = feather/margin)
/// onto the `(sh, sw)` measurement grid using the exact area footprints of
/// [`crate::resize::resize_area_chw_f32`] so no measurement pixel marked `true` ever mixes
/// synthetic outpaint fill (`White` / `EdgeSmear`) into the interior (`cr-709`).
fn downsample_valid_interior_mask(
    mask: &[u8],
    height: usize,
    width: usize,
    sh: usize,
    sw: usize,
) -> Vec<bool> {
    if height == sh && width == sw {
        return mask.iter().map(|&m| m == 0).collect();
    }
    let y_bounds: Vec<(usize, usize)> = (0..sh)
        .map(|dy| {
            let y0 = (dy * height) / sh;
            let y1 = ((dy + 1) * height).div_ceil(sh).max(y0 + 1).min(height);
            (y0, y1)
        })
        .collect();
    let x_bounds: Vec<(usize, usize)> = (0..sw)
        .map(|dx| {
            let x0 = (dx * width) / sw;
            let x1 = ((dx + 1) * width).div_ceil(sw).max(x0 + 1).min(width);
            (x0, x1)
        })
        .collect();
    let mut valid = vec![false; sh * sw];
    let mut any_valid = false;
    for (dy, &(y0, y1)) in y_bounds.iter().enumerate() {
        for (dx, &(x0, x1)) in x_bounds.iter().enumerate() {
            let mut all_interior = true;
            'cell: for sy in y0..y1 {
                let row = &mask[sy * width..sy * width + width];
                for &m in &row[x0..x1] {
                    if m != 0 {
                        all_interior = false;
                        break 'cell;
                    }
                }
            }
            if all_interior {
                valid[dy * sw + dx] = true;
                any_valid = true;
            }
        }
    }
    if any_valid {
        return valid;
    }
    // Fallback for extremely thin valid strips: sample each measurement cell's center pixel.
    for (dy, &(y0, y1)) in y_bounds.iter().enumerate() {
        let cy = (y0 + y1) / 2;
        for (dx, &(x0, x1)) in x_bounds.iter().enumerate() {
            let cx = (x0 + x1) / 2;
            valid[dy * sw + dx] = mask[cy * width + cx] == 0;
        }
    }
    valid
}

#[inline]
pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).max(0.0).powf(2.4)
    }
}

#[inline]
pub(crate) fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// sRGB `[0, 1]` pixel to CIE Lab (D65), matching IEC 61966-2-1 & `keep.py::_lab`.
#[inline]
pub(crate) fn rgb_pixel_to_lab(rgb: [f32; 3]) -> [f32; 3] {
    const DELTA: f32 = 6.0 / 29.0;
    const DELTA3: f32 = DELTA * DELTA * DELTA;
    const INV_3DELTA2: f32 = 1.0 / (3.0 * DELTA * DELTA);
    let r = srgb_to_linear(rgb[0]);
    let g = srgb_to_linear(rgb[1]);
    let b = srgb_to_linear(rgb[2]);
    let x = (0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b) / 0.95047;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b;
    let z = (0.019_333_9 * r + 0.119_192 * g + 0.950_304_1 * b) / 1.08883;
    let f = |t: f32| -> f32 {
        if t > DELTA3 {
            t.max(1e-12).cbrt()
        } else {
            INV_3DELTA2 * t + 4.0 / 29.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Exact inverse of [`rgb_pixel_to_lab`] returning clamped sRGB `[0, 1]`.
#[inline]
pub(crate) fn lab_pixel_to_rgb(lab: [f32; 3]) -> [f32; 3] {
    const DELTA: f32 = 6.0 / 29.0;
    const THREE_DELTA2: f32 = 3.0 * DELTA * DELTA;
    let f_inv = |t: f32| -> f32 {
        if t > DELTA {
            t * t * t
        } else {
            THREE_DELTA2 * (t - 4.0 / 29.0)
        }
    };
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;

    let x = f_inv(fx) * 0.95047;
    let y = f_inv(fy);
    let z = f_inv(fz) * 1.08883;

    #[allow(clippy::excessive_precision)]
    let rl = 3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z;
    #[allow(clippy::excessive_precision)]
    let gl = -0.969_266_0 * x + 1.876_010_8 * y + 0.041_556_0 * z;
    #[allow(clippy::excessive_precision)]
    let bl = 0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z;

    [
        linear_to_srgb(rl.clamp(0.0, 1.0)).clamp(0.0, 1.0),
        linear_to_srgb(gl.clamp(0.0, 1.0)).clamp(0.0, 1.0),
        linear_to_srgb(bl.clamp(0.0, 1.0)).clamp(0.0, 1.0),
    ]
}

/// 1D exact squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012, `O(n)`).
/// Uses `f32::INFINITY` sentinel so there is zero large-constant cancellation error.
fn edt_1d_sq(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let fq = f[q];
        if !fq.is_finite() {
            continue;
        }
        let qf = q as f32;
        loop {
            let vk = v[k];
            let fvk = f[vk];
            let s = if !fvk.is_finite() {
                f32::NEG_INFINITY
            } else {
                let vkf = vk as f32;
                ((fq + qf * qf) - (fvk + vkf * vkf)) / (2.0 * (qf - vkf))
            };
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut idx = 0usize;
    for (q, slot) in out.iter_mut().enumerate() {
        let qf = q as f32;
        while z[idx + 1] < qf {
            idx += 1;
        }
        let vk = v[idx];
        let fvk = f[vk];
        if !fvk.is_finite() {
            *slot = f32::INFINITY;
        } else {
            let d = qf - (vk as f32);
            *slot = d * d + fvk;
        }
    }
}

/// Exact 2D squared Euclidean distance transform (`O(W·H)`): `0.0` on `core == true`, squared L2
/// distance in pixels to the nearest `core == true` pixel outside (`f32::INFINITY` if empty).
pub(crate) fn euclidean_distance_transform_sq(core: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mut tmp = vec![0.0_f32; w * h];
    let max_dim = w.max(h).max(1);
    let mut f_buf = vec![0.0_f32; max_dim];
    let mut out_buf = vec![0.0_f32; max_dim];
    let mut v_buf = vec![0usize; max_dim];
    let mut z_buf = vec![0.0_f32; max_dim + 1];

    // Pass 1: along columns (Y).
    for x in 0..w {
        for y in 0..h {
            f_buf[y] = if core[y * w + x] { 0.0 } else { f32::INFINITY };
        }
        edt_1d_sq(
            &f_buf[..h],
            &mut out_buf[..h],
            &mut v_buf[..h],
            &mut z_buf[..=h],
        );
        for y in 0..h {
            tmp[y * w + x] = out_buf[y];
        }
    }

    // Pass 2: along rows (X).
    let mut dist_sq = vec![0.0_f32; w * h];
    for y in 0..h {
        let row = y * w;
        f_buf[..w].copy_from_slice(&tmp[row..row + w]);
        edt_1d_sq(
            &f_buf[..w],
            &mut dist_sq[row..row + w],
            &mut v_buf[..w],
            &mut z_buf[..=w],
        );
    }
    dist_sq
}

/// On-the-fly half-pixel bilinear sample of a compact `[3, sh, sw]` plane at full-canvas `(y, x)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sample_bilinear_chw(
    planes: &[f32],
    sh: usize,
    sw: usize,
    oy: usize,
    ox: usize,
    out_h: usize,
    out_w: usize,
) -> [f32; 3] {
    let shw = sh * sw;
    let fy = (((oy as f64 + 0.5) * (sh as f64 / out_h as f64)) - 0.5).clamp(0.0, (sh - 1) as f64);
    let fx = (((ox as f64 + 0.5) * (sw as f64 / out_w as f64)) - 0.5).clamp(0.0, (sw - 1) as f64);
    let y0 = fy.floor() as usize;
    let x0 = fx.floor() as usize;
    let y1 = (y0 + 1).min(sh - 1);
    let x1 = (x0 + 1).min(sw - 1);
    let wy = (fy - y0 as f64) as f32;
    let wx = (fx - x0 as f64) as f32;
    let i00 = y0 * sw + x0;
    let i01 = y0 * sw + x1;
    let i10 = y1 * sw + x0;
    let i11 = y1 * sw + x1;
    let mut out = [0.0_f32; 3];
    for c in 0..3 {
        let base = c * shw;
        let top = planes[base + i00] + (planes[base + i01] - planes[base + i00]) * wx;
        let bot = planes[base + i10] + (planes[base + i11] - planes[base + i10]) * wx;
        out[c] = top + (bot - top) * wy;
    }
    out
}

pub(crate) fn rgb_to_lab_chw(rgb: &[f32], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut lab = vec![0.0_f32; 3 * hw];
    let (l_plane, ab) = lab.split_at_mut(hw);
    let (a_plane, b_plane) = ab.split_at_mut(hw);
    let r_plane = &rgb[0..hw];
    let g_plane = &rgb[hw..2 * hw];
    let b_src = &rgb[2 * hw..3 * hw];
    l_plane
        .par_iter_mut()
        .zip(a_plane.par_iter_mut())
        .zip(b_plane.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((l, a), b))| {
            let p = rgb_pixel_to_lab([r_plane[i], g_plane[i], b_src[i]]);
            *l = p[0];
            *a = p[1];
            *b = p[2];
        });
    lab
}

pub(crate) fn mean_rgb_gray(rgb: &[f32], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut gray = vec![0.0_f32; hw];
    for i in 0..hw {
        gray[i] = (rgb[i] + rgb[hw + i] + rgb[2 * hw + i]) * (1.0 / 3.0);
    }
    gray
}

/// Gradient magnitude, optionally Hann-windowed (`keep.py::_edges`).
pub(crate) fn edge_map(gray: &[f32], h: usize, w: usize, window: bool, hann_h: &[f32], hann_w: &[f32]) -> Vec<f32> {
    let hw = h * w;
    let mut e = vec![0.0_f32; hw];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let gx = if x + 1 < w {
                gray[row + x + 1] - gray[row + x]
            } else {
                0.0
            };
            let gy = if y + 1 < h {
                gray[(y + 1) * w + x] - gray[row + x]
            } else {
                0.0
            };
            e[row + x] = (gx * gx + gy * gy).sqrt();
        }
    }
    if !window {
        return e;
    }
    let mean = (e.iter().map(|&v| f64::from(v)).sum::<f64>() / hw as f64) as f32;
    for (y, &hh) in hann_h.iter().enumerate().take(h) {
        let row = y * w;
        for (x, &hw_v) in hann_w.iter().enumerate().take(w) {
            e[row + x] = (e[row + x] - mean) * hh * hw_v;
        }
    }
    e
}

fn hann_window_periodic(n: usize) -> Vec<f32> {
    if n <= 1 {
        return vec![1.0; n];
    }
    (0..n)
        .map(|i| (0.5 * (1.0 - (2.0 * PI * i as f64 / n as f64).cos())) as f32)
        .collect()
}

/// Normalized Pearson correlation of two edge maps inside a 4% border margin (`keep.py::_match`).
pub(crate) fn match_edges(a: &[f32], b: &[f32], h: usize, w: usize) -> f64 {
    let raw_m = ((0.04 * (h.max(w) as f64)).round() as usize).max(1);
    let m = raw_m.min((h.min(w).saturating_sub(1)) / 2);
    let mut count = 0usize;
    let mut sum_a = 0.0_f64;
    let mut sum_b = 0.0_f64;
    for y in m..(h - m) {
        let row = y * w;
        for x in m..(w - m) {
            sum_a += f64::from(a[row + x]);
            sum_b += f64::from(b[row + x]);
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let mean_a = sum_a / count as f64;
    let mean_b = sum_b / count as f64;
    let mut dot = 0.0_f64;
    let mut na2 = 0.0_f64;
    let mut nb2 = 0.0_f64;
    for y in m..(h - m) {
        let row = y * w;
        for x in m..(w - m) {
            let da = f64::from(a[row + x]) - mean_a;
            let db = f64::from(b[row + x]) - mean_b;
            dot += da * db;
            na2 += da * da;
            nb2 += db * db;
        }
    }
    let denom = (na2.sqrt() * nb2.sqrt()).max(1e-9);
    dot / denom
}

/// Phase-correlation alignment over isotropic (`1 + step/400`, `step in -12..=12`) and per-axis
/// (`±15/1000`) scales (`keep.py::_align`), optionally masked to valid interior pixels so
/// synthetic outpaint borders (`White` / `EdgeSmear`) never dominate phase correlation (`cr-709`).
fn align_edges_masked(
    picture_rgb: &[f32],
    output_rgb: &[f32],
    h: usize,
    w: usize,
    valid: Option<&[bool]>,
) -> (f64, f64, f64, f64, f64) {
    let Some(valid) = valid else {
        return align_edges(picture_rgb, output_rgb, h, w);
    };

    // Only keep forward-difference edge pixels whose 3-point stencil `(x,y), (x+1,y), (x,y+1)`
    // lies strictly inside `valid`, guaranteeing zero synthetic border step energy.
    let hw = h * w;
    let mut valid_edge = vec![false; hw];
    let mut valid_edge_count = 0usize;
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (w, 0usize, h, 0usize);
    for y in 0..h.saturating_sub(1) {
        let row = y * w;
        let next_row = (y + 1) * w;
        for x in 0..w.saturating_sub(1) {
            if valid[row + x] && valid[row + x + 1] && valid[next_row + x] {
                valid_edge[row + x] = true;
                valid_edge_count += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    if valid_edge_count < 16 {
        return (1.0, 1.0, 0.0, 0.0, 0.0);
    }

    let box_h = max_y - min_y + 1;
    let box_w = max_x - min_x + 1;
    let hann_h = hann_window_periodic(box_h);
    let hann_w = hann_window_periodic(box_w);

    let edge_map_masked = |gray: &[f32], window: bool| -> Vec<f32> {
        let mut e = vec![0.0_f32; hw];
        let mut sum = 0.0_f64;
        for y in min_y..=max_y {
            let row = y * w;
            for x in min_x..=max_x {
                let i = row + x;
                if !valid_edge[i] {
                    continue;
                }
                let gx = gray[i + 1] - gray[i];
                let gy = gray[(y + 1) * w + x] - gray[i];
                let mag = (gx * gx + gy * gy).sqrt();
                e[i] = mag;
                sum += f64::from(mag);
            }
        }
        if !window {
            return e;
        }
        let mean = (sum / valid_edge_count as f64) as f32;
        for y in min_y..=max_y {
            let row = y * w;
            let hh = hann_h[y - min_y];
            for x in min_x..=max_x {
                let i = row + x;
                if valid_edge[i] {
                    e[i] = (e[i] - mean) * hh * hann_w[x - min_x];
                }
            }
        }
        e
    };

    let match_edges_masked = |a: &[f32], b: &[f32]| -> f64 {
        let mut sum_a = 0.0_f64;
        let mut sum_b = 0.0_f64;
        for y in min_y..=max_y {
            let row = y * w;
            for x in min_x..=max_x {
                let i = row + x;
                if valid_edge[i] {
                    sum_a += f64::from(a[i]);
                    sum_b += f64::from(b[i]);
                }
            }
        }
        let mean_a = sum_a / valid_edge_count as f64;
        let mean_b = sum_b / valid_edge_count as f64;
        let mut dot = 0.0_f64;
        let mut na2 = 0.0_f64;
        let mut nb2 = 0.0_f64;
        for y in min_y..=max_y {
            let row = y * w;
            for x in min_x..=max_x {
                let i = row + x;
                if valid_edge[i] {
                    let da = f64::from(a[i]) - mean_a;
                    let db = f64::from(b[i]) - mean_b;
                    dot += da * db;
                    na2 += da * da;
                    nb2 += db * db;
                }
            }
        }
        let denom = (na2.sqrt() * nb2.sqrt()).max(1e-9);
        dot / denom
    };

    let pic_gray = mean_rgb_gray(picture_rgb, h, w);
    let out_gray = mean_rgb_gray(output_rgb, h, w);
    let windowed = edge_map_masked(&pic_gray, true);
    let edges = edge_map_masked(&pic_gray, false);

    let fft2 = Fft2dPlan::new(h, w);
    let mut init_scratch = Fft2dScratch::new(&fft2);
    let fft_a = fft2.forward_real(&windowed, &mut init_scratch);

    let eval_stage = |candidates: &[(f64, f64)], best: &mut (f64, f64, f64, f64, f64)| {
        let results: Vec<(f64, f64, f64, f64, f64)> = candidates
            .par_iter()
            .map_init(
                || Fft2dScratch::new(&fft2),
                |scratch, &(sx, sy)| {
                    let w_gray = warp_chw(&out_gray, 1, h, w, sx, sy, 0.0, 0.0, WarpMode::Bilinear);
                    let b_win = edge_map_masked(&w_gray, true);
                    let (_peak, dy, dx) = phase_correlate(&fft2, scratch, &fft_a, &b_win);
                    let tx = -2.0 * dx / (w as f64) * sx;
                    let ty = -2.0 * dy / (h as f64) * sy;
                    let aligned_gray =
                        warp_chw(&out_gray, 1, h, w, sx, sy, tx, ty, WarpMode::Bilinear);
                    let aligned_edges = edge_map_masked(&aligned_gray, false);
                    let score = match_edges_masked(&edges, &aligned_edges);
                    (score, sx, sy, tx, ty)
                },
            )
            .collect();
        for cand in results {
            if cand.0 > best.0 {
                *best = cand;
            }
        }
    };

    let mut best = (f64::NEG_INFINITY, 1.0, 1.0, 0.0, 0.0);
    let iso_candidates: Vec<(f64, f64)> = (-12..=12)
        .map(|step| {
            let scale = 1.0 + (step as f64) / 400.0;
            (scale, scale)
        })
        .collect();
    eval_stage(&iso_candidates, &mut best);

    let (base_x, base_y) = (best.1, best.2);
    let x_candidates: Vec<(f64, f64)> = (-15..=15)
        .filter(|&step| step != 0)
        .map(|step| (base_x + (step as f64) / 1000.0, base_y))
        .collect();
    eval_stage(&x_candidates, &mut best);

    let (base_x2, base_y2) = (best.1, best.2);
    let y_candidates: Vec<(f64, f64)> = (-15..=15)
        .filter(|&step| step != 0)
        .map(|step| (base_x2, base_y2 + (step as f64) / 1000.0))
        .collect();
    eval_stage(&y_candidates, &mut best);

    let still = match_edges_masked(&edges, &edge_map_masked(&out_gray, false));
    (best.1, best.2, best.3, best.4, best.0 - still)
}

/// Phase-correlation alignment over isotropic (`1 + step/400`, `step in -12..=12`) and per-axis
/// (`±15/1000`) scales (`keep.py::_align`).
fn align_edges(picture_rgb: &[f32], output_rgb: &[f32], h: usize, w: usize) -> (f64, f64, f64, f64, f64) {
    let hann_h = hann_window_periodic(h);
    let hann_w = hann_window_periodic(w);
    let pic_gray = mean_rgb_gray(picture_rgb, h, w);
    let out_gray = mean_rgb_gray(output_rgb, h, w);
    let windowed = edge_map(&pic_gray, h, w, true, &hann_h, &hann_w);
    let edges = edge_map(&pic_gray, h, w, false, &hann_h, &hann_w);

    let fft2 = Fft2dPlan::new(h, w);
    let mut init_scratch = Fft2dScratch::new(&fft2);
    let fft_a = fft2.forward_real(&windowed, &mut init_scratch);

    let eval_stage = |candidates: &[(f64, f64)], best: &mut (f64, f64, f64, f64, f64)| {
        let results: Vec<(f64, f64, f64, f64, f64)> = candidates
            .par_iter()
            .map_init(
                || Fft2dScratch::new(&fft2),
                |scratch, &(sx, sy)| {
                    let w_gray = warp_chw(&out_gray, 1, h, w, sx, sy, 0.0, 0.0, WarpMode::Bilinear);
                    let b_win = edge_map(&w_gray, h, w, true, &hann_h, &hann_w);
                    let (_peak, dy, dx) = phase_correlate(&fft2, scratch, &fft_a, &b_win);
                    let tx = -2.0 * dx / (w as f64) * sx;
                    let ty = -2.0 * dy / (h as f64) * sy;
                    let aligned_gray =
                        warp_chw(&out_gray, 1, h, w, sx, sy, tx, ty, WarpMode::Bilinear);
                    let aligned_edges = edge_map(&aligned_gray, h, w, false, &hann_h, &hann_w);
                    let score = match_edges(&edges, &aligned_edges, h, w);
                    (score, sx, sy, tx, ty)
                },
            )
            .collect();
        // Deterministic strictly-greater reduction in exact candidate order.
        for cand in results {
            if cand.0 > best.0 {
                *best = cand;
            }
        }
    };

    // 1. Isotropic scale search: 1 + step / 400 for step in -12..=12.
    let mut best = (f64::NEG_INFINITY, 1.0, 1.0, 0.0, 0.0);
    let iso_candidates: Vec<(f64, f64)> = (-12..=12)
        .map(|step| {
            let scale = 1.0 + (step as f64) / 400.0;
            (scale, scale)
        })
        .collect();
    eval_stage(&iso_candidates, &mut best);

    // 2. Per-axis X refinement: ±15 / 1000.
    let base_x = best.1;
    let base_y = best.2;
    let x_candidates: Vec<(f64, f64)> = (-15..=15)
        .filter(|&step| step != 0)
        .map(|step| (base_x + (step as f64) / 1000.0, base_y))
        .collect();
    eval_stage(&x_candidates, &mut best);

    // 3. Per-axis Y refinement: ±15 / 1000.
    let base_x2 = best.1;
    let base_y2 = best.2;
    let y_candidates: Vec<(f64, f64)> = (-15..=15)
        .filter(|&step| step != 0)
        .map(|step| (base_x2, base_y2 + (step as f64) / 1000.0))
        .collect();
    eval_stage(&y_candidates, &mut best);

    let still = match_edges(&edges, &edge_map(&out_gray, h, w, false, &hann_h, &hann_w), h, w);
    (best.1, best.2, best.3, best.4, best.0 - still)
}

fn phase_correlate(
    fft2: &Fft2dPlan,
    scratch: &mut Fft2dScratch,
    fft_a: &[Complex32],
    b: &[f32],
) -> (f64, f64, f64) {
    fft2.forward_real_into(b, scratch);
    for (slot, &a) in scratch.spec.iter_mut().zip(fft_a.iter()) {
        // cross = A * conj(B)
        let cross = a.mul(slot.conj());
        let mag_sq = cross.re * cross.re + cross.im * cross.im;
        let mag = if mag_sq.is_finite() {
            mag_sq.sqrt().max(1e-9_f32)
        } else {
            cross.re.hypot(cross.im).max(1e-9_f32)
        };
        let inv_mag = 1.0_f32 / mag;
        *slot = Complex32::new(cross.re * inv_mag, cross.im * inv_mag);
    }
    fft2.inverse_to_real(scratch);

    let ph = fft2.ph;
    let pw = fft2.pw;
    let real_out = &scratch.real_out;

    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in real_out.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    let y = best_idx / pw;
    let x = best_idx % pw;

    let vertex = |before: f64, at: f64, after: f64| -> f64 {
        let bend = before - 2.0 * at + after;
        if bend >= 0.0 {
            0.0
        } else {
            0.5 * (before - after) / bend
        }
    };

    let y_prev = (y + ph - 1) % ph;
    let y_next = (y + 1) % ph;
    let x_prev = (x + pw - 1) % pw;
    let x_next = (x + 1) % pw;

    let mut dy = y as f64
        + vertex(
            f64::from(real_out[y_prev * pw + x]),
            f64::from(real_out[y * pw + x]),
            f64::from(real_out[y_next * pw + x]),
        );
    let mut dx = x as f64
        + vertex(
            f64::from(real_out[y * pw + x_prev]),
            f64::from(real_out[y * pw + x]),
            f64::from(real_out[y * pw + x_next]),
        );
    if dy > (ph as f64) * 0.5 {
        dy -= ph as f64;
    }
    if dx > (pw as f64) * 0.5 {
        dx -= pw as f64;
    }
    (f64::from(best_val), dy, dx)
}

// ============================================================================
// Pure-Rust Safe Power-of-2 Zero-Padded f32 2D Real FFT (Cooley-Tukey Radix-2)
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
struct Complex32 {
    re: f32,
    im: f32,
}

impl Complex32 {
    #[inline]
    const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    #[inline]
    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
}

struct Radix2PlanF32 {
    n: usize,
    bit_rev: Vec<usize>,
    /// Per-stage contiguous twiddles starting at stage `len = 8` (stages 2 and 4 are multiply-free).
    stage_twiddles_fwd: Vec<Complex32>,
    stage_twiddles_inv: Vec<Complex32>,
}

impl Radix2PlanF32 {
    fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two());
        let bits = n.trailing_zeros();
        let bit_rev: Vec<usize> = (0..n)
            .map(|i| {
                if bits == 0 {
                    0
                } else {
                    i.reverse_bits() >> (usize::BITS - bits)
                }
            })
            .collect();
        let mut stage_twiddles_fwd = Vec::with_capacity(n);
        let mut stage_twiddles_inv = Vec::with_capacity(n);
        let mut len = 8usize;
        while len <= n {
            let half = len / 2;
            for k in 0..half {
                let angle = -2.0 * PI * (k as f64) / (len as f64);
                let (s, c) = angle.sin_cos();
                stage_twiddles_fwd.push(Complex32::new(c as f32, s as f32));
                stage_twiddles_inv.push(Complex32::new(c as f32, -s as f32));
            }
            len <<= 1;
        }
        Self {
            n,
            bit_rev,
            stage_twiddles_fwd,
            stage_twiddles_inv,
        }
    }

    fn execute(&self, data: &mut [Complex32], inverse: bool) {
        let n = self.n;
        if n <= 1 {
            return;
        }
        for (i, &rev) in self.bit_rev.iter().enumerate() {
            if i < rev {
                data.swap(i, rev);
            }
        }
        // Stage len = 2 (twiddle = 1).
        for chunk in data.chunks_exact_mut(2) {
            let u = chunk[0];
            let v = chunk[1];
            chunk[0] = u.add(v);
            chunk[1] = u.sub(v);
        }
        // Stage len = 4 (twiddles = 1, ±i).
        if n >= 4 {
            let sign = if inverse { 1.0_f32 } else { -1.0_f32 };
            for chunk in data.chunks_exact_mut(4) {
                let u0 = chunk[0];
                let v0 = chunk[2];
                let u1 = chunk[1];
                let raw_v1 = chunk[3];
                let v1 = Complex32::new(-sign * raw_v1.im, sign * raw_v1.re);
                chunk[0] = u0.add(v0);
                chunk[2] = u0.sub(v0);
                chunk[1] = u1.add(v1);
                chunk[3] = u1.sub(v1);
            }
        }
        // Stages len = 8 ..= n with contiguous per-stage twiddles.
        let twiddles = if inverse {
            &self.stage_twiddles_inv
        } else {
            &self.stage_twiddles_fwd
        };
        let mut tw_offset = 0usize;
        let mut len = 8usize;
        while len <= n {
            let half = len / 2;
            let stage_tw = &twiddles[tw_offset..tw_offset + half];
            for chunk in data.chunks_exact_mut(len) {
                let (lo, hi) = chunk.split_at_mut(half);
                for ((u_slot, v_slot), &w) in lo.iter_mut().zip(hi.iter_mut()).zip(stage_tw.iter())
                {
                    let u = *u_slot;
                    let v = v_slot.mul(w);
                    *u_slot = u.add(v);
                    *v_slot = u.sub(v);
                }
            }
            tw_offset += half;
            len <<= 1;
        }
        if inverse {
            let inv_n = 1.0_f32 / (n as f32);
            for c in data.iter_mut() {
                c.re *= inv_n;
                c.im *= inv_n;
            }
        }
    }
}

/// Reusable per-thread scratch buffers for [`Fft2dPlan`].
struct Fft2dScratch {
    row_buf: Vec<Complex32>,
    /// Column-major half-spectrum `[half_w, col_stride]` where only `0..ph` per column is active.
    spec: Vec<Complex32>,
    /// Output spatial grid `[ph, pw]` for inverse real FFT.
    real_out: Vec<f32>,
}

impl Fft2dScratch {
    fn new(plan: &Fft2dPlan) -> Self {
        Self {
            row_buf: vec![Complex32::default(); plan.pw],
            spec: vec![Complex32::default(); plan.half_w * plan.col_stride],
            real_out: vec![0.0_f32; plan.ph * plan.pw],
        }
    }
}

/// Immutable, `Sync` power-of-2 zero-padded `f32` 2D Real FFT plan (`rfft2` / `irfft2`).
///
/// Exploits 2-real-rows-per-complex-FFT packing, Hermitian half-spectrum columns (`pw/2 + 1`),
/// skipped zero-padded forward rows (`h..ph`), and L1-conflict-free column stride (`ph + 4`).
struct Fft2dPlan {
    h: usize,
    w: usize,
    ph: usize,
    pw: usize,
    half_w: usize,
    col_stride: usize,
    row_plan: Radix2PlanF32,
    col_plan: Radix2PlanF32,
}

impl Fft2dPlan {
    fn new(h: usize, w: usize) -> Self {
        let ph = h.next_power_of_two().max(2);
        let pw = w.next_power_of_two().max(2);
        let half_w = pw / 2 + 1;
        // Pad column stride by +4 (32 bytes) to avoid 4 KiB L1 cache-set aliasing across columns.
        let col_stride = ph + 4;
        Self {
            h,
            w,
            ph,
            pw,
            half_w,
            col_stride,
            row_plan: Radix2PlanF32::new(pw),
            col_plan: Radix2PlanF32::new(ph),
        }
    }

    fn forward_real(&self, input: &[f32], scratch: &mut Fft2dScratch) -> Vec<Complex32> {
        self.forward_real_into(input, scratch);
        scratch.spec.clone()
    }

    fn forward_real_into(&self, input: &[f32], scratch: &mut Fft2dScratch) {
        let (h, w, ph, pw, half_w, col_stride) =
            (self.h, self.w, self.ph, self.pw, self.half_w, self.col_stride);
        scratch.spec.fill(Complex32::default());

        // 1. Pack 2 real rows per complex 1D FFT; rows `h..ph` are zero and skipped!
        let mut y = 0usize;
        while y < h {
            let has_second = y + 1 < h;
            let row0 = &input[y * w..(y + 1) * w];
            if has_second {
                let row1 = &input[(y + 1) * w..(y + 2) * w];
                for x in 0..w {
                    scratch.row_buf[x] = Complex32::new(row0[x], row1[x]);
                }
            } else {
                for x in 0..w {
                    scratch.row_buf[x] = Complex32::new(row0[x], 0.0);
                }
            }
            for slot in &mut scratch.row_buf[w..pw] {
                *slot = Complex32::default();
            }
            self.row_plan.execute(&mut scratch.row_buf, false);

            // Unpack Hermitian spectra X0[0..=pw/2] and X1[0..=pw/2] into column-major `spec`.
            let z0 = scratch.row_buf[0];
            scratch.spec[y] = Complex32::new(z0.re, 0.0);
            if has_second {
                scratch.spec[y + 1] = Complex32::new(z0.im, 0.0);
            }
            let half = pw / 2;
            let z_mid = scratch.row_buf[half];
            scratch.spec[half * col_stride + y] = Complex32::new(z_mid.re, 0.0);
            if has_second {
                scratch.spec[half * col_stride + y + 1] = Complex32::new(z_mid.im, 0.0);
            }
            for u in 1..half {
                let zu = scratch.row_buf[u];
                let zn = scratch.row_buf[pw - u];
                let col_base = u * col_stride;
                scratch.spec[col_base + y] =
                    Complex32::new(0.5 * (zu.re + zn.re), 0.5 * (zu.im - zn.im));
                if has_second {
                    scratch.spec[col_base + y + 1] =
                        Complex32::new(0.5 * (zu.im + zn.im), 0.5 * (zn.re - zu.re));
                }
            }
            y += 2;
        }

        // 2. Contiguous in-place column FFTs across only `0..=pw/2` (`half_w` columns).
        for u in 0..half_w {
            let col_base = u * col_stride;
            self.col_plan
                .execute(&mut scratch.spec[col_base..col_base + ph], false);
        }
    }

    fn inverse_to_real(&self, scratch: &mut Fft2dScratch) {
        let (ph, pw, half_w, col_stride) = (self.ph, self.pw, self.half_w, self.col_stride);
        let half = pw / 2;

        // 1. Contiguous in-place inverse column FFTs across `0..=pw/2`.
        for u in 0..half_w {
            let col_base = u * col_stride;
            self.col_plan
                .execute(&mut scratch.spec[col_base..col_base + ph], true);
        }

        // 2. Pack 2 Hermitian-symmetric rows into one complex IFFT (`ph` is power-of-2 >= 2, always even).
        for y in (0..ph).step_by(2) {
            let r0_dc = scratch.spec[y];
            let r1_dc = scratch.spec[y + 1];
            scratch.row_buf[0] = Complex32::new(r0_dc.re - r1_dc.im, r0_dc.im + r1_dc.re);
            let r0_nyq = scratch.spec[half * col_stride + y];
            let r1_nyq = scratch.spec[half * col_stride + y + 1];
            scratch.row_buf[half] = Complex32::new(r0_nyq.re - r1_nyq.im, r0_nyq.im + r1_nyq.re);
            for u in 1..half {
                let col_base = u * col_stride;
                let r0 = scratch.spec[col_base + y];
                let r1 = scratch.spec[col_base + y + 1];
                scratch.row_buf[u] = Complex32::new(r0.re - r1.im, r0.im + r1.re);
                scratch.row_buf[pw - u] = Complex32::new(r0.re + r1.im, -r0.im + r1.re);
            }
            self.row_plan.execute(&mut scratch.row_buf, true);

            let out_row0 = &mut scratch.real_out[y * pw..(y + 1) * pw];
            for (dst, c) in out_row0.iter_mut().zip(scratch.row_buf.iter()) {
                *dst = c.re;
            }
            let out_row1 = &mut scratch.real_out[(y + 1) * pw..(y + 2) * pw];
            for (dst, c) in out_row1.iter_mut().zip(scratch.row_buf.iter()) {
                *dst = c.im;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wall that gets lighter from left to right with a dark bar across it, painted warmer than it is, and more so on the left (cr-629).
    #[test]
    fn the_original_returns_into_the_painted_picture_without_a_step() {
        let (w, h, x0, x1) = (640usize, 256usize, 160usize, 480usize);
        let truth = |x: usize, y: usize, c: usize| {
            let wall = 90.0 + x as f32 * 0.1 + (y * 7 % 5) as f32;
            if (100..130).contains(&y) { 40.0 + c as f32 * 5.0 } else { wall }
        };
        let warm = |v: f32, x: usize, c: usize| v * 1.1 + [9.0, 0.0, -9.0][c] + 6.0 * (1.0 - x as f32 / w as f32);
        let (mut canvas, mut painted, mut mask) = (Vec::new(), Vec::new(), Vec::new());
        for y in 0..h {
            for x in 0..w {
                let inside = (x0..x1).contains(&x);
                canvas.extend((0..3).map(|c| if inside { truth(x, y, c).round() as u8 } else { 0 }));
                painted.extend((0..3).map(|c| warm(truth(x, y, c), x, c).round() as u8).chain([255]));
                mask.push(if inside { 0 } else { 255u8 });
            }
        }
        let canvas = SourceImage::rgb8(w, h, canvas).unwrap();
        let off = |painted: &[u8], x: usize| {
            let sum: f32 = (0..h).flat_map(|y| (0..3).map(move |c| (y, c))).map(|(y, c)| f32::from(painted[(y * w + x) * 4 + c]) - truth(x, y, c)).sum();
            (sum / (3 * h) as f32).abs()
        };
        let mut coloured = painted.clone();
        paste_original_rgba8(&mut coloured, &canvas, &mask, false).unwrap();
        paste_original_rgba8(&mut painted, &canvas, &mask, true).unwrap();
        for y in 0..h {
            for x in x0 + 16..x1 - 16 {
                assert_eq!(painted[(y * w + x) * 4..][..3], canvas.pixels[(y * w + x) * 3..][..3], "{x},{y}");
            }
        }
        for x in [x0 - 1, x0, x1 - 1, x1] {
            assert!(off(&painted, x) < 0.8, "a step of {} at {x}", off(&painted, x));
        }
        assert!(off(&painted, 4) < 3.0 && off(&coloured, 4) < 3.0 && off(&coloured, w / 2) < 1.0);
    }

    fn synthetic_textured_picture(w: usize, h: usize) -> SourceImage {
        let mut pixels = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                // Rich multi-frequency geometric pattern (checker + rings + gradient) for sharp edges.
                let cx = (x as f64 - w as f64 * 0.5) / (w as f64);
                let cy = (y as f64 - h as f64 * 0.5) / (h as f64);
                let ring = (((cx * cx + cy * cy).sqrt() * 28.0).sin() * 0.5 + 0.5) * 140.0;
                let checker = if ((x / 8) + (y / 8)) % 2 == 0 { 65.0 } else { 15.0 };
                let r = (ring + checker).clamp(0.0, 255.0) as u8;
                let g = ((x * 220 / w.max(1)) as f64 * 0.6 + checker).clamp(0.0, 255.0) as u8;
                let b = ((y * 220 / h.max(1)) as f64 * 0.6 + 50.0).clamp(0.0, 255.0) as u8;
                pixels.extend_from_slice(&[r, g, b]);
            }
        }
        SourceImage::rgb8(w, h, pixels).unwrap()
    }

    fn source_to_decoded_chw(src: &SourceImage) -> Vec<f32> {
        let hw = src.width * src.height;
        let mut out = vec![0.0_f32; 3 * hw];
        for (i, px) in src.pixels.chunks_exact(src.channels).enumerate() {
            out[i] = (f32::from(px[0]) / 255.0) * 2.0 - 1.0;
            out[hw + i] = (f32::from(px[1]) / 255.0) * 2.0 - 1.0;
            out[2 * hw + i] = (f32::from(px[2]) / 255.0) * 2.0 - 1.0;
        }
        out
    }

    fn fast_test_cfg() -> KeepUnchangedConfig {
        KeepUnchangedConfig {
            measure_side: 64,
            ..KeepUnchangedConfig::default()
        }
    }

    #[test]
    fn fft2_roundtrip_and_phase_correlate_recover_shift_on_pow2_and_non_pow2() {
        for (h, w) in [(64usize, 64usize), (48usize, 60usize)] {
            let mut a = vec![0.0_f32; h * w];
            for y in 0..h {
                for x in 0..w {
                    let v = ((y as f64 * 0.31).sin() * (x as f64 * 0.27).cos()) as f32;
                    let box_v = if (10..26).contains(&y) && (12..30).contains(&x) {
                        1.0
                    } else {
                        0.0
                    };
                    a[y * w + x] = v * 0.25 + box_v;
                }
            }
            // Shift `b` right by +3 px and down by +2 px: b[y, x] = a[(y - 2) % h, (x - 3) % w]
            let mut b = vec![0.0_f32; h * w];
            for y in 0..h {
                for x in 0..w {
                    b[y * w + x] = a[((y + h - 2) % h) * w + ((x + w - 3) % w)];
                }
            }
            let plan = Fft2dPlan::new(h, w);
            let mut scratch = Fft2dScratch::new(&plan);
            let fft_a = plan.forward_real(&a, &mut scratch);
            scratch.spec.copy_from_slice(&fft_a);
            plan.inverse_to_real(&mut scratch);
            for y in 0..h {
                for x in 0..w {
                    let orig = a[y * w + x];
                    let rec = scratch.real_out[y * plan.pw + x];
                    assert!(
                        (orig - rec).abs() < 1e-5,
                        "{h}x{w} ({y},{x}): orig={orig} rec={rec}"
                    );
                }
            }
            // Verify zero-padded region outside [0..h, 0..w) reconstructs back to 0.
            for y in 0..plan.ph {
                for x in 0..plan.pw {
                    if y >= h || x >= w {
                        let rec = scratch.real_out[y * plan.pw + x];
                        assert!(
                            rec.abs() < 1e-5,
                            "{h}x{w} pad ({y},{x}): rec={rec}"
                        );
                    }
                }
            }
            let (_peak, dy, dx) = phase_correlate(&plan, &mut scratch, &fft_a, &b);
            // Remember sign convention: b[x] = a[x - d] => dx == -d, dy == -d.
            assert!((dx - (-3.0)).abs() < 0.15, "{h}x{w}: dx={dx}");
            assert!((dy - (-2.0)).abs() < 0.15, "{h}x{w}: dy={dy}");
        }
    }

    #[test]
    fn identical_image_stays_100_percent_preserved() {
        let pic = synthetic_textured_picture(64, 64);
        let dec = source_to_decoded_chw(&pic);
        let (out, kept) = keep_unchanged_with_config(&pic, &dec, 3, 64, 64, &fast_test_cfg()).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);
        assert!(kept.fraction > 0.999, "expected ~1.0 kept, got {}", kept.fraction);
        for (a, b) in out.iter().zip(dec.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn localized_edit_preserves_background_and_keeps_edited_patch() {
        let (w, h) = (96usize, 96usize);
        let pic = synthetic_textured_picture(w, h);
        let orig = source_to_decoded_chw(&pic);
        let mut edited = orig.clone();
        let hw = w * h;
        // Simulate slight global model resampling softening on background (+0.01) + strong bright-red edit in [32..64, 32..64].
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if (32..64).contains(&y) && (32..64).contains(&x) {
                    edited[idx] = 1.0; // R = 1.0
                    edited[hw + idx] = -1.0; // G = 0.0
                    edited[2 * hw + idx] = -1.0; // B = 0.0
                } else {
                    edited[idx] = (orig[idx] + 0.015).clamp(-1.0, 1.0);
                    edited[hw + idx] = (orig[hw + idx] - 0.015).clamp(-1.0, 1.0);
                }
            }
        }
        let cfg = KeepUnchangedConfig {
            measure_side: 96,
            ..KeepUnchangedConfig::default()
        };
        let (out, kept) = keep_unchanged_with_config(&pic, &edited, 3, h, w, &cfg).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);
        assert!(
            kept.fraction > 0.55 && kept.fraction < 0.92,
            "expected partial keep fraction, got {}",
            kept.fraction
        );
        // Far background corner (4, 4) must be preserved back to the original picture's exact pixels!
        let bg_idx = 4 * w + 4;
        assert!(
            (out[bg_idx] - orig[bg_idx]).abs() < 1e-3,
            "background not restored: got {} vs orig {} (edited {})",
            out[bg_idx],
            orig[bg_idx],
            edited[bg_idx]
        );
        // Center of edited patch (48, 48) must keep the edited red pixels!
        let fg_idx = 48 * w + 48;
        assert!((out[fg_idx] - 1.0).abs() < 1e-3, "edited R lost: {}", out[fg_idx]);
        assert!((out[hw + fg_idx] - (-1.0)).abs() < 1e-3, "edited G lost: {}", out[hw + fg_idx]);
    }

    #[test]
    fn transparent_aspect_ratio_upscale_and_global_shift_bypass_cleanly() {
        // 1. Transparent source picture bypasses cleanly.
        let mut rgba = vec![200u8; 64 * 64 * 4];
        for px in rgba.as_chunks_mut::<4>().0.iter_mut().take(100) {
            px[3] = 0; // > 0.1% transparent
        }
        let pic_trans = SourceImage::rgba8(64, 64, rgba).unwrap();
        let dec = vec![0.0_f32; 3 * 64 * 64];
        let (out, kept) = keep_unchanged_with_config(&pic_trans, &dec, 3, 64, 64, &fast_test_cfg()).unwrap();
        assert_eq!(out, dec);
        assert_eq!(kept.skipped.as_deref(), Some("the picture has transparency"));

        // 2. Transparent decoded RGBA canvas bypasses cleanly.
        let pic = synthetic_textured_picture(64, 64);
        let mut dec_rgba = vec![0.0_f32; 4 * 64 * 64];
        for v in dec_rgba[3 * 64 * 64..].iter_mut().take(100) {
            *v = -1.0; // opacity 0.0
        }
        let (_out, kept) =
            keep_unchanged_with_config(&pic, &dec_rgba, 4, 64, 64, &fast_test_cfg()).unwrap();
        assert_eq!(kept.skipped.as_deref(), Some("the edit made the picture transparent"));

        // 3. Aspect-ratio mismatch (> 4%) bypasses cleanly.
        let dec_wide = vec![0.0_f32; 3 * 64 * 96];
        let (_out, kept) =
            keep_unchanged_with_config(&pic, &dec_wide, 3, 64, 96, &fast_test_cfg()).unwrap();
        assert_eq!(kept.skipped.as_deref(), Some("the framing changed"));

        // 4. Upscale > 1.25x bypasses cleanly.
        let dec_big = vec![0.0_f32; 3 * 96 * 96]; // 96/64 = 1.5x > 1.25x
        let (_out, kept) =
            keep_unchanged_with_config(&pic, &dec_big, 3, 96, 96, &fast_test_cfg()).unwrap();
        assert_eq!(kept.skipped.as_deref(), Some("the picture is smaller than the canvas"));

        // 5. Global color shift (heavy tint / relight > 8 ΔE) bypasses cleanly.
        let orig = source_to_decoded_chw(&pic);
        let mut shifted = orig.clone();
        let hw = 64 * 64;
        for i in 0..hw {
            shifted[i] = (orig[i] + 0.65).clamp(-1.0, 1.0);
            shifted[hw + i] = (orig[hw + i] - 0.55).clamp(-1.0, 1.0);
            shifted[2 * hw + i] = (orig[2 * hw + i] - 0.55).clamp(-1.0, 1.0);
        }
        let (out_shift, kept_shift) =
            keep_unchanged_with_config(&pic, &shifted, 3, 64, 64, &fast_test_cfg()).unwrap();
        assert_eq!(out_shift, shifted);
        assert!(
            kept_shift.skipped.is_some(),
            "expected global color shift bypass, got {:?}",
            kept_shift
        );

        // 6. Malformed SourceImage (struct literal with bad channels/bytes/zero dims) fails loudly.
        let bad_pic = SourceImage {
            width: 64,
            height: 64,
            channels: 3,
            pixels: vec![0u8; 10],
        };
        assert!(keep_unchanged_with_config(&bad_pic, &orig, 3, 64, 64, &fast_test_cfg()).is_err());
        let zero_pic = SourceImage {
            width: 0,
            height: 64,
            channels: 3,
            pixels: Vec::new(),
        };
        assert!(keep_unchanged_with_config(&zero_pic, &orig, 3, 64, 64, &fast_test_cfg()).is_err());
    }

    #[test]
    fn alignment_recovers_small_shift_and_zoom_before_blending() {
        let (w, h) = (96usize, 96usize);
        let pic = synthetic_textured_picture(w, h);
        let orig = source_to_decoded_chw(&pic);
        // Simulate Qwen drawing the canvas zoomed ~2% and shifted ~2 px.
        let mut output_01 = vec![0.0_f32; 3 * w * h];
        for i in 0..(3 * w * h) {
            output_01[i] = (orig[i] * 0.5 + 0.5).clamp(0.0, 1.0);
        }
        // Warp source with inverse shift (+2px) so output shows source shifted.
        let shifted_01 = warp_chw(
            &output_01,
            3,
            h,
            w,
            0.985,
            0.985,
            -4.0 / w as f64,
            3.0 / h as f64,
            WarpMode::Bicubic,
        );
        let mut decoded_shifted = vec![0.0_f32; 3 * w * h];
        for i in 0..(3 * w * h) {
            decoded_shifted[i] = shifted_01[i].clamp(0.0, 1.0) * 2.0 - 1.0;
        }
        let cfg = KeepUnchangedConfig {
            measure_side: 96,
            max_move: 0.05, // 2 px are much on so small a canvas
            ..KeepUnchangedConfig::default()
        };
        let (_out, kept) = keep_unchanged_with_config(&pic, &decoded_shifted, 3, h, w, &cfg).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);
        assert!(
            (kept.scale - 1.0 / 0.985).abs() < 0.02,
            "alignment failed to recover zoom: scale={}",
            kept.scale
        );
        assert!(
            kept.shift.0.abs() > 0.5 || kept.shift.1.abs() > 0.5,
            "alignment failed to recover shift: {:?}",
            kept.shift
        );
        assert!(kept.fraction > 0.85, "aligned identical image should keep >85%, got {}", kept.fraction);
    }

    // Reference f64 Bluestein 2D FFT (original pre-optimization implementation) for exact parity tests.
    #[derive(Clone, Copy, Default)]
    struct RefComplex {
        re: f64,
        im: f64,
    }

    impl RefComplex {
        fn new(re: f64, im: f64) -> Self {
            Self { re, im }
        }
        fn add(self, o: Self) -> Self {
            Self::new(self.re + o.re, self.im + o.im)
        }
        fn sub(self, o: Self) -> Self {
            Self::new(self.re - o.re, self.im - o.im)
        }
        fn mul(self, o: Self) -> Self {
            Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
        }
        fn conj(self) -> Self {
            Self::new(self.re, -self.im)
        }
        fn abs(self) -> f64 {
            self.re.hypot(self.im)
        }
    }

    struct RefRadix2 {
        n: usize,
        bit_rev: Vec<usize>,
        tw_fwd: Vec<RefComplex>,
        tw_inv: Vec<RefComplex>,
    }

    impl RefRadix2 {
        fn new(n: usize) -> Self {
            let bits = n.trailing_zeros();
            let bit_rev = (0..n)
                .map(|i| if bits == 0 { 0 } else { i.reverse_bits() >> (usize::BITS - bits) })
                .collect();
            let half = n / 2;
            let mut tw_fwd = Vec::with_capacity(half);
            let mut tw_inv = Vec::with_capacity(half);
            for k in 0..half {
                let (s, c) = (-2.0 * PI * (k as f64) / (n as f64)).sin_cos();
                tw_fwd.push(RefComplex::new(c, s));
                tw_inv.push(RefComplex::new(c, -s));
            }
            Self {
                n,
                bit_rev,
                tw_fwd,
                tw_inv,
            }
        }

        fn execute(&self, data: &mut [RefComplex], inverse: bool) {
            let n = self.n;
            if n <= 1 {
                return;
            }
            for (i, &rev) in self.bit_rev.iter().enumerate() {
                if i < rev {
                    data.swap(i, rev);
                }
            }
            let tw = if inverse { &self.tw_inv } else { &self.tw_fwd };
            let mut len = 2usize;
            while len <= n {
                let half = len / 2;
                let step = n / len;
                for start in (0..n).step_by(len) {
                    for k in 0..half {
                        let u = data[start + k];
                        let v = data[start + k + half].mul(tw[k * step]);
                        data[start + k] = u.add(v);
                        data[start + k + half] = u.sub(v);
                    }
                }
                len <<= 1;
            }
            if inverse {
                let inv_n = 1.0 / (n as f64);
                for c in data.iter_mut() {
                    c.re *= inv_n;
                    c.im *= inv_n;
                }
            }
        }
    }

    struct RefFft1d {
        n: usize,
        rad2: RefRadix2,
        bluestein: Option<(usize, Vec<RefComplex>, Vec<RefComplex>, Vec<RefComplex>)>,
    }

    impl RefFft1d {
        fn new(n: usize) -> Self {
            if n.is_power_of_two() {
                Self {
                    n,
                    rad2: RefRadix2::new(n),
                    bluestein: None,
                }
            } else {
                let m = (2 * n - 1).next_power_of_two();
                let rad2 = RefRadix2::new(m);
                let mut chirp = Vec::with_capacity(n);
                for k in 0..n {
                    let kk = ((k as u64) * (k as u64)) % (2 * n as u64);
                    let (s, c) = (-PI * (kk as f64) / (n as f64)).sin_cos();
                    chirp.push(RefComplex::new(c, s));
                }
                let mut b = vec![RefComplex::default(); m];
                b[0] = chirp[0].conj();
                for k in 1..n {
                    let v = chirp[k].conj();
                    b[k] = v;
                    b[m - k] = v;
                }
                rad2.execute(&mut b, false);
                Self {
                    n,
                    rad2,
                    bluestein: Some((m, chirp, b, vec![RefComplex::default(); m])),
                }
            }
        }

        fn execute(&mut self, data: &mut [RefComplex], inverse: bool) {
            if let Some((m, chirp, b_fft, scratch)) = self.bluestein.as_mut() {
                let n = self.n;
                let m = *m;
                if inverse {
                    for c in data.iter_mut() {
                        c.im = -c.im;
                    }
                }
                scratch.fill(RefComplex::default());
                for k in 0..n {
                    scratch[k] = data[k].mul(chirp[k]);
                }
                self.rad2.execute(scratch, false);
                for k in 0..m {
                    scratch[k] = scratch[k].mul(b_fft[k]);
                }
                self.rad2.execute(scratch, true);
                if inverse {
                    let inv_n = 1.0 / (n as f64);
                    for k in 0..n {
                        let v = scratch[k].mul(chirp[k]).conj();
                        data[k] = RefComplex::new(v.re * inv_n, v.im * inv_n);
                    }
                } else {
                    for k in 0..n {
                        data[k] = scratch[k].mul(chirp[k]);
                    }
                }
            } else {
                self.rad2.execute(data, inverse);
            }
        }
    }

    fn ref_fft2d_forward(input: &[f32], h: usize, w: usize) -> Vec<RefComplex> {
        let mut row_plan = RefFft1d::new(w);
        let mut col_plan = RefFft1d::new(h);
        let mut buf: Vec<RefComplex> = input
            .iter()
            .map(|&v| RefComplex::new(f64::from(v), 0.0))
            .collect();
        for y in 0..h {
            row_plan.execute(&mut buf[y * w..(y + 1) * w], false);
        }
        let mut col = vec![RefComplex::default(); h];
        for x in 0..w {
            for y in 0..h {
                col[y] = buf[y * w + x];
            }
            col_plan.execute(&mut col, false);
            for y in 0..h {
                buf[y * w + x] = col[y];
            }
        }
        buf
    }

    fn ref_phase_correlate_f64(a: &[f32], b: &[f32], h: usize, w: usize) -> (f64, f64, f64) {
        let fft_a = ref_fft2d_forward(a, h, w);
        let mut buf = ref_fft2d_forward(b, h, w);
        for (slot, &av) in buf.iter_mut().zip(fft_a.iter()) {
            let cross = av.mul(slot.conj());
            let mag = cross.abs().max(1e-9);
            *slot = RefComplex::new(cross.re / mag, cross.im / mag);
        }
        let mut row_plan = RefFft1d::new(w);
        let mut col_plan = RefFft1d::new(h);
        for y in 0..h {
            row_plan.execute(&mut buf[y * w..(y + 1) * w], true);
        }
        let mut col = vec![RefComplex::default(); h];
        for x in 0..w {
            for y in 0..h {
                col[y] = buf[y * w + x];
            }
            col_plan.execute(&mut col, true);
            for y in 0..h {
                buf[y * w + x] = col[y];
            }
        }
        let mut best_idx = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for (idx, c) in buf.iter().enumerate() {
            if c.re > best_val {
                best_val = c.re;
                best_idx = idx;
            }
        }
        let y = best_idx / w;
        let x = best_idx % w;
        let vertex = |before: f64, at: f64, after: f64| -> f64 {
            let bend = before - 2.0 * at + after;
            if bend >= 0.0 {
                0.0
            } else {
                0.5 * (before - after) / bend
            }
        };
        let mut dy = y as f64
            + vertex(
                buf[((y + h - 1) % h) * w + x].re,
                buf[y * w + x].re,
                buf[((y + 1) % h) * w + x].re,
            );
        let mut dx = x as f64
            + vertex(
                buf[y * w + (x + w - 1) % w].re,
                buf[y * w + x].re,
                buf[y * w + (x + 1) % w].re,
            );
        if dy > (h as f64) * 0.5 {
            dy -= h as f64;
        }
        if dx > (w as f64) * 0.5 {
            dx -= w as f64;
        }
        (best_val, dy, dx)
    }

    #[test]
    fn fast_pow2_f32_rfft2_matches_reference_f64_bluestein_parity() {
        // 1. Exact spectral + inverse parity on power-of-2 shapes (<1e-4 max abs diff!).
        for (h, w) in [(32usize, 32usize), (64usize, 64usize), (32usize, 64usize)] {
            let pic = synthetic_textured_picture(w, h);
            let rgb = composite_over_white_chw(&pic);
            let gray = mean_rgb_gray(&rgb, h, w);
            let hann_h = hann_window_periodic(h);
            let hann_w = hann_window_periodic(w);
            let a = edge_map(&gray, h, w, true, &hann_h, &hann_w);
            let shifted = warp_chw(
                &gray,
                1,
                h,
                w,
                1.0,
                1.0,
                -4.0 / w as f64,
                3.0 / h as f64,
                WarpMode::Bilinear,
            );
            let b = edge_map(&shifted, h, w, true, &hann_h, &hann_w);

            // Check complex spectrum parity against f64 reference across all half-spectrum bins.
            let ref_spec = ref_fft2d_forward(&a, h, w);
            let plan = Fft2dPlan::new(h, w);
            let mut scratch = Fft2dScratch::new(&plan);
            let fast_spec = plan.forward_real(&a, &mut scratch);
            let mut max_spec_diff = 0.0_f64;
            for u in 0..plan.half_w {
                for v in 0..h {
                    let r = ref_spec[v * w + u];
                    let f = fast_spec[u * plan.col_stride + v];
                    max_spec_diff = max_spec_diff
                        .max((r.re - f64::from(f.re)).abs())
                        .max((r.im - f64::from(f.im)).abs());
                }
            }
            assert!(
                max_spec_diff < 1e-4,
                "pow2 {h}x{w} spectrum max_abs_diff={max_spec_diff} >= 1e-4"
            );

            // Check phase-correlation shift parity against f64 reference (<1e-4 px!).
            let (_ref_p, ref_dy, ref_dx) = ref_phase_correlate_f64(&a, &b, h, w);
            let (_fast_p, fast_dy, fast_dx) = phase_correlate(&plan, &mut scratch, &fast_spec, &b);
            assert!(
                (ref_dy - fast_dy).abs() < 1e-4 && (ref_dx - fast_dx).abs() < 1e-4,
                "pow2 {h}x{w}: ref=({ref_dy},{ref_dx}) vs fast=({fast_dy},{fast_dx})"
            );
        }

        // 2. Non-power-of-2 shapes (including 896x1184's 3:4 aspect ratio e.g. 97x128 & 48x64):
        //    Hann-windowed edge phase correlation recovers matching shifts without wraparound artifacts.
        for (h, w) in [(48usize, 64usize), (97usize, 128usize)] {
            let pic = synthetic_textured_picture(w, h);
            let rgb = composite_over_white_chw(&pic);
            let gray = mean_rgb_gray(&rgb, h, w);
            let hann_h = hann_window_periodic(h);
            let hann_w = hann_window_periodic(w);
            let a = edge_map(&gray, h, w, true, &hann_h, &hann_w);
            let shifted = warp_chw(
                &gray,
                1,
                h,
                w,
                1.0,
                1.0,
                -5.0 / w as f64,
                4.0 / h as f64,
                WarpMode::Bilinear,
            );
            let b = edge_map(&shifted, h, w, true, &hann_h, &hann_w);

            let (_ref_p, ref_dy, ref_dx) = ref_phase_correlate_f64(&a, &b, h, w);
            let plan = Fft2dPlan::new(h, w);
            let mut scratch = Fft2dScratch::new(&plan);
            let fft_a = plan.forward_real(&a, &mut scratch);
            let (_fast_p, fast_dy, fast_dx) = phase_correlate(&plan, &mut scratch, &fft_a, &b);
            assert!(
                (ref_dy - fast_dy).abs() < 0.05 && (ref_dx - fast_dx).abs() < 0.05,
                "non-pow2 {h}x{w}: ref=({ref_dy:.4},{ref_dx:.4}) vs fast=({fast_dy:.4},{fast_dx:.4})"
            );
        }
    }

    /// A scene without repeats, as RGB8, seen through a window of `w` by `h` that begins at `x0`, `y0` and is `zoom` times as near.
    fn seen(w: usize, h: usize, x0: f64, y0: f64, zoom: f64) -> Vec<u8> {
        let hash = |x: f64, y: f64, c: i64| (((x as i64).wrapping_mul(73_856_093) ^ (y as i64).wrapping_mul(19_349_663) ^ c.wrapping_mul(83_492_791)).rem_euclid(9973) % 200) as f64;
        let mut rgb = Vec::with_capacity(w * h * 3);
        for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
            let (x, y) = (x0 + x as f64 / zoom, y0 + y as f64 / zoom);
            for c in 0..3 {
                // Hills between random heights, `side` pixels apart: no two neighbours are alike.
                let of = |side: f64| {
                    let (i, j, c) = ((x / side).floor(), (y / side).floor(), c + side as i64);
                    let (u, v) = (x / side - i, y / side - j);
                    (hash(i, j, c) * (1.0 - u) + hash(i + 1.0, j, c) * u) * (1.0 - v) + (hash(i, j + 1.0, c) * (1.0 - u) + hash(i + 1.0, j + 1.0, c) * u) * v
                };
                rgb.push((0.5 * of(47.0) + 0.3 * of(19.0) + 0.2 * of(7.0) + 25.0) as u8);
            }
        }
        rgb
    }

    fn measured_small() -> KeepUnchangedConfig { KeepUnchangedConfig { measure_side: 128, ..KeepUnchangedConfig::snapback() } }

    /// cr-667: a result that shows another part of the scene, or shows it nearer, is no edit in place. It's left as it was made, whatever it shares.
    #[test]
    fn a_result_framed_anew_is_left_as_it_was_made() {
        for (what, (w, h), x, y, zoom) in [
            ("13 % to the side and 16 % down", (512usize, 384usize), 34.0, 38.0, 1.0),
            ("a quarter to the side", (512, 384), 228.0, 100.0, 1.0),
            ("2.7 % to the side", (512, 384), 114.0, 100.0, 1.0),
            ("nearer", (512, 384), 111.5, 108.6, 1.03),
            ("7 % down, of a wide picture", (1024, 256), 100.0, 118.0, 1.0),
        ] {
            let original = SourceImage::rgb8(w, h, seen(w, h, 100.0, 100.0, 1.0)).unwrap();
            let result = seen(w, h, x, y, zoom);
            let (out, kept) = preserve_unchanged_rgb8(&original, &result, w, h, &measured_small()).unwrap();
            assert_eq!((kept.skipped.as_deref(), kept.fraction), (Some("the framing changed"), 0.0), "{what}: {kept:?}");
            assert!(out == result, "{what}");
        }
    }

    /// One that lies a few pixels off is put back into its place. What that uncovers at an edge is never filled by the last row or column again and
    /// again, though the edit reaches that edge; and what wasn't edited is the original's.
    #[test]
    fn a_drift_is_taken_back_without_repeating_an_edge() {
        let (w, h) = (512usize, 384usize);
        let original = SourceImage::rgb8(w, h, seen(w, h, 100.0, 100.0, 1.0)).unwrap();
        for (dx, dy) in [(6.0, 0.0), (-6.0, 0.0), (0.0, 5.0), (0.0, -5.0), (-5.0, 4.0)] {
            // Everything within 60 px of an edge is edited.
            let mut result = seen(w, h, 100.0 + dx, 100.0 + dy, 1.0);
            let edited = |x: usize, y: usize| x < 60 || y < 60 || x >= w - 60 || y >= h - 60;
            for i in (0..w * h).filter(|i| edited(i % w, i / w)) { result[i * 3] = 255 - result[i * 3]; result[i * 3 + 2] = 255 - result[i * 3 + 2]; }
            let (out, kept) = preserve_unchanged_rgb8(&original, &result, w, h, &measured_small()).unwrap();
            assert!(kept.skipped.is_none() && (kept.shift.0 + dx).abs() < 1.0 && (kept.shift.1 + dy).abs() < 1.0, "{dx},{dy}: {kept:?}");
            let off = |a: usize, b: usize| (0..3).map(|c| out[a * 3 + c].abs_diff(out[b * 3 + c]) as f64).sum::<f64>();
            let (row, column) = (|y: usize, to: usize| (0..w).map(|x| off(y * w + x, to * w + x)).sum::<f64>() / w as f64, |x: usize, to: usize| (0..h).map(|y| off(y * w + x, y * w + to)).sum::<f64>() / h as f64);
            for i in 0..12 {
                let four = [row(i, i + 1), row(h - 2 - i, h - 1 - i), column(i, i + 1), column(w - 2 - i, w - 1 - i)];
                assert!(four.iter().all(|off| *off > 0.5), "{dx},{dy}: a row or column repeats, {i} from the edge: {four:?}");
            }
            // And from where the gap ends the edit is in its right place, as well as the search finds it.
            let right = seen(w, h, 100.0, 100.0, 1.0);
            let beside = |x: usize, y: usize, kx: isize, ky: isize| {
                let i = (y.wrapping_add_signed(ky) * w + x.wrapping_add_signed(kx)) * 3;
                out[(y * w + x) * 3].abs_diff(255 - right[i]) as u64 + out[(y * w + x) * 3 + 1].abs_diff(right[i + 1]) as u64
            };
            let across = |xs: std::ops::Range<usize>| (-8..=8).min_by_key(|&k| xs.clone().flat_map(|x| (20..h - 20).map(move |y| (x, y))).map(|(x, y)| beside(x, y, k, 0)).sum::<u64>()).unwrap();
            let down = |ys: std::ops::Range<usize>| (-8..=8).min_by_key(|&k| ys.clone().flat_map(|y| (20..w - 20).map(move |x| (x, y))).map(|(x, y)| beside(x, y, 0, k)).sum::<u64>()).unwrap();
            let moved = [across(8..18), across(w - 18..w - 8), down(8..18), down(h - 18..h - 8)];
            assert!(moved.iter().all(|k| k.abs() <= 2), "{dx},{dy}: the edit lies beside its place at left, right, top, bottom: {moved:?}");
            for (x, y) in [(256usize, 192usize), (150, 120), (380, 270)] { assert_eq!(out[(y * w + x) * 3..][..3], original.pixels[(y * w + x) * 3..][..3], "{dx},{dy} at {x},{y}"); }
        }
    }

    #[test]
    fn preserve_unchanged_rgb8_bit_exact_on_local_edit_and_bypasses_global_edits() {
        let (w, h) = (96usize, 96usize);
        let pic = synthetic_textured_picture(w, h);
        let pic_from_rgb8 = SourceImage::from_rgb8(w, h, pic.pixels.clone()).unwrap();
        assert_eq!(pic_from_rgb8, pic);

        // 1. Local edit with subtle background drift (+2/-2 per channel):
        //    far untouched pixels MUST be restored BIT-EXACT (zero ±1 rounding drift) while the
        //    edited bright-red patch in [36..60, 36..60] is preserved!
        let mut local_edit = pic.pixels.clone();
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 3;
                if (36..60).contains(&y) && (36..60).contains(&x) {
                    local_edit[off] = 255;
                    local_edit[off + 1] = 0;
                    local_edit[off + 2] = 0;
                } else {
                    local_edit[off] = local_edit[off].saturating_add(2);
                    local_edit[off + 1] = local_edit[off + 1].saturating_sub(2);
                }
            }
        }
        let cfg = KeepUnchangedConfig {
            measure_side: 96,
            ..KeepUnchangedConfig::default()
        };
        let (preserved, kept) =
            preserve_unchanged_rgb8(&pic_from_rgb8, &local_edit, w, h, &cfg).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);
        assert!(kept.fraction > 0.55 && kept.fraction < 0.95);
        // Far untouched corners must match source pixels bit-for-bit!
        for &(tx, ty) in &[(2, 2), (4, 8), (w - 3, 3), (3, h - 3), (w - 4, h - 4)] {
            let off = (ty * w + tx) * 3;
            assert_eq!(
                &preserved[off..off + 3],
                &pic.pixels[off..off + 3],
                "untouched pixel ({tx},{ty}) drifted from source"
            );
        }
        // Center of edited patch stays edited bright red!
        let fg_off = (48 * w + 48) * 3;
        assert_eq!(&preserved[fg_off..fg_off + 3], &[255, 0, 0]);

        // 2. Day -> night global darkening shift: auto-bypasses and returns output_rgb bit-exact!
        let night_rgb: Vec<u8> = pic
            .pixels
            .chunks_exact(3)
            .flat_map(|px| [px[0] / 4, px[1] / 4, (px[2] / 2).saturating_add(15)])
            .collect();
        let (out_night, kept_night) =
            preserve_unchanged_rgb8(&pic, &night_rgb, w, h, &fast_test_cfg()).unwrap();
        assert_eq!(out_night, night_rgb);
        assert!(
            kept_night.skipped.is_some(),
            "day->night edit must auto-bypass, got {kept_night:?}"
        );

        // 3. Global warm relight (> 8.0 mean Lab ΔE): auto-bypasses cleanly.
        let relit_rgb: Vec<u8> = pic
            .pixels
            .chunks_exact(3)
            .flat_map(|px| {
                [
                    px[0].saturating_add(70),
                    px[1].saturating_sub(50),
                    px[2].saturating_sub(60),
                ]
            })
            .collect();
        let (out_relit, kept_relit) =
            preserve_unchanged_rgb8(&pic, &relit_rgb, w, h, &fast_test_cfg()).unwrap();
        assert_eq!(out_relit, relit_rgb);
        assert!(kept_relit.skipped.is_some());

        // 4. Aspect-ratio crop (> 4%): auto-bypasses cleanly.
        let cropped_rgb = vec![128u8; 96 * 64 * 3];
        let (out_crop, kept_crop) =
            preserve_unchanged_rgb8(&pic, &cropped_rgb, 96, 64, &fast_test_cfg()).unwrap();
        assert_eq!(out_crop, cropped_rgb);
        assert_eq!(kept_crop.skipped.as_deref(), Some("the framing changed"));

        // 5. Upscale (> 1.25x): auto-bypasses cleanly.
        let upscaled_rgb = vec![128u8; 144 * 144 * 3];
        let (out_up, kept_up) =
            preserve_unchanged_rgb8(&pic, &upscaled_rgb, 144, 144, &fast_test_cfg()).unwrap();
        assert_eq!(out_up, upscaled_rgb);
        assert_eq!(
            kept_up.skipped.as_deref(),
            Some("the picture is smaller than the canvas")
        );

        // 6. Transparent source picture (> 0.1% alpha < 0.5): auto-bypasses cleanly.
        let mut rgba = vec![180u8; 64 * 64 * 4];
        for px in rgba.as_chunks_mut::<4>().0.iter_mut().take(32) {
            px[3] = 0;
        }
        let pic_alpha = SourceImage::from_rgba8(64, 64, rgba).unwrap();
        let out_in = vec![90u8; 64 * 64 * 3];
        let (out_a, kept_a) =
            preserve_unchanged_rgb8(&pic_alpha, &out_in, 64, 64, &fast_test_cfg()).unwrap();
        assert_eq!(out_a, out_in);
        assert_eq!(
            kept_a.skipped.as_deref(),
            Some("the picture has transparency")
        );

        // 7. `preserve_unchanged_rgba8_masked` preserves exact alpha on transparent source AND
        //    bypasses cleanly when the decoded output introduces transparency.
        let mut trans_out = vec![120u8; 64 * 64 * 4];
        for px in trans_out.as_chunks_mut::<4>().0.iter_mut().take(64) {
            *px = [10, 20, 30, 0];
        }
        let opaque_pic = SourceImage::from_rgba8(64, 64, vec![200u8; 64 * 64 * 4]).unwrap();
        let (kept_trans_out, kept_info) = preserve_unchanged_rgba8_masked(
            &opaque_pic,
            None,
            trans_out.clone(),
            64,
            64,
            &fast_test_cfg(),
        )
        .unwrap();
        assert_eq!(kept_trans_out, trans_out);
        assert_eq!(
            kept_info.skipped.as_deref(),
            Some("the edit made the picture transparent")
        );
    }

    #[test]
    fn exact_l2_edt_and_srgb_lab_roundtrip_match_reference() {
        // 1. Exact O(W*H) Felzenszwalb-Huttenlocher 2D L2 EDT vs brute-force O(W^2*H^2).
        let (w, h) = (29usize, 23usize);
        let mut core = vec![false; w * h];
        // Isolated pixels + empty columns + corner + small disk.
        core[0] = true;
        core[11 * w + 14] = true;
        core[11 * w + 15] = true;
        core[12 * w + 14] = true;
        core[20 * w + 25] = true;
        let edt = euclidean_distance_transform_sq(&core, w, h);
        for y in 0..h {
            for x in 0..w {
                let mut best = f32::INFINITY;
                for cy in 0..h {
                    for cx in 0..w {
                        if core[cy * w + cx] {
                            let dx = x as f32 - cx as f32;
                            let dy = y as f32 - cy as f32;
                            best = best.min(dx * dx + dy * dy);
                        }
                    }
                }
                assert!(
                    (edt[y * w + x] - best).abs() < 1e-5,
                    "EDT mismatch at ({x},{y}): got {} expected {best}",
                    edt[y * w + x]
                );
            }
        }
        // Empty core returns INFINITY everywhere cleanly (zero NaN/cancellation).
        let empty = vec![false; 16 * 12];
        assert!(euclidean_distance_transform_sq(&empty, 16, 12)
            .iter()
            .all(|v| v.is_infinite() && v.is_sign_positive()));

        // 2. sRGB <-> CIE-Lab D65 roundtrip parity across full [0, 1]^3 cube.
        for &r in &[0.0_f32, 0.01, 0.04, 0.25, 0.5, 0.85, 1.0] {
            for &g in &[0.0_f32, 0.02, 0.3, 0.7, 1.0] {
                for &b in &[0.0_f32, 0.05, 0.4, 0.9, 1.0] {
                    let lab = rgb_pixel_to_lab([r, g, b]);
                    let rec = lab_pixel_to_rgb(lab);
                    assert!(
                        (r - rec[0]).abs() < 1e-4
                            && (g - rec[1]).abs() < 1e-4
                            && (b - rec[2]).abs() < 1e-4,
                        "sRGB<->Lab roundtrip error for [{r},{g},{b}] -> {lab:?} -> {rec:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn snapback_cie_lab_ring_shade_match_and_two_band_eliminate_seam_and_halo() {
        // High-frequency textured portrait/fabric background + localized edit + DiT exposure shift
        // (+12 u8 ≈ +5 L* brightening across the whole DiT output) + mild DiT softening.
        let (w, h) = (256usize, 256usize);
        let mut src_pixels = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                // Fine 2-px skin/fabric micro-texture on warm mid-tone surface.
                let pore = if ((x / 2) + (y / 2)) % 2 == 0 { 14 } else { -14 };
                let grad_x = (x as i32 - 128) / 8;
                let grad_y = (y as i32 - 128) / 8;
                let r = (145 + pore + grad_x).clamp(20, 220) as u8;
                let g = (120 + pore + grad_y).clamp(20, 220) as u8;
                let b = (105 + pore).clamp(20, 220) as u8;
                src_pixels.extend_from_slice(&[r, g, b]);
            }
        }
        let pic = SourceImage::rgb8(w, h, src_pixels.clone()).unwrap();

        // Simulate DiT output:
        // - Global +12 u8 exposure shift (within global_shift=8 ΔE guard, typical of minimax-h3-image)
        // - Mild VAE softening on background (micro-texture amplitude halved)
        // - Localized circular dark-blue object edited in center (radius 24 around (128, 128)),
        //   also brightened by the same +12 u8 DiT exposure offset.
        let mut dit_out = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - 128.0;
                let dy = y as f32 - 128.0;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist <= 24.0 {
                    // Edited deep-blue patch shifted by +12 exposure from target (30, 55, 155).
                    dit_out.extend_from_slice(&[42, 67, 167]);
                } else {
                    let pore_soft = if ((x / 2) + (y / 2)) % 2 == 0 { 6 } else { -6 };
                    let grad_x = (x as i32 - 128) / 8;
                    let grad_y = (y as i32 - 128) / 8;
                    let r = (145 + 12 + pore_soft + grad_x).clamp(0, 255) as u8;
                    let g = (120 + 12 + pore_soft + grad_y).clamp(0, 255) as u8;
                    let b = (105 + 12 + pore_soft).clamp(0, 255) as u8;
                    dit_out.extend_from_slice(&[r, g, b]);
                }
            }
        }

        let cfg_snap = KeepUnchangedConfig {
            measure_side: 256,
            ..KeepUnchangedConfig::snapback()
        };
        let cfg_no_sm = KeepUnchangedConfig {
            measure_side: 256,
            shade_match: false,
            two_band_blend: false,
            ..KeepUnchangedConfig::default()
        };

        let (snapped, kept_sm) = preserve_unchanged_rgb8(&pic, &dit_out, w, h, &cfg_snap).unwrap();
        let (plain, kept_plain) = preserve_unchanged_rgb8(&pic, &dit_out, w, h, &cfg_no_sm).unwrap();
        assert!(kept_sm.skipped.is_none(), "unexpected skip: {:?}", kept_sm.skipped);
        assert!(kept_plain.skipped.is_none());

        // 1. Far untouched pixels are 100% bit-exact in `snapped`.
        for &(tx, ty) in &[(8, 8), (240, 12), (10, 240), (244, 244)] {
            let off = (ty * w + tx) * 3;
            assert_eq!(&snapped[off..off + 3], &src_pixels[off..off + 3]);
        }

        // 2. CIE-Lab ring shade-matching eliminates the +12 u8 exposure step on the boundary ring
        //    (distance 26..34 from center, just outside edited circle): mean absolute luma error
        //    vs original background drops dramatically compared to non-shade-matched blend!
        let ring_luma_err = |buf: &[u8]| -> f64 {
            let mut sum = 0.0_f64;
            let mut cnt = 0usize;
            for y in 0..h {
                for x in 0..w {
                    let d = ((x as f32 - 128.0).hypot(y as f32 - 128.0)) as f64;
                    if (27.0..=32.0).contains(&d) {
                        let off = (y * w + x) * 3;
                        let dr = (f64::from(buf[off]) - f64::from(src_pixels[off])).abs();
                        let dg = (f64::from(buf[off + 1]) - f64::from(src_pixels[off + 1])).abs();
                        let db = (f64::from(buf[off + 2]) - f64::from(src_pixels[off + 2])).abs();
                        sum += (dr + dg + db) / 3.0;
                        cnt += 1;
                    }
                }
            }
            sum / cnt.max(1) as f64
        };
        let err_sm = ring_luma_err(&snapped);
        let err_plain = ring_luma_err(&plain);
        assert!(
            err_sm < err_plain * 0.5 && err_sm < 4.0,
            "CIE-Lab ring shade-match failed to remove exposure step: err_sm={err_sm:.2} vs err_plain={err_plain:.2}"
        );

        // 3. 2-band frequency blend preserves original high-frequency micro-texture in the outer
        //    feather ring (no 60 px softening halo!) compared to single-band alpha blend.
        let cfg_single_band = KeepUnchangedConfig {
            two_band_blend: false,
            ..cfg_snap
        };
        let (single_band, _) =
            preserve_unchanged_rgb8(&pic, &dit_out, w, h, &cfg_single_band).unwrap();
        let hf_energy = |buf: &[u8]| -> f64 {
            let mut sum = 0.0_f64;
            let mut cnt = 0usize;
            for y in 2..(h - 2) {
                for x in 2..(w - 2) {
                    let d = ((x as f32 - 128.0).hypot(y as f32 - 128.0)) as f64;
                    if (29.0..=32.0).contains(&d) {
                        let c = f64::from(buf[(y * w + x) * 3]);
                        let r = f64::from(buf[(y * w + x + 2) * 3]);
                        sum += (c - r).abs();
                        cnt += 1;
                    }
                }
            }
            sum / cnt.max(1) as f64
        };
        let hf_orig = hf_energy(&src_pixels);
        let hf_two = hf_energy(&snapped);
        let hf_one = hf_energy(&single_band);
        assert!(
            hf_two > hf_one && hf_two > hf_orig * 0.90,
            "2-band blend should preserve HF sharpness in outer feather ring: orig={hf_orig:.2} two_band={hf_two:.2} single_band={hf_one:.2}"
        );
    }

    #[test]
    fn five_turn_chained_edits_keep_untouched_pixels_bit_exact_and_all_edits_intact() {
        let (w, h) = (192usize, 192usize);
        let turn0 = synthetic_textured_picture(w, h);
        let cfg = KeepUnchangedConfig {
            measure_side: 192,
            ..KeepUnchangedConfig::snapback()
        };

        // 5 distinct localized edit regions (simulating eyeglasses, jacket, lapel pin, hat, mug).
        let edits: &[((usize, usize, usize, usize), [u8; 3])] = &[
            ((24, 24, 48, 44), [240, 190, 20]),   // Turn 1: gold glasses
            ((120, 24, 152, 52), [130, 15, 45]),  // Turn 2: burgundy accent
            ((24, 128, 48, 152), [235, 240, 248]), // Turn 3: silver lapel pin
            ((128, 124, 160, 156), [20, 110, 45]), // Turn 4: dark green fedora
            ((82, 82, 110, 110), [210, 95, 35]),  // Turn 5: ceramic mug
        ];

        let mut current = turn0.clone();
        for (turn_idx, &((x0, y0, x1, y1), color)) in edits.iter().enumerate() {
            // Simulate realistic per-turn DiT VAE drift (+3/-2/+1 channel bias across whole frame)
            // plus the newly generated localized edit patch.
            let mut dit_rgb = current.pixels.clone();
            for y in 0..h {
                for x in 0..w {
                    let off = (y * w + x) * 3;
                    if (x0..x1).contains(&x) && (y0..y1).contains(&y) {
                        dit_rgb[off] = color[0];
                        dit_rgb[off + 1] = color[1];
                        dit_rgb[off + 2] = color[2];
                    } else {
                        dit_rgb[off] = dit_rgb[off].saturating_add(3);
                        dit_rgb[off + 1] = dit_rgb[off + 1].saturating_sub(2);
                        dit_rgb[off + 2] = dit_rgb[off + 2].saturating_add(1);
                    }
                }
            }
            let (snapped, kept) = preserve_unchanged_rgb8(&current, &dit_rgb, w, h, &cfg).unwrap();
            assert!(
                kept.skipped.is_none(),
                "turn {} unexpectedly skipped: {:?}",
                turn_idx + 1,
                kept.skipped
            );
            current = SourceImage::rgb8(w, h, snapped).unwrap();
        }

        // After 5 chained edits, untouched background regions MUST be 100% BIT-EXACT to Turn 0!
        for &(tx, ty) in &[(4, 4), (96, 8), (184, 8), (8, 96), (184, 96), (6, 184), (96, 184), (184, 184)] {
            let off = (ty * w + tx) * 3;
            assert_eq!(
                &current.pixels[off..off + 3],
                &turn0.pixels[off..off + 3],
                "untouched pixel ({tx},{ty}) drifted after 5 chained edits"
            );
        }

        // All 5 localized edits MUST still be present (earlier turns never erased by later turns!).
        for (idx, &((x0, y0, x1, y1), expected_color)) in edits.iter().enumerate() {
            let cx = (x0 + x1) / 2;
            let cy = (y0 + y1) / 2;
            let off = (cy * w + cx) * 3;
            let got = &current.pixels[off..off + 3];
            // Allow small shade-match adjustment (~15 u8) while verifying dominant edit color stayed!
            for c in 0..3 {
                let diff = (i32::from(got[c]) - i32::from(expected_color[c])).abs();
                assert!(
                    diff < 20,
                    "turn {} edit at ({cx},{cy}) channel {c} lost: got {got:?} expected {expected_color:?}",
                    idx + 1
                );
            }
        }
    }

    #[test]
    fn snapback_global_bg_swap_and_neon_relight_bypass_while_bg_only_swap_keeps_new_bg() {
        let (w, h) = (128usize, 128usize);
        let pic = synthetic_textured_picture(w, h);
        let cfg = KeepUnchangedConfig {
            measure_side: 128,
            ..KeepUnchangedConfig::snapback()
        };

        // 1. Global background swap + subject change (dark medieval dungeon everywhere, ~95% changed):
        //    MUST auto-bypass cleanly and return raw output bit-exact!
        let mut dungeon = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 3;
                let torch = if (50..78).contains(&x) && (40..68).contains(&y) { 180 } else { 0 };
                dungeon[off] = (18 + torch).min(255) as u8;
                dungeon[off + 1] = (14 + torch / 2).min(255) as u8;
                dungeon[off + 2] = 22;
            }
        }
        let (out_dungeon, kept_dungeon) =
            preserve_unchanged_rgb8(&pic, &dungeon, w, h, &cfg).unwrap();
        assert!(
            kept_dungeon.skipped.is_some(),
            "global dungeon swap must auto-bypass, got {kept_dungeon:?}"
        );
        assert_eq!(out_dungeon, dungeon);

        // 2. Global opposite-hue neon cyberpunk pink/cyan rim lighting at night:
        //    MUST auto-bypass cleanly and NEVER freeze original daylight background!
        let mut cyberpunk = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 3;
                if x < w / 2 {
                    cyberpunk[off] = (pic.pixels[off] / 2).saturating_add(120);
                    cyberpunk[off + 1] = pic.pixels[off + 1] / 5;
                    cyberpunk[off + 2] = (pic.pixels[off + 2] / 2).saturating_add(90);
                } else {
                    cyberpunk[off] = pic.pixels[off] / 5;
                    cyberpunk[off + 1] = (pic.pixels[off + 1] / 2).saturating_add(110);
                    cyberpunk[off + 2] = (pic.pixels[off + 2] / 2).saturating_add(125);
                }
            }
        }
        let (out_cyber, kept_cyber) =
            preserve_unchanged_rgb8(&pic, &cyberpunk, w, h, &cfg).unwrap();
        assert!(
            kept_cyber.skipped.is_some(),
            "neon cyberpunk relight must auto-bypass, got {kept_cyber:?}"
        );
        assert_eq!(out_cyber, cyberpunk);

        // 3. Background-only replacement (~65% dark dungeon background, untouched 35% central
        //    subject): fresh dark dungeon background stays 100% dark dungeon (NOT frozen back to
        //    original!) while untouched central subject is preserved bit-exact!
        let mut bg_only = pic.pixels.clone();
        for y in 0..h {
            for x in 0..w {
                let in_subject = (28..100).contains(&x) && (28..100).contains(&y); // 72*72 / 128^2 = 31.6%
                if !in_subject {
                    let off = (y * w + x) * 3;
                    bg_only[off] = 16;
                    bg_only[off + 1] = 12;
                    bg_only[off + 2] = 20;
                }
            }
        }
        let (out_bg_only, kept_bg_only) =
            preserve_unchanged_rgb8(&pic, &bg_only, w, h, &cfg).unwrap();
        assert!(kept_bg_only.skipped.is_none());
        // Corner of new dark dungeon background stays dark dungeon (NOT frozen old studio)!
        assert_eq!(&out_bg_only[(4 * w + 4) * 3..(4 * w + 4) * 3 + 3], &[16, 12, 20]);
        // Center of untouched subject stays bit-exact to original!
        let mid_off = (64 * w + 64) * 3;
        assert_eq!(&out_bg_only[mid_off..mid_off + 3], &pic.pixels[mid_off..mid_off + 3]);
    }

    #[test]
    fn snapback_preserves_full_res_nyquist_detail_without_measurement_downscale_loss() {
        // Simulates 16 MP (full-res >> 512 px measurement grid): 1-pixel Nyquist pattern on a
        // 1024x1024 image with `measure_side = 256` (4x scale factor, identical ratio to 2048->512
        // and same downscale-free path as 4096->512 at 16 MP).
        let (w, h) = (1024usize, 1024usize);
        let mut src = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                // Sharp 1-pixel alternating micro-detail + macro rings.
                let fine = if (x ^ y) & 1 == 0 { 22u8 } else { 0u8 };
                let r = ((x / 8) % 200) as u8 + fine;
                let g = ((y / 8) % 200) as u8 + fine;
                let b = (((x + y) / 16) % 180) as u8 + fine;
                src.extend_from_slice(&[r, g, b]);
            }
        }
        let pic = SourceImage::rgb8(w, h, src.clone()).unwrap();

        // Simulate DiT that blurred away 1-pixel Nyquist detail globally AND painted a 128x128 edit.
        let mut dit = src.clone();
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 3;
                if (448..576).contains(&x) && (448..576).contains(&y) {
                    dit[off] = 245;
                    dit[off + 1] = 40;
                    dit[off + 2] = 30;
                } else {
                    // Destroy 1-px Nyquist detail (simulating 2048->4096 VAE softening).
                    dit[off] = ((x / 8) % 200) as u8 + 11;
                    dit[off + 1] = ((y / 8) % 200) as u8 + 11;
                    dit[off + 2] = (((x + y) / 16) % 180) as u8 + 11;
                }
            }
        }
        let cfg = KeepUnchangedConfig {
            measure_side: 256,
            ..KeepUnchangedConfig::snapback()
        };
        let (snapped, kept) = preserve_unchanged_rgb8(&pic, &dit, w, h, &cfg).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);
        assert!(kept.fraction > 0.85, "expected >85% preserved, got {}", kept.fraction);
        // Every single 1-pixel Nyquist sample outside the edit MUST match the raw full-res source
        // BIT-EXACT (proving zero 512/2048 downscale loss!).
        for &(tx, ty) in &[(11, 12), (12, 12), (100, 101), (900, 901), (1010, 1011)] {
            let off = (ty * w + tx) * 3;
            assert_eq!(
                &snapped[off..off + 3],
                &src[off..off + 3],
                "full-res Nyquist pixel ({tx},{ty}) lost sharpness"
            );
        }
        // Center of edited patch stays bright red!
        let fg = (512 * w + 512) * 3;
        assert!(snapped[fg] > 220 && snapped[fg + 1] < 60 && snapped[fg + 2] < 60);
    }

    #[test]
    fn snapback_recovers_2px_shift_before_diffing_with_zero_edge_ghosting() {
        let (w, h) = (128usize, 128usize);
        let pic = synthetic_textured_picture(w, h);
        let src_01 = composite_over_white_chw(&pic);
        // Simulate DiT output with a +2 px horizontal & -2 px vertical global drift PLUS a localized
        // green edit patch in [48..80, 48..80] (in shifted coordinates).
        let shifted_01 = warp_chw(
            &src_01,
            3,
            h,
            w,
            1.0,
            1.0,
            -4.0 / w as f64, // +2 px shift
            4.0 / h as f64,  // -2 px shift
            WarpMode::Bilinear,
        );
        let mut dit_rgb = vec![0u8; w * h * 3];
        let hw = w * h;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let off = i * 3;
                if (48..80).contains(&x) && (48..80).contains(&y) {
                    dit_rgb[off] = 20;
                    dit_rgb[off + 1] = 210;
                    dit_rgb[off + 2] = 60;
                } else {
                    dit_rgb[off] = (shifted_01[i].clamp(0.0, 1.0) * 255.0).round() as u8;
                    dit_rgb[off + 1] = (shifted_01[hw + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                    dit_rgb[off + 2] =
                        (shifted_01[2 * hw + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        let cfg = KeepUnchangedConfig {
            measure_side: 128,
            max_move: 0.05, // 2 px are much on so small a canvas
            ..KeepUnchangedConfig::snapback()
        };
        let (snapped, kept) = preserve_unchanged_rgb8(&pic, &dit_rgb, w, h, &cfg).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);
        assert!(
            kept.shift.0.abs() > 1.0 && kept.shift.1.abs() > 1.0,
            "FFT alignment failed to recover ~2 px shift: {:?}",
            kept.shift
        );
        assert!(
            kept.fraction > 0.70,
            "aligned localized edit should preserve >70% background, got {}",
            kept.fraction
        );
        // Untouched high-contrast background corners must be restored BIT-EXACT (zero ghosting!).
        for &(tx, ty) in &[(6, 6), (120, 8), (8, 120), (118, 118)] {
            let off = (ty * w + tx) * 3;
            assert_eq!(
                &snapped[off..off + 3],
                &pic.pixels[off..off + 3],
                "shifted background pixel ({tx},{ty}) ghosted instead of snapping back"
            );
        }
        // Center of edited patch stays bright green!
        let fg = (64 * w + 64) * 3;
        assert!(snapped[fg + 1] > 180 && snapped[fg] < 60);
    }

    #[test]
    fn preserve_unchanged_rgb8_masked_dark_wide_outpaint_preserves_full_interior_without_erosion_or_bypass() {
        use crate::edit_frame::{EditFrame, OutpaintFill, prepare_edit_frame_with_options};

        // 1. Wide dark outpaint (>90% margin) against `OutpaintFill::White`:
        //    64x64 dark textured interior centered in 256x256 canvas (93.75% outpaint margin >
        //    KEEP_GLOBAL_FRACTION = 0.85!). Previously unmasked `compute_keep_plan` saw 94% White
        //    vs dark margin disagreement, marked the margin `core=true`, tripped `KeepPlan::Bypass`,
        //    and eroded 30-123 px inward from the rim.
        let (sw, sh) = (64u32, 64u32);
        let mut dark_src = Vec::with_capacity((sw * sh * 3) as usize);
        for y in 0..sh {
            for x in 0..sw {
                let tex = if ((x / 4) + (y / 4)) % 2 == 0 { 10u8 } else { 0u8 };
                dark_src.extend_from_slice(&[14 + tex, 18 + tex, 26 + tex]);
            }
        }
        let (cw, ch) = (256u32, 256u32);
        let wide_frame = EditFrame::rect(-1.5, -1.5, 4.0, 4.0);
        let prepared = prepare_edit_frame_with_options(
            &dark_src, sw, sh, &wide_frame, cw, ch, 4, OutpaintFill::White,
        )
        .unwrap();
        let mask = prepared.mask_gray.as_ref().expect("outpaint mask");
        let pic = SourceImage::rgb8(cw as usize, ch as usize, prepared.rgb.clone()).unwrap();

        // Generated output: dark starry night across the entire 93.75% margin + mild ±2 VAE drift
        // inside the original interior.
        let mut gen_rgb = vec![0u8; (cw * ch * 3) as usize];
        for y in 0..(ch as usize) {
            for x in 0..(cw as usize) {
                let i = y * (cw as usize) + x;
                let off = i * 3;
                if mask[i] == 0 {
                    gen_rgb[off] = pic.pixels[off].saturating_add(2);
                    gen_rgb[off + 1] = pic.pixels[off + 1].saturating_sub(2);
                    gen_rgb[off + 2] = pic.pixels[off + 2].saturating_add(1);
                } else {
                    gen_rgb[off] = 10;
                    gen_rgb[off + 1] = 14;
                    gen_rgb[off + 2] = 24;
                }
            }
        }
        let cfg = KeepUnchangedConfig {
            measure_side: 256,
            ..KeepUnchangedConfig::default()
        };
        let (out, kept) =
            preserve_unchanged_rgb8_masked(&pic, Some(mask), &gen_rgb, cw as usize, ch as usize, &cfg)
                .unwrap();
        assert!(
            kept.skipped.is_none(),
            "wide dark outpaint must NEVER trip spurious bypass: {kept:?}"
        );
        assert_eq!(kept.fraction, 1.0, "100% of interior overlap must be preserved");

        // EVERY single pixel strictly inside `mask == 0` (right up to the 4 px feather seam —
        // ZERO 30-123 px rim erosion!) MUST match `pic.pixels` bit-exact!
        let mut interior_checked = 0usize;
        for i in 0..(cw as usize * ch as usize) {
            let off = i * 3;
            if mask[i] == 0 {
                assert_eq!(
                    &out[off..off + 3],
                    &pic.pixels[off..off + 3],
                    "interior pixel ({},{}) eroded instead of staying bit-exact",
                    i % (cw as usize),
                    i / (cw as usize)
                );
                interior_checked += 1;
            } else if mask[i] == 255 {
                assert_eq!(
                    &out[off..off + 3],
                    &gen_rgb[off..off + 3],
                    "outpaint margin pixel overwritten"
                );
            }
        }
        assert!(interior_checked > 2500, "expected full interior verified, got {interior_checked}");

        // 2. Outpaint + localized interior edit against White margins:
        //    Interior rim right next to the 4 px feather seam stays bit-exact (ZERO EDT dilation
        //    from synthetic White margins!), while the localized center edit stays intact.
        let (sw2, sh2) = (160u32, 160u32);
        let dark_pic2 = synthetic_textured_picture(sw2 as usize, sh2 as usize);
        let mid_frame = EditFrame::rect(-0.3, -0.3, 1.6, 1.6);
        let prep2 = prepare_edit_frame_with_options(
            &dark_pic2.pixels, sw2, sh2, &mid_frame, cw, ch, 4, OutpaintFill::White,
        )
        .unwrap();
        let mask2 = prep2.mask_gray.as_ref().expect("outpaint mask2");
        let pic2 = SourceImage::rgb8(cw as usize, ch as usize, prep2.rgb.clone()).unwrap();
        let mut gen2 = pic2.pixels.clone();
        for y in 0..(ch as usize) {
            for x in 0..(cw as usize) {
                let i = y * (cw as usize) + x;
                let off = i * 3;
                if mask2[i] > 0 {
                    gen2[off] = 20;
                    gen2[off + 1] = 30;
                    gen2[off + 2] = 45;
                } else if (118..138).contains(&x) && (118..138).contains(&y) {
                    gen2[off] = 245;
                    gen2[off + 1] = 20;
                    gen2[off + 2] = 20;
                } else {
                    gen2[off] = gen2[off].saturating_add(2);
                }
            }
        }
        let (out2, kept2) =
            preserve_unchanged_rgb8_masked(&pic2, Some(mask2), &gen2, cw as usize, ch as usize, &cfg)
                .unwrap();
        assert!(kept2.skipped.is_none(), "unexpected skip: {kept2:?}");
        // Rim pixels right inside `mask2 == 0` (1 px past the 4 px outpaint feather) stay bit-exact!
        let (ox, oy, ow, oh) = prep2.overlap_rect;
        for &(rx, ry) in &[
            (ox as usize + 5, oy as usize + 5),
            ((ox + ow) as usize - 6, oy as usize + 5),
            (ox as usize + 5, (oy + oh) as usize - 6),
            ((ox + ow) as usize - 6, (oy + oh) as usize - 6),
        ] {
            let idx = ry * (cw as usize) + rx;
            assert_eq!(mask2[idx], 0, "rim probe ({rx},{ry}) should be inside mask==0");
            assert_eq!(
                &out2[idx * 3..idx * 3 + 3],
                &pic2.pixels[idx * 3..idx * 3 + 3],
                "rim pixel ({rx},{ry}) suffered EDT erosion from outpaint margin"
            );
        }
        // Center red edit stays red and far margin stays dark generated sky!
        let center_off = (128 * (cw as usize) + 128) * 3;
        assert!(out2[center_off] > 220 && out2[center_off + 1] < 40);
        assert_eq!(&out2[0..3], &[20, 30, 45]);
    }

    #[test]
    fn snapback_lab_shade_match_skips_non_still_shadow_halo_and_clamps_channel_shift() {
        let (w, h) = (128usize, 128usize);
        let pic = SourceImage::rgb8(w, h, vec![128u8; w * h * 3]).unwrap();

        // 1. Localized bright neutral subject (r <= 12) surrounded by a colored blue glow halo
        //    (12 < r <= 26, `[122, 125, 141]` vs `[128, 128, 128]` -> `de_corr ≈ 7.3 ΔE` strictly
        //    between `still_delta_e = 6.0` and `changed_delta_e = 10.0`), covering the ENTIRE
        //    outer shade-match ring (`total_reach = 0.03 * 128 = 3.84 px`) so `< 16` genuinely
        //    still ring pixels exist. Previously `accumulate_ring(false)` fell back to averaging
        //    the blue halo and inverted the neutral subject into yellow!
        let mut halo_out = vec![128u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f32 - 64.0).hypot(y as f32 - 64.0)) as f64;
                let off = (y * w + x) * 3;
                if d <= 12.0 {
                    halo_out[off] = 210;
                    halo_out[off + 1] = 210;
                    halo_out[off + 2] = 210;
                } else if d <= 26.0 {
                    // Blue halo (~7.3 ΔE after drift fit: well above still=6.0, below changed=10.0).
                    halo_out[off] = 122;
                    halo_out[off + 1] = 125;
                    halo_out[off + 2] = 141;
                }
            }
        }
        let cfg = KeepUnchangedConfig {
            measure_side: 128,
            blur_sigma: 0.0,
            ..KeepUnchangedConfig::snapback()
        };
        let (snapped, kept) = preserve_unchanged_rgb8(&pic, &halo_out, w, h, &cfg).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);
        let c = (64 * w + 64) * 3;
        assert_eq!(
            &snapped[c..c + 3],
            &[210, 210, 210],
            "non-still blue glow halo must skip Lab shade-match instead of inverting neutral subject tint"
        );

        // 2. When `>= 16` genuinely still ring pixels exist with a large local residual
        //    (+14 u8 global background offset so `still_indices` passes `< 6.0` ΔE + +22 u8
        //    around the ring so `de_corr ≈ 3.1 < 6.0` while raw `rlab - olab ≈ -8.5 L*`),
        //    per-channel Lab shift MUST be clamped to `[-6.0, 6.0]` (matching `ideogram-4-6`).
        let mut shifted_out = vec![142u8; w * h * 3]; // +14 u8 (~5.3 L* < still=6.0)
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f32 - 64.0).hypot(y as f32 - 64.0)) as f64;
                let off = (y * w + x) * 3;
                if d <= 12.0 {
                    shifted_out[off] = 210;
                    shifted_out[off + 1] = 210;
                    shifted_out[off + 2] = 210;
                } else if d <= 24.0 {
                    // Ring has +22 u8 raw shift (~8.5 L* > 6.0), yet only +8 u8 (~3.1 ΔE < 6.0)
                    // after the global +14 u8 drift fit!
                    shifted_out[off] = 150;
                    shifted_out[off + 1] = 150;
                    shifted_out[off + 2] = 150;
                }
            }
        }
        let (clamped, kept_clamped) =
            preserve_unchanged_rgb8(&pic, &shifted_out, w, h, &cfg).unwrap();
        assert!(kept_clamped.skipped.is_none(), "unexpected skip: {:?}", kept_clamped.skipped);
        let orig_lab = rgb_pixel_to_lab([210.0 / 255.0; 3]);
        let got_lab = rgb_pixel_to_lab([
            f32::from(clamped[c]) / 255.0,
            f32::from(clamped[c + 1]) / 255.0,
            f32::from(clamped[c + 2]) / 255.0,
        ]);
        let dl = orig_lab[0] - got_lab[0];
        assert!(
            dl > 5.0 && dl <= KEEP_STILL_DELTA_E + 0.5,
            "shade-match L* shift must apply and clamp to <= {KEEP_STILL_DELTA_E}, got dl={dl:.2}"
        );
    }

    #[test]
    fn two_band_snapback_preserves_negative_darkening_shadow_residuals() {
        // 1. Direct unclamped signed-residual check for both unmasked and masked Gaussian blur.
        let (bw, bh) = (32usize, 32usize);
        let neg = vec![-0.25_f32; 3 * bw * bh];
        let blurred_unmasked = gaussian_blur_chw(&neg, 3, bh, bw, 1.5).unwrap();
        assert!(
            blurred_unmasked.iter().all(|&v| (v - (-0.25)).abs() < 1e-5),
            "unmasked gaussian_blur_chw must preserve negative signed residuals"
        );
        let valid: Vec<bool> = (0..bh)
            .flat_map(|y| (0..bw).map(move |x| (6..26).contains(&x) && (6..26).contains(&y)))
            .collect();
        let blurred_masked =
            gaussian_blur_chw_masked(&neg, 3, bh, bw, 1.5, Some(&valid)).unwrap();
        for (i, &is_v) in valid.iter().enumerate() {
            let v = blurred_masked[i];
            if is_v {
                assert!(
                    (v - (-0.25)).abs() < 1e-5,
                    "masked gaussian_blur_chw_masked must preserve negative signed residual at {i}, got {v}"
                );
            } else {
                assert_eq!(v, 0.0);
            }
        }

        // 2. End-to-end 2-band snapback with a darkening cast shadow (-18 u8) in the outer feather
        //    ring (`m_high == 0.0, m_low > 0.0`): negative `low_diff_small` MUST survive blurring
        //    and smoothly darken the outer feather ring while keeping fine source micro-texture!
        let (w, h) = (256usize, 256usize);
        let mut src_pixels = Vec::with_capacity(w * h * 3);
        let mut dit_pixels = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let pore = if ((x / 2) + (y / 2)) % 2 == 0 { 10i32 } else { -10i32 };
                let s = (200 + pore) as u8;
                src_pixels.extend_from_slice(&[s, s, s]);
                let d = (x as f32 - 128.0).hypot(y as f32 - 128.0);
                if d <= 24.0 {
                    // Localized dark edited subject (`core`).
                    dit_pixels.extend_from_slice(&[30, 30, 30]);
                } else if d <= 36.0 {
                    // Soft darkening cast shadow (-22 u8, ~8.0 ΔE: strictly inside [6.0, 10.0) on
                    // every pore pixel so `lab_shift` skips it while 2-band outer feather ring
                    // `d in 28.5..=31.0` (`m_high == 0, m_low > 0`) transfers the negative residual).
                    let o = (178 + pore) as u8;
                    dit_pixels.extend_from_slice(&[o, o, o]);
                } else {
                    dit_pixels.extend_from_slice(&[s, s, s]);
                }
            }
        }
        let pic = SourceImage::rgb8(w, h, src_pixels.clone()).unwrap();
        let cfg = KeepUnchangedConfig {
            measure_side: 256,
            blur_sigma: 0.0,
            ..KeepUnchangedConfig::snapback()
        };
        let (snapped, kept) = preserve_unchanged_rgb8(&pic, &dit_pixels, w, h, &cfg).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);

        // Measure mean luminance delta (`snapped - source`) in the pure outer low-band ring
        // (`28.5 <= d <= 31.0`, strictly outside `high_reach ≈ 24 + 3.94` and inside
        // `total_reach ≈ 24 + 7.68`): must be strictly negative (darkened by cast shadow)!
        let mut sum_delta = 0.0_f64;
        let mut cnt = 0usize;
        for y in 0..h {
            for x in 0..w {
                let d = (x as f32 - 128.0).hypot(y as f32 - 128.0);
                if (28.5..=31.0).contains(&d) {
                    let off = (y * w + x) * 3;
                    sum_delta += f64::from(snapped[off]) - f64::from(src_pixels[off]);
                    cnt += 1;
                }
            }
        }
        let mean_delta = sum_delta / cnt.max(1) as f64;
        assert!(
            mean_delta < -2.0,
            "outer 2-band feather ring must darken smoothly under negative cast-shadow residual, got mean_delta={mean_delta:.2}"
        );
    }

    #[test]
    fn outer_roi_gate_suppresses_background_speckles_keeps_subpixel_feather_and_honors_global_bypass()
    {
        // 256x256 textured portrait canvas (`16x16` coarse latent grid @ 16 px/cell).
        let (w, h) = (256usize, 256usize);
        let (gh, gw) = (16usize, 16usize);
        let mut src_pixels = Vec::with_capacity(w * h * 3);
        let mut dit_pixels = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 3 + y * 5) % 140 + 50) as u8;
                let g = ((x * 7 + y * 2) % 130 + 60) as u8;
                let b = ((x * 2 + y * 9) % 120 + 70) as u8;
                src_pixels.extend_from_slice(&[r, g, b]);

                // Localized circular red edit at center (128, 128), radius 16 px.
                let d = (x as f32 - 128.0).hypot(y as f32 - 128.0);
                // Strong artificial background speckles/blobs strictly outside the active gate
                // (at corners & margins — e.g. VAE texture drift with ΔE >> 25!).
                let is_bg_speckle = ((12..24).contains(&y) && (12..24).contains(&x))
                    || ((224..240).contains(&y) && (220..236).contains(&x))
                    || ((16..28).contains(&y) && (216..232).contains(&x));
                if d <= 16.0 {
                    dit_pixels.extend_from_slice(&[235, 35, 35]);
                } else if is_bg_speckle {
                    dit_pixels.extend_from_slice(&[240, 240, 20]);
                } else {
                    dit_pixels.extend_from_slice(&[r, g, b]);
                }
            }
        }
        let pic = SourceImage::rgb8(w, h, src_pixels.clone()).unwrap();

        // Latent gate activates ONLY the 2x2 center cells `[7..9, 7..9]` (`[112..144)`) with
        // `halo_px = 32` -> dilated gate covers cells `[5..11, 5..11]` = pixels `[80..176)`.
        let mut active = vec![false; gh * gw];
        for gy in 7..9 {
            for gx in 7..9 {
                active[gy * gw + gx] = true;
            }
        }
        let gate = LatentRoiGate::from_active_tokens(gh, gw, active, 32).unwrap();
        let proj = gate.project_to_pixel_bbox_and_mask(w, h);
        assert_eq!(proj.bbox(), Some((80, 80, 176, 176)));

        let cfg_gated = KeepUnchangedConfig {
            measure_side: 256,
            blur_sigma: 0.0,
            ..KeepUnchangedConfig::snapback()
        }
        .with_outer_roi_gate(gate.clone());

        let (snapped, kept) = preserve_unchanged_rgb8(&pic, &dit_pixels, w, h, &cfg_gated).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);
        assert_eq!(kept.latent_gate_active_fraction, Some(gate.active_fraction));

        // 1. GUARANTEED exact `0` max diff for EVERY pixel outside the projected dilated gate
        //    (all 3 artificial background ΔE >> 25 speckle blobs are 100% eliminated!).
        for y in 0..h {
            for x in 0..w {
                if !proj.contains_pixel(x, y) {
                    let off = (y * w + x) * 3;
                    assert_eq!(
                        &snapped[off..off + 3],
                        &src_pixels[off..off + 3],
                        "pixel ({x},{y}) outside LatentRoiGate must be exact source copy"
                    );
                }
            }
        }

        // 2. Inside the gate: center circular edit is preserved, AND corners of the dilated
        //    latent box `[80..176)` stay exact source (proving sub-pixel circular EDT feathering,
        //    NOT blocky latent-grid copying!).
        let center_off = (128 * w + 128) * 3;
        assert!(
            snapped[center_off] > 210 && snapped[center_off + 1] < 60,
            "edited center lost under outer_roi_gate: {:?}",
            &snapped[center_off..center_off + 3]
        );
        let box_corner_off = (82 * w + 82) * 3;
        assert_eq!(
            &snapped[box_corner_off..box_corner_off + 3],
            &src_pixels[box_corner_off..box_corner_off + 3],
            "untouched corner inside dilated latent box must remain exact source (not blocky!)"
        );

        // 3. `global_bypass = true` in `outer_roi_gate` immediately bypasses Snapback without
        //    clipping global edits.
        let bypass_gate =
            LatentRoiGate::from_active_tokens(gh, gw, vec![true; gh * gw], 32).unwrap();
        assert!(bypass_gate.global_bypass);
        let cfg_bypass = KeepUnchangedConfig {
            measure_side: 256,
            ..KeepUnchangedConfig::snapback()
        }
        .with_outer_roi_gate(bypass_gate);
        let (bypassed, kept_bypass) =
            preserve_unchanged_rgb8(&pic, &dit_pixels, w, h, &cfg_bypass).unwrap();
        assert!(kept_bypass.skipped.is_some());
        assert_eq!(kept_bypass.fraction, 0.0);
        assert_eq!(bypassed, dit_pixels);

        // 4. Empty (0 active cells) `outer_roi_gate` snaps back 100% exact source pixels.
        let empty_gate =
            LatentRoiGate::from_active_tokens(gh, gw, vec![false; gh * gw], 32).unwrap();
        let (all_src, kept_empty) =
            snapback_localized_edit_rgb8_with_gate(&pic, &dit_pixels, w, h, Some(empty_gate))
                .unwrap();
        assert!(kept_empty.skipped.is_none());
        assert_eq!(kept_empty.fraction, 1.0);
        assert_eq!(all_src, src_pixels);
    }
}
