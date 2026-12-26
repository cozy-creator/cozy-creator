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
//!   improves by at least `0.02` (`KEEP_ALIGNED_GAIN`).
//! - **CIE76 Lab ΔE Change Mask & Colour Drift Fit:** Gaussian-blurred (`sigma = 2.0`) sRGB->D65
//!   CIE Lab difference (`STILL = 6.0`, `CHANGED = 10.0`, `MIN_STILL = 0.08`,
//!   `GLOBAL_FRACTION = 0.85`), per-channel linear gain (`[0.8, 1.25]`) + offset fit on still
//!   pixels with global relight guard (`GLOBAL_SHIFT = 8.0`).
//! - **Dilate, Feather & Bicubic Warp Blend:** grows the change mask by `round(0.015 * 512) = 8`
//!   measurement pixels, feathers with Gaussian `sigma = grow / 2`, bilinearly upsamples to the
//!   canvas, and blends source pixels with bicubic-warped (`a = -0.75`) decoded output while
//!   preserving any alpha channel verbatim.

use std::f64::consts::PI;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{MediaError, Result};

/// Maximum relative aspect-ratio difference before framing counts as changed (`keep.py::RATIO_TOLERANCE`).
pub const KEEP_RATIO_TOLERANCE: f64 = 0.04;
/// Maximum sqrt-area upscale factor from source to canvas (`keep.py::MAX_UPSCALE`).
pub const KEEP_MAX_UPSCALE: f64 = 1.25;
/// Canonical longest measurement side for alignment and change detection (`keep.py::MEASURE_SIDE`).
pub const KEEP_MEASURE_SIDE: usize = 512;
/// Minimum normalized edge-correlation gain before applying alignment warp (`keep.py::ALIGNED_GAIN`).
pub const KEEP_ALIGNED_GAIN: f64 = 0.02;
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
/// Change-mask dilation as a fraction of `measure_side` (`keep.py::GROW`).
pub const KEEP_GROW_FRACTION: f64 = 0.015;
/// Blur sigma applied before CIE76 Lab ΔE measurement (`keep.py`, `sigma = 2.0`).
pub const KEEP_BLUR_SIGMA: f32 = 2.0;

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
}

/// Tunable configuration for [`keep_unchanged_with_config`] (`Default` matches `keep.py` 100%).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeepUnchangedConfig {
    pub ratio_tolerance: f64,
    pub max_upscale: f64,
    pub measure_side: usize,
    pub aligned_gain: f64,
    pub changed_delta_e: f32,
    pub still_delta_e: f32,
    pub global_fraction: f64,
    pub min_still: f64,
    pub global_shift: f64,
    pub transparent_threshold: f64,
    pub grow_fraction: f64,
    pub blur_sigma: f32,
}

impl Default for KeepUnchangedConfig {
    fn default() -> Self {
        Self {
            ratio_tolerance: KEEP_RATIO_TOLERANCE,
            max_upscale: KEEP_MAX_UPSCALE,
            measure_side: KEEP_MEASURE_SIDE,
            aligned_gain: KEEP_ALIGNED_GAIN,
            changed_delta_e: KEEP_CHANGED_DELTA_E,
            still_delta_e: KEEP_STILL_DELTA_E,
            global_fraction: KEEP_GLOBAL_FRACTION,
            min_still: KEEP_MIN_STILL,
            global_shift: KEEP_GLOBAL_SHIFT,
            transparent_threshold: KEEP_TRANSPARENT_THRESHOLD,
            grow_fraction: KEEP_GROW_FRACTION,
            blur_sigma: KEEP_BLUR_SIGMA,
        }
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
    Blend {
        source: Vec<f32>,
        warped_full: Vec<f32>,
        mask_full: Vec<f32>,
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
    cfg: &KeepUnchangedConfig,
) -> Result<KeepPlan> {
    let hw = height * width;
    // 1. Opaque-only source guard.
    if picture.channels == 4 {
        let alpha_under = picture
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| (f32::from(px[3]) / 255.0) < 0.5)
            .count();
        if (alpha_under as f64 / (picture.width * picture.height) as f64)
            > cfg.transparent_threshold
        {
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

    // 4. Downsample to measurement resolution (max side = cfg.measure_side).
    let (sh, sw) = measurement_dims(height, width, cfg.measure_side);
    let small_source = crate::resize::resize_area_chw_f32(&source, 3, height, width, sh, sw)?;
    let small_output = crate::resize::resize_area_chw_f32(output, 3, height, width, sh, sw)?;

    // 5. Phase-correlation alignment over isotropic & per-axis scale candidates.
    let (mut sx, mut sy, mut tx, mut ty, closer) = align_edges(&small_source, &small_output, sh, sw);
    if closer < cfg.aligned_gain {
        sx = 1.0;
        sy = 1.0;
        tx = 0.0;
        ty = 0.0;
    }
    let aligned_identity = sx == 1.0 && sy == 1.0 && tx == 0.0 && ty == 0.0;
    let scale = (sx * sy).sqrt();
    let shift = (tx * (width as f64) * 0.5, ty * (height as f64) * 0.5);

    // 6. CIE76 Lab ΔE on Gaussian-blurred measurement images + channel gain/offset fit.
    let lab_source = rgb_to_lab_chw(
        &gaussian_blur_chw(&small_source, 3, sh, sw, cfg.blur_sigma)?,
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
        &gaussian_blur_chw(&moved, 3, sh, sw, cfg.blur_sigma)?,
        sh,
        sw,
    );
    let shw = sh * sw;

    let mut still_indices = Vec::with_capacity(shw);
    for i in 0..shw {
        let dl = lab_moved[i] - lab_source[i];
        let da = lab_moved[shw + i] - lab_source[shw + i];
        let db = lab_moved[2 * shw + i] - lab_source[2 * shw + i];
        let de = (dl * dl + da * da + db * db).sqrt();
        if de < cfg.still_delta_e {
            still_indices.push(i);
        }
    }
    if (still_indices.len() as f64 / shw as f64) < cfg.min_still {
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
            mean_moved[c] += f64::from(mv);
            mean_corr[c] += f64::from(cv);
        }
        mean_moved[c] /= shw as f64;
        mean_corr[c] /= shw as f64;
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
        &gaussian_blur_chw(&corrected, 3, sh, sw, cfg.blur_sigma)?,
        sh,
        sw,
    );
    let mut changed_small = vec![0.0_f32; shw];
    let mut changed_count = 0usize;
    for i in 0..shw {
        let dl = lab_corr[i] - lab_source[i];
        let da = lab_corr[shw + i] - lab_source[shw + i];
        let db = lab_corr[2 * shw + i] - lab_source[2 * shw + i];
        if (dl * dl + da * da + db * db).sqrt() > cfg.changed_delta_e {
            changed_small[i] = 1.0;
            changed_count += 1;
        }
    }
    if (changed_count as f64 / shw as f64) > cfg.global_fraction {
        return Ok(KeepPlan::Bypass {
            reason: "the edit changed most of the picture".into(),
            scale,
            shift,
        });
    }

    // 7. Dilate (`GROW * measure_side`), Gaussian feather (`grow / 2`), bilinear upsample, bicubic warp blend.
    let grow = ((cfg.grow_fraction * cfg.measure_side as f64).round() as usize).max(1);
    let dilated = crate::mask::dilate_mask_separable_f32(&changed_small, sw, sh, grow)?;
    let feathered = gaussian_blur_chw(&dilated, 1, sh, sw, grow as f32 * 0.5)?;
    let mask_full =
        crate::resize::bilinear_interpolate_planes_f32(&feathered, 1, sh, sw, height, width, false)?;

    let warped_full = warp_chw(
        output,
        3,
        height,
        width,
        sx,
        sy,
        tx,
        ty,
        WarpMode::Bicubic,
    );
    let mean_changed: f64 = mask_full.iter().map(|&v| f64::from(v)).sum::<f64>() / hw as f64;
    Ok(KeepPlan::Blend {
        source,
        warped_full,
        mask_full,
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
                },
            ));
        }
    }

    let mut output = vec![0.0_f32; 3 * hw];
    for i in 0..(3 * hw) {
        output[i] = (decoded_chw[i] * 0.5 + 0.5).clamp(0.0, 1.0);
    }

    match compute_keep_plan(picture, &output, height, width, cfg)? {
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
            },
        )),
        KeepPlan::Blend {
            source,
            warped_full,
            mask_full,
            scale,
            shift,
            aligned_identity: _,
            fraction,
        } => {
            let mut out_decoded = vec![0.0_f32; channels * hw];
            for c in 0..3 {
                let base = c * hw;
                for i in 0..hw {
                    let m = mask_full[i].clamp(0.0, 1.0);
                    let wv = warped_full[base + i].clamp(0.0, 1.0);
                    let blended = source[base + i] * (1.0 - m) + wv * m;
                    out_decoded[base + i] = blended * 2.0 - 1.0;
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

    let mut output_chw = vec![0.0_f32; 3 * hw];
    for (i, px) in output_rgb.as_chunks::<3>().0.iter().enumerate() {
        output_chw[i] = f32::from(px[0]) / 255.0;
        output_chw[hw + i] = f32::from(px[1]) / 255.0;
        output_chw[2 * hw + i] = f32::from(px[2]) / 255.0;
    }

    match compute_keep_plan(picture, &output_chw, height, width, cfg)? {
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
            },
        )),
        KeepPlan::Blend {
            source,
            warped_full,
            mask_full,
            scale,
            shift,
            aligned_identity,
            fraction,
        } => {
            let same_dims = picture.width == width && picture.height == height;
            let mut out = vec![0u8; expected];
            for i in 0..hw {
                let m = mask_full[i].clamp(0.0, 1.0);
                let dst = &mut out[i * 3..i * 3 + 3];
                if m == 0.0 && same_dims {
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
                } else if m >= 1.0 && aligned_identity {
                    dst.copy_from_slice(&output_rgb[i * 3..i * 3 + 3]);
                } else {
                    for c in 0..3 {
                        let wv = warped_full[c * hw + i].clamp(0.0, 1.0);
                        let blended = (source[c * hw + i] * (1.0 - m) + wv * m).clamp(0.0, 1.0);
                        dst[c] = (blended * 255.0).round() as u8;
                    }
                }
            }
            Ok((
                out,
                Kept {
                    fraction,
                    scale,
                    shift,
                    skipped: None,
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
/// (`0` = keep original overlap, `255` = outpaint margin) is present.
pub fn preserve_unchanged_rgb8_masked(
    picture: &SourceImage,
    outpaint_mask: Option<&[u8]>,
    output_rgb: &[u8],
    width: usize,
    height: usize,
    cfg: &KeepUnchangedConfig,
) -> Result<(Vec<u8>, Kept)> {
    let (preserved, kept) = preserve_unchanged_rgb8(picture, output_rgb, width, height, cfg)?;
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

/// Puts the original back into its place on a picture painted around it (cr-629). `canvas` holds the source at its place, `mask` is 255 on
/// the added sides. The whole painted picture first gets the original's colour: mean and spread of each channel, measured where both exist.
/// What still differs along the source's edge runs out over the added sides, so that no step shows. Without `paste` the colour is all.
/// Pixels of the original that aren't opaque stay as painted. `N`: the painted picture's channels, 3 or 4.
pub fn paste_original<const N: usize>(painted: &mut [u8], canvas: &SourceImage, mask: &[u8], paste: bool) -> Result<()> {
    const BLOCK: usize = 32;
    const SOFT_EDGE: usize = 16;
    /// A larger difference is another shape, not another colour.
    const COLOUR: f32 = 24.0;
    validate_source_image(canvas)?;
    let (width, height, channels) = (canvas.width, canvas.height, canvas.channels);
    if mask.len() != width * height || !matches!(N, 3 | 4) || painted.len() != mask.len() * N {
        return Err(MediaError::Geometry(format!(
            "paste_original: {width}x{height} canvas, {} mask and {} bytes of {N} channels",
            mask.len(),
            painted.len()
        )));
    }
    let (Some(first), Some(last)) = (mask.iter().position(|&m| m < 255), mask.iter().rposition(|&m| m < 255)) else {
        return Ok(());
    };
    let (x0, y0, x1, y1) = (first % width, first / width, last % width + 1, last / width + 1);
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
            let (p, o) = (f64::from(painted[i * N + c]), f64::from(o[c]));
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
    for px in painted.as_chunks_mut::<N>().0 {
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
            let d = o[c] - f32::from(painted[i * N + c]);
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
            let px = &mut painted[i * N..i * N + N];
            let source = if in_y && (x0..x1).contains(&x) { original(i) } else { None };
            let keep = if source.is_some() { depth(x, x0, x1, width).min(depth(y, y0, y1, height)) } else { 0.0 };
            if let Some(alpha) = px.get_mut(3) {
                *alpha = (f32::from(*alpha) + keep * f32::from(255 - *alpha)).round() as u8;
            }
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
    Bilinear,
    Bicubic,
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
/// `F.grid_sample(..., padding_mode="border", align_corners=False)`.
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
    if sx == 1.0 && sy == 1.0 && tx == 0.0 && ty == 0.0 {
        return x.to_vec();
    }
    let hw = h * w;
    let mut out = vec![0.0_f32; channels * hw];
    let hf = h as f64;
    let wf = w as f64;
    let max_y = (h - 1) as isize;
    let max_x = (w - 1) as isize;

    match mode {
        WarpMode::Bilinear => {
            let mut x_lut = Vec::with_capacity(w);
            for ix in 0..w {
                let qx = 2.0 * (ix as f64 + 0.5) / wf - 1.0;
                let nx = sx * qx + tx;
                let fx = ((nx + 1.0) * wf * 0.5 - 0.5).clamp(0.0, (w - 1) as f64);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let wx = (fx - x0 as f64) as f32;
                x_lut.push((x0, x1, wx));
            }
            for iy in 0..h {
                let qy = 2.0 * (iy as f64 + 0.5) / hf - 1.0;
                let ny = sy * qy + ty;
                let fy = ((ny + 1.0) * hf * 0.5 - 0.5).clamp(0.0, (h - 1) as f64);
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
                let qx = 2.0 * (ix as f64 + 0.5) / wf - 1.0;
                let nx = sx * qx + tx;
                let fx = ((nx + 1.0) * wf * 0.5 - 0.5).clamp(0.0, (w - 1) as f64);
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
                        let qy = 2.0 * (iy as f64 + 0.5) / hf - 1.0;
                        let ny = sy * qy + ty;
                        let fy = ((ny + 1.0) * hf * 0.5 - 0.5).clamp(0.0, (h - 1) as f64);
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
                        for (dst, &(xs, wx)) in dst_row.iter_mut().zip(x_lut.iter()) {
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
/// delegated per channel to [`crate::mask::gaussian_blur_mask_separable_f32`]).
fn gaussian_blur_chw(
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
            crate::mask::gaussian_blur_mask_separable_f32(&x[c * hw..(c + 1) * hw], w, h, sigma)?;
        out.extend_from_slice(&blurred);
    }
    Ok(out)
}

/// sRGB `[0, 1]` pixel to CIE Lab (D65), exact match to `keep.py::_lab`.
#[inline]
fn rgb_pixel_to_lab(rgb: [f32; 3]) -> [f32; 3] {
    let to_lin = |c: f32| -> f32 {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).max(0.0).powf(2.4)
        }
    };
    let r = to_lin(rgb[0]);
    let g = to_lin(rgb[1]);
    let b = to_lin(rgb[2]);
    let x = (0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b) / 0.95047;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b;
    let z = (0.019_333_9 * r + 0.119_192 * g + 0.950_304_1 * b) / 1.08883;
    let f = |t: f32| -> f32 {
        if t > 0.008856 {
            t.max(1e-12).cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

fn rgb_to_lab_chw(rgb: &[f32], h: usize, w: usize) -> Vec<f32> {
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

fn mean_rgb_gray(rgb: &[f32], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut gray = vec![0.0_f32; hw];
    for i in 0..hw {
        gray[i] = (rgb[i] + rgb[hw + i] + rgb[2 * hw + i]) * (1.0 / 3.0);
    }
    gray
}

/// Gradient magnitude, optionally Hann-windowed (`keep.py::_edges`).
fn edge_map(gray: &[f32], h: usize, w: usize, window: bool, hann_h: &[f32], hann_w: &[f32]) -> Vec<f32> {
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
fn match_edges(a: &[f32], b: &[f32], h: usize, w: usize) -> f64 {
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
        paste_original::<4>(&mut coloured, &canvas, &mask, false).unwrap();
        paste_original::<4>(&mut painted, &canvas, &mask, true).unwrap();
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
}
