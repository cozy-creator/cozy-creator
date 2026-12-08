//! Pure-Rust `keep_unchanged` post-processing for Qwen-Image 2.1 edits.
//!
//! Mirrors `packages/qwen-image-2/qwen_image_2/keep.py` (`se-153`):
//! - **Opaque-only & framing guards:** skips transparently when either the source picture or
//!   decoded canvas has transparency (`mean(alpha < 0.5) > 0.001`), aspect ratio differs by
//!   `> 0.04` (`KEEP_RATIO_TOLERANCE`), or canvas upscales the source by `> 1.25×`
//!   (`KEEP_MAX_UPSCALE`).
//! - **512 px Edge Phase-Correlation Alignment:** 2D FFT (fast radix-2 + Bluestein for arbitrary
//!   sizes) phase correlation on Hann-windowed gradient magnitudes, searching 25 isotropic scales
//!   `1 + step/400` (`step in -12..=12`) followed by per-axis `±15/1000` scale refinement, moving
//!   the output only when normalized edge correlation improves by at least `0.02`
//!   (`KEEP_ALIGNED_GAIN`).
//! - **CIE76 Lab ΔE Change Mask & Colour Drift Fit:** Gaussian-blurred (`sigma = 2.0`) sRGB->D65
//!   CIE Lab difference (`STILL = 6.0`, `CHANGED = 10.0`, `MIN_STILL = 0.08`,
//!   `GLOBAL_FRACTION = 0.85`), per-channel linear gain (`[0.8, 1.25]`) + offset fit on still
//!   pixels with global relight guard (`GLOBAL_SHIFT = 8.0`).
//! - **Dilate, Feather & Bicubic Warp Blend:** grows the change mask by `round(0.015 * 512) = 8`
//!   measurement pixels, feathers with Gaussian `sigma = grow / 2`, bilinearly upsamples to the
//!   canvas, and blends source pixels with bicubic-warped (`a = -0.75`) decoded output while
//!   preserving any alpha channel verbatim.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::vae::{DecodedImage, PixelFormat, postprocess_decoded_nchw_f32};
use crate::{QwenImage2Error, Result};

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
            .ok_or_else(|| QwenImage2Error::Config("SourceImage RGB8 size overflow".into()))?;
        if width == 0 || height == 0 || pixels.len() != expected {
            return Err(QwenImage2Error::Config(format!(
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
            .ok_or_else(|| QwenImage2Error::Config("SourceImage RGBA8 size overflow".into()))?;
        if width == 0 || height == 0 || pixels.len() != expected {
            return Err(QwenImage2Error::Config(format!(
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

    pub fn from_decoded_image(img: &DecodedImage) -> Result<Self> {
        match img.format {
            PixelFormat::Rgb8 => Self::rgb8(img.width as usize, img.height as usize, img.data.clone()),
            PixelFormat::Rgba8 => Self::rgba8(img.width as usize, img.height as usize, img.data.clone()),
        }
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

/// Preserve unchanged pixels with an explicit [`KeepUnchangedConfig`].
pub fn keep_unchanged_with_config(
    picture: &SourceImage,
    decoded_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    cfg: &KeepUnchangedConfig,
) -> Result<(Vec<f32>, Kept)> {
    if picture.width == 0
        || picture.height == 0
        || (picture.channels != 3 && picture.channels != 4)
        || picture
            .width
            .checked_mul(picture.height)
            .and_then(|p| p.checked_mul(picture.channels))
            != Some(picture.pixels.len())
    {
        return Err(QwenImage2Error::Config(format!(
            "keep_unchanged invalid SourceImage {}x{}x{} ({} bytes)",
            picture.width,
            picture.height,
            picture.channels,
            picture.pixels.len()
        )));
    }
    if channels != 3 && channels != 4 {
        return Err(QwenImage2Error::Config(format!(
            "keep_unchanged expects 3 or 4 channels, got {channels}"
        )));
    }
    if height == 0 || width == 0 {
        return Err(QwenImage2Error::Config(format!(
            "keep_unchanged expects non-zero canvas, got {width}x{height}"
        )));
    }
    let expected = channels
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .ok_or_else(|| QwenImage2Error::Config("keep_unchanged canvas size overflow".into()))?;
    if decoded_chw.len() != expected {
        return Err(QwenImage2Error::Config(format!(
            "keep_unchanged decoded len {} != [{channels}, {height}, {width}] ({expected})",
            decoded_chw.len()
        )));
    }

    let hw = height * width;
    let skip = |reason: String, scale: f64, shift: (f64, f64)| {
        Ok((
            decoded_chw.to_vec(),
            Kept {
                fraction: 0.0,
                scale,
                shift,
                skipped: Some(reason),
            },
        ))
    };

    // 1. Opaque-only guards.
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
            return skip("the picture has transparency".into(), 1.0, (0.0, 0.0));
        }
    }
    if channels > 3 {
        let dec_alpha = &decoded_chw[3 * hw..4 * hw];
        let alpha_under = dec_alpha
            .iter()
            .filter(|&&v| (v * 0.5 + 0.5) < 0.5)
            .count();
        if (alpha_under as f64 / hw as f64) > cfg.transparent_threshold {
            return skip(
                "the edit made the picture transparent".into(),
                1.0,
                (0.0, 0.0),
            );
        }
    }

    // 2. Framing / aspect ratio & max upscale guards.
    let pic_ratio = picture.width as f64 / picture.height as f64;
    let out_ratio = width as f64 / height as f64;
    if (pic_ratio / out_ratio - 1.0).abs() > cfg.ratio_tolerance {
        return skip("the framing changed".into(), 1.0, (0.0, 0.0));
    }
    let area_scale =
        ((width as f64 * height as f64) / (picture.width as f64 * picture.height as f64)).sqrt();
    if area_scale > cfg.max_upscale {
        return skip(
            "the picture is smaller than the canvas".into(),
            1.0,
            (0.0, 0.0),
        );
    }

    // 3. Composite source over white -> Lanczos-3 resize to (width, height) -> [3, H, W] in [0, 1].
    let src_rgb_orig = composite_over_white_chw(picture);
    let source = if picture.width == width && picture.height == height {
        src_rgb_orig
    } else {
        resize_lanczos3_chw(&src_rgb_orig, 3, picture.height, picture.width, height, width)
    };
    let mut output = vec![0.0_f32; 3 * hw];
    for i in 0..(3 * hw) {
        output[i] = (decoded_chw[i] * 0.5 + 0.5).clamp(0.0, 1.0);
    }

    // 4. Downsample to measurement resolution (max side = cfg.measure_side).
    let (sh, sw) = measurement_dims(height, width, cfg.measure_side);
    let small_source = resize_area_chw(&source, 3, height, width, sh, sw);
    let small_output = resize_area_chw(&output, 3, height, width, sh, sw);

    // 5. Phase-correlation alignment over isotropic & per-axis scale candidates.
    let (mut sx, mut sy, mut tx, mut ty, closer) = align_edges(&small_source, &small_output, sh, sw);
    if closer < cfg.aligned_gain {
        sx = 1.0;
        sy = 1.0;
        tx = 0.0;
        ty = 0.0;
    }
    let scale = (sx * sy).sqrt();
    let shift = (tx * (width as f64) * 0.5, ty * (height as f64) * 0.5);

    // 6. CIE76 Lab ΔE on Gaussian-blurred measurement images + channel gain/offset fit.
    let lab_source = rgb_to_lab_chw(&gaussian_blur_chw(&small_source, 3, sh, sw, cfg.blur_sigma), sh, sw);
    let moved = warp_chw(&small_output, 3, sh, sw, sx, sy, tx, ty, WarpMode::Bilinear);
    let lab_moved = rgb_to_lab_chw(&gaussian_blur_chw(&moved, 3, sh, sw, cfg.blur_sigma), sh, sw);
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
        return skip("the edit changed most of the picture".into(), scale, shift);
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
        return skip(
            format!("the colour moved by {drift:.0} ΔE, a relight"),
            scale,
            shift,
        );
    }

    let lab_corr = rgb_to_lab_chw(&gaussian_blur_chw(&corrected, 3, sh, sw, cfg.blur_sigma), sh, sw);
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
        return skip("the edit changed most of the picture".into(), scale, shift);
    }

    // 7. Dilate (`GROW * measure_side`), Gaussian feather (`grow / 2`), bilinear upsample, bicubic warp blend.
    let grow = ((cfg.grow_fraction * cfg.measure_side as f64).round() as usize).max(1);
    let dilated = max_pool_2d(&changed_small, sh, sw, grow);
    let mut feathered = gaussian_blur_chw(&dilated, 1, sh, sw, grow as f32 * 0.5);
    for v in &mut feathered {
        *v = v.clamp(0.0, 1.0);
    }
    let mask_full = resize_bilinear_2d(&feathered, sh, sw, height, width);

    let warped_full = warp_chw(&output, 3, height, width, sx, sy, tx, ty, WarpMode::Bicubic);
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
    let mean_changed: f64 = mask_full.iter().map(|&v| f64::from(v)).sum::<f64>() / hw as f64;
    Ok((
        out_decoded,
        Kept {
            fraction: (1.0 - mean_changed).clamp(0.0, 1.0),
            scale,
            shift,
            skipped: None,
        },
    ))
}

/// Apply [`keep_unchanged`] to a raw decoded `[C, H, W]` F32 canvas and run Qwen-Image 2.1's
/// RGBA/RGB postprocess (`postprocess_decoded_nchw_f32`), returning the final [`DecodedImage`]
/// and [`Kept`] telemetry.
pub fn keep_unchanged_and_postprocess(
    picture: &SourceImage,
    decoded_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<(DecodedImage, Kept)> {
    let (blended, kept) = keep_unchanged(picture, decoded_chw, channels, height, width)?;
    let image = postprocess_decoded_nchw_f32(&blended, channels, height, width)?;
    Ok((image, kept))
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

#[inline]
fn lanczos3(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-12 {
        1.0
    } else if ax >= 3.0 {
        0.0
    } else {
        let px = PI * ax;
        (px.sin() / px) * ((px / 3.0).sin() / (px / 3.0))
    }
}

fn resize_lanczos3_chw(
    src: &[f32],
    channels: usize,
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<f32> {
    // Horizontal pass -> [C, src_h, dst_w]
    let scale_x = src_w as f64 / dst_w as f64;
    let support_x = if scale_x > 1.0 { 3.0 * scale_x } else { 3.0 };
    let inv_scale_x = if scale_x > 1.0 { 1.0 / scale_x } else { 1.0 };
    let mut x_taps: Vec<Vec<(usize, f32)>> = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let center = (dx as f64 + 0.5) * scale_x - 0.5;
        let lo = (center - support_x).ceil().max(0.0) as usize;
        let hi = ((center + support_x).floor().min((src_w - 1) as f64)).max(0.0) as usize;
        let mut taps = Vec::with_capacity(hi.saturating_sub(lo) + 1);
        let mut wsum = 0.0_f64;
        for sx in lo..=hi {
            let w = lanczos3((sx as f64 - center) * inv_scale_x);
            if w != 0.0 {
                taps.push((sx, w));
                wsum += w;
            }
        }
        let inv = if wsum.abs() > 1e-12 { 1.0 / wsum } else { 1.0 };
        x_taps.push(taps.into_iter().map(|(i, w)| (i, (w * inv) as f32)).collect());
    }

    let mut tmp = vec![0.0_f32; channels * src_h * dst_w];
    for c in 0..channels {
        let s_base = c * src_h * src_w;
        let t_base = c * src_h * dst_w;
        for y in 0..src_h {
            let s_row = &src[s_base + y * src_w..s_base + (y + 1) * src_w];
            let t_row = &mut tmp[t_base + y * dst_w..t_base + (y + 1) * dst_w];
            for (dx, taps) in x_taps.iter().enumerate() {
                let mut acc = 0.0_f32;
                for &(sx, w) in taps {
                    acc += s_row[sx] * w;
                }
                t_row[dx] = acc;
            }
        }
    }

    // Vertical pass -> [C, dst_h, dst_w]
    let scale_y = src_h as f64 / dst_h as f64;
    let support_y = if scale_y > 1.0 { 3.0 * scale_y } else { 3.0 };
    let inv_scale_y = if scale_y > 1.0 { 1.0 / scale_y } else { 1.0 };
    let mut y_taps: Vec<Vec<(usize, f32)>> = Vec::with_capacity(dst_h);
    for dy in 0..dst_h {
        let center = (dy as f64 + 0.5) * scale_y - 0.5;
        let lo = (center - support_y).ceil().max(0.0) as usize;
        let hi = ((center + support_y).floor().min((src_h - 1) as f64)).max(0.0) as usize;
        let mut taps = Vec::with_capacity(hi.saturating_sub(lo) + 1);
        let mut wsum = 0.0_f64;
        for sy in lo..=hi {
            let w = lanczos3((sy as f64 - center) * inv_scale_y);
            if w != 0.0 {
                taps.push((sy, w));
                wsum += w;
            }
        }
        let inv = if wsum.abs() > 1e-12 { 1.0 / wsum } else { 1.0 };
        y_taps.push(taps.into_iter().map(|(i, w)| (i, (w * inv) as f32)).collect());
    }

    let mut out = vec![0.0_f32; channels * dst_h * dst_w];
    for c in 0..channels {
        let t_base = c * src_h * dst_w;
        let o_base = c * dst_h * dst_w;
        for (dy, taps) in y_taps.iter().enumerate() {
            let o_row = &mut out[o_base + dy * dst_w..o_base + (dy + 1) * dst_w];
            for &(sy, w) in taps {
                let t_row = &tmp[t_base + sy * dst_w..t_base + (sy + 1) * dst_w];
                for x in 0..dst_w {
                    o_row[x] += t_row[x] * w;
                }
            }
            for v in o_row.iter_mut() {
                *v = v.clamp(0.0, 1.0);
            }
        }
    }
    out
}

/// Area interpolation matching PyTorch `F.interpolate(..., mode="area")`.
fn resize_area_chw(
    src: &[f32],
    channels: usize,
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<f32> {
    if src_h == dst_h && src_w == dst_w {
        return src.to_vec();
    }
    let mut out = vec![0.0_f32; channels * dst_h * dst_w];
    let y_bounds: Vec<(usize, usize)> = (0..dst_h)
        .map(|dy| {
            let y0 = (dy * src_h) / dst_h;
            let y1 = ((dy + 1) * src_h).div_ceil(dst_h).max(y0 + 1).min(src_h);
            (y0, y1)
        })
        .collect();
    let x_bounds: Vec<(usize, usize)> = (0..dst_w)
        .map(|dx| {
            let x0 = (dx * src_w) / dst_w;
            let x1 = ((dx + 1) * src_w).div_ceil(dst_w).max(x0 + 1).min(src_w);
            (x0, x1)
        })
        .collect();
    for c in 0..channels {
        let s_base = c * src_h * src_w;
        let o_base = c * dst_h * dst_w;
        for (dy, &(y0, y1)) in y_bounds.iter().enumerate() {
            for (dx, &(x0, x1)) in x_bounds.iter().enumerate() {
                let mut sum = 0.0_f64;
                for sy in y0..y1 {
                    let row = &src[s_base + sy * src_w..s_base + (sy + 1) * src_w];
                    for &v in &row[x0..x1] {
                        sum += f64::from(v);
                    }
                }
                let area = ((y1 - y0) * (x1 - x0)) as f64;
                out[o_base + dy * dst_w + dx] = (sum / area) as f32;
            }
        }
    }
    out
}

/// Bilinear 2D upsample matching `F.interpolate(..., mode="bilinear", align_corners=False)`.
fn resize_bilinear_2d(
    src: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<f32> {
    if src_h == dst_h && src_w == dst_w {
        return src.to_vec();
    }
    let scale_y = src_h as f64 / dst_h as f64;
    let scale_x = src_w as f64 / dst_w as f64;
    let mut out = vec![0.0_f32; dst_h * dst_w];
    for dy in 0..dst_h {
        let fy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = (fy - y0 as f64) as f32;
        for dx in 0..dst_w {
            let fx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = (fx - x0 as f64) as f32;
            let v00 = src[y0 * src_w + x0];
            let v01 = src[y0 * src_w + x1];
            let v10 = src[y1 * src_w + x0];
            let v11 = src[y1 * src_w + x1];
            let top = v00 + (v01 - v00) * wx;
            let bot = v10 + (v11 - v10) * wx;
            out[dy * dst_w + dx] = top + (bot - top) * wy;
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
            for iy in 0..h {
                let qy = 2.0 * (iy as f64 + 0.5) / hf - 1.0;
                let ny = sy * qy + ty;
                let fy = ((ny + 1.0) * hf * 0.5 - 0.5).clamp(0.0, (h - 1) as f64);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(h - 1);
                let wy = (fy - y0 as f64) as f32;
                for ix in 0..w {
                    let qx = 2.0 * (ix as f64 + 0.5) / wf - 1.0;
                    let nx = sx * qx + tx;
                    let fx = ((nx + 1.0) * wf * 0.5 - 0.5).clamp(0.0, (w - 1) as f64);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(w - 1);
                    let wx = (fx - x0 as f64) as f32;
                    for c in 0..channels {
                        let base = c * hw;
                        let v00 = x[base + y0 * w + x0];
                        let v01 = x[base + y0 * w + x1];
                        let v10 = x[base + y1 * w + x0];
                        let v11 = x[base + y1 * w + x1];
                        let top = v00 + (v01 - v00) * wx;
                        let bot = v10 + (v11 - v10) * wx;
                        out[base + iy * w + ix] = top + (bot - top) * wy;
                    }
                }
            }
        }
        WarpMode::Bicubic => {
            for iy in 0..h {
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
                    for c in 0..channels {
                        let base = c * hw;
                        let mut acc = 0.0_f32;
                        for j in 0..4 {
                            let row = base + ys[j] * w;
                            let row_val = x[row + xs[0]] * wx[0]
                                + x[row + xs[1]] * wx[1]
                                + x[row + xs[2]] * wx[2]
                                + x[row + xs[3]] * wx[3];
                            acc += row_val * wy[j];
                        }
                        out[base + iy * w + ix] = acc;
                    }
                }
            }
        }
    }
    out
}

/// Separable Gaussian blur over `[C, H, W]` with edge replication (`keep.py::_blur`).
fn gaussian_blur_chw(x: &[f32], channels: usize, h: usize, w: usize, sigma: f32) -> Vec<f32> {
    let radius = ((3.0 * sigma) as usize).max(1);
    let klen = 2 * radius + 1;
    let mut kernel = vec![0.0_f32; klen];
    let denom = 2.0 * sigma * sigma;
    let mut sum = 0.0_f32;
    for (idx, k) in kernel.iter_mut().enumerate() {
        let d = idx as f32 - radius as f32;
        let val = (-(d * d) / denom).exp();
        *k = val;
        sum += val;
    }
    let inv_sum = 1.0 / sum;
    for k in &mut kernel {
        *k *= inv_sum;
    }

    let hw = h * w;
    let mut tmp = vec![0.0_f32; channels * hw];
    let mut out = vec![0.0_f32; channels * hw];
    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;

    for c in 0..channels {
        let base = c * hw;
        // Horizontal pass.
        for y in 0..h {
            let row = base + y * w;
            for ix in 0..w {
                let mut acc = 0.0_f32;
                for (ki, &kv) in kernel.iter().enumerate() {
                    let sx = (ix as isize + ki as isize - radius as isize).clamp(0, max_x) as usize;
                    acc += x[row + sx] * kv;
                }
                tmp[row + ix] = acc;
            }
        }
        // Vertical pass.
        for iy in 0..h {
            for ix in 0..w {
                let mut acc = 0.0_f32;
                for (ki, &kv) in kernel.iter().enumerate() {
                    let sy = (iy as isize + ki as isize - radius as isize).clamp(0, max_y) as usize;
                    acc += tmp[base + sy * w + ix] * kv;
                }
                out[base + iy * w + ix] = acc;
            }
        }
    }
    out
}

/// Separable 2D max-pool with square radius `grow` (kernel `2*grow + 1`, zero-padded for non-negative masks).
fn max_pool_2d(src: &[f32], h: usize, w: usize, grow: usize) -> Vec<f32> {
    let mut tmp = vec![0.0_f32; h * w];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let lo = x.saturating_sub(grow);
            let hi = (x + grow).min(w - 1);
            let mut m = 0.0_f32;
            for sx in lo..=hi {
                m = m.max(src[row + sx]);
            }
            tmp[row + x] = m;
        }
    }
    let mut out = vec![0.0_f32; h * w];
    for y in 0..h {
        let lo = y.saturating_sub(grow);
        let hi = (y + grow).min(h - 1);
        for x in 0..w {
            let mut m = 0.0_f32;
            for sy in lo..=hi {
                m = m.max(tmp[sy * w + x]);
            }
            out[y * w + x] = m;
        }
    }
    out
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
    for i in 0..hw {
        let p = rgb_pixel_to_lab([rgb[i], rgb[hw + i], rgb[2 * hw + i]]);
        lab[i] = p[0];
        lab[hw + i] = p[1];
        lab[2 * hw + i] = p[2];
    }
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

    let mut fft2 = Fft2dPlan::new(h, w);
    let fft_a = fft2.forward_real(&windowed);

    let mut fit = |sx: f64, sy: f64| -> (f64, f64, f64, f64, f64) {
        let w_gray = warp_chw(&out_gray, 1, h, w, sx, sy, 0.0, 0.0, WarpMode::Bilinear);
        let b_win = edge_map(&w_gray, h, w, true, &hann_h, &hann_w);
        let (_peak, dy, dx) = phase_correlate(&mut fft2, &fft_a, &b_win, h, w);
        let tx = -2.0 * dx / (w as f64) * sx;
        let ty = -2.0 * dy / (h as f64) * sy;
        let aligned_gray = warp_chw(&out_gray, 1, h, w, sx, sy, tx, ty, WarpMode::Bilinear);
        let aligned_edges = edge_map(&aligned_gray, h, w, false, &hann_h, &hann_w);
        let score = match_edges(&edges, &aligned_edges, h, w);
        (score, sx, sy, tx, ty)
    };

    // 1. Isotropic scale search: 1 + step / 400 for step in -12..=12.
    let mut best = (f64::NEG_INFINITY, 1.0, 1.0, 0.0, 0.0);
    for step in -12..=12 {
        let scale = 1.0 + (step as f64) / 400.0;
        let cand = fit(scale, scale);
        if cand.0 > best.0 {
            best = cand;
        }
    }
    // 2. Per-axis X refinement: ±15 / 1000.
    let base_x = best.1;
    let base_y = best.2;
    for step in -15..=15 {
        if step == 0 {
            continue;
        }
        let cand = fit(base_x + (step as f64) / 1000.0, base_y);
        if cand.0 > best.0 {
            best = cand;
        }
    }
    // 3. Per-axis Y refinement: ±15 / 1000.
    let base_x2 = best.1;
    let base_y2 = best.2;
    for step in -15..=15 {
        if step == 0 {
            continue;
        }
        let cand = fit(base_x2, base_y2 + (step as f64) / 1000.0);
        if cand.0 > best.0 {
            best = cand;
        }
    }

    let still = match_edges(&edges, &edge_map(&out_gray, h, w, false, &hann_h, &hann_w), h, w);
    (best.1, best.2, best.3, best.4, best.0 - still)
}

fn phase_correlate(
    fft2: &mut Fft2dPlan,
    fft_a: &[Complex],
    b: &[f32],
    h: usize,
    w: usize,
) -> (f64, f64, f64) {
    let mut buf = fft2.forward_real(b);
    for (slot, &a) in buf.iter_mut().zip(fft_a.iter()) {
        // cross = A * conj(B)
        let cross = a.mul(slot.conj());
        let mag = cross.abs().max(1e-9);
        *slot = Complex::new(cross.re / mag, cross.im / mag);
    }
    fft2.inverse_in_place(&mut buf);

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

    let y_prev = (y + h - 1) % h;
    let y_next = (y + 1) % h;
    let x_prev = (x + w - 1) % w;
    let x_next = (x + 1) % w;

    let mut dy = y as f64
        + vertex(
            buf[y_prev * w + x].re,
            buf[y * w + x].re,
            buf[y_next * w + x].re,
        );
    let mut dx = x as f64
        + vertex(
            buf[y * w + x_prev].re,
            buf[y * w + x].re,
            buf[y * w + x_next].re,
        );
    if dy > (h as f64) * 0.5 {
        dy -= h as f64;
    }
    if dx > (w as f64) * 0.5 {
        dx -= w as f64;
    }
    (best_val, dy, dx)
}

// ============================================================================
// Pure-Rust Safe 2D FFT (Radix-2 Cooley-Tukey + Bluestein for Arbitrary Sizes)
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    #[inline]
    const fn new(re: f64, im: f64) -> Self {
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
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }

    #[inline]
    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    #[inline]
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
}

struct Radix2Plan {
    n: usize,
    bit_rev: Vec<usize>,
    twiddles_fwd: Vec<Complex>,
    twiddles_inv: Vec<Complex>,
}

impl Radix2Plan {
    fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two());
        let bits = n.trailing_zeros();
        let bit_rev: Vec<usize> = (0..n)
            .map(|i| if bits == 0 { 0 } else { i.reverse_bits() >> (usize::BITS - bits) })
            .collect();
        let half = n / 2;
        let mut twiddles_fwd = Vec::with_capacity(half);
        let mut twiddles_inv = Vec::with_capacity(half);
        for k in 0..half {
            let angle = -2.0 * PI * (k as f64) / (n as f64);
            let (s, c) = angle.sin_cos();
            twiddles_fwd.push(Complex::new(c, s));
            twiddles_inv.push(Complex::new(c, -s));
        }
        Self {
            n,
            bit_rev,
            twiddles_fwd,
            twiddles_inv,
        }
    }

    fn execute(&self, data: &mut [Complex], inverse: bool) {
        let n = self.n;
        if n <= 1 {
            return;
        }
        for (i, &rev) in self.bit_rev.iter().enumerate() {
            if i < rev {
                data.swap(i, rev);
            }
        }
        let twiddles = if inverse {
            &self.twiddles_inv
        } else {
            &self.twiddles_fwd
        };
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            for start in (0..n).step_by(len) {
                for k in 0..half {
                    let w = twiddles[k * step];
                    let u = data[start + k];
                    let v = data[start + k + half].mul(w);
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

enum Fft1dPlan {
    Radix2(Radix2Plan),
    Bluestein {
        n: usize,
        m: usize,
        rad2: Radix2Plan,
        chirp: Vec<Complex>,
        b_fft: Vec<Complex>,
        scratch: Vec<Complex>,
    },
}

impl Fft1dPlan {
    fn new(n: usize) -> Self {
        if n.is_power_of_two() {
            Self::Radix2(Radix2Plan::new(n))
        } else {
            let m = (2 * n - 1).next_power_of_two();
            let rad2 = Radix2Plan::new(m);
            let mut chirp = Vec::with_capacity(n);
            for k in 0..n {
                let kk = ((k as u64) * (k as u64)) % (2 * n as u64);
                let angle = -PI * (kk as f64) / (n as f64);
                let (s, c) = angle.sin_cos();
                chirp.push(Complex::new(c, s));
            }
            let mut b = vec![Complex::default(); m];
            b[0] = chirp[0].conj();
            for k in 1..n {
                let v = chirp[k].conj();
                b[k] = v;
                b[m - k] = v;
            }
            rad2.execute(&mut b, false);
            Self::Bluestein {
                n,
                m,
                rad2,
                chirp,
                b_fft: b,
                scratch: vec![Complex::default(); m],
            }
        }
    }

    fn execute(&mut self, data: &mut [Complex], inverse: bool) {
        match self {
            Self::Radix2(plan) => plan.execute(data, inverse),
            Self::Bluestein {
                n,
                m,
                rad2,
                chirp,
                b_fft,
                scratch,
            } => {
                let n = *n;
                let m = *m;
                if inverse {
                    for c in data.iter_mut() {
                        c.im = -c.im;
                    }
                }
                for s in scratch.iter_mut() {
                    *s = Complex::default();
                }
                for k in 0..n {
                    scratch[k] = data[k].mul(chirp[k]);
                }
                rad2.execute(scratch, false);
                for k in 0..m {
                    scratch[k] = scratch[k].mul(b_fft[k]);
                }
                rad2.execute(scratch, true);
                if inverse {
                    let inv_n = 1.0 / (n as f64);
                    for k in 0..n {
                        let v = scratch[k].mul(chirp[k]).conj();
                        data[k] = Complex::new(v.re * inv_n, v.im * inv_n);
                    }
                } else {
                    for k in 0..n {
                        data[k] = scratch[k].mul(chirp[k]);
                    }
                }
            }
        }
    }
}

struct Fft2dPlan {
    h: usize,
    w: usize,
    row_plan: Fft1dPlan,
    col_plan: Fft1dPlan,
    col_buf: Vec<Complex>,
}

impl Fft2dPlan {
    fn new(h: usize, w: usize) -> Self {
        Self {
            h,
            w,
            row_plan: Fft1dPlan::new(w),
            col_plan: Fft1dPlan::new(h),
            col_buf: vec![Complex::default(); h],
        }
    }

    fn forward_real(&mut self, input: &[f32]) -> Vec<Complex> {
        let mut buf: Vec<Complex> = input
            .iter()
            .map(|&v| Complex::new(f64::from(v), 0.0))
            .collect();
        self.transform_in_place(&mut buf, false);
        buf
    }

    fn inverse_in_place(&mut self, buf: &mut [Complex]) {
        self.transform_in_place(buf, true);
    }

    fn transform_in_place(&mut self, buf: &mut [Complex], inverse: bool) {
        let (h, w) = (self.h, self.w);
        for y in 0..h {
            self.row_plan.execute(&mut buf[y * w..(y + 1) * w], inverse);
        }
        for x in 0..w {
            for y in 0..h {
                self.col_buf[y] = buf[y * w + x];
            }
            self.col_plan.execute(&mut self.col_buf, inverse);
            for y in 0..h {
                buf[y * w + x] = self.col_buf[y];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            let mut plan = Fft2dPlan::new(h, w);
            let fft_a = plan.forward_real(&a);
            let mut rt = fft_a.clone();
            plan.inverse_in_place(&mut rt);
            for (orig, rec) in a.iter().zip(rt.iter()) {
                assert!((f64::from(*orig) - rec.re).abs() < 1e-5);
            }
            let (_peak, dy, dx) = phase_correlate(&mut plan, &fft_a, &b, h, w);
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
}
