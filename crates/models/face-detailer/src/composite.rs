//! Seamless color-matched and feathered face compositing back into an RGB8 canvas.
//!
//! Resizes a refined zoomed face tile back to its original canvas rectangle, applies optional
//! CIE L\*a\*b\* or per-channel RGB border-ring mean-std color transfer to prevent skin-tone
//! and lighting seams, and alpha-blends with the smooth feathered mask.

use serde::{Deserialize, Serialize};
use strassen_media::{CropRegion, RgbImage, crop_rgb_u8};

use crate::crop::{FeatheredMask, ResampleFilter, resize_rgb_image};
use crate::{FaceDetailerError, Result};

/// Color transfer strategy applied before feathered alpha blending.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorMatchMode {
    /// No color matching — direct feathered alpha blend.
    None,
    /// Perceptual CIE L\*a\*b\* mean-std transfer estimated on the feathered border ring (default).
    #[default]
    LabMeanStd,
    /// Lightweight per-channel RGB mean-std transfer estimated on the feathered border ring.
    RgbMeanStd,
}

/// Configuration for [`color_match_tile`] and [`composite_face_tile`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeConfig {
    /// Color matching algorithm applied to the resized refined tile before blending.
    pub color_match: ColorMatchMode,
    /// Lower mask alpha bound defining the color-matching border ring (default `0.05`).
    pub ring_min_alpha: f32,
    /// Upper mask alpha bound defining the color-matching border ring (default `0.85`).
    pub ring_max_alpha: f32,
    /// Maximum allowed standard deviation scaling ratio (`>= 1.0`, default `2.5`) to avoid
    /// amplifying noise on flat regions.
    pub max_std_ratio: f32,
    /// Strength of color matching in `[0.0, 1.0]` (default `1.0`).
    pub color_match_strength: f32,
    /// Resampling filter used when resizing the refined tile back to its canvas rectangle.
    pub resize_filter: ResampleFilter,
    /// Global alpha blend multiplier in `[0.0, 1.0]` (default `1.0`).
    pub blend_strength: f32,
}

impl Default for CompositeConfig {
    fn default() -> Self {
        Self {
            color_match: ColorMatchMode::LabMeanStd,
            ring_min_alpha: 0.05,
            ring_max_alpha: 0.85,
            max_std_ratio: 2.5,
            color_match_strength: 1.0,
            resize_filter: ResampleFilter::Lanczos3,
            blend_strength: 1.0,
        }
    }
}

impl CompositeConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.ring_min_alpha.is_finite()
            || !self.ring_max_alpha.is_finite()
            || self.ring_min_alpha < 0.0
            || self.ring_max_alpha > 1.0
            || self.ring_min_alpha > self.ring_max_alpha
        {
            return Err(FaceDetailerError::Config(format!(
                "CompositeConfig ring alpha bounds invalid: [{}, {}]",
                self.ring_min_alpha, self.ring_max_alpha
            )));
        }
        if !self.max_std_ratio.is_finite() || self.max_std_ratio < 1.0 {
            return Err(FaceDetailerError::Config(format!(
                "CompositeConfig max_std_ratio must be finite and >= 1.0, got {}",
                self.max_std_ratio
            )));
        }
        if !self.color_match_strength.is_finite()
            || !(0.0..=1.0).contains(&self.color_match_strength)
        {
            return Err(FaceDetailerError::Config(format!(
                "CompositeConfig color_match_strength must be in [0.0, 1.0], got {}",
                self.color_match_strength
            )));
        }
        if !self.blend_strength.is_finite() || !(0.0..=1.0).contains(&self.blend_strength) {
            return Err(FaceDetailerError::Config(format!(
                "CompositeConfig blend_strength must be in [0.0, 1.0], got {}",
                self.blend_strength
            )));
        }
        Ok(())
    }
}

// ============================================================================
// Pure-Rust Exact sRGB <-> CIE L*a*b* (D65) Conversion
// ============================================================================

const D65_XN: f64 = 0.950_47;
const D65_YN: f64 = 1.000_00;
const D65_ZN: f64 = 1.088_83;
const LAB_DELTA: f64 = 6.0 / 29.0;
const LAB_DELTA_SQ_3: f64 = 3.0 * LAB_DELTA * LAB_DELTA;
const LAB_DELTA_CUBE: f64 = LAB_DELTA * LAB_DELTA * LAB_DELTA;
const LAB_OFFSET: f64 = 4.0 / 29.0;

#[inline]
fn srgb_to_linear(u: f64) -> f64 {
    if u <= 0.04045 {
        u / 12.92
    } else {
        ((u + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f64) -> f64 {
    let clamped = c.clamp(0.0, 1.0);
    if clamped <= 0.003_130_8 {
        12.92 * clamped
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn lab_f(t: f64) -> f64 {
    if t > LAB_DELTA_CUBE {
        t.cbrt()
    } else {
        t / LAB_DELTA_SQ_3 + LAB_OFFSET
    }
}

#[inline]
fn lab_f_inv(t: f64) -> f64 {
    if t > LAB_DELTA {
        t * t * t
    } else {
        LAB_DELTA_SQ_3 * (t - LAB_OFFSET)
    }
}

/// Convert an sRGB `[r, g, b]` (`u8`) triplet to CIE L\*a\*b\* (D65 illuminant).
#[inline]
pub fn rgb_u8_to_lab(rgb: [u8; 3]) -> [f64; 3] {
    let r = srgb_to_linear(f64::from(rgb[0]) / 255.0);
    let g = srgb_to_linear(f64::from(rgb[1]) / 255.0);
    let b = srgb_to_linear(f64::from(rgb[2]) / 255.0);

    let x = 0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b;
    let z = 0.019_333_9 * r + 0.119_192_0 * g + 0.950_304_1 * b;

    let fx = lab_f(x / D65_XN);
    let fy = lab_f(y / D65_YN);
    let fz = lab_f(z / D65_ZN);

    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Convert CIE L\*a\*b\* (D65) back to sRGB `[r, g, b]` (`u8`).
#[inline]
pub fn lab_to_rgb_u8(lab: [f64; 3]) -> [u8; 3] {
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;

    let x = D65_XN * lab_f_inv(fx);
    let y = D65_YN * lab_f_inv(fy);
    let z = D65_ZN * lab_f_inv(fz);

    let r_lin = 3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z;
    let g_lin = -0.969_266_0 * x + 1.876_010_8 * y + 0.041_556_0 * z;
    let b_lin = 0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z;

    [
        (linear_to_srgb(r_lin) * 255.0).round().clamp(0.0, 255.0) as u8,
        (linear_to_srgb(g_lin) * 255.0).round().clamp(0.0, 255.0) as u8,
        (linear_to_srgb(b_lin) * 255.0).round().clamp(0.0, 255.0) as u8,
    ]
}

// ============================================================================
// Border-Ring Color Matching & Seamless Feathered Composite
// ============================================================================

fn select_ring_indices(mask: &[f32], min_a: f32, max_a: f32) -> Vec<usize> {
    let mut ring: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &a)| (a >= min_a && a <= max_a).then_some(i))
        .collect();
    if ring.len() >= 16 {
        return ring;
    }
    // Fallback for tiny tiles or sharp masks: use any positive-alpha pixels, or the full tile.
    ring = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &a)| (a > 0.0).then_some(i))
        .collect();
    if !ring.is_empty() {
        return ring;
    }
    (0..mask.len()).collect()
}

fn channel_mean_std(samples: &[[f64; 3]], indices: &[usize]) -> ([f64; 3], [f64; 3]) {
    let n = indices.len().max(1) as f64;
    let mut mean = [0.0_f64; 3];
    for &i in indices {
        mean[0] += samples[i][0];
        mean[1] += samples[i][1];
        mean[2] += samples[i][2];
    }
    mean[0] /= n;
    mean[1] /= n;
    mean[2] /= n;

    let mut var = [0.0_f64; 3];
    for &i in indices {
        for c in 0..3 {
            let d = samples[i][c] - mean[c];
            var[c] += d * d;
        }
    }
    let std = [(var[0] / n).sqrt(), (var[1] / n).sqrt(), (var[2] / n).sqrt()];
    (mean, std)
}

/// Apply border-ring mean-std color transfer from `target` (original canvas patch) onto
/// `refined` (refined face tile of the exact same dimensions).
pub fn color_match_tile(
    refined: &RgbImage,
    target: &RgbImage,
    mask: &[f32],
    cfg: &CompositeConfig,
) -> Result<RgbImage> {
    cfg.validate()?;
    if refined.width != target.width || refined.height != target.height {
        return Err(FaceDetailerError::Geometry(format!(
            "color_match_tile dimension mismatch: refined={}x{}, target={}x{}",
            refined.width, refined.height, target.width, target.height
        )));
    }
    let px_count = refined.width * refined.height;
    if mask.len() != px_count {
        return Err(FaceDetailerError::Geometry(format!(
            "color_match_tile mask length {} != pixel count {px_count}",
            mask.len()
        )));
    }
    if cfg.color_match == ColorMatchMode::None || cfg.color_match_strength <= 0.0 || px_count == 0 {
        return Ok(refined.clone());
    }

    let indices = select_ring_indices(mask, cfg.ring_min_alpha, cfg.ring_max_alpha);
    let strength = f64::from(cfg.color_match_strength);
    let min_ratio = 1.0 / f64::from(cfg.max_std_ratio);
    let max_ratio = f64::from(cfg.max_std_ratio);

    match cfg.color_match {
        ColorMatchMode::None => Ok(refined.clone()),
        ColorMatchMode::LabMeanStd => {
            let mut src_lab = Vec::with_capacity(px_count);
            let mut dst_lab = Vec::with_capacity(px_count);
            for i in 0..px_count {
                let p = i * 3;
                src_lab.push(rgb_u8_to_lab([
                    refined.data[p],
                    refined.data[p + 1],
                    refined.data[p + 2],
                ]));
                dst_lab.push(rgb_u8_to_lab([
                    target.data[p],
                    target.data[p + 1],
                    target.data[p + 2],
                ]));
            }
            let (src_mean, src_std) = channel_mean_std(&src_lab, &indices);
            let (dst_mean, dst_std) = channel_mean_std(&dst_lab, &indices);

            let mut ratio = [1.0_f64; 3];
            for c in 0..3 {
                if src_std[c] > 1e-4 {
                    ratio[c] = (dst_std[c] / src_std[c]).clamp(min_ratio, max_ratio);
                }
            }

            let mut out = vec![0u8; px_count * 3];
            for (i, &s) in src_lab.iter().enumerate() {
                let mut m = [0.0_f64; 3];
                for c in 0..3 {
                    let transferred = (s[c] - src_mean[c]) * ratio[c] + dst_mean[c];
                    m[c] = s[c] + strength * (transferred - s[c]);
                }
                let rgb = lab_to_rgb_u8(m);
                let p = i * 3;
                out[p] = rgb[0];
                out[p + 1] = rgb[1];
                out[p + 2] = rgb[2];
            }
            Ok(RgbImage::new(refined.width, refined.height, out)?)
        }
        ColorMatchMode::RgbMeanStd => {
            let mut src_rgb = Vec::with_capacity(px_count);
            let mut dst_rgb = Vec::with_capacity(px_count);
            for i in 0..px_count {
                let p = i * 3;
                src_rgb.push([
                    f64::from(refined.data[p]),
                    f64::from(refined.data[p + 1]),
                    f64::from(refined.data[p + 2]),
                ]);
                dst_rgb.push([
                    f64::from(target.data[p]),
                    f64::from(target.data[p + 1]),
                    f64::from(target.data[p + 2]),
                ]);
            }
            let (src_mean, src_std) = channel_mean_std(&src_rgb, &indices);
            let (dst_mean, dst_std) = channel_mean_std(&dst_rgb, &indices);

            let mut ratio = [1.0_f64; 3];
            for c in 0..3 {
                if src_std[c] > 1e-4 {
                    ratio[c] = (dst_std[c] / src_std[c]).clamp(min_ratio, max_ratio);
                }
            }

            let mut out = vec![0u8; px_count * 3];
            for (i, &s) in src_rgb.iter().enumerate() {
                let p = i * 3;
                for c in 0..3 {
                    let transferred = (s[c] - src_mean[c]) * ratio[c] + dst_mean[c];
                    let v = s[c] + strength * (transferred - s[c]);
                    out[p + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
            Ok(RgbImage::new(refined.width, refined.height, out)?)
        }
    }
}

/// Resize `refined_tile` back to `region`, optionally color-match it against `canvas` in the
/// feathered border ring, and seamlessly alpha-composite it back into `canvas` in place.
pub fn composite_face_tile(
    canvas: &mut RgbImage,
    region: CropRegion,
    refined_tile: &RgbImage,
    tile_mask: &FeatheredMask,
    cfg: &CompositeConfig,
) -> Result<()> {
    cfg.validate()?;
    if region.width == 0
        || region.height == 0
        || region.x.saturating_add(region.width) > canvas.width
        || region.y.saturating_add(region.height) > canvas.height
    {
        return Err(FaceDetailerError::Geometry(format!(
            "composite region {region:?} out of bounds for canvas {}x{}",
            canvas.width, canvas.height
        )));
    }

    let resized_tile = resize_rgb_image(refined_tile, region.width, region.height, cfg.resize_filter)?;
    let resized_mask = tile_mask.resize_bilinear(region.width, region.height)?;
    let orig_bytes = crop_rgb_u8(&canvas.data, canvas.width, canvas.height, region)?;
    let orig_patch = RgbImage::new(region.width, region.height, orig_bytes)?;

    let matched = color_match_tile(&resized_tile, &orig_patch, &resized_mask.data, cfg)?;
    let blend = cfg.blend_strength;

    for y in 0..region.height {
        let canvas_row = (region.y + y) * canvas.width * 3;
        let patch_row = y * region.width;
        for x in 0..region.width {
            let a = (resized_mask.data[patch_row + x] * blend).clamp(0.0, 1.0);
            if a <= 0.0 {
                continue;
            }
            let cp = canvas_row + (region.x + x) * 3;
            let pp = (patch_row + x) * 3;
            if a >= 1.0 {
                canvas.data[cp] = matched.data[pp];
                canvas.data[cp + 1] = matched.data[pp + 1];
                canvas.data[cp + 2] = matched.data[pp + 2];
            } else {
                let inv = 1.0 - a;
                for c in 0..3 {
                    let v = a * (matched.data[pp + c] as f32) + inv * (canvas.data[cp + c] as f32);
                    canvas.data[cp + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    Ok(())
}
