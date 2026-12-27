//! Pure-Rust inpaint mask feathering (separable dilation, box blur, Gaussian blur),
//! area mask downsampling, `padding_mask_crop` bounding boxes, latent/pixel compositors,
//! and soft `AlphaMatte` background compositing.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::image::{RgbImage, RgbaImage};
use crate::resize::CropRegion;
use crate::tiling::with_bounded_media_pool;
use crate::{MediaError, Result};

/// Default mask grow radius in pixels matching `packages/sdxl` (`_GROW = 16`).
pub const DEFAULT_INPAINT_GROW_PX: usize = 16;
/// Default box-blur fade radius in pixels matching `packages/sdxl` (`_FADE = 8`).
pub const DEFAULT_INPAINT_FADE_PX: usize = 8;
/// Number of separable box-blur passes matching `packages/sdxl` (`for _ in range(3)`).
pub const DEFAULT_INPAINT_BOX_BLUR_PASSES: usize = 3;
/// Upper bound on blur strength / Gaussian `sigma` in pixels (prevents kernel overflow/OOM
/// on adversarial deserialized configs while comfortably covering up to 16K images).
pub const MAX_BLUR_SIGMA: f32 = 4096.0;

/// Mask feathering blur kernel selection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MaskBlurKernel {
    /// `passes` iterations of separable 1D box blur with half-width `radius` and
    /// `count_include_pad = false` (matching `packages/sdxl`'s `_feathered`: 3 passes of radius 8).
    BoxPasses { radius: usize, passes: usize },
    /// Separable 1D Gaussian blur with standard deviation `sigma` (truncated at `ceil(3 * sigma)`).
    Gaussian { sigma: f32 },
}

/// Configuration for [`feather_inpaint_mask_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InpaintFeatherConfig {
    pub grow_px: usize,
    pub mask_blur: f32,
    pub kernel: MaskBlurKernel,
    pub preserve_original_mask: bool,
}

impl Default for InpaintFeatherConfig {
    fn default() -> Self {
        Self {
            grow_px: DEFAULT_INPAINT_GROW_PX,
            mask_blur: DEFAULT_INPAINT_FADE_PX as f32,
            kernel: MaskBlurKernel::BoxPasses {
                radius: DEFAULT_INPAINT_FADE_PX,
                passes: DEFAULT_INPAINT_BOX_BLUR_PASSES,
            },
            preserve_original_mask: true,
        }
    }
}

impl InpaintFeatherConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.mask_blur.is_finite() || self.mask_blur < 0.0 || self.mask_blur > MAX_BLUR_SIGMA {
            return Err(MediaError::Config(format!(
                "inpaint mask_blur must be finite and in 0.0..={MAX_BLUR_SIGMA}, got {}",
                self.mask_blur
            )));
        }
        if let MaskBlurKernel::Gaussian { sigma } = self.kernel
            && (!sigma.is_finite() || sigma < 0.0 || sigma > MAX_BLUR_SIGMA)
        {
            return Err(MediaError::Config(format!(
                "inpaint Gaussian blur sigma must be finite and in 0.0..={MAX_BLUR_SIGMA}, got {sigma}"
            )));
        }
        Ok(())
    }
}

fn validate_mask_slice(mask: &[f32], width: usize, height: usize, label: &str) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(MediaError::Config(format!(
            "{label} dimensions must be non-zero, got {width}x{height}"
        )));
    }
    let plane = width
        .checked_mul(height)
        .ok_or_else(|| MediaError::Config(format!("{label} dimensions overflow")))?;
    if mask.len() != plane {
        return Err(MediaError::Config(format!(
            "{label} length {} != expected {} ({width}x{height})",
            mask.len(),
            plane
        )));
    }
    for (idx, &v) in mask.iter().enumerate() {
        if !v.is_finite() {
            return Err(MediaError::Config(format!(
                "{label}[{idx}] is non-finite ({v})"
            )));
        }
    }
    Ok(plane)
}

/// Dilate a `[height * width]` mask by `grow_px` pixels using separable 1D horizontal then
/// vertical max-pooling (matching `F.max_pool2d` with kernel `(1, 2*g+1)` and `(2*g+1, 1)`).
pub fn dilate_mask_separable_f32(
    mask: &[f32],
    width: usize,
    height: usize,
    grow_px: usize,
) -> Result<Vec<f32>> {
    let plane = validate_mask_slice(mask, width, height, "inpaint mask")?;
    let clamped: Vec<f32> = mask.iter().map(|&v| v.clamp(0.0, 1.0)).collect();
    if grow_px == 0 {
        return Ok(clamped);
    }

    let mut horiz = vec![0.0_f32; plane];
    for y in 0..height {
        let row_off = y * width;
        for x in 0..width {
            let lo = x.saturating_sub(grow_px);
            let hi = x.saturating_add(grow_px).min(width - 1);
            let mut m = 0.0_f32;
            for xi in lo..=hi {
                let v = clamped[row_off + xi];
                if v > m {
                    m = v;
                }
            }
            horiz[row_off + x] = m;
        }
    }

    let mut out = vec![0.0_f32; plane];
    for y in 0..height {
        let lo = y.saturating_sub(grow_px);
        let hi = y.saturating_add(grow_px).min(height - 1);
        let dst_off = y * width;
        for x in 0..width {
            let mut m = 0.0_f32;
            for yi in lo..=hi {
                let v = horiz[yi * width + x];
                if v > m {
                    m = v;
                }
            }
            out[dst_off + x] = m;
        }
    }
    Ok(out)
}

/// Smooth a `[height * width]` mask with `passes` iterations of separable 1D box blur of
/// half-width `radius` (`count_include_pad = false`, exact `f64` prefix sums).
pub fn box_blur_mask_separable_f32(
    mask: &[f32],
    width: usize,
    height: usize,
    radius: usize,
    passes: usize,
) -> Result<Vec<f32>> {
    let plane = validate_mask_slice(mask, width, height, "inpaint mask")?;
    let mut cur: Vec<f32> = mask.iter().map(|&v| v.clamp(0.0, 1.0)).collect();
    if radius == 0 || passes == 0 {
        return Ok(cur);
    }

    let mut tmp = vec![0.0_f32; plane];
    let mut prefix = vec![0.0_f64; width.max(height) + 1];

    for _ in 0..passes {
        for y in 0..height {
            let row = y * width;
            prefix[0] = 0.0;
            for x in 0..width {
                prefix[x + 1] = prefix[x] + f64::from(cur[row + x]);
            }
            for x in 0..width {
                let lo = x.saturating_sub(radius);
                let hi = x.saturating_add(radius).min(width - 1);
                let count = (hi - lo + 1) as f64;
                tmp[row + x] = ((prefix[hi + 1] - prefix[lo]) / count).clamp(0.0, 1.0) as f32;
            }
        }
        for x in 0..width {
            prefix[0] = 0.0;
            for y in 0..height {
                prefix[y + 1] = prefix[y] + f64::from(tmp[y * width + x]);
            }
            for y in 0..height {
                let lo = y.saturating_sub(radius);
                let hi = y.saturating_add(radius).min(height - 1);
                let count = (hi - lo + 1) as f64;
                cur[y * width + x] =
                    ((prefix[hi + 1] - prefix[lo]) / count).clamp(0.0, 1.0) as f32;
            }
        }
    }
    Ok(cur)
}

/// Smooth a `[height * width]` mask with a separable 1D Gaussian kernel (`sigma > 0`, truncated
/// at `ceil(3 * sigma)`, edge-clamped so constants and `[0.0, 1.0]` bounds are preserved).
pub fn gaussian_blur_mask_separable_f32(
    mask: &[f32],
    width: usize,
    height: usize,
    sigma: f32,
) -> Result<Vec<f32>> {
    gaussian_blur_plane_separable_f32(mask, width, height, sigma, true)
}

/// Smooth an arbitrary signed `[height * width]` `f32` plane with a separable 1D Gaussian kernel
/// (`sigma > 0`, truncated at `ceil(3 * sigma)`, edge-clamped) WITHOUT clamping values to
/// `[0.0, 1.0]`, preserving signed residuals (e.g. negative low-frequency shadow diffs in `[-1, 1]`).
pub(crate) fn gaussian_blur_plane_unclamped_f32(
    values: &[f32],
    width: usize,
    height: usize,
    sigma: f32,
) -> Result<Vec<f32>> {
    gaussian_blur_plane_separable_f32(values, width, height, sigma, false)
}

fn gaussian_blur_plane_separable_f32(
    values: &[f32],
    width: usize,
    height: usize,
    sigma: f32,
    clamp_unit: bool,
) -> Result<Vec<f32>> {
    let plane = validate_mask_slice(values, width, height, "inpaint mask")?;
    if !sigma.is_finite() || sigma < 0.0 || sigma > MAX_BLUR_SIGMA {
        return Err(MediaError::Config(format!(
            "Gaussian mask blur sigma must be finite and in 0.0..={MAX_BLUR_SIGMA}, got {sigma}"
        )));
    }
    let src: Vec<f32> = if clamp_unit {
        values.iter().map(|&v| v.clamp(0.0, 1.0)).collect()
    } else {
        values.to_vec()
    };
    if sigma == 0.0 {
        return Ok(src);
    }

    let sigma_f64 = f64::from(sigma);
    let radius = (3.0 * sigma_f64).ceil().max(1.0) as usize;
    let kernel_len = radius
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| MediaError::Config("Gaussian mask blur kernel size overflow".into()))?;
    let inv_two_sigma2 = 1.0 / (2.0 * sigma_f64 * sigma_f64);
    let mut kernel = Vec::with_capacity(kernel_len);
    let mut sum = 0.0_f64;
    for d in -(radius as isize)..=(radius as isize) {
        let w = (-(d as f64 * d as f64) * inv_two_sigma2).exp();
        kernel.push(w);
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum;
    }

    let mut horiz = vec![0.0_f32; plane];
    let w_max = (width - 1) as isize;
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = 0.0_f64;
            for (ki, &kw) in kernel.iter().enumerate() {
                let dx = ki as isize - radius as isize;
                let xi = (x as isize + dx).clamp(0, w_max) as usize;
                acc += f64::from(src[row + xi]) * kw;
            }
            horiz[row + x] = if clamp_unit {
                acc.clamp(0.0, 1.0) as f32
            } else {
                acc as f32
            };
        }
    }

    let mut out = vec![0.0_f32; plane];
    let h_max = (height - 1) as isize;
    for y in 0..height {
        let dst_row = y * width;
        for x in 0..width {
            let mut acc = 0.0_f64;
            for (ki, &kw) in kernel.iter().enumerate() {
                let dy = ki as isize - radius as isize;
                let yi = (y as isize + dy).clamp(0, h_max) as usize;
                acc += f64::from(horiz[yi * width + x]) * kw;
            }
            out[dst_row + x] = if clamp_unit {
                acc.clamp(0.0, 1.0) as f32
            } else {
                acc as f32
            };
        }
    }
    Ok(out)
}

/// Feather a pixel-space inpaint mask `[height * width]` in `[0.0, 1.0]` (`1.0` = redraw,
/// `0.0` = keep) according to [`InpaintFeatherConfig`].
pub fn feather_inpaint_mask_f32(
    mask: &[f32],
    width: usize,
    height: usize,
    cfg: &InpaintFeatherConfig,
) -> Result<Vec<f32>> {
    cfg.validate()?;
    let _ = validate_mask_slice(mask, width, height, "inpaint mask")?;

    let grown = dilate_mask_separable_f32(mask, width, height, cfg.grow_px)?;
    let soft = if cfg.mask_blur == 0.0 {
        grown
    } else {
        match cfg.kernel {
            MaskBlurKernel::BoxPasses { radius, passes } => {
                let effective_radius = if radius == 0 {
                    cfg.mask_blur.round() as usize
                } else {
                    radius
                };
                box_blur_mask_separable_f32(&grown, width, height, effective_radius, passes)?
            }
            MaskBlurKernel::Gaussian { sigma } => {
                let effective_sigma = if sigma == 0.0 { cfg.mask_blur } else { sigma };
                gaussian_blur_mask_separable_f32(&grown, width, height, effective_sigma)?
            }
        }
    };

    if cfg.preserve_original_mask {
        Ok(mask
            .iter()
            .zip(soft.iter())
            .map(|(&raw, &s)| raw.clamp(0.0, 1.0).max(s).clamp(0.0, 1.0))
            .collect())
    } else {
        Ok(soft)
    }
}

/// Area-downsample a `[src_h * src_w]` mask to `[dst_h * dst_w]` (matching PyTorch
/// `F.interpolate(mask, size=(dst_h, dst_w), mode="area")`).
pub fn downsample_mask_area_f32(
    mask: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<f32>> {
    let _ = validate_mask_slice(mask, src_w, src_h, "source mask")?;
    if dst_w == 0 || dst_h == 0 {
        return Err(MediaError::Config(format!(
            "target latent mask dimensions must be non-zero, got {dst_w}x{dst_h}"
        )));
    }
    let dst_plane = dst_w
        .checked_mul(dst_h)
        .ok_or_else(|| MediaError::Config("target latent mask dimensions overflow".into()))?;

    let mut out = vec![0.0_f32; dst_plane];
    if src_w.is_multiple_of(dst_w) && src_h.is_multiple_of(dst_h) {
        let sx = src_w / dst_w;
        let sy = src_h / dst_h;
        let inv = 1.0 / ((sx * sy) as f64);
        for oy in 0..dst_h {
            for ox in 0..dst_w {
                let mut sum = 0.0_f64;
                for dy in 0..sy {
                    let row = (oy * sy + dy) * src_w + ox * sx;
                    for dx in 0..sx {
                        sum += f64::from(mask[row + dx].clamp(0.0, 1.0));
                    }
                }
                out[oy * dst_w + ox] = (sum * inv).clamp(0.0, 1.0) as f32;
            }
        }
        return Ok(out);
    }

    let scale_y = (src_h as f64) / (dst_h as f64);
    let scale_x = (src_w as f64) / (dst_w as f64);
    for oy in 0..dst_h {
        let y0 = (oy as f64) * scale_y;
        let y1 = ((oy + 1) as f64) * scale_y;
        let iy0 = (y0.floor() as usize).min(src_h - 1);
        let iy1 = (y1.ceil() as usize).min(src_h);
        for ox in 0..dst_w {
            let x0 = (ox as f64) * scale_x;
            let x1 = ((ox + 1) as f64) * scale_x;
            let ix0 = (x0.floor() as usize).min(src_w - 1);
            let ix1 = (x1.ceil() as usize).min(src_w);
            let mut sum = 0.0_f64;
            let mut weight = 0.0_f64;
            for iy in iy0..iy1 {
                let wy = (y1.min((iy + 1) as f64) - y0.max(iy as f64)).max(0.0);
                let row = iy * src_w;
                for ix in ix0..ix1 {
                    let wx = (x1.min((ix + 1) as f64) - x0.max(ix as f64)).max(0.0);
                    let w = wy * wx;
                    sum += f64::from(mask[row + ix].clamp(0.0, 1.0)) * w;
                    weight += w;
                }
            }
            out[oy * dst_w + ox] = if weight > 0.0 {
                (sum / weight).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
        }
    }
    Ok(out)
}

/// Compute a Diffusers-style `padding_mask_crop` bounding box around active (`> 0.0`) mask
/// pixels, expanded by `padding` pixels on all sides, clamped to `(width, height)`, and
/// optionally snapped outward to a multiple of `align_multiple` (`>= 1`).
///
/// Returns `Ok(None)` if the mask is completely empty (all zeros).
pub fn compute_padding_mask_crop(
    mask: &[f32],
    width: usize,
    height: usize,
    padding: usize,
    align_multiple: usize,
) -> Result<Option<CropRegion>> {
    let _ = validate_mask_slice(mask, width, height, "crop mask")?;
    let align = align_multiple.max(1);

    let mut min_x = width;
    let mut min_y = height;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut any = false;
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            if mask[row + x] > 0.0 {
                any = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
    }
    if !any {
        return Ok(None);
    }

    let mut x1 = min_x.saturating_sub(padding);
    let mut y1 = min_y.saturating_sub(padding);
    let mut x2 = max_x.saturating_add(padding).min(width);
    let mut y2 = max_y.saturating_add(padding).min(height);

    if align > 1 {
        let mut cw = (x2 - x1).div_ceil(align).saturating_mul(align);
        let mut ch = (y2 - y1).div_ceil(align).saturating_mul(align);
        cw = cw.min(width);
        ch = ch.min(height);
        if x1 + cw > width {
            x1 = width - cw;
        }
        if y1 + ch > height {
            y1 = height - ch;
        }
        x2 = x1 + cw;
        y2 = y1 + ch;
    }

    Ok(Some(CropRegion {
        x: x1,
        y: y1,
        width: x2 - x1,
        height: y2 - y1,
    }))
}

/// Apply per-step masked latent blending in place:
/// `latents[c, y, x] = mask[y, x] * latents[c, y, x] + (1 - mask[y, x]) * reference_latents[c, y, x]`.
pub fn blend_inpaint_latents_f32(
    latents: &mut [f32],
    reference_latents: &[f32],
    latent_mask: &[f32],
    channels: usize,
    lat_h: usize,
    lat_w: usize,
) -> Result<()> {
    let hw = validate_mask_slice(latent_mask, lat_w, lat_h, "latent mask")?;
    let total = channels
        .checked_mul(hw)
        .ok_or_else(|| MediaError::Config("latent blend dimensions overflow".into()))?;
    if channels == 0 || latents.len() != total || reference_latents.len() != total {
        return Err(MediaError::Config(format!(
            "latent blend shape mismatch: expected {total} elements ({channels}x{lat_h}x{lat_w}), \
             got latents={} reference={}",
            latents.len(),
            reference_latents.len()
        )));
    }
    for c in 0..channels {
        let base = c * hw;
        for p in 0..hw {
            let m = latent_mask[p].clamp(0.0, 1.0);
            latents[base + p] = m * latents[base + p] + (1.0 - m) * reference_latents[base + p];
        }
    }
    Ok(())
}

/// Pixel-space feathered composite in planar CHW `f32` (`[3, H, W]`):
/// `out = mask * gen_chw + (1 - mask) * orig_chw`.
pub fn composite_inpaint_chw_f32(
    gen_chw: &[f32],
    orig_chw: &[f32],
    mask: &[f32],
    width: usize,
    height: usize,
) -> Result<Vec<f32>> {
    let plane = validate_mask_slice(mask, width, height, "composite mask")?;
    let expected = plane
        .checked_mul(3)
        .ok_or_else(|| MediaError::Config("composite CHW dimensions overflow".into()))?;
    if gen_chw.len() != expected || orig_chw.len() != expected {
        return Err(MediaError::Config(format!(
            "composite CHW length mismatch: expected {expected} (3x{height}x{width}), got gen={} orig={}",
            gen_chw.len(),
            orig_chw.len()
        )));
    }
    let mut out = vec![0.0_f32; expected];
    for c in 0..3 {
        let base = c * plane;
        for p in 0..plane {
            let m = mask[p].clamp(0.0, 1.0);
            out[base + p] = m * gen_chw[base + p] + (1.0 - m) * orig_chw[base + p];
        }
    }
    Ok(out)
}

/// Pixel-space feathered composite on interleaved 8-bit RGB images (`[H, W, 3]`):
/// `out = round(mask * gen_rgb + (1 - mask) * orig_rgb)` clamped to `[0, 255]`.
pub fn composite_inpaint_rgb_u8(
    gen_rgb: &[u8],
    orig_rgb: &[u8],
    mask: &[f32],
    width: usize,
    height: usize,
) -> Result<Vec<u8>> {
    let plane = validate_mask_slice(mask, width, height, "composite mask")?;
    let expected = plane
        .checked_mul(3)
        .ok_or_else(|| MediaError::Config("composite RGB dimensions overflow".into()))?;
    if gen_rgb.len() != expected || orig_rgb.len() != expected {
        return Err(MediaError::Config(format!(
            "composite RGB length mismatch: expected {expected} ({width}x{height}x3), got gen={} orig={}",
            gen_rgb.len(),
            orig_rgb.len()
        )));
    }
    let mut out = vec![0u8; expected];
    for (p, &mask_val) in mask.iter().enumerate().take(plane) {
        let m = mask_val.clamp(0.0, 1.0);
        let keep = 1.0 - m;
        let base = p * 3;
        for c in 0..3 {
            let v = m * f32::from(gen_rgb[base + c]) + keep * f32::from(orig_rgb[base + c]);
            out[base + c] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    Ok(out)
}

// ============================================================================
// Soft Alpha Matte & Background Compositors (BiRefNet / Cutouts)
// ============================================================================

/// Predicted soft alpha matte in both `[0.0, 1.0]` `f32` and `[0, 255]` `u8` representations.
#[derive(Debug, Clone, PartialEq)]
pub struct AlphaMatte {
    pub width: usize,
    pub height: usize,
    pub alpha_f32: Vec<f32>,
    pub alpha_u8: Vec<u8>,
}

impl AlphaMatte {
    /// Construct a validated [`AlphaMatte`] from `[H * W]` `f32` probabilities (clamped to `[0, 1]`,
    /// quantized via `round_ties_even`).
    pub fn from_f32(width: usize, height: usize, mut alpha_f32: Vec<f32>) -> Result<Self> {
        let pixels = width
            .checked_mul(height)
            .ok_or_else(|| MediaError::Config("AlphaMatte dimension overflow".into()))?;
        if width == 0 || height == 0 || alpha_f32.len() != pixels {
            return Err(MediaError::Config(format!(
                "AlphaMatte invalid length {} for {width}x{height}",
                alpha_f32.len()
            )));
        }
        for a in &mut alpha_f32 {
            *a = if a.is_finite() { a.clamp(0.0, 1.0) } else { 0.0 };
        }
        let alpha_u8 = alpha_f32.iter().map(|&a| level(a)).collect();
        Ok(Self {
            width,
            height,
            alpha_f32,
            alpha_u8,
        })
    }

    /// Validate that `width > 0`, `height > 0`, and both alpha planes have length `width * height`.
    pub fn validate(&self) -> Result<()> {
        let pixels = self
            .width
            .checked_mul(self.height)
            .ok_or_else(|| MediaError::Config("AlphaMatte dimension overflow".into()))?;
        if self.width == 0
            || self.height == 0
            || self.alpha_f32.len() != pixels
            || self.alpha_u8.len() != pixels
        {
            return Err(MediaError::Config(format!(
                "AlphaMatte invalid buffer lengths (f32={}, u8={}) for {}x{}",
                self.alpha_f32.len(),
                self.alpha_u8.len(),
                self.width,
                self.height
            )));
        }
        Ok(())
    }
}

/// `(v * 255.0).round_ties_even()` for `v` in `0..=1`. From 2^23 on a float's last bits count whole numbers, so the sum rounds
/// the same way, without a call for each pixel.
fn level(v: f32) -> u8 {
    (v * 255.0 + 8_388_608.0).to_bits() as u8
}

/// Build an RGBA8 cutout combining `image`'s RGB pixels with `alpha.alpha_u8`.
pub fn composite_rgba_cutout(image: &RgbImage, alpha: &AlphaMatte) -> Result<RgbaImage> {
    image.validate()?;
    alpha.validate()?;
    if image.width != alpha.width || image.height != alpha.height {
        return Err(MediaError::Config(format!(
            "composite_rgba_cutout dimension mismatch: image {}x{} vs alpha {}x{}",
            image.width, image.height, alpha.width, alpha.height
        )));
    }
    let pixels = image.width * image.height;
    let out_bytes = pixels
        .checked_mul(4)
        .ok_or_else(|| MediaError::Config("composite_rgba_cutout output bytes overflow".into()))?;
    let mut rgba = vec![0; out_bytes];
    let given = image.data.as_chunks::<3>().0.iter().zip(&alpha.alpha_u8);
    for (out, (&[r, g, b], &a)) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(given) {
        *out = [r, g, b, a];
    }
    RgbaImage::new(image.width, image.height, rgba)
}

/// Alpha-composite `image` over a solid `bg_rgb` color using `alpha.alpha_u8`
/// (`(fg * a + bg * (255 - a) + 127) / 255`, matching Pillow `Image.composite`).
pub fn composite_on_rgb(image: &RgbImage, alpha: &AlphaMatte, bg_rgb: [u8; 3]) -> Result<RgbImage> {
    image.validate()?;
    alpha.validate()?;
    if image.width != alpha.width || image.height != alpha.height {
        return Err(MediaError::Config(format!(
            "composite_on_rgb dimension mismatch: image {}x{} vs alpha {}x{}",
            image.width, image.height, alpha.width, alpha.height
        )));
    }
    let pixels = image.width * image.height;
    let out_bytes = pixels
        .checked_mul(3)
        .ok_or_else(|| MediaError::Config("composite_on_rgb output bytes overflow".into()))?;
    let mut out = vec![0; out_bytes];
    let rows = image.data.par_chunks(image.width * 3).zip(alpha.alpha_u8.par_chunks(image.width));
    let blend = |(out, (image, alpha)): (&mut [u8], (&[u8], &[u8]))| {
        let given = image.as_chunks::<3>().0.iter().zip(alpha);
        for (out, (px, &a)) in out.as_chunks_mut::<3>().0.iter_mut().zip(given) {
            let a = u16::from(a);
            for c in 0..3 {
                out[c] = ((u16::from(px[c]) * a + u16::from(bg_rgb[c]) * (255 - a) + 127) / 255) as u8;
            }
        }
    };
    with_bounded_media_pool(1, || out.par_chunks_mut(image.width * 3).zip(rows).for_each(blend));
    RgbImage::new(image.width, image.height, out)
}

/// Alpha-composite `image` onto a solid white (`[255, 255, 255]`) background.
pub fn composite_on_white(image: &RgbImage, alpha: &AlphaMatte) -> Result<RgbImage> {
    composite_on_rgb(image, alpha, [255, 255, 255])
}

/// The two window widths of `FB_blur_fusion_foreground_estimator_2` (`ZhengPeng7/BiRefNet/image_proc.py`).
const FOREGROUND_WINDOWS: [usize; 2] = [90, 6];
/// Side of the squares that the cores share.
const FOREGROUND_TILE: usize = 192;

/// The pixels `x0..x1` by `y0..y1` of a picture.
#[derive(Clone, Copy)]
struct Area {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

impl Area {
    /// This area and the `by` pixels around it that lie in a picture of `width` x `height`.
    fn grown(self, by: usize, width: usize, height: usize) -> Self {
        Self {
            x0: self.x0.saturating_sub(by),
            y0: self.y0.saturating_sub(by),
            x1: (self.x1 + by).min(width),
            y1: (self.y1 + by).min(height),
        }
    }

    fn overlap(self, other: Self) -> Option<Self> {
        let both = Self {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        };
        (both.x0 < both.x1 && both.y0 < both.y1).then_some(both)
    }

    /// The smallest area that holds both.
    fn hull(self, other: Self) -> Self {
        Self {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    /// The indices of its pixels in a picture of `width`, row by row.
    fn rows(self, width: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
        (self.y0..self.y1).map(move |y| y * width + self.x0..y * width + self.x1)
    }
}

/// The part of row `y` that lies in `part`, from a plane of `whole`.
fn row_of(plane: &[f32], whole: Area, part: Area, y: usize) -> &[f32] {
    let start = (y - whole.y0) * (whole.x1 - whole.x0) + part.x0 - whole.x0;
    &plane[start..start + part.x1 - part.x0]
}

/// `byte / 255`.
static LEVELS: [f32; 256] = {
    let mut levels = [0.0; 256];
    let mut byte = 0;
    while byte < 256 {
        levels[byte] = byte as f32 / 255.0;
        byte += 1;
    }
    levels
};

#[derive(Default)]
struct BoxBlur {
    prefix: Vec<f64>,
    rows: Vec<f32>,
    sums: Vec<f64>,
}

impl BoxBlur {
    /// The mean of the `ksize` x `ksize` window at each pixel of `to` (`cv2.blur`'s anchor), from `src`, the plane of `from`.
    /// A window ends where `from` does, so `from` holds all that the windows reach in the picture.
    fn run(&mut self, src: &[f32], from: Area, to: Area, ksize: usize, out: &mut Vec<f32>) {
        let left = ksize / 2;
        let right = ksize - 1 - left;
        let (src_w, out_w) = (from.x1 - from.x0, to.x1 - to.x0);
        let first = to.y0.saturating_sub(left).max(from.y0);
        let last = (to.y1 + right).min(from.y1);
        // Where no border cuts the window.
        let (x0, x1) = (to.x0 - from.x0, to.x1 - from.x0);
        let inner = x0.max(left).min(x1);
        let inner = inner..src_w.saturating_sub(right).clamp(inner, x1);

        self.prefix.resize(src_w + 1, 0.0);
        self.rows.clear();
        for row in src.chunks_exact(src_w).skip(first - from.y0).take(last - first) {
            let mut sum = 0.0_f64;
            for (upto, &v) in self.prefix[1..].iter_mut().zip(row) {
                sum += f64::from(v);
                *upto = sum;
            }
            let prefix = &self.prefix;
            let clipped = |x: usize| {
                let (lo, hi) = (x.saturating_sub(left), (x + right + 1).min(src_w));
                ((prefix[hi] - prefix[lo]) * (1.0 / (hi - lo) as f64)) as f32
            };
            let inv_count = 1.0 / ksize as f64;
            self.rows.extend((x0..inner.start).map(clipped));
            let ends = &prefix[(inner.start + right + 1).min(src_w)..];
            let starts = &prefix[inner.start.saturating_sub(left)..];
            self.rows.extend(ends.iter().zip(starts).take(inner.len()).map(|(hi, lo)| ((hi - lo) * inv_count) as f32));
            self.rows.extend((inner.end..x1).map(clipped));
        }

        self.sums.clear();
        self.sums.resize(out_w, 0.0);
        out.clear();
        let (mut lo, mut hi) = (0, 0);
        for y in to.y0 - first..to.y1 - first {
            while lo < y.saturating_sub(left) {
                for (sum, &v) in self.sums.iter_mut().zip(&self.rows[lo * out_w..]) {
                    *sum -= f64::from(v);
                }
                lo += 1;
            }
            while hi < (y + right + 1).min(last - first) {
                for (sum, &v) in self.sums.iter_mut().zip(&self.rows[hi * out_w..]) {
                    *sum += f64::from(v);
                }
                hi += 1;
            }
            let inv_count = 1.0 / (hi - lo) as f64;
            out.extend(self.sums.iter().map(|&sum| (sum * inv_count) as f32));
        }
    }
}

/// One core's planes for [`ForegroundScratch::refine`].
#[derive(Default)]
struct ForegroundScratch {
    blur: BoxBlur,
    image: [Vec<f32>; 3],
    alpha: Vec<f32>,
    weighted: Vec<f32>,
    alpha_blurred: Vec<f32>,
    fronts: [Vec<f32>; 3],
    backs: [Vec<f32>; 3],
    front: Vec<f32>,
    back: Vec<f32>,
}

impl ForegroundScratch {
    /// The foreground's RGB bytes at the pixels of `area`.
    fn refine(&mut self, image: &RgbImage, alpha: &AlphaMatte, area: Area) -> Vec<u8> {
        const EPS: f32 = 1e-5;
        let (w, h) = (image.width, image.height);
        let [coarse, fine] = FOREGROUND_WINDOWS;
        let near = area.grown(fine / 2, w, h);
        let all = near.grown(coarse / 2, w, h);

        self.alpha.clear();
        self.image.iter_mut().for_each(Vec::clear);
        for row in all.rows(w) {
            // Quantize through `alpha_u8 / 255.0` (matching upstream `BiRefNet/image_proc.py::refine_foreground`)
            // so sub-0.5/255 sigmoid background tails (`alpha_u8 == 0`) contribute exact `0.0` instead of
            // dominating the 90x90 coarse blur over wispy dark foreground hair (`cr-711`).
            self.alpha
                .extend(alpha.alpha_u8[row.clone()].iter().map(|&a| LEVELS[usize::from(a)]));
            let pixels = image.data[row.start * 3..row.end * 3].as_chunks::<3>().0;
            for (c, plane) in self.image.iter_mut().enumerate() {
                plane.extend(pixels.iter().map(|pixel| LEVELS[usize::from(pixel[c])]));
            }
        }
        for c in 0..3 {
            self.fronts[c].clone_from(&self.image[c]);
            self.backs[c].clone_from(&self.image[c]);
        }

        for (ksize, from, to) in [(coarse, all, near), (fine, near, area)] {
            self.weighted.clear();
            for y in from.y0..from.y1 {
                self.weighted.extend_from_slice(row_of(&self.alpha, all, from, y));
            }
            self.blur.run(&self.weighted, from, to, ksize, &mut self.alpha_blurred);
            for c in 0..3 {
                self.weighted.clear();
                for y in from.y0..from.y1 {
                    let given = row_of(&self.fronts[c], from, from, y).iter().zip(row_of(&self.alpha, all, from, y));
                    self.weighted.extend(given.map(|(&front, &a)| front * a));
                }
                self.blur.run(&self.weighted, from, to, ksize, &mut self.front);
                self.weighted.clear();
                for y in from.y0..from.y1 {
                    let given = row_of(&self.backs[c], from, from, y).iter().zip(row_of(&self.alpha, all, from, y));
                    self.weighted.extend(given.map(|(&back, &a)| back * (1.0 - a)));
                }
                self.blur.run(&self.weighted, from, to, ksize, &mut self.back);

                let width = to.x1 - to.x0;
                let rows = self.front.chunks_exact_mut(width).zip(self.back.chunks_exact_mut(width));
                for (y, ((front, back), blurred)) in (to.y0..).zip(rows.zip(self.alpha_blurred.chunks_exact(width))) {
                    let given = row_of(&self.image[c], all, to, y).iter().zip(row_of(&self.alpha, all, to, y)).zip(blurred);
                    for ((f, b), ((&image, &a), &blurred)) in front.iter_mut().zip(back).zip(given) {
                        let blurred = blurred.clamp(0.0, 1.0);
                        let front = (f.max(0.0) / (blurred + EPS)).clamp(0.0, 1.0);
                        let back = (b.max(0.0) / ((1.0 - blurred) + EPS)).clamp(0.0, 1.0);
                        *f = (front + a * (image - a * front - (1.0 - a) * back)).clamp(0.0, 1.0);
                        *b = back;
                    }
                }
                std::mem::swap(&mut self.fronts[c], &mut self.front);
                std::mem::swap(&mut self.backs[c], &mut self.back);
            }
        }

        let mut out = vec![0; self.fronts[0].len() * 3];
        for (c, plane) in self.fronts.iter().enumerate() {
            for (pixel, &v) in out.as_chunks_mut::<3>().0.iter_mut().zip(plane) {
                pixel[c] = level(v);
            }
        }
        out
    }
}

/// [`refine_foreground_rgb`] in squares of `side` pixels.
fn refine_foreground_in_tiles(mut image: RgbImage, alpha: &AlphaMatte, side: usize) -> Result<RgbImage> {
    image.validate()?;
    alpha.validate()?;
    if image.width != alpha.width || image.height != alpha.height {
        return Err(MediaError::Config(format!(
            "refine_foreground_rgb dimension mismatch: image {}x{} vs alpha {}x{}",
            image.width, image.height, alpha.width, alpha.height
        )));
    }
    let (w, h) = (image.width, image.height);
    let reach: usize = FOREGROUND_WINDOWS.iter().map(|ksize| ksize / 2).sum();
    let tiles: Vec<Area> = (0..h)
        .step_by(side)
        .flat_map(|y0| (0..w).step_by(side).map(move |x0| (x0, y0)))
        .map(|(x0, y0)| Area { x0, y0, x1: (x0 + side).min(w), y1: (y0 + side).min(h) })
        .collect();
    let soft = |i: usize| alpha.alpha_u8[i] != 0 && alpha.alpha_u8[i] != 255;
    let soft_part = |tile: &Area| {
        let rows = tile.rows(w).enumerate().filter_map(|(y, mut row)| {
            let (y, start) = (tile.y0 + y, row.start);
            let first = row.find(|&i| soft(i))?;
            let last = row.rfind(|&i| soft(i)).unwrap_or(first);
            Some(Area { x0: tile.x0 + first - start, y0: y, x1: tile.x0 + last - start + 1, y1: y + 1 })
        });
        rows.reduce(Area::hull)
    };
    let refined: Vec<(Area, Vec<u8>)> = with_bounded_media_pool(1, || {
        let reached: Vec<Area> = tiles.par_iter().filter_map(soft_part).map(|soft| soft.grown(reach, w, h)).collect();
        tiles
            .par_iter()
            .filter_map(|&tile| reached.iter().filter_map(|area| area.overlap(tile)).reduce(Area::hull))
            .map_init(ForegroundScratch::default, |scratch, area| (area, scratch.refine(&image, alpha, area)))
            .collect()
    });
    let rows = image.data.par_chunks_mut(w * 3).zip(alpha.alpha_u8.par_chunks(w));
    let blacken = |(row, levels): (&mut [u8], &[u8])| {
        for (pixel, &level) in row.as_chunks_mut::<3>().0.iter_mut().zip(levels) {
            *pixel = if level == 0 { [0; 3] } else { *pixel };
        }
    };
    with_bounded_media_pool(1, || rows.for_each(blacken));
    for (area, rgb) in refined {
        for (row, rgb) in area.rows(w).zip(rgb.chunks_exact((area.x1 - area.x0) * 3)) {
            image.data[row.start * 3..row.end * 3].copy_from_slice(rgb);
        }
    }
    Ok(image)
}

/// The colors of the foreground alone, without what shines through from the background at hair, fur and glass
/// (`FB_blur_fusion_foreground_estimator_2`, as in `ZhengPeng7/BiRefNet/image_proc.py::refine_foreground`).
///
/// Only what a soft pixel reaches through both blurs is computed, in squares side by side. Everywhere else a solid pixel keeps
/// its bytes, as its estimate rounds to them, and an empty one is black: a transparent file holds nothing of the background.
pub fn refine_foreground_rgb(image: RgbImage, alpha: &AlphaMatte) -> Result<RgbImage> {
    refine_foreground_in_tiles(image, alpha, FOREGROUND_TILE)
}

/// Minimum alpha level seeded as trusted foreground by [`bleed_foreground_rgb_into_transparent`]
/// when any pixel reaches `>= 16` (matching `color.rs`'s `ALPHA_MASK_THRESHOLD = 16`: excludes
/// noisy `alpha == 1..15` background fringe from flooding transparent regions while preserving
/// genuine visible translucent foreground such as drop shadows, tinted glass, and wispy hair tips,
/// `cr-711`).
const BLEED_SEED_ALPHA_MIN: u8 = 16;

/// Dilate/bleed trusted foreground RGB (`alpha >= 16`, falling back to `alpha > 0` only when no
/// pixel reaches `16`) outward into transparent and faint-fringe pixels via O(W·H) isotropic
/// 8-neighbor multi-source BFS averaging.
///
/// Preserves every seed pixel identically while ensuring transparent/low-alpha regions carry
/// smooth nearby foreground colors instead of black or background-fringe garbage that would
/// otherwise bleed across edges during Lanczos resampling or VAE/DiT restoration.
pub fn bleed_foreground_rgb_into_transparent(
    image: &RgbImage,
    alpha_u8: &[u8],
) -> Result<RgbImage> {
    image.validate()?;
    let width = image.width;
    let height = image.height;
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| MediaError::Config("bleed_foreground_rgb dimension overflow".into()))?;
    if alpha_u8.len() != pixels {
        return Err(MediaError::Config(format!(
            "bleed_foreground_rgb alpha length {} != expected {} ({width}x{height})",
            alpha_u8.len(),
            pixels
        )));
    }

    let seed_threshold = if alpha_u8.iter().any(|&a| a >= BLEED_SEED_ALPHA_MIN) {
        BLEED_SEED_ALPHA_MIN
    } else {
        1
    };
    let mut known = vec![false; pixels];
    let mut known_count = 0usize;
    for (i, &a) in alpha_u8.iter().enumerate() {
        if a >= seed_threshold {
            known[i] = true;
            known_count += 1;
        }
    }
    if known_count == 0 || known_count == pixels {
        return Ok(image.clone());
    }

    let mut out = image.data.clone();
    let mut queued = vec![false; pixels];
    let mut frontier: Vec<usize> = Vec::new();
    let w_i = width as isize;
    let h_i = height as isize;

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if known[idx] {
                continue;
            }
            let mut has_known_neighbor = false;
            'nbr: for dy in -1..=1isize {
                let ny = y as isize + dy;
                if ny < 0 || ny >= h_i {
                    continue;
                }
                for dx in -1..=1isize {
                    if dy == 0 && dx == 0 {
                        continue;
                    }
                    let nx = x as isize + dx;
                    if nx < 0 || nx >= w_i {
                        continue;
                    }
                    if known[ny as usize * width + nx as usize] {
                        has_known_neighbor = true;
                        break 'nbr;
                    }
                }
            }
            if has_known_neighbor {
                queued[idx] = true;
                frontier.push(idx);
            }
        }
    }

    let mut updates: Vec<(usize, [u8; 3])> = Vec::new();
    let mut next_frontier: Vec<usize> = Vec::new();
    while !frontier.is_empty() {
        updates.clear();
        for &idx in &frontier {
            let y = (idx / width) as isize;
            let x = (idx % width) as isize;
            let (mut sr, mut sg, mut sb, mut cnt) = (0u32, 0u32, 0u32, 0u32);
            for dy in -1..=1isize {
                let ny = y + dy;
                if ny < 0 || ny >= h_i {
                    continue;
                }
                for dx in -1..=1isize {
                    if dy == 0 && dx == 0 {
                        continue;
                    }
                    let nx = x + dx;
                    if nx < 0 || nx >= w_i {
                        continue;
                    }
                    let nidx = ny as usize * width + nx as usize;
                    if known[nidx] {
                        let base = nidx * 3;
                        sr += u32::from(out[base]);
                        sg += u32::from(out[base + 1]);
                        sb += u32::from(out[base + 2]);
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                let half = cnt / 2;
                updates.push((
                    idx,
                    [
                        ((sr + half) / cnt) as u8,
                        ((sg + half) / cnt) as u8,
                        ((sb + half) / cnt) as u8,
                    ],
                ));
            }
        }
        next_frontier.clear();
        for &(idx, rgb) in &updates {
            let base = idx * 3;
            out[base..base + 3].copy_from_slice(&rgb);
            known[idx] = true;
        }
        for &(idx, _) in &updates {
            let y = (idx / width) as isize;
            let x = (idx % width) as isize;
            for dy in -1..=1isize {
                let ny = y + dy;
                if ny < 0 || ny >= h_i {
                    continue;
                }
                for dx in -1..=1isize {
                    if dy == 0 && dx == 0 {
                        continue;
                    }
                    let nx = x + dx;
                    if nx < 0 || nx >= w_i {
                        continue;
                    }
                    let nidx = ny as usize * width + nx as usize;
                    if !known[nidx] && !queued[nidx] {
                        queued[nidx] = true;
                        next_frontier.push(nidx);
                    }
                }
            }
        }
        std::mem::swap(&mut frontier, &mut next_frontier);
    }

    RgbImage::new(width, height, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feather_blur_sigma_guard_and_alpha_matte_compositors() {
        let mut mask = vec![0.0_f32; 16 * 16];
        for y in 6..10 {
            for x in 6..10 {
                mask[y * 16 + x] = 1.0;
            }
        }
        let cfg = InpaintFeatherConfig {
            grow_px: 2,
            mask_blur: 2.0,
            kernel: MaskBlurKernel::BoxPasses {
                radius: 2,
                passes: 3,
            },
            preserve_original_mask: true,
        };
        let feathered = feather_inpaint_mask_f32(&mask, 16, 16, &cfg).unwrap();
        assert_eq!(feathered[7 * 16 + 7], 1.0);
        assert!(feathered[4 * 16 + 7] > 0.0);

        // MAX_BLUR_SIGMA guard
        assert!(gaussian_blur_mask_separable_f32(&mask, 16, 16, MAX_BLUR_SIGMA + 1.0).is_err());

        // Area downsample & crop
        let down = downsample_mask_area_f32(&mask, 16, 16, 8, 8).unwrap();
        assert_eq!(down.len(), 64);
        assert_eq!(down[3 * 8 + 3], 1.0);
        let crop = compute_padding_mask_crop(&mask, 16, 16, 2, 8).unwrap().unwrap();
        assert_eq!(crop.width % 8, 0);
        assert_eq!(crop.height % 8, 0);

        // AlphaMatte compositors
        let img = RgbImage::new(2, 2, [0, 0, 0].repeat(4)).unwrap();
        let matte = AlphaMatte::from_f32(2, 2, vec![0.0, 0.5, 1.0, 0.0]).unwrap();
        let white = composite_on_white(&img, &matte).unwrap();
        assert_eq!(&white.data[0..3], &[255, 255, 255]);
        assert_eq!(&white.data[6..9], &[0, 0, 0]);
        let cutout = composite_rgba_cutout(&img, &matte).unwrap();
        assert_eq!(cutout.data[3], 0);
        assert_eq!(cutout.data[11], 255);
    }

    #[test]
    fn refine_foreground_eliminates_dark_and_red_halo_spill_on_white() {
        // Bright cream/white subject on pure red and pure black backgrounds with a 2-pixel
        // semi-transparent hair edge (`alpha = 0.5`).
        let (w, h) = (64usize, 64usize);
        let fg_true = [245.0_f32, 240.0_f32, 220.0_f32];
        for (label, bg_true) in [
            ("red_bg", [220.0_f32, 10.0_f32, 10.0_f32]),
            ("black_bg", [0.0_f32, 0.0_f32, 0.0_f32]),
        ] {
            let mut alpha_f32 = vec![0.0_f32; w * h];
            let mut rgb = vec![0u8; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    let a = if x < 28 {
                        1.0_f32
                    } else if x < 30 {
                        0.5_f32
                    } else {
                        0.0_f32
                    };
                    let idx = y * w + x;
                    alpha_f32[idx] = a;
                    for c in 0..3 {
                        let obs = a * fg_true[c] + (1.0 - a) * bg_true[c];
                        rgb[idx * 3 + c] = obs.round() as u8;
                    }
                }
            }
            let src = RgbImage::new(w, h, rgb).unwrap();
            let matte = AlphaMatte::from_f32(w, h, alpha_f32).unwrap();

            let raw_white = composite_on_white(&src, &matte).unwrap();
            let refined = refine_foreground_rgb(src.clone(), &matte).unwrap();
            let refined_white = composite_on_white(&refined, &matte).unwrap();

            // Opaque foreground interior (`alpha == 1.0`) is preserved verbatim.
            let interior = (32 * w + 10) * 3;
            assert_eq!(
                &refined.data[interior..interior + 3],
                &src.data[interior..interior + 3],
                "{label}: opaque interior must be exact"
            );

            // Expected clean composite of true foreground on white at alpha = 0.5:
            // `0.5 * fg_true + 0.5 * 255` = [250, 248, 238].
            let edge = (32 * w + 28) * 3;
            let expected: [f32; 3] = [
                0.5 * fg_true[0] + 0.5 * 255.0,
                0.5 * fg_true[1] + 0.5 * 255.0,
                0.5 * fg_true[2] + 0.5 * 255.0,
            ];
            let raw_err: f32 = (0..3)
                .map(|c| (f32::from(raw_white.data[edge + c]) - expected[c]).abs())
                .fold(0.0, f32::max);
            let ref_err: f32 = (0..3)
                .map(|c| (f32::from(refined_white.data[edge + c]) - expected[c]).abs())
                .fold(0.0, f32::max);
            assert!(
                raw_err > 50.0,
                "{label}: expected severe raw halo spill (>50), got {raw_err}"
            );
            assert!(
                ref_err <= 3.0,
                "{label}: expected refined edge within 3/255 of true composite (got err={ref_err}, refined={:?}, expected={expected:?})",
                &refined_white.data[edge..edge + 3]
            );
        }
    }

    /// In squares or in one piece, every pixel that is seen has the same bytes, and so has every one near a soft edge. The
    /// others are the same or black.
    #[test]
    fn refine_foreground_in_tiles_is_the_whole_picture() {
        let (w, h) = (420usize, 300usize);
        let noise = |i: usize| (i.wrapping_mul(2_654_435_761) >> 7) % 97;
        let masks: [(&str, Box<dyn Fn(usize) -> f32>); 4] = [
            // The network's background isn't quite 0.
            ("round", Box::new(move |i| {
                let distance = ((i % w) as f32 - 130.0).hypot((i / w) as f32 - 140.0);
                ((80.0 - distance) / 9.0).clamp(1e-6, 1.0)
            })),
            ("hair", Box::new(move |i| if i % w > 330 && (i % w + i / w / 3).is_multiple_of(41) { 0.4 } else { 0.0 })),
            // Level 254 (highest non-solid quantized matte level under `alpha_u8 / 255.0`).
            ("nearly solid", Box::new(move |i| if i % w > 300 && (i % w).is_multiple_of(29) { 254.0 / 255.0 } else { 1.0 })),
            ("noise in a corner", Box::new(move |i| if i % w < 40 && i / w < 30 { noise(i) as f32 / 96.0 } else { 1.0 })),
        ];
        let reach = 48isize;
        for (name, mask) in masks {
            let matte = AlphaMatte::from_f32(w, h, (0..w * h).map(mask).collect()).unwrap();
            let blue = |i: usize| if (i % w).is_multiple_of(29) { 0 } else { 255 - noise(i * 3) };
            let rgb = (0..w * h).flat_map(|i| [(noise(i) + i % w / 5) as u8, (i / w / 3) as u8, blue(i) as u8]);
            let picture = RgbImage::new(w, h, rgb.collect()).unwrap();
            let whole = refine_foreground_in_tiles(picture.clone(), &matte, w).unwrap();
            let tiled = refine_foreground_rgb(picture.clone(), &matte).unwrap();
            assert_ne!(whole.data, picture.data, "{name}: nothing to compare");

            let soft = |x: isize, y: isize| {
                x >= 0 && y >= 0 && x < w as isize && y < h as isize && {
                    let level = matte.alpha_u8[y as usize * w + x as usize];
                    level != 0 && level != 255
                }
            };
            for i in 0..w * h {
                let (x, y) = ((i % w) as isize, (i / w) as isize);
                let seen = matte.alpha_u8[i] != 0;
                if whole.data[i * 3..i * 3 + 3] != tiled.data[i * 3..i * 3 + 3] {
                    let near = (y - reach..=y + reach).any(|y| (x - reach..=x + reach).any(|x| soft(x, y)));
                    assert!(!seen && !near && tiled.data[i * 3..i * 3 + 3] == [0; 3], "{name}: pixel {x},{y}");
                }
            }
        }
    }

    #[test]
    fn a_transparent_cutout_holds_nothing_of_the_background() {
        let (w, h, background) = (600usize, 450usize, [200u8, 30, 90]);
        let distance = |i: usize| ((i % w) as f32 - 90.0).hypot((i / w) as f32 - 100.0);
        // The network's background isn't quite 0.
        let matte = AlphaMatte::from_f32(w, h, (0..w * h).map(|i| ((60.0 - distance(i)) / 6.0).clamp(1e-6, 1.0)).collect()).unwrap();
        let rgb = (0..w * h).flat_map(|i| if distance(i) < 60.0 { [20, 180, 60] } else { background }).collect();
        let cutout = refine_foreground_rgb(RgbImage::new(w, h, rgb).unwrap(), &matte).unwrap();
        for (i, pixel) in cutout.data.as_chunks::<3>().0.iter().enumerate().filter(|&(i, _)| matte.alpha_u8[i] == 0) {
            assert_ne!(*pixel, background, "pixel {},{}", i % w, i / w);
            // Beyond the disc, both windows and a square.
            assert!(distance(i) < 60.0 + 48.0 + 192.0 || *pixel == [0; 3], "pixel {},{}", i % w, i / w);
        }
    }

    #[test]
    fn bleed_foreground_rgb_fills_all_transparent_pixels_without_altering_foreground() {
        let (w, h) = (16usize, 16usize);
        let mut rgb = vec![0u8; w * h * 3];
        let mut alpha = vec![0u8; w * h];
        for y in 6..10 {
            for x in 6..10 {
                let idx = y * w + x;
                alpha[idx] = if y == 6 { 128 } else { 255 };
                rgb[idx * 3] = 200;
                rgb[idx * 3 + 1] = 150;
                rgb[idx * 3 + 2] = 100;
            }
        }
        let img = RgbImage::new(w, h, rgb.clone()).unwrap();
        let bled = bleed_foreground_rgb_into_transparent(&img, &alpha).unwrap();
        for i in 0..(w * h) {
            let px = &bled.data[i * 3..i * 3 + 3];
            if alpha[i] > 0 {
                assert_eq!(px, &rgb[i * 3..i * 3 + 3], "visible pixel {i} changed");
            } else {
                assert_eq!(
                    px,
                    &[200, 150, 100],
                    "transparent pixel {i} should inherit uniform foreground RGB"
                );
            }
        }
    }

    #[test]
    fn refine_foreground_zeros_sub_u8_background_alpha_tail() {
        // Reproduces cr-711 #2: wispy dark hair (`[20, 20, 20]`, alpha = 0.25) extending from an
        // opaque dark hair root (`alpha = 1.0`, `[20, 20, 20]`) inside a 128x128 bright white
        // `[255, 255, 255]` background whose raw network sigmoid sits at `0.0015` (< 0.5/255,
        // `alpha_u8 == 0`). Quantizing through `alpha_u8 / 255.0` zeros the sub-u8 background tail
        // identically to `alpha_f32 = 0.0` so dark foreground propagates cleanly into the wisp.
        let (w, h) = (128usize, 128usize);
        let mut alpha_tail = vec![0.0015_f32; w * h];
        let mut alpha_zero = vec![0.0_f32; w * h];
        let mut rgb = vec![255u8; w * h * 3];
        let hair_fg = [20.0_f32, 20.0_f32, 20.0_f32];
        let bg = [255.0_f32, 255.0_f32, 255.0_f32];
        // Opaque dark foreground root adjacent to the wispy hair strip inside the 90x90 window.
        for y in 49..79 {
            for x in 43..63 {
                let idx = y * w + x;
                alpha_tail[idx] = 1.0;
                alpha_zero[idx] = 1.0;
                rgb[idx * 3..idx * 3 + 3].copy_from_slice(&[20, 20, 20]);
            }
        }
        // Thin 3x30 wispy dark hair strip (`alpha = 0.25`) extending into bright white background.
        let mut hair_pixels = Vec::new();
        for y in 49..79 {
            for x in 63..66 {
                let idx = y * w + x;
                let a = 0.25_f32;
                alpha_tail[idx] = a;
                alpha_zero[idx] = a;
                for c in 0..3 {
                    rgb[idx * 3 + c] = (a * hair_fg[c] + (1.0 - a) * bg[c]).round() as u8;
                }
                hair_pixels.push(idx);
            }
        }
        let matte_tail = AlphaMatte::from_f32(w, h, alpha_tail).unwrap();
        let matte_zero = AlphaMatte::from_f32(w, h, alpha_zero).unwrap();
        assert_eq!(matte_tail.alpha_u8[0], 0, "0.0015 background tail must quantize to u8 0");

        let img = RgbImage::new(w, h, rgb).unwrap();
        let refined_tail = refine_foreground_rgb(img.clone(), &matte_tail).unwrap();
        let refined_zero = refine_foreground_rgb(img, &matte_zero).unwrap();
        assert_eq!(
            refined_tail.data, refined_zero.data,
            "sub-u8 alpha_f32 background tail must produce identical output to exact 0.0 background"
        );

        let center_idx = 64 * w + 64;
        let center_px = &refined_tail.data[center_idx * 3..center_idx * 3 + 3];
        for (c, &v) in center_px.iter().enumerate() {
            assert!(
                v <= 40,
                "channel {c} of wispy dark hair washed out: got {v} (pixel {center_px:?})"
            );
        }
        let mean_hair: f32 = hair_pixels
            .iter()
            .map(|&i| f32::from(refined_tail.data[i * 3]))
            .sum::<f32>()
            / hair_pixels.len() as f32;
        assert!(
            mean_hair <= 40.0,
            "mean refined hair brightness {mean_hair} indicates background tail washout"
        );
    }

    #[test]
    fn bleed_foreground_preserves_translucent_shadow_and_ignores_alpha_1_fringe() {
        // Reproduces cr-711 #3 + review P1-1:
        // - Opaque white square (`a = 255`, `[250, 250, 250]`)
        // - Adjacent translucent dark drop shadow (`a = 64`, `[10, 10, 10]`) -> MUST be preserved!
        // - Noisy `a = 1` magenta fringe (`[255, 0, 255]`) -> MUST be overwritten, never seeded!
        // - `a = 0` black background -> bled cleanly from `a >= 16` foreground.
        let (w, h) = (16usize, 16usize);
        let mut rgb = vec![0u8; w * h * 3];
        let mut alpha = vec![0u8; w * h];
        // Opaque white square: x in 4..8, y in 4..10
        for y in 4..10 {
            for x in 4..8 {
                let idx = y * w + x;
                alpha[idx] = 255;
                rgb[idx * 3..idx * 3 + 3].copy_from_slice(&[250, 250, 250]);
            }
        }
        // Translucent dark drop shadow: x in 8..11, y in 5..11
        for y in 5..11 {
            for x in 8..11 {
                let idx = y * w + x;
                alpha[idx] = 64;
                rgb[idx * 3..idx * 3 + 3].copy_from_slice(&[10, 10, 10]);
            }
        }
        // Noisy `a = 1` magenta fringe around x == 3 and x == 11
        for y in 4..11 {
            for x in [3usize, 11usize] {
                let idx = y * w + x;
                alpha[idx] = 1;
                rgb[idx * 3..idx * 3 + 3].copy_from_slice(&[255, 0, 255]);
            }
        }

        let img = RgbImage::new(w, h, rgb).unwrap();
        let bled = bleed_foreground_rgb_into_transparent(&img, &alpha).unwrap();
        for i in 0..(w * h) {
            let px = &bled.data[i * 3..i * 3 + 3];
            assert_ne!(
                px,
                &[255, 0, 255],
                "pixel {i} (alpha={}) polluted by alpha==1 magenta fringe",
                alpha[i]
            );
            if alpha[i] == 255 {
                assert_eq!(px, &[250, 250, 250], "opaque foreground pixel {i} altered");
            } else if alpha[i] == 64 {
                assert_eq!(
                    px,
                    &[10, 10, 10],
                    "translucent shadow pixel {i} (alpha=64) overwritten by bleed"
                );
            } else {
                // Bled pixels (`a == 0` and `a == 1`) inherit clean foreground color (not black/magenta).
                assert!(
                    px[0] >= 10 && px[1] >= 10 && px[2] >= 10,
                    "pixel {i} (alpha={}) not bled from foreground: {px:?}",
                    alpha[i]
                );
            }
        }

        // Pure solid cutout + `a = 1` fringe fills entire exterior uniformly with foreground color.
        let mut solid_rgb = vec![0u8; w * h * 3];
        let mut solid_alpha = vec![0u8; w * h];
        for y in 5..11 {
            for x in 5..11 {
                let idx = y * w + x;
                if (6..10).contains(&y) && (6..10).contains(&x) {
                    solid_alpha[idx] = 255;
                    solid_rgb[idx * 3..idx * 3 + 3].copy_from_slice(&[20, 180, 60]);
                } else {
                    solid_alpha[idx] = 1;
                    solid_rgb[idx * 3..idx * 3 + 3].copy_from_slice(&[255, 0, 255]);
                }
            }
        }
        let solid_bled =
            bleed_foreground_rgb_into_transparent(&RgbImage::new(w, h, solid_rgb).unwrap(), &solid_alpha)
                .unwrap();
        for i in 0..(w * h) {
            assert_eq!(&solid_bled.data[i * 3..i * 3 + 3], &[20, 180, 60]);
        }

        // Fallback when NO pixel reaches `alpha >= 16` (ultra-faint mist): seeds from `a > 0`.
        let mut mist_rgb = vec![0u8; 8 * 8 * 3];
        let mut mist_alpha = vec![0u8; 8 * 8];
        let seed = 4 * 8 + 4;
        mist_alpha[seed] = 8;
        mist_rgb[seed * 3..seed * 3 + 3].copy_from_slice(&[90, 140, 210]);
        let mist_img = RgbImage::new(8, 8, mist_rgb).unwrap();
        let mist_bled = bleed_foreground_rgb_into_transparent(&mist_img, &mist_alpha).unwrap();
        for i in 0..(8 * 8) {
            assert_eq!(&mist_bled.data[i * 3..i * 3 + 3], &[90, 140, 210]);
        }
    }
}
