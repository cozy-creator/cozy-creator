//! Pure-Rust inpaint mask feathering (separable dilation, box blur, Gaussian blur),
//! area mask downsampling, `padding_mask_crop` bounding boxes, latent/pixel compositors,
//! and soft `AlphaMatte` background compositing.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::image::{RgbImage, RgbaImage};
use crate::resize::CropRegion;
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
    let plane = validate_mask_slice(mask, width, height, "inpaint mask")?;
    if !sigma.is_finite() || sigma < 0.0 || sigma > MAX_BLUR_SIGMA {
        return Err(MediaError::Config(format!(
            "Gaussian mask blur sigma must be finite and in 0.0..={MAX_BLUR_SIGMA}, got {sigma}"
        )));
    }
    let clamped: Vec<f32> = mask.iter().map(|&v| v.clamp(0.0, 1.0)).collect();
    if sigma == 0.0 {
        return Ok(clamped);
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
                acc += f64::from(clamped[row + xi]) * kw;
            }
            horiz[row + x] = acc.clamp(0.0, 1.0) as f32;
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
            out[dst_row + x] = acc.clamp(0.0, 1.0) as f32;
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
    pub fn from_f32(width: usize, height: usize, alpha_f32: Vec<f32>) -> Result<Self> {
        let pixels = width
            .checked_mul(height)
            .ok_or_else(|| MediaError::Config("AlphaMatte dimension overflow".into()))?;
        if width == 0 || height == 0 || alpha_f32.len() != pixels {
            return Err(MediaError::Config(format!(
                "AlphaMatte invalid length {} for {width}x{height}",
                alpha_f32.len()
            )));
        }
        let mut clamped_f32 = Vec::with_capacity(pixels);
        let mut alpha_u8 = Vec::with_capacity(pixels);
        for v in alpha_f32 {
            let c = if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            };
            clamped_f32.push(c);
            alpha_u8.push((c * 255.0).round_ties_even() as u8);
        }
        Ok(Self {
            width,
            height,
            alpha_f32: clamped_f32,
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
    let mut rgba = Vec::with_capacity(out_bytes);
    for (i, px) in image.data.as_chunks::<3>().0.iter().enumerate() {
        rgba.extend_from_slice(px);
        rgba.push(alpha.alpha_u8[i]);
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
    let mut out = Vec::with_capacity(out_bytes);
    for (i, px) in image.data.as_chunks::<3>().0.iter().enumerate() {
        let a = u32::from(alpha.alpha_u8[i]);
        let inv_a = 255 - a;
        for c in 0..3 {
            let blended = (u32::from(px[c]) * a + u32::from(bg_rgb[c]) * inv_a + 127) / 255;
            out.push(blended as u8);
        }
    }
    RgbImage::new(image.width, image.height, out)
}

/// Alpha-composite `image` onto a solid white (`[255, 255, 255]`) background.
pub fn composite_on_white(image: &RgbImage, alpha: &AlphaMatte) -> Result<RgbImage> {
    composite_on_rgb(image, alpha, [255, 255, 255])
}

/// Default coarse box-blur window width for [`refine_foreground_rgb`] (`ZhengPeng7/BiRefNet`
/// `FB_blur_fusion_foreground_estimator_2`, `r = 90`).
const DEFAULT_FOREGROUND_REFINE_RADIUS: usize = 90;
/// Default fine refinement box-blur window width (`r = 6`).
const DEFAULT_FOREGROUND_REFINE_FINE_RADIUS: usize = 6;
/// Process images above ~8 MP in overlapping horizontal strips so 16–50 MP images stay bounded
/// in host RAM instead of allocating 11 full-resolution `f32` planes at once.
const FOREGROUND_REFINE_STRIP_THRESHOLD_PIXELS: usize = 8_000_000;
/// Target core pixel budget per horizontal strip (~4 MP, clamped to `[256, 1024]` core rows).
const FOREGROUND_REFINE_STRIP_TARGET_PIXELS: usize = 4_000_000;

/// In-place O(W·H) separable 1D box blur of a `[height * width]` plane with window width `ksize`
/// (`cv2.blur` anchor semantics, exact `f64` prefix/sliding sums, `count_include_pad = false`),
/// reusing caller-supplied `tmp` (`len == width * height`) and thread-local row prefix buffers to
/// avoid per-row heap allocations and minimize peak host RAM.
fn box_blur_plane_f32_ksize_in_place(
    buf: &mut [f32],
    tmp: &mut [f32],
    width: usize,
    height: usize,
    ksize: usize,
) {
    if ksize <= 1 || width == 0 || height == 0 {
        return;
    }
    let left = ksize / 2;
    let right = (ksize - 1) - left;
    let src: &[f32] = buf;
    tmp.par_chunks_mut(width)
        .enumerate()
        .for_each_init(
            || vec![0.0_f64; width + 1],
            |prefix, (y, dst_row)| {
                let row = y * width;
                prefix[0] = 0.0;
                for x in 0..width {
                    prefix[x + 1] = prefix[x] + f64::from(src[row + x]);
                }
                for (x, slot) in dst_row.iter_mut().enumerate().take(width) {
                    let lo = x.saturating_sub(left);
                    let hi = x.saturating_add(right).min(width - 1);
                    let count = (hi - lo + 1) as f64;
                    *slot = ((prefix[hi + 1] - prefix[lo]) / count) as f32;
                }
            },
        );

    let mut col_sum = vec![0.0_f64; width];
    let init_hi = right.min(height - 1);
    for r in 0..=init_hi {
        let row = &tmp[r * width..(r + 1) * width];
        for (x, &v) in row.iter().enumerate() {
            col_sum[x] += f64::from(v);
        }
    }
    for y in 0..height {
        let lo = y.saturating_sub(left);
        let hi = y.saturating_add(right).min(height - 1);
        if y > 0 {
            let prev_lo = (y - 1).saturating_sub(left);
            let prev_hi = (y - 1).saturating_add(right).min(height - 1);
            if lo > prev_lo {
                let row = &tmp[prev_lo * width..(prev_lo + 1) * width];
                for (x, &v) in row.iter().enumerate() {
                    col_sum[x] -= f64::from(v);
                }
            }
            if hi > prev_hi {
                let row = &tmp[hi * width..(hi + 1) * width];
                for (x, &v) in row.iter().enumerate() {
                    col_sum[x] += f64::from(v);
                }
            }
        }
        let inv_count = 1.0 / ((hi - lo + 1) as f64);
        let dst_row = &mut buf[y * width..(y + 1) * width];
        for (x, slot) in dst_row.iter_mut().enumerate() {
            *slot = (col_sum[x] * inv_count) as f32;
        }
    }
}

/// One in-place pass of `FB_blur_fusion_foreground_estimator` (`Photoroom/fast-foreground-estimation`
/// / `ZhengPeng7/BiRefNet/image_proc.py`): updates `fg_planes` and `bg_planes` in-place to
/// `(estimated_F_planes, blurred_B_planes)` while reusing `blur_a` and `tmp` scratch planes.
#[allow(clippy::too_many_arguments)]
fn fb_blur_fusion_pass_in_place(
    img_planes: &[Vec<f32>; 3],
    fg_planes: &mut [Vec<f32>; 3],
    bg_planes: &mut [Vec<f32>; 3],
    alpha: &[f32],
    blur_a: &mut [f32],
    tmp: &mut [f32],
    width: usize,
    height: usize,
    ksize: usize,
) {
    const EPS: f32 = 1e-5;
    let pixels = width * height;
    for i in 0..pixels {
        blur_a[i] = alpha[i].clamp(0.0, 1.0);
    }
    box_blur_plane_f32_ksize_in_place(blur_a, tmp, width, height, ksize);

    for c in 0..3 {
        let img = &img_planes[c];
        let fa = &mut fg_planes[c];
        let b1a = &mut bg_planes[c];
        for i in 0..pixels {
            let a = alpha[i].clamp(0.0, 1.0);
            fa[i] *= a;
            b1a[i] *= 1.0 - a;
        }
        box_blur_plane_f32_ksize_in_place(&mut fa[..pixels], tmp, width, height, ksize);
        box_blur_plane_f32_ksize_in_place(&mut b1a[..pixels], tmp, width, height, ksize);
        for i in 0..pixels {
            let ba = blur_a[i].clamp(0.0, 1.0);
            let bf = (fa[i].max(0.0) / (ba + EPS)).clamp(0.0, 1.0);
            let bb = (b1a[i].max(0.0) / ((1.0 - ba) + EPS)).clamp(0.0, 1.0);
            let a = alpha[i].clamp(0.0, 1.0);
            let f_val = bf + a * (img[i] - a * bf - (1.0 - a) * bb);
            fa[i] = f_val.clamp(0.0, 1.0);
            b1a[i] = bb;
        }
    }
}

/// Fast O(W·H) foreground color decontamination (`FB_blur_fusion_foreground_estimator_2`,
/// matching `ZhengPeng7/BiRefNet/image_proc.py` / `Photoroom/fast-foreground-estimation`) with
/// configurable coarse (`r1 = 90`) and fine (`r2 = 6`) separable box-blur passes.
///
/// Processes tall/high-resolution images in horizontal strips of `strip_height` core rows with
/// vertical overlap `halo = coarse_radius + fine_radius` (>= `r1` = 90 px, exceeding the combined
/// two-pass vertical support `r1/2 + r2/2`), producing exact parity with full-frame execution while
/// keeping peak host RAM bounded on 16–50 MP images.
fn refine_foreground_rgb_with_radii(
    image: &RgbImage,
    alpha: &AlphaMatte,
    coarse_radius: usize,
    fine_radius: usize,
    strip_height: usize,
) -> Result<RgbImage> {
    image.validate()?;
    alpha.validate()?;
    if image.width != alpha.width || image.height != alpha.height {
        return Err(MediaError::Config(format!(
            "refine_foreground_rgb dimension mismatch: image {}x{} vs alpha {}x{}",
            image.width, image.height, alpha.width, alpha.height
        )));
    }
    let width = image.width;
    let height = image.height;
    let pixels = width * height;
    let core_h = strip_height.max(1).min(height);
    // Vertical overlap covering the full receptive field of Pass 1 (`coarse_radius`) followed by
    // Pass 2 (`fine_radius`), guaranteeing zero seam error against full-frame execution.
    let halo = coarse_radius.saturating_add(fine_radius);
    let max_strip_h = core_h.saturating_add(halo.saturating_mul(2)).min(height);
    let max_strip_pixels = width * max_strip_h;

    let mut img_planes = [
        vec![0.0_f32; max_strip_pixels],
        vec![0.0_f32; max_strip_pixels],
        vec![0.0_f32; max_strip_pixels],
    ];
    let mut fg_planes = [
        vec![0.0_f32; max_strip_pixels],
        vec![0.0_f32; max_strip_pixels],
        vec![0.0_f32; max_strip_pixels],
    ];
    let mut bg_planes = [
        vec![0.0_f32; max_strip_pixels],
        vec![0.0_f32; max_strip_pixels],
        vec![0.0_f32; max_strip_pixels],
    ];
    let mut blur_a = vec![0.0_f32; max_strip_pixels];
    let mut tmp = vec![0.0_f32; max_strip_pixels];
    let mut out = vec![0u8; pixels * 3];

    let mut y0 = 0usize;
    while y0 < height {
        let y1 = (y0 + core_h).min(height);
        let src_y0 = y0.saturating_sub(halo);
        let src_y1 = (y1 + halo).min(height);
        let strip_h = src_y1 - src_y0;
        let strip_pixels = width * strip_h;

        let src_rgb = &image.data[src_y0 * width * 3..src_y1 * width * 3];
        for (i, px) in src_rgb.as_chunks::<3>().0.iter().enumerate() {
            let r = f32::from(px[0]) / 255.0;
            let g = f32::from(px[1]) / 255.0;
            let b = f32::from(px[2]) / 255.0;
            img_planes[0][i] = r;
            img_planes[1][i] = g;
            img_planes[2][i] = b;
            fg_planes[0][i] = r;
            fg_planes[1][i] = g;
            fg_planes[2][i] = b;
            bg_planes[0][i] = r;
            bg_planes[1][i] = g;
            bg_planes[2][i] = b;
        }
        let strip_alpha = &alpha.alpha_f32[src_y0 * width..src_y1 * width];

        fb_blur_fusion_pass_in_place(
            &img_planes,
            &mut fg_planes,
            &mut bg_planes,
            strip_alpha,
            &mut blur_a[..strip_pixels],
            &mut tmp[..strip_pixels],
            width,
            strip_h,
            coarse_radius,
        );
        fb_blur_fusion_pass_in_place(
            &img_planes,
            &mut fg_planes,
            &mut bg_planes,
            strip_alpha,
            &mut blur_a[..strip_pixels],
            &mut tmp[..strip_pixels],
            width,
            strip_h,
            fine_radius,
        );

        let local_y0 = y0 - src_y0;
        let local_y1 = y1 - src_y0;
        let local_start = local_y0 * width;
        let local_end = local_y1 * width;
        let dst_slice = &mut out[y0 * width * 3..y1 * width * 3];
        for (dst_px, i) in dst_slice.as_chunks_mut::<3>().0.iter_mut().zip(local_start..local_end) {
            dst_px[0] = (fg_planes[0][i].clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
            dst_px[1] = (fg_planes[1][i].clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
            dst_px[2] = (fg_planes[2][i].clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
        }

        y0 = y1;
    }

    RgbImage::new(width, height, out)
}

/// Fast O(W·H) foreground color decontamination (`r = 90` followed by `r = 6` refine, matching
/// `ZhengPeng7/BiRefNet/image_proc.py::refine_foreground`).
///
/// Removes background color spill from semi-transparent edges (hair, fur, glass) while leaving
/// opaque (`alpha == 1.0`) interior pixels unchanged. Above ~8 MP, executes in overlapping
/// horizontal strips to keep peak host RAM bounded.
pub fn refine_foreground_rgb(image: &RgbImage, alpha: &AlphaMatte) -> Result<RgbImage> {
    let strip_height = if image
        .width
        .checked_mul(image.height)
        .is_some_and(|px| px > FOREGROUND_REFINE_STRIP_THRESHOLD_PIXELS)
    {
        (FOREGROUND_REFINE_STRIP_TARGET_PIXELS / image.width.max(1)).clamp(256, 1024)
    } else {
        image.height.max(1)
    };
    refine_foreground_rgb_with_radii(
        image,
        alpha,
        DEFAULT_FOREGROUND_REFINE_RADIUS,
        DEFAULT_FOREGROUND_REFINE_FINE_RADIUS,
        strip_height,
    )
}

/// Dilate/bleed visible foreground RGB (`alpha > 0`) outward into fully transparent (`alpha == 0`)
/// pixels via O(W·H) isotropic 8-neighbor multi-source BFS averaging.
///
/// Preserves every `alpha > 0` pixel identically while ensuring transparent regions carry smooth
/// nearby foreground colors instead of black/garbage RGB that would otherwise bleed across edges
/// during Lanczos resampling or VAE/DiT restoration.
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

    let mut known = vec![false; pixels];
    let mut known_count = 0usize;
    for (i, &a) in alpha_u8.iter().enumerate() {
        if a > 0 {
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
            let refined = refine_foreground_rgb(&src, &matte).unwrap();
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

    #[test]
    fn refine_foreground_striped_matches_full_frame_across_strip_seams() {
        // Non-uniform colorful foreground over a dark/green gradient background with curved soft
        // alpha edges crossing multiple horizontal strip boundaries (r1=90, r2=6).
        let (w, h) = (128usize, 260usize);
        let mut alpha_f32 = vec![0.0_f32; w * h];
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let cx = x as f32 - 64.0;
                let cy = (y as f32 - 130.0) * 0.6;
                let dist = (cx * cx + cy * cy).sqrt();
                let a = ((44.0 - dist) / 14.0).clamp(0.0, 1.0);
                let fg = [
                    (210.0 + (x as f32 * 0.3)).clamp(0.0, 255.0),
                    (180.0 + (y as f32 * 0.25)).clamp(0.0, 255.0),
                    (140.0 + ((x + y) as f32 * 0.2)).clamp(0.0, 255.0),
                ];
                let bg = [
                    (15.0 + (y as f32 * 0.15)).clamp(0.0, 255.0),
                    (90.0 + (x as f32 * 0.4)).clamp(0.0, 255.0),
                    (20.0 + (y as f32 * 0.1)).clamp(0.0, 255.0),
                ];
                let idx = y * w + x;
                alpha_f32[idx] = a;
                for c in 0..3 {
                    rgb[idx * 3 + c] = (a * fg[c] + (1.0 - a) * bg[c]).round() as u8;
                }
            }
        }
        let src = RgbImage::new(w, h, rgb).unwrap();
        let matte = AlphaMatte::from_f32(w, h, alpha_f32).unwrap();

        let full = refine_foreground_rgb_with_radii(
            &src,
            &matte,
            DEFAULT_FOREGROUND_REFINE_RADIUS,
            DEFAULT_FOREGROUND_REFINE_FINE_RADIUS,
            h,
        )
        .unwrap();
        let striped = refine_foreground_rgb_with_radii(
            &src,
            &matte,
            DEFAULT_FOREGROUND_REFINE_RADIUS,
            DEFAULT_FOREGROUND_REFINE_FINE_RADIUS,
            48,
        )
        .unwrap();

        let max_diff = full
            .data
            .iter()
            .zip(striped.data.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 1,
            "striped refine_foreground_rgb diverged from full-frame by {max_diff} u8 levels (expected <= 1)"
        );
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
}
