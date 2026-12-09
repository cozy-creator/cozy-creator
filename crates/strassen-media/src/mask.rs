//! Pure-Rust inpaint mask feathering (separable dilation, box blur, Gaussian blur),
//! area mask downsampling, `padding_mask_crop` bounding boxes, latent/pixel compositors,
//! and soft `AlphaMatte` background compositing.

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
}
