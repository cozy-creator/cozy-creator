//! Pure-Rust SDXL inpainting helpers: feathered mask dilation + blur, `padding_mask_crop`
//! crop/restore, latent-space masked step blending, pixel-space feathered compositing, and
//! 4-channel / 9-channel SDXL inpainting UNet input validation & assembly.
//!
//! Matches the production SDXL inpaint pipeline (`packages/sdxl` `rc/0.28.0`: `_GROW = 16`,
//! `_FADE = 8`, 3x separable box blur + `max(mask, soft)`, area downsampling to `H/8 x W/8`,
//! per-step latent blending `mask * latents + (1 - mask) * noised_clean`, and final pixel-space
//! feathered composite `mask * gen + (1 - mask) * orig`) while also supporting Gaussian
//! `mask_blur`, Diffusers `padding_mask_crop`, and dedicated 9-channel SDXL inpainting UNets.

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::v1::tensor::{DType, Layout, Tensor};

use crate::scheduler::DpmSolverMultistepScheduler;
use crate::{Result, SDXL_LATENT_SCALE, SdxlConfig, SdxlError};

/// Default mask grow radius in pixels matching `packages/sdxl` (`_GROW = 16`).
pub const SDXL_INPAINT_DEFAULT_GROW_PX: usize = 16;
/// Default box-blur fade radius in pixels matching `packages/sdxl` (`_FADE = 8`).
pub const SDXL_INPAINT_DEFAULT_FADE_PX: usize = 8;
/// Number of separable box-blur passes matching `packages/sdxl` (`for _ in range(3)`).
pub const SDXL_INPAINT_BOX_BLUR_PASSES: usize = 3;
/// Standard SDXL 4-channel UNet input channels (masked latent blend + pixel composite).
pub const SDXL_INPAINT_UNET_4CH: u64 = 4;
/// Dedicated SDXL 9-channel inpainting UNet input channels (`4 latent + 1 mask + 4 masked_image`).
pub const SDXL_INPAINT_UNET_9CH: u64 = 9;
/// Expected SDXL UNet output latent channels.
pub const SDXL_INPAINT_UNET_OUT_CH: u64 = 4;
/// Upper bound on inpaint blur strength / Gaussian `sigma` in pixels (prevents kernel overflow/OOM
/// on adversarial deserialized configs while comfortably covering up to 16K images).
pub const SDXL_INPAINT_MAX_BLUR_SIGMA: f32 = 4096.0;

/// Supported SDXL inpainting UNet channel modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SdxlInpaintUnetMode {
    /// Standard 4-channel SDXL UNet (`in_channels = 4, out_channels = 4`): uses per-step
    /// masked latent blending (`mask * latents + (1 - mask) * noised_init_latents`) plus
    /// final pixel-space feathered composite (and optional ControlNet Union ProMax repaint).
    Standard4Ch,
    /// Dedicated 9-channel SDXL inpainting UNet (`in_channels = 9, out_channels = 4`): takes
    /// `concat([scaled_latents(4), latent_mask(1), masked_image_latents(4)])` along channel
    /// dim `1`, plus final pixel-space feathered composite.
    Dedicated9Ch,
}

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

/// Complete configuration for SDXL inpaint mask feathering and optional crop/restore.
///
/// ### Blur precedence
/// - `mask_blur == 0.0` disables blurring completely (even if `kernel` carries a non-zero radius
///   or sigma).
/// - When `mask_blur > 0.0`, a non-zero parameter inside `kernel` (`BoxPasses { radius > 0, .. }`
///   or `Gaussian { sigma > 0.0 }`) takes precedence; if `kernel`'s `radius == 0` or
///   `sigma == 0.0`, [`feather_inpaint_mask_f32`] falls back to `mask_blur`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SdxlInpaintConfig {
    /// Mask dilation radius in pixels applied before feathering (`16` in `packages/sdxl`).
    pub grow_px: usize,
    /// Mask blur strength in pixels (`8.0` default; `0.0` disables blurring; must be in
    /// `0.0..=SDXL_INPAINT_MAX_BLUR_SIGMA`). Used as a fallback radius/sigma when `kernel` sets
    /// `radius == 0` or `sigma == 0.0`.
    pub mask_blur: f32,
    /// Blur kernel used to soften mask edges. Non-zero `radius`/`sigma` overrides `mask_blur`
    /// whenever `mask_blur > 0.0`.
    pub kernel: MaskBlurKernel,
    /// If `true` (default, matching `packages/sdxl`), preserve `out = max(raw_mask, soft_mask)`
    /// so the originally masked redraw region is never eroded below its input weight.
    pub preserve_original_mask: bool,
    /// Denoising strength in `(0.0, 1.0]` (`1.0` redraws the masked area from full noise).
    pub strength: f32,
    /// Optional Diffusers-style `padding_mask_crop` margin in pixels around the active mask bbox.
    pub padding_mask_crop: Option<usize>,
}

impl Default for SdxlInpaintConfig {
    fn default() -> Self {
        Self::sdxl_default()
    }
}

impl SdxlInpaintConfig {
    /// Exact `packages/sdxl` production inpaint feathering defaults (`grow = 16`, `fade = 8`,
    /// 3-pass separable box blur, `max(mask, soft)`, `strength = 1.0`).
    pub fn sdxl_default() -> Self {
        Self {
            grow_px: SDXL_INPAINT_DEFAULT_GROW_PX,
            mask_blur: SDXL_INPAINT_DEFAULT_FADE_PX as f32,
            kernel: MaskBlurKernel::BoxPasses {
                radius: SDXL_INPAINT_DEFAULT_FADE_PX,
                passes: SDXL_INPAINT_BOX_BLUR_PASSES,
            },
            preserve_original_mask: true,
            strength: 1.0,
            padding_mask_crop: None,
        }
    }

    /// Construct an inpaint config using a Gaussian blur kernel with standard deviation `mask_blur`.
    pub fn with_gaussian_blur(mask_blur: f32) -> Self {
        Self {
            grow_px: 0,
            mask_blur,
            kernel: MaskBlurKernel::Gaussian { sigma: mask_blur },
            preserve_original_mask: true,
            strength: 1.0,
            padding_mask_crop: None,
        }
    }

    /// Set optional `padding_mask_crop` margin in pixels.
    pub fn with_padding_mask_crop(mut self, padding_px: Option<usize>) -> Self {
        self.padding_mask_crop = padding_px;
        self
    }

    /// Validate all configuration parameters upfront.
    pub fn validate(&self) -> Result<()> {
        if !self.mask_blur.is_finite()
            || self.mask_blur < 0.0
            || self.mask_blur > SDXL_INPAINT_MAX_BLUR_SIGMA
        {
            return Err(SdxlError::Config(format!(
                "inpaint mask_blur must be finite and in 0.0..={SDXL_INPAINT_MAX_BLUR_SIGMA}, got {}",
                self.mask_blur
            )));
        }
        if let MaskBlurKernel::Gaussian { sigma } = self.kernel
            && (!sigma.is_finite() || sigma < 0.0 || sigma > SDXL_INPAINT_MAX_BLUR_SIGMA)
        {
            return Err(SdxlError::Config(format!(
                "inpaint Gaussian blur sigma must be finite and in 0.0..={SDXL_INPAINT_MAX_BLUR_SIGMA}, got {sigma}"
            )));
        }
        if !self.strength.is_finite() || self.strength <= 0.0 || self.strength > 1.0 {
            return Err(SdxlError::Config(format!(
                "inpaint strength must be finite and in (0.0, 1.0], got {}",
                self.strength
            )));
        }
        Ok(())
    }
}

/// Axis-aligned pixel bounding box returned by [`compute_padding_mask_crop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct InpaintCropRegion {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

/// Prepared pixel-space and latent-space feathered inpaint masks.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedInpaintMasks {
    /// Feathered pixel-space mask `[height * width]` in `[0.0, 1.0]` (`1.0` = redraw, `0.0` = keep).
    pub pixel_mask: Vec<f32>,
    /// Area-downsampled latent-space mask `[lat_height * lat_width]` in `[0.0, 1.0]`.
    pub latent_mask: Vec<f32>,
    pub width: usize,
    pub height: usize,
    pub lat_width: usize,
    pub lat_height: usize,
    /// Optional crop region computed when `cfg.padding_mask_crop` is `Some(_)`.
    pub crop_region: Option<InpaintCropRegion>,
}

/// Validate UNet `(in_channels, out_channels)` for SDXL inpainting (`4` standard or `9` inpaint).
pub fn validate_inpaint_unet_channels(
    in_channels: u64,
    out_channels: u64,
) -> Result<SdxlInpaintUnetMode> {
    if out_channels != SDXL_INPAINT_UNET_OUT_CH {
        return Err(SdxlError::Config(format!(
            "SDXL inpainting UNet requires out_channels == {SDXL_INPAINT_UNET_OUT_CH}, got {out_channels}"
        )));
    }
    match in_channels {
        SDXL_INPAINT_UNET_4CH => Ok(SdxlInpaintUnetMode::Standard4Ch),
        SDXL_INPAINT_UNET_9CH => Ok(SdxlInpaintUnetMode::Dedicated9Ch),
        other => Err(SdxlError::Config(format!(
            "unsupported SDXL inpainting UNet in_channels={other}; expected {SDXL_INPAINT_UNET_4CH} \
             (standard latent-blend inpaint) or {SDXL_INPAINT_UNET_9CH} (dedicated 9-ch inpainting UNet)"
        ))),
    }
}

/// Validate an [`SdxlConfig`] for SDXL inpainting (`4`-ch or `9`-ch UNet).
pub fn validate_inpaint_unet_config(cfg: &SdxlConfig) -> Result<SdxlInpaintUnetMode> {
    validate_inpaint_unet_channels(cfg.in_channels, cfg.out_channels)
}

fn validate_mask_slice(mask: &[f32], width: usize, height: usize, label: &str) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(SdxlError::Config(format!(
            "{label} dimensions must be non-zero, got {width}x{height}"
        )));
    }
    let plane = width
        .checked_mul(height)
        .ok_or_else(|| SdxlError::Config(format!("{label} dimensions overflow")))?;
    if mask.len() != plane {
        return Err(SdxlError::Config(format!(
            "{label} length {} != expected {} ({width}x{height})",
            mask.len(),
            plane
        )));
    }
    for (idx, &v) in mask.iter().enumerate() {
        if !v.is_finite() {
            return Err(SdxlError::Config(format!(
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
        // Horizontal pass (`count_include_pad = false`)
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
        // Vertical pass (`count_include_pad = false`)
        for x in 0..width {
            prefix[0] = 0.0;
            for y in 0..height {
                prefix[y + 1] = prefix[y] + f64::from(tmp[y * width + x]);
            }
            for y in 0..height {
                let lo = y.saturating_sub(radius);
                let hi = y.saturating_add(radius).min(height - 1);
                let count = (hi - lo + 1) as f64;
                cur[y * width + x] = ((prefix[hi + 1] - prefix[lo]) / count).clamp(0.0, 1.0) as f32;
            }
        }
    }
    Ok(cur)
}

/// Smooth a `[height * width]` mask with a separable 1D Gaussian kernel (`sigma > 0`, truncated
/// at `ceil(3 * sigma)`, edge-clamped so constants and `[0.0, 1.0]` bounds are preserved exactly).
pub fn gaussian_blur_mask_separable_f32(
    mask: &[f32],
    width: usize,
    height: usize,
    sigma: f32,
) -> Result<Vec<f32>> {
    let plane = validate_mask_slice(mask, width, height, "inpaint mask")?;
    if !sigma.is_finite() || sigma < 0.0 || sigma > SDXL_INPAINT_MAX_BLUR_SIGMA {
        return Err(SdxlError::Config(format!(
            "Gaussian mask blur sigma must be finite and in 0.0..={SDXL_INPAINT_MAX_BLUR_SIGMA}, got {sigma}"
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
        .ok_or_else(|| SdxlError::Config("Gaussian mask blur kernel size overflow".into()))?;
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
/// `0.0` = keep) according to [`SdxlInpaintConfig`].
///
/// With [`SdxlInpaintConfig::sdxl_default()`], this matches `packages/sdxl::_feathered`
/// (`grow = 16`, 3-pass separable box blur of radius `8`, `max(mask, soft)`).
pub fn feather_inpaint_mask_f32(
    mask: &[f32],
    width: usize,
    height: usize,
    cfg: &SdxlInpaintConfig,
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
        return Err(SdxlError::Config(format!(
            "target latent mask dimensions must be non-zero, got {dst_w}x{dst_h}"
        )));
    }
    let dst_plane = dst_w
        .checked_mul(dst_h)
        .ok_or_else(|| SdxlError::Config("target latent mask dimensions overflow".into()))?;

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
) -> Result<Option<InpaintCropRegion>> {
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

    Ok(Some(InpaintCropRegion {
        x: x1,
        y: y1,
        width: x2 - x1,
        height: y2 - y1,
    }))
}

/// Crop an interleaved 8-bit RGB image `[height * width * 3]` to `region`.
pub fn crop_rgb_u8(
    rgb: &[u8],
    width: usize,
    height: usize,
    region: InpaintCropRegion,
) -> Result<Vec<u8>> {
    let expected = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| SdxlError::Config("RGB crop dimensions overflow".into()))?;
    if rgb.len() != expected {
        return Err(SdxlError::Config(format!(
            "RGB buffer length {} != expected {} ({width}x{height}x3)",
            rgb.len(),
            expected
        )));
    }
    if region.width == 0
        || region.height == 0
        || region.x.saturating_add(region.width) > width
        || region.y.saturating_add(region.height) > height
    {
        return Err(SdxlError::Config(format!(
            "crop region {region:?} out of bounds for {width}x{height}"
        )));
    }
    let mut out = Vec::with_capacity(region.width * region.height * 3);
    for dy in 0..region.height {
        let src_start = ((region.y + dy) * width + region.x) * 3;
        let src_end = src_start + region.width * 3;
        out.extend_from_slice(&rgb[src_start..src_end]);
    }
    Ok(out)
}

/// Paste a cropped RGB patch `[region.height * region.width * 3]` back into a copy of `base_rgb`
/// at `region`.
pub fn restore_rgb_u8(
    base_rgb: &[u8],
    width: usize,
    height: usize,
    patch_rgb: &[u8],
    region: InpaintCropRegion,
) -> Result<Vec<u8>> {
    let expected_base = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| SdxlError::Config("RGB restore base dimensions overflow".into()))?;
    let expected_patch = region
        .width
        .checked_mul(region.height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| SdxlError::Config("RGB restore patch dimensions overflow".into()))?;
    if base_rgb.len() != expected_base {
        return Err(SdxlError::Config(format!(
            "base RGB length {} != expected {}",
            base_rgb.len(),
            expected_base
        )));
    }
    if patch_rgb.len() != expected_patch {
        return Err(SdxlError::Config(format!(
            "patch RGB length {} != expected {}",
            patch_rgb.len(),
            expected_patch
        )));
    }
    if region.width == 0
        || region.height == 0
        || region.x.saturating_add(region.width) > width
        || region.y.saturating_add(region.height) > height
    {
        return Err(SdxlError::Config(format!(
            "restore region {region:?} out of bounds for {width}x{height}"
        )));
    }

    let mut out = base_rgb.to_vec();
    for dy in 0..region.height {
        let dst_start = ((region.y + dy) * width + region.x) * 3;
        let src_start = dy * region.width * 3;
        out[dst_start..dst_start + region.width * 3]
            .copy_from_slice(&patch_rgb[src_start..src_start + region.width * 3]);
    }
    Ok(out)
}

/// Feather `raw_mask` (`[height * width]`, `1.0` = redraw, `0.0` = keep) and area-downsample it
/// to the SDXL latent grid (`height / 8`, `width / 8`), optionally computing `padding_mask_crop`.
pub fn prepare_inpaint_masks(
    raw_mask: &[f32],
    width: usize,
    height: usize,
    cfg: &SdxlInpaintConfig,
) -> Result<PreparedInpaintMasks> {
    let scale = SDXL_LATENT_SCALE as usize;
    if width == 0 || height == 0 || !width.is_multiple_of(scale) || !height.is_multiple_of(scale) {
        return Err(SdxlError::Config(format!(
            "SDXL inpaint width ({width}) and height ({height}) must be non-zero multiples of {scale}"
        )));
    }
    let pixel_mask = feather_inpaint_mask_f32(raw_mask, width, height, cfg)?;
    let lat_width = width / scale;
    let lat_height = height / scale;
    let latent_mask = downsample_mask_area_f32(&pixel_mask, width, height, lat_width, lat_height)?;
    let crop_region = match cfg.padding_mask_crop {
        Some(pad) => compute_padding_mask_crop(&pixel_mask, width, height, pad, scale)?,
        None => None,
    };
    Ok(PreparedInpaintMasks {
        pixel_mask,
        latent_mask,
        width,
        height,
        lat_width,
        lat_height,
        crop_region,
    })
}

/// Apply per-step SDXL masked latent blending in place:
/// `latents[c, y, x] = mask[y, x] * latents[c, y, x] + (1 - mask[y, x]) * reference_latents[c, y, x]`.
///
/// Here `mask = 1.0` keeps the denoised/generated latent (redraw area) and `mask = 0.0` restores
/// `reference_latents` (typically the clean initial latents noised to the next step's sigma, or
/// unnoised clean latents on the final step).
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
        .ok_or_else(|| SdxlError::Config("latent blend dimensions overflow".into()))?;
    if channels == 0 || latents.len() != total || reference_latents.len() != total {
        return Err(SdxlError::Config(format!(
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

/// Apply exact `packages/sdxl` DPM++ 2M Karras inpaint masked latent blending after step `step_idx`:
/// - When `step_idx + 1 < scheduler.num_inference_steps()`: noises `clean_latents` with
///   `init_noise` to `step_idx + 1` via [`DpmSolverMultistepScheduler::add_noise`] and blends.
/// - On the final step (`step_idx + 1 == total_steps`): blends directly against `clean_latents`
///   without re-adding noise.
#[allow(clippy::too_many_arguments)]
pub fn inpaint_blend_dpmpp_step_f32(
    scheduler: &DpmSolverMultistepScheduler,
    clean_latents: &[f32],
    init_noise: &[f32],
    latent_mask: &[f32],
    step_idx: usize,
    channels: usize,
    lat_h: usize,
    lat_w: usize,
    latents: &mut [f32],
) -> Result<()> {
    let total_steps = scheduler.num_inference_steps();
    if step_idx >= total_steps {
        return Err(SdxlError::Config(format!(
            "inpaint step_idx ({step_idx}) out of bounds for {total_steps} inference steps"
        )));
    }
    if clean_latents.len() != init_noise.len() {
        return Err(SdxlError::Config(format!(
            "clean_latents length {} != init_noise length {}",
            clean_latents.len(),
            init_noise.len()
        )));
    }
    if step_idx + 1 < total_steps {
        let noised = scheduler.add_noise(clean_latents, init_noise, step_idx + 1);
        blend_inpaint_latents_f32(latents, &noised, latent_mask, channels, lat_h, lat_w)
    } else {
        blend_inpaint_latents_f32(latents, clean_latents, latent_mask, channels, lat_h, lat_w)
    }
}

/// Apply Euler-discrete inpaint masked latent blending after a step transitioning to `sigma_next`:
/// `reference = clean_latents + sigma_next * init_noise` (or `clean_latents` when `sigma_next <= 0`),
/// followed by `latents = mask * latents + (1 - mask) * reference`.
#[allow(clippy::too_many_arguments)]
pub fn inpaint_blend_euler_step_f32(
    clean_latents: &[f32],
    init_noise: &[f32],
    sigma_next: f64,
    latent_mask: &[f32],
    channels: usize,
    lat_h: usize,
    lat_w: usize,
    latents: &mut [f32],
) -> Result<()> {
    if !sigma_next.is_finite() || sigma_next < 0.0 {
        return Err(SdxlError::Config(format!(
            "inpaint Euler sigma_next must be finite and >= 0.0, got {sigma_next}"
        )));
    }
    if clean_latents.len() != init_noise.len() {
        return Err(SdxlError::Config(format!(
            "clean_latents length {} != init_noise length {}",
            clean_latents.len(),
            init_noise.len()
        )));
    }
    if sigma_next > 0.0 {
        let s = sigma_next as f32;
        let noised: Vec<f32> = clean_latents
            .iter()
            .zip(init_noise.iter())
            .map(|(&c, &n)| c + s * n)
            .collect();
        blend_inpaint_latents_f32(latents, &noised, latent_mask, channels, lat_h, lat_w)
    } else {
        blend_inpaint_latents_f32(latents, clean_latents, latent_mask, channels, lat_h, lat_w)
    }
}

/// Strassen `Tensor`-level inpaint latent blend (`[1, C, H, W]` BF16) running identically on CPU & CUDA.
pub fn blend_inpaint_latents_tensor(
    ctx: &StepCtx,
    latents: &mut Tensor,
    reference_latents: &Tensor,
    latent_mask: &[f32],
) -> strassen::Result<()> {
    latents.validate_live()?;
    reference_latents.validate_live()?;
    if latents.shape() != reference_latents.shape() || latents.shape().len() != 4 {
        return Err(strassen::Error::Config(format!(
            "blend_inpaint_latents_tensor requires matching 4D [1, C, H, W] shapes, got {:?} vs {:?}",
            latents.shape(),
            reference_latents.shape()
        )));
    }
    let (b, c, h, w) = (
        latents.dim(0)?,
        latents.dim(1)?,
        latents.dim(2)?,
        latents.dim(3)?,
    );
    if b != 1 {
        return Err(strassen::Error::Config(format!(
            "blend_inpaint_latents_tensor expects batch=1, got {b}"
        )));
    }
    let mut lat_f32 = ctx.to_host_f32(latents)?;
    let ref_f32 = ctx.to_host_f32(reference_latents)?;
    blend_inpaint_latents_f32(&mut lat_f32, &ref_f32, latent_mask, c, h, w)
        .map_err(|e| strassen::Error::Config(e.to_string()))?;
    ctx.upload_f32_as_bf16_into(latents, &lat_f32)
}

/// Final pixel-space feathered composite in planar CHW `f32` (`[3, H, W]`):
/// `out = mask * gen_chw + (1 - mask) * orig_chw` (matching `packages/sdxl` lines 834-836 so
/// unmasked pixels suffer zero VAE round-trip degradation).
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
        .ok_or_else(|| SdxlError::Config("composite CHW dimensions overflow".into()))?;
    if gen_chw.len() != expected || orig_chw.len() != expected {
        return Err(SdxlError::Config(format!(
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

/// Final pixel-space feathered composite on interleaved 8-bit RGB images (`[H, W, 3]`):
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
        .ok_or_else(|| SdxlError::Config("composite RGB dimensions overflow".into()))?;
    if gen_rgb.len() != expected || orig_rgb.len() != expected {
        return Err(SdxlError::Config(format!(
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

/// Pack a dedicated 9-channel SDXL inpainting UNet input (`[batch, 9, lat_h, lat_w]` NCHW):
/// channels `0..4` = `scaled_latents`, channel `4` = `latent_mask`, channels `5..9` =
/// `masked_image_latents`.
///
/// Both `latent_mask` (`[lat_h * lat_w]`) and `masked_image_latents` (`[4 * lat_h * lat_w]` or
/// `[batch * 4 * lat_h * lat_w]`) are automatically broadcast across `batch` (e.g. CFG `batch = 2`).
pub fn build_inpaint_9ch_unet_input_f32(
    scaled_latents: &[f32],
    latent_mask: &[f32],
    masked_image_latents: &[f32],
    batch: usize,
    lat_h: usize,
    lat_w: usize,
) -> Result<Vec<f32>> {
    if batch == 0 {
        return Err(SdxlError::Config("9-ch inpaint batch must be >= 1".into()));
    }
    let hw = validate_mask_slice(latent_mask, lat_w, lat_h, "9-ch latent mask")?;
    let single_4ch = 4usize
        .checked_mul(hw)
        .ok_or_else(|| SdxlError::Config("9-ch latent plane overflow".into()))?;
    let expected_scaled = batch
        .checked_mul(single_4ch)
        .ok_or_else(|| SdxlError::Config("9-ch scaled_latents size overflow".into()))?;
    if scaled_latents.len() != expected_scaled {
        return Err(SdxlError::Config(format!(
            "9-ch scaled_latents length {} != expected {} ({batch}x4x{lat_h}x{lat_w})",
            scaled_latents.len(),
            expected_scaled
        )));
    }
    let masked_per_batch = if masked_image_latents.len() == single_4ch {
        false
    } else if masked_image_latents.len() == expected_scaled {
        true
    } else {
        return Err(SdxlError::Config(format!(
            "9-ch masked_image_latents length {} != expected {} or {}",
            masked_image_latents.len(),
            single_4ch,
            expected_scaled
        )));
    };

    let single_9ch = 9usize
        .checked_mul(hw)
        .ok_or_else(|| SdxlError::Config("9-ch output size overflow".into()))?;
    let total_out = batch
        .checked_mul(single_9ch)
        .ok_or_else(|| SdxlError::Config("9-ch batched output size overflow".into()))?;
    let mut out = Vec::with_capacity(total_out);
    for b in 0..batch {
        let lat_slice = &scaled_latents[b * single_4ch..(b + 1) * single_4ch];
        let masked_slice = if masked_per_batch {
            &masked_image_latents[b * single_4ch..(b + 1) * single_4ch]
        } else {
            masked_image_latents
        };
        out.extend_from_slice(lat_slice);
        for &m in latent_mask {
            out.push(m.clamp(0.0, 1.0));
        }
        out.extend_from_slice(masked_slice);
    }
    Ok(out)
}

/// Assemble a `[B, 9, lat_h, lat_w]` (`Layout::Nchw`, BF16) Strassen [`Tensor`] for a dedicated
/// 9-channel SDXL inpainting UNet (`SdxlUnet::forward_with_conditioning`).
///
/// Validates channel dimensions upfront: `scaled_latents` must be `[B, 4, H, W]`, `latent_mask`
/// must be `[1, 1, H, W]` or `[B, 1, H, W]`, and `masked_image_latents` must be `[1, 4, H, W]`
/// or `[B, 4, H, W]`.
pub fn build_inpaint_9ch_unet_input_tensor(
    ctx: &StepCtx,
    scaled_latents: &Tensor,
    latent_mask: &Tensor,
    masked_image_latents: &Tensor,
) -> strassen::Result<Tensor> {
    scaled_latents.validate_live()?;
    latent_mask.validate_live()?;
    masked_image_latents.validate_live()?;
    if scaled_latents.shape().len() != 4
        || latent_mask.shape().len() != 4
        || masked_image_latents.shape().len() != 4
    {
        return Err(strassen::Error::Config(format!(
            "9-ch inpaint tensors must be 4D NCHW; got scaled={:?} mask={:?} masked_img={:?}",
            scaled_latents.shape(),
            latent_mask.shape(),
            masked_image_latents.shape()
        )));
    }
    let (b, c_lat, h, w) = (
        scaled_latents.dim(0)?,
        scaled_latents.dim(1)?,
        scaled_latents.dim(2)?,
        scaled_latents.dim(3)?,
    );
    if c_lat != 4 {
        return Err(strassen::Error::Config(format!(
            "9-ch inpaint scaled_latents must have 4 channels, got {c_lat}"
        )));
    }
    if latent_mask.dim(1)? != 1 || latent_mask.dim(2)? != h || latent_mask.dim(3)? != w {
        return Err(strassen::Error::Config(format!(
            "9-ch inpaint latent_mask must have shape [1|{b}, 1, {h}, {w}], got {:?}",
            latent_mask.shape()
        )));
    }
    if masked_image_latents.dim(1)? != 4
        || masked_image_latents.dim(2)? != h
        || masked_image_latents.dim(3)? != w
    {
        return Err(strassen::Error::Config(format!(
            "9-ch inpaint masked_image_latents must have shape [1|{b}, 4, {h}, {w}], got {:?}",
            masked_image_latents.shape()
        )));
    }
    if scaled_latents.dtype() != DType::Bf16
        || latent_mask.dtype() != DType::Bf16
        || masked_image_latents.dtype() != DType::Bf16
    {
        return Err(strassen::Error::Config(
            "9-ch inpaint input tensors must be BF16".into(),
        ));
    }

    let mask_b = if latent_mask.dim(0)? == b {
        latent_mask.clone()
    } else if latent_mask.dim(0)? == 1 {
        let refs: Vec<&Tensor> = (0..b).map(|_| latent_mask).collect();
        Tensor::cat(ctx, &refs, 0)?.with_layout(Layout::Nchw)
    } else {
        return Err(strassen::Error::Config(format!(
            "9-ch inpaint latent_mask batch {} incompatible with scaled_latents batch {b}",
            latent_mask.dim(0)?
        )));
    };
    let masked_b = if masked_image_latents.dim(0)? == b {
        masked_image_latents.clone()
    } else if masked_image_latents.dim(0)? == 1 {
        let refs: Vec<&Tensor> = (0..b).map(|_| masked_image_latents).collect();
        Tensor::cat(ctx, &refs, 0)?.with_layout(Layout::Nchw)
    } else {
        return Err(strassen::Error::Config(format!(
            "9-ch inpaint masked_image_latents batch {} incompatible with scaled_latents batch {b}",
            masked_image_latents.dim(0)?
        )));
    };

    Ok(Tensor::cat(ctx, &[scaled_latents, &mask_b, &masked_b], 1)?.with_layout(Layout::Nchw))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use strassen::engine::Engine;
    use strassen::kernels::{QuantLane, SmArch};
    use strassen::v1::weights::WeightLoader;

    use super::*;
    use crate::{SdxlStepState, SdxlUnet, deterministic_f32_vec};

    #[test]
    fn feathered_mask_box_and_gaussian_are_monotone_in_unit_interval_and_preserve_mask() {
        let (w, h) = (96, 64);
        // Step mask: left region (x < 24) = 1.0 (redraw), right region (x >= 24) = 0.0 (keep).
        // With grow=16 + 3*fade=24, the feather reaches x = 23 + 40 = 63, so x >= 64 is exact 0.0.
        let mut step_mask = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..24 {
                step_mask[y * w + x] = 1.0;
            }
        }

        // 1. Default SDXL box feathering (`grow=16, fade=8, 3x box blur, max(mask, soft)`)
        let cfg = SdxlInpaintConfig::sdxl_default();
        let feathered = feather_inpaint_mask_f32(&step_mask, w, h, &cfg).unwrap();
        assert_eq!(feathered.len(), w * h);

        let mid_row = &feathered[32 * w..33 * w];
        // Strictly in [0, 1], preserves raw mask >= 1.0 on x < 24, monotonically non-increasing across x
        for (x, &v) in mid_row.iter().enumerate() {
            assert!((0.0..=1.0).contains(&v), "out of [0,1] at x={x}: {v}");
            if x < 24 {
                assert_eq!(v, 1.0, "raw mask must be preserved at x={x}");
            }
        }
        for x in 1..w {
            assert!(
                mid_row[x] <= mid_row[x - 1] + 1e-6,
                "box feather not monotonically non-increasing at x={x}: {} > {}",
                mid_row[x],
                mid_row[x - 1]
            );
        }
        // Must actually feather into the transition ring (intermediate values strictly in (0, 1))
        assert!(
            mid_row.iter().any(|&v| v > 0.05 && v < 0.95),
            "expected smooth feather transition values in (0.05, 0.95)"
        );
        // Far outside the grow+fade ring should reach 0.0
        assert!(mid_row[w - 1] < 1e-4, "far right edge should be ~0, got {}", mid_row[w - 1]);

        // 2. Gaussian feathering (`mask_blur = 3.0`)
        let g_cfg = SdxlInpaintConfig::with_gaussian_blur(3.0);
        let g_feathered = feather_inpaint_mask_f32(&step_mask, w, h, &g_cfg).unwrap();
        let g_row = &g_feathered[32 * w..33 * w];
        for (x, &v) in g_row.iter().enumerate() {
            assert!((0.0..=1.0).contains(&v));
            if x < 24 {
                assert_eq!(v, 1.0);
            }
        }
        for x in 1..w {
            assert!(
                g_row[x] <= g_row[x - 1] + 1e-6,
                "Gaussian feather not monotonically non-increasing at x={x}: {} > {}",
                g_row[x],
                g_row[x - 1]
            );
        }
        assert!(g_row.iter().any(|&v| v > 0.05 && v < 0.95));

        // 3. Constant masks stay constant (all 0 -> all 0, all 1 -> all 1)
        let zeros = vec![0.0_f32; 16 * 16];
        let ones = vec![1.0_f32; 16 * 16];
        assert!(feather_inpaint_mask_f32(&zeros, 16, 16, &cfg).unwrap().iter().all(|&v| v == 0.0));
        assert!(feather_inpaint_mask_f32(&ones, 16, 16, &cfg).unwrap().iter().all(|&v| (v - 1.0).abs() < 1e-6));
        assert!(feather_inpaint_mask_f32(&zeros, 16, 16, &g_cfg).unwrap().iter().all(|&v| v == 0.0));
        assert!(feather_inpaint_mask_f32(&ones, 16, 16, &g_cfg).unwrap().iter().all(|&v| (v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn mask_area_downsampling_and_padding_mask_crop_round_trip() {
        let (w, h) = (32, 32);
        let mut mask = vec![0.0_f32; w * h];
        // Fill top-left 16x16 quadrant with 1.0 -> latent 4x4 should have top-left 2x2 = 1.0, rest 0.0
        for y in 0..16 {
            for x in 0..16 {
                mask[y * w + x] = 1.0;
            }
        }
        let cfg = SdxlInpaintConfig {
            grow_px: 0,
            mask_blur: 0.0,
            kernel: MaskBlurKernel::BoxPasses { radius: 0, passes: 0 },
            preserve_original_mask: true,
            strength: 1.0,
            padding_mask_crop: Some(4),
        };
        let prepared = prepare_inpaint_masks(&mask, w, h, &cfg).unwrap();
        assert_eq!((prepared.lat_width, prepared.lat_height), (4, 4));
        for ly in 0..4 {
            for lx in 0..4 {
                let expected = if ly < 2 && lx < 2 { 1.0 } else { 0.0 };
                assert_eq!(prepared.latent_mask[ly * 4 + lx], expected);
            }
        }
        // Crop region: [0..16] + 4 pad = [0..20], snapped to multiple of 8 -> 24x24 at (0, 0)
        let crop = prepared.crop_region.unwrap();
        assert_eq!(crop, InpaintCropRegion { x: 0, y: 0, width: 24, height: 24 });

        // Crop and restore RGB round-trip
        let mut rgb = vec![0u8; w * h * 3];
        for (i, b) in rgb.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let patch = crop_rgb_u8(&rgb, w, h, crop).unwrap();
        assert_eq!(patch.len(), 24 * 24 * 3);
        let restored = restore_rgb_u8(&rgb, w, h, &patch, crop).unwrap();
        assert_eq!(restored, rgb);
    }

    #[test]
    fn latent_masked_step_blending_dpmpp_euler_and_tensor() {
        let (c, lh, lw) = (4, 2, 2);
        let hw = lh * lw;
        // 4 spatial positions: keep (0.0), redraw (1.0), half (0.5), quarter (0.25)
        let latent_mask = vec![0.0_f32, 1.0, 0.5, 0.25];
        let clean = vec![10.0_f32; c * hw];
        let noise = vec![2.0_f32; c * hw];
        let mut latents = vec![-6.0_f32; c * hw];

        // 1. Direct blend
        blend_inpaint_latents_f32(&mut latents, &clean, &latent_mask, c, lh, lw).unwrap();
        for ch in 0..c {
            assert!((latents[ch * hw] - 10.0).abs() < 1e-6);
            assert!((latents[ch * hw + 1] - (-6.0)).abs() < 1e-6);
            assert!((latents[ch * hw + 2] - 2.0).abs() < 1e-6);
            assert!((latents[ch * hw + 3] - 6.0).abs() < 1e-6);
        }

        // 2. DPM++ 2M Karras intermediate step vs final step
        let sched = DpmSolverMultistepScheduler::sdxl_dpmpp_2m_karras(10);
        let expected_noised = sched.add_noise(&clean, &noise, 1);
        let mut lat_mid = vec![4.0_f32; c * hw];
        inpaint_blend_dpmpp_step_f32(&sched, &clean, &noise, &latent_mask, 0, c, lh, lw, &mut lat_mid)
            .unwrap();
        assert!((lat_mid[0] - expected_noised[0]).abs() < 1e-5); // mask=0 -> noised clean
        assert!((lat_mid[1] - 4.0).abs() < 1e-5); // mask=1 -> generated latent
        assert!((lat_mid[2] - 0.5 * (4.0 + expected_noised[2])).abs() < 1e-5);

        let mut lat_final = vec![4.0_f32; c * hw];
        inpaint_blend_dpmpp_step_f32(&sched, &clean, &noise, &latent_mask, 9, c, lh, lw, &mut lat_final)
            .unwrap();
        assert!((lat_final[0] - 10.0).abs() < 1e-5); // final step restores unnoised clean
        assert!((lat_final[1] - 4.0).abs() < 1e-5);
        assert!((lat_final[2] - 7.0).abs() < 1e-5);

        // 3. Euler sigma blend
        let mut lat_euler = vec![4.0_f32; c * hw];
        inpaint_blend_euler_step_f32(&clean, &noise, 1.5, &latent_mask, c, lh, lw, &mut lat_euler)
            .unwrap();
        // reference = 10 + 1.5 * 2 = 13.0
        assert!((lat_euler[0] - 13.0).abs() < 1e-5);
        assert!((lat_euler[1] - 4.0).abs() < 1e-5);
        assert!((lat_euler[2] - 8.5).abs() < 1e-5);

        // 4. Tensor-level blend on CPU engine
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine, 64 * 1024).unwrap();
        ctx.begin_step();
        let mut t_lat = ctx
            .from_host_f32_as_bf16(&vec![4.0_f32; c * hw], [1, c, lh, lw])
            .unwrap();
        let t_ref = ctx
            .from_host_f32_as_bf16(&vec![10.0_f32; c * hw], [1, c, lh, lw])
            .unwrap();
        blend_inpaint_latents_tensor(&ctx, &mut t_lat, &t_ref, &latent_mask).unwrap();
        let blended = ctx.to_host_f32(&t_lat).unwrap();
        assert!((blended[0] - 10.0).abs() < 1e-2);
        assert!((blended[1] - 4.0).abs() < 1e-2);
        assert!((blended[2] - 7.0).abs() < 1e-2);
    }

    #[test]
    fn pixel_composite_exact_boundary_math_for_f32_chw_and_u8_rgb() {
        // 3x1 pixels with exact boundary masks: 0.0 (orig), 1.0 (gen), 0.5 (midpoint)
        let mask = [0.0_f32, 1.0, 0.5];
        let orig_rgb = [10u8, 20, 30, 40, 50, 60, 100, 200, 0];
        let gen_rgb = [210u8, 220, 230, 140, 150, 160, 200, 100, 200];

        let comp_u8 = composite_inpaint_rgb_u8(&gen_rgb, &orig_rgb, &mask, 3, 1).unwrap();
        assert_eq!(&comp_u8[0..3], &[10, 20, 30], "mask=0 must return exact orig");
        assert_eq!(&comp_u8[3..6], &[140, 150, 160], "mask=1 must return exact gen");
        assert_eq!(&comp_u8[6..9], &[150, 150, 100], "mask=0.5 must return exact midpoint");

        // CHW f32 in [-1, 1]
        let orig_chw = [-1.0_f32, 0.2, -0.5, 0.0, 0.4, 1.0, 0.8, -0.8, 0.0];
        let gen_chw = [1.0_f32, -0.6, 0.5, 0.5, -0.4, -1.0, -0.2, 0.8, 1.0];
        let comp_f32 = composite_inpaint_chw_f32(&gen_chw, &orig_chw, &mask, 3, 1).unwrap();
        for c in 0..3 {
            assert!((comp_f32[c * 3] - orig_chw[c * 3]).abs() < 1e-6);
            assert!((comp_f32[c * 3 + 1] - gen_chw[c * 3 + 1]).abs() < 1e-6);
            assert!(
                (comp_f32[c * 3 + 2] - 0.5 * (orig_chw[c * 3 + 2] + gen_chw[c * 3 + 2])).abs()
                    < 1e-6
            );
        }
    }

    #[test]
    fn unet_4ch_and_9ch_validation_and_9ch_cpu_forward() {
        assert_eq!(
            validate_inpaint_unet_channels(4, 4).unwrap(),
            SdxlInpaintUnetMode::Standard4Ch
        );
        assert_eq!(
            validate_inpaint_unet_channels(9, 4).unwrap(),
            SdxlInpaintUnetMode::Dedicated9Ch
        );
        assert!(matches!(
            validate_inpaint_unet_channels(5, 4).unwrap_err(),
            SdxlError::Config(_)
        ));
        assert!(matches!(
            validate_inpaint_unet_channels(8, 4).unwrap_err(),
            SdxlError::Config(_)
        ));
        assert!(matches!(
            validate_inpaint_unet_channels(9, 9).unwrap_err(),
            SdxlError::Config(_)
        ));

        // 9-channel host input packing with CFG batch=2 auto-broadcast
        let scaled = vec![1.0_f32; 2 * 4 * 2 * 2];
        let mask = vec![0.5_f32; 2 * 2];
        let masked_img = vec![-2.0_f32; 4 * 2 * 2];
        let packed = build_inpaint_9ch_unet_input_f32(&scaled, &mask, &masked_img, 2, 2, 2).unwrap();
        assert_eq!(packed.len(), 2 * 9 * 2 * 2);
        // Check channel layout for batch 1: [0..16]=1.0, [16..20]=0.5, [20..36]=-2.0
        let b1 = &packed[36..72];
        assert!(b1[0..16].iter().all(|&v| v == 1.0));
        assert!(b1[16..20].iter().all(|&v| v == 0.5));
        assert!(b1[20..36].iter().all(|&v| v == -2.0));

        // Live CPU E2E forward on a mini 9-channel SDXL inpainting UNet!
        let cfg_9ch = SdxlConfig {
            in_channels: 9,
            out_channels: 4,
            block_out_channels: [4, 8, 16],
            transformer_layers_per_block: [0, 1, 1],
            mid_block_transformer_layers: 1,
            head_dim: 4,
            cross_attention_dim: 8,
            time_embed_dim: 8,
            add_embed_in_dim: 20,
            addition_time_embed_dim: 2,
            layers_per_block: 2,
            norm_num_groups: 2,
        };
        assert_eq!(
            validate_inpaint_unet_config(&cfg_9ch).unwrap(),
            SdxlInpaintUnetMode::Dedicated9Ch
        );

        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 123);
        let mut unet = SdxlUnet::load(cfg_9ch.clone(), &loader).unwrap();
        let mut ctx = StepCtx::with_engine(engine, 256 * 1024).unwrap();
        let mut state = SdxlStepState::allocate(&ctx, &cfg_9ch, 2, 4, 4, 3).unwrap();
        assert_eq!(state.latent_x.shape(), &[1, 4, 4, 4]);
        ctx.upload_f32_as_bf16_into(&mut state.prompt_embeds, &deterministic_f32_vec(2, 2 * 3 * 8, 0.1))
            .unwrap();
        ctx.upload_f32_as_bf16_into(&mut state.add_emb_in, &deterministic_f32_vec(3, 2 * 20, 0.1))
            .unwrap();

        ctx.begin_step();
        let t_scaled = ctx
            .from_host_f32_as_bf16(&deterministic_f32_vec(4, 2 * 4 * 4 * 4, 0.5), [2, 4, 4, 4])
            .unwrap();
        let t_mask = ctx
            .from_host_f32_as_bf16(&[0.5_f32; 4 * 4], [1, 1, 4, 4])
            .unwrap();
        let t_masked_img = ctx
            .from_host_f32_as_bf16(&deterministic_f32_vec(5, 4 * 4 * 4, 0.25), [1, 4, 4, 4])
            .unwrap();
        let sample_9ch =
            build_inpaint_9ch_unet_input_tensor(&ctx, &t_scaled, &t_mask, &t_masked_img).unwrap();
        assert_eq!(sample_9ch.shape(), &[2, 9, 4, 4]);

        let noise_pred = unet.forward(&mut ctx, &mut state, None, &sample_9ch, 500.0).unwrap();
        assert_eq!(noise_pred.shape(), &[2, 4, 4, 4]);
        let pred_f32 = ctx.to_host_f32(&noise_pred).unwrap();
        assert!(pred_f32.iter().all(|v| v.is_finite()));
        assert!(pred_f32.iter().any(|&v| v.abs() > 1e-4));

        // Calling standard 4-ch `denoise_step` directly on a 9-ch UNet fails loudly with Config error
        assert!(
            unet.denoise_step(&mut ctx, &mut state, None, 500.0, 2.0, 1.0, 7.0)
                .is_err()
        );
    }

    #[test]
    fn overflow_and_adversarial_blur_sigma_hardening() {
        let mask = [1.0_f32, 0.0, 0.0, 0.0];

        // 1. Saturating dilation & box blur radii (`usize::MAX`) never overflow
        let dilated = dilate_mask_separable_f32(&mask, 2, 2, usize::MAX).unwrap();
        assert_eq!(dilated, vec![1.0_f32; 4]);

        let blurred = box_blur_mask_separable_f32(&mask, 2, 2, usize::MAX, 2).unwrap();
        for v in blurred {
            assert!((v - 0.25).abs() < 1e-6, "global box blur should yield mean 0.25, got {v}");
        }

        // 2. `compute_padding_mask_crop` saturates alignment multiplication & padding cleanly
        let crop = compute_padding_mask_crop(&mask, 2, 2, usize::MAX, usize::MAX)
            .unwrap()
            .unwrap();
        assert_eq!(crop, InpaintCropRegion { x: 0, y: 0, width: 2, height: 2 });
        let crop_hi_align = compute_padding_mask_crop(&mask, 2, 2, 0, usize::MAX - 1)
            .unwrap()
            .unwrap();
        assert_eq!(crop_hi_align, InpaintCropRegion { x: 0, y: 0, width: 2, height: 2 });

        // 3. Adversarial Gaussian sigma / mask_blur rejected cleanly with Config error (no OOM/overflow)
        for bad_sigma in [
            1e30_f32,
            SDXL_INPAINT_MAX_BLUR_SIGMA + 0.5,
            f32::INFINITY,
            f32::NAN,
            -1.0,
        ] {
            let err = gaussian_blur_mask_separable_f32(&mask, 2, 2, bad_sigma).unwrap_err();
            assert!(matches!(err, SdxlError::Config(_)), "expected Config error for sigma={bad_sigma}");

            let g_cfg = SdxlInpaintConfig::with_gaussian_blur(bad_sigma);
            assert!(matches!(g_cfg.validate().unwrap_err(), SdxlError::Config(_)));
            assert!(matches!(
                feather_inpaint_mask_f32(&mask, 2, 2, &g_cfg).unwrap_err(),
                SdxlError::Config(_)
            ));

            let fallback_cfg = SdxlInpaintConfig {
                mask_blur: bad_sigma,
                kernel: MaskBlurKernel::Gaussian { sigma: 0.0 },
                ..SdxlInpaintConfig::sdxl_default()
            };
            assert!(matches!(fallback_cfg.validate().unwrap_err(), SdxlError::Config(_)));
        }
    }
}
