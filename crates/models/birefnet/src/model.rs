//! Complete BiRefNet model (`Swin-L` + `SqueezeModule` + `BiRefNetDecoder`) and
//! `remove_background` preprocessing / alpha-matte / RGBA cutout / white-composite pipeline.
//!
//! Matches `packages/birefnet/birefnet/model.py` (`BackgroundRemovalModel.mask`) and
//! `packages/birefnet/birefnet/__init__.py` (`white_background`, `remove_background`).

use strassen::v1::ctx::StepCtx;
use strassen::v1::nn;
use strassen::v1::tensor::{DType, Tensor};
use strassen::v1::weights::{PinnedModule, WeightLoader};
use strassen::{Error, Result};

use crate::config::{BiRefNetConfig, MulScaleInput, SqueezeBlock};
use crate::decoder::{BasicDecBlk, BiRefNetDecoder};
use crate::deform_conv::AsppDeformable;
use crate::swin::{
    SwinTransformer, add_tensors_f32, apply_sigmoid_f32, bilinear_interpolate_nchw,
    bilinear_interpolate_planes_f32,
};

// ============================================================================
// Squeeze Module & BiRefNet Top-Level Graph
// ============================================================================

/// Encoder-to-decoder squeeze module (`self.squeeze_module` sequential container).
#[derive(Debug, Clone)]
pub enum SqueezeModule {
    None,
    BasicDecBlks(Vec<BasicDecBlk>),
    AsppDeformables(Vec<AsppDeformable>),
}

impl SqueezeModule {
    pub fn from_loader(wl: &WeightLoader, cfg: &BiRefNetConfig) -> Result<Self> {
        let ch = cfg.lateral_channels()?;
        let in_ch = cfg.squeeze_in_channels()?;
        let out_ch = ch[0];
        match cfg.squeeze_block {
            SqueezeBlock::None => Ok(Self::None),
            SqueezeBlock::BasicDecBlk(count) => {
                let mut blocks = Vec::with_capacity(count);
                for idx in 0..count {
                    let blk_in = if idx == 0 { in_ch } else { out_ch };
                    blocks.push(BasicDecBlk::from_loader(
                        &wl.pp(idx.to_string()),
                        blk_in,
                        out_ch,
                        cfg,
                    )?);
                }
                Ok(Self::BasicDecBlks(blocks))
            }
            SqueezeBlock::AsppDeformable(count) => {
                let mut blocks = Vec::with_capacity(count);
                for idx in 0..count {
                    let blk_in = if idx == 0 { in_ch } else { out_ch };
                    blocks.push(AsppDeformable::from_loader(
                        &wl.pp(idx.to_string()),
                        blk_in,
                        out_ch,
                        cfg.aspp_mid_channels,
                        &cfg.aspp_parallel_block_sizes,
                        cfg.use_batch_norm,
                    )?);
                }
                Ok(Self::AsppDeformables(blocks))
            }
        }
    }

    pub fn forward(&self, ctx: &StepCtx, mut x: Tensor) -> Result<Tensor> {
        match self {
            Self::None => Ok(x),
            Self::BasicDecBlks(blocks) => {
                for blk in blocks {
                    x = blk.forward(ctx, &x)?;
                }
                Ok(x)
            }
            Self::AsppDeformables(blocks) => {
                for blk in blocks {
                    x = blk.forward(ctx, &x)?;
                }
                Ok(x)
            }
        }
    }
}

#[derive(Debug, Clone)]
struct BiRefNetInner {
    bb: SwinTransformer,
    squeeze_module: SqueezeModule,
    decoder: BiRefNetDecoder,
}

/// Complete eval-mode BiRefNet architecture (`bb` + `squeeze_module` + `decoder`).
#[derive(Debug, Clone)]
pub struct BiRefNet {
    pub config: BiRefNetConfig,
    inner: PinnedModule<Box<BiRefNetInner>>,
}

impl BiRefNet {
    /// Load all eval-mode weights from a `strassen::v1::weights::WeightLoader`.
    pub fn from_loader(wl: &WeightLoader, config: BiRefNetConfig) -> Result<Self> {
        config.validate()?;
        let inner = wl.pinned_group("birefnet", |g| {
            let bb = SwinTransformer::from_loader(&g.pp("bb"), &config)?;
            let squeeze_module = SqueezeModule::from_loader(&g.pp("squeeze_module"), &config)?;
            let decoder = BiRefNetDecoder::from_loader(&g.pp("decoder"), &config)?;
            Ok(Box::new(BiRefNetInner {
                bb,
                squeeze_module,
                decoder,
            }))
        })?;
        Ok(Self { config, inner })
    }

    fn forward_enc_inner(
        &self,
        m: &BiRefNetInner,
        ctx: &StepCtx,
        x: &Tensor,
    ) -> Result<[Tensor; 4]> {
        if x.ndim() != 4 {
            return Err(Error::Config(format!(
                "BiRefNet expects 4D NCHW input, got {:?}",
                x.shape()
            )));
        }
        let [_b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        if c != self.config.in_channels {
            return Err(Error::Config(format!(
                "BiRefNet input channels {c} != configured {}",
                self.config.in_channels
            )));
        }
        let min_div = self.config.patch_size * 8;
        if h == 0 || w == 0 || !h.is_multiple_of(min_div) || !w.is_multiple_of(min_div) {
            return Err(Error::Config(format!(
                "BiRefNet spatial size ({h}, {w}) must be positive multiples of {min_div}"
            )));
        }

        let x_bf16 = nn::to_dtype(ctx, x, DType::Bf16)?;
        let [mut x1, mut x2, mut x3, mut x4] = m.bb.forward(ctx, &x_bf16)?;

        match self.config.mul_scl_ipt {
            MulScaleInput::None => {}
            MulScaleInput::Cat => {
                let x_half = bilinear_interpolate_nchw(ctx, &x_bf16, h / 2, w / 2, true)?;
                let [x1_, x2_, x3_, x4_] = m.bb.forward(ctx, &x_half)?;
                let u1 = bilinear_interpolate_nchw(ctx, &x1_, x1.dim(2)?, x1.dim(3)?, true)?;
                let u2 = bilinear_interpolate_nchw(ctx, &x2_, x2.dim(2)?, x2.dim(3)?, true)?;
                let u3 = bilinear_interpolate_nchw(ctx, &x3_, x3.dim(2)?, x3.dim(3)?, true)?;
                let u4 = bilinear_interpolate_nchw(ctx, &x4_, x4.dim(2)?, x4.dim(3)?, true)?;
                x1 = nn::cat(ctx, &[&x1, &u1], 1)?;
                x2 = nn::cat(ctx, &[&x2, &u2], 1)?;
                x3 = nn::cat(ctx, &[&x3, &u3], 1)?;
                x4 = nn::cat(ctx, &[&x4, &u4], 1)?;
            }
            MulScaleInput::Add => {
                let x_half = bilinear_interpolate_nchw(ctx, &x_bf16, h / 2, w / 2, true)?;
                let [x1_, x2_, x3_, x4_] = m.bb.forward(ctx, &x_half)?;
                let u1 = bilinear_interpolate_nchw(ctx, &x1_, x1.dim(2)?, x1.dim(3)?, true)?;
                let u2 = bilinear_interpolate_nchw(ctx, &x2_, x2.dim(2)?, x2.dim(3)?, true)?;
                let u3 = bilinear_interpolate_nchw(ctx, &x3_, x3.dim(2)?, x3.dim(3)?, true)?;
                let u4 = bilinear_interpolate_nchw(ctx, &x4_, x4.dim(2)?, x4.dim(3)?, true)?;
                x1 = add_tensors_f32(ctx, &x1, &u1)?;
                x2 = add_tensors_f32(ctx, &x2, &u2)?;
                x3 = add_tensors_f32(ctx, &x3, &u3)?;
                x4 = add_tensors_f32(ctx, &x4, &u4)?;
            }
        }

        if self.config.cxt_num > 0 {
            let h4 = x4.dim(2)?;
            let w4 = x4.dim(3)?;
            let skip_sources = [&x1, &x2, &x3];
            let start = 3 - self.config.cxt_num;
            let mut parts = Vec::with_capacity(self.config.cxt_num + 1);
            for src in &skip_sources[start..] {
                parts.push(bilinear_interpolate_nchw(ctx, src, h4, w4, true)?);
            }
            parts.push(x4);
            let refs: Vec<&Tensor> = parts.iter().collect();
            x4 = nn::cat(ctx, &refs, 1)?;
        }

        Ok([x1, x2, x3, x4])
    }

    /// Run Swin backbone + optional `mul_scl_ipt` (`0.5×` multi-scale pass) + `cxt` fusion.
    pub fn forward_enc(&self, ctx: &StepCtx, x: &Tensor) -> Result<[Tensor; 4]> {
        self.inner
            .with_pinned(ctx, |m| self.forward_enc_inner(m, ctx, x))
    }

    /// Run full BiRefNet forward pass returning raw mask logits `[B, 1, H, W]` (`DType::Bf16`).
    pub fn forward_logits(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        self.inner.with_pinned(ctx, |m| {
            let x_bf16 = nn::to_dtype(ctx, x, DType::Bf16)?;
            let [x1, x2, x3, x4] = self.forward_enc_inner(m, ctx, &x_bf16)?;
            let x4 = m.squeeze_module.forward(ctx, x4)?;
            m.decoder.forward(ctx, &x_bf16, &x1, &x2, &x3, x4)
        })
    }

    /// Run full BiRefNet forward pass returning `sigmoid(logits)` alpha probabilities `[B, 1, H, W]`
    /// in `[0, 1]` (`DType::F32`, matching `packages/birefnet/birefnet/model.py`).
    pub fn forward_alpha(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let logits = self.forward_logits(ctx, x)?;
        apply_sigmoid_f32(ctx, &logits)
    }

    /// Predict an [`AlphaMatte`] resized back to `image`'s original `(width, height)`.
    pub fn predict_alpha_matte(&self, ctx: &StepCtx, image: &RgbImage) -> Result<AlphaMatte> {
        let out = remove_background(self, ctx, image)?;
        Ok(out.alpha)
    }

    /// Run the full `remove_background` pipeline on an [`RgbImage`].
    pub fn remove_background(
        &self,
        ctx: &StepCtx,
        image: &RgbImage,
    ) -> Result<BackgroundRemovalOutput> {
        remove_background(self, ctx, image)
    }
}

// ============================================================================
// Image Buffers, Preprocessing & Alpha-Matte Compositing Pipeline
// ============================================================================

/// Packed RGB8 image buffer (`[H, W, 3]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        let img = Self {
            width,
            height,
            data,
        };
        img.validate()?;
        Ok(img)
    }

    /// Validate that `width > 0`, `height > 0`, and `data.len() == width * height * 3` without copying.
    pub fn validate(&self) -> Result<()> {
        let expected = self
            .width
            .checked_mul(self.height)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| Error::Config("RgbImage dimension overflow".into()))?;
        if self.width == 0 || self.height == 0 || self.data.len() != expected {
            return Err(Error::Config(format!(
                "RgbImage invalid buffer: len={} for {}x{}x3",
                self.data.len(),
                self.width,
                self.height
            )));
        }
        Ok(())
    }
}

/// Packed RGBA8 image buffer (`[H, W, 4]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbaImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        let img = Self {
            width,
            height,
            data,
        };
        img.validate()?;
        Ok(img)
    }

    /// Validate that `width > 0`, `height > 0`, and `data.len() == width * height * 4` without copying.
    pub fn validate(&self) -> Result<()> {
        let expected = self
            .width
            .checked_mul(self.height)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| Error::Config("RgbaImage dimension overflow".into()))?;
        if self.width == 0 || self.height == 0 || self.data.len() != expected {
            return Err(Error::Config(format!(
                "RgbaImage invalid buffer: len={} for {}x{}x4",
                self.data.len(),
                self.width,
                self.height
            )));
        }
        Ok(())
    }
}

/// Predicted soft alpha matte in both `[0.0, 1.0]` `f32` and `[0, 255]` `u8` representations.
#[derive(Debug, Clone, PartialEq)]
pub struct AlphaMatte {
    pub width: usize,
    pub height: usize,
    pub alpha_f32: Vec<f32>,
    pub alpha_u8: Vec<u8>,
}

impl AlphaMatte {
    /// Construct a validated [`AlphaMatte`] from `[H * W]` `f32` probabilities (clamped to `[0, 1]`).
    pub fn from_f32(width: usize, height: usize, alpha_f32: Vec<f32>) -> Result<Self> {
        let pixels = width
            .checked_mul(height)
            .ok_or_else(|| Error::Config("AlphaMatte dimension overflow".into()))?;
        if width == 0 || height == 0 || alpha_f32.len() != pixels {
            return Err(Error::Config(format!(
                "AlphaMatte invalid length {} for {width}x{height}",
                alpha_f32.len()
            )));
        }
        let mut clamped_f32 = Vec::with_capacity(pixels);
        let mut alpha_u8 = Vec::with_capacity(pixels);
        for v in alpha_f32 {
            let c = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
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
            .ok_or_else(|| Error::Config("AlphaMatte dimension overflow".into()))?;
        if self.width == 0
            || self.height == 0
            || self.alpha_f32.len() != pixels
            || self.alpha_u8.len() != pixels
        {
            return Err(Error::Config(format!(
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

/// Complete output of [`remove_background`] / [`remove_background_with_fn`].
///
/// Mirrors `packages/birefnet`: soft alpha matte `[H, W]`, transparent RGBA cutout, and
/// white-background RGB composite (`white_background`, ready for WebP/PNG encoding).
#[derive(Debug, Clone, PartialEq)]
pub struct BackgroundRemovalOutput {
    pub alpha: AlphaMatte,
    pub rgba_cutout: RgbaImage,
    pub white_composite: RgbImage,
}

/// Bilinear resize of a single-channel `[in_h, in_w]` `f32` plane (`align_corners = false`,
/// matching Pillow `Image.Resampling.BILINEAR`).
pub fn resize_bilinear_plane(
    plane: &[f32],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
) -> Result<Vec<f32>> {
    bilinear_interpolate_planes_f32(plane, 1, in_h, in_w, out_h, out_w, false)
}

/// Bilinear resize of a packed [`RgbImage`] (`align_corners = false`, matching `torchvision.transforms.Resize`).
pub fn resize_bilinear_rgb8(image: &RgbImage, out_w: usize, out_h: usize) -> Result<RgbImage> {
    image.validate()?;
    if out_w == 0 || out_h == 0 {
        return Err(Error::Config(format!(
            "resize_bilinear_rgb8 requires positive output dimensions, got {out_w}x{out_h}"
        )));
    }
    if image.width == out_w && image.height == out_h {
        return Ok(image.clone());
    }
    let pixels = image.width * image.height;
    let expected = pixels * 3;

    let mut planar = vec![0.0f32; expected];
    let (r_p, rest) = planar.split_at_mut(pixels);
    let (g_p, b_p) = rest.split_at_mut(pixels);
    for (i, px) in image.data.as_chunks::<3>().0.iter().enumerate() {
        r_p[i] = f32::from(px[0]);
        g_p[i] = f32::from(px[1]);
        b_p[i] = f32::from(px[2]);
    }

    let resized =
        bilinear_interpolate_planes_f32(&planar, 3, image.height, image.width, out_h, out_w, false)?;
    let out_pixels = out_w
        .checked_mul(out_h)
        .ok_or_else(|| Error::Config("resize_bilinear_rgb8 output pixels overflow".into()))?;
    let out_bytes = out_pixels
        .checked_mul(3)
        .ok_or_else(|| Error::Config("resize_bilinear_rgb8 output bytes overflow".into()))?;
    let mut rgb = vec![0u8; out_bytes];
    let rr = &resized[0..out_pixels];
    let rg = &resized[out_pixels..2 * out_pixels];
    let rb = &resized[2 * out_pixels..3 * out_pixels];
    for i in 0..out_pixels {
        rgb[3 * i] = rr[i].clamp(0.0, 255.0).round_ties_even() as u8;
        rgb[3 * i + 1] = rg[i].clamp(0.0, 255.0).round_ties_even() as u8;
        rgb[3 * i + 2] = rb[i].clamp(0.0, 255.0).round_ties_even() as u8;
    }
    RgbImage::new(out_w, out_h, rgb)
}

/// Resize an [`RgbImage`] to `(input_size, input_size)`, scale to `[0, 1]`, and ImageNet-normalize
/// into NCHW `[1, 3, input_size, input_size]` `f32` (`packages/birefnet/birefnet/model.py`).
pub fn preprocess_rgb_imagenet(
    image: &RgbImage,
    input_size: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<Vec<f32>> {
    if input_size == 0 {
        return Err(Error::Config(
            "preprocess_rgb_imagenet input_size must be >= 1".into(),
        ));
    }
    for (c, (&m, &s)) in mean.iter().zip(std.iter()).enumerate() {
        if !m.is_finite() || !s.is_finite() || s <= 0.0 {
            return Err(Error::Config(format!(
                "preprocess_rgb_imagenet invalid mean/std at channel {c}: mean={m}, std={s}"
            )));
        }
    }
    let resized = resize_bilinear_rgb8(image, input_size, input_size)?;
    let pixels = input_size
        .checked_mul(input_size)
        .ok_or_else(|| Error::Config("preprocess_rgb_imagenet pixel count overflow".into()))?;
    let total = pixels
        .checked_mul(3)
        .ok_or_else(|| Error::Config("preprocess_rgb_imagenet element count overflow".into()))?;
    let mut nchw = vec![0.0f32; total];
    let inv255 = 1.0f64 / 255.0f64;
    let (r_p, rest) = nchw.split_at_mut(pixels);
    let (g_p, b_p) = rest.split_at_mut(pixels);

    for (i, px) in resized.data.as_chunks::<3>().0.iter().enumerate() {
        r_p[i] = ((f64::from(px[0]) * inv255 - f64::from(mean[0])) / f64::from(std[0])) as f32;
        g_p[i] = ((f64::from(px[1]) * inv255 - f64::from(mean[1])) / f64::from(std[1])) as f32;
        b_p[i] = ((f64::from(px[2]) * inv255 - f64::from(mean[2])) / f64::from(std[2])) as f32;
    }
    Ok(nchw)
}

/// Build an RGBA8 cutout combining `image`'s RGB pixels with `alpha.alpha_u8`.
pub fn composite_rgba_cutout(image: &RgbImage, alpha: &AlphaMatte) -> Result<RgbaImage> {
    image.validate()?;
    alpha.validate()?;
    if image.width != alpha.width || image.height != alpha.height {
        return Err(Error::Config(format!(
            "composite_rgba_cutout dimension mismatch: image {}x{} vs alpha {}x{}",
            image.width, image.height, alpha.width, alpha.height
        )));
    }
    let pixels = image.width * image.height;
    let out_bytes = pixels
        .checked_mul(4)
        .ok_or_else(|| Error::Config("composite_rgba_cutout output bytes overflow".into()))?;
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
        return Err(Error::Config(format!(
            "composite_on_rgb dimension mismatch: image {}x{} vs alpha {}x{}",
            image.width, image.height, alpha.width, alpha.height
        )));
    }
    let pixels = image.width * image.height;
    let out_bytes = pixels
        .checked_mul(3)
        .ok_or_else(|| Error::Config("composite_on_rgb output bytes overflow".into()))?;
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

/// Alpha-composite `image` onto a solid white (`[255, 255, 255]`) background
/// (`packages/birefnet/birefnet/__init__.py::white_background`).
pub fn composite_on_white(image: &RgbImage, alpha: &AlphaMatte) -> Result<RgbImage> {
    composite_on_rgb(image, alpha, [255, 255, 255])
}

/// End-to-end background removal pipeline parameterized by an alpha-prediction callback
/// (`nchw [1, 3, S, S]` -> `alpha [S * S]` in `[0, 1]`).
pub fn remove_background_with_fn(
    image: &RgbImage,
    cfg: &BiRefNetConfig,
    run_alpha: impl FnOnce(&[f32], usize) -> Result<Vec<f32>>,
) -> Result<BackgroundRemovalOutput> {
    cfg.validate()?;
    if cfg.in_channels != 3 {
        return Err(Error::Config(format!(
            "remove_background requires cfg.in_channels == 3 for RGB input, got {}",
            cfg.in_channels
        )));
    }
    image.validate()?;
    let s = cfg.input_size;
    let nchw = preprocess_rgb_imagenet(image, s, cfg.imagenet_mean, cfg.imagenet_std)?;
    let raw_alpha = run_alpha(&nchw, s)?;
    let expected = s
        .checked_mul(s)
        .ok_or_else(|| Error::Config("remove_background alpha size overflow".into()))?;
    if raw_alpha.len() != expected {
        return Err(Error::Config(format!(
            "remove_background callback returned {} values, expected {expected} ({s}x{s})",
            raw_alpha.len()
        )));
    }
    let resized_alpha = resize_bilinear_plane(&raw_alpha, s, s, image.width, image.height)?;
    let alpha = AlphaMatte::from_f32(image.width, image.height, resized_alpha)?;
    let rgba_cutout = composite_rgba_cutout(image, &alpha)?;
    let white_composite = composite_on_white(image, &alpha)?;
    Ok(BackgroundRemovalOutput {
        alpha,
        rgba_cutout,
        white_composite,
    })
}

/// High-level `remove_background` pipeline running [`BiRefNet`] on `ctx`.
pub fn remove_background(
    model: &BiRefNet,
    ctx: &StepCtx,
    image: &RgbImage,
) -> Result<BackgroundRemovalOutput> {
    remove_background_with_fn(image, &model.config, |nchw, s| {
        let input = ctx.from_host_f32_as_bf16(nchw, [1, 3, s, s])?;
        let alpha_t = model.forward_alpha(ctx, &input)?;
        ctx.to_host_f32(&alpha_t)
    })
}
