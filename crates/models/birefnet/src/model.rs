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
        if x.ndim() != 4 {
            return Err(Error::Config(format!(
                "BiRefNet expects 4D NCHW input, got {:?}",
                x.shape()
            )));
        }
        let [b, _, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        self.inner.with_pinned(ctx, |m| {
            ctx.scoped_out([b, 1, h, w], DType::Bf16, |s, dst| {
                let x_bf16 = nn::to_dtype(s, x, DType::Bf16)?;
                let [x1, x2, x3, x4] = self.forward_enc_inner(m, s, &x_bf16)?;
                let x4 = m.squeeze_module.forward(s, x4)?;
                let logits = m.decoder.forward(s, &x_bf16, &x1, &x2, &x3, x4)?;
                nn::copy_into(s, &logits, dst)
            })
        })
    }

    /// Run full BiRefNet forward pass returning `sigmoid(logits)` alpha probabilities `[B, 1, H, W]`
    /// in `[0, 1]` (`DType::F32`, matching `packages/birefnet/birefnet/model.py`).
    pub fn forward_alpha(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        if x.ndim() != 4 {
            return Err(Error::Config(format!(
                "BiRefNet expects 4D NCHW input, got {:?}",
                x.shape()
            )));
        }
        let [b, _, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        ctx.scoped_out([b, 1, h, w], DType::F32, |s, dst| {
            let logits = self.forward_logits(s, x)?;
            let alpha = apply_sigmoid_f32(s, &logits)?;
            nn::copy_into(s, &alpha, dst)
        })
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

    /// Predict only the resized [`AlphaMatte`] for `image` without eagerly computing both
    /// `rgba_cutout` and `white_composite`.
    pub fn predict_alpha(&self, ctx: &StepCtx, image: &RgbImage) -> Result<AlphaMatte> {
        predict_alpha(self, ctx, image)
    }
}

// ============================================================================
// Image Buffers, Preprocessing & Alpha-Matte Compositing Pipeline
// (delegated to `strassen_media::{image, mask, resize}`)
// ============================================================================

#[inline]
fn media_err(err: strassen_media::MediaError) -> Error {
    Error::Config(err.to_string())
}

/// Packed RGB8 image buffer (`[H, W, 3]`), delegated to [`strassen_media::RgbImage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage(pub strassen_media::RgbImage);

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        strassen_media::RgbImage::new(width, height, data)
            .map(Self)
            .map_err(media_err)
    }

    /// Validate that `width > 0`, `height > 0`, and `data.len() == width * height * 3` without copying.
    pub fn validate(&self) -> Result<()> {
        self.0.validate().map_err(media_err)
    }
}

impl std::ops::Deref for RgbImage {
    type Target = strassen_media::RgbImage;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for RgbImage {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Packed RGBA8 image buffer (`[H, W, 4]`), delegated to [`strassen_media::RgbaImage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage(pub strassen_media::RgbaImage);

impl RgbaImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        strassen_media::RgbaImage::new(width, height, data)
            .map(Self)
            .map_err(media_err)
    }

    /// Validate that `width > 0`, `height > 0`, and `data.len() == width * height * 4` without copying.
    pub fn validate(&self) -> Result<()> {
        self.0.validate().map_err(media_err)
    }
}

impl std::ops::Deref for RgbaImage {
    type Target = strassen_media::RgbaImage;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for RgbaImage {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Predicted soft alpha matte in both `[0.0, 1.0]` `f32` and `[0, 255]` `u8` representations,
/// delegated to [`strassen_media::AlphaMatte`].
#[derive(Debug, Clone, PartialEq)]
pub struct AlphaMatte(pub strassen_media::AlphaMatte);

impl AlphaMatte {
    /// Construct a validated [`AlphaMatte`] from `[H * W]` `f32` probabilities (clamped to `[0, 1]`).
    pub fn from_f32(width: usize, height: usize, alpha_f32: Vec<f32>) -> Result<Self> {
        strassen_media::AlphaMatte::from_f32(width, height, alpha_f32)
            .map(Self)
            .map_err(media_err)
    }

    /// Validate that `width > 0`, `height > 0`, and both alpha planes have length `width * height`.
    pub fn validate(&self) -> Result<()> {
        self.0.validate().map_err(media_err)
    }
}

impl std::ops::Deref for AlphaMatte {
    type Target = strassen_media::AlphaMatte;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for AlphaMatte {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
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
    let rgb = strassen_media::resize::resize_bilinear_rgb8(
        &image.data,
        image.width,
        image.height,
        out_w,
        out_h,
        strassen_media::resize::RoundingMode::TiesToEven,
    )
    .map_err(media_err)?;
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
    let resized = resize_bilinear_rgb8(image, input_size, input_size)?;
    strassen_media::image::rgb8_to_nchw_imagenet(&resized.data, input_size, input_size, mean, std)
        .map_err(media_err)
}

/// Build an RGBA8 cutout combining `image`'s RGB pixels with `alpha.alpha_u8`.
pub fn composite_rgba_cutout(image: &RgbImage, alpha: &AlphaMatte) -> Result<RgbaImage> {
    strassen_media::mask::composite_rgba_cutout(&image.0, &alpha.0)
        .map(RgbaImage)
        .map_err(media_err)
}

/// Alpha-composite `image` over a solid `bg_rgb` color using `alpha.alpha_u8`
/// (`(fg * a + bg * (255 - a) + 127) / 255`, matching Pillow `Image.composite`).
pub fn composite_on_rgb(image: &RgbImage, alpha: &AlphaMatte, bg_rgb: [u8; 3]) -> Result<RgbImage> {
    strassen_media::mask::composite_on_rgb(&image.0, &alpha.0, bg_rgb)
        .map(RgbImage)
        .map_err(media_err)
}

/// Alpha-composite `image` onto a solid white (`[255, 255, 255]`) background
/// (`packages/birefnet/birefnet/__init__.py::white_background`).
pub fn composite_on_white(image: &RgbImage, alpha: &AlphaMatte) -> Result<RgbImage> {
    strassen_media::mask::composite_on_white(&image.0, &alpha.0)
        .map(RgbImage)
        .map_err(media_err)
}

/// Predict only the resized [`AlphaMatte`] for `image` via `run_alpha`.
pub fn predict_alpha_with_fn(
    image: &RgbImage,
    cfg: &BiRefNetConfig,
    run_alpha: impl FnOnce(&[f32], usize) -> Result<Vec<f32>>,
) -> Result<AlphaMatte> {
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
    AlphaMatte::from_f32(image.width, image.height, resized_alpha)
}

/// Predict only the resized [`AlphaMatte`] running [`BiRefNet`] on `ctx` (skipping redundant
/// `rgba_cutout` + `white_composite` materialization when the caller only needs one output mode).
pub fn predict_alpha(model: &BiRefNet, ctx: &StepCtx, image: &RgbImage) -> Result<AlphaMatte> {
    predict_alpha_with_fn(image, &model.config, |nchw, s| {
        ctx.scope(|sc| {
            let input = sc.from_host_f32_as_bf16(nchw, [1, 3, s, s])?;
            let alpha_t = model.forward_alpha(sc, &input)?;
            sc.to_host_f32(&alpha_t)
        })
    })
}

/// End-to-end background removal pipeline parameterized by an alpha-prediction callback
/// (`nchw [1, 3, S, S]` -> `alpha [S * S]` in `[0, 1]`).
pub fn remove_background_with_fn(
    image: &RgbImage,
    cfg: &BiRefNetConfig,
    run_alpha: impl FnOnce(&[f32], usize) -> Result<Vec<f32>>,
) -> Result<BackgroundRemovalOutput> {
    let alpha = predict_alpha_with_fn(image, cfg, run_alpha)?;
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
        ctx.scope(|sc| {
            let input = sc.from_host_f32_as_bf16(nchw, [1, 3, s, s])?;
            let alpha_t = model.forward_alpha(sc, &input)?;
            sc.to_host_f32(&alpha_t)
        })
    })
}
