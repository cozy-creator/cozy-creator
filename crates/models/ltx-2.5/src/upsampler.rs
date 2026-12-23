//! LTX-2.5 72-tensor 2× Spatial Latent Upsampler (`LTX2LatentUpsamplerModel`) built cleanly on
//! `strassen::v1` (`#![forbid(unsafe_code)]`).
//!
//! Architecture (exact 72/72 bijection with `crates/tensorfs-tools/families/ltx-2-5.json` and Diffusers
//! 0.43 `LTX2LatentUpsamplerModel` + `LTX2LatentUpsamplePipeline`):
//! - `initial_conv [1024, 128, 3, 3, 3]` (symmetric `pad=1`) -> `initial_norm` (`GroupNorm(32)`)
//!   -> `SiLU`.
//! - `4 × res_blocks`: `conv1(3×3×3, pad=1) -> GroupNorm(32) -> SiLU -> conv2(3×3×3, pad=1) ->
//!   GroupNorm(32) -> (+ residual) -> SiLU` (note: post-residual `SiLU` per Diffusers `ResBlock`).
//! - Per-frame 2× spatial upsample: `[B, C, F, H, W] -> [B*F, C, H, W]` ->
//!   `upsampler.0` (`Conv2d [4096, 1024, 3, 3], pad=1`) -> 2×2 `PixelShuffle` (rank-6 permute
//!   `<= MAX_NDIM = 6` -> `[B*F, 1024, 2H, 2W]`) -> `[B, 1024, F, 2H, 2W]`.
//! - `4 × post_upsample_res_blocks` -> `final_conv [128, 1024, 3, 3, 3]`.
//! - Operates on **denormalized** latents (`latents_normalized = false` per Diffusers
//!   `LTX2LatentUpsamplePipeline` and `packages/ltx-2.5/ltx_2_5/model.py`); optionally denormalizes
//!   via [`AutoencoderKLLTX2Video::denormalize_latents`] when `latents_normalized = true`.

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{
    Conv2d, Conv2dConfig, Conv3d, Conv3dConfig, GroupNorm, add_in_place, contiguous, copy_into,
    silu,
};
use strassen::tensor::{Layout, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightManifest};
use tensorfs::format::Component;

use crate::video_vae::AutoencoderKLLTX2Video;
use crate::{Ltx25Error, Ltx25ExpectedTensor, Result};

pub const LTX25_LATENT_UPSAMPLER_TENSOR_COUNT: usize = 72;
pub const LTX25_LATENT_UPSAMPLER_GROUP_NORM_GROUPS: usize = 32;
pub const LTX25_LATENT_UPSAMPLER_GROUP_NORM_EPS: f32 = 1e-5;

// ============================================================================
// Configuration & Component Inspection
// ============================================================================

/// Configuration for LTX-2.5 72-tensor `LTX2LatentUpsamplerModel`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ltx25LatentUpsamplerConfig {
    pub in_channels: usize,
    pub mid_channels: usize,
    pub num_blocks_per_stage: usize,
    pub group_norm_groups: usize,
    pub group_norm_eps: f32,
    pub spatial_upscale_factor: usize,
}

impl Ltx25LatentUpsamplerConfig {
    /// Canonical LTX-2.5 72-tensor `LTX2LatentUpsamplerModel` configuration (exact 72/72
    /// bijection with `crates/tensorfs-tools/families/ltx-2-5.json`).
    pub fn ltx25() -> Self {
        Self {
            in_channels: 128,
            mid_channels: 1024,
            num_blocks_per_stage: 4,
            group_norm_groups: LTX25_LATENT_UPSAMPLER_GROUP_NORM_GROUPS,
            group_norm_eps: LTX25_LATENT_UPSAMPLER_GROUP_NORM_EPS,
            spatial_upscale_factor: 2,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0
            || self.mid_channels == 0
            || self.group_norm_groups == 0
            || self.spatial_upscale_factor == 0
        {
            return Err(Ltx25Error::Config(
                "LTX2LatentUpsamplerModel channels, groups, and upscale factor must be > 0".into(),
            ));
        }
        if !self.mid_channels.is_multiple_of(self.group_norm_groups) {
            return Err(Ltx25Error::Config(format!(
                "LTX2LatentUpsamplerModel mid_channels ({}) must be divisible by group_norm_groups ({})",
                self.mid_channels, self.group_norm_groups
            )));
        }
        if !self.group_norm_eps.is_finite() || self.group_norm_eps <= 0.0 {
            return Err(Ltx25Error::Config(format!(
                "group_norm_eps ({}) must be finite and positive",
                self.group_norm_eps
            )));
        }
        Ok(())
    }

    /// Infer configuration from a `tensorfs` `latent_upsampler` [`Component`].
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::ltx25();
        let json: serde_json::Value = component
            .config_as()
            .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        let get_usize = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as usize);
        let get_bool = |k: &str| json.get(k).and_then(serde_json::Value::as_bool);

        // Reject unsupported Diffusers modes loudly rather than silently ignoring them.
        if let Some(dims) = get_usize("dims")
            && dims != 3
        {
            return Err(Ltx25Error::Config(format!(
                "LTX2LatentUpsamplerModel dims={dims} is not supported (expected dims=3)"
            )));
        }
        if get_bool("temporal_upsample") == Some(true) {
            return Err(Ltx25Error::Config(
                "LTX2LatentUpsamplerModel temporal_upsample=true is not supported on LTX-2.5 72-tensor spatial upsampler"
                    .into(),
            ));
        }
        if get_bool("spatial_upsample") == Some(false) {
            return Err(Ltx25Error::Config(
                "LTX2LatentUpsamplerModel spatial_upsample=false is not supported".into(),
            ));
        }
        if get_bool("use_rational_resampler") == Some(true) {
            return Err(Ltx25Error::Config(
                "LTX2LatentUpsamplerModel use_rational_resampler=true is not supported on LTX-2.5 72-tensor upsampler"
                    .into(),
            ));
        }

        let mut max_pre_blk: Option<usize> = None;
        let mut max_post_blk: Option<usize> = None;
        for t in &component.tensors {
            let key = strassen::weights::canonical_component_tensor_key(component, &t.key);
            let key = key.as_ref();
            if key == "initial_conv.weight" && t.shape.len() == 5 {
                cfg.mid_channels = t.shape[0] as usize;
                cfg.in_channels = t.shape[1] as usize;
            } else if key == "upsampler.0.weight" && t.shape.len() == 4 {
                let out_c = t.shape[0] as usize;
                let in_c = t.shape[1] as usize;
                if in_c > 0 && out_c.is_multiple_of(in_c) {
                    let r2 = out_c / in_c;
                    let r = (r2 as f64).sqrt().round() as usize;
                    if r * r == r2 && r > 0 {
                        cfg.spatial_upscale_factor = r;
                    }
                }
            } else if let Some(rest) = key.strip_prefix("res_blocks.") {
                if let Some((idx_s, _)) = rest.split_once('.')
                    && let Ok(idx) = idx_s.parse::<usize>()
                {
                    max_pre_blk = Some(max_pre_blk.map_or(idx, |m| m.max(idx)));
                }
            } else if let Some(rest) = key.strip_prefix("post_upsample_res_blocks.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                max_post_blk = Some(max_post_blk.map_or(idx, |m| m.max(idx)));
            }
        }
        if let (Some(a), Some(b)) = (max_pre_blk, max_post_blk)
            && a == b
        {
            cfg.num_blocks_per_stage = a + 1;
        }

        if let Some(v) = get_usize("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = get_usize("mid_channels") {
            cfg.mid_channels = v;
        }
        if let Some(v) = get_usize("num_blocks_per_stage") {
            cfg.num_blocks_per_stage = v;
        }
        if let Some(v) = get_usize("group_norm_groups") {
            cfg.group_norm_groups = v;
        }

        cfg.validate()?;
        Ok(cfg)
    }

    /// Dry-run declarative manifest produced by [`LTX2LatentUpsamplerModel::load`].
    pub fn manifest(&self) -> Result<WeightManifest> {
        let loader = WeightLoader::manifest();
        let model = LTX2LatentUpsamplerModel::load(self.clone(), &loader)?;
        Ok(model.manifest)
    }

    /// Expected tensor table derived directly from the single-source-of-truth [`WeightManifest`].
    pub fn expected_tensors(&self) -> Result<Vec<Ltx25ExpectedTensor>> {
        let manifest = self.manifest()?;
        Ok(manifest
            .weights
            .iter()
            .map(|w| Ltx25ExpectedTensor {
                key: w.key.clone(),
                shape: w.shape.to_u64_vec(),
                quantizable: w.quantizable,
                optional: w.optional,
            })
            .collect())
    }
}

/// Returns `true` if `component` looks like an LTX-2.5 `LTX2LatentUpsamplerModel` component.
pub fn looks_like_ltx25_latent_upsampler_component(component: &Component) -> bool {
    let has = |k: &str| {
        component
            .tensors
            .iter()
            .any(|t| strassen::weights::canonical_component_tensor_key(component, &t.key) == k)
    };
    has("initial_conv.weight")
        && has("initial_norm.weight")
        && has("upsampler.0.weight")
        && has("final_conv.weight")
}

// ============================================================================
// Pure Rank-6 2D PixelShuffle / PixelUnshuffle (Native CPU + CUDA)
// ============================================================================

/// 2D PixelShuffle matching PyTorch `nn.PixelShuffle` and Diffusers `PixelShuffleND(dims=2)`:
/// `[N, C * r_h * r_w, H, W] -> [N, C, H * r_h, W * r_w]`.
///
/// Uses a single rank-6 permute (`[0, 1, 4, 2, 5, 3]`, `<= MAX_NDIM = 6`) so both CPU and CUDA
/// `copy_strided` execute natively without host transfers.
pub fn pixel_shuffle_2d(
    ctx: &StepCtx,
    x: &Tensor,
    upscale_factors: (usize, usize),
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 4 {
        return Err(Ltx25Error::Config(format!(
            "pixel_shuffle_2d expects 4D [N, C, H, W], got {:?}",
            x.shape()
        )));
    }
    let (rh, rw) = upscale_factors;
    if rh == 0 || rw == 0 {
        return Err(Ltx25Error::Config(
            "pixel_shuffle_2d upscale factors must be > 0".into(),
        ));
    }
    let (n, c_in, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    let factor = rh * rw;
    if !c_in.is_multiple_of(factor) {
        return Err(Ltx25Error::Grid(format!(
            "pixel_shuffle_2d channels ({c_in}) not divisible by r_h*r_w ({factor})"
        )));
    }
    if rh == 1 && rw == 1 {
        return Ok(contiguous(ctx, x)?);
    }
    let c = c_in / factor;
    Ok(ctx.scoped_out([n, c, h * rh, w * rw], x.dtype(), |s, out| {
        let xc = contiguous(s, x)?;
        let shuffled = xc
            .view([n, c, rh, rw, h, w])?
            .permute(&[0, 1, 4, 2, 5, 3])?
            .contiguous(s)?
            .view([n, c, h * rh, w * rw])?;
        copy_into(s, &shuffled, out)
    })?)
}

/// Exact bit-for-bit inverse of [`pixel_shuffle_2d`]:
/// `[N, C, H * r_h, W * r_w] -> [N, C * r_h * r_w, H, W]` (single rank-6 permute).
pub fn pixel_unshuffle_2d(
    ctx: &StepCtx,
    x: &Tensor,
    downscale_factors: (usize, usize),
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 4 {
        return Err(Ltx25Error::Config(format!(
            "pixel_unshuffle_2d expects 4D [N, C, H, W], got {:?}",
            x.shape()
        )));
    }
    let (rh, rw) = downscale_factors;
    if rh == 0 || rw == 0 {
        return Err(Ltx25Error::Config(
            "pixel_unshuffle_2d downscale factors must be > 0".into(),
        ));
    }
    let (n, c, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    if !h.is_multiple_of(rh) || !w.is_multiple_of(rw) {
        return Err(Ltx25Error::Grid(format!(
            "pixel_unshuffle_2d spatial dims ({h}x{w}) not divisible by ({rh}, {rw})"
        )));
    }
    if rh == 1 && rw == 1 {
        return Ok(contiguous(ctx, x)?);
    }
    let (ho, wo) = (h / rh, w / rw);
    Ok(ctx.scoped_out([n, c * rh * rw, ho, wo], x.dtype(), |s, out| {
        let xc = contiguous(s, x)?;
        let unshuffled = xc
            .view([n, c, ho, rh, wo, rw])?
            .permute(&[0, 1, 3, 5, 2, 4])?
            .contiguous(s)?
            .view([n, c * rh * rw, ho, wo])?;
        copy_into(s, &unshuffled, out)
    })?)
}

// ============================================================================
// Building Blocks & Top-Level `LTX2LatentUpsamplerModel` (72 Tensors)
// ============================================================================

#[derive(Debug, Clone)]
struct Ltx25UpsamplerResBlock {
    conv1: Conv3d,
    norm1: GroupNorm,
    conv2: Conv3d,
    norm2: GroupNorm,
}

impl Ltx25UpsamplerResBlock {
    fn load(
        w: &WeightLoader,
        channels: usize,
        groups: usize,
        eps: f32,
    ) -> strassen::Result<Self> {
        let conv_cfg = Conv3dConfig::symmetric(channels, channels, (3, 3, 3), (1, 1, 1));
        let conv1 = w.conv3d("conv1", conv_cfg)?;
        let norm1 = w.group_norm("norm1", groups, channels, eps)?;
        let conv2 = w.conv3d("conv2", conv_cfg)?;
        let norm2 = w.group_norm("norm2", groups, channels, eps)?;
        Ok(Self {
            conv1,
            norm1,
            conv2,
            norm2,
        })
    }

    /// Exact Diffusers `ResBlock.forward`:
    /// `silu(norm2(conv2(silu(norm1(conv1(x))))) + x)`.
    fn forward_inner(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let h = self.conv1.forward(ctx, x)?;
        let h = self.norm1.forward_silu(ctx, &h)?;
        let h = self.conv2.forward(ctx, &h)?;
        let mut h = self.norm2.forward(ctx, &h)?;
        add_in_place(ctx, &mut h, x)?;
        silu(ctx, &h)
    }
}

fn run_upsampler_res_blocks(
    ctx: &StepCtx,
    blocks: &[Ltx25UpsamplerResBlock],
    x: &Tensor,
) -> strassen::Result<Tensor> {
    if blocks.is_empty() {
        return contiguous(ctx, x);
    }
    let shape = x.dim_vec();
    let dtype = x.dtype();
    ctx.scoped_out(shape, dtype, |stage_ctx, final_out| {
        let mut h = stage_ctx.alloc(shape, dtype)?;
        copy_into(stage_ctx, x, &mut h)?;
        for blk in blocks {
            stage_ctx.scope(|s| {
                let next = blk.forward_inner(s, &h)?;
                copy_into(s, &next, &mut h)
            })?;
        }
        copy_into(stage_ctx, &h, final_out)
    })
}

#[derive(Debug)]
struct LatentUpsamplerInner {
    initial_conv: Conv3d,
    initial_norm: GroupNorm,
    res_blocks: Vec<Ltx25UpsamplerResBlock>,
    upsampler_conv: Conv2d,
    post_upsample_res_blocks: Vec<Ltx25UpsamplerResBlock>,
    final_conv: Conv3d,
}

/// LTX-2.5 72-tensor 2× Spatial Latent Upsampler (`LTX2LatentUpsamplerModel`) on `strassen::v1`.
#[derive(Debug)]
pub struct LTX2LatentUpsamplerModel {
    config: Ltx25LatentUpsamplerConfig,
    weights: PinnedModule<LatentUpsamplerInner>,
    manifest: WeightManifest,
}

impl LTX2LatentUpsamplerModel {
    /// Load all 72 tensors cleanly via `WeightLoader`.
    pub fn load(config: Ltx25LatentUpsamplerConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let r = config.spatial_upscale_factor;
        let mid = config.mid_channels;
        let groups = config.group_norm_groups;
        let eps = config.group_norm_eps;

        let weights = loader.pinned_group("latent_upsampler", |w| {
            let initial_conv = w.conv3d(
                "initial_conv",
                Conv3dConfig::symmetric(config.in_channels, mid, (3, 3, 3), (1, 1, 1)),
            )?;
            let initial_norm = w.group_norm("initial_norm", groups, mid, eps)?;

            let mut res_blocks = Vec::with_capacity(config.num_blocks_per_stage);
            for i in 0..config.num_blocks_per_stage {
                res_blocks.push(Ltx25UpsamplerResBlock::load(
                    &w.pp(format!("res_blocks.{i}")),
                    mid,
                    groups,
                    eps,
                )?);
            }

            let upsampler_conv = w.pp("upsampler").conv2d(
                "0",
                Conv2dConfig::new(mid, mid * r * r, (3, 3)).with_padding((1, 1)),
            )?;

            let mut post_upsample_res_blocks = Vec::with_capacity(config.num_blocks_per_stage);
            for i in 0..config.num_blocks_per_stage {
                post_upsample_res_blocks.push(Ltx25UpsamplerResBlock::load(
                    &w.pp(format!("post_upsample_res_blocks.{i}")),
                    mid,
                    groups,
                    eps,
                )?);
            }

            let final_conv = w.conv3d(
                "final_conv",
                Conv3dConfig::symmetric(mid, config.in_channels, (3, 3, 3), (1, 1, 1)),
            )?;

            Ok(LatentUpsamplerInner {
                initial_conv,
                initial_norm,
                res_blocks,
                upsampler_conv,
                post_upsample_res_blocks,
                final_conv,
            })
        })?;

        let manifest = loader.finish_manifest();
        Ok(Self {
            config,
            weights,
            manifest,
        })
    }

    #[inline]
    pub fn config(&self) -> &Ltx25LatentUpsamplerConfig {
        &self.config
    }

    #[inline]
    pub fn manifest(&self) -> &WeightManifest {
        &self.manifest
    }

    /// Spatially upsample **denormalized** 5D latents `[B, C, F, H, W] -> [B, C, F, r*H, r*W]`
    /// (default `r = 2`), reclaiming all intermediate block scratch via `StepCtx::scoped_out`.
    pub fn forward(&self, ctx: &StepCtx, latents: &Tensor) -> Result<Tensor> {
        latents.validate_live()?;
        if latents.ndim() != 5 {
            return Err(Ltx25Error::Config(format!(
                "LTX2LatentUpsamplerModel::forward expects 5D [B, C, F, H, W], got {:?}",
                latents.shape()
            )));
        }
        let (b, c, f, h, w) = (
            latents.dim(0)?,
            latents.dim(1)?,
            latents.dim(2)?,
            latents.dim(3)?,
            latents.dim(4)?,
        );
        if c != self.config.in_channels {
            return Err(Ltx25Error::Config(format!(
                "LTX2LatentUpsamplerModel input channels ({c}) != configured in_channels ({})",
                self.config.in_channels
            )));
        }
        if b == 0 || f == 0 || h == 0 || w == 0 {
            return Err(Ltx25Error::Grid(format!(
                "LTX2LatentUpsamplerModel input dims [{b}, {c}, {f}, {h}, {w}] must be positive"
            )));
        }
        let r = self.config.spatial_upscale_factor;
        let mid = self.config.mid_channels;
        let dtype = latents.dtype();

        Ok(self.weights.with_pinned(ctx, |inner| {
            ctx.scoped_out([b, c, f, h * r, w * r], dtype, |s, out| {
                // Stage 1: initial_conv -> initial_norm -> SiLU -> 4 pre-upsample ResBlocks.
                let pre_up = s.scoped_out([b, mid, f, h, w], dtype, |st, pre_out| {
                    let h0 = inner.initial_conv.forward(st, latents)?;
                    let h0 = inner.initial_norm.forward_silu(st, &h0)?;
                    let h1 = run_upsampler_res_blocks(st, &inner.res_blocks, &h0)?;
                    copy_into(st, &h1, pre_out)
                })?;

                // Stage 2: per-frame Conv2d + 2x2 PixelShuffle (`[B, C, F, H, W] -> [B, C, F, r*H, r*W]`).
                let upsampled = s.scoped_out([b, mid, f, h * r, w * r], dtype, |st, up_out| {
                    let bf_chw = pre_up
                        .permute(&[0, 2, 1, 3, 4])?
                        .contiguous(st)?
                        .view([b * f, mid, h, w])?
                        .with_layout(Layout::Nchw);
                    let conv2d_out = inner.upsampler_conv.forward(st, &bf_chw)?;
                    let shuffled = pixel_shuffle_2d(st, &conv2d_out, (r, r))
                        .map_err(|e| strassen::Error::Config(e.to_string()))?;
                    let restored = shuffled
                        .view([b, f, mid, h * r, w * r])?
                        .permute(&[0, 2, 1, 3, 4])?
                        .contiguous(st)?;
                    copy_into(st, &restored, up_out)
                })?;

                // Stage 3: 4 post-upsample ResBlocks -> final_conv.
                let post_up =
                    run_upsampler_res_blocks(s, &inner.post_upsample_res_blocks, &upsampled)?;
                let y = inner.final_conv.forward(s, &post_up)?;
                copy_into(s, &y, out)
            })
        })?)
    }

    /// Diffusers `LTX2LatentUpsamplePipeline` entry point:
    /// - When `latents_normalized == false` (default in `packages/ltx-2.5/ltx_2_5/model.py`):
    ///   runs [`Self::forward`] directly on denormalized latents.
    /// - When `latents_normalized == true`: denormalizes latents first using `vae`
    ///   (`z * latents_std / scaling_factor + latents_mean`), then runs [`Self::forward`].
    pub fn upsample_latents(
        &self,
        ctx: &StepCtx,
        latents: &Tensor,
        latents_normalized: bool,
        vae: Option<&AutoencoderKLLTX2Video>,
    ) -> Result<Tensor> {
        if !latents_normalized {
            return self.forward(ctx, latents);
        }
        latents.validate_live()?;
        if latents.ndim() != 5 {
            return Err(Ltx25Error::Config(format!(
                "LTX2LatentUpsamplerModel::upsample_latents expects 5D [B, C, F, H, W], got {:?}",
                latents.shape()
            )));
        }
        let vae = vae.ok_or_else(|| {
            Ltx25Error::Config(
                "upsample_latents with latents_normalized=true requires an AutoencoderKLLTX2Video for denormalization"
                    .into(),
            )
        })?;
        let r = self.config.spatial_upscale_factor;
        let (b, c, f, h, w) = (
            latents.dim(0)?,
            latents.dim(1)?,
            latents.dim(2)?,
            latents.dim(3)?,
            latents.dim(4)?,
        );
        Ok(ctx.scoped_out([b, c, f, h * r, w * r], latents.dtype(), |s, out| {
            let denorm = vae
                .denormalize_latents(s, latents)
                .map_err(|e| strassen::Error::Config(e.to_string()))?;
            let up = self
                .forward(s, &denorm)
                .map_err(|e| strassen::Error::Config(e.to_string()))?;
            copy_into(s, &up, out)
        })?)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use strassen::{QuantLane, SmArch};
    use strassen::ctx::StepCtx;
    use strassen::engine::Engine;
    use strassen::weights::WeightLoader;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfsTensor};

    use super::*;

    fn tiny_upsampler_config() -> Ltx25LatentUpsamplerConfig {
        Ltx25LatentUpsamplerConfig {
            in_channels: 4,
            mid_channels: 8,
            num_blocks_per_stage: 2,
            group_norm_groups: 4,
            group_norm_eps: 1e-5,
            spatial_upscale_factor: 2,
        }
    }

    #[test]
    fn ltx25_latent_upsampler_keys_and_shapes_match_tensorfs_family_72_of_72() {
        let family_json: serde_json::Value =
            serde_json::from_str(include_str!("../../../tensorfs-tools/families/ltx-2-5.json"))
                .expect("valid ltx-2-5.json family spec");
        let keys_arr = family_json["components"]["latent_upsampler"]["keys"]
            .as_array()
            .expect("latent_upsampler keys array");

        let mut canonical: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for entry in keys_arr {
            let pair = entry.as_array().unwrap();
            let name = pair[0].as_str().unwrap().to_owned();
            let shape: Vec<u64> = pair[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            canonical.insert(name, shape);
        }

        let cfg = Ltx25LatentUpsamplerConfig::ltx25();
        let manifest = cfg
            .manifest()
            .expect("valid LTX-2.5 Latent Upsampler manifest");
        assert_eq!(manifest.weights.len(), LTX25_LATENT_UPSAMPLER_TENSOR_COUNT);
        assert_eq!(canonical.len(), LTX25_LATENT_UPSAMPLER_TENSOR_COUNT);

        let rust_map: BTreeMap<String, Vec<u64>> = manifest
            .weights
            .iter()
            .map(|w| (w.key.clone(), w.shape.to_u64_vec()))
            .collect();
        assert_eq!(rust_map, canonical);

        assert_eq!(manifest.groups.len(), 1);
        assert_eq!(manifest.groups[0].name, "latent_upsampler");
        assert_eq!(
            manifest.groups[0].weights.len(),
            LTX25_LATENT_UPSAMPLER_TENSOR_COUNT
        );
    }

    #[test]
    fn ltx25_latent_upsampler_from_component_infers_72_tensor_config() {
        let expected = Ltx25LatentUpsamplerConfig::ltx25()
            .expected_tensors()
            .unwrap();
        let tensors: Vec<TfsTensor> = expected
            .into_iter()
            .map(|exp| TfsTensor {
                key: exp.key,
                dtype: Dtype::BF16,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: Dtype::BF16.byte_len(&exp.shape).unwrap(),
                }),
                shape: exp.shape,
            })
            .collect();
        let comp = Component {
            name: "latent_upsampler".into(),
            class: ClassRef::new("diffusers", "0.43.0", "LTX2LatentUpsamplerModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert!(looks_like_ltx25_latent_upsampler_component(&comp));
        assert_eq!(
            Ltx25LatentUpsamplerConfig::from_component(&comp).unwrap(),
            Ltx25LatentUpsamplerConfig::ltx25()
        );
    }

    #[test]
    fn pixel_shuffle_2x2_bit_exact_roundtrip_and_pytorch_order() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
        let (n, c, h, w, r) = (2, 3, 3, 4, 2);
        let numel = n * (c * r * r) * h * w;
        let data: Vec<f32> = (0..numel).map(|i| (i as f32) * 0.5 - 5.0).collect();
        let x = ctx.from_host_f32(&data, [n, c * r * r, h, w]).unwrap();

        let shuffled = pixel_shuffle_2d(&ctx, &x, (r, r)).unwrap();
        assert_eq!(shuffled.shape(), &[n, c, h * r, w * r]);
        let s_vals = ctx.to_host_f32(&shuffled).unwrap();

        // Exact PyTorch nn.PixelShuffle(2) indexing: out[n, c, y*2+dy, x*2+dx] = in[n, (c*2+dy)*2+dx, y, x].
        for ni in 0..n {
            for ci in 0..c {
                for hi in 0..h {
                    for wi in 0..w {
                        for dy in 0..r {
                            for dx in 0..r {
                                let in_c = (ci * r + dy) * r + dx;
                                let src = ((ni * (c * r * r) + in_c) * h + hi) * w + wi;
                                let dst =
                                    ((ni * c + ci) * (h * r) + (hi * r + dy)) * (w * r) + (wi * r + dx);
                                assert_eq!(s_vals[dst], data[src]);
                            }
                        }
                    }
                }
            }
        }

        let restored = pixel_unshuffle_2d(&ctx, &shuffled, (r, r)).unwrap();
        assert_eq!(restored.shape(), x.shape());
        assert_eq!(ctx.to_host_f32(&restored).unwrap(), data);
    }

    #[test]
    fn tiny_latent_upsampler_2x_spatial_forward_and_scratch_reclamation() {
        let engine = Engine::cpu(SmArch::Sm89);
        let cfg = tiny_upsampler_config();
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 99);
        let upsampler = LTX2LatentUpsamplerModel::load(cfg, &loader).unwrap();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();

        let z_data: Vec<f32> = (0..(4 * 3 * 4 * 5))
            .map(|i| ((i % 23) as f32) / 11.5 - 1.0)
            .collect();
        let z = ctx
            .from_host_f32_as_bf16(&z_data, [1, 4, 3, 4, 5])
            .unwrap();

        let pre_cursor = ctx.scratch().cursor();
        let up = upsampler
            .upsample_latents(&ctx, &z, false, None)
            .unwrap();
        assert_eq!(up.shape(), &[1, 4, 3, 8, 10]);
        let post_cursor = ctx.scratch().cursor();
        assert_eq!(
            post_cursor - pre_cursor,
            up.byte_len().div_ceil(256) * 256,
            "LTX2LatentUpsamplerModel::forward must reclaim all intermediate ResBlock and Conv2d scratch"
        );
        let vals = ctx.to_host_f32(&up).unwrap();
        assert!(vals.iter().all(|v| v.is_finite()));

        // Calling with latents_normalized=true without a VAE fails loudly.
        assert!(upsampler.upsample_latents(&ctx, &z, true, None).is_err());
    }

    #[test]
    fn upsample_latents_normalized_matches_denormalize_then_forward() {
        use crate::video_vae::{
            AutoencoderKLLTX2Video, Ltx25VideoScaleMode, Ltx25VideoTileConfig, Ltx25VideoVaeConfig,
            SpatialPaddingMode,
        };

        let engine = Engine::cpu(SmArch::Sm89);
        let vae_cfg = Ltx25VideoVaeConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            patch_size: 2,
            patch_size_t: 1,
            block_out_channels: vec![8, 8],
            layers_per_block: vec![1, 1, 1],
            spatio_temporal_scaling: vec![true, true],
            downsample_type: vec![
                Ltx25VideoScaleMode::Spatial,
                Ltx25VideoScaleMode::Temporal,
            ],
            decoder_block_out_channels: vec![8, 8],
            decoder_layers_per_block: vec![1, 1, 1],
            decoder_spatio_temporal_scaling: vec![true, true],
            upsample_type: vec![
                Ltx25VideoScaleMode::Temporal,
                Ltx25VideoScaleMode::Spatial,
            ],
            upsample_residual: vec![true, true],
            upsample_factor: vec![2, 1],
            encoder_causal: true,
            decoder_causal: false,
            encoder_spatial_padding_mode: SpatialPaddingMode::Zeros,
            decoder_spatial_padding_mode: SpatialPaddingMode::Reflect,
            rms_norm_eps: 1e-8,
            scaling_factor: 1.0,
            tiling: Ltx25VideoTileConfig {
                enabled: false,
                tile_sample_min_height: 16,
                tile_sample_min_width: 16,
                tile_sample_stride_height: 12,
                tile_sample_stride_width: 12,
            },
        };
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17);
        let vae = AutoencoderKLLTX2Video::load(vae_cfg, &vae_loader).unwrap();
        let up_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 99);
        let upsampler =
            LTX2LatentUpsamplerModel::load(tiny_upsampler_config(), &up_loader).unwrap();

        let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
        let z_norm_data: Vec<f32> = (0..(4 * 2 * 3 * 3))
            .map(|i| ((i % 19) as f32) / 9.5 - 1.0)
            .collect();
        let z_norm = ctx
            .from_host_f32_as_bf16(&z_norm_data, [1, 4, 2, 3, 3])
            .unwrap();

        let via_norm_flag = upsampler
            .upsample_latents(&ctx, &z_norm, true, Some(&vae))
            .unwrap();
        let z_denorm = vae.denormalize_latents(&ctx, &z_norm).unwrap();
        let via_denorm = upsampler
            .upsample_latents(&ctx, &z_denorm, false, None)
            .unwrap();

        assert_eq!(via_norm_flag.shape(), &[1, 4, 2, 6, 6]);
        assert_eq!(
            ctx.to_host_f32(&via_norm_flag).unwrap(),
            ctx.to_host_f32(&via_denorm).unwrap()
        );

        // Non-5D tensor with latents_normalized=true fails cleanly before dim indexing.
        let bad_4d = ctx
            .from_host_f32_as_bf16(&[0.0_f32; 4 * 2 * 3], [1, 4, 2, 3])
            .unwrap();
        assert!(upsampler.upsample_latents(&ctx, &bad_4d, true, Some(&vae)).is_err());
    }

    #[test]
    fn from_component_matches_real_ltx25_bf16_inspect_json_upsampler_config() {
        let inspect: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tensorfs-tools/vectors/ltx-2.5-headers/lightricks-ltx-2.5-0.1.0-bf16.inspect.json"
        ))
        .expect("valid lightricks-ltx-2.5-0.1.0-bf16.inspect.json");
        let entry = inspect["components"]
            .as_array()
            .expect("components array")
            .iter()
            .find(|c| c["name"].as_str() == Some("latent_upsampler"))
            .expect("latent_upsampler component in inspect.json");
        let config_map: Config = serde_json::from_value(entry["config"].clone())
            .expect("valid latent_upsampler Config map");
        let comp = Component {
            name: "latent_upsampler".into(),
            class: ClassRef::new("diffusers", "0.40.0.dev0", "LTX2LatentUpsamplerModel"),
            config: config_map,
            tensors: Vec::new(),
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            Ltx25LatentUpsamplerConfig::from_component(&comp).unwrap(),
            Ltx25LatentUpsamplerConfig::ltx25()
        );
    }

    #[test]
    fn from_component_rejects_unsupported_upsampler_modes_loudly() {
        for bad_cfg in [
            serde_json::json!({ "dims": 2 }),
            serde_json::json!({ "temporal_upsample": true }),
            serde_json::json!({ "spatial_upsample": false }),
            serde_json::json!({ "use_rational_resampler": true }),
        ] {
            let config_map: Config = serde_json::from_value(bad_cfg).unwrap();
            let comp = Component {
                name: "latent_upsampler".into(),
                class: ClassRef::new("diffusers", "0.43.0", "LTX2LatentUpsamplerModel"),
                config: config_map,
                tensors: Vec::new(),
                assets: BTreeMap::new(),
                config_file: None,
            };
            assert!(
                Ltx25LatentUpsamplerConfig::from_component(&comp).is_err(),
                "expected unsupported upsampler JSON config to fail loudly"
            );
        }
    }
}
