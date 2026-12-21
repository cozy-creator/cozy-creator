//! Causal 3D CNN Encoder (`H3VaeEncoder` = `MiniMaxH3VideoEncoder3d` + `quant_conv`),
//! shared across all 4 MiniMax-H3 models (`minimax-h3`, `minimax-h3-image`, `p-h3-image`,
//! and `orbit` / Regenerate-2K).
//!
//! Strictly `#![forbid(unsafe_code)]`, using only `strassen::v1::*` primitives.
//! Tensor keys match `crates/tensorfs-tools/families/minimax-h3.json` 100% bijectively.

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{
    Conv3d, Conv3dConfig, GroupNorm, add_in_place, cat, causal_pad3d, copy_into, to_layout,
};
use strassen::tensor::{Layout, Tensor};
use strassen::weights::{PinnedModule, WeightLoader};

use crate::video_vae::tiling::{
    CLIP_LENGTH, CONDITION_POSTERIOR_SEED, DEFAULT_LATENT_CHANNELS, H3_VIDEO_LATENTS_MEAN,
    H3_VIDEO_LATENTS_STD, LatentStats, MIN_OVERLAP, TILE_SIZE, TemporalEncodePlan, TileGridPlan,
    round_trip_f16_tensor, sample_posterior_tensor, stitch_tiles,
};
use crate::{MinimaxH3Error, Result};

/// Structural configuration for [`H3VaeEncoder`] (`MiniMaxH3VideoEncoder3d` + `quant_conv`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct H3VaeEncoderConfig {
    pub in_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub spatial_downsample_factors: Vec<usize>,
    pub temporal_downsample_factors: Vec<usize>,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub clip_length: usize,
    pub token_drop: usize,
    pub tile_size: usize,
    pub min_overlap: usize,
    /// Maximum spatial tiles batched together per encoder forward pass (controls VRAM peak).
    pub tile_batch_size: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl H3VaeEncoderConfig {
    /// Canonical 4-for-1 MiniMax-H3 video/image VAE encoder configuration
    /// (118 tensors matching `crates/tensorfs-tools/families/minimax-h3.json`).
    pub fn canonical() -> Self {
        Self {
            in_channels: 3,
            latent_channels: DEFAULT_LATENT_CHANNELS,
            block_out_channels: vec![128, 256, 256, 512, 512, 1024],
            layers_per_block: 2,
            spatial_downsample_factors: vec![2, 2, 2, 2, 1, 1],
            temporal_downsample_factors: vec![1, 2, 2, 1, 1, 1],
            norm_num_groups: 32,
            norm_eps: 1e-6,
            clip_length: CLIP_LENGTH,
            token_drop: 3,
            tile_size: TILE_SIZE,
            min_overlap: MIN_OVERLAP,
            tile_batch_size: 4,
            latents_mean: H3_VIDEO_LATENTS_MEAN.to_vec(),
            latents_std: H3_VIDEO_LATENTS_STD.to_vec(),
        }
    }

    /// Total spatial downsampling ratio (`prod(spatial_downsample_factors)` = `16`).
    #[inline]
    pub fn spatial_compression_ratio(&self) -> usize {
        self.spatial_downsample_factors.iter().copied().product()
    }

    /// Total temporal downsampling ratio (`prod(temporal_downsample_factors)` = `4`).
    #[inline]
    pub fn temporal_compression_ratio(&self) -> usize {
        self.temporal_downsample_factors.iter().copied().product()
    }

    /// Validate all structural invariants before loading or executing.
    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0 || self.latent_channels == 0 {
            return Err(MinimaxH3Error::Config(
                "H3VaeEncoderConfig in_channels and latent_channels must be positive".into(),
            ));
        }
        if self.block_out_channels.is_empty() || self.layers_per_block == 0 {
            return Err(MinimaxH3Error::Config(
                "H3VaeEncoderConfig requires at least one down_block and layers_per_block >= 1"
                    .into(),
            ));
        }
        let n = self.block_out_channels.len();
        if self.spatial_downsample_factors.len() != n || self.temporal_downsample_factors.len() != n
        {
            return Err(MinimaxH3Error::Config(format!(
                "H3VaeEncoderConfig downsample factor lengths ({}, {}) must match block_out_channels ({n})",
                self.spatial_downsample_factors.len(),
                self.temporal_downsample_factors.len()
            )));
        }
        if self.norm_num_groups == 0 {
            return Err(MinimaxH3Error::Config(
                "H3VaeEncoderConfig norm_num_groups must be positive".into(),
            ));
        }
        for (i, &ch) in self.block_out_channels.iter().enumerate() {
            if ch == 0 || !ch.is_multiple_of(self.norm_num_groups) {
                return Err(MinimaxH3Error::Config(format!(
                    "H3VaeEncoderConfig block_out_channels[{i}] ({ch}) must be a positive multiple of norm_num_groups ({})",
                    self.norm_num_groups
                )));
            }
            let sf = self.spatial_downsample_factors[i];
            let tf = self.temporal_downsample_factors[i];
            if sf == 0 || tf == 0 {
                return Err(MinimaxH3Error::Config(format!(
                    "H3VaeEncoderConfig downsample factors at block {i} must be >= 1"
                )));
            }
        }
        if self.tile_batch_size == 0 || self.tile_size == 0 || self.clip_length == 0 {
            return Err(MinimaxH3Error::Config(
                "H3VaeEncoderConfig tile_batch_size, tile_size, and clip_length must be positive"
                    .into(),
            ));
        }
        if self.latents_mean.len() != self.latent_channels
            || self.latents_std.len() != self.latent_channels
        {
            return Err(MinimaxH3Error::Config(format!(
                "H3VaeEncoderConfig latents_mean/std lengths ({}, {}) must match latent_channels ({})",
                self.latents_mean.len(),
                self.latents_std.len(),
                self.latent_channels
            )));
        }
        Ok(())
    }

    pub fn latent_stats(&self) -> Result<LatentStats> {
        LatentStats::new(self.latents_mean.clone(), self.latents_std.clone())
    }
}

/// Causal 3D convolution pairing explicit spatial reflect padding + causal temporal zero
/// prepend (`nn::causal_pad3d`) with a zero-padded `nn::Conv3d`.
#[derive(Debug, Clone)]
pub struct H3CausalConv3d {
    pub conv: Conv3d,
    pub pad_t_left: usize,
    /// `(pad_l, pad_r, pad_t, pad_b)` reflect padding passed to `nn::causal_pad3d`.
    pub spatial_pad: (usize, usize, usize, usize),
}

impl H3CausalConv3d {
    #[allow(clippy::too_many_arguments)]
    fn load(
        loader: &WeightLoader,
        name: &str,
        in_channels: usize,
        out_channels: usize,
        kernel: (usize, usize, usize),
        stride: (usize, usize, usize),
        pad_t_left: usize,
        spatial_pad: (usize, usize, usize, usize),
    ) -> Result<Self> {
        let cfg = Conv3dConfig::symmetric(in_channels, out_channels, kernel, (0, 0, 0))
            .with_stride(stride);
        let conv = loader.conv3d(name, cfg)?;
        Ok(Self {
            conv,
            pad_t_left,
            spatial_pad,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let needs_pad = self.pad_t_left > 0
            || self.spatial_pad.0 > 0
            || self.spatial_pad.1 > 0
            || self.spatial_pad.2 > 0
            || self.spatial_pad.3 > 0;
        if needs_pad {
            let padded = causal_pad3d(ctx, x, self.pad_t_left, self.spatial_pad)?;
            Ok(self.conv.forward(ctx, &padded)?)
        } else {
            Ok(self.conv.forward(ctx, x)?)
        }
    }
}

/// One `MiniMaxH3VideoResnetBlock3d`:
/// `norm1 (time-isolated GN + SiLU) -> conv1 -> norm2 (time-isolated GN + SiLU) -> conv2 + shortcut(x)`.
#[derive(Debug, Clone)]
pub struct H3ResnetBlock3d {
    pub norm1: GroupNorm,
    pub conv1: H3CausalConv3d,
    pub norm2: GroupNorm,
    pub conv2: H3CausalConv3d,
    pub conv_shortcut: Option<Conv3d>,
}

impl H3ResnetBlock3d {
    fn load(
        loader: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        norm_num_groups: usize,
        norm_eps: f32,
    ) -> Result<Self> {
        let norm1 = loader.group_norm("norm1", norm_num_groups, in_channels, norm_eps)?;
        let conv1 = H3CausalConv3d::load(
            loader,
            "conv1",
            in_channels,
            out_channels,
            (3, 3, 3),
            (1, 1, 1),
            2,
            (1, 1, 1, 1),
        )?;
        let norm2 = loader.group_norm("norm2", norm_num_groups, out_channels, norm_eps)?;
        let conv2 = H3CausalConv3d::load(
            loader,
            "conv2",
            out_channels,
            out_channels,
            (3, 3, 3),
            (1, 1, 1),
            2,
            (1, 1, 1, 1),
        )?;
        let conv_shortcut = if in_channels != out_channels {
            Some(loader.conv3d(
                "conv_shortcut",
                Conv3dConfig::symmetric(in_channels, out_channels, (1, 1, 1), (0, 0, 0)),
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let is_ndhwc = x.layout() == Layout::Nhwc;
        let (b, t, h_dim, w_dim) = if is_ndhwc {
            (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?)
        } else {
            (x.dim(0)?, x.dim(2)?, x.dim(3)?, x.dim(4)?)
        };
        let out_ch = self.conv2.conv.config.out_channels;
        let out_shape = if is_ndhwc {
            [b, t, h_dim, w_dim, out_ch]
        } else {
            [b, out_ch, t, h_dim, w_dim]
        };
        let out = ctx
            .scoped_out(out_shape, x.dtype(), |s, out| {
                // Fused per-frame GroupNorm + SiLU + causal 3D pad (zero temporal front + reflect
                // spatial) via `comfy-kitchen` `ops/group_norm_pad3d.cu` on CUDA (NDHWC out), with
                // exact NCDHW fallback on CPU/F32/older sidecars.
                let h = self.norm1.forward_silu_causal_pad3d(
                    s,
                    x,
                    self.conv1.pad_t_left,
                    self.conv1.spatial_pad,
                    true,
                    false,
                )?;
                let h = self.conv1.conv.forward(s, &h)?;
                let h = self.norm2.forward_silu_causal_pad3d(
                    s,
                    &h,
                    self.conv2.pad_t_left,
                    self.conv2.spatial_pad,
                    true,
                    false,
                )?;
                let h = self.conv2.conv.forward(s, &h)?;
                let mut h = if is_ndhwc && h.layout() != Layout::Nhwc {
                    to_layout(s, &h, Layout::Nhwc)?
                } else if !is_ndhwc && h.layout() == Layout::Nhwc {
                    to_layout(s, &h, Layout::Nchw)?.with_layout(x.layout())
                } else {
                    h
                };
                let residual = match &self.conv_shortcut {
                    Some(sc) => sc.forward(s, x)?,
                    None => x.clone(),
                };
                add_in_place(s, &mut h, &residual)?;
                copy_into(s, &h, out)
            })?
            .with_layout(x.layout());
        Ok(out)
    }
}

/// One `MiniMaxH3VideoDownsample3d`: asymmetric `(0, 1, 0, 1)` reflect pad when `spatial_stride == 2`,
/// causal `pad_t_left = 2` zero prepend, and strided `3×3×3` conv.
#[derive(Debug, Clone)]
pub struct H3Downsample3d {
    pub conv: H3CausalConv3d,
    pub temporal_stride: usize,
    pub spatial_stride: usize,
}

impl H3Downsample3d {
    fn load(
        loader: &WeightLoader,
        channels: usize,
        temporal_stride: usize,
        spatial_stride: usize,
    ) -> Result<Self> {
        let spatial_pad = if spatial_stride == 2 {
            (0, 1, 0, 1)
        } else {
            (0, 0, 0, 0)
        };
        let conv = H3CausalConv3d::load(
            loader,
            "conv",
            channels,
            channels,
            (3, 3, 3),
            (temporal_stride, spatial_stride, spatial_stride),
            2,
            spatial_pad,
        )?;
        Ok(Self {
            conv,
            temporal_stride,
            spatial_stride,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        self.conv.forward(ctx, x)
    }
}

/// One level (`down_blocks.{i}`) of `MiniMaxH3VideoEncoder3d`.
#[derive(Debug, Clone)]
pub struct H3DownBlock3d {
    pub resnets: Vec<H3ResnetBlock3d>,
    pub downsampler: Option<H3Downsample3d>,
}

impl H3DownBlock3d {
    #[allow(clippy::too_many_arguments)]
    fn load(
        loader: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        layers_per_block: usize,
        temporal_downsample_factor: usize,
        spatial_downsample_factor: usize,
        norm_num_groups: usize,
        norm_eps: f32,
    ) -> Result<Self> {
        let mut resnets = Vec::with_capacity(layers_per_block);
        for j in 0..layers_per_block {
            let r_in = if j == 0 { in_channels } else { out_channels };
            let r_loader = loader.pp(format!("resnets.{j}"));
            resnets.push(H3ResnetBlock3d::load(
                &r_loader,
                r_in,
                out_channels,
                norm_num_groups,
                norm_eps,
            )?);
        }
        let downsampler = if temporal_downsample_factor * spatial_downsample_factor > 1 {
            let ds_loader = loader.pp("downsamplers.0");
            Some(H3Downsample3d::load(
                &ds_loader,
                out_channels,
                temporal_downsample_factor,
                spatial_downsample_factor,
            )?)
        } else {
            None
        };
        Ok(Self {
            resnets,
            downsampler,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for resnet in &self.resnets {
            h = resnet.forward(ctx, &h)?;
        }
        if let Some(ref ds) = self.downsampler {
            h = ds.forward(ctx, &h)?;
        }
        Ok(h)
    }
}

/// Pinned weights of `MiniMaxH3VideoEncoder3d` + `quant_conv`.
#[derive(Debug, Clone)]
pub struct H3VaeEncoderWeights {
    pub conv_in: H3CausalConv3d,
    pub down_blocks: Vec<H3DownBlock3d>,
    pub norm_out: GroupNorm,
    pub conv_out: H3CausalConv3d,
    pub quant_conv: Conv3d,
}

/// Complete 4-for-1 MiniMax-H3 Causal 3D CNN Encoder (`encoder.*` + `quant_conv.*`).
#[derive(Debug, Clone)]
pub struct H3VaeEncoder {
    pub config: H3VaeEncoderConfig,
    pub weights: PinnedModule<H3VaeEncoderWeights>,
}

impl H3VaeEncoder {
    /// Declare and load all encoder + `quant_conv` weights on `loader`.
    ///
    /// Tensor keys match `crates/tensorfs-tools/families/minimax-h3.json` (`encoder.*` + `quant_conv.*`).
    pub fn load(config: H3VaeEncoderConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let weights = loader.pinned_group("vae_encoder", |g| {
            let enc = g.pp("encoder");
            let first_ch = config.block_out_channels[0];
            let last_ch = *config.block_out_channels.last().unwrap_or(&first_ch);
            let moments_ch = 2 * config.latent_channels;

            let conv_in = H3CausalConv3d::load(
                &enc,
                "conv_in",
                config.in_channels,
                first_ch,
                (3, 3, 3),
                (1, 1, 1),
                2,
                (1, 1, 1, 1),
            )
            .map_err(|e| strassen::Error::Config(e.to_string()))?;

            let mut down_blocks = Vec::with_capacity(config.block_out_channels.len());
            for (i, &out_ch) in config.block_out_channels.iter().enumerate() {
                let in_ch = if i == 0 {
                    first_ch
                } else {
                    config.block_out_channels[i - 1]
                };
                let blk_loader = enc.pp(format!("down_blocks.{i}"));
                let blk = H3DownBlock3d::load(
                    &blk_loader,
                    in_ch,
                    out_ch,
                    config.layers_per_block,
                    config.temporal_downsample_factors[i],
                    config.spatial_downsample_factors[i],
                    config.norm_num_groups,
                    config.norm_eps,
                )
                .map_err(|e| strassen::Error::Config(e.to_string()))?;
                down_blocks.push(blk);
            }

            let norm_out = enc.group_norm("norm_out", config.norm_num_groups, last_ch, config.norm_eps)?;
            let conv_out = H3CausalConv3d::load(
                &enc,
                "conv_out",
                last_ch,
                moments_ch,
                (3, 3, 3),
                (1, 1, 1),
                2,
                (1, 1, 1, 1),
            )
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
            let quant_conv = g.conv3d(
                "quant_conv",
                Conv3dConfig::symmetric(moments_ch, moments_ch, (1, 1, 1), (0, 0, 0)),
            )?;

            Ok(H3VaeEncoderWeights {
                conv_in,
                down_blocks,
                norm_out,
                conv_out,
                quant_conv,
            })
        })?;

        Ok(Self { config, weights })
    }

    /// Run one untiled clip `[B, in_channels, T, H, W]` through `encoder` + `quant_conv`
    /// -> `[B, 2 * latent_channels, T_out, H / spatial_ratio, W / spatial_ratio]`.
    pub fn encode_clip_untiled(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        if x.ndim() != 5 {
            return Err(MinimaxH3Error::Geometry(format!(
                "H3VaeEncoder expects 5D [B, C, T, H, W] input, got {:?}",
                x.shape()
            )));
        }
        if x.dim(1)? != self.config.in_channels {
            return Err(MinimaxH3Error::Geometry(format!(
                "H3VaeEncoder input channels {} != configured {}",
                x.dim(1)?,
                self.config.in_channels
            )));
        }
        let out = self.weights.with_pinned(ctx, |w| {
            ctx.scope(|s| {
                let mut h = w
                    .conv_in
                    .forward(s, x)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
                // Stay in NDHWC end-to-end across every ResNet block, Downsampler, `norm_out +
                // conv_out`, and `quant_conv` whenever `comfy-kitchen` `group_norm_pad3d` is active
                // on CUDA, eliminating all per-block NCDHW<->NDHWC transposes.
                if w.norm_out.can_use_ck_group_norm_pad3d(s, h.dtype())
                    && w.down_blocks.iter().all(|blk| {
                        blk.resnets.iter().all(|r| {
                            r.norm1.can_use_ck_group_norm_pad3d(s, h.dtype())
                                && r.norm2.can_use_ck_group_norm_pad3d(s, h.dtype())
                        })
                    })
                {
                    h = to_layout(s, &h, Layout::Nhwc)?;
                }
                for block in &w.down_blocks {
                    h = block
                        .forward(s, &h)
                        .map_err(|e| strassen::Error::Config(e.to_string()))?;
                }
                h = w.norm_out.forward_silu_causal_pad3d(
                    s,
                    &h,
                    w.conv_out.pad_t_left,
                    w.conv_out.spatial_pad,
                    true,
                    false,
                )?;
                h = w.conv_out.conv.forward(s, &h)?;
                let mut q = w.quant_conv.forward(s, &h)?;
                if q.layout() == Layout::Nhwc {
                    q = to_layout(s, &q, Layout::Nchw)?.with_layout(Layout::Contiguous);
                }
                let mut out_p = s.alloc_persistent(q.dim_vec(), q.dtype())?;
                copy_into(s, &q, &mut out_p)?;
                Ok(out_p)
            })
        })?;
        Ok(out)
    }

    /// Encode one temporal clip `[B, C, T, H, W]`, optionally using spatial tiling (`256×256`,
    /// min overlap `64`, linear blend in latent space). Uniform single-frame (`T == 1`) tiles are
    /// batched up to `config.tile_batch_size`, while multi-frame video clips (`T > 1`) encode 1
    /// spatial tile at a time with full per-tile scratch rewind to bound peak VRAM.
    pub fn encode_clip(&self, ctx: &StepCtx, x: &Tensor, use_tiling: bool) -> Result<Tensor> {
        if !use_tiling {
            return self.encode_clip_untiled(ctx, x);
        }
        if x.ndim() != 5 {
            return Err(MinimaxH3Error::Geometry(format!(
                "H3VaeEncoder::encode_clip expects 5D [B, C, T, H, W], got {:?}",
                x.shape()
            )));
        }
        let batch = x.dim(0)?;
        let num_frames = x.dim(2)?;
        let h = x.dim(3)?;
        let w = x.dim(4)?;
        let ratio = self.config.spatial_compression_ratio();
        if !h.is_multiple_of(ratio) || !w.is_multiple_of(ratio) {
            return Err(MinimaxH3Error::Geometry(format!(
                "H3VaeEncoder spatial dims ({h}, {w}) must be divisible by spatial_ratio ({ratio})"
            )));
        }
        let grid = TileGridPlan::build(h, w, self.config.tile_size, self.config.min_overlap, ratio)?;
        if grid.num_tiles() == 1 {
            return self.encode_clip_untiled(ctx, x);
        }

        let mut tile_coords = Vec::with_capacity(grid.num_tiles());
        for (&ys, &yl) in grid.y.starts.iter().zip(grid.y.lengths.iter()) {
            for (&xs, &xl) in grid.x.starts.iter().zip(grid.x.lengths.iter()) {
                tile_coords.push((ys, yl, xs, xl));
            }
        }

        let mut encoded_tiles = Vec::with_capacity(tile_coords.len());
        if num_frames == 1 && grid.all_tiles_same_size() && self.config.tile_batch_size > 1 {
            for chunk in tile_coords.chunks(self.config.tile_batch_size) {
                let chunk_out: Vec<Tensor> = ctx.scope(|s| {
                    let mut tiles = Vec::with_capacity(chunk.len());
                    for &(ys, yl, xs, xl) in chunk {
                        tiles.push(x.narrow(3, ys, yl)?.narrow(4, xs, xl)?.contiguous(s)?);
                    }
                    let chunk_batch = if tiles.len() == 1 {
                        tiles.into_iter().next().unwrap()
                    } else {
                        let refs: Vec<&Tensor> = tiles.iter().collect();
                        cat(s, &refs, 0)?
                    };
                    let moments_batch = self
                        .encode_clip_untiled(s, &chunk_batch)
                        .map_err(|e| strassen::Error::Config(e.to_string()))?;
                    let mut split = Vec::with_capacity(chunk.len());
                    for i in 0..chunk.len() {
                        let sub = moments_batch.narrow(0, i * batch, batch)?.contiguous(s)?;
                        let mut p = s.alloc_persistent(sub.dim_vec(), sub.dtype())?;
                        copy_into(s, &sub, &mut p)?;
                        split.push(p);
                    }
                    Ok(split)
                })?;
                encoded_tiles.extend(chunk_out);
            }
        } else {
            for &(ys, yl, xs, xl) in &tile_coords {
                let tile_moments = ctx.scope(|s| {
                    let tile = x.narrow(3, ys, yl)?.narrow(4, xs, xl)?.contiguous(s)?;
                    self.encode_clip_untiled(s, &tile)
                        .map_err(|e| strassen::Error::Config(e.to_string()))
                })?;
                encoded_tiles.push(tile_moments);
            }
        }

        let num_cols = grid.num_cols();
        let mut rows = Vec::with_capacity(grid.num_rows());
        for r in 0..grid.num_rows() {
            rows.push(encoded_tiles[r * num_cols..(r + 1) * num_cols].to_vec());
        }
        let lat_y_ov = grid.y.latent_overlaps(ratio)?;
        let lat_x_ov = grid.x.latent_overlaps(ratio)?;
        let stitched = ctx.scope(|s| {
            let st = stitch_tiles(s, &rows, &lat_y_ov, &lat_x_ov)
                .map_err(|e| strassen::Error::Config(e.to_string()))?;
            let mut out_p = s.alloc_persistent(st.dim_vec(), st.dtype())?;
            copy_into(s, &st, &mut out_p)?;
            Ok(out_p)
        })?;
        Ok(stitched)
    }

    /// Encode a 1-frame image (`T == 1`) or multi-frame video clip (`T = 17n + 5`, e.g. `22`,
    /// `39`, `56`, or any `T >= 1`) into posterior moments `[B, 2 * latent_channels, T_lat, H/16, W/16]`.
    ///
    /// - `T == 1`: runs the spatial encoder directly with zero temporal padding and zero `token_drop`.
    /// - `T > 1`: repeats the final frame to a multiple of `clip_length` (`17`), encodes each clip,
    ///   concatenates along `T`, and drops trailing `token_drop` (`3`) latent frames.
    pub fn encode_moments(&self, ctx: &StepCtx, x: &Tensor, use_tiling: bool) -> Result<Tensor> {
        if x.ndim() != 5 {
            return Err(MinimaxH3Error::Geometry(format!(
                "H3VaeEncoder::encode_moments expects 5D [B, C, T, H, W], got {:?}",
                x.shape()
            )));
        }
        let num_frames = x.dim(2)?;
        let plan =
            TemporalEncodePlan::build(num_frames, self.config.clip_length, self.config.token_drop)?;
        if plan.single_frame {
            return self.encode_clip(ctx, x, use_tiling);
        }

        let out = ctx.scope(|s| -> strassen::Result<Result<Tensor>> {
            let x_padded = if plan.pad_frames > 0 {
                let last_frame = x.narrow(2, num_frames - 1, 1)?;
                let mut parts: Vec<&Tensor> = Vec::with_capacity(1 + plan.pad_frames);
                parts.push(x);
                for _ in 0..plan.pad_frames {
                    parts.push(&last_frame);
                }
                cat(s, &parts, 2)?
            } else {
                x.clone()
            };

            let mut clip_moments = Vec::with_capacity(plan.num_clips);
            for c in 0..plan.num_clips {
                let m = match s.scope(|cs| -> strassen::Result<Result<Tensor>> {
                    let clip = x_padded
                        .narrow(2, c * plan.clip_length, plan.clip_length)?
                        .contiguous(cs)?;
                    Ok(self.encode_clip(cs, &clip, use_tiling))
                })? {
                    Ok(t) => t,
                    Err(e) => return Ok(Err(e)),
                };
                clip_moments.push(m);
            }

            let refs: Vec<&Tensor> = clip_moments.iter().collect();
            let all_moments = if refs.len() == 1 {
                clip_moments.into_iter().next().unwrap()
            } else {
                cat(s, &refs, 2)?
            };

            let final_moments = if plan.token_drop > 0 {
                let t_lat = all_moments.dim(2)?;
                if t_lat <= plan.token_drop {
                    return Ok(Err(MinimaxH3Error::Geometry(format!(
                        "encoded latent length {t_lat} <= token_drop {}",
                        plan.token_drop
                    ))));
                }
                all_moments.narrow(2, 0, t_lat - plan.token_drop)?.contiguous(s)?
            } else {
                all_moments.contiguous(s)?
            };
            let mut out_p = s.alloc_persistent(final_moments.dim_vec(), final_moments.dtype())?;
            copy_into(s, &final_moments, &mut out_p)?;
            Ok(Ok(out_p))
        })??;
        Ok(out)
    }

    /// Encode a 4-D ImageNet-normalized image `[B, 3, H, W]` into 4-D posterior moments
    /// `[B, 48, H/16, W/16]` (used by `minimax-h3-image`).
    pub fn encode_image_moments(
        &self,
        ctx: &StepCtx,
        image: &Tensor,
        use_tiling: bool,
    ) -> Result<Tensor> {
        if image.ndim() != 4 {
            return Err(MinimaxH3Error::Geometry(format!(
                "H3VaeEncoder::encode_image_moments expects 4D [B, C, H, W], got {:?}",
                image.shape()
            )));
        }
        let (b, c, h, w) = (image.dim(0)?, image.dim(1)?, image.dim(2)?, image.dim(3)?);
        let x5 = image.contiguous(ctx)?.view([b, c, 1, h, w])?;
        let m5 = self.encode_moments(ctx, &x5, use_tiling)?;
        let (mc, mh, mw) = (m5.dim(1)?, m5.dim(3)?, m5.dim(4)?);
        Ok(m5.contiguous(ctx)?.view([b, mc, mh, mw])?)
    }

    /// Full MiniMax-H3 condition-encoding pipeline (`encode_vae_condition`):
    /// ImageNet-normalized pixels `[B, 3, T, H, W]` -> `encode_moments` -> deterministic posterior
    /// sample (`seed`, canonically [`CONDITION_POSTERIOR_SEED`] = `42`) -> IEEE-754 FP16 round-trip
    /// -> per-channel `(z - latents_mean) / latents_std`.
    pub fn encode_condition(
        &self,
        ctx: &StepCtx,
        x_normalized: &Tensor,
        use_tiling: bool,
        seed: Option<u64>,
    ) -> Result<Tensor> {
        let moments = self.encode_moments(ctx, x_normalized, use_tiling)?;
        let sampled =
            sample_posterior_tensor(ctx, &moments, seed.unwrap_or(CONDITION_POSTERIOR_SEED))?;
        let rounded = round_trip_f16_tensor(ctx, &sampled)?;
        let stats = self.config.latent_stats()?;
        stats.normalize_tensor(ctx, &rounded)
    }
}
