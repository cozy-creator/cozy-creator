//! Apache/MIT-clean **`DC-AE-V` (`dc-ae-v-1.0-f32t4c32`)** 3D video encoder and decoder
//! (`#![forbid(unsafe_code)]`).
//!
//! This is the **default** Hy-Nomas video codec (`DecoderKind::DcAeV`), providing a 100%
//! commercially clean Apache/MIT encoder (for I2V 120× repeated-frame reference seeding) and
//! decoder (with temporal chunking, optional spatial tiling, and `ctx.scoped_out` per block so
//! 720p decodes cleanly inside 24 GB VRAM).
//!
//! Architecture (`f32t4c32`, compression `32×` spatial, `4×` temporal, `32` latent channels):
//! - `width_list = [128, 256, 512, 512, 1024, 1024, 1024]`
//! - `depth_list = [0, 5, 10, 4, 4, 4, 4]`
//! - Encoder (`169` tensors): `project_in` (`ConvPixelUnshuffle s=2,t=1`) -> stages `1..=6`
//!   (each stage has `depth` `ResBlock3d`s with `RMSNorm3d` + `SiLU` and, for stages `1..=5`, a
//!   residual `ConvPixelUnshuffle` + `ChannelAveraging` downsample: `s=2,t=1` on stages `1..=4`,
//!   `s=1,t=4` on stage `5`) -> `project_out` (`Conv3d(1024 -> 32, k=3)`).
//! - Decoder (`171` tensors): `project_in` (`Conv3d(32 -> 1024, k=3)`) -> reverse stages `6..=1`
//!   (residual `ConvPixelShuffle` + `ChannelDuplicating` upsample on stages `5..=1`, followed by
//!   `depth` `ResBlock3d`s) -> `project_out` (`RMSNorm3d` -> `SiLU` -> `ConvPixelShuffle s=2,t=1`).

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{self, Conv3d, Conv3dConfig, RMSNorm};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{WeightLoader, WeightTensor};
use strassen::{Error, Result};

/// Configuration for `DC-AE-V` (`f32t4c32` canonical or tiny test variant).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DcaeVConfig {
    pub in_channels: usize,
    pub latent_channels: usize,
    /// Per-stage channel widths (canonical: `[128, 256, 512, 512, 1024, 1024, 1024]`).
    pub width_list: Vec<usize>,
    /// Per-stage residual block counts (canonical: `[0, 5, 10, 4, 4, 4, 4]`).
    pub depth_list: Vec<usize>,
    /// Per-stage `(spatial_factor, temporal_factor)` for stage transitions `0..num_stages-1`.
    pub stage_factors: Vec<(usize, usize)>,
    /// `(spatial_factor, temporal_factor)` for `encoder.project_in` and `decoder.project_out`.
    pub io_factor: (usize, usize),
    /// Temporal chunk length in pixel frames (`40` canonical = `10` latent frames).
    pub temporal_chunk_frames: usize,
}

impl Default for DcaeVConfig {
    fn default() -> Self {
        Self::f32t4c32()
    }
}

impl DcaeVConfig {
    /// Canonical `dc-ae-v-1.0-f32t4c32` configuration (`169` encoder + `171` decoder = `340` tensors).
    pub fn f32t4c32() -> Self {
        Self {
            in_channels: 3,
            latent_channels: 32,
            width_list: vec![128, 256, 512, 512, 1024, 1024, 1024],
            depth_list: vec![0, 5, 10, 4, 4, 4, 4],
            stage_factors: vec![(2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (1, 4)],
            io_factor: (2, 1),
            temporal_chunk_frames: 40,
        }
    }

    /// Tiny synthetic DC-AE-V (`spatial = 4`, `temporal = 2`, `latent_channels = 4`) for fast CPU tests.
    pub fn tiny_test() -> Self {
        Self {
            in_channels: 3,
            latent_channels: 4,
            width_list: vec![8, 8, 16],
            depth_list: vec![0, 1, 1],
            stage_factors: vec![(2, 1), (2, 2)],
            io_factor: (2, 1),
            temporal_chunk_frames: 4,
        }
    }

    /// Total spatial downsampling/upsampling factor (`32` canonical, `4` tiny).
    pub fn spatial_compression(&self) -> usize {
        let mut s = self.io_factor.0;
        for (sid, &d) in self.depth_list.iter().enumerate() {
            if sid + 1 < self.width_list.len() && d > 0 {
                s *= self.stage_factors[sid].0;
            }
        }
        s
    }

    /// Total temporal downsampling/upsampling factor (`4` canonical, `2` tiny).
    pub fn temporal_compression(&self) -> usize {
        let mut t = self.io_factor.1;
        for (sid, &d) in self.depth_list.iter().enumerate() {
            if sid + 1 < self.width_list.len() && d > 0 {
                t *= self.stage_factors[sid].1;
            }
        }
        t
    }

    pub fn entry_width(&self) -> usize {
        if self.depth_list[0] > 0 {
            self.width_list[0]
        } else {
            self.width_list[1]
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.width_list.len() < 2
            || self.width_list.len() != self.depth_list.len()
            || self.stage_factors.len() + 1 != self.width_list.len()
        {
            return Err(Error::Config(
                "DcaeVConfig width_list, depth_list, and stage_factors length mismatch".into(),
            ));
        }
        Ok(())
    }
}

/// Tiling settings for low-VRAM `DC-AE-V` encoding/decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DcaeVTileConfig {
    /// Latent frames per temporal decode/encode chunk (`10` canonical = 40 pixel frames).
    pub temporal_tile_latents: usize,
    /// Optional spatial tile size in latent units (`None` = full frame; e.g. `Some(16)` for low-VRAM tiling).
    pub spatial_tile_latents: Option<usize>,
    /// Overlap in latent units when spatial tiling is active.
    pub spatial_overlap_latents: usize,
}

impl Default for DcaeVTileConfig {
    fn default() -> Self {
        // Safe 24 GB VRAM defaults: 2 latent frames (8 pixel frames) × 8×8 latent tiles (256×256 px)
        // keeps peak DC-AE-V decode/encode activation memory well under 512 MiB at 720p/1080p.
        Self {
            temporal_tile_latents: 2,
            spatial_tile_latents: Some(8),
            spatial_overlap_latents: 2,
        }
    }
}

impl DcaeVTileConfig {
    /// Select a VRAM-appropriate temporal & spatial tiling configuration for `DC-AE-V` (`f32t4c32`):
    /// - `>= 64 GiB` VRAM (H100 / H200 / B200): canonical `10`-latent-frame (40-frame) chunks with
    ///   no spatial tiling (`spatial_tile_latents = None`).
    /// - `>= 32 GiB` VRAM (RTX 5090 / L40S / A6000): `4`-latent-frame (16-frame) chunks with no
    ///   spatial tiling (`spatial_tile_latents = None`).
    /// - `>= 20 GiB` VRAM (24 GB RTX 4090 / 3090): `2`-latent-frame chunks with `16×16` latent
    ///   (`512×512` px) spatial tiles (`4×` fewer tiles than `256×256`).
    /// - `< 20 GiB` VRAM (12–16 GB GPUs / CPU `0`): conservative [`Self::default`] (`256×256` px).
    pub fn for_vram(vram_bytes: u64) -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        if vram_bytes >= 64 * GIB {
            Self {
                temporal_tile_latents: 10,
                spatial_tile_latents: None,
                spatial_overlap_latents: 0,
            }
        } else if vram_bytes >= 32 * GIB {
            Self {
                temporal_tile_latents: 4,
                spatial_tile_latents: None,
                spatial_overlap_latents: 0,
            }
        } else if vram_bytes >= 20 * GIB {
            Self {
                temporal_tile_latents: 2,
                spatial_tile_latents: Some(16),
                spatial_overlap_latents: 2,
            }
        } else {
            Self::default()
        }
    }
}

/// Channel-wise 3D RMSNorm with affine `weight` and `bias` (`RMSNorm3d` in `autoencoder_dcae_v.py`).
#[derive(Debug, Clone)]
pub struct RmsNorm3d {
    pub channels: usize,
    pub eps: f32,
    pub norm: RMSNorm,
    pub bias: WeightTensor,
}

impl RmsNorm3d {
    fn load(loader: &WeightLoader, name: &str, channels: usize) -> Result<Self> {
        let pp = loader.pp(name);
        let norm = loader.rms_norm(name, channels, 1e-5)?;
        let bias = pp.tensor("bias", [channels])?;
        Ok(Self {
            channels,
            eps: 1e-5,
            norm,
            bias,
        })
    }

    /// Normalize `[B, C, T, H, W]` over channel axis `C` with affine `weight` and `bias`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let n_spatial = b * t * h * w;
        // [B, C, T, H, W] -> [B, T, H, W, C] -> [N, C]
        let x_last = x
            .permute(&[0, 2, 3, 4, 1])?
            .contiguous(ctx)?
            .view([n_spatial, c])?;
        let normed = self.norm.forward(ctx, &x_last)?;
        let mut out_4d = normed
            .view([b, t, h * w, c])?
            .permute(&[0, 3, 1, 2])?
            .contiguous(ctx)?;
        let bias_t = self.bias.as_tensor();
        let bias_cast = if bias_t.dtype() == out_4d.dtype() {
            bias_t.view([1, c])?
        } else {
            nn::to_dtype(ctx, bias_t, out_4d.dtype())?.view([1, c])?
        };
        if b == 1 {
            nn::broadcast_channel_add_in_place(ctx, &mut out_4d, &bias_cast)?;
        } else {
            for bi in 0..b {
                let mut xb = out_4d.narrow(0, bi, 1)?;
                nn::broadcast_channel_add_in_place(ctx, &mut xb, &bias_cast)?;
            }
        }
        out_4d.view([b, c, t, h, w])
    }
}

/// 3D pixel unshuffle (`[B, C, T, H, W] -> [B, C * tf * s * s, T / tf, H / s, W / s]`),
/// staged with max tensor rank <= 6 for Strassen GPU compatibility.
pub fn pixel_unshuffle_3d(
    ctx: &StepCtx,
    x: &Tensor,
    spatial_factor: usize,
    temporal_factor: usize,
) -> Result<Tensor> {
    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    if !t.is_multiple_of(temporal_factor)
        || !h.is_multiple_of(spatial_factor)
        || !w.is_multiple_of(spatial_factor)
    {
        return Err(Error::Config(format!(
            "pixel_unshuffle_3d shape ({t}, {h}, {w}) not divisible by (t={temporal_factor}, s={spatial_factor})"
        )));
    }
    let nt = t / temporal_factor;
    let nh = h / spatial_factor;
    let nw = w / spatial_factor;

    // Stage 1: fold temporal_factor into channel dim: [B, C, nt, tf, H*W] -> [B, C*tf, nt, H, W]
    let cur = if temporal_factor > 1 {
        x.contiguous(ctx)?
            .view([b, c, nt, temporal_factor, h * w])?
            .permute(&[0, 1, 3, 2, 4])?
            .contiguous(ctx)?
            .view([b, c * temporal_factor, nt, h, w])?
    } else {
        x.contiguous(ctx)?
    };
    let c_t = c * temporal_factor;

    // Stage 2: fold spatial_factor x spatial_factor into channel dim (rank <= 6).
    if spatial_factor > 1 {
        cur.permute(&[0, 1, 3, 4, 2])? // [B, C_t, H, W, nt]
            .contiguous(ctx)?
            .view([b * c_t, nh, spatial_factor, nw, spatial_factor, nt])?
            .permute(&[0, 2, 4, 5, 1, 3])? // [B*C_t, s, s, nt, nh, nw]
            .contiguous(ctx)?
            .view([b, c_t * spatial_factor * spatial_factor, nt, nh, nw])
    } else {
        Ok(cur)
    }
}

/// 3D pixel shuffle (`[B, C, T, H, W] -> [B, C / (tf * s * s), T * tf, H * s, W * s]`),
/// staged with max tensor rank <= 6 for Strassen GPU compatibility.
pub fn pixel_shuffle_3d(
    ctx: &StepCtx,
    x: &Tensor,
    spatial_factor: usize,
    temporal_factor: usize,
) -> Result<Tensor> {
    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let ratio = temporal_factor * spatial_factor * spatial_factor;
    if !c.is_multiple_of(ratio) {
        return Err(Error::Config(format!(
            "pixel_shuffle_3d channels {c} not divisible by ratio {ratio}"
        )));
    }
    let out_c = c / ratio;
    let c_t = out_c * temporal_factor;

    // Stage 1: unfold spatial_factor x spatial_factor (rank <= 6).
    let cur = if spatial_factor > 1 {
        x.contiguous(ctx)?
            .view([b * c_t, spatial_factor, spatial_factor, t, h, w])?
            .permute(&[0, 3, 4, 1, 5, 2])? // [B*C_t, T, H, s, W, s]
            .contiguous(ctx)?
            .view([b, out_c, temporal_factor, t, (h * spatial_factor) * (w * spatial_factor)])?
    } else {
        x.contiguous(ctx)?
            .view([b, out_c, temporal_factor, t, h * w])?
    };

    // Stage 2: unfold temporal_factor (rank 5).
    let out_h = h * spatial_factor;
    let out_w = w * spatial_factor;
    if temporal_factor > 1 {
        cur.permute(&[0, 1, 3, 2, 4])? // [B, out_c, T, tf, out_h*out_w]
            .contiguous(ctx)?
            .view([b, out_c, t * temporal_factor, out_h, out_w])
    } else {
        cur.view([b, out_c, t, out_h, out_w])
    }
}

/// Residual 3D Conv block (`conv1(bias) -> SiLU -> conv2(no_bias) -> RMSNorm3d + identity`).
#[derive(Debug, Clone)]
pub struct DcaeVResBlock3d {
    pub conv1: Conv3d,
    pub conv2: Conv3d,
    pub norm2: RmsNorm3d,
}

impl DcaeVResBlock3d {
    fn load(loader: &WeightLoader, channels: usize) -> Result<Self> {
        let main = loader.pp("main");
        let c1_cfg = Conv3dConfig::symmetric(channels, channels, (3, 3, 3), (1, 1, 1))
            .with_bias(true);
        let c2_cfg = Conv3dConfig::symmetric(channels, channels, (3, 3, 3), (1, 1, 1))
            .with_bias(false);
        Ok(Self {
            conv1: main.conv3d("conv1.conv", c1_cfg)?,
            conv2: main.conv3d("conv2.conv", c2_cfg)?,
            norm2: RmsNorm3d::load(&main.pp("conv2"), "norm", channels)?,
        })
    }

    /// Execute inside `ctx.scoped_out` so intermediate conv buffers are freed immediately!
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let shape = x.shape().to_vec();
        let dtype = x.dtype();
        ctx.scoped_out(shape.as_slice(), dtype, |s, out| {
            let h = self.conv1.forward(s, x)?;
            let h = nn::silu(s, &h)?;
            let h = self.conv2.forward(s, &h)?;
            let mut h = self.norm2.forward(s, &h)?;
            nn::add_in_place(s, &mut h, x)?;
            nn::copy_into(s, &h, out)
        })
    }
}

/// Downsample block: `Conv3d -> pixel_unshuffle_3d`, optionally with `ChannelAveraging` shortcut.
#[derive(Debug, Clone)]
pub struct DcaeVDownsample3d {
    pub in_channels: usize,
    pub out_channels: usize,
    pub spatial_factor: usize,
    pub temporal_factor: usize,
    pub has_shortcut: bool,
    pub conv: Conv3d,
}

impl DcaeVDownsample3d {
    fn load(
        loader: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        spatial_factor: usize,
        temporal_factor: usize,
        has_shortcut: bool,
    ) -> Result<Self> {
        let ratio = spatial_factor * spatial_factor * temporal_factor;
        let conv_out = out_channels / ratio;
        let cfg = Conv3dConfig::symmetric(in_channels, conv_out, (3, 3, 3), (1, 1, 1))
            .with_bias(true);
        let conv = if has_shortcut {
            loader.conv3d("main.conv.conv", cfg)?
        } else {
            loader.conv3d("conv.conv", cfg)?
        };
        Ok(Self {
            in_channels,
            out_channels,
            spatial_factor,
            temporal_factor,
            has_shortcut,
            conv,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, _, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let nt = t / self.temporal_factor;
        let nh = h / self.spatial_factor;
        let nw = w / self.spatial_factor;
        ctx.scoped_out([b, self.out_channels, nt, nh, nw], x.dtype(), |s, out| {
            let main = self.conv.forward(s, x)?;
            let mut main =
                pixel_unshuffle_3d(s, &main, self.spatial_factor, self.temporal_factor)?;
            if self.has_shortcut {
                let sc = channel_averaging_unshuffle_3d(
                    s,
                    x,
                    self.out_channels,
                    self.spatial_factor,
                    self.temporal_factor,
                )?;
                nn::add_in_place(s, &mut main, &sc)?;
            }
            nn::copy_into(s, &main, out)
        })
    }
}

/// Upsample block: `Conv3d -> pixel_shuffle_3d`, optionally with `ChannelDuplicating` shortcut.
#[derive(Debug, Clone)]
pub struct DcaeVUpsample3d {
    pub in_channels: usize,
    pub out_channels: usize,
    pub spatial_factor: usize,
    pub temporal_factor: usize,
    pub has_shortcut: bool,
    pub conv: Conv3d,
}

impl DcaeVUpsample3d {
    fn load(
        loader: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        spatial_factor: usize,
        temporal_factor: usize,
        has_shortcut: bool,
    ) -> Result<Self> {
        let ratio = spatial_factor * spatial_factor * temporal_factor;
        let conv_out = out_channels * ratio;
        let cfg = Conv3dConfig::symmetric(in_channels, conv_out, (3, 3, 3), (1, 1, 1))
            .with_bias(true);
        let conv = if has_shortcut {
            loader.conv3d("main.conv.conv", cfg)?
        } else {
            loader.conv3d("conv.conv", cfg)?
        };
        Ok(Self {
            in_channels,
            out_channels,
            spatial_factor,
            temporal_factor,
            has_shortcut,
            conv,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, _, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let nt = t * self.temporal_factor;
        let nh = h * self.spatial_factor;
        let nw = w * self.spatial_factor;
        ctx.scoped_out([b, self.out_channels, nt, nh, nw], x.dtype(), |s, out| {
            let main = self.conv.forward(s, x)?;
            let mut main = pixel_shuffle_3d(s, &main, self.spatial_factor, self.temporal_factor)?;
            if self.has_shortcut {
                let sc = channel_duplicating_shuffle_3d(
                    s,
                    x,
                    self.out_channels,
                    self.spatial_factor,
                    self.temporal_factor,
                )?;
                nn::add_in_place(s, &mut main, &sc)?;
            }
            nn::copy_into(s, &main, out)
        })
    }
}

/// One encoder stage (`depth` residual blocks + optional trailing downsample).
#[derive(Debug, Clone)]
pub struct DcaeVEncoderStage {
    pub blocks: Vec<DcaeVResBlock3d>,
    pub downsample: Option<DcaeVDownsample3d>,
}

/// One decoder stage (optional leading upsample + `depth` residual blocks).
#[derive(Debug, Clone)]
pub struct DcaeVDecoderStage {
    pub upsample: Option<DcaeVUpsample3d>,
    pub blocks: Vec<DcaeVResBlock3d>,
}

/// Clean Apache/MIT `DC-AE-V` Encoder (`169` tensors canonical).
#[derive(Debug, Clone)]
pub struct DcaeVEncoder {
    pub config: DcaeVConfig,
    pub project_in: DcaeVDownsample3d,
    pub stages: Vec<DcaeVEncoderStage>,
    pub project_out: Conv3d,
}

impl DcaeVEncoder {
    pub fn load(config: &DcaeVConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let num_stages = config.width_list.len();
        let entry_w = config.entry_width();
        let project_in = DcaeVDownsample3d::load(
            &loader.pp("project_in"),
            config.in_channels,
            entry_w,
            config.io_factor.0,
            config.io_factor.1,
            false,
        )?;
        let mut stages = Vec::with_capacity(num_stages);
        for sid in 0..num_stages {
            let w = config.width_list[sid];
            let d = config.depth_list[sid];
            let stage_pp = loader.pp(format!("stages.{sid}.op_list"));
            let mut blocks = Vec::with_capacity(d);
            for op in 0..d {
                blocks.push(DcaeVResBlock3d::load(&stage_pp.pp(op.to_string()), w)?);
            }
            let downsample = if sid + 1 < num_stages && d > 0 {
                let (sf, tf) = config.stage_factors[sid];
                Some(DcaeVDownsample3d::load(
                    &stage_pp.pp(d.to_string()),
                    w,
                    config.width_list[sid + 1],
                    sf,
                    tf,
                    true,
                )?)
            } else {
                None
            };
            stages.push(DcaeVEncoderStage { blocks, downsample });
        }
        let project_out_cfg = Conv3dConfig::symmetric(
            *config.width_list.last().unwrap(),
            config.latent_channels,
            (3, 3, 3),
            (1, 1, 1),
        )
        .with_bias(true);
        let project_out = loader.conv3d("project_out.conv", project_out_cfg)?;

        Ok(Self {
            config: config.clone(),
            project_in,
            stages,
            project_out,
        })
    }

    /// Encode RGB video `[B, 3, T, H, W]` (in `[-1, 1]`) -> latents `[B, C_lat, T/tf, H/sf, W/sf]`.
    ///
    /// Ping-pongs activations through compact persistent buffers inside `ctx.scope` after every
    /// ResBlock / Downsample so bump-arena scratch never accumulates across the 37-block stack.
    pub fn encode(&self, ctx: &StepCtx, video: &Tensor) -> Result<Tensor> {
        let mut h = persist_in_scope(ctx, |s| self.project_in.forward(s, video))?;
        for stage in &self.stages {
            if stage.blocks.is_empty() && stage.downsample.is_none() {
                continue;
            }
            for blk in &stage.blocks {
                h = persist_in_scope(ctx, |s| blk.forward(s, &h))?;
            }
            if let Some(down) = &stage.downsample {
                h = persist_in_scope(ctx, |s| down.forward(s, &h))?;
            }
        }
        persist_in_scope(ctx, |s| self.project_out.forward(s, &h))
    }

    /// Encode with temporal chunking (`tile.temporal_tile_latents`) wrapped in `ctx.scope`
    /// per chunk to bound peak VRAM.
    pub fn encode_tiled(
        &self,
        ctx: &StepCtx,
        video: &Tensor,
        tile: DcaeVTileConfig,
    ) -> Result<Tensor> {
        let t_comp = self.config.temporal_compression();
        let t_frames = video.dim(2)?;
        if !t_frames.is_multiple_of(t_comp) {
            return Err(Error::Config(format!(
                "DcaeVEncoder video frames {t_frames} must be divisible by temporal_compression {t_comp}"
            )));
        }
        let chunk_frames = (tile.temporal_tile_latents.max(1)) * t_comp;
        if t_frames <= chunk_frames {
            return self.encode(ctx, video);
        }
        let mut chunks = Vec::new();
        let mut t0 = 0usize;
        while t0 < t_frames {
            let len = chunk_frames.min(t_frames - t0);
            let chunk = ctx.scope(|s| {
                let sub = video.narrow(2, t0, len)?.contiguous(s)?;
                self.encode(s, &sub)
            })?;
            chunks.push(chunk);
            t0 += len;
        }
        let refs: Vec<&Tensor> = chunks.iter().collect();
        persist_in_scope(ctx, |s| nn::cat(s, &refs, 2))
    }

    /// I2V reference image seeding (`reference_image.py`): repeat a single normalized RGB frame
    /// `[B, 3, 1, H, W]` `num_frames` times (e.g. `120` frames = 5s @ 24 fps) and encode into
    /// `[B, 32, num_frames / 4, H / 32, W / 32]` with no extra scaling factor.
    ///
    /// Repeats per temporal chunk inside `ctx.scope` rather than materializing all `num_frames`
    /// pixel frames in GPU scratch simultaneously.
    pub fn encode_repeated_reference_image(
        &self,
        ctx: &StepCtx,
        image_frame: &Tensor,
        num_frames: usize,
        tile: DcaeVTileConfig,
    ) -> Result<Tensor> {
        if image_frame.ndim() != 5 || image_frame.dim(2)? != 1 {
            return Err(Error::Config(format!(
                "DcaeVEncoder::encode_repeated_reference_image expects [B, 3, 1, H, W], got {:?}",
                image_frame.shape()
            )));
        }
        let t_comp = self.config.temporal_compression();
        if !num_frames.is_multiple_of(t_comp) {
            return Err(Error::Config(format!(
                "DcaeVEncoder::encode_repeated_reference_image num_frames {num_frames} must be divisible by temporal_compression {t_comp}"
            )));
        }
        let chunk_frames = (tile.temporal_tile_latents.max(1)) * t_comp;
        let mut chunks = Vec::new();
        let mut remaining = num_frames;
        while remaining > 0 {
            let len = chunk_frames.min(remaining);
            let lat_chunk = ctx.scope(|s| {
                let repeated: Vec<Tensor> = (0..len).map(|_| image_frame.clone()).collect();
                let refs: Vec<&Tensor> = repeated.iter().collect();
                let clip = nn::cat(s, &refs, 2)?;
                self.encode(s, &clip)
            })?;
            chunks.push(lat_chunk);
            remaining -= len;
        }
        if chunks.len() == 1 {
            return Ok(chunks.pop().unwrap());
        }
        let refs: Vec<&Tensor> = chunks.iter().collect();
        persist_in_scope(ctx, |s| nn::cat(s, &refs, 2))
    }
}

/// Clean Apache/MIT `DC-AE-V` Decoder (`171` tensors canonical) — default commercial-safe decoder.
#[derive(Debug, Clone)]
pub struct DcaeVDecoder {
    pub config: DcaeVConfig,
    pub project_in: Conv3d,
    pub stages: Vec<DcaeVDecoderStage>,
    pub project_out_norm: RmsNorm3d,
    pub project_out_up: DcaeVUpsample3d,
}

impl DcaeVDecoder {
    pub fn load(config: &DcaeVConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let num_stages = config.width_list.len();
        let project_in_cfg = Conv3dConfig::symmetric(
            config.latent_channels,
            *config.width_list.last().unwrap(),
            (3, 3, 3),
            (1, 1, 1),
        )
        .with_bias(true);
        let project_in = loader.conv3d("project_in.conv", project_in_cfg)?;

        // Match `DCAEVDecoder` indexing: `stages.{sid}` runs in reverse (`num_stages-1 ..= 0`).
        let mut stages = Vec::with_capacity(num_stages);
        for sid in 0..num_stages {
            let w = config.width_list[sid];
            let d = config.depth_list[sid];
            let stage_pp = loader.pp(format!("stages.{sid}.op_list"));
            let mut op_offset = 0usize;
            let upsample = if sid + 1 < num_stages && d > 0 {
                let (sf, tf) = config.stage_factors[sid];
                op_offset = 1;
                Some(DcaeVUpsample3d::load(
                    &stage_pp.pp("0"),
                    config.width_list[sid + 1],
                    w,
                    sf,
                    tf,
                    true,
                )?)
            } else {
                None
            };
            let mut blocks = Vec::with_capacity(d);
            for k in 0..d {
                blocks.push(DcaeVResBlock3d::load(
                    &stage_pp.pp((op_offset + k).to_string()),
                    w,
                )?);
            }
            stages.push(DcaeVDecoderStage { upsample, blocks });
        }

        let entry_w = config.entry_width();
        let pout_pp = loader.pp("project_out.op_list");
        let project_out_norm = RmsNorm3d::load(&pout_pp, "0", entry_w)?;
        let project_out_up = DcaeVUpsample3d::load(
            &pout_pp.pp("2"),
            entry_w,
            config.in_channels,
            config.io_factor.0,
            config.io_factor.1,
            false,
        )?;

        Ok(Self {
            config: config.clone(),
            project_in,
            stages,
            project_out_norm,
            project_out_up,
        })
    }

    /// Decode a latent chunk `[B, C_lat, T_lat, H_lat, W_lat]` -> RGB `[B, 3, T, H, W]`.
    ///
    /// Ping-pongs activations through compact persistent buffers inside `ctx.scope` after every
    /// Upsample / ResBlock so bump-arena scratch never accumulates across the 37-block decoder.
    pub fn decode_chunk(&self, ctx: &StepCtx, latents: &Tensor) -> Result<Tensor> {
        let mut h = persist_in_scope(ctx, |s| self.project_in.forward(s, latents))?;
        for stage in self.stages.iter().rev() {
            if stage.upsample.is_none() && stage.blocks.is_empty() {
                continue;
            }
            if let Some(up) = &stage.upsample {
                h = persist_in_scope(ctx, |s| up.forward(s, &h))?;
            }
            for blk in &stage.blocks {
                h = persist_in_scope(ctx, |s| blk.forward(s, &h))?;
            }
        }
        persist_in_scope(ctx, |s| {
            let h = self.project_out_norm.forward(s, &h)?;
            let h = nn::silu(s, &h)?;
            self.project_out_up.forward(s, &h)
        })
    }

    /// Decode with temporal chunking and spatial overlap tiling so 720p fits cleanly in 24 GB VRAM.
    pub fn decode(&self, ctx: &StepCtx, latents: &Tensor, tile: DcaeVTileConfig) -> Result<Tensor> {
        let (b, _, t_lat, h_lat, w_lat) = (
            latents.dim(0)?,
            latents.dim(1)?,
            latents.dim(2)?,
            latents.dim(3)?,
            latents.dim(4)?,
        );
        let chunk_t = tile.temporal_tile_latents.max(1);
        if t_lat <= chunk_t {
            return self.decode_spatial_tiled(ctx, latents, tile);
        }
        let sf = self.config.spatial_compression();
        let tf = self.config.temporal_compression();
        let out_t = t_lat * tf;
        let out_h = h_lat * sf;
        let out_w = w_lat * sf;
        let c_out = self.config.in_channels;
        let hw = out_h * out_w;
        let mut assembled = vec![0.0_f32; b * c_out * out_t * hw];

        let mut t0 = 0usize;
        while t0 < t_lat {
            let len = chunk_t.min(t_lat - t0);
            let chunk_vals = ctx.scope(|s| {
                let sub = latents.narrow(2, t0, len)?.contiguous(s)?;
                let dec = self.decode_spatial_tiled(s, &sub, tile)?;
                s.to_host_f32(&dec)
            })?;
            let ct = len * tf;
            let dst_t0 = t0 * tf;
            for bi in 0..b {
                for ci in 0..c_out {
                    for ti in 0..ct {
                        let src = ((bi * c_out + ci) * ct + ti) * hw;
                        let dst = ((bi * c_out + ci) * out_t + (dst_t0 + ti)) * hw;
                        assembled[dst..dst + hw].copy_from_slice(&chunk_vals[src..src + hw]);
                    }
                }
            }
            t0 += len;
        }
        upload_5d_f32(ctx, &assembled, [b, c_out, out_t, out_h, out_w], latents.dtype())
    }

    fn decode_spatial_tiled(
        &self,
        ctx: &StepCtx,
        latents: &Tensor,
        tile: DcaeVTileConfig,
    ) -> Result<Tensor> {
        let (b, _, t_lat, h_lat, w_lat) = (
            latents.dim(0)?,
            latents.dim(1)?,
            latents.dim(2)?,
            latents.dim(3)?,
            latents.dim(4)?,
        );
        let Some(tile_lat) = tile.spatial_tile_latents else {
            return self.decode_chunk(ctx, latents);
        };
        if h_lat <= tile_lat && w_lat <= tile_lat {
            return self.decode_chunk(ctx, latents);
        }
        let ov = tile.spatial_overlap_latents.min(tile_lat / 2);
        let step = (tile_lat - ov).max(1);
        let sf = self.config.spatial_compression();
        let tf = self.config.temporal_compression();
        let out_t = t_lat * tf;
        let out_h = h_lat * sf;
        let out_w = w_lat * sf;
        let c_out = self.config.in_channels;

        let mut acc = vec![0.0_f64; b * c_out * out_t * out_h * out_w];
        let mut wsum = vec![0.0_f64; out_h * out_w];

        let mut y0 = 0usize;
        loop {
            let y1 = (y0 + tile_lat).min(h_lat);
            let ty0 = y1.saturating_sub(tile_lat);
            let th = y1 - ty0;
            let mut x0 = 0usize;
            loop {
                let x1 = (x0 + tile_lat).min(w_lat);
                let tx0 = x1.saturating_sub(tile_lat);
                let tw = x1 - tx0;

                ctx.scope(|s| {
                    let sub = latents
                        .narrow(3, ty0, th)?
                        .narrow(4, tx0, tw)?
                        .contiguous(s)?;
                    let dec = self.decode_chunk(s, &sub)?;
                    let vals = s.to_host_f32(&dec)?;
                    let ph = th * sf;
                    let pw = tw * sf;
                    let ov_px = ov * sf;

                    for py in 0..ph {
                        let gy = ty0 * sf + py;
                        let wy = linear_feather(py, ph, ty0 > 0, y1 < h_lat, ov_px);
                        for px in 0..pw {
                            let gx = tx0 * sf + px;
                            let wx = linear_feather(px, pw, tx0 > 0, x1 < w_lat, ov_px);
                            let wt = wy * wx;
                            wsum[gy * out_w + gx] += wt;
                            for bi in 0..b {
                                for ci in 0..c_out {
                                    for ti in 0..out_t {
                                        let src =
                                            ((((bi * c_out + ci) * out_t + ti) * ph + py) * pw)
                                                + px;
                                        let dst =
                                            ((((bi * c_out + ci) * out_t + ti) * out_h + gy)
                                                * out_w)
                                                + gx;
                                        acc[dst] += f64::from(vals[src]) * wt;
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                })?;

                if x1 >= w_lat {
                    break;
                }
                x0 += step;
            }
            if y1 >= h_lat {
                break;
            }
            y0 += step;
        }

        let mut out_vals = vec![0.0_f32; acc.len()];
        for bi in 0..b {
            for ci in 0..c_out {
                for ti in 0..out_t {
                    for gy in 0..out_h {
                        for gx in 0..out_w {
                            let idx = ((((bi * c_out + ci) * out_t + ti) * out_h + gy) * out_w) + gx;
                            let denom = wsum[gy * out_w + gx].max(1e-12);
                            out_vals[idx] = (acc[idx] / denom) as f32;
                        }
                    }
                }
            }
        }
        upload_5d_f32(ctx, &out_vals, [b, c_out, out_t, out_h, out_w], latents.dtype())
    }
}

/// Combined Apache/MIT-clean `DC-AE-V` autoencoder (`encoder.*` + `decoder.*`, `340` tensors canonical).
#[derive(Debug, Clone)]
pub struct DcaeV {
    pub config: DcaeVConfig,
    pub encoder: Option<DcaeVEncoder>,
    pub decoder: Option<DcaeVDecoder>,
}

impl DcaeV {
    /// Load both `encoder.*` and `decoder.*` from a `DC-AE-V` checkpoint (`340` tensors).
    pub fn load_full(config: &DcaeVConfig, loader: &WeightLoader) -> Result<Self> {
        let encoder = DcaeVEncoder::load(config, &loader.pp("encoder"))?;
        let decoder = DcaeVDecoder::load(config, &loader.pp("decoder"))?;
        Ok(Self {
            config: config.clone(),
            encoder: Some(encoder),
            decoder: Some(decoder),
        })
    }

    /// Load only `encoder.*` (`169` tensors, e.g. for I2V seeding alongside opt-in PixelUMM).
    pub fn load_encoder_only(config: &DcaeVConfig, loader: &WeightLoader) -> Result<Self> {
        let encoder = DcaeVEncoder::load(config, &loader.pp("encoder"))?;
        Ok(Self {
            config: config.clone(),
            encoder: Some(encoder),
            decoder: None,
        })
    }

    /// Load only `decoder.*` (`171` tensors).
    pub fn load_decoder_only(config: &DcaeVConfig, loader: &WeightLoader) -> Result<Self> {
        let decoder = DcaeVDecoder::load(config, &loader.pp("decoder"))?;
        Ok(Self {
            config: config.clone(),
            encoder: None,
            decoder: Some(decoder),
        })
    }
}

// ============================================================================
// Internal helpers
// ============================================================================

fn channel_averaging_unshuffle_3d(
    ctx: &StepCtx,
    x: &Tensor,
    out_channels: usize,
    spatial_factor: usize,
    temporal_factor: usize,
) -> Result<Tensor> {
    let unshuffled = pixel_unshuffle_3d(ctx, x, spatial_factor, temporal_factor)?;
    let (b, c_tot, nt, nh, nw) = (
        unshuffled.dim(0)?,
        unshuffled.dim(1)?,
        unshuffled.dim(2)?,
        unshuffled.dim(3)?,
        unshuffled.dim(4)?,
    );
    let group_size = c_tot / out_channels;
    if group_size == 1 {
        return Ok(unshuffled);
    }
    let vals = ctx.to_host_f32(&unshuffled)?;
    let spatial = nt * nh * nw;
    let mut out = vec![0.0_f32; b * out_channels * spatial];
    let inv_g = 1.0_f32 / (group_size as f32);
    for bi in 0..b {
        for oc in 0..out_channels {
            let dst_base = (bi * out_channels + oc) * spatial;
            for g in 0..group_size {
                let src_base = (bi * c_tot + oc * group_size + g) * spatial;
                for i in 0..spatial {
                    out[dst_base + i] += vals[src_base + i] * inv_g;
                }
            }
        }
    }
    upload_5d_f32(ctx, &out, [b, out_channels, nt, nh, nw], x.dtype())
}

fn channel_duplicating_shuffle_3d(
    ctx: &StepCtx,
    x: &Tensor,
    out_channels: usize,
    spatial_factor: usize,
    temporal_factor: usize,
) -> Result<Tensor> {
    let (b, c_in, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let ratio = spatial_factor * spatial_factor * temporal_factor;
    let total_c = out_channels * ratio;
    let repeats = total_c / c_in;
    if repeats == 1 {
        return pixel_shuffle_3d(ctx, x, spatial_factor, temporal_factor);
    }
    let vals = ctx.to_host_f32(x)?;
    let spatial = t * h * w;
    let mut dup = vec![0.0_f32; b * total_c * spatial];
    for bi in 0..b {
        for ci in 0..c_in {
            let src = &vals[(bi * c_in + ci) * spatial..(bi * c_in + ci + 1) * spatial];
            for r in 0..repeats {
                let dst_c = ci * repeats + r;
                let dst = (bi * total_c + dst_c) * spatial;
                dup[dst..dst + spatial].copy_from_slice(src);
            }
        }
    }
    let dup_t = upload_5d_f32(ctx, &dup, [b, total_c, t, h, w], x.dtype())?;
    pixel_shuffle_3d(ctx, &dup_t, spatial_factor, temporal_factor)
}

fn linear_feather(pos: usize, len: usize, has_prev: bool, has_next: bool, overlap: usize) -> f64 {
    if overlap == 0 {
        return 1.0;
    }
    let mut w = 1.0_f64;
    if has_prev && pos < overlap {
        w = w.min(((pos + 1) as f64) / ((overlap + 1) as f64));
    }
    if has_next && pos + overlap >= len {
        let from_end = len - 1 - pos;
        w = w.min(((from_end + 1) as f64) / ((overlap + 1) as f64));
    }
    w.max(1e-6)
}

/// Run `f` inside a fresh `ctx.scope` and copy its output into a compact persistent tensor so all
/// intermediate scratch allocations inside `f` are reclaimed immediately.
fn persist_in_scope(
    ctx: &StepCtx,
    f: impl FnOnce(&StepCtx) -> Result<Tensor>,
) -> Result<Tensor> {
    ctx.scope(|s| {
        let tmp = f(s)?;
        let mut persistent = s.alloc_persistent(tmp.shape(), tmp.dtype())?;
        nn::copy_into(s, &tmp, &mut persistent)?;
        Ok(persistent)
    })
}

fn upload_5d_f32(
    ctx: &StepCtx,
    vals: &[f32],
    shape: [usize; 5],
    dtype: DType,
) -> Result<Tensor> {
    match dtype {
        DType::Bf16 => ctx.from_host_f32_as_bf16(vals, shape),
        DType::F32 => ctx.from_host_f32(vals, shape),
        other => {
            let t = ctx.from_host_f32(vals, shape)?;
            nn::to_dtype(ctx, &t, other)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dcae_v_tile_config_for_vram_scales_tiers() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(DcaeVTileConfig::for_vram(0), DcaeVTileConfig::default());
        assert_eq!(DcaeVTileConfig::for_vram(16 * GIB), DcaeVTileConfig::default());

        let t24 = DcaeVTileConfig::for_vram(24 * GIB);
        assert_eq!(t24.temporal_tile_latents, 2);
        assert_eq!(t24.spatial_tile_latents, Some(16));

        let t32 = DcaeVTileConfig::for_vram(32 * GIB);
        assert_eq!(t32.temporal_tile_latents, 4);
        assert_eq!(t32.spatial_tile_latents, None);

        let t80 = DcaeVTileConfig::for_vram(80 * GIB);
        assert_eq!(t80.temporal_tile_latents, 10);
        assert_eq!(t80.spatial_tile_latents, None);
    }
}
