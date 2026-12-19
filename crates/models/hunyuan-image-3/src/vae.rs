//! `AutoencoderKLConv3D` (32-channel, 16× spatial, 4× temporal DCAE 3D VAE) for `Hunyuan-Image-3`.
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - Split cleanly into stage-scoped `PinnedModule`s:
//!   - [`HunyuanVaeEncoder`] (`vae.encoder.*`, 120 keys) — pinned ONLY when reference pictures are supplied.
//!   - [`HunyuanVaeDecoder`] (`vae.decoder.*`, 160 keys) — pinned ONLY after denoising completes.
//! - Uses `DownsampleDCAE` (space-to-depth + channel-group mean shortcut) and `UpsampleDCAE`
//!   (depth-to-space + `repeat_interleave` shortcut).
//! - Mid-block self-attention (`mid.attn_1`, `head_dim = 1024`) uses Strassen's
//!   `nn::tiled_single_head_sdpa_bf16` (zero host round-trip on CUDA).

use strassen::nn::{
    Conv3d, Conv3dConfig, GroupNorm, add_in_place, cat, clamp_in_place, contiguous, silu,
    tiled_single_head_sdpa_bf16,
};
use strassen::ctx::StepCtx;
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, WeightLoader};
use strassen::{Error, Result};
use strassen_components::hires::{compute_tile_ranges, raised_cosine_tile_weight_1d};

use crate::config::Vae3dConfig;

/// Default spatial tile side length in latent pixels for 3D VAE tiled encode/decode
/// (`64` latents = `1024×1024 px` at `ffactor_spatial = 16`).
pub const HUNYUAN_VAE_TILE_LATENT: usize = 64;

/// Default spatial tile overlap in latent pixels for 3D VAE tiled encode/decode
/// (`16` latents = `256 px` at `ffactor_spatial = 16`).
pub const HUNYUAN_VAE_TILE_OVERLAP_LATENT: usize = 16;

/// Apply 2D `GroupNorm` over 5D `[B, C, T, H, W]` by viewing as `[B, C, T * H, W]` (mathematically
/// identical since GroupNorm reduces over `(C/G, T, H, W)`).
fn group_norm_5d(ctx: &StepCtx, gn: &GroupNorm, x: &Tensor) -> Result<Tensor> {
    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let x_c = contiguous(ctx, x)?;
    let x_4d = x_c.view([b, c, t * h, w])?;
    let y_4d = gn.forward(ctx, &x_4d)?;
    y_4d.view([b, c, t, h, w])
}

/// 3D ResNet block (`norm1 -> silu -> conv1 -> norm2 -> silu -> conv2 + shortcut`).
#[derive(Debug, Clone)]
pub struct ResnetBlock3d {
    pub norm1: GroupNorm,
    pub conv1: Conv3d,
    pub norm2: GroupNorm,
    pub conv2: Conv3d,
    pub nin_shortcut: Option<Conv3d>,
}

impl ResnetBlock3d {
    pub fn load(
        wl: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        groups: usize,
        eps: f32,
    ) -> Result<Self> {
        let norm1 = wl.group_norm("norm1", groups, in_channels, eps)?;
        let conv1 = wl.conv3d(
            "conv1",
            Conv3dConfig::symmetric(in_channels, out_channels, (3, 3, 3), (1, 1, 1)),
        )?;
        let norm2 = wl.group_norm("norm2", groups, out_channels, eps)?;
        let conv2 = wl.conv3d(
            "conv2",
            Conv3dConfig::symmetric(out_channels, out_channels, (3, 3, 3), (1, 1, 1)),
        )?;
        let nin_shortcut = if in_channels != out_channels {
            Some(wl.conv3d(
                "nin_shortcut",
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
            nin_shortcut,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, _, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let out_c = self.conv2.weight.shape[0];
        ctx.scoped_out([b, out_c, t, h, w], x.dtype(), |s, out| {
            let h1 = group_norm_5d(s, &self.norm1, x)?;
            let h1 = silu(s, &h1)?;
            let h1 = self.conv1.forward(s, &h1)?;
            let h2 = group_norm_5d(s, &self.norm2, &h1)?;
            let h2 = silu(s, &h2)?;
            let mut h2 = self.conv2.forward(s, &h2)?;
            let skip = match &self.nin_shortcut {
                Some(sc) => sc.forward(s, x)?,
                None => x.clone(),
            };
            add_in_place(s, &mut h2, &skip)?;
            strassen::nn::copy_into(s, &h2, out)
        })
    }
}

/// 3D single-head attention block (`mid.attn_1`, `1024`-dim via `tiled_single_head_sdpa_bf16`).
#[derive(Debug, Clone)]
pub struct AttnBlock3d {
    pub norm: GroupNorm,
    pub q: Conv3d,
    pub k: Conv3d,
    pub v: Conv3d,
    pub proj_out: Conv3d,
    pub channels: usize,
}

impl AttnBlock3d {
    pub fn load(wl: &WeightLoader, channels: usize, groups: usize, eps: f32) -> Result<Self> {
        let k1 = |c| Conv3dConfig::symmetric(c, c, (1, 1, 1), (0, 0, 0));
        Ok(Self {
            norm: wl.group_norm("norm", groups, channels, eps)?,
            q: wl.conv3d("q", k1(channels))?,
            k: wl.conv3d("k", k1(channels))?,
            v: wl.conv3d("v", k1(channels))?,
            proj_out: wl.conv3d("proj_out", k1(channels))?,
            channels,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let seq = t * h * w;
        let delta = ctx.scoped_out([b, c, t, h, w], x.dtype(), |s, out| {
            let xn = group_norm_5d(s, &self.norm, x)?;
            let q5 = self.q.forward(s, &xn)?;
            let k5 = self.k.forward(s, &xn)?;
            let v5 = self.v.forward(s, &xn)?;

            // [B, C, T, H, W] -> [B, C, S] -> [B, S, C] -> [B, S, 1, C]
            let q = q5.view([b, c, seq])?.transpose(1, 2)?.contiguous(s)?.view([b, seq, 1, c])?;
            let k = k5.view([b, c, seq])?.transpose(1, 2)?.contiguous(s)?.view([b, seq, 1, c])?;
            let v = v5.view([b, c, seq])?.transpose(1, 2)?.contiguous(s)?.view([b, seq, 1, c])?;
            let mut attn = s.alloc([b, seq, 1, c], x.dtype())?;
            tiled_single_head_sdpa_bf16(s, &q, &k, &v, &mut attn, 1024)?;

            // [B, S, 1, C] -> [B, S, C] -> [B, C, S] -> [B, C, T, H, W]
            let attn_5d = attn
                .view([b, seq, c])?
                .transpose(1, 2)?
                .contiguous(s)?
                .view([b, c, t, h, w])?;
            let proj = self.proj_out.forward(s, &attn_5d)?;
            strassen::nn::copy_into(s, &proj, out)
        })?;
        let mut res = x.clone();
        add_in_place(ctx, &mut res, &delta)?;
        Ok(res)
    }
}

/// Space-to-depth rearrange matching `einops.rearrange(x, "b c (f r1) (h r2) (w r3) -> b (r1 r2 r3 c) f h w")`.
///
/// Decomposed into sequential rank-≤6 views/permutes so it respects Strassen's 6D tensor rank limit
/// while preserving the exact `(r1, r2, r3, c)` channel ordering.
fn space_to_depth_3d(ctx: &StepCtx, x: &Tensor, r1: usize, r2: usize, r3: usize) -> Result<Tensor> {
    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    if !t.is_multiple_of(r1) || !h.is_multiple_of(r2) || !w.is_multiple_of(r3) {
        return Err(Error::Config(format!(
            "space_to_depth_3d: shape [{b},{c},{t},{h},{w}] not divisible by ({r1},{r2},{r3})"
        )));
    }
    let (f_out, h_out, w_out) = (t / r1, h / r2, w / r3);
    let mut cur = contiguous(ctx, x)?;
    let mut cur_c = c;
    // 1. Fold width r3 -> leading channel axis: (r3, c)
    if r3 > 1 {
        cur = cur
            .view([b, cur_c, t, h, w_out, r3])?
            .permute(&[0, 5, 1, 2, 3, 4])?
            .contiguous(ctx)?
            .view([b, r3 * cur_c, t, h, w_out])?;
        cur_c *= r3;
    }
    // 2. Fold height r2 -> leading channel axis: (r2, r3, c)
    if r2 > 1 {
        cur = cur
            .view([b, cur_c, t, h_out, r2, w_out])?
            .permute(&[0, 4, 1, 2, 3, 5])?
            .contiguous(ctx)?
            .view([b, r2 * cur_c, t, h_out, w_out])?;
        cur_c *= r2;
    }
    // 3. Fold temporal r1 -> leading channel axis: (r1, r2, r3, c)
    if r1 > 1 {
        cur = cur
            .view([b, cur_c, f_out, r1, h_out, w_out])?
            .permute(&[0, 3, 1, 2, 4, 5])?
            .contiguous(ctx)?
            .view([b, r1 * cur_c, f_out, h_out, w_out])?;
    }
    Ok(cur)
}

/// Depth-to-space rearrange matching `einops.rearrange(x, "b (r1 r2 r3 c) f h w -> b c (f r1) (h r2) (w r3)")`.
///
/// Decomposed into sequential rank-≤6 views/permutes matching `(r1, r2, r3, c)` channel ordering.
fn depth_to_space_3d(ctx: &StepCtx, x: &Tensor, r1: usize, r2: usize, r3: usize) -> Result<Tensor> {
    let (b, c_in, f_in, h_in, w_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let factor = r1 * r2 * r3;
    if !c_in.is_multiple_of(factor) {
        return Err(Error::Config(format!(
            "depth_to_space_3d: channels {c_in} not divisible by {factor}"
        )));
    }
    let mut cur = contiguous(ctx, x)?;
    let mut cur_c = c_in;
    let mut cur_f = f_in;
    let mut cur_h = h_in;
    // 1. Unfold r1 -> temporal axis
    if r1 > 1 {
        let next_c = cur_c / r1;
        cur = cur
            .view([b, r1, next_c, cur_f, cur_h, w_in])?
            .permute(&[0, 2, 3, 1, 4, 5])?
            .contiguous(ctx)?
            .view([b, next_c, cur_f * r1, cur_h, w_in])?;
        cur_c = next_c;
        cur_f *= r1;
    }
    // 2. Unfold r2 -> height axis
    if r2 > 1 {
        let next_c = cur_c / r2;
        cur = cur
            .view([b, r2, next_c, cur_f, cur_h, w_in])?
            .permute(&[0, 2, 3, 4, 1, 5])?
            .contiguous(ctx)?
            .view([b, next_c, cur_f, cur_h * r2, w_in])?;
        cur_c = next_c;
        cur_h *= r2;
    }
    // 3. Unfold r3 -> width axis
    if r3 > 1 {
        let next_c = cur_c / r3;
        cur = cur
            .view([b, r3, next_c, cur_f, cur_h, w_in])?
            .permute(&[0, 2, 3, 4, 5, 1])?
            .contiguous(ctx)?
            .view([b, next_c, cur_f, cur_h, w_in * r3])?;
    }
    Ok(cur)
}

/// Mean-pool channel groups: `[B, out_c * group_size, T, H, W] -> [B, out_c, T, H, W]`
/// matching `x.view(B, out_c, group_size, T, H, W).mean(dim=2)`.
fn channel_group_mean_5d(ctx: &StepCtx, x: &Tensor, out_c: usize, group_size: usize) -> Result<Tensor> {
    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    if c != out_c * group_size {
        return Err(Error::Config(format!(
            "channel_group_mean_5d: channels {c} != {out_c} * {group_size}"
        )));
    }
    if group_size == 1 {
        return Ok(x.clone());
    }
    let x_c = contiguous(ctx, x)?;
    let reshaped = x_c.view([b, out_c, group_size, t, h, w])?;
    let mut acc = reshaped.narrow(2, 0, 1)?.contiguous(ctx)?.view([b, out_c, t, h, w])?;
    for g in 1..group_size {
        let slice = reshaped.narrow(2, g, 1)?.contiguous(ctx)?.view([b, out_c, t, h, w])?;
        add_in_place(ctx, &mut acc, &slice)?;
    }
    strassen::nn::scale_in_place(ctx, &mut acc, 1.0 / (group_size as f32))?;
    Ok(acc)
}

/// Repeat every channel `repeats` times along `dim = 1` (`x.repeat_interleave(repeats, dim=1)`).
fn repeat_interleave_channels_5d(ctx: &StepCtx, x: &Tensor, repeats: usize) -> Result<Tensor> {
    if repeats == 1 {
        return Ok(x.clone());
    }
    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let x_c = contiguous(ctx, x)?;
    // View as [B, C, 1, T, H, W], concat `repeats` times along dim 2 -> [B, C, repeats, T, H, W]
    // -> view [B, C * repeats, T, H, W].
    let expanded = x_c.view([b, c, 1, t, h, w])?;
    let refs: Vec<&Tensor> = vec![&expanded; repeats];
    cat(ctx, &refs, 2)?.view([b, c * repeats, t, h, w])
}

/// DCAE 3D downsampler (`conv` + space-to-depth + channel-group mean shortcut).
#[derive(Debug, Clone)]
pub struct DownsampleDcae {
    pub conv: Conv3d,
    pub add_temporal_downsample: bool,
    pub out_channels: usize,
    pub group_size: usize,
}

impl DownsampleDcae {
    pub fn load(
        wl: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        add_temporal_downsample: bool,
    ) -> Result<Self> {
        let factor = if add_temporal_downsample { 8 } else { 4 };
        if !out_channels.is_multiple_of(factor) {
            return Err(Error::Config(format!(
                "DownsampleDcae out_channels {out_channels} not divisible by factor {factor}"
            )));
        }
        let conv = wl.conv3d(
            "conv",
            Conv3dConfig::symmetric(in_channels, out_channels / factor, (3, 3, 3), (1, 1, 1)),
        )?;
        let group_size = (factor * in_channels) / out_channels;
        Ok(Self {
            conv,
            add_temporal_downsample,
            out_channels,
            group_size,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, _, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let r1 = if self.add_temporal_downsample { 2 } else { 1 };
        ctx.scoped_out([b, self.out_channels, t / r1, h / 2, w / 2], x.dtype(), |s, out| {
            let conv_out = self.conv.forward(s, x)?;
            let mut y = space_to_depth_3d(s, &conv_out, r1, 2, 2)?;
            let shortcut = space_to_depth_3d(s, x, r1, 2, 2)?;
            let shortcut = channel_group_mean_5d(s, &shortcut, self.out_channels, self.group_size)?;
            add_in_place(s, &mut y, &shortcut)?;
            strassen::nn::copy_into(s, &y, out)
        })
    }
}

/// DCAE 3D upsampler (`conv` + depth-to-space + `repeat_interleave` shortcut).
#[derive(Debug, Clone)]
pub struct UpsampleDcae {
    pub conv: Conv3d,
    pub add_temporal_upsample: bool,
    pub repeats: usize,
}

impl UpsampleDcae {
    pub fn load(
        wl: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        add_temporal_upsample: bool,
    ) -> Result<Self> {
        let factor = if add_temporal_upsample { 8 } else { 4 };
        let conv = wl.conv3d(
            "conv",
            Conv3dConfig::symmetric(in_channels, out_channels * factor, (3, 3, 3), (1, 1, 1)),
        )?;
        let repeats = (factor * out_channels) / in_channels;
        Ok(Self {
            conv,
            add_temporal_upsample,
            repeats,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, _, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let r1 = if self.add_temporal_upsample { 2 } else { 1 };
        let factor = r1 * 4;
        let out_c = self.conv.weight.shape[0] / factor;
        ctx.scoped_out([b, out_c, t * r1, h * 2, w * 2], x.dtype(), |s, out| {
            let conv_out = self.conv.forward(s, x)?;
            let mut y = depth_to_space_3d(s, &conv_out, r1, 2, 2)?;
            let shortcut = repeat_interleave_channels_5d(s, x, self.repeats)?;
            let shortcut = depth_to_space_3d(s, &shortcut, r1, 2, 2)?;
            add_in_place(s, &mut y, &shortcut)?;
            strassen::nn::copy_into(s, &y, out)
        })
    }
}

#[derive(Debug, Clone)]
pub struct EncoderDownLevel {
    pub blocks: Vec<ResnetBlock3d>,
    pub downsample: Option<DownsampleDcae>,
}

#[derive(Debug, Clone)]
pub struct DecoderUpLevel {
    pub blocks: Vec<ResnetBlock3d>,
    pub upsample: Option<UpsampleDcae>,
}

/// Inner encoder weights (`vae.encoder.*`, 120 keys).
#[derive(Debug, Clone)]
pub struct HunyuanVaeEncoderInner {
    pub config: Vae3dConfig,
    pub conv_in: Conv3d,
    pub down: Vec<EncoderDownLevel>,
    pub mid_block_1: ResnetBlock3d,
    pub mid_attn_1: AttnBlock3d,
    pub mid_block_2: ResnetBlock3d,
    pub norm_out: GroupNorm,
    pub conv_out: Conv3d,
}

/// Stage-scoped `PinnedModule` for `vae.encoder.*` (pinned ONLY when encoding reference images).
#[derive(Debug, Clone)]
pub struct HunyuanVaeEncoder {
    pub module: PinnedModule<HunyuanVaeEncoderInner>,
}

impl HunyuanVaeEncoder {
    pub fn load(wl: &WeightLoader, cfg: &Vae3dConfig) -> Result<Self> {
        let module = wl.stage_group("hunyuan_vae_encoder", |g| {
            let enc = g.pp("vae").pp("encoder");
            let conv_in = enc.conv3d(
                "conv_in",
                Conv3dConfig::symmetric(
                    cfg.in_channels,
                    cfg.block_out_channels[0],
                    (3, 3, 3),
                    (1, 1, 1),
                ),
            )?;

            let log2_spatial = (cfg.ffactor_spatial as f64).log2().round() as usize;
            let log2_s_over_t =
                ((cfg.ffactor_spatial / cfg.ffactor_temporal) as f64).log2().round() as usize;

            let mut down = Vec::with_capacity(cfg.block_out_channels.len());
            let mut block_in = cfg.block_out_channels[0];
            for (i_level, &ch) in cfg.block_out_channels.iter().enumerate() {
                let lv = enc.pp("down").pp(i_level.to_string());
                let mut blocks = Vec::with_capacity(cfg.layers_per_block);
                let block_out = ch;
                for b_idx in 0..cfg.layers_per_block {
                    blocks.push(ResnetBlock3d::load(
                        &lv.pp("block").pp(b_idx.to_string()),
                        block_in,
                        block_out,
                        cfg.norm_num_groups,
                        cfg.norm_eps,
                    )?);
                    block_in = block_out;
                }
                let add_spatial = i_level < log2_spatial;
                let add_temporal = add_spatial && i_level >= log2_s_over_t;
                let downsample = if add_spatial || add_temporal {
                    let next_out = if cfg.downsample_match_channel {
                        cfg.block_out_channels[i_level + 1]
                    } else {
                        block_in
                    };
                    let ds = DownsampleDcae::load(
                        &lv.pp("downsample"),
                        block_in,
                        next_out,
                        add_temporal,
                    )?;
                    block_in = next_out;
                    Some(ds)
                } else {
                    None
                };
                down.push(EncoderDownLevel { blocks, downsample });
            }

            let mid = enc.pp("mid");
            let mid_block_1 = ResnetBlock3d::load(
                &mid.pp("block_1"),
                block_in,
                block_in,
                cfg.norm_num_groups,
                cfg.norm_eps,
            )?;
            let mid_attn_1 =
                AttnBlock3d::load(&mid.pp("attn_1"), block_in, cfg.norm_num_groups, cfg.norm_eps)?;
            let mid_block_2 = ResnetBlock3d::load(
                &mid.pp("block_2"),
                block_in,
                block_in,
                cfg.norm_num_groups,
                cfg.norm_eps,
            )?;

            let norm_out = enc.group_norm("norm_out", cfg.norm_num_groups, block_in, cfg.norm_eps)?;
            let conv_out = enc.conv3d(
                "conv_out",
                Conv3dConfig::symmetric(block_in, 2 * cfg.latent_channels, (3, 3, 3), (1, 1, 1)),
            )?;

            Ok(HunyuanVaeEncoderInner {
                config: cfg.clone(),
                conv_in,
                down,
                mid_block_1,
                mid_attn_1,
                mid_block_2,
                norm_out,
                conv_out,
            })
        })?;
        Ok(Self { module })
    }

    fn encode_inner(
        inner: &HunyuanVaeEncoderInner,
        ctx: &StepCtx,
        image_bchw: &Tensor,
        sample_noise: Option<&Tensor>,
    ) -> Result<Tensor> {
        let cfg = &inner.config;
        let (b, c, h, w) = (
            image_bchw.dim(0)?,
            image_bchw.dim(1)?,
            image_bchw.dim(2)?,
            image_bchw.dim(3)?,
        );
        let out_h = h / cfg.ffactor_spatial;
        let out_w = w / cfg.ffactor_spatial;
        ctx.scoped_out(
            [b, cfg.latent_channels, out_h, out_w],
            image_bchw.dtype(),
            |s, final_out| {
                let x5 = image_bchw.view([b, c, 1, h, w])?;
                let x_rep = if cfg.ffactor_temporal > 1 {
                    let refs: Vec<&Tensor> = vec![&x5; cfg.ffactor_temporal];
                    cat(s, &refs, 2)?
                } else {
                    x5
                };

                let mut cur = inner.conv_in.forward(s, &x_rep)?;
                for level in &inner.down {
                    for blk in &level.blocks {
                        cur = blk.forward(s, &cur)?;
                    }
                    if let Some(ref ds) = level.downsample {
                        cur = ds.forward(s, &cur)?;
                    }
                }
                cur = inner.mid_block_1.forward(s, &cur)?;
                cur = inner.mid_attn_1.forward(s, &cur)?;
                cur = inner.mid_block_2.forward(s, &cur)?;

                let last_ch = *cfg.block_out_channels.last().unwrap();
                let group_size = last_ch / (2 * cfg.latent_channels);
                let shortcut =
                    channel_group_mean_5d(s, &cur, 2 * cfg.latent_channels, group_size)?;
                let mut out = group_norm_5d(s, &inner.norm_out, &cur)?;
                out = silu(s, &out)?;
                out = inner.conv_out.forward(s, &out)?;
                add_in_place(s, &mut out, &shortcut)?;

                let chunks = out.chunk(2, 1)?;
                let mut latents = chunks[0].contiguous(s)?;
                if let Some(noise) = sample_noise {
                    let mut logvar = chunks[1].contiguous(s)?;
                    clamp_in_place(s, &mut logvar, -30.0, 20.0)?;
                    let lv_f32 = s.to_host_f32(&logvar)?;
                    let n_f32 = s.to_host_f32(noise)?;
                    let mut m_f32 = s.to_host_f32(&latents)?;
                    for i in 0..m_f32.len() {
                        let std = (0.5 * lv_f32[i]).exp();
                        m_f32[i] += std * n_f32[i];
                    }
                    latents = match latents.dtype() {
                        DType::Bf16 => s.from_host_f32_as_bf16(&m_f32, latents.dim_vec())?,
                        _ => s.from_host_f32(&m_f32, latents.dim_vec())?,
                    };
                }

                if let Some(shift) = cfg.shift_factor
                    && shift != 0.0
                {
                    let mut vals = s.to_host_f32(&latents)?;
                    for v in &mut vals {
                        *v -= shift;
                    }
                    latents = match latents.dtype() {
                        DType::Bf16 => s.from_host_f32_as_bf16(&vals, latents.dim_vec())?,
                        _ => s.from_host_f32(&vals, latents.dim_vec())?,
                    };
                }
                if let Some(scale) = cfg.scaling_factor
                    && (scale - 1.0).abs() > 1e-7
                {
                    strassen::nn::scale_in_place(s, &mut latents, scale)?;
                }

                let (lb, lc, lt, lh, lw) = (
                    latents.dim(0)?,
                    latents.dim(1)?,
                    latents.dim(2)?,
                    latents.dim(3)?,
                    latents.dim(4)?,
                );
                if lt != 1 {
                    return Err(Error::Config(format!(
                        "HunyuanVaeEncoder expected T=1 latent frame, got {lt}"
                    )));
                }
                let flat = latents.view([lb, lc, lh, lw])?;
                strassen::nn::copy_into(s, &flat, final_out)
            },
        )
    }

    /// Encode a 4D `[B, 3, H, W]` image in `[-1, 1]` into scaled 4D latents `[B, latent_channels, H/16, W/16]`
    /// (replicates single frame along `T = ffactor_temporal = 4`, computes posterior, applies
    /// `shift_factor` / `scaling_factor`, and squeezes `T = 1`).
    ///
    /// When `sample_noise` is `Some([B, latent_channels, 1, H/16, W/16])`, samples
    /// `mean + exp(0.5 * clamp(logvar, -30, 20)) * noise`; when `None`, returns posterior mode `mean`.
    pub fn encode(
        &self,
        ctx: &StepCtx,
        image_bchw: &Tensor,
        sample_noise: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.module
            .with_pinned(ctx, |inner| Self::encode_inner(inner, ctx, image_bchw, sample_noise))
    }

    /// Spatial overlap-tiled 3D VAE encoder using default `tile_lat = 64` (`1024×1024 px`) and
    /// `overlap_lat = 16` (`256 px`) with C1 raised-cosine seam blending and per-tile `ctx.scope`
    /// scratch rewind.
    ///
    /// Fast path when `h_lat <= 64 && w_lat <= 64` delegates directly to untiled [`Self::encode`]
    /// with zero overhead on 1 MP images.
    pub fn encode_tiled(
        &self,
        ctx: &StepCtx,
        image_bchw: &Tensor,
        sample_noise: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.encode_tiled_with(
            ctx,
            image_bchw,
            sample_noise,
            HUNYUAN_VAE_TILE_LATENT,
            HUNYUAN_VAE_TILE_OVERLAP_LATENT,
        )
    }

    /// Spatial overlap-tiled 3D VAE encoder with explicit latent tile size and overlap.
    pub fn encode_tiled_with(
        &self,
        ctx: &StepCtx,
        image_bchw: &Tensor,
        sample_noise: Option<&Tensor>,
        tile_lat: usize,
        overlap_lat: usize,
    ) -> Result<Tensor> {
        if tile_lat == 0 || overlap_lat >= tile_lat {
            return Err(Error::Config(format!(
                "HunyuanVaeEncoder::encode_tiled invalid tile config: tile_lat={tile_lat}, overlap_lat={overlap_lat}"
            )));
        }
        let (b, c, h, w) = (
            image_bchw.dim(0)?,
            image_bchw.dim(1)?,
            image_bchw.dim(2)?,
            image_bchw.dim(3)?,
        );
        self.module.with_pinned(ctx, |inner| {
            let cfg = &inner.config;
            let scale = cfg.ffactor_spatial;
            if scale == 0 || !h.is_multiple_of(scale) || !w.is_multiple_of(scale) {
                return Err(Error::Config(format!(
                    "HunyuanVaeEncoder::encode_tiled image {h}x{w} not divisible by ffactor_spatial={scale}"
                )));
            }
            let h_lat = h / scale;
            let w_lat = w / scale;
            if h_lat <= tile_lat && w_lat <= tile_lat {
                return Self::encode_inner(inner, ctx, image_bchw, sample_noise);
            }

            let dtype = image_bchw.dtype();
            let lat_c = cfg.latent_channels;
            let img_host = ctx.to_host_f32(image_bchw)?;
            let noise_host = match sample_noise {
                Some(noise) => {
                    let expected = b * lat_c * h_lat * w_lat;
                    let host = ctx.to_host_f32(noise)?;
                    if host.len() != expected {
                        return Err(Error::Config(format!(
                            "HunyuanVaeEncoder::encode_tiled sample_noise len {} != expected {expected}",
                            host.len()
                        )));
                    }
                    Some(host)
                }
                None => None,
            };

            let y_ranges = compute_tile_ranges(h_lat, tile_lat, overlap_lat);
            let x_ranges = compute_tile_ranges(w_lat, tile_lat, overlap_lat);
            let mut acc = vec![0.0_f64; b * lat_c * h_lat * w_lat];
            let mut wsum = vec![0.0_f64; h_lat * w_lat];

            for (yi, &(y0, y1)) in y_ranges.iter().enumerate() {
                let th = y1 - y0;
                let py0 = y0 * scale;
                let tile_ph = th * scale;
                let top_ov = if yi > 0 {
                    y_ranges[yi - 1].1.saturating_sub(y0)
                } else {
                    0
                };
                let bot_ov = if yi + 1 < y_ranges.len() {
                    y1.saturating_sub(y_ranges[yi + 1].0)
                } else {
                    0
                };
                let wy_vec = raised_cosine_tile_weight_1d(th, top_ov, bot_ov);

                for (xi, &(x0, x1)) in x_ranges.iter().enumerate() {
                    ctx.check_cancelled()?;
                    let tw = x1 - x0;
                    let px0 = x0 * scale;
                    let tile_pw = tw * scale;
                    let left_ov = if xi > 0 {
                        x_ranges[xi - 1].1.saturating_sub(x0)
                    } else {
                        0
                    };
                    let right_ov = if xi + 1 < x_ranges.len() {
                        x1.saturating_sub(x_ranges[xi + 1].0)
                    } else {
                        0
                    };
                    let wx_vec = raised_cosine_tile_weight_1d(tw, left_ov, right_ov);

                    let mut tile_img_host = vec![0.0_f32; b * c * tile_ph * tile_pw];
                    for bi in 0..b {
                        for ci in 0..c {
                            let src_plane = (bi * c + ci) * h;
                            let dst_plane = (bi * c + ci) * tile_ph;
                            for py in 0..tile_ph {
                                let src_row = (src_plane + (py0 + py)) * w + px0;
                                let dst_row = (dst_plane + py) * tile_pw;
                                tile_img_host[dst_row..dst_row + tile_pw]
                                    .copy_from_slice(&img_host[src_row..src_row + tile_pw]);
                            }
                        }
                    }

                    let tile_noise_host = noise_host.as_ref().map(|nh| {
                        let mut buf = vec![0.0_f32; b * lat_c * th * tw];
                        for bi in 0..b {
                            for ci in 0..lat_c {
                                let src_plane = (bi * lat_c + ci) * h_lat;
                                let dst_plane = (bi * lat_c + ci) * th;
                                for ty in 0..th {
                                    let src_row = (src_plane + (y0 + ty)) * w_lat + x0;
                                    let dst_row = (dst_plane + ty) * tw;
                                    buf[dst_row..dst_row + tw]
                                        .copy_from_slice(&nh[src_row..src_row + tw]);
                                }
                            }
                        }
                        buf
                    });

                    // Per-tile `ctx.scope` rewinds all 3D conv/norm scratch immediately!
                    let tile_lat_host = ctx.scope(|s| {
                        let tile_img = match dtype {
                            DType::Bf16 => {
                                s.from_host_f32_as_bf16(&tile_img_host, [b, c, tile_ph, tile_pw])?
                            }
                            _ => s.from_host_f32(&tile_img_host, [b, c, tile_ph, tile_pw])?,
                        };
                        let tile_noise = match &tile_noise_host {
                            Some(buf) => Some(match dtype {
                                DType::Bf16 => {
                                    s.from_host_f32_as_bf16(buf, [b, lat_c, 1, th, tw])?
                                }
                                _ => s.from_host_f32(buf, [b, lat_c, 1, th, tw])?,
                            }),
                            None => None,
                        };
                        let tile_lat = Self::encode_inner(inner, s, &tile_img, tile_noise.as_ref())?;
                        s.to_host_f32(&tile_lat)
                    })?;

                    for (ty, &wy_val) in wy_vec.iter().enumerate().take(th) {
                        let gy = y0 + ty;
                        let wy = f64::from(wy_val);
                        for (tx, &wx_val) in wx_vec.iter().enumerate().take(tw) {
                            let gx = x0 + tx;
                            let wx = f64::from(wx_val);
                            let wt = wy * wx;
                            wsum[gy * w_lat + gx] += wt;
                            for bi in 0..b {
                                for ci in 0..lat_c {
                                    let src_idx = ((bi * lat_c + ci) * th + ty) * tw + tx;
                                    let dst_idx = ((bi * lat_c + ci) * h_lat + gy) * w_lat + gx;
                                    acc[dst_idx] += f64::from(tile_lat_host[src_idx]) * wt;
                                }
                            }
                        }
                    }
                }
            }

            let mut out_f32 = vec![0.0_f32; b * lat_c * h_lat * w_lat];
            for bi in 0..b {
                for ci in 0..lat_c {
                    for gy in 0..h_lat {
                        for gx in 0..w_lat {
                            let idx = ((bi * lat_c + ci) * h_lat + gy) * w_lat + gx;
                            out_f32[idx] = (acc[idx] / wsum[gy * w_lat + gx]) as f32;
                        }
                    }
                }
            }

            match dtype {
                DType::Bf16 => ctx.from_host_f32_as_bf16(&out_f32, [b, lat_c, h_lat, w_lat]),
                _ => ctx.from_host_f32(&out_f32, [b, lat_c, h_lat, w_lat]),
            }
        })
    }
}

/// Inner decoder weights (`vae.decoder.*`, 160 keys).
#[derive(Debug, Clone)]
pub struct HunyuanVaeDecoderInner {
    pub config: Vae3dConfig,
    pub conv_in: Conv3d,
    pub mid_block_1: ResnetBlock3d,
    pub mid_attn_1: AttnBlock3d,
    pub mid_block_2: ResnetBlock3d,
    pub up: Vec<DecoderUpLevel>,
    pub norm_out: GroupNorm,
    pub conv_out: Conv3d,
}

/// Stage-scoped `PinnedModule` for `vae.decoder.*` (pinned ONLY after denoising completes).
#[derive(Debug, Clone)]
pub struct HunyuanVaeDecoder {
    pub module: PinnedModule<HunyuanVaeDecoderInner>,
}

impl HunyuanVaeDecoder {
    pub fn load(wl: &WeightLoader, cfg: &Vae3dConfig) -> Result<Self> {
        let module = wl.stage_group("hunyuan_vae_decoder", |g| {
            let dec = g.pp("vae").pp("decoder");
            let rev_channels: Vec<usize> = cfg.block_out_channels.iter().copied().rev().collect();
            let mut block_in = rev_channels[0];

            let conv_in = dec.conv3d(
                "conv_in",
                Conv3dConfig::symmetric(cfg.latent_channels, block_in, (3, 3, 3), (1, 1, 1)),
            )?;

            let mid = dec.pp("mid");
            let mid_block_1 = ResnetBlock3d::load(
                &mid.pp("block_1"),
                block_in,
                block_in,
                cfg.norm_num_groups,
                cfg.norm_eps,
            )?;
            let mid_attn_1 =
                AttnBlock3d::load(&mid.pp("attn_1"), block_in, cfg.norm_num_groups, cfg.norm_eps)?;
            let mid_block_2 = ResnetBlock3d::load(
                &mid.pp("block_2"),
                block_in,
                block_in,
                cfg.norm_num_groups,
                cfg.norm_eps,
            )?;

            let log2_spatial = (cfg.ffactor_spatial as f64).log2().round() as usize;
            let log2_temporal = (cfg.ffactor_temporal as f64).log2().round() as usize;

            let mut up = Vec::with_capacity(rev_channels.len());
            for (i_level, &ch) in rev_channels.iter().enumerate() {
                let lv = dec.pp("up").pp(i_level.to_string());
                let mut blocks = Vec::with_capacity(cfg.layers_per_block + 1);
                let block_out = ch;
                for b_idx in 0..=cfg.layers_per_block {
                    blocks.push(ResnetBlock3d::load(
                        &lv.pp("block").pp(b_idx.to_string()),
                        block_in,
                        block_out,
                        cfg.norm_num_groups,
                        cfg.norm_eps,
                    )?);
                    block_in = block_out;
                }
                let add_spatial = i_level < log2_spatial;
                let add_temporal = i_level < log2_temporal;
                let upsample = if add_spatial || add_temporal {
                    let next_out = if cfg.upsample_match_channel {
                        rev_channels[i_level + 1]
                    } else {
                        block_in
                    };
                    let us = UpsampleDcae::load(
                        &lv.pp("upsample"),
                        block_in,
                        next_out,
                        add_temporal,
                    )?;
                    block_in = next_out;
                    Some(us)
                } else {
                    None
                };
                up.push(DecoderUpLevel { blocks, upsample });
            }

            let norm_out = dec.group_norm("norm_out", cfg.norm_num_groups, block_in, cfg.norm_eps)?;
            let conv_out = dec.conv3d(
                "conv_out",
                Conv3dConfig::symmetric(block_in, cfg.out_channels, (3, 3, 3), (1, 1, 1)),
            )?;

            Ok(HunyuanVaeDecoderInner {
                config: cfg.clone(),
                conv_in,
                mid_block_1,
                mid_attn_1,
                mid_block_2,
                up,
                norm_out,
                conv_out,
            })
        })?;
        Ok(Self { module })
    }

    fn decode_inner(
        inner: &HunyuanVaeDecoderInner,
        ctx: &StepCtx,
        latents_bchw: &Tensor,
    ) -> Result<Tensor> {
        let cfg = &inner.config;
        let (b, c, lh, lw) = (
            latents_bchw.dim(0)?,
            latents_bchw.dim(1)?,
            latents_bchw.dim(2)?,
            latents_bchw.dim(3)?,
        );
        let out_h = lh * cfg.ffactor_spatial;
        let out_w = lw * cfg.ffactor_spatial;
        ctx.scoped_out(
            [b, cfg.out_channels, out_h, out_w],
            latents_bchw.dtype(),
            |s, final_out| {
                let mut z = contiguous(s, latents_bchw)?;
                if let Some(scale) = cfg.scaling_factor
                    && (scale - 1.0).abs() > 1e-7
                {
                    strassen::nn::scale_in_place(s, &mut z, 1.0 / scale)?;
                }
                if let Some(shift) = cfg.shift_factor
                    && shift != 0.0
                {
                    let mut vals = s.to_host_f32(&z)?;
                    for v in &mut vals {
                        *v += shift;
                    }
                    z = match z.dtype() {
                        DType::Bf16 => s.from_host_f32_as_bf16(&vals, z.dim_vec())?,
                        _ => s.from_host_f32(&vals, z.dim_vec())?,
                    };
                }
                let z5 = z.view([b, c, 1, lh, lw])?;

                let first_ch = *cfg.block_out_channels.last().unwrap();
                let repeats = first_ch / cfg.latent_channels;
                let mut cur = inner.conv_in.forward(s, &z5)?;
                let shortcut = repeat_interleave_channels_5d(s, &z5, repeats)?;
                add_in_place(s, &mut cur, &shortcut)?;

                cur = inner.mid_block_1.forward(s, &cur)?;
                cur = inner.mid_attn_1.forward(s, &cur)?;
                cur = inner.mid_block_2.forward(s, &cur)?;

                for level in &inner.up {
                    for blk in &level.blocks {
                        cur = blk.forward(s, &cur)?;
                    }
                    if let Some(ref us) = level.upsample {
                        cur = us.forward(s, &cur)?;
                    }
                }

                cur = group_norm_5d(s, &inner.norm_out, &cur)?;
                cur = silu(s, &cur)?;
                cur = inner.conv_out.forward(s, &cur)?;

                let (ob, oc, ot, oh, ow) = (
                    cur.dim(0)?,
                    cur.dim(1)?,
                    cur.dim(2)?,
                    cur.dim(3)?,
                    cur.dim(4)?,
                );
                // Select last temporal frame `[:, :, -1:]` and squeeze T=1.
                let last_frame = cur
                    .narrow(2, ot - 1, 1)?
                    .contiguous(s)?
                    .view([ob, oc, oh, ow])?;
                strassen::nn::copy_into(s, &last_frame, final_out)
            },
        )
    }

    /// Decode 4D latents `[B, latent_channels, H_lat, W_lat]` into 4D RGB `[B, 3, H, W]` in `[-1, 1]`
    /// (unscales by `scaling_factor` / `shift_factor`, unsqueezes `T = 1`, runs 3D decoder, and
    /// selects the final frame `decoded[:, :, -1]`, matching `AutoencoderKLConv3D.decode`).
    pub fn decode(&self, ctx: &StepCtx, latents_bchw: &Tensor) -> Result<Tensor> {
        self.module
            .with_pinned(ctx, |inner| Self::decode_inner(inner, ctx, latents_bchw))
    }

    /// Spatial overlap-tiled 3D VAE decoder using default `tile_lat = 64` (`1024×1024 px`) and
    /// `overlap_lat = 16` (`256 px`) with C1 raised-cosine seam blending and per-tile `ctx.scope`
    /// scratch rewind.
    ///
    /// Fast path when `h_lat <= 64 && w_lat <= 64` delegates directly to untiled [`Self::decode`]
    /// with zero overhead on 1 MP images.
    pub fn decode_tiled(&self, ctx: &StepCtx, latents_bchw: &Tensor) -> Result<Tensor> {
        self.decode_tiled_with(
            ctx,
            latents_bchw,
            HUNYUAN_VAE_TILE_LATENT,
            HUNYUAN_VAE_TILE_OVERLAP_LATENT,
        )
    }

    /// Spatial overlap-tiled 3D VAE decoder returning host FP32 `[B, 3, H, W]` directly (avoids a
    /// redundant H2D+D2H round-trip when converting final decoded RGB pixels to `u8`).
    pub fn decode_tiled_to_host_f32(&self, ctx: &StepCtx, latents_bchw: &Tensor) -> Result<Vec<f32>> {
        self.decode_tiled_to_host_f32_with(
            ctx,
            latents_bchw,
            HUNYUAN_VAE_TILE_LATENT,
            HUNYUAN_VAE_TILE_OVERLAP_LATENT,
        )
    }

    /// Spatial overlap-tiled 3D VAE decoder with explicit latent tile size and overlap.
    pub fn decode_tiled_with(
        &self,
        ctx: &StepCtx,
        latents_bchw: &Tensor,
        tile_lat: usize,
        overlap_lat: usize,
    ) -> Result<Tensor> {
        if tile_lat == 0 || overlap_lat >= tile_lat {
            return Err(Error::Config(format!(
                "HunyuanVaeDecoder::decode_tiled invalid tile config: tile_lat={tile_lat}, overlap_lat={overlap_lat}"
            )));
        }
        let (b, _, h_lat, w_lat) = (
            latents_bchw.dim(0)?,
            latents_bchw.dim(1)?,
            latents_bchw.dim(2)?,
            latents_bchw.dim(3)?,
        );
        if h_lat <= tile_lat && w_lat <= tile_lat {
            return self.decode(ctx, latents_bchw);
        }
        let dtype = latents_bchw.dtype();
        let (out_c, out_h, out_w, out_f32) =
            self.decode_tiled_inner_host(ctx, latents_bchw, tile_lat, overlap_lat)?;
        match dtype {
            DType::Bf16 => ctx.from_host_f32_as_bf16(&out_f32, [b, out_c, out_h, out_w]),
            _ => ctx.from_host_f32(&out_f32, [b, out_c, out_h, out_w]),
        }
    }

    /// Spatial overlap-tiled 3D VAE decoder with explicit tile config returning host FP32 `[B, 3, H, W]`.
    pub fn decode_tiled_to_host_f32_with(
        &self,
        ctx: &StepCtx,
        latents_bchw: &Tensor,
        tile_lat: usize,
        overlap_lat: usize,
    ) -> Result<Vec<f32>> {
        if tile_lat == 0 || overlap_lat >= tile_lat {
            return Err(Error::Config(format!(
                "HunyuanVaeDecoder::decode_tiled invalid tile config: tile_lat={tile_lat}, overlap_lat={overlap_lat}"
            )));
        }
        let (h_lat, w_lat) = (latents_bchw.dim(2)?, latents_bchw.dim(3)?);
        if h_lat <= tile_lat && w_lat <= tile_lat {
            return ctx.scope(|s| {
                let decoded = self.decode(s, latents_bchw)?;
                s.to_host_f32(&decoded)
            });
        }
        let (_, _, _, out_f32) =
            self.decode_tiled_inner_host(ctx, latents_bchw, tile_lat, overlap_lat)?;
        Ok(out_f32)
    }

    fn decode_tiled_inner_host(
        &self,
        ctx: &StepCtx,
        latents_bchw: &Tensor,
        tile_lat: usize,
        overlap_lat: usize,
    ) -> Result<(usize, usize, usize, Vec<f32>)> {
        let (b, z_c, h_lat, w_lat) = (
            latents_bchw.dim(0)?,
            latents_bchw.dim(1)?,
            latents_bchw.dim(2)?,
            latents_bchw.dim(3)?,
        );
        let dtype = latents_bchw.dtype();
        let z_host = ctx.to_host_f32(latents_bchw)?;

        self.module.with_pinned(ctx, |inner| {
            let cfg = &inner.config;
            let scale = cfg.ffactor_spatial;
            let out_c = cfg.out_channels;
            let out_h = h_lat * scale;
            let out_w = w_lat * scale;

            let y_ranges = compute_tile_ranges(h_lat, tile_lat, overlap_lat);
            let x_ranges = compute_tile_ranges(w_lat, tile_lat, overlap_lat);
            let mut acc = vec![0.0_f64; b * out_c * out_h * out_w];
            let mut wsum = vec![0.0_f64; out_h * out_w];

            for (yi, &(y0, y1)) in y_ranges.iter().enumerate() {
                let th = y1 - y0;
                let py0 = y0 * scale;
                let tile_ph = th * scale;
                let top_ov_px = if yi > 0 {
                    y_ranges[yi - 1].1.saturating_sub(y0) * scale
                } else {
                    0
                };
                let bot_ov_px = if yi + 1 < y_ranges.len() {
                    y1.saturating_sub(y_ranges[yi + 1].0) * scale
                } else {
                    0
                };
                let wy_vec = raised_cosine_tile_weight_1d(tile_ph, top_ov_px, bot_ov_px);

                for (xi, &(x0, x1)) in x_ranges.iter().enumerate() {
                    ctx.check_cancelled()?;
                    let tw = x1 - x0;
                    let px0 = x0 * scale;
                    let tile_pw = tw * scale;
                    let left_ov_px = if xi > 0 {
                        x_ranges[xi - 1].1.saturating_sub(x0) * scale
                    } else {
                        0
                    };
                    let right_ov_px = if xi + 1 < x_ranges.len() {
                        x1.saturating_sub(x_ranges[xi + 1].0) * scale
                    } else {
                        0
                    };
                    let wx_vec = raised_cosine_tile_weight_1d(tile_pw, left_ov_px, right_ov_px);

                    let mut tile_z_host = vec![0.0_f32; b * z_c * th * tw];
                    for bi in 0..b {
                        for ci in 0..z_c {
                            let src_plane = (bi * z_c + ci) * h_lat;
                            let dst_plane = (bi * z_c + ci) * th;
                            for ty in 0..th {
                                let src_row = (src_plane + (y0 + ty)) * w_lat + x0;
                                let dst_row = (dst_plane + ty) * tw;
                                tile_z_host[dst_row..dst_row + tw]
                                    .copy_from_slice(&z_host[src_row..src_row + tw]);
                            }
                        }
                    }

                    // Per-tile `ctx.scope` rewinds all 3D conv/norm scratch immediately!
                    let tile_rgb_host = ctx.scope(|s| {
                        let tile_z = match dtype {
                            DType::Bf16 => s.from_host_f32_as_bf16(&tile_z_host, [b, z_c, th, tw])?,
                            _ => s.from_host_f32(&tile_z_host, [b, z_c, th, tw])?,
                        };
                        let tile_rgb = Self::decode_inner(inner, s, &tile_z)?;
                        s.to_host_f32(&tile_rgb)
                    })?;

                    for (py, &wy_val) in wy_vec.iter().enumerate().take(tile_ph) {
                        let gy = py0 + py;
                        let wy = f64::from(wy_val);
                        for (px, &wx_val) in wx_vec.iter().enumerate().take(tile_pw) {
                            let gx = px0 + px;
                            let wx = f64::from(wx_val);
                            let wt = wy * wx;
                            wsum[gy * out_w + gx] += wt;
                            for bi in 0..b {
                                for ci in 0..out_c {
                                    let src_idx =
                                        ((bi * out_c + ci) * tile_ph + py) * tile_pw + px;
                                    let dst_idx = ((bi * out_c + ci) * out_h + gy) * out_w + gx;
                                    acc[dst_idx] += f64::from(tile_rgb_host[src_idx]) * wt;
                                }
                            }
                        }
                    }
                }
            }

            let mut out_f32 = vec![0.0_f32; b * out_c * out_h * out_w];
            for bi in 0..b {
                for ci in 0..out_c {
                    for gy in 0..out_h {
                        for gx in 0..out_w {
                            let idx = ((bi * out_c + ci) * out_h + gy) * out_w + gx;
                            out_f32[idx] = (acc[idx] / wsum[gy * out_w + gx]) as f32;
                        }
                    }
                }
            }

            Ok((out_c, out_h, out_w, out_f32))
        })
    }
}
