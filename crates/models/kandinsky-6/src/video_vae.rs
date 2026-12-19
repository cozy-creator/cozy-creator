//! `AutoencoderKLHunyuanVideo` — 248-tensor Causal 3D Video VAE (`f8t4`, `16` latent channels,
//! `scaling_factor = 0.476986`) built purely on `strassen::v1::nn` (`Conv3d`, `GroupNorm`,
//! `Attention`, `Linear`, `#![forbid(unsafe_code)]`).
//!
//! Exact 248/248 key bijection with `kandinskylab/Kandinsky-6.0-*-Diffusers/vae`:
//! - `quant_conv` (`32 -> 32`, 1×1×1) & `post_quant_conv` (`16 -> 16`, 1×1×1)
//! - `encoder`: `conv_in` (`3 -> 128`), 4 `down_blocks` (`[128, 256, 512, 512]`, `layers_per_block=2`,
//!   downsamplers at blocks 0 `(1,2,2)`, 1 `(2,2,2)`, 2 `(2,2,2)`), `mid_block` (2 resnets +
//!   single-head causal spatial-temporal attention), `conv_norm_out`, `conv_out` (`512 -> 32`).
//! - `decoder`: `conv_in` (`16 -> 512`), `mid_block` (2 resnets + single-head causal attention),
//!   4 `up_blocks` (`[512, 512, 256, 128]`, `layers_per_block + 1 = 3` resnets each, first-frame-split
//!   nearest upsamplers at blocks 0 `(1,2,2)`, 1 `(2,2,2)`, 2 `(2,2,2)`), `conv_norm_out`,
//!   `conv_out` (`128 -> 3`).

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{
    self, AttnSpec, Attention, Conv3d, Conv3dConfig, GroupNorm, Linear, UlyssesMode,
};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightManifest};
use tensorfs::format::Component;

use crate::config::KANDINSKY6_VIDEO_VAE_SCALING_FACTOR;
use crate::{Kandinsky6Error, Result};

/// Exact tensor count of `AutoencoderKLHunyuanVideo` (`vae/diffusion_pytorch_model.safetensors`).
pub const HUNYUAN_VIDEO_VAE_TENSOR_COUNT: usize = 248;

/// Configuration for `AutoencoderKLHunyuanVideo`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HunyuanVideoVaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub spatial_compression_ratio: usize,
    pub temporal_compression_ratio: usize,
    pub mid_block_add_attention: bool,
    pub scaling_factor: f64,
}

impl Default for HunyuanVideoVaeConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl HunyuanVideoVaeConfig {
    pub fn canonical() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 16,
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
            norm_eps: 1e-6,
            spatial_compression_ratio: 8,
            temporal_compression_ratio: 4,
            mid_block_add_attention: true,
            scaling_factor: KANDINSKY6_VIDEO_VAE_SCALING_FACTOR,
        }
    }

    /// Tiny synthetic `AutoencoderKLHunyuanVideo` config (full 4-stage f8t4 topology with small
    /// channel widths) for fast CPU unit tests.
    pub fn tiny_for_test() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![4, 8, 8, 8],
            layers_per_block: 1,
            norm_num_groups: 2,
            norm_eps: 1e-6,
            spatial_compression_ratio: 8,
            temporal_compression_ratio: 4,
            mid_block_add_attention: true,
            scaling_factor: KANDINSKY6_VIDEO_VAE_SCALING_FACTOR,
        }
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::canonical();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let get_usize = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as usize);
        if let Some(v) = get_usize("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = get_usize("out_channels") {
            cfg.out_channels = v;
        }
        if let Some(v) = get_usize("latent_channels") {
            cfg.latent_channels = v;
        }
        if let Some(v) = get_usize("layers_per_block") {
            cfg.layers_per_block = v;
        }
        if let Some(v) = get_usize("norm_num_groups") {
            cfg.norm_num_groups = v;
        }
        if let Some(v) = get_usize("spatial_compression_ratio") {
            cfg.spatial_compression_ratio = v;
        }
        if let Some(v) = get_usize("temporal_compression_ratio") {
            cfg.temporal_compression_ratio = v;
        }
        if let Some(v) = json.get("mid_block_add_attention").and_then(serde_json::Value::as_bool) {
            cfg.mid_block_add_attention = v;
        }
        if let Some(v) = json.get("scaling_factor").and_then(serde_json::Value::as_f64) {
            cfg.scaling_factor = v;
        }
        if let Some(arr) = json.get("block_out_channels").and_then(serde_json::Value::as_array) {
            let parsed: Vec<usize> = arr
                .iter()
                .filter_map(|v| v.as_u64().map(|n| n as usize))
                .collect();
            if !parsed.is_empty() {
                cfg.block_out_channels = parsed;
            }
        }
        Ok(cfg)
    }

    /// Exact Diffusers `HunyuanVideoEncoder3D` per-level downsample strides:
    /// for canonical `[128, 256, 512, 512]` (`spatial=8, temporal=4`):
    /// `down[0]=(1,2,2), down[1]=(2,2,2), down[2]=(2,2,2), down[3]=None`.
    pub fn downsample_strides(&self, level: usize) -> Option<(usize, usize, usize)> {
        let n = self.block_out_channels.len();
        let is_final = level + 1 == n;
        let num_sp = self.spatial_compression_ratio.trailing_zeros() as usize;
        let num_t = self.temporal_compression_ratio.trailing_zeros() as usize;
        let add_sp = level < num_sp;
        let add_t = level >= n.saturating_sub(1 + num_t) && !is_final;
        if add_sp || add_t {
            Some((
                if add_t { 2 } else { 1 },
                if add_sp { 2 } else { 1 },
                if add_sp { 2 } else { 1 },
            ))
        } else {
            None
        }
    }

    /// Exact Diffusers `HunyuanVideoDecoder3D` per-level upsample factors:
    /// for canonical `[128, 256, 512, 512]` (`spatial=8, temporal=4`):
    /// `up[0]=(1,2,2), up[1]=(2,2,2), up[2]=(2,2,2), up[3]=None`.
    pub fn upsample_factors(&self, level: usize) -> Option<(usize, usize, usize)> {
        let n = self.block_out_channels.len();
        let is_final = level + 1 == n;
        let num_sp = self.spatial_compression_ratio.trailing_zeros() as usize;
        let num_t = self.temporal_compression_ratio.trailing_zeros() as usize;
        let add_sp = level < num_sp;
        let add_t = level >= n.saturating_sub(1 + num_t) && !is_final;
        if add_sp || add_t {
            Some((
                if add_t { 2 } else { 1 },
                if add_sp { 2 } else { 1 },
                if add_sp { 2 } else { 1 },
            ))
        } else {
            None
        }
    }
}

/// Apply 3D replicate padding `(pad_t_left, 0, pad_h, pad_h, pad_w, pad_w)` to `[B, C, T, H, W]`,
/// matching `HunyuanVideoCausalConv3d` (`F.pad(..., mode="replicate")`).
fn replicate_pad_5d(
    ctx: &StepCtx,
    x: &Tensor,
    pad_t_left: usize,
    pad_h: usize,
    pad_w: usize,
) -> strassen::Result<Tensor> {
    if pad_t_left == 0 && pad_h == 0 && pad_w == 0 {
        return x.contiguous(ctx);
    }
    let mut cur = x.contiguous(ctx)?;
    if pad_t_left > 0 {
        let first_t = cur.narrow(2, 0, 1)?;
        let mut parts: Vec<&Tensor> = Vec::with_capacity(pad_t_left + 1);
        for _ in 0..pad_t_left {
            parts.push(&first_t);
        }
        parts.push(&cur);
        cur = nn::cat(ctx, &parts, 2)?;
    }
    if pad_h > 0 {
        let h = cur.dim(3)?;
        let top = cur.narrow(3, 0, 1)?;
        let bot = cur.narrow(3, h - 1, 1)?;
        let mut parts: Vec<&Tensor> = Vec::with_capacity(2 * pad_h + 1);
        for _ in 0..pad_h {
            parts.push(&top);
        }
        parts.push(&cur);
        for _ in 0..pad_h {
            parts.push(&bot);
        }
        cur = nn::cat(ctx, &parts, 3)?;
    }
    if pad_w > 0 {
        let w = cur.dim(4)?;
        let left = cur.narrow(4, 0, 1)?;
        let right = cur.narrow(4, w - 1, 1)?;
        let mut parts: Vec<&Tensor> = Vec::with_capacity(2 * pad_w + 1);
        for _ in 0..pad_w {
            parts.push(&left);
        }
        parts.push(&cur);
        for _ in 0..pad_w {
            parts.push(&right);
        }
        cur = nn::cat(ctx, &parts, 4)?;
    }
    Ok(cur)
}

/// First-frame-split nearest 3D upsampling (`HunyuanVideoUpsampleCausal3D`):
/// frame 0 is upsampled spatially by `(1, sh, sw)`; frames `1..T` are upsampled by `(st, sh, sw)`.
fn causal_upsample_nearest_5d(
    ctx: &StepCtx,
    x: &Tensor,
    factor: (usize, usize, usize),
) -> strassen::Result<Tensor> {
    let (st, sh, sw) = factor;
    if st == 1 && sh == 1 && sw == 1 {
        return x.contiguous(ctx);
    }
    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let h_out = h * sh;
    let w_out = w * sw;
    let mut cur = x.contiguous(ctx)?;
    if sh > 1 || sw > 1 {
        let flat = cur.view([b * c, t, h, w])?;
        let up_hw = nn::upsample_nearest_2d_hw(ctx, &flat, sh, sw)?;
        cur = up_hw.view([b, c, t, h_out, w_out])?;
    }
    if st > 1 && t > 1 {
        let t_tail = t - 1;
        let frame0 = cur.narrow(2, 0, 1)?.contiguous(ctx)?;
        let tail = cur.narrow(2, 1, t_tail)?.contiguous(ctx)?;
        let tail_4d = tail.view([b * c, 1, t_tail, h_out * w_out])?;
        let tail_up = nn::upsample_nearest_2d_hw(ctx, &tail_4d, st, 1)?;
        let tail_5d = tail_up.view([b, c, t_tail * st, h_out, w_out])?;
        cur = nn::cat(ctx, &[&frame0, &tail_5d], 2)?;
    }
    Ok(cur)
}

/// `HunyuanVideoCausalConv3d` wrapper (`<name>.conv.{weight,bias}`) with replicate padding.
#[derive(Debug, Clone)]
struct CausalConv3dLayer {
    conv: Conv3d,
    pad_t_left: usize,
    pad_h: usize,
    pad_w: usize,
}

impl CausalConv3dLayer {
    fn load(
        w: &WeightLoader,
        in_c: usize,
        out_c: usize,
        kernel: (usize, usize, usize),
        stride: (usize, usize, usize),
    ) -> strassen::Result<Self> {
        let cfg = Conv3dConfig::symmetric(in_c, out_c, kernel, (0, 0, 0))
            .with_stride(stride)
            .with_bias(true);
        let conv = w.conv3d("conv", cfg)?;
        Ok(Self {
            conv,
            pad_t_left: kernel.0.saturating_sub(1),
            pad_h: kernel.1 / 2,
            pad_w: kernel.2 / 2,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let padded = replicate_pad_5d(ctx, x, self.pad_t_left, self.pad_h, self.pad_w)?;
        self.conv.forward(ctx, &padded)
    }
}

/// `HunyuanVideoResnetBlockCausal3D`.
#[derive(Debug, Clone)]
struct ResnetBlock3D {
    norm1: GroupNorm,
    conv1: CausalConv3dLayer,
    norm2: GroupNorm,
    conv2: CausalConv3dLayer,
    conv_shortcut: Option<CausalConv3dLayer>,
}

impl ResnetBlock3D {
    fn load(
        w: &WeightLoader,
        in_c: usize,
        out_c: usize,
        groups: usize,
        eps: f32,
    ) -> strassen::Result<Self> {
        let norm1 = w.group_norm("norm1", groups, in_c, eps)?;
        let conv1 = CausalConv3dLayer::load(&w.pp("conv1"), in_c, out_c, (3, 3, 3), (1, 1, 1))?;
        let norm2 = w.group_norm("norm2", groups, out_c, eps)?;
        let conv2 = CausalConv3dLayer::load(&w.pp("conv2"), out_c, out_c, (3, 3, 3), (1, 1, 1))?;
        let conv_shortcut = if in_c != out_c {
            Some(CausalConv3dLayer::load(
                &w.pp("conv_shortcut"),
                in_c,
                out_c,
                (1, 1, 1),
                (1, 1, 1),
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

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let h = self.norm1.forward_silu(ctx, x)?;
        let h = self.conv1.forward(ctx, &h)?;
        let h = self.norm2.forward_silu(ctx, &h)?;
        let mut h = self.conv2.forward(ctx, &h)?;
        if let Some(sc) = &self.conv_shortcut {
            let res = sc.forward(ctx, x)?;
            nn::add_in_place(ctx, &mut h, &res)?;
        } else {
            nn::add_in_place(ctx, &mut h, x)?;
        }
        Ok(h)
    }
}

/// Single-head causal 3D attention inside `HunyuanVideoMidBlock3D`.
#[derive(Debug, Clone)]
struct MidAttention3D {
    group_norm: GroupNorm,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    attn: Attention,
    channels: usize,
}

impl MidAttention3D {
    fn load(w: &WeightLoader, channels: usize, groups: usize, eps: f32) -> strassen::Result<Self> {
        Ok(Self {
            group_norm: w.group_norm("group_norm", groups, channels, eps)?,
            to_q: w.linear_bias("to_q", channels, channels)?,
            to_k: w.linear_bias("to_k", channels, channels)?,
            to_v: w.linear_bias("to_v", channels, channels)?,
            to_out: w.pp("to_out").linear_bias("0", channels, channels)?,
            attn: Attention::new(1, channels),
            channels,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let spatial = h * w;
        let seq = t * spatial;

        let normed = self.group_norm.forward(ctx, x)?;
        // Permute [B, C, T, H, W] -> [B, T*H*W, C]
        let tokens = normed
            .permute(&[0, 2, 3, 4, 1])?
            .contiguous(ctx)?
            .view([b, seq, c])?;
        let q = self.to_q.forward(ctx, &tokens)?.view([b, seq, 1, c])?;
        let k = self.to_k.forward(ctx, &tokens)?.view([b, seq, 1, c])?;
        let v = self.to_v.forward(ctx, &tokens)?.view([b, seq, 1, c])?;

        // Frame-causal attention without dense `[seq, seq]` bias: frame `ft` queries `[B, spatial, 1, C]`
        // attend only to K/V prefix frames `0..=ft` (`[B, (ft+1)*spatial, 1, C]`).
        // Route CUDA BF16 through Tensor-Core `nn::tiled_single_head_sdpa_bf16` (avoiding scalar
        // `flash_sdpa_hd512_bf16` on `head_dim = 512`), falling back to `Attention` on CPU / F32.
        const MID_ATTN_TILE_Q: usize = 2048;
        let use_tiled_sdpa = ctx.engine().is_cuda()
            && ctx.engine().has_row_softmax_bf16()
            && q.dtype() == DType::Bf16;
        let attn_out = if t > 1 {
            let mut frame_outs = Vec::with_capacity(t);
            for ft in 0..t {
                let q_f = q.narrow(1, ft * spatial, spatial)?.contiguous(ctx)?;
                let k_f = k.narrow(1, 0, (ft + 1) * spatial)?.contiguous(ctx)?;
                let v_f = v.narrow(1, 0, (ft + 1) * spatial)?.contiguous(ctx)?;
                let o_f = if use_tiled_sdpa {
                    let mut buf = ctx.alloc([b, spatial, 1, c], DType::Bf16)?;
                    nn::tiled_single_head_sdpa_bf16(
                        ctx,
                        &q_f,
                        &k_f,
                        &v_f,
                        &mut buf,
                        MID_ATTN_TILE_Q,
                    )?;
                    buf
                } else {
                    self.attn.forward(
                        ctx,
                        &q_f,
                        &k_f,
                        &v_f,
                        AttnSpec::new()
                            .with_ulysses(UlyssesMode::Disabled)
                            .with_exact_layer(true),
                    )?
                };
                frame_outs.push(o_f);
            }
            let refs: Vec<&Tensor> = frame_outs.iter().collect();
            nn::cat(ctx, &refs, 1)?
        } else if use_tiled_sdpa {
            let mut buf = ctx.alloc([b, seq, 1, c], DType::Bf16)?;
            nn::tiled_single_head_sdpa_bf16(ctx, &q, &k, &v, &mut buf, MID_ATTN_TILE_Q)?;
            buf
        } else {
            self.attn.forward(
                ctx,
                &q,
                &k,
                &v,
                AttnSpec::new()
                    .with_ulysses(UlyssesMode::Disabled)
                    .with_exact_layer(true),
            )?
        };

        let proj = self.to_out.forward(ctx, &attn_out.view([b, seq, self.channels])?)?;
        let mut back = proj
            .view([b, t, h, w, c])?
            .permute(&[0, 4, 1, 2, 3])?
            .contiguous(ctx)?;
        nn::add_in_place(ctx, &mut back, x)?;
        Ok(back)
    }
}

#[derive(Debug, Clone)]
struct MidBlock3D {
    resnet0: ResnetBlock3D,
    attention: Option<MidAttention3D>,
    resnet1: ResnetBlock3D,
}

impl MidBlock3D {
    fn load(w: &WeightLoader, channels: usize, cfg: &HunyuanVideoVaeConfig) -> strassen::Result<Self> {
        let res_w = w.pp("resnets");
        let resnet0 = ResnetBlock3D::load(&res_w.pp("0"), channels, channels, cfg.norm_num_groups, cfg.norm_eps)?;
        let attention = if cfg.mid_block_add_attention {
            Some(MidAttention3D::load(
                &w.pp("attentions").pp("0"),
                channels,
                cfg.norm_num_groups,
                cfg.norm_eps,
            )?)
        } else {
            None
        };
        let resnet1 = ResnetBlock3D::load(&res_w.pp("1"), channels, channels, cfg.norm_num_groups, cfg.norm_eps)?;
        Ok(Self {
            resnet0,
            attention,
            resnet1,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let mut h = self.resnet0.forward(ctx, x)?;
        if let Some(attn) = &self.attention {
            h = attn.forward(ctx, &h)?;
        }
        self.resnet1.forward(ctx, &h)
    }
}

#[derive(Debug, Clone)]
struct DownBlock3D {
    resnets: Vec<ResnetBlock3D>,
    downsampler: Option<CausalConv3dLayer>,
}

impl DownBlock3D {
    fn load(
        w: &WeightLoader,
        in_c: usize,
        out_c: usize,
        stride: Option<(usize, usize, usize)>,
        cfg: &HunyuanVideoVaeConfig,
    ) -> strassen::Result<Self> {
        let res_w = w.pp("resnets");
        let mut resnets = Vec::with_capacity(cfg.layers_per_block);
        let mut cur_in = in_c;
        for i in 0..cfg.layers_per_block {
            resnets.push(ResnetBlock3D::load(
                &res_w.pp(i.to_string()),
                cur_in,
                out_c,
                cfg.norm_num_groups,
                cfg.norm_eps,
            )?);
            cur_in = out_c;
        }
        let downsampler = match stride {
            Some(st) => Some(CausalConv3dLayer::load(
                &w.pp("downsamplers").pp("0").pp("conv"),
                out_c,
                out_c,
                (3, 3, 3),
                st,
            )?),
            None => None,
        };
        Ok(Self {
            resnets,
            downsampler,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let mut h = x.contiguous(ctx)?;
        for r in &self.resnets {
            h = r.forward(ctx, &h)?;
        }
        if let Some(ds) = &self.downsampler {
            h = ds.forward(ctx, &h)?;
        }
        Ok(h)
    }
}

#[derive(Debug, Clone)]
struct UpBlock3D {
    resnets: Vec<ResnetBlock3D>,
    upsample_factor: Option<(usize, usize, usize)>,
    upsampler: Option<CausalConv3dLayer>,
}

impl UpBlock3D {
    fn load(
        w: &WeightLoader,
        in_c: usize,
        out_c: usize,
        factor: Option<(usize, usize, usize)>,
        cfg: &HunyuanVideoVaeConfig,
    ) -> strassen::Result<Self> {
        let res_w = w.pp("resnets");
        let num_res = cfg.layers_per_block + 1;
        let mut resnets = Vec::with_capacity(num_res);
        let mut cur_in = in_c;
        for i in 0..num_res {
            resnets.push(ResnetBlock3D::load(
                &res_w.pp(i.to_string()),
                cur_in,
                out_c,
                cfg.norm_num_groups,
                cfg.norm_eps,
            )?);
            cur_in = out_c;
        }
        let upsampler = match factor {
            Some(_) => Some(CausalConv3dLayer::load(
                &w.pp("upsamplers").pp("0").pp("conv"),
                out_c,
                out_c,
                (3, 3, 3),
                (1, 1, 1),
            )?),
            None => None,
        };
        Ok(Self {
            resnets,
            upsample_factor: factor,
            upsampler,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let mut h = x.contiguous(ctx)?;
        for r in &self.resnets {
            let next_shape = [
                h.dim(0)?,
                r.conv2.conv.config.out_channels,
                h.dim(2)?,
                h.dim(3)?,
                h.dim(4)?,
            ];
            let dtype = h.dtype();
            h = ctx.scoped_out(next_shape, dtype, |s, out| {
                let y = r.forward(s, &h)?;
                nn::copy_into(s, &y, out)
            })?;
        }
        if let (Some(factor), Some(up)) = (self.upsample_factor, &self.upsampler) {
            let (b, c, t, hh, ww) = (h.dim(0)?, h.dim(1)?, h.dim(2)?, h.dim(3)?, h.dim(4)?);
            let out_t = if factor.0 > 1 && t > 1 {
                1 + (t - 1) * factor.0
            } else {
                t
            };
            let dtype = h.dtype();
            h = ctx.scoped_out([b, c, out_t, hh * factor.1, ww * factor.2], dtype, |s, out| {
                let u = causal_upsample_nearest_5d(s, &h, factor)?;
                let y = up.forward(s, &u)?;
                nn::copy_into(s, &y, out)
            })?;
        }
        Ok(h)
    }
}

#[derive(Debug, Clone)]
struct Encoder3D {
    conv_in: CausalConv3dLayer,
    down_blocks: Vec<DownBlock3D>,
    mid_block: MidBlock3D,
    conv_norm_out: GroupNorm,
    conv_out: CausalConv3dLayer,
}

impl Encoder3D {
    fn load(w: &WeightLoader, cfg: &HunyuanVideoVaeConfig) -> strassen::Result<Self> {
        let c0 = cfg.block_out_channels[0];
        let clast = *cfg.block_out_channels.last().expect("non-empty channels");
        let conv_in = CausalConv3dLayer::load(&w.pp("conv_in"), cfg.in_channels, c0, (3, 3, 3), (1, 1, 1))?;
        let db_w = w.pp("down_blocks");
        let mut down_blocks = Vec::with_capacity(cfg.block_out_channels.len());
        let mut prev_c = c0;
        for (i, &out_c) in cfg.block_out_channels.iter().enumerate() {
            down_blocks.push(DownBlock3D::load(
                &db_w.pp(i.to_string()),
                prev_c,
                out_c,
                cfg.downsample_strides(i),
                cfg,
            )?);
            prev_c = out_c;
        }
        let mid_block = MidBlock3D::load(&w.pp("mid_block"), clast, cfg)?;
        let conv_norm_out = w.group_norm("conv_norm_out", cfg.norm_num_groups, clast, cfg.norm_eps)?;
        let conv_out = CausalConv3dLayer::load(
            &w.pp("conv_out"),
            clast,
            2 * cfg.latent_channels,
            (3, 3, 3),
            (1, 1, 1),
        )?;
        Ok(Self {
            conv_in,
            down_blocks,
            mid_block,
            conv_norm_out,
            conv_out,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let mut h = self.conv_in.forward(ctx, x)?;
        for db in &self.down_blocks {
            h = db.forward(ctx, &h)?;
        }
        h = self.mid_block.forward(ctx, &h)?;
        h = self.conv_norm_out.forward_silu(ctx, &h)?;
        self.conv_out.forward(ctx, &h)
    }
}

#[derive(Debug, Clone)]
struct Decoder3D {
    conv_in: CausalConv3dLayer,
    mid_block: MidBlock3D,
    up_blocks: Vec<UpBlock3D>,
    conv_norm_out: GroupNorm,
    conv_out: CausalConv3dLayer,
}

impl Decoder3D {
    fn load(w: &WeightLoader, cfg: &HunyuanVideoVaeConfig) -> strassen::Result<Self> {
        let c0 = cfg.block_out_channels[0];
        let clast = *cfg.block_out_channels.last().expect("non-empty channels");
        let conv_in = CausalConv3dLayer::load(&w.pp("conv_in"), cfg.latent_channels, clast, (3, 3, 3), (1, 1, 1))?;
        let mid_block = MidBlock3D::load(&w.pp("mid_block"), clast, cfg)?;

        let rev_ch: Vec<usize> = cfg.block_out_channels.iter().rev().copied().collect();
        let ub_w = w.pp("up_blocks");
        let mut up_blocks = Vec::with_capacity(rev_ch.len());
        let mut prev_c = rev_ch[0];
        for (i, &out_c) in rev_ch.iter().enumerate() {
            up_blocks.push(UpBlock3D::load(
                &ub_w.pp(i.to_string()),
                prev_c,
                out_c,
                cfg.upsample_factors(i),
                cfg,
            )?);
            prev_c = out_c;
        }

        let conv_norm_out = w.group_norm("conv_norm_out", cfg.norm_num_groups, c0, cfg.norm_eps)?;
        let conv_out = CausalConv3dLayer::load(&w.pp("conv_out"), c0, cfg.out_channels, (3, 3, 3), (1, 1, 1))?;
        Ok(Self {
            conv_in,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
        })
    }

    fn forward(&self, ctx: &StepCtx, z: &Tensor) -> strassen::Result<Tensor> {
        let mut h = self.conv_in.forward(ctx, z)?;
        h = self.mid_block.forward(ctx, &h)?;
        for ub in &self.up_blocks {
            h = ub.forward(ctx, &h)?;
        }
        h = self.conv_norm_out.forward_silu(ctx, &h)?;
        self.conv_out.forward(ctx, &h)
    }
}

#[derive(Debug, Clone)]
struct HunyuanVideoVaeInner {
    quant_conv: Conv3d,
    post_quant_conv: Conv3d,
    encoder: Encoder3D,
    decoder: Decoder3D,
}

/// Complete 248-tensor `AutoencoderKLHunyuanVideo` video VAE.
pub struct AutoencoderKLHunyuanVideo {
    config: HunyuanVideoVaeConfig,
    inner: PinnedModule<HunyuanVideoVaeInner>,
    manifest: WeightManifest,
}

impl AutoencoderKLHunyuanVideo {
    pub fn load(config: &HunyuanVideoVaeConfig, w: WeightLoader) -> Result<Self> {
        let inner = w.pinned_group("hunyuan_video_vae", |g| {
            let z2 = 2 * config.latent_channels;
            let quant_conv = g.conv3d(
                "quant_conv",
                Conv3dConfig::symmetric(z2, z2, (1, 1, 1), (0, 0, 0)).with_bias(true),
            )?;
            let post_quant_conv = g.conv3d(
                "post_quant_conv",
                Conv3dConfig::symmetric(
                    config.latent_channels,
                    config.latent_channels,
                    (1, 1, 1),
                    (0, 0, 0),
                )
                .with_bias(true),
            )?;
            let encoder = Encoder3D::load(&g.pp("encoder"), config)?;
            let decoder = Decoder3D::load(&g.pp("decoder"), config)?;
            Ok(HunyuanVideoVaeInner {
                quant_conv,
                post_quant_conv,
                encoder,
                decoder,
            })
        })?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config: config.clone(),
            inner,
            manifest,
        })
    }

    pub fn config(&self) -> &HunyuanVideoVaeConfig {
        &self.config
    }

    pub fn manifest(&self) -> &WeightManifest {
        &self.manifest
    }

    /// Encode RGB video `[B, 3, T, H, W]` in `[-1, 1]` into scaled deterministic posterior mean
    /// latents `[B, 16, T_lat, H/8, W/8]` (already multiplied by `scaling_factor = 0.476986`),
    /// using automatic spatial/temporal tiling when inputs exceed 24 GB VRAM tile bounds.
    pub fn encode(&self, ctx: &StepCtx, video_ncthw: &Tensor) -> Result<Tensor> {
        self.encode_tiled(ctx, video_ncthw, 8, 2, 32, 8)
    }

    /// Encode RGB video with explicit latent-space temporal/spatial tile & overlap sizes.
    pub fn encode_tiled(
        &self,
        ctx: &StepCtx,
        video_ncthw: &Tensor,
        tile_lat_t: usize,
        overlap_lat_t: usize,
        tile_lat_hw: usize,
        overlap_lat_hw: usize,
    ) -> Result<Tensor> {
        let (b, c_in, t, h, w) = (
            video_ncthw.dim(0)?,
            video_ncthw.dim(1)?,
            video_ncthw.dim(2)?,
            video_ncthw.dim(3)?,
            video_ncthw.dim(4)?,
        );
        let t_ratio = self.config.temporal_compression_ratio;
        let s_ratio = self.config.spatial_compression_ratio;
        let max_px_t = 1 + tile_lat_t.saturating_sub(1) * t_ratio;
        let max_px_hw = tile_lat_hw * s_ratio;
        if t <= max_px_t && h <= max_px_hw && w <= max_px_hw {
            return self.encode_single_tile(ctx, video_ncthw);
        }

        let t_lat_out = if t > 1 { 1 + (t - 1) / t_ratio } else { 1 };
        let h_lat_out = h / s_ratio;
        let w_lat_out = w / s_ratio;
        let c_lat = self.config.latent_channels;

        let stride_lat_t = tile_lat_t.saturating_sub(overlap_lat_t).max(1);
        let stride_px_t = stride_lat_t * t_ratio;
        let tile_px_t = max_px_t;
        let tile_px_hw = max_px_hw;
        let stride_px_hw = tile_lat_hw.saturating_sub(overlap_lat_hw).max(1) * s_ratio;

        let t_starts = compute_tile_starts(t, tile_px_t, stride_px_t);
        let h_starts = compute_tile_starts(h, tile_px_hw, stride_px_hw);
        let w_starts = compute_tile_starts(w, tile_px_hw, stride_px_hw);

        let src_f32 = ctx.to_host_f32(video_ncthw)?;
        let out_total = b * c_lat * t_lat_out * h_lat_out * w_lat_out;
        let mut accum = vec![0.0f32; out_total];
        let mut weight_sum = vec![0.0f32; out_total];

        for (ti_idx, &ts) in t_starts.iter().enumerate() {
            let raw_te = (ts + tile_px_t).min(t);
            // Snap chunk frame length to `1 + k * t_ratio` when `ts == 0` or `k * t_ratio + 1`.
            let len_t = raw_te - ts;
            let snapped_len_t = if len_t > 1 {
                1 + ((len_t - 1) / t_ratio) * t_ratio
            } else {
                1
            };
            let te = ts + snapped_len_t;
            let lat_ts = ts / t_ratio;
            for (hi_idx, &hs) in h_starts.iter().enumerate() {
                let he = (hs + tile_px_hw).min(h);
                let lat_hs = hs / s_ratio;
                for (wi_idx, &ws) in w_starts.iter().enumerate() {
                    let we = (ws + tile_px_hw).min(w);
                    let lat_ws = ws / s_ratio;
                    let sub_t = te - ts;
                    let sub_h = he - hs;
                    let sub_w = we - ws;
                    let sub_buf = slice_ncthw_f32(&src_f32, b, c_in, t, h, w, ts, sub_t, hs, sub_h, ws, sub_w);
                    let tile_out = ctx.scope(|s| {
                        let sub_tensor = s.from_host_f32(&sub_buf, [b, c_in, sub_t, sub_h, sub_w])?;
                        let enc = self
                            .encode_single_tile(s, &sub_tensor)
                            .map_err(|e| strassen::Error::Kernel(e.to_string()))?;
                        let out_shape = (enc.dim(2)?, enc.dim(3)?, enc.dim(4)?);
                        let host = s.to_host_f32(&enc)?;
                        Ok((host, out_shape))
                    })?;
                    let (tile_f32, (lt, lh, lw)) = tile_out;
                    let wt = feather_1d(lt, ti_idx > 0, ti_idx + 1 < t_starts.len(), overlap_lat_t);
                    let wh = feather_1d(lh, hi_idx > 0, hi_idx + 1 < h_starts.len(), overlap_lat_hw);
                    let ww = feather_1d(lw, wi_idx > 0, wi_idx + 1 < w_starts.len(), overlap_lat_hw);
                    accumulate_tile_ncthw(
                        &mut accum,
                        &mut weight_sum,
                        &tile_f32,
                        b,
                        c_lat,
                        t_lat_out,
                        h_lat_out,
                        w_lat_out,
                        lat_ts,
                        lt,
                        lat_hs,
                        lh,
                        lat_ws,
                        lw,
                        &wt,
                        &wh,
                        &ww,
                    );
                }
            }
        }
        for i in 0..out_total {
            if weight_sum[i] > 0.0 {
                accum[i] /= weight_sum[i];
            }
        }
        Ok(ctx.from_host_f32(&accum, [b, c_lat, t_lat_out, h_lat_out, w_lat_out])?)
    }

    fn encode_single_tile(&self, ctx: &StepCtx, video_ncthw: &Tensor) -> Result<Tensor> {
        let x = nn::to_dtype(ctx, video_ncthw, DType::Bf16)?;
        self.inner
            .with_pinned(ctx, |m| {
                let h = m.encoder.forward(ctx, &x)?;
                let moments = m.quant_conv.forward(ctx, &h)?;
                let mut mean = moments
                    .narrow(1, 0, self.config.latent_channels)?
                    .contiguous(ctx)?;
                nn::scale_in_place(ctx, &mut mean, self.config.scaling_factor as f32)?;
                nn::to_dtype(ctx, &mean, DType::F32)
            })
            .map_err(Kandinsky6Error::from)
    }

    /// Estimate peak GPU working-set bytes required to decode a single `[b, C_lat, t_lat, h_lat, w_lat]`
    /// latent tile in BF16 (`block_out_channels[0]` peak full-resolution 3D activation stage × 6
    /// live buffers + `512 MiB` cuDNN/allocator headroom).
    pub fn estimate_decode_tile_vram_bytes(
        &self,
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> u64 {
        const MIB: u64 = 1024 * 1024;
        if b == 0 || t_lat == 0 || h_lat == 0 || w_lat == 0 {
            return 0;
        }
        let t_out = if t_lat > 1 {
            1 + (t_lat - 1).saturating_mul(self.config.temporal_compression_ratio)
        } else {
            1
        };
        let h_out = h_lat.saturating_mul(self.config.spatial_compression_ratio);
        let w_out = w_lat.saturating_mul(self.config.spatial_compression_ratio);
        let c0 = self.config.block_out_channels.first().copied().unwrap_or(128);
        let full_stage_bf16 = (b as u64)
            .saturating_mul(c0 as u64)
            .saturating_mul(t_out as u64)
            .saturating_mul(h_out as u64)
            .saturating_mul(w_out as u64)
            .saturating_mul(2);
        full_stage_bf16.saturating_mul(6).saturating_add(512 * MIB)
    }

    /// Select adaptive `(tile_lat_t, overlap_lat_t, tile_lat_hw, overlap_lat_hw)` for decoding
    /// `[b, C_lat, t_lat, h_lat, w_lat]` given live free GPU VRAM (`free_vram_bytes`).
    ///
    /// Progression from fastest to lowest VRAM:
    /// 1. Untiled (`t_lat, 0, max(h_lat, w_lat), 0`) when the full clip fits in free VRAM.
    /// 2. Temporal-only tiling (`tile_lat_t = 8` or `4`, full spatial frame, zero spatial seams).
    /// 3. Large `512×512` spatial tiles (`tile_lat_hw = 64, ov = 8`) with `tile_lat_t = 8` or `4`.
    /// 4. Conservative `256×256` spatial tiles (`tile_lat_t = 8, ov = 2, tile_lat_hw = 32, ov = 4`)
    ///    when VRAM is tight or unknown (`None` / CPU).
    pub fn select_decode_tiling_for_free_vram(
        &self,
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        free_vram_bytes: Option<u64>,
    ) -> (usize, usize, usize, usize) {
        const FALLBACK: (usize, usize, usize, usize) = (8, 2, 32, 4);
        let Some(free) = free_vram_bytes else {
            return FALLBACK;
        };
        if free == 0 {
            return FALLBACK;
        }
        let full_t = t_lat.max(1);
        let full_hw = h_lat.max(w_lat).max(1);
        let candidates = [
            (full_t, 0usize, full_hw, 0usize),
            (8usize, 2usize, full_hw, 0usize),
            (4usize, 1usize, full_hw, 0usize),
            (8usize, 2usize, 64usize, 8usize),
            (4usize, 1usize, 64usize, 8usize),
            FALLBACK,
        ];
        for &(tt, ot, thw, ohw) in &candidates {
            let eff_t = t_lat.min(tt);
            let eff_h = h_lat.min(thw);
            let eff_w = w_lat.min(thw);
            if self.estimate_decode_tile_vram_bytes(b, eff_t, eff_h, eff_w) <= free {
                return (tt, ot, thw, ohw);
            }
        }
        FALLBACK
    }

    /// Decode scaled video latents `[B, 16, T_lat, H/8, W/8]` into RGB video `[B, 3, T, H, W]`
    /// clamped to `[-1.0, 1.0]` (`T = (T_lat - 1) * 4 + 1`), using VRAM-adaptive untiled /
    /// temporal / spatial tiling based on live free GPU VRAM.
    pub fn decode(&self, ctx: &StepCtx, latents_ncthw: &Tensor) -> Result<Tensor> {
        let (b, t_lat, h_lat, w_lat) = (
            latents_ncthw.dim(0)?,
            latents_ncthw.dim(2)?,
            latents_ncthw.dim(3)?,
            latents_ncthw.dim(4)?,
        );
        let budget = ctx.engine().vram_budget_bytes();
        let free_vram = ctx.engine().mem_info().map(|(used, total)| {
            let live_free = total.saturating_sub(used);
            if budget > 0 {
                live_free.min(budget)
            } else {
                live_free
            }
        });
        let (tt, ot, thw, ohw) =
            self.select_decode_tiling_for_free_vram(b, t_lat, h_lat, w_lat, free_vram);
        self.decode_tiled(ctx, latents_ncthw, tt, ot, thw, ohw)
    }

    /// Decode scaled video latents with explicit latent-space temporal/spatial tile & overlap sizes.
    pub fn decode_tiled(
        &self,
        ctx: &StepCtx,
        latents_ncthw: &Tensor,
        tile_lat_t: usize,
        overlap_lat_t: usize,
        tile_lat_hw: usize,
        overlap_lat_hw: usize,
    ) -> Result<Tensor> {
        let (b, c_lat, t_lat, h_lat, w_lat) = (
            latents_ncthw.dim(0)?,
            latents_ncthw.dim(1)?,
            latents_ncthw.dim(2)?,
            latents_ncthw.dim(3)?,
            latents_ncthw.dim(4)?,
        );
        if t_lat <= tile_lat_t && h_lat <= tile_lat_hw && w_lat <= tile_lat_hw {
            return self.decode_single_tile(ctx, latents_ncthw);
        }

        let t_ratio = self.config.temporal_compression_ratio;
        let s_ratio = self.config.spatial_compression_ratio;
        let t_out = if t_lat > 1 { 1 + (t_lat - 1) * t_ratio } else { 1 };
        let h_out = h_lat * s_ratio;
        let w_out = w_lat * s_ratio;
        let c_out = self.config.out_channels;

        let stride_t = tile_lat_t.saturating_sub(overlap_lat_t).max(1);
        let stride_hw = tile_lat_hw.saturating_sub(overlap_lat_hw).max(1);
        let t_starts = compute_tile_starts(t_lat, tile_lat_t, stride_t);
        let h_starts = compute_tile_starts(h_lat, tile_lat_hw, stride_hw);
        let w_starts = compute_tile_starts(w_lat, tile_lat_hw, stride_hw);

        let src_f32 = ctx.to_host_f32(latents_ncthw)?;
        let out_total = b * c_out * t_out * h_out * w_out;
        let mut accum = vec![0.0f32; out_total];
        let mut weight_sum = vec![0.0f32; out_total];

        let ov_px_t = 1 + overlap_lat_t.saturating_sub(1) * t_ratio;
        let ov_px_hw = overlap_lat_hw * s_ratio;

        for (ti_idx, &ts) in t_starts.iter().enumerate() {
            let te = (ts + tile_lat_t).min(t_lat);
            let sub_t = te - ts;
            let px_ts = ts * t_ratio;
            for (hi_idx, &hs) in h_starts.iter().enumerate() {
                let he = (hs + tile_lat_hw).min(h_lat);
                let sub_h = he - hs;
                let px_hs = hs * s_ratio;
                for (wi_idx, &ws) in w_starts.iter().enumerate() {
                    let we = (ws + tile_lat_hw).min(w_lat);
                    let sub_w = we - ws;
                    let px_ws = ws * s_ratio;
                    let sub_buf = slice_ncthw_f32(
                        &src_f32, b, c_lat, t_lat, h_lat, w_lat, ts, sub_t, hs, sub_h, ws, sub_w,
                    );
                    let tile_out = ctx.scope(|s| {
                        let sub_tensor = s.from_host_f32(&sub_buf, [b, c_lat, sub_t, sub_h, sub_w])?;
                        let dec = self
                            .decode_single_tile(s, &sub_tensor)
                            .map_err(|e| strassen::Error::Kernel(e.to_string()))?;
                        let out_shape = (dec.dim(2)?, dec.dim(3)?, dec.dim(4)?);
                        let host = s.to_host_f32(&dec)?;
                        Ok((host, out_shape))
                    })?;
                    let (tile_f32, (pt, ph, pw)) = tile_out;
                    let wt = feather_1d(pt, ti_idx > 0, ti_idx + 1 < t_starts.len(), ov_px_t);
                    let wh = feather_1d(ph, hi_idx > 0, hi_idx + 1 < h_starts.len(), ov_px_hw);
                    let ww = feather_1d(pw, wi_idx > 0, wi_idx + 1 < w_starts.len(), ov_px_hw);
                    accumulate_tile_ncthw(
                        &mut accum,
                        &mut weight_sum,
                        &tile_f32,
                        b,
                        c_out,
                        t_out,
                        h_out,
                        w_out,
                        px_ts,
                        pt,
                        px_hs,
                        ph,
                        px_ws,
                        pw,
                        &wt,
                        &wh,
                        &ww,
                    );
                }
            }
        }
        for i in 0..out_total {
            if weight_sum[i] > 0.0 {
                accum[i] = (accum[i] / weight_sum[i]).clamp(-1.0, 1.0);
            }
        }
        Ok(ctx.from_host_f32(&accum, [b, c_out, t_out, h_out, w_out])?)
    }

    fn decode_single_tile(&self, ctx: &StepCtx, latents_ncthw: &Tensor) -> Result<Tensor> {
        let mut z = nn::to_dtype(ctx, latents_ncthw, DType::Bf16)?;
        nn::scale_in_place(ctx, &mut z, (1.0 / self.config.scaling_factor) as f32)?;
        self.inner
            .with_pinned(ctx, |m| {
                let post = m.post_quant_conv.forward(ctx, &z)?;
                let mut dec = m.decoder.forward(ctx, &post)?;
                nn::clamp_in_place(ctx, &mut dec, -1.0, 1.0)?;
                Ok(dec)
            })
            .map_err(Kandinsky6Error::from)
    }
}

fn compute_tile_starts(total: usize, tile: usize, stride: usize) -> Vec<usize> {
    if total <= tile {
        return vec![0];
    }
    let mut starts = Vec::new();
    let mut pos = 0usize;
    loop {
        if pos + tile >= total {
            starts.push(total.saturating_sub(tile));
            break;
        }
        starts.push(pos);
        pos += stride;
    }
    starts.dedup();
    starts
}

fn feather_1d(len: usize, has_prev: bool, has_next: bool, overlap: usize) -> Vec<f32> {
    let mut w = vec![1.0f32; len];
    let ov = overlap.min(len);
    if has_prev && ov > 0 {
        for (i, slot) in w.iter_mut().take(ov).enumerate() {
            *slot *= (i + 1) as f32 / (ov + 1) as f32;
        }
    }
    if has_next && ov > 0 {
        for i in 0..ov {
            let idx = len - 1 - i;
            w[idx] *= (i + 1) as f32 / (ov + 1) as f32;
        }
    }
    w
}

#[allow(clippy::too_many_arguments)]
fn slice_ncthw_f32(
    src: &[f32],
    b: usize,
    c: usize,
    t: usize,
    h: usize,
    w: usize,
    ts: usize,
    sub_t: usize,
    hs: usize,
    sub_h: usize,
    ws: usize,
    sub_w: usize,
) -> Vec<f32> {
    let mut dst = vec![0.0f32; b * c * sub_t * sub_h * sub_w];
    for bi in 0..b {
        for ci in 0..c {
            let s_bc = (bi * c + ci) * t * h * w;
            let d_bc = (bi * c + ci) * sub_t * sub_h * sub_w;
            for dt in 0..sub_t {
                for dh in 0..sub_h {
                    let s_row = s_bc + ((ts + dt) * h + (hs + dh)) * w + ws;
                    let d_row = d_bc + (dt * sub_h + dh) * sub_w;
                    dst[d_row..d_row + sub_w].copy_from_slice(&src[s_row..s_row + sub_w]);
                }
            }
        }
    }
    dst
}

#[allow(clippy::too_many_arguments)]
fn accumulate_tile_ncthw(
    accum: &mut [f32],
    weight_sum: &mut [f32],
    tile: &[f32],
    b: usize,
    c: usize,
    t_out: usize,
    h_out: usize,
    w_out: usize,
    ts: usize,
    lt: usize,
    hs: usize,
    lh: usize,
    ws: usize,
    lw: usize,
    wt: &[f32],
    wh: &[f32],
    ww: &[f32],
) {
    for bi in 0..b {
        for ci in 0..c {
            let d_bc = (bi * c + ci) * t_out * h_out * w_out;
            let s_bc = (bi * c + ci) * lt * lh * lw;
            for (dt, &w_t) in wt.iter().enumerate().take(lt) {
                let ot = ts + dt;
                if ot >= t_out {
                    continue;
                }
                for (dh, &w_h) in wh.iter().enumerate().take(lh) {
                    let oh = hs + dh;
                    if oh >= h_out {
                        continue;
                    }
                    let w_th = w_t * w_h;
                    let d_row = d_bc + (ot * h_out + oh) * w_out + ws;
                    let s_row = s_bc + (dt * lh + dh) * lw;
                    for (dw, &w_w) in ww.iter().enumerate().take(lw) {
                        let ow = ws + dw;
                        if ow >= w_out {
                            continue;
                        }
                        let weight = w_th * w_w;
                        accum[d_row + dw] += tile[s_row + dw] * weight;
                        weight_sum[d_row + dw] += weight;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_decode_tiling_adapts_to_free_vram() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let cfg = HunyuanVideoVaeConfig::canonical();
        let vae = AutoencoderKLHunyuanVideo::load(&cfg, WeightLoader::manifest()).unwrap();

        // 768×512 (`h_lat=64, w_lat=96`), 121 frames (`t_lat=31`).
        let (b, t_lat, h_lat, w_lat) = (1, 31, 64, 96);

        // CPU (`None`) and zero VRAM retain conservative `(8, 2, 32, 4)` tiling.
        assert_eq!(
            vae.select_decode_tiling_for_free_vram(b, t_lat, h_lat, w_lat, None),
            (8, 2, 32, 4)
        );
        assert_eq!(
            vae.select_decode_tiling_for_free_vram(b, t_lat, h_lat, w_lat, Some(0)),
            (8, 2, 32, 4)
        );

        // Short clip (`t_lat=4`, 13 frames, 768×512) fits completely untiled on 24+ GB GPUs.
        assert_eq!(
            vae.select_decode_tiling_for_free_vram(b, 4, h_lat, w_lat, Some(16 * GIB)),
            (4, 0, 96, 0)
        );

        // Long 121-frame clip on H100 (`40 GiB` free) runs temporal-only `t=8` with full spatial frame.
        assert_eq!(
            vae.select_decode_tiling_for_free_vram(b, t_lat, h_lat, w_lat, Some(40 * GIB)),
            (8, 2, 96, 0)
        );

        // 24 GB GPU (`10 GiB` free) drops to temporal-only `t=4`, still avoiding `256×256` micro-tiling.
        assert_eq!(
            vae.select_decode_tiling_for_free_vram(b, t_lat, h_lat, w_lat, Some(10 * GIB)),
            (4, 1, 96, 0)
        );

        // Tight VRAM (`6 GiB` free) uses large `512×512` tiles (`tile_lat_hw = 64`), and `2 GiB` falls back to `256×256`.
        assert_eq!(
            vae.select_decode_tiling_for_free_vram(b, t_lat, h_lat, w_lat, Some(6 * GIB)),
            (4, 1, 64, 8)
        );
        assert_eq!(
            vae.select_decode_tiling_for_free_vram(b, t_lat, h_lat, w_lat, Some(2 * GIB)),
            (8, 2, 32, 4)
        );
    }
}
