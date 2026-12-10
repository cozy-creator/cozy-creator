//! Image latent adapters (`UNetDown` / `patch_embed`, `UNetUp` / `final_layer`) and sinusoidal
//! `TimestepEmbedder` (**GELU**, not SiLU) for `Hunyuan-Image-3`.
//!
//! Strictly `#![forbid(unsafe_code)]`.

use strassen::nn::{
    Conv2d, Conv2dConfig, GroupNorm, Linear, add_in_place, affine_modulate, contiguous, gelu, silu,
};
use strassen::v1::ctx::StepCtx;
use strassen::v1::tensor::{DType, Tensor};
use strassen::v1::weights::{PinnedModule, WeightLoader};
use strassen::{Error, Result};

use crate::config::HunyuanImage3Config;

/// Sinusoidal timestep embedding matching `modeling_hunyuan_image_3.py::timestep_embedding`
/// (`[cos(t * freqs), sin(t * freqs)]`, `dim = 256`, `max_period = 10000`).
pub fn sinusoidal_timestep_embedding(timesteps: &[f32], dim: usize, max_period: f64) -> Vec<f32> {
    let half = dim / 2;
    let neg_log_max = -max_period.ln();
    let freqs: Vec<f64> = (0..half)
        .map(|i| (neg_log_max * (i as f64) / (half as f64)).exp())
        .collect();
    let mut out = vec![0.0f32; timesteps.len() * dim];
    for (b, &t) in timesteps.iter().enumerate() {
        let row = &mut out[b * dim..(b + 1) * dim];
        let tf = f64::from(t);
        for i in 0..half {
            let angle = tf * freqs[i];
            row[i] = angle.cos() as f32;
            row[half + i] = angle.sin() as f32;
        }
    }
    out
}

/// Scalar timestep / guidance embedder (`256 -> hidden_size -> hidden_size` with **exact GELU**).
#[derive(Debug, Clone)]
pub struct TimestepEmbedder {
    pub mlp_0: Linear,
    pub mlp_2: Linear,
    pub frequency_embedding_size: usize,
    pub max_period: f64,
}

impl TimestepEmbedder {
    pub fn load(wl: &WeightLoader, hidden_size: usize) -> Result<Self> {
        let freq_dim = 256;
        let mlp = wl.pp("mlp");
        Ok(Self {
            mlp_0: mlp.linear_bias_no_quant("0", freq_dim, hidden_size)?,
            mlp_2: mlp.linear_bias_no_quant("2", hidden_size, hidden_size)?,
            frequency_embedding_size: freq_dim,
            max_period: 10_000.0,
        })
    }

    /// Embed scalar timesteps `&[f32]` of length `B` into `[B, hidden_size]` BF16.
    pub fn forward_scalars(&self, ctx: &StepCtx, timesteps: &[f32]) -> Result<Tensor> {
        let freq = sinusoidal_timestep_embedding(
            timesteps,
            self.frequency_embedding_size,
            self.max_period,
        );
        let x = ctx.from_host_f32_as_bf16(&freq, [timesteps.len(), self.frequency_embedding_size])?;
        let h = self.mlp_0.forward(ctx, &x)?;
        let h = gelu(ctx, &h)?;
        self.mlp_2.forward(ctx, &h)
    }
}

/// 2D Adaptive-GroupNorm residual block used inside `UNetDown` (`patch_embed`) and `UNetUp`
/// (`final_layer`).
#[derive(Debug, Clone)]
pub struct UnetResBlock2d {
    pub in_norm: GroupNorm,
    pub in_conv: Conv2d,
    pub emb_proj: Linear,
    pub out_norm: GroupNorm,
    pub out_conv: Conv2d,
    pub skip_connection: Option<Conv2d>,
    pub out_channels: usize,
}

impl UnetResBlock2d {
    pub fn load(
        wl: &WeightLoader,
        in_channels: usize,
        emb_channels: usize,
        out_channels: usize,
    ) -> Result<Self> {
        let in_groups = 32.min(in_channels);
        let out_groups = 32.min(out_channels);
        let in_layers = wl.pp("in_layers");
        let emb_layers = wl.pp("emb_layers");
        let out_layers = wl.pp("out_layers");

        let in_norm = in_layers.group_norm("0", in_groups, in_channels, 1e-5)?;
        let in_conv = in_layers.conv2d(
            "2",
            Conv2dConfig::new(in_channels, out_channels, (3, 3)).with_padding((1, 1)),
        )?;
        let emb_proj = emb_layers.linear_bias_no_quant("1", emb_channels, 2 * out_channels)?;
        let out_norm = out_layers.group_norm("0", out_groups, out_channels, 1e-5)?;
        let out_conv = out_layers.conv2d(
            "3",
            Conv2dConfig::new(out_channels, out_channels, (3, 3)).with_padding((1, 1)),
        )?;
        let skip_connection = if in_channels != out_channels {
            Some(wl.conv2d(
                "skip_connection",
                Conv2dConfig::new(in_channels, out_channels, (1, 1)),
            )?)
        } else {
            None
        };
        Ok(Self {
            in_norm,
            in_conv,
            emb_proj,
            out_norm,
            out_conv,
            skip_connection,
            out_channels,
        })
    }

    /// Forward `[B, C_in, H, W]` with timestep embedding `emb` (`[B, emb_channels]`) -> `[B, C_out, H, W]`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, emb: &Tensor) -> Result<Tensor> {
        let (b, _c_in, h_sp, w_sp) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
        let mut h = self.in_norm.forward(ctx, x)?;
        h = silu(ctx, &h)?;
        h = self.in_conv.forward(ctx, &h)?;

        // emb_layers: SiLU -> Linear(emb_channels -> 2 * out_channels) -> chunk(scale, shift)
        let emb_act = silu(ctx, emb)?;
        let emb_out = self.emb_proj.forward(ctx, &emb_act)?;
        let chunks = emb_out.chunk(2, 1)?;
        let scale = chunks[0].contiguous(ctx)?;
        let shift = chunks[1].contiguous(ctx)?;

        // Adaptive GroupNorm: `out_norm(h) * (1 + scale) + shift`
        let h_norm = self.out_norm.forward(ctx, &h)?;
        let h_nhwc = h_norm
            .permute(&[0, 2, 3, 1])?
            .contiguous(ctx)?
            .view([b, h_sp * w_sp, self.out_channels])?;
        let h_mod = affine_modulate(ctx, &h_nhwc, &shift, &scale)?;
        let h_nchw = h_mod
            .view([b, h_sp, w_sp, self.out_channels])?
            .permute(&[0, 3, 1, 2])?
            .contiguous(ctx)?;

        let h_act = silu(ctx, &h_nchw)?;
        let mut h_out = self.out_conv.forward(ctx, &h_act)?;

        let skip = match &self.skip_connection {
            Some(sc) => sc.forward(ctx, x)?,
            None => x.clone(),
        };
        add_in_place(ctx, &mut h_out, &skip)?;
        Ok(h_out)
    }
}

/// `UNetDown` (`patch_embed`, `patch_size = 1`): `Conv2d(32 -> 1024)` + `ResBlock(1024 -> 4096)`.
#[derive(Debug, Clone)]
pub struct UNetDown {
    pub conv_in: Conv2d,
    pub res_block: UnetResBlock2d,
}

impl UNetDown {
    pub fn load(
        wl: &WeightLoader,
        in_channels: usize,
        emb_channels: usize,
        hidden_channels: usize,
        out_channels: usize,
    ) -> Result<Self> {
        let m = wl.pp("model");
        let conv_in = m.conv2d(
            "0",
            Conv2dConfig::new(in_channels, hidden_channels, (3, 3)).with_padding((1, 1)),
        )?;
        let res_block =
            UnetResBlock2d::load(&m.pp("1"), hidden_channels, emb_channels, out_channels)?;
        Ok(Self { conv_in, res_block })
    }

    /// Forward `[B, C_lat, H, W]` + `t_emb [B, D]` -> `([B, H*W, D], H, W)`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, t_emb: &Tensor) -> Result<(Tensor, usize, usize)> {
        let (b, _, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
        let h0 = self.conv_in.forward(ctx, x)?;
        let h1 = self.res_block.forward(ctx, &h0, t_emb)?;
        let out_c = h1.dim(1)?;
        let tokens = h1
            .permute(&[0, 2, 3, 1])?
            .contiguous(ctx)?
            .view([b, h * w, out_c])?;
        Ok((tokens, h, w))
    }
}

/// `UNetUp` (`final_layer`, `patch_size = 1`, `out_norm = true`):
/// `ResBlock(4096 -> 1024)` + `GroupNorm(32, 1024) -> SiLU -> Conv2d(1024 -> 32)`.
#[derive(Debug, Clone)]
pub struct UNetUp {
    pub res_block: UnetResBlock2d,
    pub out_norm: GroupNorm,
    pub out_conv: Conv2d,
}

impl UNetUp {
    pub fn load(
        wl: &WeightLoader,
        in_channels: usize,
        emb_channels: usize,
        hidden_channels: usize,
        out_channels: usize,
    ) -> Result<Self> {
        let m = wl.pp("model");
        let res_block =
            UnetResBlock2d::load(&m.pp("0"), in_channels, emb_channels, hidden_channels)?;
        let out_groups = 32.min(hidden_channels);
        let tail = m.pp("1");
        let out_norm = tail.group_norm("0", out_groups, hidden_channels, 1e-5)?;
        let out_conv = tail.conv2d(
            "2",
            Conv2dConfig::new(hidden_channels, out_channels, (3, 3)).with_padding((1, 1)),
        )?;
        Ok(Self {
            res_block,
            out_norm,
            out_conv,
        })
    }

    /// Forward `[B, H*W, D]` + `t_emb [B, D]` -> `[B, C_lat, H, W]`.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        t_emb: &Tensor,
        token_h: usize,
        token_w: usize,
    ) -> Result<Tensor> {
        let (b, seq, d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        if seq != token_h * token_w {
            return Err(Error::Config(format!(
                "UNetUp seq {seq} != token_h({token_h}) * token_w({token_w})"
            )));
        }
        let x_c = contiguous(ctx, x)?;
        let x_nchw = x_c
            .view([b, token_h, token_w, d])?
            .permute(&[0, 3, 1, 2])?
            .contiguous(ctx)?;
        let h = self.res_block.forward(ctx, &x_nchw, t_emb)?;
        let h = self.out_norm.forward(ctx, &h)?;
        let h = silu(ctx, &h)?;
        self.out_conv.forward(ctx, &h)
    }
}

/// Inner stage-scoped image head weights (`50` keys Distil / `42` keys Base).
#[derive(Debug, Clone)]
pub struct HunyuanImageHeadsInner {
    pub patch_embed: UNetDown,
    pub final_layer: UNetUp,
    pub timestep_emb: TimestepEmbedder,
    pub time_embed: TimestepEmbedder,
    pub time_embed_2: TimestepEmbedder,
    pub guidance_emb: Option<TimestepEmbedder>,
    pub timestep_r_emb: Option<TimestepEmbedder>,
}

/// Stage-scoped `PinnedModule` holding `patch_embed`, `final_layer`, and timestep/guidance MLPs.
#[derive(Debug, Clone)]
pub struct HunyuanImageHeads {
    pub module: PinnedModule<HunyuanImageHeadsInner>,
}

impl HunyuanImageHeads {
    pub fn load(wl: &WeightLoader, cfg: &HunyuanImage3Config) -> Result<Self> {
        let module = wl.pinned_group("hunyuan_image_heads", |g| {
            let d = cfg.hidden_size;
            let lat_c = cfg.vae.latent_channels;
            let hid = cfg.patch_embed_hidden_dim;

            let patch_embed = UNetDown::load(&g.pp("patch_embed"), lat_c, d, hid, d)?;
            let final_layer = UNetUp::load(&g.pp("final_layer"), d, d, hid, lat_c)?;
            let timestep_emb = TimestepEmbedder::load(&g.pp("timestep_emb"), d)?;
            let time_embed = TimestepEmbedder::load(&g.pp("time_embed"), d)?;
            let time_embed_2 = TimestepEmbedder::load(&g.pp("time_embed_2"), d)?;

            let guidance_emb = if cfg.cfg_distilled {
                Some(TimestepEmbedder::load(&g.pp("guidance_emb"), d)?)
            } else {
                None
            };
            let timestep_r_emb = if cfg.use_meanflow {
                Some(TimestepEmbedder::load(&g.pp("timestep_r_emb"), d)?)
            } else {
                None
            };

            Ok(HunyuanImageHeadsInner {
                patch_embed,
                final_layer,
                timestep_emb,
                time_embed,
                time_embed_2,
                guidance_emb,
                timestep_r_emb,
            })
        })?;
        Ok(Self { module })
    }

    #[allow(dead_code)]
    pub(crate) fn output_dtype() -> DType {
        DType::Bf16
    }
}
