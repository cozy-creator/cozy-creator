//! `BriaFibo2Transformer2DModel` (`strassen::v1::nn`, `#![forbid(unsafe_code)]`).
//!
//! Architecture (783 canonical tensors):
//! - **Pinned shared group (48 tensors):** `x_embedder`, `t_embedder` (cos-first sinusoidal
//!   `256 -> 1024 -> 256`), 2-layer `perceiver` (`BriaFibo2PerceiverResampler`, precomputable
//!   once per prompt), and `final_layer` (non-affine `LayerNorm(1e-6)` + SiLU AdaLN + linear).
//! - **2 streamed `noise_refiner.{0..1}` blocks (30 tensors):** Operate on `[image, context]`
//!   before gist concatenation with per-token noisy/clean AdaLN.
//! - **44 streamed `layers.{0..43}` blocks (705 tensors):** Single-stream `[gist, image, context]`
//!   with contiguous-slice per-token AdaLN (no leading SiLU), pre+post RMSNorm, `GateMode::Tanh`
//!   residuals, 3D Interleaved RoPE (`theta=256.0`, `axes_dims=[32, 48, 48]`), and 5 sparse
//!   gated cross-attention injection blocks at `{6, 14, 22, 30, 38}` (`tanh(cross_attn_gate)`).

use strassen::ctx::StepCtx;
use strassen::graph::{StepGraph, geometry_hash};
use strassen::nn::{
    self, Attention, AttnSpec, GateMode, LayerNorm, Linear, RMSNorm, RopeLayout, RopeTable,
};
use strassen::tensor::{DType, StorageRef, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightTensor};
use strassen::{Error, Result};
use strassen_components::hires::ntk_by_parts_scaled_omega;
use strassen_components::rope::persist_tensor;
use strassen::diffusion::{
    SinusoidalTimestepConfig, TrigPrecision, sinusoidal_timestep_embedding_f32,
};

use crate::config::{FIBO2_ADALN_EMBED_DIM, FIBO2_FINAL_NORM_EPS, Fibo2Config};

/// Dynamic gist token count from text sequence length (`transformer_bria_fibo2.py::compute_gist_count`).
///
/// Maps `text_len` linearly across `[min_text_len, max_text_len] -> [min_gist, max_gist]`,
/// rounding up to a multiple of `gist_step` and clamping to `[min_gist, max_gist]`.
pub fn compute_gist_count(
    text_len: usize,
    min_gist: usize,
    max_gist: usize,
    gist_step: usize,
    min_text_len: usize,
    max_text_len: usize,
) -> usize {
    let span = (max_text_len.saturating_sub(min_text_len)).max(1) as f64;
    let ratio = (((text_len as f64) - (min_text_len as f64)) / span).clamp(0.0, 1.0);
    let raw = (min_gist as f64) + ratio * ((max_gist.saturating_sub(min_gist)) as f64);
    let step = gist_step.max(1) as f64;
    let quantized = (raw / step).ceil() as usize * gist_step.max(1);
    quantized.clamp(min_gist, max_gist)
}

/// Build 3D RoPE `(plane, row, col)` coordinates for `[image, context_0, context_1, ...]`
/// (used by `noise_refiner`).
///
/// Target image sits on plane `max_num_gist_tokens + 1` (`513`); context image `k` sits on
/// plane `max_num_gist_tokens + 2 + k` (`514 + k`).
pub fn fibo2_image_rope_positions(
    max_num_gist_tokens: usize,
    img_rows: usize,
    img_cols: usize,
    context_grids: &[(usize, usize)],
) -> Vec<Vec<f32>> {
    let ref_tokens: usize = context_grids.iter().map(|&(r, c)| r * c).sum();
    let mut positions = Vec::with_capacity(img_rows * img_cols + ref_tokens);
    let img_plane = (max_num_gist_tokens + 1) as f32;
    for r in 0..img_rows {
        for c in 0..img_cols {
            positions.push(vec![img_plane, r as f32, c as f32]);
        }
    }
    for (k, &(rows, cols)) in context_grids.iter().enumerate() {
        let plane = (max_num_gist_tokens + 2 + k) as f32;
        for r in 0..rows {
            for c in 0..cols {
                positions.push(vec![plane, r as f32, c as f32]);
            }
        }
    }
    positions
}

/// Build 3D RoPE `(plane, row, col)` coordinates for `[gist, image, context_0, ...]`
/// (used by the 44 main blocks).
///
/// Gist tokens occupy `(1..=num_gist, 0, 0)`, target image `(max_num_gist + 1, row, col)`,
/// and context image `k` `(max_num_gist + 2 + k, row, col)`.
pub fn fibo2_joint_rope_positions(
    num_gist_tokens: usize,
    max_num_gist_tokens: usize,
    img_rows: usize,
    img_cols: usize,
    context_grids: &[(usize, usize)],
) -> Vec<Vec<f32>> {
    let img_pos = fibo2_image_rope_positions(max_num_gist_tokens, img_rows, img_cols, context_grids);
    let mut positions = Vec::with_capacity(num_gist_tokens + img_pos.len());
    for g in 0..num_gist_tokens {
        positions.push(vec![(g + 1) as f32, 0.0, 0.0]);
    }
    positions.extend(img_pos);
    positions
}

/// NTK-by-parts low-frequency ramp lower bound (`alpha`) for Fibo 2.0 2D spatial RoPE scaling.
pub const FIBO2_ROPE_NTK_ALPHA: f64 = 1.0;

/// NTK-by-parts high-frequency ramp upper bound (`beta`) for Fibo 2.0 2D spatial RoPE scaling.
pub const FIBO2_ROPE_NTK_BETA: f64 = 4.0;

fn build_fibo2_rope_table_scaled(
    ctx: &StepCtx,
    cfg: &Fibo2Config,
    num_gist_tokens: usize,
    img_rows: usize,
    img_cols: usize,
    context_grids: &[(usize, usize)],
    base_grid: Option<(usize, usize)>,
) -> Result<RopeTable> {
    for (ax, &d) in cfg.axes_dims.iter().enumerate() {
        if d == 0 || !d.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "build_fibo2_rope_scaled axis {ax} dim {d} must be even and positive"
            )));
        }
    }

    let (s_h, s_w, base_h, base_w) = match base_grid {
        Some((br, bc)) => {
            let sh = if br > 0 && img_rows > br {
                (img_rows as f64) / (br as f64)
            } else {
                1.0
            };
            let sw = if bc > 0 && img_cols > bc {
                (img_cols as f64) / (bc as f64)
            } else {
                1.0
            };
            (sh, sw, br as f64, bc as f64)
        }
        None => (1.0, 1.0, img_rows as f64, img_cols as f64),
    };

    let rotary_dim: usize = cfg.axes_dims.iter().sum();
    let half = rotary_dim / 2;

    // Axis 0 (`t` / plane): 100% unscaled native frequencies.
    let d_t = cfg.axes_dims[0];
    let freq_t: Vec<f64> = (0..d_t / 2)
        .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f64 / (d_t as f64)))
        .collect();

    // Axis 1 (`h` / row): NTK-by-parts scaled angular frequencies when `s_h > 1.0`.
    let d_h = cfg.axes_dims[1];
    let freq_h: Vec<f64> = (0..d_h / 2)
        .map(|i| {
            let omega = 1.0 / cfg.rope_theta.powf((2 * i) as f64 / (d_h as f64));
            ntk_by_parts_scaled_omega(
                omega,
                s_h,
                base_h,
                FIBO2_ROPE_NTK_ALPHA,
                FIBO2_ROPE_NTK_BETA,
            )
        })
        .collect();

    // Axis 2 (`w` / col): NTK-by-parts scaled angular frequencies when `s_w > 1.0`.
    let d_w = cfg.axes_dims[2];
    let freq_w: Vec<f64> = (0..d_w / 2)
        .map(|i| {
            let omega = 1.0 / cfg.rope_theta.powf((2 * i) as f64 / (d_w as f64));
            ntk_by_parts_scaled_omega(
                omega,
                s_w,
                base_w,
                FIBO2_ROPE_NTK_ALPHA,
                FIBO2_ROPE_NTK_BETA,
            )
        })
        .collect();

    let ref_tokens: usize = context_grids.iter().map(|&(r, c)| r * c).sum();
    let seq_len = num_gist_tokens + img_rows * img_cols + ref_tokens;
    let mut cos_vals = Vec::with_capacity(seq_len * half);
    let mut sin_vals = Vec::with_capacity(seq_len * half);

    let mut push_token = |pt: f64, ph: f64, pw: f64| {
        for &f in &freq_t {
            let angle = pt * f;
            cos_vals.push(angle.cos() as f32);
            sin_vals.push(angle.sin() as f32);
        }
        for &f in &freq_h {
            let angle = ph * f;
            cos_vals.push(angle.cos() as f32);
            sin_vals.push(angle.sin() as f32);
        }
        for &f in &freq_w {
            let angle = pw * f;
            cos_vals.push(angle.cos() as f32);
            sin_vals.push(angle.sin() as f32);
        }
    };

    // 1. Gist tokens (joint RoPE only): `(1..=num_gist, 0, 0)`.
    for g in 0..num_gist_tokens {
        push_token((g + 1) as f64, 0.0, 0.0);
    }

    // 2. Target image tokens: `(max_num_gist + 1, row, col)`.
    let img_plane = (cfg.max_num_gist_tokens + 1) as f64;
    for r in 0..img_rows {
        for c in 0..img_cols {
            push_token(img_plane, r as f64, c as f64);
        }
    }

    // 3. Context image tokens: `(max_num_gist + 2 + k, row * s_h, col * s_w)`.
    //    In Pass-2 hires edit mode, context latents stay at 1 MP `(base_rows, base_cols)` while
    //    their spatial coordinates scale by `(s_h, s_w)` so low-frequency global alignment matches
    //    the 2–4 MP target 1:1 while keeping total sequence length <= ~20.5K tokens.
    for (k, &(rows, cols)) in context_grids.iter().enumerate() {
        let plane = (cfg.max_num_gist_tokens + 2 + k) as f64;
        for r in 0..rows {
            let pr = (r as f64) * s_h;
            for c in 0..cols {
                push_token(plane, pr, (c as f64) * s_w);
            }
        }
    }

    let cos = ctx.from_host_f32(&cos_vals, [seq_len, half])?;
    let sin = ctx.from_host_f32(&sin_vals, [seq_len, half])?;
    RopeTable::from_cos_sin(cos, sin, rotary_dim, RopeLayout::Interleaved)
}

/// Build a 3D Interleaved [`RopeTable`] for `noise_refiner` (`[image, context...]`) with optional
/// NTK-by-parts spatial frequency scaling (`alpha = 1.0, beta = 4.0`) relative to `base_grid`.
///
/// Plane axis `t` (`axes_dims[0] = 32`) remains 100% unscaled; spatial axes `h` and `w`
/// (`axes_dims[1] = 48`, `axes_dims[2] = 48`) smoothly interpolate low frequencies while
/// preserving high-frequency local bands. When `base_grid` is `None` or unit-scale, produces a
/// bit-for-bit match with [`build_fibo2_image_rope`].
pub fn build_fibo2_image_rope_scaled(
    ctx: &StepCtx,
    cfg: &Fibo2Config,
    img_rows: usize,
    img_cols: usize,
    context_grids: &[(usize, usize)],
    base_grid: Option<(usize, usize)>,
) -> Result<RopeTable> {
    build_fibo2_rope_table_scaled(ctx, cfg, 0, img_rows, img_cols, context_grids, base_grid)
}

/// Build a 3D Interleaved [`RopeTable`] for main blocks (`[gist, image, context...]`) with
/// optional NTK-by-parts spatial frequency scaling relative to `base_grid`.
pub fn build_fibo2_joint_rope_scaled(
    ctx: &StepCtx,
    cfg: &Fibo2Config,
    num_gist_tokens: usize,
    img_rows: usize,
    img_cols: usize,
    context_grids: &[(usize, usize)],
    base_grid: Option<(usize, usize)>,
) -> Result<RopeTable> {
    build_fibo2_rope_table_scaled(
        ctx,
        cfg,
        num_gist_tokens,
        img_rows,
        img_cols,
        context_grids,
        base_grid,
    )
}

/// Build a 3D Interleaved [`RopeTable`] for `noise_refiner` (`[image, context...]`).
pub fn build_fibo2_image_rope(
    ctx: &StepCtx,
    cfg: &Fibo2Config,
    img_rows: usize,
    img_cols: usize,
    context_grids: &[(usize, usize)],
) -> Result<RopeTable> {
    build_fibo2_image_rope_scaled(ctx, cfg, img_rows, img_cols, context_grids, None)
}

/// Build a 3D Interleaved [`RopeTable`] for main blocks (`[gist, image, context...]`).
pub fn build_fibo2_joint_rope(
    ctx: &StepCtx,
    cfg: &Fibo2Config,
    num_gist_tokens: usize,
    img_rows: usize,
    img_cols: usize,
    context_grids: &[(usize, usize)],
) -> Result<RopeTable> {
    build_fibo2_joint_rope_scaled(
        ctx,
        cfg,
        num_gist_tokens,
        img_rows,
        img_cols,
        context_grids,
        None,
    )
}

/// Patchify `[B, C, H, W]` into `[B, (H/p)*(W/p), C*p*p]` with features in `(c, dy, dx)` order.
pub fn patchify_nchw(ctx: &StepCtx, latents: &Tensor, patch_size: usize) -> Result<Tensor> {
    latents.validate_live()?;
    if latents.ndim() != 4 {
        return Err(Error::Config(format!(
            "patchify_nchw expects 4D [B, C, H, W], got {:?}",
            latents.shape()
        )));
    }
    let (b, c, h, w) = (
        latents.dim(0)?,
        latents.dim(1)?,
        latents.dim(2)?,
        latents.dim(3)?,
    );
    if !h.is_multiple_of(patch_size) || !w.is_multiple_of(patch_size) {
        return Err(Error::Config(format!(
            "patchify_nchw spatial ({h}x{w}) must be divisible by patch_size {patch_size}"
        )));
    }
    let ht = h / patch_size;
    let wt = w / patch_size;
    let x = nn::contiguous(ctx, latents)?;
    let x6 = x.view([b, c, ht, patch_size, wt, patch_size])?;
    let xp = nn::contiguous(ctx, &x6.permute(&[0, 2, 4, 1, 3, 5])?)?;
    xp.view([b, ht * wt, c * patch_size * patch_size])
}

/// Unpatchify `[B, ht*wt, C*p*p]` (in `(c, dy, dx)` order) back to `[B, C, ht*p, wt*p]`.
pub fn unpatchify_to_nchw(
    ctx: &StepCtx,
    tokens: &Tensor,
    channels: usize,
    ht: usize,
    wt: usize,
    patch_size: usize,
) -> Result<Tensor> {
    tokens.validate_live()?;
    if tokens.ndim() != 3 {
        return Err(Error::Config(format!(
            "unpatchify_to_nchw expects 3D [B, S, D], got {:?}",
            tokens.shape()
        )));
    }
    let b = tokens.dim(0)?;
    let x = nn::contiguous(ctx, tokens)?;
    let x6 = x.view([b, ht, wt, channels, patch_size, patch_size])?;
    let xp = nn::contiguous(ctx, &x6.permute(&[0, 3, 1, 4, 2, 5])?)?;
    xp.view([b, channels, ht * patch_size, wt * patch_size])
}

/// Sinusoidal timestep embedder (`t_embedder`: `256 -> 1024 -> 256` with SiLU).
#[derive(Debug, Clone)]
pub struct Fibo2TimestepEmbedder {
    pub freq_dim: usize,
    pub mlp_0: Linear,
    pub mlp_2: Linear,
}

impl Fibo2TimestepEmbedder {
    fn load(loader: &WeightLoader, mid_dim: usize, out_dim: usize) -> Result<Self> {
        let freq_dim = FIBO2_ADALN_EMBED_DIM;
        let mlp = loader.pp("mlp");
        Ok(Self {
            freq_dim,
            mlp_0: mlp.linear_bias_no_quant("0", freq_dim, mid_dim)?,
            mlp_2: mlp.linear_bias_no_quant("2", mid_dim, out_dim)?,
        })
    }

    /// Embed batch timesteps `t_scaled` (already multiplied by `t_scale`, e.g. `t * 1000.0` or `0.0`).
    pub fn forward(&self, ctx: &StepCtx, t_scaled: &[f32], dtype: DType) -> Result<Tensor> {
        let cfg = SinusoidalTimestepConfig {
            scale: 1.0,
            max_period: 10_000.0,
            quantize_input_bf16: false,
            trig_precision: TrigPrecision::F32,
            allow_odd_dim: true,
        };
        let emb_f32 = sinusoidal_timestep_embedding_f32(t_scaled, self.freq_dim, cfg)?;
        let t_freq = match dtype {
            DType::Bf16 => ctx.from_host_f32_as_bf16(&emb_f32, [t_scaled.len(), self.freq_dim])?,
            DType::F32 => ctx.from_host_f32(&emb_f32, [t_scaled.len(), self.freq_dim])?,
            other => {
                let tmp = ctx.from_host_f32(&emb_f32, [t_scaled.len(), self.freq_dim])?;
                nn::to_dtype(ctx, &tmp, other)?
            }
        };
        let h = self.mlp_0.forward(ctx, &t_freq)?;
        let h = nn::silu(ctx, &h)?;
        self.mlp_2.forward(ctx, &h)
    }
}

/// SwiGLU feed-forward block (`w2(silu(w1(x)) * w3(x))`, no bias).
///
/// Keeps `w1` (`gate`) and `w3` (`up`) as separate `[hidden_dim, dim]` (`N = 9536`) linears
/// sharing a single [`Linear::prepare_int8_input`] quantization/ConvRot pass so `int8.convrot`
/// avoids wide-`N` (`N = 19072`) L2-swizzle degradation and oversized packed `[up | gate]` scratch
/// when `w2` (`K = 9536`, non-multiple of 256) executes in BF16, while still fusing
/// `LinearPrologue::SwiGluSplit` directly into `w2` on quantized lanes.
#[derive(Debug, Clone)]
pub struct Fibo2FeedForward {
    pub w1: Linear,
    pub w2: Linear,
    pub w3: Linear,
}

impl Fibo2FeedForward {
    fn load(loader: &WeightLoader, dim: usize, hidden_dim: usize) -> Result<Self> {
        Ok(Self {
            w1: loader.linear("w1", dim, hidden_dim)?,
            w2: loader.linear("w2", hidden_dim, dim)?,
            w3: loader.linear("w3", dim, hidden_dim)?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let prep = Linear::prepare_int8_input(ctx, x, &[&self.w1, &self.w3])?;
        let x1 = self.w1.forward_prepared(ctx, &prep)?;
        let x3 = self.w3.forward_prepared(ctx, &prep)?;
        self.w2.forward_swiglu_split(ctx, &x1, &x3)
    }
}

/// Multi-head self-attention or cross-attention with per-head Q/K RMSNorm and optional 3D RoPE.
///
/// Keeps `to_q`, `to_k`, and `to_v` as separate `[inner, *]` (`N = 3584`) linears sharing one
/// [`Linear::prepare_int8_input`] quantization/ConvRot pass so:
/// - `cozy_int8::mma_sync::gemm` stays in Banded L2-swizzle (`m * k > n * 5675`) instead of
///   flipping to Identity (`0`) at `N = 10752`, and
/// - Q, K, and V are 100% contiguous (`stride = 3584`, not 3× strided `10752`) for cuDNN 9
///   FlashAttention and fused QK-RMSNorm + 3D RoPE.
#[derive(Debug, Clone)]
pub struct Fibo2Attention {
    pub heads: usize,
    pub head_dim: usize,
    pub to_q: Linear,
    pub to_k: Linear,
    pub to_v: Linear,
    pub to_out: Linear,
    pub norm_q: RMSNorm,
    pub norm_k: RMSNorm,
}

impl Fibo2Attention {
    fn load(
        loader: &WeightLoader,
        query_dim: usize,
        heads: usize,
        head_dim: usize,
        kv_dim: usize,
        eps: f32,
    ) -> Result<Self> {
        let inner = heads * head_dim;
        Ok(Self {
            heads,
            head_dim,
            to_q: loader.linear("to_q", query_dim, inner)?,
            to_k: loader.linear("to_k", kv_dim, inner)?,
            to_v: loader.linear("to_v", kv_dim, inner)?,
            to_out: loader.pp("to_out").linear("0", inner, query_dim)?,
            norm_q: loader.rms_norm("norm_q", head_dim, eps)?,
            norm_k: loader.rms_norm("norm_k", head_dim, eps)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ctx: &StepCtx,
        hidden: &Tensor,
        encoder_hidden: Option<&Tensor>,
        rope: Option<&RopeTable>,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> Result<Tensor> {
        self.forward_with_bias(
            ctx,
            hidden,
            encoder_hidden,
            rope,
            None,
            layer_idx,
            step_idx,
            total_steps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_bias(
        &self,
        ctx: &StepCtx,
        hidden: &Tensor,
        encoder_hidden: Option<&Tensor>,
        rope: Option<&RopeTable>,
        row_bias: Option<&Tensor>,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> Result<Tensor> {
        let (b, sq, _d) = (hidden.dim(0)?, hidden.dim(1)?, hidden.dim(2)?);
        let kv_src = encoder_hidden.unwrap_or(hidden);
        let sk = kv_src.dim(1)?;

        let (mut q, mut k, v) = if encoder_hidden.is_none() {
            let prep =
                Linear::prepare_int8_input(ctx, hidden, &[&self.to_q, &self.to_k, &self.to_v])?;
            (
                self.to_q
                    .forward_prepared(ctx, &prep)?
                    .view([b, sq, self.heads, self.head_dim])?,
                self.to_k
                    .forward_prepared(ctx, &prep)?
                    .view([b, sk, self.heads, self.head_dim])?,
                self.to_v
                    .forward_prepared(ctx, &prep)?
                    .view([b, sk, self.heads, self.head_dim])?,
            )
        } else {
            let prep_kv = Linear::prepare_int8_input(ctx, kv_src, &[&self.to_k, &self.to_v])?;
            (
                self.to_q
                    .forward(ctx, hidden)?
                    .view([b, sq, self.heads, self.head_dim])?,
                self.to_k
                    .forward_prepared(ctx, &prep_kv)?
                    .view([b, sk, self.heads, self.head_dim])?,
                self.to_v
                    .forward_prepared(ctx, &prep_kv)?
                    .view([b, sk, self.heads, self.head_dim])?,
            )
        };

        if let Some(table) = rope {
            table.apply_qk_in_place(ctx, &mut q, &mut k, Some(&self.norm_q), Some(&self.norm_k))?;
        } else {
            q = self.norm_q.forward(ctx, &q)?;
            k = self.norm_k.forward(ctx, &k)?;
        }

        let mut spec = AttnSpec::new()
            .with_layer(layer_idx)
            .with_step(step_idx)
            .with_total_steps(total_steps);
        if let Some(bias) = row_bias {
            spec = spec.with_row_bias(bias);
        }
        let attn_out = Attention::new(self.heads, self.head_dim)
            .forward(ctx, &q, &k, &v, spec)?
            .view([b, sq, self.heads * self.head_dim])?;
        self.to_out.forward(ctx, &attn_out)
    }
}

/// One layer of `BriaFibo2PerceiverResampler` (cross-attn to text bundle 0 + self-attn + SwiGLU).
#[derive(Debug, Clone)]
pub struct Fibo2PerceiverLayer {
    pub cross_attn_norm: RMSNorm,
    pub cross_attention: Fibo2Attention,
    pub self_attn_norm: RMSNorm,
    pub self_attention: Fibo2Attention,
    pub ffn_norm: RMSNorm,
    pub ffn: Fibo2FeedForward,
}

impl Fibo2PerceiverLayer {
    fn load(loader: &WeightLoader, cfg: &Fibo2Config) -> Result<Self> {
        let d = cfg.dim;
        let hd = cfg.head_dim();
        Ok(Self {
            cross_attn_norm: loader.rms_norm("cross_attn_norm", d, cfg.norm_eps)?,
            cross_attention: Fibo2Attention::load(
                &loader.pp("cross_attention"),
                d,
                cfg.n_heads,
                hd,
                cfg.cap_feat_dim,
                cfg.norm_eps,
            )?,
            self_attn_norm: loader.rms_norm("self_attn_norm", d, cfg.norm_eps)?,
            self_attention: Fibo2Attention::load(
                &loader.pp("self_attention"),
                d,
                cfg.n_heads,
                hd,
                d,
                cfg.norm_eps,
            )?,
            ffn_norm: loader.rms_norm("ffn_norm", d, cfg.norm_eps)?,
            ffn: Fibo2FeedForward::load(&loader.pp("ffn"), d, cfg.ffn_hidden_dim)?,
        })
    }

    pub fn forward_in_place(
        &self,
        ctx: &StepCtx,
        latents: &mut Tensor,
        encoder_bundle_0: &Tensor,
        layer_idx: usize,
    ) -> Result<()> {
        ctx.scope(|s| {
            let norm_c = self.cross_attn_norm.forward(s, latents)?;
            let ca = self.cross_attention.forward(
                s,
                &norm_c,
                Some(encoder_bundle_0),
                None,
                layer_idx,
                0,
                1,
            )?;
            // Fused cross-attn residual + self_attn_norm (`cr-370`) in a single HBM pass.
            let norm_s = self.self_attn_norm.forward_residual_adaln(
                s,
                latents,
                &ca,
                None,
                GateMode::Linear,
                None,
                None,
            )?;
            let sa = self
                .self_attention
                .forward(s, &norm_s, None, None, layer_idx, 0, 1)?;
            // Fused self-attn residual + ffn_norm (`cr-370`) in a single HBM pass.
            let norm_f = self.ffn_norm.forward_residual_adaln(
                s,
                latents,
                &sa,
                None,
                GateMode::Linear,
                None,
                None,
            )?;
            let ff = self.ffn.forward(s, &norm_f)?;
            nn::add_in_place(s, latents, &ff)
        })
    }
}

/// 2-layer `BriaFibo2PerceiverResampler` compressing text bundle 0 `[B, S_txt, 7680]` into
/// `[B, num_gist_tokens, dim]` gist tokens (timestep-independent: precomputable once per prompt).
#[derive(Debug, Clone)]
pub struct Fibo2PerceiverResampler {
    pub latent_queries: WeightTensor,
    pub layers: Vec<Fibo2PerceiverLayer>,
    pub norm_out: RMSNorm,
}

impl Fibo2PerceiverResampler {
    fn load(loader: &WeightLoader, cfg: &Fibo2Config) -> Result<Self> {
        let latent_queries =
            loader.tensor("latent_queries", [cfg.max_num_gist_tokens, cfg.dim])?;
        let mut layers = Vec::with_capacity(cfg.perceiver_num_layers);
        for i in 0..cfg.perceiver_num_layers {
            layers.push(Fibo2PerceiverLayer::load(
                &loader.pp(format!("layers.{i}")),
                cfg,
            )?);
        }
        let norm_out = loader.rms_norm("norm_out", cfg.dim, cfg.norm_eps)?;
        Ok(Self {
            latent_queries,
            layers,
            norm_out,
        })
    }

    /// Run Perceiver Resampler on `encoder_bundle_0` (`[B, S_txt, cap_feat_dim]`) producing
    /// `[B, num_gist_tokens, dim]`.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        encoder_bundle_0: &Tensor,
        num_gist_tokens: usize,
    ) -> Result<Tensor> {
        let b = encoder_bundle_0.dim(0)?;
        let dim = self.norm_out.dim;
        let max_q = self.latent_queries.as_tensor().dim(0)?;
        if num_gist_tokens == 0 || num_gist_tokens > max_q {
            return Err(Error::Config(format!(
                "Fibo2PerceiverResampler: num_gist_tokens ({num_gist_tokens}) out of 1..={max_q}"
            )));
        }

        let q_slice = self.latent_queries.as_tensor().slice(0, 0..num_gist_tokens)?;
        let q_cast = if q_slice.dtype() == encoder_bundle_0.dtype() {
            q_slice
        } else {
            nn::to_dtype(ctx, &q_slice, encoder_bundle_0.dtype())?
        };
        let mut latents = ctx.alloc([b, num_gist_tokens, dim], encoder_bundle_0.dtype())?;
        for batch_idx in 0..b {
            let mut dst = latents.narrow(0, batch_idx, 1)?.view([num_gist_tokens, dim])?;
            nn::copy_into(ctx, &q_cast, &mut dst)?;
        }

        for (i, layer) in self.layers.iter().enumerate() {
            layer.forward_in_place(ctx, &mut latents, encoder_bundle_0, i)?;
        }
        self.norm_out.forward(ctx, &latents)
    }
}

/// Optional gated text cross-attention injection present on layers `{6, 14, 22, 30, 38}`.
#[derive(Debug, Clone)]
pub struct Fibo2CrossInjection {
    pub cross_attn_norm1: RMSNorm,
    pub cross_attention: Fibo2Attention,
    pub cross_attn_norm2: RMSNorm,
    pub cross_attn_gate: WeightTensor,
}

impl Fibo2CrossInjection {
    fn load(loader: &WeightLoader, cfg: &Fibo2Config) -> Result<Self> {
        let d = cfg.dim;
        let hd = cfg.head_dim();
        Ok(Self {
            cross_attn_norm1: loader.rms_norm("cross_attn_norm1", d, cfg.norm_eps)?,
            cross_attention: Fibo2Attention::load(
                &loader.pp("cross_attention"),
                d,
                cfg.n_heads,
                hd,
                cfg.cap_feat_dim,
                cfg.norm_eps,
            )?,
            cross_attn_norm2: loader.rms_norm("cross_attn_norm2", d, cfg.norm_eps)?,
            cross_attn_gate: loader.tensor("cross_attn_gate", [1])?,
        })
    }
}

/// Contiguous clean/noisy token span layout along the sequence dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenModLayout {
    /// Every token receives `adaln_noisy` (e.g. `noise_refiner` without context images).
    GlobalNoisy,
    /// Single-stream contiguous spans: `[0..prefix_clean)` clean,
    /// `[prefix_clean..prefix_clean + noisy_len)` noisy, `[prefix_clean + noisy_len..)` clean.
    SplitSlices {
        prefix_clean: usize,
        noisy_len: usize,
        suffix_clean: usize,
    },
}

/// Apply `RMSNorm(x) * (1 + scale)` over contiguous noisy/clean token spans.
fn rms_norm_modulated_slices(
    ctx: &StepCtx,
    norm: &RMSNorm,
    x: &Tensor,
    zero_shift: &Tensor,
    layout: TokenModLayout,
    scale_noisy: &Tensor,
    scale_clean: Option<&Tensor>,
) -> Result<Tensor> {
    let b = x.dim(0)?;
    let seq = x.dim(1)?;
    let d = x.dim(2)?;
    match layout {
        TokenModLayout::GlobalNoisy => {
            if b == 1 {
                norm.forward_adaln(ctx, x, zero_shift, scale_noisy)
            } else {
                let out = ctx.alloc([b, seq, d], x.dtype())?;
                for bi in 0..b {
                    let xb = x.narrow(0, bi, 1)?;
                    let sb = scale_noisy.narrow(0, bi, 1)?;
                    let mut ob = out.narrow(0, bi, 1)?;
                    norm.forward_adaln_into(ctx, &xb, zero_shift, &sb, &mut ob)?;
                }
                Ok(out)
            }
        }
        TokenModLayout::SplitSlices {
            prefix_clean,
            noisy_len,
            suffix_clean,
        } => {
            let scale_c = scale_clean.ok_or_else(|| {
                Error::Config("SplitSlices modulation requires scale_clean".into())
            })?;
            debug_assert_eq!(prefix_clean + noisy_len + suffix_clean, seq);
            let out = ctx.alloc([b, seq, d], x.dtype())?;
            for bi in 0..b {
                let xb = x.narrow(0, bi, 1)?.view([seq, d])?;
                let ob = out.narrow(0, bi, 1)?.view([seq, d])?;
                let sn = scale_noisy.narrow(0, bi, 1)?;
                let sc = scale_c.narrow(0, bi, 1)?;
                let mut off = 0usize;
                if prefix_clean > 0 {
                    let seg = xb.slice(0, off..off + prefix_clean)?;
                    let mut dst = ob.slice(0, off..off + prefix_clean)?;
                    norm.forward_adaln_into(ctx, &seg, zero_shift, &sc, &mut dst)?;
                    off += prefix_clean;
                }
                if noisy_len > 0 {
                    let seg = xb.slice(0, off..off + noisy_len)?;
                    let mut dst = ob.slice(0, off..off + noisy_len)?;
                    norm.forward_adaln_into(ctx, &seg, zero_shift, &sn, &mut dst)?;
                    off += noisy_len;
                }
                if suffix_clean > 0 {
                    let seg = xb.slice(0, off..off + suffix_clean)?;
                    let mut dst = ob.slice(0, off..off + suffix_clean)?;
                    norm.forward_adaln_into(ctx, &seg, zero_shift, &sc, &mut dst)?;
                }
            }
            Ok(out)
        }
    }
}

/// Apply `x += tanh(gate) * y` in-place over contiguous noisy/clean token spans.
fn gate_residual_tanh_slices(
    ctx: &StepCtx,
    x: &mut Tensor,
    y: &Tensor,
    layout: TokenModLayout,
    gate_noisy: &Tensor,
    gate_clean: Option<&Tensor>,
) -> Result<()> {
    let b = x.dim(0)?;
    let seq = x.dim(1)?;
    let d = x.dim(2)?;
    match layout {
        TokenModLayout::GlobalNoisy => {
            if b == 1 {
                nn::gate_residual_in_place_with_mode(ctx, x, y, Some(gate_noisy), GateMode::Tanh)
            } else {
                for bi in 0..b {
                    let mut xb = x.narrow(0, bi, 1)?;
                    let yb = y.narrow(0, bi, 1)?;
                    let gb = gate_noisy.narrow(0, bi, 1)?;
                    nn::gate_residual_in_place_with_mode(
                        ctx,
                        &mut xb,
                        &yb,
                        Some(&gb),
                        GateMode::Tanh,
                    )?;
                }
                Ok(())
            }
        }
        TokenModLayout::SplitSlices {
            prefix_clean,
            noisy_len,
            suffix_clean,
        } => {
            let gate_c = gate_clean.ok_or_else(|| {
                Error::Config("SplitSlices gated residual requires gate_clean".into())
            })?;
            for bi in 0..b {
                let xb = x.narrow(0, bi, 1)?.view([seq, d])?;
                let yb = y.narrow(0, bi, 1)?.view([seq, d])?;
                let gn = gate_noisy.narrow(0, bi, 1)?;
                let gc = gate_c.narrow(0, bi, 1)?;
                let mut off = 0usize;
                if prefix_clean > 0 {
                    let mut xs = xb.slice(0, off..off + prefix_clean)?;
                    let ys = yb.slice(0, off..off + prefix_clean)?;
                    nn::gate_residual_in_place_with_mode(
                        ctx,
                        &mut xs,
                        &ys,
                        Some(&gc),
                        GateMode::Tanh,
                    )?;
                    off += prefix_clean;
                }
                if noisy_len > 0 {
                    let mut xs = xb.slice(0, off..off + noisy_len)?;
                    let ys = yb.slice(0, off..off + noisy_len)?;
                    nn::gate_residual_in_place_with_mode(
                        ctx,
                        &mut xs,
                        &ys,
                        Some(&gn),
                        GateMode::Tanh,
                    )?;
                    off += noisy_len;
                }
                if suffix_clean > 0 {
                    let mut xs = xb.slice(0, off..off + suffix_clean)?;
                    let ys = yb.slice(0, off..off + suffix_clean)?;
                    nn::gate_residual_in_place_with_mode(
                        ctx,
                        &mut xs,
                        &ys,
                        Some(&gc),
                        GateMode::Tanh,
                    )?;
                }
            }
            Ok(())
        }
    }
}

/// Apply fused `x += tanh(gate) * y` in-place + `RMSNorm(x) * (1 + scale?)` (`cr-370`,
/// `GateMode::Tanh`) over contiguous noisy/clean token spans directly into caller-provided
/// contiguous `out`, eliminating both the intermediate `x` read/write round-trip and any extra
/// D2D copy between attention post-norm residual and the next sub-block's pre-norm.
#[allow(clippy::too_many_arguments)]
fn gate_residual_tanh_norm_slices_into(
    ctx: &StepCtx,
    x: &mut Tensor,
    y: &Tensor,
    norm: &RMSNorm,
    layout: TokenModLayout,
    gate_noisy: &Tensor,
    gate_clean: Option<&Tensor>,
    scale_noisy: Option<&Tensor>,
    scale_clean: Option<&Tensor>,
    out: &mut Tensor,
) -> Result<()> {
    let b = x.dim(0)?;
    let seq = x.dim(1)?;
    let d = x.dim(2)?;
    match layout {
        TokenModLayout::GlobalNoisy => {
            if b == 1 {
                norm.forward_residual_adaln_into(
                    ctx,
                    x,
                    y,
                    Some(gate_noisy),
                    GateMode::Tanh,
                    None,
                    scale_noisy,
                    out,
                )
            } else {
                for bi in 0..b {
                    let mut xb = x.narrow(0, bi, 1)?;
                    let yb = y.narrow(0, bi, 1)?;
                    let gb = gate_noisy.narrow(0, bi, 1)?;
                    let sb = match scale_noisy {
                        Some(s) => Some(s.narrow(0, bi, 1)?),
                        None => None,
                    };
                    let mut ob = out.narrow(0, bi, 1)?;
                    norm.forward_residual_adaln_into(
                        ctx,
                        &mut xb,
                        &yb,
                        Some(&gb),
                        GateMode::Tanh,
                        None,
                        sb.as_ref(),
                        &mut ob,
                    )?;
                }
                Ok(())
            }
        }
        TokenModLayout::SplitSlices {
            prefix_clean,
            noisy_len,
            suffix_clean,
        } => {
            let gate_c = gate_clean.ok_or_else(|| {
                Error::Config("SplitSlices gated residual+norm requires gate_clean".into())
            })?;
            if scale_noisy.is_some() && scale_clean.is_none() {
                return Err(Error::Config(
                    "SplitSlices gated residual+norm modulation requires scale_clean".into(),
                ));
            }
            debug_assert_eq!(prefix_clean + noisy_len + suffix_clean, seq);
            for bi in 0..b {
                let xb = x.narrow(0, bi, 1)?.view([seq, d])?;
                let yb = y.narrow(0, bi, 1)?.view([seq, d])?;
                let ob = out.narrow(0, bi, 1)?.view([seq, d])?;
                let gn = gate_noisy.narrow(0, bi, 1)?;
                let gc = gate_c.narrow(0, bi, 1)?;
                let sn = match scale_noisy {
                    Some(s) => Some(s.narrow(0, bi, 1)?),
                    None => None,
                };
                let sc = match scale_clean {
                    Some(s) => Some(s.narrow(0, bi, 1)?),
                    None => None,
                };
                let mut off = 0usize;
                if prefix_clean > 0 {
                    let mut xs = xb.slice(0, off..off + prefix_clean)?;
                    let ys = yb.slice(0, off..off + prefix_clean)?;
                    let mut dst = ob.slice(0, off..off + prefix_clean)?;
                    norm.forward_residual_adaln_into(
                        ctx,
                        &mut xs,
                        &ys,
                        Some(&gc),
                        GateMode::Tanh,
                        None,
                        sc.as_ref(),
                        &mut dst,
                    )?;
                    off += prefix_clean;
                }
                if noisy_len > 0 {
                    let mut xs = xb.slice(0, off..off + noisy_len)?;
                    let ys = yb.slice(0, off..off + noisy_len)?;
                    let mut dst = ob.slice(0, off..off + noisy_len)?;
                    norm.forward_residual_adaln_into(
                        ctx,
                        &mut xs,
                        &ys,
                        Some(&gn),
                        GateMode::Tanh,
                        None,
                        sn.as_ref(),
                        &mut dst,
                    )?;
                    off += noisy_len;
                }
                if suffix_clean > 0 {
                    let mut xs = xb.slice(0, off..off + suffix_clean)?;
                    let ys = yb.slice(0, off..off + suffix_clean)?;
                    let mut dst = ob.slice(0, off..off + suffix_clean)?;
                    norm.forward_residual_adaln_into(
                        ctx,
                        &mut xs,
                        &ys,
                        Some(&gc),
                        GateMode::Tanh,
                        None,
                        sc.as_ref(),
                        &mut dst,
                    )?;
                }
            }
            Ok(())
        }
    }
}

/// Split a `[B, 4*D]` modulation tensor into four contiguous `[B, D]` chunks.
///
/// When `B == 1` and `mod_t` is contiguous, each `narrow(1, i * D, D)` view is already
/// contiguous (`strides = [4*D, 1]` with leading `dim == 1`), skipping all 4 D2D copies.
fn split_4_mod(ctx: &StepCtx, mod_t: &Tensor) -> Result<[Tensor; 4]> {
    if mod_t.ndim() == 2 && mod_t.dim(0)? == 1 && mod_t.is_contiguous() {
        let d4 = mod_t.dim(1)?;
        if !d4.is_multiple_of(4) {
            return Err(Error::Config(format!(
                "expected 4*D AdaLN modulation width, got {d4}"
            )));
        }
        let d = d4 / 4;
        return Ok([
            mod_t.narrow(1, 0, d)?,
            mod_t.narrow(1, d, d)?,
            mod_t.narrow(1, 2 * d, d)?,
            mod_t.narrow(1, 3 * d, d)?,
        ]);
    }
    let chunks = mod_t.chunk(4, -1)?;
    if chunks.len() != 4 {
        return Err(Error::Config(format!(
            "expected 4 AdaLN chunks, got {}",
            chunks.len()
        )));
    }
    Ok([
        nn::contiguous(ctx, &chunks[0])?,
        nn::contiguous(ctx, &chunks[1])?,
        nn::contiguous(ctx, &chunks[2])?,
        nn::contiguous(ctx, &chunks[3])?,
    ])
}

/// One `BriaFibo2TransformerBlock` (used by `noise_refiner.{0..1}` and `layers.{0..43}`).
#[derive(Debug, Clone)]
pub struct Fibo2TransformerBlock {
    pub ada_ln_modulation: Linear,
    pub attention_norm1: RMSNorm,
    pub attention: Fibo2Attention,
    pub attention_norm2: RMSNorm,
    pub cross_injection: Option<Fibo2CrossInjection>,
    pub ffn_norm1: RMSNorm,
    pub feed_forward: Fibo2FeedForward,
    pub ffn_norm2: RMSNorm,
}

impl Fibo2TransformerBlock {
    fn load(loader: &WeightLoader, cfg: &Fibo2Config, has_injection: bool) -> Result<Self> {
        let d = cfg.dim;
        let hd = cfg.head_dim();
        let ada_ln_modulation =
            loader
                .pp("adaLN_modulation")
                .linear_bias_no_quant("0", cfg.adaln_embed_dim, 4 * d)?;
        let attention_norm1 = loader.rms_norm("attention_norm1", d, cfg.norm_eps)?;
        let attention =
            Fibo2Attention::load(&loader.pp("attention"), d, cfg.n_heads, hd, d, cfg.norm_eps)?;
        let attention_norm2 = loader.rms_norm("attention_norm2", d, cfg.norm_eps)?;
        let cross_injection = if has_injection {
            Some(Fibo2CrossInjection::load(loader, cfg)?)
        } else {
            None
        };
        let ffn_norm1 = loader.rms_norm("ffn_norm1", d, cfg.norm_eps)?;
        let feed_forward =
            Fibo2FeedForward::load(&loader.pp("feed_forward"), d, cfg.ffn_hidden_dim)?;
        let ffn_norm2 = loader.rms_norm("ffn_norm2", d, cfg.norm_eps)?;

        Ok(Self {
            ada_ln_modulation,
            attention_norm1,
            attention,
            attention_norm2,
            cross_injection,
            ffn_norm1,
            feed_forward,
            ffn_norm2,
        })
    }

    fn compute_modulations(
        &self,
        ctx: &StepCtx,
        adaln_noisy: &Tensor,
        adaln_clean: Option<&Tensor>,
        adaln_noisy_clean: Option<&Tensor>,
        needs_clean: bool,
    ) -> Result<([Tensor; 4], Option<[Tensor; 4]>)> {
        if needs_clean {
            if let Some(packed) = adaln_noisy_clean {
                let b = adaln_noisy.dim(0)?;
                let mod_both = self.ada_ln_modulation.forward(ctx, packed)?;
                let mod_n = mod_both.narrow(0, 0, b)?;
                let mod_c = mod_both.narrow(0, b, b)?;
                return Ok((split_4_mod(ctx, &mod_n)?, Some(split_4_mod(ctx, &mod_c)?)));
            }
            if let Some(c) = adaln_clean {
                let b = adaln_noisy.dim(0)?;
                let packed = nn::cat(ctx, &[adaln_noisy, c], 0)?;
                let mod_both = self.ada_ln_modulation.forward(ctx, &packed)?;
                let mod_n = mod_both.narrow(0, 0, b)?;
                let mod_c = mod_both.narrow(0, b, b)?;
                return Ok((split_4_mod(ctx, &mod_n)?, Some(split_4_mod(ctx, &mod_c)?)));
            }
        }
        let mod_n = self.ada_ln_modulation.forward(ctx, adaln_noisy)?;
        Ok((split_4_mod(ctx, &mod_n)?, None))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_in_place_with_mod(
        &self,
        ctx: &StepCtx,
        x: &mut Tensor,
        rope: &RopeTable,
        zero_shift: &Tensor,
        layout: TokenModLayout,
        noisy_parts: &[Tensor; 4],
        clean_parts: Option<&[Tensor; 4]>,
        text_bundle: Option<&Tensor>,
        text_bias: Option<&Tensor>,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> Result<()> {
        let [scale_msa_n, gate_msa_n, scale_mlp_n, gate_mlp_n] = noisy_parts;
        let shape = x.shape().to_vec();
        let dtype = x.dtype();

        // 1. Self-attention sub-block in its own scoped_out so Q/K/V/SDPA intermediates are
        //    reclaimed immediately after `attention_norm2` before cross-injection / FFN begins,
        //    then fuse `tanh(gate_msa)` residual + next sub-block pre-norm (`cr-370`, `GateMode::Tanh`).
        if let Some(ref inj) = self.cross_injection {
            ctx.scope(|s| {
                let bundle = text_bundle.ok_or_else(|| {
                    Error::Config(format!(
                        "injection block layer {layer_idx} requires text bundle tensor"
                    ))
                })?;
                let cn1 = s.scoped_out(shape.as_slice(), dtype, |a_s, cn1_out| {
                    let attn_post = a_s.scoped_out(shape.as_slice(), dtype, |in_s, post_out| {
                        let attn_in = rms_norm_modulated_slices(
                            in_s,
                            &self.attention_norm1,
                            x,
                            zero_shift,
                            layout,
                            scale_msa_n,
                            clean_parts.map(|p| &p[0]),
                        )?;
                        let attn_out = self.attention.forward(
                            in_s,
                            &attn_in,
                            None,
                            Some(rope),
                            layer_idx,
                            step_idx,
                            total_steps,
                        )?;
                        self.attention_norm2.forward_into(in_s, &attn_out, post_out)
                    })?;
                    gate_residual_tanh_norm_slices_into(
                        a_s,
                        x,
                        &attn_post,
                        &inj.cross_attn_norm1,
                        layout,
                        gate_msa_n,
                        clean_parts.map(|p| &p[1]),
                        None,
                        None,
                        cn1_out,
                    )
                })?;
                let ca = inj.cross_attention.forward_with_bias(
                    s,
                    &cn1,
                    Some(bundle),
                    None,
                    text_bias,
                    layer_idx,
                    step_idx,
                    total_steps,
                )?;
                let cn2 = inj.cross_attn_norm2.forward(s, &ca)?;
                let gate_raw = inj.cross_attn_gate.as_tensor();
                let gate_cast = if gate_raw.dtype() == x.dtype() {
                    gate_raw.clone()
                } else {
                    nn::to_dtype(s, gate_raw, x.dtype())?
                };
                let numel = x.numel();
                let mut x_flat = x.view([numel, 1])?;
                let y_flat = cn2.view([numel, 1])?;
                nn::gate_residual_in_place_with_mode(
                    s,
                    &mut x_flat,
                    &y_flat,
                    Some(&gate_cast),
                    GateMode::Tanh,
                )
            })?;

            // SwiGLU FFN sub-block in its own scratch scope.
            ctx.scope(|s| {
                let ffn_in = rms_norm_modulated_slices(
                    s,
                    &self.ffn_norm1,
                    x,
                    zero_shift,
                    layout,
                    scale_mlp_n,
                    clean_parts.map(|p| &p[2]),
                )?;
                let ffn_out = self.feed_forward.forward(s, &ffn_in)?;
                let ffn_post = self.ffn_norm2.forward(s, &ffn_out)?;
                gate_residual_tanh_slices(
                    s,
                    x,
                    &ffn_post,
                    layout,
                    gate_mlp_n,
                    clean_parts.map(|p| &p[3]),
                )
            })
        } else {
            // 41/46 blocks (noise_refiner.{0..1} + 39 non-injection main blocks):
            // Fuse `x += tanh(gate_msa) * attention_norm2(attn_out)` with `ffn_norm1(x) * (1 + scale_mlp)`
            // in one single HBM pass (`cr-370`, `GateMode::Tanh`)!
            ctx.scope(|s| {
                let ffn_in = s.scoped_out(shape.as_slice(), dtype, |a_s, ffn_in_out| {
                    let attn_post = a_s.scoped_out(shape.as_slice(), dtype, |in_s, post_out| {
                        let attn_in = rms_norm_modulated_slices(
                            in_s,
                            &self.attention_norm1,
                            x,
                            zero_shift,
                            layout,
                            scale_msa_n,
                            clean_parts.map(|p| &p[0]),
                        )?;
                        let attn_out = self.attention.forward(
                            in_s,
                            &attn_in,
                            None,
                            Some(rope),
                            layer_idx,
                            step_idx,
                            total_steps,
                        )?;
                        self.attention_norm2.forward_into(in_s, &attn_out, post_out)
                    })?;
                    gate_residual_tanh_norm_slices_into(
                        a_s,
                        x,
                        &attn_post,
                        &self.ffn_norm1,
                        layout,
                        gate_msa_n,
                        clean_parts.map(|p| &p[1]),
                        Some(scale_mlp_n),
                        clean_parts.map(|p| &p[2]),
                        ffn_in_out,
                    )
                })?;
                let ffn_out = self.feed_forward.forward(s, &ffn_in)?;
                let ffn_post = self.ffn_norm2.forward(s, &ffn_out)?;
                gate_residual_tanh_slices(
                    s,
                    x,
                    &ffn_post,
                    layout,
                    gate_mlp_n,
                    clean_parts.map(|p| &p[3]),
                )
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_in_place(
        &self,
        ctx: &StepCtx,
        x: &mut Tensor,
        rope: &RopeTable,
        zero_shift: &Tensor,
        layout: TokenModLayout,
        adaln_noisy: &Tensor,
        adaln_clean: Option<&Tensor>,
        text_bundle: Option<&Tensor>,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> Result<()> {
        ctx.scope(|s| {
            // Note: NO leading SiLU before `adaLN_modulation.0`!
            let needs_clean = matches!(layout, TokenModLayout::SplitSlices { .. });
            let (noisy_parts, clean_parts) =
                self.compute_modulations(s, adaln_noisy, adaln_clean, None, needs_clean)?;
            self.forward_in_place_with_mod(
                s,
                x,
                rope,
                zero_shift,
                layout,
                &noisy_parts,
                clean_parts.as_ref(),
                text_bundle,
                None,
                layer_idx,
                step_idx,
                total_steps,
            )
        })
    }
}

/// Final projection (`LayerNorm(no_affine, 1e-6) * (1 + adaLN_modulation.1(silu(c))) -> linear`).
#[derive(Debug, Clone)]
pub struct Fibo2FinalLayer {
    pub norm_final: LayerNorm,
    pub ada_ln_linear: Linear,
    pub linear: Linear,
}

impl Fibo2FinalLayer {
    fn load(loader: &WeightLoader, cfg: &Fibo2Config) -> Result<Self> {
        Ok(Self {
            norm_final: LayerNorm::no_affine(cfg.dim, FIBO2_FINAL_NORM_EPS),
            ada_ln_linear: loader.pp("adaLN_modulation").linear_bias_no_quant(
                "1",
                cfg.adaln_embed_dim,
                cfg.dim,
            )?,
            linear: loader.linear_bias_no_quant("linear", cfg.dim, cfg.patch_channels())?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x_image: &Tensor, adaln_noisy: &Tensor) -> Result<Tensor> {
        let c_silu = nn::silu(ctx, adaln_noisy)?;
        let scale = self.ada_ln_linear.forward(ctx, &c_silu)?;
        let b = x_image.dim(0)?;
        let normed = if b == 1 {
            self.norm_final
                .forward_adaln_opt(ctx, x_image, None, &scale)?
        } else {
            let seq = x_image.dim(1)?;
            let d = x_image.dim(2)?;
            let out = ctx.alloc([b, seq, d], x_image.dtype())?;
            for bi in 0..b {
                let xb = x_image.narrow(0, bi, 1)?;
                let sb = scale.narrow(0, bi, 1)?;
                let mut ob = out.narrow(0, bi, 1)?;
                self.norm_final
                    .forward_adaln_opt_into(ctx, &xb, None, &sb, &mut ob)?;
            }
            out
        };
        self.linear.forward(ctx, &normed)
    }
}

/// Pinned shared modules (`48` tensors: `x_embedder`, `t_embedder`, `perceiver`, `final_layer`).
pub struct Fibo2Pinned {
    pub x_embedder: Linear,
    pub t_embedder: Fibo2TimestepEmbedder,
    pub perceiver: Fibo2PerceiverResampler,
    pub final_layer: Fibo2FinalLayer,
}

/// Additive logit bias applied to padded tail tokens in bucketed cross-injection attention
/// (`exp(-1e9) == 0.0` in exact IEEE 754 FP32/BF16 with zero NaN risk in cuDNN Flash SDPA).
pub const FIBO2_TEXT_PAD_LOGIT_BIAS: f32 = -1.0e9_f32;

/// Precomputed prompt conditioning (persistent gist tokens + injection bundles `[1..=5]`) so the
/// 2-layer Perceiver Resampler runs ONCE per prompt instead of once per denoising step.
pub struct Fibo2PrecomputedText {
    /// Persistent gist tokens `[B, num_gist_tokens, dim]`.
    pub gist: Tensor,
    /// Number of gist tokens computed via [`compute_gist_count`] from the unpadded prompt length.
    pub num_gist_tokens: usize,
    /// Persistent text bundles for sparse injection layers (`[B, S_bucket, cap_feat_dim]` each,
    /// ordered to match `config.injection_layer_ids`).
    pub injection_bundles: Vec<Tensor>,
    /// Optional additive attention logit mask `[1, 1, 1, S_bucket]` (`F32`, `0.0` for valid prompt
    /// tokens `0..actual_text_len` and [`FIBO2_TEXT_PAD_LOGIT_BIAS`] for padded tail tokens).
    /// Present whenever exact-masked text-token bucketing is active so bucketed cross-injection
    /// produces exact parity with unpadded execution.
    pub injection_bias: Option<Tensor>,
}

/// Deterministic fingerprint of active `AttentionPolicy` for `StepGraph` invalidation.
fn attn_policy_fingerprint(ctx: &StepCtx) -> usize {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let p = ctx.attn_policy();
    let mut h = OFFSET_BASIS;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(PRIME);
        }
    };
    mix(p.profile.as_str().as_bytes());
    mix(p.backend.as_str().as_bytes());
    mix(p.dense_step_backend.as_str().as_bytes());
    mix(p.exact_backend.as_str().as_bytes());
    mix(&(p.dense_first_steps as u64).to_le_bytes());
    mix(&(p.dense_last_steps as u64).to_le_bytes());
    mix(&(p.dense_layers.len() as u64).to_le_bytes());
    for &l in &p.dense_layers {
        mix(&(l as u64).to_le_bytes());
    }
    mix(&(p.outlier_layers.len() as u64).to_le_bytes());
    for &l in &p.outlier_layers {
        mix(&(l as u64).to_le_bytes());
    }
    mix(&(p.protected_prefix as u64).to_le_bytes());
    mix(&p.tau.to_bits().to_le_bytes());
    mix(&[u8::from(p.explicit_backend)]);
    mix(&(p.sol_block_size as u64).to_le_bytes());
    mix(&(p.min_seq_len as u64).to_le_bytes());
    h as usize
}

/// Complete 783-tensor `BriaFibo2Transformer2DModel`.
pub struct BriaFibo2Transformer2DModel {
    pub config: Fibo2Config,
    pub pinned: PinnedModule<Fibo2Pinned>,
    pub noise_refiner: StreamedBlocks<Fibo2TransformerBlock>,
    pub layers: StreamedBlocks<Fibo2TransformerBlock>,
    /// Dominant weight quantization lane observed at load time (used for attention policy).
    pub dominant_lane: strassen::QuantLane,
}

impl BriaFibo2Transformer2DModel {
    /// Load (or dry-run manifest) all 783 canonical Fibo 2.0 transformer tensors via [`WeightLoader`].
    pub fn load(config: &Fibo2Config, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let pinned = loader.pinned_group("pinned_shared", |g| {
            Ok(Fibo2Pinned {
                x_embedder: g.linear_bias_no_quant(
                    "x_embedder",
                    config.patch_channels(),
                    config.dim,
                )?,
                t_embedder: Fibo2TimestepEmbedder::load(
                    &g.pp("t_embedder"),
                    config.timestep_mid_dim,
                    config.adaln_embed_dim,
                )?,
                perceiver: Fibo2PerceiverResampler::load(&g.pp("perceiver"), config)?,
                final_layer: Fibo2FinalLayer::load(&g.pp("final_layer"), config)?,
            })
        })?;

        let noise_refiner = loader
            .streamed_blocks(
                config.n_refiner_layers,
                |i| format!("noise_refiner.{i}"),
                |i, g| Fibo2TransformerBlock::load(&g.pp(format!("noise_refiner.{i}")), config, false),
            )?
            .with_phase_id(0);

        let layers = loader
            .streamed_blocks(
                config.n_layers,
                |i| format!("layers.{i}"),
                |i, g| {
                    let has_inj = config.injection_bundle_index(i).is_some();
                    Fibo2TransformerBlock::load(&g.pp(format!("layers.{i}")), config, has_inj)
                },
            )?
            .with_block_id_offset(config.n_refiner_layers)
            .with_phase_id(1);

        Ok(Self {
            config: config.clone(),
            pinned,
            noise_refiner,
            layers,
            dominant_lane: loader.dominant_lane(),
        })
    }

    /// Suspend VMM streaming plans on both `noise_refiner` and main `layers` before yielding at a
    /// `StepYieldGate` boundary.
    pub fn suspend_vmm_plans(&mut self) {
        self.noise_refiner.deactivate_plan();
        self.layers.deactivate_plan();
    }

    /// Resume VMM streaming plans on both `noise_refiner` and main `layers` after returning from a
    /// `StepYieldGate` pause.
    pub fn resume_vmm_plans(
        &mut self,
        loras: &std::sync::Arc<strassen::adapter::LoraSet>,
        allow_plan_activate: bool,
    ) -> Result<()> {
        self.noise_refiner.resume_plan(loras, allow_plan_activate)?;
        self.layers.resume_plan(loras, allow_plan_activate)
    }

    /// Compute the dynamic Perceiver gist token count for a text sequence of `text_len` tokens.
    pub fn compute_gist_for_len(&self, text_len: usize) -> usize {
        compute_gist_count(
            text_len,
            self.config.min_num_gist_tokens,
            self.config.max_num_gist_tokens,
            self.config.gist_step,
            self.config.gist_min_text_len,
            self.config.gist_max_text_len,
        )
    }

    /// Run `perceiver` once on `perceiver_bundle` (`[B, S_txt, cap_feat_dim]`) and return a newly
    /// persisted gist tensor plus `num_gist` (rewinding scratch immediately).
    pub fn precompute_gist(
        &self,
        ctx: &StepCtx,
        perceiver_bundle: &Tensor,
    ) -> Result<(Tensor, usize)> {
        let text_len = perceiver_bundle.dim(1)?;
        let num_gist = self.compute_gist_for_len(text_len);
        let gist = ctx.scope(|s| {
            let gist_scratch = self
                .pinned
                .with_pinned(s, |p| p.perceiver.forward(s, perceiver_bundle, num_gist))?;
            persist_tensor(s, &gist_scratch)
        })?;
        Ok((gist, num_gist))
    }

    /// Run `perceiver` once on `perceiver_bundle` (`[B, S_txt, cap_feat_dim]`) and copy the
    /// resulting gist tokens directly into caller-owned persistent `dst_gist` (rewinding scratch).
    pub fn precompute_gist_into(
        &self,
        ctx: &StepCtx,
        perceiver_bundle: &Tensor,
        dst_gist: &mut Tensor,
    ) -> Result<usize> {
        let text_len = perceiver_bundle.dim(1)?;
        let num_gist = self.compute_gist_for_len(text_len);
        ctx.scope(|s| {
            let gist_scratch = self
                .pinned
                .with_pinned(s, |p| p.perceiver.forward(s, perceiver_bundle, num_gist))?;
            nn::copy_into(s, &gist_scratch, dst_gist)
        })?;
        Ok(num_gist)
    }

    /// Run `perceiver` once on `encoder_bundles` (`[B, 6, S_txt, cap_feat_dim]` or slice of 6
    /// `[B, S_txt, cap_feat_dim]` tensors) and persist gist + injection bundles across steps.
    ///
    /// Injection bundles that are ALREADY contiguous persistent tensors (such as host uploads from
    /// `StepCtx::from_host_bf16`) are retained zero-copy via `Tensor::clone()`; scratch or
    /// non-contiguous inputs are copied into persistent buffers so scratch callers remain safe.
    pub fn precompute_text(
        &self,
        ctx: &StepCtx,
        bundles: &[Tensor],
    ) -> Result<Fibo2PrecomputedText> {
        self.precompute_text_with_bucket(ctx, bundles, None)
    }

    /// Run `perceiver` once on unpadded `bundles[0]` (`[B, actual_text_len, cap_feat_dim]`) using
    /// the exact unpadded `actual_text_len` for [`compute_gist_count`], and persist injection
    /// bundles `[1..=5]` optionally zero-padded to `injection_bucket_len` with an exact additive
    /// attention logit mask (`[1, 1, 1, bucket_len]` F32, `0.0` on valid prefix and
    /// [`FIBO2_TEXT_PAD_LOGIT_BIAS`] on padded tail) so cross-injection produces exact unpadded
    /// outputs while sharing captured CUDA Graphs across prompt lengths in the same bucket.
    pub fn precompute_text_with_bucket(
        &self,
        ctx: &StepCtx,
        bundles: &[Tensor],
        injection_bucket_len: Option<usize>,
    ) -> Result<Fibo2PrecomputedText> {
        let expected_bundles = self.config.num_text_bundles();
        if bundles.len() != expected_bundles {
            return Err(Error::Config(format!(
                "Fibo2 precompute_text expected {expected_bundles} bundles, got {}",
                bundles.len()
            )));
        }
        let actual_text_len = bundles[0].dim(1)?;
        if let Some(bucket_len) = injection_bucket_len
            && bucket_len < actual_text_len
        {
            return Err(Error::Config(format!(
                "Fibo2 injection_bucket_len ({bucket_len}) < actual text_len ({actual_text_len})"
            )));
        }
        let (gist, num_gist) = self.precompute_gist(ctx, &bundles[0])?;

        let mut injection_bundles = Vec::with_capacity(self.config.injection_layer_ids.len());
        for b in &bundles[1..] {
            b.validate_live()?;
            if let Some(bucket_len) = injection_bucket_len {
                let b_len = b.dim(1)?;
                if b_len == bucket_len {
                    if matches!(b.storage(), StorageRef::Persistent(_)) && b.is_contiguous() {
                        injection_bundles.push(b.clone());
                    } else {
                        injection_bundles.push(persist_tensor(ctx, b)?);
                    }
                } else if b_len < bucket_len {
                    let batch = b.dim(0)?;
                    let cap_dim = b.dim(2)?;
                    let pad_len = bucket_len - b_len;
                    let pad = match b.dtype() {
                        DType::Bf16 => ctx.from_host_bf16(
                            &vec![0u8; batch * pad_len * cap_dim * 2],
                            [batch, pad_len, cap_dim],
                        )?,
                        DType::F32 => ctx.from_host_f32(
                            &vec![0.0_f32; batch * pad_len * cap_dim],
                            [batch, pad_len, cap_dim],
                        )?,
                        other => {
                            let z = ctx.from_host_f32(
                                &vec![0.0_f32; batch * pad_len * cap_dim],
                                [batch, pad_len, cap_dim],
                            )?;
                            nn::to_dtype(ctx, &z, other)?
                        }
                    };
                    let padded = nn::cat(ctx, &[b, &pad], 1)?;
                    injection_bundles.push(persist_tensor(ctx, &padded)?);
                } else {
                    return Err(Error::Config(format!(
                        "Fibo2 injection bundle seq_len ({b_len}) exceeds bucket_len ({bucket_len})"
                    )));
                }
            } else if matches!(b.storage(), StorageRef::Persistent(_)) && b.is_contiguous() {
                injection_bundles.push(b.clone());
            } else {
                injection_bundles.push(persist_tensor(ctx, b)?);
            }
        }
        let injection_bias = match injection_bucket_len {
            Some(bucket_len) => {
                let mut bias_vals = vec![0.0_f32; bucket_len];
                for v in &mut bias_vals[actual_text_len..bucket_len] {
                    *v = FIBO2_TEXT_PAD_LOGIT_BIAS;
                }
                let bias_tmp = ctx.from_host_f32(&bias_vals, [1, 1, 1, bucket_len])?;
                Some(persist_tensor(ctx, &bias_tmp)?)
            }
            None => None,
        };
        Ok(Fibo2PrecomputedText {
            gist,
            num_gist_tokens: num_gist,
            injection_bundles,
            injection_bias,
        })
    }

    /// Compute the full `StepGraph` geometry hash covering scratch arena identity, batch,
    /// image/context token counts, conditional/unconditional gist & text bundle lengths,
    /// CFG mode, hidden dim, and active `LoraSet`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_geometry_hash(
        &self,
        ctx: &StepCtx,
        batch: usize,
        num_image_tokens: usize,
        num_context_tokens: usize,
        cond_gist_tokens: usize,
        cond_text_len: usize,
        neg_gist_tokens: usize,
        neg_text_len: usize,
        do_cfg: bool,
    ) -> u64 {
        self.compute_geometry_hash_ex(
            ctx,
            batch,
            num_image_tokens,
            num_context_tokens,
            cond_gist_tokens,
            cond_text_len,
            false,
            neg_gist_tokens,
            neg_text_len,
            false,
            do_cfg,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_geometry_hash_ex(
        &self,
        ctx: &StepCtx,
        batch: usize,
        num_image_tokens: usize,
        num_context_tokens: usize,
        cond_gist_tokens: usize,
        cond_text_len: usize,
        cond_has_bias: bool,
        neg_gist_tokens: usize,
        neg_text_len: usize,
        neg_has_bias: bool,
        do_cfg: bool,
    ) -> u64 {
        let arena_id = ctx.scratch().arena_id();
        geometry_hash(&[
            (arena_id & 0xffff_ffff) as usize,
            (arena_id >> 32) as usize,
            batch,
            num_image_tokens,
            num_context_tokens,
            cond_gist_tokens,
            cond_text_len,
            usize::from(cond_has_bias),
            neg_gist_tokens,
            neg_text_len,
            usize::from(neg_has_bias),
            usize::from(do_cfg),
            self.config.dim,
            ctx.loras().len(),
            ctx.loras().fingerprint() as usize,
            attn_policy_fingerprint(ctx),
        ])
    }

    /// Precompute persistent AdaLN timestep embeddings for an entire denoising schedule in one
    /// batched `t_embedder` pass (avoiding per-step `from_host_f32_as_bf16` H2D sync stalls and
    /// repeated `t_clean = 0.0` projections).
    ///
    /// Returns `(adaln_noisy_all, adaln_clean)` with shapes
    /// `[timesteps.len(), adaln_embed_dim]` and `[1, adaln_embed_dim]`.
    pub fn precompute_adaln_schedule(
        &mut self,
        ctx: &mut StepCtx,
        timesteps: &[f32],
        dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        if timesteps.is_empty() {
            return Err(Error::Config(
                "precompute_adaln_schedule requires non-empty timesteps".into(),
            ));
        }
        let t_scale = self.config.t_scale as f32;
        let mut t_all = Vec::with_capacity(timesteps.len() + 1);
        for &t in timesteps {
            t_all.push(t * t_scale);
        }
        t_all.push(0.0_f32);
        let n = timesteps.len();
        ctx.scope_mut(|s| {
            let all = self
                .pinned
                .with_pinned(s, |p| p.t_embedder.forward(s, &t_all, dtype))?;
            let adaln_dim = all.dim(1)?;
            let noisy_view = all.narrow(0, 0, n)?;
            let clean_view = all.narrow(0, n, 1)?;
            let mut noisy_dst = s.alloc_persistent([n, adaln_dim], dtype)?;
            let mut clean_dst = s.alloc_persistent([1, adaln_dim], dtype)?;
            nn::copy_into(s, &noisy_view, &mut noisy_dst)?;
            nn::copy_into(s, &clean_view, &mut clean_dst)?;
            Ok((noisy_dst, clean_dst))
        })
    }

    /// Execute conditional (and optional unconditional CFG) token-space forward passes inside
    /// a **single** block-streaming pass with a **single** [`StepGraph`], writing velocities
    /// directly into caller-provided `v_cond_out` (and optional `v_uncond_out`).
    ///
    /// - `noise_refiner.{0..1}` runs ONCE per step because it operates strictly on
    ///   `[image, context...]` (text-independent!).
    /// - `layers.{0..43}` runs both conditional and optional unconditional streams per streamed
    ///   block inside one `StepGraph` pass (`phase_id = 0` for `noise_refiner`, `phase_id = 1` +
    ///   `block_id_offset = n_refiner_layers` for `layers`), avoiding dual-`StepGraph` slot
    ///   collisions and streaming every block once per step under CFG.
    /// - `PinnedModule::with_pinned` is called strictly outside `for_each_with_geometry` capture.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_cfg_into(
        &mut self,
        ctx: &mut StepCtx,
        image_tokens: &Tensor,
        context_tokens: &[&Tensor],
        timesteps: &[f32],
        cond_text: &Fibo2PrecomputedText,
        neg_text: Option<&Fibo2PrecomputedText>,
        image_rope: &RopeTable,
        cond_joint_rope: &RopeTable,
        neg_joint_rope: Option<&RopeTable>,
        zero_shift: &Tensor,
        step_idx: usize,
        total_steps: usize,
        graph: Option<&mut StepGraph>,
        v_cond_out: &mut Tensor,
        v_uncond_out: Option<&mut Tensor>,
    ) -> Result<()> {
        let b = image_tokens.dim(0)?;
        let dtype = image_tokens.dtype();
        if timesteps.len() != b {
            return Err(Error::Config(format!(
                "timesteps length ({}) != batch size ({b})",
                timesteps.len()
            )));
        }
        let t_scale = self.config.t_scale as f32;
        let mut t_all = Vec::with_capacity(2 * b);
        for &t in timesteps {
            t_all.push(t * t_scale);
        }
        t_all.resize(2 * b, 0.0_f32);
        ctx.scope_mut(|s| {
            let adaln_noisy_clean = self
                .pinned
                .with_pinned(s, |p| p.t_embedder.forward(s, &t_all, dtype))?;
            self.forward_tokens_cfg_with_adaln_into(
                s,
                image_tokens,
                context_tokens,
                &adaln_noisy_clean,
                cond_text,
                neg_text,
                image_rope,
                cond_joint_rope,
                neg_joint_rope,
                zero_shift,
                step_idx,
                total_steps,
                graph,
                v_cond_out,
                v_uncond_out,
            )
        })
    }

    /// Variant of [`Self::forward_tokens_cfg_into`] accepting a precomputed fixed-VA stacked
    /// `[adaln_noisy; adaln_clean]` tensor (`[2 * B, adaln_embed_dim]`) so warm denoising loops
    /// avoid per-step host-to-device timestep uploads and `nn::cat` launches.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_cfg_with_adaln_into(
        &mut self,
        ctx: &mut StepCtx,
        image_tokens: &Tensor,
        context_tokens: &[&Tensor],
        adaln_noisy_clean: &Tensor,
        cond_text: &Fibo2PrecomputedText,
        neg_text: Option<&Fibo2PrecomputedText>,
        image_rope: &RopeTable,
        cond_joint_rope: &RopeTable,
        neg_joint_rope: Option<&RopeTable>,
        zero_shift: &Tensor,
        step_idx: usize,
        total_steps: usize,
        mut graph: Option<&mut StepGraph>,
        v_cond_out: &mut Tensor,
        v_uncond_out: Option<&mut Tensor>,
    ) -> Result<()> {
        let b = image_tokens.dim(0)?;
        let num_image_tokens = image_tokens.dim(1)?;
        let dtype = image_tokens.dtype();
        let expected_adaln = [2 * b, self.config.adaln_embed_dim];
        if adaln_noisy_clean.shape() != expected_adaln || adaln_noisy_clean.dtype() != dtype {
            return Err(Error::Config(format!(
                "Fibo2 adaln_noisy_clean shape {:?} ({}) != expected {expected_adaln:?} ({dtype})",
                adaln_noisy_clean.shape(),
                adaln_noisy_clean.dtype()
            )));
        }
        if cond_text.injection_bundles.len() != self.config.injection_layer_ids.len() {
            return Err(Error::Config(format!(
                "injection_bundles len ({}) != injection_layer_ids len ({})",
                cond_text.injection_bundles.len(),
                self.config.injection_layer_ids.len()
            )));
        }
        let expected_out = [b, num_image_tokens, self.config.patch_channels()];
        if v_cond_out.shape() != expected_out || v_cond_out.dtype() != dtype {
            return Err(Error::Config(format!(
                "Fibo2 v_cond_out shape {:?} ({}) != expected {expected_out:?} ({dtype})",
                v_cond_out.shape(),
                v_cond_out.dtype()
            )));
        }
        if let Some(nt) = neg_text {
            if nt.injection_bundles.len() != self.config.injection_layer_ids.len() {
                return Err(Error::Config(format!(
                    "neg injection_bundles len ({}) != injection_layer_ids len ({})",
                    nt.injection_bundles.len(),
                    self.config.injection_layer_ids.len()
                )));
            }
            if neg_joint_rope.is_none() {
                return Err(Error::Config(
                    "Fibo2 CFG forward requires neg_joint_rope when neg_text is Some".into(),
                ));
            }
            let Some(ref u_out) = v_uncond_out else {
                return Err(Error::Config(
                    "Fibo2 CFG forward requires v_uncond_out when neg_text is Some".into(),
                ));
            };
            if u_out.shape() != expected_out || u_out.dtype() != dtype {
                return Err(Error::Config(format!(
                    "Fibo2 v_uncond_out shape {:?} ({}) != expected {expected_out:?} ({dtype})",
                    u_out.shape(),
                    u_out.dtype()
                )));
            }
        }

        let num_context_tokens: usize = context_tokens
            .iter()
            .try_fold(0usize, |acc, t| Ok::<usize, Error>(acc + t.dim(1)?))?;
        let cond_text_len = cond_text
            .injection_bundles
            .first()
            .map_or(Ok(0), |t| t.dim(1))?;
        if let Some(ref bias) = cond_text.injection_bias {
            let bias_k = bias.dim(-1)?;
            if bias_k != cond_text_len {
                return Err(Error::Config(format!(
                    "Fibo2 cond injection_bias key length ({bias_k}) != cond_text_len ({cond_text_len})"
                )));
            }
        }
        let (neg_gist_tokens, neg_text_len) = match neg_text {
            Some(nt) => {
                let n_len = nt
                    .injection_bundles
                    .first()
                    .map_or(Ok(0), |t| t.dim(1))?;
                if let Some(ref bias) = nt.injection_bias {
                    let bias_k = bias.dim(-1)?;
                    if bias_k != n_len {
                        return Err(Error::Config(format!(
                            "Fibo2 neg injection_bias key length ({bias_k}) != neg_text_len ({n_len})"
                        )));
                    }
                }
                (nt.num_gist_tokens, n_len)
            }
            None => (0, 0),
        };
        let base_geom_hash = self.compute_geometry_hash_ex(
            ctx,
            b,
            num_image_tokens,
            num_context_tokens,
            cond_text.num_gist_tokens,
            cond_text_len,
            cond_text.injection_bias.is_some(),
            neg_gist_tokens,
            neg_text_len,
            neg_text.is_some_and(|nt| nt.injection_bias.is_some()),
            neg_text.is_some(),
        );
        // Mix persistent RoPE, AdaLN, zero_shift, and text-injection tensor VA fingerprints so
        // warm StepGraphs can never replay freed GPU pointers across invocations.
        let mut va_dims = vec![
            (base_geom_hash & 0xffff_ffff) as usize,
            (base_geom_hash >> 32) as usize,
        ];
        let push_va = |dst: &mut Vec<usize>, t: &Tensor| {
            let fp = t.storage_va_fingerprint();
            dst.push((fp & 0xffff_ffff) as usize);
            dst.push((fp >> 32) as usize);
        };
        push_va(&mut va_dims, image_rope.cos());
        push_va(&mut va_dims, image_rope.sin());
        push_va(&mut va_dims, cond_joint_rope.cos());
        push_va(&mut va_dims, cond_joint_rope.sin());
        if let Some(nr) = neg_joint_rope {
            push_va(&mut va_dims, nr.cos());
            push_va(&mut va_dims, nr.sin());
        }
        push_va(&mut va_dims, adaln_noisy_clean);
        push_va(&mut va_dims, zero_shift);
        push_va(&mut va_dims, &cond_text.gist);
        if let Some(b0) = cond_text.injection_bundles.first() {
            push_va(&mut va_dims, b0);
        }
        if let Some(ref b_bias) = cond_text.injection_bias {
            push_va(&mut va_dims, b_bias);
        }
        if let Some(nt) = neg_text {
            push_va(&mut va_dims, &nt.gist);
            if let Some(b0) = nt.injection_bundles.first() {
                push_va(&mut va_dims, b0);
            }
            if let Some(ref nb_bias) = nt.injection_bias {
                push_va(&mut va_dims, nb_bias);
            }
        }
        let geom_hash = geometry_hash(&va_dims);

        let adaln_noisy = adaln_noisy_clean.narrow(0, 0, b)?;
        let adaln_clean = adaln_noisy_clean.narrow(0, b, b)?;

        ctx.scope_mut(|s| {
            // 1. x_embedder on `[image, context...]` (shared across CFG!).
            let mut img_stream = self.pinned.with_pinned(s, |p| {
                let packed = if context_tokens.is_empty() {
                    image_tokens.clone()
                } else {
                    let mut parts: Vec<&Tensor> = Vec::with_capacity(1 + context_tokens.len());
                    parts.push(image_tokens);
                    parts.extend_from_slice(context_tokens);
                    nn::cat(s, &parts, 1)?
                };
                p.x_embedder.forward(s, &packed)
            })?;

            // 2. Noise refiner on `[image (noisy), context (clean)]` (runs ONCE even under CFG!).
            let refiner_layout = if num_context_tokens == 0 {
                TokenModLayout::GlobalNoisy
            } else {
                TokenModLayout::SplitSlices {
                    prefix_clean: 0,
                    noisy_len: num_image_tokens,
                    suffix_clean: num_context_tokens,
                }
            };
            let refiner_needs_clean = matches!(refiner_layout, TokenModLayout::SplitSlices { .. });
            self.noise_refiner.for_each_with_geometry(
                s,
                geom_hash,
                graph.as_deref_mut(),
                |c, idx, blk| {
                    c.scope(|bs| {
                        let (noisy_parts, clean_parts) = blk.compute_modulations(
                            bs,
                            &adaln_noisy,
                            Some(&adaln_clean),
                            Some(adaln_noisy_clean),
                            refiner_needs_clean,
                        )?;
                        blk.forward_in_place_with_mod(
                            bs,
                            &mut img_stream,
                            image_rope,
                            zero_shift,
                            refiner_layout,
                            &noisy_parts,
                            clean_parts.as_ref(),
                            None,
                            None,
                            idx,
                            step_idx,
                            total_steps,
                        )
                    })
                },
            )?;

            // 3. Single stream(s) `[gist (clean), image (noisy), context (clean)]`
            let mut hidden_cond = nn::cat(s, &[&cond_text.gist, &img_stream], 1)?;
            let cond_layout = TokenModLayout::SplitSlices {
                prefix_clean: cond_text.num_gist_tokens,
                noisy_len: num_image_tokens,
                suffix_clean: num_context_tokens,
            };
            let mut hidden_uncond = match neg_text {
                Some(nt) => Some(nn::cat(s, &[&nt.gist, &img_stream], 1)?),
                None => None,
            };
            let neg_layout = neg_text.map(|nt| TokenModLayout::SplitSlices {
                prefix_clean: nt.num_gist_tokens,
                noisy_len: num_image_tokens,
                suffix_clean: num_context_tokens,
            });

            // 4. 44 main blocks (with sparse injection at `{6, 14, 22, 30, 38}`).
            let cfg = &self.config;
            self.layers
                .for_each_with_geometry(s, geom_hash, graph, |c, layer_id, blk| {
                    c.scope(|bs| {
                        let (noisy_parts, clean_parts) = blk.compute_modulations(
                            bs,
                            &adaln_noisy,
                            Some(&adaln_clean),
                            Some(adaln_noisy_clean),
                            true,
                        )?;
                        let cond_bundle = cfg
                            .injection_bundle_index(layer_id)
                            .map(|bundle_1based| &cond_text.injection_bundles[bundle_1based - 1]);
                        let cond_bias = cond_bundle
                            .and(cond_text.injection_bias.as_ref());
                        blk.forward_in_place_with_mod(
                            bs,
                            &mut hidden_cond,
                            cond_joint_rope,
                            zero_shift,
                            cond_layout,
                            &noisy_parts,
                            clean_parts.as_ref(),
                            cond_bundle,
                            cond_bias,
                            cfg.n_refiner_layers + layer_id,
                            step_idx,
                            total_steps,
                        )?;
                        if let (Some(hu), Some(nt), Some(nr), Some(nl)) = (
                            hidden_uncond.as_mut(),
                            neg_text,
                            neg_joint_rope,
                            neg_layout,
                        ) {
                            let neg_bundle = cfg
                                .injection_bundle_index(layer_id)
                                .map(|bundle_1based| &nt.injection_bundles[bundle_1based - 1]);
                            let neg_bias = neg_bundle.and(nt.injection_bias.as_ref());
                            blk.forward_in_place_with_mod(
                                bs,
                                hu,
                                nr,
                                zero_shift,
                                nl,
                                &noisy_parts,
                                clean_parts.as_ref(),
                                neg_bundle,
                                neg_bias,
                                cfg.n_refiner_layers + layer_id,
                                step_idx,
                                total_steps,
                            )?;
                        }
                        Ok(())
                    })
                })?;

            // 5. Final layer on target image tokens only (`gist_len .. gist_len + num_image_tokens`)
            let img_cond = nn::contiguous(
                s,
                &hidden_cond.narrow(1, cond_text.num_gist_tokens, num_image_tokens)?,
            )?;
            let vel_cond = self
                .pinned
                .with_pinned(s, |p| p.final_layer.forward(s, &img_cond, &adaln_noisy))?;
            nn::copy_into(s, &vel_cond, v_cond_out)?;

            if let (Some(hu), Some(nt), Some(u_out)) =
                (hidden_uncond.as_ref(), neg_text, v_uncond_out)
            {
                let img_uncond = nn::contiguous(
                    s,
                    &hu.narrow(1, nt.num_gist_tokens, num_image_tokens)?,
                )?;
                let vel_uncond = self
                    .pinned
                    .with_pinned(s, |p| p.final_layer.forward(s, &img_uncond, &adaln_noisy))?;
                nn::copy_into(s, &vel_uncond, u_out)?;
            }
            Ok(())
        })
    }

    /// Token-space forward pass with precomputed gist tokens and precomputed 3D RoPE tables.
    ///
    /// - `image_tokens`: `[B, img_rows * img_cols, patch_channels]` (BF16 or F32)
    /// - `context_tokens`: slice of `[B, ref_rows * ref_cols, patch_channels]` (same dtype)
    /// - `timesteps`: noise level in `[0.0, 1.0]` (length `B`)
    /// - Returns predicted velocity tokens `[B, img_rows * img_cols, patch_channels]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens(
        &mut self,
        ctx: &mut StepCtx,
        image_tokens: &Tensor,
        context_tokens: &[&Tensor],
        timesteps: &[f32],
        text: &Fibo2PrecomputedText,
        image_rope: &RopeTable,
        joint_rope: &RopeTable,
        step_idx: usize,
        total_steps: usize,
    ) -> Result<Tensor> {
        let b = image_tokens.dim(0)?;
        let num_image_tokens = image_tokens.dim(1)?;
        let dtype = image_tokens.dtype();
        let mut out = ctx.alloc([b, num_image_tokens, self.config.patch_channels()], dtype)?;
        ctx.scope_mut(|s| {
            let zero_shift = match dtype {
                DType::Bf16 => s.from_host_f32_as_bf16(&vec![0.0_f32; self.config.dim], [1, self.config.dim])?,
                DType::F32 => s.from_host_f32(&vec![0.0_f32; self.config.dim], [1, self.config.dim])?,
                other => {
                    let z = s.from_host_f32(&vec![0.0_f32; self.config.dim], [1, self.config.dim])?;
                    nn::to_dtype(s, &z, other)?
                }
            };
            self.forward_tokens_cfg_into(
                s,
                image_tokens,
                context_tokens,
                timesteps,
                text,
                None,
                image_rope,
                joint_rope,
                None,
                &zero_shift,
                step_idx,
                total_steps,
                None,
                &mut out,
                None,
            )
        })?;
        Ok(out)
    }

    /// Execute one real values-free Fibo 2.0 forward step on `Engine::dry_run` (`cr-415`).
    pub fn dry_run_step(
        cfg: &Fibo2Config,
        ctx: &mut StepCtx,
        geom: &strassen::DenoiseGeometry,
        loader: &WeightLoader,
    ) -> Result<()> {
        let b = geom.batch.max(1) as usize;
        let p = cfg.patch_size.max(1);
        let h_lat = ((geom.height / 8) as usize).max(p).div_ceil(p) * p;
        let w_lat = ((geom.width / 8) as usize).max(p).div_ceil(p) * p;
        let txt_tokens = (geom.text_tokens as usize).max(16);
        let mut dit = Self::load(cfg, loader)?;
        let hidden = ctx.alloc_persistent([b, cfg.in_channels, h_lat, w_lat], DType::Bf16)?;
        let mut bundles = Vec::with_capacity(cfg.num_text_bundles());
        for _ in 0..cfg.num_text_bundles() {
            bundles.push(ctx.alloc_persistent([b, txt_tokens, cfg.cap_feat_dim], DType::Bf16)?);
        }
        let ref_tokens = geom.reference_tokens as usize;
        let ctx_lat = if ref_tokens > 0 {
            let side = (ref_tokens as f64).sqrt().floor().max(1.0) as usize;
            let cols = ref_tokens.div_ceil(side);
            Some(ctx.alloc_persistent([b, cfg.in_channels, side * p, cols * p], DType::Bf16)?)
        } else {
            None
        };
        let ctx_refs: Vec<&Tensor> = ctx_lat.iter().collect();
        let timesteps = vec![0.5_f32; b];
        let _ = dit.forward_nchw(ctx, &hidden, &timesteps, &bundles, &ctx_refs)?;
        Ok(())
    }

    /// 4D NCHW forward pass matching Diffusers `BriaFibo2Transformer2DModel.forward`:
    /// takes `[B, 32, H_lat, W_lat]` + optional `context_latents` (`[B, 32, H_k, W_k]`) and
    /// `encoder_bundles` (`6` tensors of `[B, S_txt, cap_feat_dim]`), returning `[B, 32, H_lat, W_lat]`.
    pub fn forward_nchw(
        &mut self,
        ctx: &mut StepCtx,
        hidden_states: &Tensor,
        timesteps: &[f32],
        encoder_bundles: &[Tensor],
        context_latents: &[&Tensor],
    ) -> Result<Tensor> {
        let p = self.config.patch_size;
        let h_lat = hidden_states.dim(2)?;
        let w_lat = hidden_states.dim(3)?;
        let img_rows = h_lat / p;
        let img_cols = w_lat / p;

        let img_tok = patchify_nchw(ctx, hidden_states, p)?;
        let mut ctx_toks = Vec::with_capacity(context_latents.len());
        let mut ctx_grids = Vec::with_capacity(context_latents.len());
        for &clat in context_latents {
            ctx_grids.push((clat.dim(2)? / p, clat.dim(3)? / p));
            ctx_toks.push(patchify_nchw(ctx, clat, p)?);
        }
        let ctx_refs: Vec<&Tensor> = ctx_toks.iter().collect();
        let precomp = self.precompute_text(ctx, encoder_bundles)?;
        let img_rope = build_fibo2_image_rope(ctx, &self.config, img_rows, img_cols, &ctx_grids)?;
        let joint_rope = build_fibo2_joint_rope(
            ctx,
            &self.config,
            precomp.num_gist_tokens,
            img_rows,
            img_cols,
            &ctx_grids,
        )?;

        let vel_tok = self.forward_tokens(
            ctx,
            &img_tok,
            &ctx_refs,
            timesteps,
            &precomp,
            &img_rope,
            &joint_rope,
            0,
            1,
        )?;
        unpatchify_to_nchw(ctx, &vel_tok, self.config.in_channels, img_rows, img_cols, p)
    }
}
