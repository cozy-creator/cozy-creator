//! `Ideogram46Transformer` (`strassen::v1::nn`, `#![forbid(unsafe_code)]`).
//!
//! Architecture (9.282B params; 529 canonical Diffusers split tensors or 461 Comfy fused tensors):
//! - **Pinned shared group (19 tensors):**
//!   - `input_proj` (`128 -> 4608`, bias), `ref_latent_proj` (`512 -> 4608`, bias),
//!   - `llm_cond_norm` (`RMSNorm(53248, eps=1e-6)`) + `llm_cond_proj` (`53248 -> 4608`, bias),
//!   - `t_embedding` (`mlp_in 4608 -> 4608`, `mlp_out 4608 -> 4608`, sin-first sinusoidal with
//!     denominator `half - 1` and `1e4` input scaling),
//!   - `adaln_proj` (`4608 -> 512`, bias),
//!   - `embed_image_indicator` (`[2, 4608]`), `reference_latent_indicator` (`[2, 4608]`),
//!   - `final_layer` (`LayerNorm(4608, no_affine, eps=1e-6)`, double-SiLU `adaln_modulation`,
//!     `linear 4608 -> 128`).
//! - **34 streamed `layers.{0..33}` blocks (15 tensors/block split, 13 tensors/block fused):**
//!   - `adaln_modulation` (`512 -> 4 * 4608`, bias) -> `(scale_msa, gate_msa, scale_mlp, gate_mlp)`
//!     with `1 + scale`, **`tanh(gate)`** (`GateMode::Tanh`, no shift!).
//!   - Sandwich RMSNorm (`attention_norm1`/`attention_norm2`, `ffn_norm1`/`ffn_norm2`, `eps=1e-5`).
//!   - Multi-head attention (`18` heads × `256` dim, per-head Q/K RMSNorm `eps=1e-5`,
//!     FP64-computed interleaved 3D MRoPE with `RopeLayout::SplitHalf` and `IMAGE_POSITION_OFFSET = 65536`).
//!   - SwiGLU MLP (`w1, w3: 4608 -> 12288`, `w2: 12288 -> 4608`, no bias).

use strassen::ctx::StepCtx;
use strassen::graph::{StepGraph, geometry_hash};
use strassen::nn::{
    self, Attention, AttnSpec, GateMode, LayerNorm, Linear, RMSNorm, RopeLayout, RopeTable,
};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightTensor};
use strassen::{Error, Result};
use strassen_components::rope::persist_tensor;

use crate::config::{IDEOGRAM46_IMAGE_POSITION_OFFSET, Ideogram46Config};

/// Compute sin-first sinusoidal timestep embedding in FP32 matching `modeling_ideogram4_6.py:221-232`.
///
/// NOTE: Unlike `sinusoidal_timestep_embedding_f32` (which uses cos-first and denominator `half`),
/// Ideogram 4.6 uses **sin-first** `[sin, cos]` and denominator **`half - 1`** (`ln(1e4) / (half - 1)`),
/// with `t` scaled by `1e4` for `input_range = (0.0, 1.0)`.
pub fn ideogram46_sinusoidal_embedding_f32(t_unit: &[f32], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut freqs = vec![0.0_f64; half];
    if half > 1 {
        let step = (10_000.0_f64).ln() / ((half - 1) as f64);
        for (k, slot) in freqs.iter_mut().enumerate() {
            *slot = (-(k as f64) * step).exp();
        }
    } else if half == 1 {
        freqs[0] = 1.0;
    }

    let mut out = vec![0.0_f32; t_unit.len() * dim];
    for (b, &t) in t_unit.iter().enumerate() {
        let scaled = 1e4_f64 * f64::from(t);
        let row = b * dim;
        for (k, &f) in freqs.iter().enumerate() {
            let angle = scaled * f;
            out[row + k] = (angle.sin()) as f32;
            out[row + half + k] = (angle.cos()) as f32;
        }
    }
    out
}

/// Build `(t, h, w)` position IDs for reference image grids anchored at `start_position = num_text`,
/// matching `pipeline_ideogram4_6.py::_reference_position_ids`.
///
/// Reproduces Qwen-VL mRoPE over `[vision_start, image_tokens] * num_refs` and translates so the
/// minimum coordinate lands on `start_position`.
pub fn ideogram46_reference_position_ids(
    ref_grids: &[(usize, usize)],
    start_position: i64,
) -> Vec<[i64; 3]> {
    if ref_grids.is_empty() {
        return Vec::new();
    }
    let total: usize = ref_grids.iter().map(|&(gh, gw)| gh * gw).sum();
    let mut positions = Vec::with_capacity(total);
    let mut next_start: i64 = 0;
    let mut min_coord = i64::MAX;

    for &(grid_h, grid_w) in ref_grids {
        let offset = next_start + 1;
        for r in 0..grid_h {
            for c in 0..grid_w {
                let p = [offset, (r as i64) + offset, (c as i64) + offset];
                min_coord = min_coord.min(p[0]).min(p[1]).min(p[2]);
                positions.push(p);
            }
        }
        next_start = offset + (grid_h.max(grid_w) as i64);
    }

    let shift = start_position - min_coord;
    for p in &mut positions {
        p[0] += shift;
        p[1] += shift;
        p[2] += shift;
    }
    positions
}

/// Build `(t, h, w)` position IDs for output image tokens (`grid_h x grid_w` row-major),
/// offset by `IDEOGRAM46_IMAGE_POSITION_OFFSET = 65536`.
pub fn ideogram46_output_position_ids(grid_h: usize, grid_w: usize) -> Vec<[i64; 3]> {
    let mut out = Vec::with_capacity(grid_h * grid_w);
    let off = IDEOGRAM46_IMAGE_POSITION_OFFSET;
    for r in 0..grid_h {
        for c in 0..grid_w {
            out.push([off, (r as i64) + off, (c as i64) + off]);
        }
    }
    out
}

/// Build the full single-stream `(t, h, w)` position ID sequence for
/// `[text (num_text) | ref_1..ref_k | output_image (grid_h * grid_w)]`.
pub fn ideogram46_sequence_position_ids(
    num_text: usize,
    ref_grids: &[(usize, usize)],
    grid_h: usize,
    grid_w: usize,
) -> Vec<[i64; 3]> {
    let ref_pos = ideogram46_reference_position_ids(ref_grids, num_text as i64);
    let img_pos = ideogram46_output_position_ids(grid_h, grid_w);
    let mut pos = Vec::with_capacity(num_text + ref_pos.len() + img_pos.len());
    for i in 0..num_text {
        let ii = i as i64;
        pos.push([ii, ii, ii]);
    }
    pos.extend(ref_pos);
    pos.extend(img_pos);
    pos
}

/// Compute exact FP64 interleaved 3D MRoPE `(cos, sin)` tables (`[seq_len, head_dim / 2]` FP32),
/// matching `modeling_ideogram4_6.py::Ideogram4_6MRoPE`.
///
/// Computed strictly in **FP64** (never BF16!) because output image positions start at `65536`:
/// - `inv_freq[i] = 1.0 / rope_theta.powf((2 * i) / head_dim)` for `i in 0..half`
/// - `freqs[0..half] = pos_t * inv_freq[0..half]`
/// - H-axis overwrites `idx = 1 + 3*k` for `k in 0..mrope_section[1]` (indices `1, 4, ..., 58`)
/// - W-axis overwrites `idx = 2 + 3*k` for `k in 0..mrope_section[2]` (indices `2, 5, ..., 59`)
/// - T-axis keeps `0, 3, ..., 57` AND `60..half`.
pub fn ideogram46_compute_mrope_cos_sin(
    positions: &[[i64; 3]],
    head_dim: usize,
    rope_theta: f64,
    mrope_section: [usize; 3],
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0_f64 / rope_theta.powf(((2 * i) as f64) / (head_dim as f64)))
        .collect();

    let seq_len = positions.len();
    let mut cos = vec![0.0_f32; seq_len * half];
    let mut sin = vec![0.0_f32; seq_len * half];

    for (s, &[pt, ph, pw]) in positions.iter().enumerate() {
        let base = s * half;
        let pt_f = pt as f64;
        let ph_f = ph as f64;
        let pw_f = pw as f64;

        // Default all slots to T-axis.
        let mut angles = vec![0.0_f64; half];
        for i in 0..half {
            angles[i] = pt_f * inv_freq[i];
        }
        // Interleave H-axis at 1, 4, 7, ..., 1 + 3*(section[1]-1).
        for k in 0..mrope_section[1] {
            let idx = 1 + 3 * k;
            if idx < half {
                angles[idx] = ph_f * inv_freq[idx];
            }
        }
        // Interleave W-axis at 2, 5, 8, ..., 2 + 3*(section[2]-1).
        for k in 0..mrope_section[2] {
            let idx = 2 + 3 * k;
            if idx < half {
                angles[idx] = pw_f * inv_freq[idx];
            }
        }
        for i in 0..half {
            cos[base + i] = angles[i].cos() as f32;
            sin[base + i] = angles[i].sin() as f32;
        }
    }
    (cos, sin)
}

/// Build an on-device FP32 [`RopeTable`] (`RopeLayout::SplitHalf`) for Ideogram 4.6's 3D MRoPE.
pub fn build_ideogram46_mrope(
    ctx: &StepCtx,
    cfg: &Ideogram46Config,
    positions: &[[i64; 3]],
) -> Result<RopeTable> {
    let head_dim = cfg.head_dim();
    let half = head_dim / 2;
    let seq_len = positions.len();
    let (cos_host, sin_host) =
        ideogram46_compute_mrope_cos_sin(positions, head_dim, cfg.rope_theta, cfg.mrope_section);
    let cos = ctx.from_host_f32(&cos_host, [seq_len, half])?;
    let sin = ctx.from_host_f32(&sin_host, [seq_len, half])?;
    RopeTable::from_cos_sin(cos, sin, head_dim, RopeLayout::SplitHalf)
}

/// Scalar timestep embedder (`Ideogram4_6EmbedScalar`, `input_range = (0.0, 1.0)`).
#[derive(Debug, Clone)]
pub struct Ideogram46EmbedScalar {
    pub dim: usize,
    pub mlp_in: Linear,
    pub mlp_out: Linear,
}

impl Ideogram46EmbedScalar {
    fn load(loader: &WeightLoader, dim: usize) -> Result<Self> {
        Ok(Self {
            dim,
            mlp_in: loader.linear_bias_no_quant("mlp_in", dim, dim)?,
            mlp_out: loader.linear_bias_no_quant("mlp_out", dim, dim)?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, t_unit: &[f32], dtype: DType) -> Result<Tensor> {
        let emb_f32 = ideogram46_sinusoidal_embedding_f32(t_unit, self.dim);
        let t_freq = match dtype {
            DType::Bf16 => ctx.from_host_f32_as_bf16(&emb_f32, [t_unit.len(), self.dim])?,
            DType::F32 => ctx.from_host_f32(&emb_f32, [t_unit.len(), self.dim])?,
            other => {
                let tmp = ctx.from_host_f32(&emb_f32, [t_unit.len(), self.dim])?;
                nn::to_dtype(ctx, &tmp, other)?
            }
        };
        let h = self.mlp_in.forward(ctx, &t_freq)?;
        let h = nn::silu(ctx, &h)?;
        self.mlp_out.forward(ctx, &h)
    }
}

/// QKV projection supporting both Diffusers split (`to_q/to_k/to_v`) and Comfy fused (`qkv`).
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Ideogram46QkvProj {
    Split {
        to_q: Linear,
        to_k: Linear,
        to_v: Linear,
    },
    Fused {
        qkv: Linear,
    },
}

/// Multi-head self-attention with per-head Q/K RMSNorm (`eps = 1e-5`) and SplitHalf 3D MRoPE.
#[derive(Debug, Clone)]
pub struct Ideogram46Attention {
    pub heads: usize,
    pub head_dim: usize,
    pub qkv: Ideogram46QkvProj,
    pub norm_q: RMSNorm,
    pub norm_k: RMSNorm,
    pub out_proj: Linear,
}

impl Ideogram46Attention {
    fn load(loader: &WeightLoader, cfg: &Ideogram46Config) -> Result<Self> {
        let d = cfg.emb_dim;
        let hd = cfg.head_dim();
        let (qkv, out_proj) = if cfg.fused_qkv {
            (
                Ideogram46QkvProj::Fused {
                    qkv: loader.linear("qkv", d, 3 * d)?,
                },
                loader.linear("o", d, d)?,
            )
        } else {
            (
                Ideogram46QkvProj::Split {
                    to_q: loader.linear("to_q", d, d)?,
                    to_k: loader.linear("to_k", d, d)?,
                    to_v: loader.linear("to_v", d, d)?,
                },
                loader.pp("to_out").linear("0", d, d)?,
            )
        };
        Ok(Self {
            heads: cfg.num_heads,
            head_dim: hd,
            qkv,
            norm_q: loader.rms_norm("norm_q", hd, cfg.norm_eps)?,
            norm_k: loader.rms_norm("norm_k", hd, cfg.norm_eps)?,
            out_proj,
        })
    }

    pub fn forward(
        &self,
        ctx: &StepCtx,
        hidden: &Tensor,
        rope: &RopeTable,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> Result<Tensor> {
        let (b, seq, d) = (hidden.dim(0)?, hidden.dim(1)?, hidden.dim(2)?);
        let (q, k, v) = match &self.qkv {
            Ideogram46QkvProj::Split { to_q, to_k, to_v } => {
                let prep = Linear::prepare_int8_input(ctx, hidden, &[to_q, to_k, to_v])?;
                let mut q = to_q
                    .forward_prepared(ctx, &prep)?
                    .view([b, seq, self.heads, self.head_dim])?;
                let mut k = to_k
                    .forward_prepared(ctx, &prep)?
                    .view([b, seq, self.heads, self.head_dim])?;
                let v = to_v
                    .forward_prepared(ctx, &prep)?
                    .view([b, seq, self.heads, self.head_dim])?;
                rope.apply_qk_in_place(
                    ctx,
                    &mut q,
                    &mut k,
                    Some(&self.norm_q),
                    Some(&self.norm_k),
                )?;
                (q, k, v)
            }
            Ideogram46QkvProj::Fused { qkv } => {
                // Row order [q; k; v] matching `qkv.view(B, L, 3, H, D).unbind(dim=2)`:
                // single-launch fused QKV split + QK-RMSNorm + SplitHalf 3D MRoPE (`cr-369`).
                let fused = qkv.forward(ctx, hidden)?;
                rope.split_qkv_norm_rope(
                    ctx,
                    &fused,
                    self.heads,
                    self.heads,
                    self.head_dim,
                    Some(&self.norm_q),
                    Some(&self.norm_k),
                )?
            }
        };

        let spec = AttnSpec::new()
            .with_layer(layer_idx)
            .with_step(step_idx)
            .with_total_steps(total_steps);
        let attn_out = Attention::new(self.heads, self.head_dim)
            .forward(ctx, &q, &k, &v, spec)?
            .view([b, seq, d])?;
        self.out_proj.forward(ctx, &attn_out)
    }
}

/// SwiGLU MLP (`w2(silu(w1(x)) * w3(x))`, no bias).
#[derive(Debug, Clone)]
pub struct Ideogram46Mlp {
    pub w1: Linear,
    pub w2: Linear,
    pub w3: Linear,
}

impl Ideogram46Mlp {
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

/// One streamed `Ideogram4_6TransformerBlock` with `tanh` gates and sandwich RMSNorm.
#[derive(Debug, Clone)]
pub struct Ideogram46TransformerBlock {
    pub attention: Ideogram46Attention,
    pub feed_forward: Ideogram46Mlp,
    pub attention_norm1: RMSNorm,
    pub ffn_norm1: RMSNorm,
    pub attention_norm2: RMSNorm,
    pub ffn_norm2: RMSNorm,
    pub adaln_modulation: Linear,
}

impl Ideogram46TransformerBlock {
    fn load(loader: &WeightLoader, cfg: &Ideogram46Config) -> Result<Self> {
        let d = cfg.emb_dim;
        Ok(Self {
            attention: Ideogram46Attention::load(&loader.pp("attention"), cfg)?,
            feed_forward: Ideogram46Mlp::load(
                &loader.pp("feed_forward"),
                d,
                cfg.intermediate_size,
            )?,
            attention_norm1: loader.rms_norm("attention_norm1", d, cfg.norm_eps)?,
            ffn_norm1: loader.rms_norm("ffn_norm1", d, cfg.norm_eps)?,
            attention_norm2: loader.rms_norm("attention_norm2", d, cfg.norm_eps)?,
            ffn_norm2: loader.rms_norm("ffn_norm2", d, cfg.norm_eps)?,
            adaln_modulation: loader.linear_bias_no_quant(
                "adaln_modulation",
                cfg.adaln_dim,
                4 * d,
            )?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_in_place(
        &self,
        ctx: &StepCtx,
        x: &mut Tensor,
        adaln_input: &Tensor,
        rope: &RopeTable,
        zero_shift: &Tensor,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> Result<()> {
        ctx.scope(|s| {
            let (b, seq, d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
            let mod_raw = self.adaln_modulation.forward(s, adaln_input)?; // [B, 4*D]

            if b == 1 {
                let mod_1d = mod_raw.view([4 * d])?;
                let scale_msa = mod_1d.narrow(0, 0, d)?;
                let gate_msa = mod_1d.narrow(0, d, d)?;
                let scale_mlp = mod_1d.narrow(0, 2 * d, d)?;
                let gate_mlp = mod_1d.narrow(0, 3 * d, d)?;

                // 1. Attention with pre-norm scale + post-norm sandwich, then fused tanh residual
                //    + FFN pre-norm AdaLN (`cr-370`, `GateMode::Tanh`) in a single HBM pass:
                //    x += tanh(gate_msa) * attention_norm2(attn(attention_norm1(x) * (1 + scale_msa)))
                //    ffn_in = ffn_norm1(x) * (1 + scale_mlp)
                let ffn_in = s.scoped_out([b, seq, d], x.dtype(), |a_s, ffn_in_out| {
                    let attn_post = a_s.scoped_out([b, seq, d], x.dtype(), |in_s, post_out| {
                        let attn_in = self
                            .attention_norm1
                            .forward_adaln(in_s, x, zero_shift, &scale_msa)?;
                        let attn_out = self.attention.forward(
                            in_s,
                            &attn_in,
                            rope,
                            layer_idx,
                            step_idx,
                            total_steps,
                        )?;
                        self.attention_norm2.forward_into(in_s, &attn_out, post_out)
                    })?;
                    self.ffn_norm1.forward_residual_adaln_into(
                        a_s,
                        x,
                        &attn_post,
                        Some(&gate_msa),
                        GateMode::Tanh,
                        None,
                        Some(&scale_mlp),
                        ffn_in_out,
                    )
                })?;

                // 2. SwiGLU FFN with post-norm sandwich + tanh gate:
                //    x += tanh(gate_mlp) * ffn_norm2(ffn(ffn_in))
                let ffn_out = self.feed_forward.forward(s, &ffn_in)?;
                let ffn_post = self.ffn_norm2.forward(s, &ffn_out)?;
                nn::gate_residual_in_place_with_mode(
                    s,
                    x,
                    &ffn_post,
                    Some(&gate_mlp),
                    GateMode::Tanh,
                )?;
                return Ok(());
            }

            // General multi-batch fallback (`b > 1`) with fused tanh residual + `ffn_norm1`.
            let ffn_in = s.scoped_out([b, seq, d], x.dtype(), |a_s, ffn_in_out| {
                let attn_post = a_s.scoped_out([b, seq, d], x.dtype(), |in_s, post_out| {
                    let attn_in = in_s.alloc([b, seq, d], x.dtype())?;
                    for bi in 0..b {
                        let xb = x.narrow(0, bi, 1)?;
                        let mb = mod_raw.narrow(0, bi, 1)?.view([4 * d])?;
                        let scale_msa = mb.narrow(0, 0, d)?;
                        let mut ob = attn_in.narrow(0, bi, 1)?;
                        self.attention_norm1.forward_adaln_into(
                            in_s,
                            &xb,
                            zero_shift,
                            &scale_msa,
                            &mut ob,
                        )?;
                    }
                    let attn_out = self.attention.forward(
                        in_s,
                        &attn_in,
                        rope,
                        layer_idx,
                        step_idx,
                        total_steps,
                    )?;
                    self.attention_norm2.forward_into(in_s, &attn_out, post_out)
                })?;
                for bi in 0..b {
                    let mut xb = x.narrow(0, bi, 1)?;
                    let ab = attn_post.narrow(0, bi, 1)?;
                    let mb = mod_raw.narrow(0, bi, 1)?.view([4 * d])?;
                    let gate_msa = mb.narrow(0, d, d)?;
                    let scale_mlp = mb.narrow(0, 2 * d, d)?;
                    let mut ob = ffn_in_out.narrow(0, bi, 1)?;
                    self.ffn_norm1.forward_residual_adaln_into(
                        a_s,
                        &mut xb,
                        &ab,
                        Some(&gate_msa),
                        GateMode::Tanh,
                        None,
                        Some(&scale_mlp),
                        &mut ob,
                    )?;
                }
                Ok(())
            })?;
            let ffn_out = self.feed_forward.forward(s, &ffn_in)?;
            let ffn_post = self.ffn_norm2.forward(s, &ffn_out)?;
            for bi in 0..b {
                let mut xb = x.narrow(0, bi, 1)?;
                let fb = ffn_post.narrow(0, bi, 1)?;
                let mb = mod_raw.narrow(0, bi, 1)?.view([4 * d])?;
                let gate_mlp = mb.narrow(0, 3 * d, d)?;
                nn::gate_residual_in_place_with_mode(
                    s,
                    &mut xb,
                    &fb,
                    Some(&gate_mlp),
                    GateMode::Tanh,
                )?;
            }
            Ok(())
        })
    }
}

/// Final projection with **double `silu`** (`modeling_ideogram4_6.py:256-266, 381, 405`):
/// `scale = 1 + final_layer.adaln_modulation(silu(adaln_input))` (where `adaln_input` already
/// had `silu(adaln_proj(t_cond))`), followed by `linear(LayerNorm(no_affine, 1e-6)(x) * scale)`.
#[derive(Debug, Clone)]
pub struct Ideogram46FinalLayer {
    pub norm_final: LayerNorm,
    pub adaln_modulation: Linear,
    pub linear: Linear,
}

impl Ideogram46FinalLayer {
    fn load(loader: &WeightLoader, cfg: &Ideogram46Config) -> Result<Self> {
        Ok(Self {
            norm_final: LayerNorm::no_affine(cfg.emb_dim, cfg.final_norm_eps),
            adaln_modulation: loader.linear_bias_no_quant(
                "adaln_modulation",
                cfg.adaln_dim,
                cfg.emb_dim,
            )?,
            linear: loader.linear_bias_no_quant("linear", cfg.emb_dim, cfg.in_channels)?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, h_image: &Tensor, adaln_input: &Tensor) -> Result<Tensor> {
        // Double SiLU: `adaln_input` already received `silu(adaln_proj(t_cond))`, and
        // `Ideogram4_6FinalLayer.forward` applies `F.silu(c)` a second time.
        let c_silu = nn::silu(ctx, adaln_input)?;
        let scale = self.adaln_modulation.forward(ctx, &c_silu)?;
        let b = h_image.dim(0)?;
        let normed = if b == 1 {
            let scale_1d = scale.view([scale.dim(-1)?])?;
            self.norm_final
                .forward_adaln_opt(ctx, h_image, None, &scale_1d)?
        } else {
            let seq = h_image.dim(1)?;
            let d = h_image.dim(2)?;
            let out = ctx.alloc([b, seq, d], h_image.dtype())?;
            for bi in 0..b {
                let xb = h_image.narrow(0, bi, 1)?;
                let sb = scale.narrow(0, bi, 1)?.view([d])?;
                let nb = self.norm_final.forward_adaln_opt(ctx, &xb, None, &sb)?;
                let mut ob = out.narrow(0, bi, 1)?;
                nn::copy_into(ctx, &nb, &mut ob)?;
            }
            out
        };
        self.linear.forward(ctx, &normed)
    }
}

/// Pinned shared modules (19 tensors): input projections, indicator embeddings, timestep MLP,
/// AdaLN projection, and `final_layer`.
pub struct Ideogram46Pinned {
    pub input_proj: Linear,
    pub ref_latent_proj: Linear,
    pub llm_cond_norm: RMSNorm,
    pub llm_cond_proj: Linear,
    pub t_embedding: Ideogram46EmbedScalar,
    pub adaln_proj: Linear,
    pub embed_image_indicator: WeightTensor,
    pub reference_latent_indicator: WeightTensor,
    pub final_layer: Ideogram46FinalLayer,
}

/// Precomputed timestep-independent conditioning tokens (`[B, cond_len, emb_dim]`) with
/// per-modality indicator embeddings already added, so the 245M-param `llm_cond_proj` and
/// `ref_latent_proj` execute ONCE per prompt instead of 12× during denoising.
pub struct Ideogram46PrecomputedCond {
    /// Persistent `[B, num_text + num_ref, emb_dim]` projected & indicator-tagged tokens.
    pub cond_tokens: Tensor,
    /// Number of text tokens (`num_text`).
    pub num_text_tokens: usize,
    /// Number of reference image tokens (`num_ref`).
    pub num_ref_tokens: usize,
}

impl Ideogram46PrecomputedCond {
    #[inline]
    pub fn cond_len(&self) -> usize {
        self.num_text_tokens + self.num_ref_tokens
    }
}

/// Helper: copy row `idx` (`0` or `1`) of a `[2, D]` indicator embedding into a freshly
/// allocated scratch `[D]` tensor in `target_dtype` (never aliasing the weight storage!).
fn indicator_row_scratch(
    ctx: &StepCtx,
    emb: &WeightTensor,
    row_idx: usize,
    target_dtype: DType,
) -> Result<Tensor> {
    let t = emb.as_tensor();
    let d = t.dim(1)?;
    let row = t.narrow(0, row_idx, 1)?.view([d])?;
    let mut fresh = ctx.alloc([d], t.dtype())?;
    nn::copy_into(ctx, &row, &mut fresh)?;
    if fresh.dtype() == target_dtype {
        Ok(fresh)
    } else {
        nn::to_dtype(ctx, &fresh, target_dtype)
    }
}

/// Helper: add `embed_image_indicator[img_idx] + reference_latent_indicator[ref_idx]` to every
/// token in `h` (`[B, S, D]`) using `nn::affine_modulate` (100% CUDA-Graph-safe, zero host sync).
fn add_indicator_pair(
    ctx: &StepCtx,
    h: &Tensor,
    img_ind: &WeightTensor,
    img_row: usize,
    ref_ind: &WeightTensor,
    ref_row: usize,
    zero_shift: &Tensor,
) -> Result<Tensor> {
    let dtype = h.dtype();
    let mut sum = indicator_row_scratch(ctx, img_ind, img_row, dtype)?;
    let r = indicator_row_scratch(ctx, ref_ind, ref_row, dtype)?;
    nn::add_in_place(ctx, &mut sum, &r)?;
    nn::affine_modulate(ctx, h, &sum, zero_shift)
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

/// Complete Ideogram 4.6 dev transformer (`529` split or `461` fused tensors).
pub struct Ideogram46Transformer {
    pub config: Ideogram46Config,
    pub pinned: PinnedModule<Ideogram46Pinned>,
    pub layers: StreamedBlocks<Ideogram46TransformerBlock>,
    pub dominant_lane: strassen::QuantLane,
}

impl Ideogram46Transformer {
    /// Load (or dry-run manifest) all Ideogram 4.6 transformer tensors via [`WeightLoader`].
    pub fn load(config: &Ideogram46Config, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let pinned = loader.pinned_group("pinned_shared", |g| {
            Ok(Ideogram46Pinned {
                input_proj: g.linear_bias_no_quant(
                    "input_proj",
                    config.in_channels,
                    config.emb_dim,
                )?,
                ref_latent_proj: g.linear_bias_no_quant(
                    "ref_latent_proj",
                    config.ref_in_channels,
                    config.emb_dim,
                )?,
                llm_cond_norm: g.rms_norm(
                    "llm_cond_norm",
                    config.llm_features_dim,
                    config.llm_norm_eps,
                )?,
                llm_cond_proj: g.linear_bias(
                    "llm_cond_proj",
                    config.llm_features_dim,
                    config.emb_dim,
                )?,
                t_embedding: Ideogram46EmbedScalar::load(&g.pp("t_embedding"), config.emb_dim)?,
                adaln_proj: g.linear_bias_no_quant(
                    "adaln_proj",
                    config.emb_dim,
                    config.adaln_dim,
                )?,
                embed_image_indicator: g.tensor("embed_image_indicator.weight", [2, config.emb_dim])?,
                reference_latent_indicator: g
                    .tensor("reference_latent_indicator.weight", [2, config.emb_dim])?,
                final_layer: Ideogram46FinalLayer::load(&g.pp("final_layer"), config)?,
            })
        })?;

        let layers = loader.streamed_blocks(
            config.num_layers,
            |i| format!("layers.{i}"),
            |i, g| Ideogram46TransformerBlock::load(&g.pp(format!("layers.{i}")), config),
        )?;

        Ok(Self {
            config: config.clone(),
            pinned,
            layers,
            dominant_lane: loader.dominant_lane(),
        })
    }

    /// Suspend VMM streaming plans before yielding at a `StepYieldGate` boundary.
    pub fn suspend_vmm_plans(&mut self) {
        self.layers.deactivate_plan();
    }

    /// Resume VMM streaming plans after returning from a `StepYieldGate` pause.
    pub fn resume_vmm_plans(
        &mut self,
        loras: &std::sync::Arc<strassen::adapter::LoraSet>,
        allow_plan_activate: bool,
    ) -> Result<()> {
        self.layers.resume_plan(loras, allow_plan_activate)
    }

    /// Compute timestep-independent conditioning tokens (`[text | refs]` projected into `emb_dim`
    /// with indicator embeddings added) in scratch memory (zero persistent allocation).
    pub fn precompute_conditioning_scratch(
        &self,
        ctx: &StepCtx,
        llm_features: &Tensor,
        ref_latents: Option<&Tensor>,
        zero_shift: &Tensor,
    ) -> Result<(Tensor, usize, usize)> {
        let num_text = llm_features.dim(1)?;
        let num_ref = match ref_latents {
            Some(r) => r.dim(1)?,
            None => 0,
        };
        if num_text == 0 && num_ref == 0 {
            return Err(Error::Config(
                "Ideogram46Transformer requires at least one text or reference token".into(),
            ));
        }

        let cond_scratch = self.pinned.with_pinned(ctx, |p| {
            let txt_part = if num_text > 0 {
                let normed = p.llm_cond_norm.forward(ctx, llm_features)?;
                let proj = p.llm_cond_proj.forward(ctx, &normed)?;
                // Text tokens: indicator == 3 -> embed_image[0] + ref_latent[0].
                Some(add_indicator_pair(
                    ctx,
                    &proj,
                    &p.embed_image_indicator,
                    0,
                    &p.reference_latent_indicator,
                    0,
                    zero_shift,
                )?)
            } else {
                None
            };

            let ref_part = if let Some(ref_t) = ref_latents.filter(|_| num_ref > 0) {
                let proj = p.ref_latent_proj.forward(ctx, ref_t)?;
                // Reference tokens: indicator == 5 -> embed_image[0] + ref_latent[1].
                Some(add_indicator_pair(
                    ctx,
                    &proj,
                    &p.embed_image_indicator,
                    0,
                    &p.reference_latent_indicator,
                    1,
                    zero_shift,
                )?)
            } else {
                None
            };

            match (txt_part, ref_part) {
                (Some(t), Some(r)) => nn::cat(ctx, &[&t, &r], 1),
                (Some(t), None) => Ok(t),
                (None, Some(r)) => Ok(r),
                (None, None) => unreachable!("checked num_text > 0 || num_ref > 0"),
            }
        })?;
        Ok((cond_scratch, num_text, num_ref))
    }

    /// Precompute timestep-independent conditioning tokens (`[text | refs]` projected into
    /// `emb_dim` with indicator embeddings added) ONCE per prompt into persistent storage.
    pub fn precompute_conditioning(
        &self,
        ctx: &StepCtx,
        llm_features: &Tensor,
        ref_latents: Option<&Tensor>,
        zero_shift: &Tensor,
    ) -> Result<Ideogram46PrecomputedCond> {
        let (cond_scratch, num_text, num_ref) =
            self.precompute_conditioning_scratch(ctx, llm_features, ref_latents, zero_shift)?;
        let cond_tokens = persist_tensor(ctx, &cond_scratch)?;
        Ok(Ideogram46PrecomputedCond {
            cond_tokens,
            num_text_tokens: num_text,
            num_ref_tokens: num_ref,
        })
    }

    /// Precompute the static output-image indicator vector
    /// `embed_image_indicator[1] + reference_latent_indicator[0]` (`[emb_dim]`) ONCE into
    /// persistent storage so every denoising step skips 2 indicator copies + 1 vector add.
    pub fn precompute_output_image_indicator(
        &self,
        ctx: &StepCtx,
        dtype: DType,
    ) -> Result<Tensor> {
        ctx.scope(|s| {
            let sum = self.pinned.with_pinned(s, |p| {
                let mut sum = indicator_row_scratch(s, &p.embed_image_indicator, 1, dtype)?;
                let r = indicator_row_scratch(s, &p.reference_latent_indicator, 0, dtype)?;
                nn::add_in_place(s, &mut sum, &r)?;
                Ok(sum)
            })?;
            persist_tensor(s, &sum)
        })
    }

    /// Precompute `adaln_input = silu(adaln_proj(t_embedding(t)))` for ALL denoising timesteps in
    /// one batched H2D upload + GEMM pass (`[timesteps.len(), adaln_dim]`), eliminating per-step
    /// synchronous `from_host_f32_as_bf16` pipeline bubbles during the denoising loop.
    pub fn precompute_adaln_inputs(
        &self,
        ctx: &StepCtx,
        timesteps: &[f32],
        dtype: DType,
    ) -> Result<Tensor> {
        if timesteps.is_empty() {
            return Err(Error::Config(
                "Ideogram46Transformer::precompute_adaln_inputs requires at least one timestep"
                    .into(),
            ));
        }
        ctx.scope(|s| {
            let adaln_all = self.pinned.with_pinned(s, |p| {
                let t_cond = p.t_embedding.forward(s, timesteps, dtype)?;
                let adaln_raw = p.adaln_proj.forward(s, &t_cond)?;
                nn::silu(s, &adaln_raw)
            })?;
            persist_tensor(s, &adaln_all)
        })
    }

    /// Compute the `StepGraph` geometry hash covering scratch arena identity, batch, sequence
    /// lengths, hidden width, active `LoraSet`, and active `AttentionPolicy`.
    pub fn compute_geometry_hash(
        &self,
        ctx: &StepCtx,
        batch: usize,
        cond_len: usize,
        num_image_tokens: usize,
    ) -> u64 {
        let arena_id = ctx.scratch().arena_id();
        geometry_hash(&[
            (arena_id & 0xffff_ffff) as usize,
            (arena_id >> 32) as usize,
            batch,
            cond_len,
            num_image_tokens,
            self.config.emb_dim,
            usize::from(self.config.fused_qkv),
            ctx.loras().len(),
            ctx.loras().fingerprint() as usize,
            attn_policy_fingerprint(ctx),
        ])
    }

    /// Execute one denoising step with precomputed conditioning tokens, precomputed fixed-VA
    /// `adaln_input` (`[B, adaln_dim]`), and precomputed output-image indicator (`[emb_dim]`),
    /// writing the velocity prediction directly into `v_out` with zero host-to-device syncs.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_precomputed_adaln_into(
        &mut self,
        ctx: &mut StepCtx,
        image_tokens: &Tensor,
        cond: &Ideogram46PrecomputedCond,
        adaln_input: &Tensor,
        img_indicator: &Tensor,
        rope: &RopeTable,
        zero_shift: &Tensor,
        step_idx: usize,
        total_steps: usize,
        graph: Option<&mut StepGraph>,
        v_out: &mut Tensor,
    ) -> Result<()> {
        let b = image_tokens.dim(0)?;
        let num_image_tokens = image_tokens.dim(1)?;
        let dtype = image_tokens.dtype();
        let expected_adaln = [b, self.config.adaln_dim];
        if adaln_input.shape() != expected_adaln || adaln_input.dtype() != dtype {
            return Err(Error::Config(format!(
                "Ideogram46 adaln_input shape {:?} ({}) != expected {expected_adaln:?} ({dtype})",
                adaln_input.shape(),
                adaln_input.dtype()
            )));
        }
        let expected_out = [b, num_image_tokens, self.config.in_channels];
        if v_out.shape() != expected_out || v_out.dtype() != dtype {
            return Err(Error::Config(format!(
                "Ideogram46 v_out shape {:?} ({}) != expected {expected_out:?} ({dtype})",
                v_out.shape(),
                v_out.dtype()
            )));
        }
        let cond_len = cond.cond_len();
        let total_seq = cond_len + num_image_tokens;
        if rope.seq_len() != total_seq {
            return Err(Error::Config(format!(
                "Ideogram46 MRoPE seq_len ({}) != cond_len ({cond_len}) + num_image_tokens ({num_image_tokens})",
                rope.seq_len()
            )));
        }

        let base_geom_hash = self.compute_geometry_hash(ctx, b, cond_len, num_image_tokens);
        // Mix persistent RoPE, AdaLN, and zero_shift tensor VA fingerprints so a warm StepGraph
        // can never replay freed GPU pointers across invocations.
        let r_cos = rope.cos().storage_va_fingerprint();
        let r_sin = rope.sin().storage_va_fingerprint();
        let adaln_fp = adaln_input.storage_va_fingerprint();
        let zero_fp = zero_shift.storage_va_fingerprint();
        let geom_hash = geometry_hash(&[
            (base_geom_hash & 0xffff_ffff) as usize,
            (base_geom_hash >> 32) as usize,
            (r_cos & 0xffff_ffff) as usize,
            (r_cos >> 32) as usize,
            (r_sin & 0xffff_ffff) as usize,
            (r_sin >> 32) as usize,
            (adaln_fp & 0xffff_ffff) as usize,
            (adaln_fp >> 32) as usize,
            (zero_fp & 0xffff_ffff) as usize,
            (zero_fp >> 32) as usize,
        ]);

        // 1. Pinned prologue (outside StepGraph capture): project image noise tokens, add
        //    precomputed output-image indicator embeddings, and concat `[cond_tokens | img_tokens]`.
        let mut h = self.pinned.with_pinned(ctx, |p| {
            let img_proj = p.input_proj.forward(ctx, image_tokens)?;
            let img_tagged = nn::affine_modulate(ctx, &img_proj, img_indicator, zero_shift)?;
            nn::cat(ctx, &[&cond.cond_tokens, &img_tagged], 1)
        })?;

        // 2. Streamed 34 DiT blocks (with optional CUDA StepGraph capture/replay).
        self.layers
            .for_each_with_geometry(ctx, geom_hash, graph, |s, layer_idx, block| {
                block.forward_in_place(
                    s,
                    &mut h,
                    adaln_input,
                    rope,
                    zero_shift,
                    layer_idx,
                    step_idx,
                    total_steps,
                )
            })?;

        // 3. Pinned epilogue: slice output image tokens `[cond_len..]` and run `FinalLayer`
        //    (double-SiLU AdaLN + non-affine LayerNorm + linear).
        let out_v = self.pinned.with_pinned(ctx, |p| {
            let h_img = nn::contiguous(ctx, &h.narrow(1, cond_len, num_image_tokens)?)?;
            p.final_layer.forward(ctx, &h_img, adaln_input)
        })?;
        nn::copy_into(ctx, &out_v, v_out)?;
        Ok(())
    }

    /// Execute one denoising step with precomputed conditioning tokens, writing the output-image
    /// velocity prediction (`[B, num_image_tokens, in_channels]`) directly into `v_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_precomputed_into(
        &mut self,
        ctx: &mut StepCtx,
        image_tokens: &Tensor,
        cond: &Ideogram46PrecomputedCond,
        timesteps: &[f32],
        rope: &RopeTable,
        zero_shift: &Tensor,
        step_idx: usize,
        total_steps: usize,
        graph: Option<&mut StepGraph>,
        v_out: &mut Tensor,
    ) -> Result<()> {
        let b = image_tokens.dim(0)?;
        let dtype = image_tokens.dtype();
        if timesteps.len() != b {
            return Err(Error::Config(format!(
                "timesteps length ({}) != batch size ({b})",
                timesteps.len()
            )));
        }
        let (adaln_input, img_indicator) = self.pinned.with_pinned(ctx, |p| {
            let t_cond = p.t_embedding.forward(ctx, timesteps, dtype)?;
            let adaln_raw = p.adaln_proj.forward(ctx, &t_cond)?;
            let adaln_input = nn::silu(ctx, &adaln_raw)?;
            let mut sum = indicator_row_scratch(ctx, &p.embed_image_indicator, 1, dtype)?;
            let r = indicator_row_scratch(ctx, &p.reference_latent_indicator, 0, dtype)?;
            nn::add_in_place(ctx, &mut sum, &r)?;
            Ok((adaln_input, sum))
        })?;
        self.forward_with_precomputed_adaln_into(
            ctx,
            image_tokens,
            cond,
            &adaln_input,
            &img_indicator,
            rope,
            zero_shift,
            step_idx,
            total_steps,
            graph,
            v_out,
        )
    }

    /// Convenience single-shot forward pass returning output-image velocities `[B, num_img, in_ch]`
    /// in FP32 (primarily for parity & unit testing).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        ctx: &mut StepCtx,
        llm_features: &Tensor,
        image_tokens: &Tensor,
        ref_latents: Option<&Tensor>,
        timesteps: &[f32],
        rope: &RopeTable,
    ) -> Result<Tensor> {
        let b = image_tokens.dim(0)?;
        let num_img = image_tokens.dim(1)?;
        let dtype = image_tokens.dtype();
        let zero_shift = match dtype {
            DType::Bf16 => {
                ctx.from_host_f32_as_bf16(&vec![0.0_f32; self.config.emb_dim], [self.config.emb_dim])?
            }
            DType::F32 => ctx.from_host_f32(&vec![0.0_f32; self.config.emb_dim], [self.config.emb_dim])?,
            other => {
                let tmp = ctx
                    .from_host_f32(&vec![0.0_f32; self.config.emb_dim], [self.config.emb_dim])?;
                nn::to_dtype(ctx, &tmp, other)?
            }
        };
        let cond = self.precompute_conditioning(ctx, llm_features, ref_latents, &zero_shift)?;
        let mut v_out = ctx.alloc([b, num_img, self.config.in_channels], dtype)?;
        self.forward_with_precomputed_into(
            ctx,
            image_tokens,
            &cond,
            timesteps,
            rope,
            &zero_shift,
            0,
            1,
            None,
            &mut v_out,
        )?;
        nn::to_dtype(ctx, &v_out, DType::F32)
    }

    /// Execute one real values-free Ideogram 4.6 forward step on `Engine::dry_run` (`cr-415`).
    pub fn dry_run_step(
        cfg: &Ideogram46Config,
        ctx: &mut StepCtx,
        geom: &strassen::DenoiseGeometry,
        loader: &WeightLoader,
    ) -> Result<()> {
        let b = geom.batch.max(1) as usize;
        let img_tokens = geom.latent_tokens(crate::config::IDEOGRAM46_PIXEL_STRIDE).max(1);
        let ref_tokens = geom.reference_tokens as usize;
        let txt_tokens = (geom.text_tokens as usize).clamp(1, crate::config::IDEOGRAM46_MAX_TEXT_TOKENS);
        let mut dit = Self::load(cfg, loader)?;
        let llm = ctx.alloc_persistent([b, txt_tokens, cfg.llm_features_dim], DType::Bf16)?;
        let img = ctx.alloc_persistent([b, img_tokens, cfg.in_channels], DType::Bf16)?;
        let ref_lat = if ref_tokens > 0 {
            Some(ctx.alloc_persistent([b, ref_tokens, cfg.ref_in_channels], DType::Bf16)?)
        } else {
            None
        };
        let rope = RopeTable::from_1d(
            ctx,
            txt_tokens + ref_tokens + img_tokens,
            cfg.head_dim(),
            cfg.rope_theta,
            RopeLayout::SplitHalf,
        )?;
        let timesteps = vec![0.5_f32; b];
        let _ = dit.forward(ctx, &llm, &img, ref_lat.as_ref(), &timesteps, &rope)?;
        Ok(())
    }
}
