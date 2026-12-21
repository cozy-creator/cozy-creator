//! Pure model-math implementation of Bria Fibo 2.0 (`BriaFibo2Transformer2DModel`) authored
//! exclusively on `strassen::author::Net`.
//!
//! Architecture (783 canonical tensors = 48 pinned + 2×15 `noise_refiner` + 39×15 normal
//! `layers` + 5×24 sparse cross-injection `layers.{6,14,22,30,38}`):
//! - **Pinned (`pinned_shared`, 48 tensors):** `x_embedder`, `t_embedder` (cos-first sinusoidal
//!   `256 -> 1024 -> 256`), 2-layer `perceiver` (`BriaFibo2PerceiverResampler`, precomputable
//!   once per prompt), and `final_layer` (non-affine `LayerNorm(1e-6)` + SiLU AdaLN + linear).
//! - **2 streamed `noise_refiner.{0..1}` blocks (30 tensors):** Operate on `[image, context]`
//!   before gist concatenation with per-token noisy/clean AdaLN (NO leading SiLU!).
//! - **44 streamed `layers.{0..43}` blocks (705 tensors):** Single-stream `[gist, image, context]`
//!   with contiguous-slice per-token AdaLN (no leading SiLU), pre+post RMSNorm, `tanh(gate)`
//!   residuals, 3D Interleaved RoPE (`theta=256.0`, `axes_dims=[32, 48, 48]` with NTK-by-parts
//!   Pass-2 hires scaling), and 5 sparse gated cross-attention injection blocks (`tanh(cross_attn_gate)`).
//!
//! ZERO platform plumbing: no `StepCtx`, no `StepGraph`, no VRAM math, no `#[cfg(feature = "cuda")]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use strassen::author::{
    AuthorResult, MemoryWeightResolver, Net, Value, WeightMeta, WeightResolver, encode_f32_slice,
};
use strassen::diffusion::{
    SinusoidalTimestepConfig, TrigPrecision, sinusoidal_timestep_embedding_f32,
};
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, OpGraph, OpKind, TensorDesc, WeightEncoding,
};
use strassen::kernels::QuantLane;
use strassen::models::{BlockGroupKind, BlockGroupSpec, ExpectedTensor};
use strassen::{DType, Error, Result};
use strassen_components::hires::ntk_by_parts_scaled_omega;

use crate::config::{FIBO2_ADALN_EMBED_DIM, FIBO2_FINAL_NORM_EPS, Fibo2Config, fibo2_tensor_lane};

/// NTK-by-parts low-frequency ramp lower bound (`alpha`) for Fibo 2.0 2D spatial RoPE scaling.
pub const FIBO2_ROPE_NTK_ALPHA: f64 = 1.0;

/// NTK-by-parts high-frequency ramp upper bound (`beta`) for Fibo 2.0 2D spatial RoPE scaling.
pub const FIBO2_ROPE_NTK_BETA: f64 = 4.0;

/// Additive logit bias applied to padded tail tokens in bucketed cross-injection attention
/// (`exp(-1e9) == 0.0` in exact IEEE 754 FP32/BF16 with zero NaN risk).
pub const FIBO2_TEXT_PAD_LOGIT_BIAS: f32 = -1.0e9_f32;

/// Query tile size for exact-masked FP32 cross-injection attention (keeps per-tile score buffer
/// bounded even at 4 MP hires `16384+` tokens).
const FIBO2_CROSS_ATTN_Q_TILE: usize = 256;

/// Contiguous clean/noisy token span layout along the sequence dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenModLayout {
    /// Every token receives `adaln_noisy` (`noise_refiner` without context images).
    GlobalNoisy,
    /// Single-stream contiguous spans: `[0..prefix_clean)` clean,
    /// `[prefix_clean..prefix_clean + noisy_len)` noisy, `[prefix_clean + noisy_len..)` clean.
    SplitSlices {
        prefix_clean: usize,
        noisy_len: usize,
        suffix_clean: usize,
    },
}

/// Static shape specification for one recorded Fibo 2.0 denoising step graph.
///
/// When `do_cfg == true`, both conditional and unconditional branches execute inside the SAME
/// streamed `layers.{i}` blocks (while `x_embedder` and `noise_refiner.{0..1}` execute ONCE on
/// `[image, context]`), cutting block streaming and modulation traffic in half under CFG.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Fibo2StepSpec {
    pub img_tokens: usize,
    pub ctx_tokens: usize,
    pub cond_gist_tokens: usize,
    pub cond_inj_text_len: usize,
    pub cond_has_inj_bias: bool,
    pub do_cfg: bool,
    pub neg_gist_tokens: usize,
    pub neg_inj_text_len: usize,
    pub neg_has_inj_bias: bool,
}

// ============================================================================
// Pure-Rust Gist Count, 3D Interleaved RoPE (with NTK-by-Parts Scaling),
// Patchify / Unpatchify, and Timestep Sinusoidal Encoding
// ============================================================================

/// Dynamic gist token count from text sequence length (`transformer_bria_fibo2.py::compute_gist_count`).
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

fn compute_fibo2_rope_tables_f32(
    cfg: &Fibo2Config,
    num_gist_tokens: usize,
    img_rows: usize,
    img_cols: usize,
    context_grids: &[(usize, usize)],
    base_grid: Option<(usize, usize)>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    for (ax, &d) in cfg.axes_dims.iter().enumerate() {
        if d == 0 || !d.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "compute_fibo2_rope_tables_f32 axis {ax} dim {d} must be even and positive"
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

    let d_t = cfg.axes_dims[0];
    let freq_t: Vec<f64> = (0..d_t / 2)
        .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f64 / (d_t as f64)))
        .collect();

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

    for g in 0..num_gist_tokens {
        push_token((g + 1) as f64, 0.0, 0.0);
    }
    let img_plane = (cfg.max_num_gist_tokens + 1) as f64;
    for r in 0..img_rows {
        for c in 0..img_cols {
            push_token(img_plane, r as f64, c as f64);
        }
    }
    for (k, &(rows, cols)) in context_grids.iter().enumerate() {
        let plane = (cfg.max_num_gist_tokens + 2 + k) as f64;
        for r in 0..rows {
            let pr = (r as f64) * s_h;
            for c in 0..cols {
                push_token(plane, pr, (c as f64) * s_w);
            }
        }
    }

    Ok((cos_vals, sin_vals))
}

/// Compute `(cos, sin)` `[seq_len, head_dim/2]` F32 3D Interleaved RoPE tables for `noise_refiner`
/// (`[image, context...]`) with optional NTK-by-parts spatial frequency scaling relative to `base_grid`.
pub fn compute_fibo2_image_rope_tables_f32(
    cfg: &Fibo2Config,
    img_rows: usize,
    img_cols: usize,
    context_grids: &[(usize, usize)],
    base_grid: Option<(usize, usize)>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    compute_fibo2_rope_tables_f32(cfg, 0, img_rows, img_cols, context_grids, base_grid)
}

/// Compute `(cos, sin)` `[seq_len, head_dim/2]` F32 3D Interleaved RoPE tables for main blocks
/// (`[gist, image, context...]`) with optional NTK-by-parts spatial frequency scaling relative to `base_grid`.
pub fn compute_fibo2_joint_rope_tables_f32(
    cfg: &Fibo2Config,
    num_gist_tokens: usize,
    img_rows: usize,
    img_cols: usize,
    context_grids: &[(usize, usize)],
    base_grid: Option<(usize, usize)>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    compute_fibo2_rope_tables_f32(
        cfg,
        num_gist_tokens,
        img_rows,
        img_cols,
        context_grids,
        base_grid,
    )
}

/// Encode `(cos, sin)` F32 RoPE tables as tightly-packed little-endian F32 bytes.
pub fn encode_fibo2_rope_tables_f32(cos: &[f32], sin: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let enc = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    (enc(cos), enc(sin))
}

/// Pure-Rust patchify `[B, C, H, W]` -> `[B, (H/p)*(W/p), C*p*p]` with `(c, dy, dx)` patch order.
pub fn patchify_nchw_f32(
    latents: &[f32],
    batch: usize,
    channels: usize,
    h: usize,
    w: usize,
    patch_size: usize,
) -> Result<Vec<f32>> {
    if patch_size == 0 || !h.is_multiple_of(patch_size) || !w.is_multiple_of(patch_size) {
        return Err(Error::Config(format!(
            "patchify_nchw_f32 spatial ({h}x{w}) must be divisible by positive patch_size {patch_size}"
        )));
    }
    let expected = batch * channels * h * w;
    if latents.len() != expected {
        return Err(Error::Config(format!(
            "patchify_nchw_f32 len {} != expected {expected}",
            latents.len()
        )));
    }
    let ht = h / patch_size;
    let wt = w / patch_size;
    let p = patch_size;
    let patch_c = channels * p * p;
    let mut out = vec![0.0_f32; expected];
    for b in 0..batch {
        for r in 0..ht {
            for col in 0..wt {
                let tok_base = (b * ht * wt + r * wt + col) * patch_c;
                for c in 0..channels {
                    for dy in 0..p {
                        for dx in 0..p {
                            let src = ((b * channels + c) * h + (r * p + dy)) * w + (col * p + dx);
                            let dst = tok_base + (c * p + dy) * p + dx;
                            out[dst] = latents[src];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Pure-Rust unpatchify `[B, ht*wt, C*p*p]` (`(c, dy, dx)` patch order) -> `[B, C, ht*p, wt*p]`.
pub fn unpatchify_to_nchw_f32(
    tokens: &[f32],
    batch: usize,
    channels: usize,
    ht: usize,
    wt: usize,
    patch_size: usize,
) -> Result<Vec<f32>> {
    if patch_size == 0 {
        return Err(Error::Config(
            "unpatchify_to_nchw_f32 patch_size must be positive".into(),
        ));
    }
    let h = ht * patch_size;
    let w = wt * patch_size;
    let p = patch_size;
    let patch_c = channels * p * p;
    let expected = batch * ht * wt * patch_c;
    if tokens.len() != expected {
        return Err(Error::Config(format!(
            "unpatchify_to_nchw_f32 len {} != expected {expected}",
            tokens.len()
        )));
    }
    let mut out = vec![0.0_f32; expected];
    for b in 0..batch {
        for r in 0..ht {
            for col in 0..wt {
                let tok_base = (b * ht * wt + r * wt + col) * patch_c;
                for c in 0..channels {
                    for dy in 0..p {
                        for dx in 0..p {
                            let src = tok_base + (c * p + dy) * p + dx;
                            let dst = ((b * channels + c) * h + (r * p + dy)) * w + (col * p + dx);
                            out[dst] = tokens[src];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Encode Fibo 2.0's `[2, 256]` cos-first sinusoidal timestep input (`row 0 = t_noisy * t_scale`,
/// `row 1 = 0.0` clean) in `dtype` bytes.
pub fn fibo2_timestep_sinusoidal_pair_bytes(
    t_noisy: f32,
    t_scale: f64,
    dtype: DType,
) -> Result<Vec<u8>> {
    if !t_noisy.is_finite() || !t_scale.is_finite() {
        return Err(Error::Config(format!(
            "fibo2_timestep_sinusoidal_pair_bytes: non-finite t_noisy={t_noisy} or t_scale={t_scale}"
        )));
    }
    let cfg = SinusoidalTimestepConfig {
        scale: 1.0,
        max_period: 10_000.0,
        quantize_input_bf16: false,
        trig_precision: TrigPrecision::F32,
        allow_odd_dim: true,
    };
    let emb = sinusoidal_timestep_embedding_f32(
        &[t_noisy * (t_scale as f32), 0.0_f32],
        FIBO2_ADALN_EMBED_DIM,
        cfg,
    )?;
    encode_f32_slice(&emb, dtype).map_err(|e| Error::Config(e.to_string()))
}

// ============================================================================
// Pure `strassen::author::Net` Helpers
// ============================================================================

/// Broadcast-multiply `x` (`[1, seq, d]`) by `vec` (`[1, d]` or `[d]`) in one kernel using
/// `Net::mul_spatial_gate` (`[1, seq, 1, d] * [1, 1, 1, d]`).
fn mul_last_dim<'p>(net: &Net<'p>, x: Value<'p>, vec: Value<'p>) -> AuthorResult<Value<'p>> {
    let shape = net.shape(x)?;
    let seq = shape[1];
    let d = shape[2];
    let x4 = net.reshape(x, [1, seq, 1, d])?;
    let v4 = net.reshape(vec, [1, 1, 1, d])?;
    let y4 = net.mul_spatial_gate(x4, v4)?;
    net.reshape(y4, [1, seq, d])
}

/// Broadcast-multiply `x` (`[1, seq, d]`) by scalar `g` (`[1]`) in one kernel using
/// `Net::mul_spatial_gate` (`[1, seq * d, 1, 1] * [1, 1, 1, 1]`).
fn mul_scalar<'p>(net: &Net<'p>, x: Value<'p>, scalar: Value<'p>) -> AuthorResult<Value<'p>> {
    let shape = net.shape(x)?;
    let seq = shape[1];
    let d = shape[2];
    let x4 = net.reshape(x, [1, seq * d, 1, 1])?;
    let g4 = net.reshape(scalar, [1, 1, 1, 1])?;
    let y4 = net.mul_spatial_gate(x4, g4)?;
    net.reshape(y4, [1, seq, d])
}

/// Compute `1.0 + x` for small `[1, D]` vectors with zero extra graph inputs:
/// `one = two_sigmoid(scale(x, 0.0))` (`2 * sigmoid(0) == 1.0` exact in F32 & BF16),
/// `out = add(x, one)`.
fn add_one_op<'p>(net: &Net<'p>, x: Value<'p>) -> AuthorResult<Value<'p>> {
    let zero = net.scale(x, 0.0)?;
    let one = net.two_sigmoid(zero)?;
    net.add(x, one)
}

/// Exact FP32 `tanh(g) = 2 * sigmoid(2 * g) - 1`, cast back to `g`'s dtype if non-F32.
fn tanh_op<'p>(net: &Net<'p>, g: Value<'p>) -> AuthorResult<Value<'p>> {
    let orig_dtype = net.dtype(g)?;
    let g_f32 = if orig_dtype == DType::F32 {
        g
    } else {
        net.cast(g, DType::F32)?
    };
    let zero = net.scale(g_f32, 0.0)?;
    let one = net.two_sigmoid(zero)?;
    let two_g = net.scale(g_f32, 2.0)?;
    let ts = net.two_sigmoid(two_g)?;
    let th_f32 = net.subtract(ts, one)?;
    if orig_dtype == DType::F32 {
        Ok(th_f32)
    } else {
        net.cast(th_f32, orig_dtype)
    }
}

/// Repeat `x` `reps` times along `axis` in `O(log reps)` concat steps.
fn repeat_axis<'p>(net: &Net<'p>, x: Value<'p>, axis: usize, reps: usize) -> AuthorResult<Value<'p>> {
    debug_assert!(reps >= 1);
    if reps == 1 {
        return Ok(x);
    }
    let mut acc: Option<Value<'p>> = None;
    let mut pow = x;
    let mut rem = reps;
    while rem > 0 {
        if rem & 1 == 1 {
            acc = Some(match acc {
                None => pow,
                Some(cur) => net.concat(&[cur, pow], axis)?,
            });
        }
        rem >>= 1;
        if rem > 0 {
            pow = net.concat(&[pow, pow], axis)?;
        }
    }
    Ok(acc.expect("reps >= 1"))
}

/// SwiGLU feed-forward `w2(silu(w1(x)) * w3(x))` (no bias).
fn fibo2_ffn_forward<'p>(
    ff: &Net<'p>,
    x: Value<'p>,
    dim: usize,
    hidden_dim: usize,
) -> AuthorResult<Value<'p>> {
    let w1 = ff.linear("w1", x, hidden_dim)?;
    let w3 = ff.linear("w3", x, hidden_dim)?;
    let gated = ff.silu_mul(w1, w3)?;
    ff.linear("w2", gated, dim)
}

/// Exact query-tiled FP32 cross-attention with additive key bias `[1, 1, 1, sk]` (`F32`).
fn tiled_biased_cross_attention_f32<'p>(
    net: &Net<'p>,
    q: Value<'p>,
    k: Value<'p>,
    v: Value<'p>,
    bias_1_1_1_sk: Value<'p>,
    heads: usize,
    head_dim: usize,
) -> AuthorResult<Value<'p>> {
    let out_dtype = net.dtype(q)?;
    let sq = net.shape(q)?[1];
    let sk = net.shape(k)?[1];

    let q_f32 = if out_dtype == DType::F32 {
        q
    } else {
        net.cast(q, DType::F32)?
    };
    let k_f32 = if out_dtype == DType::F32 {
        k
    } else {
        net.cast(k, DType::F32)?
    };
    let v_f32 = if out_dtype == DType::F32 {
        v
    } else {
        net.cast(v, DType::F32)?
    };

    let q_h = net.permute(net.reshape(q_f32, [sq, heads, head_dim])?, &[1, 0, 2])?;
    let k_h = net.permute(net.reshape(k_f32, [sk, heads, head_dim])?, &[1, 0, 2])?;
    let v_h = net.permute(net.reshape(v_f32, [sk, heads, head_dim])?, &[1, 0, 2])?;
    let v_ht = net.permute(v_h, &[0, 2, 1])?;

    let inv_sqrt_d = 1.0_f32 / (head_dim as f32).sqrt();
    let bias_h = repeat_axis(net, net.reshape(bias_1_1_1_sk, [1, 1, sk])?, 0, heads)?;

    let mut tiles = Vec::new();
    let mut q0 = 0usize;
    let mut cached_full_bias: Option<Value<'p>> = None;
    while q0 < sq {
        let t = (sq - q0).min(FIBO2_CROSS_ATTN_Q_TILE);
        let q_tile = if q0 == 0 && t == sq {
            q_h
        } else {
            net.slice(q_h, 1, q0, t)?
        };
        let scores = net.bmm_nt(q_tile, k_h)?;
        let scores = net.scale(scores, inv_sqrt_d)?;
        let bias_tile = if t == FIBO2_CROSS_ATTN_Q_TILE {
            if let Some(b) = cached_full_bias {
                b
            } else {
                let b = repeat_axis(net, bias_h, 1, t)?;
                cached_full_bias = Some(b);
                b
            }
        } else {
            repeat_axis(net, bias_h, 1, t)?
        };
        let scores = net.add(scores, bias_tile)?;
        let scores4 = net.reshape(scores, [1, heads, t, sk])?;
        let probs4 = net.scale_softmax_rows(scores4, None)?;
        let probs = net.reshape(probs4, [heads, t, sk])?;
        tiles.push(net.bmm_nt(probs, v_ht)?);
        q0 += t;
    }

    let attn_h = if tiles.len() == 1 {
        tiles[0]
    } else {
        net.concat(&tiles, 1)?
    };
    let attn_shd = net.permute(attn_h, &[1, 0, 2])?;
    let attn_flat = net.reshape(attn_shd, [1, sq, heads * head_dim])?;
    if out_dtype == DType::F32 {
        Ok(attn_flat)
    } else {
        net.cast(attn_flat, out_dtype)
    }
}

/// Multi-head self-attention or cross-attention with per-head Q/K RMSNorm, optional 3D
/// Interleaved RoPE, and optional exact additive key logit bias (`[1, 1, 1, sk]` F32).
#[allow(clippy::too_many_arguments)]
fn fibo2_attention_forward<'p>(
    attn: &Net<'p>,
    hidden: Value<'p>,
    encoder_hidden: Option<Value<'p>>,
    rope: Option<(Value<'p>, Value<'p>)>,
    row_bias: Option<Value<'p>>,
    query_dim: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
) -> AuthorResult<Value<'p>> {
    let inner = heads * head_dim;
    let sq = attn.shape(hidden)?[1];
    let kv_src = encoder_hidden.unwrap_or(hidden);
    let sk = attn.shape(kv_src)?[1];

    let q_proj = attn.linear("to_q", hidden, inner)?;
    let k_proj = attn.linear("to_k", kv_src, inner)?;
    let v_proj = attn.linear("to_v", kv_src, inner)?;

    let q4 = attn.reshape(q_proj, [1, sq, heads, head_dim])?;
    let k4 = attn.reshape(k_proj, [1, sk, heads, head_dim])?;
    let v4 = attn.reshape(v_proj, [1, sk, heads, head_dim])?;

    let (q_ready, k_ready) = if let Some((cos, sin)) = rope {
        attn.qk_norm_rope(q4, k4, cos, sin, eps)?
    } else {
        let qn = attn.rms_norm_weighted("norm_q", q4, eps)?;
        let kn = attn.rms_norm_weighted("norm_k", k4, eps)?;
        (qn, kn)
    };

    let attn_flat = if let Some(bias) = row_bias {
        tiled_biased_cross_attention_f32(attn, q_ready, k_ready, v4, bias, heads, head_dim)?
    } else {
        let a = attn.attention(
            q_ready,
            k_ready,
            v4,
            AttentionParams {
                heads,
                kv_heads: heads,
                head_dim,
                scale: None,
                mask: AttentionMask::Dense,
            },
        )?;
        attn.reshape(a, [1, sq, inner])?
    };

    attn.sub("to_out").linear("0", attn_flat, query_dim)
}

/// Apply `RMSNorm(x, weight, eps) * (1 + scale)` over contiguous noisy/clean token spans.
fn rms_norm_modulated_slices<'p>(
    blk: &Net<'p>,
    norm_name: &str,
    x: Value<'p>,
    eps: f32,
    layout: TokenModLayout,
    one_plus_scale_noisy: Value<'p>,
    one_plus_scale_clean: Option<Value<'p>>,
) -> AuthorResult<Value<'p>> {
    let normed = blk.rms_norm_weighted(norm_name, x, eps)?;
    match layout {
        TokenModLayout::GlobalNoisy => mul_last_dim(blk, normed, one_plus_scale_noisy),
        TokenModLayout::SplitSlices {
            prefix_clean,
            noisy_len,
            suffix_clean,
        } => {
            let scale_c = one_plus_scale_clean.expect("SplitSlices requires clean scale");
            let mut parts = Vec::with_capacity(3);
            let mut off = 0usize;
            if prefix_clean > 0 {
                let seg = blk.slice(normed, 1, off, prefix_clean)?;
                parts.push(mul_last_dim(blk, seg, scale_c)?);
                off += prefix_clean;
            }
            if noisy_len > 0 {
                let seg = blk.slice(normed, 1, off, noisy_len)?;
                parts.push(mul_last_dim(blk, seg, one_plus_scale_noisy)?);
                off += noisy_len;
            }
            if suffix_clean > 0 {
                let seg = blk.slice(normed, 1, off, suffix_clean)?;
                parts.push(mul_last_dim(blk, seg, scale_c)?);
            }
            if parts.len() == 1 {
                Ok(parts[0])
            } else {
                blk.concat(&parts, 1)
            }
        }
    }
}

/// Apply `x + tanh_gate * y` over contiguous noisy/clean token spans (`tanh_gate` precomputed).
fn gate_residual_slices<'p>(
    blk: &Net<'p>,
    x: Value<'p>,
    y: Value<'p>,
    layout: TokenModLayout,
    tanh_gate_noisy: Value<'p>,
    tanh_gate_clean: Option<Value<'p>>,
) -> AuthorResult<Value<'p>> {
    let scaled_y = match layout {
        TokenModLayout::GlobalNoisy => mul_last_dim(blk, y, tanh_gate_noisy)?,
        TokenModLayout::SplitSlices {
            prefix_clean,
            noisy_len,
            suffix_clean,
        } => {
            let gate_c = tanh_gate_clean.expect("SplitSlices requires clean gate");
            let mut parts = Vec::with_capacity(3);
            let mut off = 0usize;
            if prefix_clean > 0 {
                let seg = blk.slice(y, 1, off, prefix_clean)?;
                parts.push(mul_last_dim(blk, seg, gate_c)?);
                off += prefix_clean;
            }
            if noisy_len > 0 {
                let seg = blk.slice(y, 1, off, noisy_len)?;
                parts.push(mul_last_dim(blk, seg, tanh_gate_noisy)?);
                off += noisy_len;
            }
            if suffix_clean > 0 {
                let seg = blk.slice(y, 1, off, suffix_clean)?;
                parts.push(mul_last_dim(blk, seg, gate_c)?);
            }
            if parts.len() == 1 {
                parts[0]
            } else {
                blk.concat(&parts, 1)?
            }
        }
    };
    blk.add(x, scaled_y)
}

/// Precomputed per-block AdaLN modulation vectors (`1 + scale_msa`, `tanh(gate_msa)`,
/// `1 + scale_mlp`, `tanh(gate_mlp)`).
#[derive(Clone, Copy)]
struct BlockModParts<'p> {
    one_plus_scale_msa: Value<'p>,
    tanh_gate_msa: Value<'p>,
    one_plus_scale_mlp: Value<'p>,
    tanh_gate_mlp: Value<'p>,
}

fn unpack_block_mod_row<'p>(
    blk: &Net<'p>,
    mod_row_1_4d: Value<'p>,
    dim: usize,
) -> AuthorResult<BlockModParts<'p>> {
    let scale_msa = blk.slice(mod_row_1_4d, 1, 0, dim)?;
    let gate_msa = blk.slice(mod_row_1_4d, 1, dim, dim)?;
    let scale_mlp = blk.slice(mod_row_1_4d, 1, 2 * dim, dim)?;
    let gate_mlp = blk.slice(mod_row_1_4d, 1, 3 * dim, dim)?;
    Ok(BlockModParts {
        one_plus_scale_msa: add_one_op(blk, scale_msa)?,
        tanh_gate_msa: tanh_op(blk, gate_msa)?,
        one_plus_scale_mlp: add_one_op(blk, scale_mlp)?,
        tanh_gate_mlp: tanh_op(blk, gate_mlp)?,
    })
}

fn compute_block_modulations<'p>(
    blk: &Net<'p>,
    cfg: &Fibo2Config,
    adaln_pair: Value<'p>,
    adaln_noisy: Value<'p>,
    needs_clean: bool,
) -> AuthorResult<(BlockModParts<'p>, Option<BlockModParts<'p>>)> {
    let ada = blk.sub("adaLN_modulation");
    if needs_clean {
        let mod_both = ada.linear_bias("0", adaln_pair, 4 * cfg.dim)?;
        let mod_n = blk.slice(mod_both, 0, 0, 1)?;
        let mod_c = blk.slice(mod_both, 0, 1, 1)?;
        Ok((
            unpack_block_mod_row(blk, mod_n, cfg.dim)?,
            Some(unpack_block_mod_row(blk, mod_c, cfg.dim)?),
        ))
    } else {
        let mod_n = ada.linear_bias("0", adaln_noisy, 4 * cfg.dim)?;
        Ok((unpack_block_mod_row(blk, mod_n, cfg.dim)?, None))
    }
}

/// Apply one `BriaFibo2TransformerBlock` body given precomputed modulations.
#[allow(clippy::too_many_arguments)]
fn fibo2_block_body<'p>(
    blk: &Net<'p>,
    cfg: &Fibo2Config,
    x: Value<'p>,
    rope: (Value<'p>, Value<'p>),
    layout: TokenModLayout,
    noisy_mod: BlockModParts<'p>,
    clean_mod: Option<BlockModParts<'p>>,
    injection: Option<(Value<'p>, Option<Value<'p>>, Value<'p>)>,
) -> AuthorResult<Value<'p>> {
    let d = cfg.dim;
    let hd = cfg.head_dim();
    let eps = cfg.norm_eps;

    // 1. Self-attention + post-norm + tanh-gated residual.
    let attn_in = rms_norm_modulated_slices(
        blk,
        "attention_norm1",
        x,
        eps,
        layout,
        noisy_mod.one_plus_scale_msa,
        clean_mod.map(|m| m.one_plus_scale_msa),
    )?;
    let attn_out = fibo2_attention_forward(
        &blk.sub("attention"),
        attn_in,
        None,
        Some(rope),
        None,
        d,
        cfg.n_heads,
        hd,
        eps,
    )?;
    let attn_post = blk.rms_norm_weighted("attention_norm2", attn_out, eps)?;
    let mut h = gate_residual_slices(
        blk,
        x,
        attn_post,
        layout,
        noisy_mod.tanh_gate_msa,
        clean_mod.map(|m| m.tanh_gate_msa),
    )?;

    // 2. Optional sparse gated text cross-attention injection (`layers.{6, 14, 22, 30, 38}`).
    if let Some((text_bundle, text_bias, tanh_gate)) = injection {
        let cn1 = blk.rms_norm_weighted("cross_attn_norm1", h, eps)?;
        let ca = fibo2_attention_forward(
            &blk.sub("cross_attention"),
            cn1,
            Some(text_bundle),
            None,
            text_bias,
            d,
            cfg.n_heads,
            hd,
            eps,
        )?;
        let cn2 = blk.rms_norm_weighted("cross_attn_norm2", ca, eps)?;
        let gated_cn2 = mul_scalar(blk, cn2, tanh_gate)?;
        h = blk.add(h, gated_cn2)?;
    }

    // 3. SwiGLU FFN + post-norm + tanh-gated residual.
    let ffn_in = rms_norm_modulated_slices(
        blk,
        "ffn_norm1",
        h,
        eps,
        layout,
        noisy_mod.one_plus_scale_mlp,
        clean_mod.map(|m| m.one_plus_scale_mlp),
    )?;
    let ffn_out = fibo2_ffn_forward(&blk.sub("feed_forward"), ffn_in, d, cfg.ffn_hidden_dim)?;
    let ffn_post = blk.rms_norm_weighted("ffn_norm2", ffn_out, eps)?;
    gate_residual_slices(
        blk,
        h,
        ffn_post,
        layout,
        noisy_mod.tanh_gate_mlp,
        clean_mod.map(|m| m.tanh_gate_mlp),
    )
}

// ============================================================================
// Author Forward Functions & Graph Recorders
// ============================================================================

/// Author `BriaFibo2PerceiverResampler` forward: compresses `bundle_0` (`[1, S_txt, cap_feat_dim]`)
/// into `[1, num_gist_tokens, dim]` gist tokens (timestep-independent; precomputable once/prompt).
pub fn fibo2_perceiver_forward<'p>(
    net: &Net<'p>,
    cfg: &Fibo2Config,
    bundle_0: Value<'p>,
    num_gist_tokens: usize,
    dtype: DType,
) -> AuthorResult<Value<'p>> {
    let d = cfg.dim;
    let hd = cfg.head_dim();
    let eps = cfg.norm_eps;
    let perc = net.sub("perceiver");

    let latent_queries = perc.weight_tensor("latent_queries", &[cfg.max_num_gist_tokens, d], dtype)?;
    let q_slice = if num_gist_tokens < cfg.max_num_gist_tokens {
        perc.slice(latent_queries, 0, 0, num_gist_tokens)?
    } else {
        latent_queries
    };
    let mut latents = perc.reshape(q_slice, [1, num_gist_tokens, d])?;

    let layers = perc.sub("layers");
    for i in 0..cfg.perceiver_num_layers {
        let lp = layers.sub(i.to_string());
        let norm_c = lp.rms_norm_weighted("cross_attn_norm", latents, eps)?;
        let ca = fibo2_attention_forward(
            &lp.sub("cross_attention"),
            norm_c,
            Some(bundle_0),
            None,
            None,
            d,
            cfg.n_heads,
            hd,
            eps,
        )?;
        latents = lp.add(latents, ca)?;

        let norm_s = lp.rms_norm_weighted("self_attn_norm", latents, eps)?;
        let sa = fibo2_attention_forward(
            &lp.sub("self_attention"),
            norm_s,
            None,
            None,
            None,
            d,
            cfg.n_heads,
            hd,
            eps,
        )?;
        latents = lp.add(latents, sa)?;

        let norm_f = lp.rms_norm_weighted("ffn_norm", latents, eps)?;
        let ff = fibo2_ffn_forward(&lp.sub("ffn"), norm_f, d, cfg.ffn_hidden_dim)?;
        latents = lp.add(latents, ff)?;
    }

    perc.rms_norm_weighted("norm_out", latents, eps)
}

type NegBranchInputs<'p, 'b> = (Value<'p>, (Value<'p>, Value<'p>), &'b [Value<'p>], Option<Value<'p>>);

/// Core Fibo 2.0 denoising forward (`x_embedder`, `t_embedder`, `noise_refiner.{0..1}`,
/// `layers.{0..43}`, `final_layer`) shared by both [`record_fibo2_step_graph`] and
/// [`record_fibo2_full_graph`].
#[allow(clippy::too_many_arguments)]
fn fibo2_step_core<'p>(
    net: &Net<'p>,
    cfg: &Fibo2Config,
    image_tokens: Value<'p>,
    ctx_tokens: Option<Value<'p>>,
    t_sin_pair: Value<'p>,
    img_rope: (Value<'p>, Value<'p>),
    cond_gist: Value<'p>,
    cond_joint_rope: (Value<'p>, Value<'p>),
    cond_inj_bundles: &[Value<'p>],
    cond_inj_bias: Option<Value<'p>>,
    neg_branch: Option<NegBranchInputs<'p, '_>>,
    dtype: DType,
) -> AuthorResult<(Value<'p>, Option<Value<'p>>)> {
    let img_len = net.shape(image_tokens)?[1];
    let ctx_len = match ctx_tokens {
        Some(t) => net.shape(t)?[1],
        None => 0,
    };
    let cond_gist_len = net.shape(cond_gist)?[1];

    // 1. Batched timestep embedding `[2, 256] -> [2, adaln_embed_dim]` (`row 0 = noisy, row 1 = clean`).
    let t_mlp = net.sub("t_embedder").sub("mlp");
    let t_h = t_mlp.linear_bias("0", t_sin_pair, cfg.timestep_mid_dim)?;
    let t_h = t_mlp.silu(t_h)?;
    let adaln_pair = t_mlp.linear_bias("2", t_h, cfg.adaln_embed_dim)?;
    let adaln_noisy = net.slice(adaln_pair, 0, 0, 1)?;

    // 2. Patch embedder `x_embedder` on `[image, context...]` (shared across CFG).
    let packed = match ctx_tokens {
        Some(ct) => net.concat(&[image_tokens, ct], 1)?,
        None => image_tokens,
    };
    let mut img_stream = net.linear_bias("x_embedder", packed, cfg.dim)?;

    // 3. Streamed `noise_refiner.{0..n_refiner_layers}` on `[image (noisy), context (clean)]`
    //    (text-independent: executes ONCE even when CFG is active!).
    let refiner_layout = if ctx_len == 0 {
        TokenModLayout::GlobalNoisy
    } else {
        TokenModLayout::SplitSlices {
            prefix_clean: 0,
            noisy_len: img_len,
            suffix_clean: ctx_len,
        }
    };
    let refiner_needs_clean = matches!(refiner_layout, TokenModLayout::SplitSlices { .. });
    for i in 0..cfg.n_refiner_layers {
        img_stream = net.block(i, "noise_refiner", |b| {
            let (noisy_mod, clean_mod) =
                compute_block_modulations(b, cfg, adaln_pair, adaln_noisy, refiner_needs_clean)?;
            fibo2_block_body(
                b,
                cfg,
                img_stream,
                img_rope,
                refiner_layout,
                noisy_mod,
                clean_mod,
                None,
            )
        })?;
    }

    // 4. Single-stream `[gist (clean), image (noisy), context (clean)]` for cond (and optional uncond).
    let mut hidden_cond = net.concat(&[cond_gist, img_stream], 1)?;
    let cond_layout = TokenModLayout::SplitSlices {
        prefix_clean: cond_gist_len,
        noisy_len: img_len,
        suffix_clean: ctx_len,
    };
    let (mut hidden_uncond, neg_layout, neg_gist_len) = match neg_branch {
        Some((neg_gist, _, _, _)) => {
            let ngl = net.shape(neg_gist)?[1];
            (
                Some(net.concat(&[neg_gist, img_stream], 1)?),
                Some(TokenModLayout::SplitSlices {
                    prefix_clean: ngl,
                    noisy_len: img_len,
                    suffix_clean: ctx_len,
                }),
                ngl,
            )
        }
        None => (None, None, 0),
    };

    // 5. Streamed main `layers.{0..n_layers}` (single block pass for both CFG streams!).
    for i in 0..cfg.n_layers {
        let inj_idx = cfg.injection_bundle_index(i).map(|idx1| idx1 - 1);
        let (next_cond, next_uncond) = net.block(i, "layers", |b| {
            let (noisy_mod, clean_mod) =
                compute_block_modulations(b, cfg, adaln_pair, adaln_noisy, true)?;
            let tanh_gate = match inj_idx {
                Some(_) => {
                    let g_raw = b.weight_tensor("cross_attn_gate", &[1], dtype)?;
                    Some(tanh_op(b, g_raw)?)
                }
                None => None,
            };
            let cond_inj =
                inj_idx.map(|k| (cond_inj_bundles[k], cond_inj_bias, tanh_gate.expect("gate")));
            let hc = fibo2_block_body(
                b,
                cfg,
                hidden_cond,
                cond_joint_rope,
                cond_layout,
                noisy_mod,
                clean_mod,
                cond_inj,
            )?;
            let hu = if let (Some(h_u), Some((_, neg_rope, neg_bundles, neg_bias)), Some(nl)) =
                (hidden_uncond, neg_branch, neg_layout)
            {
                let neg_inj =
                    inj_idx.map(|k| (neg_bundles[k], neg_bias, tanh_gate.expect("gate")));
                Some(fibo2_block_body(
                    b,
                    cfg,
                    h_u,
                    neg_rope,
                    nl,
                    noisy_mod,
                    clean_mod,
                    neg_inj,
                )?)
            } else {
                None
            };
            Ok((hc, hu))
        })?;
        hidden_cond = next_cond;
        hidden_uncond = next_uncond;
    }

    // 6. Final layer (`LayerNorm(no_affine, 1e-6) * (1 + adaLN_modulation.1(silu(c))) -> linear`).
    let fl = net.sub("final_layer");
    let c_silu = fl.silu(adaln_noisy)?;
    let final_scale = fl.sub("adaLN_modulation").linear_bias("1", c_silu, cfg.dim)?;
    let one_plus_final = add_one_op(&fl, final_scale)?;

    let project_final = |h_seq: Value<'p>, gist_len: usize| -> AuthorResult<Value<'p>> {
        let img_only = fl.slice(h_seq, 1, gist_len, img_len)?;
        let normed = fl.layer_norm("norm_final", img_only, FIBO2_FINAL_NORM_EPS, false)?;
        let modulated = mul_last_dim(&fl, normed, one_plus_final)?;
        fl.linear_bias("linear", modulated, cfg.patch_channels())
    };

    let vel_cond = project_final(hidden_cond, cond_gist_len)?;
    let vel_uncond = match hidden_uncond {
        Some(hu) => Some(project_final(hu, neg_gist_len)?),
        None => None,
    };

    Ok((vel_cond, vel_uncond))
}

/// Record the step-invariant `BriaFibo2PerceiverResampler` [`OpGraph`] (`bundle_0 -> gist`).
pub fn record_fibo2_perceiver_graph(
    cfg: &Fibo2Config,
    text_len: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let num_gist = compute_gist_count(
        text_len,
        cfg.min_num_gist_tokens,
        cfg.max_num_gist_tokens,
        cfg.gist_step,
        cfg.gist_min_text_len,
        cfg.gist_max_text_len,
    );
    let descs = [(
        "bundle_0",
        TensorDesc::contiguous(vec![1, text_len, cfg.cap_feat_dim], dtype),
    )];
    Net::record(&descs, resolver, |net, ins| {
        fibo2_perceiver_forward(net, cfg, ins[0], num_gist, dtype)
    })
}

/// Record a single-step (or fused single-pass CFG) Fibo 2.0 denoising [`OpGraph`] consuming
/// precomputed Perceiver gist tokens.
pub fn record_fibo2_step_graph(
    cfg: &Fibo2Config,
    spec: &Fibo2StepSpec,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let half = cfg.head_dim() / 2;
    let img_seq = spec.img_tokens + spec.ctx_tokens;
    let cond_joint_seq = spec.cond_gist_tokens + img_seq;
    let n_inj = cfg.injection_layer_ids.len();

    let mut owned_names: Vec<String> = Vec::with_capacity(12 + 2 * n_inj);
    let mut descs_owned: Vec<TensorDesc> = Vec::with_capacity(12 + 2 * n_inj);
    let mut push_in = |name: String, desc: TensorDesc| {
        owned_names.push(name);
        descs_owned.push(desc);
    };

    push_in(
        "image_tokens".into(),
        TensorDesc::contiguous(vec![1, spec.img_tokens, cfg.patch_channels()], dtype),
    );
    push_in(
        "t_sin_pair".into(),
        TensorDesc::contiguous(vec![2, FIBO2_ADALN_EMBED_DIM], dtype),
    );
    push_in("img_cos".into(), TensorDesc::contiguous(vec![img_seq, half], DType::F32));
    push_in("img_sin".into(), TensorDesc::contiguous(vec![img_seq, half], DType::F32));
    push_in(
        "cond_gist".into(),
        TensorDesc::contiguous(vec![1, spec.cond_gist_tokens, cfg.dim], dtype),
    );
    push_in(
        "cond_joint_cos".into(),
        TensorDesc::contiguous(vec![cond_joint_seq, half], DType::F32),
    );
    push_in(
        "cond_joint_sin".into(),
        TensorDesc::contiguous(vec![cond_joint_seq, half], DType::F32),
    );
    for k in 0..n_inj {
        push_in(
            format!("cond_bundle_{k}"),
            TensorDesc::contiguous(vec![1, spec.cond_inj_text_len, cfg.cap_feat_dim], dtype),
        );
    }
    if spec.ctx_tokens > 0 {
        push_in(
            "ctx_tokens".into(),
            TensorDesc::contiguous(vec![1, spec.ctx_tokens, cfg.patch_channels()], dtype),
        );
    }
    if spec.cond_has_inj_bias {
        push_in(
            "cond_inj_bias".into(),
            TensorDesc::contiguous(vec![1, 1, 1, spec.cond_inj_text_len], DType::F32),
        );
    }
    if spec.do_cfg {
        let neg_joint_seq = spec.neg_gist_tokens + img_seq;
        push_in(
            "neg_gist".into(),
            TensorDesc::contiguous(vec![1, spec.neg_gist_tokens, cfg.dim], dtype),
        );
        push_in(
            "neg_joint_cos".into(),
            TensorDesc::contiguous(vec![neg_joint_seq, half], DType::F32),
        );
        push_in(
            "neg_joint_sin".into(),
            TensorDesc::contiguous(vec![neg_joint_seq, half], DType::F32),
        );
        for k in 0..n_inj {
            push_in(
                format!("neg_bundle_{k}"),
                TensorDesc::contiguous(vec![1, spec.neg_inj_text_len, cfg.cap_feat_dim], dtype),
            );
        }
        if spec.neg_has_inj_bias {
            push_in(
                "neg_inj_bias".into(),
                TensorDesc::contiguous(vec![1, 1, 1, spec.neg_inj_text_len], DType::F32),
            );
        }
    }

    let descs: Vec<(&str, TensorDesc)> = owned_names
        .iter()
        .map(String::as_str)
        .zip(descs_owned)
        .collect();

    Net::record_multi(&descs, resolver, |net, ins| {
        let mut cur = 7usize;
        let cond_inj_bundles = &ins[cur..cur + n_inj];
        cur += n_inj;
        let ctx_tokens = (spec.ctx_tokens > 0).then(|| {
            let v = ins[cur];
            cur += 1;
            v
        });
        let cond_inj_bias = spec.cond_has_inj_bias.then(|| {
            let v = ins[cur];
            cur += 1;
            v
        });
        let neg_branch = if spec.do_cfg {
            let neg_gist = ins[cur];
            let neg_cos = ins[cur + 1];
            let neg_sin = ins[cur + 2];
            cur += 3;
            let neg_bundles = &ins[cur..cur + n_inj];
            cur += n_inj;
            let neg_bias = spec.neg_has_inj_bias.then(|| ins[cur]);
            Some((neg_gist, (neg_cos, neg_sin), neg_bundles, neg_bias))
        } else {
            None
        };

        let (vc, vu) = fibo2_step_core(
            net,
            cfg,
            ins[0],
            ctx_tokens,
            ins[1],
            (ins[2], ins[3]),
            ins[4],
            (ins[5], ins[6]),
            cond_inj_bundles,
            cond_inj_bias,
            neg_branch,
            dtype,
        )?;
        Ok(match vu {
            Some(u) => vec![vc, u],
            None => vec![vc],
        })
    })
}

/// Record the complete single-graph Fibo 2.0 forward (Perceiver + `noise_refiner` + `layers` +
/// `final_layer`), used for single-source-of-truth 783/783 manifest derivation and bit-identity
/// verification against the split Perceiver + Step graphs.
#[allow(clippy::too_many_arguments)]
pub fn record_fibo2_full_graph(
    cfg: &Fibo2Config,
    img_tokens: usize,
    ctx_tokens: usize,
    text_len: usize,
    inj_text_len: usize,
    has_inj_bias: bool,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let half = cfg.head_dim() / 2;
    let num_gist = compute_gist_count(
        text_len,
        cfg.min_num_gist_tokens,
        cfg.max_num_gist_tokens,
        cfg.gist_step,
        cfg.gist_min_text_len,
        cfg.gist_max_text_len,
    );
    let img_seq = img_tokens + ctx_tokens;
    let joint_seq = num_gist + img_seq;
    let n_inj = cfg.injection_layer_ids.len();

    let mut owned_names: Vec<String> = Vec::with_capacity(9 + n_inj);
    let mut descs_owned: Vec<TensorDesc> = Vec::with_capacity(9 + n_inj);
    let mut push_in = |name: String, desc: TensorDesc| {
        owned_names.push(name);
        descs_owned.push(desc);
    };

    push_in(
        "image_tokens".into(),
        TensorDesc::contiguous(vec![1, img_tokens, cfg.patch_channels()], dtype),
    );
    push_in(
        "t_sin_pair".into(),
        TensorDesc::contiguous(vec![2, FIBO2_ADALN_EMBED_DIM], dtype),
    );
    push_in("img_cos".into(), TensorDesc::contiguous(vec![img_seq, half], DType::F32));
    push_in("img_sin".into(), TensorDesc::contiguous(vec![img_seq, half], DType::F32));
    push_in(
        "joint_cos".into(),
        TensorDesc::contiguous(vec![joint_seq, half], DType::F32),
    );
    push_in(
        "joint_sin".into(),
        TensorDesc::contiguous(vec![joint_seq, half], DType::F32),
    );
    push_in(
        "bundle_0".into(),
        TensorDesc::contiguous(vec![1, text_len, cfg.cap_feat_dim], dtype),
    );
    for k in 0..n_inj {
        push_in(
            format!("bundle_{}", k + 1),
            TensorDesc::contiguous(vec![1, inj_text_len, cfg.cap_feat_dim], dtype),
        );
    }
    if ctx_tokens > 0 {
        push_in(
            "ctx_tokens".into(),
            TensorDesc::contiguous(vec![1, ctx_tokens, cfg.patch_channels()], dtype),
        );
    }
    if has_inj_bias {
        push_in(
            "inj_bias".into(),
            TensorDesc::contiguous(vec![1, 1, 1, inj_text_len], DType::F32),
        );
    }

    let descs: Vec<(&str, TensorDesc)> = owned_names
        .iter()
        .map(String::as_str)
        .zip(descs_owned)
        .collect();

    Net::record(&descs, resolver, |net, ins| {
        let mut cur = 7usize;
        let inj_bundles = &ins[cur..cur + n_inj];
        cur += n_inj;
        let ctx_in = (ctx_tokens > 0).then(|| {
            let v = ins[cur];
            cur += 1;
            v
        });
        let inj_bias = has_inj_bias.then(|| ins[cur]);
        let gist = fibo2_perceiver_forward(net, cfg, ins[6], num_gist, dtype)?;
        let (vel, _) = fibo2_step_core(
            net,
            cfg,
            ins[0],
            ctx_in,
            ins[1],
            (ins[2], ins[3]),
            gist,
            (ins[4], ins[5]),
            inj_bundles,
            inj_bias,
            None,
            dtype,
        )?;
        Ok(vel)
    })
}

// ============================================================================
// Single-Source-of-Truth 783-Tensor Manifest Derivation & Synthetic Weights
// ============================================================================

struct ManifestProbeResolver;

impl WeightResolver for ManifestProbeResolver {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(2, WeightEncoding::Bf16))
    }

    fn contains(&self, _slot: &str, _key: &str) -> bool {
        true
    }
}

/// Derive both `ExpectedTensor`s (783/783 canonical) and `BlockGroupSpec`s (`pinned_shared` +
/// `noise_refiner.{0..1}` + `layers.{0..43}`) directly from recording the full Fibo 2.0 author
/// forward graph — single source of truth with zero duplicated manifest tables.
pub fn derive_manifest_from_author_forward(
    cfg: &Fibo2Config,
) -> Result<(Vec<ExpectedTensor>, Vec<BlockGroupSpec>)> {
    cfg.validate()?;
    let graph = record_fibo2_full_graph(cfg, 1, 0, 1, 1, false, DType::Bf16, &ManifestProbeResolver)
        .map_err(|e| Error::Config(format!("Fibo2 author manifest recording failed: {e}")))?;

    let (mut shapes, mut keys, mut seen) = (BTreeMap::new(), Vec::new(), BTreeSet::new());
    let mut record = |key: &str, shape: Vec<u64>| {
        if seen.insert(key.to_owned()) {
            keys.push(key.to_owned());
            shapes.insert(key.to_owned(), shape);
        }
    };
    for node in &graph.nodes {
        match &node.op {
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            } => {
                record(&weight.key, vec![*out_features as u64, *in_features as u64]);
                if let Some(b) = bias {
                    record(&b.key, vec![*out_features as u64]);
                }
            }
            OpKind::RmsNorm {
                weight: Some(w), ..
            } => {
                let desc = graph.value_desc(node.inputs[0]).expect("RmsNorm input desc");
                let dim = *desc.shape.last().expect("RmsNorm non-empty shape") as u64;
                record(&w.key, vec![dim]);
            }
            OpKind::QkNormRope {
                head_dim,
                q_weight,
                k_weight,
                ..
            } => {
                record(&q_weight.key, vec![*head_dim as u64]);
                record(&k_weight.key, vec![*head_dim as u64]);
            }
            OpKind::WeightConst { weight } => {
                let desc = graph
                    .value_desc(node.outputs[0])
                    .expect("WeightConst output desc");
                let shape: Vec<u64> = desc.shape.iter().map(|&d| d as u64).collect();
                record(&weight.key, shape);
            }
            _ => {}
        }
    }

    let expected_tensors = keys
        .into_iter()
        .map(|key| ExpectedTensor {
            shape: shapes.remove(&key).expect("shape recorded"),
            quantizable: fibo2_tensor_lane(QuantLane::Int8ConvRot, &key) != QuantLane::Bf16,
            optional: false,
            key,
        })
        .collect();

    let mut groups = Vec::with_capacity(1 + graph.blocks.len());
    groups.push(BlockGroupSpec {
        name: "pinned_shared".to_owned(),
        kind: BlockGroupKind::PinnedShared,
        tensor_keys: graph.pinned_weights.iter().map(|w| w.key.clone()).collect(),
        stage_only: false,
    });
    for blk in &graph.blocks {
        groups.push(BlockGroupSpec {
            name: blk.name.strip_prefix("model:").unwrap_or(&blk.name).to_owned(),
            kind: BlockGroupKind::StreamedBlock,
            tensor_keys: blk.weights.iter().map(|w| w.key.clone()).collect(),
            stage_only: false,
        });
    }
    Ok((expected_tensors, groups))
}

/// Deterministic synthetic weight values for offline testing (norms around `1.0`, `cross_attn_gate`
/// small non-zero so sparse cross-injection is actively exercised, projections small bounded).
pub fn synthetic_tensor_values(key: &str, tensor_idx: usize, numel: usize, seed: u64) -> Vec<f32> {
    let is_norm_weight = (key.contains("norm") && key.ends_with(".weight"))
        || key.ends_with(".norm_q.weight")
        || key.ends_with(".norm_k.weight");
    let is_cross_gate = key.ends_with(".cross_attn_gate");
    let mut state = seed
        .wrapping_add((tensor_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add(0xbf58_476d_1ce4_e5b9);
    let mut out = Vec::with_capacity(numel);
    for _ in 0..numel {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        let v = if is_norm_weight {
            1.0 + u * 0.05
        } else if is_cross_gate {
            0.25 + u * 0.1
        } else if key.ends_with(".bias") {
            u * 0.02
        } else {
            u * 0.08
        };
        out.push(v);
    }
    out
}

/// Populate `backend` with deterministic synthetic weights matching `cfg` and return the
/// corresponding [`MemoryWeightResolver`].
pub fn populate_synthetic_fibo2_weights(
    cfg: &Fibo2Config,
    seed: u64,
    dtype: DType,
    backend: &mut CudaExecBackend,
) -> Result<MemoryWeightResolver> {
    let (tensors, _) = derive_manifest_from_author_forward(cfg)?;
    let enc = match dtype {
        DType::F32 => WeightEncoding::F32,
        DType::Bf16 => WeightEncoding::Bf16,
        DType::Fp16 => WeightEncoding::F16,
        other => {
            return Err(Error::Config(format!(
                "populate_synthetic_fibo2_weights unsupported dtype {other}"
            )));
        }
    };
    let mut resolver = MemoryWeightResolver::new();
    for (idx, exp) in tensors.iter().enumerate() {
        let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
        let numel: usize = shape.iter().product();
        let vals = synthetic_tensor_values(&exp.key, idx, numel, seed);
        resolver
            .insert_shaped("model", &exp.key, shape, enc)
            .map_err(|e| Error::Config(e.to_string()))?;
        let bytes = encode_f32_slice(&vals, dtype).map_err(|e| Error::Config(e.to_string()))?;
        backend.insert_weight_bytes("model", &exp.key, bytes);
    }
    Ok(resolver)
}
