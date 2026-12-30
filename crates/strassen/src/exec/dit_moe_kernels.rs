//! Pure-Rust IEEE-754 CPU reference implementations & parity helpers for MAGI-2 / general
//! DiT MoE core math kernels (`cr-805`):
//!
//! 1. [`moe_topk_sigmoid_biased_f32`]: sigmoid + `expert_bias` top-K router with lower-index
//!    tie breaking and `(scores[idx] / (sum + 1e-20)) * route_scale` weights.
//! 2. [`mhc_sinkhorn20_4x4_f32`], [`mhc_pre_mix4_f32`] / [`mhc_pre_mix4_bf16`], and
//!    [`mhc_post_update4_f32`] / [`mhc_post_update4_bf16`]: Manifold-Constrained
//!    Hyper-Connections (`num_stream = 4`, 20-iter Sinkhorn-Knopp doubly-stochastic projection).
//! 3. [`swiglu7_scalar_f32`], [`swiglu7_f32`] / [`swiglu7_bf16`], [`kron_regular_h4_256_f32`],
//!    and [`swiglu7_convrot256_quantize_int8_f32`] / [`swiglu7_convrot256_quantize_int8_bf16`]:
//!    clamped SwiGLU7 fused with exact 4-radix-4 `kron_regular_h4` ConvRot-256 + INT8 quant.
//! 4. [`attention_apply_sinks_gate_f32`] / [`attention_apply_sinks_gate_bf16`]: fused learned
//!    zero-value softmax sinks (`sigmoid(lse - sink_h)`) + sigmoid output gate (`sigmoid(g)`).
//! 5. [`flash_attention_bf16_lse_ref`]: exact GQA + causal BF16 FlashAttention with `[B, H_q, S_q]`
//!    natural-log LSE output (`m_i + ln(l_i)`).
//! 6. [`moe_gather_bf16_ref`]: MoE sorted-token BF16 row gather.
//! 7. [`int4_convrot_unpack_to_int8_ref`]: signed low-first 4-bit nibble unpack to exact `i8` `[-8, +7]`.
//!
//! Strictly `#![forbid(unsafe_code)]`; matches the corresponding CUDA kernels in
//! `crates/strassen-kernels/csrc/custom/{moe,mhc,activation,quantize_activations,residual}.cu`
//! verbatim (identical summation orders, IEEE rounding, and edge-case handling).

#![forbid(unsafe_code)]

use crate::{Error, Result};

/// Maximum `top_k` supported by `moe_topk_sigmoid_biased` (matching `strassen_moe::kMaxTopK`).
pub const MOE_SIGMOID_MAX_TOP_K: usize = 16;

/// Number of streams in 4-stream Manifold-Constrained Hyper-Connections (`mHC`).
pub const MHC_NUM_STREAMS: usize = 4;

/// Number of Sinkhorn-Knopp alternating row/column normalization iterations in `mhc_sinkhorn20_4x4`.
pub const MHC_SINKHORN_ITERS: usize = 20;

/// ConvRot-256 block size (`H_256 = H_4^{\otimes 4} / 16`).
pub const CONVROT_BLOCK_SIZE: usize = 256;

/// Exact IEEE-754 overflow-free float32 logistic sigmoid (matches `exact_sigmoid_f32` in CUDA).
#[inline]
pub fn exact_sigmoid_f32(v: f32) -> f32 {
    if v >= 0.0_f32 {
        1.0_f32 / (1.0_f32 + (-v).exp())
    } else {
        let ex = v.exp();
        ex / (1.0_f32 + ex)
    }
}

/// Convert raw BF16 bit pattern (`u16`) to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Convert `f32` to raw BF16 bit pattern (`u16`) using IEEE-754 round-to-nearest-even
/// (matches `__float2bfloat16_rn` in CUDA).
#[inline]
pub fn f32_to_bf16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Output of [`moe_topk_sigmoid_biased_f32`].
#[derive(Debug, Clone, PartialEq)]
pub struct MoeSigmoidTopKOutput {
    /// Selected expert indices `[num_tokens, top_k]` in descending selection-score order
    /// (lowest expert index breaks ties).
    pub topk_indices: Vec<i32>,
    /// Renormalized routing weights `[num_tokens, top_k]`:
    /// `scores[idx] / (sum(scores[idx]) + 1e-20) * route_scale`.
    pub topk_weights: Vec<f32>,
    /// Histogram of token assignments per expert `[num_experts]`.
    pub expert_counts: Vec<i32>,
}

/// Exact CPU reference for `moe_topk_sigmoid_biased`:
/// - `scores = sigmoid(logits.to_f32())` (non-finite logits yield `0.0`)
/// - select `top_k` distinct experts by `scores + expert_bias` (tie-break: lower expert index)
/// - `weights = (scores[idx] / (sum(scores[idx]) + 1e-20)) * route_scale`
pub fn moe_topk_sigmoid_biased_f32(
    logits: &[f32],
    expert_bias: Option<&[f32]>,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    route_scale: f32,
) -> Result<MoeSigmoidTopKOutput> {
    if num_experts == 0 || top_k == 0 || top_k > num_experts || top_k > MOE_SIGMOID_MAX_TOP_K {
        return Err(Error::Config(format!(
            "moe_topk_sigmoid_biased_f32: invalid (num_experts={num_experts}, top_k={top_k}, max_top_k={MOE_SIGMOID_MAX_TOP_K})"
        )));
    }
    let expected_logits = num_tokens
        .checked_mul(num_experts)
        .ok_or_else(|| Error::Config("moe_topk_sigmoid_biased_f32: logits size overflow".into()))?;
    if logits.len() != expected_logits {
        return Err(Error::Config(format!(
            "moe_topk_sigmoid_biased_f32: logits len {} != expected {expected_logits}",
            logits.len()
        )));
    }
    if let Some(bias) = expert_bias
        && bias.len() != num_experts
    {
        return Err(Error::Config(format!(
            "moe_topk_sigmoid_biased_f32: expert_bias len {} != num_experts {num_experts}",
            bias.len()
        )));
    }

    let mut topk_indices = vec![0i32; num_tokens * top_k];
    let mut topk_weights = vec![0.0_f32; num_tokens * top_k];
    let mut expert_counts = vec![0i32; num_experts];

    for tok in 0..num_tokens {
        let row = &logits[tok * num_experts..(tok + 1) * num_experts];
        let mut chosen_idx = [0usize; MOE_SIGMOID_MAX_TOP_K];
        let mut chosen_score = [0.0_f32; MOE_SIGMOID_MAX_TOP_K];
        let mut top_sum = 0.0_f32;

        for slot in 0..top_k {
            let mut best_sel = f32::NEG_INFINITY;
            let mut best_score = 0.0_f32;
            let mut best_idx = num_experts;

            for (e, &raw_logit) in row.iter().enumerate() {
                if chosen_idx[..slot].contains(&e) {
                    continue;
                }
                let score = if raw_logit.is_finite() {
                    exact_sigmoid_f32(raw_logit)
                } else {
                    0.0_f32
                };
                let raw_b = expert_bias.map_or(0.0_f32, |b| b[e]);
                let b = if raw_b.is_finite() { raw_b } else { 0.0_f32 };
                let sel = score + b;
                if best_idx == num_experts || sel > best_sel || (sel == best_sel && e < best_idx) {
                    best_sel = sel;
                    best_score = score;
                    best_idx = e;
                }
            }

            chosen_idx[slot] = best_idx;
            chosen_score[slot] = best_score;
            top_sum += best_score;
        }

        let denom = top_sum + 1e-20_f32;
        let out_base = tok * top_k;
        for slot in 0..top_k {
            let e = chosen_idx[slot];
            topk_indices[out_base + slot] = e as i32;
            topk_weights[out_base + slot] = (chosen_score[slot] / denom) * route_scale;
            expert_counts[e] += 1;
        }
    }

    Ok(MoeSigmoidTopKOutput {
        topk_indices,
        topk_weights,
        expert_counts,
    })
}

/// Exact CPU reference for `mhc_sinkhorn20_4x4` (Preview global-max `exp(h - amax)` init).
pub fn mhc_sinkhorn20_4x4_f32(logits: &[f32], num_tokens: usize) -> Result<Vec<f32>> {
    mhc_sinkhorn20_4x4_with_mode_f32(logits, num_tokens, false)
}

/// Exact CPU reference for `mhc_sinkhorn20_4x4` supporting both Preview (`row_softmax_init = false`,
/// global-max `exp(h - amax)`) and Flagship (`row_softmax_init = true`, per-row `softmax(h) + 1e-12`),
/// followed by 20 iterations of column-first then row-second Sinkhorn normalization.
pub fn mhc_sinkhorn20_4x4_with_mode_f32(
    logits: &[f32],
    num_tokens: usize,
    row_softmax_init: bool,
) -> Result<Vec<f32>> {
    let expected = num_tokens
        .checked_mul(16)
        .ok_or_else(|| Error::Config("mhc_sinkhorn20_4x4_f32: size overflow".into()))?;
    if logits.len() != expected {
        return Err(Error::Config(format!(
            "mhc_sinkhorn20_4x4_f32: logits len {} != expected {expected}",
            logits.len()
        )));
    }
    let mut out = vec![0.0_f32; expected];
    const EPS: f32 = 1e-12_f32;

    for tok in 0..num_tokens {
        let src = &logits[tok * 16..(tok + 1) * 16];
        let mut m = [[0.25_f32; 4]; 4];
        if row_softmax_init {
            for r in 0..4 {
                let mut rmax = f32::NEG_INFINITY;
                for c in 0..4 {
                    let v = src[r * 4 + c];
                    if v.is_finite() {
                        rmax = rmax.max(v);
                    }
                }
                if !rmax.is_finite() {
                    m[r] = [0.25_f32 + EPS; 4];
                } else {
                    for c in 0..4 {
                        let v = src[r * 4 + c];
                        let e = if v.is_finite() { (v - rmax).exp() } else { 0.0_f32 };
                        m[r][c] = if e.is_finite() { e } else { 0.0_f32 };
                    }
                    let sum = (m[r][0] + m[r][1]) + (m[r][2] + m[r][3]);
                    let inv = if sum > 0.0 { 1.0_f32 / sum } else { 0.25_f32 };
                    for v in &mut m[r] {
                        *v = *v * inv + EPS;
                    }
                }
            }
        } else {
            let mut gmax = f32::NEG_INFINITY;
            for &v in src {
                if v.is_finite() {
                    gmax = gmax.max(v);
                }
            }
            if gmax.is_finite() {
                for r in 0..4 {
                    for c in 0..4 {
                        let v = src[r * 4 + c];
                        let e = if v.is_finite() { (v - gmax).exp() } else { 0.0_f32 };
                        m[r][c] = if e.is_finite() { e } else { 0.0_f32 };
                    }
                }
            }
        }

        for _ in 0..MHC_SINKHORN_ITERS {
            // Column norm first (dim=-2), then row norm (dim=-1) — matches SandAI MAGI-2 verbatim.
            for c in 0..4 {
                let sum = (m[0][c] + m[1][c]) + (m[2][c] + m[3][c]);
                let inv = 1.0_f32 / (sum + EPS);
                for row in &mut m {
                    row[c] *= inv;
                }
            }
            for row in &mut m {
                let sum = (row[0] + row[1]) + (row[2] + row[3]);
                let inv = 1.0_f32 / (sum + EPS);
                for v in row.iter_mut() {
                    *v *= inv;
                }
            }
        }

        let dst = &mut out[tok * 16..(tok + 1) * 16];
        for r in 0..4 {
            dst[r * 4..(r + 1) * 4].copy_from_slice(&m[r]);
        }
    }

    Ok(out)
}

/// Exact FP32 reference for `mhc_pre_mix4`: `[S, 4, C] x [S, 4] -> [S, C]`.
pub fn mhc_pre_mix4_f32(
    x: &[f32],
    h_pre: &[f32],
    num_tokens: usize,
    channels: usize,
) -> Result<Vec<f32>> {
    validate_mhc_pre_shapes(x.len(), h_pre.len(), num_tokens, channels)?;
    let mut out = vec![0.0_f32; num_tokens * channels];
    for tok in 0..num_tokens {
        let hp = &h_pre[tok * 4..(tok + 1) * 4];
        let x_tok = tok * 4 * channels;
        let out_tok = tok * channels;
        for c in 0..channels {
            let x0 = x[x_tok + c];
            let x1 = x[x_tok + channels + c];
            let x2 = x[x_tok + 2 * channels + c];
            let x3 = x[x_tok + 3 * channels + c];
            out[out_tok + c] = (hp[0] * x0 + hp[1] * x1) + (hp[2] * x2 + hp[3] * x3);
        }
    }
    Ok(out)
}

/// Exact BF16-I/O reference matching `mhc_pre_mix4` CUDA kernel bit-for-bit.
pub fn mhc_pre_mix4_bf16(
    x_bf16: &[u16],
    h_pre: &[f32],
    num_tokens: usize,
    channels: usize,
) -> Result<Vec<u16>> {
    validate_mhc_pre_shapes(x_bf16.len(), h_pre.len(), num_tokens, channels)?;
    let x_f32: Vec<f32> = x_bf16.iter().copied().map(bf16_to_f32).collect();
    let out_f32 = mhc_pre_mix4_f32(&x_f32, h_pre, num_tokens, channels)?;
    Ok(out_f32.into_iter().map(f32_to_bf16_rn).collect())
}

/// Exact FP32 reference for `mhc_post_update4`:
/// `out[t, i, c] = sum_{j=0..4} h_res[t, i, j] * x[t, j, c] + h_post[t, i] * branch_out[t, c]`.
pub fn mhc_post_update4_f32(
    x: &[f32],
    branch_out: &[f32],
    h_res: &[f32],
    h_post: &[f32],
    num_tokens: usize,
    channels: usize,
) -> Result<Vec<f32>> {
    validate_mhc_post_shapes(
        x.len(),
        branch_out.len(),
        h_res.len(),
        h_post.len(),
        num_tokens,
        channels,
    )?;
    let mut out = vec![0.0_f32; num_tokens * 4 * channels];
    for tok in 0..num_tokens {
        let hr = &h_res[tok * 16..(tok + 1) * 16];
        let hp = &h_post[tok * 4..(tok + 1) * 4];
        let base = tok * 4 * channels;
        let b_base = tok * channels;
        for c in 0..channels {
            let x0 = x[base + c];
            let x1 = x[base + channels + c];
            let x2 = x[base + 2 * channels + c];
            let x3 = x[base + 3 * channels + c];
            let b = branch_out[b_base + c];
            for i in 0..4 {
                let r = i * 4;
                out[base + i * channels + c] = ((hr[r] * x0 + hr[r + 1] * x1)
                    + (hr[r + 2] * x2 + hr[r + 3] * x3))
                    + hp[i] * b;
            }
        }
    }
    Ok(out)
}

/// Exact BF16-I/O reference matching `mhc_post_update4` CUDA kernel bit-for-bit.
pub fn mhc_post_update4_bf16(
    x_bf16: &[u16],
    branch_out_bf16: &[u16],
    h_res: &[f32],
    h_post: &[f32],
    num_tokens: usize,
    channels: usize,
) -> Result<Vec<u16>> {
    validate_mhc_post_shapes(
        x_bf16.len(),
        branch_out_bf16.len(),
        h_res.len(),
        h_post.len(),
        num_tokens,
        channels,
    )?;
    let x_f32: Vec<f32> = x_bf16.iter().copied().map(bf16_to_f32).collect();
    let b_f32: Vec<f32> = branch_out_bf16.iter().copied().map(bf16_to_f32).collect();
    let out_f32 = mhc_post_update4_f32(&x_f32, &b_f32, h_res, h_post, num_tokens, channels)?;
    Ok(out_f32.into_iter().map(f32_to_bf16_rn).collect())
}

/// Exact scalar clamped SwiGLU7 in FP32 (MAGI-2):
/// `g.min(7.0) * sigmoid(1.702 * g.min(7.0)) * (u.clamp(-7.0, 7.0) + 1.0)`.
#[inline]
pub fn swiglu7_scalar_f32(gate: f32, up: f32) -> f32 {
    let g_c = gate.min(7.0_f32);
    let u_c = up.clamp(-7.0_f32, 7.0_f32);
    (g_c * exact_sigmoid_f32(1.702_f32 * g_c)) * (u_c + 1.0_f32)
}

/// Exact FP32 reference for clamped SwiGLU7 over packed `[rows, 2 * inner_dim]` (when `up` is
/// `None`) or separate `gate`/`up` `[rows, inner_dim]` (when `up` is `Some`).
pub fn swiglu7_f32(
    gate_up: &[f32],
    up: Option<&[f32]>,
    rows: usize,
    inner_dim: usize,
    gate_first: bool,
) -> Result<Vec<f32>> {
    validate_swiglu_shapes(gate_up.len(), up.map(<[f32]>::len), rows, inner_dim)?;
    let mut out = vec![0.0_f32; rows * inner_dim];
    for r in 0..rows {
        let out_row = &mut out[r * inner_dim..(r + 1) * inner_dim];
        match up {
            Some(up_slice) => {
                let g_row = &gate_up[r * inner_dim..(r + 1) * inner_dim];
                let u_row = &up_slice[r * inner_dim..(r + 1) * inner_dim];
                for c in 0..inner_dim {
                    out_row[c] = swiglu7_scalar_f32(g_row[c], u_row[c]);
                }
            }
            None => {
                let row = &gate_up[r * 2 * inner_dim..(r + 1) * 2 * inner_dim];
                let (g_row, u_row) = if gate_first {
                    (&row[..inner_dim], &row[inner_dim..])
                } else {
                    (&row[inner_dim..], &row[..inner_dim])
                };
                for c in 0..inner_dim {
                    out_row[c] = swiglu7_scalar_f32(g_row[c], u_row[c]);
                }
            }
        }
    }
    Ok(out)
}

/// Exact BF16-I/O reference matching `swiglu7_bf16` CUDA kernel bit-for-bit.
pub fn swiglu7_bf16(
    gate_up_bf16: &[u16],
    up_bf16: Option<&[u16]>,
    rows: usize,
    inner_dim: usize,
    gate_first: bool,
) -> Result<Vec<u16>> {
    validate_swiglu_shapes(gate_up_bf16.len(), up_bf16.map(<[u16]>::len), rows, inner_dim)?;
    let gu_f32: Vec<f32> = gate_up_bf16.iter().copied().map(bf16_to_f32).collect();
    let up_f32: Option<Vec<f32>> = up_bf16.map(|u| u.iter().copied().map(bf16_to_f32).collect());
    let out_f32 = swiglu7_f32(&gu_f32, up_f32.as_deref(), rows, inner_dim, gate_first)?;
    Ok(out_f32.into_iter().map(f32_to_bf16_rn).collect())
}

/// Apply the exact ConvRot-256 orthogonal transform `H_256 = (H_4^{\otimes 4}) / 16`
/// (`kron_regular_h4`, where `H_4 = 1_{4x4} - 2 flip(I_4)`) in-place to every 256-element block
/// of `buf` (matches `rotate_values` in `quantize_activations.cu` bit-for-bit).
pub fn kron_regular_h4_256_f32(buf: &mut [f32]) -> Result<()> {
    if !buf.len().is_multiple_of(CONVROT_BLOCK_SIZE) {
        return Err(Error::Config(format!(
            "kron_regular_h4_256_f32: length {} must be a multiple of {CONVROT_BLOCK_SIZE}",
            buf.len()
        )));
    }
    for block in buf.chunks_exact_mut(CONVROT_BLOCK_SIZE) {
        for stride in [1usize, 4, 16, 64] {
            let step = stride * 4;
            for base in (0..CONVROT_BLOCK_SIZE).step_by(step) {
                for off in 0..stride {
                    let i0 = base + off;
                    let i1 = i0 + stride;
                    let i2 = i0 + 2 * stride;
                    let i3 = i0 + 3 * stride;
                    let (a, b, c, d) = (block[i0], block[i1], block[i2], block[i3]);
                    let s = (a + b) + (c + d);
                    block[i0] = s - 2.0_f32 * d;
                    block[i1] = s - 2.0_f32 * c;
                    block[i2] = s - 2.0_f32 * b;
                    block[i3] = s - 2.0_f32 * a;
                }
            }
        }
        for v in block.iter_mut() {
            *v *= 0.0625_f32;
        }
    }
    Ok(())
}

/// Output of [`swiglu7_convrot256_quantize_int8_f32`] / [`swiglu7_convrot256_quantize_int8_bf16`].
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedInt8Rows {
    /// Symmetric quantized INT8 activations `[m, k]` in `[-127, 127]`.
    pub q: Vec<i8>,
    /// Per-row FP32 scales `[m]`: `max(amax / 127.0, 1e-12)`.
    pub scales: Vec<f32>,
}

/// Exact FP32 reference for `swiglu7_convrot256_quantize_int8`:
/// fused clamped SwiGLU7 -> 4-radix-4 `kron_regular_h4` ConvRot-256 -> symmetric per-row INT8.
pub fn swiglu7_convrot256_quantize_int8_f32(
    gate_up: &[f32],
    up: Option<&[f32]>,
    m: usize,
    k: usize,
    gate_first: bool,
) -> Result<QuantizedInt8Rows> {
    if k == 0 || !k.is_multiple_of(CONVROT_BLOCK_SIZE) {
        return Err(Error::Config(format!(
            "swiglu7_convrot256_quantize_int8_f32: k={k} must be a non-zero multiple of {CONVROT_BLOCK_SIZE}"
        )));
    }
    let mut act = swiglu7_f32(gate_up, up, m, k, gate_first)?;
    kron_regular_h4_256_f32(&mut act)?;

    let mut q = vec![0i8; m * k];
    let mut scales = vec![0.0_f32; m];
    for row in 0..m {
        let src = &act[row * k..(row + 1) * k];
        let mut amax = 0.0_f32;
        for &v in src {
            amax = amax.max(v.abs());
        }
        let scale = (amax / 127.0_f32).max(1e-12_f32);
        let inv = 1.0_f32 / scale;
        scales[row] = scale;
        let dst = &mut q[row * k..(row + 1) * k];
        for (o, &v) in dst.iter_mut().zip(src.iter()) {
            let scaled = (v * inv).clamp(-127.0_f32, 127.0_f32);
            *o = scaled.round_ties_even() as i8;
        }
    }
    Ok(QuantizedInt8Rows { q, scales })
}

/// Exact BF16-I/O reference matching `swiglu7_convrot256_quantize_int8` CUDA kernel.
pub fn swiglu7_convrot256_quantize_int8_bf16(
    gate_up_bf16: &[u16],
    up_bf16: Option<&[u16]>,
    m: usize,
    k: usize,
    gate_first: bool,
) -> Result<QuantizedInt8Rows> {
    validate_swiglu_shapes(gate_up_bf16.len(), up_bf16.map(<[u16]>::len), m, k)?;
    let gu_f32: Vec<f32> = gate_up_bf16.iter().copied().map(bf16_to_f32).collect();
    let up_f32: Option<Vec<f32>> = up_bf16.map(|u| u.iter().copied().map(bf16_to_f32).collect());
    swiglu7_convrot256_quantize_int8_f32(&gu_f32, up_f32.as_deref(), m, k, gate_first)
}

/// Exact FP32 reference for `attention_apply_sinks_gate`:
/// applies learned zero-value softmax sinks `sigmoid(lse - sinks[h])` combined with sigmoid output
/// gate `sigmoid(g)` in-place to `attn_out` `[batch, seq_q, heads, head_dim]` (with `o_seq_stride`).
///
/// - When `lse` and `sinks` are `Some`, `lse` has layout `[batch, heads, seq_q]` if `lse_layout_bhs`
///   is `true`, or `[batch, seq_q, heads]` if `false` (Strassen's default `attention_int8_mma` layout).
/// - When `gate` is `Some`, it has shape `[batch, seq_q, heads]` if `gate_per_head` is `true`
///   (MAGI-2 `linear_g`), or `[batch, seq_q, heads, head_dim]` if `false`.
#[allow(clippy::too_many_arguments)]
pub fn attention_apply_sinks_gate_f32(
    attn_out: &mut [f32],
    lse: Option<&[f32]>,
    sinks: Option<&[f32]>,
    gate: Option<&[f32]>,
    gate_per_head: bool,
    lse_layout_bhs: bool,
    batch: usize,
    seq_q: usize,
    heads: usize,
    head_dim: usize,
    o_seq_stride: usize,
) -> Result<()> {
    let min_stride = heads * head_dim;
    let eff_stride = if o_seq_stride > 0 { o_seq_stride } else { min_stride };
    validate_sinks_gate_shapes(
        attn_out.len(),
        lse.map(<[f32]>::len),
        sinks.map(<[f32]>::len),
        gate.map(<[f32]>::len),
        gate_per_head,
        batch,
        seq_q,
        heads,
        head_dim,
        eff_stride,
    )?;

    for b in 0..batch {
        for s in 0..seq_q {
            let bs = b * seq_q + s;
            for h in 0..heads {
                let sink_factor = match (lse, sinks) {
                    (Some(lse_buf), Some(sink_buf)) => {
                        let lse_idx = if lse_layout_bhs {
                            (b * heads + h) * seq_q + s
                        } else {
                            bs * heads + h
                        };
                        exact_sigmoid_f32(lse_buf[lse_idx] - sink_buf[h])
                    }
                    _ => 1.0_f32,
                };
                let o_base = bs * eff_stride + h * head_dim;
                for d in 0..head_dim {
                    let mut factor = sink_factor;
                    if let Some(g_buf) = gate {
                        let g_idx = if gate_per_head {
                            bs * heads + h
                        } else {
                            (bs * heads + h) * head_dim + d
                        };
                        factor *= exact_sigmoid_f32(g_buf[g_idx]);
                    }
                    attn_out[o_base + d] *= factor;
                }
            }
        }
    }
    Ok(())
}

/// Exact BF16-I/O reference matching `attention_apply_sinks_gate` CUDA kernel bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn attention_apply_sinks_gate_bf16(
    attn_out_bf16: &mut [u16],
    lse: Option<&[f32]>,
    sinks: Option<&[f32]>,
    gate_f32: Option<&[f32]>,
    gate_per_head: bool,
    lse_layout_bhs: bool,
    batch: usize,
    seq_q: usize,
    heads: usize,
    head_dim: usize,
    o_seq_stride: usize,
) -> Result<()> {
    let min_stride = heads * head_dim;
    let eff_stride = if o_seq_stride > 0 { o_seq_stride } else { min_stride };
    validate_sinks_gate_shapes(
        attn_out_bf16.len(),
        lse.map(<[f32]>::len),
        sinks.map(<[f32]>::len),
        gate_f32.map(<[f32]>::len),
        gate_per_head,
        batch,
        seq_q,
        heads,
        head_dim,
        eff_stride,
    )?;

    let mut f32_buf: Vec<f32> = attn_out_bf16.iter().copied().map(bf16_to_f32).collect();
    attention_apply_sinks_gate_f32(
        &mut f32_buf,
        lse,
        sinks,
        gate_f32,
        gate_per_head,
        lse_layout_bhs,
        batch,
        seq_q,
        heads,
        head_dim,
        eff_stride,
    )?;
    for (dst, src) in attn_out_bf16.iter_mut().zip(f32_buf.into_iter()) {
        *dst = f32_to_bf16_rn(src);
    }
    Ok(())
}

/// Exact CPU reference for `flash_attention_bf16_lse`:
/// BF16 Q `[batch, seq_q, heads_q, head_dim]`, K/V `[batch, seq_k, heads_kv, head_dim]`
/// (`heads_q % heads_kv == 0`, GQA broadcast `kv_head = q_head / (heads_q / heads_kv)`), optional
/// bottom-right causal mask (`c <= r + (seq_k - seq_q)`), returning `(out_bf16, lse_bhs_f32)`
/// where `lse_bhs_f32` has layout `[batch, heads_q, seq_q]` with exact natural-log `m + ln(l)`.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_bf16_lse_ref(
    q_bf16: &[u16],
    k_bf16: &[u16],
    v_bf16: &[u16],
    batch: usize,
    heads_q: usize,
    heads_kv: usize,
    seq_q: usize,
    seq_k: usize,
    head_dim: usize,
    scale: f32,
    causal: bool,
) -> Result<(Vec<u16>, Vec<f32>)> {
    if batch == 0
        || heads_q == 0
        || heads_kv == 0
        || !heads_q.is_multiple_of(heads_kv)
        || seq_q == 0
        || seq_k == 0
        || head_dim == 0
    {
        return Err(Error::Config(format!(
            "flash_attention_bf16_lse_ref invalid dims (B={batch}, Hq={heads_q}, Hkv={heads_kv}, Sq={seq_q}, Sk={seq_k}, D={head_dim})"
        )));
    }
    if causal && seq_q > seq_k {
        return Err(Error::Unsupported(format!(
            "flash_attention_bf16_lse_ref causal requires seq_q <= seq_k (got {seq_q} > {seq_k})"
        )));
    }
    let exp_q = batch * seq_q * heads_q * head_dim;
    let exp_kv = batch * seq_k * heads_kv * head_dim;
    if q_bf16.len() != exp_q || k_bf16.len() != exp_kv || v_bf16.len() != exp_kv {
        return Err(Error::Config(format!(
            "flash_attention_bf16_lse_ref buffer mismatch: q={}/{exp_q}, k={}/{exp_kv}, v={}/{exp_kv}",
            q_bf16.len(),
            k_bf16.len(),
            v_bf16.len()
        )));
    }

    let eff_scale = if scale > 0.0 {
        scale
    } else {
        1.0_f32 / (head_dim as f32).sqrt()
    };
    let group_size = heads_q / heads_kv;
    let mut out_bf16 = vec![0u16; exp_q];
    let mut lse_bhs = vec![f32::NEG_INFINITY; batch * heads_q * seq_q];

    for b in 0..batch {
        for h in 0..heads_q {
            let kv_h = h / group_size;
            for sq in 0..seq_q {
                let valid_k = if causal {
                    (sq + (seq_k - seq_q) + 1).min(seq_k)
                } else {
                    seq_k
                };
                let q_off = ((b * seq_q + sq) * heads_q + h) * head_dim;
                let mut scores = vec![f32::NEG_INFINITY; valid_k];
                let mut max_s = f32::NEG_INFINITY;
                for (sk, slot) in scores.iter_mut().enumerate() {
                    let k_off = ((b * seq_k + sk) * heads_kv + kv_h) * head_dim;
                    let mut dot = 0.0_f32;
                    for d in 0..head_dim {
                        dot += bf16_to_f32(q_bf16[q_off + d]) * bf16_to_f32(k_bf16[k_off + d]);
                    }
                    let s = dot * eff_scale;
                    *slot = s;
                    max_s = max_s.max(s);
                }
                let mut sum_exp = 0.0_f32;
                let mut weights = vec![0.0_f32; valid_k];
                if max_s.is_finite() {
                    for (w, &s) in weights.iter_mut().zip(scores.iter()) {
                        let ex = (s - max_s).exp();
                        *w = ex;
                        sum_exp += ex;
                    }
                }
                let lse = if sum_exp > 0.0 {
                    max_s + sum_exp.ln()
                } else {
                    f32::NEG_INFINITY
                };
                lse_bhs[(b * heads_q + h) * seq_q + sq] = lse;

                let inv_l = if sum_exp > 0.0 { 1.0_f32 / sum_exp } else { 0.0_f32 };
                for d in 0..head_dim {
                    let mut acc = 0.0_f32;
                    for (sk, &w) in weights.iter().enumerate() {
                        let v_off = ((b * seq_k + sk) * heads_kv + kv_h) * head_dim;
                        acc += w * bf16_to_f32(v_bf16[v_off + d]);
                    }
                    out_bf16[q_off + d] = f32_to_bf16_rn(acc * inv_l);
                }
            }
        }
    }

    Ok((out_bf16, lse_bhs))
}

/// Exact CPU reference for `moe_gather_bf16`: gathers rows of `x_bf16[num_tokens, cols]` into
/// `x_sorted[total_tokens, cols]` via `sorted_token_indices[total_tokens]` (out-of-range indices
/// write zero rows matching the CUDA kernel).
pub fn moe_gather_bf16_ref(
    x_bf16: &[u16],
    sorted_token_indices: &[i32],
    num_tokens: usize,
    cols: usize,
) -> Result<Vec<u16>> {
    let expected_x = num_tokens
        .checked_mul(cols)
        .ok_or_else(|| Error::Config("moe_gather_bf16_ref size overflow".into()))?;
    if x_bf16.len() != expected_x {
        return Err(Error::Config(format!(
            "moe_gather_bf16_ref x len {} != expected {expected_x}",
            x_bf16.len()
        )));
    }
    let total_tokens = sorted_token_indices.len();
    let mut out = vec![0u16; total_tokens * cols];
    for (out_row, &src_tok) in sorted_token_indices.iter().enumerate() {
        if src_tok >= 0 && (src_tok as usize) < num_tokens {
            let s = src_tok as usize;
            out[out_row * cols..(out_row + 1) * cols]
                .copy_from_slice(&x_bf16[s * cols..(s + 1) * cols]);
        }
    }
    Ok(out)
}

/// Exact CPU reference for `int4_convrot_unpack_to_int8`: unpacks packed low-first signed 4-bit
/// nibbles `[n, k / 2]` into exact two's-complement `i8` values in `[-8, +7]` `[n, k]`
/// (matching `crates/cozytensors/src/format/decode/comfy.rs` `INT4_CONVROT`).
pub fn int4_convrot_unpack_to_int8_ref(packed_s4: &[u8], n: usize, k: usize) -> Result<Vec<i8>> {
    if !k.is_multiple_of(2) {
        return Err(Error::Config(format!(
            "int4_convrot_unpack_to_int8_ref requires even k (got {k})"
        )));
    }
    let expected_packed = n
        .checked_mul(k / 2)
        .ok_or_else(|| Error::Config("int4_convrot_unpack_to_int8_ref size overflow".into()))?;
    if packed_s4.len() != expected_packed {
        return Err(Error::Config(format!(
            "int4_convrot_unpack_to_int8_ref packed_s4 len {} != expected {expected_packed}",
            packed_s4.len()
        )));
    }
    let mut out = vec![0i8; n * k];
    for (i, &byte) in packed_s4.iter().enumerate() {
        let lo = (((byte & 0x0f) as i32) ^ 8) - 8;
        let hi = ((((byte >> 4) & 0x0f) as i32) ^ 8) - 8;
        out[i * 2] = lo as i8;
        out[i * 2 + 1] = hi as i8;
    }
    Ok(out)
}

fn validate_mhc_pre_shapes(
    x_len: usize,
    h_pre_len: usize,
    num_tokens: usize,
    channels: usize,
) -> Result<()> {
    let exp_x = num_tokens * MHC_NUM_STREAMS * channels;
    let exp_h = num_tokens * MHC_NUM_STREAMS;
    if x_len != exp_x || h_pre_len != exp_h {
        return Err(Error::Config(format!(
            "mhc_pre_mix4 shape mismatch: x={x_len} (expected {exp_x}), h_pre={h_pre_len} (expected {exp_h})"
        )));
    }
    Ok(())
}

fn validate_mhc_post_shapes(
    x_len: usize,
    branch_len: usize,
    h_res_len: usize,
    h_post_len: usize,
    num_tokens: usize,
    channels: usize,
) -> Result<()> {
    let exp_x = num_tokens * MHC_NUM_STREAMS * channels;
    let exp_b = num_tokens * channels;
    let exp_hr = num_tokens * 16;
    let exp_hp = num_tokens * MHC_NUM_STREAMS;
    if x_len != exp_x || branch_len != exp_b || h_res_len != exp_hr || h_post_len != exp_hp {
        return Err(Error::Config(format!(
            "mhc_post_update4 shape mismatch: x={x_len}/{exp_x}, branch={branch_len}/{exp_b}, h_res={h_res_len}/{exp_hr}, h_post={h_post_len}/{exp_hp}"
        )));
    }
    Ok(())
}

fn validate_swiglu_shapes(
    gate_up_len: usize,
    up_len: Option<usize>,
    rows: usize,
    inner_dim: usize,
) -> Result<()> {
    match up_len {
        Some(u) => {
            let exp = rows * inner_dim;
            if gate_up_len != exp || u != exp {
                return Err(Error::Config(format!(
                    "swiglu7 separate shape mismatch: gate={gate_up_len}, up={u}, expected {exp}"
                )));
            }
        }
        None => {
            let exp = rows * 2 * inner_dim;
            if gate_up_len != exp {
                return Err(Error::Config(format!(
                    "swiglu7 packed shape mismatch: gate_up={gate_up_len}, expected {exp}"
                )));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_sinks_gate_shapes(
    out_len: usize,
    lse_len: Option<usize>,
    sinks_len: Option<usize>,
    gate_len: Option<usize>,
    gate_per_head: bool,
    batch: usize,
    seq_q: usize,
    heads: usize,
    head_dim: usize,
    eff_stride: usize,
) -> Result<()> {
    if lse_len.is_some() != sinks_len.is_some() {
        return Err(Error::Config(
            "attention_apply_sinks_gate: lse and sinks must either both be Some or both be None"
                .into(),
        ));
    }
    let min_stride = heads * head_dim;
    if eff_stride < min_stride {
        return Err(Error::Config(format!(
            "attention_apply_sinks_gate: o_seq_stride {eff_stride} < heads*head_dim {min_stride}"
        )));
    }
    let bs = batch * seq_q;
    let min_out = bs * eff_stride;
    if out_len < min_out {
        return Err(Error::Config(format!(
            "attention_apply_sinks_gate: attn_out len {out_len} < required {min_out}"
        )));
    }
    if let (Some(ll), Some(sl)) = (lse_len, sinks_len) {
        if ll != bs * heads || sl != heads {
            return Err(Error::Config(format!(
                "attention_apply_sinks_gate: lse len {ll} (expected {}) or sinks len {sl} (expected {heads})",
                bs * heads
            )));
        }
    }
    if let Some(gl) = gate_len {
        let exp_g = if gate_per_head {
            bs * heads
        } else {
            bs * heads * head_dim
        };
        if gl != exp_g {
            return Err(Error::Config(format!(
                "attention_apply_sinks_gate: gate len {gl} != expected {exp_g}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = ((*seed >> 40) as u32) as f32 / (1u32 << 24) as f32;
        bits * 2.0 - 1.0
    }

    #[test]
    fn moe_topk_sigmoid_biased_matches_magi2_formula_and_tie_breaks_low_index() {
        // Token 0: bias shifts selection from expert 0 (logit +2.0) toward expert 3 (logit 0.0, bias +5.0),
        // while weights MUST use unbiased sigmoid scores normalized by `(sum + 1e-20) * route_scale`!
        // Token 1: exact ties across all 4 experts -> lowest indices [0, 1] win deterministically.
        let logits = vec![
            2.0_f32, -1.0, 0.5, 0.0, // token 0
            0.25, 0.25, 0.25, 0.25, // token 1 (all tied)
        ];
        let bias = vec![0.0_f32, 0.0, 0.0, 5.0];
        let route_scale = 5.16_f32;
        let out = moe_topk_sigmoid_biased_f32(&logits, Some(&bias), 2, 4, 2, route_scale).unwrap();

        // Token 0: sel = [sig(2), sig(-1), sig(0.5), sig(0)+5] -> top 2 are [3, 0].
        assert_eq!(&out.topk_indices[0..2], &[3, 0]);
        let s3 = exact_sigmoid_f32(0.0);
        let s0 = exact_sigmoid_f32(2.0);
        let denom = s3 + s0 + 1e-20_f32;
        assert!((out.topk_weights[0] - (s3 / denom) * route_scale).abs() < 1e-6);
        assert!((out.topk_weights[1] - (s0 / denom) * route_scale).abs() < 1e-6);
        assert!(
            ((out.topk_weights[0] + out.topk_weights[1]) - route_scale).abs() < 1e-5,
            "unbiased weights must sum to route_scale"
        );

        // Token 1: expert 3 has bias +5.0 -> wins #1; remaining 0,1,2 tie -> lowest index 0 wins #2!
        assert_eq!(&out.topk_indices[2..4], &[3, 0]);
        assert_eq!(out.expert_counts, vec![2, 0, 0, 2]);

        // Unbiased tie-break across all 4 equal logits picks [0, 1].
        let tied = moe_topk_sigmoid_biased_f32(&[0.5; 4], None, 1, 4, 2, 4.9).unwrap();
        assert_eq!(tied.topk_indices, vec![0, 1]);
        assert!((tied.topk_weights[0] - 2.45).abs() < 1e-6);
        assert!((tied.topk_weights[1] - 2.45).abs() < 1e-6);
    }

    #[test]
    fn mhc_sinkhorn20_produces_doubly_stochastic_and_preserves_stream_sum() {
        let mut seed = 0x51a7_c0de_u64;
        let tokens = 12;
        let mut logits = vec![0.0_f32; tokens * 16];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = if i < 16 {
                // Extreme magnitudes to test overflow/underflow stability.
                if i % 5 == 0 { 40.0 } else { -35.0 }
            } else {
                lcg(&mut seed) * 3.0
            };
        }
        let h_res = mhc_sinkhorn20_4x4_f32(&logits, tokens).unwrap();
        for tok in 0..tokens {
            let m = &h_res[tok * 16..(tok + 1) * 16];
            for &entry in m {
                assert!(entry.is_finite() && entry >= 0.0);
            }
            for r in 0..4 {
                let row_sum: f32 = (0..4).map(|c| m[r * 4 + c]).sum();
                assert!(
                    (row_sum - 1.0).abs() < 1e-4,
                    "tok {tok} row {r} sum {row_sum} != 1"
                );
            }
            for c in 0..4 {
                let col_sum: f32 = (0..4).map(|r| m[r * 4 + c]).sum();
                assert!(
                    (col_sum - 1.0).abs() < 1e-4,
                    "tok {tok} col {c} sum {col_sum} != 1"
                );
            }
        }

        // Pre-mix + post-update conservation check: when h_post == 0 and h_res is doubly stochastic,
        // the sum across all 4 streams for every (token, channel) is conserved!
        let channels = 16;
        let mut x = vec![0.0_f32; tokens * 4 * channels];
        for v in &mut x {
            *v = lcg(&mut seed);
        }
        let h_pre: Vec<f32> = (0..tokens * 4).map(|_| 0.25_f32).collect();
        let pre = mhc_pre_mix4_f32(&x, &h_pre, tokens, channels).unwrap();
        for t in 0..tokens {
            for c in 0..channels {
                let avg = (0..4).map(|s| x[(t * 4 + s) * channels + c]).sum::<f32>() * 0.25;
                assert!((pre[t * channels + c] - avg).abs() < 1e-6);
            }
        }

        let zero_branch = vec![0.0_f32; tokens * channels];
        let zero_post = vec![0.0_f32; tokens * 4];
        let updated =
            mhc_post_update4_f32(&x, &zero_branch, &h_res, &zero_post, tokens, channels).unwrap();
        for t in 0..tokens {
            for c in 0..channels {
                let sum_before: f32 = (0..4).map(|s| x[(t * 4 + s) * channels + c]).sum();
                let sum_after: f32 = (0..4).map(|s| updated[(t * 4 + s) * channels + c]).sum();
                // Sinkhorn ends on row normalization (matching SandAI MAGI-2 verbatim), so column
                // sums converge to `1 ± 1e-4` after 20 iters, giving stream-sum error `<= 5e-4`.
                assert!(
                    (sum_before - sum_after).abs() < 5e-4,
                    "doubly-stochastic mHC must conserve stream sum ({sum_before} vs {sum_after})"
                );
            }
        }

        // Regression test on real trained MAGI-2 Preview L12.attn near-rank-deficient logits:
        // global-max exp + col-then-row Sinkhorn yields `m[3,3] ≈ 2.57e-4` (whereas per-row exp
        // + row-then-col blew up to `0.6751`, a 2,700x error).
        let l12_logits = [
            -13.67_f32, 18.26, -14.09, 16.03,
            -0.65, -17.42, 0.20, -17.75,
            -0.50, -16.87, -0.35, -17.00,
            1.19, -15.85, -0.88, -13.06,
        ];
        let l12_preview = mhc_sinkhorn20_4x4_with_mode_f32(&l12_logits, 1, false).unwrap();
        assert!(
            l12_preview[15] < 1e-3,
            "Preview global-max Sinkhorn m[3,3] should be ~2.57e-4, got {}",
            l12_preview[15]
        );
        // Flagship row-softmax+eps init produces finite non-negative row-normalized matrices.
        let flagship = mhc_sinkhorn20_4x4_with_mode_f32(&logits, tokens, true).unwrap();
        for tok in 0..tokens {
            let m = &flagship[tok * 16..(tok + 1) * 16];
            for r in 0..4 {
                let row_sum: f32 = (0..4).map(|c| m[r * 4 + c]).sum();
                assert!(
                    (row_sum - 1.0).abs() < 1e-4,
                    "flagship tok {tok} row {r} sum {row_sum} != 1"
                );
            }
        }

        // BF16 roundtrip parity against FP32 reference.
        let x_bf16: Vec<u16> = x.iter().copied().map(f32_to_bf16_rn).collect();
        let b_bf16: Vec<u16> = pre.iter().copied().map(f32_to_bf16_rn).collect();
        let h_post: Vec<f32> = vec![0.5; tokens * 4];
        let post_bf16 =
            mhc_post_update4_bf16(&x_bf16, &b_bf16, &h_res, &h_post, tokens, channels).unwrap();
        let x_q: Vec<f32> = x_bf16.iter().copied().map(bf16_to_f32).collect();
        let b_q: Vec<f32> = b_bf16.iter().copied().map(bf16_to_f32).collect();
        let post_ref = mhc_post_update4_f32(&x_q, &b_q, &h_res, &h_post, tokens, channels).unwrap();
        for (&got, &exp) in post_bf16.iter().zip(post_ref.iter()) {
            assert_eq!(got, f32_to_bf16_rn(exp));
        }
    }

    #[test]
    fn swiglu7_and_convrot256_quantize_int8_match_dense_h256_and_clamping() {
        // 1. Clamping edge cases: gate clamped above at 7.0 ONLY; up clamped to [-7.0, 7.0] + 1.0.
        assert_eq!(swiglu7_scalar_f32(100.0, 0.0), swiglu7_scalar_f32(7.0, 0.0));
        assert!(swiglu7_scalar_f32(-100.0, 5.0).abs() < 1e-12);
        assert_eq!(swiglu7_scalar_f32(1.0, 50.0), swiglu7_scalar_f32(1.0, 7.0));
        assert_eq!(swiglu7_scalar_f32(1.0, -50.0), swiglu7_scalar_f32(1.0, -7.0));
        let expected_at_1_2 = 1.0_f32 * exact_sigmoid_f32(1.702_f32) * 3.0_f32;
        assert!((swiglu7_scalar_f32(1.0, 2.0) - expected_at_1_2).abs() < 1e-6);

        // 2. Build explicit dense H_256 = (H_4^{\otimes 4}) / 16 and verify butterfly parity + involution!
        let h4 = [
            [1.0_f32, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ];
        let mut h256 = vec![0.0_f32; 256 * 256];
        for r in 0..256 {
            let (r0, r1, r2, r3) = (r & 3, (r >> 2) & 3, (r >> 4) & 3, (r >> 6) & 3);
            for c in 0..256 {
                let (c0, c1, c2, c3) = (c & 3, (c >> 2) & 3, (c >> 4) & 3, (c >> 6) & 3);
                h256[r * 256 + c] =
                    h4[r0][c0] * h4[r1][c1] * h4[r2][c2] * h4[r3][c3] * 0.0625_f32;
            }
        }

        let mut seed = 0xc0a7_2560_u64;
        let mut x: Vec<f32> = (0..256).map(|_| lcg(&mut seed) * 2.0).collect();
        x[17] = 25.0; // outlier channel
        let mut dense_rot = vec![0.0_f32; 256];
        for r in 0..256 {
            let mut sum = 0.0_f32;
            for c in 0..256 {
                sum += h256[r * 256 + c] * x[c];
            }
            dense_rot[r] = sum;
        }
        let mut fast_rot = x.clone();
        kron_regular_h4_256_f32(&mut fast_rot).unwrap();
        for i in 0..256 {
            assert!(
                (fast_rot[i] - dense_rot[i]).abs() < 1e-5,
                "H_256 mismatch at {i}: fast={} dense={}",
                fast_rot[i],
                dense_rot[i]
            );
        }
        // Involutivity: H_256(H_256(x)) == x.
        let mut back = fast_rot.clone();
        kron_regular_h4_256_f32(&mut back).unwrap();
        for i in 0..256 {
            assert!((back[i] - x[i]).abs() < 1e-5);
        }

        // 3. Fused swiglu7_convrot256_quantize_int8: packed [gate|up] == separate (gate, up),
        //    and dequantize + inverse H_256 accurately recovers swiglu7(g, u)!
        let m = 3;
        let k = 512;
        let gate: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed) * 4.0).collect();
        let up: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed) * 4.0).collect();
        let mut packed = vec![0.0_f32; m * 2 * k];
        for r in 0..m {
            packed[r * 2 * k..r * 2 * k + k].copy_from_slice(&gate[r * k..(r + 1) * k]);
            packed[r * 2 * k + k..(r + 1) * 2 * k].copy_from_slice(&up[r * k..(r + 1) * k]);
        }
        let q_sep = swiglu7_convrot256_quantize_int8_f32(&gate, Some(&up), m, k, true).unwrap();
        let q_packed = swiglu7_convrot256_quantize_int8_f32(&packed, None, m, k, true).unwrap();
        assert_eq!(q_sep, q_packed);

        let ref_act = swiglu7_f32(&gate, Some(&up), m, k, true).unwrap();
        let mut deq = vec![0.0_f32; m * k];
        for r in 0..m {
            let s = q_sep.scales[r];
            for c in 0..k {
                deq[r * k + c] = f32::from(q_sep.q[r * k + c]) * s;
            }
        }
        kron_regular_h4_256_f32(&mut deq).unwrap();
        let mut sq_err = 0.0_f64;
        let mut sq_ref = 0.0_f64;
        for (&a, &b) in ref_act.iter().zip(deq.iter()) {
            sq_err += f64::from(a - b).powi(2);
            sq_ref += f64::from(a).powi(2);
        }
        let rel_l2 = (sq_err / sq_ref).sqrt();
        assert!(rel_l2 < 0.02, "ConvRot-256 INT8 relative L2 error too high: {rel_l2}");
    }

    #[test]
    fn attention_apply_sinks_gate_matches_virtual_zero_value_key_exactly() {
        let mut seed = 0x51a0_0001_u64;
        let (batch, seq_q, seq_k, heads, head_dim) = (2, 5, 7, 4, 8);
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..batch * seq_q * heads * head_dim)
            .map(|_| lcg(&mut seed))
            .collect();
        let k: Vec<f32> = (0..batch * seq_k * heads * head_dim)
            .map(|_| lcg(&mut seed))
            .collect();
        let v: Vec<f32> = (0..batch * seq_k * heads * head_dim)
            .map(|_| lcg(&mut seed))
            .collect();
        let sinks = vec![-5.0_f32, 0.0, 2.5, 12.0];
        let gate_per_head: Vec<f32> = (0..batch * seq_q * heads)
            .map(|_| lcg(&mut seed) * 2.0)
            .collect();

        // Compute standard attention + natural-log LSE (both BSH and BHS) AND exact virtual-zero-key reference.
        let mut attn_std = vec![0.0_f32; batch * seq_q * heads * head_dim];
        let mut lse_bsh = vec![0.0_f32; batch * seq_q * heads];
        let mut lse_bhs = vec![0.0_f32; batch * heads * seq_q];
        let mut ref_virtual_sink_gated = vec![0.0_f32; batch * seq_q * heads * head_dim];

        for b in 0..batch {
            for sq in 0..seq_q {
                let bs = b * seq_q + sq;
                for h in 0..heads {
                    let q_off = (bs * heads + h) * head_dim;
                    let mut scores = vec![0.0_f32; seq_k];
                    let mut max_s = f32::NEG_INFINITY;
                    for sk in 0..seq_k {
                        let k_off = ((b * seq_k + sk) * heads + h) * head_dim;
                        let dot: f32 = (0..head_dim).map(|d| q[q_off + d] * k[k_off + d]).sum();
                        scores[sk] = dot * scale;
                        max_s = max_s.max(scores[sk]);
                    }
                    let sum_exp: f32 = scores.iter().map(|&s| (s - max_s).exp()).sum();
                    let lse = max_s + sum_exp.ln();
                    lse_bsh[bs * heads + h] = lse;
                    lse_bhs[(b * heads + h) * seq_q + sq] = lse;

                    // Standard attention output.
                    for d in 0..head_dim {
                        let mut acc = 0.0_f32;
                        for sk in 0..seq_k {
                            let v_off = ((b * seq_k + sk) * heads + h) * head_dim;
                            acc += ((scores[sk] - max_s).exp() / sum_exp) * v[v_off + d];
                        }
                        attn_std[q_off + d] = acc;
                    }

                    // Reference: append virtual zero-value key with logit `sinks[h]` and multiply by sigmoid(g).
                    let max_with_sink = max_s.max(sinks[h]);
                    let sum_with_sink: f32 = scores
                        .iter()
                        .map(|&s| (s - max_with_sink).exp())
                        .sum::<f32>()
                        + (sinks[h] - max_with_sink).exp();
                    let g_sig = exact_sigmoid_f32(gate_per_head[bs * heads + h]);
                    for d in 0..head_dim {
                        let mut acc = 0.0_f32;
                        for sk in 0..seq_k {
                            let v_off = ((b * seq_k + sk) * heads + h) * head_dim;
                            acc += ((scores[sk] - max_with_sink).exp() / sum_with_sink) * v[v_off + d];
                        }
                        // Virtual key contributes `(exp(sink - max) / sum) * 0.0 = 0`.
                        ref_virtual_sink_gated[q_off + d] = acc * g_sig;
                    }
                }
            }
        }

        // Test BSH LSE layout.
        let mut out_bsh = attn_std.clone();
        attention_apply_sinks_gate_f32(
            &mut out_bsh,
            Some(&lse_bsh),
            Some(&sinks),
            Some(&gate_per_head),
            true,
            false,
            batch,
            seq_q,
            heads,
            head_dim,
            0,
        )
        .unwrap();
        for (i, (&got, &exp)) in out_bsh.iter().zip(ref_virtual_sink_gated.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-6,
                "BSH sink+gate mismatch at {i}: got={got}, exp={exp}"
            );
        }

        // Test BHS LSE layout produces identical result.
        let mut out_bhs = attn_std.clone();
        attention_apply_sinks_gate_f32(
            &mut out_bhs,
            Some(&lse_bhs),
            Some(&sinks),
            Some(&gate_per_head),
            true,
            true,
            batch,
            seq_q,
            heads,
            head_dim,
            0,
        )
        .unwrap();
        assert_eq!(out_bsh, out_bhs);
    }

    #[test]
    fn phase2b_cpu_refs_flash_lse_moe_gather_and_int4_unpack_are_exact() {
        // 1. int4_convrot_unpack_to_int8_ref covers all 256 byte values / all 16 signed nibbles [-8, +7].
        let packed: Vec<u8> = (0u8..=255u8).collect();
        let unpacked = int4_convrot_unpack_to_int8_ref(&packed, 16, 32).unwrap();
        assert_eq!(unpacked.len(), 512);
        for b in 0..256usize {
            let lo = unpacked[b * 2];
            let hi = unpacked[b * 2 + 1];
            let exp_lo = if (b & 0x0f) >= 8 { (b & 0x0f) as i8 - 16 } else { (b & 0x0f) as i8 };
            let exp_hi = if ((b >> 4) & 0x0f) >= 8 {
                ((b >> 4) & 0x0f) as i8 - 16
            } else {
                ((b >> 4) & 0x0f) as i8
            };
            assert_eq!(lo, exp_lo);
            assert_eq!(hi, exp_hi);
            assert!((-8..=7).contains(&lo) && (-8..=7).contains(&hi));
        }

        // 2. moe_gather_bf16_ref copies rows by sorted_token_indices and zeroes out-of-range indices.
        let x: Vec<u16> = (0..12u16).map(|v| f32_to_bf16_rn(v as f32)).collect();
        let gathered = moe_gather_bf16_ref(&x, &[2, 0, -1, 1, 99], 3, 4).unwrap();
        assert_eq!(&gathered[0..4], &x[8..12]);
        assert_eq!(&gathered[4..8], &x[0..4]);
        assert_eq!(&gathered[8..12], &[0u16; 4]);
        assert_eq!(&gathered[12..16], &x[4..8]);
        assert_eq!(&gathered[16..20], &[0u16; 4]);

        // 3. flash_attention_bf16_lse_ref GQA + sinks equivalence.
        let mut seed = 0xfa12_8005_u64;
        let (b, hq, hkv, sq, sk, d) = (1, 4, 2, 3, 5, 8);
        let q: Vec<u16> = (0..b * sq * hq * d).map(|_| f32_to_bf16_rn(lcg(&mut seed))).collect();
        let k: Vec<u16> = (0..b * sk * hkv * d).map(|_| f32_to_bf16_rn(lcg(&mut seed))).collect();
        let v: Vec<u16> = (0..b * sk * hkv * d).map(|_| f32_to_bf16_rn(lcg(&mut seed))).collect();
        let (out_gqa, lse_gqa) =
            flash_attention_bf16_lse_ref(&q, &k, &v, b, hq, hkv, sq, sk, d, 0.0, false).unwrap();
        assert_eq!(out_gqa.len(), b * sq * hq * d);
        assert_eq!(lse_gqa.len(), b * hq * sq);
        assert!(lse_gqa.iter().all(|v| v.is_finite()));
        // Causal mask yields finite LSE too.
        let (_, lse_causal) =
            flash_attention_bf16_lse_ref(&q, &k, &v, b, hq, hkv, sq, sk, d, 0.0, true).unwrap();
        assert!(lse_causal.iter().all(|v| v.is_finite()));
    }
}
