//! Pure Ideogram 4.6 dev DiT mathematics (9.282B params; 529 canonical Diffusers split tensors
//! or 461 Comfy fused tensors) authored directly on `strassen::author::Net`.
//!
//! One single forward definition drives:
//! - Weight binding validation & `DitArchitecture` manifest/block-group derivation,
//! - Kernel selection, liveness arena layout, 4-regime residency planning, schedule verification,
//! - Live CPU & CUDA execution via `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, RwLock};

use strassen::DType;
use strassen::adapter::{LoraDelta, LoraSet};
use strassen::author::{
    AuthorError, AuthorResult, MemoryWeightResolver, Net, Value, WeightMeta, WeightResolver,
    WeightSlot, decode_f32_slice, encode_f32_slice,
};
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, ExecError, ExecOutput,
    LiveExecBackend, OomStepDownRunner, OpGraph, OpKind, PlanLadder, ResidencyMode,
    StepDownAttempt, StepDownOutcome, StepDownReceipt, TensorDesc, ValId, WeightByteSource,
    WeightEncoding,
};
use strassen::kernels::QuantLane;
use strassen::models::{BlockGroupKind, BlockGroupSpec, ExpectedTensor};
use strassen::{Error, Result};
use tensorfs::ExecLayout;
use tensorfs::format::{Body, Dtype as CozyDtype};
use tensorfs::store::Checkpoint;

use crate::config::{IDEOGRAM46_IMAGE_POSITION_OFFSET, Ideogram46Config, ideogram46_tensor_lane};

// ============================================================================
// Timestep Sinusoid & FP64 Interleaved 3D MRoPE Position IDs / Tables
// ============================================================================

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

/// Encode Ideogram 4.6 sin-first sinusoidal timestep embeddings directly into `dtype` bytes.
pub fn ideogram46_sinusoidal_embedding_bytes(
    t_unit: &[f32],
    dim: usize,
    dtype: DType,
) -> Result<Vec<u8>> {
    let vals = ideogram46_sinusoidal_embedding_f32(t_unit, dim);
    encode_f32_slice(&vals, dtype).map_err(|e| Error::Config(e.to_string()))
}

/// Build `(t, h, w)` position IDs for reference image grids anchored at `start_position = num_text`,
/// matching `pipeline_ideogram4_6.py::_reference_position_ids`.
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

        let mut angles = vec![0.0_f64; half];
        for i in 0..half {
            angles[i] = pt_f * inv_freq[i];
        }
        for k in 0..mrope_section[1] {
            let idx = 1 + 3 * k;
            if idx < half {
                angles[idx] = ph_f * inv_freq[idx];
            }
        }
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

/// Compute and encode FP32 `(cos_bytes, sin_bytes)` ready for `CudaExecBackend` graph inputs.
pub fn ideogram46_encode_mrope_cos_sin_f32(
    cfg: &Ideogram46Config,
    positions: &[[i64; 3]],
) -> Result<(Vec<u8>, Vec<u8>)> {
    let (cos, sin) = ideogram46_compute_mrope_cos_sin(
        positions,
        cfg.head_dim(),
        cfg.rope_theta,
        cfg.mrope_section,
    );
    Ok((
        encode_f32_slice(&cos, DType::F32).map_err(|e| Error::Config(e.to_string()))?,
        encode_f32_slice(&sin, DType::F32).map_err(|e| Error::Config(e.to_string()))?,
    ))
}

// ============================================================================
// Pure Ideogram 4.6 Forward Mathematics on `strassen::author::Net`
// ============================================================================

/// Replicate a tensor along `axis` `count` times via O(log2(count)) `concat` so every binary
/// elementwise op operates on exact matching shapes on both CPU and CUDA.
fn repeat_axis<'p>(net: &Net<'p>, x: Value<'p>, axis: usize, count: usize) -> AuthorResult<Value<'p>> {
    if count <= 1 {
        return Ok(x);
    }
    let (mut parts, mut cur, mut rem) = (Vec::new(), x, count);
    while rem > 0 {
        if rem & 1 == 1 {
            parts.push(cur);
        }
        rem >>= 1;
        if rem > 0 {
            cur = net.concat(&[cur, cur], axis)?;
        }
    }
    if parts.len() == 1 {
        Ok(parts[0])
    } else {
        net.concat(&parts, axis)
    }
}

/// Broadcast a `[B, D]` modulation vector to `[B, seq, D]`.
fn broadcast_bd_to_bsd<'p>(net: &Net<'p>, v: Value<'p>, seq: usize) -> AuthorResult<Value<'p>> {
    let shape = net.shape(v)?;
    let (b, d) = (shape[0], shape[1]);
    let expanded = net.reshape(v, [b, 1, d])?;
    repeat_axis(net, expanded, 1, seq)
}

/// Broadcast a `[1, D]` static indicator row to `[B, seq, D]`.
fn broadcast_1d_to_bsd<'p>(
    net: &Net<'p>,
    row: Value<'p>,
    b: usize,
    seq: usize,
) -> AuthorResult<Value<'p>> {
    let d = net.shape(row)?[1];
    let r = net.reshape(row, [1, 1, d])?;
    let rb = repeat_axis(net, r, 0, b)?;
    repeat_axis(net, rb, 1, seq)
}

/// Exact overflow-safe `tanh(x) = 2 * sigmoid(2 * x) - 1` using `TwoSigmoid`.
fn tanh_via_two_sigmoid<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    ones_like_x: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let two_x = net.scale(x, 2.0)?;
    let two_sig = net.two_sigmoid(two_x)?;
    net.subtract(two_sig, ones_like_x)
}

/// Precomputed per-modality indicator sums (`[1, emb_dim]` in activation dtype) derived from
/// the 2-row modality lookup tables `embed_image_indicator.weight` (`[2, emb_dim]`) and
/// `reference_latent_indicator.weight` (`[2, emb_dim]`):
/// - `text_ind = embed_image_indicator[0] + reference_latent_indicator[0]`
/// - `ref_ind  = embed_image_indicator[0] + reference_latent_indicator[1]`
/// - `img_ind  = embed_image_indicator[1] + reference_latent_indicator[0]`
#[derive(Debug, Clone)]
pub struct Ideogram46IndicatorBytes {
    pub text_ind: Vec<u8>,
    pub ref_ind: Vec<u8>,
    pub img_ind: Vec<u8>,
}

/// Compute per-modality `[1, emb_dim]` indicator vectors from raw FP32 `[2, emb_dim]` tables.
pub fn compute_ideogram46_indicators_from_f32(
    img_ind: &[f32],
    ref_ind: &[f32],
    emb_dim: usize,
    activation_dtype: DType,
) -> Result<Ideogram46IndicatorBytes> {
    let want = 2 * emb_dim;
    if img_ind.len() != want || ref_ind.len() != want {
        return Err(Error::Config(format!(
            "Ideogram 4.6 indicator tables must have len {want} ([2, {emb_dim}]), got {} and {}",
            img_ind.len(),
            ref_ind.len()
        )));
    }
    let sum_pair = |img_row: usize, ref_row: usize| -> Result<Vec<u8>> {
        let vals: Vec<f32> = (0..emb_dim)
            .map(|i| img_ind[img_row * emb_dim + i] + ref_ind[ref_row * emb_dim + i])
            .collect();
        encode_f32_slice(&vals, activation_dtype).map_err(|e| Error::Config(e.to_string()))
    };
    Ok(Ideogram46IndicatorBytes {
        text_ind: sum_pair(0, 0)?,
        ref_ind: sum_pair(0, 1)?,
        img_ind: sum_pair(1, 0)?,
    })
}

/// Load `embed_image_indicator.weight` and `reference_latent_indicator.weight` from `source`
/// and precompute per-modality `[1, emb_dim]` sums in `activation_dtype`.
pub fn compute_ideogram46_indicators_from_source(
    source: &dyn WeightByteSource,
    resolver: &MemoryWeightResolver,
    cfg: &Ideogram46Config,
    activation_dtype: DType,
) -> Result<Ideogram46IndicatorBytes> {
    let load_f32 = |key: &str| -> Result<Vec<f32>> {
        let meta = resolver
            .resolve(WeightSlot::DEFAULT, key)
            .map_err(|e| Error::Config(format!("missing indicator weight '{key}': {e}")))?;
        let raw = source
            .load_weight_bytes(WeightSlot::DEFAULT, key)
            .map_err(|e| Error::Config(format!("failed loading '{key}': {e}")))?;
        let src_dtype = match meta.encoding {
            WeightEncoding::F32 => DType::F32,
            WeightEncoding::F16 => DType::Fp16,
            WeightEncoding::Bf16 => DType::Bf16,
            other => {
                return Err(Error::Config(format!(
                    "unsupported indicator weight encoding {other} for '{key}'"
                )));
            }
        };
        decode_f32_slice(&raw, src_dtype).map_err(|e| Error::Config(e.to_string()))
    };
    let img_ind = load_f32("embed_image_indicator.weight")?;
    let ref_ind = load_f32("reference_latent_indicator.weight")?;
    compute_ideogram46_indicators_from_f32(&img_ind, &ref_ind, cfg.emb_dim, activation_dtype)
}

/// Precompute timestep-independent conditioning tokens (`[B, num_text + num_ref, emb_dim]`) with
/// per-modality indicator embeddings added (`text_ind = img[0]+ref[0]`, `ref_ind = img[0]+ref[1]`).
pub fn ideogram46_conditioning_forward<'p>(
    net: &Net<'p>,
    cfg: &Ideogram46Config,
    llm_features: Option<Value<'p>>,
    ref_latents: Option<Value<'p>>,
    text_ind: Option<Value<'p>>,
    ref_ind: Option<Value<'p>>,
) -> AuthorResult<Value<'p>> {
    let d = cfg.emb_dim;
    let first_val = llm_features.or(ref_latents).ok_or_else(|| AuthorError::InvalidOp {
        op: "ideogram46_conditioning_forward".to_owned(),
        detail: "requires at least one of llm_features or ref_latents".to_owned(),
    })?;
    let b = net.shape(first_val)?[0];

    let txt_part = match (llm_features, text_ind) {
        (Some(llm), Some(ti)) => {
            let num_text = net.shape(llm)?[1];
            let normed = net.rms_norm_weighted("llm_cond_norm", llm, cfg.llm_norm_eps)?;
            let proj = net.linear_bias("llm_cond_proj", normed, d)?;
            let tag = broadcast_1d_to_bsd(net, ti, b, num_text)?;
            Some(net.add(proj, tag)?)
        }
        (None, _) => None,
        (Some(_), None) => {
            return Err(AuthorError::InvalidOp {
                op: "ideogram46_conditioning_forward".to_owned(),
                detail: "llm_features requires text_ind".to_owned(),
            });
        }
    };

    let ref_part = match (ref_latents, ref_ind) {
        (Some(refs), Some(ri)) => {
            let num_ref = net.shape(refs)?[1];
            let proj = net.linear_bias("ref_latent_proj", refs, d)?;
            let tag = broadcast_1d_to_bsd(net, ri, b, num_ref)?;
            Some(net.add(proj, tag)?)
        }
        (None, _) => None,
        (Some(_), None) => {
            return Err(AuthorError::InvalidOp {
                op: "ideogram46_conditioning_forward".to_owned(),
                detail: "ref_latents requires ref_ind".to_owned(),
            });
        }
    };

    match (txt_part, ref_part) {
        (Some(t), Some(r)) => net.concat(&[t, r], 1),
        (Some(t), None) => Ok(t),
        (None, Some(r)) => Ok(r),
        (None, None) => unreachable!("checked above"),
    }
}

/// One Ideogram 4.6 single-stream transformer block (`layers.{i}`):
/// - `adaln_modulation (adaln_dim -> 4*D, bias)` -> `(scale_msa, gate_msa, scale_mlp, gate_mlp)`
/// - Sandwich RMSNorm (`attention_norm1`, `attention_norm2`, `ffn_norm1`, `ffn_norm2`, `eps=1e-5`)
/// - Split (`to_q/k/v` + `to_out.0`) OR fused (`qkv` + `o`) QKV with per-head Q/K RMSNorm +
///   `SplitHalf` 3D MRoPE (`interleaved = false`)
/// - `tanh(gate)` residual gating + bias-free SwiGLU (`w2(silu(w1(x)) * w3(x))`).
#[allow(clippy::too_many_arguments)]
fn ideogram46_block<'p>(
    blk: &Net<'p>,
    x: Value<'p>,
    adaln_input: Value<'p>,
    ones_d: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
    cfg: &Ideogram46Config,
) -> AuthorResult<Value<'p>> {
    let x_shape = blk.shape(x)?;
    let (b, seq, d) = (x_shape[0], x_shape[1], cfg.emb_dim);
    let (heads, hd, ff) = (cfg.num_heads, cfg.head_dim(), cfg.intermediate_size);

    let mod_raw = blk.linear_bias("adaln_modulation", adaln_input, 4 * d)?;
    let scale_msa = blk.slice(mod_raw, 1, 0, d)?;
    let gate_msa = blk.slice(mod_raw, 1, d, d)?;
    let scale_mlp = blk.slice(mod_raw, 1, 2 * d, d)?;
    let gate_mlp = blk.slice(mod_raw, 1, 3 * d, d)?;

    let one_plus_msa = broadcast_bd_to_bsd(blk, blk.add(ones_d, scale_msa)?, seq)?;
    let tanh_msa = broadcast_bd_to_bsd(blk, tanh_via_two_sigmoid(blk, gate_msa, ones_d)?, seq)?;
    let one_plus_mlp = broadcast_bd_to_bsd(blk, blk.add(ones_d, scale_mlp)?, seq)?;
    let tanh_mlp = broadcast_bd_to_bsd(blk, tanh_via_two_sigmoid(blk, gate_mlp, ones_d)?, seq)?;

    // 1. Attention with sandwich RMSNorm + tanh gate.
    let norm1 = blk.rms_norm_weighted("attention_norm1", x, cfg.norm_eps)?;
    let attn_in = blk.mul(norm1, one_plus_msa)?;

    let attn = blk.sub("attention");
    let (q_raw, k_raw, v_raw) = if cfg.fused_qkv {
        let qkv = attn.linear("qkv", attn_in, 3 * d)?;
        (
            attn.reshape(attn.slice(qkv, 2, 0, d)?, [b, seq, heads, hd])?,
            attn.reshape(attn.slice(qkv, 2, d, d)?, [b, seq, heads, hd])?,
            attn.reshape(attn.slice(qkv, 2, 2 * d, d)?, [b, seq, heads, hd])?,
        )
    } else {
        (
            attn.reshape(attn.linear("to_q", attn_in, d)?, [b, seq, heads, hd])?,
            attn.reshape(attn.linear("to_k", attn_in, d)?, [b, seq, heads, hd])?,
            attn.reshape(attn.linear("to_v", attn_in, d)?, [b, seq, heads, hd])?,
        )
    };
    let (q, k) =
        attn.qk_norm_rope_named(q_raw, k_raw, cos, sin, "norm_q", "norm_k", cfg.norm_eps, false)?;
    let attended = attn.attention(
        q,
        k,
        v_raw,
        AttentionParams {
            heads,
            kv_heads: heads,
            head_dim: hd,
            mask: AttentionMask::Dense,
            scale: None,
        },
    )?;
    let attn_flat = attn.reshape(attended, [b, seq, d])?;
    let attn_out = if cfg.fused_qkv {
        attn.linear("o", attn_flat, d)?
    } else {
        attn.sub("to_out").linear("0", attn_flat, d)?
    };
    let attn_post = blk.rms_norm_weighted("attention_norm2", attn_out, cfg.norm_eps)?;
    let x_mid = blk.add(x, blk.mul(attn_post, tanh_msa)?)?;

    // 2. SwiGLU FFN with sandwich RMSNorm + tanh gate.
    let ffn_in = blk.mul(blk.rms_norm_weighted("ffn_norm1", x_mid, cfg.norm_eps)?, one_plus_mlp)?;
    let ff_net = blk.sub("feed_forward");
    let w1 = ff_net.linear("w1", ffn_in, ff)?;
    let w3 = ff_net.linear("w3", ffn_in, ff)?;
    let ffn_out = ff_net.linear("w2", ff_net.silu_mul(w1, w3)?, d)?;
    let ffn_post = blk.rms_norm_weighted("ffn_norm2", ffn_out, cfg.norm_eps)?;
    blk.add(x_mid, blk.mul(ffn_post, tanh_mlp)?)
}

/// Final projection with **double `silu`** (`modeling_ideogram4_6.py:256-266, 381, 405`):
/// `scale = 1 + final_layer.adaln_modulation(silu(adaln_input))` followed by
/// `linear(LayerNorm(no_affine, 1e-6)(h_img) * scale)`.
pub fn ideogram46_final_layer_forward<'p>(
    net: &Net<'p>,
    cfg: &Ideogram46Config,
    h_img: Value<'p>,
    adaln_input: Value<'p>,
    ones_d: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let num_img = net.shape(h_img)?[1];
    let fl = net.sub("final_layer");
    let c_silu = fl.silu(adaln_input)?;
    let scale = fl.linear_bias("adaln_modulation", c_silu, cfg.emb_dim)?;
    let one_plus_scale = broadcast_bd_to_bsd(&fl, fl.add(ones_d, scale)?, num_img)?;
    let ln_out = fl.layer_norm("norm_final", h_img, cfg.final_norm_eps, false)?;
    let modulated = fl.mul(ln_out, one_plus_scale)?;
    fl.linear_bias("linear", modulated, cfg.in_channels)
}

/// Per-step Ideogram 4.6 denoising forward consuming precomputed `cond_tokens` (`[B, cond_len, D]`):
/// timestep MLP + `adaln_proj` + `input_proj` + output indicator + 34 single-stream blocks + head.
#[allow(clippy::too_many_arguments)]
pub fn ideogram46_step_forward<'p>(
    net: &Net<'p>,
    cfg: &Ideogram46Config,
    image_tokens: Value<'p>,
    cond_tokens: Value<'p>,
    t_sin: Value<'p>,
    ones_d: Value<'p>,
    img_ind: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let img_shape = net.shape(image_tokens)?;
    let (b, num_img) = (img_shape[0], img_shape[1]);
    let cond_len = net.shape(cond_tokens)?[1];
    let d = cfg.emb_dim;

    let te = net.sub("t_embedding");
    let t_h = te.silu(te.linear_bias("mlp_in", t_sin, d)?)?;
    let t_cond = te.linear_bias("mlp_out", t_h, d)?;
    let adaln_input = net.silu(net.linear_bias("adaln_proj", t_cond, cfg.adaln_dim)?)?;

    let img_tag = broadcast_1d_to_bsd(net, img_ind, b, num_img)?;
    let img_proj = net.add(net.linear_bias("input_proj", image_tokens, d)?, img_tag)?;

    let mut x = net.concat(&[cond_tokens, img_proj], 1)?;
    for idx in 0..cfg.num_layers {
        x = net.block(idx, "layers", |blk| {
            ideogram46_block(blk, x, adaln_input, ones_d, cos, sin, cfg)
        })?;
    }

    let h_img = net.slice(x, 1, cond_len, num_img)?;
    ideogram46_final_layer_forward(net, cfg, h_img, adaln_input, ones_d)
}

/// Complete single-recording Ideogram 4.6 forward combining conditioning projection and step pass.
#[allow(clippy::too_many_arguments)]
pub fn ideogram46_full_forward<'p>(
    net: &Net<'p>,
    cfg: &Ideogram46Config,
    image_tokens: Value<'p>,
    llm_features: Option<Value<'p>>,
    ref_latents: Option<Value<'p>>,
    t_sin: Value<'p>,
    ones_d: Value<'p>,
    img_ind: Value<'p>,
    text_ind: Option<Value<'p>>,
    ref_ind: Option<Value<'p>>,
    cos: Value<'p>,
    sin: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let cond = ideogram46_conditioning_forward(net, cfg, llm_features, ref_latents, text_ind, ref_ind)?;
    ideogram46_step_forward(net, cfg, image_tokens, cond, t_sin, ones_d, img_ind, cos, sin)
}

// ============================================================================
// Graph Recorders & Single-Source-of-Truth Manifest Derivation
// ============================================================================

/// Record [`ideogram46_conditioning_forward`] into an immutable [`OpGraph`].
pub fn record_ideogram46_conditioning_graph(
    cfg: &Ideogram46Config,
    batch: usize,
    num_text: usize,
    num_ref: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let mut descs = Vec::new();
    if num_text > 0 {
        descs.push((
            "llm_features",
            TensorDesc::contiguous(vec![batch, num_text, cfg.llm_features_dim], dtype),
        ));
        descs.push(("text_ind", TensorDesc::contiguous(vec![1, cfg.emb_dim], dtype)));
    }
    if num_ref > 0 {
        descs.push((
            "ref_latents",
            TensorDesc::contiguous(vec![batch, num_ref, cfg.ref_in_channels], dtype),
        ));
        descs.push(("ref_ind", TensorDesc::contiguous(vec![1, cfg.emb_dim], dtype)));
    }
    Net::record(&descs, resolver, |net, ins| {
        let mut cursor = 0usize;
        let (llm, ti) = if num_text > 0 {
            let pair = (Some(ins[cursor]), Some(ins[cursor + 1]));
            cursor += 2;
            pair
        } else {
            (None, None)
        };
        let (refs, ri) = if num_ref > 0 {
            (Some(ins[cursor]), Some(ins[cursor + 1]))
        } else {
            (None, None)
        };
        ideogram46_conditioning_forward(net, cfg, llm, refs, ti, ri)
    })
}

/// Record [`ideogram46_step_forward`] into an immutable [`OpGraph`].
pub fn record_ideogram46_step_graph(
    cfg: &Ideogram46Config,
    batch: usize,
    cond_len: usize,
    num_img: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let half_hd = cfg.head_dim() / 2;
    let total_seq = cond_len + num_img;
    let descs = [
        ("image_tokens", TensorDesc::contiguous(vec![batch, num_img, cfg.in_channels], dtype)),
        ("cond_tokens", TensorDesc::contiguous(vec![batch, cond_len, cfg.emb_dim], dtype)),
        ("t_sin", TensorDesc::contiguous(vec![batch, cfg.emb_dim], dtype)),
        ("ones_d", TensorDesc::contiguous(vec![batch, cfg.emb_dim], dtype)),
        ("img_ind", TensorDesc::contiguous(vec![1, cfg.emb_dim], dtype)),
        ("cos", TensorDesc::contiguous(vec![total_seq, half_hd], DType::F32)),
        ("sin", TensorDesc::contiguous(vec![total_seq, half_hd], DType::F32)),
    ];
    Net::record(&descs, resolver, |net, ins| {
        ideogram46_step_forward(net, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], ins[6])
    })
}

/// Record [`ideogram46_full_forward`] into an immutable [`OpGraph`].
#[allow(clippy::too_many_arguments)]
pub fn record_ideogram46_full_graph(
    cfg: &Ideogram46Config,
    batch: usize,
    num_text: usize,
    num_ref: usize,
    num_img: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let half_hd = cfg.head_dim() / 2;
    let total_seq = num_text + num_ref + num_img;
    let mut descs = vec![
        ("image_tokens", TensorDesc::contiguous(vec![batch, num_img, cfg.in_channels], dtype)),
        ("t_sin", TensorDesc::contiguous(vec![batch, cfg.emb_dim], dtype)),
        ("ones_d", TensorDesc::contiguous(vec![batch, cfg.emb_dim], dtype)),
        ("img_ind", TensorDesc::contiguous(vec![1, cfg.emb_dim], dtype)),
        ("cos", TensorDesc::contiguous(vec![total_seq, half_hd], DType::F32)),
        ("sin", TensorDesc::contiguous(vec![total_seq, half_hd], DType::F32)),
    ];
    if num_text > 0 {
        descs.push((
            "llm_features",
            TensorDesc::contiguous(vec![batch, num_text, cfg.llm_features_dim], dtype),
        ));
        descs.push(("text_ind", TensorDesc::contiguous(vec![1, cfg.emb_dim], dtype)));
    }
    if num_ref > 0 {
        descs.push((
            "ref_latents",
            TensorDesc::contiguous(vec![batch, num_ref, cfg.ref_in_channels], dtype),
        ));
        descs.push(("ref_ind", TensorDesc::contiguous(vec![1, cfg.emb_dim], dtype)));
    }
    Net::record(&descs, resolver, |net, ins| {
        let mut cursor = 6usize;
        let (llm, ti) = if num_text > 0 {
            let pair = (Some(ins[cursor]), Some(ins[cursor + 1]));
            cursor += 2;
            pair
        } else {
            (None, None)
        };
        let (refs, ri) = if num_ref > 0 {
            (Some(ins[cursor]), Some(ins[cursor + 1]))
        } else {
            (None, None)
        };
        ideogram46_full_forward(
            net, cfg, ins[0], llm, refs, ins[1], ins[2], ins[3], ti, ri, ins[4], ins[5],
        )
    })
}

/// Record standalone [`ideogram46_final_layer_forward`] for exact analytical verification.
pub fn record_ideogram46_final_layer_graph(
    cfg: &Ideogram46Config,
    batch: usize,
    num_img: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [
        ("h_img", TensorDesc::contiguous(vec![batch, num_img, cfg.emb_dim], dtype)),
        ("adaln_input", TensorDesc::contiguous(vec![batch, cfg.adaln_dim], dtype)),
        ("ones_d", TensorDesc::contiguous(vec![batch, cfg.emb_dim], dtype)),
    ];
    Net::record(&descs, resolver, |net, ins| {
        ideogram46_final_layer_forward(net, cfg, ins[0], ins[1], ins[2])
    })
}

struct ManifestProbeResolver;
impl WeightResolver for ManifestProbeResolver {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(2, WeightEncoding::Bf16))
    }
    fn contains(&self, _slot: &str, _key: &str) -> bool {
        true
    }
}

/// Derive `(ExpectedTensor, BlockGroupSpec)` directly from ONE recording of [`ideogram46_full_forward`].
pub fn derive_manifest_from_author_forward(
    cfg: &Ideogram46Config,
) -> Result<(Vec<ExpectedTensor>, Vec<BlockGroupSpec>)> {
    cfg.validate()?;
    let graph = record_ideogram46_full_graph(cfg, 1, 1, 1, 1, DType::Bf16, &ManifestProbeResolver)
        .map_err(|e| Error::Config(e.to_string()))?;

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
                let dim = graph
                    .value_desc(node.inputs[0])
                    .and_then(|d| d.shape.last().copied())
                    .unwrap_or(0);
                record(&w.key, vec![dim as u64]);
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
            _ => {}
        }
    }
    // 2-row modality lookup tables (gathered on host before graph dispatch, matching
    // `AnimaTextConditioner`'s `embed.weight` table pattern).
    record("embed_image_indicator.weight", vec![2, cfg.emb_dim as u64]);
    record("reference_latent_indicator.weight", vec![2, cfg.emb_dim as u64]);

    let expected_tensors = keys
        .into_iter()
        .map(|key| ExpectedTensor {
            shape: shapes.remove(&key).expect("shape recorded"),
            quantizable: ideogram46_tensor_lane(QuantLane::Int8ConvRot, &key) != QuantLane::Bf16,
            optional: false,
            key,
        })
        .collect();

    let mut pinned_keys: Vec<String> = graph.pinned_weights.iter().map(|w| w.key.clone()).collect();
    for ind_key in ["embed_image_indicator.weight", "reference_latent_indicator.weight"] {
        if !pinned_keys.iter().any(|k| k == ind_key) {
            pinned_keys.push(ind_key.to_owned());
        }
    }
    let mut block_groups = Vec::with_capacity(1 + graph.blocks.len());
    block_groups.push(BlockGroupSpec {
        name: "pinned_shared".to_owned(),
        kind: BlockGroupKind::PinnedShared,
        tensor_keys: pinned_keys,
        stage_only: false,
    });
    for blk in &graph.blocks {
        block_groups.push(BlockGroupSpec {
            name: blk.name.strip_prefix("model:").unwrap_or(&blk.name).to_owned(),
            kind: BlockGroupKind::StreamedBlock,
            tensor_keys: blk.weights.iter().map(|w| w.key.clone()).collect(),
            stage_only: false,
        });
    }
    Ok((expected_tensors, block_groups))
}

// ============================================================================
// Unified Checkpoint / Memory WeightByteSource with Runtime LoRA Overlay
// ============================================================================

enum Ideogram46BaseStore {
    Checkpoint {
        checkpoint: Arc<Checkpoint>,
        component: String,
        key_map: BTreeMap<String, String>,
        shapes: BTreeMap<String, Vec<usize>>,
    },
    Memory(BTreeMap<String, Vec<u8>>),
}

/// Shared read-only weight byte source backing `CudaExecBackend` for both live TensorFS
/// checkpoints and deterministic synthetic / test maps, with runtime [`LoraSet`] overlay.
pub struct Ideogram46WeightSource {
    base: Ideogram46BaseStore,
    encodings: BTreeMap<String, WeightEncoding>,
    loras: Arc<RwLock<Arc<LoraSet>>>,
}

impl Ideogram46WeightSource {
    /// Construct from an in-memory map of `(key -> raw bytes)` and encodings.
    pub fn from_memory(
        bytes: BTreeMap<String, Vec<u8>>,
        encodings: BTreeMap<String, WeightEncoding>,
        loras: Arc<RwLock<Arc<LoraSet>>>,
    ) -> Self {
        Self {
            base: Ideogram46BaseStore::Memory(bytes),
            encodings,
            loras,
        }
    }
}

fn pack_ideogram46_encoded_tensor_bytes(
    checkpoint: &Checkpoint,
    component: &str,
    phys: &str,
    encoding: WeightEncoding,
    shape: &[usize],
) -> std::result::Result<Vec<u8>, ExecError> {
    let tensor = checkpoint.tensor(component, phys).map_err(|e| ExecError::Backend {
        context: format!("checkpoint.tensor({component}/{phys})"),
        detail: e.to_string(),
    })?;
    let layout = encoding.quant_layout(shape).ok_or_else(|| ExecError::Backend {
        context: phys.to_owned(),
        detail: format!("no canonical {encoding} device layout for shape {shape:?}"),
    })?;
    let total = usize::try_from(layout.bytes).map_err(|_| ExecError::Backend {
        context: phys.to_owned(),
        detail: format!("{encoding} layout length {} overflows usize", layout.bytes),
    })?;
    let mut out = vec![0u8; total];
    for part_spec in layout.parts() {
        let part = tensor.part(part_spec.role).ok_or_else(|| ExecError::Backend {
            context: phys.to_owned(),
            detail: format!("{encoding} missing encoded part {:?}", part_spec.role),
        })?;
        let off = usize::try_from(part_spec.offset).map_err(|_| ExecError::Backend {
            context: phys.to_owned(),
            detail: "quant part offset overflows usize".into(),
        })?;
        let dst_len = usize::try_from(part_spec.bytes).map_err(|_| ExecError::Backend {
            context: phys.to_owned(),
            detail: "quant part length overflows usize".into(),
        })?;
        let widen_to_f32 = matches!(
            (encoding, part_spec.role),
            (WeightEncoding::Int8 | WeightEncoding::Fp8, "scale")
                | (WeightEncoding::NvFp4, "scale_2")
        );
        if widen_to_f32 {
            let src_len = usize::try_from(part.length).map_err(|_| ExecError::Backend {
                context: format!("{phys}:{}", part.role),
                detail: format!("part length {} overflows usize", part.length),
            })?;
            let mut raw = vec![0u8; src_len];
            checkpoint
                .bytes_into(&part.at(), &mut raw)
                .map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.bytes_into({component}/{phys}:{})", part.role),
                    detail: e.to_string(),
                })?;
            let src_dt = match &part.dtype {
                CozyDtype::F32 => DType::F32,
                CozyDtype::BF16 => DType::Bf16,
                CozyDtype::F16 => DType::Fp16,
                other => {
                    return Err(ExecError::Backend {
                        context: format!("{phys}:{}", part.role),
                        detail: format!("unsupported quantized scale dtype {other:?}"),
                    });
                }
            };
            let widened = if src_dt == DType::F32 {
                raw
            } else {
                let vals = decode_f32_slice(&raw, src_dt).map_err(|e| ExecError::Backend {
                    context: format!("{phys}:{}", part.role),
                    detail: e.to_string(),
                })?;
                encode_f32_slice(&vals, DType::F32).map_err(|e| ExecError::Backend {
                    context: format!("{phys}:{}", part.role),
                    detail: e.to_string(),
                })?
            };
            if widened.len() != dst_len {
                return Err(ExecError::Backend {
                    context: format!("{phys}:{}", part.role),
                    detail: format!(
                        "widened scale length {} != expected {dst_len}",
                        widened.len()
                    ),
                });
            }
            out[off..off + dst_len].copy_from_slice(&widened);
        } else {
            if part.length != part_spec.bytes {
                return Err(ExecError::Backend {
                    context: format!("{phys}:{}", part.role),
                    detail: format!(
                        "part length {} != expected {}",
                        part.length, part_spec.bytes
                    ),
                });
            }
            checkpoint
                .bytes_into(&part.at(), &mut out[off..off + dst_len])
                .map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.bytes_into({component}/{phys}:{})", part.role),
                    detail: e.to_string(),
                })?;
        }
    }
    Ok(out)
}

impl WeightByteSource for Ideogram46WeightSource {
    fn serves_packed_encoding(&self, encoding: WeightEncoding) -> bool {
        matches!(
            encoding,
            WeightEncoding::Int8 | WeightEncoding::Fp8 | WeightEncoding::NvFp4
        )
    }

    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        let base_bytes = match &self.base {
            Ideogram46BaseStore::Checkpoint {
                checkpoint,
                component,
                key_map,
                shapes,
            } => {
                let phys = key_map.get(key).map(String::as_str).unwrap_or(key);
                let enc = self.encodings.get(key).copied().unwrap_or(WeightEncoding::Bf16);
                if matches!(
                    enc,
                    WeightEncoding::Int8 | WeightEncoding::Fp8 | WeightEncoding::NvFp4
                ) {
                    let shape = shapes.get(key).ok_or_else(|| ExecError::MissingWeight {
                        slot: slot.to_owned(),
                        key: key.to_owned(),
                    })?;
                    pack_ideogram46_encoded_tensor_bytes(checkpoint, component, phys, enc, shape)?
                } else {
                    checkpoint.read(component, phys).map_err(|e| ExecError::Backend {
                        context: format!("checkpoint.read({component}/{phys})"),
                        detail: e.to_string(),
                    })?
                }
            }
            Ideogram46BaseStore::Memory(map) => {
                map.get(key).cloned().ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?
            }
        };
        let Some(module_key) = key.strip_suffix(".weight") else {
            return Ok(base_bytes);
        };
        let loras = self.loras.read().unwrap_or_else(|e| e.into_inner());
        if loras.is_empty() {
            return Ok(base_bytes);
        }
        let deltas = loras.deltas_for(module_key);
        if deltas.is_empty() {
            return Ok(base_bytes);
        }
        let dtype = match self.encodings.get(key).copied().unwrap_or(WeightEncoding::Bf16) {
            WeightEncoding::F32 => DType::F32,
            WeightEncoding::F16 => DType::Fp16,
            WeightEncoding::Bf16 => DType::Bf16,
            other => {
                return Err(ExecError::Backend {
                    context: key.to_owned(),
                    detail: format!("unsupported LoRA overlay encoding {other}"),
                });
            }
        };
        apply_lora_deltas_bytes(&base_bytes, dtype, &deltas)
    }
}

fn apply_lora_deltas_bytes(
    base_bytes: &[u8],
    dtype: DType,
    deltas: &[LoraDelta<'_>],
) -> std::result::Result<Vec<u8>, ExecError> {
    let mut w = decode_f32_slice(base_bytes, dtype).map_err(|e| ExecError::Backend {
        context: "lora decode".into(),
        detail: e.to_string(),
    })?;
    for d in deltas {
        let (out_f, in_f, rank) = (d.out_features, d.in_features, d.rank);
        if w.len() != out_f.saturating_mul(in_f) {
            return Err(ExecError::Backend {
                context: format!("lora({})", d.target_module),
                detail: format!("weight len {} != [{out_f}, {in_f}]", w.len()),
            });
        }
        if let Some(mag) = d.dora_magnitude {
            for (o, &mag_o) in mag.iter().enumerate().take(out_f) {
                let row = o * in_f;
                let mut v_row = vec![0.0_f32; in_f];
                let mut sq = 0.0_f32;
                for i in 0..in_f {
                    let ba: f32 =
                        (0..rank).map(|r| d.up[o * rank + r] * d.down[r * in_f + i]).sum();
                    v_row[i] = w[row + i] + d.lora_scale * ba;
                    sq += v_row[i] * v_row[i];
                }
                let inv = if sq > 0.0 { mag_o / sq.sqrt() } else { 0.0 };
                for i in 0..in_f {
                    w[row + i] += d.strength * (v_row[i] * inv - w[row + i]);
                }
            }
        } else {
            for o in 0..out_f {
                let row = o * in_f;
                for r in 0..rank {
                    let u = d.up[o * rank + r] * d.effective_scale;
                    if u == 0.0 {
                        continue;
                    }
                    for i in 0..in_f {
                        w[row + i] += u * d.down[r * in_f + i];
                    }
                }
            }
        }
    }
    encode_f32_slice(&w, dtype).map_err(|e| ExecError::Backend {
        context: "lora encode".into(),
        detail: e.to_string(),
    })
}

/// Build `(Ideogram46Config, MemoryWeightResolver, Arc<dyn WeightByteSource>)` directly from a
/// TensorFS checkpoint component (`"transformer"`), validating every tensor via
/// [`ExecLayout::validate_canonical`] and preserving [`strassen::weights::canonical_component_tensor_key`]'s
/// `model_adapters.json` `.base_layer.weight` guard (`tfs-323`).
pub fn build_ideogram46_checkpoint_source(
    checkpoint: Arc<Checkpoint>,
    component: &str,
    loras: Arc<RwLock<Arc<LoraSet>>>,
) -> Result<(Ideogram46Config, MemoryWeightResolver, Arc<dyn WeightByteSource>)> {
    let comp = checkpoint
        .component(component)
        .map_err(|e| Error::Config(format!("checkpoint missing `{component}` component: {e}")))?;
    let cfg = Ideogram46Config::from_component(comp)?;
    let (mut resolver, mut key_map, mut encodings, mut shapes) = (
        MemoryWeightResolver::new(),
        BTreeMap::new(),
        BTreeMap::new(),
        BTreeMap::new(),
    );
    for t in &comp.tensors {
        let canon =
            strassen::weights::canonical_component_tensor_key(comp, &t.key).into_owned();
        let layout = ExecLayout::validate_canonical(t).map_err(|e| Error::Weights(e.to_string()))?;
        let encoding = match layout {
            ExecLayout::Plain(CozyDtype::F32) => WeightEncoding::F32,
            ExecLayout::Plain(CozyDtype::F16) => WeightEncoding::F16,
            ExecLayout::Plain(CozyDtype::BF16) => WeightEncoding::Bf16,
            ExecLayout::Plain(_) => continue,
            ExecLayout::Int8ConvRot => WeightEncoding::Int8,
            ExecLayout::Fp8Rowwise => WeightEncoding::Fp8,
            ExecLayout::Nvfp4 => WeightEncoding::NvFp4,
            other => {
                return Err(Error::Weights(format!(
                    "Ideogram 4.6 tensor {:?}: canonical layout {other:?} has no native Strassen exec WeightEncoding",
                    t.key
                )));
            }
        };
        let bytes = match &t.body {
            Body::Data(loc) => loc.length,
            Body::Encoded { parts, .. } => parts
                .iter()
                .fold(0u64, |acc, p| acc.saturating_add(p.length)),
        };
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        if resolver
            .insert_shaped(WeightSlot::DEFAULT, &canon, shape.clone(), encoding)
            .is_err()
        {
            resolver.insert(WeightSlot::DEFAULT, &canon, bytes, encoding);
        }
        key_map.insert(canon.clone(), t.key.clone());
        encodings.insert(canon.clone(), encoding);
        shapes.insert(canon, shape);
    }
    let src: Arc<dyn WeightByteSource> = Arc::new(Ideogram46WeightSource {
        base: Ideogram46BaseStore::Checkpoint {
            checkpoint,
            component: component.to_owned(),
            key_map,
            shapes,
        },
        encodings,
        loras,
    });
    Ok((cfg, resolver, src))
}

/// Deterministic synthetic weight values for one declared Ideogram 4.6 tensor index/key.
pub(crate) fn synthetic_tensor_values(key: &str, t_idx: usize, numel: usize, seed: u64) -> Vec<f32> {
    let is_norm = (key.contains("norm") && !key.contains("adaln_modulation"))
        && key.ends_with(".weight");
    (0..numel)
        .map(|i| {
            if is_norm {
                1.0 + (((seed as usize + t_idx * 17 + i * 7) % 19) as f32 - 9.0) * 0.01
            } else {
                let h = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add((t_idx as u64 + 1).wrapping_mul(1442695040888963407))
                    .wrapping_add((i as u64).wrapping_mul(2654435761));
                (((h >> 16) % 199) as f32 - 99.0) * 0.0025
            }
        })
        .collect()
}

/// Populate deterministic synthetic weights for [`ideogram46_full_forward`] into `resolver` +
/// `backend` (for offline & parity tests).
pub fn populate_synthetic_ideogram46_weights(
    cfg: &Ideogram46Config,
    seed: u64,
    dtype: DType,
    backend: &mut LiveExecBackend,
) -> Result<MemoryWeightResolver> {
    let (tensors, _) = derive_manifest_from_author_forward(cfg)?;
    let encoding = encoding_for_dtype(dtype)?;
    let mut resolver = MemoryWeightResolver::new();
    for (t_idx, exp) in tensors.iter().enumerate() {
        let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
        let vals = synthetic_tensor_values(&exp.key, t_idx, shape.iter().product(), seed);
        resolver
            .insert_shaped(WeightSlot::DEFAULT, &exp.key, shape, encoding)
            .map_err(|e| Error::Config(e.to_string()))?;
        let bytes = encode_f32_slice(&vals, dtype).map_err(|e| Error::Config(e.to_string()))?;
        backend.insert_weight_bytes(WeightSlot::DEFAULT, &exp.key, bytes);
    }
    Ok(resolver)
}

/// Build a synthetic `(MemoryWeightResolver, Arc<dyn WeightByteSource>)` backed by `loras`.
pub(crate) fn build_synthetic_ideogram46_source(
    cfg: &Ideogram46Config,
    seed: u64,
    dtype: DType,
    loras: Arc<RwLock<Arc<LoraSet>>>,
) -> Result<(MemoryWeightResolver, Arc<dyn WeightByteSource>)> {
    let (tensors, _) = derive_manifest_from_author_forward(cfg)?;
    let encoding = encoding_for_dtype(dtype)?;
    let (mut resolver, mut mem, mut encodings) =
        (MemoryWeightResolver::new(), BTreeMap::new(), BTreeMap::new());
    for (t_idx, exp) in tensors.iter().enumerate() {
        let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
        let vals = synthetic_tensor_values(&exp.key, t_idx, shape.iter().product(), seed);
        resolver
            .insert_shaped(WeightSlot::DEFAULT, &exp.key, shape, encoding)
            .map_err(|e| Error::Config(e.to_string()))?;
        encodings.insert(exp.key.clone(), encoding);
        mem.insert(
            exp.key.clone(),
            encode_f32_slice(&vals, dtype).map_err(|e| Error::Config(e.to_string()))?,
        );
    }
    let src: Arc<dyn WeightByteSource> =
        Arc::new(Ideogram46WeightSource::from_memory(mem, encodings, loras));
    Ok((resolver, src))
}

pub(crate) fn encoding_for_dtype(dtype: DType) -> Result<WeightEncoding> {
    match dtype {
        DType::F32 => Ok(WeightEncoding::F32),
        DType::Fp16 => Ok(WeightEncoding::F16),
        DType::Bf16 => Ok(WeightEncoding::Bf16),
        other => Err(Error::Config(format!("unsupported activation/weight dtype {other}"))),
    }
}

/// Execute `graph` over `ladder` using CUDA Graph capture on tier 0 (`FullResident`) when
/// enabled and stepping down automatically through [`OomStepDownRunner`] on OOM.
pub(crate) fn execute_plan_with_stepdown(
    backend: &mut CudaExecBackend,
    graph: &OpGraph,
    ladder: &PlanLadder,
    inputs: &BTreeMap<ValId, Vec<u8>>,
    allow_graph_capture: bool,
) -> std::result::Result<(ExecOutput, StepDownReceipt), ExecError> {
    if allow_graph_capture
        && backend.config().enable_cuda_graphs
        && backend.engine().is_cuda()
        && let Some(primary) = ladder.plans.first()
        && primary.residency_mode == ResidencyMode::FullResident
    {
        match backend.execute_plan_with_graph_capture(graph, primary, inputs) {
            Ok(out) => {
                return Ok((
                    out,
                    StepDownReceipt {
                        winning_tier_index: 0,
                        winning_mode: primary.residency_mode,
                        step_downs: 0,
                        attempts: vec![StepDownAttempt {
                            tier_index: 0,
                            residency_mode: primary.residency_mode,
                            peak_total_vram_bytes: primary.peak_total_vram_bytes,
                            outcome: StepDownOutcome::Succeeded,
                        }],
                    },
                ));
            }
            Err(ExecError::OutOfMemory { .. }) if ladder.plans.len() > 1 => {
                backend.drain_and_release_ephemeral();
                let remaining = PlanLadder {
                    graph_fingerprint: ladder.graph_fingerprint,
                    min_floor_bytes: ladder.min_floor_bytes,
                    effective_cap_bytes: ladder.effective_cap_bytes,
                    plans: ladder.plans[1..].to_vec(),
                };
                let (out, mut receipt) = OomStepDownRunner::run(graph, &remaining, backend, inputs)?;
                receipt.winning_tier_index += 1;
                receipt.step_downs += 1;
                return Ok((out, receipt));
            }
            Err(err) => return Err(err),
        }
    }
    OomStepDownRunner::run(graph, ladder, backend, inputs)
}

#[cfg(test)]
mod checkpoint_source_tests {
    use super::*;
    use tensorfs::format::{
        CHUNKS_DIR, ClassRef, Component, Config, Encoding, HEADER_PATH, Header, Location, Metadata,
        ObjectRef, Part, Tensor as CozyTensor,
    };

    fn write_folder_ckpt(
        dir: &std::path::Path,
        chunk: &[u8],
        tensors: Vec<CozyTensor>,
        assets: BTreeMap<String, ObjectRef>,
    ) -> Arc<Checkpoint> {
        std::fs::create_dir_all(dir.join(CHUNKS_DIR)).unwrap();
        let chunk_ref = ObjectRef::of(chunk);
        std::fs::write(dir.join(CHUNKS_DIR).join(&chunk_ref.sha256), chunk).unwrap();
        let hdr = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.35.0", "Ideogram46Transformer2DModel"),
                config: Config::new(),
                tensors,
                assets,
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        std::fs::write(dir.join(HEADER_PATH), hdr.to_cbor().unwrap()).unwrap();
        Arc::new(Checkpoint::folder(dir, None).unwrap())
    }

    #[test]
    fn ideogram46_checkpoint_source_validates_exec_layout_and_preserves_base_layer_guard() {
        let dir = tempfile::tempdir().unwrap();
        let mut chunk = vec![0u8; 32 * 1024];
        let i8_w: Vec<u8> = (0..(64 * 64)).map(|i| (i % 127) as u8).collect();
        let i8_s: Vec<u8> = (0..64)
            .flat_map(|i| ((i as f32 + 1.0) * 0.25).to_le_bytes())
            .collect();
        chunk[0..4096].copy_from_slice(&i8_w);
        chunk[4096..4096 + 256].copy_from_slice(&i8_s);

        let adapter_bytes = br#"{"adapters":[]}"#;
        let adapter_ref = ObjectRef::of(adapter_bytes);
        std::fs::create_dir_all(dir.path().join("composed").join(CHUNKS_DIR)).unwrap();
        std::fs::write(
            dir.path()
                .join("composed")
                .join(CHUNKS_DIR)
                .join(&adapter_ref.sha256),
            adapter_bytes,
        )
        .unwrap();

        let int8_tensor = CozyTensor {
            key: "layers.0.attention.to_q.base_layer.weight".into(),
            dtype: CozyDtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding::int8_convrot(16),
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: CozyDtype::I8,
                        shape: vec![64, 64],
                        chunk: 0,
                        offset: 0,
                        length: 4096,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: CozyDtype::F32,
                        shape: vec![64],
                        chunk: 0,
                        offset: 4096,
                        length: 256,
                    },
                ],
            },
        };
        let norm_tensor = CozyTensor {
            key: "layers.0.attention_norm1.weight".into(),
            dtype: CozyDtype::BF16,
            shape: vec![64],
            body: Body::Data(Location {
                chunk: 0,
                offset: 8192,
                length: 128,
            }),
        };

        // 1. Without `model_adapters.json`, `.base_layer.weight` MUST NOT be stripped.
        let raw_ck = write_folder_ckpt(
            &dir.path().join("raw"),
            &chunk,
            vec![int8_tensor.clone(), norm_tensor.clone()],
            BTreeMap::new(),
        );
        let (_, raw_res, _) = build_ideogram46_checkpoint_source(
            raw_ck,
            "transformer",
            Arc::new(RwLock::new(LoraSet::empty_arc())),
        )
        .unwrap();
        assert!(!raw_res.contains(WeightSlot::DEFAULT, "layers.0.attention.to_q.weight"));
        assert_eq!(
            raw_res
                .resolve(WeightSlot::DEFAULT, "layers.0.attention.to_q.base_layer.weight")
                .unwrap()
                .encoding,
            WeightEncoding::Int8
        );

        // 2. With `model_adapters.json`, `.base_layer.weight` canonicalizes cleanly and loads packed bytes.
        let mut composed_assets = BTreeMap::new();
        composed_assets.insert(
            strassen::weights::COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(),
            adapter_ref,
        );
        let composed_ck = write_folder_ckpt(
            &dir.path().join("composed"),
            &chunk,
            vec![int8_tensor, norm_tensor.clone()],
            composed_assets,
        );
        let (_, comp_res, comp_src) = build_ideogram46_checkpoint_source(
            composed_ck,
            "transformer",
            Arc::new(RwLock::new(LoraSet::empty_arc())),
        )
        .unwrap();
        assert_eq!(
            comp_res
                .resolve(WeightSlot::DEFAULT, "layers.0.attention.to_q.weight")
                .unwrap()
                .encoding,
            WeightEncoding::Int8
        );
        assert!(comp_src.serves_packed_encoding(WeightEncoding::Int8));
        let packed = comp_src
            .load_weight_bytes(WeightSlot::DEFAULT, "layers.0.attention.to_q.weight")
            .unwrap();
        assert_eq!(&packed[..4096], &i8_w);

        // 3. `w4a8.convrot` MUST be refused loudly rather than misclassified as `WeightEncoding::Int8`.
        let w4a8_tensor = CozyTensor {
            key: "layers.0.attention.to_q.weight".into(),
            dtype: CozyDtype::BF16,
            shape: vec![64, 256],
            body: Body::Encoded {
                encoding: Encoding::w4a8_convrot(256),
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: CozyDtype::I8,
                        shape: vec![64, 128],
                        chunk: 0,
                        offset: 12288,
                        length: 8192,
                    },
                    Part {
                        role: "group_scale".into(),
                        dtype: CozyDtype::F8_E4M3,
                        shape: vec![64, 16],
                        chunk: 0,
                        offset: 20480,
                        length: 1024,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: CozyDtype::F32,
                        shape: vec![64],
                        chunk: 0,
                        offset: 24576,
                        length: 256,
                    },
                ],
            },
        };
        let w4a8_ck = write_folder_ckpt(
            &dir.path().join("w4a8"),
            &chunk,
            vec![w4a8_tensor, norm_tensor],
            BTreeMap::new(),
        );
        let err = build_ideogram46_checkpoint_source(
            w4a8_ck,
            "transformer",
            Arc::new(RwLock::new(LoraSet::empty_arc())),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("W4a8ConvRot"),
            "w4a8 must fail loudly instead of being misclassified as Int8, got: {err}"
        );
    }
}
