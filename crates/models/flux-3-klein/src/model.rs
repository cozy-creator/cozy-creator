//! Pure FLUX.3 Image Klein DiT mathematics (`Flux3Transformer2DModel`, 359/357 zero-bias tensors,
//! 43 uniform parallel blocks) authored directly on `strassen::author::Net`.
//!
//! One single forward definition drives:
//! - Weight binding validation & `DitArchitecture` manifest/block-group derivation,
//! - Kernel selection, liveness arena layout, 4-regime residency planning, schedule verification,
//! - Live CPU & CUDA execution via `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use strassen::author::{
    AuthorResult, MemoryWeightResolver, Net, Value, WeightMeta, WeightResolver, encode_f32_slice,
};
use strassen::diffusion::{SinusoidalTimestepConfig, sinusoidal_timestep_embedding_bf16};
use strassen::DType;
use strassen::exec::{
    AttentionMask, AttentionParams, LiveExecBackend, OpGraph, OpKind, TensorDesc, WeightEncoding,
};
use strassen::kernels::QuantLane;
use strassen::models::{BlockGroupKind, BlockGroupSpec, ExpectedTensor};
use strassen::toolkit::diffusion::bf16_bits_to_f32;
use strassen_components::rope::{
    flux3_4d_positions, flux3_image_positions, flux3_reference_positions, flux3_text_positions,
};

use crate::config::{FLUX3_IMAGE_ROPE_SCALE, Flux3KleinConfig, flux3_klein_tensor_lane};

// ============================================================================
// 4D Interleaved RoPE Position IDs, Pure-Rust Cos/Sin Tables & Timestep Sinusoid
// ============================================================================

/// 4D RoPE position IDs `(0, 0.5 * r, 0.5 * c, 0)` for the target image token grid.
pub fn image_position_ids(rows: u32, cols: u32) -> Vec<[f32; 4]> {
    flux3_image_positions(rows, cols, FLUX3_IMAGE_ROPE_SCALE)
}

/// 4D RoPE position IDs `(0, 0.5 * r, 0.5 * c, -(1 + ref_idx))` for reference `ref_idx`.
pub fn reference_position_ids(rows: u32, cols: u32, ref_idx: usize) -> Vec<[f32; 4]> {
    flux3_reference_positions(rows, cols, ref_idx, FLUX3_IMAGE_ROPE_SCALE)
}

/// 4D RoPE position IDs `(0, 0, 0, k)` for text tokens `0..length`.
pub fn text_position_ids(length: usize) -> Vec<[f32; 4]> {
    flux3_text_positions(length)
}

/// Joint 4D RoPE coordinates in `[image, text, ref_0, ref_1, ...]` order.
pub fn joint_position_ids(
    img_rows: u32,
    img_cols: u32,
    txt_tokens: usize,
    ref_grids: &[(u32, u32)],
) -> Vec<Vec<f32>> {
    flux3_4d_positions(img_rows, img_cols, txt_tokens, ref_grids, FLUX3_IMAGE_ROPE_SCALE)
}

/// Exact FP32 `[seq, head_dim / 2]` `(cos, sin)` tables matching `RopeTable::from_nd_axes`.
pub fn compute_nd_rope_tables_f32(
    positions: &[Vec<f32>],
    axes_dims: &[usize; 4],
    theta: f64,
) -> strassen::Result<(Vec<f32>, Vec<f32>)> {
    if !theta.is_finite() || theta <= 0.0 {
        return Err(strassen::Error::Config(format!("4D RoPE theta ({theta}) must be finite and positive")));
    }
    for (ax, &d) in axes_dims.iter().enumerate() {
        if d == 0 || !d.is_multiple_of(2) {
            return Err(strassen::Error::Config(format!("4D RoPE axis {ax} dim ({d}) must be even and non-zero")));
        }
    }
    let half = axes_dims.iter().sum::<usize>() / 2;
    let freqs: Vec<Vec<f64>> = axes_dims
        .iter()
        .map(|&d| (0..d / 2).map(|i| 1.0 / theta.powf((2 * i) as f64 / d as f64)).collect())
        .collect();
    let (mut cos_vals, mut sin_vals) = (Vec::with_capacity(positions.len() * half), Vec::with_capacity(positions.len() * half));
    for (tok, pos) in positions.iter().enumerate() {
        if pos.len() != 4 {
            return Err(strassen::Error::Config(format!("4D RoPE token {tok} has {} coords != 4", pos.len())));
        }
        for (ax, &coord) in pos.iter().enumerate() {
            let p = f64::from(coord);
            for &freq in &freqs[ax] {
                let a = p * freq;
                cos_vals.push(a.cos() as f32);
                sin_vals.push(a.sin() as f32);
            }
        }
    }
    Ok((cos_vals, sin_vals))
}

/// Compute and encode FP32 `(cos_bytes, sin_bytes)` ready for `LiveExecBackend` graph inputs.
pub fn encode_rope_tables_f32(
    positions: &[Vec<f32>],
    axes_dims: &[usize; 4],
    theta: f64,
) -> strassen::Result<(Vec<u8>, Vec<u8>)> {
    let (cos, sin) = compute_nd_rope_tables_f32(positions, axes_dims, theta)?;
    Ok((
        encode_f32_slice(&cos, DType::F32).map_err(|e| strassen::Error::Config(e.to_string()))?,
        encode_f32_slice(&sin, DType::F32).map_err(|e| strassen::Error::Config(e.to_string()))?,
    ))
}

/// Diffusers `Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0)` matching `klein.py::_embed`.
pub fn timestep_sinusoidal_bf16(value: f32, dim: usize) -> strassen::Result<Vec<u8>> {
    sinusoidal_timestep_embedding_bf16(&[value], dim, SinusoidalTimestepConfig::scaled_1000_bf16_f64())
}

/// Encode FLUX.3 Klein's sinusoidal timestep embedding into `dtype` (`Bf16`, `Fp16`, or `F32`).
pub fn timestep_sinusoidal_bytes(value: f32, dim: usize, dtype: DType) -> strassen::Result<Vec<u8>> {
    let bf16 = timestep_sinusoidal_bf16(value, dim)?;
    if dtype == DType::Bf16 {
        return Ok(bf16);
    }
    let vals: Vec<f32> = bf16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&p| bf16_bits_to_f32(u16::from_le_bytes(p)))
        .collect();
    encode_f32_slice(&vals, dtype).map_err(|e| strassen::Error::Config(e.to_string()))
}

// ============================================================================
// Pure FLUX.3 Klein Forward Mathematics on `strassen::author::Net`
// ============================================================================

/// One stream's AdaLN modulation: `shift`/`scale` in the activation dtype feed `modulate_linear`
/// (`[1, D]` rows for a mode stream, per-row `[seq, D]` for the joint stream); `gate` is `[seq, D]` F32.
#[derive(Clone, Copy)]
struct ModTriple<'p> {
    shift: Value<'p>,
    scale: Value<'p>,
    gate: Value<'p>,
}

/// Replicate a `[1, D]` row `count` times along axis 0 via O(log2(count)) `concat` so every
/// elementwise op operates on exact matching `[count, D]` operands on both CPU and CUDA.
fn broadcast_rows<'p>(net: &Net<'p>, row: Value<'p>, count: usize) -> AuthorResult<Value<'p>> {
    if count <= 1 {
        return Ok(row);
    }
    let (mut parts, mut cur, mut rem) = (Vec::new(), row, count);
    while rem > 0 {
        if rem & 1 == 1 {
            parts.push(cur);
        }
        rem >>= 1;
        if rem > 0 {
            cur = net.concat(&[cur, cur], 0)?;
        }
    }
    if parts.len() == 1 { Ok(parts[0]) } else { net.concat(&parts, 0) }
}

fn to_f32<'p>(net: &Net<'p>, x: Value<'p>) -> AuthorResult<Value<'p>> {
    if net.dtype(x)? == DType::F32 { Ok(x) } else { net.cast(x, DType::F32) }
}

fn expand_mod<'p>(
    net: &Net<'p>,
    mod_row: Value<'p>,
    d: usize,
    seq: usize,
    per_row: bool,
) -> AuthorResult<ModTriple<'p>> {
    let (shift, scale) = (net.slice(mod_row, 1, 0, d)?, net.slice(mod_row, 1, d, d)?);
    Ok(ModTriple {
        shift: if per_row { broadcast_rows(net, shift, seq)? } else { shift },
        scale: if per_row { broadcast_rows(net, scale, seq)? } else { scale },
        gate: broadcast_rows(net, to_f32(net, net.slice(mod_row, 1, 2 * d, d)?)?, seq)?,
    })
}

fn concat_mods<'p>(net: &Net<'p>, triples: &[ModTriple<'p>]) -> AuthorResult<ModTriple<'p>> {
    if triples.len() == 1 {
        return Ok(triples[0]);
    }
    let shifts: Vec<_> = triples.iter().map(|t| t.shift).collect();
    let scales: Vec<_> = triples.iter().map(|t| t.scale).collect();
    let gates: Vec<_> = triples.iter().map(|t| t.gate).collect();
    Ok(ModTriple {
        shift: net.concat(&shifts, 0)?,
        scale: net.concat(&scales, 0)?,
        gate: net.concat(&gates, 0)?,
    })
}

fn embed_timestep<'p>(
    net: &Net<'p>,
    t_sin: Value<'p>,
    t_target_sin: Option<Value<'p>>,
    d: usize,
) -> AuthorResult<Value<'p>> {
    let ts = net.sub("timestep_embedder");
    let mut temb = ts.linear("linear_2", ts.silu(ts.linear("linear_1", t_sin, d)?)?, d)?;
    if let Some(t_target) = t_target_sin {
        let tt = net.sub("target_timestep_embedder");
        let target = tt.linear("linear_2", tt.silu(tt.linear("linear_1", t_target, d)?)?, d)?;
        temb = net.add(temb, target)?;
    }
    net.silu(temb)
}

/// Uniform FLUX.3 Klein parallel block (`KleinBlock`, 8 zero-bias weights):
/// `normed = (1 + scale) * LN_no_affine(x) + shift`; parallel Attention (FP32 Q/K RMSNorm + 4D
/// interleaved RoPE) + parallel SwiGLU (`gate_first=true`); `x + gate * (attn_out + ff_out)`.
///
/// Like the deleted v1 block, AdaLN is fused into each consumer (`modulate_linear`: F32 LN and
/// `1 + scale`, one rounding) and the gated residual is F32 with one rounding.
fn klein_parallel_block<'p>(
    blk: &Net<'p>,
    x: Value<'p>,
    mod3: ModTriple<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
    cfg: &Flux3KleinConfig,
) -> AuthorResult<Value<'p>> {
    let seq = blk.shape(x)?[0];
    let (d, h, hd, ff, eps) = (cfg.dim, cfg.num_heads, cfg.head_dim, cfg.ff_inner_dim(), cfg.eps);
    let act = blk.dtype(x)?;

    let attn = blk.sub("attn");
    let q = attn.reshape(attn.modulate_linear(x, mod3.shift, mod3.scale, "to_q", d, eps)?, [1, seq, h, hd])?;
    let k = attn.reshape(attn.modulate_linear(x, mod3.shift, mod3.scale, "to_k", d, eps)?, [1, seq, h, hd])?;
    let v = attn.reshape(attn.modulate_linear(x, mod3.shift, mod3.scale, "to_v", d, eps)?, [1, seq, h, hd])?;
    let (q, k) = attn.qk_norm_rope(q, k, cos, sin, cfg.eps)?;
    let attended = attn.attention(
        q,
        k,
        v,
        AttentionParams { heads: h, kv_heads: h, head_dim: hd, mask: AttentionMask::Dense, scale: None },
    )?;
    let attn_out = attn.sub("to_out").linear("0", attn.reshape(attended, [seq, d])?, d)?;

    let ffn = blk.sub("ff");
    let h_ff = ffn.modulate_linear(x, mod3.shift, mod3.scale, "linear_in", 2 * ff, eps)?;
    let ff_act = ffn.silu_mul(ffn.slice(h_ff, 1, 0, ff)?, ffn.slice(h_ff, 1, ff, ff)?)?;
    let ff_out = ffn.linear("linear_out", ff_act, d)?;

    let branch = to_f32(blk, blk.add(attn_out, ff_out)?)?;
    let out = blk.add(to_f32(blk, x)?, blk.mul(mod3.gate, branch)?)?;
    if act == DType::F32 { Ok(out) } else { blk.cast(out, act) }
}

fn run_mode_blocks<'p>(
    net: &Net<'p>,
    collection: &str,
    mut h: Value<'p>,
    mod_row: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
    cfg: &Flux3KleinConfig,
) -> AuthorResult<Value<'p>> {
    let seq = net.shape(h)?[0];
    let mod3 = expand_mod(net, mod_row, cfg.dim, seq, false)?;
    for idx in 0..cfg.num_mode_blocks {
        h = net.block(idx, collection, |blk| klein_parallel_block(blk, h, mod3, cos, sin, cfg))?;
    }
    Ok(h)
}

#[allow(clippy::too_many_arguments)]
fn run_joint_blocks_and_head<'p>(
    net: &Net<'p>,
    img_h: Value<'p>,
    txt_h: Value<'p>,
    ref_pair: Option<(Value<'p>, Value<'p>)>,
    single_mod_img: Value<'p>,
    single_mod_txt: Value<'p>,
    mod_final: Value<'p>,
    cos_joint: Value<'p>,
    sin_joint: Value<'p>,
    cfg: &Flux3KleinConfig,
) -> AuthorResult<Value<'p>> {
    let d = cfg.dim;
    let img_tokens = net.shape(img_h)?[0];
    let txt_tokens = net.shape(txt_h)?[0];
    let img_m = expand_mod(net, single_mod_img, d, img_tokens, true)?;
    let txt_m = expand_mod(net, single_mod_txt, d, txt_tokens, true)?;

    let (mut joint, joint_mod) = if let Some((ref_h, single_mod_ref)) = ref_pair {
        let ref_m = expand_mod(net, single_mod_ref, d, net.shape(ref_h)?[0], true)?;
        (net.concat(&[img_h, txt_h, ref_h], 0)?, concat_mods(net, &[img_m, txt_m, ref_m])?)
    } else {
        (net.concat(&[img_h, txt_h], 0)?, concat_mods(net, &[img_m, txt_m])?)
    };

    for idx in 0..cfg.num_single_blocks {
        joint = net.block(idx, "single_transformer_blocks", |blk| {
            klein_parallel_block(blk, joint, joint_mod, cos_joint, sin_joint, cfg)
        })?;
    }

    // Diffusers `AdaLayerNormContinuous` order is `(scale, shift)`; fused like the v1 `AdaLnLayerNorm` prologue.
    let target_img = net.slice(joint, 0, 0, img_tokens)?;
    let final_scale = net.slice(mod_final, 1, 0, d)?;
    let final_shift = net.slice(mod_final, 1, d, d)?;
    net.modulate_linear(target_img, final_shift, final_scale, "proj_out", cfg.out_channels, cfg.eps)
}

/// Complete single-recording FLUX.3 Klein DiT forward (`mode_blocks.image`, optional
/// `mode_blocks.image_cond`, `txt_mode_blocks`, `single_transformer_blocks`, and final head).
#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_forward<'p>(
    net: &Net<'p>,
    cfg: &Flux3KleinConfig,
    latent: Value<'p>,
    text_embeds: Value<'p>,
    t_sin: Value<'p>,
    t_zero_sin: Value<'p>,
    cos_joint: Value<'p>,
    sin_joint: Value<'p>,
    t_target_sin: Option<Value<'p>>,
    ref_latents: Option<Value<'p>>,
) -> AuthorResult<Value<'p>> {
    let d = cfg.dim;
    let img_tokens = net.shape(latent)?[0];
    let txt_tokens = net.shape(text_embeds)?[0];

    let img_act = embed_timestep(net, t_sin, t_target_sin, d)?;
    let early_mod_img = net.sub("early_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let single_mod_img = net.sub("single_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let mod_final = net.sub("norm_out").linear("linear", img_act, 2 * d)?;
    let img_in = net.sub("x_embedders").linear("image", latent, d)?;

    let cond_act = embed_timestep(net, t_zero_sin, t_target_sin, d)?;
    let early_mod_txt = net.sub("early_stream_modulations.txt").linear("linear", cond_act, 3 * d)?;
    let single_mod_txt = net.sub("single_stream_modulations.txt").linear("linear", cond_act, 3 * d)?;
    let txt_in = net.linear("context_embedder", text_embeds, d)?;

    let ref_pre = match ref_latents {
        Some(ref_lat) => Some((
            net.sub("x_embedders").linear("image_cond", ref_lat, d)?,
            net.sub("early_stream_modulations.image_cond").linear("linear", cond_act, 3 * d)?,
            net.sub("single_stream_modulations.image_cond").linear("linear", cond_act, 3 * d)?,
            net.shape(ref_lat)?[0],
        )),
        None => None,
    };

    let img_h = run_mode_blocks(
        net,
        "mode_blocks.image",
        img_in,
        early_mod_img,
        net.slice(cos_joint, 0, 0, img_tokens)?,
        net.slice(sin_joint, 0, 0, img_tokens)?,
        cfg,
    )?;
    let ref_pair = match ref_pre {
        Some((ref_in, early_mod_ref, single_mod_ref, ref_tokens)) => {
            let start = img_tokens + txt_tokens;
            let ref_h = run_mode_blocks(
                net,
                "mode_blocks.image_cond",
                ref_in,
                early_mod_ref,
                net.slice(cos_joint, 0, start, ref_tokens)?,
                net.slice(sin_joint, 0, start, ref_tokens)?,
                cfg,
            )?;
            Some((ref_h, single_mod_ref))
        }
        None => None,
    };
    let txt_h = run_mode_blocks(
        net,
        "txt_mode_blocks",
        txt_in,
        early_mod_txt,
        net.slice(cos_joint, 0, img_tokens, txt_tokens)?,
        net.slice(sin_joint, 0, img_tokens, txt_tokens)?,
        cfg,
    )?;

    run_joint_blocks_and_head(
        net, img_h, txt_h, ref_pair, single_mod_img, single_mod_txt, mod_final, cos_joint, sin_joint, cfg,
    )
}

/// Base (`flow_map = false`) condition-caching precompute pass at `t = 0.0`.
#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_conditions_forward<'p>(
    net: &Net<'p>,
    cfg: &Flux3KleinConfig,
    t_zero_sin: Value<'p>,
    text_embeds: Value<'p>,
    cos_txt: Value<'p>,
    sin_txt: Value<'p>,
    ref_inputs: Option<(Value<'p>, Value<'p>, Value<'p>)>,
) -> AuthorResult<Vec<Value<'p>>> {
    let d = cfg.dim;
    let cond_act = embed_timestep(net, t_zero_sin, None, d)?;
    let early_mod_txt = net.sub("early_stream_modulations.txt").linear("linear", cond_act, 3 * d)?;
    let single_mod_txt = net.sub("single_stream_modulations.txt").linear("linear", cond_act, 3 * d)?;
    let txt_in = net.linear("context_embedder", text_embeds, d)?;

    let ref_out = match ref_inputs {
        Some((ref_lat, cos_ref, sin_ref)) => {
            let early_mod_ref = net.sub("early_stream_modulations.image_cond").linear("linear", cond_act, 3 * d)?;
            let single_mod_ref = net.sub("single_stream_modulations.image_cond").linear("linear", cond_act, 3 * d)?;
            let ref_in = net.sub("x_embedders").linear("image_cond", ref_lat, d)?;
            let ref_h = run_mode_blocks(net, "mode_blocks.image_cond", ref_in, early_mod_ref, cos_ref, sin_ref, cfg)?;
            Some((ref_h, single_mod_ref))
        }
        None => None,
    };
    let txt_h = run_mode_blocks(net, "txt_mode_blocks", txt_in, early_mod_txt, cos_txt, sin_txt, cfg)?;

    let mut outs = vec![txt_h, single_mod_txt];
    if let Some((ref_h, single_mod_ref)) = ref_out {
        outs.extend([ref_h, single_mod_ref]);
    }
    Ok(outs)
}

/// Base (`flow_map = false`) cached-condition denoising step forward (`mode_blocks.image` +
/// `single_transformer_blocks` + head).
#[allow(clippy::too_many_arguments)]
pub fn flux3_klein_cached_step_forward<'p>(
    net: &Net<'p>,
    cfg: &Flux3KleinConfig,
    latent: Value<'p>,
    t_sin: Value<'p>,
    txt_hidden: Value<'p>,
    single_mod_txt: Value<'p>,
    cos_joint: Value<'p>,
    sin_joint: Value<'p>,
    ref_cached: Option<(Value<'p>, Value<'p>)>,
) -> AuthorResult<Value<'p>> {
    let d = cfg.dim;
    let img_tokens = net.shape(latent)?[0];
    let img_act = embed_timestep(net, t_sin, None, d)?;
    let early_mod_img = net.sub("early_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let single_mod_img = net.sub("single_stream_modulations.image").linear("linear", img_act, 3 * d)?;
    let mod_final = net.sub("norm_out").linear("linear", img_act, 2 * d)?;
    let img_in = net.sub("x_embedders").linear("image", latent, d)?;
    let img_h = run_mode_blocks(
        net,
        "mode_blocks.image",
        img_in,
        early_mod_img,
        net.slice(cos_joint, 0, 0, img_tokens)?,
        net.slice(sin_joint, 0, 0, img_tokens)?,
        cfg,
    )?;
    run_joint_blocks_and_head(
        net, img_h, txt_hidden, ref_cached, single_mod_img, single_mod_txt, mod_final, cos_joint, sin_joint, cfg,
    )
}

// ============================================================================
// Graph Recorders, Single-Source Manifest Derivation & Synthetic Weights
// ============================================================================

/// Record [`flux3_klein_forward`] into an immutable [`OpGraph`].
pub fn record_flux3_klein_graph(
    cfg: &Flux3KleinConfig,
    img_tokens: usize,
    txt_tokens: usize,
    ref_tokens: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let (s_total, half_hd) = (img_tokens + txt_tokens + ref_tokens, cfg.head_dim / 2);
    let mut descs = vec![
        ("latent", TensorDesc::contiguous(vec![img_tokens, cfg.in_channels], dtype)),
        ("text_embeds", TensorDesc::contiguous(vec![txt_tokens, cfg.joint_attention_dim], dtype)),
        ("t_sin", TensorDesc::contiguous(vec![1, cfg.timestep_channels], dtype)),
        ("t_zero_sin", TensorDesc::contiguous(vec![1, cfg.timestep_channels], dtype)),
        ("cos_joint", TensorDesc::contiguous(vec![s_total, half_hd], DType::F32)),
        ("sin_joint", TensorDesc::contiguous(vec![s_total, half_hd], DType::F32)),
    ];
    if cfg.flow_map {
        descs.push(("t_target_sin", TensorDesc::contiguous(vec![1, cfg.timestep_channels], dtype)));
    }
    if ref_tokens > 0 {
        descs.push(("ref_latents", TensorDesc::contiguous(vec![ref_tokens, cfg.cond_in_channels], dtype)));
    }
    Net::record(&descs, resolver, |net, ins| {
        let mut cursor = 6usize;
        let t_target = cfg.flow_map.then(|| { let v = ins[cursor]; cursor += 1; v });
        let ref_lat = (ref_tokens > 0).then(|| ins[cursor]);
        flux3_klein_forward(net, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], t_target, ref_lat)
    })
}

/// Record [`flux3_klein_conditions_forward`] into a multi-output [`OpGraph`].
pub fn record_flux3_conditions_graph(
    cfg: &Flux3KleinConfig,
    txt_tokens: usize,
    ref_tokens: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let half_hd = cfg.head_dim / 2;
    let mut descs = vec![
        ("t_zero_sin", TensorDesc::contiguous(vec![1, cfg.timestep_channels], dtype)),
        ("text_embeds", TensorDesc::contiguous(vec![txt_tokens, cfg.joint_attention_dim], dtype)),
        ("cos_txt", TensorDesc::contiguous(vec![txt_tokens, half_hd], DType::F32)),
        ("sin_txt", TensorDesc::contiguous(vec![txt_tokens, half_hd], DType::F32)),
    ];
    if ref_tokens > 0 {
        descs.push(("ref_latents", TensorDesc::contiguous(vec![ref_tokens, cfg.cond_in_channels], dtype)));
        descs.push(("cos_ref", TensorDesc::contiguous(vec![ref_tokens, half_hd], DType::F32)));
        descs.push(("sin_ref", TensorDesc::contiguous(vec![ref_tokens, half_hd], DType::F32)));
    }
    Net::record_multi(&descs, resolver, |net, ins| {
        let refs = (ref_tokens > 0).then(|| (ins[4], ins[5], ins[6]));
        flux3_klein_conditions_forward(net, cfg, ins[0], ins[1], ins[2], ins[3], refs)
    })
}

/// Record [`flux3_klein_cached_step_forward`] into an immutable [`OpGraph`].
pub fn record_flux3_cached_step_graph(
    cfg: &Flux3KleinConfig,
    img_tokens: usize,
    txt_tokens: usize,
    ref_tokens: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let (s_total, half_hd, d) = (img_tokens + txt_tokens + ref_tokens, cfg.head_dim / 2, cfg.dim);
    let mut descs = vec![
        ("latent", TensorDesc::contiguous(vec![img_tokens, cfg.in_channels], dtype)),
        ("t_sin", TensorDesc::contiguous(vec![1, cfg.timestep_channels], dtype)),
        ("txt_hidden", TensorDesc::contiguous(vec![txt_tokens, d], dtype)),
        ("single_mod_txt", TensorDesc::contiguous(vec![1, 3 * d], dtype)),
        ("cos_joint", TensorDesc::contiguous(vec![s_total, half_hd], DType::F32)),
        ("sin_joint", TensorDesc::contiguous(vec![s_total, half_hd], DType::F32)),
    ];
    if ref_tokens > 0 {
        descs.push(("ref_hidden", TensorDesc::contiguous(vec![ref_tokens, d], dtype)));
        descs.push(("single_mod_ref", TensorDesc::contiguous(vec![1, 3 * d], dtype)));
    }
    Net::record(&descs, resolver, |net, ins| {
        let refs = (ref_tokens > 0).then(|| (ins[6], ins[7]));
        flux3_klein_cached_step_forward(net, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], refs)
    })
}

struct ManifestProbeResolver;
impl WeightResolver for ManifestProbeResolver {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(2, WeightEncoding::Bf16))
    }
    // Klein is zero-bias: `modulate_linear` probes for an optional `.bias`.
    fn contains(&self, _slot: &str, key: &str) -> bool { !key.ends_with(".bias") }
}

/// Derive `(ExpectedTensor, BlockGroupSpec)` directly from ONE recording of [`flux3_klein_forward`].
pub fn derive_manifest_from_author_forward(
    cfg: &Flux3KleinConfig,
) -> strassen::Result<(Vec<ExpectedTensor>, Vec<BlockGroupSpec>)> {
    cfg.validate()?;
    let graph = record_flux3_klein_graph(cfg, 1, 1, 1, DType::Bf16, &ManifestProbeResolver)
        .map_err(|e| strassen::Error::Config(e.to_string()))?;

    let (mut shapes, mut keys, mut seen) = (BTreeMap::new(), Vec::new(), BTreeSet::new());
    let mut record = |key: &str, shape: Vec<u64>| {
        if seen.insert(key.to_owned()) {
            keys.push(key.to_owned());
            shapes.insert(key.to_owned(), shape);
        }
    };
    for node in &graph.nodes {
        match &node.op {
            OpKind::Linear { in_features, out_features, weight, .. }
            | OpKind::ModulateLinear { in_features, out_features, weight, .. } => {
                record(&weight.key, vec![*out_features as u64, *in_features as u64]);
            }
            OpKind::QkNormRope { head_dim, q_weight, k_weight, .. } => {
                record(&q_weight.key, vec![*head_dim as u64]);
                record(&k_weight.key, vec![*head_dim as u64]);
            }
            _ => {}
        }
    }

    let expected_tensors = keys
        .into_iter()
        .map(|key| ExpectedTensor {
            shape: shapes.remove(&key).expect("shape recorded"),
            quantizable: flux3_klein_tensor_lane(QuantLane::Int8ConvRot, &key) != QuantLane::Bf16,
            optional: false,
            key,
        })
        .collect();

    let mut block_groups = Vec::with_capacity(1 + graph.blocks.len());
    block_groups.push(BlockGroupSpec {
        name: "pinned_shared".to_owned(),
        kind: BlockGroupKind::PinnedShared,
        tensor_keys: graph.pinned_weights.iter().map(|w| w.key.clone()).collect(),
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

/// Deterministic synthetic weight values for one declared tensor index/key.
pub(crate) fn synthetic_tensor_values(key: &str, t_idx: usize, numel: usize, seed: u64) -> Vec<f32> {
    let is_norm = key.contains(".norm_");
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

/// Populate deterministic synthetic weights for [`flux3_klein_forward`] into `resolver` + `backend`.
pub fn populate_synthetic_klein_weights(
    cfg: &Flux3KleinConfig,
    seed: u64,
    dtype: DType,
    backend: &mut LiveExecBackend,
) -> strassen::Result<MemoryWeightResolver> {
    let (tensors, _) = derive_manifest_from_author_forward(cfg)?;
    let encoding = match dtype {
        DType::F32 => WeightEncoding::F32,
        DType::Fp16 => WeightEncoding::F16,
        DType::Bf16 => WeightEncoding::Bf16,
        other => return Err(strassen::Error::Config(format!("unsupported synthetic dtype {other}"))),
    };
    let mut resolver = MemoryWeightResolver::new();
    for (t_idx, exp) in tensors.iter().enumerate() {
        let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
        let vals = synthetic_tensor_values(&exp.key, t_idx, shape.iter().product(), seed);
        resolver
            .insert_shaped("model", &exp.key, shape, encoding)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let bytes = encode_f32_slice(&vals, dtype).map_err(|e| strassen::Error::Config(e.to_string()))?;
        backend.insert_weight_bytes("model", &exp.key, bytes);
    }
    Ok(resolver)
}
