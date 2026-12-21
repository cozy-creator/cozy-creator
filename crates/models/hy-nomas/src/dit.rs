//! `HyNomasDiT` (`CPTHYNomasDiffusionTransformer` / `HyNomasTransformer3DModel`, 8.553B,
//! 2,268 canonical tensors) authored cleanly on `strassen::author::Net` +
//! `strassen::exec::CudaExecBackend` + `OomStepDownRunner` (`#![forbid(unsafe_code)]`).
//!
//! One single forward definition drives:
//! - Weight binding validation & `DitArchitecture` 2,268-tensor / 55-block-group manifest,
//! - Kernel selection, liveness arena layout, 4-regime residency planning, schedule verification,
//! - Live CPU & CUDA execution via `compile_plan_for` + `OomStepDownRunner` with zero duplicated
//!   platform plumbing.
//!
//! Two execution layouts share the exact same `Net` block math:
//! - **Turn-0 / no-KV full graph (`hist_len == 0 && !update_cache`):** all 54 paired
//!   (`double_blocks.{i}` + `action_modules.{i}`) blocks recorded into ONE `OpGraph` for
//!   4-regime `PartialResidentPin`/`StreamTail` lookahead and tier-0 CUDA Graph capture.
//! - **Multi-turn KV / KV-write layer-by-layer mode (`hist_len > 0 || update_cache`):**
//!   prologue -> 54 cached single-layer graphs -> epilogue on the same `CudaExecBackend`, keeping
//!   peak GPU KV staging strictly at **1 layer** (~130 MiB) instead of materializing 54 layers of
//!   KV history inside a single static arena.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, RwLock};

use strassen::DType;
use strassen::adapter::{LoraDelta, LoraSet};
use strassen::author::{
    AuthorResult, MemoryWeightResolver, Net, Value, WeightMeta, WeightResolver, WeightSlot,
    compile_plan_for, decode_f32_slice, encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, ExecError, ExecOutput,
    HardwareBudget, OomStepDownRunner, OpGraph, OpKind, PlanLadder, ResidencyMode,
    StepDownAttempt, StepDownOutcome, StepDownReceipt, TensorDesc, ValId, WeightByteSource,
    WeightEncoding,
};
use strassen::kernels::QuantLane;
use strassen::models::{BlockGroupKind, BlockGroupSpec, ExpectedTensor};
use strassen::{Error, Result};
use tensorfs::format::{Body, Dtype as CozyDtype};
use tensorfs::store::Checkpoint;

use crate::config::{HY_NOMAS_DEFAULT_STEPS, HyNomasConfig, hy_nomas_tensor_lane};
use crate::kv_cache::HyNomasKvCache;

const DEFAULT_FALLBACK_VRAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;

// ============================================================================
// Sinusoidal Timestep & 3D / Camera Interleaved RoPE Tables (Host FP64 -> F32)
// ============================================================================

/// Compute Hy-Nomas cos-first sinusoidal timestep embedding (`max_period = 10000.0`) in FP32.
pub fn hy_nomas_sinusoidal_embedding_f32(timesteps: &[f32], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let max_period = 10_000.0_f64;
    let freqs: Vec<f64> = (0..half)
        .map(|k| (-max_period.ln() * (k as f64) / (half as f64)).exp())
        .collect();
    let mut out = vec![0.0_f32; timesteps.len() * dim];
    for (b, &t) in timesteps.iter().enumerate() {
        let tf = f64::from(t);
        let row = b * dim;
        for (k, &f) in freqs.iter().enumerate() {
            let angle = tf * f;
            out[row + k] = angle.cos() as f32;
            out[row + half + k] = angle.sin() as f32;
        }
    }
    out
}

/// Compute N-D interleaved RoPE `(cos, sin)` tables (`[N, sum(axes_dim)/2]` FP32) in FP64.
pub fn compute_nd_interleaved_rope_cos_sin(
    positions: &[[f64; 3]],
    axes_dim: [usize; 3],
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half_total: usize = axes_dim.iter().sum::<usize>() / 2;
    let inv_freqs: [Vec<f64>; 3] = std::array::from_fn(|ax| {
        let d = axes_dim[ax];
        (0..d / 2)
            .map(|i| 1.0_f64 / theta.powf(((2 * i) as f64) / (d as f64)))
            .collect()
    });
    let seq = positions.len();
    let mut cos = vec![0.0_f32; seq * half_total];
    let mut sin = vec![0.0_f32; seq * half_total];
    for (s, pos) in positions.iter().enumerate() {
        let mut off = s * half_total;
        for ax in 0..3 {
            let p = pos[ax];
            for &inv in &inv_freqs[ax] {
                let ang = p * inv;
                cos[off] = ang.cos() as f32;
                sin[off] = ang.sin() as f32;
                off += 1;
            }
        }
    }
    (cos, sin)
}

/// Build 3D interleaved RoPE `(cos, sin)` (`[T*H*W, head_dim/2]` FP32) shifted by `time_offset`.
pub fn compute_hy_nomas_3d_rope_cos_sin(
    t_len: usize,
    h_len: usize,
    w_len: usize,
    time_offset: usize,
    axes_dim: [usize; 3],
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let mut positions = Vec::with_capacity(t_len * h_len * w_len);
    for t in 0..t_len {
        let tf = (t + time_offset) as f64;
        for h in 0..h_len {
            let hf = h as f64;
            for w in 0..w_len {
                positions.push([tf, hf, w as f64]);
            }
        }
    }
    compute_nd_interleaved_rope_cos_sin(&positions, axes_dim, theta)
}

/// Build 1D temporal camera RoPE `(cos, sin)` (`[t_len, cam_head_dim/2]` FP32).
pub fn compute_camera_temporal_rope_cos_sin(
    t_len: usize,
    time_offset: usize,
    axes_dim: [usize; 3],
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let positions: Vec<[f64; 3]> = (0..t_len)
        .map(|t| [(t + time_offset) as f64, 0.0, 0.0])
        .collect();
    compute_nd_interleaved_rope_cos_sin(&positions, axes_dim, theta)
}

/// Build spatial-expanded camera temporal RoPE (`[t_len * hw, cam_head_dim/2]` FP32).
pub fn compute_camera_img_rope_cos_sin(
    t_len: usize,
    hw: usize,
    time_offset: usize,
    axes_dim: [usize; 3],
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let mut positions = Vec::with_capacity(t_len * hw);
    for t in 0..t_len {
        let tf = (t + time_offset) as f64;
        for _ in 0..hw {
            positions.push([tf, 0.0, 0.0]);
        }
    }
    compute_nd_interleaved_rope_cos_sin(&positions, axes_dim, theta)
}

// ============================================================================
// Pure `strassen::author::Net` Helpers & Forward Mathematics
// ============================================================================

/// Replicate `x` along `axis` `count` times via O(log2(count)) `concat` (strict equal shapes).
pub(crate) fn repeat_axis<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    axis: usize,
    count: usize,
) -> AuthorResult<Value<'p>> {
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

/// Broadcast `[B, D]` to `[B, seq, D]`.
fn broadcast_bd_to_bsd<'p>(net: &Net<'p>, v: Value<'p>, seq: usize) -> AuthorResult<Value<'p>> {
    let sh = net.shape(v)?;
    let (b, d) = (sh[0], sh[1]);
    let expanded = net.reshape(v, [b, 1, d])?;
    repeat_axis(net, expanded, 1, seq)
}

/// Prepare `(shift, scale)` for `net.modulate_linear(x [B, S, D], shift, scale, ...)`:
/// when `B == 1`, `[1, D]` tiles all `S` rows with zero broadcast; when `B > 1`, broadcast to
/// `[B, S, D]` so each batch row receives its own modulation slice.
fn prepare_modulate_pair<'p>(
    net: &Net<'p>,
    shift: Value<'p>,
    scale: Value<'p>,
    b: usize,
    seq: usize,
) -> AuthorResult<(Value<'p>, Value<'p>)> {
    if b == 1 {
        Ok((shift, scale))
    } else {
        Ok((
            broadcast_bd_to_bsd(net, shift, seq)?,
            broadcast_bd_to_bsd(net, scale, seq)?,
        ))
    }
}

/// Exact F32-accumulated gated residual `x + gate * delta` (single rounding back to `act_dtype`,
/// matching v1 `gate_residual_in_place` and `#5356`/`#5359`).
fn gated_residual_f32<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    delta: Value<'p>,
    gate_bd: Value<'p>,
    seq: usize,
) -> AuthorResult<Value<'p>> {
    let act_dtype = net.desc(x)?.dtype;
    let gate_bsd = broadcast_bd_to_bsd(net, gate_bd, seq)?;
    if act_dtype == DType::F32 {
        let scaled = net.mul(delta, gate_bsd)?;
        net.add(x, scaled)
    } else {
        let x_f32 = net.cast(x, DType::F32)?;
        let d_f32 = net.cast(delta, DType::F32)?;
        let g_f32 = net.cast(gate_bsd, DType::F32)?;
        let scaled = net.mul(d_f32, g_f32)?;
        let sum = net.add(x_f32, scaled)?;
        net.cast(sum, act_dtype)
    }
}

/// `TimestepEmbedder` (`mlp.0 -> SiLU -> mlp.2`).
fn timestep_embedder_forward<'p>(
    net: &Net<'p>,
    t_freq: Value<'p>,
    hidden_size: usize,
) -> AuthorResult<Value<'p>> {
    let mlp = net.sub("mlp");
    let h = mlp.silu(mlp.linear_bias("0", t_freq, hidden_size)?)?;
    mlp.linear_bias("2", h, hidden_size)
}

/// One `IndividualTokenRefinerBlock` inside `txt_in` (pre-LN, bias QKV, no RoPE, SiLU MLP,
/// F32-accumulated gated residual).
fn individual_token_refiner_block<'p>(
    net: &Net<'p>,
    cfg: &HyNomasConfig,
    x: Value<'p>,
    c: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let sh = net.shape(x)?;
    let (b, s, d) = (sh[0], sh[1], sh[2]);
    let ff = cfg.mlp_hidden_size;
    let c_silu = net.silu(c)?;
    let gates = net.linear_bias("adaLN_modulation.1", c_silu, 2 * d)?;
    let gate_msa = net.slice(gates, 1, 0, d)?;
    let gate_mlp = net.slice(gates, 1, d, d)?;

    // 1. Self-attention.
    let normed1 = net.layer_norm("norm1", x, cfg.norm_eps, true)?;
    let attn_net = if cfg.flat_attn_keys {
        net.sub("")
    } else {
        net.sub("attn")
    };
    let qkv = attn_net.linear_bias("self_attn_qkv", normed1, 3 * d)?;
    let q = attn_net.reshape(attn_net.slice(qkv, 2, 0, d)?, [b, s, cfg.num_heads, cfg.head_dim])?;
    let k = attn_net.reshape(attn_net.slice(qkv, 2, d, d)?, [b, s, cfg.num_heads, cfg.head_dim])?;
    let v = attn_net.reshape(
        attn_net.slice(qkv, 2, 2 * d, d)?,
        [b, s, cfg.num_heads, cfg.head_dim],
    )?;
    let attn_out = attn_net.attention(
        q,
        k,
        v,
        AttentionParams {
            heads: cfg.num_heads,
            kv_heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            mask: AttentionMask::Dense,
            scale: None,
        },
    )?;
    let attn_flat = attn_net.reshape(attn_out, [b, s, d])?;
    let proj = attn_net.linear_bias("self_attn_proj", attn_flat, d)?;
    let x = gated_residual_f32(net, x, proj, gate_msa, s)?;

    // 2. SiLU MLP.
    let normed2 = net.layer_norm("norm2", x, cfg.norm_eps, true)?;
    let mlp = net.sub("mlp");
    let h = mlp.silu(mlp.linear_bias("fc1", normed2, ff)?)?;
    let mlp_out = mlp.linear_bias("fc2", h, d)?;
    gated_residual_f32(net, x, mlp_out, gate_mlp, s)
}

/// Pinned prologue returning `(img, txt, vec_emb, vec_silu, optional cam_emb)`.
#[allow(clippy::too_many_arguments)]
pub fn hy_nomas_prologue_forward<'p>(
    net: &Net<'p>,
    cfg: &HyNomasConfig,
    img_tokens_in: Value<'p>,
    txt_valid: Value<'p>,
    txt_pooled: Value<'p>,
    t_freq: Value<'p>,
    cam_ext: Option<Value<'p>>,
) -> AuthorResult<(Value<'p>, Value<'p>, Value<'p>, Value<'p>, Option<Value<'p>>)> {
    let d = cfg.hidden_size;
    // `img_in.proj` is Conv3d(C_in -> D, k=(1,1,1), bias=true) == exact Linear(C_in -> D) on [B, L_img, C_in].
    let img = net.linear_bias("img_in.proj", img_tokens_in, d)?;
    let vec_emb = timestep_embedder_forward(&net.sub("time_in"), t_freq, d)?;
    let vec_silu = net.silu(vec_emb)?;

    // `txt_in: SingleTokenRefinerPerBlock`.
    let txt_in = net.sub("txt_in");
    let t_emb = timestep_embedder_forward(&txt_in.sub("t_embedder"), t_freq, d)?;
    let c_emb_net = txt_in.sub("c_embedder");
    let c_h = c_emb_net.silu(c_emb_net.linear_bias("linear_1", txt_pooled, d)?)?;
    let c_emb = c_emb_net.linear_bias("linear_2", c_h, d)?;
    let c = txt_in.add(c_emb, t_emb)?;
    let mut txt = txt_in.linear_bias("input_embedder", txt_valid, d)?;
    let blocks_net = txt_in.sub("individual_token_refiner.blocks");
    for i in 0..cfg.refiner_depth {
        txt = individual_token_refiner_block(&blocks_net.sub(i.to_string()), cfg, txt, c)?;
    }

    // Optional camera extrinsics MLP: `e = lin(e); e = e + l2(silu(l1(e)))`.
    let cam_emb = if let Some(ext) = cam_ext {
        let e = net.linear_bias("extrinsics_embedding_camctrl", ext, 64)?;
        let h = net.silu(net.linear_bias("c2ws_hidden_states_layer1", e, 64)?)?;
        let delta = net.linear_bias("c2ws_hidden_states_layer2", h, 64)?;
        Some(net.add(e, delta)?)
    } else {
        None
    };

    Ok((img, txt, vec_emb, vec_silu, cam_emb))
}

/// One `MMDoubleStreamBlock` returning `(img_out, txt_out, k_cur, v_cur)` (`k_cur`/`v_cur` are
/// `[B, L_img + L_txt, H, D]` for post-segment KV staging when `update_cache == true`).
#[allow(clippy::too_many_arguments)]
pub fn hy_nomas_double_block_forward<'p>(
    blk: &Net<'p>,
    cfg: &HyNomasConfig,
    img: Value<'p>,
    txt: Value<'p>,
    vec_silu: Value<'p>,
    img_cos: Value<'p>,
    img_sin: Value<'p>,
    kv_hist: Option<(Value<'p>, Value<'p>)>,
) -> AuthorResult<(Value<'p>, Value<'p>, Value<'p>, Value<'p>)> {
    let img_sh = blk.shape(img)?;
    let txt_sh = blk.shape(txt)?;
    let (b, l_img, d) = (img_sh[0], img_sh[1], img_sh[2]);
    let l_txt = txt_sh[1];
    let ff = cfg.mlp_hidden_size;
    let eps = cfg.norm_eps;

    let img_mods = blk.linear_bias("img_mod.linear", vec_silu, 6 * d)?;
    let txt_mods = blk.linear_bias("txt_mod.linear", vec_silu, 6 * d)?;

    let (img_shift1, img_scale1) = prepare_modulate_pair(
        blk,
        blk.slice(img_mods, 1, 0, d)?,
        blk.slice(img_mods, 1, d, d)?,
        b,
        l_img,
    )?;
    let img_gate1 = blk.slice(img_mods, 1, 2 * d, d)?;
    let (img_shift2, img_scale2) = prepare_modulate_pair(
        blk,
        blk.slice(img_mods, 1, 3 * d, d)?,
        blk.slice(img_mods, 1, 4 * d, d)?,
        b,
        l_img,
    )?;
    let img_gate2 = blk.slice(img_mods, 1, 5 * d, d)?;

    let (txt_shift1, txt_scale1) = prepare_modulate_pair(
        blk,
        blk.slice(txt_mods, 1, 0, d)?,
        blk.slice(txt_mods, 1, d, d)?,
        b,
        l_txt,
    )?;
    let txt_gate1 = blk.slice(txt_mods, 1, 2 * d, d)?;
    let (txt_shift2, txt_scale2) = prepare_modulate_pair(
        blk,
        blk.slice(txt_mods, 1, 3 * d, d)?,
        blk.slice(txt_mods, 1, 4 * d, d)?,
        b,
        l_txt,
    )?;
    let txt_gate2 = blk.slice(txt_mods, 1, 5 * d, d)?;

    let attn_net = if cfg.flat_attn_keys {
        blk.sub("")
    } else {
        blk.sub("attn")
    };

    // 1. Fused F32-internal AdaLN + Q/K/V projections.
    let img_q = attn_net.reshape(
        attn_net.modulate_linear(img, img_shift1, img_scale1, "img_attn_q", d, eps)?,
        [b, l_img, cfg.num_heads, cfg.head_dim],
    )?;
    let img_k = attn_net.reshape(
        attn_net.modulate_linear(img, img_shift1, img_scale1, "img_attn_k", d, eps)?,
        [b, l_img, cfg.num_heads, cfg.head_dim],
    )?;
    let img_v = attn_net.reshape(
        attn_net.modulate_linear(img, img_shift1, img_scale1, "img_attn_v", d, eps)?,
        [b, l_img, cfg.num_heads, cfg.head_dim],
    )?;

    let txt_q_raw = attn_net.reshape(
        attn_net.modulate_linear(txt, txt_shift1, txt_scale1, "txt_attn_q", d, eps)?,
        [b, l_txt, cfg.num_heads, cfg.head_dim],
    )?;
    let txt_k_raw = attn_net.reshape(
        attn_net.modulate_linear(txt, txt_shift1, txt_scale1, "txt_attn_k", d, eps)?,
        [b, l_txt, cfg.num_heads, cfg.head_dim],
    )?;
    let txt_v = attn_net.reshape(
        attn_net.modulate_linear(txt, txt_shift1, txt_scale1, "txt_attn_v", d, eps)?,
        [b, l_txt, cfg.num_heads, cfg.head_dim],
    )?;

    // 2. Per-head QK-RMSNorm + 3D interleaved RoPE on img_q/img_k; RMSNorm (no RoPE) on txt_q/txt_k.
    let (img_q, img_k) = attn_net.qk_norm_rope_named(
        img_q,
        img_k,
        img_cos,
        img_sin,
        "img_attn_q_norm",
        "img_attn_k_norm",
        eps,
        true,
    )?;
    let txt_q = attn_net.rms_norm_weighted("txt_attn_q_norm", txt_q_raw, eps)?;
    let txt_k = attn_net.rms_norm_weighted("txt_attn_k_norm", txt_k_raw, eps)?;

    // 3. Joint attention over [history_kv | cur_img_kv | cur_txt_kv] (zero row_bias).
    let q_cur = attn_net.concat(&[img_q, txt_q], 1)?;
    let k_cur = attn_net.concat(&[img_k, txt_k], 1)?;
    let v_cur = attn_net.concat(&[img_v, txt_v], 1)?;
    let (k_full, v_full) = match kv_hist {
        Some((kh, vh)) => (
            attn_net.concat(&[kh, k_cur], 1)?,
            attn_net.concat(&[vh, v_cur], 1)?,
        ),
        None => (k_cur, v_cur),
    };

    let attn_out = attn_net.attention(
        q_cur,
        k_full,
        v_full,
        AttentionParams {
            heads: cfg.num_heads,
            kv_heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            mask: AttentionMask::Dense,
            scale: None,
        },
    )?;
    let attn_flat = attn_net.reshape(attn_out, [b, l_img + l_txt, d])?;
    let img_attn_slice = attn_net.slice(attn_flat, 1, 0, l_img)?;
    let txt_attn_slice = attn_net.slice(attn_flat, 1, l_img, l_txt)?;

    let img_proj = attn_net.linear_bias("img_attn_proj", img_attn_slice, d)?;
    let txt_proj = attn_net.linear_bias("txt_attn_proj", txt_attn_slice, d)?;
    let img = gated_residual_f32(blk, img, img_proj, img_gate1, l_img)?;
    let txt = gated_residual_f32(blk, txt, txt_proj, txt_gate1, l_txt)?;

    // 4. Pre-MLP fused F32-internal AdaLN + gelu_tanh FFN + F32 gated residual.
    let img_mlp = blk.sub("img_mlp");
    let img_h = img_mlp.gelu(img_mlp.modulate_linear(img, img_shift2, img_scale2, "fc1", ff, eps)?)?;
    let img_mlp_out = img_mlp.linear_bias("fc2", img_h, d)?;
    let img = gated_residual_f32(blk, img, img_mlp_out, img_gate2, l_img)?;

    let txt_mlp = blk.sub("txt_mlp");
    let txt_h = txt_mlp.gelu(txt_mlp.modulate_linear(txt, txt_shift2, txt_scale2, "fc1", ff, eps)?)?;
    let txt_mlp_out = txt_mlp.linear_bias("fc2", txt_h, d)?;
    let txt = gated_residual_f32(blk, txt, txt_mlp_out, txt_gate2, l_txt)?;

    Ok((img, txt, k_cur, v_cur))
}

/// One SE(3) camera cross-attention `ActionModule` (`action_modules.{i}`, 9 tensors).
#[allow(clippy::too_many_arguments)]
pub fn hy_nomas_action_module_forward<'p>(
    act: &Net<'p>,
    cfg: &HyNomasConfig,
    img: Value<'p>,
    cam_emb: Value<'p>,
    t_lat: usize,
    hw: usize,
    cam_img_cos: Value<'p>,
    cam_img_sin: Value<'p>,
    cam_kb_cos: Value<'p>,
    cam_kb_sin: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let img_sh = act.shape(img)?;
    let (b, l_img, d) = (img_sh[0], img_sh[1], img_sh[2]);
    let cam_h = cfg.camera_num_heads;
    let cam_hd = cfg.camera_head_dim();
    let cam_d = cam_h * cam_hd;
    let cam_e = cfg.camera_embed_dim;
    let eps = cfg.norm_eps;
    let theta = cfg.rope_theta as f32;

    let img_q = act.reshape(act.linear("img_attn_q", img, cam_d)?, [b, l_img, cam_h, cam_hd])?;
    let kb = act.sub("keyboard_embed");
    let kb_h = kb.silu(kb.linear_bias("0", cam_emb, cam_e)?)?;
    let kb_h = kb.linear_bias("2", kb_h, cam_e)?;
    let kb_kv = act.linear("keyboard_attn_kv", kb_h, 2 * cam_d)?;
    let kb_k = act.reshape(act.slice(kb_kv, 2, 0, cam_d)?, [b, t_lat, cam_h, cam_hd])?;
    let kb_v = act.reshape(act.slice(kb_kv, 2, cam_d, cam_d)?, [b, t_lat, cam_h, cam_hd])?;

    let img_q = act.rms_norm_weighted("key_attn_q_norm", img_q, eps)?;
    let img_q = act.rope(img_q, cam_img_cos, cam_img_sin, true, theta)?;
    let kb_k = act.rms_norm_weighted("key_attn_k_norm", kb_k, eps)?;
    let kb_k = act.rope(kb_k, cam_kb_cos, cam_kb_sin, true, theta)?;

    let attn_out = if cfg.per_chunk_camera_attn {
        // Exact per-frame cross-attention (`camera_chunk_size = 1`): batch frame dim with batch!
        let q_batched = act.reshape(img_q, [b * t_lat, hw, cam_h, cam_hd])?;
        let k_batched = act.reshape(kb_k, [b * t_lat, 1, cam_h, cam_hd])?;
        let v_batched = act.reshape(kb_v, [b * t_lat, 1, cam_h, cam_hd])?;
        let o_batched = act.attention(
            q_batched,
            k_batched,
            v_batched,
            AttentionParams {
                heads: cam_h,
                kv_heads: cam_h,
                head_dim: cam_hd,
                mask: AttentionMask::Dense,
                scale: None,
            },
        )?;
        act.reshape(o_batched, [b, l_img, cam_d])?
    } else {
        let o = act.attention(
            img_q,
            kb_k,
            kb_v,
            AttentionParams {
                heads: cam_h,
                kv_heads: cam_h,
                head_dim: cam_hd,
                mask: AttentionMask::Dense,
                scale: None,
            },
        )?;
        act.reshape(o, [b, l_img, cam_d])?
    };

    let cam_out = act.linear("proj_keyboard", attn_out, d)?;
    act.add(img, cam_out)
}

/// Final AdaLN + output linear head (`final_layer`).
pub fn hy_nomas_final_layer_forward<'p>(
    net: &Net<'p>,
    cfg: &HyNomasConfig,
    img: Value<'p>,
    vec_emb: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let sh = net.shape(img)?;
    let (b, l_img, d) = (sh[0], sh[1], sh[2]);
    let fl = net.sub("final_layer");
    let v_silu = fl.silu(vec_emb)?;
    let mod_raw = fl.linear_bias("adaLN_modulation.1", v_silu, 2 * d)?;
    let (shift, scale) = prepare_modulate_pair(
        &fl,
        fl.slice(mod_raw, 1, 0, d)?,
        fl.slice(mod_raw, 1, d, d)?,
        b,
        l_img,
    )?;
    fl.modulate_linear(img, shift, scale, "linear", cfg.out_channels, cfg.norm_eps)
}

/// Complete single-recording Hy-Nomas DiT forward (Turn 0 / no-KV fast path + single source of
/// truth for the 2,268-tensor manifest and 55 block groups!).
#[allow(clippy::too_many_arguments)]
pub fn hy_nomas_dit_full_forward<'p>(
    net: &Net<'p>,
    cfg: &HyNomasConfig,
    t_lat: usize,
    hw: usize,
    img_tokens_in: Value<'p>,
    txt_valid: Value<'p>,
    txt_pooled: Value<'p>,
    t_freq: Value<'p>,
    img_cos: Value<'p>,
    img_sin: Value<'p>,
    cam_inputs: Option<(Value<'p>, Value<'p>, Value<'p>, Value<'p>, Value<'p>)>,
) -> AuthorResult<Value<'p>> {
    let cam_ext = cam_inputs.map(|(ext, _, _, _, _)| ext);
    let (mut img, mut txt, vec_emb, vec_silu, cam_emb) =
        hy_nomas_prologue_forward(net, cfg, img_tokens_in, txt_valid, txt_pooled, t_freq, cam_ext)?;

    for idx in 0..cfg.num_layers {
        let (next_img, next_txt) = net.block(idx, "double_blocks", |blk| {
            let (mut i_out, t_out, _, _) =
                hy_nomas_double_block_forward(blk, cfg, img, txt, vec_silu, img_cos, img_sin, None)?;
            if let (Some(ce), Some((_, ci_c, ci_s, ck_c, ck_s))) = (cam_emb, cam_inputs) {
                let act = net.sub(format!("action_modules.{idx}"));
                i_out = hy_nomas_action_module_forward(
                    &act, cfg, i_out, ce, t_lat, hw, ci_c, ci_s, ck_c, ck_s,
                )?;
            }
            Ok((i_out, t_out))
        })?;
        img = next_img;
        txt = next_txt;
    }

    hy_nomas_final_layer_forward(net, cfg, img, vec_emb)
}

// ============================================================================
// Graph Recorders & Single-Source-of-Truth Manifest Derivation (2,268 Tensors)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn record_hy_nomas_full_graph(
    cfg: &HyNomasConfig,
    batch: usize,
    t_lat: usize,
    hw: usize,
    l_txt: usize,
    has_cam: bool,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let l_img = t_lat * hw;
    let half_hd = cfg.head_dim / 2;
    let cam_half_hd = cfg.camera_head_dim() / 2;
    let mut descs = vec![
        (
            "img_tokens_in",
            TensorDesc::contiguous(vec![batch, l_img, cfg.in_channels], dtype),
        ),
        (
            "txt_valid",
            TensorDesc::contiguous(vec![batch, l_txt, cfg.text_embed_dim], dtype),
        ),
        (
            "txt_pooled",
            TensorDesc::contiguous(vec![batch, cfg.text_embed_dim], dtype),
        ),
        (
            "t_freq",
            TensorDesc::contiguous(vec![batch, cfg.time_freq_dim], dtype),
        ),
        ("img_cos", TensorDesc::contiguous(vec![l_img, half_hd], DType::F32)),
        ("img_sin", TensorDesc::contiguous(vec![l_img, half_hd], DType::F32)),
    ];
    if has_cam {
        descs.push(("cam_ext", TensorDesc::contiguous(vec![batch, t_lat, 64], dtype)));
        descs.push((
            "cam_img_cos",
            TensorDesc::contiguous(vec![l_img, cam_half_hd], DType::F32),
        ));
        descs.push((
            "cam_img_sin",
            TensorDesc::contiguous(vec![l_img, cam_half_hd], DType::F32),
        ));
        descs.push((
            "cam_kb_cos",
            TensorDesc::contiguous(vec![t_lat, cam_half_hd], DType::F32),
        ));
        descs.push((
            "cam_kb_sin",
            TensorDesc::contiguous(vec![t_lat, cam_half_hd], DType::F32),
        ));
    }
    Net::record(&descs, resolver, |net, ins| {
        let cam = if has_cam {
            Some((ins[6], ins[7], ins[8], ins[9], ins[10]))
        } else {
            None
        };
        hy_nomas_dit_full_forward(
            net, cfg, t_lat, hw, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], cam,
        )
    })
}

fn record_hy_nomas_prologue_graph(
    cfg: &HyNomasConfig,
    batch: usize,
    t_lat: usize,
    hw: usize,
    l_txt: usize,
    has_cam: bool,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let l_img = t_lat * hw;
    let mut descs = vec![
        (
            "img_tokens_in",
            TensorDesc::contiguous(vec![batch, l_img, cfg.in_channels], dtype),
        ),
        (
            "txt_valid",
            TensorDesc::contiguous(vec![batch, l_txt, cfg.text_embed_dim], dtype),
        ),
        (
            "txt_pooled",
            TensorDesc::contiguous(vec![batch, cfg.text_embed_dim], dtype),
        ),
        (
            "t_freq",
            TensorDesc::contiguous(vec![batch, cfg.time_freq_dim], dtype),
        ),
    ];
    if has_cam {
        descs.push(("cam_ext", TensorDesc::contiguous(vec![batch, t_lat, 64], dtype)));
    }
    Net::record_multi(&descs, resolver, |net, ins| {
        let cam_ext = has_cam.then(|| ins[4]);
        let (img, txt, vec_emb, vec_silu, cam_emb) =
            hy_nomas_prologue_forward(net, cfg, ins[0], ins[1], ins[2], ins[3], cam_ext)?;
        let mut outs = vec![img, txt, vec_emb, vec_silu];
        if let Some(ce) = cam_emb {
            outs.push(ce);
        }
        Ok(outs)
    })
}

#[allow(clippy::too_many_arguments)]
fn record_hy_nomas_layer_graph(
    cfg: &HyNomasConfig,
    layer_idx: usize,
    batch: usize,
    t_lat: usize,
    hw: usize,
    l_txt: usize,
    hist_len: usize,
    has_cam: bool,
    emit_kv: bool,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let l_img = t_lat * hw;
    let d = cfg.hidden_size;
    let half_hd = cfg.head_dim / 2;
    let cam_half_hd = cfg.camera_head_dim() / 2;
    let mut descs = vec![
        ("img", TensorDesc::contiguous(vec![batch, l_img, d], dtype)),
        ("txt", TensorDesc::contiguous(vec![batch, l_txt, d], dtype)),
        ("vec_silu", TensorDesc::contiguous(vec![batch, d], dtype)),
        ("img_cos", TensorDesc::contiguous(vec![l_img, half_hd], DType::F32)),
        ("img_sin", TensorDesc::contiguous(vec![l_img, half_hd], DType::F32)),
    ];
    if hist_len > 0 {
        descs.push((
            "k_hist",
            TensorDesc::contiguous(vec![batch, hist_len, cfg.num_heads, cfg.head_dim], dtype),
        ));
        descs.push((
            "v_hist",
            TensorDesc::contiguous(vec![batch, hist_len, cfg.num_heads, cfg.head_dim], dtype),
        ));
    }
    if has_cam {
        descs.push(("cam_emb", TensorDesc::contiguous(vec![batch, t_lat, 64], dtype)));
        descs.push((
            "cam_img_cos",
            TensorDesc::contiguous(vec![l_img, cam_half_hd], DType::F32),
        ));
        descs.push((
            "cam_img_sin",
            TensorDesc::contiguous(vec![l_img, cam_half_hd], DType::F32),
        ));
        descs.push((
            "cam_kb_cos",
            TensorDesc::contiguous(vec![t_lat, cam_half_hd], DType::F32),
        ));
        descs.push((
            "cam_kb_sin",
            TensorDesc::contiguous(vec![t_lat, cam_half_hd], DType::F32),
        ));
    }
    Net::record_multi(&descs, resolver, |net, ins| {
        let mut cursor = 5usize;
        let kv_hist = if hist_len > 0 {
            let pair = (ins[cursor], ins[cursor + 1]);
            cursor += 2;
            Some(pair)
        } else {
            None
        };
        let cam = if has_cam {
            Some((
                ins[cursor],
                ins[cursor + 1],
                ins[cursor + 2],
                ins[cursor + 3],
                ins[cursor + 4],
            ))
        } else {
            None
        };
        let blk = net.sub(format!("double_blocks.{layer_idx}"));
        let (mut img_out, txt_out, k_cur, v_cur) = hy_nomas_double_block_forward(
            &blk, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], kv_hist,
        )?;
        if let Some((ce, ci_c, ci_s, ck_c, ck_s)) = cam {
            let act = net.sub(format!("action_modules.{layer_idx}"));
            img_out = hy_nomas_action_module_forward(
                &act, cfg, img_out, ce, t_lat, hw, ci_c, ci_s, ck_c, ck_s,
            )?;
        }
        if emit_kv {
            Ok(vec![img_out, txt_out, k_cur, v_cur])
        } else {
            Ok(vec![img_out, txt_out])
        }
    })
}

fn record_hy_nomas_epilogue_graph(
    cfg: &HyNomasConfig,
    batch: usize,
    l_img: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let d = cfg.hidden_size;
    let descs = [
        ("img", TensorDesc::contiguous(vec![batch, l_img, d], dtype)),
        ("vec_emb", TensorDesc::contiguous(vec![batch, d], dtype)),
    ];
    Net::record(&descs, resolver, |net, ins| {
        hy_nomas_final_layer_forward(net, cfg, ins[0], ins[1])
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

/// Derive exact `(ExpectedTensor, BlockGroupSpec)` directly from ONE recording of
/// [`hy_nomas_dit_full_forward`] (2,268/2,268 canonical bijection with `hy-nomas.json`!).
pub fn derive_hy_nomas_manifest(
    cfg: &HyNomasConfig,
) -> Result<(Vec<ExpectedTensor>, Vec<BlockGroupSpec>)> {
    cfg.validate()?;
    let graph = record_hy_nomas_full_graph(cfg, 1, 1, 1, 1, true, DType::Bf16, &ManifestProbeResolver)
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
            }
            | OpKind::ModulateLinear {
                in_features,
                out_features,
                weight,
                bias,
                ..
            } => {
                let w_shape = if weight.key == "img_in.proj.weight" {
                    vec![
                        *out_features as u64,
                        *in_features as u64,
                        cfg.patch_size[0] as u64,
                        cfg.patch_size[1] as u64,
                        cfg.patch_size[2] as u64,
                    ]
                } else {
                    vec![*out_features as u64, *in_features as u64]
                };
                record(&weight.key, w_shape);
                if let Some(b) = bias {
                    record(&b.key, vec![*out_features as u64]);
                }
            }
            OpKind::LayerNorm {
                weight: Some(w),
                bias,
                ..
            } => {
                let dim = graph
                    .value_desc(node.inputs[0])
                    .and_then(|d| d.shape.last().copied())
                    .unwrap_or(0);
                record(&w.key, vec![dim as u64]);
                if let Some(b) = bias {
                    record(&b.key, vec![dim as u64]);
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

    let expected_tensors = keys
        .into_iter()
        .map(|key| ExpectedTensor {
            shape: shapes.remove(&key).expect("shape recorded"),
            quantizable: hy_nomas_tensor_lane(QuantLane::Int8ConvRot, &key) != QuantLane::Bf16,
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

// ============================================================================
// Unified Checkpoint / Memory WeightByteSource with Dtype Cast & LoRA/DoRA
// ============================================================================

enum BaseWeightStore {
    Checkpoint {
        checkpoint: Arc<Checkpoint>,
        component: String,
        key_map: BTreeMap<String, (String, DType)>,
    },
    Memory {
        bytes: BTreeMap<String, Vec<u8>>,
        src_dtype: DType,
    },
}

/// Shared read-only weight byte source backing `CudaExecBackend` for both live TensorFS
/// checkpoints and deterministic synthetic / host-map fixtures, converting checkpoint storage
/// dtypes (`F16`/`BF16`/`F32`) to `target_dtype` and applying runtime LoRA / DoRA overlays.
pub struct HyNomasWeightSource {
    base: BaseWeightStore,
    target_dtype: DType,
    loras: Arc<RwLock<Arc<LoraSet>>>,
}

impl WeightByteSource for HyNomasWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        let (raw_bytes, raw_dtype) = match &self.base {
            BaseWeightStore::Checkpoint {
                checkpoint,
                component,
                key_map,
            } => {
                let (phys, dt) = key_map
                    .get(key)
                    .map(|(k, d)| (k.as_str(), *d))
                    .unwrap_or((key, self.target_dtype));
                let data = checkpoint.read(component, phys).map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.read({component}/{phys})"),
                    detail: e.to_string(),
                })?;
                (data, dt)
            }
            BaseWeightStore::Memory { bytes, src_dtype } => {
                let data = bytes.get(key).cloned().ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?;
                (data, *src_dtype)
            }
        };

        let converted = if raw_dtype == self.target_dtype {
            raw_bytes
        } else {
            let f32s = decode_f32_slice(&raw_bytes, raw_dtype).map_err(|e| ExecError::Backend {
                context: format!("decode({key})"),
                detail: e.to_string(),
            })?;
            encode_f32_slice(&f32s, self.target_dtype).map_err(|e| ExecError::Backend {
                context: format!("encode({key})"),
                detail: e.to_string(),
            })?
        };

        let Some(module_key) = key.strip_suffix(".weight") else {
            return Ok(converted);
        };
        let loras = self.loras.read().unwrap_or_else(|e| e.into_inner());
        if loras.is_empty() {
            return Ok(converted);
        }
        let deltas = loras.deltas_for(module_key);
        if deltas.is_empty() {
            return Ok(converted);
        }
        apply_lora_deltas_bytes(&converted, self.target_dtype, &deltas)
    }
}

pub(crate) fn apply_lora_deltas_bytes(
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
                    let ba: f32 = (0..rank).map(|r| d.up[o * rank + r] * d.down[r * in_f + i]).sum();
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

pub(crate) fn encoding_for_dtype(dtype: DType) -> Result<WeightEncoding> {
    match dtype {
        DType::F32 => Ok(WeightEncoding::F32),
        DType::Fp16 => Ok(WeightEncoding::F16),
        DType::Bf16 => Ok(WeightEncoding::Bf16),
        other => Err(Error::Config(format!("unsupported activation/weight dtype {other}"))),
    }
}

pub(crate) fn cozy_dtype_to_strassen(dt: &CozyDtype) -> Option<DType> {
    match dt {
        CozyDtype::F32 => Some(DType::F32),
        CozyDtype::F16 => Some(DType::Fp16),
        CozyDtype::BF16 => Some(DType::Bf16),
        _ => None,
    }
}

/// Build `(HyNomasConfig, MemoryWeightResolver, Arc<dyn WeightByteSource>)` from a TensorFS
/// checkpoint component (`"transformer"` or `"model"`).
pub fn build_hy_nomas_checkpoint_source(
    checkpoint: Arc<Checkpoint>,
    component: &str,
    target_dtype: DType,
    loras: Arc<RwLock<Arc<LoraSet>>>,
) -> Result<(HyNomasConfig, MemoryWeightResolver, Arc<dyn WeightByteSource>)> {
    let comp = checkpoint
        .component(component)
        .map_err(|e| Error::Config(format!("checkpoint missing `{component}` component: {e}")))?;
    let cfg = HyNomasConfig::from_component(comp)?;
    let target_enc = encoding_for_dtype(target_dtype)?;
    let mut resolver = MemoryWeightResolver::new();
    let mut key_map = BTreeMap::new();

    for t in &comp.tensors {
        let canon = strassen::weights::canonical_component_tensor_key(comp, &t.key).into_owned();
        let src_dt = match &t.body {
            Body::Data(_) => match cozy_dtype_to_strassen(&t.dtype) {
                Some(dt) => dt,
                None => continue,
            },
            Body::Encoded { .. } => {
                return Err(Error::Unsupported(format!(
                    "Hy-Nomas strassen::author path requires dense BF16/FP16/F32 weights; tensor `{}` is encoded",
                    t.key
                )));
            }
        };
        let mut shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        // `img_in.proj.weight` is 5D `[D, C_in, 1, 1, 1]` on disk -> 2D `[D, C_in]` for `Net::linear_bias`.
        if canon == "img_in.proj.weight" && shape.len() == 5 {
            shape = vec![shape[0], shape[1]];
        }
        let numel: u64 = shape.iter().map(|&d| d as u64).product();
        let bytes = numel * (target_dtype.byte_size() as u64);
        if resolver
            .insert_shaped(WeightSlot::DEFAULT, &canon, shape.clone(), target_enc)
            .is_err()
        {
            resolver.insert(WeightSlot::DEFAULT, &canon, bytes, target_enc);
        }
        key_map.insert(canon.clone(), (t.key.clone(), src_dt));
        if let Some(prefix) = canon.strip_suffix(".base_layer.weight") {
            let bare = format!("{prefix}.weight");
            if !resolver.contains(WeightSlot::DEFAULT, &bare) {
                if resolver
                    .insert_shaped(WeightSlot::DEFAULT, &bare, shape, target_enc)
                    .is_err()
                {
                    resolver.insert(WeightSlot::DEFAULT, &bare, bytes, target_enc);
                }
                key_map.insert(bare, (t.key.clone(), src_dt));
            }
        }
    }

    let src: Arc<dyn WeightByteSource> = Arc::new(HyNomasWeightSource {
        base: BaseWeightStore::Checkpoint {
            checkpoint,
            component: component.to_owned(),
            key_map,
        },
        target_dtype,
        loras,
    });
    Ok((cfg, resolver, src))
}

/// Build `(MemoryWeightResolver, Arc<dyn WeightByteSource>)` from a host BF16/F32 byte map.
pub fn build_hy_nomas_memory_source(
    cfg: &HyNomasConfig,
    bytes: BTreeMap<String, Vec<u8>>,
    src_dtype: DType,
    target_dtype: DType,
    loras: Arc<RwLock<Arc<LoraSet>>>,
) -> Result<(MemoryWeightResolver, Arc<dyn WeightByteSource>)> {
    let (expected, _) = derive_hy_nomas_manifest(cfg)?;
    let target_enc = encoding_for_dtype(target_dtype)?;
    let mut resolver = MemoryWeightResolver::new();
    for exp in &expected {
        let mut shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
        if exp.key == "img_in.proj.weight" && shape.len() == 5 {
            shape = vec![shape[0], shape[1]];
        }
        resolver
            .insert_shaped(WeightSlot::DEFAULT, &exp.key, shape, target_enc)
            .map_err(|e| Error::Config(e.to_string()))?;
    }
    let src: Arc<dyn WeightByteSource> = Arc::new(HyNomasWeightSource {
        base: BaseWeightStore::Memory { bytes, src_dtype },
        target_dtype,
        loras,
    });
    Ok((resolver, src))
}

/// Build a deterministic synthetic `(MemoryWeightResolver, Arc<dyn WeightByteSource>)`.
pub fn build_synthetic_hy_nomas_source(
    cfg: &HyNomasConfig,
    seed: u64,
    target_dtype: DType,
    loras: Arc<RwLock<Arc<LoraSet>>>,
) -> Result<(MemoryWeightResolver, Arc<dyn WeightByteSource>)> {
    let (expected, _) = derive_hy_nomas_manifest(cfg)?;
    let mut map = BTreeMap::new();
    for (idx, t) in expected.iter().enumerate() {
        let numel: usize = t.shape.iter().map(|&d| d as usize).product();
        let vals = synthetic_vals(&t.key, idx, numel, seed);
        let enc = encode_f32_slice(&vals, target_dtype).map_err(|e| Error::Config(e.to_string()))?;
        map.insert(t.key.clone(), enc);
    }
    build_hy_nomas_memory_source(cfg, map, target_dtype, target_dtype, loras)
}

pub(crate) fn synthetic_vals(key: &str, idx: usize, numel: usize, seed: u64) -> Vec<f32> {
    if key.contains("norm") && key.ends_with(".weight") {
        vec![1.0_f32; numel]
    } else if key.ends_with(".bias") {
        vec![0.0_f32; numel]
    } else {
        let mut state = seed.wrapping_add((idx as u64).wrapping_mul(17)) ^ 0x9e37_79b9_7f4a_7c15;
        let mut out = Vec::with_capacity(numel);
        for _ in 0..numel {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
            out.push(u * 0.04);
        }
        out
    }
}

pub(crate) fn default_hw_budget(
    engine: &Engine,
    usable_hint: Option<u64>,
    vram_cap_bytes: Option<u64>,
) -> HardwareBudget {
    let usable_vram_bytes = usable_hint
        .or_else(|| engine.mem_info().map(|(_, total)| total))
        .unwrap_or(DEFAULT_FALLBACK_VRAM_BYTES);
    HardwareBudget {
        usable_vram_bytes,
        vram_cap_bytes,
        pcie_h2d_gbps: 25.0,
        steps: HY_NOMAS_DEFAULT_STEPS,
        block_compute_ms_hint: 5.0,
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

// ============================================================================
// Executable `HyNomasDiT` on `CudaExecBackend` + `OomStepDownRunner`
// ============================================================================

/// Inputs to one [`HyNomasDiT::forward`] call (denoising step OR post-segment KV write).
pub struct HyNomasForwardInput<'a> {
    /// Latent video `[B, C_in, T_lat, H_lat, W_lat]` in FP32.
    pub latents_f32: &'a [f32],
    /// Latent shape `[B, C_in, T_lat, H_lat, W_lat]`.
    pub latent_shape: [usize; 5],
    /// Valid text hidden states from `Qwen2.5-VL-7B` `l_out-25` (`[B, L_txt_valid, text_embed_dim]`) in FP32.
    pub text_hidden_states_f32: &'a [f32],
    /// Text shape `[B, L_txt_valid, text_embed_dim]`.
    pub text_shape: [usize; 3],
    /// Per-batch scalar timesteps in `[0.0, 1000.0]` (`len == B`).
    pub timesteps: &'a [f32],
    /// Optional packed normalized camera extrinsics `[B, T_lat, 64]` in FP32.
    pub camera_extrinsics_f32: Option<&'a [f32]>,
    /// Global latent frame counter from prior committed turns (3D RoPE temporal offset).
    pub global_frame_counter: usize,
    /// When `true`, stages current segment `[img_k, txt_k]` / `[img_v, txt_v]` into `kv_cache`.
    pub update_cache: bool,
    /// Current denoising step index.
    pub step_idx: usize,
    /// Total denoising steps.
    pub total_steps: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct FullPlanKey {
    batch: usize,
    t_lat: usize,
    hw: usize,
    l_txt: usize,
    has_cam: bool,
    dtype: DType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct LayerPlanKey {
    layer_idx: usize,
    batch: usize,
    t_lat: usize,
    hw: usize,
    l_txt: usize,
    hist_len: usize,
    has_cam: bool,
    emit_kv: bool,
    dtype: DType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct EpiloguePlanKey {
    batch: usize,
    l_img: usize,
    dtype: DType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RopeCacheKey {
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    global_frame_counter: usize,
    has_cam: bool,
    cam_offset: usize,
}

struct CachedRopeBytes {
    key: RopeCacheKey,
    img_cos: Vec<u8>,
    img_sin: Vec<u8>,
    cam_img_cos: Option<Vec<u8>>,
    cam_img_sin: Option<Vec<u8>>,
    cam_kb_cos: Option<Vec<u8>>,
    cam_kb_sin: Option<Vec<u8>>,
}

/// Complete executable 8.553B `HyNomasDiT` on `strassen::author` + `CudaExecBackend`.
pub struct HyNomasDiT {
    pub config: HyNomasConfig,
    pub compute_dtype: DType,
    pub hw_budget: HardwareBudget,
    resolver: MemoryWeightResolver,
    backend: CudaExecBackend,
    loras: Arc<RwLock<Arc<LoraSet>>>,
    full_plans: HashMap<FullPlanKey, (OpGraph, PlanLadder)>,
    prologue_plans: HashMap<FullPlanKey, (OpGraph, PlanLadder)>,
    layer_plans: HashMap<LayerPlanKey, (OpGraph, PlanLadder)>,
    epilogue_plans: HashMap<EpiloguePlanKey, (OpGraph, PlanLadder)>,
    rope_cache: Option<CachedRopeBytes>,
    last_receipt: Option<StepDownReceipt>,
}

impl HyNomasDiT {
    /// Construct from a TensorFS checkpoint component (`"transformer"` or `"model"`).
    pub fn from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let compute_dtype = if engine.is_cuda() {
            DType::Bf16
        } else {
            DType::F32
        };
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let (config, resolver, source) = build_hy_nomas_checkpoint_source(
            checkpoint,
            component,
            compute_dtype,
            Arc::clone(&loras),
        )?;
        let mut backend = CudaExecBackend::new(engine);
        backend.bind_weight_source(source);
        Ok(Self::from_parts(
            config,
            compute_dtype,
            hw_budget,
            resolver,
            backend,
            loras,
        ))
    }

    /// Construct from a host byte map (with automatic `src_dtype` -> `compute_dtype` conversion).
    pub fn from_host_bytes(
        engine: Arc<Engine>,
        config: HyNomasConfig,
        weights: BTreeMap<String, Vec<u8>>,
        src_dtype: DType,
        compute_dtype: DType,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        config.validate()?;
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let (resolver, source) = build_hy_nomas_memory_source(
            &config,
            weights,
            src_dtype,
            compute_dtype,
            Arc::clone(&loras),
        )?;
        let mut backend = CudaExecBackend::new(engine);
        backend.bind_weight_source(source);
        Ok(Self::from_parts(
            config,
            compute_dtype,
            hw_budget,
            resolver,
            backend,
            loras,
        ))
    }

    /// Construct with deterministic synthetic weights (for fast unit / parity tests).
    pub fn synthetic(
        engine: Arc<Engine>,
        config: HyNomasConfig,
        seed: u64,
        compute_dtype: DType,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        config.validate()?;
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let (resolver, source) = build_synthetic_hy_nomas_source(
            &config,
            seed,
            compute_dtype,
            Arc::clone(&loras),
        )?;
        let mut backend = CudaExecBackend::new(engine);
        backend.bind_weight_source(source);
        Ok(Self::from_parts(
            config,
            compute_dtype,
            hw_budget,
            resolver,
            backend,
            loras,
        ))
    }

    fn from_parts(
        config: HyNomasConfig,
        compute_dtype: DType,
        hw_budget: HardwareBudget,
        resolver: MemoryWeightResolver,
        backend: CudaExecBackend,
        loras: Arc<RwLock<Arc<LoraSet>>>,
    ) -> Self {
        Self {
            config,
            compute_dtype,
            hw_budget,
            resolver,
            backend,
            loras,
            full_plans: HashMap::new(),
            prologue_plans: HashMap::new(),
            layer_plans: HashMap::new(),
            epilogue_plans: HashMap::new(),
            rope_cache: None,
            last_receipt: None,
        }
    }

    pub fn backend(&self) -> &CudaExecBackend {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut CudaExecBackend {
        &mut self.backend
    }

    pub fn last_receipt(&self) -> Option<&StepDownReceipt> {
        self.last_receipt.as_ref()
    }

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        if self.hw_budget != hw_budget {
            self.hw_budget = hw_budget;
            self.full_plans.clear();
            self.prologue_plans.clear();
            self.layer_plans.clear();
            self.epilogue_plans.clear();
        }
    }

    /// Replace or clear the runtime [`LoraSet`], flushing backend pinned weights so newly
    /// overlaid adapters take effect on the next forward pass.
    pub fn set_loras(&mut self, loras: Arc<LoraSet>) {
        if let Ok(mut guard) = self.loras.write() {
            *guard = loras;
        }
        self.backend.drain_and_release_ephemeral();
    }

    /// Release ephemeral workspace, cached graphs, and RoPE tables (preserving model config).
    pub fn release_ephemera(&mut self) {
        self.backend.drain_and_release_ephemeral();
        self.rope_cache = None;
    }

    /// Drop cached RoPE tables.
    pub fn clear_cached_ropes(&mut self) {
        self.rope_cache = None;
    }

    fn ensure_rope_bytes(
        &mut self,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        global_frame_counter: usize,
        has_cam: bool,
    ) -> Result<()> {
        let cam_offset = if has_cam && self.config.use_global_camera_rope_offset {
            global_frame_counter
        } else {
            0
        };
        let key = RopeCacheKey {
            t_lat,
            h_lat,
            w_lat,
            global_frame_counter,
            has_cam,
            cam_offset,
        };
        if self.rope_cache.as_ref().is_some_and(|c| c.key == key) {
            return Ok(());
        }
        let hw = h_lat * w_lat;
        let (ic, is) = compute_hy_nomas_3d_rope_cos_sin(
            t_lat,
            h_lat,
            w_lat,
            global_frame_counter,
            self.config.rope_axes_dim,
            self.config.rope_theta,
        );
        let img_cos = encode_f32_slice(&ic, DType::F32).map_err(|e| Error::Config(e.to_string()))?;
        let img_sin = encode_f32_slice(&is, DType::F32).map_err(|e| Error::Config(e.to_string()))?;
        let (cam_img_cos, cam_img_sin, cam_kb_cos, cam_kb_sin) = if has_cam {
            let (cic, cis) = compute_camera_img_rope_cos_sin(
                t_lat,
                hw,
                cam_offset,
                self.config.camera_rope_axes_dim,
                self.config.rope_theta,
            );
            let (ckc, cks) = compute_camera_temporal_rope_cos_sin(
                t_lat,
                cam_offset,
                self.config.camera_rope_axes_dim,
                self.config.rope_theta,
            );
            (
                Some(encode_f32_slice(&cic, DType::F32).map_err(|e| Error::Config(e.to_string()))?),
                Some(encode_f32_slice(&cis, DType::F32).map_err(|e| Error::Config(e.to_string()))?),
                Some(encode_f32_slice(&ckc, DType::F32).map_err(|e| Error::Config(e.to_string()))?),
                Some(encode_f32_slice(&cks, DType::F32).map_err(|e| Error::Config(e.to_string()))?),
            )
        } else {
            (None, None, None, None)
        };
        self.rope_cache = Some(CachedRopeBytes {
            key,
            img_cos,
            img_sin,
            cam_img_cos,
            cam_img_sin,
            cam_kb_cos,
            cam_kb_sin,
        });
        Ok(())
    }

    /// Execute one DiT forward pass predicting velocity `[B, C_out, T_lat, H_lat, W_lat]` in FP32.
    pub fn forward(
        &mut self,
        input: &HyNomasForwardInput<'_>,
        mut kv_cache: Option<&mut HyNomasKvCache>,
    ) -> Result<Vec<f32>> {
        let [b, c, t_lat, h_lat, w_lat] = input.latent_shape;
        if b == 0 || c != self.config.in_channels {
            return Err(Error::Config(format!(
                "HyNomasDiT latent shape {:?} incompatible with in_channels={}",
                input.latent_shape, self.config.in_channels
            )));
        }
        let expected_lat = b * c * t_lat * h_lat * w_lat;
        if input.latents_f32.len() != expected_lat {
            return Err(Error::Config(format!(
                "HyNomasDiT latents len {} != expected {expected_lat}",
                input.latents_f32.len()
            )));
        }
        let [tb, l_txt, t_dim] = input.text_shape;
        if tb != b || l_txt == 0 || t_dim != self.config.text_embed_dim {
            return Err(Error::Config(format!(
                "HyNomasDiT text_shape {:?} incompatible with [B={b}, L>=1, {}]",
                input.text_shape, self.config.text_embed_dim
            )));
        }
        if input.text_hidden_states_f32.len() != tb * l_txt * t_dim {
            return Err(Error::Config(format!(
                "HyNomasDiT text_hidden_states len {} != expected {}",
                input.text_hidden_states_f32.len(),
                tb * l_txt * t_dim
            )));
        }
        if input.timesteps.len() != b {
            return Err(Error::Config(format!(
                "HyNomasDiT timesteps len {} != batch {b}",
                input.timesteps.len()
            )));
        }
        if let Some(cam) = input.camera_extrinsics_f32
            && cam.len() != b * t_lat * 64
        {
            return Err(Error::Config(format!(
                "HyNomasDiT camera_extrinsics len {} != expected {}",
                cam.len(),
                b * t_lat * 64
            )));
        }

        let dtype = self.compute_dtype;
        if let Some(cache) = kv_cache.as_deref_mut() {
            cache.ensure_active_ready(dtype)?;
        }
        let hist_len = kv_cache.as_deref().map_or(0, HyNomasKvCache::active_token_len);
        let hw = h_lat * w_lat;
        let l_img = t_lat * hw;
        let has_cam = input.camera_extrinsics_f32.is_some();

        // Host transpose latents `[B, C_in, T, H, W] -> [B, T*H*W, C_in]`.
        let mut img_tokens_f32 = vec![0.0_f32; b * l_img * c];
        for bi in 0..b {
            for pos in 0..l_img {
                let dst = (bi * l_img + pos) * c;
                for ci in 0..c {
                    img_tokens_f32[dst + ci] = input.latents_f32[(bi * c + ci) * l_img + pos];
                }
            }
        }
        let img_tokens_bytes =
            encode_f32_slice(&img_tokens_f32, dtype).map_err(|e| Error::Config(e.to_string()))?;

        // Host mean pool text hidden states `[B, L_txt, text_embed_dim] -> [B, text_embed_dim]` in FP64.
        let mut txt_pooled_f32 = vec![0.0_f32; b * t_dim];
        let inv_l = 1.0_f64 / (l_txt as f64);
        for bi in 0..b {
            for di in 0..t_dim {
                let mut sum = 0.0_f64;
                for si in 0..l_txt {
                    sum += f64::from(input.text_hidden_states_f32[(bi * l_txt + si) * t_dim + di]);
                }
                txt_pooled_f32[bi * t_dim + di] = (sum * inv_l) as f32;
            }
        }
        let txt_valid_bytes = encode_f32_slice(input.text_hidden_states_f32, dtype)
            .map_err(|e| Error::Config(e.to_string()))?;
        let txt_pooled_bytes =
            encode_f32_slice(&txt_pooled_f32, dtype).map_err(|e| Error::Config(e.to_string()))?;

        let t_freq_f32 =
            hy_nomas_sinusoidal_embedding_f32(input.timesteps, self.config.time_freq_dim);
        let t_freq_bytes =
            encode_f32_slice(&t_freq_f32, dtype).map_err(|e| Error::Config(e.to_string()))?;
        let cam_ext_bytes = match input.camera_extrinsics_f32 {
            Some(cam) => Some(
                encode_f32_slice(cam, dtype).map_err(|e| Error::Config(e.to_string()))?,
            ),
            None => None,
        };

        self.ensure_rope_bytes(t_lat, h_lat, w_lat, input.global_frame_counter, has_cam)?;

        let out_tokens_bytes = if hist_len == 0 && !input.update_cache {
            // Fast unified 54-block graph mode (Turn 0 denoising: 4-regime planning + CUDA Graph!).
            let plan_key = FullPlanKey {
                batch: b,
                t_lat,
                hw,
                l_txt,
                has_cam,
                dtype,
            };
            if !self.full_plans.contains_key(&plan_key) {
                let graph = record_hy_nomas_full_graph(
                    &self.config,
                    b,
                    t_lat,
                    hw,
                    l_txt,
                    has_cam,
                    dtype,
                    &self.resolver,
                )
                .map_err(|e| Error::Config(e.to_string()))?;
                let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)
                    .map_err(|e| Error::Runtime(format!("Hy-Nomas DiT plan failed: {e}")))?;
                self.full_plans.insert(plan_key, (graph, ladder));
            }
            let (graph, ladder) = &self.full_plans[&plan_key];
            let rope = self.rope_cache.as_ref().expect("rope populated");
            let mut inputs = BTreeMap::new();
            inputs.insert(graph.inputs[0], img_tokens_bytes);
            inputs.insert(graph.inputs[1], txt_valid_bytes);
            inputs.insert(graph.inputs[2], txt_pooled_bytes);
            inputs.insert(graph.inputs[3], t_freq_bytes);
            inputs.insert(graph.inputs[4], rope.img_cos.clone());
            inputs.insert(graph.inputs[5], rope.img_sin.clone());
            if has_cam {
                inputs.insert(graph.inputs[6], cam_ext_bytes.unwrap());
                inputs.insert(graph.inputs[7], rope.cam_img_cos.clone().unwrap());
                inputs.insert(graph.inputs[8], rope.cam_img_sin.clone().unwrap());
                inputs.insert(graph.inputs[9], rope.cam_kb_cos.clone().unwrap());
                inputs.insert(graph.inputs[10], rope.cam_kb_sin.clone().unwrap());
            }
            let (exec_out, receipt) =
                execute_plan_with_stepdown(&mut self.backend, graph, ladder, &inputs, true)
                    .map_err(|e| Error::Runtime(format!("Hy-Nomas DiT exec failed: {e}")))?;
            self.last_receipt = Some(receipt);
            exec_out
                .outputs
                .get(&graph.outputs[0])
                .cloned()
                .ok_or_else(|| Error::Runtime("Hy-Nomas DiT missing output".into()))?
        } else {
            // Layer-by-layer KV mode: peak GPU memory stays at 1 layer of weights + 1 layer of KV!
            let pro_key = FullPlanKey {
                batch: b,
                t_lat,
                hw,
                l_txt,
                has_cam,
                dtype,
            };
            if !self.prologue_plans.contains_key(&pro_key) {
                let graph = record_hy_nomas_prologue_graph(
                    &self.config,
                    b,
                    t_lat,
                    hw,
                    l_txt,
                    has_cam,
                    dtype,
                    &self.resolver,
                )
                .map_err(|e| Error::Config(e.to_string()))?;
                let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)
                    .map_err(|e| Error::Runtime(format!("Hy-Nomas prologue plan failed: {e}")))?;
                self.prologue_plans.insert(pro_key, (graph, ladder));
            }
            let (pro_graph, pro_ladder) = &self.prologue_plans[&pro_key];
            let mut pro_in = BTreeMap::new();
            pro_in.insert(pro_graph.inputs[0], img_tokens_bytes);
            pro_in.insert(pro_graph.inputs[1], txt_valid_bytes);
            pro_in.insert(pro_graph.inputs[2], txt_pooled_bytes);
            pro_in.insert(pro_graph.inputs[3], t_freq_bytes);
            if let Some(ce_b) = cam_ext_bytes {
                pro_in.insert(pro_graph.inputs[4], ce_b);
            }
            let (pro_out, _) = execute_plan_with_stepdown(
                &mut self.backend,
                pro_graph,
                pro_ladder,
                &pro_in,
                false,
            )
            .map_err(|e| Error::Runtime(format!("Hy-Nomas prologue exec failed: {e}")))?;

            let mut cur_img = pro_out.outputs[&pro_graph.outputs[0]].clone();
            let mut cur_txt = pro_out.outputs[&pro_graph.outputs[1]].clone();
            let vec_emb_bytes = pro_out.outputs[&pro_graph.outputs[2]].clone();
            let vec_silu_bytes = pro_out.outputs[&pro_graph.outputs[3]].clone();
            let cam_emb_bytes = if has_cam {
                Some(pro_out.outputs[&pro_graph.outputs[4]].clone())
            } else {
                None
            };

            let emit_kv = input.update_cache && kv_cache.is_some();
            for layer_idx in 0..self.config.num_layers {
                let lkey = LayerPlanKey {
                    layer_idx,
                    batch: b,
                    t_lat,
                    hw,
                    l_txt,
                    hist_len,
                    has_cam,
                    emit_kv,
                    dtype,
                };
                if !self.layer_plans.contains_key(&lkey) {
                    let graph = record_hy_nomas_layer_graph(
                        &self.config,
                        layer_idx,
                        b,
                        t_lat,
                        hw,
                        l_txt,
                        hist_len,
                        has_cam,
                        emit_kv,
                        dtype,
                        &self.resolver,
                    )
                    .map_err(|e| Error::Config(e.to_string()))?;
                    let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)
                        .map_err(|e| {
                            Error::Runtime(format!("Hy-Nomas layer {layer_idx} plan failed: {e}"))
                        })?;
                    self.layer_plans.insert(lkey, (graph, ladder));
                }
                let (l_graph, l_ladder) = &self.layer_plans[&lkey];
                let rope = self.rope_cache.as_ref().expect("rope populated");
                let mut l_in = BTreeMap::new();
                l_in.insert(l_graph.inputs[0], cur_img);
                l_in.insert(l_graph.inputs[1], cur_txt);
                l_in.insert(l_graph.inputs[2], vec_silu_bytes.clone());
                l_in.insert(l_graph.inputs[3], rope.img_cos.clone());
                l_in.insert(l_graph.inputs[4], rope.img_sin.clone());
                let mut cursor = 5usize;
                if hist_len > 0 {
                    let (kh_b, vh_b) = kv_cache
                        .as_deref()
                        .expect("kv_cache present when hist_len > 0")
                        .read_layer_history_bytes(layer_idx, dtype)?
                        .ok_or_else(|| {
                            Error::Runtime(format!(
                                "Hy-Nomas KV cache missing active history for layer {layer_idx}"
                            ))
                        })?;
                    l_in.insert(l_graph.inputs[cursor], kh_b);
                    l_in.insert(l_graph.inputs[cursor + 1], vh_b);
                    cursor += 2;
                }
                if has_cam {
                    l_in.insert(l_graph.inputs[cursor], cam_emb_bytes.clone().unwrap());
                    l_in.insert(l_graph.inputs[cursor + 1], rope.cam_img_cos.clone().unwrap());
                    l_in.insert(l_graph.inputs[cursor + 2], rope.cam_img_sin.clone().unwrap());
                    l_in.insert(l_graph.inputs[cursor + 3], rope.cam_kb_cos.clone().unwrap());
                    l_in.insert(l_graph.inputs[cursor + 4], rope.cam_kb_sin.clone().unwrap());
                }
                let (l_out, receipt) = execute_plan_with_stepdown(
                    &mut self.backend,
                    l_graph,
                    l_ladder,
                    &l_in,
                    false,
                )
                .map_err(|e| {
                    Error::Runtime(format!("Hy-Nomas layer {layer_idx} exec failed: {e}"))
                })?;
                self.last_receipt = Some(receipt);
                cur_img = l_out.outputs[&l_graph.outputs[0]].clone();
                cur_txt = l_out.outputs[&l_graph.outputs[1]].clone();
                if emit_kv
                    && let Some(cache) = kv_cache.as_deref_mut()
                {
                    let k_b = &l_out.outputs[&l_graph.outputs[2]];
                    let v_b = &l_out.outputs[&l_graph.outputs[3]];
                    cache.stage_layer_kv_bytes(
                        layer_idx,
                        k_b,
                        v_b,
                        dtype,
                        [b, l_img + l_txt, self.config.num_heads, self.config.head_dim],
                    )?;
                }
            }

            let ekey = EpiloguePlanKey {
                batch: b,
                l_img,
                dtype,
            };
            if !self.epilogue_plans.contains_key(&ekey) {
                let graph = record_hy_nomas_epilogue_graph(
                    &self.config,
                    b,
                    l_img,
                    dtype,
                    &self.resolver,
                )
                .map_err(|e| Error::Config(e.to_string()))?;
                let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)
                    .map_err(|e| Error::Runtime(format!("Hy-Nomas epilogue plan failed: {e}")))?;
                self.epilogue_plans.insert(ekey, (graph, ladder));
            }
            let (e_graph, e_ladder) = &self.epilogue_plans[&ekey];
            let mut e_in = BTreeMap::new();
            e_in.insert(e_graph.inputs[0], cur_img);
            e_in.insert(e_graph.inputs[1], vec_emb_bytes);
            let (e_out, _) = execute_plan_with_stepdown(
                &mut self.backend,
                e_graph,
                e_ladder,
                &e_in,
                false,
            )
            .map_err(|e| Error::Runtime(format!("Hy-Nomas epilogue exec failed: {e}")))?;
            e_out.outputs[&e_graph.outputs[0]].clone()
        };

        // Decode `[B, T*H*W, C_out]` -> transpose back to `[B, C_out, T, H, W]` FP32.
        let out_tokens_f32 =
            decode_f32_slice(&out_tokens_bytes, dtype).map_err(|e| Error::Config(e.to_string()))?;
        let c_out = self.config.out_channels;
        let mut out_5d = vec![0.0_f32; b * c_out * l_img];
        for bi in 0..b {
            for pos in 0..l_img {
                let src = (bi * l_img + pos) * c_out;
                for ci in 0..c_out {
                    out_5d[(bi * c_out + ci) * l_img + pos] = out_tokens_f32[src + ci];
                }
            }
        }
        Ok(out_5d)
    }
}
