//! Pure `CosmosTransformer3DModel` (567-tensor Anima Base 1.0 DiT) authored directly on
//! `strassen::author::Net` + `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.
//!
//! Architecture (100% bijective with Diffusers `CosmosTransformer3DModel` and
//! `crates/tensorfs-tools/families/anima.json`):
//! - Zero padding channel concat (`16 -> 17`) + `patch_embed.proj (68 -> 2048, no bias)`.
//! - `CosmosEmbedding`: `Timesteps(2048, flip_sin_to_cos=True, downscale_freq_shift=0.0)`
//!   (`unscaled_f32`), `t_embedder` (`2048 -> 2048 -> 6144` SiLU, no bias),
//!   `embedded_timestep = RMSNorm(2048, 1e-6)(t_proj)`.
//! - 3D Split-Half NTK RoPE (`rope_scale=[1,4,4]`, `dims=[44,42,42]`, `theta_t=10000`,
//!   `theta_h = theta_w = 10000 * 4^(42/40)`).
//! - 28 `CosmosTransformerBlock`s (`transformer_blocks.{0..27}`): 3× `CosmosAdaLayerNormZero`
//!   (`2048 -> 256 -> 6144` + `temb`, `LayerNorm(no_affine, 1e-6)`, linear gate), `attn1`
//!   (self + SplitHalf RoPE + QK-RMSNorm `1e-5`), `attn2` (cross to `1024` + QK-RMSNorm `1e-5`),
//!   and `ff` (`2048 -> 8192 -> 2048` exact `GeluErf`).
//! - `norm_out` (`CosmosAdaLayerNorm`) + `proj_out (2048 -> 64)` + **asymmetric unpatchify**
//!   `(p_h=2, p_w=2, p_t=1, C=16)` → `[B, 16, H_lat, W_lat]`.
//! - Optional First-Block Cache (FBCache, default OFF).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, RwLock};

use strassen::DType;
use strassen::adapter::{LoraDelta, LoraSet};
use strassen::author::{
    AuthorError, AuthorResult, MemoryWeightResolver, Net, Value, WeightMeta, WeightResolver,
    WeightSlot, decode_f32_slice, encode_f32_slice,
};
use strassen::diffusion::{
    SinusoidalTimestepConfig, bf16_bits_to_f32, f32_to_bf16_bits,
    sinusoidal_timestep_embedding_bf16,
};
use strassen::engine::Engine;
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, ExecError, ExecOutput,
    HardwareBudget, LiveBackendConfig, LiveExecBackend, OomStepDownRunner, OpGraph, OpKind,
    PlanError, PlanLadder, ResidencyMode, StepDownAttempt, StepDownOutcome, StepDownReceipt,
    TensorDesc, ValId, WeightByteSource, WeightEncoding, compile_plan_ladder,
};
use strassen::kernels::QuantLane;
use strassen::models::{BlockGroupKind, BlockGroupSpec, ExpectedTensor};
use strassen::{Error, Result};
use tensorfs::format::{Body, Dtype as CozyDtype};
use tensorfs::store::Checkpoint;

use crate::config::{ANIMA_TRANSFORMER_COMPONENT, AnimaConfig, anima_quantizable_for_lane};

const DEFAULT_FALLBACK_VRAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;

// ============================================================================
// First-Block Cache (FBCache), 3D Split-Half NTK RoPE & Patchify/Unpatchify
// ============================================================================

/// Per-condition First-Block Cache (FBCache) state across denoising steps.
#[derive(Debug, Clone)]
pub struct FirstBlockCacheState {
    pub threshold: f32,
    prev_first_residual: Option<Vec<f32>>,
    prev_tail_residual: Option<Vec<f32>>,
    pub hits: usize,
    pub misses: usize,
}

impl FirstBlockCacheState {
    pub fn new(threshold: f32) -> Self {
        Self {
            threshold,
            prev_first_residual: None,
            prev_tail_residual: None,
            hits: 0,
            misses: 0,
        }
    }

    pub fn reset(&mut self) {
        self.prev_first_residual = None;
        self.prev_tail_residual = None;
        self.hits = 0;
        self.misses = 0;
    }

    pub(crate) fn can_reuse(&self, current_first_residual: &[f32]) -> bool {
        if self.threshold <= 0.0 {
            return false;
        }
        let (Some(prev_first), Some(prev_tail)) =
            (&self.prev_first_residual, &self.prev_tail_residual)
        else {
            return false;
        };
        if prev_first.len() != current_first_residual.len()
            || prev_tail.len() != current_first_residual.len()
            || prev_first.is_empty()
        {
            return false;
        }
        let mut diff_sum = 0.0f64;
        let mut ref_sum = 0.0f64;
        for (&cur, &prev) in current_first_residual.iter().zip(prev_first.iter()) {
            diff_sum += f64::from((cur - prev).abs());
            ref_sum += f64::from(prev.abs());
        }
        if ref_sum <= 1e-12 {
            return false;
        }
        (diff_sum / ref_sum) < f64::from(self.threshold)
    }
}

/// Pure host computation of Cosmos 3D Split-Half NTK RoPE `(cos, sin)` arrays (`[T_p*H_p*W_p, half]`).
pub fn compute_cosmos_3d_rope_cos_sin(
    pe_t: usize,
    pe_h: usize,
    pe_w: usize,
    dim_t: usize,
    dim_h: usize,
    dim_w: usize,
    rope_scale: [f64; 3],
) -> (Vec<f32>, Vec<f32>) {
    let t_ntk = rope_scale[0].powf(dim_t as f64 / (dim_t - 2) as f64);
    let h_ntk = rope_scale[1].powf(dim_h as f64 / (dim_h - 2) as f64);
    let w_ntk = rope_scale[2].powf(dim_w as f64 / (dim_w - 2) as f64);

    let theta_t = 10_000.0 * t_ntk;
    let theta_h = 10_000.0 * h_ntk;
    let theta_w = 10_000.0 * w_ntk;

    let freq_axis = |dim: usize, theta: f64| -> Vec<f32> {
        (0..dim / 2)
            .map(|i| {
                let exp = (2 * i) as f64 / (dim as f64);
                (1.0 / theta.powf(exp)) as f32
            })
            .collect()
    };
    let freq_t = freq_axis(dim_t, theta_t);
    let freq_h = freq_axis(dim_h, theta_h);
    let freq_w = freq_axis(dim_w, theta_w);

    let half = (dim_t + dim_h + dim_w) / 2;
    let seq_len = pe_t * pe_h * pe_w;
    let mut cos_vals = Vec::with_capacity(seq_len * half);
    let mut sin_vals = Vec::with_capacity(seq_len * half);

    for t in 0..pe_t {
        let tf = t as f32;
        for h in 0..pe_h {
            let hf = h as f32;
            for w in 0..pe_w {
                let wf = w as f32;
                for &ft in &freq_t {
                    let ang = tf * ft;
                    cos_vals.push(ang.cos());
                    sin_vals.push(ang.sin());
                }
                for &fh in &freq_h {
                    let ang = hf * fh;
                    cos_vals.push(ang.cos());
                    sin_vals.push(ang.sin());
                }
                for &fw in &freq_w {
                    let ang = wf * fw;
                    cos_vals.push(ang.cos());
                    sin_vals.push(ang.sin());
                }
            }
        }
    }
    (cos_vals, sin_vals)
}

/// Compute and encode FP32 `(cos_bytes, sin_bytes)` tables for Cosmos 3D Split-Half NTK RoPE.
pub fn encode_cosmos_3d_rope_f32(
    cfg: &AnimaConfig,
    num_frames: usize,
    lat_h: usize,
    lat_w: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let [pt, ph, pw] = cfg.patch_size;
    if !num_frames.is_multiple_of(pt) || !lat_h.is_multiple_of(ph) || !lat_w.is_multiple_of(pw) {
        return Err(Error::Config(format!(
            "Cosmos 3D RoPE latent shape ({num_frames}, {lat_h}, {lat_w}) not divisible by patch_size {:?}",
            cfg.patch_size
        )));
    }
    let head_dim = cfg.attention_head_dim;
    let dim_h = (head_dim / 6) * 2;
    let dim_w = (head_dim / 6) * 2;
    let dim_t = head_dim - dim_h - dim_w;
    let (cos, sin) = compute_cosmos_3d_rope_cos_sin(
        num_frames / pt,
        lat_h / ph,
        lat_w / pw,
        dim_t,
        dim_h,
        dim_w,
        cfg.rope_scale,
    );
    Ok((
        encode_f32_slice(&cos, DType::F32).map_err(|e| Error::Config(e.to_string()))?,
        encode_f32_slice(&sin, DType::F32).map_err(|e| Error::Config(e.to_string()))?,
    ))
}

/// Pure-Rust host Cosmos patchify (`[B, C_in, H_lat, W_lat]` -> `[B, H_p * W_p, C_eff * p_h * p_w]`).
pub fn patchify_cosmos_latents_f32(
    latents_nchw: &[f32],
    batch: usize,
    c_in: usize,
    lat_h: usize,
    lat_w: usize,
    patch_size: [usize; 3],
    concat_padding_mask: bool,
) -> Result<Vec<f32>> {
    let [pt, ph, pw] = patch_size;
    if pt != 1 || !lat_h.is_multiple_of(ph) || !lat_w.is_multiple_of(pw) {
        return Err(Error::Config(format!(
            "patchify_cosmos_latents_f32 invalid patch_size {:?} for ({lat_h}, {lat_w})",
            patch_size
        )));
    }
    if latents_nchw.len() != batch * c_in * lat_h * lat_w {
        return Err(Error::Config(format!(
            "patchify_cosmos_latents_f32 len {} != {}",
            latents_nchw.len(),
            batch * c_in * lat_h * lat_w
        )));
    }
    let c_eff = if concat_padding_mask { c_in + 1 } else { c_in };
    let (hp, wp) = (lat_h / ph, lat_w / pw);
    let patch_dim = c_eff * ph * pw;
    let mut out = vec![0.0_f32; batch * hp * wp * patch_dim];
    for b in 0..batch {
        for py in 0..hp {
            for px in 0..wp {
                let tok = ((b * hp + py) * wp + px) * patch_dim;
                for c in 0..c_in {
                    for kh in 0..ph {
                        for kw in 0..pw {
                            let y = py * ph + kh;
                            let x = px * pw + kw;
                            let src = ((b * c_in + c) * lat_h + y) * lat_w + x;
                            let dst = tok + ((c * ph + kh) * pw + kw);
                            out[dst] = latents_nchw[src];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Pure-Rust host asymmetric Cosmos unpatchify (`(p_h, p_w, p_t, C_out)` -> `[B, C_out, H_lat, W_lat]`).
pub fn unpatchify_cosmos_latents_f32(
    tokens: &[f32],
    batch: usize,
    hp: usize,
    wp: usize,
    patch_size: [usize; 3],
    out_channels: usize,
) -> Result<Vec<f32>> {
    let [pt, ph, pw] = patch_size;
    if pt != 1 {
        return Err(Error::Unsupported(format!(
            "Anima image unpatchify requires patch_size[0] == 1, got {pt}"
        )));
    }
    let d = ph * pw * out_channels;
    if tokens.len() != batch * hp * wp * d {
        return Err(Error::Config(format!(
            "unpatchify_cosmos_latents_f32 len {} != {}",
            tokens.len(),
            batch * hp * wp * d
        )));
    }
    let (h_lat, w_lat) = (hp * ph, wp * pw);
    let mut out = vec![0.0_f32; batch * out_channels * h_lat * w_lat];
    for b in 0..batch {
        for py in 0..hp {
            for px in 0..wp {
                let ti = (b * hp + py) * wp + px;
                for kh in 0..ph {
                    for kw in 0..pw {
                        let y = py * ph + kh;
                        let x = px * pw + kw;
                        for ch in 0..out_channels {
                            let feat = ((kh * pw) + kw) * out_channels + ch;
                            out[((b * out_channels + ch) * h_lat + y) * w_lat + x] =
                                tokens[ti * d + feat];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Encode Cosmos Diffusers-exact timestep sinusoidal embedding (`t_bf16`, `unscaled_f32`).
pub fn cosmos_timestep_sinusoidal_bytes(
    timestep: f32,
    dim: usize,
    dtype: DType,
) -> Result<Vec<u8>> {
    let t_bf16 = bf16_bits_to_f32(f32_to_bf16_bits(timestep));
    let bf16 = sinusoidal_timestep_embedding_bf16(
        &[t_bf16],
        dim,
        SinusoidalTimestepConfig::unscaled_f32(),
    )?;
    if dtype == DType::Bf16 {
        return Ok(bf16);
    }
    let vals = decode_f32_slice(&bf16, DType::Bf16).map_err(|e| Error::Config(e.to_string()))?;
    encode_f32_slice(&vals, dtype).map_err(|e| Error::Config(e.to_string()))
}

// ============================================================================
// Pure CosmosTransformer3DModel Mathematics on `strassen::author::Net`
// ============================================================================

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

/// Broadcast a `[1, D]` vector to `[B, S, D]`.
fn broadcast_1d_to_bsd<'p>(
    net: &Net<'p>,
    row: Value<'p>,
    b: usize,
    s: usize,
) -> AuthorResult<Value<'p>> {
    let d = net.shape(row)?[1];
    let r = net.reshape(row, [1, 1, d])?;
    let rb = repeat_axis(net, r, 0, b)?;
    repeat_axis(net, rb, 1, s)
}

/// `CosmosAdaLayerNormZero`: `table = linear_2(linear_1(embedded_timestep_silu)) + temb`,
/// returning `(modulated_hidden, gate_bsd)` where `gate_bsd` has shape `[B, S, D]`.
#[allow(clippy::too_many_arguments)]
fn cosmos_adaln_zero<'p>(
    norm_net: &Net<'p>,
    hidden: Value<'p>,
    embedded_timestep_silu: Value<'p>,
    temb: Value<'p>,
    ones_d: Value<'p>,
    cfg: &AnimaConfig,
) -> AuthorResult<(Value<'p>, Value<'p>)> {
    let h_shape = norm_net.shape(hidden)?;
    let (b, seq, d) = (h_shape[0], h_shape[1], cfg.hidden_size());
    let h1 = norm_net.linear("linear_1", embedded_timestep_silu, cfg.adaln_lora_dim)?;
    let table = norm_net.add(norm_net.linear("linear_2", h1, 3 * d)?, temb)?;
    let shift = norm_net.slice(table, 1, 0, d)?;
    let scale = norm_net.slice(table, 1, d, d)?;
    let gate = norm_net.slice(table, 1, 2 * d, d)?;

    let one_plus_scale = norm_net.add(ones_d, scale)?;
    let ln_x = norm_net.layer_norm("norm", hidden, cfg.layer_norm_eps, false)?;
    let modulated = norm_net.add(
        norm_net.mul(ln_x, broadcast_1d_to_bsd(norm_net, one_plus_scale, b, seq)?)?,
        broadcast_1d_to_bsd(norm_net, shift, b, seq)?,
    )?;
    let gate_bsd = broadcast_1d_to_bsd(norm_net, gate, b, seq)?;
    Ok((modulated, gate_bsd))
}

/// One `CosmosTransformerBlock` (`transformer_blocks.{i}`, 20 zero-bias weights):
/// 1. `norm1` + `attn1` (self-attention + SplitHalf 3D NTK RoPE + QK-RMSNorm) + linear gate
/// 2. `norm2` + `attn2` (cross-attention + QK-RMSNorm, no RoPE) + linear gate
/// 3. `norm3` + `ff` (exact `GeluErf` MLP) + linear gate.
#[allow(clippy::too_many_arguments)]
fn cosmos_block<'p>(
    blk: &Net<'p>,
    hidden: Value<'p>,
    encoder_hidden: Value<'p>,
    embedded_timestep_silu: Value<'p>,
    temb: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
    ones_d: Value<'p>,
    cfg: &AnimaConfig,
) -> AuthorResult<Value<'p>> {
    let h_shape = blk.shape(hidden)?;
    let (b, seq, d) = (h_shape[0], h_shape[1], cfg.hidden_size());
    let s_txt = blk.shape(encoder_hidden)?[1];
    let (heads, hd, ff_inner) = (
        cfg.num_attention_heads,
        cfg.attention_head_dim,
        cfg.ff_inner_dim(),
    );

    // 1. Self-attention
    let (n1, g1) = cosmos_adaln_zero(&blk.sub("norm1"), hidden, embedded_timestep_silu, temb, ones_d, cfg)?;
    let a1 = blk.sub("attn1");
    let q1 = a1.reshape(a1.linear("to_q", n1, d)?, [b, seq, heads, hd])?;
    let k1 = a1.reshape(a1.linear("to_k", n1, d)?, [b, seq, heads, hd])?;
    let v1 = a1.reshape(a1.linear("to_v", n1, d)?, [b, seq, heads, hd])?;
    let (q1, k1) = a1.qk_norm_rope_named(q1, k1, cos, sin, "norm_q", "norm_k", cfg.qk_norm_eps, false)?;
    let sa = a1.attention(
        q1,
        k1,
        v1,
        AttentionParams {
            heads,
            kv_heads: heads,
            head_dim: hd,
            mask: AttentionMask::Dense,
            scale: None,
        },
    )?;
    let sa_out = a1.sub("to_out").linear("0", a1.reshape(sa, [b, seq, d])?, d)?;
    let h1 = blk.add(hidden, blk.mul(sa_out, g1)?)?;

    // 2. Cross-attention (no RoPE, per-head QK-RMSNorm)
    let (n2, g2) = cosmos_adaln_zero(&blk.sub("norm2"), h1, embedded_timestep_silu, temb, ones_d, cfg)?;
    let a2 = blk.sub("attn2");
    let q2 = a2.reshape(a2.linear("to_q", n2, d)?, [b, seq, heads, hd])?;
    let k2 = a2.reshape(a2.linear("to_k", encoder_hidden, d)?, [b, s_txt, heads, hd])?;
    let v2 = a2.reshape(a2.linear("to_v", encoder_hidden, d)?, [b, s_txt, heads, hd])?;
    let q2 = a2.rms_norm_weighted("norm_q", q2, cfg.qk_norm_eps)?;
    let k2 = a2.rms_norm_weighted("norm_k", k2, cfg.qk_norm_eps)?;
    let ca = a2.attention(
        q2,
        k2,
        v2,
        AttentionParams {
            heads,
            kv_heads: heads,
            head_dim: hd,
            mask: AttentionMask::Dense,
            scale: None,
        },
    )?;
    let ca_out = a2.sub("to_out").linear("0", a2.reshape(ca, [b, seq, d])?, d)?;
    let h2 = blk.add(h1, blk.mul(ca_out, g2)?)?;

    // 3. Exact GELU(approximate="none") Feed-Forward
    let (n3, g3) = cosmos_adaln_zero(&blk.sub("norm3"), h2, embedded_timestep_silu, temb, ones_d, cfg)?;
    let ff = blk.sub("ff").sub("net");
    let up = ff.sub("0").linear("proj", n3, ff_inner)?;
    let act = ff.gelu_erf(up)?;
    let ff_out = ff.linear("2", act, d)?;
    blk.add(h2, blk.mul(ff_out, g3)?)
}

fn cosmos_prologue<'p>(
    net: &Net<'p>,
    cfg: &AnimaConfig,
    patches: Value<'p>,
    t_sin: Value<'p>,
) -> AuthorResult<(Value<'p>, Value<'p>, Value<'p>)> {
    let d = cfg.hidden_size();
    let hidden = net.sub("patch_embed").linear("proj", patches, d)?;

    let te = net.sub("time_embed");
    let t_emb = te.sub("t_embedder");
    let t1 = t_emb.silu(t_emb.linear("linear_1", t_sin, d)?)?;
    let temb = t_emb.linear("linear_2", t1, 3 * d)?;
    let embedded_timestep_silu = te.silu(te.rms_norm_weighted("norm", t_sin, cfg.layer_norm_eps)?)?;
    Ok((hidden, temb, embedded_timestep_silu))
}

/// Final `norm_out` + `proj_out` head returning patch tokens `[B, Hp*Wp, ph*pw*C_out]`.
pub fn cosmos_head_forward<'p>(
    net: &Net<'p>,
    cfg: &AnimaConfig,
    hidden: Value<'p>,
    embedded_timestep_silu: Value<'p>,
    temb: Value<'p>,
    ones_d: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let h_shape = net.shape(hidden)?;
    let (b, seq, d) = (h_shape[0], h_shape[1], cfg.hidden_size());

    let no = net.sub("norm_out");
    let h1 = no.linear("linear_1", embedded_timestep_silu, cfg.adaln_lora_dim)?;
    let temb_2d = no.slice(temb, 1, 0, 2 * d)?;
    let table = no.add(no.linear("linear_2", h1, 2 * d)?, temb_2d)?;
    let shift = no.slice(table, 1, 0, d)?;
    let scale = no.slice(table, 1, d, d)?;
    let one_plus_scale = no.add(ones_d, scale)?;

    let ln_out = no.layer_norm("norm", hidden, cfg.layer_norm_eps, false)?;
    let modulated = no.add(
        no.mul(ln_out, broadcast_1d_to_bsd(&no, one_plus_scale, b, seq)?)?,
        broadcast_1d_to_bsd(&no, shift, b, seq)?,
    )?;
    net.linear("proj_out", modulated, cfg.patch_out_dim())
}

/// Complete single-recording `CosmosTransformer3DModel` forward (`patch_embed` + `time_embed` +
/// all `num_layers` blocks + `norm_out` + `proj_out`).
#[allow(clippy::too_many_arguments)]
pub fn cosmos_dit_forward<'p>(
    net: &Net<'p>,
    cfg: &AnimaConfig,
    patches: Value<'p>,
    t_sin: Value<'p>,
    encoder_hidden: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
    ones_d: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let (mut hidden, temb, embedded_timestep_silu) = cosmos_prologue(net, cfg, patches, t_sin)?;
    for idx in 0..cfg.num_layers {
        hidden = net.block(idx, "transformer_blocks", |blk| {
            cosmos_block(
                blk,
                hidden,
                encoder_hidden,
                embedded_timestep_silu,
                temb,
                cos,
                sin,
                ones_d,
                cfg,
            )
        })?;
    }
    cosmos_head_forward(net, cfg, hidden, embedded_timestep_silu, temb, ones_d)
}

/// FBCache prefix pass: runs prologue + block `0`, returning `[h_in, h_after_b0, temb, emb_t_silu]`.
#[allow(clippy::too_many_arguments)]
pub fn cosmos_block0_forward<'p>(
    net: &Net<'p>,
    cfg: &AnimaConfig,
    patches: Value<'p>,
    t_sin: Value<'p>,
    encoder_hidden: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
    ones_d: Value<'p>,
) -> AuthorResult<Vec<Value<'p>>> {
    let (h_in, temb, embedded_timestep_silu) = cosmos_prologue(net, cfg, patches, t_sin)?;
    let h_b0 = net.block(0, "transformer_blocks", |blk| {
        cosmos_block(
            blk,
            h_in,
            encoder_hidden,
            embedded_timestep_silu,
            temb,
            cos,
            sin,
            ones_d,
            cfg,
        )
    })?;
    Ok(vec![h_in, h_b0, temb, embedded_timestep_silu])
}

/// FBCache tail pass (on miss): runs blocks `1..num_layers` + head, returning `[h_after_tail, proj]`.
#[allow(clippy::too_many_arguments)]
pub fn cosmos_tail_and_head_forward<'p>(
    net: &Net<'p>,
    cfg: &AnimaConfig,
    mut hidden: Value<'p>,
    encoder_hidden: Value<'p>,
    embedded_timestep_silu: Value<'p>,
    temb: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
    ones_d: Value<'p>,
) -> AuthorResult<Vec<Value<'p>>> {
    for idx in 1..cfg.num_layers {
        hidden = net.block(idx, "transformer_blocks", |blk| {
            cosmos_block(
                blk,
                hidden,
                encoder_hidden,
                embedded_timestep_silu,
                temb,
                cos,
                sin,
                ones_d,
                cfg,
            )
        })?;
    }
    let proj = cosmos_head_forward(net, cfg, hidden, embedded_timestep_silu, temb, ones_d)?;
    Ok(vec![hidden, proj])
}

// ============================================================================
// Graph Recorders & Single-Source-of-Truth 567-Tensor Manifest Derivation
// ============================================================================

/// Record [`cosmos_dit_forward`] into an immutable [`OpGraph`].
#[allow(clippy::too_many_arguments)]
pub fn record_cosmos_dit_graph(
    cfg: &AnimaConfig,
    batch: usize,
    lat_h: usize,
    lat_w: usize,
    s_txt: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let [_, ph, pw] = cfg.patch_size;
    let img_tokens = (lat_h / ph) * (lat_w / pw);
    let d = cfg.hidden_size();
    let half_hd = cfg.attention_head_dim / 2;
    let descs = [
        ("patches", TensorDesc::contiguous(vec![batch, img_tokens, cfg.patch_in_dim()], dtype)),
        ("t_sin", TensorDesc::contiguous(vec![1, d], dtype)),
        ("encoder_hidden", TensorDesc::contiguous(vec![batch, s_txt, cfg.text_embed_dim], dtype)),
        ("cos", TensorDesc::contiguous(vec![img_tokens, half_hd], DType::F32)),
        ("sin", TensorDesc::contiguous(vec![img_tokens, half_hd], DType::F32)),
        ("ones_d", TensorDesc::contiguous(vec![1, d], dtype)),
    ];
    Net::record(&descs, resolver, |net, ins| {
        cosmos_dit_forward(net, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5])
    })
}

#[allow(clippy::too_many_arguments)]
fn record_cosmos_block0_graph(
    cfg: &AnimaConfig,
    batch: usize,
    lat_h: usize,
    lat_w: usize,
    s_txt: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let [_, ph, pw] = cfg.patch_size;
    let img_tokens = (lat_h / ph) * (lat_w / pw);
    let d = cfg.hidden_size();
    let half_hd = cfg.attention_head_dim / 2;
    let descs = [
        ("patches", TensorDesc::contiguous(vec![batch, img_tokens, cfg.patch_in_dim()], dtype)),
        ("t_sin", TensorDesc::contiguous(vec![1, d], dtype)),
        ("encoder_hidden", TensorDesc::contiguous(vec![batch, s_txt, cfg.text_embed_dim], dtype)),
        ("cos", TensorDesc::contiguous(vec![img_tokens, half_hd], DType::F32)),
        ("sin", TensorDesc::contiguous(vec![img_tokens, half_hd], DType::F32)),
        ("ones_d", TensorDesc::contiguous(vec![1, d], dtype)),
    ];
    Net::record_multi(&descs, resolver, |net, ins| {
        cosmos_block0_forward(net, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5])
    })
}

#[allow(clippy::too_many_arguments)]
fn record_cosmos_tail_and_head_graph(
    cfg: &AnimaConfig,
    batch: usize,
    lat_h: usize,
    lat_w: usize,
    s_txt: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let [_, ph, pw] = cfg.patch_size;
    let img_tokens = (lat_h / ph) * (lat_w / pw);
    let d = cfg.hidden_size();
    let half_hd = cfg.attention_head_dim / 2;
    let descs = [
        ("hidden_b0", TensorDesc::contiguous(vec![batch, img_tokens, d], dtype)),
        ("encoder_hidden", TensorDesc::contiguous(vec![batch, s_txt, cfg.text_embed_dim], dtype)),
        ("emb_t_silu", TensorDesc::contiguous(vec![1, d], dtype)),
        ("temb", TensorDesc::contiguous(vec![1, 3 * d], dtype)),
        ("cos", TensorDesc::contiguous(vec![img_tokens, half_hd], DType::F32)),
        ("sin", TensorDesc::contiguous(vec![img_tokens, half_hd], DType::F32)),
        ("ones_d", TensorDesc::contiguous(vec![1, d], dtype)),
    ];
    Net::record_multi(&descs, resolver, |net, ins| {
        cosmos_tail_and_head_forward(
            net, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], ins[6],
        )
    })
}

fn record_cosmos_head_graph(
    cfg: &AnimaConfig,
    batch: usize,
    lat_h: usize,
    lat_w: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let [_, ph, pw] = cfg.patch_size;
    let img_tokens = (lat_h / ph) * (lat_w / pw);
    let d = cfg.hidden_size();
    let descs = [
        ("hidden_final", TensorDesc::contiguous(vec![batch, img_tokens, d], dtype)),
        ("emb_t_silu", TensorDesc::contiguous(vec![1, d], dtype)),
        ("temb", TensorDesc::contiguous(vec![1, 3 * d], dtype)),
        ("ones_d", TensorDesc::contiguous(vec![1, d], dtype)),
    ];
    Net::record(&descs, resolver, |net, ins| {
        cosmos_head_forward(net, cfg, ins[0], ins[1], ins[2], ins[3])
    })
}

pub(crate) struct ManifestProbeResolver;
impl WeightResolver for ManifestProbeResolver {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(2, WeightEncoding::Bf16))
    }
    fn contains(&self, _slot: &str, _key: &str) -> bool {
        true
    }
}

/// Derive `(ExpectedTensor, BlockGroupSpec)` directly from ONE recording of [`cosmos_dit_forward`].
pub fn derive_cosmos_manifest_from_author_forward(
    cfg: &AnimaConfig,
) -> Result<(Vec<ExpectedTensor>, Vec<BlockGroupSpec>)> {
    cfg.validate()?;
    let [_, ph, pw] = cfg.patch_size;
    let graph = record_cosmos_dit_graph(cfg, 1, ph, pw, 1, DType::Bf16, &ManifestProbeResolver)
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

    let expected_tensors = keys
        .into_iter()
        .map(|key| ExpectedTensor {
            shape: shapes.remove(&key).expect("shape recorded"),
            quantizable: anima_quantizable_for_lane(&key, QuantLane::Int8ConvRot),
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
// Shared Checkpoint / Memory `WeightByteSource` with Runtime LoRA Overlay
// ============================================================================

enum AnimaBaseStore {
    Checkpoint {
        checkpoint: Arc<Checkpoint>,
        component: String,
        key_map: BTreeMap<String, String>,
    },
    Memory(BTreeMap<String, Vec<u8>>),
}

/// Shared read-only weight byte source backing `CudaExecBackend` for both `CosmosTransformer3DModel`
/// and `AnimaTextConditioner` with runtime [`LoraSet`] overlay (preserving per-module alpha & DoRA).
pub struct AnimaWeightSource {
    base: AnimaBaseStore,
    encodings: BTreeMap<String, WeightEncoding>,
    loras: Arc<RwLock<Arc<LoraSet>>>,
}

impl AnimaWeightSource {
    pub fn from_memory(
        bytes: BTreeMap<String, Vec<u8>>,
        encodings: BTreeMap<String, WeightEncoding>,
        loras: Arc<RwLock<Arc<LoraSet>>>,
    ) -> Self {
        Self {
            base: AnimaBaseStore::Memory(bytes),
            encodings,
            loras,
        }
    }
}

impl WeightByteSource for AnimaWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        let base_bytes = match &self.base {
            AnimaBaseStore::Checkpoint {
                checkpoint,
                component,
                key_map,
            } => {
                let phys = key_map.get(key).map(String::as_str).unwrap_or(key);
                checkpoint.read(component, phys).map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.read({component}/{phys})"),
                    detail: e.to_string(),
                })?
            }
            AnimaBaseStore::Memory(map) => {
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

pub(crate) fn build_component_weight_source(
    checkpoint: Arc<Checkpoint>,
    component: &str,
    loras: Arc<RwLock<Arc<LoraSet>>>,
) -> Result<(MemoryWeightResolver, Arc<dyn WeightByteSource>)> {
    let comp = checkpoint
        .component(component)
        .map_err(|e| Error::Config(format!("checkpoint missing `{component}` component: {e}")))?;
    let (mut resolver, mut key_map, mut encodings) =
        (MemoryWeightResolver::new(), BTreeMap::new(), BTreeMap::new());
    for t in &comp.tensors {
        let canon = strassen::weights::canonical_component_tensor_key(comp, &t.key).into_owned();
        let (bytes, encoding) = match &t.body {
            Body::Data(loc) => match t.dtype {
                CozyDtype::F32 => (loc.length, WeightEncoding::F32),
                CozyDtype::F16 => (loc.length, WeightEncoding::F16),
                CozyDtype::BF16 => (loc.length, WeightEncoding::Bf16),
                _ => continue,
            },
            Body::Encoded { encoding, parts } => {
                let len = parts.iter().fold(0u64, |a, p| a.saturating_add(p.length));
                let s = encoding.scheme.to_ascii_lowercase();
                let enc = if s.contains("nvfp4") || s.contains("fp4") {
                    WeightEncoding::NvFp4
                } else if s.contains("fp8") {
                    WeightEncoding::Fp8
                } else if s.contains("int8") || s.contains("w4a8") {
                    WeightEncoding::Int8
                } else {
                    WeightEncoding::Bf16
                };
                (len, enc)
            }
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
        if let Some(prefix) = canon.strip_suffix(".base_layer.weight") {
            let bare = format!("{prefix}.weight");
            if !resolver.contains(WeightSlot::DEFAULT, &bare) {
                if resolver
                    .insert_shaped(WeightSlot::DEFAULT, &bare, shape, encoding)
                    .is_err()
                {
                    resolver.insert(WeightSlot::DEFAULT, &bare, bytes, encoding);
                }
                key_map.insert(bare.clone(), t.key.clone());
                encodings.insert(bare, encoding);
            }
        }
    }
    let src: Arc<dyn WeightByteSource> = Arc::new(AnimaWeightSource {
        base: AnimaBaseStore::Checkpoint {
            checkpoint,
            component: component.to_owned(),
            key_map,
        },
        encodings,
        loras,
    });
    Ok((resolver, src))
}

pub(crate) fn synthetic_tensor_values(key: &str, t_idx: usize, numel: usize, seed: u64) -> Vec<f32> {
    let is_norm = (key.ends_with(".norm.weight")
        || key.ends_with(".norm_q.weight")
        || key.ends_with(".norm_k.weight")
        || key.ends_with(".q_norm.weight")
        || key.ends_with(".k_norm.weight")
        || key.contains(".norm_self_attn.weight")
        || key.contains(".norm_cross_attn.weight")
        || key.contains(".norm_mlp.weight"))
        && !key.contains("linear_");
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

pub(crate) fn encoding_for_dtype(dtype: DType) -> Result<WeightEncoding> {
    match dtype {
        DType::F32 => Ok(WeightEncoding::F32),
        DType::Fp16 => Ok(WeightEncoding::F16),
        DType::Bf16 => Ok(WeightEncoding::Bf16),
        other => Err(Error::Config(format!("unsupported dtype {other}"))),
    }
}

/// Populate deterministic synthetic weights for [`cosmos_dit_forward`] into `resolver` + `backend`.
pub fn populate_synthetic_cosmos_weights(
    cfg: &AnimaConfig,
    seed: u64,
    dtype: DType,
    backend: &mut LiveExecBackend,
) -> Result<MemoryWeightResolver> {
    let (tensors, _) = derive_cosmos_manifest_from_author_forward(cfg)?;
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
        steps: 30,
        block_compute_ms_hint: 5.0,
    }
}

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

pub(crate) fn map_author_err(err: AuthorError) -> Error {
    match err {
        AuthorError::Cancelled => Error::Cancelled,
        AuthorError::Strassen(e) => e,
        other => Error::Config(other.to_string()),
    }
}

pub(crate) fn map_plan_err(err: PlanError) -> Error {
    match err {
        PlanError::InfeasibleFloor { .. } => Error::OutOfMemory(err.to_string()),
        other => Error::Schedule(other.to_string()),
    }
}

pub(crate) fn map_exec_err(err: ExecError) -> Error {
    match err {
        ExecError::OutOfMemory {
            location,
            requested_bytes,
            available_bytes,
        } => Error::OutOfMemory(format!(
            "{location}: requested {requested_bytes} B > available {available_bytes} B"
        )),
        other => Error::Kernel(other.to_string()),
    }
}

// ============================================================================
// Executable `CosmosTransformer3DModel` Backed by `CudaExecBackend`
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum CosmosPlanKind {
    Full,
    Block0,
    TailAndHead,
    HeadOnly,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CosmosPlanKey {
    kind: CosmosPlanKind,
    batch: usize,
    lat_h: usize,
    lat_w: usize,
    s_txt: usize,
    dtype: DType,
    usable_vram_bytes: u64,
    vram_cap_bytes: Option<u64>,
}

/// Executable `CosmosTransformer3DModel` (567 canonical tensors) backed by `strassen::author::Net`
/// + `CudaExecBackend` + `OomStepDownRunner`.
///
/// Field declaration order ensures `backend` drops BEFORE `engine`.
pub struct CosmosTransformer3DModel {
    pub config: AnimaConfig,
    pub activation_dtype: DType,
    resolver: MemoryWeightResolver,
    backend: CudaExecBackend,
    loras: Arc<RwLock<Arc<LoraSet>>>,
    plan_cache: HashMap<CosmosPlanKey, (OpGraph, PlanLadder)>,
    hw_budget: HardwareBudget,
    last_residency_modes: Vec<ResidencyMode>,
    last_step_downs: usize,
    engine: Arc<Engine>,
}

impl CosmosTransformer3DModel {
    #[allow(clippy::too_many_arguments)]
    pub fn from_source(
        engine: Arc<Engine>,
        config: AnimaConfig,
        resolver: MemoryWeightResolver,
        source: Arc<dyn WeightByteSource>,
        loras: Arc<RwLock<Arc<LoraSet>>>,
        activation_dtype: DType,
        use_graphs: bool,
        hw_budget: HardwareBudget,
    ) -> Self {
        let mut backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs: use_graphs && engine.is_cuda(),
                oom_limit_bytes: None,
            },
        );
        backend.bind_weight_source(source);
        Self {
            config,
            activation_dtype,
            resolver,
            backend,
            loras,
            plan_cache: HashMap::new(),
            hw_budget,
            last_residency_modes: Vec::new(),
            last_step_downs: 0,
            engine,
        }
    }

    pub fn from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        loras: Arc<RwLock<Arc<LoraSet>>>,
        use_graphs: bool,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let comp = checkpoint
            .component(ANIMA_TRANSFORMER_COMPONENT)
            .map_err(|e| Error::Config(format!("checkpoint missing `transformer`: {e}")))?;
        let cfg = AnimaConfig::from_component(comp)?;
        let (resolver, source) =
            build_component_weight_source(checkpoint, ANIMA_TRANSFORMER_COMPONENT, Arc::clone(&loras))?;
        Ok(Self::from_source(
            engine,
            cfg,
            resolver,
            source,
            loras,
            DType::Bf16,
            use_graphs,
            hw_budget,
        ))
    }

    /// Strict host-bytes-map loader (zero synthetic fallback) for parity & bijection testing.
    pub fn from_bytes_map(
        engine: Arc<Engine>,
        config: AnimaConfig,
        map: BTreeMap<String, Vec<u8>>,
        weight_dtype: DType,
        loras: Arc<RwLock<Arc<LoraSet>>>,
        use_graphs: bool,
    ) -> Result<Self> {
        config.validate()?;
        let (expected, _) = derive_cosmos_manifest_from_author_forward(&config)?;
        let encoding = encoding_for_dtype(weight_dtype)?;
        let (mut resolver, mut encodings) = (MemoryWeightResolver::new(), BTreeMap::new());
        for exp in expected {
            if !map.contains_key(&exp.key) {
                return Err(Error::Config(format!(
                    "CosmosTransformer3DModel strict bytes map missing tensor '{}'",
                    exp.key
                )));
            }
            let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
            resolver
                .insert_shaped(WeightSlot::DEFAULT, &exp.key, shape, encoding)
                .map_err(map_author_err)?;
            encodings.insert(exp.key, encoding);
        }
        let source: Arc<dyn WeightByteSource> =
            Arc::new(AnimaWeightSource::from_memory(map, encodings, Arc::clone(&loras)));
        let hw_budget = default_hw_budget(&engine, None, None);
        Ok(Self::from_source(
            engine,
            config,
            resolver,
            source,
            loras,
            weight_dtype,
            use_graphs,
            hw_budget,
        ))
    }

    pub fn synthetic(
        engine: Arc<Engine>,
        config: AnimaConfig,
        seed: u64,
        dtype: DType,
        loras: Arc<RwLock<Arc<LoraSet>>>,
        use_graphs: bool,
    ) -> Result<Self> {
        config.validate()?;
        let (expected, _) = derive_cosmos_manifest_from_author_forward(&config)?;
        let mut map = BTreeMap::new();
        for (idx, exp) in expected.iter().enumerate() {
            let numel: usize = exp.shape.iter().map(|&d| d as usize).product();
            let vals = synthetic_tensor_values(&exp.key, idx, numel, seed);
            map.insert(
                exp.key.clone(),
                encode_f32_slice(&vals, dtype).map_err(map_author_err)?,
            );
        }
        Self::from_bytes_map(engine, config, map, dtype, loras, use_graphs)
    }

    #[inline] pub fn backend(&self) -> &CudaExecBackend { &self.backend }
    #[inline] pub fn backend_mut(&mut self) -> &mut CudaExecBackend { &mut self.backend }
    #[inline] pub fn cached_plan_count(&self) -> usize { self.plan_cache.len() }
    #[inline] pub fn last_residency_modes(&self) -> &[ResidencyMode] { &self.last_residency_modes }
    #[inline] pub fn last_step_downs(&self) -> usize { self.last_step_downs }

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.hw_budget = hw_budget;
    }

    pub fn set_loras(&mut self, loras: Arc<LoraSet>) {
        let _ = self.engine.sync_compute();
        *self.loras.write().unwrap_or_else(|e| e.into_inner()) = loras;
        self.backend.drain_and_release_ephemeral();
    }

    pub fn drain_ephemeral(&mut self) {
        let _ = self.engine.sync_compute();
        self.backend.drain_and_release_ephemeral();
    }

    fn run_plan_inputs(
        &mut self,
        key: CosmosPlanKey,
        hw_budget: &HardwareBudget,
        ordered_inputs: Vec<Vec<u8>>,
        allow_graph_capture: bool,
    ) -> Result<(ExecOutput, Vec<ValId>)> {
        if !self.plan_cache.contains_key(&key) {
            let graph = match key.kind {
                CosmosPlanKind::Full => record_cosmos_dit_graph(
                    &self.config,
                    key.batch,
                    key.lat_h,
                    key.lat_w,
                    key.s_txt,
                    key.dtype,
                    &self.resolver,
                ),
                CosmosPlanKind::Block0 => record_cosmos_block0_graph(
                    &self.config,
                    key.batch,
                    key.lat_h,
                    key.lat_w,
                    key.s_txt,
                    key.dtype,
                    &self.resolver,
                ),
                CosmosPlanKind::TailAndHead => record_cosmos_tail_and_head_graph(
                    &self.config,
                    key.batch,
                    key.lat_h,
                    key.lat_w,
                    key.s_txt,
                    key.dtype,
                    &self.resolver,
                ),
                CosmosPlanKind::HeadOnly => record_cosmos_head_graph(
                    &self.config,
                    key.batch,
                    key.lat_h,
                    key.lat_w,
                    key.dtype,
                    &self.resolver,
                ),
            }
            .map_err(map_author_err)?;
            let ladder =
                compile_plan_ladder(&graph, self.backend.target(), hw_budget).map_err(map_plan_err)?;
            self.plan_cache.insert(key.clone(), (graph, ladder));
        }
        let (graph, ladder) = &self.plan_cache[&key];
        let mut input_map = BTreeMap::new();
        for (&val_id, bytes) in graph.inputs.iter().zip(ordered_inputs) {
            input_map.insert(val_id, bytes);
        }
        let output_ids = graph.outputs.clone();
        let (exec_out, receipt) = execute_plan_with_stepdown(
            &mut self.backend,
            graph,
            ladder,
            &input_map,
            allow_graph_capture,
        )
        .map_err(map_exec_err)?;
        self.last_residency_modes.push(receipt.winning_mode);
        self.last_step_downs = self.last_step_downs.saturating_add(receipt.step_downs);
        Ok((exec_out, output_ids))
    }

    /// Execute one denoising forward pass (`B = 1` unguided or `B = 2` batched CFG) returning
    /// predicted velocity `[B, out_channels, lat_h, lat_w]` in FP32.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_f32(
        &mut self,
        latents_bytes: &[u8],
        batch: usize,
        lat_h: usize,
        lat_w: usize,
        timestep: f32,
        encoder_hidden_bytes: &[u8],
        s_txt: usize,
        cos_bytes: &[u8],
        sin_bytes: &[u8],
        ones_d_bytes: &[u8],
        fb_cache: Option<&mut FirstBlockCacheState>,
        allow_fb_skip: bool,
    ) -> Result<Vec<f32>> {
        let dtype = self.activation_dtype;
        let d = self.config.hidden_size();
        let [_, ph, pw] = self.config.patch_size;
        let (hp, wp) = (lat_h / ph, lat_w / pw);
        let latents_f32 = decode_f32_slice(latents_bytes, dtype).map_err(map_author_err)?;
        let patches_f32 = patchify_cosmos_latents_f32(
            &latents_f32,
            batch,
            self.config.in_channels,
            lat_h,
            lat_w,
            self.config.patch_size,
            self.config.concat_padding_mask,
        )?;
        let patches_bytes = encode_f32_slice(&patches_f32, dtype).map_err(map_author_err)?;
        let t_sin_bytes = cosmos_timestep_sinusoidal_bytes(timestep, d, dtype)?;
        let hw_budget = self.hw_budget;

        let use_fb = fb_cache.as_ref().is_some_and(|c| c.threshold > 0.0);

        if !use_fb {
            let ins = vec![
                patches_bytes,
                t_sin_bytes,
                encoder_hidden_bytes.to_vec(),
                cos_bytes.to_vec(),
                sin_bytes.to_vec(),
                ones_d_bytes.to_vec(),
            ];
            let key = CosmosPlanKey {
                kind: CosmosPlanKind::Full,
                batch,
                lat_h,
                lat_w,
                s_txt,
                dtype,
                usable_vram_bytes: hw_budget.usable_vram_bytes,
                vram_cap_bytes: hw_budget.vram_cap_bytes,
            };
            let (out, ids) = self.run_plan_inputs(key, &hw_budget, ins, true)?;
            let projected = decode_f32_slice(&out.outputs[&ids[0]], dtype).map_err(map_author_err)?;
            return unpatchify_cosmos_latents_f32(
                &projected,
                batch,
                hp,
                wp,
                self.config.patch_size,
                self.config.out_channels,
            );
        }

        // First-Block Cache (FBCache) path: block 0 -> residual check -> head-only OR tail+head.
        let fb = fb_cache.expect("checked Some above");
        let b0_ins = vec![
            patches_bytes,
            t_sin_bytes,
            encoder_hidden_bytes.to_vec(),
            cos_bytes.to_vec(),
            sin_bytes.to_vec(),
            ones_d_bytes.to_vec(),
        ];
        let b0_key = CosmosPlanKey {
            kind: CosmosPlanKind::Block0,
            batch,
            lat_h,
            lat_w,
            s_txt,
            dtype,
            usable_vram_bytes: hw_budget.usable_vram_bytes,
            vram_cap_bytes: hw_budget.vram_cap_bytes,
        };
        let (b0_out, b0_ids) = self.run_plan_inputs(b0_key, &hw_budget, b0_ins, false)?;
        let h_in_f32 = decode_f32_slice(&b0_out.outputs[&b0_ids[0]], dtype).map_err(map_author_err)?;
        let h_b0_bytes = b0_out.outputs[&b0_ids[1]].clone();
        let h_b0_f32 = decode_f32_slice(&h_b0_bytes, dtype).map_err(map_author_err)?;
        let temb_bytes = b0_out.outputs[&b0_ids[2]].clone();
        let emb_t_silu_bytes = b0_out.outputs[&b0_ids[3]].clone();

        let first_res: Vec<f32> = h_b0_f32
            .iter()
            .zip(h_in_f32.iter())
            .map(|(&a, &b)| a - b)
            .collect();

        if allow_fb_skip && fb.can_reuse(&first_res) {
            let tail = fb.prev_tail_residual.as_ref().expect("checked in can_reuse");
            let combined: Vec<f32> = h_b0_f32
                .iter()
                .zip(tail.iter())
                .map(|(&a, &b)| a + b)
                .collect();
            let combined_bytes = encode_f32_slice(&combined, dtype).map_err(map_author_err)?;
            fb.hits += 1;

            let head_key = CosmosPlanKey {
                kind: CosmosPlanKind::HeadOnly,
                batch,
                lat_h,
                lat_w,
                s_txt: 0,
                dtype,
                usable_vram_bytes: hw_budget.usable_vram_bytes,
                vram_cap_bytes: hw_budget.vram_cap_bytes,
            };
            let head_ins = vec![
                combined_bytes,
                emb_t_silu_bytes,
                temb_bytes,
                ones_d_bytes.to_vec(),
            ];
            let (h_out, h_ids) = self.run_plan_inputs(head_key, &hw_budget, head_ins, false)?;
            let projected =
                decode_f32_slice(&h_out.outputs[&h_ids[0]], dtype).map_err(map_author_err)?;
            return unpatchify_cosmos_latents_f32(
                &projected,
                batch,
                hp,
                wp,
                self.config.patch_size,
                self.config.out_channels,
            );
        }

        fb.misses += 1;
        let tail_key = CosmosPlanKey {
            kind: CosmosPlanKind::TailAndHead,
            batch,
            lat_h,
            lat_w,
            s_txt,
            dtype,
            usable_vram_bytes: hw_budget.usable_vram_bytes,
            vram_cap_bytes: hw_budget.vram_cap_bytes,
        };
        let tail_ins = vec![
            h_b0_bytes,
            encoder_hidden_bytes.to_vec(),
            emb_t_silu_bytes,
            temb_bytes,
            cos_bytes.to_vec(),
            sin_bytes.to_vec(),
            ones_d_bytes.to_vec(),
        ];
        let (t_out, t_ids) = self.run_plan_inputs(tail_key, &hw_budget, tail_ins, false)?;
        let h_final_f32 =
            decode_f32_slice(&t_out.outputs[&t_ids[0]], dtype).map_err(map_author_err)?;
        let tail_res: Vec<f32> = h_final_f32
            .iter()
            .zip(h_b0_f32.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        fb.prev_first_residual = Some(first_res);
        fb.prev_tail_residual = Some(tail_res);
        let projected =
            decode_f32_slice(&t_out.outputs[&t_ids[1]], dtype).map_err(map_author_err)?;
        unpatchify_cosmos_latents_f32(
            &projected,
            batch,
            hp,
            wp,
            self.config.patch_size,
            self.config.out_channels,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strassen::SmArch;
    use strassen::exec::{NodeId, verify_schedule};
    use strassen_components::fixture::deterministic_bf16_vec;

    const MIB: u64 = 1024 * 1024;

    fn mini_anima_config() -> AnimaConfig {
        AnimaConfig {
            in_channels: 4,
            out_channels: 4,
            num_attention_heads: 2,
            attention_head_dim: 16,
            num_layers: 2,
            mlp_ratio: 2.0,
            text_embed_dim: 16,
            adaln_lora_dim: 8,
            max_size: [16, 16, 16],
            patch_size: [1, 2, 2],
            rope_scale: [1.0, 2.0, 2.0],
            concat_padding_mask: true,
            layer_norm_eps: 1e-6,
            qk_norm_eps: 1e-5,
        }
    }

    // Replaces the deleted legacy `StepCtx` `LinearPrologue::AdaLnLayerNorm` test with
    // `strassen::author` record-time shape enforcement + warm-cache + OOM step-down parity.
    #[test]
    fn anima_author_record_shape_check_warm_cache_oom_stepdown_and_unplanned_alloc_guard() {
        let mut cfg = mini_anima_config();
        cfg.num_layers = 4;
        let (lat_h, lat_w, s_txt) = (4usize, 4usize, 3usize);
        let [_, ph, pw] = cfg.patch_size;
        let img_tokens = (lat_h / ph) * (lat_w / pw);
        let (cos_b, sin_b) = encode_cosmos_3d_rope_f32(&cfg, 1, lat_h, lat_w).unwrap();
        let d = cfg.hidden_size();
        let patches_b = deterministic_bf16_vec(1, img_tokens * cfg.patch_in_dim(), 0.5);
        let enc_b = deterministic_bf16_vec(2, s_txt * cfg.text_embed_dim, 0.5);
        let t_sin_b = cosmos_timestep_sinusoidal_bytes(0.5, d, DType::Bf16).unwrap();
        let ones_b = encode_f32_slice(&vec![1.0_f32; d], DType::Bf16).unwrap();

        let mut be_full = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
        let mut resolver =
            populate_synthetic_cosmos_weights(&cfg, 31, DType::Bf16, &mut be_full).unwrap();
        let graph =
            record_cosmos_dit_graph(&cfg, 1, lat_h, lat_w, s_txt, DType::Bf16, &resolver).unwrap();
        assert_eq!(graph.blocks.len(), cfg.num_layers);

        let budget = HardwareBudget {
            usable_vram_bytes: 256 * MIB,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 4,
            block_compute_ms_hint: 5.0,
        };
        let ladder = compile_plan_ladder(&graph, be_full.target(), &budget).unwrap();
        verify_schedule(&graph, ladder.primary().unwrap()).unwrap();

        let mut ins = BTreeMap::new();
        for (&vid, b) in graph
            .inputs
            .iter()
            .zip([patches_b, t_sin_b, enc_b, cos_b, sin_b, ones_b])
        {
            ins.insert(vid, b);
        }

        // 1. Cold FullResident + warm 2nd call moves 0 B for pinned weights!
        let (out_full, rec_full) = OomStepDownRunner::run(&graph, &ladder, &mut be_full, &ins).unwrap();
        assert_eq!(rec_full.winning_mode, ResidencyMode::FullResident);
        assert_eq!(out_full.allocations_during_run, 0);
        let pinned_cold = be_full.stats().pinned_bytes_uploaded_total;
        assert!(pinned_cold > 0);

        let (out_warm, _) = OomStepDownRunner::run(&graph, &ladder, &mut be_full, &ins).unwrap();
        assert_eq!(out_warm.outputs, out_full.outputs);
        assert_eq!(be_full.stats().pinned_bytes_uploaded_last_run, 0);
        assert_eq!(be_full.stats().pinned_bytes_uploaded_total, pinned_cold);
        assert!(be_full.stats().warm_prepare_hits >= 1);

        // 2. Tight injected OOM cap steps down cleanly with bit-identical output & 0 unplanned allocs!
        assert!(ladder.plans.len() >= 2, "4-layer graph must produce multi-tier ladder");
        let oom_cap = ladder.plans[0].peak_total_vram_bytes - 1;
        let mut be_oom = CudaExecBackend::with_config(
            Engine::cpu(SmArch::Sm120),
            LiveBackendConfig {
                enable_cuda_graphs: false,
                oom_limit_bytes: Some(oom_cap),
            },
        );
        let _ = populate_synthetic_cosmos_weights(&cfg, 31, DType::Bf16, &mut be_oom).unwrap();
        let (out_oom, rec_oom) = OomStepDownRunner::run(&graph, &ladder, &mut be_oom, &ins).unwrap();
        assert!(rec_oom.step_downs >= 1);
        assert_ne!(rec_oom.winning_mode, ResidencyMode::FullResident);
        assert_eq!(out_oom.allocations_during_run, 0);
        assert_eq!(out_oom.outputs, out_full.outputs);

        // 3. Unplanned allocation after Ready must fail loudly!
        let mut be_bad = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
        let _ = populate_synthetic_cosmos_weights(&cfg, 31, DType::Bf16, &mut be_bad).unwrap();
        be_bad.inject_unplanned_alloc_at_node = Some(NodeId(0));
        let err = OomStepDownRunner::run(&graph, &ladder, &mut be_bad, &ins)
            .expect_err("unplanned alloc must fail");
        assert!(matches!(err, ExecError::UnplannedAllocation { count: 1 }));

        // 4. Record-time shape check refuses a corrupted weight before launch!
        resolver
            .insert_shaped(
                WeightSlot::DEFAULT,
                "transformer_blocks.0.attn1.to_q.weight",
                vec![d, d / 2],
                WeightEncoding::Bf16,
            )
            .unwrap();
        let shape_err =
            record_cosmos_dit_graph(&cfg, 1, lat_h, lat_w, s_txt, DType::Bf16, &resolver)
                .expect_err("corrupted weight shape must fail during Net::record");
        assert!(matches!(
            shape_err,
            AuthorError::WeightShapeMismatch { ref key, .. }
                if key == "transformer_blocks.0.attn1.to_q.weight"
        ));
    }

    #[test]
    fn cosmos_batched_b2_matches_two_b1_passes_exact() {
        let cfg = mini_anima_config();
        let engine = Engine::cpu(SmArch::Sm120);
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let mut model =
            CosmosTransformer3DModel::synthetic(engine, cfg.clone(), 73, DType::Bf16, loras, false)
                .unwrap();

        let (lat_c, lat_h, lat_w, s_txt, td) = (cfg.in_channels, 4, 4, 6, cfg.text_embed_dim);
        let (cos_b, sin_b) = encode_cosmos_3d_rope_f32(&cfg, 1, lat_h, lat_w).unwrap();
        let ones_b = encode_f32_slice(&vec![1.0_f32; cfg.hidden_size()], DType::Bf16).unwrap();

        let lat_bytes = deterministic_bf16_vec(11, lat_c * lat_h * lat_w, 0.75);
        let pos_bytes = deterministic_bf16_vec(12, s_txt * td, 0.6);
        let neg_bytes = deterministic_bf16_vec(13, s_txt * td, 0.6);

        let timestep = 0.625f32;
        let cond_b1 = model
            .forward_f32(
                &lat_bytes, 1, lat_h, lat_w, timestep, &pos_bytes, s_txt, &cos_b, &sin_b, &ones_b,
                None, false,
            )
            .unwrap();
        let uncond_b1 = model
            .forward_f32(
                &lat_bytes, 1, lat_h, lat_w, timestep, &neg_bytes, s_txt, &cos_b, &sin_b, &ones_b,
                None, false,
            )
            .unwrap();

        let mut lat_b2 = Vec::with_capacity(lat_bytes.len() * 2);
        lat_b2.extend_from_slice(&lat_bytes);
        lat_b2.extend_from_slice(&lat_bytes);
        let mut enc_b2 = Vec::with_capacity(pos_bytes.len() + neg_bytes.len());
        enc_b2.extend_from_slice(&pos_bytes);
        enc_b2.extend_from_slice(&neg_bytes);

        let out_b2 = model
            .forward_f32(
                &lat_b2, 2, lat_h, lat_w, timestep, &enc_b2, s_txt, &cos_b, &sin_b, &ones_b, None,
                false,
            )
            .unwrap();
        assert_eq!(out_b2.len(), 2 * cfg.out_channels * lat_h * lat_w);
        let (cond_b2, uncond_b2) = out_b2.split_at(cond_b1.len());

        let max_diff_cond = cond_b1
            .iter()
            .zip(cond_b2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_diff_uncond = uncond_b1
            .iter()
            .zip(uncond_b2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cond_vs_uncond = cond_b2
            .iter()
            .zip(uncond_b2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(max_diff_cond < 1e-4, "B=2 cond drifted: {max_diff_cond}");
        assert!(max_diff_uncond < 1e-4, "B=2 uncond drifted: {max_diff_uncond}");
        assert!(cond_vs_uncond > 1e-4, "pos vs neg must differ: {cond_vs_uncond}");
    }
}
