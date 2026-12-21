//! `WanVSR` (834-tensor one-step distilled Wan2.2-TI2V-5B keyframe denoiser) authored cleanly
//! on `strassen::author::Net` + `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.
//!
//! Converts a 4× bilinearly upsampled frame `[B, 3, H, W]` in `[-1, 1]` and Gaussian noise
//! `[B, 48, H/16, W/16]` into a 48-channel keyframe latent `[B, 48, H/16, W/16]` in a single
//! step (`t = 1000.0`, `latent = noise - velocity`), attending to the last `ring_keyframes` (`4`)
//! keyframes through a host-RAM unrotated KV ring cache (`KvRingCache`, `0 B` persistent GPU
//! ring VRAM) and shifted-inward 2D [`window_attention_net`].
//!
//! Every recorded `OpGraph` stays strictly inside `strassen::exec::cuda_bind`'s `kernel_domain`
//! with zero `StepCtx`, zero `StepGraph`, zero `Permute`, zero `WeightConst`, and zero
//! `#[cfg(feature = "cuda")]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use strassen::author::{
    AuthorError, AuthorResult, MemoryWeightResolver, Net, Value, WeightMeta, WeightResolver,
    WeightSlot, compile_plan_for, decode_f32_slice, encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, ExecError, ExecOutput,
    HardwareBudget, LiveBackendConfig, LiveBackendStats, OomStepDownRunner, OpGraph, OpKind,
    PlanError, PlanLadder, ResidencyMode, StepDownAttempt, StepDownOutcome, StepDownReceipt,
    TensorDesc, ValId, WeightByteSource, WeightEncoding,
};
use strassen::tensor::{DType, Layout};
use strassen::weights::WeightLoader;
use strassen::{Error, Result, SmArch};
use tensorfs::format::Dtype as CozyDtype;
use tensorfs::store::Checkpoint;

use crate::attention::{
    broadcast_1d_to_bnd, compute_3d_grid_rope_cos_sin, window_attention_net,
};
use crate::config::{WAN_LQ_UNSHUFFLE_FACTOR, WanVsrConfig};

pub(crate) const DEFAULT_FALLBACK_VRAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;
/// Threshold above which multi-slot WanVSR switches from fused all-blocks recording to per-block
/// recording so large 4K multi-keyframe streams never stage all 30 layers' ring KV simultaneously.
const FUSED_ALL_BLOCKS_MAX_RING_BYTES: usize = 256 * 1024 * 1024;

// ============================================================================
// Unrotated Host-RAM KV Ring Cache (`0 B` Persistent GPU VRAM)
// ============================================================================

/// Unrotated key/value ring cache holding up to `context` (`4`) recent keyframes across all
/// `WanVSR` transformer layers in host RAM (`0 B` persistent GPU VRAM), matching upstream's
/// slot-ordered ring (`f % context`) bit-for-bit.
#[derive(Debug, Clone)]
pub struct KvRingCache {
    context: usize,
    /// Map from global keyframe index -> per-block raw unrotated `(k_bytes, v_bytes)` in `act_dtype`.
    frames: BTreeMap<usize, Vec<(Vec<u8>, Vec<u8>)>>,
    count: usize,
}

impl KvRingCache {
    /// Create an empty KV ring cache retaining at most `context` keyframes (current included).
    pub fn new(context: usize) -> Result<Self> {
        if context == 0 {
            return Err(Error::Config("KvRingCache context must be >= 1".into()));
        }
        Ok(Self {
            context,
            frames: BTreeMap::new(),
            count: 0,
        })
    }

    /// Maximum keyframes retained (current keyframe included).
    #[inline]
    pub fn context(&self) -> usize {
        self.context
    }

    /// Number of completed keyframes pushed so far (also the index of the keyframe being generated).
    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Number of previously generated keyframes currently stored in the ring.
    #[inline]
    pub fn stored_frames(&self) -> usize {
        self.frames.len()
    }

    /// Total host-RAM bytes currently stored in this ring cache.
    pub fn host_bytes(&self) -> u64 {
        self.frames
            .values()
            .flat_map(|v| v.iter())
            .map(|(k, v)| (k.len() as u64).saturating_add(v.len() as u64))
            .sum()
    }

    /// Keyframe indices participating in attention for the keyframe currently being generated
    /// (in upstream slot order `0..min(f + 1, context)`).
    pub fn slots(&self) -> Vec<usize> {
        let f = self.count;
        let len = (f + 1).min(self.context);
        (0..len)
            .map(|slot| f - ((f - slot) % self.context))
            .collect()
    }

    /// Borrow stored unrotated `(k_bytes, v_bytes)` for cached keyframe `frame` and layer `block`.
    pub fn kv(&self, frame: usize, block: usize) -> Result<(&[u8], &[u8])> {
        let per_block = self.frames.get(&frame).ok_or_else(|| {
            Error::Config(format!(
                "KvRingCache missing cached keyframe {frame} (count={})",
                self.count
            ))
        })?;
        let (k, v) = per_block.get(block).ok_or_else(|| {
            Error::Config(format!(
                "KvRingCache keyframe {frame} missing block {block} (blocks={})",
                per_block.len()
            ))
        })?;
        Ok((k.as_slice(), v.as_slice()))
    }

    /// Store the newly generated keyframe's per-block unrotated `(k_bytes, v_bytes)` pairs and
    /// drop any keyframe that has left the `context` window.
    pub fn keep(&mut self, kv: Vec<(Vec<u8>, Vec<u8>)>) {
        let f = self.count;
        self.frames.insert(f, kv);
        if f >= self.context {
            let cutoff = f - self.context;
            self.frames.retain(|&idx, _| idx > cutoff);
        }
        self.count += 1;
    }

    /// Drop all retained keyframe buffers and reset the counter.
    pub fn clear(&mut self) {
        self.frames.clear();
        self.count = 0;
    }
}

/// Build `WanVSR`'s 3D interleaved RoPE `(cos, sin)` tables (`spans = [44, 42, 42]`,
/// `theta = 10000.0`) for `frames`, `0..height`, `0..width`.
pub fn build_wan_rope_cos_sin(
    rope_spans: [usize; 3],
    height: usize,
    width: usize,
    frames: &[usize],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let frames_f32: Vec<f32> = frames.iter().map(|&t| t as f32).collect();
    compute_3d_grid_rope_cos_sin(rope_spans, 10_000.0, height, width, &frames_f32)
}

// ============================================================================
// Host Geometry Helpers (PixelUnshuffle, NCHW <-> NHWC, Unpatchify + Denoise)
// ============================================================================

/// Pure-Rust 2D PixelUnshuffle `[B, C, H*r, W*r] -> [B, C*r*r, H, W]` matching PyTorch verbatim.
fn pixel_unshuffle_2d_f32(
    src: &[f32],
    batch: usize,
    c_in: usize,
    h_in: usize,
    w_in: usize,
    r: usize,
) -> Result<Vec<f32>> {
    if r == 0 || !h_in.is_multiple_of(r) || !w_in.is_multiple_of(r) {
        return Err(Error::Config(format!(
            "pixel_unshuffle_2d_f32 dims ({h_in}, {w_in}) must be multiples of {r}"
        )));
    }
    let h_out = h_in / r;
    let w_out = w_in / r;
    let c_out = c_in * r * r;
    let mut out = vec![0.0_f32; batch * c_out * h_out * w_out];
    for b in 0..batch {
        for c in 0..c_in {
            let src_base = (b * c_in + c) * h_in * w_in;
            for dy in 0..r {
                for dx in 0..r {
                    let oc = (c * r + dy) * r + dx;
                    let dst_base = (b * c_out + oc) * h_out * w_out;
                    for oy in 0..h_out {
                        let s_row = src_base + (oy * r + dy) * w_in + dx;
                        let d_row = dst_base + oy * w_out;
                        for ox in 0..w_out {
                            out[d_row + ox] = src[s_row + ox * r];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

pub(crate) fn nchw_to_bnd_f32(src: &[f32], b: usize, c: usize, hw: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; b * hw * c];
    for bi in 0..b {
        for ci in 0..c {
            let s_off = (bi * c + ci) * hw;
            let d_base = bi * hw * c + ci;
            for p in 0..hw {
                out[d_base + p * c] = src[s_off + p];
            }
        }
    }
    out
}

pub(crate) fn bnd_to_nchw_f32(src: &[f32], b: usize, hw: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; b * c * hw];
    for bi in 0..b {
        let s_base = bi * hw * c;
        for ci in 0..c {
            let d_off = (bi * c + ci) * hw;
            for p in 0..hw {
                out[d_off + p] = src[s_base + p * c + ci];
            }
        }
    }
    out
}

/// Unpatchify `[B, ph * pw, patch_h * patch_w * out_channels]` -> `[B, out_channels, lh, lw]`
/// and apply one-step rectified flow denoising (`latent = noise - velocity`).
#[allow(clippy::too_many_arguments)]
fn unpatchify_and_denoise_f32(
    proj_f32: &[f32],
    noise_f32: &[f32],
    batch: usize,
    ph: usize,
    pw: usize,
    patch_h: usize,
    patch_w: usize,
    out_channels: usize,
) -> Vec<f32> {
    let lh = ph * patch_h;
    let lw = pw * patch_w;
    let proj_dim = patch_h * patch_w * out_channels;
    let mut out = vec![0.0_f32; batch * out_channels * lh * lw];
    for b in 0..batch {
        for py in 0..ph {
            for px in 0..pw {
                let tok_off = ((b * ph + py) * pw + px) * proj_dim;
                for dy in 0..patch_h {
                    let y = py * patch_h + dy;
                    for dx in 0..patch_w {
                        let x = px * patch_w + dx;
                        let slot = tok_off + (dy * patch_w + dx) * out_channels;
                        for oc in 0..out_channels {
                            let dst_idx = ((b * out_channels + oc) * lh + y) * lw + x;
                            let vel = proj_f32[slot + oc];
                            out[dst_idx] = noise_f32[dst_idx] - vel;
                        }
                    }
                }
            }
        }
    }
    out
}

fn wan_sinusoidal_timestep_f32(timestep: f64, freq_dim: usize) -> Vec<f32> {
    let half = freq_dim / 2;
    let ln_10000 = 10_000.0_f64.ln();
    let mut out = vec![0.0_f32; freq_dim];
    for i in 0..half {
        let exp_val = (-ln_10000 * (i as f64) / (half as f64)).exp();
        let angle = timestep * exp_val;
        // flip_sin_to_cos: cosine half first, sine half second.
        out[i] = angle.cos() as f32;
        out[half + i] = angle.sin() as f32;
    }
    out
}

// ============================================================================
// Pure `strassen::author::Net` Model Subgraphs (100% Inside `cuda_bind.rs`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn wan_adaln_net<'p>(
    net: &Net<'p>,
    name: &str,
    x: Value<'p>,
    shift_1d: Value<'p>,
    scale_1d: Value<'p>,
    ones_1d: Value<'p>,
    batch: usize,
    tokens: usize,
    eps: f32,
) -> AuthorResult<Value<'p>> {
    let ln_x = net.layer_norm(name, x, eps, false)?;
    let one_plus_scale = broadcast_1d_to_bnd(net, net.add(ones_1d, scale_1d)?, batch, tokens)?;
    let shift_bcast = broadcast_1d_to_bnd(net, shift_1d, batch, tokens)?;
    net.add(net.mul(ln_x, one_plus_scale)?, shift_bcast)
}

/// `WanConditionEmbedder` forward returning `[temb [1, 1, dim], projected [1, 6, dim], text [1, text_tokens, dim]]`.
pub fn wan_condition_embedder_forward<'p>(
    net: &Net<'p>,
    cfg: &WanVsrConfig,
    steps_sin: Value<'p>,
    prompt: Value<'p>,
) -> AuthorResult<Vec<Value<'p>>> {
    let ce = net.sub("condition_embedder");
    let te = ce.sub("time_embedder");
    let h = te.silu(te.linear_bias("linear_1", steps_sin, cfg.dim)?)?;
    let temb = te.linear_bias("linear_2", h, cfg.dim)?;
    let proj_flat = ce.linear_bias("time_proj", ce.silu(temb)?, 6 * cfg.dim)?;
    let projected = ce.reshape(proj_flat, [1, 6, cfg.dim])?;

    let txe = ce.sub("text_embedder");
    let tx_h = txe.gelu(txe.linear_bias("linear_1", prompt, cfg.dim)?)?;
    let text = txe.linear_bias("linear_2", tx_h, cfg.dim)?;
    Ok(vec![temb, projected, text])
}

/// Compute one block's static cross-attention `(k, v)` (`[B, text_tokens, heads, head_dim]`).
fn wan_block_cross_kv_net<'p>(
    blk: &Net<'p>,
    cfg: &WanVsrConfig,
    text_b: Value<'p>,
) -> AuthorResult<(Value<'p>, Value<'p>)> {
    let shape = blk.shape(text_b)?;
    let (b, seq) = (shape[0], shape[1]);
    let a2 = blk.sub("attn2");
    let k = a2.reshape(
        a2.rms_norm_weighted("norm_k", a2.linear_bias("to_k", text_b, cfg.dim)?, cfg.eps)?,
        [b, seq, cfg.num_heads, cfg.head_dim],
    )?;
    let v = a2.reshape(
        a2.linear_bias("to_v", text_b, cfg.dim)?,
        [b, seq, cfg.num_heads, cfg.head_dim],
    )?;
    Ok((k, v))
}

/// Core computation of one `WanBlock` (`blocks.{block_idx}`), returning
/// `(x_next, unrotated_k_cur, unrotated_v_cur)`.
#[allow(clippy::too_many_arguments)]
fn wan_block_core<'p>(
    blk: &Net<'p>,
    cfg: &WanVsrConfig,
    x: Value<'p>,
    mod6: Value<'p>,
    ck: Value<'p>,
    cv: Value<'p>,
    prior_slots_kv: &[(usize, Value<'p>, Value<'p>)],
    write_slot: usize,
    num_slots: usize,
    q_cos: Value<'p>,
    q_sin: Value<'p>,
    k_cos: Value<'p>,
    k_sin: Value<'p>,
    ones_1d: Value<'p>,
    ph: usize,
    pw: usize,
    use_macro_tiling: bool,
) -> AuthorResult<(Value<'p>, Value<'p>, Value<'p>)> {
    let shape = blk.shape(x)?;
    let (b, n, dim) = (shape[0], shape[1], shape[2]);
    let heads = cfg.num_heads;
    let hd = cfg.head_dim;

    let mod_vec = |idx: usize| -> AuthorResult<Value<'p>> {
        blk.reshape(blk.slice(mod6, 1, idx, 1)?, [1, dim])
    };
    let shift = mod_vec(0)?;
    let scale = mod_vec(1)?;
    let gate = mod_vec(2)?;
    let c_shift = mod_vec(3)?;
    let c_scale = mod_vec(4)?;
    let c_gate = mod_vec(5)?;

    // 1. Self-attention with full-width QK-RMSNorm, unrotated KV ring, 3D RoPE, and 2D window attention.
    let h1 = wan_adaln_net(blk, "norm1", x, shift, scale, ones_1d, b, n, cfg.eps)?;
    let a1 = blk.sub("attn1");
    let q = a1.reshape(
        a1.rms_norm_weighted("norm_q", a1.linear_bias("to_q", h1, dim)?, cfg.eps)?,
        [b, n, heads, hd],
    )?;
    let k_cur = a1.reshape(
        a1.rms_norm_weighted("norm_k", a1.linear_bias("to_k", h1, dim)?, cfg.eps)?,
        [b, n, heads, hd],
    )?;
    let v_cur = a1.reshape(a1.linear_bias("to_v", h1, dim)?, [b, n, heads, hd])?;

    let (k_all_unrot, v_all) = if num_slots == 1 {
        (k_cur, v_cur)
    } else {
        let mut k_parts = Vec::with_capacity(num_slots);
        let mut v_parts = Vec::with_capacity(num_slots);
        for slot in 0..num_slots {
            if slot == write_slot {
                k_parts.push(k_cur);
                v_parts.push(v_cur);
            } else {
                let &(_, pk, pv) = prior_slots_kv
                    .iter()
                    .find(|&&(s, _, _)| s == slot)
                    .ok_or_else(|| AuthorError::InvalidOp {
                        op: "wan_block_core".to_owned(),
                        detail: format!("missing prior ring slot {slot}"),
                    })?;
                k_parts.push(pk);
                v_parts.push(pv);
            }
        }
        (a1.concat(&k_parts, 1)?, a1.concat(&v_parts, 1)?)
    };

    let q_rot = a1.rope(q, q_cos, q_sin, true, 10_000.0)?;
    let k_rot = a1.rope(k_all_unrot, k_cos, k_sin, true, 10_000.0)?;
    let eff_win = [cfg.window_size[0].min(ph), cfg.window_size[1].min(pw)];
    let y_self = window_attention_net(&a1, q_rot, k_rot, v_all, ph, pw, eff_win, use_macro_tiling)?;
    let attn1_out = a1
        .sub("to_out")
        .linear_bias("0", a1.reshape(y_self, [b, n, dim])?, dim)?;
    let gate_b = broadcast_1d_to_bnd(blk, gate, b, n)?;
    let x = blk.add(x, blk.mul(attn1_out, gate_b)?)?;

    // 2. Dense cross-attention against precomputed static prompt `(ck, cv)`.
    let h2 = blk.layer_norm("norm2", x, cfg.eps, true)?;
    let a2 = blk.sub("attn2");
    let q_cross = a2.reshape(
        a2.rms_norm_weighted("norm_q", a2.linear_bias("to_q", h2, dim)?, cfg.eps)?,
        [b, n, heads, hd],
    )?;
    let y_cross = a2.attention(
        q_cross,
        ck,
        cv,
        AttentionParams {
            heads,
            kv_heads: heads,
            head_dim: hd,
            mask: AttentionMask::Dense,
            scale: None,
        },
    )?;
    let attn2_out = a2
        .sub("to_out")
        .linear_bias("0", a2.reshape(y_cross, [b, n, dim])?, dim)?;
    let x = blk.add(x, attn2_out)?;

    // 3. Modulated GELU(tanh) FFN.
    let h3 = wan_adaln_net(blk, "norm3", x, c_shift, c_scale, ones_1d, b, n, cfg.eps)?;
    let ffn_net = blk.sub("ffn").sub("net");
    let ff_h = ffn_net.gelu(ffn_net.sub("0").linear_bias("proj", h3, cfg.ffn_dim)?)?;
    let ff_out = ffn_net.linear_bias("2", ff_h, dim)?;
    let c_gate_b = broadcast_1d_to_bnd(blk, c_gate, b, n)?;
    let x_next = blk.add(x, blk.mul(ff_out, c_gate_b)?)?;

    Ok((x_next, k_cur, v_cur))
}

/// Output head (`norm_out` AdaLN + `proj_out`) producing `[B, ph * pw, out_channels * patch_h * patch_w]`.
fn wan_head_forward<'p>(
    net: &Net<'p>,
    cfg: &WanVsrConfig,
    x: Value<'p>,
    out_shift: Value<'p>,
    out_scale: Value<'p>,
    ones_1d: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let shape = net.shape(x)?;
    let (b, n) = (shape[0], shape[1]);
    let proj_out_dim = cfg.proj_out_dim().map_err(|e| AuthorError::InvalidOp {
        op: "wan_head".to_owned(),
        detail: e.to_string(),
    })?;
    let h_out = wan_adaln_net(net, "norm_out", x, out_shift, out_scale, ones_1d, b, n, cfg.eps)?;
    net.linear_bias("proj_out", h_out, proj_out_dim)
}

// ============================================================================
// Graph Recorders & Single-Source-of-Truth 834-Tensor Manifest Derivation
// ============================================================================

pub fn record_wan_condition_embedder_graph(
    cfg: &WanVsrConfig,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [
        ("steps_sin", TensorDesc::contiguous(vec![1, 1, cfg.freq_dim], act_dtype)),
        ("prompt", TensorDesc::contiguous(vec![1, cfg.text_tokens, cfg.text_dim], act_dtype)),
    ];
    Net::record_multi(&descs, resolver, |net, ins| {
        wan_condition_embedder_forward(net, cfg, ins[0], ins[1])
    })
}

pub fn record_wan_block_cross_kv_graph(
    cfg: &WanVsrConfig,
    block_idx: usize,
    batch: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [(
        "text_b",
        TensorDesc::contiguous(vec![batch, cfg.text_tokens, cfg.dim], act_dtype),
    )];
    Net::record_multi(&descs, resolver, |net, ins| {
        let (k, v) = net.block(block_idx, "blocks", |blk| {
            wan_block_cross_kv_net(blk, cfg, ins[0])
        })?;
        Ok(vec![k, v])
    })
}

pub fn record_wan_patch_embedding_graph(
    cfg: &WanVsrConfig,
    batch: usize,
    lh: usize,
    lw: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [(
        "noise_5d",
        TensorDesc::contiguous(vec![batch, cfg.in_channels, 1, lh, lw], act_dtype),
    )];
    Net::record(&descs, resolver, |net, ins| {
        net.conv3d("patch_embedding", ins[0], cfg.dim, cfg.patch_size, cfg.patch_size, [0, 0, 0])
    })
}

pub fn record_wan_lq_conv1_graph(
    cfg: &WanVsrConfig,
    batch: usize,
    lh: usize,
    lw: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let unshuffled_c = 3 * WAN_LQ_UNSHUFFLE_FACTOR * WAN_LQ_UNSHUFFLE_FACTOR;
    let descs = [(
        "unshuffled",
        TensorDesc::new(vec![batch, unshuffled_c, lh, lw], act_dtype, Layout::Nchw),
    )];
    Net::record(&descs, resolver, |net, ins| {
        net.sub("lq_proj")
            .conv2d("conv1", ins[0], cfg.lq_proj_hidden_dim1, [1, 1], [1, 1], [0, 0])
    })
}

pub fn record_wan_lq_norm1_silu_graph(
    cfg: &WanVsrConfig,
    batch: usize,
    hw: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [(
        "x_nhwc",
        TensorDesc::contiguous(vec![batch, hw, cfg.lq_proj_hidden_dim1], act_dtype),
    )];
    Net::record(&descs, resolver, |net, ins| {
        let lq = net.sub("lq_proj");
        lq.silu(lq.rms_norm_weighted("norm1", ins[0], cfg.eps)?)
    })
}

pub fn record_wan_lq_conv2_graph(
    cfg: &WanVsrConfig,
    batch: usize,
    lh: usize,
    lw: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [(
        "x_nchw",
        TensorDesc::new(vec![batch, cfg.lq_proj_hidden_dim1, lh, lw], act_dtype, Layout::Nchw),
    )];
    Net::record(&descs, resolver, |net, ins| {
        net.sub("lq_proj")
            .conv2d("conv2", ins[0], cfg.lq_proj_hidden_dim2, [3, 3], [2, 2], [1, 1])
    })
}

pub fn record_wan_lq_norm2_out_graph(
    cfg: &WanVsrConfig,
    batch: usize,
    seq_len: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [
        ("x_nhwc", TensorDesc::contiguous(vec![batch, seq_len, cfg.lq_proj_hidden_dim2], act_dtype)),
        ("patched_tokens", TensorDesc::contiguous(vec![batch, seq_len, cfg.dim], act_dtype)),
    ];
    Net::record(&descs, resolver, |net, ins| {
        let lq = net.sub("lq_proj");
        let h = lq.silu(lq.rms_norm_weighted("norm2", ins[0], cfg.eps)?)?;
        let lq_tok = lq.linear_bias("out_proj", h, cfg.dim)?;
        net.add(ins[1], lq_tok)
    })
}

#[allow(clippy::too_many_arguments)]
pub fn record_wan_block_graph(
    cfg: &WanVsrConfig,
    block_idx: usize,
    batch: usize,
    ph: usize,
    pw: usize,
    num_slots: usize,
    write_slot: usize,
    act_dtype: DType,
    use_macro_tiling: bool,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let n = ph * pw;
    let half_hd = cfg.head_dim / 2;
    let mut descs = vec![
        ("x", TensorDesc::contiguous(vec![batch, n, cfg.dim], act_dtype)),
        ("mod6", TensorDesc::contiguous(vec![1, 6, cfg.dim], act_dtype)),
        ("ck", TensorDesc::contiguous(vec![batch, cfg.text_tokens, cfg.num_heads, cfg.head_dim], act_dtype)),
        ("cv", TensorDesc::contiguous(vec![batch, cfg.text_tokens, cfg.num_heads, cfg.head_dim], act_dtype)),
        ("q_cos", TensorDesc::contiguous(vec![n, half_hd], DType::F32)),
        ("q_sin", TensorDesc::contiguous(vec![n, half_hd], DType::F32)),
        ("k_cos", TensorDesc::contiguous(vec![num_slots * n, half_hd], DType::F32)),
        ("k_sin", TensorDesc::contiguous(vec![num_slots * n, half_hd], DType::F32)),
        ("ones_1d", TensorDesc::contiguous(vec![1, cfg.dim], act_dtype)),
    ];
    let prior_slot_indices: Vec<usize> = (0..num_slots).filter(|&s| s != write_slot).collect();
    for _ in &prior_slot_indices {
        descs.push((
            "prior_k",
            TensorDesc::contiguous(vec![batch, n, cfg.num_heads, cfg.head_dim], act_dtype),
        ));
        descs.push((
            "prior_v",
            TensorDesc::contiguous(vec![batch, n, cfg.num_heads, cfg.head_dim], act_dtype),
        ));
    }
    Net::record_multi(&descs, resolver, |net, ins| {
        let mut prior = Vec::with_capacity(prior_slot_indices.len());
        for (idx, &slot) in prior_slot_indices.iter().enumerate() {
            prior.push((slot, ins[9 + idx * 2], ins[9 + idx * 2 + 1]));
        }
        let (x_next, k_cur, v_cur) = net.block(block_idx, "blocks", |blk| {
            wan_block_core(
                blk, cfg, ins[0], ins[1], ins[2], ins[3], &prior, write_slot, num_slots, ins[4],
                ins[5], ins[6], ins[7], ins[8], ph, pw, use_macro_tiling,
            )
        })?;
        Ok(vec![x_next, k_cur, v_cur])
    })
}

pub fn record_wan_head_graph(
    cfg: &WanVsrConfig,
    batch: usize,
    seq_len: usize,
    act_dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [
        ("x", TensorDesc::contiguous(vec![batch, seq_len, cfg.dim], act_dtype)),
        ("out_shift", TensorDesc::contiguous(vec![1, cfg.dim], act_dtype)),
        ("out_scale", TensorDesc::contiguous(vec![1, cfg.dim], act_dtype)),
        ("ones_1d", TensorDesc::contiguous(vec![1, cfg.dim], act_dtype)),
    ];
    Net::record(&descs, resolver, |net, ins| {
        wan_head_forward(net, cfg, ins[0], ins[1], ins[2], ins[3])
    })
}

/// Record ALL `num_layers` `WanBlock`s (`net.block`) + output head into ONE multi-output [`OpGraph`]
/// returning `[proj_out, k_cur_0, v_cur_0, ..., k_cur_{L-1}, v_cur_{L-1}]`.
///
/// Enables full 4-regime residency planning (`FullResident` -> `PartialResidentPin` -> `StreamTail`)
/// and OOM step-down across all `WanVSR` transformer blocks!
#[allow(clippy::too_many_arguments)]
pub fn record_wan_all_blocks_and_head_graph(
    cfg: &WanVsrConfig,
    batch: usize,
    ph: usize,
    pw: usize,
    num_slots: usize,
    write_slot: usize,
    act_dtype: DType,
    use_macro_tiling: bool,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let n = ph * pw;
    let half_hd = cfg.head_dim / 2;
    let prior_slot_indices: Vec<usize> = (0..num_slots).filter(|&s| s != write_slot).collect();

    let mut descs = vec![
        ("x", TensorDesc::contiguous(vec![batch, n, cfg.dim], act_dtype)),
        ("out_shift", TensorDesc::contiguous(vec![1, cfg.dim], act_dtype)),
        ("out_scale", TensorDesc::contiguous(vec![1, cfg.dim], act_dtype)),
        ("ones_1d", TensorDesc::contiguous(vec![1, cfg.dim], act_dtype)),
        ("q_cos", TensorDesc::contiguous(vec![n, half_hd], DType::F32)),
        ("q_sin", TensorDesc::contiguous(vec![n, half_hd], DType::F32)),
        ("k_cos", TensorDesc::contiguous(vec![num_slots * n, half_hd], DType::F32)),
        ("k_sin", TensorDesc::contiguous(vec![num_slots * n, half_hd], DType::F32)),
        ("all_mod6", TensorDesc::contiguous(vec![cfg.num_layers, 6, cfg.dim], act_dtype)),
    ];
    for _ in 0..cfg.num_layers {
        descs.push((
            "ck",
            TensorDesc::contiguous(vec![batch, cfg.text_tokens, cfg.num_heads, cfg.head_dim], act_dtype),
        ));
        descs.push((
            "cv",
            TensorDesc::contiguous(vec![batch, cfg.text_tokens, cfg.num_heads, cfg.head_dim], act_dtype),
        ));
        for _ in &prior_slot_indices {
            descs.push((
                "prior_k",
                TensorDesc::contiguous(vec![batch, n, cfg.num_heads, cfg.head_dim], act_dtype),
            ));
            descs.push((
                "prior_v",
                TensorDesc::contiguous(vec![batch, n, cfg.num_heads, cfg.head_dim], act_dtype),
            ));
        }
    }

    let per_block_ins = 2 + prior_slot_indices.len() * 2;
    Net::record_multi(&descs, resolver, |net, ins| {
        let mut x = ins[0];
        let (out_shift, out_scale, ones_1d) = (ins[1], ins[2], ins[3]);
        let (q_cos, q_sin, k_cos, k_sin) = (ins[4], ins[5], ins[6], ins[7]);
        let all_mod6 = ins[8];
        let mut kv_outs = Vec::with_capacity(cfg.num_layers * 2);

        for i in 0..cfg.num_layers {
            let base = 9 + i * per_block_ins;
            let ck = ins[base];
            let cv = ins[base + 1];
            let mut prior = Vec::with_capacity(prior_slot_indices.len());
            for (p_idx, &slot) in prior_slot_indices.iter().enumerate() {
                prior.push((slot, ins[base + 2 + p_idx * 2], ins[base + 2 + p_idx * 2 + 1]));
            }
            let mod6 = net.slice(all_mod6, 0, i, 1)?;
            let cur_x = x;
            let (next_x, k_cur, v_cur) = net.block(i, "blocks", |blk| {
                wan_block_core(
                    blk, cfg, cur_x, mod6, ck, cv, &prior, write_slot, num_slots, q_cos, q_sin,
                    k_cos, k_sin, ones_1d, ph, pw, use_macro_tiling,
                )
            })?;
            x = next_x;
            kv_outs.push(k_cur);
            kv_outs.push(v_cur);
        }

        let proj = wan_head_forward(net, cfg, x, out_shift, out_scale, ones_1d)?;
        let mut outs = Vec::with_capacity(1 + kv_outs.len());
        outs.push(proj);
        outs.extend(kv_outs);
        Ok(outs)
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

/// Derive the exact `(shared_tensors, per_block_tensors)` (`24` shared + `30 × 27` = `834` tensors)
/// directly from our single-source-of-truth `strassen::author::Net` recordings.
#[allow(clippy::type_complexity)]
pub fn derive_wan_manifest_from_author_forward(
    cfg: &WanVsrConfig,
) -> Result<(Vec<(String, Vec<usize>)>, Vec<Vec<(String, Vec<usize>)>>)> {
    cfg.validate()?;
    let probe = ManifestProbeResolver;
    let [_, ph_p, pw_p] = cfg.patch_size;
    let lh = ph_p * 2;
    let lw = pw_p * 2;
    let g_cond = record_wan_condition_embedder_graph(cfg, DType::Bf16, &probe)
        .map_err(map_author_err)?;
    let g_patch = record_wan_patch_embedding_graph(cfg, 1, lh, lw, DType::Bf16, &probe)
        .map_err(map_author_err)?;
    let g_c1 = record_wan_lq_conv1_graph(cfg, 1, lh, lw, DType::Bf16, &probe)
        .map_err(map_author_err)?;
    let g_n1 = record_wan_lq_norm1_silu_graph(cfg, 1, lh * lw, DType::Bf16, &probe)
        .map_err(map_author_err)?;
    let g_c2 = record_wan_lq_conv2_graph(cfg, 1, lh, lw, DType::Bf16, &probe)
        .map_err(map_author_err)?;
    let g_n2 = record_wan_lq_norm2_out_graph(cfg, 1, 4, DType::Bf16, &probe)
        .map_err(map_author_err)?;
    let g_body = record_wan_all_blocks_and_head_graph(cfg, 1, 2, 2, 1, 0, DType::Bf16, false, &probe)
        .map_err(map_author_err)?;

    let mut shared: Vec<(String, Vec<usize>)> = Vec::new();
    let mut blocks: Vec<Vec<(String, Vec<usize>)>> = vec![Vec::new(); cfg.num_layers];
    let mut seen: BTreeSet<String> = BTreeSet::new();

    let mut push_key = |key: &str, shape: Vec<usize>| {
        if !seen.insert(key.to_owned()) {
            return;
        }
        // Checkpoint stores `lq_proj.norm{1,2}.weight` as 3D `[C, 1, 1]`.
        let manifest_shape = if key == "lq_proj.norm1.weight" {
            vec![cfg.lq_proj_hidden_dim1, 1, 1]
        } else if key == "lq_proj.norm2.weight" {
            vec![cfg.lq_proj_hidden_dim2, 1, 1]
        } else {
            shape
        };
        if let Some(rest) = key.strip_prefix("blocks.")
            && let Some((idx_str, _)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
            && idx < cfg.num_layers
        {
            blocks[idx].push((key.to_owned(), manifest_shape));
        } else {
            shared.push((key.to_owned(), manifest_shape));
        }
    };

    let mut collect_graph = |graph: &OpGraph| {
        for node in &graph.nodes {
            match &node.op {
                OpKind::Linear {
                    in_features,
                    out_features,
                    weight,
                    bias,
                } => {
                    push_key(&weight.key, vec![*out_features, *in_features]);
                    if let Some(b) = bias {
                        push_key(&b.key, vec![*out_features]);
                    }
                }
                OpKind::Conv2d {
                    in_channels,
                    out_channels,
                    kernel,
                    groups,
                    weight,
                    bias,
                    ..
                } => {
                    push_key(
                        &weight.key,
                        vec![*out_channels, in_channels / groups, kernel[0], kernel[1]],
                    );
                    if let Some(b) = bias {
                        push_key(&b.key, vec![*out_channels]);
                    }
                }
                OpKind::Conv3d {
                    in_channels,
                    out_channels,
                    kernel,
                    groups,
                    weight,
                    bias,
                    ..
                } => {
                    push_key(
                        &weight.key,
                        vec![
                            *out_channels,
                            in_channels / groups,
                            kernel[0],
                            kernel[1],
                            kernel[2],
                        ],
                    );
                    if let Some(b) = bias {
                        push_key(&b.key, vec![*out_channels]);
                    }
                }
                OpKind::RmsNorm {
                    weight: Some(w), ..
                } => {
                    let dim = graph
                        .value_desc(node.inputs[0])
                        .and_then(|d| d.shape.last().copied())
                        .unwrap_or(0);
                    push_key(&w.key, vec![dim]);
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
                    push_key(&w.key, vec![dim]);
                    if let Some(b) = bias {
                        push_key(&b.key, vec![dim]);
                    }
                }
                _ => {}
            }
        }
    };

    for g in [&g_patch, &g_cond, &g_c1, &g_n1, &g_c2, &g_n2, &g_body] {
        collect_graph(g);
    }
    for i in 0..cfg.num_layers {
        let g_ckv = record_wan_block_cross_kv_graph(cfg, i, 1, DType::Bf16, &probe)
            .map_err(map_author_err)?;
        collect_graph(&g_ckv);
    }

    // Host-held conditioning tables & static prompt embedding (zero WeightConst in OpGraph).
    push_key("scale_shift_table", vec![1, 2, cfg.dim]);
    push_key("prompt_embeds", vec![1, cfg.text_tokens, cfg.text_dim]);
    for i in 0..cfg.num_layers {
        push_key(&format!("blocks.{i}.scale_shift_table"), vec![1, 6, cfg.dim]);
    }

    Ok((shared, blocks))
}

// ============================================================================
// Unified On-Demand Checkpoint / In-Memory Weight Source & `WanVsr` Runner
// ============================================================================

enum WanBaseStore {
    Checkpoint {
        checkpoint: Arc<Checkpoint>,
        component: String,
        dtypes: BTreeMap<String, DType>,
    },
    Memory(BTreeMap<String, Vec<u8>>),
    Synthetic {
        shapes: BTreeMap<String, Vec<usize>>,
        indices: BTreeMap<String, usize>,
        seed: u64,
    },
}

struct WanWeightSource {
    store: WanBaseStore,
    target_dtype: DType,
}

impl WanWeightSource {
    fn read_f32(&self, key: &str) -> Result<Vec<f32>> {
        let bytes = self
            .load_weight_bytes(WeightSlot::DEFAULT, key)
            .map_err(map_exec_err)?;
        decode_f32_slice(&bytes, self.target_dtype).map_err(map_author_err)
    }
}

impl WeightByteSource for WanWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        match &self.store {
            WanBaseStore::Checkpoint {
                checkpoint,
                component,
                dtypes,
            } => {
                // `Checkpoint::read` transparently decodes both raw `Body::Data` and encoded
                // `Body::Encoded` (e.g. `int8.convrot(256)`) into dense `src_dt` bytes.
                let raw = checkpoint.read(component, key).map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.read({component}/{key})"),
                    detail: e.to_string(),
                })?;
                let src_dt = dtypes.get(key).copied().unwrap_or(DType::Bf16);
                if src_dt == self.target_dtype {
                    Ok(raw)
                } else {
                    let vals = decode_f32_slice(&raw, src_dt).map_err(|e| ExecError::Backend {
                        context: format!("wan decode {key}"),
                        detail: e.to_string(),
                    })?;
                    encode_f32_slice(&vals, self.target_dtype).map_err(|e| ExecError::Backend {
                        context: format!("wan encode {key}"),
                        detail: e.to_string(),
                    })
                }
            }
            WanBaseStore::Memory(map) => {
                let raw = map.get(key).ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?;
                Ok(raw.clone())
            }
            WanBaseStore::Synthetic {
                shapes,
                indices,
                seed,
            } => {
                let shape = shapes.get(key).ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?;
                let t_idx = indices.get(key).copied().unwrap_or(0);
                let numel: usize = shape.iter().product();
                let vals = synthetic_wan_values(key, t_idx, numel, *seed);
                encode_f32_slice(&vals, self.target_dtype).map_err(|e| ExecError::Backend {
                    context: format!("wan synthetic {key}"),
                    detail: e.to_string(),
                })
            }
        }
    }
}

fn synthetic_wan_values(key: &str, t_idx: usize, numel: usize, seed: u64) -> Vec<f32> {
    let is_norm = (key.ends_with(".norm_q.weight")
        || key.ends_with(".norm_k.weight")
        || key.ends_with(".norm2.weight")
        || key == "lq_proj.norm1.weight"
        || key == "lq_proj.norm2.weight")
        && !key.contains("scale_shift");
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

#[derive(Debug, Clone)]
struct StaticPromptCache {
    batch: usize,
    out_shift_bytes: Vec<u8>,
    out_scale_bytes: Vec<u8>,
    /// Per-block `[1, 6, dim]` modulation bytes in `act_dtype`.
    block_mod6_bytes: Vec<Vec<u8>>,
    /// Concatenated `[num_layers, 6, dim]` modulation bytes for fused all-blocks execution.
    all_mod6_bytes: Vec<u8>,
    /// Per-block static cross-attention `(ck_bytes, cv_bytes)` in `act_dtype`.
    cross_kv: Vec<(Vec<u8>, Vec<u8>)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum WanPlanKey {
    ConditionEmbedder,
    BlockCrossKv {
        block_idx: usize,
        batch: usize,
    },
    PatchEmbedding {
        batch: usize,
        lh: usize,
        lw: usize,
    },
    LqConv1 {
        batch: usize,
        lh: usize,
        lw: usize,
    },
    LqNorm1Silu {
        batch: usize,
        hw: usize,
    },
    LqConv2 {
        batch: usize,
        lh: usize,
        lw: usize,
    },
    LqNorm2Out {
        batch: usize,
        seq_len: usize,
    },
    Block {
        block_idx: usize,
        batch: usize,
        ph: usize,
        pw: usize,
        num_slots: usize,
        write_slot: usize,
    },
    Head {
        batch: usize,
        seq_len: usize,
    },
    AllBlocksAndHead {
        batch: usize,
        ph: usize,
        pw: usize,
        num_slots: usize,
        write_slot: usize,
    },
}

impl WanPlanKey {
    fn is_body(&self) -> bool {
        matches!(
            self,
            Self::AllBlocksAndHead { .. } | Self::Block { .. } | Self::Head { .. }
        )
    }
}

/// Complete 834-tensor `WanVSR` keyframe denoiser backed by `strassen::exec::CudaExecBackend` +
/// `OomStepDownRunner` + cached `PlanLadder`s.
pub struct WanVsr {
    pub config: WanVsrConfig,
    act_dtype: DType,
    use_macro_tiling: bool,
    hw_budget: HardwareBudget,
    resolver: MemoryWeightResolver,
    source: Arc<WanWeightSource>,
    /// Dedicated backend for transformer blocks + output head so pinned `blocks.*` + `proj_out`
    /// weights stay 100% resident across keyframes and warm invokes.
    body_backend: CudaExecBackend,
    /// Separate backend for lightweight stem / LQ-projection / prompt-conditioning subgraphs so
    /// running them never evicts pinned transformer weights from `body_backend`.
    aux_backend: CudaExecBackend,
    plan_cache: HashMap<WanPlanKey, (OpGraph, PlanLadder)>,
    static_prompt: Option<StaticPromptCache>,
    last_residency_modes: Vec<ResidencyMode>,
    last_step_downs: usize,
    plan_cache_hits: u64,
    plan_cache_misses: u64,
}

impl std::fmt::Debug for WanVsr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WanVsr")
            .field("config", &self.config)
            .field("act_dtype", &self.act_dtype)
            .field("cached_plans", &self.plan_cache.len())
            .finish()
    }
}

impl WanVsr {
    /// Load `WanVSR` via a `WeightLoader` (supports `WeightLoader::manifest()`, synthetic loaders,
    /// and host byte maps — exact 834 tensors in 1 pinned `wan_shared` + 30 `blocks.{i}` groups).
    pub fn load(loader: &WeightLoader, config: &WanVsrConfig) -> Result<Self> {
        let engine = Engine::cpu(SmArch::Sm120);
        Self::load_on_engine(engine, loader, config, DType::F32)
    }

    /// Load `WanVSR` bound to a concrete [`Engine`] and working activation `act_dtype`.
    pub fn load_on_engine(
        engine: Arc<Engine>,
        loader: &WeightLoader,
        config: &WanVsrConfig,
        act_dtype: DType,
    ) -> Result<Self> {
        config.validate()?;
        let (shared_list, blocks_list) = derive_wan_manifest_from_author_forward(config)?;

        let mut all_shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut all_indices: BTreeMap<String, usize> = BTreeMap::new();
        let mut host_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let mut has_any_host = false;
        let mut t_counter = 0usize;

        let shared_reg = loader.pinned_group("wan_shared", |l| {
            let mut out = Vec::with_capacity(shared_list.len());
            for (key, shape) in &shared_list {
                let wt = l.tensor_dtype(key, shape.as_slice(), DType::Bf16)?;
                out.push((key.clone(), shape.clone(), wt));
            }
            Ok(out)
        })?;
        for (key, shape, wt) in shared_reg.iter() {
            all_shapes.insert(key.clone(), shape.clone());
            all_indices.insert(key.clone(), t_counter);
            t_counter += 1;
            if let Some(vals) = wt.host_f32() {
                has_any_host = true;
                host_map.insert(
                    key.clone(),
                    encode_f32_slice(&vals, act_dtype).map_err(map_author_err)?,
                );
            }
        }

        let blocks_reg = loader.streamed_blocks(
            config.num_layers,
            |i| format!("blocks.{i}"),
            |i, l| {
                let mut out = Vec::with_capacity(blocks_list[i].len());
                for (key, shape) in &blocks_list[i] {
                    let wt = l.tensor_dtype(key, shape.as_slice(), DType::Bf16)?;
                    out.push((key.clone(), shape.clone(), wt));
                }
                Ok(out)
            },
        )?;
        for i in 0..blocks_reg.len() {
            let blk_vec = blocks_reg.get(i).expect("registered block");
            for (key, shape, wt) in blk_vec {
                all_shapes.insert(key.clone(), shape.clone());
                all_indices.insert(key.clone(), t_counter);
                t_counter += 1;
                if let Some(vals) = wt.host_f32() {
                    has_any_host = true;
                    host_map.insert(
                        key.clone(),
                        encode_f32_slice(&vals, act_dtype).map_err(map_author_err)?,
                    );
                }
            }
        }

        let synth_seed = loader.synthetic_seed().unwrap_or(0);
        let store = if has_any_host {
            // Fill any omitted keys with synthetic deterministic values so partial test maps never panic.
            for (key, shape) in &all_shapes {
                if !host_map.contains_key(key) {
                    let idx = all_indices.get(key).copied().unwrap_or(0);
                    let vals = synthetic_wan_values(key, idx, shape.iter().product(), synth_seed);
                    host_map.insert(
                        key.clone(),
                        encode_f32_slice(&vals, act_dtype).map_err(map_author_err)?,
                    );
                }
            }
            WanBaseStore::Memory(host_map)
        } else {
            WanBaseStore::Synthetic {
                shapes: all_shapes.clone(),
                indices: all_indices,
                seed: synth_seed,
            }
        };

        Self::from_store(engine, config.clone(), all_shapes, store, act_dtype)
    }

    /// Load directly from a live TensorFS [`Checkpoint`] component (`"wan"`), streaming weights
    /// on demand with zero eager RAM copy and transparent `int8.convrot(256)` decoding.
    pub fn from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        act_dtype: DType,
    ) -> Result<Self> {
        let comp = checkpoint
            .component(component)
            .map_err(|e| Error::Weights(format!("checkpoint missing `{component}` component: {e}")))?;
        let config = WanVsrConfig::from_component(comp)?;
        let (shared_list, blocks_list) = derive_wan_manifest_from_author_forward(&config)?;

        let mut dtypes = BTreeMap::new();
        for t in &comp.tensors {
            let dt = match t.dtype {
                CozyDtype::F32 => DType::F32,
                CozyDtype::F16 => DType::Fp16,
                _ => DType::Bf16,
            };
            dtypes.insert(t.key.clone(), dt);
        }

        let mut shapes = BTreeMap::new();
        for (k, s) in shared_list
            .into_iter()
            .chain(blocks_list.into_iter().flatten())
        {
            if !dtypes.contains_key(&k) {
                return Err(Error::Weights(format!(
                    "WanVSR component `{component}` missing required tensor `{k}`"
                )));
            }
            shapes.insert(k, s);
        }

        let store = WanBaseStore::Checkpoint {
            checkpoint,
            component: component.to_owned(),
            dtypes,
        };
        Self::from_store(engine, config, shapes, store, act_dtype)
    }

    /// Construct a deterministic synthetic `WanVsr` instance for offline & parity testing.
    pub fn synthetic(
        engine: Arc<Engine>,
        config: &WanVsrConfig,
        seed: u64,
        act_dtype: DType,
    ) -> Result<Self> {
        config.validate()?;
        let (shared_list, blocks_list) = derive_wan_manifest_from_author_forward(config)?;
        let mut shapes = BTreeMap::new();
        let mut indices = BTreeMap::new();
        for (idx, (k, s)) in shared_list
            .into_iter()
            .chain(blocks_list.into_iter().flatten())
            .enumerate()
        {
            shapes.insert(k.clone(), s);
            indices.insert(k, idx);
        }
        Self::from_store(
            engine,
            config.clone(),
            shapes.clone(),
            WanBaseStore::Synthetic {
                shapes,
                indices,
                seed,
            },
            act_dtype,
        )
    }

    fn from_store(
        engine: Arc<Engine>,
        config: WanVsrConfig,
        shapes: BTreeMap<String, Vec<usize>>,
        store: WanBaseStore,
        act_dtype: DType,
    ) -> Result<Self> {
        let encoding = encoding_for_dtype(act_dtype)?;
        let mut resolver = MemoryWeightResolver::new();
        for (key, shape) in &shapes {
            // `lq_proj.norm{1,2}.weight` are `[C, 1, 1]` in the checkpoint manifest and 1D `[C]`
            // for `Net::rms_norm_weighted` on NHWC tokens (identical byte length).
            let res_shape = if key == "lq_proj.norm1.weight" {
                vec![config.lq_proj_hidden_dim1]
            } else if key == "lq_proj.norm2.weight" {
                vec![config.lq_proj_hidden_dim2]
            } else {
                shape.clone()
            };
            resolver
                .insert_shaped(WeightSlot::DEFAULT, key, res_shape, encoding)
                .map_err(map_author_err)?;
        }

        let source = Arc::new(WanWeightSource {
            store,
            target_dtype: act_dtype,
        });
        let use_macro_tiling = engine.is_cuda();
        let hw_budget = default_hw_budget(&engine, None);
        let mut body_backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs: use_macro_tiling,
                oom_limit_bytes: None,
            },
        );
        body_backend.bind_weight_source(Arc::clone(&source) as Arc<dyn WeightByteSource>);
        let mut aux_backend = CudaExecBackend::with_config(
            engine,
            LiveBackendConfig {
                enable_cuda_graphs: false,
                oom_limit_bytes: None,
            },
        );
        aux_backend.bind_weight_source(Arc::clone(&source) as Arc<dyn WeightByteSource>);

        Ok(Self {
            config,
            act_dtype,
            use_macro_tiling,
            hw_budget,
            resolver,
            source,
            body_backend,
            aux_backend,
            plan_cache: HashMap::new(),
            static_prompt: None,
            last_residency_modes: Vec::new(),
            last_step_downs: 0,
            plan_cache_hits: 0,
            plan_cache_misses: 0,
        })
    }

    /// Create a fresh host-RAM [`KvRingCache`] sized to `config.ring_keyframes`.
    pub fn new_ring(&self) -> Result<KvRingCache> {
        KvRingCache::new(self.config.ring_keyframes)
    }

    /// Build a [`MemoryWeightResolver`] for external SM120 / `cuda_bind` graph inspection.
    pub fn build_resolver(&self) -> MemoryWeightResolver {
        self.resolver.clone()
    }

    /// Override the [`HardwareBudget`] used by `compile_plan_for`.
    pub fn with_hw_budget(mut self, hw_budget: HardwareBudget) -> Self {
        self.hw_budget = hw_budget;
        self.plan_cache.clear();
        self
    }

    /// Configure a synthetic VRAM limit on the main transformer-body `CudaExecBackend` for
    /// deterministic OOM step-down tests.
    pub fn set_oom_limit_bytes(&mut self, limit: Option<u64>) {
        self.body_backend.config_mut().oom_limit_bytes = limit;
    }

    /// Release ephemeral arenas and cached prompt state without dropping loaded weight bindings.
    pub fn drain_ephemeral(&mut self) {
        self.body_backend.drain_and_release_ephemeral();
        self.aux_backend.drain_and_release_ephemeral();
    }

    /// Snapshot live transformer-body `CudaExecBackend` telemetry.
    pub fn backend_stats(&self) -> &LiveBackendStats {
        self.body_backend.stats()
    }

    #[inline]
    pub fn last_residency_modes(&self) -> &[ResidencyMode] {
        &self.last_residency_modes
    }

    #[inline]
    pub fn last_step_downs(&self) -> usize {
        self.last_step_downs
    }

    #[inline]
    pub fn cached_plan_count(&self) -> usize {
        self.plan_cache.len()
    }

    #[inline]
    pub fn plan_cache_hits(&self) -> u64 {
        self.plan_cache_hits
    }

    #[inline]
    pub fn plan_cache_misses(&self) -> u64 {
        self.plan_cache_misses
    }

    #[inline]
    pub fn act_dtype(&self) -> DType {
        self.act_dtype
    }

    fn run_cached_multi(
        &mut self,
        key: WanPlanKey,
        record_fn: impl FnOnce(&MemoryWeightResolver, DType) -> AuthorResult<OpGraph>,
        input_payloads: Vec<Vec<u8>>,
        allow_graph_capture: bool,
    ) -> std::result::Result<Vec<Vec<u8>>, WanRunErr> {
        let is_body = key.is_body();
        if self.plan_cache.contains_key(&key) {
            self.plan_cache_hits = self.plan_cache_hits.saturating_add(1);
        } else {
            self.plan_cache_misses = self.plan_cache_misses.saturating_add(1);
            let graph = record_fn(&self.resolver, self.act_dtype)
                .map_err(|e| WanRunErr::Other(map_author_err(e)))?;
            let backend = if is_body {
                &self.body_backend
            } else {
                &self.aux_backend
            };
            let ladder =
                compile_plan_for(&graph, backend, &self.hw_budget).map_err(|e| match e {
                    PlanError::InfeasibleFloor { .. } => WanRunErr::NeedPerBlock(map_plan_err(e)),
                    other => WanRunErr::Other(map_plan_err(other)),
                })?;
            self.plan_cache.insert(key.clone(), (graph, ladder));
        }

        let (graph, ladder) = self.plan_cache.get(&key).expect("plan just cached");
        if graph.inputs.len() != input_payloads.len() {
            return Err(WanRunErr::Other(Error::Config(format!(
                "WanVSR graph input count mismatch: expected {}, got {}",
                graph.inputs.len(),
                input_payloads.len()
            ))));
        }
        let mut inputs: BTreeMap<ValId, Vec<u8>> = BTreeMap::new();
        for (&val_id, bytes) in graph.inputs.iter().zip(input_payloads.into_iter()) {
            inputs.insert(val_id, bytes);
        }

        let backend = if is_body {
            &mut self.body_backend
        } else {
            &mut self.aux_backend
        };
        let (exec_out, receipt) = execute_plan_with_stepdown(
            backend,
            graph,
            ladder,
            &inputs,
            allow_graph_capture,
        )
        .map_err(|e| match e {
            ExecError::LadderExhausted { .. } | ExecError::OutOfMemory { .. } => {
                WanRunErr::NeedPerBlock(map_exec_err(e))
            }
            other => WanRunErr::Other(map_exec_err(other)),
        })?;

        self.last_residency_modes.push(receipt.winning_mode);
        self.last_step_downs = self.last_step_downs.saturating_add(receipt.step_downs);
        let mut outs = Vec::with_capacity(graph.outputs.len());
        for &out_id in &graph.outputs {
            let bytes = exec_out.outputs.get(&out_id).cloned().ok_or_else(|| {
                WanRunErr::Other(Error::Kernel(format!("WanVSR missing output {out_id}")))
            })?;
            outs.push(bytes);
        }
        Ok(outs)
    }

    fn ensure_static_prompt(&mut self, batch: usize) -> Result<StaticPromptCache> {
        if let Some(ref cached) = self.static_prompt
            && cached.batch == batch
            && cached.cross_kv.len() == self.config.num_layers
        {
            return Ok(cached.clone());
        }

        let cfg = self.config.clone();
        let dim = cfg.dim;
        let steps_f32 = wan_sinusoidal_timestep_f32(cfg.fixed_timestep, cfg.freq_dim);
        let steps_bytes = encode_f32_slice(&steps_f32, self.act_dtype).map_err(map_author_err)?;
        let prompt_bytes = self
            .source
            .load_weight_bytes(WeightSlot::DEFAULT, "prompt_embeds")
            .map_err(map_exec_err)?;

        let cond_outs = self
            .run_cached_multi(
                WanPlanKey::ConditionEmbedder,
                |res, dt| record_wan_condition_embedder_graph(&cfg, dt, res),
                vec![steps_bytes, prompt_bytes],
                false,
            )
            .map_err(WanRunErr::into_err)?;

        let temb_f32 = decode_f32_slice(&cond_outs[0], self.act_dtype).map_err(map_author_err)?;
        let proj_f32 = decode_f32_slice(&cond_outs[1], self.act_dtype).map_err(map_author_err)?;
        let text_1_bytes = &cond_outs[2];
        let text_b_bytes = if batch == 1 {
            text_1_bytes.clone()
        } else {
            let mut rep = Vec::with_capacity(text_1_bytes.len() * batch);
            for _ in 0..batch {
                rep.extend_from_slice(text_1_bytes);
            }
            rep
        };

        // Final output AdaLN `(out_shift, out_scale)` = `[temb, temb] + scale_shift_table`.
        let head_tbl = self.source.read_f32("scale_shift_table")?;
        let out_shift_f32: Vec<f32> = (0..dim).map(|d| temb_f32[d] + head_tbl[d]).collect();
        let out_scale_f32: Vec<f32> = (0..dim).map(|d| temb_f32[d] + head_tbl[dim + d]).collect();
        let out_shift_bytes =
            encode_f32_slice(&out_shift_f32, self.act_dtype).map_err(map_author_err)?;
        let out_scale_bytes =
            encode_f32_slice(&out_scale_f32, self.act_dtype).map_err(map_author_err)?;

        // Per-block static AdaLN mod6 and cross-attention `(ck, cv)`.
        let mut block_mod6_bytes = Vec::with_capacity(cfg.num_layers);
        let mut all_mod6_bytes = Vec::new();
        let mut cross_kv = Vec::with_capacity(cfg.num_layers);

        for i in 0..cfg.num_layers {
            let blk_tbl = self
                .source
                .read_f32(&format!("blocks.{i}.scale_shift_table"))?;
            let mod6_f32: Vec<f32> = proj_f32
                .iter()
                .zip(blk_tbl.iter())
                .map(|(&p, &t)| p + t)
                .collect();
            let mod6_b = encode_f32_slice(&mod6_f32, self.act_dtype).map_err(map_author_err)?;
            all_mod6_bytes.extend_from_slice(&mod6_b);
            block_mod6_bytes.push(mod6_b);

            let ckv = self
                .run_cached_multi(
                    WanPlanKey::BlockCrossKv {
                        block_idx: i,
                        batch,
                    },
                    |res, dt| record_wan_block_cross_kv_graph(&cfg, i, batch, dt, res),
                    vec![text_b_bytes.clone()],
                    false,
                )
                .map_err(WanRunErr::into_err)?;
            cross_kv.push((ckv[0].clone(), ckv[1].clone()));
        }

        let cache = StaticPromptCache {
            batch,
            out_shift_bytes,
            out_scale_bytes,
            block_mod6_bytes,
            all_mod6_bytes,
            cross_kv,
        };
        self.static_prompt = Some(cache.clone());
        Ok(cache)
    }

    /// Run one-step distilled `WanVSR` inference for a single keyframe:
    /// - `upsampled_nchw_f32`: 4× bilinearly upsampled RGB frame `[B, 3, H, W]` in `[-1, 1]`
    ///   (`H` and `W` positive multiples of `32`).
    /// - `noise_nchw_f32`: Gaussian noise `[B, in_channels, H/16, W/16]`.
    /// - `ring`: mutable 4-keyframe unrotated host-RAM [`KvRingCache`].
    ///
    /// Returns denoised keyframe latent `[B, out_channels, H/16, W/16]` in FP32.
    pub fn keyframe(
        &mut self,
        upsampled_nchw_f32: &[f32],
        upsampled_shape: [usize; 4],
        noise_nchw_f32: &[f32],
        noise_shape: [usize; 4],
        ring: &mut KvRingCache,
    ) -> Result<Vec<f32>> {
        let [batch, c_img, h_img, w_img] = upsampled_shape;
        let [bn, c_noise, lh, lw] = noise_shape;
        if batch == 0 || bn != batch {
            return Err(Error::Config(format!(
                "WanVsr::keyframe batch mismatch: upsampled={batch}, noise={bn}"
            )));
        }
        if c_img != 3 {
            return Err(Error::Config(format!(
                "WanVsr::keyframe upsampled must have 3 RGB channels, got {c_img}"
            )));
        }
        if c_noise != self.config.in_channels {
            return Err(Error::Config(format!(
                "WanVsr::keyframe noise channels {c_noise} != configured {}",
                self.config.in_channels
            )));
        }
        if upsampled_nchw_f32.len() != batch * c_img * h_img * w_img {
            return Err(Error::Config(format!(
                "WanVsr::keyframe upsampled len {} != shape {upsampled_shape:?}",
                upsampled_nchw_f32.len()
            )));
        }
        if noise_nchw_f32.len() != batch * c_noise * lh * lw {
            return Err(Error::Config(format!(
                "WanVsr::keyframe noise len {} != shape {noise_shape:?}",
                noise_nchw_f32.len()
            )));
        }
        if h_img == 0
            || w_img == 0
            || !h_img.is_multiple_of(WAN_LQ_UNSHUFFLE_FACTOR)
            || !w_img.is_multiple_of(WAN_LQ_UNSHUFFLE_FACTOR)
        {
            return Err(Error::Config(format!(
                "WanVsr::keyframe upsampled spatial size ({h_img}, {w_img}) must be positive multiples of {WAN_LQ_UNSHUFFLE_FACTOR}"
            )));
        }
        if lh != h_img / WAN_LQ_UNSHUFFLE_FACTOR || lw != w_img / WAN_LQ_UNSHUFFLE_FACTOR {
            return Err(Error::Config(format!(
                "WanVsr::keyframe noise spatial size ({lh}, {lw}) != upsampled/{WAN_LQ_UNSHUFFLE_FACTOR} ({}, {})",
                h_img / WAN_LQ_UNSHUFFLE_FACTOR,
                w_img / WAN_LQ_UNSHUFFLE_FACTOR
            )));
        }
        let [_, patch_h, patch_w] = self.config.patch_size;
        if !lh.is_multiple_of(patch_h) || !lw.is_multiple_of(patch_w) {
            return Err(Error::Config(format!(
                "WanVsr::keyframe latent spatial size ({lh}, {lw}) must be divisible by patch_size ({patch_h}, {patch_w})"
            )));
        }
        let ph = lh / patch_h;
        let pw = lw / patch_w;
        let seq_len = ph * pw;

        self.last_residency_modes.clear();
        self.last_step_downs = 0;

        let cfg = self.config.clone();
        let static_prompt = self.ensure_static_prompt(batch)?;

        // 1. Stem: `patch_embedding(noise)` + `lq_proj(upsampled)` -> `[B, ph*pw, dim]`.
        let noise_bytes =
            encode_f32_slice(noise_nchw_f32, self.act_dtype).map_err(map_author_err)?;
        let patched_nchw_bytes = self
            .run_cached_multi(
                WanPlanKey::PatchEmbedding { batch, lh, lw },
                |res, dt| record_wan_patch_embedding_graph(&cfg, batch, lh, lw, dt, res),
                vec![noise_bytes],
                false,
            )
            .map_err(WanRunErr::into_err)?;
        let patched_nchw_f32 =
            decode_f32_slice(&patched_nchw_bytes[0], self.act_dtype).map_err(map_author_err)?;
        let patched_tokens_f32 = nchw_to_bnd_f32(&patched_nchw_f32, batch, cfg.dim, seq_len);
        let patched_tokens_bytes =
            encode_f32_slice(&patched_tokens_f32, self.act_dtype).map_err(map_author_err)?;

        let unshuffled_f32 = pixel_unshuffle_2d_f32(
            upsampled_nchw_f32,
            batch,
            3,
            h_img,
            w_img,
            WAN_LQ_UNSHUFFLE_FACTOR,
        )?;
        let unshuffled_bytes =
            encode_f32_slice(&unshuffled_f32, self.act_dtype).map_err(map_author_err)?;
        let c1_bytes = self
            .run_cached_multi(
                WanPlanKey::LqConv1 { batch, lh, lw },
                |res, dt| record_wan_lq_conv1_graph(&cfg, batch, lh, lw, dt, res),
                vec![unshuffled_bytes],
                false,
            )
            .map_err(WanRunErr::into_err)?;
        let c1_f32 = decode_f32_slice(&c1_bytes[0], self.act_dtype).map_err(map_author_err)?;
        let c1_nhwc = nchw_to_bnd_f32(&c1_f32, batch, cfg.lq_proj_hidden_dim1, lh * lw);
        let n1_bytes = self
            .run_cached_multi(
                WanPlanKey::LqNorm1Silu {
                    batch,
                    hw: lh * lw,
                },
                |res, dt| record_wan_lq_norm1_silu_graph(&cfg, batch, lh * lw, dt, res),
                vec![encode_f32_slice(&c1_nhwc, self.act_dtype).map_err(map_author_err)?],
                false,
            )
            .map_err(WanRunErr::into_err)?;
        let n1_f32 = decode_f32_slice(&n1_bytes[0], self.act_dtype).map_err(map_author_err)?;
        let n1_nchw = bnd_to_nchw_f32(&n1_f32, batch, lh * lw, cfg.lq_proj_hidden_dim1);
        let c2_bytes = self
            .run_cached_multi(
                WanPlanKey::LqConv2 { batch, lh, lw },
                |res, dt| record_wan_lq_conv2_graph(&cfg, batch, lh, lw, dt, res),
                vec![encode_f32_slice(&n1_nchw, self.act_dtype).map_err(map_author_err)?],
                false,
            )
            .map_err(WanRunErr::into_err)?;
        let c2_f32 = decode_f32_slice(&c2_bytes[0], self.act_dtype).map_err(map_author_err)?;
        let c2_nhwc = nchw_to_bnd_f32(&c2_f32, batch, cfg.lq_proj_hidden_dim2, seq_len);
        let x_init_outs = self
            .run_cached_multi(
                WanPlanKey::LqNorm2Out { batch, seq_len },
                |res, dt| record_wan_lq_norm2_out_graph(&cfg, batch, seq_len, dt, res),
                vec![
                    encode_f32_slice(&c2_nhwc, self.act_dtype).map_err(map_author_err)?,
                    patched_tokens_bytes,
                ],
                false,
            )
            .map_err(WanRunErr::into_err)?;
        let x_bytes = x_init_outs[0].clone();

        // 2. Build 3D RoPE tables for current query keyframe and slot-ordered ring keyframes.
        let f = ring.count();
        let slots = ring.slots();
        let num_slots = slots.len();
        let write_slot = f % ring.context();
        let origin = f.saturating_sub(cfg.temporal_rope_training_frames.saturating_sub(1));
        let q_rel = f.checked_sub(origin).ok_or_else(|| {
            Error::Config(format!(
                "WanVsr::keyframe temporal RoPE underflow: frame={f} < origin={origin}"
            ))
        })?;
        let k_frames: Vec<usize> = slots
            .iter()
            .map(|&s| {
                s.checked_sub(origin).ok_or_else(|| {
                    Error::Config(format!(
                        "WanVsr::keyframe temporal RoPE underflow: slot={s} < origin={origin}"
                    ))
                })
            })
            .collect::<Result<Vec<usize>>>()?;
        let (q_cos_f32, q_sin_f32) = build_wan_rope_cos_sin(cfg.rope_spans, ph, pw, &[q_rel])?;
        let (k_cos_f32, k_sin_f32) = build_wan_rope_cos_sin(cfg.rope_spans, ph, pw, &k_frames)?;
        let q_cos_bytes = encode_f32_slice(&q_cos_f32, DType::F32).map_err(map_author_err)?;
        let q_sin_bytes = encode_f32_slice(&q_sin_f32, DType::F32).map_err(map_author_err)?;
        let k_cos_bytes = encode_f32_slice(&k_cos_f32, DType::F32).map_err(map_author_err)?;
        let k_sin_bytes = encode_f32_slice(&k_sin_f32, DType::F32).map_err(map_author_err)?;
        let ones_1d_bytes =
            encode_f32_slice(&vec![1.0_f32; cfg.dim], self.act_dtype).map_err(map_author_err)?;

        // 3. Execute transformer blocks + head: try ONE fused multi-block `OpGraph` (driving
        //    4-regime `FullResident` -> `PartialResidentPin` -> `StreamTail` OOM step-down!) when
        //    staged prior ring KV bytes stay within `FUSED_ALL_BLOCKS_MAX_RING_BYTES`, falling
        //    back cleanly to per-block `OpGraph` execution under tight VRAM or large 4K rings.
        let prior_slots: Vec<(usize, usize)> = slots
            .iter()
            .copied()
            .enumerate()
            .filter(|&(slot_idx, _)| slot_idx != write_slot)
            .collect();
        let est_ring_bytes = cfg
            .num_layers
            .saturating_mul(prior_slots.len())
            .saturating_mul(2)
            .saturating_mul(batch * seq_len * cfg.dim * self.act_dtype.byte_size());
        let try_fused = est_ring_bytes <= FUSED_ALL_BLOCKS_MAX_RING_BYTES;

        let use_macro = self.use_macro_tiling;
        let (proj_bytes, made_kv) = if try_fused {
            let mut payloads = vec![
                x_bytes.clone(),
                static_prompt.out_shift_bytes.clone(),
                static_prompt.out_scale_bytes.clone(),
                ones_1d_bytes.clone(),
                q_cos_bytes.clone(),
                q_sin_bytes.clone(),
                k_cos_bytes.clone(),
                k_sin_bytes.clone(),
                static_prompt.all_mod6_bytes.clone(),
            ];
            for block_idx in 0..cfg.num_layers {
                let (ref ck, ref cv) = static_prompt.cross_kv[block_idx];
                payloads.push(ck.clone());
                payloads.push(cv.clone());
                for &(_slot_idx, frame_idx) in &prior_slots {
                    let (pk, pv) = ring.kv(frame_idx, block_idx)?;
                    payloads.push(pk.to_vec());
                    payloads.push(pv.to_vec());
                }
            }
            match self.run_cached_multi(
                WanPlanKey::AllBlocksAndHead {
                    batch,
                    ph,
                    pw,
                    num_slots,
                    write_slot,
                },
                |res, dt| {
                    record_wan_all_blocks_and_head_graph(
                        &cfg, batch, ph, pw, num_slots, write_slot, dt, use_macro, res,
                    )
                },
                payloads,
                true,
            ) {
                Ok(mut outs) => {
                    let proj = outs.remove(0);
                    let mut kv = Vec::with_capacity(cfg.num_layers);
                    let mut it = outs.into_iter();
                    for _ in 0..cfg.num_layers {
                        let k = it.next().expect("k output");
                        let v = it.next().expect("v output");
                        kv.push((k, v));
                    }
                    (proj, kv)
                }
                Err(WanRunErr::NeedPerBlock(_)) => {
                    self.body_backend.drain_and_release_ephemeral();
                    self.run_per_block_and_head(
                        &cfg,
                        &static_prompt,
                        x_bytes,
                        &ones_1d_bytes,
                        &q_cos_bytes,
                        &q_sin_bytes,
                        &k_cos_bytes,
                        &k_sin_bytes,
                        &prior_slots,
                        ring,
                        batch,
                        ph,
                        pw,
                        num_slots,
                        write_slot,
                    )?
                }
                Err(err) => return Err(err.into_err()),
            }
        } else {
            self.run_per_block_and_head(
                &cfg,
                &static_prompt,
                x_bytes,
                &ones_1d_bytes,
                &q_cos_bytes,
                &q_sin_bytes,
                &k_cos_bytes,
                &k_sin_bytes,
                &prior_slots,
                ring,
                batch,
                ph,
                pw,
                num_slots,
                write_slot,
            )?
        };

        ring.keep(made_kv);

        // 4. Unpatchify velocity and apply one-step rectified flow denoising (`noise - velocity`).
        let proj_f32 = decode_f32_slice(&proj_bytes, self.act_dtype).map_err(map_author_err)?;
        Ok(unpatchify_and_denoise_f32(
            &proj_f32,
            noise_nchw_f32,
            batch,
            ph,
            pw,
            patch_h,
            patch_w,
            cfg.out_channels,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_per_block_and_head(
        &mut self,
        cfg: &WanVsrConfig,
        static_prompt: &StaticPromptCache,
        mut x_bytes: Vec<u8>,
        ones_1d_bytes: &[u8],
        q_cos_bytes: &[u8],
        q_sin_bytes: &[u8],
        k_cos_bytes: &[u8],
        k_sin_bytes: &[u8],
        prior_slots: &[(usize, usize)],
        ring: &KvRingCache,
        batch: usize,
        ph: usize,
        pw: usize,
        num_slots: usize,
        write_slot: usize,
    ) -> Result<(Vec<u8>, Vec<(Vec<u8>, Vec<u8>)>)> {
        let use_macro = self.use_macro_tiling;
        let mut made_kv = Vec::with_capacity(cfg.num_layers);
        for block_idx in 0..cfg.num_layers {
            let (ref ck, ref cv) = static_prompt.cross_kv[block_idx];
            let mut payloads = vec![
                x_bytes,
                static_prompt.block_mod6_bytes[block_idx].clone(),
                ck.clone(),
                cv.clone(),
                q_cos_bytes.to_vec(),
                q_sin_bytes.to_vec(),
                k_cos_bytes.to_vec(),
                k_sin_bytes.to_vec(),
                ones_1d_bytes.to_vec(),
            ];
            for &(_slot_idx, frame_idx) in prior_slots {
                let (pk, pv) = ring.kv(frame_idx, block_idx)?;
                payloads.push(pk.to_vec());
                payloads.push(pv.to_vec());
            }
            let mut outs = self
                .run_cached_multi(
                    WanPlanKey::Block {
                        block_idx,
                        batch,
                        ph,
                        pw,
                        num_slots,
                        write_slot,
                    },
                    |res, dt| {
                        record_wan_block_graph(
                            cfg, block_idx, batch, ph, pw, num_slots, write_slot, dt, use_macro,
                            res,
                        )
                    },
                    payloads,
                    true,
                )
                .map_err(WanRunErr::into_err)?;
            let v_cur = outs.pop().expect("v_cur");
            let k_cur = outs.pop().expect("k_cur");
            x_bytes = outs.pop().expect("x_next");
            made_kv.push((k_cur, v_cur));
        }

        let seq_len = ph * pw;
        let head_outs = self
            .run_cached_multi(
                WanPlanKey::Head { batch, seq_len },
                |res, dt| record_wan_head_graph(cfg, batch, seq_len, dt, res),
                vec![
                    x_bytes,
                    static_prompt.out_shift_bytes.clone(),
                    static_prompt.out_scale_bytes.clone(),
                    ones_1d_bytes.to_vec(),
                ],
                false,
            )
            .map_err(WanRunErr::into_err)?;
        Ok((head_outs[0].clone(), made_kv))
    }
}

enum WanRunErr {
    NeedPerBlock(Error),
    Other(Error),
}

impl WanRunErr {
    fn into_err(self) -> Error {
        match self {
            Self::NeedPerBlock(e) | Self::Other(e) => e,
        }
    }
}

pub(crate) fn encoding_for_dtype(dtype: DType) -> Result<WeightEncoding> {
    match dtype {
        DType::F32 => Ok(WeightEncoding::F32),
        DType::Fp16 => Ok(WeightEncoding::F16),
        DType::Bf16 => Ok(WeightEncoding::Bf16),
        other => Err(Error::Config(format!(
            "unsupported RelayVSR activation/weight dtype {other}"
        ))),
    }
}

pub(crate) fn default_hw_budget(engine: &Engine, vram_cap_bytes: Option<u64>) -> HardwareBudget {
    let usable_vram_bytes = engine
        .mem_info()
        .map(|(_, total)| total)
        .unwrap_or(DEFAULT_FALLBACK_VRAM_BYTES);
    HardwareBudget {
        usable_vram_bytes,
        vram_cap_bytes,
        pcie_h2d_gbps: 25.0,
        steps: 1,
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
        ExecError::LadderExhausted { last_error, .. } => Error::OutOfMemory(last_error),
        other => Error::Kernel(other.to_string()),
    }
}
