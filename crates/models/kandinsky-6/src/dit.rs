//! Kandinsky 6.0 Dual-Stream CrossDiT (`DiffusionTransformer3D` / `PiFlowDiffusionTransformer3D`),
//! authored directly on `strassen::author::Net` and executed through
//! `strassen::exec::CudaExecBackend` + `OomStepDownRunner` (`#![forbid(unsafe_code)]`).
//!
//! Preserves every upstream numerical parity detail from `kandinsky/core/components/dit.py`:
//! - Sinusoidal time embeddings (`cos` first, then `sin`, `max_period = 10000.0`) + MLP.
//! - Separate video & audio text branches (`num_text_blocks = 2` Lite / `4` Pro), exact erf GELU
//!   bias-free FFN (`FeedForward.net.{0.proj, 2}`).
//! - `FusedTransformerDecoderBlock` exact 5-stage ordering:
//!   1. Video Self-Attention
//!   2. Video -> Text Cross-Attention (DEFER residual add; save `vis_pre_ca` for A->V!)
//!   3. Audio Self-Attention + Audio -> Text Cross-Attention (save `aud_pre_ca` for V->A!)
//!   4. Bidirectional V<->A Cross-Modal Attention:
//!      - `va_modulation(t_v)` -> `[D_v, D_v, D_a]`, `av_modulation(t_a)` -> `[D_a, D_a, D_v]`
//!      - Deferred video text-CA residual added BEFORE `va_normalization`
//!      - `va_cross_attention(Q=vis_for_va, KV=aud_pre_ca, rope_q=vis_rope, rope_kv=aud_rope)`
//!      - `av_cross_attention(Q=aud_for_av, KV=vis_pre_ca, rope_q=aud_rope, rope_kv=vis_rope)`
//!      - Swapped gates (`cross_gates=True`): `vis += av_gate * vis_from_aud`, `aud += va_gate * aud_from_vis`
//!   5. Video & Audio FFN
//! - Video `OutLayer` unpatchify order `(B, T_p, H_p, W_p, out_visual_dim, pT, pH, pW)` -> `(B, T, H, W, C)`.
//! - Audio `OutLayerAudio` **double affine-free `LayerNorm`** (`norm(AdaLN(norm, aud, scale, shift))`).
//! - Optional PiFlow grid reshape (`n_grid = 10`): `[B, ..., n_grid * C]` -> `[B, n_grid, ..., C]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, RwLock};

use strassen::DType;
use strassen::adapter::LoraSet;
use strassen::author::{
    AuthorError, AuthorResult, Net, Value, WeightResolver, compile_plan_for, decode_f32_slice,
    encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, HardwareBudget,
    LiveBackendConfig, LiveBackendStats, OpGraph, PlanLadder, ResidencyMode, TensorDesc, ValId,
    WeightByteSource,
};
use strassen::weights::WeightManifest;
use tensorfs::store::Checkpoint;

use crate::config::Kandinsky6Config;
use crate::exec_support::{
    Kandinsky6WeightStore, adaln_modulate, broadcast_1d_to_bsd, default_hw_budget,
    execute_plan_with_stepdown, gate_residual, map_author_err, map_exec_err, map_plan_err,
};
use crate::{Kandinsky6Error, Result};

const LAYER_NORM_EPS: f32 = 1e-5;
const RMS_NORM_EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 10_000.0;

// ============================================================================
// Pure Host Math Helpers (Sinusoidal Time, Patchify, Unpatchify, PiFlow Grid)
// ============================================================================

/// Compute Kandinsky 6.0 sinusoidal timestep embedding (`cos` first, then `sin`, FP32):
/// `omega_k = exp(-ln(10000) * k / (dim / 2))`, output `[batch, dim]`.
pub fn sinusoidal_time_embedding_f32(times: &[f32], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let max_period_ln = 10_000.0_f64.ln();
    let freqs: Vec<f64> = (0..half)
        .map(|k| (-max_period_ln * (k as f64) / (half as f64)).exp())
        .collect();
    let mut out = Vec::with_capacity(times.len() * dim);
    for &t in times {
        let tf = f64::from(t);
        for &w in &freqs {
            out.push((tf * w).cos() as f32);
        }
        for &w in &freqs {
            out.push((tf * w).sin() as f32);
        }
    }
    out
}

/// Patchify `[B, T, H, W, C]` FP32 latents with `(pT, pH, pW)` into
/// `[B, (T/pT)*(H/pH)*(W/pW), pT*pH*pW*C]`, matching exact upstream `VisualEmbeddings` flatten
/// order `(pT, pH, pW, C)`.
pub fn patchify_visual_f32(
    src: &[f32],
    shape: [usize; 5],
    patch_size: [usize; 3],
) -> Result<(Vec<f32>, [usize; 3])> {
    let [b, t, h, w, c] = shape;
    let expected = b * t * h * w * c;
    if src.len() != expected {
        return Err(Kandinsky6Error::Config(format!(
            "patchify_visual_f32 input len ({}) != {shape:?} ({expected})",
            src.len()
        )));
    }
    let [pt, ph, pw] = patch_size;
    if pt == 0 || ph == 0 || pw == 0 || !t.is_multiple_of(pt) || !h.is_multiple_of(ph) || !w.is_multiple_of(pw) {
        return Err(Kandinsky6Error::Config(format!(
            "visual dims ({t}, {h}, {w}) must be divisible by patch_size ({pt}, {ph}, {pw})"
        )));
    }
    let (tp, hp, wp) = (t / pt, h / ph, w / pw);
    let patch_dim = pt * ph * pw * c;
    let mut dst = vec![0.0_f32; b * tp * hp * wp * patch_dim];
    for bi in 0..b {
        for ti in 0..tp {
            for hi in 0..hp {
                for wi in 0..wp {
                    let tok = ((bi * tp + ti) * hp + hi) * wp + wi;
                    let out = &mut dst[tok * patch_dim..(tok + 1) * patch_dim];
                    let mut p = 0;
                    for dt in 0..pt {
                        for dh in 0..ph {
                            for dw in 0..pw {
                                let ot = ti * pt + dt;
                                let oh = hi * ph + dh;
                                let ow = wi * pw + dw;
                                let base = (((bi * t + ot) * h + oh) * w + ow) * c;
                                out[p..p + c].copy_from_slice(&src[base..base + c]);
                                p += c;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((dst, [tp, hp, wp]))
}

/// Unpatchify `[B, T_p*H_p*W_p, out_visual_dim * pT * pH * pW]` FP32 output into
/// `[B, T, H, W, out_visual_dim]`, matching exact upstream `OutLayer` (`dit.py` L308-313):
/// `view(B, T_p, H_p, W_p, out_visual_dim, pT, pH, pW).permute(0, 1, 5, 2, 6, 3, 7, 4)`.
#[allow(clippy::too_many_arguments)]
pub fn unpatchify_visual_f32(
    proj_f32: &[f32],
    b: usize,
    t_patches: usize,
    h_patches: usize,
    w_patches: usize,
    out_visual_dim: usize,
    patch_size: [usize; 3],
) -> Vec<f32> {
    let [pt, ph, pw] = patch_size;
    let (out_t, out_h, out_w) = (t_patches * pt, h_patches * ph, w_patches * pw);
    let c = out_visual_dim;
    let patch_stride = c * pt * ph * pw;
    let mut unpatched = vec![0.0_f32; b * out_t * out_h * out_w * c];
    for bi in 0..b {
        for tp in 0..t_patches {
            for hp in 0..h_patches {
                for wp in 0..w_patches {
                    let tok = ((bi * t_patches + tp) * h_patches + hp) * w_patches + wp;
                    let src = &proj_f32[tok * patch_stride..(tok + 1) * patch_stride];
                    for ch in 0..c {
                        for dt in 0..pt {
                            for dh in 0..ph {
                                for dw in 0..pw {
                                    let s_idx = ((ch * pt + dt) * ph + dh) * pw + dw;
                                    let ot = tp * pt + dt;
                                    let oh = hp * ph + dh;
                                    let ow = wp * pw + dw;
                                    let d_idx =
                                        (((bi * out_t + ot) * out_h + oh) * out_w + ow) * c + ch;
                                    unpatched[d_idx] = src[s_idx];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    unpatched
}

/// Reshape `[B, ..., N * C]` FP32 tensor into PiFlow grid-first layout `[B, N, ..., C]`.
pub fn reshape_piflow_grid_first_f32(
    src: &[f32],
    shape: &[usize],
    n_grid: usize,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let last = *shape
        .last()
        .ok_or_else(|| Kandinsky6Error::Config("empty tensor shape".into()))?;
    if n_grid == 0 || !last.is_multiple_of(n_grid) {
        return Err(Kandinsky6Error::Config(format!(
            "PiFlow output last dim ({last}) not divisible by n_grid ({n_grid})"
        )));
    }
    let expected: usize = shape.iter().product();
    if src.len() != expected {
        return Err(Kandinsky6Error::Config(format!(
            "PiFlow input len ({}) != {shape:?} ({expected})",
            src.len()
        )));
    }
    let b = shape[0];
    let c = last / n_grid;
    let mid: usize = shape[1..shape.len() - 1].iter().product();
    let mut dst = vec![0.0_f32; src.len()];
    for bi in 0..b {
        for m in 0..mid {
            for g in 0..n_grid {
                let s_base = ((bi * mid + m) * n_grid + g) * c;
                let d_base = ((bi * n_grid + g) * mid + m) * c;
                dst[d_base..d_base + c].copy_from_slice(&src[s_base..s_base + c]);
            }
        }
    }
    let mut out_shape = Vec::with_capacity(shape.len() + 1);
    out_shape.push(b);
    out_shape.push(n_grid);
    out_shape.extend_from_slice(&shape[1..shape.len() - 1]);
    out_shape.push(c);
    Ok((dst, out_shape))
}

// ============================================================================
// Pure `strassen::author::Net` CrossDiT Mathematics (Zero Platform Plumbing)
// ============================================================================

fn net_text_embeddings<'p>(
    net: &Net<'p>,
    name: &str,
    x: Value<'p>,
    out_dim: usize,
) -> AuthorResult<Value<'p>> {
    let sub = net.sub(name);
    let h = sub.linear_bias("in_layer", x, out_dim)?;
    sub.layer_norm("norm", h, LAYER_NORM_EPS, true)
}

fn net_time_embeddings<'p>(
    net: &Net<'p>,
    name: &str,
    t_sin: Value<'p>,
    time_dim: usize,
) -> AuthorResult<Value<'p>> {
    let te = net.sub(name).sub("timestep_embedder");
    let h1 = te.silu(te.linear_bias("linear_1", t_sin, time_dim)?)?;
    te.linear_bias("linear_2", h1, time_dim)
}

fn net_modulation<'p>(
    net: &Net<'p>,
    name: &str,
    t_emb: Value<'p>,
    out_dim: usize,
) -> AuthorResult<Value<'p>> {
    let m = net.sub(name);
    let act = m.silu(t_emb)?;
    m.linear_bias("out_layer", act, out_dim)
}

fn net_split_mod<'p>(
    net: &Net<'p>,
    m: Value<'p>,
    sizes: &[usize],
) -> AuthorResult<Vec<Value<'p>>> {
    let mut out = Vec::with_capacity(sizes.len());
    let mut offset = 0usize;
    for &sz in sizes {
        out.push(net.slice(m, 1, offset, sz)?);
        offset += sz;
    }
    Ok(out)
}

/// Bias-free exact-erf GELU FeedForward (`feed_forward.net.{0.proj, 2}`).
fn net_ffn<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    dim: usize,
    ff_dim: usize,
) -> AuthorResult<Value<'p>> {
    let ff = net.sub("feed_forward").sub("net");
    let h = ff.gelu_erf(ff.sub("0").linear("proj", x, ff_dim)?)?;
    ff.linear("2", h, dim)
}

/// Multi-head self or cross attention with per-head Q/K RMSNorm and optional interleaved RoPE.
///
/// - When `rope_q` and `rope_kv` share the same sequence length (self-attention), emits the fused
///   `qk_norm_rope_named` D17 composite (`qk_norm_rope_bf16` on CUDA).
/// - When `rope_q` and `rope_kv` are distinct (cross-modal V<->A attention with `ca_rope`),
///   emits separate `rms_norm_weighted` + `rope` per branch so unequal `S_q != S_k` remains
///   strictly inside `cuda_bind.rs`'s `kernel_domain`.
/// - When neither branch uses RoPE (text cross-attention), emits `rms_norm_weighted` only.
#[allow(clippy::too_many_arguments)]
fn net_mha<'p>(
    net: &Net<'p>,
    name: &str,
    q_in: Value<'p>,
    kv_in: Value<'p>,
    q_dim: usize,
    head_dim: usize,
    rope_q: Option<(Value<'p>, Value<'p>)>,
    rope_kv: Option<(Value<'p>, Value<'p>)>,
) -> AuthorResult<Value<'p>> {
    let heads = q_dim / head_dim;
    let q_shape = net.shape(q_in)?;
    let kv_shape = net.shape(kv_in)?;
    let (b, sq, sk) = (q_shape[0], q_shape[1], kv_shape[1]);

    let attn = net.sub(name);
    let q_raw = attn.reshape(attn.linear_bias("to_query", q_in, q_dim)?, [b, sq, heads, head_dim])?;
    let k_raw = attn.reshape(attn.linear_bias("to_key", kv_in, q_dim)?, [b, sk, heads, head_dim])?;
    let v_raw = attn.reshape(attn.linear_bias("to_value", kv_in, q_dim)?, [b, sk, heads, head_dim])?;

    let (q, k) = match (rope_q, rope_kv) {
        (Some((cq, sq_r)), Some((ck, sk_r))) if cq == ck && sq_r == sk_r && sq == sk => {
            attn.qk_norm_rope_named(
                q_raw,
                k_raw,
                cq,
                sq_r,
                "query_norm",
                "key_norm",
                RMS_NORM_EPS,
                true,
            )?
        }
        (rq_opt, rk_opt) => {
            let mut qn = attn.rms_norm_weighted("query_norm", q_raw, RMS_NORM_EPS)?;
            if let Some((cq, sq_r)) = rq_opt {
                qn = attn.rope(qn, cq, sq_r, true, ROPE_THETA)?;
            }
            let mut kn = attn.rms_norm_weighted("key_norm", k_raw, RMS_NORM_EPS)?;
            if let Some((ck, sk_r)) = rk_opt {
                kn = attn.rope(kn, ck, sk_r, true, ROPE_THETA)?;
            }
            (qn, kn)
        }
    };

    let attended = attn.attention(
        q,
        k,
        v_raw,
        AttentionParams {
            heads,
            kv_heads: heads,
            head_dim,
            mask: AttentionMask::Dense,
            scale: None,
        },
    )?;
    let flat = attn.reshape(attended, [b, sq, q_dim])?;
    attn.linear_bias("out_layer", flat, q_dim)
}

#[allow(clippy::too_many_arguments)]
fn net_text_encoder_block<'p>(
    blk: &Net<'p>,
    x: Value<'p>,
    t_emb: Value<'p>,
    ones_d_f32: Value<'p>,
    rope: (Value<'p>, Value<'p>),
    dim: usize,
    ff_dim: usize,
    head_dim: usize,
) -> AuthorResult<Value<'p>> {
    let mods = net_modulation(blk, "text_modulation", t_emb, 6 * dim)?;
    let p = net_split_mod(blk, mods, &[dim; 6])?;

    let h_sa = adaln_modulate(blk, "attn_norm", x, p[0], p[1], ones_d_f32, LAYER_NORM_EPS)?;
    let o_sa = net_mha(blk, "attn", h_sa, h_sa, dim, head_dim, Some(rope), Some(rope))?;
    let x = gate_residual(blk, x, o_sa, p[2])?;

    let h_ff = adaln_modulate(blk, "ff_norm", x, p[3], p[4], ones_d_f32, LAYER_NORM_EPS)?;
    let o_ff = net_ffn(blk, h_ff, dim, ff_dim)?;
    gate_residual(blk, x, o_ff, p[5])
}

#[allow(clippy::too_many_arguments)]
fn net_fused_block<'p>(
    blk: &Net<'p>,
    cfg: &Kandinsky6Config,
    vis: Option<Value<'p>>,
    aud: Option<Value<'p>>,
    text_v: Option<Value<'p>>,
    text_a: Option<Value<'p>>,
    t_v: Option<Value<'p>>,
    t_a: Option<Value<'p>>,
    ones_dv_f32: Option<Value<'p>>,
    ones_da_f32: Option<Value<'p>>,
    vis_rope: Option<(Value<'p>, Value<'p>)>,
    aud_rope: Option<(Value<'p>, Value<'p>)>,
) -> AuthorResult<(Option<Value<'p>>, Option<Value<'p>>)> {
    let (dv, da) = (cfg.model_dim, cfg.model_dim_a);
    let (hdv, hda) = (cfg.head_dim(), cfg.head_dim_a());

    // 1 & 2. Video SA + Video -> Text CA (DEFER text-CA residual; capture `vis_pre_ca` for A->V!).
    let mut vis_cur = vis;
    let mut vis_saved: Option<(
        Value<'p>,
        Value<'p>,
        Value<'p>,
        Value<'p>,
        Value<'p>,
        Value<'p>,
    )> = None;
    if let (Some(v), Some(tv), Some(tm_v), Some(vr), Some(ones_v)) =
        (vis_cur, text_v, t_v, vis_rope, ones_dv_f32)
    {
        let vb = blk.sub("video_dec_block");
        let vp = net_split_mod(&vb, net_modulation(&vb, "visual_modulation", tm_v, 9 * dv)?, &[dv; 9])?;
        let h_sa = adaln_modulate(&vb, "sa_norm", v, vp[0], vp[1], ones_v, LAYER_NORM_EPS)?;
        let o_sa = net_mha(&vb, "self_attention", h_sa, h_sa, dv, hdv, Some(vr), Some(vr))?;
        let v_after_sa = gate_residual(&vb, v, o_sa, vp[2])?;

        let vis_pre_ca = adaln_modulate(&vb, "ca_norm", v_after_sa, vp[3], vp[4], ones_v, LAYER_NORM_EPS)?;
        let vis_out_t = net_mha(&vb, "cross_attention", vis_pre_ca, tv, dv, hdv, None, None)?;
        vis_cur = Some(v_after_sa);
        vis_saved = Some((vis_pre_ca, vis_out_t, vp[5], vp[6], vp[7], vp[8]));
    }

    // 3. Audio SA + Audio -> Text CA (capture `aud_pre_ca` for V->A!).
    let mut aud_cur = aud;
    let mut aud_ff_params: Option<(Value<'p>, Value<'p>, Value<'p>)> = None;
    if let (Some(a), Some(ta), Some(tm_a), Some(ar), Some(ones_a)) =
        (aud_cur, text_a, t_a, aud_rope, ones_da_f32)
    {
        let ab = blk.sub("audio_dec_block");
        let ap = net_split_mod(&ab, net_modulation(&ab, "visual_modulation", tm_a, 9 * da)?, &[da; 9])?;
        let h_sa = adaln_modulate(&ab, "sa_norm", a, ap[0], ap[1], ones_a, LAYER_NORM_EPS)?;
        let o_sa = net_mha(&ab, "self_attention", h_sa, h_sa, da, hda, Some(ar), Some(ar))?;
        let a_after_sa = gate_residual(&ab, a, o_sa, ap[2])?;

        let aud_pre_ca = adaln_modulate(&ab, "ca_norm", a_after_sa, ap[3], ap[4], ones_a, LAYER_NORM_EPS)?;
        let aud_out_t = net_mha(&ab, "cross_attention", aud_pre_ca, ta, da, hda, None, None)?;
        let mut a_state = gate_residual(&ab, a_after_sa, aud_out_t, ap[5])?;

        // 4. Bidirectional V <-> A Cross-Modal Attention when both streams are active.
        if let (
            Some(v_sa),
            Some((vis_pre_ca, vis_out_t, gate_v, _, _, _)),
            Some(tm_v),
            Some(vr),
            Some(ones_v),
        ) = (vis_cur, vis_saved, t_v, vis_rope, ones_dv_f32)
        {
            let (t_va_mod, t_av_mod) = if cfg.fix_modulation {
                (tm_v, tm_a)
            } else {
                (tm_a, tm_v)
            };
            let va_raw = net_modulation(blk, "va_modulation", t_va_mod, cfg.va_modulation_out_dim())?;
            let av_raw = net_modulation(blk, "av_modulation", t_av_mod, cfg.av_modulation_out_dim())?;
            let va_p = if cfg.cross_gates {
                net_split_mod(blk, va_raw, &[dv, dv, da])?
            } else {
                net_split_mod(blk, va_raw, &[dv; 3])?
            };
            let av_p = if cfg.cross_gates {
                net_split_mod(blk, av_raw, &[da, da, dv])?
            } else {
                net_split_mod(blk, av_raw, &[da; 3])?
            };

            // Add deferred video text-CA residual BEFORE `va_normalization`!
            let v_before_va = gate_residual(blk, v_sa, vis_out_t, gate_v)?;
            let vis_for_va = adaln_modulate(blk, "va_norm", v_before_va, va_p[0], va_p[1], ones_v, LAYER_NORM_EPS)?;
            let aud_for_av = adaln_modulate(blk, "av_norm", a_state, av_p[0], av_p[1], ones_a, LAYER_NORM_EPS)?;

            let (rq_v, rk_a) = if cfg.ca_rope {
                (Some(vr), Some(ar))
            } else {
                (None, None)
            };
            let vis_from_aud =
                net_mha(blk, "va_cross_attention", vis_for_va, aud_pre_ca, dv, hdv, rq_v, rk_a)?;
            let aud_from_vis =
                net_mha(blk, "av_cross_attention", aud_for_av, vis_pre_ca, da, hda, rk_a, rq_v)?;

            // Swapped gates when `cross_gates == true`: `av_p[2]` (D_v) gates video; `va_p[2]` (D_a) gates audio.
            let (v_gate, a_gate) = if cfg.cross_gates {
                (av_p[2], va_p[2])
            } else {
                (va_p[2], av_p[2])
            };
            vis_cur = Some(gate_residual(blk, v_before_va, vis_from_aud, v_gate)?);
            a_state = gate_residual(blk, a_state, aud_from_vis, a_gate)?;
        }

        aud_cur = Some(a_state);
        aud_ff_params = Some((ap[6], ap[7], ap[8]));
    } else if let (Some(v_sa), Some((_, vis_out_t, gate_v, _, _, _))) = (vis_cur, vis_saved) {
        // Video-only (T2V): apply deferred text-CA residual.
        vis_cur = Some(gate_residual(blk, v_sa, vis_out_t, gate_v)?);
    }

    // 5. Video & Audio FFN.
    if let (Some(v), Some((_, _, _, ff_shift, ff_scale, ff_gate)), Some(ones_v)) =
        (vis_cur, vis_saved, ones_dv_f32)
    {
        let vb = blk.sub("video_dec_block");
        let h_ff = adaln_modulate(&vb, "ff_norm", v, ff_shift, ff_scale, ones_v, LAYER_NORM_EPS)?;
        let o_ff = net_ffn(&vb, h_ff, dv, cfg.ff_dim)?;
        vis_cur = Some(gate_residual(&vb, v, o_ff, ff_gate)?);
    }
    if let (Some(a), Some((ff_shift, ff_scale, ff_gate)), Some(ones_a)) =
        (aud_cur, aud_ff_params, ones_da_f32)
    {
        let ab = blk.sub("audio_dec_block");
        let h_ff = adaln_modulate(&ab, "ff_norm", a, ff_shift, ff_scale, ones_a, LAYER_NORM_EPS)?;
        let o_ff = net_ffn(&ab, h_ff, da, cfg.ff_dim_a)?;
        aud_cur = Some(gate_residual(&ab, a, o_ff, ff_gate)?);
    }

    Ok((vis_cur, aud_cur))
}

/// Pure `Net` forward for step-invariant Qwen2.5-VL + CLIP text projection:
/// returns `[video_text, video_pooled, audio_text, audio_pooled]`.
pub fn kandinsky6_text_proj_forward<'p>(
    net: &Net<'p>,
    cfg: &Kandinsky6Config,
    qwen_embeds: Value<'p>,
    clip_pooled: Value<'p>,
) -> AuthorResult<Vec<Value<'p>>> {
    let vt = net_text_embeddings(net, "video_text_embeddings", qwen_embeds, cfg.model_dim)?;
    let vp = net_text_embeddings(net, "video_pooled_text_embeddings", clip_pooled, cfg.time_dim)?;
    let at = net_text_embeddings(net, "audio_text_embeddings", qwen_embeds, cfg.model_dim_a)?;
    let ap = net_text_embeddings(net, "audio_pooled_text_embeddings", clip_pooled, cfg.time_dim_a)?;
    Ok(vec![vt, vp, at, ap])
}

/// Record [`kandinsky6_text_proj_forward`] into an immutable [`OpGraph`].
pub fn record_kandinsky6_text_proj_graph(
    cfg: &Kandinsky6Config,
    batch: usize,
    text_len: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [
        ("qwen_embeds", TensorDesc::contiguous(vec![batch, text_len, cfg.in_text_dim], dtype)),
        ("clip_pooled", TensorDesc::contiguous(vec![batch, cfg.in_text_dim2], dtype)),
    ];
    Net::record_multi(&descs, resolver, |net, ins| {
        kandinsky6_text_proj_forward(net, cfg, ins[0], ins[1])
    })
}

/// Pure `Net` forward for one Kandinsky 6.0 CrossDiT denoising step.
///
/// Supports all three stream configurations:
/// - Video + Audio (`vis_patched = Some`, `aud_in = Some`) -> returns `[vis_proj_out, aud_out]`
/// - Video-only T2V (`vis_patched = Some`, `aud_in = None`) -> returns `[vis_proj_out]`
/// - Audio-only (`vis_patched = None`, `aud_in = Some`) -> returns `[aud_out]`
///
/// `token_type_runs` encodes optional `visual_token_type_embeddings` spans `[(row_idx, num_tokens)]`
/// referencing `token_type_rows` (`[1, model_dim]` per distinct row) so I2AV/FLF2AV tail
/// conditioning runs with ~7 KB host inputs instead of full `[B, v_tokens, D]` H2D buffers.
#[allow(clippy::too_many_arguments)]
pub fn kandinsky6_step_forward<'p>(
    net: &Net<'p>,
    cfg: &Kandinsky6Config,
    vis_patched: Option<Value<'p>>,
    aud_in: Option<Value<'p>>,
    video_text_proj: Option<Value<'p>>,
    video_pooled_proj: Option<Value<'p>>,
    audio_text_proj: Option<Value<'p>>,
    audio_pooled_proj: Option<Value<'p>>,
    t_sin_v: Option<Value<'p>>,
    t_sin_a: Option<Value<'p>>,
    ones_dv_f32: Option<Value<'p>>,
    ones_da_f32: Option<Value<'p>>,
    vis_rope: Option<(Value<'p>, Value<'p>)>,
    aud_rope: Option<(Value<'p>, Value<'p>)>,
    text_rope_v: Option<(Value<'p>, Value<'p>)>,
    text_rope_a: Option<(Value<'p>, Value<'p>)>,
    token_type_runs: &[(usize, usize)],
    token_type_rows: &[Value<'p>],
) -> AuthorResult<Vec<Value<'p>>> {
    if vis_patched.is_none() && aud_in.is_none() {
        return Err(AuthorError::InvalidOp {
            op: "kandinsky6_step_forward".to_owned(),
            detail: "requires at least one of vis_patched or aud_in".to_owned(),
        });
    }

    // 1. Pinned time embeddings + text encoder blocks + patch/audio input embeddings.
    let (v_te, v_tm) = if let (Some(ts_v), Some(vp), Some(vt), Some(tr_v), Some(ones_v)) =
        (t_sin_v, video_pooled_proj, video_text_proj, text_rope_v, ones_dv_f32)
    {
        let tm = net.add(net_time_embeddings(net, "video_time_embeddings", ts_v, cfg.time_dim)?, vp)?;
        let mut te = vt;
        for i in 0..cfg.num_text_blocks {
            let blk = net.sub("video_text_transformer_blocks").sub(i.to_string());
            te = net_text_encoder_block(&blk, te, tm, ones_v, tr_v, cfg.model_dim, cfg.ff_dim, cfg.head_dim())?;
        }
        (Some(te), Some(tm))
    } else {
        (None, None)
    };

    let (a_te, a_tm) = if let (Some(ts_a), Some(ap), Some(at), Some(tr_a), Some(ones_a)) =
        (t_sin_a, audio_pooled_proj, audio_text_proj, text_rope_a, ones_da_f32)
    {
        let tm = net.add(net_time_embeddings(net, "audio_time_embeddings", ts_a, cfg.time_dim_a)?, ap)?;
        let mut te = at;
        for i in 0..cfg.num_text_blocks {
            let blk = net.sub("audio_text_transformer_blocks").sub(i.to_string());
            te = net_text_encoder_block(&blk, te, tm, ones_a, tr_a, cfg.model_dim_a, cfg.ff_dim_a, cfg.head_dim_a())?;
        }
        (Some(te), Some(tm))
    } else {
        (None, None)
    };

    let mut vis = if let Some(vp) = vis_patched {
        let b = net.shape(vp)?[0];
        let mut emb = net.sub("visual_embeddings").linear_bias("in_layer", vp, cfg.model_dim)?;
        if !token_type_runs.is_empty() {
            let mut parts = Vec::with_capacity(token_type_runs.len());
            for &(slot_idx, count) in token_type_runs {
                if count == 0 {
                    continue;
                }
                let row = token_type_rows[slot_idx];
                parts.push(broadcast_1d_to_bsd(net, row, b, count)?);
            }
            if !parts.is_empty() {
                let type_bias = if parts.len() == 1 {
                    parts[0]
                } else {
                    net.concat(&parts, 1)?
                };
                emb = net.add(emb, type_bias)?;
            }
        }
        Some(emb)
    } else {
        None
    };

    let mut aud = if let Some(xa) = aud_in {
        Some(net_text_embeddings(net, "audio_embeddings", xa, cfg.model_dim_a)?)
    } else {
        None
    };

    // 2. Streamed `visual_transformer_blocks.{0..num_visual_blocks-1}` (32 Lite / 60 Pro).
    for idx in 0..cfg.num_visual_blocks {
        let (next_v, next_a) = net.block(idx, "visual_transformer_blocks", |blk| {
            net_fused_block(
                blk,
                cfg,
                vis,
                aud,
                v_te,
                a_te,
                v_tm,
                a_tm,
                ones_dv_f32,
                ones_da_f32,
                vis_rope,
                aud_rope,
            )
        })?;
        vis = next_v;
        aud = next_a;
    }

    // 3. Output heads (`OutLayerVideo` & double affine-free LayerNorm `OutLayerAudio`).
    let mut outputs = Vec::with_capacity(2);
    if let (Some(v), Some(tm_v), Some(ones_v)) = (vis, v_tm, ones_dv_f32) {
        let ol = net.sub("out_layer");
        let p = net_split_mod(&ol, net_modulation(&ol, "modulation", tm_v, 2 * cfg.model_dim)?, &[cfg.model_dim; 2])?;
        let h = adaln_modulate(&ol, "norm", v, p[0], p[1], ones_v, LAYER_NORM_EPS)?;
        outputs.push(ol.linear_bias("out_layer", h, cfg.visual_patch_out_dim())?);
    }
    if let (Some(a), Some(tm_a), Some(ones_a)) = (aud, a_tm, ones_da_f32) {
        let ao = net.sub("audio_out_layer");
        let p = net_split_mod(&ao, net_modulation(&ao, "modulation", tm_a, 2 * cfg.model_dim_a)?, &[cfg.model_dim_a; 2])?;
        // 1st norm + AdaLN modulation
        let h1 = adaln_modulate(&ao, "norm_1", a, p[0], p[1], ones_a, LAYER_NORM_EPS)?;
        // 2nd affine-free LayerNorm (mandatory for upstream parity!)
        let h2 = ao.layer_norm("norm_2", h1, LAYER_NORM_EPS, false)?;
        outputs.push(ao.linear_bias("out_layer", h2, cfg.out_audio_dim)?);
    }

    Ok(outputs)
}

/// Geometry key describing one recorded CrossDiT step graph (`record_kandinsky6_step_graph`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Kandinsky6StepGeometry {
    pub batch: usize,
    pub v_tokens: usize,
    pub a_tokens: usize,
    pub text_len: usize,
    /// Run-length encoded `(slot_idx, token_count)` spans for `visual_token_type_embeddings`.
    pub token_type_runs: Vec<(usize, usize)>,
    pub num_type_rows: usize,
    pub dtype: DType,
}

/// Record [`kandinsky6_step_forward`] into an immutable [`OpGraph`].
pub fn record_kandinsky6_step_graph(
    cfg: &Kandinsky6Config,
    geom: &Kandinsky6StepGeometry,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let has_v = geom.v_tokens > 0;
    let has_a = geom.a_tokens > 0;
    if !has_v && !has_a {
        return Err(AuthorError::InvalidOp {
            op: "record_kandinsky6_step_graph".to_owned(),
            detail: "v_tokens and a_tokens cannot both be 0".to_owned(),
        });
    }
    let (b, s_txt, dt) = (geom.batch, geom.text_len, geom.dtype);
    let mut descs: Vec<(&str, TensorDesc)> = Vec::new();
    if has_v {
        descs.push(("vis_patched", TensorDesc::contiguous(vec![b, geom.v_tokens, cfg.visual_patch_in_dim()], dt)));
        descs.push(("video_text_proj", TensorDesc::contiguous(vec![b, s_txt, cfg.model_dim], dt)));
        descs.push(("video_pooled_proj", TensorDesc::contiguous(vec![b, cfg.time_dim], dt)));
        descs.push(("t_sin_v", TensorDesc::contiguous(vec![b, cfg.model_dim], dt)));
        descs.push(("ones_dv_f32", TensorDesc::contiguous(vec![b, cfg.model_dim], DType::F32)));
        descs.push(("vis_cos", TensorDesc::contiguous(vec![geom.v_tokens, cfg.head_dim() / 2], DType::F32)));
        descs.push(("vis_sin", TensorDesc::contiguous(vec![geom.v_tokens, cfg.head_dim() / 2], DType::F32)));
        descs.push(("text_cos_v", TensorDesc::contiguous(vec![s_txt, cfg.head_dim() / 2], DType::F32)));
        descs.push(("text_sin_v", TensorDesc::contiguous(vec![s_txt, cfg.head_dim() / 2], DType::F32)));
        for _ in 0..geom.num_type_rows {
            descs.push(("token_type_row", TensorDesc::contiguous(vec![1, cfg.model_dim], dt)));
        }
    }
    if has_a {
        descs.push(("aud_in", TensorDesc::contiguous(vec![b, geom.a_tokens, cfg.in_audio_dim], dt)));
        descs.push(("audio_text_proj", TensorDesc::contiguous(vec![b, s_txt, cfg.model_dim_a], dt)));
        descs.push(("audio_pooled_proj", TensorDesc::contiguous(vec![b, cfg.time_dim_a], dt)));
        descs.push(("t_sin_a", TensorDesc::contiguous(vec![b, cfg.model_dim_a], dt)));
        descs.push(("ones_da_f32", TensorDesc::contiguous(vec![b, cfg.model_dim_a], DType::F32)));
        descs.push(("aud_cos", TensorDesc::contiguous(vec![geom.a_tokens, cfg.head_dim_a() / 2], DType::F32)));
        descs.push(("aud_sin", TensorDesc::contiguous(vec![geom.a_tokens, cfg.head_dim_a() / 2], DType::F32)));
        descs.push(("text_cos_a", TensorDesc::contiguous(vec![s_txt, cfg.head_dim_a() / 2], DType::F32)));
        descs.push(("text_sin_a", TensorDesc::contiguous(vec![s_txt, cfg.head_dim_a() / 2], DType::F32)));
    }

    let runs = geom.token_type_runs.clone();
    let num_type_rows = geom.num_type_rows;
    Net::record_multi(&descs, resolver, |net, ins| {
        let mut cursor = 0usize;
        let (vis_p, v_tp, v_pp, ts_v, ones_v, vr, tr_v, type_rows) = if has_v {
            let vp = ins[cursor];
            let vtp = ins[cursor + 1];
            let vpp = ins[cursor + 2];
            let tsv = ins[cursor + 3];
            let ov = ins[cursor + 4];
            let vr_p = (ins[cursor + 5], ins[cursor + 6]);
            let tr_p = (ins[cursor + 7], ins[cursor + 8]);
            cursor += 9;
            let trs = &ins[cursor..cursor + num_type_rows];
            cursor += num_type_rows;
            (Some(vp), Some(vtp), Some(vpp), Some(tsv), Some(ov), Some(vr_p), Some(tr_p), trs)
        } else {
            (None, None, None, None, None, None, None, &[][..])
        };

        let (aud_i, a_tp, a_pp, ts_a, ones_a, ar, tr_a) = if has_a {
            let ai = ins[cursor];
            let atp = ins[cursor + 1];
            let app = ins[cursor + 2];
            let tsa = ins[cursor + 3];
            let oa = ins[cursor + 4];
            let ar_p = (ins[cursor + 5], ins[cursor + 6]);
            let tr_p = (ins[cursor + 7], ins[cursor + 8]);
            (Some(ai), Some(atp), Some(app), Some(tsa), Some(oa), Some(ar_p), Some(tr_p))
        } else {
            (None, None, None, None, None, None, None)
        };

        kandinsky6_step_forward(
            net,
            cfg,
            vis_p,
            aud_i,
            v_tp,
            v_pp,
            a_tp,
            a_pp,
            ts_v,
            ts_a,
            ones_v,
            ones_a,
            vr,
            ar,
            tr_v,
            tr_a,
            &runs,
            type_rows,
        )
    })
}

// ============================================================================
// Runtime Types & `Kandinsky6Dit` (`CudaExecBackend` + `OomStepDownRunner`)
// ============================================================================

/// Immutable projected Qwen2.5-VL + CLIP embeddings cached across all denoising steps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectedTextCache {
    pub video_text: Vec<u8>,
    pub video_pooled: Vec<u8>,
    pub audio_text: Vec<u8>,
    pub audio_pooled: Vec<u8>,
    pub batch: usize,
    pub text_len: usize,
    pub dtype: DType,
}

/// Output of one [`Kandinsky6Dit::forward_step_f32`] call (FP32 for sampler precision).
///
/// - Base SFT (`piflow_n_grid == None`):
///   - `video`: `[B, T, H, W, out_visual_dim]`
///   - `audio`: `[B, A, out_audio_dim]`
/// - PiFlow Distill (`piflow_n_grid == Some(N)`):
///   - `video`: `[B, N, T, H, W, base_out_visual_dim]`
///   - `audio`: `[B, N, A, base_out_audio_dim]`
#[derive(Debug, Clone)]
pub struct Kandinsky6DitOutput {
    pub video: Option<Vec<f32>>,
    pub video_shape: Option<Vec<usize>>,
    pub audio: Option<Vec<f32>>,
    pub audio_shape: Option<Vec<usize>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BudgetKey {
    usable_vram_bytes: u64,
    vram_cap_bytes: Option<u64>,
    steps: usize,
}

impl From<&HardwareBudget> for BudgetKey {
    fn from(b: &HardwareBudget) -> Self {
        Self {
            usable_vram_bytes: b.usable_vram_bytes,
            vram_cap_bytes: b.vram_cap_bytes,
            steps: b.steps,
        }
    }
}

/// Complete Kandinsky 6.0 `DiffusionTransformer3D` CrossDiT backed by `strassen::author::Net` +
/// `CudaExecBackend` + `OomStepDownRunner`.
///
/// Field drop order invariant: `backend` drops BEFORE `engine`.
pub struct Kandinsky6Dit {
    config: Kandinsky6Config,
    store: Arc<Kandinsky6WeightStore>,
    backend: CudaExecBackend,
    manifest: WeightManifest,
    text_plan_cache: HashMap<(usize, usize, DType, BudgetKey), (OpGraph, PlanLadder)>,
    step_plan_cache: HashMap<(Kandinsky6StepGeometry, BudgetKey), (OpGraph, PlanLadder)>,
    hw_budget: HardwareBudget,
    use_graphs: bool,
    loras: Arc<RwLock<Arc<LoraSet>>>,
    last_residency_modes: Vec<ResidencyMode>,
    last_step_downs: usize,
    plan_cache_hits: u64,
    plan_cache_misses: u64,
    // Declared LAST so `Engine` outlives `CudaExecBackend` on Drop.
    engine: Arc<Engine>,
}

impl Kandinsky6Dit {
    /// Construct from a live TensorFS checkpoint (`"transformer"` component).
    pub fn from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        loras: Arc<RwLock<Arc<LoraSet>>>,
        use_graphs: bool,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let comp = checkpoint
            .component(component)
            .map_err(|e| Kandinsky6Error::Config(format!("checkpoint missing `{component}`: {e}")))?;
        let config = Kandinsky6Config::from_component(comp)?;
        let store = Arc::new(Kandinsky6WeightStore::from_checkpoint(
            checkpoint,
            component,
            DType::Bf16,
            Arc::clone(&loras),
        )?);
        Self::from_weight_store(engine, config, store, loras, use_graphs, hw_budget)
    }

    /// Construct deterministic synthetic weights for testing & offline benchmarks.
    pub fn synthetic(
        engine: Arc<Engine>,
        config: Kandinsky6Config,
        seed: u64,
        activation_dtype: DType,
        loras: Arc<RwLock<Arc<LoraSet>>>,
        use_graphs: bool,
    ) -> Result<Self> {
        config.validate()?;
        let expected = config.expected_tensors();
        let store = Arc::new(Kandinsky6WeightStore::synthetic(
            &expected,
            seed,
            activation_dtype,
            Arc::clone(&loras),
        )?);
        let hw_budget = default_hw_budget(&engine, None, None, config.variant.default_steps());
        Self::from_weight_store(engine, config, store, loras, use_graphs, hw_budget)
    }

    /// Construct from an existing [`Kandinsky6WeightStore`].
    pub fn from_weight_store(
        engine: Arc<Engine>,
        config: Kandinsky6Config,
        store: Arc<Kandinsky6WeightStore>,
        loras: Arc<RwLock<Arc<LoraSet>>>,
        use_graphs: bool,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        config.validate()?;
        let manifest =
            Kandinsky6WeightStore::build_manifest(&config.expected_tensors(), store.target_dtype())?;
        let mut backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs: use_graphs,
                oom_limit_bytes: None,
            },
        );
        let src: Arc<dyn WeightByteSource> = store.clone();
        backend.bind_weight_source(src);
        Ok(Self {
            config,
            store,
            backend,
            manifest,
            text_plan_cache: HashMap::new(),
            step_plan_cache: HashMap::new(),
            hw_budget,
            use_graphs,
            loras,
            last_residency_modes: Vec::new(),
            last_step_downs: 0,
            plan_cache_hits: 0,
            plan_cache_misses: 0,
            engine,
        })
    }

    #[inline]
    pub fn config(&self) -> &Kandinsky6Config {
        &self.config
    }

    #[inline]
    pub fn manifest(&self) -> &WeightManifest {
        &self.manifest
    }

    #[inline]
    pub fn activation_dtype(&self) -> DType {
        self.store.target_dtype()
    }

    #[inline]
    pub fn weight_store(&self) -> &Arc<Kandinsky6WeightStore> {
        &self.store
    }

    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    #[inline]
    pub fn backend(&self) -> &CudaExecBackend {
        &self.backend
    }

    #[inline]
    pub fn backend_mut(&mut self) -> &mut CudaExecBackend {
        &mut self.backend
    }

    #[inline]
    pub fn backend_stats(&self) -> &LiveBackendStats {
        self.backend.stats()
    }

    #[inline]
    pub fn hw_budget(&self) -> &HardwareBudget {
        &self.hw_budget
    }

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.hw_budget = hw_budget;
    }

    /// Hot-swap active LoRA/DoRA adapters without reloading base checkpoint files; drains cached
    /// device weight slabs so the next step reloads fused weights cleanly.
    pub fn set_loras(&mut self, set: Arc<LoraSet>) -> Result<()> {
        self.engine.sync_compute()?;
        *self.loras.write().unwrap_or_else(|e| e.into_inner()) = set;
        self.backend.drain_and_release_ephemeral();
        Ok(())
    }

    pub fn set_cancel_token(&self, token: Arc<AtomicBool>) {
        self.store.set_cancel_token(token);
    }

    /// Release ephemeral arenas, weight caches, and captured graphs on `CudaExecBackend`.
    pub fn drain_ephemeral(&mut self) {
        self.backend.drain_and_release_ephemeral();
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
    pub fn plan_cache_hits(&self) -> u64 {
        self.plan_cache_hits
    }

    #[inline]
    pub fn plan_cache_misses(&self) -> u64 {
        self.plan_cache_misses
    }

    /// Project time-independent Qwen2.5-VL `[B, S_txt, in_text_dim]` and CLIP `[B, in_text_dim2]`
    /// FP32 embeddings once per generation into an immutable [`ProjectedTextCache`].
    pub fn project_text_f32(
        &mut self,
        qwen_f32: &[f32],
        batch: usize,
        text_len: usize,
        clip_f32: &[f32],
    ) -> Result<ProjectedTextCache> {
        let dt = self.activation_dtype();
        let q_bytes = encode_f32_slice(qwen_f32, dt).map_err(map_author_err)?;
        let c_bytes = encode_f32_slice(clip_f32, dt).map_err(map_author_err)?;
        self.project_text_bytes(&q_bytes, batch, text_len, &c_bytes)
    }

    /// Project pre-encoded (`activation_dtype`) Qwen2.5-VL & CLIP embeddings into an immutable
    /// [`ProjectedTextCache`].
    pub fn project_text_bytes(
        &mut self,
        qwen_bytes: &[u8],
        batch: usize,
        text_len: usize,
        clip_bytes: &[u8],
    ) -> Result<ProjectedTextCache> {
        let dt = self.activation_dtype();
        let key = (batch, text_len, dt, BudgetKey::from(&self.hw_budget));
        if !self.text_plan_cache.contains_key(&key) {
            let graph = record_kandinsky6_text_proj_graph(
                &self.config,
                batch,
                text_len,
                dt,
                self.store.as_ref(),
            )
            .map_err(map_author_err)?;
            let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)
                .map_err(map_plan_err)?;
            self.text_plan_cache.insert(key.clone(), (graph, ladder));
        }
        let (graph, ladder) = self.text_plan_cache.get(&key).expect("cached text plan");
        let mut inputs = BTreeMap::<ValId, Vec<u8>>::new();
        inputs.insert(graph.inputs[0], qwen_bytes.to_vec());
        inputs.insert(graph.inputs[1], clip_bytes.to_vec());
        let (out, _receipt) = execute_plan_with_stepdown(&mut self.backend, graph, ladder, &inputs, false)
            .map_err(map_exec_err)?;
        Ok(ProjectedTextCache {
            video_text: out.outputs.get(&graph.outputs[0]).cloned().unwrap_or_default(),
            video_pooled: out.outputs.get(&graph.outputs[1]).cloned().unwrap_or_default(),
            audio_text: out.outputs.get(&graph.outputs[2]).cloned().unwrap_or_default(),
            audio_pooled: out.outputs.get(&graph.outputs[3]).cloned().unwrap_or_default(),
            batch,
            text_len,
            dtype: dt,
        })
    }

    /// Execute one Kandinsky 6.0 CrossDiT denoising step on FP32 host inputs, returning FP32
    /// unpatchified (and optional PiFlow grid-first reshaped) outputs.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_f32(
        &mut self,
        x_video: Option<(&[f32], [usize; 5])>,
        x_audio: Option<(&[f32], [usize; 3])>,
        projected_text: &ProjectedTextCache,
        time_video: &[f32],
        time_audio: &[f32],
        vis_rope: Option<(&[f32], &[f32])>,
        aud_rope: Option<(&[f32], &[f32])>,
        text_rope_v: Option<(&[f32], &[f32])>,
        text_rope_a: Option<(&[f32], &[f32])>,
        visual_token_type_ids: Option<&[usize]>,
    ) -> Result<Kandinsky6DitOutput> {
        if x_video.is_none() && x_audio.is_none() {
            return Err(Kandinsky6Error::Config(
                "Kandinsky6Dit::forward_step_f32 requires at least one of x_video or x_audio"
                    .into(),
            ));
        }

        let dt = self.activation_dtype();
        let batch = projected_text.batch;
        let text_len = projected_text.text_len;

        // Patchify visual input and run-length encode optional `visual_token_type_ids`.
        let (vis_patched_bytes, vis_grid, v_tokens, token_type_runs, type_row_bytes) =
            if let Some((v_f32, v_shape)) = x_video {
                if v_shape[0] != batch {
                    return Err(Kandinsky6Error::Config(format!(
                        "x_video batch ({}) != projected_text batch ({batch})",
                        v_shape[0]
                    )));
                }
                let (patched, grid) = patchify_visual_f32(v_f32, v_shape, self.config.patch_size)?;
                let [tp, hp, wp] = grid;
                let vt = tp * hp * wp;
                let p_bytes = encode_f32_slice(&patched, dt).map_err(map_author_err)?;

                let (runs, row_bytes) = if let Some(type_ids) = visual_token_type_ids
                    && self.config.visual_token_type_num_embeddings > 0
                {
                    if type_ids.len() != tp {
                        return Err(Kandinsky6Error::Config(format!(
                            "visual_token_type_ids len ({}) != T_patches ({tp})",
                            type_ids.len()
                        )));
                    }
                    let tbl = self
                        .store
                        .read_weight_f32("visual_token_type_embeddings.weight")?;
                    let d = self.config.model_dim;
                    let spatial = hp * wp;
                    let max_row = self.config.visual_token_type_num_embeddings - 1;
                    let mut distinct_rows: Vec<usize> = Vec::new();
                    let mut rle: Vec<(usize, usize)> = Vec::new();
                    for &raw_id in type_ids {
                        let row_id = raw_id.min(max_row);
                        let slot_idx = match distinct_rows.iter().position(|&r| r == row_id) {
                            Some(pos) => pos,
                            None => {
                                distinct_rows.push(row_id);
                                distinct_rows.len() - 1
                            }
                        };
                        if let Some(last) = rle.last_mut()
                            && last.0 == slot_idx
                        {
                            last.1 += spatial;
                        } else {
                            rle.push((slot_idx, spatial));
                        }
                    }
                    let mut r_bytes = Vec::with_capacity(distinct_rows.len());
                    for row_id in distinct_rows {
                        let slice = &tbl[row_id * d..(row_id + 1) * d];
                        r_bytes.push(encode_f32_slice(slice, dt).map_err(map_author_err)?);
                    }
                    (rle, r_bytes)
                } else {
                    (Vec::new(), Vec::new())
                };
                (Some(p_bytes), Some(grid), vt, runs, row_bytes)
            } else {
                (None, None, 0, Vec::new(), Vec::new())
            };

        let (aud_bytes, a_tokens) = if let Some((a_f32, a_shape)) = x_audio {
            if a_shape[0] != batch {
                return Err(Kandinsky6Error::Config(format!(
                    "x_audio batch ({}) != projected_text batch ({batch})",
                    a_shape[0]
                )));
            }
            (Some(encode_f32_slice(a_f32, dt).map_err(map_author_err)?), a_shape[1])
        } else {
            (None, 0)
        };

        let geom = Kandinsky6StepGeometry {
            batch,
            v_tokens,
            a_tokens,
            text_len,
            token_type_runs,
            num_type_rows: type_row_bytes.len(),
            dtype: dt,
        };
        let cache_key = (geom.clone(), BudgetKey::from(&self.hw_budget));
        if self.step_plan_cache.contains_key(&cache_key) {
            self.plan_cache_hits = self.plan_cache_hits.saturating_add(1);
        } else {
            self.plan_cache_misses = self.plan_cache_misses.saturating_add(1);
            let graph = record_kandinsky6_step_graph(&self.config, &geom, self.store.as_ref())
                .map_err(map_author_err)?;
            let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)
                .map_err(map_plan_err)?;
            self.step_plan_cache.insert(cache_key.clone(), (graph, ladder));
        }

        let (graph, ladder) = self.step_plan_cache.get(&cache_key).expect("cached step plan");
        let mut inputs = BTreeMap::<ValId, Vec<u8>>::new();
        let mut cursor = 0usize;

        if let Some(vp_bytes) = vis_patched_bytes {
            let (vc, vs) = vis_rope.ok_or_else(|| {
                Kandinsky6Error::Config("x_video requires vis_rope (cos, sin)".into())
            })?;
            let (trc, trs) = text_rope_v.ok_or_else(|| {
                Kandinsky6Error::Config("x_video requires text_rope_v (cos, sin)".into())
            })?;
            let ts_v = sinusoidal_time_embedding_f32(time_video, self.config.model_dim);
            let ones_v = vec![1.0_f32; batch * self.config.model_dim];

            inputs.insert(graph.inputs[cursor], vp_bytes);
            inputs.insert(graph.inputs[cursor + 1], projected_text.video_text.clone());
            inputs.insert(graph.inputs[cursor + 2], projected_text.video_pooled.clone());
            inputs.insert(
                graph.inputs[cursor + 3],
                encode_f32_slice(&ts_v, dt).map_err(map_author_err)?,
            );
            inputs.insert(
                graph.inputs[cursor + 4],
                encode_f32_slice(&ones_v, DType::F32).map_err(map_author_err)?,
            );
            inputs.insert(
                graph.inputs[cursor + 5],
                encode_f32_slice(vc, DType::F32).map_err(map_author_err)?,
            );
            inputs.insert(
                graph.inputs[cursor + 6],
                encode_f32_slice(vs, DType::F32).map_err(map_author_err)?,
            );
            inputs.insert(
                graph.inputs[cursor + 7],
                encode_f32_slice(trc, DType::F32).map_err(map_author_err)?,
            );
            inputs.insert(
                graph.inputs[cursor + 8],
                encode_f32_slice(trs, DType::F32).map_err(map_author_err)?,
            );
            cursor += 9;
            for r_bytes in type_row_bytes {
                inputs.insert(graph.inputs[cursor], r_bytes);
                cursor += 1;
            }
        }

        if let Some(ab) = aud_bytes {
            let (ac, as_) = aud_rope.ok_or_else(|| {
                Kandinsky6Error::Config("x_audio requires aud_rope (cos, sin)".into())
            })?;
            let (trc, trs) = text_rope_a.ok_or_else(|| {
                Kandinsky6Error::Config("x_audio requires text_rope_a (cos, sin)".into())
            })?;
            let ts_a = sinusoidal_time_embedding_f32(time_audio, self.config.model_dim_a);
            let ones_a = vec![1.0_f32; batch * self.config.model_dim_a];

            inputs.insert(graph.inputs[cursor], ab);
            inputs.insert(graph.inputs[cursor + 1], projected_text.audio_text.clone());
            inputs.insert(graph.inputs[cursor + 2], projected_text.audio_pooled.clone());
            inputs.insert(
                graph.inputs[cursor + 3],
                encode_f32_slice(&ts_a, dt).map_err(map_author_err)?,
            );
            inputs.insert(
                graph.inputs[cursor + 4],
                encode_f32_slice(&ones_a, DType::F32).map_err(map_author_err)?,
            );
            inputs.insert(
                graph.inputs[cursor + 5],
                encode_f32_slice(ac, DType::F32).map_err(map_author_err)?,
            );
            inputs.insert(
                graph.inputs[cursor + 6],
                encode_f32_slice(as_, DType::F32).map_err(map_author_err)?,
            );
            inputs.insert(
                graph.inputs[cursor + 7],
                encode_f32_slice(trc, DType::F32).map_err(map_author_err)?,
            );
            inputs.insert(
                graph.inputs[cursor + 8],
                encode_f32_slice(trs, DType::F32).map_err(map_author_err)?,
            );
        }

        let (exec_out, receipt) = execute_plan_with_stepdown(
            &mut self.backend,
            graph,
            ladder,
            &inputs,
            self.use_graphs,
        )
        .map_err(map_exec_err)?;
        self.last_residency_modes.push(receipt.winning_mode);
        self.last_step_downs = self.last_step_downs.saturating_add(receipt.step_downs);

        let mut out_idx = 0usize;
        let (video, video_shape) = if let Some([tp, hp, wp]) = vis_grid {
            let raw_bytes = exec_out
                .outputs
                .get(&graph.outputs[out_idx])
                .ok_or_else(|| Kandinsky6Error::Config("missing video output tensor".into()))?;
            out_idx += 1;
            let proj_f32 = decode_f32_slice(raw_bytes, dt).map_err(map_author_err)?;
            let unpatched = unpatchify_visual_f32(
                &proj_f32,
                batch,
                tp,
                hp,
                wp,
                self.config.out_visual_dim,
                self.config.patch_size,
            );
            let [pt, ph, pw] = self.config.patch_size;
            let raw_shape = vec![
                batch,
                tp * pt,
                hp * ph,
                wp * pw,
                self.config.out_visual_dim,
            ];
            if let Some(n_grid) = self.config.piflow_n_grid {
                let (reshaped, sh) = reshape_piflow_grid_first_f32(&unpatched, &raw_shape, n_grid)?;
                (Some(reshaped), Some(sh))
            } else {
                (Some(unpatched), Some(raw_shape))
            }
        } else {
            (None, None)
        };

        let (audio, audio_shape) = if a_tokens > 0 {
            let raw_bytes = exec_out
                .outputs
                .get(&graph.outputs[out_idx])
                .ok_or_else(|| Kandinsky6Error::Config("missing audio output tensor".into()))?;
            let aud_f32 = decode_f32_slice(raw_bytes, dt).map_err(map_author_err)?;
            let raw_shape = vec![batch, a_tokens, self.config.out_audio_dim];
            if let Some(n_grid) = self.config.piflow_n_grid {
                let (reshaped, sh) = reshape_piflow_grid_first_f32(&aud_f32, &raw_shape, n_grid)?;
                (Some(reshaped), Some(sh))
            } else {
                (Some(aud_f32), Some(raw_shape))
            }
        } else {
            (None, None)
        };

        Ok(Kandinsky6DitOutput {
            video,
            video_shape,
            audio,
            audio_shape,
        })
    }
}
