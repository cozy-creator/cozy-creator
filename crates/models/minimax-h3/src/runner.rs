//! Unified MiniMax-H3 joint audio-video DiT forward pass, hoisted AdaLN precompute,
//! Sol block-sparse INT8 attention, fused `#5260` `modulate_linear` INT8 FFN, shared-fingerprint
//! dynamic PDD-8 heads + canonical `Request::sample_streams` multi-stream Euler updates, and
//! runtime-owned Ulysses Sequence Parallelism on pure `#[entrypoint]` + `Request<'r>` + `Ops<'g>`
//! (ZERO `HostAuthorSession`, ZERO `RunCtx`, ZERO manual `req.advance` loops).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::adapter::{AttentionBackend, AttentionPolicy, has_outlier_key_gain};
use strassen::author::{
    BiasMode, CheckpointWeightStore, ProbeWeightResolver, derive_manifest_from_graphs,
};
use strassen::exec::WeightEncoding;
use strassen::exec::ulysses::UlyssesRankConfig;
use strassen::manifest::WeightManifest;
use strassen::prelude::*;

use crate::pdd::{AdalnPrunedHostTables, AdalnTableLayout, PddOutputHeads};
use crate::ref2va::{H3CondOptConfig, Ref2VaPackedPlan};
pub use crate::video_io::canonical_f32_bits;
use crate::video_io::UlyssesRowShardPlan;
use crate::{
    H3_AUDIO_TAG, H3_TEXT_TAG, H3_VIDEO_TAG, H3DualSchedule, MinimaxH3Config, MinimaxH3Error,
    MinimaxH3Modulation, Result, build_h3_rope_tables, timestep_sinusoidal_f32,
};

#[inline]
fn invalid_op(op: &str, err: impl std::fmt::Display) -> AuthorError {
    AuthorError::InvalidOp {
        op: op.to_owned(),
        detail: err.to_string(),
    }
}

/// Data-ward Euler step scale `(1 - sigma_next / sigma) * (1 - t)`, safely returning `0.0`
/// for clean fixed modalities (`sigma <= 0.0`, e.g. Regenerate-2K silent audio).
#[inline]
pub fn euler_dt(sigma: f32, sigma_next: f32, t: f32) -> f32 {
    if sigma <= 0.0 {
        0.0
    } else {
        (1.0 - sigma_next / sigma) * (1.0 - t)
    }
}

/// One contiguous rank-local token segment carrying a uniform `(t_slot, modality_tag)` AdaLN row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3PackedSegment {
    pub start: usize,
    pub len: usize,
    pub t_slot: usize,
    pub tag: u8,
}

/// Inspect `transformer_blocks.{i}.attn.norm_k.weight` via [`CheckpointWeightStore::read_f32`]
/// to flag outlier-key blocks (canonically H3 blocks `45, 48, 49`) for exact dense attention.
pub fn detect_outlier_key_blocks(
    store: &CheckpointWeightStore,
    slot: &str,
    num_layers: usize,
) -> Vec<bool> {
    (0..num_layers)
        .map(|i| {
            let key = format!("transformer_blocks.{i}.attn.norm_k.weight");
            store
                .read_f32(slot, &key)
                .ok()
                .is_some_and(|vals| has_outlier_key_gain(&vals))
        })
        .collect()
}

#[inline]
fn cast_if_needed<'g>(ops: &Ops<'g>, v: Value<'g>, target: DType) -> AuthorResult<Value<'g>> {
    if ops.dtype(v)? != target {
        ops.cast(v, target)
    } else {
        Ok(v)
    }
}

/// Apply `ops.linear` / `ops.linear_bias` casting `x` to match the stored dense weight dtype
/// when a checkpoint stores boundary projections (`proj_in`, `proj_out`, `audio_proj_*`,
/// `pdd_proj_out.*`) in strict `F32` while internal blocks run in `BF16`.
pub fn linear_auto_cast<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    out_features: usize,
    bias_mode: BiasMode,
) -> AuthorResult<Value<'g>> {
    let x_dt = ops.dtype(x)?;
    let w_dt = match ops.weight_encoding(&format!("{name}.weight"))? {
        WeightEncoding::F32 => DType::F32,
        WeightEncoding::Bf16 => DType::Bf16,
        WeightEncoding::F16 => DType::Fp16,
        _ => x_dt,
    };
    let x_in = if x_dt != w_dt {
        ops.cast(x, w_dt)?
    } else {
        x
    };
    match bias_mode {
        BiasMode::None => ops.linear(name, x_in, out_features),
        BiasMode::Required => ops.linear_bias(name, x_in, out_features),
        BiasMode::Optional => ops.linear_opt_bias(name, x_in, out_features),
    }
}

/// Apply a dynamic FP32 step head `(w [out_dim, H], b [out_dim])` via `cuBLASLt` `ops.bmm_nt` +
/// `ops.expand` + `ops.add`, keeping the 50-block DiT `GraphFingerprint` 100% invariant across
/// PDD-8 / PDD-6 steps (0 pinned-weight evictions and 100% CUDA Graphlet cache hit!).
pub fn dynamic_linear_f32<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    w_f32: Value<'g>,
    b_f32: Value<'g>,
) -> AuthorResult<Value<'g>> {
    let x_f32 = cast_if_needed(ops, x, DType::F32)?;
    let mm = ops.bmm_nt(x_f32, w_f32)?;
    let sh = ops.shape(mm)?;
    let b_exp = ops.expand(b_f32, &sh)?;
    ops.add(mm, b_exp)
}

/// Pure stateless `Ops<'g>` forward pass for MiniMax-H3's `context_embedder` + 2-layer
/// `token_refiner` (`[text_tokens, text_dim] -> [text_tokens, hidden_size]`).
pub fn forward_h3_token_refiner<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    text_embeds: Value<'g>,
) -> AuthorResult<Value<'g>> {
    let seq = ops.shape(text_embeds)?[0];
    let h = cfg.hidden_size as usize;
    let inner = cfg.attn_inner_dim() as usize;
    let heads = cfg.num_attention_heads as usize;
    let hd = cfg.attention_head_dim as usize;
    let ff = cfg.ffn_dim as usize;

    let mut x = ops.linear_bias("context_embedder", text_embeds, h)?;
    let refiner = ops.sub("token_refiner");
    for r_idx in 0..cfg.num_refiner_layers {
        let rb = refiner.sub(format!("refiner_blocks.{r_idx}"));
        let ra = rb.sub("attn");
        let n1 = rb.rms_norm_weighted("norm1", x, cfg.norm_eps)?;
        let q = ra.rms_norm_weighted(
            "norm_q",
            rb.reshape(ra.linear("to_q", n1, inner)?, [1, seq, heads, hd])?,
            cfg.qk_norm_eps,
        )?;
        let k = ra.rms_norm_weighted(
            "norm_k",
            rb.reshape(ra.linear("to_k", n1, inner)?, [1, seq, heads, hd])?,
            cfg.qk_norm_eps,
        )?;
        let v = rb.reshape(ra.linear("to_v", n1, inner)?, [1, seq, heads, hd])?;
        let sdpa = rb.reshape(
            ra.attention(q, &[(k, v)], &Attn::new(heads, heads, hd))?,
            [seq, inner],
        )?;
        let o = ra.linear("to_out.0", sdpa, h)?;
        let h1 = rb.add(x, o)?;
        let n2 = rb.rms_norm_weighted("norm2", h1, cfg.norm_eps)?;
        let ff0 = rb.sub("ff.net").linear("0.proj", n2, 2 * ff)?;
        let ff_act = if rb.dtype(ff0)? == DType::Bf16 {
            rb.swiglu_packed(ff0, false)?
        } else {
            let up = rb.slice(ff0, 1, 0, ff)?;
            let gate = rb.slice(ff0, 1, ff, ff)?;
            rb.silu_mul(gate, up)?
        };
        let ff_out = rb.sub("ff.net").linear("2", ff_act, h)?;
        x = rb.add(h1, ff_out)?;
    }
    refiner.rms_norm_weighted("final_norm", x, cfg.final_norm_eps)
}

/// Pure stateless `Ops<'g>` forward pass for hoisted `time_embedder` + `norm_out.linear`
/// (`[U, freq_dim] -> (temb_silu [U, te_dim], norm_out_raw [U, 2 * hidden_size])`).
pub fn forward_h3_adaln_time_embed<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    sinusoid: Value<'g>,
) -> AuthorResult<(Value<'g>, Value<'g>)> {
    let te = ops.sub("time_embedder");
    let h1 = ops.silu(te.linear_bias("linear_1", sinusoid, cfg.time_embed_hidden_dim as usize)?)?;
    let temb_silu = ops.silu(te.linear_bias("linear_2", h1, cfg.time_embed_dim as usize)?)?;
    let norm_out_raw = ops
        .sub("norm_out")
        .linear_bias("linear", temb_silu, 2 * cfg.hidden_size as usize)?;
    Ok((temb_silu, norm_out_raw))
}

/// Pure stateless `Ops<'g>` forward pass for one hoisted block's `adaln_proj.linear`
/// (`[U, te_dim] -> [U, adaln_out]`), invoked once pre-step-0 on `Full` modulation checkpoints.
pub fn forward_h3_adaln_block_proj<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    blk_idx: usize,
    temb_silu: Value<'g>,
) -> AuthorResult<Value<'g>> {
    ops.sub(format!("transformer_blocks.{blk_idx}.adaln_proj"))
        .linear_bias("linear", temb_silu, cfg.adaln_out_dim() as usize)
}

/// Per-step execution policy for the shared 50-block MiniMax-H3 DiT stack.
///
/// Crucially, all dense steps (`step_idx < dense_first_steps`) produce the EXACT same `OpGraph`
/// and `GraphFingerprint`, and all sparse steps (`step_idx >= dense_first_steps`) produce ONE
/// shared `OpGraph` and `GraphFingerprint` -> zero pinned weight eviction across all steps!
#[derive(Debug, Clone)]
pub struct H3DitBlockSpec {
    pub segments: Vec<H3PackedSegment>,
    pub step_idx: usize,
    pub total_steps: usize,
    pub global_seq_len: usize,
    pub protected_prefix: usize,
    pub attn_policy: AttentionPolicy,
    pub outlier_key_blocks: Vec<bool>,
    pub sequence_parallel: bool,
    /// Number of row stripes for FFN (`ff.net.0.proj -> swiglu_linear("2")`).
    /// `1` on unconstrained GPUs (`32 GiB` RTX 5090 / `24 GiB` 5s); `4` on tight VRAM caps
    /// (`<= 10 GiB`, e.g. `--gpu-memory-limit 6GiB`) and `24 GiB` 15s (`seq_len = 109k`) to
    /// shrink peak FFN arena by 4× (`-1.91 GiB` on 5s, `-5.65 GiB` on 15s) bit-identically!
    pub ff_stripes: usize,
    /// When `true`, `norm1.weight` / `norm2.weight` have been pre-folded into `adaln_step`
    /// (`sc_eff = norm_w * (1 + sc) - 1`), unlocking unweighted `Norm::rms(NormWeight::None)` +
    /// Strassen Pass B (`fused_mod_quant`) + Pass E (`segmented_broadcast` + `exec_segmented_gate_residual`)
    /// with ZERO BF16 `n1`/`n2` HBM writes and ZERO `slice`/`concat` copies across all 50 blocks!
    pub fold_norm_weights: bool,
}

impl H3DitBlockSpec {
    fn block_attention_approx(&self, blk_idx: usize) -> Approx {
        self.block_attention_approx_with_sink_q(blk_idx, None)
    }

    fn block_attention_approx_with_sink_q(&self, blk_idx: usize, sink_q: Option<usize>) -> Approx {
        let has_outlier = self
            .outlier_key_blocks
            .get(blk_idx)
            .copied()
            .unwrap_or(false);
        if crate::h3_block_is_exact_layer(blk_idx, has_outlier, &self.attn_policy) {
            return Approx::Exact;
        }
        let is_dense_layer = self.attn_policy.dense_layers.contains(&blk_idx)
            || (self.attn_policy.backend.is_sparse() && blk_idx <= 1);
        let in_sparse_window = self.step_idx >= self.attn_policy.dense_first_steps
            && self.step_idx + self.attn_policy.dense_last_steps < self.total_steps;
        let use_sol = self.attn_policy.backend.is_sparse()
            && !is_dense_layer
            && in_sparse_window
            && self.global_seq_len >= self.attn_policy.min_seq_len
            && self.protected_prefix < self.global_seq_len;

        if use_sol {
            match sink_q {
                Some(sq) => Approx::sol_block_sparse_asymmetric(
                    sq,
                    self.protected_prefix,
                    self.attn_policy.tau,
                ),
                None => Approx::sol_block_sparse(self.protected_prefix, self.attn_policy.tau),
            }
        } else if matches!(self.attn_policy.backend, AttentionBackend::Int8Mma)
            || matches!(
                self.attn_policy.dense_step_backend,
                AttentionBackend::Int8Mma
            )
        {
            Approx::Int8Dense
        } else {
            Approx::Exact
        }
    }
}

/// Per-block KV cache execution mode for [`forward_h3_single_dit_block`].
#[derive(Clone, Copy)]
pub(crate) enum H3BlockKvMode<'g> {
    /// Standard full-sequence attention over `[0..s_r)`.
    None,
    /// Full-sequence attention returning post-RoPE `(K_U, V_U)` sliced at `[u_start..u_start+u_len)`.
    Capture { u_start: usize, u_len: usize },
    /// Live-sequence attention over `[P | TV]`, splicing cached post-RoPE `(k_u, v_u)` between
    /// protected prefix `P` (`[0..p_len)`) and target video `TV` (`[p_len..s_r)`).
    Reuse {
        p_len: usize,
        k_u: Value<'g>,
        v_u: Value<'g>,
    },
}

#[allow(clippy::too_many_arguments)]
fn forward_h3_block_attention<'g>(
    blk: &Ops<'g>,
    cfg: &MinimaxH3Config,
    spec: &H3DitBlockSpec,
    n1: Value<'g>,
    s_r: usize,
    rope_cos: Value<'g>,
    rope_sin: Value<'g>,
    approx: Approx,
    kv_mode: H3BlockKvMode<'g>,
) -> AuthorResult<(Value<'g>, Option<(Value<'g>, Value<'g>)>)> {
    let h = cfg.hidden_size as usize;
    let inner = cfg.attn_inner_dim() as usize;
    let heads = cfg.num_attention_heads as usize;
    let hd = cfg.attention_head_dim as usize;

    let attn = blk.sub("attn");
    let q = blk.reshape(attn.linear("to_q", n1, inner)?, [1, s_r, heads, hd])?;
    let k = blk.reshape(attn.linear("to_k", n1, inner)?, [1, s_r, heads, hd])?;
    let v = blk.reshape(attn.linear("to_v", n1, inner)?, [1, s_r, heads, hd])?;
    let (q, k) = blk.qk_norm_rope_named(
        q,
        k,
        rope_cos,
        rope_sin,
        "attn.norm_q",
        "attn.norm_k",
        cfg.qk_norm_eps,
        false,
    )?;

    let mut attn_spec = Attn::new(heads, heads, hd).with_approx(approx);
    if spec.sequence_parallel {
        attn_spec = attn_spec.with_sequence_parallel(spec.global_seq_len);
    }
    let (sdpa, captured_kv) = match kv_mode {
        H3BlockKvMode::None => (attn.attention(q, &[(k, v)], &attn_spec)?, None),
        H3BlockKvMode::Capture { u_start, u_len } => {
            let k_u = blk.slice(k, 1, u_start, u_len)?;
            let v_u = blk.slice(v, 1, u_start, u_len)?;
            let out = attn.attention(q, &[(k, v)], &attn_spec)?;
            (out, Some((k_u, v_u)))
        }
        H3BlockKvMode::Reuse { p_len, k_u, v_u } => {
            let out = if p_len == 0 {
                attn.sdpa_with_kv_prefix(q, Some((k_u, v_u)), (k, v), &attn_spec)?
            } else {
                let tv_len = s_r.saturating_sub(p_len);
                let k_p = blk.slice(k, 1, 0, p_len)?;
                let v_p = blk.slice(v, 1, 0, p_len)?;
                if tv_len == 0 {
                    attn.attention(q, &[(k_p, v_p), (k_u, v_u)], &attn_spec)?
                } else {
                    let k_tv = blk.slice(k, 1, p_len, tv_len)?;
                    let v_tv = blk.slice(v, 1, p_len, tv_len)?;
                    attn.attention(q, &[(k_p, v_p), (k_u, v_u), (k_tv, v_tv)], &attn_spec)?
                }
            };
            (out, None)
        }
    };
    let o = attn.linear("to_out.0", blk.reshape(sdpa, [s_r, inner])?, h)?;
    Ok((o, captured_kv))
}

fn forward_h3_swiglu_down<'g>(
    blk: &Ops<'g>,
    ff0: Value<'g>,
    ff: usize,
    h: usize,
    channel_axis: usize,
) -> AuthorResult<Value<'g>> {
    if blk.dtype(ff0)? == DType::Bf16 {
        blk.sub("ff.net")
            .swiglu_linear("2", ff0, false, h, BiasMode::None)
    } else {
        let up = blk.slice(ff0, channel_axis, 0, ff)?;
        let gate = blk.slice(ff0, channel_axis, ff, ff)?;
        blk.sub("ff.net").linear("2", blk.silu_mul(gate, up)?, h)
    }
}

/// Shared single-block MiniMax-H3 DiT forward pass (`Ops<'g>`) used by both full-sequence
/// [`forward_h3_dit_blocks`] and per-layer 3-tier [`strassen::KvCache`] denoising.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_h3_single_dit_block<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    spec: &H3DitBlockSpec,
    blk_idx: usize,
    packed_hidden: Value<'g>,
    adaln_step: Value<'g>,
    rope_cos: Value<'g>,
    rope_sin: Value<'g>,
    kv_mode: H3BlockKvMode<'g>,
) -> AuthorResult<(Value<'g>, Option<(Value<'g>, Value<'g>)>)> {
    let s_r = ops.shape(packed_hidden)?[0];
    let h = cfg.hidden_size as usize;
    let ff = cfg.ffn_dim as usize;
    let num_segs = spec.segments.len();
    let sink_q_override = match kv_mode {
        H3BlockKvMode::Reuse { p_len, .. } => Some(p_len),
        H3BlockKvMode::None | H3BlockKvMode::Capture { .. } => None,
    };
    let approx = spec.block_attention_approx_with_sink_q(blk_idx, sink_q_override);
    let cur = packed_hidden;

    ops.block(blk_idx, "transformer_blocks", |blk| {
        let adaln_blk = blk.reshape(blk.slice(adaln_step, 0, blk_idx, 1)?, [num_segs, 6, h])?;

        if spec.fold_norm_weights {
            // Fast fused Pass B + Pass E path: static `norm1.weight` / `norm2.weight` are
            // pre-folded into `adaln_step` (`sc_eff = norm_w * (1 + sc) - 1`). Emitting
            // `Concat(Expand([1, H] -> [seg.len, H]))` lets Strassen Pass E eliminate all
            // Expand+Concat buffers and stream `[1, H]` params from L1 directly into:
            //  - Pass B `exec_fused_modulate_int8_quant` (`norm1 -> to_q/k/v` sharing 1× INT8
            //    quantize in `quant_act_scratch`, ZERO BF16 `n1` written/read!)
            //  - Pass E `exec_segmented_gate_residual` (`h = cur + g1 * o`, ZERO slice/concat!)
            //  - Pass B `exec_fused_modulate_int8_quant` (`norm2 -> ff.net.0.proj`, ZERO BF16 `n2`!)
            //  - `SwiGluLinear("2")` (fused SwiGLU + INT8 Hadamard + GEMM)
            //  - Pass E `exec_segmented_gate_residual` (`cur = h + g2 * ff_out`, ZERO slice/concat!)
            let build_seg_param = |col: usize| -> AuthorResult<(Value<'g>, Rows<'g>)> {
                if num_segs == 1 {
                    let row = blk.reshape(blk.slice(adaln_blk, 0, 0, 1)?, [6, h])?;
                    return Ok((blk.slice(row, 0, col, 1)?, Rows::PerBatch));
                }
                let mut parts = Vec::with_capacity(num_segs);
                for (seg_idx, seg) in spec.segments.iter().enumerate() {
                    let row = blk.reshape(blk.slice(adaln_blk, 0, seg_idx, 1)?, [6, h])?;
                    parts.push(blk.expand(blk.slice(row, 0, col, 1)?, &[seg.len, h])?);
                }
                Ok((blk.concat(&parts, 0)?, Rows::Full))
            };
            let modulate_folded =
                |x: Value<'g>, sh_col: usize, sc_col: usize| -> AuthorResult<Value<'g>> {
                    let (sh, rows) = build_seg_param(sh_col)?;
                    let (sc, _) = build_seg_param(sc_col)?;
                    let x_in = if num_segs == 1 {
                        blk.reshape(x, [1, s_r, h])?
                    } else {
                        x
                    };
                    let raw = blk.modulate(
                        x_in,
                        &Mod {
                            shift: Some(sh),
                            scale: sc,
                            rows,
                        },
                        Norm::rms(NormWeight::None),
                        cfg.norm_eps,
                    )?;
                    if num_segs == 1 {
                        blk.reshape(raw, [s_r, h])
                    } else {
                        Ok(raw)
                    }
                };
            let gate_res_folded =
                |x: Value<'g>, branch: Value<'g>, g_col: usize| -> AuthorResult<Value<'g>> {
                    let (g, rows) = build_seg_param(g_col)?;
                    if num_segs == 1 {
                        let out3 = blk.gate_residual(
                            blk.reshape(x, [1, s_r, h])?,
                            blk.reshape(branch, [1, s_r, h])?,
                            g,
                            rows,
                            GateMode::Linear,
                        )?;
                        blk.reshape(out3, [s_r, h])
                    } else {
                        blk.gate_residual(x, branch, g, rows, GateMode::Linear)
                    }
                };

            let n1 = modulate_folded(cur, 0, 1)?;
            let (o, captured_kv) = forward_h3_block_attention(
                blk, cfg, spec, n1, s_r, rope_cos, rope_sin, approx, kv_mode,
            )?;
            let h_mid = gate_res_folded(cur, o, 2)?;

            let ff_out = if spec.ff_stripes <= 1 || s_r < spec.ff_stripes * 64 {
                let n2 = modulate_folded(h_mid, 3, 4)?;
                let ff0 = blk.sub("ff.net.0").linear("proj", n2, 2 * ff)?;
                forward_h3_swiglu_down(blk, ff0, ff, h, 1)?
            } else {
                // Row-striped FFN slicing `h_mid` BEFORE `Modulate(norm2)` so EVERY stripe
                // keeps Pass B `fused_mod_quant` (ZERO BF16 `n2` HBM traffic!) + `SwiGluLinear`
                // while shrinking peak `ff0 + quant_ws` arena by `ff_stripes`×!
                let chunk = s_r.div_ceil(spec.ff_stripes);
                let mut chunks = Vec::with_capacity(spec.ff_stripes);
                let mut off = 0usize;
                while off < s_r {
                    let len = (s_r - off).min(chunk);
                    let end = off + len;
                    let h_c = blk.slice(h_mid, 0, off, len)?;
                    let mut ov_segs: Vec<(usize, usize)> = Vec::with_capacity(num_segs);
                    for (seg_idx, seg) in spec.segments.iter().enumerate() {
                        let s_lo = seg.start.max(off);
                        let s_hi = (seg.start + seg.len).min(end);
                        if s_hi > s_lo {
                            ov_segs.push((seg_idx, s_hi - s_lo));
                        }
                    }
                    let n2_c = if ov_segs.len() == 1 {
                        let row = blk.reshape(blk.slice(adaln_blk, 0, ov_segs[0].0, 1)?, [6, h])?;
                        let m3 = blk.modulate(
                            blk.reshape(h_c, [1, len, h])?,
                            &Mod {
                                shift: Some(blk.slice(row, 0, 3, 1)?),
                                scale: blk.slice(row, 0, 4, 1)?,
                                rows: Rows::PerBatch,
                            },
                            Norm::rms(NormWeight::None),
                            cfg.norm_eps,
                        )?;
                        blk.reshape(m3, [len, h])?
                    } else {
                        let mut sh_parts = Vec::with_capacity(ov_segs.len());
                        let mut sc_parts = Vec::with_capacity(ov_segs.len());
                        for &(seg_idx, ov_len) in &ov_segs {
                            let row =
                                blk.reshape(blk.slice(adaln_blk, 0, seg_idx, 1)?, [6, h])?;
                            sh_parts.push(blk.expand(blk.slice(row, 0, 3, 1)?, &[ov_len, h])?);
                            sc_parts.push(blk.expand(blk.slice(row, 0, 4, 1)?, &[ov_len, h])?);
                        }
                        blk.modulate(
                            h_c,
                            &Mod {
                                shift: Some(blk.concat(&sh_parts, 0)?),
                                scale: blk.concat(&sc_parts, 0)?,
                                rows: Rows::Full,
                            },
                            Norm::rms(NormWeight::None),
                            cfg.norm_eps,
                        )?
                    };
                    let ff0_c = blk.sub("ff.net.0").linear("proj", n2_c, 2 * ff)?;
                    chunks.push(forward_h3_swiglu_down(blk, ff0_c, ff, h, 1)?);
                    off += len;
                }
                blk.concat(&chunks, 0)?
            };
            return Ok((gate_res_folded(h_mid, ff_out, 5)?, captured_kv));
        }

        let mut n1_parts = Vec::with_capacity(num_segs);
        for (seg_idx, seg) in spec.segments.iter().enumerate() {
            let seg_x = blk.reshape(blk.slice(cur, 0, seg.start, seg.len)?, [1, seg.len, h])?;
            let row = blk.reshape(blk.slice(adaln_blk, 0, seg_idx, 1)?, [6, h])?;
            let n1_3d = blk.modulate(
                seg_x,
                &Mod {
                    shift: Some(blk.slice(row, 0, 0, 1)?),
                    scale: blk.slice(row, 0, 1, 1)?,
                    rows: Rows::PerBatch,
                },
                Norm::rms(NormWeight::Plain("norm1")),
                cfg.norm_eps,
            )?;
            n1_parts.push(blk.reshape(n1_3d, [seg.len, h])?);
        }
        let n1 = if n1_parts.len() == 1 {
            n1_parts[0]
        } else {
            blk.concat(&n1_parts, 0)?
        };

        let (o, captured_kv) = forward_h3_block_attention(
            blk, cfg, spec, n1, s_r, rope_cos, rope_sin, approx, kv_mode,
        )?;

        // Segment-wise gated attention residual + FFN:
        // - Single-segment (image modes): fused `#5260` `modulate_linear_no_bias` + packed SwiGLU.
        // - Multi-segment (video + audio + text): modulate per segment, concat once, and launch
        //   `ff.net.0.proj` + `swiglu_packed` + `ff.net.2` ONCE across all tokens.
        if num_segs == 1 {
            let seg = spec.segments[0];
            let seg_x = blk.reshape(blk.slice(cur, 0, seg.start, seg.len)?, [1, seg.len, h])?;
            let seg_o = blk.reshape(blk.slice(o, 0, seg.start, seg.len)?, [1, seg.len, h])?;
            let row = blk.reshape(blk.slice(adaln_blk, 0, 0, 1)?, [6, h])?;
            let h_seg = blk.gate_residual(
                seg_x,
                seg_o,
                blk.slice(row, 0, 2, 1)?,
                Rows::PerBatch,
                GateMode::Linear,
            )?;
            let ff0 = blk.modulate_linear_no_bias(
                "ff.net.0.proj",
                h_seg,
                &Mod {
                    shift: Some(blk.slice(row, 0, 3, 1)?),
                    scale: blk.slice(row, 0, 4, 1)?,
                    rows: Rows::PerBatch,
                },
                Norm::rms(NormWeight::Plain("norm2")),
                cfg.norm_eps,
                2 * ff,
            )?;
            let ff_out = forward_h3_swiglu_down(blk, ff0, ff, h, 2)?;
            let out_3d = blk.gate_residual(
                h_seg,
                ff_out,
                blk.slice(row, 0, 5, 1)?,
                Rows::PerBatch,
                GateMode::Linear,
            )?;
            Ok((blk.reshape(out_3d, [seg.len, h])?, captured_kv))
        } else {
            let mut h_segs = Vec::with_capacity(num_segs);
            let mut n2_parts = Vec::with_capacity(num_segs);
            let mut g2_parts = Vec::with_capacity(num_segs);
            for (seg_idx, seg) in spec.segments.iter().enumerate() {
                let seg_x =
                    blk.reshape(blk.slice(cur, 0, seg.start, seg.len)?, [1, seg.len, h])?;
                let seg_o =
                    blk.reshape(blk.slice(o, 0, seg.start, seg.len)?, [1, seg.len, h])?;
                let row = blk.reshape(blk.slice(adaln_blk, 0, seg_idx, 1)?, [6, h])?;
                let h_seg = blk.gate_residual(
                    seg_x,
                    seg_o,
                    blk.slice(row, 0, 2, 1)?,
                    Rows::PerBatch,
                    GateMode::Linear,
                )?;
                let n2_3d = blk.modulate(
                    h_seg,
                    &Mod {
                        shift: Some(blk.slice(row, 0, 3, 1)?),
                        scale: blk.slice(row, 0, 4, 1)?,
                        rows: Rows::PerBatch,
                    },
                    Norm::rms(NormWeight::Plain("norm2")),
                    cfg.norm_eps,
                )?;
                h_segs.push(h_seg);
                n2_parts.push(blk.reshape(n2_3d, [seg.len, h])?);
                g2_parts.push(blk.slice(row, 0, 5, 1)?);
            }
            let n2 = blk.concat(&n2_parts, 0)?;
            let ff_out = if spec.ff_stripes <= 1 || s_r < spec.ff_stripes * 64 {
                let ff0 = blk.sub("ff.net.0").linear("proj", n2, 2 * ff)?;
                forward_h3_swiglu_down(blk, ff0, ff, h, 1)?
            } else {
                let chunk = s_r.div_ceil(spec.ff_stripes);
                let mut chunks = Vec::with_capacity(spec.ff_stripes);
                let mut off = 0usize;
                while off < s_r {
                    let len = (s_r - off).min(chunk);
                    let ff0_c = blk.sub("ff.net.0").linear(
                        "proj",
                        blk.slice(n2, 0, off, len)?,
                        2 * ff,
                    )?;
                    chunks.push(forward_h3_swiglu_down(blk, ff0_c, ff, h, 1)?);
                    off += len;
                }
                blk.concat(&chunks, 0)?
            };
            let mut out_parts = Vec::with_capacity(num_segs);
            let mut ff_cursor = 0usize;
            for (seg_idx, seg) in spec.segments.iter().enumerate() {
                let ff_seg =
                    blk.reshape(blk.slice(ff_out, 0, ff_cursor, seg.len)?, [1, seg.len, h])?;
                ff_cursor += seg.len;
                let out_3d = blk.gate_residual(
                    h_segs[seg_idx],
                    ff_seg,
                    g2_parts[seg_idx],
                    Rows::PerBatch,
                    GateMode::Linear,
                )?;
                out_parts.push(blk.reshape(out_3d, [seg.len, h])?);
            }
            Ok((blk.concat(&out_parts, 0)?, captured_kv))
        }
    })
}

/// Shared 50-block MiniMax-H3 DiT forward pass (`Ops<'g>`) used across `minimax-h3`,
/// `minimax-h3-image`, and `p-h3-image`.
///
/// - `packed_hidden`: `[s_r, hidden_size]` (`BF16`)
/// - `adaln_step`: `[num_layers, num_segs, 6, hidden_size]` (`BF16`, pre-indexed 1:1 with `spec.segments`)
/// - `rope_cos`, `rope_sin`: `[s_r, rotary_dim / 2]` (`F32`, SplitHalf partial RoPE)
pub fn forward_h3_dit_blocks<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    spec: &H3DitBlockSpec,
    packed_hidden: Value<'g>,
    adaln_step: Value<'g>,
    rope_cos: Value<'g>,
    rope_sin: Value<'g>,
) -> AuthorResult<Value<'g>> {
    let mut cur = packed_hidden;
    for i in 0..cfg.num_layers {
        let (next, _) = forward_h3_single_dit_block(
            ops,
            cfg,
            spec,
            i,
            cur,
            adaln_step,
            rope_cos,
            rope_sin,
            H3BlockKvMode::None,
        )?;
        cur = next;
    }
    Ok(cur)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn project_h3_modality_velocity_f32<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    hidden_rows: Value<'g>,
    num_rows: usize,
    norm_out_step: Value<'g>,
    norm_row_idx: usize,
    proj_name: &str,
    out_dim: usize,
    pdd_head: Option<(Value<'g>, Value<'g>)>,
) -> AuthorResult<Value<'g>> {
    let h = cfg.hidden_size as usize;
    let row = ops.reshape(ops.slice(norm_out_step, 0, norm_row_idx, 1)?, [2, h])?;
    let norm_h = ops.reshape(
        ops.modulate(
            ops.reshape(hidden_rows, [1, num_rows, h])?,
            &Mod {
                shift: Some(ops.slice(row, 0, 0, 1)?),
                scale: ops.slice(row, 0, 1, 1)?,
                rows: Rows::PerBatch,
            },
            Norm::rms(NormWeight::Plain("norm_out.norm")),
            cfg.final_norm_eps,
        )?,
        [num_rows, h],
    )?;
    if let Some((w, b)) = pdd_head {
        dynamic_linear_f32(ops, norm_h, w, b)
    } else {
        let pred = linear_auto_cast(ops, proj_name, norm_h, out_dim, BiasMode::Required)?;
        cast_if_needed(ops, pred, DType::F32)
    }
}

/// Source slice inside a rank-local static prefix projection (`Text` / `CondVideo` / `CondAudio`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H3StaticRun {
    Text { offset: usize, len: usize },
    CondVideo { offset: usize, len: usize },
    CondAudio { offset: usize, len: usize },
}

/// Pure stateless `Ops<'g>` pre-step-0 projection of all static conditioning modalities
/// (`context_embedder + token_refiner` for text, `proj_in` for condition video, `audio_proj_in`
/// for condition audio) packed into one rank-local `[local_static_len, H]` tensor (`act_dtype`).
pub fn forward_h3_project_static_rows<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    runs: &[H3StaticRun],
    act_dtype: DType,
    text_embeds: Option<Value<'g>>,
    cond_video_f32: Option<Value<'g>>,
    cond_audio_f32: Option<Value<'g>>,
) -> AuthorResult<Value<'g>> {
    let h = cfg.hidden_size as usize;
    let refined_text = match text_embeds {
        Some(t) => Some(cast_if_needed(
            ops,
            forward_h3_token_refiner(ops, cfg, t)?,
            act_dtype,
        )?),
        None => None,
    };
    let cond_v_h = match cond_video_f32 {
        Some(cv) => Some(cast_if_needed(
            ops,
            linear_auto_cast(ops, "proj_in", cv, h, BiasMode::Required)?,
            act_dtype,
        )?),
        None => None,
    };
    let cond_a_h = match cond_audio_f32 {
        Some(ca) => Some(cast_if_needed(
            ops,
            linear_auto_cast(ops, "audio_proj_in", ca, h, BiasMode::Required)?,
            act_dtype,
        )?),
        None => None,
    };

    let mut parts = Vec::with_capacity(runs.len());
    for &run in runs {
        let (src, offset, len) = match run {
            H3StaticRun::Text { offset, len } => (
                refined_text.ok_or_else(|| AuthorError::InvalidOp {
                    op: "h3_project_static".into(),
                    detail: "missing text_embeds for H3StaticRun::Text".into(),
                })?,
                offset,
                len,
            ),
            H3StaticRun::CondVideo { offset, len } => (
                cond_v_h.ok_or_else(|| AuthorError::InvalidOp {
                    op: "h3_project_static".into(),
                    detail: "missing cond_video for H3StaticRun::CondVideo".into(),
                })?,
                offset,
                len,
            ),
            H3StaticRun::CondAudio { offset, len } => (
                cond_a_h.ok_or_else(|| AuthorError::InvalidOp {
                    op: "h3_project_static".into(),
                    detail: "missing cond_audio for H3StaticRun::CondAudio".into(),
                })?,
                offset,
                len,
            ),
        };
        let total = ops.shape(src)?[0];
        parts.push(if offset == 0 && len == total {
            src
        } else {
            ops.slice(src, 0, offset, len)?
        });
    }
    if parts.len() == 1 {
        Ok(parts[0])
    } else {
        ops.concat(&parts, 0)
    }
}

/// One contiguous source run assembling rank-local `packed_hidden` in [`forward_h3_ref2va_dit_velocities`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H3PackRun {
    Static { offset: usize, len: usize },
    TargetAudio { offset: usize, len: usize },
    TargetVideo { offset: usize, len: usize },
    Pad { len: usize },
}

/// Generalized per-step spec for [`forward_h3_ref2va_dit_velocities`] supporting arbitrary Ref2VA /
/// FL2VA / edit-plate / continuation / retake / Ulysses / image sequence layouts.
#[derive(Debug, Clone)]
pub struct H3Ref2VaStepSpec {
    pub blocks: H3DitBlockSpec,
    pub pack_runs: Vec<H3PackRun>,
    pub target_video_len: usize,
    pub target_audio_len: usize,
    pub update_video: bool,
    pub update_audio: bool,
    /// Optional static video output projection weight prefix (defaults to `"proj_out"` when `None`,
    /// e.g. `Some("pdd_proj_out.0")` for `minimax-h3-image` manifest derivation or non-dynamic PDD).
    pub video_proj_name: Option<String>,
}

fn concat_hidden_spans<'g>(
    ops: &Ops<'g>,
    hidden: Value<'g>,
    spans: &[(usize, usize)],
) -> AuthorResult<Value<'g>> {
    let mut slices = Vec::with_capacity(spans.len());
    for &(start, len) in spans {
        slices.push(ops.slice(hidden, 0, start, len)?);
    }
    if slices.len() == 1 {
        Ok(slices[0])
    } else {
        ops.concat(&slices, 0)
    }
}

#[inline]
fn slice_rows_if_needed<'g>(
    ops: &Ops<'g>,
    src: Value<'g>,
    offset: usize,
    len: usize,
) -> AuthorResult<Value<'g>> {
    let total = ops.shape(src)?[0];
    if offset == 0 && len == total {
        Ok(src)
    } else {
        ops.slice(src, 0, offset, len)
    }
}

fn collect_target_output_spans(
    pack_runs: &[H3PackRun],
) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let mut cursor = 0usize;
    let mut tv_out_spans = Vec::new();
    let mut ta_out_spans = Vec::new();
    for &run in pack_runs {
        let len = match run {
            H3PackRun::Static { len, .. } | H3PackRun::Pad { len } => len,
            H3PackRun::TargetAudio { len, .. } => {
                ta_out_spans.push((cursor, len));
                len
            }
            H3PackRun::TargetVideo { len, .. } => {
                tv_out_spans.push((cursor, len));
                len
            }
        };
        cursor += len;
    }
    (tv_out_spans, ta_out_spans)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_h3_ref2va_step_inputs<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    pack_runs: &[H3PackRun],
    target_video_len: usize,
    target_audio_len: usize,
    act_dtype: DType,
    video_state_f32: Value<'g>,
    audio_state_f32: Option<Value<'g>>,
    static_packed: Option<Value<'g>>,
    pad_zeros: Option<Value<'g>>,
) -> AuthorResult<(Value<'g>, Vec<(usize, usize)>, Vec<(usize, usize)>)> {
    let h = cfg.hidden_size as usize;
    let missing = |msg: &str| AuthorError::InvalidOp {
        op: "h3_ref2va_step".into(),
        detail: msg.into(),
    };
    let tv_h = if target_video_len > 0 {
        let p = linear_auto_cast(ops, "proj_in", video_state_f32, h, BiasMode::Required)?;
        Some(cast_if_needed(ops, p, act_dtype)?)
    } else {
        None
    };
    let ta_h = if target_audio_len > 0 {
        let a_in = audio_state_f32
            .ok_or_else(|| missing("audio_state_f32 required when target_audio_len > 0"))?;
        let p = linear_auto_cast(ops, "audio_proj_in", a_in, h, BiasMode::Required)?;
        Some(cast_if_needed(ops, p, act_dtype)?)
    } else {
        None
    };

    let mut packed_parts = Vec::with_capacity(pack_runs.len());
    let mut cursor = 0usize;
    let mut tv_out_spans: Vec<(usize, usize)> = Vec::new();
    let mut ta_out_spans: Vec<(usize, usize)> = Vec::new();

    for &run in pack_runs {
        let (src, offset, len) = match run {
            H3PackRun::Static { offset, len } => (
                static_packed.ok_or_else(|| missing("H3PackRun::Static requires static_packed"))?,
                offset,
                len,
            ),
            H3PackRun::TargetAudio { offset, len } => {
                ta_out_spans.push((cursor, len));
                (
                    ta_h.ok_or_else(|| missing("H3PackRun::TargetAudio with target_audio_len == 0"))?,
                    offset,
                    len,
                )
            }
            H3PackRun::TargetVideo { offset, len } => {
                tv_out_spans.push((cursor, len));
                (
                    tv_h.ok_or_else(|| missing("H3PackRun::TargetVideo with target_video_len == 0"))?,
                    offset,
                    len,
                )
            }
            H3PackRun::Pad { len } => (
                pad_zeros.ok_or_else(|| missing("H3PackRun::Pad requires pad_zeros"))?,
                0,
                len,
            ),
        };
        packed_parts.push(slice_rows_if_needed(ops, src, offset, len)?);
        cursor += len;
    }

    let packed_in = if packed_parts.len() == 1 {
        packed_parts[0]
    } else {
        ops.concat(&packed_parts, 0)?
    };
    Ok((packed_in, tv_out_spans, ta_out_spans))
}

/// Generalized on-device MiniMax-H3 Ref2VA/FL2VA velocity predictor (`Ops<'g>`) over arbitrary
/// interleaved condition + target + Ulysses-sharded packed layouts, returning optional FP32
/// `(video_velocity, audio_velocity)` directly consumed by [`Request::sample_streams`].
#[allow(clippy::too_many_arguments)]
pub fn forward_h3_ref2va_dit_velocities<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    spec: &H3Ref2VaStepSpec,
    video_state_f32: Value<'g>,
    audio_state_f32: Option<Value<'g>>,
    static_packed: Option<Value<'g>>,
    pad_zeros: Option<Value<'g>>,
    adaln_step: Value<'g>,
    norm_out_step: Value<'g>,
    rope_cos: Value<'g>,
    rope_sin: Value<'g>,
    pdd_video_head: Option<(Value<'g>, Value<'g>)>,
    pdd_audio_head: Option<(Value<'g>, Value<'g>)>,
) -> AuthorResult<(Option<Value<'g>>, Option<Value<'g>>)> {
    let act_dtype = ops.dtype(adaln_step)?;
    let v_dim = cfg.video_patch_dim() as usize;
    let a_dim = cfg.audio_in_channels as usize;

    let (packed_in, tv_out_spans, ta_out_spans) = pack_h3_ref2va_step_inputs(
        ops,
        cfg,
        &spec.pack_runs,
        spec.target_video_len,
        spec.target_audio_len,
        act_dtype,
        video_state_f32,
        audio_state_f32,
        static_packed,
        pad_zeros,
    )?;
    let hidden = forward_h3_dit_blocks(
        ops,
        cfg,
        &spec.blocks,
        packed_in,
        adaln_step,
        rope_cos,
        rope_sin,
    )?;

    let v_pred = if spec.target_video_len > 0 && spec.update_video {
        let v_h = concat_hidden_spans(ops, hidden, &tv_out_spans)?;
        Some(project_h3_modality_velocity_f32(
            ops,
            cfg,
            v_h,
            spec.target_video_len,
            norm_out_step,
            0,
            spec.video_proj_name.as_deref().unwrap_or("proj_out"),
            v_dim,
            pdd_video_head,
        )?)
    } else {
        None
    };

    let a_pred = if spec.target_audio_len > 0 && spec.update_audio {
        let a_h = concat_hidden_spans(ops, hidden, &ta_out_spans)?;
        Some(project_h3_modality_velocity_f32(
            ops,
            cfg,
            a_h,
            spec.target_audio_len,
            norm_out_step,
            1,
            "audio_proj_out",
            a_dim,
            pdd_audio_head,
        )?)
    } else {
        None
    };

    Ok((v_pred, a_pred))
}

// ============================================================================
// Unified Ref2VA / FL2VA / Ulysses Denoising Driver via `Request::sample_streams`
// ============================================================================

#[derive(Clone)]
struct LocalRef2VaStage {
    s_r: usize,
    global_seq: usize,
    static_runs: Vec<H3StaticRun>,
    pack_runs: Vec<H3PackRun>,
    video_shard: UlyssesRowShardPlan,
    audio_shard: UlyssesRowShardPlan,
    pad_len: usize,
    local_packed_range: (usize, usize),
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

#[derive(Clone, Copy)]
enum PackedKind {
    Static(H3StaticRun),
    TargetAudio,
    TargetVideo,
}

fn push_static_run(
    static_runs: &mut Vec<H3StaticRun>,
    pack_runs: &mut Vec<H3PackRun>,
    static_cursor: &mut usize,
    run: H3StaticRun,
) {
    let extended = match (static_runs.last_mut(), run) {
        (Some(H3StaticRun::Text { offset, len }), H3StaticRun::Text { offset: idx, .. })
        | (Some(H3StaticRun::CondVideo { offset, len }), H3StaticRun::CondVideo { offset: idx, .. })
        | (Some(H3StaticRun::CondAudio { offset, len }), H3StaticRun::CondAudio { offset: idx, .. })
            if *offset + *len == idx =>
        {
            if let Some(H3PackRun::Static { len: plen, .. }) = pack_runs.last_mut() {
                *len += 1;
                *plen += 1;
                true
            } else {
                false
            }
        }
        _ => false,
    };
    if !extended {
        static_runs.push(run);
        pack_runs.push(H3PackRun::Static {
            offset: *static_cursor,
            len: 1,
        });
    }
    *static_cursor += 1;
}

fn build_local_ref2va_stage(
    cfg: &MinimaxH3Config,
    plan: &Ref2VaPackedPlan,
    rank_cfg: UlyssesRankConfig,
) -> Result<LocalRef2VaStage> {
    let global_seq = plan.total_tokens();
    let tv_indices = &plan.video_indices[plan.num_condition_video_rows..];
    let ta_indices = &plan.audio_indices[plan.num_condition_audio_rows..];
    let video_shard = UlyssesRowShardPlan::build(global_seq, rank_cfg, tv_indices);
    let audio_shard = UlyssesRowShardPlan::build(global_seq, rank_cfg, ta_indices);
    let s_r = video_shard.s_r;
    let (r_start, r_end) = video_shard.local_range;
    let pad_len = video_shard.pad_len;

    let mut row_kind: Vec<Option<PackedKind>> = vec![None; global_seq];
    for (i, &p) in plan.text_indices.iter().enumerate() {
        row_kind[p] = Some(PackedKind::Static(H3StaticRun::Text { offset: i, len: 1 }));
    }
    for (i, &p) in plan.video_indices.iter().enumerate() {
        row_kind[p] = Some(if i < plan.num_condition_video_rows {
            PackedKind::Static(H3StaticRun::CondVideo { offset: i, len: 1 })
        } else {
            PackedKind::TargetVideo
        });
    }
    for (i, &p) in plan.audio_indices.iter().enumerate() {
        row_kind[p] = Some(if i < plan.num_condition_audio_rows {
            PackedKind::Static(H3StaticRun::CondAudio { offset: i, len: 1 })
        } else {
            PackedKind::TargetAudio
        });
    }

    let mut static_runs: Vec<H3StaticRun> = Vec::new();
    let mut pack_runs: Vec<H3PackRun> = Vec::new();
    let (mut static_cursor, mut tv_cursor, mut ta_cursor) = (0usize, 0usize, 0usize);

    for pos in r_start..r_end {
        let kind = row_kind[pos].ok_or_else(|| {
            MinimaxH3Error::Geometry(format!("Ref2VaPackedPlan unassigned packed row {pos}"))
        })?;
        match kind {
            PackedKind::Static(srun) => {
                push_static_run(&mut static_runs, &mut pack_runs, &mut static_cursor, srun);
            }
            PackedKind::TargetAudio => {
                if let Some(H3PackRun::TargetAudio { len, .. }) = pack_runs.last_mut() {
                    *len += 1;
                } else {
                    pack_runs.push(H3PackRun::TargetAudio {
                        offset: ta_cursor,
                        len: 1,
                    });
                }
                ta_cursor += 1;
            }
            PackedKind::TargetVideo => {
                if let Some(H3PackRun::TargetVideo { len, .. }) = pack_runs.last_mut() {
                    *len += 1;
                } else {
                    pack_runs.push(H3PackRun::TargetVideo {
                        offset: tv_cursor,
                        len: 1,
                    });
                }
                tv_cursor += 1;
            }
        }
    }
    if pad_len > 0 {
        pack_runs.push(H3PackRun::Pad { len: pad_len });
    }

    // Build rank-local partial RoPE tables `[s_r, rotary_dim / 2]` (identity on pad rows).
    let mut local_pos = Vec::with_capacity(s_r);
    local_pos.extend_from_slice(&plan.position_ids[r_start..r_end]);
    local_pos.resize(s_r, [0.0; 3]);
    let (rope_cos, rope_sin) = build_h3_rope_tables(&local_pos, cfg.rope_freq_dim, cfg.rope_theta);

    Ok(LocalRef2VaStage {
        s_r,
        global_seq,
        static_runs,
        pack_runs,
        video_shard,
        audio_shard,
        pad_len,
        local_packed_range: (r_start, r_end),
        rope_cos,
        rope_sin,
    })
}

/// Build contiguous local [`H3PackedSegment`] spans across `[step_lo..step_hi)` for an arbitrary
/// ordered list of global packed indices `global_indices`, optionally extending the last segment
/// with `pad_len` trailing pad rows.
fn build_phase_segments_for_indices(
    plan: &Ref2VaPackedPlan,
    step_lo: usize,
    step_hi: usize,
    global_indices: &[usize],
    pad_len: usize,
) -> Result<(Vec<H3PackedSegment>, Vec<Vec<H3PackedSegment>>)> {
    let valid_local = global_indices.len();
    let step_plans: Vec<&crate::ref2va::StepTimestepPlan> = (step_lo..step_hi)
        .map(|s_idx| {
            plan.row_timestep_plan.get(s_idx).ok_or_else(|| {
                MinimaxH3Error::Schedule(format!("missing row_timestep_plan for step {s_idx}"))
            })
        })
        .collect::<Result<_>>()?;

    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(8);
    if valid_local > 0 {
        let mut span_start = 0usize;
        for local_pos in 1..valid_local {
            let g_prev = global_indices[local_pos - 1];
            let g_cur = global_indices[local_pos];
            let tag_diff = plan.token_tags[g_cur] != plan.token_tags[g_prev];
            let t_diff = !tag_diff
                && step_plans
                    .iter()
                    .any(|p| p.timestep_indices[g_cur] != p.timestep_indices[g_prev]);
            if tag_diff || t_diff {
                spans.push((span_start, local_pos - span_start));
                span_start = local_pos;
            }
        }
        spans.push((span_start, valid_local - span_start));
        if pad_len > 0
            && let Some(last) = spans.last_mut()
        {
            last.1 += pad_len;
        }
    } else if pad_len > 0 {
        spans.push((0, pad_len));
    }

    let mut per_step = Vec::with_capacity(step_plans.len());
    for ts_plan in &step_plans {
        let mut segs = Vec::with_capacity(spans.len());
        for &(start, len) in &spans {
            let (t_slot, tag) = if valid_local > 0 {
                let g = global_indices[start];
                (ts_plan.timestep_indices[g], plan.token_tags[g])
            } else {
                (0, H3_VIDEO_TAG)
            };
            segs.push(H3PackedSegment {
                start,
                len,
                t_slot,
                tag,
            });
        }
        per_step.push(segs);
    }
    let phase_segs = per_step.first().cloned().unwrap_or_default();
    Ok((phase_segs, per_step))
}

/// Build contiguous rank-local [`H3PackedSegment`] spans across `[step_lo..step_hi)` so every step
/// in a phase shares identical segment geometry (`adaln_step` shape `[num_layers, num_segs, 6, H]`)
/// while preserving exact per-step `(t_slot, tag)` AdaLN lookup for every token.
fn build_phase_local_segments(
    plan: &Ref2VaPackedPlan,
    step_lo: usize,
    step_hi: usize,
    r_start: usize,
    r_end: usize,
    pad_len: usize,
) -> Result<(Vec<H3PackedSegment>, Vec<Vec<H3PackedSegment>>)> {
    let global_indices: Vec<usize> = (r_start..r_end).collect();
    build_phase_segments_for_indices(plan, step_lo, step_hi, &global_indices, pad_len)
}

/// Clip `pack_runs` to exclude packed positions `[skip_lo..skip_hi)`, preserving exact offsets
/// into `static_dev`, `TargetAudio`, and `TargetVideo` for cached reuse steps (`[P | TV]`).
fn clip_pack_runs_excluding_range(
    runs: &[H3PackRun],
    skip_lo: usize,
    skip_hi: usize,
) -> Vec<H3PackRun> {
    let mut out = Vec::with_capacity(runs.len());
    let mut cursor = 0usize;
    for &run in runs {
        let len = match run {
            H3PackRun::Static { len, .. }
            | H3PackRun::TargetAudio { len, .. }
            | H3PackRun::TargetVideo { len, .. }
            | H3PackRun::Pad { len } => len,
        };
        let end = cursor + len;
        let sub_run = |rel_start: usize, sub_len: usize| match run {
            H3PackRun::Static { offset, .. } => H3PackRun::Static {
                offset: offset + rel_start,
                len: sub_len,
            },
            H3PackRun::TargetAudio { offset, .. } => H3PackRun::TargetAudio {
                offset: offset + rel_start,
                len: sub_len,
            },
            H3PackRun::TargetVideo { offset, .. } => H3PackRun::TargetVideo {
                offset: offset + rel_start,
                len: sub_len,
            },
            H3PackRun::Pad { .. } => H3PackRun::Pad { len: sub_len },
        };
        // Leading slice before `skip_lo`.
        if cursor < skip_lo {
            let keep_end = end.min(skip_lo);
            if keep_end > cursor {
                out.push(sub_run(0, keep_end - cursor));
            }
        }
        // Trailing slice after `skip_hi`.
        if end > skip_hi {
            let keep_start = cursor.max(skip_hi);
            if end > keep_start {
                out.push(sub_run(keep_start - cursor, end - keep_start));
            }
        }
        cursor = end;
    }
    out
}

/// Validated `[P | U | TV]` packed sequence geometry eligible for 3-tier [`strassen::KvCache`]
/// clean-condition KV reuse across denoising steps (`cr-577` / `cr-578`).
struct H3KvCacheGeometry {
    p_len: usize,
    u_len: usize,
    target_v_start: usize,
    live_len: usize,
    full_len: usize,
    live_pack_runs: Vec<H3PackRun>,
    live_global_indices: Vec<usize>,
}

/// Validate whether a single-GPU `Ref2VaPackedPlan` has a contiguous constant-timestep
/// unprotected conditioning video span `U = [p_len..target_v_start)` immediately followed by a
/// contiguous target video tail `TV = [target_v_start..full_len)` meeting `cond_opt`.
fn try_prepare_h3_kv_cache_geometry(
    cfg: &MinimaxH3Config,
    plan: &Ref2VaPackedPlan,
    stage: &LocalRef2VaStage,
    cond_opt: &H3CondOptConfig,
    step_lo: usize,
    step_hi: usize,
    is_sp: bool,
) -> Option<H3KvCacheGeometry> {
    if is_sp
        || !cond_opt.kv_cache_enabled
        || cfg.num_layers == 0
        || step_hi.saturating_sub(step_lo) < 2
        || stage.pad_len > 0
        || stage.local_packed_range != (0, stage.global_seq)
    {
        return None;
    }

    let full_len = stage.global_seq;
    let p_len = plan.protected_prefix();
    let target_v_rows = plan.target_video_rows();
    if target_v_rows == 0 || p_len >= full_len {
        return None;
    }
    let tv_indices = &plan.video_indices[plan.num_condition_video_rows..];
    let target_v_start = *tv_indices.first()?;
    if target_v_start <= p_len || target_v_start.checked_add(target_v_rows) != Some(full_len) {
        return None;
    }
    if !tv_indices
        .iter()
        .enumerate()
        .all(|(i, &idx)| idx == target_v_start + i)
    {
        return None;
    }
    let u_len = target_v_start - p_len;
    if u_len < cond_opt.kv_min_cond_tokens {
        return None;
    }

    // Verify every row in `U = [p_len..target_v_start)` is a static conditioning video token with
    // strictly step-invariant timestep across `[step_lo..step_hi)`.
    let mut is_cond_video_packed = vec![false; full_len];
    for &idx in &plan.video_indices[..plan.num_condition_video_rows] {
        if idx >= full_len {
            return None;
        }
        is_cond_video_packed[idx] = true;
    }
    let first_step_plan = plan.row_timestep_plan.get(step_lo)?;
    for pos in p_len..target_v_start {
        if !is_cond_video_packed[pos] || plan.token_tags[pos] != H3_VIDEO_TAG {
            return None;
        }
        let t0_idx = *first_step_plan.timestep_indices.get(pos)?;
        let t0_bits = canonical_f32_bits(*first_step_plan.unique_timesteps.get(t0_idx)?);
        for s_idx in (step_lo + 1)..step_hi {
            let sp = plan.row_timestep_plan.get(s_idx)?;
            let ti = *sp.timestep_indices.get(pos)?;
            let tb = canonical_f32_bits(*sp.unique_timesteps.get(ti)?);
            if tb != t0_bits {
                return None;
            }
        }
    }

    let live_pack_runs = clip_pack_runs_excluding_range(&stage.pack_runs, p_len, target_v_start);
    let mut live_global_indices = Vec::with_capacity(p_len + target_v_rows);
    live_global_indices.extend(0..p_len);
    live_global_indices.extend(target_v_start..full_len);
    let live_len = live_global_indices.len();

    Some(H3KvCacheGeometry {
        p_len,
        u_len,
        target_v_start,
        live_len,
        full_len,
        live_pack_runs,
        live_global_indices,
    })
}

/// Where blocks have to leave the card beside the cache, every step loads all of them again. That pays only for a long clip: with 14,919
/// tokens (5 s) it cost more than it saved, with 43,143 (15 s) less. This lies between those two and isn't measured itself (cr-595).
const KV_MIN_COND_TOKENS_IF_BLOCKS_LEAVE: usize = 32 * 1024;

fn h3_kv_cache_place(
    req: &mut Request<'_>,
    cfg: &MinimaxH3Config,
    spec: &H3DitBlockSpec,
    geom: &H3KvCacheGeometry,
    dtype: KvStorageDType,
) -> AuthorResult<Option<KvResidencyPolicy>> {
    let (h, layers) = (cfg.hidden_size as usize, cfg.num_layers);
    let values = 2 * geom.u_len as u64 * cfg.attn_inner_dim() as u64;
    let needs = KvCacheNeeds {
        layers,
        layer: values * if dtype == KvStorageDType::Bf16 { 2 } else { 1 },
        // The clip's rows wait beside the steps, and the block at work has its K and V in BF16 as well, as they are read and as they are used.
        beside: 4 * values + (geom.full_len * h * 2) as u64,
        outweighs_loading: geom.u_len >= KV_MIN_COND_TOKENS_IF_BLOCKS_LEAVE,
        only_on_card: false,
    };
    let rope = TensorDesc::contiguous([geom.full_len, cfg.rotary_dim() / 2], DType::F32);
    let inputs = [
        ("x", TensorDesc::contiguous([geom.full_len, h], DType::Bf16)),
        ("adaln", TensorDesc::contiguous([layers, spec.segments.len() * 6, h], DType::Bf16)),
        ("cos", rope.clone()),
        ("sin", rope),
    ];
    let place = req.place_kv_cache(&inputs, needs, |ops, v| forward_h3_dit_blocks(ops, cfg, spec, v[0], v[1], v[2], v[3]))?;
    #[cfg(test)]
    tests::PLACE.set(place);
    Ok(place)
}

#[cfg(test)]
fn build_local_segments_for_step(
    plan: &Ref2VaPackedPlan,
    step_idx: usize,
    r_start: usize,
    r_end: usize,
    pad_len: usize,
) -> Result<Vec<H3PackedSegment>> {
    Ok(build_phase_local_segments(plan, step_idx, step_idx + 1, r_start, r_end, pad_len)?.0)
}

/// Source of Qwen3-VL text conditioning hidden states for [`denoise_h3_ref2va_on_request`]:
/// either an already-on-device [`Tensor`] straight from `req.encode_text` (zero D2H/H2D copy!)
/// or raw BF16 host bytes (e.g. received over NCCL broadcast on Ulysses follower ranks).
pub enum H3TextCondInput<'a, 'r> {
    Device(&'a Tensor<'r>),
    HostBf16(&'a [u8]),
}

/// Completed Ref2VA/FL2VA denoising outputs on rank 0 (followers return `None`).
pub struct H3DenoiseOutput {
    pub target_video_f32: Vec<f32>,
    pub target_audio_f32: Vec<f32>,
    pub target_audio_rows: usize,
    pub target_audio_cols: usize,
}

/// Resumable denoising result returned by [`denoise_h3_ref2va_resumable_on_request`] (`cr-497`).
pub enum H3DenoiseOutcome {
    /// Completed all remaining denoising steps on rank 0 (or single GPU).
    Completed(H3DenoiseOutput),
    /// Completed all remaining denoising steps cleanly on a Ulysses follower rank (`rank > 0`).
    FollowerCompleted,
    /// Cooperatively paused at a step boundary on rank 0 (or single GPU) with updated post-step
    /// target latents ready for compact host checkpointing.
    Paused {
        next_step: usize,
        total_steps: usize,
        target_video_f32: Vec<f32>,
        target_audio_f32: Vec<f32>,
    },
    /// Cooperatively paused at the exact same lockstep `next_step` on a follower rank (`rank > 0`).
    FollowerPaused {
        next_step: usize,
        total_steps: usize,
    },
}

/// Read static per-block `(norm1.weight, norm2.weight)` vectors `[H]` once at mount time from
/// [`CheckpointWeightStore::read_f32`] for pre-folding into `adaln_step` (returns `None` if any
/// layer is absent or has mismatched length).
pub fn load_h3_block_norm_weights_from_store(
    store: &CheckpointWeightStore,
    slot: &str,
    num_layers: usize,
    hidden_size: usize,
) -> Option<Vec<(Vec<f32>, Vec<f32>)>> {
    let mut out = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let w1 = store
            .read_f32(slot, &format!("transformer_blocks.{i}.norm1.weight"))
            .ok()?;
        let w2 = store
            .read_f32(slot, &format!("transformer_blocks.{i}.norm2.weight"))
            .ok()?;
        if w1.len() != hidden_size || w2.len() != hidden_size {
            return None;
        }
        out.push((w1, w2));
    }
    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn h3_ref2va_step_predict<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    phase_segments: &[H3PackedSegment],
    pack_runs: &[H3PackRun],
    regime_rep_step: [usize; 2],
    num_steps: usize,
    global_seq: usize,
    protected_prefix: usize,
    attn_policy: &AttentionPolicy,
    outlier_key_blocks: &[bool],
    is_sp: bool,
    ff_stripes: usize,
    fold_norm_weights: bool,
    has_pdd_heads: bool,
    target_v_len: usize,
    target_a_len: usize,
    xs: &[Value<'g>],
    st: &Step<'g>,
    cond: (Option<Value<'g>>, Option<Value<'g>>, Value<'g>, Value<'g>),
) -> AuthorResult<Vec<Option<Value<'g>>>> {
    let (st_v, pz, c, s) = cond;
    let regime = (st.regime() as usize).min(1);
    let has_audio_stream = xs.len() > 1;
    let update_video = st.stream_active(0);
    let update_audio = has_audio_stream && st.stream_active(1);
    let adaln_step = st.tensor("adaln")?;
    let norm_out_step = st.tensor("norm_out")?;
    let pdd_v = (has_pdd_heads && target_v_len > 0 && update_video)
        .then(|| Ok::<_, AuthorError>((st.tensor("pdd_vw")?, st.tensor("pdd_vb")?)))
        .transpose()?;
    let pdd_a = (has_pdd_heads && target_a_len > 0 && update_audio)
        .then(|| Ok::<_, AuthorError>((st.tensor("pdd_aw")?, st.tensor("pdd_ab")?)))
        .transpose()?;
    let spec = H3Ref2VaStepSpec {
        blocks: H3DitBlockSpec {
            segments: phase_segments.to_vec(),
            step_idx: regime_rep_step[regime],
            total_steps: num_steps,
            global_seq_len: global_seq,
            protected_prefix,
            attn_policy: attn_policy.clone(),
            outlier_key_blocks: outlier_key_blocks.to_vec(),
            sequence_parallel: is_sp,
            ff_stripes,
            fold_norm_weights,
        },
        pack_runs: pack_runs.to_vec(),
        target_video_len: target_v_len,
        target_audio_len: target_a_len,
        update_video,
        update_audio,
        video_proj_name: None,
    };
    let (v_pred, a_pred) = forward_h3_ref2va_dit_velocities(
        ops,
        cfg,
        &spec,
        xs[0],
        has_audio_stream.then(|| xs[1]),
        st_v,
        pz,
        adaln_step,
        norm_out_step,
        c,
        s,
        pdd_v,
        pdd_a,
    )?;
    if has_audio_stream {
        Ok(vec![v_pred, a_pred])
    } else {
        Ok(vec![v_pred])
    }
}

/// Execute complete MiniMax-H3 audio+video denoising (`FL2VA`, `Ref2VA`, `PDD-8 Turbo`,
/// `Regenerate-2K`, `Orbit`, and multi-GPU Ulysses SP) strictly through canonical
/// [`Request::sample_streams`] / 3-tier [`strassen::KvCache`] — keeping `token_refiner`, static
/// condition projections, and coupled `(video, audio)` steps 100% on-device with ZERO D2H/H2D
/// round-trips, CUDA Graphlet caching, and bit-exact dual schedules!
#[allow(clippy::too_many_arguments)]
pub async fn denoise_h3_ref2va_on_request<'r>(
    req: &mut Request<'r>,
    cfg: &MinimaxH3Config,
    plan: &Ref2VaPackedPlan,
    schedule: &H3DualSchedule,
    text_cond: H3TextCondInput<'_, 'r>,
    pdd8_heads: Option<&PddOutputHeads>,
    adaln_source: &H3AdalnSource,
    attn_policy: &AttentionPolicy,
    outlier_key_blocks: &[bool],
    block_norm_weights: Option<&[(Vec<f32>, Vec<f32>)]>,
    cond_opt: &H3CondOptConfig,
    report_steps: bool,
) -> AuthorResult<Option<H3DenoiseOutput>> {
    match denoise_h3_ref2va_resumable_on_request(
        req,
        cfg,
        plan,
        schedule,
        text_cond,
        pdd8_heads,
        adaln_source,
        attn_policy,
        outlier_key_blocks,
        block_norm_weights,
        cond_opt,
        report_steps,
        0,
        false,
    )
    .await?
    {
        H3DenoiseOutcome::Completed(out) => Ok(Some(out)),
        H3DenoiseOutcome::FollowerCompleted => Ok(None),
        H3DenoiseOutcome::Paused { .. } | H3DenoiseOutcome::FollowerPaused { .. } => {
            Err(AuthorError::InvalidOp {
                op: "denoise_h3_ref2va_on_request".into(),
                detail: "non-resumable denoise unexpectedly paused".into(),
            })
        }
    }
}

/// Apply one step's velocity projection (`norm_out` + `proj_out` / PDD-8 heads) and bit-exact
/// FP32 Euler update `x + dt * v` for active video and/or audio target streams.
#[allow(clippy::too_many_arguments)]
async fn run_h3_step_velocity_euler<'r>(
    req: &mut Request<'r>,
    cfg: &MinimaxH3Config,
    hidden: &Tensor<'r>,
    cur_v: &mut Tensor<'r>,
    cur_a: &mut Tensor<'r>,
    norm_out_dev: &Tensor<'r>,
    tv_spans: &[(usize, usize)],
    ta_spans: &[(usize, usize)],
    target_v_len: usize,
    target_a_len: usize,
    dt_v: f32,
    dt_a: f32,
    pdd8_heads: Option<&PddOutputHeads>,
    step_idx: usize,
) -> AuthorResult<()> {
    let update_v = target_v_len > 0 && dt_v != 0.0;
    let update_a = target_a_len > 0 && dt_a != 0.0;
    if !update_v && !update_a {
        return Ok(());
    }

    let h = cfg.hidden_size as usize;
    let v_dim = cfg.video_patch_dim() as usize;
    let a_dim = cfg.audio_in_channels as usize;

    let dt_v_dev = if update_v {
        Some(req.import(HostTensor::from_f32(&[dt_v], vec![1])?).await?)
    } else {
        None
    };
    let dt_a_dev = if update_a {
        Some(req.import(HostTensor::from_f32(&[dt_a], vec![1])?).await?)
    } else {
        None
    };
    let (pdd_vw, pdd_vb, pdd_aw, pdd_ab) = if let Some(heads) = pdd8_heads {
        let (vw, vb) = if update_v {
            let (w, b) = heads
                .video
                .head_params(step_idx)
                .map_err(|e| invalid_op("h3_pdd_heads", e))?;
            (
                Some(req.import(HostTensor::from_f32(w, vec![v_dim, h])?).await?),
                Some(req.import(HostTensor::from_f32(b, vec![v_dim])?).await?),
            )
        } else {
            (None, None)
        };
        let (aw, ab) = if update_a {
            let (w, b) = heads
                .audio
                .head_params(step_idx)
                .map_err(|e| invalid_op("h3_pdd_heads", e))?;
            (
                Some(req.import(HostTensor::from_f32(w, vec![a_dim, h])?).await?),
                Some(req.import(HostTensor::from_f32(b, vec![a_dim])?).await?),
            )
        } else {
            (None, None)
        };
        (vw, vb, aw, ab)
    } else {
        (None, None, None, None)
    };

    let outs = req
        .compute_many(
            &(
                (hidden, norm_out_dev),
                (
                    update_v.then_some(&*cur_v),
                    dt_v_dev.as_ref(),
                    pdd_vw.as_ref(),
                    pdd_vb.as_ref(),
                ),
                (
                    update_a.then_some(&*cur_a),
                    dt_a_dev.as_ref(),
                    pdd_aw.as_ref(),
                    pdd_ab.as_ref(),
                ),
            ),
            |ops, ((hid, norm_out), (xv, dtv, v_w, v_b), (xa, dta, a_w, a_b))| {
                let mut res = Vec::with_capacity(usize::from(update_v) + usize::from(update_a));
                if update_v {
                    let v_h = concat_hidden_spans(ops, hid, tv_spans)?;
                    let v_pred = project_h3_modality_velocity_f32(
                        ops,
                        cfg,
                        v_h,
                        target_v_len,
                        norm_out,
                        0,
                        "proj_out",
                        v_dim,
                        v_w.zip(v_b),
                    )?;
                    let x_v = xv.expect("active video state");
                    let dt_val = dtv.expect("active video dt");
                    res.push(ops.add(x_v, ops.scale_by(v_pred, dt_val)?)?);
                }
                if update_a {
                    let a_h = concat_hidden_spans(ops, hid, ta_spans)?;
                    let a_pred = project_h3_modality_velocity_f32(
                        ops,
                        cfg,
                        a_h,
                        target_a_len,
                        norm_out,
                        1,
                        "audio_proj_out",
                        a_dim,
                        a_w.zip(a_b),
                    )?;
                    let x_a = xa.expect("active audio state");
                    let dt_val = dta.expect("active audio dt");
                    res.push(ops.add(x_a, ops.scale_by(a_pred, dt_val)?)?);
                }
                Ok(res)
            },
        )
        .await?;

    let mut it = outs.into_iter();
    if update_v {
        *cur_v = it.next().expect("updated video latent");
    }
    if update_a {
        *cur_a = it.next().expect("updated audio latent");
    }
    Ok(())
}

/// Execute single-GPU MiniMax-H3 denoising with 3-tier [`strassen::KvCache`] for the unprotected
/// conditioning video span `U = [p_len..target_v_start)` (`guide_video` / `carried_video` /
/// `<Video k>`), running full bidirectional capture on `start_step` (and optional
/// `cond_opt.kv_refresh_step`) and live `[P | TV]` with overlapped `prefetch_layer(i + 1)` +
/// asymmetric Sol block-sparse attention on cached steps (`cr-577` / `cr-578`).
#[allow(clippy::too_many_arguments)]
async fn denoise_h3_ref2va_with_kv_cache<'r>(
    req: &mut Request<'r>,
    cfg: &MinimaxH3Config,
    plan: &Ref2VaPackedPlan,
    schedule: &H3DualSchedule,
    stage: &LocalRef2VaStage,
    geom: H3KvCacheGeometry,
    static_dev: Option<&Tensor<'r>>,
    pad_dev: Option<&Tensor<'r>>,
    mut cur_v: Tensor<'r>,
    mut cur_a: Tensor<'r>,
    cos_full_dev: &Tensor<'r>,
    sin_full_dev: &Tensor<'r>,
    full_phase_segments: &[H3PackedSegment],
    full_per_step_segments: &[Vec<H3PackedSegment>],
    pdd8_heads: Option<&PddOutputHeads>,
    adaln_source: &H3AdalnSource,
    attn_policy: &AttentionPolicy,
    outlier_key_blocks: &[bool],
    block_norm_weights: Option<&[(Vec<f32>, Vec<f32>)]>,
    cond_opt: &H3CondOptConfig,
    kv_policy: KvResidencyPolicy,
    ff_stripes_capture: usize,
    report_steps: bool,
    step_lo: usize,
    step_hi: usize,
    resumable: bool,
) -> AuthorResult<H3DenoiseOutcome> {
    let num_steps = schedule.num_evaluations();
    let h = cfg.hidden_size as usize;
    let a_dim = cfg.audio_in_channels as usize;
    let half = cfg.rotary_dim() / 2;
    let fold_norm_weights = block_norm_weights.is_some();
    let target_v_len = stage.video_shard.local_row_count;
    let target_a_len = stage.audio_shard.local_row_count;
    let total_a_rows = plan.target_audio_rows();

    let (live_phase_segments, live_per_step_segments) = build_phase_segments_for_indices(
        plan,
        step_lo,
        step_hi,
        &geom.live_global_indices,
        0,
    )
    .map_err(|e| invalid_op("build_phase_segments_for_indices", e))?;

    let mut cos_live = Vec::with_capacity(geom.live_len * half);
    let mut sin_live = Vec::with_capacity(geom.live_len * half);
    cos_live.extend_from_slice(&stage.rope_cos[..geom.p_len * half]);
    cos_live.extend_from_slice(&stage.rope_cos[geom.target_v_start * half..geom.full_len * half]);
    sin_live.extend_from_slice(&stage.rope_sin[..geom.p_len * half]);
    sin_live.extend_from_slice(&stage.rope_sin[geom.target_v_start * half..geom.full_len * half]);
    let cos_live_dev = req
        .import(HostTensor::from_f32(&cos_live, vec![geom.live_len, half])?)
        .await?;
    let sin_live_dev = req
        .import(HostTensor::from_f32(&sin_live, vec![geom.live_len, half])?)
        .await?;

    let ff_stripes_live = req
        .memory_phase(MemoryPhase::PreDenoise {
            rows: geom.live_len,
            ffn_dim: cfg.ffn_dim as usize,
        })
        .ffn_row_stripes;

    let kv_cfg = KvCacheConfig::new(cfg.num_layers)
        .with_storage_dtype(cond_opt.kv_storage_dtype)
        .with_scale_granularity(KvScaleGranularity::PerHead)
        .with_seq_axis(1)
        .with_policy(kv_policy)
        .with_disk_spill(true)
        .with_encrypt_disk(true)
        .with_staging_slots(2);
    let mut kv_cache = req.create_kv_cache(kv_cfg)?;

    let (full_tv_spans, full_ta_spans) = collect_target_output_spans(&stage.pack_runs);
    let (live_tv_spans, live_ta_spans) = collect_target_output_spans(&geom.live_pack_runs);

    tracing::info!(
        start_step = step_lo,
        total_steps = num_steps,
        full_seq_len = geom.full_len,
        live_seq_len = geom.live_len,
        protected_prefix = geom.p_len,
        cached_cond_tokens = geom.u_len,
        kv_storage = ?cond_opt.kv_storage_dtype,
        ?kv_policy,
        kv_refresh_step = ?cond_opt.kv_refresh_step,
        ff_stripes_capture,
        ff_stripes_live,
        fold_norm_weights,
        "MiniMax-H3 3-tier KvCache DiT execution geometry"
    );
    // Something else holds the room after all: the video goes on without the cache.
    let give_up = |cache: &mut KvCache<'r>, s_idx: usize, err: AuthorError| {
        if !err.is_oom() {
            return Err(err);
        }
        tracing::warn!(step = s_idx, error = %err, "the clip's K/V cache is given up, as there's no room for it after all");
        cache.clear()
    };

    let t_run = Instant::now();
    let (mut caches, mut kv_populated) = (true, false);
    let mut capture_steps = 0usize;
    let mut cached_steps = 0usize;

    let mut s_idx = step_lo;
    while s_idx < step_hi {
        let rel = s_idx - step_lo;
        req.check_cancelled()?;
        let is_capture = !kv_populated || cond_opt.kv_refresh_step == Some(s_idx);
        let mut write_kv = caches && is_capture && s_idx + 1 < step_hi;

        let slot_ts = &plan.row_timestep_plan[s_idx].unique_timesteps;
        let tv = schedule.video.timesteps[s_idx];
        let ta = schedule.audio.timesteps[s_idx];
        let step_segs = if is_capture {
            &full_per_step_segments[rel]
        } else {
            &live_per_step_segments[rel]
        };
        let (adaln_h, norm_h) = adaln_source
            .pack_step_tensors_with_norms(
                cfg.num_layers,
                h,
                step_segs,
                slot_ts,
                &[tv, ta],
                DType::Bf16,
                block_norm_weights,
            )
            .map_err(|e| invalid_op("pack_step_tensors_with_norms", e))?;
        let adaln_dev = req.import(adaln_h).await?;
        let norm_out_dev = req.import(norm_h).await?;

        let active_pack_runs = if is_capture {
            &stage.pack_runs
        } else {
            &geom.live_pack_runs
        };
        let need_static = active_pack_runs
            .iter()
            .any(|r| matches!(r, H3PackRun::Static { .. }));
        let mut cur = req
            .compute(
                &(
                    &cur_v,
                    (target_a_len > 0).then_some(&cur_a),
                    need_static.then_some(static_dev).flatten(),
                    is_capture.then_some(pad_dev).flatten(),
                ),
                |ops, (v_in, a_in, st_in, p_in)| {
                    let (packed, _, _) = pack_h3_ref2va_step_inputs(
                        ops,
                        cfg,
                        active_pack_runs,
                        target_v_len,
                        target_a_len,
                        DType::Bf16,
                        v_in,
                        a_in,
                        st_in,
                        p_in,
                    )?;
                    Ok(packed)
                },
            )
            .await?;

        let block_spec = H3DitBlockSpec {
            segments: if is_capture {
                full_phase_segments.to_vec()
            } else {
                live_phase_segments.to_vec()
            },
            step_idx: s_idx,
            total_steps: num_steps,
            global_seq_len: geom.full_len,
            protected_prefix: geom.p_len,
            attn_policy: attn_policy.clone(),
            outlier_key_blocks: outlier_key_blocks.to_vec(),
            sequence_parallel: false,
            ff_stripes: if is_capture {
                ff_stripes_capture
            } else {
                ff_stripes_live
            },
            fold_norm_weights,
        };

        if is_capture {
            capture_steps += 1;
            for blk_idx in 0..cfg.num_layers {
                if write_kv {
                    let filled = req
                        .compute_many(
                            &(&cur, &adaln_dev, cos_full_dev, sin_full_dev),
                            |ops, (x, ad, c, s)| {
                                let (h_out, kv_opt) = forward_h3_single_dit_block(
                                    ops,
                                    cfg,
                                    &block_spec,
                                    blk_idx,
                                    x,
                                    ad,
                                    c,
                                    s,
                                    H3BlockKvMode::Capture {
                                        u_start: geom.p_len,
                                        u_len: geom.u_len,
                                    },
                                )?;
                                let (k_u, v_u) = kv_opt.expect("Capture mode returns (k_u, v_u)");
                                Ok(vec![h_out, k_u, v_u])
                            },
                        )
                        .await;
                    #[cfg(test)]
                    let filled = tests::full_card_at(s_idx, blk_idx, "compute").and(filled);
                    let computed = filled.is_ok();
                    let kept = filled.and_then(|mut outs| {
                        let v_u = outs.pop().expect("v_u");
                        let k_u = outs.pop().expect("k_u");
                        // Drop the previous block's full-sequence activation (`cur`) BEFORE encoding
                        // and writing `(k_u, v_u)` into `kv_cache`, immediately freeing ~1.5-2.7 GiB
                        // of VRAM headroom for on-GPU FP8 quantization.
                        cur = outs.pop().expect("h_out");
                        #[cfg(test)]
                        tests::full_card_at(s_idx, blk_idx, "write")?;
                        kv_cache.write_layer(blk_idx, &k_u, &v_u)
                    });
                    if let Err(err) = kept {
                        give_up(&mut kv_cache, s_idx, err)?;
                        (caches, kv_populated, write_kv) = (false, false, false);
                    }
                    if computed {
                        continue;
                    }
                }
                cur = req
                    .compute(
                        &(&cur, &adaln_dev, cos_full_dev, sin_full_dev),
                        |ops, (x, ad, c, s)| {
                            let (h_out, _) = forward_h3_single_dit_block(
                                ops,
                                cfg,
                                &block_spec,
                                blk_idx,
                                x,
                                ad,
                                c,
                                s,
                                H3BlockKvMode::None,
                            )?;
                            Ok(h_out)
                        },
                    )
                    .await?;
            }
            if write_kv {
                kv_populated = true;
            }
        } else {
            let passed = async {
                kv_cache.prefetch_layer(0)?;
                for blk_idx in 0..cfg.num_layers {
                    #[cfg(test)]
                    tests::full_card_at(s_idx, blk_idx, "read")?;
                    let (k_u, v_u) = kv_cache.read_layer(blk_idx)?;
                    if blk_idx + 1 < cfg.num_layers {
                        kv_cache.prefetch_layer(blk_idx + 1)?;
                    }
                    cur = req
                        .compute(
                            &(
                                (&cur, &adaln_dev),
                                (&cos_live_dev, &sin_live_dev),
                                (&k_u, &v_u),
                            ),
                            |ops, ((x, ad), (c, s), (ku, vu))| {
                                let (h_out, _) = forward_h3_single_dit_block(
                                    ops,
                                    cfg,
                                    &block_spec,
                                    blk_idx,
                                    x,
                                    ad,
                                    c,
                                    s,
                                    H3BlockKvMode::Reuse {
                                        p_len: geom.p_len,
                                        k_u: ku,
                                        v_u: vu,
                                    },
                                )?;
                                Ok(h_out)
                            },
                        )
                        .await?;
                }
                Ok::<_, AuthorError>(())
            };
            if let Err(err) = passed.await {
                give_up(&mut kv_cache, s_idx, err)?;
                (caches, kv_populated) = (false, false);
                // The same step again, as a whole one.
                continue;
            }
            cached_steps += 1;
        }

        let dt_v = euler_dt(
            schedule.video.sigmas[s_idx],
            schedule.video.sigmas[s_idx + 1],
            tv,
        );
        let dt_a = euler_dt(
            schedule.audio.sigmas[s_idx],
            schedule.audio.sigmas[s_idx + 1],
            ta,
        );
        let (tv_spans, ta_spans) = if is_capture {
            (full_tv_spans.as_slice(), full_ta_spans.as_slice())
        } else {
            (live_tv_spans.as_slice(), live_ta_spans.as_slice())
        };
        run_h3_step_velocity_euler(
            req,
            cfg,
            &cur,
            &mut cur_v,
            &mut cur_a,
            &norm_out_dev,
            tv_spans,
            ta_spans,
            target_v_len,
            target_a_len,
            dt_v,
            dt_a,
            pdd8_heads,
            s_idx,
        )
        .await?;
        drop((cur, adaln_dev, norm_out_dev));

        if report_steps {
            req.sampled(s_idx + 1, num_steps, "denoising", resumable);
        }
        if resumable
            && matches!(
                req.check_yield_at_step(s_idx, num_steps)?,
                YieldCheck::YieldNow
            )
        {
            drop(kv_cache);
            let target_video_f32 = if target_v_len > 0 {
                req.readback(&cur_v).await?.to_f32()?
            } else {
                Vec::new()
            };
            let target_audio_f32 = if target_a_len > 0 {
                req.readback(&cur_a).await?.to_f32()?
            } else {
                Vec::new()
            };
            return Ok(H3DenoiseOutcome::Paused {
                next_step: s_idx + 1,
                total_steps: num_steps,
                target_video_f32,
                target_audio_f32,
            });
        }
        s_idx += 1;
    }

    let kv_stats = kv_cache.stats().ok();
    // Release all Tier 0 VRAM / Tier 1 pinned host RAM / Tier 2 ephemeral disk files immediately
    // BEFORE latent readback and VAE decode.
    drop(kv_cache);

    let target_video_f32 = if target_v_len > 0 {
        req.readback(&cur_v).await?.to_f32()?
    } else {
        Vec::new()
    };
    let target_audio_f32 = if target_a_len > 0 {
        req.readback(&cur_a).await?.to_f32()?
    } else {
        Vec::new()
    };

    tracing::info!(
        capture_steps,
        cached_steps,
        vram_layers = kv_stats.as_ref().map_or(0, |s| s.vram_layers),
        host_layers = kv_stats.as_ref().map_or(0, |s| s.host_layers),
        disk_layers = kv_stats.as_ref().map_or(0, |s| s.disk_layers),
        prefetch_hits = kv_stats.as_ref().map_or(0, |s| s.prefetch_hits),
        prefetch_misses = kv_stats.as_ref().map_or(0, |s| s.prefetch_misses),
        elapsed_ms = format_args!("{:.1}", t_run.elapsed().as_secs_f64() * 1000.0),
        "MiniMax-H3 3-tier KvCache denoising complete"
    );

    Ok(H3DenoiseOutcome::Completed(H3DenoiseOutput {
        target_video_f32,
        target_audio_f32,
        target_audio_rows: total_a_rows,
        target_audio_cols: a_dim,
    }))
}

/// Resumable MiniMax-H3 audio+video denoising starting at `start_step` (`0..num_steps`),
/// checking [`Request::check_yield_at_step`] after each step when `resumable == true` and
/// preserving exact `sol_dense_steps` / sparse-window semantics across step-boundary pause &
/// resume (`cr-497`).
#[allow(clippy::too_many_arguments)]
pub async fn denoise_h3_ref2va_resumable_on_request<'r>(
    req: &mut Request<'r>,
    cfg: &MinimaxH3Config,
    plan: &Ref2VaPackedPlan,
    schedule: &H3DualSchedule,
    text_cond: H3TextCondInput<'_, 'r>,
    pdd8_heads: Option<&PddOutputHeads>,
    adaln_source: &H3AdalnSource,
    attn_policy: &AttentionPolicy,
    outlier_key_blocks: &[bool],
    block_norm_weights: Option<&[(Vec<f32>, Vec<f32>)]>,
    cond_opt: &H3CondOptConfig,
    report_steps: bool,
    start_step: usize,
    resumable: bool,
) -> AuthorResult<H3DenoiseOutcome> {
    let num_steps = schedule.num_evaluations();
    let h = cfg.hidden_size as usize;
    let v_dim = cfg.video_patch_dim() as usize;
    let a_dim = cfg.audio_in_channels as usize;
    let t_dim = cfg.text_dim as usize;
    let half = cfg.rotary_dim() / 2;
    let rank_cfg = req.distributed().rank();
    let is_sp = rank_cfg.is_distributed();

    if start_step > num_steps {
        return Err(AuthorError::InvalidOp {
            op: "denoise_h3_ref2va_resumable_on_request".into(),
            detail: format!("start_step {start_step} exceeds total steps {num_steps}"),
        });
    }
    if start_step == num_steps {
        if is_sp && rank_cfg.rank != 0 {
            return Ok(H3DenoiseOutcome::FollowerCompleted);
        }
        return Ok(H3DenoiseOutcome::Completed(H3DenoiseOutput {
            target_video_f32: plan.target_video_slice().to_vec(),
            target_audio_f32: plan.target_audio_slice().to_vec(),
            target_audio_rows: plan.target_audio_rows(),
            target_audio_cols: a_dim,
        }));
    }

    let step_lo = start_step;
    let step_hi = num_steps;
    let mut cur_target_video = plan.target_video_slice().to_vec();
    let mut cur_target_audio = plan.target_audio_slice().to_vec();
    let total_v_rows = plan.target_video_rows();
    let total_a_rows = plan.target_audio_rows();

    let text_rows = plan.text_indices.len();
    let text_dev_opt: Option<Tensor<'r>> = if text_rows > 0 {
        match text_cond {
            H3TextCondInput::Device(t) => {
                if t.shape().len() == 3 && t.shape()[0] == 1 {
                    Some(
                        req.compute(t, |ops, x| ops.reshape(x, &[text_rows, t_dim]))
                            .await?,
                    )
                } else {
                    Some(t.clone())
                }
            }
            H3TextCondInput::HostBf16(bytes) => {
                let ht = HostTensor::from_raw(
                    TensorDesc::contiguous(vec![text_rows, t_dim], DType::Bf16),
                    bytes.to_vec(),
                )?;
                Some(req.import(ht).await?)
            }
        }
    } else {
        None
    };

    let fold_norm_weights = block_norm_weights.is_some();

    let stage = build_local_ref2va_stage(cfg, plan, rank_cfg)
        .map_err(|e| invalid_op("build_local_ref2va_stage", e))?;

    // 1. Project rank-local static rows (`token_refiner` + `proj_in(cond_v)` + `audio_proj_in(cond_a)`)
    //    100% on-device directly into `static_dev` (ZERO D2H/H2D copy!).
    let static_dev: Option<Tensor<'r>> = if !stage.static_runs.is_empty() {
        let cond_v_dev = if plan.num_condition_video_rows > 0 {
            Some(
                req.import(HostTensor::from_f32(
                    plan.condition_video_slice(),
                    vec![plan.num_condition_video_rows, v_dim],
                )?)
                .await?,
            )
        } else {
            None
        };
        let cond_a_dev = if plan.num_condition_audio_rows > 0 {
            Some(
                req.import(HostTensor::from_f32(
                    plan.condition_audio_slice(),
                    vec![plan.num_condition_audio_rows, a_dim],
                )?)
                .await?,
            )
        } else {
            None
        };
        let static_runs = stage.static_runs.clone();
        Some(
            req.compute(
                &(
                    text_dev_opt.as_ref(),
                    cond_v_dev.as_ref(),
                    cond_a_dev.as_ref(),
                ),
                |ops, (td, cvd, cad)| {
                    forward_h3_project_static_rows(
                        ops,
                        cfg,
                        &static_runs,
                        DType::Bf16,
                        td,
                        cvd,
                        cad,
                    )
                },
            )
            .await?,
        )
    } else {
        None
    };
    drop(text_dev_opt);

    // 2. Pack rank-local initial `(video, audio)` state slices, RoPE, and step-invariant
    //    AdaLN + optional PDD-8 head tensor tables onto `MultiStreamSampler`.
    let mem = req.memory_phase(MemoryPhase::PreDenoise {
        rows: stage.s_r,
        ffn_dim: cfg.ffn_dim as usize,
    });
    let ff_stripes = mem.ffn_row_stripes;
    let effective_vram = mem.vram_budget_bytes;
    let target_v_len = stage.video_shard.local_row_count;
    let target_a_len = stage.audio_shard.local_row_count;

    let local_v_init = if target_v_len > 0 {
        stage
            .video_shard
            .gather_local_rows_f32(&cur_target_video, v_dim)
    } else {
        vec![0.0_f32; v_dim]
    };
    let local_a_init = if target_a_len > 0 {
        stage
            .audio_shard
            .gather_local_rows_f32(&cur_target_audio, a_dim)
    } else {
        vec![0.0_f32; a_dim]
    };
    let init_v = req
        .import(HostTensor::from_f32(
            &local_v_init,
            vec![target_v_len.max(1), v_dim],
        )?)
        .await?;
    let init_a = req
        .import(HostTensor::from_f32(
            &local_a_init,
            vec![target_a_len.max(1), a_dim],
        )?)
        .await?;
    let pad_dev = if stage.pad_len > 0 {
        Some(
            req.import(HostTensor::zeros(TensorDesc::contiguous(
                vec![stage.pad_len, h],
                DType::Bf16,
            ))?)
            .await?,
        )
    } else {
        None
    };
    let cos_dev = req
        .import(HostTensor::from_f32(&stage.rope_cos, vec![stage.s_r, half])?)
        .await?;
    let sin_dev = req
        .import(HostTensor::from_f32(&stage.rope_sin, vec![stage.s_r, half])?)
        .await?;

    let (r_start, r_end) = stage.local_packed_range;
    let (phase_segments, per_step_segments) =
        build_phase_local_segments(plan, step_lo, step_hi, r_start, r_end, stage.pad_len)
            .map_err(|e| invalid_op("build_phase_local_segments", e))?;

    // `strassen::KvCache` path for single-GPU runs with clean unprotected conditioning video
    // tokens (`[P | U | TV]`) with room for the cache beside the model. Multi-GPU
    // Ulysses, T2V/I2V, short clips, `Exact` profile, 1-step resumes and clips without that room
    // fall through cleanly to `Request::sample_streams` while preserving PCRG + uniform Sol.
    let low_vram_cap =
        effective_vram > 0 && effective_vram <= 8 * (1u64 << 30) + 512 * (1u64 << 20);
    let ff_stripes = if low_vram_cap {
        ff_stripes.max(8)
    } else {
        ff_stripes
    };
    let whole_step = H3DitBlockSpec {
        segments: phase_segments.to_vec(),
        step_idx: step_lo,
        total_steps: num_steps,
        global_seq_len: stage.global_seq,
        protected_prefix: plan.protected_prefix(),
        attn_policy: attn_policy.clone(),
        outlier_key_blocks: outlier_key_blocks.to_vec(),
        sequence_parallel: false,
        ff_stripes,
        fold_norm_weights,
    };
    if (effective_vram == 0 || effective_vram > cond_opt.kv_min_vram_bytes)
        && let Some(kv_geom) = try_prepare_h3_kv_cache_geometry(cfg, plan, &stage, cond_opt, step_lo, step_hi, is_sp)
        && let Some(place) = h3_kv_cache_place(req, cfg, &whole_step, &kv_geom, cond_opt.kv_storage_dtype)?
    {
        let kv_policy = if cond_opt.kv_policy == KvResidencyPolicy::Auto { place } else { cond_opt.kv_policy };
        return denoise_h3_ref2va_with_kv_cache(
            req,
            cfg,
            plan,
            schedule,
            &stage,
            kv_geom,
            static_dev.as_ref(),
            pad_dev.as_ref(),
            init_v,
            init_a,
            &cos_dev,
            &sin_dev,
            &phase_segments,
            &per_step_segments,
            pdd8_heads,
            adaln_source,
            attn_policy,
            outlier_key_blocks,
            block_norm_weights,
            cond_opt,
            kv_policy,
            ff_stripes,
            report_steps,
            step_lo,
            step_hi,
            resumable,
        )
        .await;
    }

    let run_steps = step_hi - step_lo;
    let mut adaln_rows = Vec::with_capacity(run_steps);
    let mut norm_rows = Vec::with_capacity(run_steps);
    let mut regimes = Vec::with_capacity(run_steps);
    let mut regime_rep_step = [step_lo, step_lo];
    let mut seen_regime = [false, false];

    for (rel, s_idx) in (step_lo..step_hi).enumerate() {
        let slot_ts = &plan.row_timestep_plan[s_idx].unique_timesteps;
        let tv = schedule.video.timesteps[s_idx];
        let ta = schedule.audio.timesteps[s_idx];
        let (adaln_h, norm_h) = adaln_source
            .pack_step_tensors_with_norms(
                cfg.num_layers,
                h,
                &per_step_segments[rel],
                slot_ts,
                &[tv, ta],
                DType::Bf16,
                block_norm_weights,
            )
            .map_err(|e| invalid_op("pack_step_tensors_with_norms", e))?;
        adaln_rows.push(adaln_h);
        norm_rows.push(norm_h);

        let in_sparse = attn_policy.backend.is_sparse()
            && s_idx >= attn_policy.dense_first_steps
            && s_idx + attn_policy.dense_last_steps < num_steps;
        let regime = usize::from(in_sparse);
        if !seen_regime[regime] {
            seen_regime[regime] = true;
            regime_rep_step[regime] = s_idx;
        }
        regimes.push(regime as u32);
    }

    let has_audio_stream = total_a_rows > 0;
    let video_sched = StreamUpdateSchedule::from_dataward_euler(
        &schedule.video.sigmas[step_lo..=step_hi],
        &schedule.video.timesteps[step_lo..step_hi],
    )?;
    let streams = if has_audio_stream {
        let audio_sched = StreamUpdateSchedule::from_dataward_euler(
            &schedule.audio.sigmas[step_lo..=step_hi],
            &schedule.audio.timesteps[step_lo..step_hi],
        )?;
        vec![video_sched, audio_sched]
    } else {
        vec![video_sched]
    };
    let mut sampler = MultiStreamSampler::new(streams)?
        .with_step_regimes(regimes)?
        .with_step_window(step_lo, num_steps)?
        .with_progress_stage(report_steps.then_some("denoising"))
        .with_tensor_table("adaln", adaln_rows)?
        .with_tensor_table("norm_out", norm_rows)?;

    let has_pdd_heads = pdd8_heads.is_some();
    if let Some(heads) = pdd8_heads {
        let mut vws = Vec::with_capacity(run_steps);
        let mut vbs = Vec::with_capacity(run_steps);
        let mut aws = Vec::with_capacity(if has_audio_stream { run_steps } else { 0 });
        let mut abs = Vec::with_capacity(if has_audio_stream { run_steps } else { 0 });
        for s_idx in step_lo..step_hi {
            let (vw, vb) = heads
                .video
                .head_params(s_idx)
                .map_err(|e| invalid_op("h3_pdd_heads", e))?;
            vws.push(HostTensor::from_f32(vw, vec![v_dim, h])?);
            vbs.push(HostTensor::from_f32(vb, vec![v_dim])?);
            if has_audio_stream {
                let (aw, ab) = heads
                    .audio
                    .head_params(s_idx)
                    .map_err(|e| invalid_op("h3_pdd_heads", e))?;
                aws.push(HostTensor::from_f32(aw, vec![a_dim, h])?);
                abs.push(HostTensor::from_f32(ab, vec![a_dim])?);
            }
        }
        sampler = sampler
            .with_tensor_table("pdd_vw", vws)?
            .with_tensor_table("pdd_vb", vbs)?;
        if has_audio_stream {
            sampler = sampler
                .with_tensor_table("pdd_aw", aws)?
                .with_tensor_table("pdd_ab", abs)?;
        }
    }

    // 3. Execute on-device denoising strictly via `Request::sample_streams`
    //    (at most 2 recorded graphs -> 51/51 distributed CUDA Graphlets!).
    let protected_prefix = plan.protected_prefix();
    tracing::info!(
        start_step = step_lo,
        total_steps = num_steps,
        seq_len = stage.s_r,
        protected_prefix,
        effective_vram_mib = effective_vram >> 20,
        ff_stripes,
        fold_norm_weights,
        "MiniMax-H3 DiT execution geometry"
    );

    let t_run = Instant::now();
    let cond = (static_dev.as_ref(), pad_dev.as_ref(), &cos_dev, &sin_dev);
    let init_streams = if has_audio_stream {
        vec![init_v, init_a]
    } else {
        vec![init_v]
    };
    let (finals, paused_info) = if resumable {
        match req
            .sample_streams_resumable(
                init_streams,
                &sampler,
                &cond,
                |ops, xs, st, c| {
                    h3_ref2va_step_predict(
                        ops,
                        cfg,
                        &phase_segments,
                        &stage.pack_runs,
                        regime_rep_step,
                        num_steps,
                        stage.global_seq,
                        protected_prefix,
                        attn_policy,
                        outlier_key_blocks,
                        is_sp,
                        ff_stripes,
                        fold_norm_weights,
                        has_pdd_heads,
                        target_v_len,
                        target_a_len,
                        xs,
                        st,
                        c,
                    )
                },
            )
            .await?
        {
            SampleOutcome::Completed(ts) => (ts, None),
            SampleOutcome::Paused {
                state_tensors,
                next_step,
                total_steps,
            } => (state_tensors, Some((next_step, total_steps))),
        }
    } else {
        let ts = req
            .sample_streams(init_streams, &sampler, &cond, |ops, xs, st, c| {
                h3_ref2va_step_predict(
                    ops,
                    cfg,
                    &phase_segments,
                    &stage.pack_runs,
                    regime_rep_step,
                    num_steps,
                    stage.global_seq,
                    protected_prefix,
                    attn_policy,
                    outlier_key_blocks,
                    is_sp,
                    ff_stripes,
                    fold_norm_weights,
                    has_pdd_heads,
                    target_v_len,
                    target_a_len,
                    xs,
                    st,
                    c,
                )
            })
            .await?;
        (ts, None)
    };

    let local_v_out = if target_v_len > 0 {
        req.readback(&finals[0]).await?.to_f32()?
    } else {
        Vec::new()
    };
    let local_a_out = if has_audio_stream && target_a_len > 0 {
        req.readback(&finals[1]).await?.to_f32()?
    } else {
        Vec::new()
    };

    tracing::info!(
        steps = run_steps,
        paused = paused_info.is_some(),
        elapsed_ms = format_args!("{:.1}", t_run.elapsed().as_secs_f64() * 1000.0),
        "MiniMax-H3 pure #[entrypoint] sample_streams complete"
    );

    // Gather target outputs across Ulysses ranks (or take directly on 1 GPU).
    if let Some(gathered_v) =
        stage
            .video_shard
            .gather_all_f32(req, &local_v_out, total_v_rows, v_dim)?
    {
        cur_target_video = gathered_v;
    }
    if has_audio_stream
        && let Some(gathered_a) =
            stage
                .audio_shard
                .gather_all_f32(req, &local_a_out, total_a_rows, a_dim)?
    {
        cur_target_audio = gathered_a;
    }

    if let Some((next_step, total_steps)) = paused_info {
        if is_sp && rank_cfg.rank != 0 {
            return Ok(H3DenoiseOutcome::FollowerPaused {
                next_step,
                total_steps,
            });
        }
        return Ok(H3DenoiseOutcome::Paused {
            next_step,
            total_steps,
            target_video_f32: cur_target_video,
            target_audio_f32: cur_target_audio,
        });
    }

    if is_sp && rank_cfg.rank != 0 {
        return Ok(H3DenoiseOutcome::FollowerCompleted);
    }
    Ok(H3DenoiseOutcome::Completed(H3DenoiseOutput {
        target_video_f32: cur_target_video,
        target_audio_f32: cur_target_audio,
        target_audio_rows: total_a_rows,
        target_audio_cols: a_dim,
    }))
}

/// Schedule-scoped hoisted AdaLN modulation tables computed ONCE pre-step-0 for `Full` modulation
/// checkpoints (`time_embedder` + `norm_out.linear` + per-block `adaln_proj.linear`), cached
/// automatically across warm requests via `Request::compute(...).reusable()` and atomically
/// invalidated whenever adapter overlays change!
#[derive(Debug, Clone)]
pub struct PrecomputedAdalnTables {
    pub hidden_size: usize,
    pub timestep_to_idx: BTreeMap<u32, usize>,
    pub norm_out_f32: Vec<f32>,
    pub pair_to_row: BTreeMap<(usize, u8), usize>,
    pub block_rows_f32: Vec<Vec<f32>>,
}

impl PrecomputedAdalnTables {
    pub async fn compute_on_request(
        req: &mut Request<'_>,
        slot: &str,
        cfg: &MinimaxH3Config,
        required_timesteps: &[f32],
        required_pairs: &[(f32, u8)],
        act_dtype: DType,
    ) -> AuthorResult<Self> {
        let h = cfg.hidden_size as usize;
        let f_dim = cfg.freq_dim as usize;
        let mut timestep_to_idx = BTreeMap::new();
        let mut unique_t = Vec::new();
        for &tv in required_timesteps
            .iter()
            .chain(required_pairs.iter().map(|(t, _)| t))
        {
            let bits = canonical_f32_bits(tv);
            if let std::collections::btree_map::Entry::Vacant(e) = timestep_to_idx.entry(bits) {
                let idx = unique_t.len();
                e.insert(idx);
                unique_t.push(tv);
            }
        }
        let mut active_pairs: Vec<(usize, u8)> = Vec::with_capacity(required_pairs.len());
        for &(tv, tag) in required_pairs {
            if usize::from(tag) >= 3 {
                return Err(AuthorError::InvalidOp {
                    op: "PrecomputedAdalnTables::compute_on_request".into(),
                    detail: format!("invalid MiniMax-H3 modality tag {tag}"),
                });
            }
            active_pairs.push((timestep_to_idx[&canonical_f32_bits(tv)], tag));
        }
        active_pairs.sort_unstable();
        active_pairs.dedup();
        let pair_to_row: BTreeMap<(usize, u8), usize> = active_pairs
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, i))
            .collect();
        let num_t = unique_t.len();
        if num_t == 0 {
            return Ok(Self {
                hidden_size: h,
                timestep_to_idx,
                norm_out_f32: Vec::new(),
                pair_to_row,
                block_rows_f32: vec![Vec::new(); cfg.num_layers],
            });
        }

        let mut sin_f32 = Vec::with_capacity(num_t * f_dim);
        for &tv in &unique_t {
            sin_f32.extend_from_slice(&timestep_sinusoidal_f32(tv, f_dim));
        }
        let sin_dev = req
            .import(HostTensor::from_f32_as(
                &sin_f32,
                vec![num_t, f_dim],
                act_dtype,
            )?)
            .await?;
        let slot_name = slot.to_owned();
        let outs = req
            .reusable()
            .compute_many(&sin_dev, |ops, x| {
                let sc = ops.slot(&slot_name)?;
                let (t, n) = forward_h3_adaln_time_embed(&sc, cfg, x)?;
                Ok(vec![t, n])
            })
            .await?;
        let mut it = outs.into_iter();
        let temb_dev = it.next().expect("temb");
        let norm_out_dev = it.next().expect("norm_out");
        let norm_out_f32 = req.readback(&norm_out_dev).await?.to_f32()?;

        let mut block_rows_f32 = Vec::with_capacity(cfg.num_layers);
        if active_pairs.is_empty() {
            block_rows_f32.resize_with(cfg.num_layers, Vec::new);
        } else {
            // Chunk blocks into groups of 5 (<= 10 reusable entries + 1 time_embed <= 32 max
            // cache entries!) and slice ONLY `active_pairs` inside `Ops<'g>` so warm requests hit
            // `AuthorSession`'s `.reusable()` cache in ~1 ms with ZERO weight loads!
            const BLOCK_CHUNK: usize = 5;
            let row_indices: Vec<usize> = active_pairs
                .iter()
                .map(|&(ti, tag)| ti * 3 + usize::from(tag))
                .collect();
            for chunk_start in (0..cfg.num_layers).step_by(BLOCK_CHUNK) {
                let chunk_end = (chunk_start + BLOCK_CHUNK).min(cfg.num_layers);
                let compact_devs = req
                    .reusable()
                    .compute_many(&temb_dev, |ops, x| {
                        let sc = ops.slot(&slot_name)?;
                        let mut out_list = Vec::with_capacity(chunk_end - chunk_start);
                        for blk_idx in chunk_start..chunk_end {
                            let proj = forward_h3_adaln_block_proj(&sc, cfg, blk_idx, x)?;
                            let mut slices = Vec::with_capacity(row_indices.len());
                            for &src_row in &row_indices {
                                slices.push(ops.slice(proj, 0, src_row, 1)?);
                            }
                            let compact = if slices.len() == 1 {
                                slices[0]
                            } else {
                                ops.concat(&slices, 0)?
                            };
                            out_list.push(compact);
                        }
                        Ok(out_list)
                    })
                    .await?;
                for dev in compact_devs {
                    block_rows_f32.push(req.readback(&dev).await?.to_f32()?);
                }
            }
        }

        Ok(Self {
            hidden_size: h,
            timestep_to_idx,
            norm_out_f32,
            pair_to_row,
            block_rows_f32,
        })
    }

    pub fn lookup_norm_out_row(&self, tv: f32) -> Result<&[f32]> {
        let idx = *self
            .timestep_to_idx
            .get(&canonical_f32_bits(tv))
            .ok_or_else(|| MinimaxH3Error::Schedule(format!("precomputed AdaLN missing t={tv}")))?;
        let stride = 2 * self.hidden_size;
        Ok(&self.norm_out_f32[idx * stride..(idx + 1) * stride])
    }

    pub fn lookup_block_row(&self, layer_idx: usize, tv: f32, tag: u8) -> Result<&[f32]> {
        let t_idx = *self
            .timestep_to_idx
            .get(&canonical_f32_bits(tv))
            .ok_or_else(|| MinimaxH3Error::Schedule(format!("precomputed AdaLN missing t={tv}")))?;
        let compact = *self
            .pair_to_row
            .get(&(t_idx, tag))
            .ok_or_else(|| {
                MinimaxH3Error::Schedule(format!("precomputed AdaLN missing (t={tv}, tag={tag})"))
            })?;
        let stride = 6 * self.hidden_size;
        Ok(&self.block_rows_f32[layer_idx][compact * stride..(compact + 1) * stride])
    }
}

/// Source of per-step AdaLN modulation tensors: hoisted precomputed tables (`Full`) or
/// pre-baked pruned side/checkpoint tables (`AdalnPruned`).
#[derive(Debug, Clone)]
pub enum H3AdalnSource {
    Precomputed(PrecomputedAdalnTables),
    Tables(Arc<AdalnPrunedHostTables>),
}

impl H3AdalnSource {
    /// Load pruned `norm_out.table` + `transformer_blocks.{i}.adaln_proj.table` directly out of
    /// a mounted [`CheckpointWeightStore`] slot (used by `AdalnPruned` image/video checkpoints).
    pub fn from_store_tables(
        store: &CheckpointWeightStore,
        slot: &str,
        layout: AdalnTableLayout,
        num_layers: usize,
        hidden_size: usize,
    ) -> Result<Self> {
        let norm_out_table = store
            .read_f32(slot, "norm_out.table")
            .map_err(|e| MinimaxH3Error::Config(format!("missing {slot}:norm_out.table: {e}")))?;
        let mut block_tables = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let key = format!("transformer_blocks.{i}.adaln_proj.table");
            let vals = store
                .read_f32(slot, &key)
                .map_err(|e| MinimaxH3Error::Config(format!("missing {slot}:{key}: {e}")))?;
            block_tables.push(vals);
        }
        let tbls = AdalnPrunedHostTables::new(layout, hidden_size, norm_out_table, block_tables)?;
        Ok(Self::Tables(Arc::new(tbls)))
    }

    /// Pack per-step `[num_layers, segments.len(), 6, H]` + `[norm_out_timesteps.len(), 2, H]`
    /// host tensors ready for `req.import`.
    pub fn pack_step_tensors(
        &self,
        num_layers: usize,
        hidden_size: usize,
        segments: &[H3PackedSegment],
        slot_timesteps: &[f32],
        norm_out_timesteps: &[f32],
        act_dtype: DType,
    ) -> Result<(HostTensor, HostTensor)> {
        self.pack_step_tensors_with_norms(
            num_layers,
            hidden_size,
            segments,
            slot_timesteps,
            norm_out_timesteps,
            act_dtype,
            None,
        )
    }

    /// Pack per-step AdaLN tensors, optionally pre-folding static `(norm1.weight, norm2.weight)`
    /// into `scale1`/`scale2` (`sc_eff = norm_w * (1 + sc) - 1`) so unweighted `NormWeight::None`
    /// unlocks Strassen Pass B (`fused_mod_quant`) and Pass E (`segmented_broadcast`).
    #[allow(clippy::too_many_arguments)]
    pub fn pack_step_tensors_with_norms(
        &self,
        num_layers: usize,
        hidden_size: usize,
        segments: &[H3PackedSegment],
        slot_timesteps: &[f32],
        norm_out_timesteps: &[f32],
        act_dtype: DType,
        block_norm_weights: Option<&[(Vec<f32>, Vec<f32>)]>,
    ) -> Result<(HostTensor, HostTensor)> {
        let mut norm_f32 = Vec::with_capacity(norm_out_timesteps.len() * 2 * hidden_size);
        for &tv in norm_out_timesteps {
            let row = match self {
                Self::Precomputed(p) => p.lookup_norm_out_row(tv)?,
                Self::Tables(t) => t.lookup_norm_out_row(tv)?,
            };
            norm_f32.extend_from_slice(row);
        }
        let norm_host = HostTensor::from_f32_as(
            &norm_f32,
            vec![norm_out_timesteps.len(), 2, hidden_size],
            act_dtype,
        )
        .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;

        let num_segs = segments.len();
        let mut blk_f32 = Vec::with_capacity(num_layers * num_segs * 6 * hidden_size);
        for layer_idx in 0..num_layers {
            let norms = block_norm_weights.and_then(|v| v.get(layer_idx));
            for seg in segments {
                let tv = *slot_timesteps.get(seg.t_slot).ok_or_else(|| {
                    MinimaxH3Error::Schedule(format!("segment t_slot {} out of bounds", seg.t_slot))
                })?;
                let row = match self {
                    Self::Precomputed(p) => p.lookup_block_row(layer_idx, tv, seg.tag)?,
                    Self::Tables(t) => t.lookup_block_row(layer_idx, tv, seg.tag)?,
                };
                if let Some((w1, w2)) = norms {
                    // `[sh1, sc1, g1, sh2, sc2, g2]`: fold `norm1.weight` into `sc1` and
                    // `norm2.weight` into `sc2` (`norm_w * (1 + sc) - 1`).
                    blk_f32.extend_from_slice(&row[0..hidden_size]);
                    for k in 0..hidden_size {
                        blk_f32.push(w1[k] * (1.0 + row[hidden_size + k]) - 1.0);
                    }
                    blk_f32.extend_from_slice(&row[2 * hidden_size..4 * hidden_size]);
                    for k in 0..hidden_size {
                        blk_f32.push(w2[k] * (1.0 + row[4 * hidden_size + k]) - 1.0);
                    }
                    blk_f32.extend_from_slice(&row[5 * hidden_size..6 * hidden_size]);
                } else {
                    blk_f32.extend_from_slice(row);
                }
            }
        }
        let blk_host = HostTensor::from_f32_as(
            &blk_f32,
            vec![num_layers, num_segs, 6, hidden_size],
            act_dtype,
        )
        .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;
        Ok((blk_host, norm_host))
    }
}

/// Derive the exact single-source-of-truth [`WeightManifest`] for `MiniMaxH3Transformer3DModel`
/// purely from `Ops::record` (638 canonical tensors, 313 quantizable linears).
pub fn derive_h3_video_dit_manifest(cfg: &MinimaxH3Config) -> Result<WeightManifest> {
    let probe = ProbeWeightResolver;
    let h = cfg.hidden_size as usize;
    let t_dim = cfg.text_dim as usize;
    let v_dim = cfg.video_patch_dim() as usize;
    let a_dim = cfg.audio_in_channels as usize;
    let half = cfg.rotary_dim() / 2;

    let refiner_g = Ops::record(
        &[("text", TensorDesc::contiguous(vec![2, t_dim], DType::Bf16))],
        &probe,
        |ops, xs| forward_h3_token_refiner(ops, cfg, xs[0]),
    )
    .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;

    let spec = H3Ref2VaStepSpec {
        blocks: H3DitBlockSpec {
            segments: vec![
                H3PackedSegment {
                    start: 0,
                    len: 2,
                    t_slot: 0,
                    tag: H3_TEXT_TAG,
                },
                H3PackedSegment {
                    start: 2,
                    len: 2,
                    t_slot: 1,
                    tag: H3_AUDIO_TAG,
                },
                H3PackedSegment {
                    start: 4,
                    len: 2,
                    t_slot: 0,
                    tag: H3_VIDEO_TAG,
                },
            ],
            step_idx: 0,
            total_steps: 1,
            global_seq_len: 6,
            protected_prefix: 2,
            attn_policy: AttentionPolicy::default(),
            outlier_key_blocks: vec![false; cfg.num_layers],
            sequence_parallel: false,
            ff_stripes: 1,
            fold_norm_weights: false,
        },
        pack_runs: vec![
            H3PackRun::Static { offset: 0, len: 2 },
            H3PackRun::TargetAudio { offset: 0, len: 2 },
            H3PackRun::TargetVideo { offset: 0, len: 2 },
        ],
        target_video_len: 2,
        target_audio_len: 2,
        update_video: true,
        update_audio: true,
        video_proj_name: None,
    };
    let step_g = Ops::record_multi(
        &[
            ("video", TensorDesc::contiguous(vec![2, v_dim], DType::F32)),
            ("audio", TensorDesc::contiguous(vec![2, a_dim], DType::F32)),
            ("static", TensorDesc::contiguous(vec![2, h], DType::Bf16)),
            (
                "adaln",
                TensorDesc::contiguous(vec![cfg.num_layers, 3, 6, h], DType::Bf16),
            ),
            ("norm_out", TensorDesc::contiguous(vec![2, 2, h], DType::Bf16)),
            ("cos", TensorDesc::contiguous(vec![6, half], DType::F32)),
            ("sin", TensorDesc::contiguous(vec![6, half], DType::F32)),
        ],
        &probe,
        |ops, xs| {
            let (vp, ap) = forward_h3_ref2va_dit_velocities(
                ops,
                cfg,
                &spec,
                xs[0],
                Some(xs[1]),
                Some(xs[2]),
                None,
                xs[3],
                xs[4],
                xs[5],
                xs[6],
                None,
                None,
            )?;
            Ok(vec![vp.expect("video velocity"), ap.expect("audio velocity")])
        },
    )
    .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;

    let mut graphs = vec![refiner_g, step_g];
    if cfg.modulation == MinimaxH3Modulation::Full {
        let adaln_g = Ops::record_multi(
            &[(
                "sin",
                TensorDesc::contiguous(vec![1, cfg.freq_dim as usize], DType::Bf16),
            )],
            &probe,
            |ops, xs| {
                let (temb, norm_out) = forward_h3_adaln_time_embed(ops, cfg, xs[0])?;
                let mut outs = vec![norm_out];
                for i in 0..cfg.num_layers {
                    outs.push(forward_h3_adaln_block_proj(ops, cfg, i, temb)?);
                }
                Ok(outs)
            },
        )
        .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;
        graphs.push(adaln_g);
    }

    let refs: Vec<&strassen::exec::OpGraph> = graphs.iter().collect();
    derive_manifest_from_graphs(&refs, Some("model"), crate::is_h3_quantizable_linear)
        .map_err(|e| MinimaxH3Error::Config(e.to_string()))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
    use strassen::author::{CheckpointWeightStore, HostTensor};
    use strassen::exec::ExecError;
    use strassen::{Engine, SmArch};
    use strassen_model::{HostAuthorSession, LocalRunHarness};

    use super::*;
    use crate::video_io::{gather_row_runs_f32, scatter_rank_shards_f32};

    fn tiny_refiner_cfg() -> MinimaxH3Config {
        let mut cfg = MinimaxH3Config::fl2va();
        cfg.num_layers = 0;
        cfg.num_refiner_layers = 0;
        cfg.hidden_size = 8;
        cfg.text_dim = 8;
        cfg.num_attention_heads = 1;
        cfg.attention_head_dim = 8;
        cfg.ffn_dim = 16;
        cfg
    }

    fn build_tiny_test_host(scale: f32) -> HostAuthorSession {
        let engine = Engine::cpu(SmArch::Sm89);
        let store = Arc::new(CheckpointWeightStore::new());
        let mut w = vec![0.0_f32; 64];
        for i in 0..8 {
            w[i * 8 + i] = scale;
        }
        store
            .insert_f32("model", "context_embedder.weight", [8, 8], &w)
            .unwrap();
        store
            .insert_f32("model", "context_embedder.bias", [8], &[0.0; 8])
            .unwrap();
        store
            .insert_f32("model", "token_refiner.final_norm.weight", [8], &[scale; 8])
            .unwrap();
        HostAuthorSession::open_cpu(engine, store)
            .unwrap()
            .with_default_slot("model")
    }

    fn run_static_proj_for_test(
        host: &mut HostAuthorSession,
        env: &mut strassen_model::InvocationEnv<'_>,
        cfg: &MinimaxH3Config,
        runs: &[H3StaticRun],
        text_in: &Option<HostTensor>,
    ) -> strassen_model::Result<HostTensor> {
        let arg = (cfg, runs, text_in);
        host.run_request_with(env, 1, &arg, |r, (c, sr, th)| {
            Box::pin(async move {
                let t_dev = match th {
                    Some(x) => Some(r.import(x.clone()).await?),
                    None => None,
                };
                let out_dev = r
                    .compute(&t_dev.as_ref(), |ops, td| {
                        forward_h3_project_static_rows(ops, c, sr, DType::Bf16, td, None, None)
                    })
                    .await?;
                r.readback(&out_dev).await
            })
        })
    }

    #[test]
    fn static_text_projection_alternates_distinct_checkpoints_without_cross_session_collision() {
        let cfg = tiny_refiner_cfg();
        let runs = vec![H3StaticRun::Text { offset: 0, len: 2 }];
        let text_in = Some(
            HostTensor::from_f32_as(
                &[
                    1.0, -0.5, 0.25, 2.0, -1.0, 0.5, 0.75, -0.25, 0.5, 1.5, -0.75, 0.25, 1.0, -0.5,
                    0.125, 0.5,
                ],
                vec![2, 8],
                DType::Bf16,
            )
            .unwrap(),
        );
        let mut harness = LocalRunHarness::new();

        // Cold controls on fresh stores (both loaded 3 tensors -> matching local revision == 3 and matching initial lora_epoch).
        let mut cold_host_a = build_tiny_test_host(1.0);
        let mut cold_host_b = build_tiny_test_host(3.0);
        assert_eq!(cold_host_a.store().revision(), 3);
        assert_eq!(cold_host_b.store().revision(), 3);
        assert_eq!(
            cold_host_a.store().lora_epoch(),
            cold_host_b.store().lora_epoch()
        );
        let cold_a = {
            let mut env = harness.env();
            run_static_proj_for_test(&mut cold_host_a, &mut env, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        let cold_b = {
            let mut env = harness.env();
            run_static_proj_for_test(&mut cold_host_b, &mut env, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        assert_ne!(
            cold_a, cold_b,
            "distinct checkpoints must produce distinct projections"
        );

        // Alternating warm A -> B -> A with identical text and matching local counters (0, 0)
        // must match each checkpoint's own cold control.
        let mut warm_host_a = build_tiny_test_host(1.0);
        let mut warm_host_b = build_tiny_test_host(3.0);
        assert_eq!(
            warm_host_a.store().revision(),
            warm_host_b.store().revision()
        );
        assert_eq!(
            warm_host_a.store().lora_epoch(),
            warm_host_b.store().lora_epoch()
        );

        let warm_a1 = {
            let mut env = harness.env();
            run_static_proj_for_test(&mut warm_host_a, &mut env, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        let warm_b = {
            let mut env = harness.env();
            run_static_proj_for_test(&mut warm_host_b, &mut env, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        let warm_a2 = {
            let mut env = harness.env();
            run_static_proj_for_test(&mut warm_host_a, &mut env, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };

        assert_eq!(warm_a1, cold_a, "warm A (1) must match cold A");
        assert_eq!(
            warm_b, cold_b,
            "warm B must match cold B without colliding with A"
        );
        assert_eq!(
            warm_a2, cold_a,
            "warm A (2) must match cold A without colliding with B"
        );
    }

    #[test]
    fn h3_host_session_rolls_back_failed_lora_switch_and_preserves_prior_adapter() {
        let mut host = build_tiny_test_host(1.0);
        let lora_a = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "h3_lora_a",
            LoraFormat::StandardLora,
            1.0,
            vec![
                LoraLayerDelta::new(
                    "context_embedder.weight",
                    8,
                    8,
                    1,
                    1.0,
                    vec![1.0_f32; 8],
                    vec![1.0_f32; 8],
                    None,
                    LoraFormat::StandardLora,
                )
                .unwrap(),
            ],
        )));
        let bad_lora_b = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "h3_lora_bad",
            LoraFormat::StandardLora,
            1.0,
            vec![
                LoraLayerDelta::new(
                    "context_embedder.weight",
                    5,
                    5, // intentional shape mismatch vs [8, 8]
                    1,
                    1.0,
                    vec![1.0_f32; 5],
                    vec![1.0_f32; 5],
                    None,
                    LoraFormat::StandardLora,
                )
                .unwrap(),
            ],
        )));

        let cfg = tiny_refiner_cfg();
        let runs = vec![H3StaticRun::Text { offset: 0, len: 1 }];
        let text_in =
            Some(HostTensor::from_f32_as(&[1.0; 8], vec![1, 8], DType::Bf16).unwrap());
        let mut harness = LocalRunHarness::new();
        let out_a1 = {
            let mut env = harness.env().with_loras(Arc::clone(&lora_a));
            run_static_proj_for_test(&mut host, &mut env, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        let bad_res = {
            let mut env = harness.env().with_loras(bad_lora_b);
            run_static_proj_for_test(&mut host, &mut env, &cfg, &runs, &text_in)
        };
        assert!(bad_res.is_err(), "malformed LoRA must fail loudly");
        let out_a2 = {
            let mut env = harness.env().with_loras(lora_a);
            run_static_proj_for_test(&mut host, &mut env, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        assert_eq!(
            out_a1, out_a2,
            "failed LoRA switch must not corrupt subsequent LoRA A render"
        );
    }

    #[test]
    fn ulysses_two_rank_packet_split_and_reassembly_round_trip() {
        let cfg = MinimaxH3Config::ref2va();
        let text_tags = vec![H3_TEXT_TAG; 16];
        let plan = Ref2VaPackedPlan::build(
            &text_tags,
            &[],
            256,
            256,
            22,
            [
                cfg.patch_size[0] as u32,
                cfg.patch_size[1] as u32,
                cfg.patch_size[2] as u32,
            ],
            cfg.video_patch_dim() as usize,
            cfg.audio_in_channels as usize,
        )
        .unwrap();
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let n_v_rows = plan.video_indices.len() - plan.num_condition_video_rows;
        let n_a_rows = plan.audio_indices.len() - plan.num_condition_audio_rows;
        let orig_v: Vec<f32> = (0..n_v_rows * v_dim)
            .map(|i| (i as f32) * 0.01 + 1.0)
            .collect();
        let orig_a: Vec<f32> = (0..n_a_rows * a_dim)
            .map(|i| -((i as f32) * 0.02 + 0.5))
            .collect();
        let mut reassembled_v = vec![0.0_f32; orig_v.len()];
        let mut reassembled_a = vec![0.0_f32; orig_a.len()];
        let mut v_covered = vec![0usize; n_v_rows];
        let mut a_covered = vec![0usize; n_a_rows];

        for rank in 0..2 {
            let rc = UlyssesRankConfig {
                rank,
                world_size: 2,
            };
            let stage = build_local_ref2va_stage(&cfg, &plan, rc).unwrap();
            let shard_v = gather_row_runs_f32(&orig_v, &stage.video_shard.local_runs, v_dim);
            let shard_a = gather_row_runs_f32(&orig_a, &stage.audio_shard.local_runs, a_dim);
            let mut v_cur = 0usize;
            for &(start, len) in &stage.video_shard.local_runs {
                for r in 0..len {
                    v_covered[start + r] += 1;
                    reassembled_v[(start + r) * v_dim..(start + r + 1) * v_dim]
                        .copy_from_slice(&shard_v[(v_cur + r) * v_dim..(v_cur + r + 1) * v_dim]);
                }
                v_cur += len;
            }
            let mut a_cur = 0usize;
            for &(start, len) in &stage.audio_shard.local_runs {
                for r in 0..len {
                    a_covered[start + r] += 1;
                    reassembled_a[(start + r) * a_dim..(start + r + 1) * a_dim]
                        .copy_from_slice(&shard_a[(a_cur + r) * a_dim..(a_cur + r + 1) * a_dim]);
                }
                a_cur += len;
            }
        }
        assert!(
            v_covered.iter().all(|&c| c == 1),
            "every video row covered exactly once across 2 ranks"
        );
        assert!(
            a_covered.iter().all(|&c| c == 1),
            "every audio row covered exactly once across 2 ranks"
        );
        assert_eq!(reassembled_v, orig_v);
        assert_eq!(reassembled_a, orig_a);
    }

    #[test]
    fn ulysses_all_h3_degrees_1_2_4_7_8_ragged_ref2va_and_pipeline_plans() {
        use strassen::dist::UlyssesPlan;

        let cfg = MinimaxH3Config::ref2va();
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let patch = [
            cfg.patch_size[0] as u32,
            cfg.patch_size[1] as u32,
            cfg.patch_size[2] as u32,
        ];
        // Build a ragged Ref2VA sequence (17 text tokens + 256x256 22f target -> non-multiple of 4/7/8).
        let text_tags = vec![H3_TEXT_TAG; 17];
        let mut plan =
            Ref2VaPackedPlan::build(&text_tags, &[], 256, 256, 22, patch, v_dim, a_dim).unwrap();
        let sched = H3DualSchedule::pdd8_turbo().unwrap();
        plan.build_timestep_plan(&sched).unwrap();
        let global_seq = plan.total_tokens();
        let n_v_rows = plan.target_video_rows();
        let n_a_rows = plan.target_audio_rows();
        let orig_v: Vec<f32> = (0..n_v_rows * v_dim)
            .map(|i| (i as f32) * 0.01 + 1.0)
            .collect();
        let orig_a: Vec<f32> = (0..n_a_rows * a_dim)
            .map(|i| -((i as f32) * 0.02 + 0.5))
            .collect();

        for ws in [1usize, 2, 4, 7, 8] {
            let mut gathered_v_bytes: Vec<u8> = Vec::new();
            let mut gathered_a_bytes: Vec<u8> = Vec::new();
            let mut all_v_runs = Vec::with_capacity(ws);
            let mut all_a_runs = Vec::with_capacity(ws);
            let mut total_valid = 0usize;

            for rank in 0..ws {
                let rc = UlyssesRankConfig::new(rank, ws).unwrap();
                let stage = build_local_ref2va_stage(&cfg, &plan, rc).unwrap();
                assert_eq!(stage.global_seq, global_seq);
                assert_eq!(stage.s_r, global_seq.div_ceil(ws));
                let (r_start, r_end) = stage.local_packed_range;
                let valid = r_end.saturating_sub(r_start);
                assert_eq!(valid + stage.pad_len, stage.s_r);
                total_valid += valid;

                // Every step's local segments must tile `[0..s_r)` contiguously with zero gaps/overlaps.
                for step_idx in 0..sched.num_evaluations() {
                    let segs = build_local_segments_for_step(
                        &plan,
                        step_idx,
                        r_start,
                        r_end,
                        stage.pad_len,
                    )
                    .unwrap();
                    let mut cursor = 0usize;
                    for s in &segs {
                        assert_eq!(s.start, cursor, "ws={ws} rank={rank} step={step_idx}");
                        assert!(s.len > 0);
                        cursor += s.len;
                    }
                    assert_eq!(cursor, stage.s_r, "ws={ws} rank={rank} step={step_idx}");
                }

                // Phase-invariant segments must also tile `[0..s_r)` identically across all steps.
                let (phase_segs, per_step) = build_phase_local_segments(
                    &plan,
                    0,
                    sched.num_evaluations(),
                    r_start,
                    r_end,
                    stage.pad_len,
                )
                .unwrap();
                assert_eq!(per_step.len(), sched.num_evaluations());
                assert_eq!(
                    phase_segs.iter().map(|s| s.len).sum::<usize>(),
                    stage.s_r,
                    "ws={ws} rank={rank} phase_segs sum"
                );

                // Pack runs must also sum to `s_r`.
                let pack_sum: usize = stage
                    .pack_runs
                    .iter()
                    .map(|r| match *r {
                        H3PackRun::Static { len, .. }
                        | H3PackRun::TargetAudio { len, .. }
                        | H3PackRun::TargetVideo { len, .. }
                        | H3PackRun::Pad { len } => len,
                    })
                    .sum();
                assert_eq!(pack_sum, stage.s_r, "ws={ws} rank={rank} pack_runs sum");

                // RoPE tables cover exact `s_r` rows (padded tail gets identity cos/sin).
                let half = cfg.rotary_dim() / 2;
                assert_eq!(stage.rope_cos.len(), stage.s_r * half);
                assert_eq!(stage.rope_sin.len(), stage.s_r * half);

                let shard_v = gather_row_runs_f32(&orig_v, &stage.video_shard.local_runs, v_dim);
                let shard_a = gather_row_runs_f32(&orig_a, &stage.audio_shard.local_runs, a_dim);
                assert_eq!(shard_v.len(), stage.video_shard.rank_row_counts[rank] * v_dim);
                assert_eq!(shard_a.len(), stage.audio_shard.rank_row_counts[rank] * a_dim);
                gathered_v_bytes.extend(shard_v.iter().flat_map(|f| f.to_le_bytes()));
                gathered_a_bytes.extend(shard_a.iter().flat_map(|f| f.to_le_bytes()));
                if rank == 0 {
                    all_v_runs = stage.video_shard.all_rank_runs.clone();
                    all_a_runs = stage.audio_shard.all_rank_runs.clone();
                }
            }
            assert_eq!(
                total_valid, global_seq,
                "ws={ws}: valid tokens must sum to global_seq"
            );
            let re_v = scatter_rank_shards_f32(&gathered_v_bytes, &all_v_runs, n_v_rows, v_dim);
            let re_a = scatter_rank_shards_f32(&gathered_a_bytes, &all_a_runs, n_a_rows, a_dim);
            assert_eq!(re_v, orig_v, "ws={ws}: ragged video gather/scatter mismatch");
            assert_eq!(re_a, orig_a, "ws={ws}: ragged audio gather/scatter mismatch");

            // Verify UlyssesPlan covers all 56 heads cleanly across `1, 2, 4, 7, 8`.
            let padded = global_seq.next_multiple_of(ws);
            let uplan = UlyssesPlan::new(
                ws,
                padded,
                cfg.num_attention_heads as usize,
                cfg.attention_head_dim as usize,
            )
            .unwrap();
            for r in 0..ws {
                assert_eq!(uplan.head_count(r), (cfg.num_attention_heads as usize) / ws);
                assert_eq!(uplan.seq_count(r), padded / ws);
            }
        }
    }

    #[test]
    fn h3_dual_schedule_matches_stream_update_schedule_bit_for_bit() {
        let sched = H3DualSchedule::pdd8_turbo().unwrap();
        let n = sched.num_evaluations();
        let v_stream = StreamUpdateSchedule::from_dataward_euler(
            &sched.video.sigmas,
            &sched.video.timesteps,
        )
        .unwrap();
        let a_stream = StreamUpdateSchedule::from_dataward_euler(
            &sched.audio.sigmas,
            &sched.audio.timesteps,
        )
        .unwrap();
        assert_eq!(v_stream.num_steps(), n);
        assert_eq!(a_stream.num_steps(), n);
        for s in 0..n {
            let exp_v = euler_dt(
                sched.video.sigmas[s],
                sched.video.sigmas[s + 1],
                sched.video.timesteps[s],
            );
            let exp_a = euler_dt(
                sched.audio.sigmas[s],
                sched.audio.sigmas[s + 1],
                sched.audio.timesteps[s],
            );
            assert_eq!(v_stream.dt_at(s).unwrap().to_bits(), exp_v.to_bits());
            assert_eq!(a_stream.dt_at(s).unwrap().to_bits(), exp_a.to_bits());
            if s > 0 && s + 1 < n {
                assert_ne!(
                    exp_v, exp_a,
                    "video (shift=12) and audio (shift=3) schedules must stay distinct"
                );
            }
        }
    }

    #[test]
    fn warm_lora_sync_applies_once_matching_cold_and_ph3_upscale_then_generate_adaln_covers_all_steps() {
        // 1. Warm `sync_loras` + `run_request_with(ctx)` with the SAME LoRA MUST apply strength 1×
        //    (matching a cold session), NEVER 2× (`#5415` review #1)!
        let mut host_cold = build_tiny_test_host(1.0);
        let mut host_warm = build_tiny_test_host(1.0);

        let lora = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "img_lora",
            LoraFormat::StandardLora,
            1.0,
            vec![
                LoraLayerDelta::new(
                    "context_embedder.weight",
                    8,
                    8,
                    1,
                    1.0,
                    vec![2.0_f32; 8],
                    vec![1.0_f32; 8],
                    None,
                    LoraFormat::StandardLora,
                )
                .unwrap(),
            ],
        )));

        let cfg = tiny_refiner_cfg();
        let runs = vec![H3StaticRun::Text { offset: 0, len: 1 }];
        let text_in =
            Some(HostTensor::from_f32_as(&[1.0; 8], vec![1, 8], DType::Bf16).unwrap());
        let mut harness = LocalRunHarness::new();

        // Warm session first calls `sync_loras`, then runs `run_request_with` with `env.loras() == lora`.
        assert!(host_warm.sync_loras(&lora).unwrap());
        let out_warm = {
            let mut env = harness.env().with_loras(Arc::clone(&lora));
            run_static_proj_for_test(&mut host_warm, &mut env, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        let out_cold = {
            let mut env = harness.env().with_loras(Arc::clone(&lora));
            run_static_proj_for_test(&mut host_cold, &mut env, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        assert_eq!(
            out_warm, out_cold,
            "warm session set_loras + run_request_with must apply LoRA 1x (exact match to cold), never 2x!"
        );

        // 2. P-H3-Image upscale (`first_step > 0`) followed by full generate (`first_step == 0`):
        //    verify `all_timesteps` covers EVERY step index 0..PH3_IMAGE_STEPS so cached tables
        //    never miss step 0 on a subsequent full generate (`#5415` review #3).
        let all_ts = crate::p_h3_image::ph3_image_timesteps();
        let upscale_first = crate::p_h3_image::ph3_upscale_first_step(0.6).unwrap();
        assert!(upscale_first > 0 && upscale_first < all_ts.len());
        assert_eq!(all_ts.len(), crate::p_h3_image::PH3_IMAGE_STEPS);
    }

    thread_local! {
        /// Where the last video's cache lay.
        pub(super) static PLACE: std::cell::Cell<Option<KvResidencyPolicy>> = const { std::cell::Cell::new(None) };
        /// The step, the block and what it is about to do when the card turns out to be fuller than was counted.
        static FULL_AT: std::cell::Cell<Option<(usize, usize, &'static str)>> = const { std::cell::Cell::new(None) };
    }

    pub(super) fn full_card_at(step: usize, block: usize, doing: &'static str) -> AuthorResult<()> {
        if FULL_AT.get() != Some((step, block, doing)) {
            return Ok(());
        }
        FULL_AT.set(None);
        let short = strassen::Shortage::of(strassen::Memory::Gpu, strassen::ShortAt::Step);
        Err(AuthorError::Exec(ExecError::OutOfMemory { location: "test".into(), requested_bytes: 1, available_bytes: 0, short }))
    }

    fn tiny_dit_cfg_for_kv_tests() -> MinimaxH3Config {
        let mut cfg = MinimaxH3Config::ref2va();
        cfg.num_layers = 2;
        cfg.num_refiner_layers = 0;
        cfg.hidden_size = 16;
        cfg.text_dim = 16;
        cfg.in_channels = 4;
        cfg.audio_in_channels = 4;
        cfg.num_attention_heads = 2;
        cfg.attention_head_dim = 8;
        cfg.ffn_dim = 32;
        cfg.rope_freq_dim = 2; // rotary_dim = 6 -> half = 3 <= head_dim = 8
        cfg.patch_size = [1, 2, 2];
        cfg
    }

    fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i + 1) * 1103515245 + seed * 12345) % 997;
                ((x as f32) / 498.5 - 1.0) * scale
            })
            .collect()
    }

    fn build_tiny_dit_host(cfg: &MinimaxH3Config) -> HostAuthorSession {
        // A 24 GB card's memory: with a CPU engine's usual 6 GiB, a block's feed-forward runs in more parts.
        let engine = Engine::cpu_with_vram_budget(SmArch::Sm120, 24 << 30);
        let store = Arc::new(CheckpointWeightStore::new());
        let h = cfg.hidden_size as usize;
        let t_dim = cfg.text_dim as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let inner = cfg.attn_inner_dim() as usize;
        let hd = cfg.attention_head_dim as usize;
        let ff = cfg.ffn_dim as usize;

        store
            .insert_bf16("model", "context_embedder.weight", [h, t_dim], &det_vec(h * t_dim, 1, 0.25))
            .unwrap();
        store
            .insert_bf16("model", "context_embedder.bias", [h], &det_vec(h, 2, 0.05))
            .unwrap();
        store
            .insert_bf16("model", "token_refiner.final_norm.weight", [h], &vec![1.0_f32; h])
            .unwrap();
        store
            .insert_f32("model", "proj_in.weight", [h, v_dim], &det_vec(h * v_dim, 3, 0.25))
            .unwrap();
        store
            .insert_f32("model", "proj_in.bias", [h], &det_vec(h, 4, 0.05))
            .unwrap();
        store
            .insert_f32("model", "audio_proj_in.weight", [h, a_dim], &det_vec(h * a_dim, 5, 0.25))
            .unwrap();
        store
            .insert_f32("model", "audio_proj_in.bias", [h], &det_vec(h, 6, 0.05))
            .unwrap();
        store
            .insert_bf16("model", "norm_out.norm.weight", [h], &vec![1.0_f32; h])
            .unwrap();
        store
            .insert_f32("model", "proj_out.weight", [v_dim, h], &det_vec(v_dim * h, 7, 0.2))
            .unwrap();
        store
            .insert_f32("model", "proj_out.bias", [v_dim], &det_vec(v_dim, 8, 0.02))
            .unwrap();
        store
            .insert_f32("model", "audio_proj_out.weight", [a_dim, h], &det_vec(a_dim * h, 9, 0.2))
            .unwrap();
        store
            .insert_f32("model", "audio_proj_out.bias", [a_dim], &det_vec(a_dim, 10, 0.02))
            .unwrap();

        for i in 0..cfg.num_layers {
            let p = format!("transformer_blocks.{i}");
            let s = 20 + i * 20;
            store
                .insert_bf16(
                    "model",
                    format!("{p}.norm1.weight"),
                    [h],
                    &(0..h).map(|k| 0.9 + 0.01 * (k as f32)).collect::<Vec<_>>(),
                )
                .unwrap();
            store
                .insert_bf16(
                    "model",
                    format!("{p}.norm2.weight"),
                    [h],
                    &(0..h).map(|k| 1.1 - 0.01 * (k as f32)).collect::<Vec<_>>(),
                )
                .unwrap();
            store
                .insert_bf16("model", format!("{p}.attn.norm_q.weight"), [hd], &vec![1.0_f32; hd])
                .unwrap();
            store
                .insert_bf16("model", format!("{p}.attn.norm_k.weight"), [hd], &vec![1.0_f32; hd])
                .unwrap();
            store
                .insert_bf16("model", format!("{p}.attn.to_q.weight"), [inner, h], &det_vec(inner * h, s + 1, 0.25))
                .unwrap();
            store
                .insert_bf16("model", format!("{p}.attn.to_k.weight"), [inner, h], &det_vec(inner * h, s + 2, 0.25))
                .unwrap();
            store
                .insert_bf16("model", format!("{p}.attn.to_v.weight"), [inner, h], &det_vec(inner * h, s + 3, 0.25))
                .unwrap();
            store
                .insert_bf16("model", format!("{p}.attn.to_out.0.weight"), [h, inner], &det_vec(h * inner, s + 4, 0.2))
                .unwrap();
            store
                .insert_bf16("model", format!("{p}.ff.net.0.proj.weight"), [2 * ff, h], &det_vec(2 * ff * h, s + 5, 0.2))
                .unwrap();
            store
                .insert_bf16("model", format!("{p}.ff.net.2.weight"), [h, ff], &det_vec(h * ff, s + 6, 0.2))
                .unwrap();
        }
        HostAuthorSession::open_cpu(engine, store)
            .unwrap()
            .with_default_slot("model")
    }

    fn build_synthetic_adaln_source(
        cfg: &MinimaxH3Config,
        plan: &Ref2VaPackedPlan,
        schedule: &H3DualSchedule,
    ) -> H3AdalnSource {
        let h = cfg.hidden_size as usize;
        let mut t_bits = Vec::new();
        for s in 0..schedule.num_evaluations() {
            t_bits.push(canonical_f32_bits(schedule.video.timesteps[s]));
            t_bits.push(canonical_f32_bits(schedule.audio.timesteps[s]));
            for &u in &plan.row_timestep_plan[s].unique_timesteps {
                t_bits.push(canonical_f32_bits(u));
            }
        }
        t_bits.sort_unstable();
        t_bits.dedup();
        let timestep_to_idx: BTreeMap<u32, usize> =
            t_bits.iter().enumerate().map(|(i, &b)| (b, i)).collect();
        let num_t = t_bits.len();
        let norm_out_f32 = det_vec(num_t * 2 * h, 101, 0.1);
        let mut pair_to_row = BTreeMap::new();
        let mut row_idx = 0usize;
        for ti in 0..num_t {
            for tag in 0..3u8 {
                pair_to_row.insert((ti, tag), row_idx);
                row_idx += 1;
            }
        }
        let block_rows_f32 = (0..cfg.num_layers)
            .map(|l| det_vec(row_idx * 6 * h, 200 + l * 17, 0.1))
            .collect();
        H3AdalnSource::Precomputed(PrecomputedAdalnTables {
            hidden_size: h,
            timestep_to_idx,
            norm_out_f32,
            pair_to_row,
            block_rows_f32,
        })
    }

    #[test]
    fn kv_cache_end_to_end_denoising_matches_full_sequence_and_exercises_all_three_tiers() {
        use crate::ref2va::RefLayoutEntry;

        let cfg = tiny_dit_cfg_for_kv_tests();
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let t_dim = cfg.text_dim as usize;
        let patch = [
            cfg.patch_size[0] as u32,
            cfg.patch_size[1] as u32,
            cfg.patch_size[2] as u32,
        ];
        let schedule = H3DualSchedule::build(2, false).unwrap();

        // Scenario A: `[P | U | TV]` with protected text + ref image + target audio, unprotected
        // `<Video 1>` (`U`, 12 tokens), and target video (`TV`).
        let text_tags = vec![H3_TEXT_TAG; 4];
        let refs = vec![
            RefLayoutEntry::image(2, 2),       // 1 protected ref-image row
            RefLayoutEntry::video(3, 4, 4, 0), // 12 unprotected `<Video 1>` rows
        ];
        let plan_of = |refs: &[RefLayoutEntry], makes_sound: bool| {
            let mut plan =
                Ref2VaPackedPlan::build_with_audio(&text_tags, refs, 64, 64, 5, patch, v_dim, a_dim, makes_sound).unwrap();
            let total_v_len = plan.video_indices.len() * v_dim;
            let total_a_len = plan.audio_indices.len() * a_dim;
            plan.set_latents(det_vec(total_v_len, 301, 0.5), det_vec(total_a_len, 302, 0.5))
                .unwrap();
            let moved = plan.unprotect_reference_videos(refs, 0).unwrap();
            assert_eq!(moved, 12);
            plan.build_timestep_plan(&schedule).unwrap();
            assert!(plan.protected_prefix() > 0);
            plan
        };
        let plan = plan_of(&refs, true);
        // An edit that keeps its source's sound makes none.
        let silent = plan_of(&refs, false);
        assert_eq!((silent.target_audio_rows(), silent.num_condition_audio_rows), (0, 0));
        // Or it hears that sound and makes none.
        let hears = plan_of(&[RefLayoutEntry::image(2, 2), RefLayoutEntry::video(3, 4, 4, 4)], false);
        assert_eq!((hears.target_audio_rows(), hears.num_condition_audio_rows), (0, 4));

        let text_ht = HostTensor::from_f32_as(
            &det_vec(text_tags.len() * t_dim, 303, 0.5),
            vec![text_tags.len(), t_dim],
            DType::Bf16,
        )
        .unwrap();
        let text_bytes = text_ht.bytes().to_vec();
        let adaln_src = build_synthetic_adaln_source(&cfg, &plan, &schedule);
        let silent_adaln = build_synthetic_adaln_source(&cfg, &silent, &schedule);
        let hears_adaln = build_synthetic_adaln_source(&cfg, &hears, &schedule);
        let attn_policy = AttentionPolicy::auto();
        let outliers = vec![false; cfg.num_layers];

        let mut host = build_tiny_dit_host(&cfg);
        let norm_weights = load_h3_block_norm_weights_from_store(
            host.store(),
            "model",
            cfg.num_layers,
            cfg.hidden_size as usize,
        )
        .unwrap();
        struct WorkDirGuard(std::path::PathBuf);
        impl Drop for WorkDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let work_dir = WorkDirGuard(std::env::temp_dir().join(format!(
            "minimax-h3-kv-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        )));
        std::fs::create_dir_all(&work_dir.0).unwrap();
        let work_dir_path = work_dir.0.clone();

        let mut harness = LocalRunHarness::new();

        let run_case = |host: &mut HostAuthorSession,
                        harness: &mut LocalRunHarness,
                        plan_ref: &Ref2VaPackedPlan,
                        adaln_ref: &H3AdalnSource,
                        text_b: &[u8],
                        fold: bool,
                        opt: &H3CondOptConfig|
         -> H3DenoiseOutput {
            let nw = fold.then_some(norm_weights.as_slice());
            let mut env = harness.env().with_work_dir(&work_dir_path);
            let arg = (&cfg, plan_ref, &schedule, text_b, adaln_ref, &attn_policy, &outliers, nw, opt);
            let out = host.run_request_with(&mut env, 1, &arg, |r, (c, p, s, tb, ad, ap, ol, nw_opt, co)| {
                Box::pin(async move {
                    let out = denoise_h3_ref2va_resumable_on_request(
                        r,
                        c,
                        p,
                        s,
                        H3TextCondInput::HostBf16(tb),
                        None,
                        ad,
                        ap,
                        ol,
                        *nw_opt,
                        co,
                        true,
                        0,
                        true,
                    )
                    .await?;
                    let H3DenoiseOutcome::Completed(out) = out else { panic!("rank 0 output") };
                    Ok(out)
                })
            })
            .unwrap();
            // With the cache or without, the scheduler hears of each step a run can pause after.
            assert_eq!(std::mem::take(&mut harness.sink.steps), [(1, 2), (2, 2)]);
            out
        };

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max)
        };

        // cr-596: every block of every step gives a sign, however the step is computed.
        let signs = host.engine().signs();
        let mut given = signs.given();
        let mut every_block_gave_a_sign = |harness: &mut LocalRunHarness| {
            let before = std::mem::replace(&mut given, signs.given());
            assert!(given - before >= 2 * cfg.num_layers as u64, "{} signs in 2 steps of {} blocks", given - before, cfg.num_layers);
            assert!(std::mem::take(&mut harness.sink.signs) > 0, "nobody was told");
        };

        for fold in [false, true] {
            // As the model runs it, but for clips this short.
            let as_shipped = H3CondOptConfig { pcrg: None, kv_min_cond_tokens: 1, kv_min_vram_bytes: 0, ..H3CondOptConfig::default() };
            for (plan, adaln) in [(&plan, &adaln_src), (&silent, &silent_adaln), (&hears, &hears_adaln)] {
                let mut run = |card_mib: u64, opt: &H3CondOptConfig| {
                    let mut card = LocalRunHarness::new().with_engine(Engine::cpu_with_vram_budget(SmArch::Sm120, card_mib << 20));
                    let out = run_case(&mut host, &mut card, plan, adaln, &text_bytes, fold, opt);
                    assert_eq!(out.target_audio_f32.len(), plan.target_audio_rows() * a_dim);
                    out.target_video_f32
                };
                let case = format!("fold={fold}, sound heard {}, made {}", plan.num_condition_audio_rows, plan.target_audio_rows());
                let whole_steps = run(8, &H3CondOptConfig::disabled());
                let with_cache = run(8, &as_shipped);
                assert_ne!(with_cache, whole_steps, "{case}: the card has room for the model, a step and the cache");
                assert_eq!(PLACE.get(), Some(KvResidencyPolicy::ForceVram), "{case}");
                let in_ram = H3CondOptConfig { kv_policy: KvResidencyPolicy::ForceHost, ..as_shipped.clone() };
                assert_eq!(run(8, &in_ram), with_cache, "{case}: the same video wherever the cache lies");
                assert_eq!(run(6, &as_shipped), whole_steps, "{case}: this card hasn't");
                assert_eq!(PLACE.get(), None, "{case}");
                // It has by the count, but is full when the second block is computed, writes its keys and values, or reads them.
                for (step, doing) in [(0, "compute"), (0, "write"), (1, "read")] {
                    FULL_AT.set(Some((step, 1, doing)));
                    assert_eq!(run(8, &as_shipped), whole_steps, "{case}, {doing}: the video goes on without the cache");
                    assert_eq!(FULL_AT.get(), None);
                }
            }

            let baseline = run_case(
                &mut host,
                &mut harness,
                &plan,
                &adaln_src,
                &text_bytes,
                fold,
                &H3CondOptConfig::disabled(),
            );
            every_block_gave_a_sign(&mut harness);

            // 1. Refresh on step 1 runs exact full bidirectional passes through the per-block
            //    KvCache driver -> must match `sample_streams` bit-for-bit!
            let refresh_opt = H3CondOptConfig {
                pcrg: None,
                kv_cache_enabled: true,
                kv_storage_dtype: KvStorageDType::Bf16,
                kv_policy: KvResidencyPolicy::ForceVram,
                kv_refresh_step: Some(1),
                kv_min_cond_tokens: 1,
                kv_min_vram_bytes: 0,
            };
            let refresh_out = run_case(
                &mut host,
                &mut harness,
                &plan,
                &adaln_src,
                &text_bytes,
                fold,
                &refresh_opt,
            );
            assert_eq!(
                max_diff(&baseline.target_video_f32, &refresh_out.target_video_f32),
                0.0,
                "fold={fold}: per-block capture/refresh video must match sample_streams bit-for-bit"
            );
            assert_eq!(
                max_diff(&baseline.target_audio_f32, &refresh_out.target_audio_f32),
                0.0,
                "fold={fold}: per-block capture/refresh audio must match sample_streams bit-for-bit"
            );

            every_block_gave_a_sign(&mut harness);

            // 2. Step-0 capture + Step-1 reuse across Tier 0 (Vram BF16), Tier 1 (Host BF16),
            //    and Tier 2 (Disk FP8 E4M3 + AES-256-GCM).
            let tier0_bf16 = run_case(
                &mut host,
                &mut harness,
                &plan,
                &adaln_src,
                &text_bytes,
                fold,
                &H3CondOptConfig {
                    pcrg: None,
                    kv_cache_enabled: true,
                    kv_storage_dtype: KvStorageDType::Bf16,
                    kv_policy: KvResidencyPolicy::ForceVram,
                    kv_refresh_step: None,
                    kv_min_cond_tokens: 1,
                    kv_min_vram_bytes: 0,
                },
            );
            every_block_gave_a_sign(&mut harness);
            let tier1_bf16 = run_case(
                &mut host,
                &mut harness,
                &plan,
                &adaln_src,
                &text_bytes,
                fold,
                &H3CondOptConfig {
                    pcrg: None,
                    kv_cache_enabled: true,
                    kv_storage_dtype: KvStorageDType::Bf16,
                    kv_policy: KvResidencyPolicy::ForceHost,
                    kv_refresh_step: None,
                    kv_min_cond_tokens: 1,
                    kv_min_vram_bytes: 0,
                },
            );
            let tier2_fp8_enc = run_case(
                &mut host,
                &mut harness,
                &plan,
                &adaln_src,
                &text_bytes,
                fold,
                &H3CondOptConfig {
                    pcrg: None,
                    kv_cache_enabled: true,
                    kv_storage_dtype: KvStorageDType::Fp8E4m3,
                    kv_policy: KvResidencyPolicy::ForceDisk,
                    kv_refresh_step: None,
                    kv_min_cond_tokens: 1,
                    kv_min_vram_bytes: 0,
                },
            );

            assert_eq!(
                tier0_bf16.target_video_f32, tier1_bf16.target_video_f32,
                "fold={fold}: Tier 0 Vram BF16 and Tier 1 Host BF16 must be bit-identical"
            );
            assert_eq!(
                tier0_bf16.target_audio_f32, tier1_bf16.target_audio_f32,
                "fold={fold}: Tier 0/Tier 1 audio must be bit-identical"
            );
            let fp8_v_err = max_diff(&tier0_bf16.target_video_f32, &tier2_fp8_enc.target_video_f32);
            let fp8_a_err = max_diff(&tier0_bf16.target_audio_f32, &tier2_fp8_enc.target_audio_f32);
            assert!(
                fp8_v_err < 1e-2 && fp8_a_err < 1e-2,
                "fold={fold}: Tier 2 encrypted FP8 KV reuse diverged from BF16 (v_err={fp8_v_err}, a_err={fp8_a_err})"
            );
            let reuse_vs_base_err = max_diff(&baseline.target_video_f32, &tier0_bf16.target_video_f32);
            assert!(
                reuse_vs_base_err > 0.0 && reuse_vs_base_err < 5e-2,
                "fold={fold}: step-1 KV reuse drifted excessively from full baseline ({reuse_vs_base_err})"
            );
        }

        // Scenario B: `p_len == 0` (no text, no ref image, no audio -> exercises direct
        // `ops.sdpa_with_kv_prefix` branch cleanly!).
        let refs_only_vid = vec![RefLayoutEntry::video(3, 4, 4, 0)];
        let mut plan_p0 = Ref2VaPackedPlan::build(
            &[H3_TEXT_TAG],
            &refs_only_vid,
            64,
            64,
            5,
            patch,
            v_dim,
            a_dim,
        )
        .unwrap();
        plan_p0
            .set_latents(
                det_vec(plan_p0.video_indices.len() * v_dim, 401, 0.5),
                vec![0.0_f32; plan_p0.audio_indices.len() * a_dim],
            )
            .unwrap();
        // Strip text + target audio rows so `protected_prefix() == 0`.
        let mut keep_only_video = vec![true; plan_p0.total_tokens()];
        for &idx in plan_p0.text_indices.iter().chain(&plan_p0.audio_indices) {
            keep_only_video[idx] = false;
        }
        plan_p0.select_rows(&keep_only_video).unwrap();
        assert_eq!(plan_p0.unprotect_reference_videos(&refs_only_vid, 0).unwrap(), 12);
        plan_p0.build_timestep_plan(&schedule).unwrap();
        assert_eq!(plan_p0.protected_prefix(), 0);

        let adaln_p0 = build_synthetic_adaln_source(&cfg, &plan_p0, &schedule);
        let p0_vram = run_case(
            &mut host,
            &mut harness,
            &plan_p0,
            &adaln_p0,
            &[],
            true,
            &H3CondOptConfig {
                pcrg: None,
                kv_cache_enabled: true,
                kv_storage_dtype: KvStorageDType::Bf16,
                kv_policy: KvResidencyPolicy::ForceVram,
                kv_refresh_step: None,
                kv_min_cond_tokens: 1,
                kv_min_vram_bytes: 0,
            },
        );
        let p0_host = run_case(
            &mut host,
            &mut harness,
            &plan_p0,
            &adaln_p0,
            &[],
            true,
            &H3CondOptConfig {
                pcrg: None,
                kv_cache_enabled: true,
                kv_storage_dtype: KvStorageDType::Bf16,
                kv_policy: KvResidencyPolicy::ForceHost,
                kv_refresh_step: None,
                kv_min_cond_tokens: 1,
                kv_min_vram_bytes: 0,
            },
        );
        assert_eq!(
            p0_vram.target_video_f32, p0_host.target_video_f32,
            "p_len == 0 sdpa_with_kv_prefix path must match bit-for-bit across Tier 0 and Tier 1"
        );
    }

    #[test]
    fn kv_cache_reuse_asymmetric_sol_block_sparse_binds_int8_mma_on_sm120() {
        use strassen::adapter::InferenceProfile;
        use strassen::exec::{
            AttentionMask, ExecTarget, HardwareBudget, OpKind, bind_cuda_plan,
            compile_plan_ladder_prepared,
        };

        let mut cfg = MinimaxH3Config::ref2va();
        cfg.num_layers = 3;
        cfg.hidden_size = 256;
        cfg.num_attention_heads = 2;
        cfg.attention_head_dim = 128;
        cfg.ffn_dim = 512;

        let mut r = strassen::author::MemoryWeightResolver::new();
        let p = "transformer_blocks.2";
        r.insert_bf16("model", format!("{p}.norm1.weight"), vec![256])
            .unwrap();
        r.insert_bf16("model", format!("{p}.norm2.weight"), vec![256])
            .unwrap();
        r.insert_bf16("model", format!("{p}.attn.norm_q.weight"), vec![128])
            .unwrap();
        r.insert_bf16("model", format!("{p}.attn.norm_k.weight"), vec![128])
            .unwrap();
        for k in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"] {
            r.insert_shaped(
                "model",
                format!("{p}.{k}.weight"),
                vec![256, 256],
                WeightEncoding::Int8,
            )
            .unwrap();
        }
        r.insert_shaped(
            "model",
            format!("{p}.ff.net.0.proj.weight"),
            vec![1024, 256],
            WeightEncoding::Int8,
        )
        .unwrap();
        r.insert_shaped(
            "model",
            format!("{p}.ff.net.2.weight"),
            vec![256, 512],
            WeightEncoding::Int8,
        )
        .unwrap();

        let mut policy = AttentionPolicy::from_sparse_schedule(
            crate::plugin_video_req::h3_turbo_sparse_schedule(InferenceProfile::Fast),
            InferenceProfile::Fast,
            SmArch::Sm120,
        );
        policy.min_seq_len = 256;

        // Case 1: `[P(128) | U_cached(512) | TV(256)]` -> `live_len = 384`, `full_len = 896`.
        let spec_p = H3DitBlockSpec {
            segments: vec![
                H3PackedSegment { start: 0, len: 128, t_slot: 0, tag: H3_TEXT_TAG },
                H3PackedSegment { start: 128, len: 256, t_slot: 0, tag: H3_VIDEO_TAG },
            ],
            step_idx: 4,
            total_steps: 8,
            global_seq_len: 896,
            protected_prefix: 128,
            attn_policy: policy.clone(),
            outlier_key_blocks: vec![false; 3],
            sequence_parallel: false,
            ff_stripes: 1,
            fold_norm_weights: true,
        };
        let g_p = Ops::record(
            &[
                ("x", TensorDesc::contiguous(vec![384, 256], DType::Bf16)),
                ("adaln", TensorDesc::contiguous(vec![3, 2, 6, 256], DType::Bf16)),
                ("cos", TensorDesc::contiguous(vec![384, 48], DType::F32)),
                ("sin", TensorDesc::contiguous(vec![384, 48], DType::F32)),
                ("k_u", TensorDesc::contiguous(vec![1, 512, 2, 128], DType::Bf16)),
                ("v_u", TensorDesc::contiguous(vec![1, 512, 2, 128], DType::Bf16)),
            ],
            &r,
            |ops, xs| {
                let (out, _) = forward_h3_single_dit_block(
                    ops,
                    &cfg,
                    &spec_p,
                    2,
                    xs[0],
                    xs[1],
                    xs[2],
                    xs[3],
                    H3BlockKvMode::Reuse {
                        p_len: 128,
                        k_u: xs[4],
                        v_u: xs[5],
                    },
                )?;
                Ok(out)
            },
        )
        .unwrap();
        assert!(
            g_p.nodes.iter().any(|n| matches!(
                n.op,
                OpKind::Attention(ref p)
                    if matches!(
                        p.mask,
                        AttentionMask::SolBlockSparse {
                            block_size: 64,
                            sink_tokens: 128,
                            sink_q_tokens: Some(128),
                            ..
                        }
                    )
            )),
            "expected asymmetric SolBlockSparse(sink_q=128, sink_k=128) op in recorded reuse graph"
        );
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 8,
            block_compute_ms_hint: 1.0,
        };
        let ladder_p =
            compile_plan_ladder_prepared(&g_p, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20))
                .unwrap();
        let plan_p = ladder_p.primary().unwrap();
        bind_cuda_plan(&g_p, plan_p).expect("asymmetric Sol [P|U_cached|TV] binds on Sm120");
        assert!(
            plan_p
                .arena
                .kernel_choices
                .iter()
                .any(|k| k.kernel_id == "block_sparse_attention_int8_mma")
        );

        // Case 2: `p_len == 0` (`[U_cached(512) | TV(256)]`, `sdpa_with_kv_prefix` path).
        let spec_0 = H3DitBlockSpec {
            segments: vec![H3PackedSegment {
                start: 0,
                len: 256,
                t_slot: 0,
                tag: H3_VIDEO_TAG,
            }],
            step_idx: 4,
            total_steps: 8,
            global_seq_len: 768,
            protected_prefix: 0,
            attn_policy: policy,
            outlier_key_blocks: vec![false; 3],
            sequence_parallel: false,
            ff_stripes: 1,
            fold_norm_weights: true,
        };
        let g_0 = Ops::record(
            &[
                ("x", TensorDesc::contiguous(vec![256, 256], DType::Bf16)),
                ("adaln", TensorDesc::contiguous(vec![3, 1, 6, 256], DType::Bf16)),
                ("cos", TensorDesc::contiguous(vec![256, 48], DType::F32)),
                ("sin", TensorDesc::contiguous(vec![256, 48], DType::F32)),
                ("k_u", TensorDesc::contiguous(vec![1, 512, 2, 128], DType::Bf16)),
                ("v_u", TensorDesc::contiguous(vec![1, 512, 2, 128], DType::Bf16)),
            ],
            &r,
            |ops, xs| {
                let (out, _) = forward_h3_single_dit_block(
                    ops,
                    &cfg,
                    &spec_0,
                    2,
                    xs[0],
                    xs[1],
                    xs[2],
                    xs[3],
                    H3BlockKvMode::Reuse {
                        p_len: 0,
                        k_u: xs[4],
                        v_u: xs[5],
                    },
                )?;
                Ok(out)
            },
        )
        .unwrap();
        let ladder_0 =
            compile_plan_ladder_prepared(&g_0, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20))
                .unwrap();
        let plan_0 = ladder_0.primary().unwrap();
        bind_cuda_plan(&g_0, plan_0).expect("p_len=0 sdpa_with_kv_prefix Sol binds on Sm120");
        assert!(
            plan_0
                .arena
                .kernel_choices
                .iter()
                .any(|k| k.kernel_id == "block_sparse_attention_int8_mma")
        );

        // Case 3 (`cr-623`): Step-4 mid-loop KV refresh (`H3BlockKvMode::Capture` + `SolBlockSparse`
        // returning `[h_out, k_u, v_u]` via `Ops::record_multi`, matching `req.compute_many` at the
        // dense→sparse boundary on `InferenceProfile::Fast`).
        let spec_cap = H3DitBlockSpec {
            segments: vec![
                H3PackedSegment { start: 0, len: 128, t_slot: 0, tag: H3_TEXT_TAG },
                H3PackedSegment { start: 128, len: 512, t_slot: 0, tag: H3_VIDEO_TAG },
                H3PackedSegment { start: 640, len: 256, t_slot: 0, tag: H3_VIDEO_TAG },
            ],
            step_idx: 4,
            total_steps: 8,
            global_seq_len: 896,
            protected_prefix: 128,
            attn_policy: spec_p.attn_policy.clone(),
            outlier_key_blocks: vec![false; 3],
            sequence_parallel: false,
            ff_stripes: 1,
            fold_norm_weights: true,
        };
        let g_cap = Ops::record_multi(
            &[
                ("x", TensorDesc::contiguous(vec![896, 256], DType::Bf16)),
                ("adaln", TensorDesc::contiguous(vec![3, 3, 6, 256], DType::Bf16)),
                ("cos", TensorDesc::contiguous(vec![896, 48], DType::F32)),
                ("sin", TensorDesc::contiguous(vec![896, 48], DType::F32)),
            ],
            &r,
            |ops, xs| {
                let (h_out, kv_opt) = forward_h3_single_dit_block(
                    ops,
                    &cfg,
                    &spec_cap,
                    2,
                    xs[0],
                    xs[1],
                    xs[2],
                    xs[3],
                    H3BlockKvMode::Capture {
                        u_start: 128,
                        u_len: 512,
                    },
                )?;
                let (k_u, v_u) = kv_opt.expect("Capture mode returns (k_u, v_u)");
                Ok(vec![h_out, k_u, v_u])
            },
        )
        .unwrap();
        assert_eq!(g_cap.outputs.len(), 3, "Capture graph must return [h_out, k_u, v_u]");
        assert!(
            g_cap.nodes.iter().any(|n| matches!(
                n.op,
                OpKind::Attention(ref p)
                    if matches!(
                        p.mask,
                        AttentionMask::SolBlockSparse {
                            block_size: 64,
                            sink_tokens: 128,
                            sink_q_tokens: None,
                            ..
                        }
                    )
            )),
            "expected symmetric SolBlockSparse(sink_tokens=128, sink_q_tokens=None) on Step-4 Capture"
        );
        let ladder_cap =
            compile_plan_ladder_prepared(&g_cap, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20))
                .unwrap();
        let plan_cap = ladder_cap.primary().unwrap();
        bind_cuda_plan(&g_cap, plan_cap)
            .expect("Step-4 H3BlockKvMode::Capture + SolBlockSparse binds on Sm120");
        assert!(
            plan_cap
                .arena
                .kernel_choices
                .iter()
                .any(|k| k.kernel_id == "block_sparse_attention_int8_mma")
        );
    }

    #[test]
    fn kv_cache_mid_loop_refresh_overwrites_and_reuses_refreshed_kv_across_three_steps() {
        use crate::ref2va::RefLayoutEntry;

        let cfg = tiny_dit_cfg_for_kv_tests();
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let t_dim = cfg.text_dim as usize;
        let patch = [
            cfg.patch_size[0] as u32,
            cfg.patch_size[1] as u32,
            cfg.patch_size[2] as u32,
        ];
        // 3 denoising steps (0, 1, 2) with `kv_refresh_step = Some(1)` so:
        // - Step 0 captures initial KV via `write_layer`
        // - Step 1 (`s_idx == 1`, `s_idx + 1 < 3`) runs full bidirectional capture AND overwrites
        //   cached KV via `write_layer`
        // - Step 2 reuses the overwritten Step-1 KV via `read_layer`.
        let schedule = H3DualSchedule::build(3, false).unwrap();

        let text_tags = vec![H3_TEXT_TAG; 4];
        let refs = vec![
            RefLayoutEntry::image(2, 2),
            RefLayoutEntry::video(3, 4, 4, 0),
        ];
        let mut plan =
            Ref2VaPackedPlan::build(&text_tags, &refs, 64, 64, 5, patch, v_dim, a_dim).unwrap();
        plan.set_latents(
            det_vec(plan.video_indices.len() * v_dim, 501, 0.5),
            det_vec(plan.audio_indices.len() * a_dim, 502, 0.5),
        )
        .unwrap();
        assert_eq!(plan.unprotect_reference_videos(&refs, 0).unwrap(), 12);
        plan.build_timestep_plan(&schedule).unwrap();

        let text_ht = HostTensor::from_f32_as(
            &det_vec(text_tags.len() * t_dim, 503, 0.5),
            vec![text_tags.len(), t_dim],
            DType::Bf16,
        )
        .unwrap();
        let text_bytes = text_ht.bytes().to_vec();
        let adaln_src = build_synthetic_adaln_source(&cfg, &plan, &schedule);
        let attn_policy = AttentionPolicy::auto();
        let outliers = vec![false; cfg.num_layers];
        let mut host = build_tiny_dit_host(&cfg);
        let norm_weights = load_h3_block_norm_weights_from_store(
            host.store(),
            "model",
            cfg.num_layers,
            cfg.hidden_size as usize,
        )
        .unwrap();
        let mut harness = LocalRunHarness::new();

        let run_3step = |host: &mut HostAuthorSession,
                         harness: &mut LocalRunHarness,
                         opt: &H3CondOptConfig|
         -> H3DenoiseOutput {
            let mut env = harness.env();
            let arg = (
                &cfg,
                &plan,
                &schedule,
                text_bytes.as_slice(),
                &adaln_src,
                &attn_policy,
                &outliers,
                Some(norm_weights.as_slice()),
                opt,
            );
            let out = host
                .run_request_with(&mut env, 1, &arg, |r, (c, p, s, tb, ad, ap, ol, nw_opt, co)| {
                    Box::pin(async move {
                        let out = denoise_h3_ref2va_resumable_on_request(
                            r,
                            c,
                            p,
                            s,
                            H3TextCondInput::HostBf16(tb),
                            None,
                            ad,
                            ap,
                            ol,
                            *nw_opt,
                            co,
                            true,
                            0,
                            true,
                        )
                        .await?;
                        let H3DenoiseOutcome::Completed(out) = out else {
                            panic!("rank 0 output");
                        };
                        Ok(out)
                    })
                })
                .unwrap();
            assert_eq!(std::mem::take(&mut harness.sink.steps), [(1, 3), (2, 3), (3, 3)]);
            out
        };

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max)
        };

        let baseline = run_3step(&mut host, &mut harness, &H3CondOptConfig::disabled());
        let no_refresh = run_3step(
            &mut host,
            &mut harness,
            &H3CondOptConfig {
                pcrg: None,
                kv_cache_enabled: true,
                kv_storage_dtype: KvStorageDType::Bf16,
                kv_policy: KvResidencyPolicy::ForceVram,
                kv_refresh_step: None,
                kv_min_cond_tokens: 1,
                kv_min_vram_bytes: 0,
            },
        );
        let refresh_vram = run_3step(
            &mut host,
            &mut harness,
            &H3CondOptConfig {
                pcrg: None,
                kv_cache_enabled: true,
                kv_storage_dtype: KvStorageDType::Bf16,
                kv_policy: KvResidencyPolicy::ForceVram,
                kv_refresh_step: Some(1),
                kv_min_cond_tokens: 1,
                kv_min_vram_bytes: 0,
            },
        );
        let refresh_host = run_3step(
            &mut host,
            &mut harness,
            &H3CondOptConfig {
                pcrg: None,
                kv_cache_enabled: true,
                kv_storage_dtype: KvStorageDType::Bf16,
                kv_policy: KvResidencyPolicy::ForceHost,
                kv_refresh_step: Some(1),
                kv_min_cond_tokens: 1,
                kv_min_vram_bytes: 0,
            },
        );
        let refresh_fp8 = run_3step(
            &mut host,
            &mut harness,
            &H3CondOptConfig {
                pcrg: None,
                kv_cache_enabled: true,
                kv_storage_dtype: KvStorageDType::Fp8E4m3,
                kv_policy: KvResidencyPolicy::ForceVram,
                kv_refresh_step: Some(1),
                kv_min_cond_tokens: 1,
                kv_min_vram_bytes: 0,
            },
        );

        assert_eq!(
            refresh_vram.target_video_f32, refresh_host.target_video_f32,
            "mid-loop refresh overwrite + Step-2 reuse must be bit-identical across Tier 0 and Tier 1"
        );
        assert_eq!(
            refresh_vram.target_audio_f32, refresh_host.target_audio_f32,
            "mid-loop refresh overwrite + Step-2 audio must be bit-identical across Tier 0 and Tier 1"
        );
        let vs_stale = max_diff(&refresh_vram.target_video_f32, &no_refresh.target_video_f32);
        assert!(
            vs_stale > 0.0,
            "Step-1 KV refresh overwrite must change Step-2 reuse output relative to unrefreshed Step-0 KV"
        );
        let vs_baseline = max_diff(&baseline.target_video_f32, &refresh_vram.target_video_f32);
        assert!(
            vs_baseline < 5e-2,
            "3-step mid-loop refresh+reuse drifted excessively from uncached baseline ({vs_baseline})"
        );
        let fp8_err = max_diff(&refresh_vram.target_video_f32, &refresh_fp8.target_video_f32);
        assert!(
            fp8_err < 1e-2,
            "FP8 mid-loop refresh overwrite+reuse diverged from BF16 ({fp8_err})"
        );
    }

    #[test]
    fn cond_audio_with_zero_target_audio_runs_cleanly_in_both_kv_cache_and_sample_streams() {
        use crate::ref2va::RefLayoutEntry;

        let cfg = tiny_dit_cfg_for_kv_tests();
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let t_dim = cfg.text_dim as usize;
        let patch = [
            cfg.patch_size[0] as u32,
            cfg.patch_size[1] as u32,
            cfg.patch_size[2] as u32,
        ];
        let schedule = H3DualSchedule::build(2, false).unwrap();

        // Q1 (`hear_source_audio = true, generate_audio = false`):
        // `num_condition_audio_rows > 0` (clean `t = 1.0` audio inside `P`), `target_audio_rows == 0`,
        // unprotected conditioning video `U` (12 rows), and target video `TV`.
        let text_tags = vec![H3_TEXT_TAG; 4];
        let refs = vec![
            RefLayoutEntry::image(2, 2),       // 1 protected image row
            RefLayoutEntry::video(3, 4, 4, 4), // 12 unprotected `<Video 1>` rows + 4 protected cond audio rows
        ];
        let mut plan = Ref2VaPackedPlan::build_with_audio(
            &text_tags, &refs, 64, 64, 5, patch, v_dim, a_dim, false,
        )
        .unwrap();
        assert_eq!(plan.num_condition_audio_rows, 4);
        assert_eq!(plan.target_audio_rows(), 0);
        let init_v = det_vec(plan.video_indices.len() * v_dim, 501, 0.5);
        let init_a = det_vec(plan.audio_indices.len() * a_dim, 502, 0.5);
        plan.set_latents(init_v.clone(), init_a.clone()).unwrap();
        assert_eq!(plan.unprotect_reference_videos(&refs, 0).unwrap(), 12);
        plan.build_timestep_plan(&schedule).unwrap();
        assert!(plan.audio_indices.iter().all(|&i| i < plan.protected_prefix()));

        let text_ht = HostTensor::from_f32_as(
            &det_vec(text_tags.len() * t_dim, 503, 0.5),
            vec![text_tags.len(), t_dim],
            DType::Bf16,
        )
        .unwrap();
        let text_bytes = text_ht.bytes().to_vec();
        let adaln_src = build_synthetic_adaln_source(&cfg, &plan, &schedule);
        let attn_policy = AttentionPolicy::auto();
        let outliers = vec![false; cfg.num_layers];

        let mut host = build_tiny_dit_host(&cfg);
        let norm_weights = load_h3_block_norm_weights_from_store(
            host.store(),
            "model",
            cfg.num_layers,
            cfg.hidden_size as usize,
        )
        .unwrap();
        let mut harness = LocalRunHarness::new();

        let run_q1 = |host: &mut HostAuthorSession,
                      harness: &mut LocalRunHarness,
                      p: &Ref2VaPackedPlan,
                      fold: bool,
                      opt: &H3CondOptConfig|
         -> H3DenoiseOutput {
            let nw = fold.then_some(norm_weights.as_slice());
            let mut env = harness.env();
            let arg = (
                &cfg,
                p,
                &schedule,
                text_bytes.as_slice(),
                &adaln_src,
                &attn_policy,
                &outliers,
                nw,
                opt,
            );
            let out = host
                .run_request_with(&mut env, 1, &arg, |r, (c, p, s, tb, ad, ap, ol, nw_opt, co)| {
                    Box::pin(async move {
                        let out = denoise_h3_ref2va_resumable_on_request(
                            r,
                            c,
                            p,
                            s,
                            H3TextCondInput::HostBf16(tb),
                            None,
                            ad,
                            ap,
                            ol,
                            *nw_opt,
                            co,
                            true,
                            0,
                            true,
                        )
                        .await?;
                        let H3DenoiseOutcome::Completed(out) = out else {
                            panic!("expected Completed")
                        };
                        Ok(out)
                    })
                })
                .unwrap();
            assert_eq!(out.target_audio_rows, 0);
            assert!(out.target_audio_f32.is_empty());
            assert!(!out.target_video_f32.is_empty());
            assert!(out.target_video_f32.iter().all(|v| v.is_finite()));
            out
        };

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max)
        };

        for fold in [false, true] {
            // 1. MultiStreamSampler 1-stream fallback (`cond_audio` packed into `static_dev`).
            let fallback = run_q1(&mut host, &mut harness, &plan, fold, &H3CondOptConfig::disabled());

            // 2. KvCache path with refresh on step 1 -> must match MultiStreamSampler bit-for-bit!
            let kv_refresh = run_q1(
                &mut host,
                &mut harness,
                &plan,
                fold,
                &H3CondOptConfig {
                    pcrg: None,
                    kv_cache_enabled: true,
                    kv_storage_dtype: KvStorageDType::Bf16,
                    kv_policy: KvResidencyPolicy::ForceVram,
                    kv_refresh_step: Some(1),
                    kv_min_cond_tokens: 1,
                    kv_min_vram_bytes: 0,
                },
            );
            assert_eq!(
                max_diff(&fallback.target_video_f32, &kv_refresh.target_video_f32),
                0.0,
                "fold={fold}: Q1 KvCache refresh must match MultiStreamSampler bit-for-bit"
            );

            // 3. KvCache path with Step-0 capture + Step-1 reuse (`cond_audio` inside P).
            let kv_reuse = run_q1(
                &mut host,
                &mut harness,
                &plan,
                fold,
                &H3CondOptConfig {
                    pcrg: None,
                    kv_cache_enabled: true,
                    kv_storage_dtype: KvStorageDType::Bf16,
                    kv_policy: KvResidencyPolicy::ForceVram,
                    kv_refresh_step: None,
                    kv_min_cond_tokens: 1,
                    kv_min_vram_bytes: 0,
                },
            );
            let reuse_err = max_diff(&fallback.target_video_f32, &kv_reuse.target_video_f32);
            assert!(
                reuse_err < 5e-2,
                "fold={fold}: Q1 KvCache reuse drifted excessively ({reuse_err})"
            );
        }

        // 4. Perturbing `cond_audio` must measurably change `target_video_f32`, proving video
        //    tokens genuinely attend to clean `t = 1.0` conditioning audio when target_audio == 0.
        let mut plan_alt_audio = plan.clone();
        let alt_a: Vec<f32> = init_a.iter().map(|v| -2.0 * v + 0.3).collect();
        plan_alt_audio.set_latents(init_v, alt_a).unwrap();
        let out_a = run_q1(&mut host, &mut harness, &plan, true, &H3CondOptConfig::disabled());
        let out_b = run_q1(
            &mut host,
            &mut harness,
            &plan_alt_audio,
            true,
            &H3CondOptConfig::disabled(),
        );
        assert!(
            max_diff(&out_a.target_video_f32, &out_b.target_video_f32) > 1e-4,
            "target video must attend to conditioning audio even when target_audio_rows == 0"
        );
    }
}
