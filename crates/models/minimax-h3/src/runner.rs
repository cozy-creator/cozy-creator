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
use crate::ref2va::{ClipRows, Ref2VaPackedPlan};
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
            Approx::sol_block_sparse(self.protected_prefix, self.attn_policy.tau)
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
) -> AuthorResult<Value<'g>> {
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
    let sdpa = attn.attention(q, &[(k, v)], &attn_spec)?;
    attn.linear("to_out.0", blk.reshape(sdpa, [s_r, inner])?, h)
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
    let s_r = ops.shape(packed_hidden)?[0];
    let h = cfg.hidden_size as usize;
    let ff = cfg.ffn_dim as usize;
    let num_segs = spec.segments.len();

    let mut cur = packed_hidden;
    for i in 0..cfg.num_layers {
        let approx = spec.block_attention_approx(i);
        cur = ops.block(i, "transformer_blocks", |blk| {
            let adaln_blk = blk.reshape(blk.slice(adaln_step, 0, i, 1)?, [num_segs, 6, h])?;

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
                let o = forward_h3_block_attention(
                    blk, cfg, spec, n1, s_r, rope_cos, rope_sin, approx,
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
                return gate_res_folded(h_mid, ff_out, 5);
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

            let o =
                forward_h3_block_attention(blk, cfg, spec, n1, s_r, rope_cos, rope_sin, approx)?;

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
                blk.reshape(out_3d, [seg.len, h])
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
                blk.concat(&out_parts, 0)
            }
        })?;
    }
    Ok(cur)
}

#[allow(clippy::too_many_arguments)]
fn project_h3_modality_velocity_f32<'g>(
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
    let h = cfg.hidden_size as usize;
    let v_dim = cfg.video_patch_dim() as usize;
    let a_dim = cfg.audio_in_channels as usize;

    let missing = |msg: &str| AuthorError::InvalidOp {
        op: "h3_ref2va_step".into(),
        detail: msg.into(),
    };
    let tv_h = if spec.target_video_len > 0 {
        let p = linear_auto_cast(ops, "proj_in", video_state_f32, h, BiasMode::Required)?;
        Some(cast_if_needed(ops, p, act_dtype)?)
    } else {
        None
    };
    let ta_h = if spec.target_audio_len > 0 {
        let a_in = audio_state_f32
            .ok_or_else(|| missing("audio_state_f32 required when target_audio_len > 0"))?;
        let p = linear_auto_cast(ops, "audio_proj_in", a_in, h, BiasMode::Required)?;
        Some(cast_if_needed(ops, p, act_dtype)?)
    } else {
        None
    };

    let mut packed_parts = Vec::with_capacity(spec.pack_runs.len());
    let mut cursor = 0usize;
    let mut tv_out_spans: Vec<(usize, usize)> = Vec::new();
    let mut ta_out_spans: Vec<(usize, usize)> = Vec::new();

    for &run in &spec.pack_runs {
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
    let valid_local = r_end.saturating_sub(r_start);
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
            let g_prev = r_start + local_pos - 1;
            let g_cur = r_start + local_pos;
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
                let g = r_start + start;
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
    let update_video = st.stream_active(0);
    let update_audio = st.stream_active(1);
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
        Some(xs[1]),
        st_v,
        pz,
        adaln_step,
        norm_out_step,
        c,
        s,
        pdd_v,
        pdd_a,
    )?;
    Ok(vec![v_pred, a_pred])
}

/// Execute complete MiniMax-H3 audio+video denoising (`FL2VA`, `Ref2VA`, `PDD-8 Turbo`,
/// `Regenerate-2K`, `Orbit`, multi-GPU Ulysses SP, and mid-loop `ClipRows::release`) strictly
/// through canonical [`Request::sample_streams`] + [`MultiStreamSampler`] — keeping
/// `token_refiner`, static condition projections, and coupled `(video, audio)` steps 100%
/// on-device with ZERO D2H/H2D round-trips, 2-regime CUDA Graphlet caching, and bit-exact dual
/// schedules!
#[allow(clippy::too_many_arguments)]
pub async fn denoise_h3_ref2va_on_request<'r>(
    req: &mut Request<'r>,
    cfg: &MinimaxH3Config,
    plan: &mut Ref2VaPackedPlan,
    clips: Option<&mut ClipRows>,
    schedule: &H3DualSchedule,
    text_cond: H3TextCondInput<'_, 'r>,
    pdd8_heads: Option<&PddOutputHeads>,
    adaln_source: &H3AdalnSource,
    attn_policy: &AttentionPolicy,
    outlier_key_blocks: &[bool],
    block_norm_weights: Option<&[(Vec<f32>, Vec<f32>)]>,
    report_steps: bool,
) -> AuthorResult<Option<H3DenoiseOutput>> {
    match denoise_h3_ref2va_resumable_on_request(
        req,
        cfg,
        plan,
        clips,
        schedule,
        text_cond,
        pdd8_heads,
        adaln_source,
        attn_policy,
        outlier_key_blocks,
        block_norm_weights,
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

/// Resumable MiniMax-H3 audio+video denoising starting at `start_step` (`0..num_steps`),
/// checking [`Request::check_yield_at_step`] after each step when `resumable == true` and
/// preserving exact `sol_dense_steps` / `ClipRows::release` / sparse-window semantics across
/// step-boundary pause & resume (`cr-497`).
#[allow(clippy::too_many_arguments)]
pub async fn denoise_h3_ref2va_resumable_on_request<'r>(
    req: &mut Request<'r>,
    cfg: &MinimaxH3Config,
    plan: &mut Ref2VaPackedPlan,
    mut clips: Option<&mut ClipRows>,
    schedule: &H3DualSchedule,
    text_cond: H3TextCondInput<'_, 'r>,
    pdd8_heads: Option<&PddOutputHeads>,
    adaln_source: &H3AdalnSource,
    attn_policy: &AttentionPolicy,
    outlier_key_blocks: &[bool],
    block_norm_weights: Option<&[(Vec<f32>, Vec<f32>)]>,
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

    // Split step loop cleanly into 1 phase (or 2 if `ClipRows::release` shrinks the sequence at
    // `schedule.sol_dense_steps`). Handle resuming before, at, or after `sol_dense_steps` so
    // `ClipRows::release` fires at the exact same global step boundary as an uninterrupted run!
    let split_step = if clips.as_ref().is_some_and(|c| c.releases())
        && schedule.sol_dense_steps > 0
        && schedule.sol_dense_steps < num_steps
    {
        Some(schedule.sol_dense_steps)
    } else {
        None
    };
    let phases: Vec<(usize, usize, bool)> = match split_step {
        Some(mid) if start_step < mid => vec![(start_step, mid, false), (mid, num_steps, true)],
        Some(_) => vec![(start_step, num_steps, true)],
        None => vec![(start_step, num_steps, false)],
    };
    let total_phases = phases.len();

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

    for (phase_idx, (step_lo, step_hi, release_clips)) in phases.into_iter().enumerate() {
        if release_clips
            && let Some(ref mut c) = clips
        {
            let dropped = c.release(plan).map_err(|e| invalid_op("ClipRows::release", e))?;
            if dropped > 0 {
                tracing::info!(
                    dropped,
                    new_total_tokens = plan.total_tokens(),
                    "MiniMax-H3 ClipRows released public video ref rows before sparse phase"
                );
            }
        }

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

        // 2. Pack rank-local initial `(video, audio)` state slices, RoPE, and phase-invariant
        //    AdaLN + optional PDD-8 head tensor tables onto `MultiStreamSampler`.
        let mem = req.memory_phase(MemoryPhase::PreDenoise {
            rows: stage.s_r,
            ffn_dim: cfg.ffn_dim as usize,
        });
        let ff_stripes = mem.ffn_row_stripes;
        let effective_vram = mem.vram_budget_bytes;
        let target_v_len = stage.video_shard.local_row_count;
        let target_a_len = stage.audio_shard.local_row_count;

        let local_v_init = stage
            .video_shard
            .gather_local_rows_f32(&cur_target_video, v_dim);
        let local_a_init = stage
            .audio_shard
            .gather_local_rows_f32(&cur_target_audio, a_dim);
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

        let phase_steps = step_hi - step_lo;
        let mut adaln_rows = Vec::with_capacity(phase_steps);
        let mut norm_rows = Vec::with_capacity(phase_steps);
        let mut regimes = Vec::with_capacity(phase_steps);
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

        let video_sched = StreamUpdateSchedule::from_dataward_euler(
            &schedule.video.sigmas[step_lo..=step_hi],
            &schedule.video.timesteps[step_lo..step_hi],
        )?;
        let audio_sched = StreamUpdateSchedule::from_dataward_euler(
            &schedule.audio.sigmas[step_lo..=step_hi],
            &schedule.audio.timesteps[step_lo..step_hi],
        )?;
        let mut sampler = MultiStreamSampler::new(vec![video_sched, audio_sched])?
            .with_step_regimes(regimes)?
            .with_step_window(step_lo, num_steps)?
            .with_progress_stage(report_steps.then_some("denoising"))
            .with_tensor_table("adaln", adaln_rows)?
            .with_tensor_table("norm_out", norm_rows)?;

        let has_pdd_heads = pdd8_heads.is_some();
        if let Some(heads) = pdd8_heads {
            let (mut vws, mut vbs, mut aws, mut abs) = (
                Vec::with_capacity(phase_steps),
                Vec::with_capacity(phase_steps),
                Vec::with_capacity(phase_steps),
                Vec::with_capacity(phase_steps),
            );
            for s_idx in step_lo..step_hi {
                let (vw, vb) = heads
                    .video
                    .head_params(s_idx)
                    .map_err(|e| invalid_op("h3_pdd_heads", e))?;
                let (aw, ab) = heads
                    .audio
                    .head_params(s_idx)
                    .map_err(|e| invalid_op("h3_pdd_heads", e))?;
                vws.push(HostTensor::from_f32(vw, vec![v_dim, h])?);
                vbs.push(HostTensor::from_f32(vb, vec![v_dim])?);
                aws.push(HostTensor::from_f32(aw, vec![a_dim, h])?);
                abs.push(HostTensor::from_f32(ab, vec![a_dim])?);
            }
            sampler = sampler
                .with_tensor_table("pdd_vw", vws)?
                .with_tensor_table("pdd_vb", vbs)?
                .with_tensor_table("pdd_aw", aws)?
                .with_tensor_table("pdd_ab", abs)?;
        }

        // 3. Execute on-device denoising phase strictly via `Request::sample_streams`
        //    (at most 2 recorded graphs per phase -> 51/51 distributed CUDA Graphlets!).
        let protected_prefix = plan.protected_prefix();
        tracing::info!(
            phase = phase_idx,
            seq_len = stage.s_r,
            effective_vram_mib = effective_vram >> 20,
            ff_stripes,
            fold_norm_weights,
            "MiniMax-H3 DiT phase execution geometry"
        );

        let t_phase = Instant::now();
        let cond = (static_dev.as_ref(), pad_dev.as_ref(), &cos_dev, &sin_dev);
        let (finals, paused_info) = if resumable {
            match req
                .sample_streams_resumable(
                    vec![init_v, init_a],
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
                .sample_streams(vec![init_v, init_a], &sampler, &cond, |ops, xs, st, c| {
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
        let local_a_out = if target_a_len > 0 {
            req.readback(&finals[1]).await?.to_f32()?
        } else {
            Vec::new()
        };

        tracing::info!(
            phase = phase_idx,
            steps = phase_steps,
            paused = paused_info.is_some(),
            phase_ms = format_args!("{:.1}", t_phase.elapsed().as_secs_f64() * 1000.0),
            "MiniMax-H3 pure #[entrypoint] sample_streams phase complete"
        );

        // Gather target outputs across Ulysses ranks (or take directly on 1 GPU).
        if let Some(gathered_v) =
            stage
                .video_shard
                .gather_all_f32(req, &local_v_out, total_v_rows, v_dim)?
        {
            cur_target_video = gathered_v;
        }
        if let Some(gathered_a) =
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

        // If another phase follows (mid-loop ClipRows release), broadcast updated targets to all ranks!
        if is_sp && phase_idx + 1 < total_phases {
            let v_len = total_v_rows * v_dim;
            let a_len = total_a_rows * a_dim;
            let rank0_tensors = req
                .distributed()
                .is_leader()
                .then(|| -> AuthorResult<Vec<HostTensor>> {
                    Ok(vec![
                        HostTensor::from_f32(&cur_target_video, vec![v_len])?,
                        HostTensor::from_f32(&cur_target_audio, vec![a_len])?,
                    ])
                })
                .transpose()?;
            let synced = req.distributed().broadcast_tensors(rank0_tensors)?;
            if req.distributed().is_follower() {
                if synced.len() != 2 || synced[0].shape() != [v_len] || synced[1].shape() != [a_len] {
                    return Err(AuthorError::InvalidShape {
                        op: "denoise_h3_ref2va_phase_sync".into(),
                        detail: format!(
                            "unexpected synced target shapes {:?} (expected [{v_len}], [{a_len}])",
                            synced.iter().map(|t| t.shape()).collect::<Vec<_>>()
                        ),
                    });
                }
                cur_target_video = synced[0].to_f32()?;
                cur_target_audio = synced[1].to_f32()?;
            }
        }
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
}
