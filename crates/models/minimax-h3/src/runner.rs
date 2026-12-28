//! Unified MiniMax-H3 joint audio-video DiT forward pass, hoisted AdaLN precompute,
//! Sol block-sparse INT8 attention, fused `#5260` `modulate_linear` INT8 FFN, shared-fingerprint
//! dynamic PDD-8 heads + canonical `Request::sample_streams` multi-stream Euler updates, and
//! runtime-owned Ulysses Sequence Parallelism on pure `#[entrypoint]` + `Request<'r>` + `Ops<'g>`
//! (ZERO `HostAuthorSession`, ZERO `RunCtx`, ZERO manual `req.advance` loops).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::adapter::{AttentionBackend, AttentionPolicy};
use strassen::author::{
    BiasMode, CheckpointWeightStore, ProbeWeightResolver, derive_manifest_from_graphs,
};
use strassen::exec::WeightEncoding;
use strassen::exec::ulysses::{UlyssesRankConfig, UlyssesRowShardPlan};
use strassen::manifest::WeightManifest;
use strassen::prelude::*;
pub use strassen_model::canonical_f32_bits;

use crate::pdd::{AdalnPrunedHostTables, AdalnTableLayout, PddOutputHeads};
use crate::plates::H3AdalnCurveStack;
use crate::ref2va::Ref2VaPackedPlan;
use crate::video_regione::{
    H3VideoRegioneBypassReason, H3VideoRegioneCheckpointMeta, H3VideoRegioneConfig,
    H3VideoRegioneDecision, H3VideoRegioneMaskGrid, H3VideoRegionePartition,
    H3VideoRegioneSchedule, H3VideoRegioneStats, H3VideoRegioneTelemetry, analytical_h3_bg_weights,
    estimate_h3_x0_from_euler_step_f32, i32_vec_to_host_tensor, select_video_regione_partition,
    verify_frozen_background_at_refresh, video_regione_author_err,
};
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
    let mut flags = vec![false; num_layers];
    for idx in strassen_model::detect_outlier_qk_norm_layers(
        store,
        slot,
        "transformer_blocks",
        num_layers,
        &["norm_k"],
        false,
    ) {
        flags[idx] = true;
    }
    flags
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
    let x_f32 = ops.cast_if_needed(x, DType::F32)?;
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
///
/// Matches upstream `transformer_minimax_h3.py:124-154,497` (`cr-669`): runs the entire
/// `sinusoid -> linear_1 -> silu -> linear_2 -> silu` chain in `F32`, casting `temb_silu` to
/// `BF16` (or `norm_out.linear.weight`'s dtype) strictly AFTER the final `silu`.
pub fn forward_h3_adaln_time_embed<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    sinusoid: Value<'g>,
) -> AuthorResult<(Value<'g>, Value<'g>)> {
    let temb_out_dt = match ops.weight_encoding("norm_out.linear.weight") {
        Ok(WeightEncoding::F32) => DType::F32,
        Ok(WeightEncoding::F16) => DType::Fp16,
        _ => DType::Bf16,
    };
    forward_h3_adaln_time_embed_with_out_dtype(ops, cfg, sinusoid, temb_out_dt)
}

fn forward_h3_adaln_time_embed_with_out_dtype<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    sinusoid: Value<'g>,
    temb_out_dtype: DType,
) -> AuthorResult<(Value<'g>, Value<'g>)> {
    let te = ops.sub("time_embedder");
    let sin_f32 = ops.cast_if_needed(sinusoid, DType::F32)?;
    let l1 = te.linear_bias_auto_cast("linear_1", sin_f32, cfg.time_embed_hidden_dim as usize)?;
    let h1 = ops.silu(ops.cast_if_needed(l1, DType::F32)?)?;
    let l2 = te.linear_bias_auto_cast("linear_2", h1, cfg.time_embed_dim as usize)?;
    let temb_silu_f32 = ops.silu(ops.cast_if_needed(l2, DType::F32)?)?;
    let temb_silu = ops.cast_if_needed(temb_silu_f32, temb_out_dtype)?;
    let norm_out_raw = ops
        .sub("norm_out")
        .linear_bias_auto_cast("linear", temb_silu, 2 * cfg.hidden_size as usize)?;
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
        .linear_bias_auto_cast("linear", temb_silu, cfg.adaln_out_dim() as usize)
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
    pub(crate) fn block_attention_approx(&self, blk_idx: usize) -> Approx {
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

enum H3BlockKvMode<'g> {
    /// Standard full-sequence self-attention (unchanged monolithic path).
    Standard,
    /// Full-sequence self-attention that also extracts post-RoPE target-video `(K, V)`
    /// (`[tv_start .. tv_start + tv_len)`), optionally pre-gathered by `frozen_idx`.
    CaptureTargetVideo {
        tv_start: usize,
        tv_len: usize,
        frozen_idx: Option<Value<'g>>,
    },
    /// Pruned-sequence asymmetric self-attention: `Q = [P | U | TV_act]` (`s_r = P + U + K`)
    /// attending over `K/V = [P | TV_bg | U | TV_act]` (`seq_k = S_full`) with exact asymmetric
    /// Sol block-sparse sink & diagonal locality alignment (`Approx::sol_block_sparse_asymmetric`).
    PrunedWithBgKv {
        protected_prefix: usize,
        k_bg: Value<'g>,
        v_bg: Value<'g>,
        frozen_idx: Option<Value<'g>>,
    },
}

#[allow(clippy::too_many_arguments)]
fn forward_h3_block_attention_ext<'g>(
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

    match kv_mode {
        H3BlockKvMode::Standard => {
            let mut attn_spec = Attn::new(heads, heads, hd).with_approx(approx);
            if spec.sequence_parallel {
                attn_spec = attn_spec.with_sequence_parallel(spec.global_seq_len);
            }
            let sdpa = attn.attention(q, &[(k, v)], &attn_spec)?;
            let o = attn.linear("to_out.0", blk.reshape(sdpa, [s_r, inner])?, h)?;
            Ok((o, None))
        }
        H3BlockKvMode::CaptureTargetVideo {
            tv_start,
            tv_len,
            frozen_idx,
        } => {
            let mut attn_spec = Attn::new(heads, heads, hd).with_approx(approx);
            if spec.sequence_parallel {
                attn_spec = attn_spec.with_sequence_parallel(spec.global_seq_len);
            }
            let sdpa = attn.attention(q, &[(k, v)], &attn_spec)?;
            let o = attn.linear("to_out.0", blk.reshape(sdpa, [s_r, inner])?, h)?;
            let k_vid = blk.slice(k, 1, tv_start, tv_len)?;
            let v_vid = blk.slice(v, 1, tv_start, tv_len)?;
            let captured = match frozen_idx {
                Some(idx) => (
                    blk.gather_rows(k_vid, idx, 1)?,
                    blk.gather_rows(v_vid, idx, 1)?,
                ),
                None => (k_vid, v_vid),
            };
            Ok((o, Some(captured)))
        }
        H3BlockKvMode::PrunedWithBgKv {
            protected_prefix,
            k_bg,
            v_bg,
            frozen_idx,
        } => {
            let (k_bg_eff, v_bg_eff) = match frozen_idx {
                Some(idx) => (
                    blk.gather_rows(k_bg, idx, 1)?,
                    blk.gather_rows(v_bg, idx, 1)?,
                ),
                None => (k_bg, v_bg),
            };
            let mut kv_sources: Vec<(Value<'g>, Value<'g>)> = Vec::with_capacity(3);
            if protected_prefix > 0 && protected_prefix < s_r {
                kv_sources.push((
                    blk.slice(k, 1, 0, protected_prefix)?,
                    blk.slice(v, 1, 0, protected_prefix)?,
                ));
                kv_sources.push((k_bg_eff, v_bg_eff));
                kv_sources.push((
                    blk.slice(k, 1, protected_prefix, s_r - protected_prefix)?,
                    blk.slice(v, 1, protected_prefix, s_r - protected_prefix)?,
                ));
            } else if protected_prefix == 0 {
                kv_sources.push((k_bg_eff, v_bg_eff));
                kv_sources.push((k, v));
            } else {
                kv_sources.push((k, v));
                kv_sources.push((k_bg_eff, v_bg_eff));
            }
            let pruned_approx = match approx {
                Approx::SolBlockSparse {
                    sink_tokens,
                    tau_bits,
                    ..
                } => Approx::sol_block_sparse_asymmetric(
                    protected_prefix,
                    sink_tokens,
                    f32::from_bits(tau_bits),
                ),
                other => other,
            };
            let attn_spec = Attn::new(heads, heads, hd).with_approx(pruned_approx);
            let sdpa = attn.attention(q, &kv_sources, &attn_spec)?;
            let o = attn.linear("to_out.0", blk.reshape(sdpa, [s_r, inner])?, h)?;
            Ok((o, None))
        }
    }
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

#[allow(clippy::too_many_arguments)]
fn forward_h3_single_dit_block<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    spec: &H3DitBlockSpec,
    blk_idx: usize,
    packed_hidden: Value<'g>,
    adaln_step: Value<'g>,
    rope_cos: Value<'g>,
    rope_sin: Value<'g>,
) -> AuthorResult<Value<'g>> {
    let (h_next, _) = forward_h3_single_dit_block_ext(
        ops,
        cfg,
        spec,
        blk_idx,
        packed_hidden,
        adaln_step,
        rope_cos,
        rope_sin,
        H3BlockKvMode::Standard,
    )?;
    Ok(h_next)
}

#[allow(clippy::too_many_arguments)]
fn forward_h3_single_dit_block_ext<'g>(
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
    let approx = spec.block_attention_approx(blk_idx);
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
            let (o, captured_kv) = forward_h3_block_attention_ext(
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
            let out_h = gate_res_folded(h_mid, ff_out, 5)?;
            return Ok((out_h, captured_kv));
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

        let (o, captured_kv) = forward_h3_block_attention_ext(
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
            let out_h = blk.reshape(out_3d, [seg.len, h])?;
            Ok((out_h, captured_kv))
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
            let out_h = blk.concat(&out_parts, 0)?;
            Ok((out_h, captured_kv))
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
        cur = forward_h3_single_dit_block(
            ops,
            cfg,
            spec,
            i,
            cur,
            adaln_step,
            rope_cos,
            rope_sin,
        )?;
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
        let pred = ops.linear_bias_auto_cast(proj_name, norm_h, out_dim)?;
        ops.cast_if_needed(pred, DType::F32)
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
        Some(t) => Some(ops.cast_if_needed(
            forward_h3_token_refiner(ops, cfg, t)?,
            act_dtype,
        )?),
        None => None,
    };
    let cond_v_h = match cond_video_f32 {
        Some(cv) => Some(ops.cast_if_needed(
            ops.linear_bias_auto_cast("proj_in", cv, h)?,
            act_dtype,
        )?),
        None => None,
    };
    let cond_a_h = match cond_audio_f32 {
        Some(ca) => Some(ops.cast_if_needed(
            ops.linear_bias_auto_cast("audio_proj_in", ca, h)?,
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

/// The bytes of a step's modulation: 6 rows in BF16 for each block and each stretch of tokens.
pub(crate) fn modulation_bytes(cfg: &MinimaxH3Config, stretches: usize) -> u64 {
    2 * 6 * cfg.num_layers as u64 * cfg.hidden_size as u64 * stretches as u64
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
        let p = ops.linear_bias_auto_cast("proj_in", video_state_f32, h)?;
        Some(ops.cast_if_needed(p, act_dtype)?)
    } else {
        None
    };
    let ta_h = if target_audio_len > 0 {
        let a_in = audio_state_f32
            .ok_or_else(|| missing("audio_state_f32 required when target_audio_len > 0"))?;
        let p = ops.linear_bias_auto_cast("audio_proj_in", a_in, h)?;
        Some(ops.cast_if_needed(p, act_dtype)?)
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

/// Optional in-pipeline Video `RegionE` configuration & clean source latent (`z_src`) passed into
/// [`denoise_h3_ref2va_with_regione_on_request`] for `_/minimax-h3` Video `edit` (`cr-768`).
pub struct H3VideoRegioneRunInput<'a> {
    /// Clean, un-noised, full-grid patchified source video plate latent `[N_vid * v_dim]` F32.
    pub z_src_packed_f32: &'a [f32],
    pub config: H3VideoRegioneConfig,
    /// Optional saved RegionE decision from a `COZYSC01` pause checkpoint for deterministic resume.
    pub resume: Option<&'a H3VideoRegioneCheckpointMeta>,
}

/// Completed Ref2VA/FL2VA denoising outputs on rank 0 (followers return `None`).
pub struct H3DenoiseOutput {
    pub target_video_f32: Vec<f32>,
    pub target_audio_f32: Vec<f32>,
    pub target_audio_rows: usize,
    pub target_audio_cols: usize,
    pub regione_telemetry: Option<H3VideoRegioneTelemetry>,
    pub regione_active_mask_3d: Option<H3VideoRegioneMaskGrid>,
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
        regione_resume: Option<H3VideoRegioneCheckpointMeta>,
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

#[allow(clippy::too_many_arguments)]
async fn run_h3_monolithic_subrange<'r>(
    req: &mut Request<'r>,
    cfg: &MinimaxH3Config,
    plan: &Ref2VaPackedPlan,
    schedule: &H3DualSchedule,
    stage: &LocalRef2VaStage,
    pdd8_heads: Option<&PddOutputHeads>,
    adaln_source: &H3AdalnSource,
    attn_policy: &AttentionPolicy,
    outlier_key_blocks: &[bool],
    block_norm_weights: Option<&[(Vec<f32>, Vec<f32>)]>,
    static_dev: Option<&Tensor<'r>>,
    pad_dev: Option<&Tensor<'r>>,
    cos_dev: &Tensor<'r>,
    sin_dev: &Tensor<'r>,
    cur_v: Tensor<'r>,
    cur_a: Option<Tensor<'r>>,
    ff_stripes: usize,
    report_steps: bool,
    resumable: bool,
    sub_lo: usize,
    sub_hi: usize,
) -> AuthorResult<SampleOutcome<'r, (Tensor<'r>, Option<Tensor<'r>>)>> {
    let num_steps = schedule.num_evaluations();
    let h = cfg.hidden_size as usize;
    let v_dim = cfg.video_patch_dim() as usize;
    let a_dim = cfg.audio_in_channels as usize;
    let is_sp = req.distributed().rank().is_distributed();
    let fold_norm_weights = block_norm_weights.is_some();
    let target_v_len = stage.video_shard.local_row_count;
    let target_a_len = stage.audio_shard.local_row_count;
    let has_audio_stream = cur_a.is_some();

    let (r_start, r_end) = stage.local_packed_range;
    let (phase_segments, per_step_segments) =
        build_phase_local_segments(plan, sub_lo, sub_hi, r_start, r_end, stage.pad_len)
            .map_err(|e| invalid_op("build_phase_local_segments", e))?;

    let run_steps = sub_hi - sub_lo;
    let mut adaln_rows = Vec::with_capacity(run_steps);
    let mut norm_rows = Vec::with_capacity(run_steps);
    let mut regimes = Vec::with_capacity(run_steps);
    let mut regime_rep_step = [sub_lo, sub_lo];
    let mut seen_regime = [false, false];

    for (rel, s_idx) in (sub_lo..sub_hi).enumerate() {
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
        &schedule.video.sigmas[sub_lo..=sub_hi],
        &schedule.video.timesteps[sub_lo..sub_hi],
    )?;
    let streams = if has_audio_stream {
        let audio_sched = StreamUpdateSchedule::from_dataward_euler(
            &schedule.audio.sigmas[sub_lo..=sub_hi],
            &schedule.audio.timesteps[sub_lo..sub_hi],
        )?;
        vec![video_sched, audio_sched]
    } else {
        vec![video_sched]
    };
    let mut sampler = MultiStreamSampler::new(streams)?
        .with_step_regimes(regimes)?
        .with_step_window(sub_lo, num_steps)?
        .with_progress_stage(report_steps.then_some("denoising"))
        .with_tensor_table("adaln", adaln_rows)?
        .with_tensor_table("norm_out", norm_rows)?;

    let has_pdd_heads = pdd8_heads.is_some();
    if let Some(heads) = pdd8_heads {
        let mut vws = Vec::with_capacity(run_steps);
        let mut vbs = Vec::with_capacity(run_steps);
        let mut aws = Vec::with_capacity(if has_audio_stream { run_steps } else { 0 });
        let mut abs = Vec::with_capacity(if has_audio_stream { run_steps } else { 0 });
        for s_idx in sub_lo..sub_hi {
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

    let protected_prefix = plan.protected_prefix();
    let cond = (static_dev, pad_dev, cos_dev, sin_dev);
    let init_streams = match cur_a {
        Some(a) => vec![cur_v, a],
        None => vec![cur_v],
    };
    let unpack = |mut ts: Vec<Tensor<'r>>| -> (Tensor<'r>, Option<Tensor<'r>>) {
        let a_out = if has_audio_stream { ts.pop() } else { None };
        let v_out = ts.remove(0);
        (v_out, a_out)
    };
    if resumable {
        match req
            .sample_streams_resumable(init_streams, &sampler, &cond, |ops, xs, st, c| {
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
            .await?
        {
            SampleOutcome::Completed(ts) => Ok(SampleOutcome::Completed(unpack(ts))),
            SampleOutcome::Paused {
                state_tensors,
                next_step,
                total_steps,
            } => Ok(SampleOutcome::Paused {
                state_tensors,
                next_step,
                total_steps,
            }),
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
        Ok(SampleOutcome::Completed(unpack(ts)))
    }
}

/// Verify single-GPU contiguous trailing target video `[tv_start .. global_seq)` and return `tv_start`.
fn contiguous_trailing_target_video(
    plan: &Ref2VaPackedPlan,
    stage: &LocalRef2VaStage,
) -> Option<usize> {
    let total_v = plan.target_video_rows();
    if total_v == 0
        || stage.pad_len != 0
        || stage.local_packed_range != (0, stage.global_seq)
        || total_v > stage.global_seq
    {
        return None;
    }
    let tv_start = stage.global_seq - total_v;
    let tv_indices = &plan.video_indices[plan.num_condition_video_rows..];
    if tv_indices.len() != total_v {
        return None;
    }
    if !tv_indices
        .iter()
        .enumerate()
        .all(|(i, &pos)| pos == tv_start + i)
    {
        return None;
    }
    if stage.pack_runs.last()
        != Some(&H3PackRun::TargetVideo {
            offset: 0,
            len: total_v,
        })
    {
        return None;
    }
    if stage.pack_runs[..stage.pack_runs.len() - 1]
        .iter()
        .any(|r| matches!(r, H3PackRun::TargetVideo { .. }))
    {
        return None;
    }
    Some(tv_start)
}

fn create_h3_bg_kv_cache<'r>(
    req: &mut Request<'r>,
    cfg: &MinimaxH3Config,
    effective_vram: u64,
) -> AuthorResult<KvCache<'r>> {
    let mut kv_cfg = KvCacheConfig::for_diffusion_prefix(
        cfg.num_layers,
        KvStorageDType::Fp8E4m3,
        KvResidencyPolicy::Auto,
    );
    if effective_vram > 0 {
        let one_block_bytes: u64 = [
            "transformer_blocks.0.attn.to_q.weight",
            "transformer_blocks.0.attn.to_k.weight",
            "transformer_blocks.0.attn.to_v.weight",
            "transformer_blocks.0.attn.to_out.0.weight",
            "transformer_blocks.0.ff.net.0.proj.weight",
            "transformer_blocks.0.ff.net.2.weight",
        ]
        .iter()
        .filter_map(|k| req.weight_bytes(Some("model"), k))
        .sum();
        let all_dit_bytes = one_block_bytes.saturating_mul(cfg.num_layers as u64);
        let tier0_reserve = all_dit_bytes.saturating_add(3 * (1u64 << 30));
        let single_slot_reserve = one_block_bytes.saturating_add(2 * (1u64 << 30));
        kv_cfg = kv_cfg
            .with_vram_budget(effective_vram.saturating_sub(tier0_reserve))
            .with_vram_budget_without_ram(effective_vram.saturating_sub(single_slot_reserve));
    }
    req.create_kv_cache(kv_cfg)
}

/// Scatter active `[K, v_dim]` and analytically interpolated frozen background `[N_bg, v_dim]`
/// video tokens back into full `[N_vid, v_dim]` order on device.
async fn scatter_h3_video_at_sigma<'r>(
    req: &mut Request<'r>,
    x_active: &Tensor<'r>,
    z_src_frozen: &Tensor<'r>,
    x_bg_anchor: &Tensor<'r>,
    scatter_inv_perm: &Tensor<'r>,
    sigma: f32,
    sigma_anchor: f32,
) -> AuthorResult<Tensor<'r>> {
    let (w_src, w_anchor) = analytical_h3_bg_weights(sigma, sigma_anchor)
        .map_err(|e| video_regione_author_err("h3_video_regione::bg_weights", e))?;
    if w_anchor == 0.0 && w_src == 1.0 {
        return req
            .compute(
                &(x_active, z_src_frozen, scatter_inv_perm),
                |ops, (act, frz, perm)| {
                    let merged = ops.concat(&[act, frz], 0)?;
                    ops.gather_rows(merged, perm, 0)
                },
            )
            .await;
    }
    if w_src == 0.0 && w_anchor == 1.0 {
        return req
            .compute(
                &(x_active, x_bg_anchor, scatter_inv_perm),
                |ops, (act, anc, perm)| {
                    let merged = ops.concat(&[act, anc], 0)?;
                    ops.gather_rows(merged, perm, 0)
                },
            )
            .await;
    }
    req.compute(
        &(x_active, z_src_frozen, x_bg_anchor, scatter_inv_perm),
        |ops, (act, z_frz, anc, perm)| {
            let a = ops.scale(z_frz, w_src)?;
            let b = ops.scale(anc, w_anchor)?;
            let bg = ops.add(a, b)?;
            let merged = ops.concat(&[act, bg], 0)?;
            ops.gather_rows(merged, perm, 0)
        },
    )
    .await
}

enum H3BlockwiseStepMode<'a, 'r> {
    /// Full-sequence step writing post-RoPE target-video `(K, V)` (optionally pre-gathered by
    /// `frozen_idx`) into `bg_kv_cache`. Returns `kv_capture_oom = true` if memory pressure hits.
    Capture {
        bg_kv_cache: &'a mut KvCache<'r>,
        tv_start: usize,
        tv_len: usize,
        frozen_idx: Option<&'a Tensor<'r>>,
    },
    /// Pruned-sequence step reading `(K_bg, V_bg)` from `bg_kv_cache` with overlapped
    /// `prefetch_layer(blk + 1)` and attending `[P | U | TV_act]` over `[P | TV_bg | U | TV_act]`.
    Pruned {
        bg_kv_cache: &'a mut KvCache<'r>,
        protected_prefix: usize,
        frozen_idx: Option<&'a Tensor<'r>>,
    },
}

/// Execute ONE MiniMax-H3 denoising step block-by-block (`Capture` or `Pruned`) with exact FP32
/// data-ward Euler updates on `(video_state, audio_state)` and zero extra host round-trips.
/// Returns `(next_video, next_audio, kv_capture_oom)`.
#[allow(clippy::too_many_arguments)]
async fn run_h3_blockwise_step<'r>(
    req: &mut Request<'r>,
    cfg: &MinimaxH3Config,
    plan: &Ref2VaPackedPlan,
    schedule: &H3DualSchedule,
    s_idx: usize,
    pack_runs: &[H3PackRun],
    step_segments: &[H3PackedSegment],
    global_seq: usize,
    protected_prefix: usize,
    attn_policy: &AttentionPolicy,
    outlier_key_blocks: &[bool],
    block_norm_weights: Option<&[(Vec<f32>, Vec<f32>)]>,
    adaln_source: &H3AdalnSource,
    pdd8_heads: Option<&PddOutputHeads>,
    ff_stripes: usize,
    video_len: usize,
    target_a_len: usize,
    video_state: &Tensor<'r>,
    audio_state: Option<&Tensor<'r>>,
    static_dev: Option<&Tensor<'r>>,
    cos_dev: &Tensor<'r>,
    sin_dev: &Tensor<'r>,
    mut mode: H3BlockwiseStepMode<'_, 'r>,
) -> AuthorResult<(Tensor<'r>, Option<Tensor<'r>>, bool)> {
    req.check_cancelled()?;
    let num_steps = schedule.num_evaluations();
    let h = cfg.hidden_size as usize;
    let v_dim = cfg.video_patch_dim() as usize;
    let a_dim = cfg.audio_in_channels as usize;
    let fold_norm_weights = block_norm_weights.is_some();
    let has_audio_stream = audio_state.is_some();

    let slot_ts = &plan.row_timestep_plan[s_idx].unique_timesteps;
    let tv = schedule.video.timesteps[s_idx];
    let ta = schedule.audio.timesteps[s_idx];
    let (adaln_h, norm_h) = adaln_source
        .pack_step_tensors_with_norms(
            cfg.num_layers,
            h,
            step_segments,
            slot_ts,
            &[tv, ta],
            DType::Bf16,
            block_norm_weights,
        )
        .map_err(|e| invalid_op("pack_step_tensors_with_norms", e))?;
    let adaln_dev = req.import(adaln_h).await?;
    let norm_out_dev = req.import(norm_h).await?;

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
    let update_video = video_len > 0 && dt_v != 0.0;
    let update_audio = has_audio_stream && target_a_len > 0 && dt_a != 0.0;

    let dt_v_dev = req.import(HostTensor::from_f32(&[dt_v], [1])?).await?;
    let dt_a_dev = if has_audio_stream {
        Some(req.import(HostTensor::from_f32(&[dt_a], [1])?).await?)
    } else {
        None
    };

    let pdd_v_dev = if let (Some(heads), true) = (pdd8_heads, update_video) {
        let (vw, vb) = heads
            .video
            .head_params(s_idx)
            .map_err(|e| invalid_op("h3_pdd_heads", e))?;
        Some((
            req.import(HostTensor::from_f32(vw, vec![v_dim, h])?).await?,
            req.import(HostTensor::from_f32(vb, vec![v_dim])?).await?,
        ))
    } else {
        None
    };
    let pdd_a_dev = if let (Some(heads), true) = (pdd8_heads, update_audio) {
        let (aw, ab) = heads
            .audio
            .head_params(s_idx)
            .map_err(|e| invalid_op("h3_pdd_heads", e))?;
        Some((
            req.import(HostTensor::from_f32(aw, vec![a_dim, h])?).await?,
            req.import(HostTensor::from_f32(ab, vec![a_dim])?).await?,
        ))
    } else {
        None
    };

    // Derive output hidden spans directly from `pack_runs` (mirrors `pack_h3_ref2va_step_inputs`).
    let mut tv_out_spans: Vec<(usize, usize)> = Vec::new();
    let mut ta_out_spans: Vec<(usize, usize)> = Vec::new();
    let mut cursor = 0usize;
    for &run in pack_runs {
        match run {
            H3PackRun::Static { len, .. } | H3PackRun::Pad { len } => cursor += len,
            H3PackRun::TargetAudio { len, .. } => {
                ta_out_spans.push((cursor, len));
                cursor += len;
            }
            H3PackRun::TargetVideo { len, .. } => {
                tv_out_spans.push((cursor, len));
                cursor += len;
            }
        }
    }

    // 1. Step prologue: embed video + audio states and pack with static conditioning rows.
    let mut cur_hidden = req
        .compute(
            &(video_state, audio_state, static_dev),
            |ops, (v_in, a_in, st_in)| {
                let (packed, _, _) = pack_h3_ref2va_step_inputs(
                    ops,
                    cfg,
                    pack_runs,
                    video_len,
                    target_a_len,
                    DType::Bf16,
                    v_in,
                    a_in,
                    st_in,
                    None,
                )?;
                Ok(packed)
            },
        )
        .await?;

    // 2. Execute all 50 DiT blocks with per-block KV capture or overlapped KV prefetch.
    let blk_spec = H3DitBlockSpec {
        segments: step_segments.to_vec(),
        step_idx: s_idx,
        total_steps: num_steps,
        global_seq_len: global_seq,
        protected_prefix,
        attn_policy: attn_policy.clone(),
        outlier_key_blocks: outlier_key_blocks.to_vec(),
        sequence_parallel: false,
        ff_stripes,
        fold_norm_weights,
    };

    let mut kv_capture_oom = false;
    match &mut mode {
        H3BlockwiseStepMode::Capture {
            bg_kv_cache,
            tv_start,
            tv_len,
            frozen_idx,
        } => {
            let (tv_start, tv_len, frozen_idx) = (*tv_start, *tv_len, *frozen_idx);
            for blk_idx in 0..cfg.num_layers {
                req.check_cancelled()?;
                if !kv_capture_oom {
                    let mut outs = req
                        .compute_many(
                            &(&cur_hidden, &adaln_dev, cos_dev, sin_dev, frozen_idx),
                            |ops, (x, ad, c, s, fi)| {
                                let (h_next, cap) = forward_h3_single_dit_block_ext(
                                    ops,
                                    cfg,
                                    &blk_spec,
                                    blk_idx,
                                    x,
                                    ad,
                                    c,
                                    s,
                                    H3BlockKvMode::CaptureTargetVideo {
                                        tv_start,
                                        tv_len,
                                        frozen_idx: fi,
                                    },
                                )?;
                                let (k_cap, v_cap) = cap.expect("CaptureTargetVideo emits KV");
                                Ok(vec![h_next, k_cap, v_cap])
                            },
                        )
                        .await?;
                    let v_cap = outs.pop().expect("v_cap");
                    let k_cap = outs.pop().expect("k_cap");
                    let h_next = outs.pop().expect("h_next");
                    // Replace `cur_hidden` BEFORE writing KV so prior block activation frees immediately.
                    cur_hidden = h_next;
                    if let Err(err) = bg_kv_cache.write_layer(blk_idx, &k_cap, &v_cap) {
                        if err.is_oom() || err.lacks_room_on_card() {
                            tracing::info!(
                                blk_idx,
                                "MiniMax-H3 Video RegionE KV capture bypassed due to memory budget: {err}"
                            );
                            let _ = bg_kv_cache.clear();
                            kv_capture_oom = true;
                        } else {
                            return Err(err);
                        }
                    }
                    drop((k_cap, v_cap));
                } else {
                    cur_hidden = req
                        .compute(
                            &(&cur_hidden, &adaln_dev, cos_dev, sin_dev),
                            |ops, (x, ad, c, s)| {
                                forward_h3_single_dit_block(
                                    ops, cfg, &blk_spec, blk_idx, x, ad, c, s,
                                )
                            },
                        )
                        .await?;
                }
            }
        }
        H3BlockwiseStepMode::Pruned {
            bg_kv_cache,
            protected_prefix: pp,
            frozen_idx,
        } => {
            let (pp, frozen_idx) = (*pp, *frozen_idx);
            if cfg.num_layers > 0 {
                bg_kv_cache.prefetch_layer(0)?;
            }
            for blk_idx in 0..cfg.num_layers {
                req.check_cancelled()?;
                if blk_idx + 1 < cfg.num_layers {
                    bg_kv_cache.prefetch_layer(blk_idx + 1)?;
                }
                let (k_bg, v_bg) = bg_kv_cache.read_layer(blk_idx)?;
                let next_h = req
                    .compute(
                        &(
                            (&cur_hidden, &adaln_dev, cos_dev, sin_dev),
                            (&k_bg, &v_bg),
                            frozen_idx,
                        ),
                        |ops, ((x, ad, c, s), (kb, vb), fi)| {
                            let (h_next, _) = forward_h3_single_dit_block_ext(
                                ops,
                                cfg,
                                &blk_spec,
                                blk_idx,
                                x,
                                ad,
                                c,
                                s,
                                H3BlockKvMode::PrunedWithBgKv {
                                    protected_prefix: pp,
                                    k_bg: kb,
                                    v_bg: vb,
                                    frozen_idx: fi,
                                },
                            )?;
                            Ok(h_next)
                        },
                    )
                    .await?;
                drop((k_bg, v_bg));
                cur_hidden = next_h;
            }
        }
    }

    // 3. Step epilogue: output velocity projection + exact FP32 data-ward Euler update.
    let pdd_v_refs = pdd_v_dev.as_ref().map(|(w, b)| (w, b));
    let pdd_a_refs = pdd_a_dev.as_ref().map(|(w, b)| (w, b));
    let mut step_outs = req
        .compute_many(
            &(
                (&cur_hidden, video_state, audio_state, &norm_out_dev),
                (&dt_v_dev, dt_a_dev.as_ref()),
                pdd_v_refs,
                pdd_a_refs,
            ),
            |ops, ((hid, v_in, a_in_opt, norm_out), (dt_vv, dt_av_opt), pdd_v, pdd_a)| {
                let next_v = if update_video {
                    let v_h = concat_hidden_spans(ops, hid, &tv_out_spans)?;
                    let v_pred = project_h3_modality_velocity_f32(
                        ops, cfg, v_h, video_len, norm_out, 0, "proj_out", v_dim, pdd_v,
                    )?;
                    ops.add(v_in, ops.scale_by(v_pred, dt_vv)?)?
                } else {
                    v_in
                };
                if let Some(a_in) = a_in_opt {
                    let next_a = if update_audio {
                        let dt_av = dt_av_opt.expect("dt_a_dev present when audio stream active");
                        let a_h = concat_hidden_spans(ops, hid, &ta_out_spans)?;
                        let a_pred = project_h3_modality_velocity_f32(
                            ops,
                            cfg,
                            a_h,
                            target_a_len,
                            norm_out,
                            1,
                            "audio_proj_out",
                            a_dim,
                            pdd_a,
                        )?;
                        ops.add(a_in, ops.scale_by(a_pred, dt_av)?)?
                    } else {
                        a_in
                    };
                    Ok(vec![next_v, next_a])
                } else {
                    Ok(vec![next_v])
                }
            },
        )
        .await?;
    drop((cur_hidden, adaln_dev, norm_out_dev, dt_v_dev, dt_a_dev, pdd_v_dev, pdd_a_dev));
    req.sync_compute()?;

    let next_a = if has_audio_stream {
        step_outs.pop()
    } else {
        None
    };
    let next_v = step_outs.remove(0);
    Ok((next_v, next_a, kv_capture_oom))
}

struct PrunedH3DeviceState<'r> {
    partition: H3VideoRegionePartition,
    active_idx: Tensor<'r>,
    frozen_idx: Tensor<'r>,
    scatter_inv_perm: Tensor<'r>,
    z_src_frozen: Tensor<'r>,
    x_bg_anchor: Tensor<'r>,
    sigma_anchor: f32,
    cos_pruned: Tensor<'r>,
    sin_pruned: Tensor<'r>,
    pruned_pack_runs: Vec<H3PackRun>,
    pruned_global_indices: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
async fn build_pruned_h3_device_state<'r>(
    req: &mut Request<'r>,
    stage: &LocalRef2VaStage,
    partition: H3VideoRegionePartition,
    tv_start: usize,
    v_dim: usize,
    half: usize,
    z_src_packed_f32: &[f32],
    cur_full_video: &Tensor<'r>,
    sigma_anchor: f32,
) -> AuthorResult<(PrunedH3DeviceState<'r>, Tensor<'r>)> {
    let k = partition.active_indices.len();
    let total_v = partition.active_mask_3d.len();
    let active_idx = req
        .import(i32_vec_to_host_tensor(&partition.active_indices)?)
        .await?;
    let frozen_idx = req
        .import(i32_vec_to_host_tensor(&partition.frozen_indices)?)
        .await?;
    let scatter_inv_perm = req
        .import(i32_vec_to_host_tensor(&partition.scatter_inv_perm)?)
        .await?;

    let z_src_dev = req
        .import(HostTensor::from_f32(z_src_packed_f32, vec![total_v, v_dim])?)
        .await?;
    let z_src_frozen = req
        .compute(&(&z_src_dev, &frozen_idx), |ops, (z, idx)| {
            ops.gather_rows(z, idx, 0)
        })
        .await?;
    drop(z_src_dev);

    let x_active = req
        .compute(&(cur_full_video, &active_idx), |ops, (x, idx)| {
            ops.gather_rows(x, idx, 0)
        })
        .await?;
    let x_bg_anchor = req
        .compute(&(cur_full_video, &frozen_idx), |ops, (x, idx)| {
            ops.gather_rows(x, idx, 0)
        })
        .await?;

    // Build pruned RoPE tables `[tv_start + K, half]` preserving 100% of text/ref/guide/audio
    // RoPE rows verbatim and gathering active target-video RoPE rows.
    let s_live = tv_start + k;
    let mut cos_p = Vec::with_capacity(s_live * half);
    let mut sin_p = Vec::with_capacity(s_live * half);
    cos_p.extend_from_slice(&stage.rope_cos[..tv_start * half]);
    sin_p.extend_from_slice(&stage.rope_sin[..tv_start * half]);
    let mut pruned_global_indices = Vec::with_capacity(s_live);
    pruned_global_indices.extend(0..tv_start);
    for &a_i32 in &partition.active_indices {
        let g = tv_start + (a_i32 as usize);
        pruned_global_indices.push(g);
        cos_p.extend_from_slice(&stage.rope_cos[g * half..(g + 1) * half]);
        sin_p.extend_from_slice(&stage.rope_sin[g * half..(g + 1) * half]);
    }
    let cos_pruned = req
        .import(HostTensor::from_f32(&cos_p, vec![s_live, half])?)
        .await?;
    let sin_pruned = req
        .import(HostTensor::from_f32(&sin_p, vec![s_live, half])?)
        .await?;

    let mut pruned_pack_runs = stage.pack_runs.clone();
    if let Some(H3PackRun::TargetVideo { len, .. }) = pruned_pack_runs.last_mut() {
        *len = k;
    }

    Ok((
        PrunedH3DeviceState {
            partition,
            active_idx,
            frozen_idx,
            scatter_inv_perm,
            z_src_frozen,
            x_bg_anchor,
            sigma_anchor,
            cos_pruned,
            sin_pruned,
            pruned_pack_runs,
            pruned_global_indices,
        },
        x_active,
    ))
}

/// Execute complete MiniMax-H3 audio+video denoising (`FL2VA`, `Ref2VA`, `PDD-8 Turbo`,
/// `Regenerate-2K`, `Orbit`, and multi-GPU Ulysses SP) strictly through canonical
/// [`Request::sample_streams`] — keeping `token_refiner`, static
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
    report_steps: bool,
    start_step: usize,
    resumable: bool,
) -> AuthorResult<H3DenoiseOutcome> {
    denoise_h3_ref2va_with_regione_on_request(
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
        report_steps,
        start_step,
        resumable,
        None,
    )
    .await
}

/// Resumable MiniMax-H3 audio+video denoising with optional `cr-768` in-pipeline Video `RegionE`
/// asymmetric Q-pruning + frozen background KV (`strassen::KvCache`, FP8 E4M3FN) + `M_dit(t, y, x)`
/// spacetime mask output for Video Snapback.
#[allow(clippy::too_many_arguments)]
pub async fn denoise_h3_ref2va_with_regione_on_request<'r>(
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
    report_steps: bool,
    start_step: usize,
    resumable: bool,
    regione: Option<H3VideoRegioneRunInput<'_>>,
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
            regione_telemetry: None,
            regione_active_mask_3d: None,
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

    // 2. Import initial `(video, audio)` states and RoPE tables.
    let mem = req.memory_phase(MemoryPhase::PreDenoise {
        rows: stage.s_r,
        ffn_dim: cfg.ffn_dim as usize,
    });
    let ff_stripes = mem.ffn_row_stripes;
    let effective_vram = mem.vram_budget_bytes;
    let target_v_len = stage.video_shard.local_row_count;
    let target_a_len = stage.audio_shard.local_row_count;
    let has_audio_stream = total_a_rows > 0;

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
    let init_a = if has_audio_stream {
        Some(
            req.import(HostTensor::from_f32(
                &local_a_init,
                vec![target_a_len.max(1), a_dim],
            )?)
            .await?,
        )
    } else {
        None
    };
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

    let protected_prefix = plan.protected_prefix();
    tracing::info!(
        start_step = step_lo,
        total_steps = num_steps,
        seq_len = stage.s_r,
        protected_prefix,
        effective_vram_mib = effective_vram >> 20,
        ff_stripes,
        fold_norm_weights,
        regione_enabled = regione.is_some() && !is_sp,
        "MiniMax-H3 DiT execution geometry"
    );

    let t_run = Instant::now();

    // Check Video RegionE schedule & single-GPU trailing-target eligibility.
    let active_regione = if !is_sp {
        regione.and_then(|reg_in| {
            let sched = H3VideoRegioneSchedule::plan(schedule, &reg_in.config)?;
            let expected_z_len = total_v_rows.checked_mul(v_dim)?;
            if reg_in.z_src_packed_f32.len() != expected_z_len {
                return None;
            }
            Some((reg_in, sched))
        })
    } else {
        None
    };

    // Fast unchanged monolithic path when Video RegionE is disabled / inapplicable (generate,
    // retake, upscale, orbit, Exact profile, Ulysses SP, or COZY_H3_VIDEO_REGIONE=0).
    let Some((reg_in, reg_sched)) = active_regione else {
        let outcome = run_h3_monolithic_subrange(
            req,
            cfg,
            plan,
            schedule,
            &stage,
            pdd8_heads,
            adaln_source,
            attn_policy,
            outlier_key_blocks,
            block_norm_weights,
            static_dev.as_ref(),
            pad_dev.as_ref(),
            &cos_dev,
            &sin_dev,
            init_v,
            init_a,
            ff_stripes,
            report_steps,
            resumable,
            step_lo,
            step_hi,
        )
        .await?;
        let (final_v, final_a, paused_info) = match outcome {
            SampleOutcome::Completed((v, a)) => (v, a, None),
            SampleOutcome::Paused {
                mut state_tensors,
                next_step,
                total_steps,
            } => {
                let a = if has_audio_stream {
                    state_tensors.pop()
                } else {
                    None
                };
                let v = state_tensors.remove(0);
                (v, a, Some((next_step, total_steps)))
            }
        };
        let local_v_out = if target_v_len > 0 {
            req.readback(&final_v).await?.to_f32()?
        } else {
            Vec::new()
        };
        let local_a_out = if let Some(a_t) = final_a.as_ref().filter(|_| target_a_len > 0) {
            req.readback(a_t).await?.to_f32()?
        } else {
            Vec::new()
        };
        tracing::info!(
            steps = step_hi - step_lo,
            paused = paused_info.is_some(),
            elapsed_ms = format_args!("{:.1}", t_run.elapsed().as_secs_f64() * 1000.0),
            "MiniMax-H3 pure #[entrypoint] sample_streams complete"
        );
        if let Some(gathered_v) = req.distributed().gather_row_shards_f32(
            &stage.video_shard,
            &local_v_out,
            total_v_rows,
            v_dim,
        )? {
            cur_target_video = gathered_v;
        }
        if has_audio_stream
            && let Some(gathered_a) = req.distributed().gather_row_shards_f32(
                &stage.audio_shard,
                &local_a_out,
                total_a_rows,
                a_dim,
            )?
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
                regione_resume: None,
            });
        }
        if is_sp && rank_cfg.rank != 0 {
            return Ok(H3DenoiseOutcome::FollowerCompleted);
        }
        return Ok(H3DenoiseOutcome::Completed(H3DenoiseOutput {
            target_video_f32: cur_target_video,
            target_audio_f32: cur_target_audio,
            target_audio_rows: total_a_rows,
            target_audio_cols: a_dim,
            regione_telemetry: None,
            regione_active_mask_3d: None,
        }));
    };

    // ------------------------------------------------------------------------
    // In-Pipeline Video RegionE Path (single-GPU Video `edit`, 8-step Turbo & Full)
    // ------------------------------------------------------------------------
    let f_lat = plan.num_latent_frames as usize;
    let ph = (plan.latent_height / plan.patch_size[1]) as usize;
    let pw = (plan.latent_width / plan.patch_size[2]) as usize;

    // Helper closure-style finish on bypass / VRAM fallback / refresh unfreeze.
    macro_rules! finish_full_canvas_from {
        ($v_cur:expr, $a_cur:expr, $from_step:expr, $telem:expr, $pause_meta:expr) => {{
            let (out_v, out_a, paused_info) = if $from_step < num_steps {
                match run_h3_monolithic_subrange(
                    req,
                    cfg,
                    plan,
                    schedule,
                    &stage,
                    pdd8_heads,
                    adaln_source,
                    attn_policy,
                    outlier_key_blocks,
                    block_norm_weights,
                    static_dev.as_ref(),
                    pad_dev.as_ref(),
                    &cos_dev,
                    &sin_dev,
                    $v_cur,
                    $a_cur,
                    ff_stripes,
                    report_steps,
                    resumable,
                    $from_step,
                    num_steps,
                )
                .await?
                {
                    SampleOutcome::Completed((v, a)) => (v, a, None),
                    SampleOutcome::Paused {
                        mut state_tensors,
                        next_step,
                        total_steps,
                    } => {
                        let a = if has_audio_stream {
                            state_tensors.pop()
                        } else {
                            None
                        };
                        let v = state_tensors.remove(0);
                        (v, a, Some((next_step, total_steps)))
                    }
                }
            } else {
                ($v_cur, $a_cur, None)
            };
            let v_host = req.readback(&out_v).await?.to_f32()?;
            let a_host = match out_a.as_ref() {
                Some(at) => req.readback(at).await?.to_f32()?,
                None => Vec::new(),
            };
            if let Some((next_step, total_steps)) = paused_info {
                return Ok(H3DenoiseOutcome::Paused {
                    next_step,
                    total_steps,
                    target_video_f32: v_host,
                    target_audio_f32: a_host,
                    regione_resume: $pause_meta,
                });
            }
            return Ok(H3DenoiseOutcome::Completed(H3DenoiseOutput {
                target_video_f32: v_host,
                target_audio_f32: a_host,
                target_audio_rows: total_a_rows,
                target_audio_cols: a_dim,
                regione_telemetry: Some($telem),
                regione_active_mask_3d: None,
            }));
        }};
    }

    let Some(tv_start) = contiguous_trailing_target_video(plan, &stage) else {
        let stats = H3VideoRegioneStats {
            total_tokens: total_v_rows,
            probe_sigma: reg_sched.probe_sigma,
            ..Default::default()
        };
        let telem = H3VideoRegioneTelemetry::bypassed(
            total_v_rows,
            reg_sched.probe_steps,
            H3VideoRegioneBypassReason::NonContiguousLayout,
            &stats,
            0,
            false,
            false,
        );
        let ckpt = Some(H3VideoRegioneCheckpointMeta::bypassed(
            H3VideoRegioneBypassReason::NonContiguousLayout,
            reg_sched.probe_steps,
            f_lat,
            ph,
            pw,
            stats,
        ));
        finish_full_canvas_from!(init_v, init_a, step_lo, telem, ckpt);
    };

    let mut cur_v = init_v;
    let mut cur_a = init_a;
    let mut cur_step = step_lo;
    let mut bg_kv_cache = create_h3_bg_kv_cache(req, cfg, effective_vram)?;
    let mut kv_is_pregathered = false;
    let mut pruned_steps_done = 0usize;
    let mut refresh_performed = false;

    // Acquire partition + populate `bg_kv_cache` either by fresh probe (`step_lo <= probe_step`)
    // or deterministically from a `COZYSC01` pause checkpoint (`step_lo >= probe_steps`).
    let (mut pr_state, mut x_active) = if cur_step > reg_sched.probe_step {
        // Resumed past probe boundary: honor saved `H3VideoRegioneCheckpointMeta` if present,
        // otherwise gracefully bypass as `ResumedPastProbe`.
        let restored = match reg_in.resume {
            Some(saved) if !saved.bypassed && saved.f_lat == f_lat && saved.ph == ph && saved.pw == pw => {
                saved
                    .restore_partition()
                    .map_err(|e| video_regione_author_err("h3_video_regione::restore_partition", e))?
            }
            Some(saved) if saved.bypassed => {
                let reason = saved
                    .bypass_reason
                    .unwrap_or(H3VideoRegioneBypassReason::ResumedPastProbe);
                let telem = H3VideoRegioneTelemetry::bypassed(
                    total_v_rows,
                    saved.probe_steps,
                    reason,
                    &saved.stats,
                    0,
                    false,
                    false,
                );
                drop(bg_kv_cache);
                finish_full_canvas_from!(cur_v, cur_a, cur_step, telem, Some(saved.clone()));
            }
            _ => None,
        };
        let Some(partition) = restored else {
            let stats = H3VideoRegioneStats {
                total_tokens: total_v_rows,
                probe_sigma: reg_sched.probe_sigma,
                ..Default::default()
            };
            let telem = H3VideoRegioneTelemetry::bypassed(
                total_v_rows,
                reg_sched.probe_steps,
                H3VideoRegioneBypassReason::ResumedPastProbe,
                &stats,
                0,
                false,
                false,
            );
            drop(bg_kv_cache);
            finish_full_canvas_from!(cur_v, cur_a, cur_step, telem, None);
        };

        // Re-populate `bg_kv_cache` on `cur_step` (with pre-gathered `frozen_idx`) if >= 2 steps remain.
        let (mut state, _init_x_act) = build_pruned_h3_device_state(
            req,
            &stage,
            partition,
            tv_start,
            v_dim,
            half,
            reg_in.z_src_packed_f32,
            &cur_v,
            schedule.video.sigmas[cur_step],
        )
        .await?;

        let x_act = if cur_step + 1 < num_steps {
            let (step_segs, _) =
                build_phase_local_segments(plan, cur_step, cur_step + 1, 0, stage.global_seq, 0)
                    .map_err(|e| invalid_op("build_phase_local_segments", e))?;
            let (next_v, next_a, kv_oom) = run_h3_blockwise_step(
                req,
                cfg,
                plan,
                schedule,
                cur_step,
                &stage.pack_runs,
                &step_segs,
                stage.global_seq,
                protected_prefix,
                attn_policy,
                outlier_key_blocks,
                block_norm_weights,
                adaln_source,
                pdd8_heads,
                ff_stripes,
                total_v_rows,
                target_a_len,
                &cur_v,
                cur_a.as_ref(),
                static_dev.as_ref(),
                &cos_dev,
                &sin_dev,
                H3BlockwiseStepMode::Capture {
                    bg_kv_cache: &mut bg_kv_cache,
                    tv_start,
                    tv_len: total_v_rows,
                    frozen_idx: Some(&state.frozen_idx),
                },
            )
            .await?;
            cur_v = next_v;
            cur_a = next_a;
            kv_is_pregathered = true;
            if report_steps {
                req.sampled(cur_step + 1, num_steps, "denoising", resumable);
            }
            let finished_step = cur_step;
            cur_step += 1;
            if kv_oom {
                drop(bg_kv_cache);
                let telem = H3VideoRegioneTelemetry::bypassed(
                    total_v_rows,
                    reg_sched.probe_steps,
                    H3VideoRegioneBypassReason::VramBudget,
                    &state.partition.stats,
                    0,
                    false,
                    false,
                );
                finish_full_canvas_from!(cur_v, cur_a, cur_step, telem, None);
            }
            let x_act = req
                .compute(&(&cur_v, &state.active_idx), |ops, (x, idx)| {
                    ops.gather_rows(x, idx, 0)
                })
                .await?;
            state.x_bg_anchor = req
                .compute(&(&cur_v, &state.frozen_idx), |ops, (x, idx)| {
                    ops.gather_rows(x, idx, 0)
                })
                .await?;
            state.sigma_anchor = schedule.video.sigmas[cur_step];
            if resumable
                && matches!(
                    req.check_yield_at_step(finished_step, num_steps)?,
                    YieldCheck::YieldNow
                )
            {
                let v_host = req.readback(&cur_v).await?.to_f32()?;
                let a_host = match cur_a.as_ref() {
                    Some(at) => req.readback(at).await?.to_f32()?,
                    None => Vec::new(),
                };
                let ckpt =
                    H3VideoRegioneCheckpointMeta::from_partition(&state.partition, reg_sched.probe_steps);
                return Ok(H3DenoiseOutcome::Paused {
                    next_step: cur_step,
                    total_steps: num_steps,
                    target_video_f32: v_host,
                    target_audio_f32: a_host,
                    regione_resume: Some(ckpt),
                });
            }
            let _ = req.maybe_yield(finished_step, num_steps)?;
            x_act
        } else {
            // Only the final step remains: finish full-canvas and snap frozen background to z_src.
            drop(bg_kv_cache);
            let outcome = run_h3_monolithic_subrange(
                req,
                cfg,
                plan,
                schedule,
                &stage,
                pdd8_heads,
                adaln_source,
                attn_policy,
                outlier_key_blocks,
                block_norm_weights,
                static_dev.as_ref(),
                pad_dev.as_ref(),
                &cos_dev,
                &sin_dev,
                cur_v,
                cur_a,
                ff_stripes,
                report_steps,
                resumable,
                cur_step,
                num_steps,
            )
            .await?;
            match outcome {
                SampleOutcome::Completed((final_v_full, final_a)) => {
                    let act_final = req
                        .compute(&(&final_v_full, &state.active_idx), |ops, (x, idx)| {
                            ops.gather_rows(x, idx, 0)
                        })
                        .await?;
                    let snapped = scatter_h3_video_at_sigma(
                        req,
                        &act_final,
                        &state.z_src_frozen,
                        &state.x_bg_anchor,
                        &state.scatter_inv_perm,
                        0.0,
                        state.sigma_anchor,
                    )
                    .await?;
                    let v_host = req.readback(&snapped).await?.to_f32()?;
                    let a_host = match final_a.as_ref() {
                        Some(at) => req.readback(at).await?.to_f32()?,
                        None => Vec::new(),
                    };
                    let mask_grid = state.partition.mask_grid();
                    let telem = H3VideoRegioneTelemetry::pruned(
                        &state.partition.stats,
                        reg_sched.probe_steps,
                        0,
                        false,
                    );
                    return Ok(H3DenoiseOutcome::Completed(H3DenoiseOutput {
                        target_video_f32: v_host,
                        target_audio_f32: a_host,
                        target_audio_rows: total_a_rows,
                        target_audio_cols: a_dim,
                        regione_telemetry: Some(telem),
                        regione_active_mask_3d: Some(mask_grid),
                    }));
                }
                SampleOutcome::Paused {
                    mut state_tensors,
                    next_step,
                    total_steps,
                } => {
                    let a = if has_audio_stream {
                        state_tensors.pop()
                    } else {
                        None
                    };
                    let v = state_tensors.remove(0);
                    let v_host = req.readback(&v).await?.to_f32()?;
                    let a_host = match a.as_ref() {
                        Some(at) => req.readback(at).await?.to_f32()?,
                        None => Vec::new(),
                    };
                    let ckpt = H3VideoRegioneCheckpointMeta::from_partition(
                        &state.partition,
                        reg_sched.probe_steps,
                    );
                    return Ok(H3DenoiseOutcome::Paused {
                        next_step,
                        total_steps,
                        target_video_f32: v_host,
                        target_audio_f32: a_host,
                        regione_resume: Some(ckpt),
                    });
                }
            }
        };
        (state, x_act)
    } else {
        // Phase 1: Fast monolithic pre-probe steps `cur_step .. probe_step`.
        if cur_step < reg_sched.probe_step {
            match run_h3_monolithic_subrange(
                req,
                cfg,
                plan,
                schedule,
                &stage,
                pdd8_heads,
                adaln_source,
                attn_policy,
                outlier_key_blocks,
                block_norm_weights,
                static_dev.as_ref(),
                pad_dev.as_ref(),
                &cos_dev,
                &sin_dev,
                cur_v,
                cur_a,
                ff_stripes,
                report_steps,
                resumable,
                cur_step,
                reg_sched.probe_step,
            )
            .await?
            {
                SampleOutcome::Completed((v, a)) => {
                    cur_v = v;
                    cur_a = a;
                }
                SampleOutcome::Paused {
                    mut state_tensors,
                    next_step,
                    total_steps,
                } => {
                    drop(bg_kv_cache);
                    let a = if has_audio_stream {
                        state_tensors.pop()
                    } else {
                        None
                    };
                    let v = state_tensors.remove(0);
                    let v_host = req.readback(&v).await?.to_f32()?;
                    let a_host = match a.as_ref() {
                        Some(at) => req.readback(at).await?.to_f32()?,
                        None => Vec::new(),
                    };
                    return Ok(H3DenoiseOutcome::Paused {
                        next_step,
                        total_steps,
                        target_video_f32: v_host,
                        target_audio_f32: a_host,
                        regione_resume: None,
                    });
                }
            }
        }

        // Phase 2: Probe + KV capture step `probe_step` (`== probe_steps - 1`).
        let probe_step = reg_sched.probe_step;
        let x_before_host = req.readback(&cur_v).await?.to_f32()?;
        let (probe_segs, _) =
            build_phase_local_segments(plan, probe_step, probe_step + 1, 0, stage.global_seq, 0)
                .map_err(|e| invalid_op("build_phase_local_segments", e))?;
        let (v_after_probe, a_after_probe, kv_oom) = run_h3_blockwise_step(
            req,
            cfg,
            plan,
            schedule,
            probe_step,
            &stage.pack_runs,
            &probe_segs,
            stage.global_seq,
            protected_prefix,
            attn_policy,
            outlier_key_blocks,
            block_norm_weights,
            adaln_source,
            pdd8_heads,
            ff_stripes,
            total_v_rows,
            target_a_len,
            &cur_v,
            cur_a.as_ref(),
            static_dev.as_ref(),
            &cos_dev,
            &sin_dev,
            H3BlockwiseStepMode::Capture {
                bg_kv_cache: &mut bg_kv_cache,
                tv_start,
                tv_len: total_v_rows,
                frozen_idx: None,
            },
        )
        .await?;
        cur_v = v_after_probe;
        cur_a = a_after_probe;
        cur_step = probe_step + 1;
        if report_steps {
            req.sampled(cur_step, num_steps, "denoising", resumable);
        }

        let x_after_host = req.readback(&cur_v).await?.to_f32()?;
        let x0_hat = estimate_h3_x0_from_euler_step_f32(
            &x_before_host,
            &x_after_host,
            schedule.video.sigmas[probe_step],
            schedule.video.sigmas[probe_step + 1],
            schedule.video.timesteps[probe_step],
        )
        .map_err(|e| video_regione_author_err("h3_video_regione::x0_hat", e))?;
        drop((x_before_host, x_after_host));

        let mut decision = select_video_regione_partition(
            &x0_hat,
            reg_in.z_src_packed_f32,
            f_lat,
            ph,
            pw,
            v_dim,
            &reg_in.config,
        )
        .map_err(|e| video_regione_author_err("h3_video_regione::select", e))?;
        decision.stats_mut().probe_sigma = reg_sched.probe_sigma;
        drop(x0_hat);

        if kv_oom {
            drop(bg_kv_cache);
            let stats = *decision.stats();
            let telem = H3VideoRegioneTelemetry::bypassed(
                total_v_rows,
                reg_sched.probe_steps,
                H3VideoRegioneBypassReason::VramBudget,
                &stats,
                0,
                false,
                false,
            );
            let ckpt = Some(H3VideoRegioneCheckpointMeta::bypassed(
                H3VideoRegioneBypassReason::VramBudget,
                reg_sched.probe_steps,
                f_lat,
                ph,
                pw,
                stats,
            ));
            if resumable
                && matches!(
                    req.check_yield_at_step(probe_step, num_steps)?,
                    YieldCheck::YieldNow
                )
            {
                let v_host = req.readback(&cur_v).await?.to_f32()?;
                let a_host = match cur_a.as_ref() {
                    Some(at) => req.readback(at).await?.to_f32()?,
                    None => Vec::new(),
                };
                return Ok(H3DenoiseOutcome::Paused {
                    next_step: cur_step,
                    total_steps: num_steps,
                    target_video_f32: v_host,
                    target_audio_f32: a_host,
                    regione_resume: ckpt,
                });
            }
            let _ = req.maybe_yield(probe_step, num_steps)?;
            finish_full_canvas_from!(cur_v, cur_a, cur_step, telem, ckpt);
        }

        let partition = match decision {
            H3VideoRegioneDecision::Prune(p) => p,
            H3VideoRegioneDecision::Bypass { reason, stats } => {
                drop(bg_kv_cache);
                let telem = H3VideoRegioneTelemetry::bypassed(
                    total_v_rows,
                    reg_sched.probe_steps,
                    reason,
                    &stats,
                    0,
                    false,
                    false,
                );
                let ckpt = Some(H3VideoRegioneCheckpointMeta::bypassed(
                    reason,
                    reg_sched.probe_steps,
                    f_lat,
                    ph,
                    pw,
                    stats,
                ));
                if resumable
                    && matches!(
                        req.check_yield_at_step(probe_step, num_steps)?,
                        YieldCheck::YieldNow
                    )
                {
                    let v_host = req.readback(&cur_v).await?.to_f32()?;
                    let a_host = match cur_a.as_ref() {
                        Some(at) => req.readback(at).await?.to_f32()?,
                        None => Vec::new(),
                    };
                    return Ok(H3DenoiseOutcome::Paused {
                        next_step: cur_step,
                        total_steps: num_steps,
                        target_video_f32: v_host,
                        target_audio_f32: a_host,
                        regione_resume: ckpt,
                    });
                }
                let _ = req.maybe_yield(probe_step, num_steps)?;
                finish_full_canvas_from!(cur_v, cur_a, cur_step, telem, ckpt);
            }
        };

        if resumable
            && matches!(
                req.check_yield_at_step(probe_step, num_steps)?,
                YieldCheck::YieldNow
            )
        {
            drop(bg_kv_cache);
            let v_host = req.readback(&cur_v).await?.to_f32()?;
            let a_host = match cur_a.as_ref() {
                Some(at) => req.readback(at).await?.to_f32()?,
                None => Vec::new(),
            };
            let ckpt =
                H3VideoRegioneCheckpointMeta::from_partition(&partition, reg_sched.probe_steps);
            return Ok(H3DenoiseOutcome::Paused {
                next_step: cur_step,
                total_steps: num_steps,
                target_video_f32: v_host,
                target_audio_f32: a_host,
                regione_resume: Some(ckpt),
            });
        }
        let _ = req.maybe_yield(probe_step, num_steps)?;

        build_pruned_h3_device_state(
            req,
            &stage,
            partition,
            tv_start,
            v_dim,
            half,
            reg_in.z_src_packed_f32,
            &cur_v,
            schedule.video.sigmas[cur_step],
        )
        .await?
    };

    // Free full-sequence `cur_v` tensor while running pruned active tokens (`K < N_vid`).
    drop(cur_v);

    // Phase 3: Pruned active-token denoising (`K = bucket_tokens`) with overlapped `KvCache`
    // prefetch and optional mid-schedule refresh + background drift re-verification.
    let k_active = pr_state.partition.active_indices.len();
    while cur_step < num_steps {
        let is_refresh =
            reg_sched.refresh_step == Some(cur_step) && cur_step + 1 < num_steps && !refresh_performed;
        if is_refresh {
            let x_full_r = scatter_h3_video_at_sigma(
                req,
                &x_active,
                &pr_state.z_src_frozen,
                &pr_state.x_bg_anchor,
                &pr_state.scatter_inv_perm,
                schedule.video.sigmas[cur_step],
                pr_state.sigma_anchor,
            )
            .await?;
            // Release stale KV slabs BEFORE running the full-canvas refresh step.
            bg_kv_cache.clear()?;
            let x_before_r = req.readback(&x_full_r).await?.to_f32()?;
            let (refresh_segs, _) =
                build_phase_local_segments(plan, cur_step, cur_step + 1, 0, stage.global_seq, 0)
                    .map_err(|e| invalid_op("build_phase_local_segments", e))?;
            let (v_after_r, a_after_r, kv_oom) = run_h3_blockwise_step(
                req,
                cfg,
                plan,
                schedule,
                cur_step,
                &stage.pack_runs,
                &refresh_segs,
                stage.global_seq,
                protected_prefix,
                attn_policy,
                outlier_key_blocks,
                block_norm_weights,
                adaln_source,
                pdd8_heads,
                ff_stripes,
                total_v_rows,
                target_a_len,
                &x_full_r,
                cur_a.as_ref(),
                static_dev.as_ref(),
                &cos_dev,
                &sin_dev,
                H3BlockwiseStepMode::Capture {
                    bg_kv_cache: &mut bg_kv_cache,
                    tv_start,
                    tv_len: total_v_rows,
                    frozen_idx: Some(&pr_state.frozen_idx),
                },
            )
            .await?;
            drop(x_full_r);
            cur_a = a_after_r;
            refresh_performed = true;
            kv_is_pregathered = true;
            if report_steps {
                req.sampled(cur_step + 1, num_steps, "denoising", resumable);
            }

            let x_after_r = req.readback(&v_after_r).await?.to_f32()?;
            let x0_hat_r = estimate_h3_x0_from_euler_step_f32(
                &x_before_r,
                &x_after_r,
                schedule.video.sigmas[cur_step],
                schedule.video.sigmas[cur_step + 1],
                schedule.video.timesteps[cur_step],
            )
            .map_err(|e| video_regione_author_err("h3_video_regione::refresh_x0_hat", e))?;
            drop((x_before_r, x_after_r));

            let drift_res = if kv_oom {
                Err(H3VideoRegioneBypassReason::VramBudget)
            } else {
                verify_frozen_background_at_refresh(
                    &x0_hat_r,
                    reg_in.z_src_packed_f32,
                    &pr_state.partition,
                    v_dim,
                    &reg_in.config,
                )
            };
            drop(x0_hat_r);

            let finished_r = cur_step;
            cur_step += 1;

            if let Err(unfreeze_reason) = drift_res {
                tracing::info!(
                    refresh_step = finished_r,
                    reason = unfreeze_reason.as_str(),
                    "MiniMax-H3 Video RegionE mid-schedule refresh detected drift; unfreezing to 100% full canvas"
                );
                drop(bg_kv_cache);
                let telem = H3VideoRegioneTelemetry::bypassed(
                    total_v_rows,
                    reg_sched.probe_steps,
                    unfreeze_reason,
                    &pr_state.partition.stats,
                    pruned_steps_done,
                    true,
                    true,
                );
                let ckpt = Some(H3VideoRegioneCheckpointMeta::bypassed(
                    unfreeze_reason,
                    reg_sched.probe_steps,
                    f_lat,
                    ph,
                    pw,
                    pr_state.partition.stats,
                ));
                if resumable
                    && matches!(
                        req.check_yield_at_step(finished_r, num_steps)?,
                        YieldCheck::YieldNow
                    )
                {
                    let v_host = req.readback(&v_after_r).await?.to_f32()?;
                    let a_host = match cur_a.as_ref() {
                        Some(at) => req.readback(at).await?.to_f32()?,
                        None => Vec::new(),
                    };
                    return Ok(H3DenoiseOutcome::Paused {
                        next_step: cur_step,
                        total_steps: num_steps,
                        target_video_f32: v_host,
                        target_audio_f32: a_host,
                        regione_resume: ckpt,
                    });
                }
                let _ = req.maybe_yield(finished_r, num_steps)?;
                finish_full_canvas_from!(v_after_r, cur_a, cur_step, telem, ckpt);
            }

            // Refresh clean: re-extract active tokens & re-anchor frozen background.
            x_active = req
                .compute(&(&v_after_r, &pr_state.active_idx), |ops, (x, idx)| {
                    ops.gather_rows(x, idx, 0)
                })
                .await?;
            pr_state.x_bg_anchor = req
                .compute(&(&v_after_r, &pr_state.frozen_idx), |ops, (x, idx)| {
                    ops.gather_rows(x, idx, 0)
                })
                .await?;
            pr_state.sigma_anchor = schedule.video.sigmas[cur_step];

            if resumable
                && matches!(
                    req.check_yield_at_step(finished_r, num_steps)?,
                    YieldCheck::YieldNow
                )
            {
                drop(bg_kv_cache);
                let v_host = req.readback(&v_after_r).await?.to_f32()?;
                let a_host = match cur_a.as_ref() {
                    Some(at) => req.readback(at).await?.to_f32()?,
                    None => Vec::new(),
                };
                let ckpt = H3VideoRegioneCheckpointMeta::from_partition(
                    &pr_state.partition,
                    reg_sched.probe_steps,
                );
                return Ok(H3DenoiseOutcome::Paused {
                    next_step: cur_step,
                    total_steps: num_steps,
                    target_video_f32: v_host,
                    target_audio_f32: a_host,
                    regione_resume: Some(ckpt),
                });
            }
            drop(v_after_r);
            let _ = req.maybe_yield(finished_r, num_steps)?;
            continue;
        }

        // Standard pruned active step (`S_live = P + U + K`, 100% unpruned text/ref/guide/audio!).
        let (pruned_segs, _) = build_phase_segments_for_indices(
            plan,
            cur_step,
            cur_step + 1,
            &pr_state.pruned_global_indices,
            0,
        )
        .map_err(|e| invalid_op("build_phase_segments_for_indices", e))?;
        let gather_idx_opt = (!kv_is_pregathered).then_some(&pr_state.frozen_idx);
        let step_res = run_h3_blockwise_step(
            req,
            cfg,
            plan,
            schedule,
            cur_step,
            &pr_state.pruned_pack_runs,
            &pruned_segs,
            stage.global_seq,
            protected_prefix,
            attn_policy,
            outlier_key_blocks,
            block_norm_weights,
            adaln_source,
            pdd8_heads,
            ff_stripes,
            k_active,
            target_a_len,
            &x_active,
            cur_a.as_ref(),
            static_dev.as_ref(),
            &pr_state.cos_pruned,
            &pr_state.sin_pruned,
            H3BlockwiseStepMode::Pruned {
                bg_kv_cache: &mut bg_kv_cache,
                protected_prefix,
                frozen_idx: gather_idx_opt,
            },
        )
        .await;
        match step_res {
            Ok((next_act, next_a, _)) => {
                x_active = next_act;
                cur_a = next_a;
                pruned_steps_done += 1;
            }
            Err(err) if err.is_oom() || err.lacks_room_on_card() => {
                tracing::info!(
                    step = cur_step,
                    "MiniMax-H3 Video RegionE pruned step bypassed due to VRAM room: {err}"
                );
                drop(bg_kv_cache);
                let x_full_fb = scatter_h3_video_at_sigma(
                    req,
                    &x_active,
                    &pr_state.z_src_frozen,
                    &pr_state.x_bg_anchor,
                    &pr_state.scatter_inv_perm,
                    schedule.video.sigmas[cur_step],
                    pr_state.sigma_anchor,
                )
                .await?;
                let telem = H3VideoRegioneTelemetry::bypassed(
                    total_v_rows,
                    reg_sched.probe_steps,
                    H3VideoRegioneBypassReason::VramBudget,
                    &pr_state.partition.stats,
                    pruned_steps_done,
                    refresh_performed,
                    false,
                );
                finish_full_canvas_from!(x_full_fb, cur_a, cur_step, telem, None);
            }
            Err(err) => return Err(err),
        }

        let finished_step = cur_step;
        cur_step += 1;
        if report_steps {
            req.sampled(cur_step, num_steps, "denoising", resumable);
        }
        if resumable
            && cur_step < num_steps
            && matches!(
                req.check_yield_at_step(finished_step, num_steps)?,
                YieldCheck::YieldNow
            )
        {
            drop(bg_kv_cache);
            let full_paused = scatter_h3_video_at_sigma(
                req,
                &x_active,
                &pr_state.z_src_frozen,
                &pr_state.x_bg_anchor,
                &pr_state.scatter_inv_perm,
                schedule.video.sigmas[cur_step],
                pr_state.sigma_anchor,
            )
            .await?;
            let v_host = req.readback(&full_paused).await?.to_f32()?;
            let a_host = match cur_a.as_ref() {
                Some(at) => req.readback(at).await?.to_f32()?,
                None => Vec::new(),
            };
            let ckpt = H3VideoRegioneCheckpointMeta::from_partition(
                &pr_state.partition,
                reg_sched.probe_steps,
            );
            return Ok(H3DenoiseOutcome::Paused {
                next_step: cur_step,
                total_steps: num_steps,
                target_video_f32: v_host,
                target_audio_f32: a_host,
                regione_resume: Some(ckpt),
            });
        }
        let _ = req.maybe_yield(finished_step, num_steps)?;
    }

    // Phase 4: Final scatter `[x_active, exact z_src_frozen]` back to `[N_vid, v_dim]` at sigma = 0.0.
    drop(bg_kv_cache);
    let final_video = scatter_h3_video_at_sigma(
        req,
        &x_active,
        &pr_state.z_src_frozen,
        &pr_state.x_bg_anchor,
        &pr_state.scatter_inv_perm,
        0.0,
        pr_state.sigma_anchor,
    )
    .await?;
    let v_host = req.readback(&final_video).await?.to_f32()?;
    let a_host = match cur_a.as_ref() {
        Some(at) => req.readback(at).await?.to_f32()?,
        None => Vec::new(),
    };
    let mask_grid = pr_state.partition.mask_grid();
    let telem = H3VideoRegioneTelemetry::pruned(
        &pr_state.partition.stats,
        reg_sched.probe_steps,
        pruned_steps_done,
        refresh_performed,
    );

    tracing::info!(
        steps = step_hi - step_lo,
        pruned_steps = pruned_steps_done,
        bucket_tokens = telem.bucket_tokens,
        total_tokens = telem.total_tokens,
        elapsed_ms = format_args!("{:.1}", t_run.elapsed().as_secs_f64() * 1000.0),
        "MiniMax-H3 Video RegionE denoise complete"
    );

    Ok(H3DenoiseOutcome::Completed(H3DenoiseOutput {
        target_video_f32: v_host,
        target_audio_f32: a_host,
        target_audio_rows: total_a_rows,
        target_audio_cols: a_dim,
        regione_telemetry: Some(telem),
        regione_active_mask_3d: Some(mask_grid),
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
        temb_out_dtype: DType,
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
        // Keep `sinusoid -> linear_1 -> silu -> linear_2 -> silu` strictly in F32, casting
        // `temb` to `temb_out_dtype` (`BF16`) only AFTER the final `silu` (`cr-669`).
        let sin_dev = req
            .import(HostTensor::from_f32(&sin_f32, vec![num_t, f_dim])?)
            .await?;
        let slot_name = slot.to_owned();
        let outs = req
            .reusable()
            .compute_many(&sin_dev, |ops, x| {
                let sc = ops.slot(&slot_name)?;
                let (t, n) =
                    forward_h3_adaln_time_embed_with_out_dtype(&sc, cfg, x, temb_out_dtype)?;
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
                            let proj_rows = ops.reshape(proj, [num_t * 3, 6 * h])?;
                            let mut slices = Vec::with_capacity(row_indices.len());
                            for &src_row in &row_indices {
                                slices.push(ops.slice(proj_rows, 0, src_row, 1)?);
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

    /// Add active per-block [`H3AdalnCurveStack`] deltas into every precomputed `(block, t, tag)` row (`cr-712`).
    pub fn apply_adaln_curves(&mut self, curves: &H3AdalnCurveStack) -> Result<()> {
        if curves.is_empty() {
            return Ok(());
        }
        curves.validate_against_model(self.block_rows_f32.len(), self.hidden_size)?;
        let mut idx_to_t = vec![0.0_f32; self.timestep_to_idx.len()];
        for (&bits, &idx) in &self.timestep_to_idx {
            idx_to_t[idx] = f32::from_bits(bits);
        }
        let stride = 6 * self.hidden_size;
        for (block_idx, rows) in self.block_rows_f32.iter_mut().enumerate() {
            for (&(t_idx, tag), &compact) in &self.pair_to_row {
                let timestep = idx_to_t[t_idx];
                if let Some(delta) = curves.eval_delta(block_idx, timestep, tag)? {
                    let dst = &mut rows[compact * stride..(compact + 1) * stride];
                    for (v, d) in dst.iter_mut().zip(delta.iter()) {
                        *v += *d;
                    }
                }
            }
        }
        Ok(())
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
    /// Apply active [`H3AdalnCurveStack`] deltas to either hoisted or pruned AdaLN tables (`cr-712`).
    pub fn with_adaln_curves(self, curves: &H3AdalnCurveStack) -> Result<Self> {
        if curves.is_empty() {
            return Ok(self);
        }
        match self {
            Self::Precomputed(mut pre) => {
                pre.apply_adaln_curves(curves)?;
                Ok(Self::Precomputed(pre))
            }
            Self::Tables(tbls) => Ok(Self::Tables(Arc::new(tbls.with_adaln_curves(curves)?))),
        }
    }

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
                TensorDesc::contiguous(vec![1, cfg.freq_dim as usize], DType::F32),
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
    use strassen::exec::ulysses::{gather_row_runs_f32, scatter_rank_shards_f32};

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
            let re_v = scatter_rank_shards_f32(&gathered_v_bytes, &all_v_runs, n_v_rows, v_dim).unwrap();
            let re_a = scatter_rank_shards_f32(&gathered_a_bytes, &all_a_runs, n_a_rows, a_dim).unwrap();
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

    fn tiny_dit_cfg() -> MinimaxH3Config {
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
    fn every_block_of_every_step_gives_a_sign() {
        use crate::ref2va::RefLayoutEntry;

        let cfg = tiny_dit_cfg();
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
        let mut harness = LocalRunHarness::new();

        let run_case = |host: &mut HostAuthorSession,
                        harness: &mut LocalRunHarness,
                        plan_ref: &Ref2VaPackedPlan,
                        adaln_ref: &H3AdalnSource,
                        text_b: &[u8],
                        fold: bool|
         -> H3DenoiseOutput {
            let nw = fold.then_some(norm_weights.as_slice());
            let mut env = harness.env();
            let arg = (&cfg, plan_ref, &schedule, text_b, adaln_ref, &attn_policy, &outliers, nw);
            let out = host.run_request_with(&mut env, 1, &arg, |r, (c, p, s, tb, ad, ap, ol, nw_opt)| {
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
            // The scheduler hears of each step a run can pause after.
            assert_eq!(std::mem::take(&mut harness.sink.steps), [(1, 2), (2, 2)]);
            out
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
            for (plan, adaln) in [(&plan, &adaln_src), (&silent, &silent_adaln), (&hears, &hears_adaln)] {
                let out = run_case(&mut host, &mut harness, plan, adaln, &text_bytes, fold);
                assert_eq!(out.target_audio_f32.len(), plan.target_audio_rows() * a_dim);
                every_block_gave_a_sign(&mut harness);
            }
        }
    }

    #[test]
    fn a_video_that_makes_no_sound_still_hears_its_source() {
        use crate::ref2va::RefLayoutEntry;

        let cfg = tiny_dit_cfg();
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
                      fold: bool|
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
            );
            let out = host
                .run_request_with(&mut env, 1, &arg, |r, (c, p, s, tb, ad, ap, ol, nw_opt)| {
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

        // Other sound to hear changes the video.
        let mut plan_alt_audio = plan.clone();
        let alt_a: Vec<f32> = init_a.iter().map(|v| -2.0 * v + 0.3).collect();
        plan_alt_audio.set_latents(init_v, alt_a).unwrap();
        for fold in [false, true] {
            let out_a = run_q1(&mut host, &mut harness, &plan, fold);
            let out_b = run_q1(&mut host, &mut harness, &plan_alt_audio, fold);
            assert!(max_diff(&out_a.target_video_f32, &out_b.target_video_f32) > 1e-4, "fold={fold}");
        }
    }

    #[test]
    fn adaln_time_embedder_runs_in_f32_casts_after_final_silu_and_binds_cuda_plan() {
        use strassen::exec::kernels::ExecTarget;
        use strassen::exec::planner::{HardwareBudget, compile_plan_ladder_prepared};
        use strassen::exec::{ElementwiseOp, OpKind, bind_cuda_plan};

        let mut cfg = MinimaxH3Config::fl2va();
        cfg.num_layers = 1;
        cfg.hidden_size = 16;
        cfg.freq_dim = 8;
        cfg.time_embed_hidden_dim = 16;
        cfg.time_embed_dim = 12;

        let store = Arc::new(CheckpointWeightStore::new());
        let f_dim = cfg.freq_dim as usize;
        let te_h = cfg.time_embed_hidden_dim as usize;
        let te_d = cfg.time_embed_dim as usize;
        let h = cfg.hidden_size as usize;
        let adaln_out = cfg.adaln_out_dim() as usize;

        store
            .insert_f32("model", "time_embedder.linear_1.weight", [te_h, f_dim], &det_vec(te_h * f_dim, 1, 0.3))
            .unwrap();
        store
            .insert_f32("model", "time_embedder.linear_1.bias", [te_h], &det_vec(te_h, 2, 0.1))
            .unwrap();
        store
            .insert_f32("model", "time_embedder.linear_2.weight", [te_d, te_h], &det_vec(te_d * te_h, 3, 0.3))
            .unwrap();
        store
            .insert_f32("model", "time_embedder.linear_2.bias", [te_d], &det_vec(te_d, 4, 0.1))
            .unwrap();
        store
            .insert_bf16("model", "norm_out.linear.weight", [2 * h, te_d], &det_vec(2 * h * te_d, 5, 0.2))
            .unwrap();
        store
            .insert_bf16("model", "norm_out.linear.bias", [2 * h], &det_vec(2 * h, 6, 0.05))
            .unwrap();
        store
            .insert_bf16("model", "transformer_blocks.0.adaln_proj.linear.weight", [adaln_out, te_d], &det_vec(adaln_out * te_d, 7, 0.2))
            .unwrap();
        store
            .insert_bf16("model", "transformer_blocks.0.adaln_proj.linear.bias", [adaln_out], &det_vec(adaln_out, 8, 0.05))
            .unwrap();

        let graph = Ops::record_multi(
            &[("sin", TensorDesc::contiguous(vec![4, f_dim], DType::F32))],
            store.as_ref(),
            |ops, xs| {
                let sc = ops.slot("model")?;
                let (temb, norm_out) =
                    forward_h3_adaln_time_embed_with_out_dtype(&sc, &cfg, xs[0], DType::Bf16)?;
                let blk = forward_h3_adaln_block_proj(&sc, &cfg, 0, temb)?;
                Ok(vec![temb, norm_out, blk])
            },
        )
        .unwrap();

        // Verify `linear_1 -> silu -> linear_2 -> silu` are ALL F32, followed by a single F32 -> BF16
        // cast before `norm_out.linear` and `adaln_proj.linear`.
        let mut silu_indices = Vec::new();
        let mut bf16_cast_indices = Vec::new();
        let mut f32_linears = 0usize;
        let mut bf16_linears = 0usize;
        for (idx, n) in graph.nodes.iter().enumerate() {
            match &n.op {
                OpKind::Linear { .. } => {
                    let dt = graph.value_desc(n.outputs[0]).unwrap().dtype;
                    if dt == DType::F32 {
                        f32_linears += 1;
                    } else if dt == DType::Bf16 {
                        bf16_linears += 1;
                    }
                }
                OpKind::Elementwise(ElementwiseOp::Silu) => {
                    assert_eq!(graph.value_desc(n.inputs[0]).unwrap().dtype, DType::F32);
                    assert_eq!(graph.value_desc(n.outputs[0]).unwrap().dtype, DType::F32);
                    silu_indices.push(idx);
                }
                OpKind::Cast { target: DType::Bf16 } => {
                    assert_eq!(graph.value_desc(n.inputs[0]).unwrap().dtype, DType::F32);
                    bf16_cast_indices.push(idx);
                }
                _ => {}
            }
        }
        assert_eq!((f32_linears, bf16_linears), (2, 2));
        assert_eq!(silu_indices.len(), 2);
        assert_eq!(bf16_cast_indices.len(), 1);
        assert!(
            bf16_cast_indices[0] > silu_indices[1],
            "F32 -> BF16 cast must occur strictly AFTER the final silu"
        );
        assert_eq!(graph.value_desc(graph.outputs[0]).unwrap().dtype, DType::Bf16);
        assert_eq!(graph.value_desc(graph.outputs[1]).unwrap().dtype, DType::Bf16);
        assert_eq!(graph.value_desc(graph.outputs[2]).unwrap().dtype, DType::Bf16);

        let budget = HardwareBudget {
            usable_vram_bytes: 24 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
            let plan = compile_plan_ladder_prepared(&graph, target, &budget, |_, _| Ok(1 << 20))
                .unwrap_or_else(|e| panic!("time_embedder F32 plan on {target}: {e}"))
                .primary()
                .expect("tier 0")
                .clone();
            bind_cuda_plan(&graph, &plan)
                .unwrap_or_else(|e| panic!("time_embedder F32 bind_cuda_plan on {target}: {e}"));
            assert!(
                plan.arena.kernel_choices.iter().any(|k| k.kernel_id == "cublaslt_matmul_f32"),
                "time_embedder linears must bind cublaslt_matmul_f32 on {target}"
            );
            assert!(
                plan.arena.kernel_choices.iter().any(|k| k.kernel_id == "cublaslt_matmul_bf16"),
                "downstream norm_out/adaln_proj linears must bind cublaslt_matmul_bf16 on {target}"
            );
        }

        // Also run `PrecomputedAdalnTables::compute_on_request` end-to-end on CPU!
        let mut host = HostAuthorSession::open_cpu(Engine::cpu(SmArch::Sm120), store)
            .unwrap()
            .with_default_slot("model");
        let mut harness = LocalRunHarness::new();
        let req_t = [0.25_f32, 0.75_f32, 1.0_f32];
        let req_pairs = [(0.25_f32, H3_VIDEO_TAG), (1.0_f32, H3_TEXT_TAG)];
        let tables = {
            let mut env = harness.env();
            let arg = (&cfg, &req_t[..], &req_pairs[..]);
            host.run_request_with(&mut env, 1, &arg, |req, (c, ts, pairs)| {
                Box::pin(async move {
                    PrecomputedAdalnTables::compute_on_request(
                        req,
                        "model",
                        c,
                        ts,
                        pairs,
                        DType::Bf16,
                    )
                    .await
                })
            })
            .unwrap()
        };
        assert_eq!(tables.lookup_norm_out_row(0.25).unwrap().len(), 2 * h);
        assert_eq!(tables.lookup_block_row(0, 0.25, H3_VIDEO_TAG).unwrap().len(), 6 * h);
        assert!(tables.lookup_norm_out_row(0.25).unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn video_regione_pruned_block_preserves_audio_text_ref_exactness_and_binds_cuda() {
        use crate::ref2va::RefLayoutEntry;
        use strassen::exec::kernels::ExecTarget;
        use strassen::exec::planner::{HardwareBudget, compile_plan_ladder_prepared};
        use strassen::exec::bind_cuda_plan;

        let cfg = tiny_dit_cfg();
        let h = cfg.hidden_size as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let half = cfg.rotary_dim() / 2;
        let patch = [
            cfg.patch_size[0] as u32,
            cfg.patch_size[1] as u32,
            cfg.patch_size[2] as u32,
        ];
        let schedule = H3DualSchedule::pdd8_turbo().unwrap();

        // Joint sequence with text (4) + ref image (1) + target audio (8) + unprotected guide video (8) + target video (8).
        let text_tags = vec![H3_TEXT_TAG; 4];
        let refs = vec![
            RefLayoutEntry::image(2, 2),       // 1 protected ref-image row
            RefLayoutEntry::video(2, 4, 4, 0), // 8 unprotected guide-video rows
        ];
        let mut plan = Ref2VaPackedPlan::build_with_audio(
            &text_tags, &refs, 64, 64, 5, patch, v_dim, a_dim, true,
        )
        .unwrap();
        let total_v = plan.target_video_rows();
        let total_a = plan.target_audio_rows();
        assert_eq!(total_v, 8);
        assert!(total_a > 0, "audio stream must remain present and 100% unpruned");
        plan.set_latents(
            det_vec(plan.video_indices.len() * v_dim, 701, 0.4),
            det_vec(plan.audio_indices.len() * a_dim, 702, 0.4),
        )
        .unwrap();
        plan.unprotect_reference_videos(&refs, 0).unwrap();
        plan.build_timestep_plan(&schedule).unwrap();

        let stage = build_local_ref2va_stage(
            &cfg,
            &plan,
            UlyssesRankConfig::new(0, 1).unwrap(),
        )
        .unwrap();
        let tv_start = contiguous_trailing_target_video(&plan, &stage)
            .expect("target video must form contiguous trailing run");
        let protected_prefix = plan.protected_prefix();
        assert!(
            plan.text_indices.iter().all(|&i| i < protected_prefix),
            "100% of text tokens stay inside protected_prefix"
        );
        assert!(
            plan.audio_indices.iter().all(|&i| i < protected_prefix),
            "100% of audio tokens stay inside protected_prefix"
        );

        // Partition target video into 4 active + 4 frozen; keep 100% of text/ref/audio/guide live.
        let active_idx_vec = vec![0i32, 2, 5, 7];
        let frozen_idx_vec = vec![1i32, 3, 4, 6];
        let s_full = stage.global_seq;
        let s_live = tv_start + active_idx_vec.len();
        let mut live_global_indices: Vec<usize> = (0..tv_start).collect();
        for &a in &active_idx_vec {
            live_global_indices.push(tv_start + a as usize);
        }

        let (full_segs, _) = build_phase_local_segments(&plan, 4, 5, 0, s_full, 0).unwrap();
        let (pruned_segs, _) =
            build_phase_segments_for_indices(&plan, 4, 5, &live_global_indices, 0).unwrap();
        let adaln_src = build_synthetic_adaln_source(&cfg, &plan, &schedule);
        let slot_ts = &plan.row_timestep_plan[4].unique_timesteps;
        let tv_t = schedule.video.timesteps[4];
        let ta_t = schedule.audio.timesteps[4];
        let (adaln_full, _) = adaln_src
            .pack_step_tensors_with_norms(cfg.num_layers, h, &full_segs, slot_ts, &[tv_t, ta_t], DType::Bf16, None)
            .unwrap();
        let (adaln_pruned, _) = adaln_src
            .pack_step_tensors_with_norms(cfg.num_layers, h, &pruned_segs, slot_ts, &[tv_t, ta_t], DType::Bf16, None)
            .unwrap();

        let hidden_full_f32 = det_vec(s_full * h, 777, 0.5);
        let mut hidden_live_f32 = Vec::with_capacity(s_live * h);
        let mut cos_live_f32 = Vec::with_capacity(s_live * half);
        let mut sin_live_f32 = Vec::with_capacity(s_live * half);
        for &g in &live_global_indices {
            hidden_live_f32.extend_from_slice(&hidden_full_f32[g * h..(g + 1) * h]);
            cos_live_f32.extend_from_slice(&stage.rope_cos[g * half..(g + 1) * half]);
            sin_live_f32.extend_from_slice(&stage.rope_sin[g * half..(g + 1) * half]);
        }

        let mut host = build_tiny_dit_host(&cfg);
        let mut harness = LocalRunHarness::new();
        let attn_policy = AttentionPolicy::auto().with_backend(AttentionBackend::Cudnn);
        let full_spec = H3DitBlockSpec {
            segments: full_segs,
            step_idx: 4,
            total_steps: 8,
            global_seq_len: s_full,
            protected_prefix,
            attn_policy: attn_policy.clone(),
            outlier_key_blocks: vec![false; cfg.num_layers],
            sequence_parallel: false,
            ff_stripes: 1,
            fold_norm_weights: false,
        };
        let pruned_spec = H3DitBlockSpec {
            segments: pruned_segs,
            ..full_spec.clone()
        };

        // Run Block 0 full-sequence with `CaptureTargetVideo`, then run Block 0 pruned with the
        // exact captured frozen `(K_bg, V_bg)`. On CPU exact attention, softmax is permutation-
        // invariant so EVERY live row (text, ref, audio, guide, active video) MUST match full
        // sequence within BF16 rounding (`< 2e-2`)!
        let mut env = harness.env();
        let arg = (
            &cfg,
            &full_spec,
            &pruned_spec,
            &hidden_full_f32,
            &hidden_live_f32,
            &stage.rope_cos,
            &stage.rope_sin,
            &cos_live_f32,
            &sin_live_f32,
            &adaln_full,
            &adaln_pruned,
            &frozen_idx_vec,
        );
        let (out_full, out_pruned) = host
            .run_request_with(&mut env, 1, &arg, |req, a| {
                Box::pin(async move {
                    let h_full = req
                        .import(HostTensor::from_f32_as(a.3, vec![s_full, h], DType::Bf16)?)
                        .await?;
                    let h_live = req
                        .import(HostTensor::from_f32_as(a.4, vec![s_live, h], DType::Bf16)?)
                        .await?;
                    let c_full = req.import(HostTensor::from_f32(a.5, vec![s_full, half])?).await?;
                    let s_full_t = req.import(HostTensor::from_f32(a.6, vec![s_full, half])?).await?;
                    let c_live = req.import(HostTensor::from_f32(a.7, vec![s_live, half])?).await?;
                    let s_live_t = req.import(HostTensor::from_f32(a.8, vec![s_live, half])?).await?;
                    let ad_full = req.import(a.9.clone()).await?;
                    let ad_pr = req.import(a.10.clone()).await?;
                    let f_idx = req.import(i32_vec_to_host_tensor(a.11)?).await?;

                    let mut cap_outs = req
                        .compute_many(
                            &(&h_full, &ad_full, &c_full, &s_full_t, &f_idx),
                            |ops, (x, ad, c, s, fi)| {
                                let (h_next, cap) = forward_h3_single_dit_block_ext(
                                    ops,
                                    a.0,
                                    a.1,
                                    0,
                                    x,
                                    ad,
                                    c,
                                    s,
                                    H3BlockKvMode::CaptureTargetVideo {
                                        tv_start,
                                        tv_len: total_v,
                                        frozen_idx: Some(fi),
                                    },
                                )?;
                                let (kb, vb) = cap.expect("captured KV");
                                Ok(vec![h_next, kb, vb])
                            },
                        )
                        .await?;
                    let vb = cap_outs.pop().unwrap();
                    let kb = cap_outs.pop().unwrap();
                    let h_full_out = cap_outs.pop().unwrap();

                    let h_pruned_out = req
                        .compute(
                            &((&h_live, &ad_pr, &c_live, &s_live_t), (&kb, &vb)),
                            |ops, ((x, ad, c, s), (k_bg, v_bg))| {
                                let (h_next, _) = forward_h3_single_dit_block_ext(
                                    ops,
                                    a.0,
                                    a.2,
                                    0,
                                    x,
                                    ad,
                                    c,
                                    s,
                                    H3BlockKvMode::PrunedWithBgKv {
                                        protected_prefix,
                                        k_bg,
                                        v_bg,
                                        frozen_idx: None,
                                    },
                                )?;
                                Ok(h_next)
                            },
                        )
                        .await?;
                    Ok((
                        req.readback(&h_full_out).await?.to_f32()?,
                        req.readback(&h_pruned_out).await?.to_f32()?,
                    ))
                })
            })
            .unwrap();

        for (live_pos, &g) in live_global_indices.iter().enumerate() {
            for k in 0..h {
                let d = (out_full[g * h + k] - out_pruned[live_pos * h + k]).abs();
                assert!(
                    d < 2e-2,
                    "live row {live_pos} (global {g}) dim {k} mismatch: full={} pruned={} diff={d}",
                    out_full[g * h + k],
                    out_pruned[live_pos * h + k]
                );
            }
        }

        // Verify CUDA plan binding for asymmetric SolBlockSparse (`sink_q = P`, `sink_k = P`,
        // `seq_q < seq_k`) on both Sm89 and Sm120 with realistic H3 head_dim = 128!
        let mut cuda_cfg = MinimaxH3Config::ref2va();
        cuda_cfg.num_layers = 3;
        cuda_cfg.hidden_size = 256;
        cuda_cfg.num_attention_heads = 2;
        cuda_cfg.attention_head_dim = 128;
        cuda_cfg.ffn_dim = 512;
        let ch = cuda_cfg.hidden_size as usize;
        let cinner = cuda_cfg.attn_inner_dim() as usize;
        let cff = cuda_cfg.ffn_dim as usize;
        let chalf = cuda_cfg.rotary_dim() / 2;
        let cuda_store = Arc::new(CheckpointWeightStore::new());
        let blk_p = "transformer_blocks.2";
        cuda_store
            .insert_bf16("model", format!("{blk_p}.attn.norm_q.weight"), [128], &vec![1.0_f32; 128])
            .unwrap();
        cuda_store
            .insert_bf16("model", format!("{blk_p}.attn.norm_k.weight"), [128], &vec![1.0_f32; 128])
            .unwrap();
        cuda_store
            .insert_bf16("model", format!("{blk_p}.attn.to_q.weight"), [cinner, ch], &vec![0.01_f32; cinner * ch])
            .unwrap();
        cuda_store
            .insert_bf16("model", format!("{blk_p}.attn.to_k.weight"), [cinner, ch], &vec![0.01_f32; cinner * ch])
            .unwrap();
        cuda_store
            .insert_bf16("model", format!("{blk_p}.attn.to_v.weight"), [cinner, ch], &vec![0.01_f32; cinner * ch])
            .unwrap();
        cuda_store
            .insert_bf16("model", format!("{blk_p}.attn.to_out.0.weight"), [ch, cinner], &vec![0.01_f32; ch * cinner])
            .unwrap();
        cuda_store
            .insert_bf16("model", format!("{blk_p}.ff.net.0.proj.weight"), [2 * cff, ch], &vec![0.01_f32; 2 * cff * ch])
            .unwrap();
        cuda_store
            .insert_bf16("model", format!("{blk_p}.ff.net.2.weight"), [ch, cff], &vec![0.01_f32; ch * cff])
            .unwrap();

        let mut sol_policy = AttentionPolicy::auto().with_backend(AttentionBackend::BlockSparseInt8Mma);
        sol_policy.dense_first_steps = 4;
        sol_policy.min_seq_len = 256;
        let p_len = 128usize;
        let u_len = 256usize;
        let k_len = 128usize;
        let bg_len = 384usize;
        let sq = p_len + u_len + k_len;
        let sk = sq + bg_len;
        let cuda_spec = H3DitBlockSpec {
            segments: vec![
                H3PackedSegment { start: 0, len: p_len, t_slot: 0, tag: H3_TEXT_TAG },
                H3PackedSegment { start: p_len, len: u_len + k_len, t_slot: 0, tag: H3_VIDEO_TAG },
            ],
            step_idx: 4,
            total_steps: 8,
            global_seq_len: sk,
            protected_prefix: p_len,
            attn_policy: sol_policy,
            outlier_key_blocks: vec![false; cuda_cfg.num_layers],
            sequence_parallel: false,
            ff_stripes: 1,
            fold_norm_weights: true,
        };
        let pruned_g = Ops::record(
            &[
                ("x", TensorDesc::contiguous(vec![sq, ch], DType::Bf16)),
                ("ad", TensorDesc::contiguous(vec![cuda_cfg.num_layers, 2, 6, ch], DType::Bf16)),
                ("c", TensorDesc::contiguous(vec![sq, chalf], DType::F32)),
                ("s", TensorDesc::contiguous(vec![sq, chalf], DType::F32)),
                ("kb", TensorDesc::contiguous(vec![1, bg_len, 2, 128], DType::Bf16)),
                ("vb", TensorDesc::contiguous(vec![1, bg_len, 2, 128], DType::Bf16)),
            ],
            cuda_store.as_ref(),
            |ops, xs| {
                let sc = ops.slot("model")?;
                let (h_next, _) = forward_h3_single_dit_block_ext(
                    &sc,
                    &cuda_cfg,
                    &cuda_spec,
                    2, // sparse layer (>= 2) at step 4 -> SolBlockSparse asymmetric!
                    xs[0],
                    xs[1],
                    xs[2],
                    xs[3],
                    H3BlockKvMode::PrunedWithBgKv {
                        protected_prefix: p_len,
                        k_bg: xs[4],
                        v_bg: xs[5],
                        frozen_idx: None,
                    },
                )?;
                Ok(h_next)
            },
        )
        .unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 24 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
            let plan = compile_plan_ladder_prepared(&pruned_g, target, &budget, |_, _| Ok(1 << 20))
                .unwrap_or_else(|e| panic!("pruned SolBlockSparse plan on {target}: {e}"))
                .primary()
                .expect("tier 0")
                .clone();
            bind_cuda_plan(&pruned_g, &plan)
                .unwrap_or_else(|e| panic!("pruned SolBlockSparse bind_cuda_plan on {target}: {e}"));
            assert!(
                plan.arena
                    .kernel_choices
                    .iter()
                    .any(|k| k.kernel_id == "block_sparse_attention_int8_mma"),
                "pruned sparse block on {target} must select block_sparse_attention_int8_mma"
            );
        }
    }
}
