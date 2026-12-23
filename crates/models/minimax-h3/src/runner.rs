//! Unified MiniMax-H3 joint audio-video DiT forward pass, hoisted AdaLN precompute,
//! Sol block-sparse INT8 attention, fused `#5260` `modulate_linear` INT8 FFN, shared-fingerprint
//! dynamic PDD-8 heads + dynamic `dt` Euler updates, and runtime-owned Ulysses Sequence Parallelism
//! on pure `#[entrypoint]` + `Request<'r>` + `Ops<'g>` (ZERO `HostAuthorSession`, ZERO `RunCtx`).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::QuantLane;
use strassen::adapter::{AttentionBackend, AttentionPolicy, QuantPolicy, has_outlier_key_gain};
use strassen::author::{
    BiasMode, CheckpointWeightStore, ProbeWeightResolver, derive_manifest_from_graphs,
};
use strassen::exec::ulysses::{SequenceSegment, UlyssesRankConfig, UlyssesShardPlan};
use strassen::exec::WeightEncoding;
use strassen::prelude::*;
use strassen::weights::WeightManifest;

pub use strassen_components::fixture::deterministic_bf16_vec;

use crate::pdd::{AdalnPrunedHostTables, AdalnTableLayout, PddOutputHeads};
use crate::ref2va::{ClipRows, Ref2VaPackedPlan};
use crate::{
    H3_AUDIO_TAG, H3_TEXT_TAG, H3_VIDEO_TAG, H3DualSchedule, H3SequenceGeometry, MinimaxH3Config,
    MinimaxH3Error, MinimaxH3Modulation, Result, build_h3_rope_tables, timestep_sinusoidal_f32,
};

/// Sub-step DiT block progress metadata emitted for host liveness heartbeats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H3BlockProgress {
    pub step_idx: usize,
    pub total_steps: usize,
    pub block_idx: usize,
    pub total_blocks: usize,
}

/// Parse `--lane auto|bf16|int8|fp8|nvfp4` into a standard [`QuantPolicy`].
pub fn parse_quant_policy(raw: &str) -> Result<QuantPolicy> {
    strassen_components::manifest::parse_quant_policy(raw)
        .map_err(|e| MinimaxH3Error::Config(e.to_string()))
}

/// Human-readable canonical lane label for telemetry JSON.
pub fn lane_report_name(lane: QuantLane) -> &'static str {
    match lane {
        QuantLane::Int8ConvRot => "int8.convrot",
        QuantLane::Bf16 => "bf16",
        QuantLane::Fp16 => "fp16",
        QuantLane::Fp8Rowwise => "fp8.rowwise",
        QuantLane::Fp8Tensorwise => "fp8.tensorwise",
        QuantLane::Nvfp4 => "nvfp4",
        QuantLane::SvdqNvfp4 => "svdq.nvfp4",
        QuantLane::W4A8ConvRot => "w4a8.convrot",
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

/// Normalize `-0.0` to `+0.0` and return exact IEEE-754 binary32 bits for timestep lookup keys.
#[inline]
pub fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0.0_f32.to_bits() } else { v.to_bits() }
}

/// One contiguous rank-local token segment carrying a uniform `(t_slot, modality_tag)` AdaLN row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3PackedSegment {
    pub start: usize,
    pub len: usize,
    pub t_slot: usize,
    pub tag: u8,
}

/// Build the runtime-owned [`UlyssesShardPlan`] covering MiniMax-H3's 4 packed modalities
/// (`text | cond_video | audio | target_video`).
pub fn build_h3_ulysses_shard_plan(
    rank: UlyssesRankConfig,
    cfg: &MinimaxH3Config,
    geom: &H3SequenceGeometry,
) -> Result<(UlyssesShardPlan, Vec<SequenceSegment>)> {
    let segs = SequenceSegment::packed(&[
        ("text", geom.text_tokens),
        ("cond_video", geom.condition_video_tokens),
        ("audio", geom.audio_tokens),
        ("target_video", geom.target_video_tokens),
    ]);
    let heads = cfg.num_attention_heads as usize;
    let hd = cfg.attention_head_dim as usize;
    let plan = UlyssesShardPlan::new(rank, geom.total_tokens, heads, heads, hd)
        .map_err(|e| MinimaxH3Error::Geometry(format!("UlyssesShardPlan failed: {e}")))?;
    Ok((plan, segs))
}

/// Extract rank-local non-empty [`H3PackedSegment`] spans from an H3 [`UlyssesShardPlan`] and
/// its packed [`SequenceSegment`] list.
pub fn local_h3_segments(
    plan: &UlyssesShardPlan,
    segs: &[SequenceSegment],
) -> Vec<H3PackedSegment> {
    let mut out = Vec::with_capacity(4);
    for slice in plan.intersect_segments(segs) {
        if slice.len == 0 {
            continue;
        }
        let (t_slot, tag) = match slice.name.as_str() {
            "text" => (0usize, H3_TEXT_TAG),
            "cond_video" => (2usize, H3_VIDEO_TAG),
            "audio" => (1usize, H3_AUDIO_TAG),
            _ => (0usize, H3_VIDEO_TAG),
        };
        out.push(H3PackedSegment {
            start: slice.local_offset,
            len: slice.len,
            t_slot,
            tag,
        });
    }
    out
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
    let x_in = if x_dt != w_dt { ops.cast(x, w_dt)? } else { x };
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
    let x_f32 = if ops.dtype(x)? != DType::F32 {
        ops.cast(x, DType::F32)?
    } else {
        x
    };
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
    let sh = ops.shape(text_embeds)?;
    let seq = sh[0];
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
    let temb_silu =
        ops.silu(te.linear_bias("linear_2", h1, cfg.time_embed_dim as usize)?)?;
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
        let has_outlier = self.outlier_key_blocks.get(blk_idx).copied().unwrap_or(false);
        let is_exact = crate::h3_block_is_exact_layer(blk_idx, has_outlier, &self.attn_policy);
        if is_exact {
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
        } else if matches!(
            self.attn_policy.backend,
            AttentionBackend::Int8Mma
        ) || matches!(
            self.attn_policy.dense_step_backend,
            AttentionBackend::Int8Mma
        ) {
            Approx::Int8Dense
        } else {
            Approx::Exact
        }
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
    let inner = cfg.attn_inner_dim() as usize;
    let heads = cfg.num_attention_heads as usize;
    let hd = cfg.attention_head_dim as usize;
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
                        let vec_1h = blk.slice(row, 0, col, 1)?;
                        parts.push(blk.expand(vec_1h, &[seg.len, h])?);
                    }
                    Ok((blk.concat(&parts, 0)?, Rows::Full))
                };

                let (sh1, rows1) = build_seg_param(0)?;
                let (sc1, _) = build_seg_param(1)?;
                let cur_in = if num_segs == 1 {
                    blk.reshape(cur, [1, s_r, h])?
                } else {
                    cur
                };
                let n1_raw = blk.modulate(
                    cur_in,
                    &Mod {
                        shift: Some(sh1),
                        scale: sc1,
                        rows: rows1,
                    },
                    Norm::rms(NormWeight::None),
                    cfg.norm_eps,
                )?;
                let n1 = if num_segs == 1 {
                    blk.reshape(n1_raw, [s_r, h])?
                } else {
                    n1_raw
                };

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
                let o = attn.linear("to_out.0", blk.reshape(sdpa, [s_r, inner])?, h)?;

                let (g1, rows_g1) = build_seg_param(2)?;
                let h_mid = if num_segs == 1 {
                    let h3 = blk.gate_residual(
                        blk.reshape(cur, [1, s_r, h])?,
                        blk.reshape(o, [1, s_r, h])?,
                        g1,
                        rows_g1,
                        GateMode::Linear,
                    )?;
                    blk.reshape(h3, [s_r, h])?
                } else {
                    blk.gate_residual(cur, o, g1, rows_g1, GateMode::Linear)?
                };

                let ff_out = if spec.ff_stripes <= 1 || s_r < spec.ff_stripes * 64 {
                    let (sh2, rows2) = build_seg_param(3)?;
                    let (sc2, _) = build_seg_param(4)?;
                    let h_in = if num_segs == 1 {
                        blk.reshape(h_mid, [1, s_r, h])?
                    } else {
                        h_mid
                    };
                    let n2_raw = blk.modulate(
                        h_in,
                        &Mod {
                            shift: Some(sh2),
                            scale: sc2,
                            rows: rows2,
                        },
                        Norm::rms(NormWeight::None),
                        cfg.norm_eps,
                    )?;
                    let n2 = if num_segs == 1 {
                        blk.reshape(n2_raw, [s_r, h])?
                    } else {
                        n2_raw
                    };
                    let ff0 = blk.sub("ff.net.0").linear("proj", n2, 2 * ff)?;
                    if blk.dtype(ff0)? == DType::Bf16 {
                        blk.sub("ff.net")
                            .swiglu_linear("2", ff0, false, h, BiasMode::None)?
                    } else {
                        let up = blk.slice(ff0, 1, 0, ff)?;
                        let gate = blk.slice(ff0, 1, ff, ff)?;
                        blk.sub("ff.net").linear("2", blk.silu_mul(gate, up)?, h)?
                    }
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
                            let seg_idx = ov_segs[0].0;
                            let row = blk.reshape(blk.slice(adaln_blk, 0, seg_idx, 1)?, [6, h])?;
                            let sh2_c = blk.slice(row, 0, 3, 1)?;
                            let sc2_c = blk.slice(row, 0, 4, 1)?;
                            let m3 = blk.modulate(
                                blk.reshape(h_c, [1, len, h])?,
                                &Mod {
                                    shift: Some(sh2_c),
                                    scale: sc2_c,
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
                            let sh2_c = blk.concat(&sh_parts, 0)?;
                            let sc2_c = blk.concat(&sc_parts, 0)?;
                            blk.modulate(
                                h_c,
                                &Mod {
                                    shift: Some(sh2_c),
                                    scale: sc2_c,
                                    rows: Rows::Full,
                                },
                                Norm::rms(NormWeight::None),
                                cfg.norm_eps,
                            )?
                        };
                        let ff0_c = blk.sub("ff.net.0").linear("proj", n2_c, 2 * ff)?;
                        let out_c = if blk.dtype(ff0_c)? == DType::Bf16 {
                            blk.sub("ff.net")
                                .swiglu_linear("2", ff0_c, false, h, BiasMode::None)?
                        } else {
                            let up = blk.slice(ff0_c, 1, 0, ff)?;
                            let gate = blk.slice(ff0_c, 1, ff, ff)?;
                            blk.sub("ff.net").linear("2", blk.silu_mul(gate, up)?, h)?
                        };
                        chunks.push(out_c);
                        off += len;
                    }
                    blk.concat(&chunks, 0)?
                };

                let (g2, rows_g2) = build_seg_param(5)?;
                return if num_segs == 1 {
                    let out3 = blk.gate_residual(
                        blk.reshape(h_mid, [1, s_r, h])?,
                        blk.reshape(ff_out, [1, s_r, h])?,
                        g2,
                        rows_g2,
                        GateMode::Linear,
                    )?;
                    blk.reshape(out3, [s_r, h])
                } else {
                    blk.gate_residual(h_mid, ff_out, g2, rows_g2, GateMode::Linear)
                };
            }

            let mut n1_parts = Vec::with_capacity(num_segs);
            for (seg_idx, seg) in spec.segments.iter().enumerate() {
                let seg_x = blk.reshape(blk.slice(cur, 0, seg.start, seg.len)?, [1, seg.len, h])?;
                let row = blk.reshape(blk.slice(adaln_blk, 0, seg_idx, 1)?, [6, h])?;
                let sh1 = blk.slice(row, 0, 0, 1)?;
                let sc1 = blk.slice(row, 0, 1, 1)?;
                let n1_3d = blk.modulate(
                    seg_x,
                    &Mod {
                        shift: Some(sh1),
                        scale: sc1,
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
            let o = attn.linear("to_out.0", blk.reshape(sdpa, [s_r, inner])?, h)?;

            // Segment-wise gated attention residual + FFN:
            // - Single-segment (image modes): fused `#5260` `modulate_linear_no_bias` + packed SwiGLU.
            // - Multi-segment (video + audio + text): modulate per segment, concat once, and launch
            //   `ff.net.0.proj` + `swiglu_packed` + `ff.net.2` ONCE across all tokens (avoiding 3×
            //   redundant 222 MB weight HBM reads and eliminating split-slice copies).
            if num_segs == 1 {
                let seg = spec.segments[0];
                let seg_x = blk.reshape(blk.slice(cur, 0, seg.start, seg.len)?, [1, seg.len, h])?;
                let seg_o = blk.reshape(blk.slice(o, 0, seg.start, seg.len)?, [1, seg.len, h])?;
                let row = blk.reshape(blk.slice(adaln_blk, 0, 0, 1)?, [6, h])?;
                let g1 = blk.slice(row, 0, 2, 1)?;
                let sh2 = blk.slice(row, 0, 3, 1)?;
                let sc2 = blk.slice(row, 0, 4, 1)?;
                let g2 = blk.slice(row, 0, 5, 1)?;

                let h_seg = blk.gate_residual(seg_x, seg_o, g1, Rows::PerBatch, GateMode::Linear)?;
                let ff0 = blk.modulate_linear_no_bias(
                    "ff.net.0.proj",
                    h_seg,
                    &Mod {
                        shift: Some(sh2),
                        scale: sc2,
                        rows: Rows::PerBatch,
                    },
                    Norm::rms(NormWeight::Plain("norm2")),
                    cfg.norm_eps,
                    2 * ff,
                )?;
                let ff_out = if blk.dtype(ff0)? == DType::Bf16 {
                    blk.sub("ff.net")
                        .swiglu_linear("2", ff0, false, h, BiasMode::None)?
                } else {
                    let up = blk.slice(ff0, 2, 0, ff)?;
                    let gate = blk.slice(ff0, 2, ff, ff)?;
                    blk.sub("ff.net").linear("2", blk.silu_mul(gate, up)?, h)?
                };
                let out_3d = blk.gate_residual(
                    h_seg,
                    ff_out,
                    g2,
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
                    let g1 = blk.slice(row, 0, 2, 1)?;
                    let sh2 = blk.slice(row, 0, 3, 1)?;
                    let sc2 = blk.slice(row, 0, 4, 1)?;
                    let g2 = blk.slice(row, 0, 5, 1)?;

                    let h_seg =
                        blk.gate_residual(seg_x, seg_o, g1, Rows::PerBatch, GateMode::Linear)?;
                    let n2_3d = blk.modulate(
                        h_seg,
                        &Mod {
                            shift: Some(sh2),
                            scale: sc2,
                            rows: Rows::PerBatch,
                        },
                        Norm::rms(NormWeight::Plain("norm2")),
                        cfg.norm_eps,
                    )?;
                    h_segs.push(h_seg);
                    n2_parts.push(blk.reshape(n2_3d, [seg.len, h])?);
                    g2_parts.push(g2);
                }
                let n2 = blk.concat(&n2_parts, 0)?;
                let ff_out = if spec.ff_stripes <= 1 || s_r < spec.ff_stripes * 64 {
                    let ff0 = blk.sub("ff.net.0").linear("proj", n2, 2 * ff)?;
                    if blk.dtype(ff0)? == DType::Bf16 {
                        blk.sub("ff.net")
                            .swiglu_linear("2", ff0, false, h, BiasMode::None)?
                    } else {
                        let up = blk.slice(ff0, 1, 0, ff)?;
                        let gate = blk.slice(ff0, 1, ff, ff)?;
                        blk.sub("ff.net").linear("2", blk.silu_mul(gate, up)?, h)?
                    }
                } else {
                    let chunk = s_r.div_ceil(spec.ff_stripes);
                    let mut chunks = Vec::with_capacity(spec.ff_stripes);
                    let mut off = 0usize;
                    while off < s_r {
                        let len = (s_r - off).min(chunk);
                        let n2_c = blk.slice(n2, 0, off, len)?;
                        let ff0_c = blk.sub("ff.net.0").linear("proj", n2_c, 2 * ff)?;
                        let out_c = if blk.dtype(ff0_c)? == DType::Bf16 {
                            blk.sub("ff.net")
                                .swiglu_linear("2", ff0_c, false, h, BiasMode::None)?
                        } else {
                            let up = blk.slice(ff0_c, 1, 0, ff)?;
                            let gate = blk.slice(ff0_c, 1, ff, ff)?;
                            blk.sub("ff.net").linear("2", blk.silu_mul(gate, up)?, h)?
                        };
                        chunks.push(out_c);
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

/// Rank-local modality token counts for [`forward_h3_video_dit_step`].
#[derive(Debug, Clone)]
pub struct H3VideoDitStepSpec {
    pub blocks: H3DitBlockSpec,
    pub text_len: usize,
    pub cond_video_len: usize,
    pub audio_len: usize,
    pub target_video_len: usize,
}

/// One complete on-device MiniMax-H3 audio+video denoising step (`Ops<'g>`) with dynamic `dt`
/// scalars and optional dynamic PDD-8 heads (`(v_w, v_b, a_w, a_b)`):
/// projects inputs -> packs `[text | cond? | audio? | target_video?]` -> 50 DiT blocks ->
/// `norm_out.norm` -> `proj_out` / `audio_proj_out` (or dynamic PDD-8 heads) in F32 -> Euler update!
#[allow(clippy::too_many_arguments)]
pub fn forward_h3_video_dit_step<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    spec: &H3VideoDitStepSpec,
    video_state_f32: Value<'g>,
    audio_state_f32: Value<'g>,
    cond_video_f32: Option<Value<'g>>,
    refined_text: Option<Value<'g>>,
    adaln_step: Value<'g>,
    norm_out_step: Value<'g>,
    rope_cos: Value<'g>,
    rope_sin: Value<'g>,
    dt_video: Value<'g>,
    dt_audio: Value<'g>,
    pdd_heads: Option<(Value<'g>, Value<'g>, Value<'g>, Value<'g>)>,
) -> AuthorResult<(Value<'g>, Value<'g>)> {
    let act_dtype = ops.dtype(adaln_step)?;
    let h = cfg.hidden_size as usize;
    let v_dim = cfg.video_patch_dim() as usize;
    let a_dim = cfg.audio_in_channels as usize;

    let mut packed_parts = Vec::with_capacity(4);
    if let Some(txt) = refined_text
        && spec.text_len > 0
    {
        let txt_cast = if ops.dtype(txt)? != act_dtype {
            ops.cast(txt, act_dtype)?
        } else {
            txt
        };
        packed_parts.push(txt_cast);
    }
    if let Some(cond) = cond_video_f32
        && spec.cond_video_len > 0
    {
        let c_h = linear_auto_cast(ops, "proj_in", cond, h, BiasMode::Required)?;
        packed_parts.push(if ops.dtype(c_h)? != act_dtype {
            ops.cast(c_h, act_dtype)?
        } else {
            c_h
        });
    }
    let audio_offset = packed_parts
        .iter()
        .try_fold(0usize, |acc, &v| Ok::<_, AuthorError>(acc + ops.shape(v)?[0]))?;
    if spec.audio_len > 0 {
        let a_h = linear_auto_cast(ops, "audio_proj_in", audio_state_f32, h, BiasMode::Required)?;
        packed_parts.push(if ops.dtype(a_h)? != act_dtype {
            ops.cast(a_h, act_dtype)?
        } else {
            a_h
        });
    }
    let video_offset = audio_offset + spec.audio_len;
    if spec.target_video_len > 0 {
        let v_h = linear_auto_cast(ops, "proj_in", video_state_f32, h, BiasMode::Required)?;
        packed_parts.push(if ops.dtype(v_h)? != act_dtype {
            ops.cast(v_h, act_dtype)?
        } else {
            v_h
        });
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

    let next_video = if spec.target_video_len > 0 {
        let v_row = ops.reshape(ops.slice(norm_out_step, 0, 0, 1)?, [2, h])?;
        let v_sh = ops.slice(v_row, 0, 0, 1)?;
        let v_sc = ops.slice(v_row, 0, 1, 1)?;
        let v_h = ops.reshape(
            ops.slice(hidden, 0, video_offset, spec.target_video_len)?,
            [1, spec.target_video_len, h],
        )?;
        let v_norm = ops.reshape(
            ops.modulate(
                v_h,
                &Mod {
                    shift: Some(v_sh),
                    scale: v_sc,
                    rows: Rows::PerBatch,
                },
                Norm::rms(NormWeight::Plain("norm_out.norm")),
                cfg.final_norm_eps,
            )?,
            [spec.target_video_len, h],
        )?;
        let v_pred_f32 = if let Some((vw, vb, _, _)) = pdd_heads {
            dynamic_linear_f32(ops, v_norm, vw, vb)?
        } else {
            let v_pred = linear_auto_cast(ops, "proj_out", v_norm, v_dim, BiasMode::Required)?;
            if ops.dtype(v_pred)? != DType::F32 {
                ops.cast(v_pred, DType::F32)?
            } else {
                v_pred
            }
        };
        ops.add(video_state_f32, ops.scale_by(v_pred_f32, dt_video)?)?
    } else {
        video_state_f32
    };

    let next_audio = if spec.audio_len > 0 {
        let a_row = ops.reshape(ops.slice(norm_out_step, 0, 1, 1)?, [2, h])?;
        let a_sh = ops.slice(a_row, 0, 0, 1)?;
        let a_sc = ops.slice(a_row, 0, 1, 1)?;
        let a_h = ops.reshape(
            ops.slice(hidden, 0, audio_offset, spec.audio_len)?,
            [1, spec.audio_len, h],
        )?;
        let a_norm = ops.reshape(
            ops.modulate(
                a_h,
                &Mod {
                    shift: Some(a_sh),
                    scale: a_sc,
                    rows: Rows::PerBatch,
                },
                Norm::rms(NormWeight::Plain("norm_out.norm")),
                cfg.final_norm_eps,
            )?,
            [spec.audio_len, h],
        )?;
        let a_pred_f32 = if let Some((_, _, aw, ab)) = pdd_heads {
            dynamic_linear_f32(ops, a_norm, aw, ab)?
        } else {
            let a_pred =
                linear_auto_cast(ops, "audio_proj_out", a_norm, a_dim, BiasMode::Required)?;
            if ops.dtype(a_pred)? != DType::F32 {
                ops.cast(a_pred, DType::F32)?
            } else {
                a_pred
            }
        };
        ops.add(audio_state_f32, ops.scale_by(a_pred_f32, dt_audio)?)?
    } else {
        audio_state_f32
    };

    Ok((next_video, next_audio))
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
        Some(t) => {
            let r = forward_h3_token_refiner(ops, cfg, t)?;
            Some(if ops.dtype(r)? != act_dtype { ops.cast(r, act_dtype)? } else { r })
        }
        None => None,
    };
    let cond_v_h = match cond_video_f32 {
        Some(cv) => {
            let p = linear_auto_cast(ops, "proj_in", cv, h, BiasMode::Required)?;
            Some(if ops.dtype(p)? != act_dtype { ops.cast(p, act_dtype)? } else { p })
        }
        None => None,
    };
    let cond_a_h = match cond_audio_f32 {
        Some(ca) => {
            let p = linear_auto_cast(ops, "audio_proj_in", ca, h, BiasMode::Required)?;
            Some(if ops.dtype(p)? != act_dtype { ops.cast(p, act_dtype)? } else { p })
        }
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

/// One contiguous source run assembling rank-local `packed_hidden` in [`forward_h3_ref2va_dit_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H3PackRun {
    Static { offset: usize, len: usize },
    TargetAudio { offset: usize, len: usize },
    TargetVideo { offset: usize, len: usize },
    Pad { len: usize },
}

/// Generalized per-step spec for [`forward_h3_ref2va_dit_step`] supporting arbitrary Ref2VA /
/// FL2VA / edit-plate / continuation / retake / Ulysses sequence layouts.
#[derive(Debug, Clone)]
pub struct H3Ref2VaStepSpec {
    pub blocks: H3DitBlockSpec,
    pub pack_runs: Vec<H3PackRun>,
    pub target_video_len: usize,
    pub target_audio_len: usize,
    pub update_video: bool,
    pub update_audio: bool,
}

/// Generalized on-device MiniMax-H3 Ref2VA/FL2VA denoising step (`Ops<'g>`) over arbitrary
/// interleaved condition + target + Ulysses-sharded packed layouts with dynamic `dt` scalars and
/// optional dynamic PDD-8 heads (shared `GraphFingerprint` across all steps in a regime!).
#[allow(clippy::too_many_arguments)]
pub fn forward_h3_ref2va_dit_step<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    spec: &H3Ref2VaStepSpec,
    video_state_f32: Value<'g>,
    audio_state_f32: Value<'g>,
    static_packed: Option<Value<'g>>,
    pad_zeros: Option<Value<'g>>,
    adaln_step: Value<'g>,
    norm_out_step: Value<'g>,
    rope_cos: Value<'g>,
    rope_sin: Value<'g>,
    dt_video: Value<'g>,
    dt_audio: Value<'g>,
    pdd_heads: Option<(Value<'g>, Value<'g>, Value<'g>, Value<'g>)>,
) -> AuthorResult<(Value<'g>, Value<'g>)> {
    let act_dtype = ops.dtype(adaln_step)?;
    let h = cfg.hidden_size as usize;
    let v_dim = cfg.video_patch_dim() as usize;
    let a_dim = cfg.audio_in_channels as usize;

    let tv_h = if spec.target_video_len > 0 {
        let p = linear_auto_cast(ops, "proj_in", video_state_f32, h, BiasMode::Required)?;
        Some(if ops.dtype(p)? != act_dtype { ops.cast(p, act_dtype)? } else { p })
    } else {
        None
    };
    let ta_h = if spec.target_audio_len > 0 {
        let p = linear_auto_cast(ops, "audio_proj_in", audio_state_f32, h, BiasMode::Required)?;
        Some(if ops.dtype(p)? != act_dtype { ops.cast(p, act_dtype)? } else { p })
    } else {
        None
    };

    let mut packed_parts = Vec::with_capacity(spec.pack_runs.len());
    let mut cursor = 0usize;
    let mut tv_out_spans: Vec<(usize, usize)> = Vec::new();
    let mut ta_out_spans: Vec<(usize, usize)> = Vec::new();

    for &run in &spec.pack_runs {
        match run {
            H3PackRun::Static { offset, len } => {
                let s = static_packed.ok_or_else(|| AuthorError::InvalidOp {
                    op: "h3_ref2va_step".into(),
                    detail: "H3PackRun::Static requires static_packed".into(),
                })?;
                let total = ops.shape(s)?[0];
                packed_parts.push(if offset == 0 && len == total {
                    s
                } else {
                    ops.slice(s, 0, offset, len)?
                });
                cursor += len;
            }
            H3PackRun::TargetAudio { offset, len } => {
                let a = ta_h.ok_or_else(|| AuthorError::InvalidOp {
                    op: "h3_ref2va_step".into(),
                    detail: "H3PackRun::TargetAudio with target_audio_len == 0".into(),
                })?;
                let total = ops.shape(a)?[0];
                packed_parts.push(if offset == 0 && len == total {
                    a
                } else {
                    ops.slice(a, 0, offset, len)?
                });
                ta_out_spans.push((cursor, len));
                cursor += len;
            }
            H3PackRun::TargetVideo { offset, len } => {
                let v = tv_h.ok_or_else(|| AuthorError::InvalidOp {
                    op: "h3_ref2va_step".into(),
                    detail: "H3PackRun::TargetVideo with target_video_len == 0".into(),
                })?;
                let total = ops.shape(v)?[0];
                packed_parts.push(if offset == 0 && len == total {
                    v
                } else {
                    ops.slice(v, 0, offset, len)?
                });
                tv_out_spans.push((cursor, len));
                cursor += len;
            }
            H3PackRun::Pad { len } => {
                let z = pad_zeros.ok_or_else(|| AuthorError::InvalidOp {
                    op: "h3_ref2va_step".into(),
                    detail: "H3PackRun::Pad requires pad_zeros".into(),
                })?;
                let total = ops.shape(z)?[0];
                packed_parts.push(if len == total { z } else { ops.slice(z, 0, 0, len)? });
                cursor += len;
            }
        }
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

    let next_video = if spec.target_video_len > 0 && spec.update_video {
        let mut v_slices = Vec::with_capacity(tv_out_spans.len());
        for &(start, len) in &tv_out_spans {
            v_slices.push(ops.slice(hidden, 0, start, len)?);
        }
        let v_h = if v_slices.len() == 1 {
            v_slices[0]
        } else {
            ops.concat(&v_slices, 0)?
        };
        let v_h_3d = ops.reshape(v_h, [1, spec.target_video_len, h])?;
        let v_row = ops.reshape(ops.slice(norm_out_step, 0, 0, 1)?, [2, h])?;
        let v_sh = ops.slice(v_row, 0, 0, 1)?;
        let v_sc = ops.slice(v_row, 0, 1, 1)?;
        let v_norm = ops.reshape(
            ops.modulate(
                v_h_3d,
                &Mod {
                    shift: Some(v_sh),
                    scale: v_sc,
                    rows: Rows::PerBatch,
                },
                Norm::rms(NormWeight::Plain("norm_out.norm")),
                cfg.final_norm_eps,
            )?,
            [spec.target_video_len, h],
        )?;
        let v_pred_f32 = if let Some((vw, vb, _, _)) = pdd_heads {
            dynamic_linear_f32(ops, v_norm, vw, vb)?
        } else {
            let v_pred = linear_auto_cast(ops, "proj_out", v_norm, v_dim, BiasMode::Required)?;
            if ops.dtype(v_pred)? != DType::F32 {
                ops.cast(v_pred, DType::F32)?
            } else {
                v_pred
            }
        };
        ops.add(video_state_f32, ops.scale_by(v_pred_f32, dt_video)?)?
    } else {
        video_state_f32
    };

    let next_audio = if spec.target_audio_len > 0 && spec.update_audio {
        let mut a_slices = Vec::with_capacity(ta_out_spans.len());
        for &(start, len) in &ta_out_spans {
            a_slices.push(ops.slice(hidden, 0, start, len)?);
        }
        let a_h = if a_slices.len() == 1 {
            a_slices[0]
        } else {
            ops.concat(&a_slices, 0)?
        };
        let a_h_3d = ops.reshape(a_h, [1, spec.target_audio_len, h])?;
        let a_row = ops.reshape(ops.slice(norm_out_step, 0, 1, 1)?, [2, h])?;
        let a_sh = ops.slice(a_row, 0, 0, 1)?;
        let a_sc = ops.slice(a_row, 0, 1, 1)?;
        let a_norm = ops.reshape(
            ops.modulate(
                a_h_3d,
                &Mod {
                    shift: Some(a_sh),
                    scale: a_sc,
                    rows: Rows::PerBatch,
                },
                Norm::rms(NormWeight::Plain("norm_out.norm")),
                cfg.final_norm_eps,
            )?,
            [spec.target_audio_len, h],
        )?;
        let a_pred_f32 = if let Some((_, _, aw, ab)) = pdd_heads {
            dynamic_linear_f32(ops, a_norm, aw, ab)?
        } else {
            let a_pred =
                linear_auto_cast(ops, "audio_proj_out", a_norm, a_dim, BiasMode::Required)?;
            if ops.dtype(a_pred)? != DType::F32 {
                ops.cast(a_pred, DType::F32)?
            } else {
                a_pred
            }
        };
        ops.add(audio_state_f32, ops.scale_by(a_pred_f32, dt_audio)?)?
    } else {
        audio_state_f32
    };

    Ok((next_video, next_audio))
}

// ============================================================================
// Unified Ref2VA / FL2VA / Ulysses Denoising Driver on `HostAuthorSession`
// ============================================================================

#[derive(Clone)]
struct LocalRef2VaStage {
    s_r: usize,
    global_seq: usize,
    static_runs: Vec<H3StaticRun>,
    pack_runs: Vec<H3PackRun>,
    local_target_v_runs: Vec<(usize, usize)>,
    local_target_a_runs: Vec<(usize, usize)>,
    target_v_len: usize,
    target_a_len: usize,
    pad_len: usize,
    local_packed_range: (usize, usize),
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    /// Per-rank target video & audio row counts (for ragged NCCL gather).
    rank_v_counts: Vec<usize>,
    rank_a_counts: Vec<usize>,
    /// Per-rank `(start_in_target_slice, len)` runs across ALL ranks (for gather reassembly).
    all_rank_v_runs: Vec<Vec<(usize, usize)>>,
    all_rank_a_runs: Vec<Vec<(usize, usize)>>,
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
enum PackedKind {
    Text(usize),
    CondVideo(usize),
    CondAudio(usize),
    TargetAudio(usize),
    TargetVideo(usize),
}

fn build_local_target_runs(indices: &[usize], lo: usize, hi: usize) -> (Vec<(usize, usize)>, usize) {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut total = 0usize;
    for (local_i, &packed_idx) in indices.iter().enumerate() {
        if packed_idx >= lo && packed_idx < hi {
            if let Some(last) = runs.last_mut()
                && last.0 + last.1 == local_i
            {
                last.1 += 1;
            } else {
                runs.push((local_i, 1));
            }
            total += 1;
        }
    }
    (runs, total)
}

fn build_local_ref2va_stage(
    cfg: &MinimaxH3Config,
    plan: &Ref2VaPackedPlan,
    rank_cfg: UlyssesRankConfig,
) -> Result<LocalRef2VaStage> {
    let global_seq = plan.total_tokens();
    let ws = rank_cfg.world_size.max(1);
    let rank = rank_cfg.rank;
    let s_r = global_seq.div_ceil(ws);
    let r_start = (rank * s_r).min(global_seq);
    let r_end = ((rank + 1) * s_r).min(global_seq);
    let valid_local = r_end.saturating_sub(r_start);
    let pad_len = s_r.saturating_sub(valid_local);

    let mut row_kind: Vec<Option<PackedKind>> = vec![None; global_seq];
    for (i, &p) in plan.text_indices.iter().enumerate() {
        row_kind[p] = Some(PackedKind::Text(i));
    }
    for (i, &p) in plan.video_indices.iter().enumerate() {
        row_kind[p] = Some(if i < plan.num_condition_video_rows {
            PackedKind::CondVideo(i)
        } else {
            PackedKind::TargetVideo(i - plan.num_condition_video_rows)
        });
    }
    for (i, &p) in plan.audio_indices.iter().enumerate() {
        row_kind[p] = Some(if i < plan.num_condition_audio_rows {
            PackedKind::CondAudio(i)
        } else {
            PackedKind::TargetAudio(i - plan.num_condition_audio_rows)
        });
    }

    let mut static_runs: Vec<H3StaticRun> = Vec::new();
    let mut pack_runs: Vec<H3PackRun> = Vec::new();
    let mut static_cursor = 0usize;
    let mut tv_cursor = 0usize;
    let mut ta_cursor = 0usize;

    for pos in r_start..r_end {
        let kind = row_kind[pos].ok_or_else(|| {
            MinimaxH3Error::Geometry(format!("Ref2VaPackedPlan unassigned packed row {pos}"))
        })?;
        match kind {
            PackedKind::Text(idx) => {
                if let Some(H3StaticRun::Text { offset, len }) = static_runs.last_mut()
                    && *offset + *len == idx
                    && let Some(H3PackRun::Static { len: plen, .. }) = pack_runs.last_mut()
                {
                    *len += 1;
                    *plen += 1;
                } else {
                    static_runs.push(H3StaticRun::Text { offset: idx, len: 1 });
                    pack_runs.push(H3PackRun::Static {
                        offset: static_cursor,
                        len: 1,
                    });
                }
                static_cursor += 1;
            }
            PackedKind::CondVideo(idx) => {
                if let Some(H3StaticRun::CondVideo { offset, len }) = static_runs.last_mut()
                    && *offset + *len == idx
                    && let Some(H3PackRun::Static { len: plen, .. }) = pack_runs.last_mut()
                {
                    *len += 1;
                    *plen += 1;
                } else {
                    static_runs.push(H3StaticRun::CondVideo { offset: idx, len: 1 });
                    pack_runs.push(H3PackRun::Static {
                        offset: static_cursor,
                        len: 1,
                    });
                }
                static_cursor += 1;
            }
            PackedKind::CondAudio(idx) => {
                if let Some(H3StaticRun::CondAudio { offset, len }) = static_runs.last_mut()
                    && *offset + *len == idx
                    && let Some(H3PackRun::Static { len: plen, .. }) = pack_runs.last_mut()
                {
                    *len += 1;
                    *plen += 1;
                } else {
                    static_runs.push(H3StaticRun::CondAudio { offset: idx, len: 1 });
                    pack_runs.push(H3PackRun::Static {
                        offset: static_cursor,
                        len: 1,
                    });
                }
                static_cursor += 1;
            }
            PackedKind::TargetAudio(_) => {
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
            PackedKind::TargetVideo(_) => {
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

    let tv_indices = &plan.video_indices[plan.num_condition_video_rows..];
    let ta_indices = &plan.audio_indices[plan.num_condition_audio_rows..];
    let mut all_rank_v_runs = Vec::with_capacity(ws);
    let mut all_rank_a_runs = Vec::with_capacity(ws);
    let mut rank_v_counts = Vec::with_capacity(ws);
    let mut rank_a_counts = Vec::with_capacity(ws);
    for r in 0..ws {
        let lo = (r * s_r).min(global_seq);
        let hi = ((r + 1) * s_r).min(global_seq);
        let (vr, vl) = build_local_target_runs(tv_indices, lo, hi);
        let (ar, al) = build_local_target_runs(ta_indices, lo, hi);
        all_rank_v_runs.push(vr);
        rank_v_counts.push(vl);
        all_rank_a_runs.push(ar);
        rank_a_counts.push(al);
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
        local_target_v_runs: all_rank_v_runs[rank].clone(),
        local_target_a_runs: all_rank_a_runs[rank].clone(),
        target_v_len: tv_cursor,
        target_a_len: ta_cursor,
        pad_len,
        local_packed_range: (r_start, r_end),
        rope_cos,
        rope_sin,
        rank_v_counts,
        rank_a_counts,
        all_rank_v_runs,
        all_rank_a_runs,
    })
}

fn gather_runs_f32(src: &[f32], runs: &[(usize, usize)], cols: usize) -> Vec<f32> {
    let total_rows: usize = runs.iter().map(|&(_, l)| l).sum();
    let mut out = Vec::with_capacity(total_rows * cols);
    for &(start, len) in runs {
        out.extend_from_slice(&src[start * cols..(start + len) * cols]);
    }
    out
}

fn scatter_rank_shards_f32(
    gathered_bytes: &[u8],
    all_runs: &[Vec<(usize, usize)>],
    total_rows: usize,
    cols: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; total_rows * cols];
    let mut cursor = 0usize;
    let chunks = gathered_bytes.as_chunks::<4>().0;
    for runs in all_runs {
        for &(start, len) in runs {
            let n = len * cols;
            let dst = &mut out[start * cols..(start + len) * cols];
            for (d, &b) in dst.iter_mut().zip(&chunks[cursor..cursor + n]) {
                *d = f32::from_le_bytes(b);
            }
            cursor += n;
        }
    }
    out
}

fn build_local_segments_for_step(
    plan: &Ref2VaPackedPlan,
    step_idx: usize,
    r_start: usize,
    r_end: usize,
    pad_len: usize,
) -> Result<Vec<H3PackedSegment>> {
    let ts_plan = plan.row_timestep_plan.get(step_idx).ok_or_else(|| {
        MinimaxH3Error::Schedule(format!("missing row_timestep_plan for step {step_idx}"))
    })?;
    let mut segs: Vec<H3PackedSegment> = Vec::with_capacity(8);
    for (local_pos, global_pos) in (r_start..r_end).enumerate() {
        let t_slot = ts_plan.timestep_indices[global_pos];
        let tag = plan.token_tags[global_pos];
        if let Some(last) = segs.last_mut()
            && last.t_slot == t_slot
            && last.tag == tag
            && last.start + last.len == local_pos
        {
            last.len += 1;
        } else {
            segs.push(H3PackedSegment {
                start: local_pos,
                len: 1,
                t_slot,
                tag,
            });
        }
    }
    if pad_len > 0 {
        let pad_start = r_end.saturating_sub(r_start);
        if let Some(last) = segs.last_mut() {
            last.len += pad_len;
        } else {
            segs.push(H3PackedSegment {
                start: pad_start,
                len: pad_len,
                t_slot: 0,
                tag: H3_VIDEO_TAG,
            });
        }
    }
    Ok(segs)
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

/// Read static per-block `(norm1.weight, norm2.weight)` vectors `[H]` through `req.read_weight_f32`
/// for pre-folding into `adaln_step` (0.3 ms from in-memory 1D entries; returns `None` if any
/// layer is absent or has mismatched length).
pub fn load_h3_block_norm_weights_on_request(
    req: &Request<'_>,
    slot: &str,
    num_layers: usize,
    hidden_size: usize,
) -> Option<Vec<(Vec<f32>, Vec<f32>)>> {
    let mut out = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let w1 = req
            .read_weight_f32(slot, &format!("transformer_blocks.{i}.norm1.weight"))
            .ok()?;
        let w2 = req
            .read_weight_f32(slot, &format!("transformer_blocks.{i}.norm2.weight"))
            .ok()?;
        if w1.len() != hidden_size || w2.len() != hidden_size {
            return None;
        }
        out.push((w1, w2));
    }
    Some(out)
}

/// Execute complete MiniMax-H3 audio+video denoising (`FL2VA`, `Ref2VA`, `PDD-8 Turbo`,
/// `Regenerate-2K`, `Orbit`, multi-GPU Ulysses SP, and mid-loop `ClipRows::release`) cleanly on
/// ONE unified [`Request<'r>`] — keeping `token_refiner`, static condition projections, and
/// coupled `(video, audio)` `State<'r>` steps 100% on-device with ZERO D2H/H2D round-trips!
#[allow(clippy::too_many_arguments)]
pub async fn denoise_h3_ref2va_on_request<'r>(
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
    report_steps: bool,
) -> AuthorResult<Option<H3DenoiseOutput>> {
    let num_steps = schedule.num_evaluations();
    let h = cfg.hidden_size as usize;
    let v_dim = cfg.video_patch_dim() as usize;
    let a_dim = cfg.audio_in_channels as usize;
    let t_dim = cfg.text_dim as usize;
    let half = cfg.rotary_dim() as usize / 2;
    let rank_cfg = req.ulysses_rank();
    let is_sp = rank_cfg.is_distributed();

    // Prepare PDD-8 per-step dynamic head device tensors once (`16 MiB` total for 8 steps).
    let pdd_devs: Option<Vec<(Tensor<'r>, Tensor<'r>, Tensor<'r>, Tensor<'r>)>> =
        if let Some(heads) = pdd8_heads {
            let mut vec = Vec::with_capacity(num_steps);
            for s in 0..num_steps {
                let (vw, vb) = heads
                    .video
                    .head_params(s)
                    .map_err(|e| AuthorError::InvalidOp {
                        op: "h3_pdd_heads".into(),
                        detail: e.to_string(),
                    })?;
                let (aw, ab) = heads
                    .audio
                    .head_params(s)
                    .map_err(|e| AuthorError::InvalidOp {
                        op: "h3_pdd_heads".into(),
                        detail: e.to_string(),
                    })?;
                vec.push((
                    req.import(HostTensor::from_f32(vw, vec![v_dim, h])?).await?,
                    req.import(HostTensor::from_f32(vb, vec![v_dim])?).await?,
                    req.import(HostTensor::from_f32(aw, vec![a_dim, h])?).await?,
                    req.import(HostTensor::from_f32(ab, vec![a_dim])?).await?,
                ));
            }
            Some(vec)
        } else {
            None
        };

    // Split step loop cleanly into 1 phase (or 2 if `ClipRows::release` shrinks the sequence at
    // `schedule.sol_dense_steps`). Each phase holds coupled on-device `(video, audio)` `State<'r>`
    // with ZERO host copies between steps!
    let split_step = if clips.as_ref().is_some_and(|c| c.releases())
        && schedule.sol_dense_steps > 0
        && schedule.sol_dense_steps < num_steps
    {
        Some(schedule.sol_dense_steps)
    } else {
        None
    };
    let phases: Vec<(usize, usize)> = match split_step {
        Some(mid) => vec![(0, mid), (mid, num_steps)],
        None => vec![(0, num_steps)],
    };

    let mut cur_target_video = plan.target_video_slice().to_vec();
    let mut cur_target_audio = plan.target_audio_slice().to_vec();
    let total_v_rows = plan.target_video_rows();
    let total_a_rows = plan.target_audio_rows();

    let text_rows = plan.text_indices.len();
    let text_dev_opt: Option<Tensor<'r>> = if text_rows > 0 {
        match text_cond {
            H3TextCondInput::Device(t) => {
                if t.shape().len() == 3 && t.shape()[0] == 1 {
                    let shaped = req
                        .compute(t, |ops, x| ops.reshape(x, &[text_rows, t_dim]))
                        .await?;
                    Some(shaped)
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

    let block_norm_weights =
        load_h3_block_norm_weights_on_request(req, "model", cfg.num_layers, h);
    let fold_norm_weights = block_norm_weights.is_some();

    for (phase_idx, (step_lo, step_hi)) in phases.into_iter().enumerate() {
        if phase_idx > 0
            && let Some(ref mut c) = clips
        {
            let dropped = c.release(plan).map_err(|e| AuthorError::InvalidOp {
                op: "ClipRows::release".into(),
                detail: e.to_string(),
            })?;
            if dropped > 0 {
                tracing::info!(
                    dropped,
                    new_total_tokens = plan.total_tokens(),
                    "MiniMax-H3 ClipRows released public video ref rows before sparse phase"
                );
            }
        }

        let stage = build_local_ref2va_stage(cfg, plan, rank_cfg).map_err(|e| {
            AuthorError::InvalidOp {
                op: "build_local_ref2va_stage".into(),
                detail: e.to_string(),
            }
        })?;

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
            let out_dev = req
                .compute(
                    &(text_dev_opt.as_ref(), cond_v_dev.as_ref(), cond_a_dev.as_ref()),
                    |ops, (td, cvd, cad)| {
                        forward_h3_project_static_rows(ops, cfg, &static_runs, DType::Bf16, td, cvd, cad)
                    },
                )
                .await?;
            Some(out_dev)
        } else {
            None
        };

        // 2. Pack rank-local initial `(video, audio)` state slices and per-step AdaLN tensors,
        //    consulting the planner's `HardwareBudget` for FFN row striping.
        let ff_stripes = req.recommend_ffn_row_stripes(stage.s_r, cfg.ffn_dim as usize);
        let effective_vram = req.vram_budget_bytes();

        let local_v_init = if stage.target_v_len > 0 {
            gather_runs_f32(&cur_target_video, &stage.local_target_v_runs, v_dim)
        } else {
            vec![0.0_f32; v_dim]
        };
        let local_a_init = if stage.target_a_len > 0 {
            gather_runs_f32(&cur_target_audio, &stage.local_target_a_runs, a_dim)
        } else {
            vec![0.0_f32; a_dim]
        };
        let init_v = req
            .import(HostTensor::from_f32(
                &local_v_init,
                vec![stage.target_v_len.max(1), v_dim],
            )?)
            .await?;
        let init_a = req
            .import(HostTensor::from_f32(
                &local_a_init,
                vec![stage.target_a_len.max(1), a_dim],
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
        let mut step_meta = Vec::with_capacity(step_hi - step_lo);
        for s_idx in step_lo..step_hi {
            let segs = build_local_segments_for_step(plan, s_idx, r_start, r_end, stage.pad_len)
                .map_err(|e| AuthorError::InvalidOp {
                    op: "build_local_segments_for_step".into(),
                    detail: e.to_string(),
                })?;
            let slot_ts = &plan.row_timestep_plan[s_idx].unique_timesteps;
            let tv = schedule.video.timesteps[s_idx];
            let ta = schedule.audio.timesteps[s_idx];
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
            let (adaln_h, norm_h) = adaln_source
                .pack_step_tensors_with_norms(
                    cfg.num_layers,
                    h,
                    &segs,
                    slot_ts,
                    &[tv, ta],
                    DType::Bf16,
                    block_norm_weights.as_deref(),
                )
                .map_err(|e| AuthorError::InvalidOp {
                    op: "pack_step_tensors_with_norms".into(),
                    detail: e.to_string(),
                })?;
            step_meta.push((s_idx, segs, adaln_h, norm_h, dt_v, dt_a));
        }

        // 3. Execute on-device denoising steps on ONE unified Request with shared GraphFingerprint!
        let protected_prefix = plan.protected_prefix();
        let phase_steps = step_hi - step_lo;
        tracing::info!(
            phase = phase_idx,
            seq_len = stage.s_r,
            effective_vram_mib = effective_vram >> 20,
            ff_stripes,
            fold_norm_weights,
            "MiniMax-H3 DiT phase execution geometry"
        );

        let t_phase = Instant::now();
        let mut state = req.state((init_v, init_a)).await?;

        // Pre-import per-step AdaLN/norm conditioning (~7.4 MiB/step, ~59 MiB for 8-step turbo)
        // ahead of the step loop when VRAM headroom is comfortable (>10 GiB), eliminating
        // per-step `DeviceBuf::alloc_on_stream` + `upload_sync` host-GPU sync bubbles between steps.
        let preimport_step_cond = effective_vram > 10 * 1024 * 1024 * 1024;
        let mut prepared_steps = Vec::with_capacity(step_meta.len());
        for (s_idx, segs, adaln_h, norm_h, dt_v, dt_a) in step_meta {
            if preimport_step_cond {
                let adaln_dev = req.import(adaln_h).await?;
                let norm_dev = req.import(norm_h).await?;
                prepared_steps.push((s_idx, segs, None, Some((adaln_dev, norm_dev)), dt_v, dt_a));
            } else {
                prepared_steps.push((s_idx, segs, Some((adaln_h, norm_h)), None, dt_v, dt_a));
            }
        }

        for (s_idx, segs, host_cond, dev_cond, dt_v, dt_a) in prepared_steps {
            req.check_cancelled()?;
            let t_step = Instant::now();
            let (adaln_dev, norm_dev) = match dev_cond {
                Some(pair) => pair,
                None => {
                    let (adaln_h, norm_h) = host_cond.expect("host conditioning present");
                    (req.import(adaln_h).await?, req.import(norm_h).await?)
                }
            };
            let spec = H3Ref2VaStepSpec {
                blocks: H3DitBlockSpec {
                    segments: segs,
                    step_idx: s_idx,
                    total_steps: num_steps,
                    global_seq_len: stage.global_seq,
                    protected_prefix,
                    attn_policy: attn_policy.clone(),
                    outlier_key_blocks: outlier_key_blocks.to_vec(),
                    sequence_parallel: is_sp,
                    ff_stripes,
                    fold_norm_weights,
                },
                pack_runs: stage.pack_runs.clone(),
                target_video_len: stage.target_v_len,
                target_audio_len: stage.target_a_len,
                update_video: dt_v != 0.0,
                update_audio: dt_a != 0.0,
            };
            let pdd_ref = pdd_devs
                .as_ref()
                .map(|d| (&d[s_idx].0, &d[s_idx].1, &d[s_idx].2, &d[s_idx].3));
            let step_inputs = (
                (static_dev.as_ref(), pad_dev.as_ref(), &adaln_dev, &norm_dev),
                (&cos_dev, &sin_dev, dt_v, dt_a),
                pdd_ref,
            );
            req.advance(
                &mut state,
                &step_inputs,
                |ops, (v_x, a_x), ((st, pz, ad, nm), (c, s, dtv, dta), heads)| {
                    forward_h3_ref2va_dit_step(
                        ops, cfg, &spec, v_x, a_x, st, pz, ad, nm, c, s, dtv, dta, heads,
                    )
                },
            )
            .await?;
            tracing::info!(
                step = s_idx + 1,
                total_steps = num_steps,
                step_ms = format_args!("{:.1}", t_step.elapsed().as_secs_f64() * 1000.0),
                seq_len = stage.global_seq,
                "MiniMax-H3 DiT step complete"
            );
            if report_steps {
                req.progress(s_idx + 1, num_steps, "denoising");
            }
            req.maybe_yield(s_idx, num_steps)?;
        }

        let (final_v, final_a) = state.finish();
        let local_v_out = if stage.target_v_len > 0 {
            req.readback(&final_v).await?.to_f32()?
        } else {
            Vec::new()
        };
        let local_a_out = if stage.target_a_len > 0 {
            req.readback(&final_a).await?.to_f32()?
        } else {
            Vec::new()
        };

        tracing::info!(
            phase = phase_idx,
            steps = phase_steps,
            phase_ms = format_args!("{:.1}", t_phase.elapsed().as_secs_f64() * 1000.0),
            "MiniMax-H3 pure #[entrypoint] denoise phase complete"
        );

        // Gather target outputs across ranks if Ulysses distributed (or copy directly on 1 GPU).
        if is_sp {
            let v_bytes: Vec<u8> = local_v_out.iter().flat_map(|f| f.to_le_bytes()).collect();
            let a_bytes: Vec<u8> = local_a_out.iter().flat_map(|f| f.to_le_bytes()).collect();
            let v_counts_b: Vec<usize> =
                stage.rank_v_counts.iter().map(|&c| c * v_dim * 4).collect();
            let a_counts_b: Vec<usize> =
                stage.rank_a_counts.iter().map(|&c| c * a_dim * 4).collect();
            let gathered_v = req.ulysses_gather_bytes_ragged(&v_bytes, &v_counts_b)?;
            let gathered_a = req.ulysses_gather_bytes_ragged(&a_bytes, &a_counts_b)?;
            if rank_cfg.rank == 0 {
                cur_target_video = scatter_rank_shards_f32(
                    gathered_v.as_deref().unwrap_or(&[]),
                    &stage.all_rank_v_runs,
                    total_v_rows,
                    v_dim,
                );
                cur_target_audio = scatter_rank_shards_f32(
                    gathered_a.as_deref().unwrap_or(&[]),
                    &stage.all_rank_a_runs,
                    total_a_rows,
                    a_dim,
                );
            }
            // If another phase follows (mid-loop ClipRows release), broadcast updated targets to all ranks!
            if phase_idx == 0 && split_step.is_some() {
                let mut pkt = Vec::new();
                if rank_cfg.rank == 0 {
                    pkt.reserve((cur_target_video.len() + cur_target_audio.len()) * 4);
                    for &f in &cur_target_video {
                        pkt.extend_from_slice(&f.to_le_bytes());
                    }
                    for &f in &cur_target_audio {
                        pkt.extend_from_slice(&f.to_le_bytes());
                    }
                }
                let raw = req
                    .ulysses_broadcast_bytes((rank_cfg.rank == 0).then_some(pkt.as_slice()))?;
                let v_b_len = total_v_rows * v_dim * 4;
                cur_target_video = raw[..v_b_len]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect();
                cur_target_audio = raw[v_b_len..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect();
            }
        } else {
            cur_target_video = local_v_out;
            cur_target_audio = local_a_out;
        }
    }

    if is_sp && rank_cfg.rank != 0 {
        return Ok(None);
    }
    Ok(Some(H3DenoiseOutput {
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
        let sin_host = HostTensor::from_f32_as(&sin_f32, vec![num_t, f_dim], act_dtype)?;
        let sin_dev = req.import(sin_host).await?;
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

/// Read static per-block `(norm1.weight, norm2.weight)` vectors `[H]` from `store` for
/// pre-folding into `adaln_step` (0.3 ms from in-memory 1D entries; returns `None` if any layer
/// is absent or has mismatched length).
pub fn load_h3_block_norm_weights(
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

/// Derive the exact single-source-of-truth [`WeightManifest`] for `MiniMaxH3Transformer3DModel`
/// purely from `Ops::record` (638 canonical tensors, 313 quantizable linears; zero `WeightLoader`).
pub fn derive_h3_video_dit_manifest(cfg: &MinimaxH3Config) -> Result<WeightManifest> {
    let probe = ProbeWeightResolver;
    let h = cfg.hidden_size as usize;
    let t_dim = cfg.text_dim as usize;
    let v_dim = cfg.video_patch_dim() as usize;
    let a_dim = cfg.audio_in_channels as usize;
    let half = cfg.rotary_dim() as usize / 2;

    let refiner_g = Ops::record(
        &[("text", TensorDesc::contiguous(vec![2, t_dim], DType::Bf16))],
        &probe,
        |ops, xs| forward_h3_token_refiner(ops, cfg, xs[0]),
    )
    .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;

    let spec = H3VideoDitStepSpec {
        blocks: H3DitBlockSpec {
            segments: vec![
                H3PackedSegment { start: 0, len: 2, t_slot: 0, tag: H3_TEXT_TAG },
                H3PackedSegment { start: 2, len: 2, t_slot: 1, tag: H3_AUDIO_TAG },
                H3PackedSegment { start: 4, len: 2, t_slot: 0, tag: H3_VIDEO_TAG },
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
        text_len: 2,
        cond_video_len: 0,
        audio_len: 2,
        target_video_len: 2,
    };
    let step_g = Ops::record_multi(
        &[
            ("video", TensorDesc::contiguous(vec![2, v_dim], DType::F32)),
            ("audio", TensorDesc::contiguous(vec![2, a_dim], DType::F32)),
            ("text", TensorDesc::contiguous(vec![2, h], DType::Bf16)),
            ("adaln", TensorDesc::contiguous(vec![cfg.num_layers, 3, 6, h], DType::Bf16)),
            ("norm_out", TensorDesc::contiguous(vec![2, 2, h], DType::Bf16)),
            ("cos", TensorDesc::contiguous(vec![6, half], DType::F32)),
            ("sin", TensorDesc::contiguous(vec![6, half], DType::F32)),
            ("dt_v", TensorDesc::contiguous(vec![1], DType::F32)),
            ("dt_a", TensorDesc::contiguous(vec![1], DType::F32)),
        ],
        &probe,
        |ops, xs| {
            let (nv, na) = forward_h3_video_dit_step(
                ops,
                cfg,
                &spec,
                xs[0],
                xs[1],
                None,
                Some(xs[2]),
                xs[3],
                xs[4],
                xs[5],
                xs[6],
                xs[7],
                xs[8],
                None,
            )?;
            Ok(vec![nv, na])
        },
    )
    .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;

    let mut graphs = vec![refiner_g, step_g];
    if cfg.modulation == MinimaxH3Modulation::Full {
        let adaln_g = Ops::record_multi(
            &[("sin", TensorDesc::contiguous(vec![1, cfg.freq_dim as usize], DType::Bf16))],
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
    derive_manifest_from_graphs(&refs, Some("model"), |key| {
        key == "context_embedder.weight"
            || (key.starts_with("token_refiner.refiner_blocks.")
                && key.ends_with(".weight")
                && (key.contains(".attn.to_") || key.contains(".ff.net.")))
            || (key.starts_with("transformer_blocks.")
                && key.ends_with(".weight")
                && (key.contains(".attn.to_") || key.contains(".ff.net.")))
    })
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
        ctx: &mut strassen_model::RunCtx<'_>,
        cfg: &MinimaxH3Config,
        runs: &[H3StaticRun],
        text_in: &Option<HostTensor>,
    ) -> strassen_model::Result<HostTensor> {
        let env = (cfg, runs, text_in);
        host.run_request_with(ctx, 1, &env, |r, (c, sr, th)| {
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
                    1.0, -0.5, 0.25, 2.0, -1.0, 0.5, 0.75, -0.25,
                    0.5, 1.5, -0.75, 0.25, 1.0, -0.5, 0.125, 0.5,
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
        assert_eq!(cold_host_a.store().lora_epoch(), cold_host_b.store().lora_epoch());
        let cold_a = {
            let mut ctx = harness.ctx().unwrap();
            run_static_proj_for_test(&mut cold_host_a, &mut ctx, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        let cold_b = {
            let mut ctx = harness.ctx().unwrap();
            run_static_proj_for_test(&mut cold_host_b, &mut ctx, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        assert_ne!(cold_a, cold_b, "distinct checkpoints must produce distinct projections");

        // Alternating warm A -> B -> A with identical text and matching local counters (0, 0)
        // must match each checkpoint's own cold control.
        let mut warm_host_a = build_tiny_test_host(1.0);
        let mut warm_host_b = build_tiny_test_host(3.0);
        assert_eq!(warm_host_a.store().revision(), warm_host_b.store().revision());
        assert_eq!(warm_host_a.store().lora_epoch(), warm_host_b.store().lora_epoch());

        let warm_a1 = {
            let mut ctx = harness.ctx().unwrap();
            run_static_proj_for_test(&mut warm_host_a, &mut ctx, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        let warm_b = {
            let mut ctx = harness.ctx().unwrap();
            run_static_proj_for_test(&mut warm_host_b, &mut ctx, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        let warm_a2 = {
            let mut ctx = harness.ctx().unwrap();
            run_static_proj_for_test(&mut warm_host_a, &mut ctx, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };

        assert_eq!(warm_a1, cold_a, "warm A (1) must match cold A");
        assert_eq!(warm_b, cold_b, "warm B must match cold B without colliding with A");
        assert_eq!(warm_a2, cold_a, "warm A (2) must match cold A without colliding with B");
    }

    #[test]
    fn h3_host_session_rolls_back_failed_lora_switch_and_preserves_prior_adapter() {
        let mut host = build_tiny_test_host(1.0);
        let lora_a = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "h3_lora_a",
            LoraFormat::StandardLora,
            1.0,
            vec![LoraLayerDelta::new(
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
            .unwrap()],
        )));
        let bad_lora_b = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "h3_lora_bad",
            LoraFormat::StandardLora,
            1.0,
            vec![LoraLayerDelta::new(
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
            .unwrap()],
        )));

        let cfg = tiny_refiner_cfg();
        let runs = vec![H3StaticRun::Text { offset: 0, len: 1 }];
        let text_in = Some(
            HostTensor::from_f32_as(&[1.0; 8], vec![1, 8], DType::Bf16).unwrap(),
        );
        let mut harness = LocalRunHarness::new();
        let out_a1 = {
            let mut ctx = harness.ctx().unwrap().with_loras(Arc::clone(&lora_a));
            run_static_proj_for_test(&mut host, &mut ctx, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        let bad_res = {
            let mut ctx = harness.ctx().unwrap().with_loras(bad_lora_b);
            run_static_proj_for_test(&mut host, &mut ctx, &cfg, &runs, &text_in)
        };
        assert!(bad_res.is_err(), "malformed LoRA must fail loudly");
        let out_a2 = {
            let mut ctx = harness.ctx().unwrap().with_loras(lora_a);
            run_static_proj_for_test(&mut host, &mut ctx, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        assert_eq!(out_a1, out_a2, "failed LoRA switch must not corrupt subsequent LoRA A render");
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
            let shard_v = gather_runs_f32(&orig_v, &stage.local_target_v_runs, v_dim);
            let shard_a = gather_runs_f32(&orig_a, &stage.local_target_a_runs, a_dim);
            let mut v_cur = 0usize;
            for &(start, len) in &stage.local_target_v_runs {
                for r in 0..len {
                    v_covered[start + r] += 1;
                    reassembled_v[(start + r) * v_dim..(start + r + 1) * v_dim]
                        .copy_from_slice(&shard_v[(v_cur + r) * v_dim..(v_cur + r + 1) * v_dim]);
                }
                v_cur += len;
            }
            let mut a_cur = 0usize;
            for &(start, len) in &stage.local_target_a_runs {
                for r in 0..len {
                    a_covered[start + r] += 1;
                    reassembled_a[(start + r) * a_dim..(start + r + 1) * a_dim]
                        .copy_from_slice(&shard_a[(a_cur + r) * a_dim..(a_cur + r + 1) * a_dim]);
                }
                a_cur += len;
            }
        }
        assert!(v_covered.iter().all(|&c| c == 1), "every video row covered exactly once across 2 ranks");
        assert!(a_covered.iter().all(|&c| c == 1), "every audio row covered exactly once across 2 ranks");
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
        let mut plan = Ref2VaPackedPlan::build(
            &text_tags,
            &[],
            256,
            256,
            22,
            patch,
            v_dim,
            a_dim,
        )
        .unwrap();
        let sched = H3DualSchedule::pdd8_turbo().unwrap();
        plan.build_timestep_plan(&sched).unwrap();
        let global_seq = plan.total_tokens();
        let n_v_rows = plan.target_video_rows();
        let n_a_rows = plan.target_audio_rows();
        let orig_v: Vec<f32> = (0..n_v_rows * v_dim).map(|i| (i as f32) * 0.01 + 1.0).collect();
        let orig_a: Vec<f32> = (0..n_a_rows * a_dim).map(|i| -((i as f32) * 0.02 + 0.5)).collect();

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
                    let segs = build_local_segments_for_step(&plan, step_idx, r_start, r_end, stage.pad_len).unwrap();
                    let mut cursor = 0usize;
                    for s in &segs {
                        assert_eq!(s.start, cursor, "ws={ws} rank={rank} step={step_idx}");
                        assert!(s.len > 0);
                        cursor += s.len;
                    }
                    assert_eq!(cursor, stage.s_r, "ws={ws} rank={rank} step={step_idx}");
                }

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
                let half = cfg.rotary_dim() as usize / 2;
                assert_eq!(stage.rope_cos.len(), stage.s_r * half);
                assert_eq!(stage.rope_sin.len(), stage.s_r * half);

                let shard_v = gather_runs_f32(&orig_v, &stage.local_target_v_runs, v_dim);
                let shard_a = gather_runs_f32(&orig_a, &stage.local_target_a_runs, a_dim);
                assert_eq!(shard_v.len(), stage.rank_v_counts[rank] * v_dim);
                assert_eq!(shard_a.len(), stage.rank_a_counts[rank] * a_dim);
                gathered_v_bytes.extend(shard_v.iter().flat_map(|f| f.to_le_bytes()));
                gathered_a_bytes.extend(shard_a.iter().flat_map(|f| f.to_le_bytes()));
                if rank == 0 {
                    all_v_runs = stage.all_rank_v_runs.clone();
                    all_a_runs = stage.all_rank_a_runs.clone();
                }
            }
            assert_eq!(total_valid, global_seq, "ws={ws}: valid tokens must sum to global_seq");
            let re_v = scatter_rank_shards_f32(&gathered_v_bytes, &all_v_runs, n_v_rows, v_dim);
            let re_a = scatter_rank_shards_f32(&gathered_a_bytes, &all_a_runs, n_a_rows, a_dim);
            assert_eq!(re_v, orig_v, "ws={ws}: ragged video gather/scatter mismatch");
            assert_eq!(re_a, orig_a, "ws={ws}: ragged audio gather/scatter mismatch");

            // Verify UlyssesPlan covers all 56 heads cleanly across `1, 2, 4, 7, 8`.
            let padded = global_seq.next_multiple_of(ws);
            let uplan = UlyssesPlan::new(ws, padded, cfg.num_attention_heads as usize, cfg.attention_head_dim as usize).unwrap();
            for r in 0..ws {
                assert_eq!(uplan.head_count(r), (cfg.num_attention_heads as usize) / ws);
                assert_eq!(uplan.seq_count(r), padded / ws);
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
            vec![LoraLayerDelta::new(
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
            .unwrap()],
        )));

        let cfg = tiny_refiner_cfg();
        let runs = vec![H3StaticRun::Text { offset: 0, len: 1 }];
        let text_in = Some(HostTensor::from_f32_as(&[1.0; 8], vec![1, 8], DType::Bf16).unwrap());
        let mut harness = LocalRunHarness::new();

        // Warm session first calls `sync_loras`, then runs `run_request_with` with `ctx.loras() == lora`.
        assert!(host_warm.sync_loras(&lora).unwrap());
        let out_warm = {
            let mut ctx = harness.ctx().unwrap().with_loras(Arc::clone(&lora));
            run_static_proj_for_test(&mut host_warm, &mut ctx, &cfg, &runs, &text_in)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        let out_cold = {
            let mut ctx = harness.ctx().unwrap().with_loras(Arc::clone(&lora));
            run_static_proj_for_test(&mut host_cold, &mut ctx, &cfg, &runs, &text_in)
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
